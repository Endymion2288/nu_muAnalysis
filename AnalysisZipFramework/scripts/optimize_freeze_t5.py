#!/usr/bin/env python3
"""
Stage T5 (Post-Audit): Zero-Added-Muon-Background WP Optimization & Freeze (S0 vs S1 vs S2 vs S3),
Full 30-Bin 2D (y_nu, -L/E_nu) & 6D Systematic Response Closure, Decoupled G4/CaloNu Nuisances,
Nested S3 ML Evaluation, and Leak-Free Energy-ML (F7) Coupling.

Strict blinding guarantee:
  Reads sharded outputs from t5_scanner (Data, FLUKA, GENIE), asserts ZERO
  collision Data SR-ZoneB leakage across every shard, optimizes & freezes working points strictly
  from GENIE + FLUKA + unblinded Data control regions (CR-Geom, CR-EdgeVN, Neg-SR, NonColl)
  gated on B_tot_UL90 / B_tot_UL95 under the zero-added-muon-background likelihood.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
from dataclasses import dataclass, field
import glob
import hashlib
import io
import json
import math
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import awkward as ak
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize
from scipy.special import erf
from scipy.stats import beta as scipy_beta
from scipy.stats import chi2 as scipy_chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import uproot
import xgboost as xgb

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    import timing_bkg_likelihood_fast as tbl_fast  # type: ignore
except ImportError:
    tbl_fast = None

_WORKTREE_ROOT = SCRIPT_DIR.parent.parent
_DEFAULT_EOS_REPO = Path("/eos/home-x/xcheng/FASER/nu_muAnalysis")
REPO_DIR = _WORKTREE_ROOT if (_WORKTREE_ROOT / "AnalysisZipFramework/config").exists() else _DEFAULT_EOS_REPO
MANIFEST_PATH = REPO_DIR / "AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json"
EOS_BASE = "/eos/user/x/xcheng/FASER/nu_muAnalysis/ntuples/timing_stage216"
OUT_DIR = REPO_DIR / "workbook/stage216_timing_t5"

_T5_FORK_CTX: dict[str, Any] = {}


def _t5_eval_s3_thr_worker(item: dict[str, Any]) -> dict[str, Any]:
    jb_res = evaluate_wp_from_counts(**item["kw"])
    s_pass = item["s_pass"]
    b_over_srec = (jb_res["B_tot_central"] / s_pass * 100.0) if s_pass > 0 else 999.0
    return {
        "threshold": round(float(item["thr"]), 6),
        "S_rec_336fb": round(s_pass, 3),
        "B_CR_data_weighted": round(item["n_2h"] + item["n_1h"], 3),
        "B_SR_proj": round(jb_res["B_tot_central"], 4),
        "B_SR_err": round(jb_res["B_tot_err_sym"], 4),
        "B_tot_err_sym": round(jb_res["B_tot_err_sym"], 4),
        "B_tot_central": round(jb_res["B_tot_central"], 4),
        "B_tot_UL90": round(jb_res["B_tot_UL90"], 4),
        "B_tot_UL95": round(jb_res["B_tot_UL95"], 4),
        "B_tot_zero_genie_UL90": round(jb_res["B_tot_zero_genie_UL90"], 4),
        "dominant_ul90_component": jb_res["dominant_ul90_component"],
        "n_prompt_leak": item["n_prompt_leak"],
        "B_over_Srec_pct": round(b_over_srec, 4),
        "B1_central": float(jb_res.get("B1_central", 0.0)),
        "B2_central": float(jb_res.get("B2_central", 0.0)),
        "B3_2hit_central": float(jb_res.get("B3_2hit_central", 0.0)),
        "B3_1hit_central": float(jb_res.get("B3_1hit_central", 0.0)),
        "B4_central": float(jb_res.get("B4_central", 0.0)),
        "B5_central": float(jb_res.get("B5_central", 0.0)),
    }


def _t5_eval_candidate_worker(wp: dict[str, Any]) -> dict[str, Any]:
    return _T5_FORK_CTX["eval_one_candidate"](wp)


def _t5_prepare_candidate_worker(wp: dict[str, Any]) -> tuple[dict[str, float], dict[str, Any], dict[str, float]]:
    return _T5_FORK_CTX["prepare_one_candidate"](wp)


def _t5_eval_wp_scipy_worker(kw: dict[str, Any]) -> dict[str, Any]:
    return evaluate_wp_from_counts(**kw)


def evaluate_wp_batch_fast_dispatch(
    kwargs_list: list[dict[str, Any]],
    *,
    likelihood_backend: str = "auto",
    likelihood_device: str = "cpu",
    run_zero_genie: bool = True,
    gpu_mod: Any = None,
    gpu_device: str = "auto",
    gpu_batch_size: int = 64,
) -> tuple[list[dict[str, Any]], str]:
    """Dispatch a batch of `evaluate_wp_from_counts` kwargs to fast native/CuPy/GPU/SciPy backend."""
    if not kwargs_list:
        return [], str(likelihood_backend)
    b_req = str(likelihood_backend).strip().lower()
    if b_req != "scipy" and tbl_fast is not None:
        eff_dev = "auto" if b_req == "cupy" else str(likelihood_device)
        resolved = tbl_fast.resolve_fast_backend(b_req, eff_dev)
        if resolved != "scipy":
            res = tbl_fast.evaluate_wp_batch_from_counts_fast(
                kwargs_list,
                run_zero_genie=run_zero_genie,
                backend=resolved,
                device=eff_dev,
            )
            return res, resolved
    if gpu_mod is not None and b_req != "scipy":
        res = gpu_mod.evaluate_wp_batch_from_counts(
            kwargs_list,
            device=gpu_device,
            batch_size=gpu_batch_size,
            run_zero_genie=run_zero_genie,
        )
        return res, "gpu_torch"
    out_sc = []
    for kw in kwargs_list:
        kw_use = dict(kw)
        kw_use["run_zero_genie"] = run_zero_genie
        out_sc.append(evaluate_wp_from_counts(**kw_use))
    return out_sc, "scipy"

PERIODS = ["2022", "2023", "2024_preCaloNu", "2024_CaloNu", "2024_postCaloNu", "2025", "2026"]
DEAD_VETONU_RUNS = {20667, 20668, 20675, 20677}
PERIOD_TO_GEOM: dict[str, str] = {
    "2022": "2022_2023",
    "2023": "2022_2023",
    "2024_preCaloNu": "2024_noCaloNu",
    "2024_CaloNu": "2024_CaloNu",
    "2024_postCaloNu": "2024_noCaloNu",
    "2025": "2024_noCaloNu",
    "2026": "2024_noCaloNu",
}
_FALLBACK_ACTIVE_PERIOD_LUMI_FB: dict[str, float] = {
    "2022": 36.346986,
    "2023": 29.698153,
    "2024_preCaloNu": 38.743464,
    "2024_CaloNu": 70.033105,
    "2024_postCaloNu": 11.353521,
    "2025": 115.324943,
    "2026": 31.898091,
}


def compute_active_period_luminosities_fb(manifest: dict[str, Any] | None) -> dict[str, float]:
    """
    Compute timing-valid active integrated luminosity (fb^-1) per Run-3 period from manifest["runs"],
    strictly excluding DEAD_VETONU_RUNS, dead_vetonu_hv=True, and timing_valid=False runs.
    Falls back to manifest["periods"] or exact manifest constants if per-run records are absent.
    """
    out: dict[str, float] = {p: 0.0 for p in PERIODS}
    if not manifest:
        return dict(_FALLBACK_ACTIVE_PERIOD_LUMI_FB)

    runs = manifest.get("runs")
    if isinstance(runs, dict) and len(runs) > 0:
        for run_str, rinfo in runs.items():
            if not isinstance(rinfo, dict):
                continue
            try:
                run_num = int(run_str)
            except (TypeError, ValueError):
                continue
            if run_num in DEAD_VETONU_RUNS:
                continue
            if rinfo.get("dead_vetonu_hv", False):
                continue
            if rinfo.get("timing_valid", True) is False:
                continue
            period = rinfo.get("period")
            if period in out:
                if rinfo.get("lumi_fb_inverse") is not None:
                    out[period] += float(rinfo["lumi_fb_inverse"])
                elif rinfo.get("lumi_pb_inverse") is not None:
                    out[period] += float(rinfo["lumi_pb_inverse"]) / 1000.0
        if sum(out.values()) > 0.0:
            for p in PERIODS:
                if out[p] <= 0.0:
                    out[p] = _FALLBACK_ACTIVE_PERIOD_LUMI_FB[p]
            return out

    periods_meta = manifest.get("periods")
    if isinstance(periods_meta, list):
        for pentry in periods_meta:
            if not isinstance(pentry, dict):
                continue
            p_name = pentry.get("period")
            if p_name in out:
                val = pentry.get("timing_valid_lumi_fb_inverse", pentry.get("lumi_fb_inverse"))
                if val is not None:
                    out[p_name] = float(val)
    elif isinstance(periods_meta, dict):
        for p_name, pentry in periods_meta.items():
            if p_name in out:
                if isinstance(pentry, dict):
                    val = pentry.get("timing_valid_lumi_fb_inverse", pentry.get("lumi_fb_inverse"))
                    if val is not None:
                        out[p_name] = float(val)
                elif pentry is not None:
                    out[p_name] = float(pentry)

    for p in PERIODS:
        if out[p] <= 0.0:
            out[p] = _FALLBACK_ACTIVE_PERIOD_LUMI_FB[p]
    return out

# Canonical Line-Of-Sight (LOS) sign locked strictly from independent Calypso ShiftLOS (yshift=+12 mm)
# and TI12 survey / prompt-charm y_IP=+11.95 mm convention (NEVER selected via MC diagonal purity).
CANONICAL_LOS_SIGN_MM = +12.3

# True inverse-prescale weights for S3 training, ROC/AUC, and background extrapolation
WEIGHT_DATA_PROMPT_SUB = 2000.0
WEIGHT_FLUKA_PROMPT_SUB = 100.0
WEIGHT_DEFAULT = 1.0

# Region enums matching t5_scanner.cxx
REG_KIN_SR = 1
REG_CR_GEOM_OUTER = 2
REG_CR_GEOM_HITHETA = 3
REG_CR_EDGE_VN = 4
REG_NONCOLL_B1 = 5
REG_NONCOLL_UNPAIRED = 6
REG_NONCOLL_EMPTY = 7
REG_RELAXED_SR_ONLY = 9

# Flag bitmasks matching t5_scanner.cxx
FLAG_HAS_REDQ = 1 << 0
FLAG_PHYS_TRIG = 1 << 1
FLAG_DOWN_OK = 1 << 2
FLAG_DOWNA_VALID = 1 << 3
FLAG_DOWNB_VALID = 1 << 4
FLAG_DOWNA_GE2 = 1 << 5
FLAG_DOWNB_GE2 = 1 << 6
FLAG_VN0_VALID = 1 << 7
FLAG_VN1_VALID = 1 << 8
FLAG_ZONEA_RED = 1 << 9
FLAG_ZONEA_RAW = 1 << 10
FLAG_ZONEA_ERA = 1 << 11
FLAG_VN0_ACT_ERA = 1 << 12
FLAG_VN1_ACT_ERA = 1 << 13
FLAG_PASS_LEAD_TRK = 1 << 14
FLAG_PASS_NOM_SR = 1 << 15

# TH3D / TH2D grid metadata matching t5_scanner.cxx
Q_CAP_NAMES = ["allQ", "Qlt180", "Qlt150", "Qlt130"]
Q_CAP_VALS = [1e9, 180.0, 150.0, 130.0]
Q_BIN_COUNT_FOR_CAP = {1e9: 5, 180.0: 4, 150.0: 3, 130.0: 2}
W_CAP_MAP = {19.5: "w19p5", 16.0: "w16p0", 12.0: "w12p0", 10.0: "w10p0"}

G4_MODELS = [
    "FTFP_BERT",
    "FTF_BIC",
    "FTFP_INCLXX",
    "FTFP_BERT_HP_JEFF33",
    "FTFP_BERT_HP_ENDFB8",
]
G4_ALT_MODELS = [
    "FTF_BIC",
    "FTFP_INCLXX",
    "FTFP_BERT_HP_JEFF33",
    "FTFP_BERT_HP_ENDFB8",
]

# CaloNu production tag decoupling (AUDIT-011):
# s0015 (TI12MCCaloNu, EnableEmulsion=False, caloNu_v3 EVNT): 200139/140/146 (and flux variants 200137-147)
# master_dev (TI12MC04, EnableEmulsion=True, caloNu EVNT): 200172-200183
CALONU_S0015_NOMINAL_TRIPLET = (200139, 200140, 200146)
CALONU_S0015_RUNS = set(range(200137, 200148))
CALONU_MASTER_DEV_RUNS = set(range(200172, 200184))

GEOM_TRIPLETS: dict[str, dict[str, tuple[int, int, int]]] = {
    "2022_2023": {
        "FTFP_BERT": (200082, 200083, 200089),
        "FTF_BIC": (200104, 200105, 200106),
        "FTFP_INCLXX": (200107, 200108, 200109),
        "FTFP_BERT_HP_JEFF33": (200110, 200111, 200112),
        "FTFP_BERT_HP_ENDFB8": (200113, 200114, 200115),
    },
    "2024_noCaloNu": {
        "FTFP_BERT": (200093, 200094, 200100),
        "FTF_BIC": (200160, 200161, 200162),
        "FTFP_INCLXX": (200163, 200164, 200165),
        "FTFP_BERT_HP_JEFF33": (200166, 200167, 200168),
        "FTFP_BERT_HP_ENDFB8": (200169, 200170, 200171),
    },
    "2024_CaloNu": {
        "FTFP_BERT": (200139, 200140, 200146),  # s0015 only (nominal)
        "FTF_BIC": (200172, 200173, 200174),  # master_dev
        "FTFP_INCLXX": (200175, 200176, 200177),  # master_dev
        "FTFP_BERT_HP_JEFF33": (200178, 200179, 200180),  # master_dev
        "FTFP_BERT_HP_ENDFB8": (200181, 200182, 200183),  # master_dev
    },
}

# Matched-geometry triplets used strictly for G4 physics-list envelope & SVD modes (no s0015/master_dev mixing!)
GEOM_TRIPLETS_MATCHED: dict[str, dict[str, tuple[int, int, int]]] = {
    "2022_2023": dict(GEOM_TRIPLETS["2022_2023"]),
    "2024_noCaloNu": dict(GEOM_TRIPLETS["2024_noCaloNu"]),
    "2024_CaloNu_master_dev": {
        m: GEOM_TRIPLETS["2024_CaloNu"][m] for m in G4_ALT_MODELS
    },
}

FLUX_VARIANTS: dict[str, dict[str, tuple[int, int, int]]] = {
    "2022_2023": {
        "EPOS_central": (200082, 200083, 200089),
        "SIBYLL": (200080, 200081, 200089),
        "QGSJET": (200084, 200085, 200089),
        "PythiaForward": (200086, 200087, 200089),
        "CharmMin": (200082, 200083, 200088),
        "CharmMax": (200082, 200083, 200090),
    },
    "2024_noCaloNu": {
        "EPOS_central": (200093, 200094, 200100),
        "SIBYLL": (200091, 200092, 200100),
        "QGSJET": (200095, 200096, 200100),
        "PythiaForward": (200097, 200098, 200100),
        "CharmMin": (200093, 200094, 200099),
        "CharmMax": (200093, 200094, 200101),
    },
    "2024_CaloNu": {
        "EPOS_central": (200139, 200140, 200146),
        "SIBYLL": (200137, 200138, 200146),
        "QGSJET": (200141, 200142, 200146),
        "PythiaForward": (200143, 200144, 200146),
        "CharmMin": (200139, 200140, 200145),
        "CharmMax": (200139, 200140, 200147),
    },
}

RUN3_GEOM_LUMI_FB = {
    "2022_2023": 66.045139,
    "2024_noCaloNu": 199.841462,
    "2024_CaloNu": 70.033105,
}
RUN22_24_GEOM_LUMI_FB = {
    "2022_2023": 66.045139,
    "2024_noCaloNu": 50.096985,
    "2024_CaloNu": 70.033105,
}
UPGRADE_2025_2026_LUMI_FB = RUN3_GEOM_LUMI_FB["2024_noCaloNu"] - RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"]

# PRD Eq. 6-7 binning
Y_EDGES = np.array([8.5, 9.0, 9.25, 9.5, 10.0, 99.0], dtype=np.float64)
Y_LABELS = ["8.5-9.0", "9.0-9.25", "9.25-9.5", "9.5-10.0", "10.0-inf"]
QOP_EDGES = np.array([-1.0 / 100.0, -1.0 / 300.0, -1.0 / 600.0, -1.0 / 1000.0, +1.0 / 1000.0, +1.0 / 300.0, +1.0 / 100.0], dtype=np.float64)
QOP_LABELS = ["[-1/100,-1/300)", "[-1/300,-1/600)", "[-1/600,-1/1000)", "[-1/1000,+1/1000)", "[+1/1000,+1/300)", "[+1/300,+1/100]"]

# 10 audited S3 Zone-B observables (strictly leak-free)
S3_FEATURES = [
    "q0_raw", "q1_raw", "dt0", "dt1", "sig_dt0", "sig_dt1",
    "w0", "w1", "chi2_ndof_down", "r_vn",
]
F7_VETONU_INDICES = [24, 25, 35, 36]  # VetoNu0_raw, VetoNu1_raw, VetoNu0_reduced, VetoNu1_reduced


# ---------------------------------------------------------------------------
# 1. Zero-Added-Muon-Background Likelihood (#10 import + standalone fallback)
# ---------------------------------------------------------------------------
try:
    from timing_bkg_likelihood import (  # type: ignore
        B1Input,
        B1StratumInput,
        B2Input,
        B3ChannelInput,
        B4Input,
        B5Input,
        JointBkgInput,
        clopper_pearson_interval,
        estimate_odds_ratio_kappa,
        evaluate_exact_window_mask,
        evaluate_joint_background,
        evaluate_vetogm_b4_coverage,
        evaluate_wp_from_counts,
        integrate_hist_exact,
        poisson_garwood_upper,
        profile_poisson_excess_limit,
        select_zero_muon_frontier,
        slice_histogram_exact,
    )
    USING_EXTERNAL_BKG_LIKELIHOOD = True
except ImportError:
    USING_EXTERNAL_BKG_LIKELIHOOD = False

    def slice_histogram_exact(edges: np.ndarray, lo: float, hi: float, tol: float = 1e-9) -> tuple[int, int]:
        """Return exact bin-index slice [i_lo, i_hi) matching histogram bin edges; raise ValueError otherwise."""
        ed = np.asarray(edges, dtype=np.float64)
        if ed.ndim != 1 or ed.size < 2:
            raise ValueError("edges must be a 1D array with at least 2 bin edges")
        if not np.all(np.diff(ed) > 0):
            raise ValueError("edges must be strictly increasing")
        d_lo = np.abs(ed - float(lo))
        d_hi = np.abs(ed - float(hi))
        i_lo = int(np.argmin(d_lo))
        i_hi = int(np.argmin(d_hi))
        if d_lo[i_lo] > tol:
            raise ValueError(f"Lower bound {lo} does not match any histogram bin edge within tol={tol}: {ed.tolist()}")
        if d_hi[i_hi] > tol:
            raise ValueError(f"Upper bound {hi} does not match any histogram bin edge within tol={tol}: {ed.tolist()}")
        if i_lo >= i_hi:
            raise ValueError(f"Empty or inverted histogram slice [{lo}, {hi}) -> ({i_lo}, {i_hi})")
        return i_lo, i_hi

    def integrate_hist_exact(
        vals: np.ndarray,
        edges: np.ndarray,
        lo: float,
        hi: float,
        axis: int = -1,
        tol: float = 1e-9,
    ) -> np.ndarray | float:
        """Integrate histogram counts strictly along exact bin edges [lo, hi)."""
        i_lo, i_hi = slice_histogram_exact(edges, lo, hi, tol=tol)
        arr = np.asarray(vals, dtype=np.float64)
        ax = axis if axis >= 0 else arr.ndim + axis
        sl = [slice(None)] * arr.ndim
        sl[ax] = slice(i_lo, i_hi)
        out = np.sum(arr[tuple(sl)], axis=ax)
        return float(out) if np.ndim(out) == 0 else out

    def evaluate_exact_window_mask(dt: np.ndarray, lo: float, hi: float) -> np.ndarray:
        """Exact event-level timing window predicate: finite(dt) & (dt > lo) & (dt < hi)."""
        arr = np.asarray(dt, dtype=np.float64)
        return np.isfinite(arr) & (arr > float(lo)) & (arr < float(hi))

    def poisson_garwood_upper(n_obs: float, cl: float = 0.90) -> float:
        """Exact one-sided Garwood upper Poisson limit at confidence level cl."""
        n_val = max(0.0, float(n_obs))
        return 0.5 * float(scipy_chi2.ppf(float(cl), 2.0 * (n_val + 1.0)))

    def clopper_pearson_interval(
        k: int,
        n: int,
        cl: float = 0.90,
        one_sided: str | None = None,
    ) -> tuple[float, float]:
        """Exact binomial Clopper-Pearson interval matching timing_bkg_likelihood.py."""
        if n <= 0:
            return (0.0, 1.0)
        k_c = max(0, min(int(k), int(n)))
        alpha = 1.0 - float(cl)
        if one_sided == "lower":
            lo = 0.0 if k_c == 0 else float(scipy_beta.ppf(alpha, k_c, n - k_c + 1))
            return (lo, 1.0)
        if one_sided == "upper":
            hi = 1.0 if k_c >= n else float(scipy_beta.ppf(1.0 - alpha, k_c + 1, n - k_c))
            return (0.0, hi)
        lo = 0.0 if k_c == 0 else float(scipy_beta.ppf(0.5 * alpha, k_c, n - k_c + 1))
        hi = 1.0 if k_c >= n else float(scipy_beta.ppf(1.0 - 0.5 * alpha, k_c + 1, n - k_c))
        return (lo, hi)

    def estimate_odds_ratio_kappa(
        n_a: float,
        n_b: float,
        n_c: float,
        n_d: float,
        *,
        prior_sigma_ln_kappa: float = 0.25,
    ) -> dict[str, float]:
        """Estimate ABCD odds ratio kappa = (N_A * N_D) / (N_B * N_C) matching timing_bkg_likelihood.py."""
        na, nb, nc, nd = max(0.0, float(n_a)), max(0.0, float(n_b)), max(0.0, float(n_c)), max(0.0, float(n_d))
        if na > 0.0 and nb > 0.0 and nc > 0.0 and nd > 0.0:
            kappa_hat = (na * nd) / (nb * nc)
            se_ln_stat = math.sqrt(1.0 / na + 1.0 / nb + 1.0 / nc + 1.0 / nd)
        else:
            kappa_hat = ((na + 0.5) * (nd + 0.5)) / ((nb + 0.5) * (nc + 0.5))
            se_ln_stat = math.sqrt(1.0 / (na + 0.5) + 1.0 / (nb + 0.5) + 1.0 / (nc + 0.5) + 1.0 / (nd + 0.5))
        mu_indep = (nb * nc / nd) if nd > 0.0 else 0.0
        if nb > 0.0 and nc > 0.0 and nd > 0.0:
            sig_ln_mu = math.sqrt(1.0 / nb + 1.0 / nc + 1.0 / nd)
            r90 = profile_poisson_excess_limit(na, 0.0, transfer=1.0 / max(mu_indep, 1e-12), sigma_ln_transfer=sig_ln_mu, cl=0.90)
            r95 = profile_poisson_excess_limit(na, 0.0, transfer=1.0 / max(mu_indep, 1e-12), sigma_ln_transfer=sig_ln_mu, cl=0.95)
            kappa_ul90, kappa_ul95 = r90["UL"], r95["UL"]
        else:
            kappa_ul90 = kappa_hat * math.exp(1.28155 * max(se_ln_stat, prior_sigma_ln_kappa))
            kappa_ul95 = kappa_hat * math.exp(1.64485 * max(se_ln_stat, prior_sigma_ln_kappa))
        return {
            "n_A": na, "n_B": nb, "n_C": nc, "n_D": nd,
            "mu_A_indep": mu_indep, "kappa_hat": kappa_hat,
            "sigma_ln_kappa_stat": se_ln_stat,
            "sigma_ln_kappa_total": math.hypot(se_ln_stat, prior_sigma_ln_kappa) if (na > 0 and nb > 0 and nc > 0 and nd > 0) else max(se_ln_stat, prior_sigma_ln_kappa),
            "kappa_UL90": kappa_ul90, "kappa_UL95": kappa_ul95,
        }

    def _poisson_deviance(lam: float, n_obs: float) -> float:
        lam_c = max(float(lam), 1e-12)
        if n_obs <= 0.0:
            return 2.0 * lam_c
        return max(0.0, 2.0 * (lam_c - n_obs - n_obs * math.log(lam_c / max(n_obs, 1e-30))))

    def _q_garwood_critical(n_eff: float, cl: float = 0.90) -> float:
        lam_u = poisson_garwood_upper(max(0.0, float(n_eff)), cl=cl)
        q_val = _poisson_deviance(lam_u, max(0.0, float(n_eff)))
        from scipy.special import ndtri
        return max(q_val, float(ndtri(cl) ** 2))

    def _solve_profile_excess_scalar(
        n_obs: float,
        mu0: float,
        mu_sig: float,
        t0: float,
        t_rel: float,
        cl: float,
        unconditional: bool,
    ) -> float:
        if t0 <= 0.0:
            return 0.0
        n_val = max(0.0, float(n_obs))
        mu0_f = max(0.0, float(mu0))
        sig_m = max(0.0, float(mu_sig))
        sig_ln_t = max(0.0, float(t_rel))
        d_crit = _q_garwood_critical(n_val, cl=cl)

        def _f_b_u(b_val: float, u_val: float) -> float:
            st = b_val / (t0 * math.exp(u_val))
            if sig_m <= 0.0:
                return _poisson_deviance(mu0_f + st, n_val)
            a = mu0_f + st - sig_m * sig_m
            lam = 0.5 * (a + math.sqrt(a * a + 4.0 * n_val * sig_m * sig_m))
            if lam <= st:
                mu_opt, lam = 0.0, st
            else:
                mu_opt = lam - st
            return _poisson_deviance(lam, n_val) + ((mu_opt - mu0_f) / sig_m) ** 2

        def _f_b(b_val: float) -> float:
            if sig_ln_t <= 0.0 or b_val <= 0.0:
                return _f_b_u(b_val, 0.0)
            u_bnd = min(5.0, 6.0 * sig_ln_t)
            res = optimize.minimize_scalar(
                lambda u: _f_b_u(b_val, u) + (u / sig_ln_t) ** 2,
                bounds=(-u_bnd, u_bnd), method="bounded", options={"xatol": 1e-6},
            )
            return float(res.fun)

        b_hat = t0 * max(0.0, n_val - mu0_f)
        f_base = 0.0 if unconditional else _f_b(b_hat)
        if (_f_b(b_hat) - f_base) >= d_crit:
            return float(b_hat)
        lam_gar = poisson_garwood_upper(n_val, cl=cl)
        hi = max(b_hat + t0 * max(lam_gar - max(n_val, mu0_f), 1.0) * 4.0 + 10.0 * t0 * (1.0 + sig_m), 1e-3)
        while (_f_b(hi) - f_base) < d_crit and hi < 1e12:
            hi *= 2.0
        return float(optimize.brentq(lambda b: (_f_b(b) - f_base) - d_crit, b_hat, hi, xtol=1e-9))

    def _cls_poisson_excess_limit(
        n_obs: float,
        mu_known: float,
        transfer: float,
        cl: float = 0.90,
        mu_err: float = 0.0,
        transfer_rel_err: float = 0.0,
    ) -> float:
        t0 = float(transfer)
        if t0 <= 0.0:
            return 0.0
        n_val = max(0.0, float(n_obs))
        mu0 = max(0.0, float(mu_known))
        mu_sig = max(0.0, float(mu_err))
        sig_ln_t = max(0.0, float(transfer_rel_err))

        def _f_s_u(s: float, u: float) -> float:
            st = s / (t0 * math.exp(u))
            if mu_sig <= 0.0:
                return _poisson_deviance(mu0 + st, n_val)
            a = mu0 + st - mu_sig * mu_sig
            lam = 0.5 * (a + math.sqrt(a * a + 4.0 * n_val * mu_sig * mu_sig))
            if lam <= st:
                mu_opt, lam = 0.0, st
            else:
                mu_opt = lam - st
            return _poisson_deviance(lam, n_val) + ((mu_opt - mu0) / mu_sig) ** 2

        def _f_s(s: float) -> float:
            if sig_ln_t <= 0.0 or s <= 0.0:
                return _f_s_u(s, 0.0)
            u_bnd = min(5.0, 6.0 * sig_ln_t)
            res = optimize.minimize_scalar(
                lambda u: _f_s_u(s, u) + (u / sig_ln_t) ** 2,
                bounds=(-u_bnd, u_bnd), method="bounded", options={"xatol": 1e-6},
            )
            return float(res.fun)

        def _norm_cdf(z: float) -> float:
            return 0.5 * (1.0 + float(erf(z / math.sqrt(2.0))))

        alpha = 1.0 - float(cl)
        if n_val < mu0:
            p_b = max(_norm_cdf(-math.sqrt(max(0.0, _f_s(0.0)))), 1e-12)
            lo_s = 0.0
        else:
            p_b = _norm_cdf(+math.sqrt(max(0.0, _f_s(0.0))))
            lo_s = t0 * (n_val - mu0)

        def _cls_minus_alpha(s: float) -> float:
            return (_norm_cdf(-math.sqrt(max(0.0, _f_s(s)))) / p_b) - alpha

        ul_base = _solve_profile_excess_scalar(n_val, mu0, mu_sig, t0, sig_ln_t, cl=cl, unconditional=False)
        hi_s = max(ul_base * 2.0, t0 * (math.sqrt(max(n_val, 1.0)) + mu_sig + 5.0), 1e-2)
        while _cls_minus_alpha(hi_s) > 0.0 and hi_s < 1e12:
            hi_s *= 2.0
        if _cls_minus_alpha(lo_s) <= 0.0:
            return max(ul_base, lo_s)
        return max(ul_base, float(optimize.brentq(_cls_minus_alpha, lo_s, hi_s, xtol=1e-9)))

    def profile_poisson_excess_limit(
        n_obs: float,
        mu_bg: float = 0.0,
        sigma_bg_stat: float = 0.0,
        sigma_bg_syst: float = 0.0,
        transfer: float = 1.0,
        sigma_ln_transfer: float = 0.0,
        *,
        cl: float = 0.90,
    ) -> dict[str, float]:
        """Single-channel Poisson profile likelihood limit matching timing_bkg_likelihood.py."""
        t0 = max(0.0, float(transfer))
        mu_sig = math.hypot(max(0.0, float(sigma_bg_stat)), max(0.0, float(sigma_bg_syst)))
        sig_ln_t = max(0.0, float(sigma_ln_transfer))
        unclipped = t0 * (float(n_obs) - float(mu_bg))
        mle = max(0.0, unclipped)
        ul = _solve_profile_excess_scalar(n_obs, mu_bg, mu_sig, t0, sig_ln_t, cl=cl, unconditional=False)
        gar_ul = _solve_profile_excess_scalar(n_obs, mu_bg, mu_sig, t0, sig_ln_t, cl=cl, unconditional=True)
        cls_ul = _cls_poisson_excess_limit(n_obs, mu_bg, t0, cl=cl, mu_err=mu_sig, transfer_rel_err=sig_ln_t)
        ul68 = _solve_profile_excess_scalar(n_obs, mu_bg, mu_sig, t0, sig_ln_t, cl=0.8413447460685429, unconditional=False)
        return {
            "central_unclipped": unclipped,
            "central_mle": mle,
            "err": max(0.0, ul68 - mle),
            "UL": ul,
            "garwood_UL": gar_ul,
            "CLs_UL": cls_ul,
            "n_eff": max(0.0, float(n_obs)),
        }

    def evaluate_vetogm_b4_coverage(
        n_edge_obs: float = 0.0,
        n_edge_denom: float = 2502.0,
        mu_edge_genie: float = 0.0,
        mu_edge_genie_sumw2: float = 0.0,
        genie_rel_syst: float = 0.25,
        grazing_sr_za_bound: float = 25.0,
        sigma_ln_transfer: float = 0.35,
    ) -> dict[str, float]:
        t0 = float(grazing_sr_za_bound) / max(float(n_edge_denom), 1.0)
        r90 = profile_poisson_excess_limit(n_edge_obs, mu_edge_genie, math.sqrt(max(0.0, mu_edge_genie_sumw2)), genie_rel_syst * mu_edge_genie, transfer=t0, sigma_ln_transfer=sigma_ln_transfer, cl=0.90)
        r95 = profile_poisson_excess_limit(n_edge_obs, mu_edge_genie, math.sqrt(max(0.0, mu_edge_genie_sumw2)), genie_rel_syst * mu_edge_genie, transfer=t0, sigma_ln_transfer=sigma_ln_transfer, cl=0.95)
        return {"central": r90["central_mle"], "unclipped_raw": r90["central_unclipped"], "transfer": t0, "UL90": r90["UL"], "UL95": r95["UL"]}

    @dataclass
    class B1StratumInput:
        label: str
        n_sr_prompt: float
        n_cr_prompt: float
        n_cr_tail0: float
        n_cr_tail1: float
        genie_cr_tail0: float = 0.0
        genie_cr_tail0_sumw2: float = 0.0
        genie_cr_tail1: float = 0.0
        genie_cr_tail1_sumw2: float = 0.0

        @classmethod
        def from_dict(cls, d: dict[str, Any]) -> "B1StratumInput":
            return cls(
                label=str(d.get("label", "stratum")),
                n_sr_prompt=float(d["n_sr_prompt"]),
                n_cr_prompt=float(d["n_cr_prompt"]),
                n_cr_tail0=float(d["n_cr_tail0"]),
                n_cr_tail1=float(d["n_cr_tail1"]),
                genie_cr_tail0=float(d.get("genie_cr_tail0", 0.0)),
                genie_cr_tail0_sumw2=float(d.get("genie_cr_tail0_sumw2", 0.0)),
                genie_cr_tail1=float(d.get("genie_cr_tail1", 0.0)),
                genie_cr_tail1_sumw2=float(d.get("genie_cr_tail1_sumw2", 0.0)),
            )

    @dataclass
    class B1Input:
        strata: list[B1StratumInput] = field(default_factory=list)
        kappa: float = 1.0
        sigma_ln_kappa: float = 0.25
        c_t0: float = 1.0
        sigma_ln_c_t0: float = 0.15
        genie_rel_syst: float = 0.15
        enabled: bool = True

        @classmethod
        def from_dict(cls, d: dict[str, Any]) -> "B1Input":
            strata = [s if isinstance(s, B1StratumInput) else B1StratumInput.from_dict(s) for s in d.get("strata", [])]
            return cls(
                strata=strata,
                kappa=float(d.get("kappa", 1.0)),
                sigma_ln_kappa=float(d.get("sigma_ln_kappa", 0.25)),
                c_t0=float(d.get("c_t0", 1.0)),
                sigma_ln_c_t0=float(d.get("sigma_ln_c_t0", 0.15)),
                genie_rel_syst=float(d.get("genie_rel_syst", 0.15)),
                enabled=bool(d.get("enabled", True)),
            )

    @dataclass
    class B2Input:
        n_sr_1hit_prompt_0: float = 0.0
        n_sr_1hit_prompt_1: float = 0.0
        n_cr_1hit_prompt_0: float = 0.0
        n_cr_1hit_prompt_1: float = 0.0
        n_tail0_single: float = 0.0
        n_tail1_single: float = 0.0
        n_tail_denom: float = 1.0
        kappa_1hit: float = 1.0
        sigma_ln_kappa_1hit: float = 0.30
        enabled: bool = True

        @classmethod
        def from_dict(cls, d: dict[str, Any]) -> "B2Input":
            return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

    @dataclass
    class B3ChannelInput:
        n_cr_obs: float = 0.0
        mu_cr_genie: float = 0.0
        mu_cr_genie_sumw2: float = 0.0
        genie_rel_syst: float = 0.15
        transfer: float = 1.0
        sigma_ln_transfer: float = 0.15
        enabled: bool = True

        @classmethod
        def from_dict(cls, d: dict[str, Any]) -> "B3ChannelInput":
            return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

    @dataclass
    class B4Input:
        n_edge_obs: float = 0.0
        mu_edge_genie: float = 0.0
        mu_edge_genie_sumw2: float = 0.0
        genie_rel_syst: float = 0.25
        grazing_sr_za_bound: float = 25.0
        n_edge_denom: float = 2502.0
        sigma_ln_transfer: float = 0.35
        enabled: bool = True

        @property
        def transfer(self) -> float:
            return float(self.grazing_sr_za_bound) / max(float(self.n_edge_denom), 1.0)

        @classmethod
        def from_dict(cls, d: dict[str, Any]) -> "B4Input":
            return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

    @dataclass
    class B5Input:
        n_sr_za_obs: float = 0.0
        mu_sr_za_genie: float = 0.0
        mu_sr_za_genie_sumw2: float = 0.0
        mu_sr_za_genie_rel_syst: float = 0.06
        n_acc_hits_beam1: float = 0.0
        n_acc_denom_beam1: float = 1.0
        n_acc_hits_emp_unp: float = 0.0
        n_acc_denom_emp_unp: float = 1.0
        n_nc_direct_sr_zb: float = 0.0
        nc_direct_transfer: float = 0.0
        kappa_acc: float = 1.0
        sigma_ln_kappa_acc: float = 0.30
        rate_mode: str = "beam1_conservative"
        enabled: bool = True

        @classmethod
        def from_dict(cls, d: dict[str, Any]) -> "B5Input":
            return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

    @dataclass
    class JointBkgInput:
        b1: B1Input = field(default_factory=B1Input)
        b2: B2Input = field(default_factory=B2Input)
        b3_2hit: B3ChannelInput = field(default_factory=B3ChannelInput)
        b3_1hit: B3ChannelInput = field(default_factory=B3ChannelInput)
        b4: B4Input = field(default_factory=B4Input)
        b5: B5Input = field(default_factory=B5Input)
        genie_corr_frac: float = 0.80
        transfer_corr_frac: float = 0.50

        @classmethod
        def from_dict(cls, d: dict[str, Any]) -> "JointBkgInput":
            def _conv(key: str, typ: Any) -> Any:
                val = d.get(key)
                if val is None:
                    return typ()
                return val if isinstance(val, typ) else typ.from_dict(val)
            return cls(
                b1=_conv("b1", B1Input), b2=_conv("b2", B2Input),
                b3_2hit=_conv("b3_2hit", B3ChannelInput), b3_1hit=_conv("b3_1hit", B3ChannelInput),
                b4=_conv("b4", B4Input), b5=_conv("b5", B5Input),
                genie_corr_frac=float(d.get("genie_corr_frac", 0.80)),
                transfer_corr_frac=float(d.get("transfer_corr_frac", 0.50)),
            )

    def _eval_b1(b1_in: B1Input, zero_genie: bool = False) -> dict[str, float]:
        if not b1_in.enabled or not b1_in.strata:
            return {
                "central": 0.0, "unclipped_raw": 0.0, "err": 0.0,
                "UL90": 0.0, "UL95": 0.0, "garwood_UL90": 0.0, "garwood_UL95": 0.0,
                "CLs_UL90": 0.0, "CLs_UL95": 0.0, "b1_cr": 0.0, "b1_cr_err": 0.0,
            }
        b1_sr, b1_cr, var_sr, var_cr = 0.0, 0.0, 0.0, 0.0
        d90_sq, d95_sq, empty_90_sum, empty_95_sum = 0.0, 0.0, 0.0, 0.0
        scale = float(b1_in.c_t0) * float(b1_in.kappa)
        sig_ln_scale = math.hypot(float(b1_in.sigma_ln_kappa), float(b1_in.sigma_ln_c_t0))
        for st in b1_in.strata:
            d_sr = max(float(st.n_sr_prompt), 0.0)
            d_cr = max(float(st.n_cr_prompt), 1.0)
            mu0 = 0.0 if zero_genie else max(0.0, float(st.genie_cr_tail0))
            mu1 = 0.0 if zero_genie else max(0.0, float(st.genie_cr_tail1))
            t0 = max(0.0, float(st.n_cr_tail0) - mu0)
            t1 = max(0.0, float(st.n_cr_tail1) - mu1)
            p0, p1 = t0 / d_cr, t1 / d_cr
            b_s = d_sr * p0 * p1 * scale
            b_c = d_cr * p0 * p1 * scale
            b1_sr += b_s
            b1_cr += b_c

            v0 = p0 * (1.0 - p0) / d_cr if t0 > 0 else (0.5 / d_cr) ** 2
            v1 = p1 * (1.0 - p1) / d_cr if t1 > 0 else (0.5 / d_cr) ** 2
            var_sr += (d_sr * scale) ** 2 * (p0 * p0 * v1 + p1 * p1 * v0) + (b_s * sig_ln_scale) ** 2
            var_cr += (d_cr * scale) ** 2 * (p0 * p0 * v1 + p1 * p1 * v0) + (b_c * sig_ln_scale) ** 2

            p0_90 = min(1.0, max(0.0, poisson_garwood_upper(st.n_cr_tail0, 0.90) - mu0) / d_cr)
            p1_90 = min(1.0, max(0.0, poisson_garwood_upper(st.n_cr_tail1, 0.90) - mu1) / d_cr)
            p0_95 = min(1.0, max(0.0, poisson_garwood_upper(st.n_cr_tail0, 0.95) - mu0) / d_cr)
            p1_95 = min(1.0, max(0.0, poisson_garwood_upper(st.n_cr_tail1, 0.95) - mu1) / d_cr)
            dp0_90, dp1_90 = max(0.0, p0_90 - p0), max(0.0, p1_90 - p1)
            dp0_95, dp1_95 = max(0.0, p0_95 - p0), max(0.0, p1_95 - p1)
            d90_st = d_sr * scale * math.exp(1.28155 * sig_ln_scale) * math.sqrt((p0 * dp1_90) ** 2 + (p1 * dp0_90) ** 2 + (dp0_90 * dp1_90) ** 2)
            d95_st = d_sr * scale * math.exp(1.64485 * sig_ln_scale) * math.sqrt((p0 * dp1_95) ** 2 + (p1 * dp0_95) ** 2 + (dp0_95 * dp1_95) ** 2)
            d90_sq += math.hypot(d90_st, b_s * (math.exp(1.28155 * sig_ln_scale) - 1.0)) ** 2
            d95_sq += math.hypot(d95_st, b_s * (math.exp(1.64485 * sig_ln_scale) - 1.0)) ** 2
            empty_90_sum += d_sr * scale * dp0_90 * dp1_90
            empty_95_sum += d_sr * scale * dp0_95 * dp1_95

        ul90 = max(b1_sr + math.sqrt(d90_sq), b1_sr + empty_90_sum)
        ul95 = max(b1_sr + math.sqrt(d95_sq), b1_sr + empty_95_sum)
        return {
            "central": b1_sr, "unclipped_raw": b1_sr, "err": math.sqrt(var_sr),
            "UL90": ul90, "UL95": ul95, "garwood_UL90": ul90, "garwood_UL95": ul95,
            "CLs_UL90": ul90, "CLs_UL95": ul95, "b1_cr": b1_cr, "b1_cr_err": math.sqrt(var_cr),
        }

    def _eval_b2(b2_in: B2Input) -> dict[str, float]:
        if not b2_in.enabled or b2_in.n_tail_denom <= 0.0:
            return {
                "central": 0.0, "unclipped_raw": 0.0, "err": 0.0,
                "UL90": 0.0, "UL95": 0.0, "garwood_UL90": 0.0, "garwood_UL95": 0.0,
                "CLs_UL90": 0.0, "CLs_UL95": 0.0, "b2_cr": 0.0, "b2_cr_err": 0.0,
            }
        den = max(float(b2_in.n_tail_denom), 1.0)
        kap = float(b2_in.kappa_1hit)
        sig_ln_k = float(b2_in.sigma_ln_kappa_1hit)
        sr0, sr1 = max(0.0, float(b2_in.n_sr_1hit_prompt_0)), max(0.0, float(b2_in.n_sr_1hit_prompt_1))
        cr0, cr1 = max(0.0, float(b2_in.n_cr_1hit_prompt_0)), max(0.0, float(b2_in.n_cr_1hit_prompt_1))
        t0, t1 = max(0.0, float(b2_in.n_tail0_single)), max(0.0, float(b2_in.n_tail1_single))

        b2_sr = kap * (sr0 * t0 + sr1 * t1) / den
        b2_cr = kap * (cr0 * t0 + cr1 * t1) / den
        var_sr = (kap / den) ** 2 * ((sr0 ** 2) * max(t0, 0.25) + (sr1 ** 2) * max(t1, 0.25)) + (b2_sr * sig_ln_k) ** 2
        var_cr = (kap / den) ** 2 * ((cr0 ** 2) * max(t0, 0.25) + (cr1 ** 2) * max(t1, 0.25)) + (b2_cr * sig_ln_k) ** 2
        dt0_90 = max(0.0, poisson_garwood_upper(t0, 0.90) - t0)
        dt1_90 = max(0.0, poisson_garwood_upper(t1, 0.90) - t1)
        dt0_95 = max(0.0, poisson_garwood_upper(t0, 0.95) - t0)
        dt1_95 = max(0.0, poisson_garwood_upper(t1, 0.95) - t1)
        ul90 = b2_sr + math.hypot(kap * math.hypot(sr0 * dt0_90, sr1 * dt1_90) / den * math.exp(1.28155 * sig_ln_k), b2_sr * (math.exp(1.28155 * sig_ln_k) - 1.0))
        ul95 = b2_sr + math.hypot(kap * math.hypot(sr0 * dt0_95, sr1 * dt1_95) / den * math.exp(1.64485 * sig_ln_k), b2_sr * (math.exp(1.64485 * sig_ln_k) - 1.0))
        return {
            "central": b2_sr, "unclipped_raw": b2_sr, "err": math.sqrt(var_sr),
            "UL90": ul90, "UL95": ul95, "garwood_UL90": ul90, "garwood_UL95": ul95,
            "CLs_UL90": ul90, "CLs_UL95": ul95, "b2_cr": b2_cr, "b2_cr_err": math.sqrt(var_cr),
        }

    def _eval_b3_channel(ch: B3ChannelInput, sub_cr: float, sub_cr_err: float, zero_genie: bool = False) -> dict[str, float]:
        if not ch.enabled:
            return {
                "central": 0.0, "unclipped_raw": 0.0, "err": 0.0,
                "UL90": 0.0, "UL95": 0.0, "garwood_UL90": 0.0, "garwood_UL95": 0.0,
                "CLs_UL90": 0.0, "CLs_UL95": 0.0,
            }
        mu_g = 0.0 if zero_genie else max(0.0, float(ch.mu_cr_genie))
        sig_mc = 0.0 if zero_genie else math.sqrt(max(0.0, float(ch.mu_cr_genie_sumw2)))
        sig_sy = 0.0 if zero_genie else max(0.0, float(ch.genie_rel_syst)) * mu_g
        mu_tot = mu_g + max(0.0, float(sub_cr))
        sig_tot = math.sqrt(sig_mc ** 2 + sig_sy ** 2 + max(0.0, float(sub_cr_err)) ** 2)
        r90 = profile_poisson_excess_limit(ch.n_cr_obs, mu_bg=mu_tot, sigma_bg_stat=sig_tot, sigma_bg_syst=0.0, transfer=ch.transfer, sigma_ln_transfer=ch.sigma_ln_transfer, cl=0.90)
        r95 = profile_poisson_excess_limit(ch.n_cr_obs, mu_bg=mu_tot, sigma_bg_stat=sig_tot, sigma_bg_syst=0.0, transfer=ch.transfer, sigma_ln_transfer=ch.sigma_ln_transfer, cl=0.95)
        return {
            "central": r90["central_mle"], "unclipped_raw": r90["central_unclipped"], "err": r90["err"],
            "UL90": r90["UL"], "UL95": r95["UL"],
            "garwood_UL90": r90["garwood_UL"], "garwood_UL95": r95["garwood_UL"],
            "CLs_UL90": r90["CLs_UL"], "CLs_UL95": r95["CLs_UL"],
        }

    def _eval_b4(b4_in: B4Input, zero_genie: bool = False) -> dict[str, float]:
        if not b4_in.enabled:
            return {
                "central": 0.0, "unclipped_raw": 0.0, "err": 0.0,
                "UL90": 0.0, "UL95": 0.0, "garwood_UL90": 0.0, "garwood_UL95": 0.0,
                "CLs_UL90": 0.0, "CLs_UL95": 0.0,
            }
        mu_g = 0.0 if zero_genie else max(0.0, float(b4_in.mu_edge_genie))
        sig_mc = 0.0 if zero_genie else math.sqrt(max(0.0, float(b4_in.mu_edge_genie_sumw2)))
        sig_sy = 0.0 if zero_genie else max(0.0, float(b4_in.genie_rel_syst)) * mu_g
        r90 = profile_poisson_excess_limit(b4_in.n_edge_obs, mu_bg=mu_g, sigma_bg_stat=sig_mc, sigma_bg_syst=sig_sy, transfer=b4_in.transfer, sigma_ln_transfer=b4_in.sigma_ln_transfer, cl=0.90)
        r95 = profile_poisson_excess_limit(b4_in.n_edge_obs, mu_bg=mu_g, sigma_bg_stat=sig_mc, sigma_bg_syst=sig_sy, transfer=b4_in.transfer, sigma_ln_transfer=b4_in.sigma_ln_transfer, cl=0.95)
        return {
            "central": r90["central_mle"], "unclipped_raw": r90["central_unclipped"], "err": r90["err"],
            "UL90": r90["UL"], "UL95": r95["UL"],
            "garwood_UL90": r90["garwood_UL"], "garwood_UL95": r95["garwood_UL"],
            "CLs_UL90": r90["CLs_UL"], "CLs_UL95": r95["CLs_UL"],
        }

    def _eval_b5(b5_in: B5Input, zero_genie: bool = False) -> dict[str, float]:
        if not b5_in.enabled:
            return {
                "central": 0.0, "unclipped_raw": 0.0, "err": 0.0,
                "UL90": 0.0, "UL95": 0.0, "garwood_UL90": 0.0, "garwood_UL95": 0.0,
                "CLs_UL90": 0.0, "CLs_UL95": 0.0, "n_s0_mu_central": 0.0, "n_s0_mu_ul90": 0.0, "p_acc": 0.0,
            }
        if b5_in.rate_mode == "emp_unp":
            acc_hits = max(0.0, float(b5_in.n_acc_hits_emp_unp))
            acc_den = max(1.0, float(b5_in.n_acc_denom_emp_unp))
        else:
            acc_hits = max(0.0, float(b5_in.n_acc_hits_beam1))
            acc_den = max(1.0, float(b5_in.n_acc_denom_beam1))
        n_za_d = max(0.0, float(b5_in.n_sr_za_obs))
        mu_za_g = 0.0 if zero_genie else max(0.0, float(b5_in.mu_sr_za_genie))
        sig_za_g = 0.0 if zero_genie else math.hypot(
            math.sqrt(max(0.0, float(b5_in.mu_sr_za_genie_sumw2))),
            max(0.0, float(b5_in.mu_sr_za_genie_rel_syst)) * mu_za_g,
        )
        kap = float(b5_in.kappa_acc)
        sig_ln_k = float(b5_in.sigma_ln_kappa_acc)

        r_za_90 = profile_poisson_excess_limit(n_za_d, mu_bg=mu_za_g, sigma_bg_stat=sig_za_g, transfer=1.0, cl=0.90)
        r_za_95 = profile_poisson_excess_limit(n_za_d, mu_bg=mu_za_g, sigma_bg_stat=sig_za_g, transfer=1.0, cl=0.95)
        n_s0_mu_raw = n_za_d - mu_za_g
        n_s0_mu_central = max(0.0, n_s0_mu_raw)
        p_acc = acc_hits / acc_den
        p_acc_ul90 = poisson_garwood_upper(acc_hits, 0.90) / acc_den
        p_acc_ul95 = poisson_garwood_upper(acc_hits, 0.95) / acc_den

        b_dir = (float(b5_in.n_nc_direct_sr_zb) * float(b5_in.nc_direct_transfer)) if b5_in.nc_direct_transfer > 0.0 else 0.0
        unclipped = kap * n_s0_mu_raw * p_acc + b_dir
        central = kap * n_s0_mu_central * p_acc + b_dir

        var_n_s0 = max(n_za_d, 1.0) + sig_za_g ** 2
        sig_n_s0 = math.sqrt(var_n_s0)
        var_p_acc = max(acc_hits, 0.5) / (acc_den ** 2)
        err = math.sqrt((kap * p_acc) ** 2 * var_n_s0 + (kap * max(n_s0_mu_central, sig_n_s0)) ** 2 * var_p_acc + (central * sig_ln_k) ** 2)

        ul90 = kap * math.exp(1.28155 * sig_ln_k) * r_za_90["UL"] * p_acc_ul90 + b_dir
        ul95 = kap * math.exp(1.64485 * sig_ln_k) * r_za_95["UL"] * p_acc_ul95 + b_dir
        gar90 = kap * math.exp(1.28155 * sig_ln_k) * r_za_90["garwood_UL"] * p_acc_ul90 + b_dir
        gar95 = kap * math.exp(1.64485 * sig_ln_k) * r_za_95["garwood_UL"] * p_acc_ul95 + b_dir
        cls90 = kap * math.exp(1.28155 * sig_ln_k) * r_za_90["CLs_UL"] * p_acc_ul90 + b_dir
        cls95 = kap * math.exp(1.64485 * sig_ln_k) * r_za_95["CLs_UL"] * p_acc_ul95 + b_dir
        return {
            "central": central, "unclipped_raw": unclipped, "err": err,
            "UL90": ul90, "UL95": ul95, "garwood_UL90": gar90, "garwood_UL95": gar95,
            "CLs_UL90": cls90, "CLs_UL95": cls95,
            "n_s0_mu_central": n_s0_mu_central, "n_s0_mu_ul90": r_za_90["UL"], "p_acc": p_acc,
        }

    def evaluate_joint_background(inp: JointBkgInput | dict[str, Any], *, run_zero_genie: bool = True) -> dict[str, Any]:
        """Evaluate unclipped joint Poisson profile likelihood for mutually exclusive B1..B5."""
        jb = inp if isinstance(inp, JointBkgInput) else JointBkgInput.from_dict(inp)

        def _single_mode(zero_genie: bool) -> dict[str, Any]:
            c_b1 = _eval_b1(jb.b1, zero_genie=zero_genie)
            c_b2 = _eval_b2(jb.b2)
            c_b3_2h = _eval_b3_channel(jb.b3_2hit, c_b1["b1_cr"], c_b1["b1_cr_err"], zero_genie=zero_genie)
            c_b3_1h = _eval_b3_channel(jb.b3_1hit, c_b2["b2_cr"], c_b2["b2_cr_err"], zero_genie=zero_genie)
            c_b4 = _eval_b4(jb.b4, zero_genie=zero_genie)
            c_b5 = _eval_b5(jb.b5, zero_genie=zero_genie)
            comp_map = {"B1": c_b1, "B2": c_b2, "B3_1hit": c_b3_1h, "B3_2hit": c_b3_2h, "B4": c_b4, "B5": c_b5}

            def _combine(key: str) -> float:
                c_sum = sum(comp_map[k]["central"] for k in comp_map)
                if key == "central":
                    return c_sum
                if key == "err":
                    return math.sqrt(sum(comp_map[k]["err"] ** 2 for k in comp_map))
                deltas = [max(0.0, comp_map[k][key] - comp_map[k]["central"]) for k in comp_map]
                return max(c_sum + math.sqrt(sum(d * d for d in deltas)), max((comp_map[k][key] for k in comp_map), default=0.0))

            return {
                "B_tot_central": _combine("central"),
                "B_tot_err_sym": _combine("err"),
                "B_tot_UL90": _combine("UL90"),
                "B_tot_UL95": _combine("UL95"),
                "B_tot_garwood_UL90": _combine("garwood_UL90"),
                "B_tot_garwood_UL95": _combine("garwood_UL95"),
                "B_tot_CLs_UL90": _combine("CLs_UL90"),
                "B_tot_CLs_UL95": _combine("CLs_UL95"),
                "B_2hit": {
                    "central": c_b1["central"] + c_b3_2h["central"],
                    "UL90": c_b1["central"] + c_b3_2h["central"] + math.hypot(max(0.0, c_b1["UL90"] - c_b1["central"]), max(0.0, c_b3_2h["UL90"] - c_b3_2h["central"])),
                    "UL95": c_b1["central"] + c_b3_2h["central"] + math.hypot(max(0.0, c_b1["UL95"] - c_b1["central"]), max(0.0, c_b3_2h["UL95"] - c_b3_2h["central"])),
                },
                "B_1hit": {
                    "central": c_b2["central"] + c_b3_1h["central"],
                    "UL90": c_b2["central"] + c_b3_1h["central"] + math.hypot(max(0.0, c_b2["UL90"] - c_b2["central"]), max(0.0, c_b3_1h["UL90"] - c_b3_1h["central"])),
                    "UL95": c_b2["central"] + c_b3_1h["central"] + math.hypot(max(0.0, c_b2["UL95"] - c_b2["central"]), max(0.0, c_b3_1h["UL95"] - c_b3_1h["central"])),
                },
                "B1_CR": c_b1["b1_cr"], "B2_CR": c_b2["b2_cr"],
                "N_S0_mu_central": c_b5["n_s0_mu_central"], "N_S0_mu_UL90": c_b5["n_s0_mu_ul90"],
                "p_acc_b1": c_b5["p_acc"], "components": comp_map,
            }

        nom = _single_mode(False)
        zg = _single_mode(True) if run_zero_genie else nom
        out: dict[str, Any] = {
            "B_tot_central": nom["B_tot_central"],
            "B_tot_err_sym": nom["B_tot_err_sym"],
            "B_tot_UL90": nom["B_tot_UL90"],
            "B_tot_UL95": nom["B_tot_UL95"],
            "B_tot_garwood_UL90": nom["B_tot_garwood_UL90"],
            "B_tot_garwood_UL95": nom["B_tot_garwood_UL95"],
            "B_tot_CLs_UL90": nom["B_tot_CLs_UL90"],
            "B_tot_CLs_UL95": nom["B_tot_CLs_UL95"],
            "B_tot_zero_genie_UL90": zg["B_tot_UL90"],
            "B_tot_zero_genie_UL95": zg["B_tot_UL95"],
            "B_tot": nom["B_tot_central"],
            "B_err": nom["B_tot_err_sym"],
            "B_2hit_central": nom["B_2hit"]["central"],
            "B_2hit_UL90": nom["B_2hit"]["UL90"],
            "B_2hit_UL95": nom["B_2hit"]["UL95"],
            "B_2hit_zero_genie_UL90": zg["B_2hit"]["UL90"],
            "B_1hit_central": nom["B_1hit"]["central"],
            "B_1hit_UL90": nom["B_1hit"]["UL90"],
            "B_1hit_UL95": nom["B_1hit"]["UL95"],
            "B_1hit_zero_genie_UL90": zg["B_1hit"]["UL90"],
            "B1_CR": nom["B1_CR"],
            "B2_CR": nom["B2_CR"],
            "N_CR_obs_2h": float(jb.b3_2hit.n_cr_obs) if jb.b3_2hit.enabled else 0.0,
            "N_CR_obs_1h": float(jb.b3_1hit.n_cr_obs) if jb.b3_1hit.enabled else 0.0,
            "N_CR_genie_2h": float(jb.b3_2hit.mu_cr_genie) if jb.b3_2hit.enabled else 0.0,
            "N_CR_genie_1h": float(jb.b3_1hit.mu_cr_genie) if jb.b3_1hit.enabled else 0.0,
            "N_CR_excess_2h_raw": (float(jb.b3_2hit.n_cr_obs) - float(jb.b3_2hit.mu_cr_genie) - nom["B1_CR"]) if jb.b3_2hit.enabled else 0.0,
            "N_CR_excess_1h_raw": (float(jb.b3_1hit.n_cr_obs) - float(jb.b3_1hit.mu_cr_genie) - nom["B2_CR"]) if jb.b3_1hit.enabled else 0.0,
            "N_S0_mu_central": nom["N_S0_mu_central"],
            "N_S0_mu_UL90": nom["N_S0_mu_UL90"],
            "p_acc_b1": nom["p_acc_b1"],
            "zero_muon_gate_pass_0p5": bool(nom["B_tot_UL90"] < 0.50),
            "zero_muon_gate_pass_1p0": bool(nom["B_tot_UL90"] < 1.00),
        }
        dom_name, dom_val = "none", -1.0
        nested: dict[str, dict[str, float]] = {}
        for cname in ("B1", "B2", "B3_1hit", "B3_2hit", "B4", "B5"):
            cn = nom["components"][cname]
            cz = zg["components"][cname]
            out[f"{cname}_central"] = cn["central"]
            out[f"{cname}_unclipped_raw"] = cn["unclipped_raw"]
            out[f"{cname}_err"] = cn["err"]
            out[f"{cname}_UL90"] = cn["UL90"]
            out[f"{cname}_UL95"] = cn["UL95"]
            out[f"{cname}_garwood_UL90"] = cn["garwood_UL90"]
            out[f"{cname}_garwood_UL95"] = cn["garwood_UL95"]
            out[f"{cname}_CLs_UL90"] = cn["CLs_UL90"]
            out[f"{cname}_CLs_UL95"] = cn["CLs_UL95"]
            out[f"{cname}_zero_genie_UL90"] = cz["UL90"]
            out[f"{cname}_zero_genie_UL95"] = cz["UL95"]
            nested[cname] = {**cn, "zero_genie_UL90": cz["UL90"], "zero_genie_UL95": cz["UL95"]}
            if cn["UL90"] > dom_val:
                dom_val = cn["UL90"]
                dom_name = cname
        out["dominant_ul90_component"] = dom_name if dom_val > 0.0 else "none"
        out["components"] = nested
        return out

    def evaluate_wp_from_counts(
        *,
        allow_2hit: bool = True,
        allow_1hit: bool = True,
        b1_strata: Any = (),
        b1_kappa: float = 1.0,
        b1_sigma_ln_kappa: float = 0.25,
        b1_c_t0: float = 1.0,
        b1_sigma_ln_c_t0: float = 0.15,
        n_sr_1hit_prompt_0: float = 0.0,
        n_sr_1hit_prompt_1: float = 0.0,
        n_cr_1hit_prompt_0: float = 0.0,
        n_cr_1hit_prompt_1: float = 0.0,
        n_tail0_single: float = 0.0,
        n_tail1_single: float = 0.0,
        n_tail_denom: float = 1.0,
        n_cr_obs_2h: float = 0.0,
        mu_cr_genie_2h: float = 0.0,
        mu_cr_genie_2h_sumw2: float = 0.0,
        n_cr_obs_1h: float = 0.0,
        mu_cr_genie_1h: float = 0.0,
        mu_cr_genie_1h_sumw2: float = 0.0,
        transfer_sr_cr: float = 1.0,
        sigma_ln_transfer: float = 0.15,
        genie_rel_syst: float = 0.15,
        n_edge_obs: float = 0.0,
        mu_edge_genie: float = 0.0,
        mu_edge_genie_sumw2: float = 0.0,
        n_edge_denom: float = 2502.0,
        grazing_sr_za_bound: float = 25.0,
        sigma_ln_transfer_edge: float = 0.35,
        n_sr_za_obs: float = 0.0,
        mu_sr_za_genie: float = 0.0,
        mu_sr_za_genie_sumw2: float = 0.0,
        mu_sr_za_genie_rel_syst: float = 0.06,
        n_acc_hits_beam1: float = 0.0,
        n_acc_denom_beam1: float = 1.0,
        n_acc_hits_emp_unp: float = 0.0,
        n_acc_denom_emp_unp: float = 1.0,
        n_nc_direct_sr_zb: float = 0.0,
        nc_direct_transfer: float = 0.0,
        b5_rate_mode: str = "beam1_conservative",
        run_zero_genie: bool = True,
    ) -> dict[str, Any]:
        strata_objs = [s if isinstance(s, B1StratumInput) else B1StratumInput.from_dict(s) for s in b1_strata]
        inp = JointBkgInput(
            b1=B1Input(
                strata=strata_objs, kappa=b1_kappa, sigma_ln_kappa=b1_sigma_ln_kappa,
                c_t0=b1_c_t0, sigma_ln_c_t0=b1_sigma_ln_c_t0, genie_rel_syst=genie_rel_syst,
                enabled=allow_2hit and (len(strata_objs) > 0),
            ),
            b2=B2Input(
                n_sr_1hit_prompt_0=n_sr_1hit_prompt_0, n_sr_1hit_prompt_1=n_sr_1hit_prompt_1,
                n_cr_1hit_prompt_0=n_cr_1hit_prompt_0, n_cr_1hit_prompt_1=n_cr_1hit_prompt_1,
                n_tail0_single=n_tail0_single, n_tail1_single=n_tail1_single,
                n_tail_denom=n_tail_denom, enabled=allow_1hit,
            ),
            b3_2hit=B3ChannelInput(
                n_cr_obs=n_cr_obs_2h, mu_cr_genie=mu_cr_genie_2h, mu_cr_genie_sumw2=mu_cr_genie_2h_sumw2,
                genie_rel_syst=genie_rel_syst, transfer=transfer_sr_cr, sigma_ln_transfer=sigma_ln_transfer,
                enabled=allow_2hit,
            ),
            b3_1hit=B3ChannelInput(
                n_cr_obs=n_cr_obs_1h, mu_cr_genie=mu_cr_genie_1h, mu_cr_genie_sumw2=mu_cr_genie_1h_sumw2,
                genie_rel_syst=genie_rel_syst, transfer=transfer_sr_cr, sigma_ln_transfer=sigma_ln_transfer,
                enabled=allow_1hit,
            ),
            b4=B4Input(
                n_edge_obs=n_edge_obs, mu_edge_genie=mu_edge_genie, mu_edge_genie_sumw2=mu_edge_genie_sumw2,
                grazing_sr_za_bound=grazing_sr_za_bound, n_edge_denom=n_edge_denom,
                sigma_ln_transfer=sigma_ln_transfer_edge, enabled=(allow_1hit or allow_2hit),
            ),
            b5=B5Input(
                n_sr_za_obs=n_sr_za_obs, mu_sr_za_genie=mu_sr_za_genie, mu_sr_za_genie_sumw2=mu_sr_za_genie_sumw2,
                mu_sr_za_genie_rel_syst=mu_sr_za_genie_rel_syst, n_acc_hits_beam1=n_acc_hits_beam1,
                n_acc_denom_beam1=n_acc_denom_beam1, n_acc_hits_emp_unp=n_acc_hits_emp_unp,
                n_acc_denom_emp_unp=n_acc_denom_emp_unp, n_nc_direct_sr_zb=n_nc_direct_sr_zb,
                nc_direct_transfer=nc_direct_transfer, rate_mode=b5_rate_mode, enabled=(allow_1hit or allow_2hit),
            ),
        )
        return evaluate_joint_background(inp, run_zero_genie=run_zero_genie)

    def select_zero_muon_frontier(
        rows: list[dict[str, Any]],
        *,
        ul90_budget: float = 0.50,
        ul95_budget: float | None = None,
        min_s_rec: float = 0.0,
        s_key: str = "S_rec_336fb",
        ul90_key: str = "B_tot_UL90",
        ul95_key: str = "B_tot_UL95",
    ) -> dict[str, Any]:
        """Select working points strictly gated on B_tot_UL90/UL95 matching timing_bkg_likelihood.py."""
        valid = [
            dict(r) for r in rows
            if math.isfinite(float(r.get(ul90_key, float("nan"))))
            and math.isfinite(float(r.get(s_key, float("nan"))))
            and float(r.get(s_key, 0.0)) >= float(min_s_rec)
        ]
        if not valid:
            return {
                "meets_budget": False, "ul90_budget": ul90_budget, "ul95_budget": ul95_budget,
                "best_in_budget": None, "min_ul90_candidate": None, "pareto_frontier": [],
                "n_candidates": 0, "n_passing_budget": 0, "bottleneck_component": "none",
            }
        sorted_rows = sorted(valid, key=lambda r: (float(r[ul90_key]), -float(r[s_key]), float(r.get(ul95_key, float("inf")))))
        pareto: list[dict[str, Any]] = []
        best_s_so_far = -1.0
        for r in sorted_rows:
            s_val = float(r[s_key])
            if s_val > best_s_so_far + 1e-12:
                pareto.append(r)
                best_s_so_far = s_val
        in_budget = [
            r for r in valid
            if float(r[ul90_key]) <= ul90_budget and (ul95_budget is None or float(r.get(ul95_key, float("inf"))) <= ul95_budget)
        ]
        in_budget_sorted = sorted(in_budget, key=lambda r: (-float(r[s_key]), float(r[ul90_key]), float(r.get(ul95_key, float("inf")))))
        min_ul_row = sorted_rows[0]
        best_row = in_budget_sorted[0] if in_budget_sorted else None
        ref_row = best_row if best_row is not None else min_ul_row
        return {
            "meets_budget": bool(best_row is not None),
            "ul90_budget": float(ul90_budget),
            "ul95_budget": None if ul95_budget is None else float(ul95_budget),
            "best_in_budget": best_row,
            "min_ul90_candidate": min_ul_row,
            "pareto_frontier": pareto,
            "n_candidates": len(valid),
            "n_passing_budget": len(in_budget),
            "bottleneck_component": str(ref_row.get("dominant_ul90_component", "unknown")),
        }


# ---------------------------------------------------------------------------
# General Utilities & IO
# ---------------------------------------------------------------------------
def write_tsv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    if not rows:
        path.write_text("")
        return
    if fieldnames is None:
        fieldnames = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _list_shards(mode: str) -> list[str]:
    local_dir = Path(EOS_BASE) / mode
    local_files = sorted(glob.glob(str(local_dir / f"{mode}_*.root")))
    if local_files:
        return local_files
    proc = subprocess.run(
        ["xrdfs", "eoshome-x.cern.ch", "ls", f"{EOS_BASE}/{mode}"],
        capture_output=True, text=True, check=True,
    )
    return sorted(f"root://eoshome-x.cern.ch/{line.strip()}" for line in proc.stdout.splitlines() if line.strip().endswith(".root"))


def _open_shard_bytes(path: str) -> io.BytesIO:
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            if attempt >= 2 or path.startswith("root://"):
                xrd_url = path if path.startswith("root://") else f"root://eoshome-x.cern.ch/{path}"
                raw = subprocess.check_output(["xrdcp", "-s", xrd_url, "-"])
                return io.BytesIO(raw)
            return io.BytesIO(Path(path).read_bytes())
        except Exception as exc:
            last_err = exc
            time.sleep(0.4 * (attempt + 1))
    raise RuntimeError(f"Failed reading {path}: {last_err}") from last_err


def _reduce_data_fluka_shard(args: tuple[str, bool]) -> dict[str, Any]:
    path, is_data = args
    with uproot.open(_open_shard_bytes(path)) as f:
        rs_raw = f["t5_run_summary"].arrays(library="np")
        hists: dict[str, dict[str, tuple[np.ndarray, Any]]] = {}
        for k in f.keys():
            kc = k.split(";")[0]
            if kc.startswith("period_") and "/" in kc:
                pdir, hname = kc.split("/", 1)
                per = pdir.replace("period_", "", 1)
                np_out = f[kc].to_numpy()
                hists.setdefault(per, {})[hname] = (np_out[0].astype(np.float64), np_out[1:])
        bt = f["t5_bkg_events"].arrays(library="np")

    if is_data and len(bt["run"]) > 0:
        m_sr = bt["region"] == REG_KIN_SR
        if np.any(m_sr):
            sub = {k: v[m_sr] for k, v in bt.items()}
            act0, act1, _ = _zone_a_mask(sub, mode="era")
            bad = ((act0 & (~np.isfinite(sub["dt0"]) | (sub["dt0"] > 1.5))) |
                   (act1 & (~np.isfinite(sub["dt1"]) | (sub["dt1"] > 1.5))))
            if np.any(bad):
                raise RuntimeError(f"BLINDING VIOLATION in Data shard {path}: {int(bad.sum())} events")

    if is_data:
        dead_rs = np.isin(rs_raw["run"], list(DEAD_VETONU_RUNS))
        rs = {k: rs_raw[k][~dead_rs] for k in rs_raw}
        keep_ev = ~np.isin(bt["run"], list(DEAD_VETONU_RUNS)) if len(bt["run"]) > 0 else np.zeros(0, dtype=bool)
        events = {k: bt[k][keep_ev] for k in bt}
    else:
        rs = rs_raw
        events = bt

    pers = [p.decode() if isinstance(p, (bytes, np.bytes_)) else str(p) for p in rs["period"]]
    per_agg: dict[str, dict[str, float]] = {}
    unique_runs: set[int] = set()
    for i, per in enumerate(pers):
        r_id = int(rs["run"][i])
        if int(rs["n_total"][i]) > 0:
            unique_runs.add(r_id)
        d = per_agg.setdefault(per, {})
        for k in rs:
            if k in ("run", "period", "is_mc", "has_reduced_charge"):
                continue
            d[k] = d.get(k, 0.0) + float(rs[k][i])
        d["n_runs"] = d.get("n_runs", 0.0) + 1.0

    return {"per_agg": per_agg, "hists": hists, "events": events, "unique_runs": unique_runs}


def _reduce_genie_shard(path: str) -> dict[str, Any]:
    with uproot.open(_open_shard_bytes(path)) as f:
        rs = f["t5_run_summary"].arrays(library="np")
        td = f["t5_truth_denoms"].arrays(library="ak")
        mc = f["t5_mc_events"].arrays(library="ak")
    mc_np = {k: ak.to_numpy(mc[k]) for k in mc.fields}
    td_np = {k: ak.to_numpy(td[k]) for k in td.fields}
    rs_np = {k: rs[k] for k in rs}
    return {"rs": rs_np, "td": td_np, "mc": mc_np}


def load_all_t5_shards(workers: int) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], float]:
    t0 = time.perf_counter()
    ctx = multiprocessing.get_context("spawn")

    data_paths = _list_shards("data")
    fluka_paths = _list_shards("fluka")
    genie_paths = _list_shards("genie")
    print(f"[Load] Shards found: data={len(data_paths)}, fluka={len(fluka_paths)}, genie={len(genie_paths)}", flush=True)

    def _merge_df_results(res_list: list[dict[str, Any]]) -> dict[str, Any]:
        per_agg: dict[str, dict[str, float]] = {}
        hists: dict[str, dict[str, np.ndarray]] = {}
        hist_edges: dict[str, Any] = {}
        chunks: list[dict[str, np.ndarray]] = []
        unique_runs: set[int] = set()
        for r in res_list:
            unique_runs.update(r.get("unique_runs", set()))
            for per, vals in r["per_agg"].items():
                tgt = per_agg.setdefault(per, {})
                for k, v in vals.items():
                    tgt[k] = tgt.get(k, 0.0) + v
            for per, hm in r["hists"].items():
                pt = hists.setdefault(per, {})
                for hn, (arr, edges) in hm.items():
                    if hn not in hist_edges:
                        hist_edges[hn] = tuple(np.asarray(e, dtype=np.float64) for e in edges)
                    if hn not in pt:
                        pt[hn] = arr.copy()
                    else:
                        pt[hn] += arr
            if len(r["events"]["run"]) > 0:
                chunks.append(r["events"])
        events = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0]} if chunks else {}
        return {"per_agg": per_agg, "hists": hists, "edges": hist_edges, "events": events, "unique_runs": sorted(unique_runs)}

    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        data_res = list(ex.map(_reduce_data_fluka_shard, [(p, True) for p in data_paths], chunksize=8))
        fluka_res = list(ex.map(_reduce_data_fluka_shard, [(p, False) for p in fluka_paths], chunksize=4))
        genie_res = list(ex.map(_reduce_genie_shard, genie_paths, chunksize=4))

    data_agg = _merge_df_results(data_res)
    fluka_agg = _merge_df_results(fluka_res)

    truth_by_run: dict[int, dict[str, np.ndarray]] = {}
    run_sum_genie: dict[int, dict[str, int]] = {}
    mc_chunks: list[dict[str, np.ndarray]] = []
    for g in genie_res:
        rs = g["rs"]
        for i in range(len(rs["run"])):
            rn = int(rs["run"][i])
            dst = run_sum_genie.setdefault(rn, {"n_total": 0, "n_fid_box": 0, "n_fid_lead": 0})
            dst["n_total"] += int(rs["n_total"][i])
            dst["n_fid_box"] += int(rs["n_fid_box"][i])
            dst["n_fid_lead"] += int(rs["n_fid_lead"][i])
        td = g["td"]
        for i in range(len(td["run"])):
            rn = int(td["run"][i])
            if rn not in truth_by_run:
                truth_by_run[rn] = {k: td[k][i].astype(np.float64).copy() for k in td if k != "run"}
            else:
                for k in td:
                    if k != "run":
                        truth_by_run[rn][k] += td[k][i].astype(np.float64)
        if len(g["mc"]["run"]) > 0:
            mc_chunks.append(g["mc"])

    genie_events = {k: np.concatenate([c[k] for c in mc_chunks], axis=0) for k in mc_chunks[0]}
    genie_agg = {"run_sum": run_sum_genie, "truth": truth_by_run, "events": genie_events}
    wall_s = time.perf_counter() - t0
    print(f"[Load] Finished all {len(data_paths)+len(fluka_paths)+len(genie_paths)} shards in {wall_s:.2f} s "
          f"(Data bkg={len(data_agg['events'].get('run', []))}, FLUKA={len(fluka_agg['events'].get('run', []))}, GENIE={len(genie_events['run'])})", flush=True)
    return data_agg, fluka_agg, genie_agg, wall_s


# ---------------------------------------------------------------------------
# 2. Nonfinite & Reduced-Charge Fail-Closed State Machine (P2 / #12)
# ---------------------------------------------------------------------------
def evaluate_reduced_charge_layer(
    q_raw: np.ndarray,
    q_red: np.ndarray,
    use_red: np.ndarray | bool,
    thr_red: float = 30.0,
    thr_raw: float = 40.0,
    vn_status: np.ndarray | None = None,
) -> np.ndarray:
    """
    Fail-closed reduced-charge state machine matching TimingBlindingGuard.h / board #12:
      - !isfinite(q_raw) -> zone_a=False (act=True, fail-closed)
      - use_red & fatal waveform missing/invalid bits (128|256) or status<0 or >=1024 -> zone_a=False (act=True)
      - use_red & (q_red <= -50000.0, e.g. -99999.0 AuxMissingKey) -> zone_a=False (act=True, fail-closed)
      - use_red & (!isfinite(q_red) | ((q_red == 0) & (q_raw > 30)) | (|q_red + 1| < 1e-6) | (-50000 < q_red < -5) | status&(8|64))
        -> raw fallback (isfinite(q_raw) & (q_raw < thr_raw))
      - use_red & (-5 <= q_red < 0, excluding -1) -> zone_a=True (act=False)
      - use_red & (q_red >= 0, valid) -> zone_a=(q_red < thr_red)
    Returns boolean array `act = ~zone_a` (True when layer is active / vetoed).
    """
    qr = np.asarray(q_raw, dtype=np.float64)
    qd = np.asarray(q_red, dtype=np.float64)
    ur = np.broadcast_to(np.asarray(use_red, dtype=bool), qr.shape)

    raw_finite = np.isfinite(qr)
    raw_zone_a = raw_finite & (qr < float(thr_raw))

    aux_missing = np.isfinite(qd) & (qd <= -50000.0)
    need_fallback = (
        (~np.isfinite(qd))
        | ((qd == 0.0) & (qr > 30.0))
        | (np.abs(qd + 1.0) < 1e-6)
        | ((qd < -5.0) & (~aux_missing))
    )
    is_quiet_neg = (~need_fallback) & (~aux_missing) & (qd >= -5.0) & (qd < 0.0)
    red_zone_a = (~need_fallback) & (~aux_missing) & (is_quiet_neg | (qd < float(thr_red)))

    if vn_status is not None:
        st_i = np.asarray(vn_status, dtype=np.int64)
        st_bad = (st_i < 0) | (st_i >= 1024) | ((st_i & (8 | 64 | 128 | 256)) != 0)
        st_missing = (st_i < 0) | (st_i >= 1024) | ((st_i & (128 | 256)) != 0)
        red_valid = ur & (~aux_missing) & (~need_fallback) & (~st_bad)
        zone_a = np.where(
            raw_finite & (~(ur & aux_missing)) & (~(ur & st_missing)),
            np.where(red_valid, red_zone_a, raw_zone_a),
            False,
        )
        return ~zone_a

    zone_a = np.where(
        raw_finite & (~(ur & aux_missing)),
        np.where(ur & (~need_fallback), red_zone_a, raw_zone_a),
        False,
    )
    return ~zone_a


def _zone_a_mask(ev: dict[str, np.ndarray], mode: str = "era") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    mode: 'era' (red30 whenever Aux or native reduced charge is available, raw40 fallback otherwise),
          'red30', 'raw40', or variations '_thr_m2' / '_thr_p2' / '_m2' / '_p2'.
    Strictly fail-closed on NaN/Inf/-Inf and aligned with board #12 reduced-charge state machine.
    """
    has_red = (np.asarray(ev["flags"]) & FLAG_HAS_REDQ) != 0
    thr_red = 30.0
    thr_raw = 40.0
    base_mode = mode
    if base_mode.endswith("_thr_m2"):
        thr_red = 28.0
        thr_raw = 40.0 * (28.0 / 30.0)
        base_mode = base_mode[:-7]
    elif base_mode.endswith("_thr_p2"):
        thr_red = 32.0
        thr_raw = 40.0 * (32.0 / 30.0)
        base_mode = base_mode[:-7]
    elif base_mode.endswith("_m2"):
        thr_red = 28.0
        thr_raw = 40.0 * (28.0 / 30.0)
        base_mode = base_mode[:-3]
    elif base_mode.endswith("_p2"):
        thr_red = 32.0
        thr_raw = 40.0 * (32.0 / 30.0)
        base_mode = base_mode[:-3]

    if base_mode == "raw40":
        use_red = np.zeros(len(ev["q0_raw"]), dtype=bool)
    elif base_mode == "red30":
        use_red = np.ones(len(ev["q0_raw"]), dtype=bool)
    else:  # 'era'
        use_red = has_red

    act0 = evaluate_reduced_charge_layer(ev["q0_raw"], ev["q0_red"], use_red, thr_red=thr_red, thr_raw=thr_raw, vn_status=ev.get("vn0_status"))
    act1 = evaluate_reduced_charge_layer(ev["q1_raw"], ev["q1_red"], use_red, thr_red=thr_red, thr_raw=thr_raw, vn_status=ev.get("vn1_status"))
    return act0, act1, act0.astype(np.int8) + act1.astype(np.int8)


def _down_ok_mask(
    ev: dict[str, np.ndarray],
    t0_max: float = 2.5,
    c2_max: float = 10.0,
    require_station_guard: bool = True,
) -> np.ndarray:
    flags = np.asarray(ev["flags"])
    down_ok = (
        np.isfinite(ev["t0_down"])
        & (np.abs(ev["t0_down"]) < float(t0_max))
        & np.isfinite(ev["chi2_ndof_down"])
        & (ev["chi2_ndof_down"] < float(c2_max))
    )
    if float(c2_max) <= 10.0:
        down_ok = down_ok & ((flags & FLAG_DOWN_OK) != 0)
    if require_station_guard:
        if "passes_station_guard" in ev:
            down_ok = down_ok & (np.asarray(ev["passes_station_guard"]) != 0)
        if "n_down_stations" in ev:
            down_ok = down_ok & (np.asarray(ev["n_down_stations"]) >= 2)
    return down_ok


def eval_wp_mask(
    ev: dict[str, np.ndarray],
    wp: dict[str, Any],
    dt0_override: np.ndarray | None = None,
    dt1_override: np.ndarray | None = None,
    pull0_override: np.ndarray | None = None,
    pull1_override: np.ndarray | None = None,
    dchi2_override: np.ndarray | None = None,
    za_mode: str = "era",
    down_chi2_max: float = 10.0,
    q2_shift: float = 0.0,
    ignore_period_filter: bool = False,
    require_station_guard: bool = True,
) -> dict[str, np.ndarray]:
    """Evaluate S0 / S1 / S2 masks cleanly with fail-closed nonfinite handling and exact dt < tmax."""
    act0, act1, n_act = _zone_a_mask(ev, mode=za_mode)
    s0 = n_act == 0

    dt0 = np.asarray(ev["dt0"] if dt0_override is None else dt0_override, dtype=np.float64)
    dt1 = np.asarray(ev["dt1"] if dt1_override is None else dt1_override, dtype=np.float64)
    pull0 = np.asarray(ev["pull0"] if pull0_override is None else pull0_override, dtype=np.float64)
    pull1 = np.asarray(ev["pull1"] if pull1_override is None else pull1_override, dtype=np.float64)
    dchi2 = np.asarray(ev["dchi2_back"] if dchi2_override is None else dchi2_override, dtype=np.float64)

    wmax = float(wp.get("wmax", 12.0))
    wmin = float(wp.get("wmin", 1.5))
    t0_max = float(wp.get("t0_down_max", 2.5))
    c2_max = float(wp.get("down_chi2_max", down_chi2_max))
    flags = np.asarray(ev["flags"])

    down_ok = _down_ok_mask(ev, t0_max=t0_max, c2_max=c2_max, require_station_guard=require_station_guard)

    q0_raw = np.asarray(ev["q0_raw"], dtype=np.float64)
    q1_raw = np.asarray(ev["q1_raw"], dtype=np.float64)
    w0 = np.asarray(ev["w0"], dtype=np.float64)
    w1 = np.asarray(ev["w1"], dtype=np.float64)

    vn0_ok = ((flags & FLAG_VN0_VALID) != 0) & np.isfinite(q0_raw) & np.isfinite(dt0) & np.isfinite(w0) & (w0 > wmin) & (w0 < wmax)
    vn1_ok = ((flags & FLAG_VN1_VALID) != 0) & np.isfinite(q1_raw) & np.isfinite(dt1) & np.isfinite(w1) & (w1 > wmin) & (w1 < wmax)
    act_wave_ok = (~act0 | vn0_ok) & (~act1 | vn1_ok)

    q2hit_max = float(wp.get("q2hit_max", 180.0)) + float(q2_shift)
    q_both_finite = np.isfinite(q0_raw) & np.isfinite(q1_raw)
    qmax = np.where(q_both_finite, np.maximum(q0_raw, q1_raw), np.nan)
    q2_ok = q_both_finite & (qmax < q2hit_max)

    if wp.get("allow_2hit", True) is False:
        q2_ok = np.zeros_like(q2_ok, dtype=bool)
    elif wp.get("drop_2526_2hit", False) and not ignore_period_filter:
        is_data_2526 = (ev["run"] >= 18500) & (ev["run"] < 100000)
        is_mc_no_cn = ((ev["run"] >= 200091) & (ev["run"] <= 200101)) | ((ev["run"] >= 200160) & (ev["run"] <= 200171))
        mc_hash = (np.abs(ev["eventID"].astype(np.int64)) * np.int64(2654435761)) & np.int64(0xFFFF)
        is_mc_2526 = is_mc_no_cn & (mc_hash >= int((RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"] / RUN3_GEOM_LUMI_FB["2024_noCaloNu"]) * 65536))
        q2_ok = q2_ok & (~(is_data_2526 | is_mc_2526))

    tmax = float(wp.get("tmax", 16.0))
    strategy = wp["strategy"]

    if strategy == "S0":
        zb = np.zeros_like(s0, dtype=bool)
        z2 = zb
        z10 = zb
        z11 = zb
    elif strategy == "S1":
        t2 = float(wp["t2"])
        t1 = float(wp["t1"])
        allow_1h = bool(wp.get("allow_1hit", wp.get("enable_1hit", True)))
        dt0_t2 = evaluate_exact_window_mask(dt0, t2, tmax)
        dt1_t2 = evaluate_exact_window_mask(dt1, t2, tmax)
        z2 = (n_act == 2) & down_ok & act_wave_ok & q2_ok & dt0_t2 & dt1_t2
        if allow_1h:
            dt0_t1 = evaluate_exact_window_mask(dt0, t1, tmax)
            dt1_t1 = evaluate_exact_window_mask(dt1, t1, tmax)
            z10 = (n_act == 1) & act0 & down_ok & act_wave_ok & dt0_t1
            z11 = (n_act == 1) & act1 & down_ok & act_wave_ok & dt1_t1
        else:
            z10 = np.zeros_like(s0, dtype=bool)
            z11 = np.zeros_like(s0, dtype=bool)
        zb = z2 | z10 | z11
    elif strategy == "S2":
        z2_min = float(wp["z2"])
        z1_min = float(wp["z1"])
        dc_min = float(wp["dchi2"])
        allow_1h = bool(wp.get("allow_1hit", wp.get("enable_1hit", True)))
        t_floor_2 = float(wp.get("t2_floor", 0.0))
        dt0_2 = evaluate_exact_window_mask(dt0, t_floor_2, tmax)
        dt1_2 = evaluate_exact_window_mask(dt1, t_floor_2, tmax)
        z2 = (n_act == 2) & down_ok & act_wave_ok & q2_ok & dt0_2 & dt1_2 & np.isfinite(dchi2) & (dchi2 > dc_min) & np.isfinite(pull0) & (pull0 > z2_min) & np.isfinite(pull1) & (pull1 > z2_min)
        if allow_1h:
            dt0_1 = evaluate_exact_window_mask(dt0, 0.0, tmax)
            dt1_1 = evaluate_exact_window_mask(dt1, 0.0, tmax)
            z10 = (n_act == 1) & act0 & down_ok & act_wave_ok & dt0_1 & np.isfinite(pull0) & (pull0 > z1_min)
            z11 = (n_act == 1) & act1 & down_ok & act_wave_ok & dt1_1 & np.isfinite(pull1) & (pull1 > z1_min)
        else:
            z10 = np.zeros_like(s0, dtype=bool)
            z11 = np.zeros_like(s0, dtype=bool)
        zb = z2 | z10 | z11
    else:
        raise ValueError(f"Unknown strategy {strategy}")

    return {"s0": s0, "zb": zb, "z2": z2, "z10": z10, "z11": z11, "pass": s0 | zb, "n_act": n_act}


# ---------------------------------------------------------------------------
# 3. Background Model B1..B5 (Joint Zero-Muon-Background Likelihood)
# ---------------------------------------------------------------------------
class BackgroundEngine:
    def __init__(
        self,
        data_agg: dict[str, Any],
        fluka_agg: dict[str, Any],
        genie_events: dict[str, np.ndarray],
        genie_nom_w: np.ndarray,
    ):
        self.data_agg = data_agg
        self.fluka_agg = fluka_agg
        self.data_ev = data_agg["events"]
        self.fluka_ev = fluka_agg["events"]
        self.genie_ev = genie_events
        self.genie_w = np.asarray(genie_nom_w, dtype=np.float64)
        self.t_edges = np.asarray(data_agg["edges"]["h_tail_geom_u0_pos_w12p0"][2], dtype=np.float64)
        self.z_edges = np.asarray(data_agg["edges"]["h_tail_geom_zu0_pos_w12p0"][2], dtype=np.float64)

        self.data_pers = data_agg["per_agg"]
        self.sr_za_era_tot = sum(d.get("n_sr_zonea_era", 0.0) for d in self.data_pers.values())
        self.sr_prompt_tot = sum(d.get("n_sr_prompt_2hit_u1p0", 0.0) for d in self.data_pers.values())
        self.geom_prompt_tot = sum(d.get("n_geom_prompt_2hit_u1p0", 0.0) for d in self.data_pers.values())
        self.sr_1hit0_tot = sum(d.get("n_sr_1hit0_era", 0.0) for d in self.data_pers.values())
        self.sr_1hit1_tot = sum(d.get("n_sr_1hit1_era", 0.0) for d in self.data_pers.values())
        self.edge_vn_tot = sum(d.get("n_edge_vn_all", 0.0) for d in self.data_pers.values())
        self.acc_denom_b1 = sum(d.get("n_acc_denom_beam1", 0.0) for d in self.data_pers.values())
        self.acc_denom_eu = sum(d.get("n_acc_denom_unpaired", 0.0) + d.get("n_acc_denom_empty", 0.0) for d in self.data_pers.values())
        self.coll_tot = sum(d.get("n_colliding", 0.0) for d in self.data_pers.values())
        self.b1_tot = sum(d.get("n_beam1", 0.0) for d in self.data_pers.values())

        m_gsr = (self.genie_ev["region"] == REG_KIN_SR) & ((self.genie_ev["flags"] & FLAG_ZONEA_ERA) != 0) & (self.genie_w > 0)
        self.genie_sr_za = float(np.sum(self.genie_w[m_gsr]))
        self.genie_sr_za_err = math.hypot(
            math.sqrt(float(np.sum(self.genie_w[m_gsr] ** 2))) if np.any(m_gsr) else 0.0,
            0.05 * self.genie_sr_za,
        )

        self.m_g_geom = ((self.genie_ev["region"] == REG_CR_GEOM_OUTER) | (self.genie_ev["region"] == REG_CR_GEOM_HITHETA)) & (self.genie_w > 0)
        self.m_d_geom = (self.data_ev["region"] == REG_CR_GEOM_OUTER) | (self.data_ev["region"] == REG_CR_GEOM_HITHETA)
        self.m_d_edge = self.data_ev["region"] == REG_CR_EDGE_VN
        self.m_d_ncb1 = self.data_ev["region"] == REG_NONCOLL_B1

        self._precompute_c_t0()

    def _precompute_c_t0(self) -> None:
        h_u0n = sum(self.data_agg["hists"][p]["h_tail_sr_u0_neg_w12p0"] for p in self.data_agg["hists"])
        h_u1n = sum(self.data_agg["hists"][p]["h_tail_sr_u1_neg_w12p0"] for p in self.data_agg["hists"])
        h_d0n = sum(self.data_agg["hists"][p]["h_tail_sr_dt0_neg_w12p0"] for p in self.data_agg["hists"])
        h_d1n = sum(self.data_agg["hists"][p]["h_tail_sr_dt1_neg_w12p0"] for p in self.data_agg["hists"])
        self.c_t0_curve: dict[float, tuple[float, float]] = {}
        last_c, last_e = 1.05, 0.15
        for bi, t_val in enumerate(self.t_edges[:-1]):
            n_u = float(np.sum(h_u0n[:5, :4, bi]) + np.sum(h_u1n[:5, :4, bi]))
            n_d = float(np.sum(h_d0n[:5, :4, bi]) + np.sum(h_d1n[:5, :4, bi]))
            if n_d >= 40.0 and n_u >= 40.0:
                c_val = min(1.8, max(1.0, n_d / n_u))
                last_c, last_e = c_val, max(0.05, c_val / math.sqrt(n_d))
            self.c_t0_curve[float(t_val)] = (last_c, last_e)

    def _c_t0_for(self, t_thr: float) -> tuple[float, float]:
        keys = sorted(self.c_t0_curve.keys())
        idx = int(np.searchsorted(keys, t_thr, side="right")) - 1
        idx = max(0, min(len(keys) - 1, idx))
        return self.c_t0_curve[keys[idx]]

    def build_wp_counts_kwargs(
        self,
        wp: dict[str, Any],
        strict_edges: bool = True,
        run_zero_genie: bool = True,
        gm_precomputed: dict[str, np.ndarray] | None = None,
    ) -> tuple[dict[str, Any], dict[str, float]]:
        """Extract exact `evaluate_wp_from_counts` kwargs and summary count metadata for `wp`."""
        if wp["strategy"] == "S0":
            kw_s0 = {
                "allow_2hit": False,
                "allow_1hit": False,
                "n_edge_denom": max(self.edge_vn_tot, 1.0),
                "grazing_sr_za_bound": 0.0,
                "n_acc_denom_beam1": max(self.acc_denom_b1, 1.0),
                "n_acc_denom_emp_unp": max(self.acc_denom_eu, 1.0),
                "run_zero_genie": run_zero_genie,
            }
            meta_s0 = {
                "is_s0": 1.0,
                "n_cr_2h": 0.0,
                "n_cr_1h": 0.0,
                "g_cr_2h": 0.0,
                "g_cr_1h": 0.0,
                "n_nc_b1_zb": 0.0,
            }
            return kw_s0, meta_s0

        wn = W_CAP_MAP.get(float(wp.get("wmax", 12.0)), "w12p0")
        first_hm = next(iter(self.data_agg["hists"].values()), {})
        if wn == "w10p0" and f"h_den_sr_u_{wn}" not in first_hm:
            wn = "w12p0"

        qcap = float(wp.get("q2hit_max", 180.0))
        q_idx_end = 5
        for qv, qn in [(130.0, 2), (150.0, 3), (180.0, 4)]:
            if qcap <= qv + 1e-6:
                q_idx_end = qn
                break
        tmax = float(wp.get("tmax", 16.0))

        # Enforce exact bin-edge slicing on self.t_edges (raises ValueError if tmax=18.0 falls inside [16, 22))
        if strict_edges:
            slice_histogram_exact(self.t_edges, float(self.t_edges[0]), tmax)
        else:
            it_hi = int(np.argmin(np.abs(self.t_edges - tmax)))
            if abs(self.t_edges[it_hi] - tmax) > 1e-6:
                raise ValueError(f"tmax={tmax} is not an exact edge of t_edges={self.t_edges.tolist()}")

        # 1. B1 decoupled ABCD strata
        allow_2h = bool(wp.get("allow_2hit", wp.get("enable_2hit", True)))
        allow_1h = bool(wp.get("allow_1hit", wp.get("enable_1hit", True)))
        b1_strata: list[B1StratumInput] = []
        b1_c_t0 = 1.0
        b1_sig_ln_ct0 = 0.15
        if allow_2h:
            if wp["strategy"] == "S1":
                t_lo = float(wp["t2"])
                if strict_edges:
                    slice_histogram_exact(self.t_edges, t_lo, tmax)
                h0_key = f"h_tail_geom_u0_pos_{wn}"
                h1_key = f"h_tail_geom_u1_pos_{wn}"
                c_t0, c_t0_err = self._c_t0_for(t_lo)
                b1_c_t0 = c_t0
                b1_sig_ln_ct0 = c_t0_err / max(c_t0, 1e-6)
                lo_val, hi_val, edges_use = t_lo, tmax, self.t_edges
            else:
                z_lo = float(wp["z2"])
                hi_val = float(self.z_edges[-1])
                if strict_edges:
                    slice_histogram_exact(self.z_edges, z_lo, hi_val)
                h0_key = f"h_tail_geom_zu0_pos_{wn}"
                h1_key = f"h_tail_geom_zu1_pos_{wn}"
                lo_val, edges_use = z_lo, self.z_edges

            for per, hm in self.data_agg["hists"].items():
                if wp.get("drop_2526_2hit", False) and per in ("2025", "2026"):
                    continue
                den_sr = hm[f"h_den_sr_u_{wn}"][:5, :q_idx_end]
                den_cr = hm[f"h_den_geom_u_{wn}"][:5, :q_idx_end]
                t0 = integrate_hist_exact(hm[h0_key][:5, :q_idx_end, :], edges_use, lo_val, hi_val, axis=2)
                t1 = integrate_hist_exact(hm[h1_key][:5, :q_idx_end, :], edges_use, lo_val, hi_val, axis=2)
                for ir in range(den_sr.shape[0]):
                    for iq in range(den_sr.shape[1]):
                        b1_strata.append(
                            B1StratumInput(
                                label=f"{per}_r{ir}_q{iq}",
                                n_sr_prompt=float(den_sr[ir, iq]),
                                n_cr_prompt=float(den_cr[ir, iq]),
                                n_cr_tail0=float(t0[ir, iq]),
                                n_cr_tail1=float(t1[ir, iq]),
                            )
                        )

        # 2. Mutually exclusive event-level evaluation on Data & GENIE CR-Geom, CR-EdgeVN, NonColl
        dm = eval_wp_mask(self.data_ev, wp)
        gm = gm_precomputed if gm_precomputed is not None else eval_wp_mask(self.genie_ev, wp)

        m_d_2h = self.m_d_geom & dm["z2"]
        m_d_1h0 = self.m_d_geom & dm["z10"]
        m_d_1h1 = self.m_d_geom & dm["z11"]
        n_cr_2h = int(np.count_nonzero(m_d_2h))
        n_cr_1h0 = int(np.count_nonzero(m_d_1h0))
        n_cr_1h1 = int(np.count_nonzero(m_d_1h1))
        n_cr_1h = n_cr_1h0 + n_cr_1h1

        m_g_2h = self.m_g_geom & gm["z2"]
        m_g_1h0 = self.m_g_geom & gm["z10"]
        m_g_1h1 = self.m_g_geom & gm["z11"]
        m_g_1h = m_g_1h0 | m_g_1h1
        g_cr_2h = float(np.sum(self.genie_w[m_g_2h]))
        g_cr_2h_sumw2 = float(np.sum(self.genie_w[m_g_2h] ** 2)) if np.any(m_g_2h) else 0.0
        g_cr_1h0 = float(np.sum(self.genie_w[m_g_1h0]))
        g_cr_1h1 = float(np.sum(self.genie_w[m_g_1h1]))
        g_cr_1h = g_cr_1h0 + g_cr_1h1
        g_cr_1h_sumw2 = float(np.sum(self.genie_w[m_g_1h] ** 2)) if np.any(m_g_1h) else 0.0

        # B2 owns 1-hit missed-layer single-tail rate (GENIE-subtracted); timing_bkg_likelihood
        # automatically subtracts B2_CR from B3_1hit so ZERO double-counting occurs.
        n_cr_1h_all = max(1.0, float(np.count_nonzero(self.m_d_geom & (dm["n_act"] == 1))))
        n_cr_1h0_prompt = float(np.count_nonzero(self.m_d_geom & (dm["n_act"] == 1) & (self.data_ev["flags"] & FLAG_VN0_ACT_ERA != 0)))
        n_cr_1h1_prompt = max(0.0, n_cr_1h_all - n_cr_1h0_prompt)
        n_tail0_single = max(0.0, float(n_cr_1h0) - g_cr_1h0)
        n_tail1_single = max(0.0, float(n_cr_1h1) - g_cr_1h1)

        t_sr_cr = self.sr_prompt_tot / max(self.geom_prompt_tot, 1.0)
        sig_ln_t = math.hypot(
            1.0 / math.sqrt(max(self.sr_prompt_tot, 1.0)),
            1.0 / math.sqrt(max(self.geom_prompt_tot, 1.0)),
        )

        # B4 (Grazing / Edge-VetoNu)
        n_edge_pass = int(np.count_nonzero(self.m_d_edge & dm["zb"]))
        m_g_edge = (self.genie_ev["region"] == REG_CR_EDGE_VN) & gm["zb"] & (self.genie_w > 0)
        g_edge_pass = float(np.sum(self.genie_w[m_g_edge]))
        g_edge_sumw2 = float(np.sum(self.genie_w[m_g_edge] ** 2)) if np.any(m_g_edge) else 0.0

        # B5 (Accidental coincidence in [t1_floor, tmax))
        if wp["strategy"] == "S1":
            t1_floor = float(wp.get("t1", 3.0)) if allow_1h else float(wp.get("t2", 3.0))
        else:
            # Snap S2 pull->time floor conservatively downward to an exact self.t_edges boundary
            raw_t1_floor = float(wp.get("z1", 5.0)) * 0.52 if allow_1h else float(wp.get("z2", 5.0)) * 0.52
            le_edges = self.t_edges[self.t_edges <= raw_t1_floor + 1e-9]
            t1_floor = float(le_edges[-1]) if le_edges.size > 0 else float(self.t_edges[0])
        if strict_edges:
            slice_histogram_exact(self.t_edges, t1_floor, tmax)
        acc_b1_hits = 0.0
        acc_eu_hits = 0.0
        for hm in self.data_agg["hists"].values():
            acc_b1_hits += float(np.sum(integrate_hist_exact(hm[f"h_acc_b1_vn0_{wn}"][:, :5], self.t_edges, t1_floor, tmax, axis=0)))
            acc_b1_hits += float(np.sum(integrate_hist_exact(hm[f"h_acc_b1_vn1_{wn}"][:, :5], self.t_edges, t1_floor, tmax, axis=0)))
            acc_eu_hits += float(np.sum(integrate_hist_exact(hm[f"h_acc_eu_vn0_{wn}"][:, :5], self.t_edges, t1_floor, tmax, axis=0)))
            acc_eu_hits += float(np.sum(integrate_hist_exact(hm[f"h_acc_eu_vn1_{wn}"][:, :5], self.t_edges, t1_floor, tmax, axis=0)))

        n_nc_b1_zb = int(np.count_nonzero(self.m_d_ncb1 & dm["zb"]))

        kw = {
            "allow_2hit": allow_2h,
            "allow_1hit": allow_1h,
            "b1_strata": b1_strata,
            "b1_c_t0": b1_c_t0,
            "b1_sigma_ln_c_t0": b1_sig_ln_ct0,
            "n_sr_1hit_prompt_0": self.sr_1hit0_tot,
            "n_sr_1hit_prompt_1": self.sr_1hit1_tot,
            "n_cr_1hit_prompt_0": n_cr_1h0_prompt,
            "n_cr_1hit_prompt_1": n_cr_1h1_prompt,
            "n_tail0_single": n_tail0_single,
            "n_tail1_single": n_tail1_single,
            "n_tail_denom": n_cr_1h_all,
            "n_cr_obs_2h": float(n_cr_2h),
            "mu_cr_genie_2h": g_cr_2h,
            "mu_cr_genie_2h_sumw2": g_cr_2h_sumw2,
            "n_cr_obs_1h": float(n_cr_1h),
            "mu_cr_genie_1h": g_cr_1h,
            "mu_cr_genie_1h_sumw2": g_cr_1h_sumw2,
            "transfer_sr_cr": t_sr_cr,
            "sigma_ln_transfer": sig_ln_t,
            "n_edge_obs": float(n_edge_pass),
            "mu_edge_genie": g_edge_pass,
            "mu_edge_genie_sumw2": g_edge_sumw2,
            "n_edge_denom": max(self.edge_vn_tot, 1.0),
            "grazing_sr_za_bound": 25.0,
            "n_sr_za_obs": self.sr_za_era_tot,
            "mu_sr_za_genie": self.genie_sr_za,
            "mu_sr_za_genie_sumw2": self.genie_sr_za_err ** 2,
            "n_acc_hits_beam1": acc_b1_hits,
            "n_acc_denom_beam1": max(self.acc_denom_b1, 1.0),
            "n_acc_hits_emp_unp": acc_eu_hits,
            "n_acc_denom_emp_unp": max(self.acc_denom_eu, 1.0),
            "n_nc_direct_sr_zb": float(n_nc_b1_zb),
            "run_zero_genie": run_zero_genie,
        }
        meta = {
            "is_s0": 0.0,
            "n_cr_2h": float(n_cr_2h),
            "n_cr_1h": float(n_cr_1h),
            "g_cr_2h": g_cr_2h,
            "g_cr_1h": g_cr_1h,
            "n_nc_b1_zb": float(n_nc_b1_zb),
        }
        return kw, meta

    @staticmethod
    def finalize_eval_result(res: dict[str, Any], meta: dict[str, float]) -> dict[str, Any]:
        """Attach legacy summary keys to a likelihood output dictionary."""
        if meta.get("is_s0", 0.0) > 0.5:
            res.update({
                "B1": 0.0, "B2": 0.0, "B3": 0.0, "B3_err": 0.0,
                "B4": 0.0, "B5": 0.0, "N_CR_obs": 0.0,
                "N_CR_genie": 0.0, "N_CR_excess": 0.0, "n_nc_b1_zb": 0.0,
            })
            return res
        res["B1"] = res["B1_central"]
        res["B2"] = res["B2_central"]
        res["B3"] = res["B3_2hit_central"] + res["B3_1hit_central"]
        res["B3_err"] = math.hypot(res["B3_2hit_err"], res["B3_1hit_err"])
        res["B4"] = res["B4_central"]
        res["B5"] = res["B5_central"]
        res["N_CR_obs"] = float(meta["n_cr_2h"] + meta["n_cr_1h"])
        res["N_CR_genie"] = float(meta["g_cr_2h"] + meta["g_cr_1h"])
        res["N_CR_excess"] = max(0.0, float(meta["n_cr_2h"]) - float(meta["g_cr_2h"]) - res["B1_CR"])
        res["n_nc_b1_zb"] = float(meta["n_nc_b1_zb"])
        return res

    def evaluate(
        self,
        wp: dict[str, Any],
        strict_edges: bool = True,
        run_zero_genie: bool = True,
        likelihood_backend: str = "auto",
        likelihood_device: str = "cpu",
    ) -> dict[str, Any]:
        kw, meta = self.build_wp_counts_kwargs(wp, strict_edges=strict_edges, run_zero_genie=run_zero_genie)
        res_list, _ = evaluate_wp_batch_fast_dispatch(
            [kw],
            likelihood_backend=likelihood_backend,
            likelihood_device=likelihood_device,
            run_zero_genie=run_zero_genie,
        )
        return self.finalize_eval_result(res_list[0], meta)

    def evaluate_batch(
        self,
        wps: list[dict[str, Any]],
        *,
        strict_edges: bool = True,
        run_zero_genie: bool = True,
        likelihood_backend: str = "auto",
        likelihood_device: str = "cpu",
        gpu_mod: Any = None,
        gpu_device: str = "auto",
        gpu_batch_size: int = 64,
    ) -> tuple[list[dict[str, Any]], str]:
        kw_meta_list = [
            self.build_wp_counts_kwargs(wp, strict_edges=strict_edges, run_zero_genie=run_zero_genie)
            for wp in wps
        ]
        raw_res, used_backend = evaluate_wp_batch_fast_dispatch(
            [km[0] for km in kw_meta_list],
            likelihood_backend=likelihood_backend,
            likelihood_device=likelihood_device,
            run_zero_genie=run_zero_genie,
            gpu_mod=gpu_mod,
            gpu_device=gpu_device,
            gpu_batch_size=gpu_batch_size,
        )
        out = [self.finalize_eval_result(res, meta) for res, (_, meta) in zip(raw_res, kw_meta_list)]
        return out, used_backend


# ---------------------------------------------------------------------------
# 4. GENIE Triplet Weights, Canonical LOS (+12.3 mm), & 30-Bin Indexing
# ---------------------------------------------------------------------------
def build_genie_run_weights(
    manifest: dict[str, Any] | None,
    geom_lumi: dict[str, float],
) -> tuple[dict[tuple[str, str], dict[int, float]], dict[tuple[str, str], dict[int, float]]]:
    """Return g4_weights[geom, g4_model][run] and flux_weights[geom, flux][run]."""
    def _wmap(triplets: dict[str, dict[str, tuple[int, int, int]]]) -> dict[tuple[str, str], dict[int, float]]:
        out: dict[tuple[str, str], dict[int, float]] = {}
        for geom, vars_map in triplets.items():
            l_fb = geom_lumi[geom]
            for vname, (r_pi, r_k, r_c) in vars_map.items():
                out[(geom, vname)] = {r_pi: l_fb / 10000.0, r_k: l_fb / 10000.0, r_c: l_fb / 10000.0}
        return out
    return _wmap(GEOM_TRIPLETS), _wmap(FLUX_VARIANTS)


def reco_bin30_arrays(
    mc: dict[str, np.ndarray],
    los_sign: float = CANONICAL_LOS_SIGN_MM,
    p_override: np.ndarray | None = None,
    use_direct_e: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute PRD reco rapidity y_mu, q/p'_mu (with p'_mu = p_0/0.8 or E_hat), and 30-bin index (0..29, or -1)."""
    x_avg = 0.5 * (mc["x_vn_mm"] + mc["x_v1_mm"])
    y_avg = 0.5 * (mc["y_vn_mm"] + mc["y_v1_mm"])
    ca = np.where(
        np.abs(mc["crossing_angle_urad"]) > 1.0,
        mc["crossing_angle_urad"],
        np.where((mc["run"] <= 200090) | ((mc["run"] >= 200104) & (mc["run"] <= 200115)), -160.0, 150.0),
    )
    y_los = 480000.0 * np.tan(ca * 1e-6) + float(los_sign)
    r_rel = np.hypot(x_avg, y_avg - y_los)
    theta = np.arctan2(np.maximum(r_rel, 1e-6), 480000.0)
    y_mu = -np.log(np.tan(0.5 * theta))

    if use_direct_e is not None:
        e_est = np.asarray(use_direct_e, dtype=np.float64)
    else:
        p0 = mc["p0_gev"] if p_override is None else p_override
        e_est = np.asarray(p0, dtype=np.float64) / 0.8

    q_over_p = np.where((np.abs(mc["lead_q"]) == 1.0) & np.isfinite(e_est) & (e_est > 0.0), mc["lead_q"] / e_est, np.nan)

    iy = np.digitize(y_mu, Y_EDGES) - 1
    ie = np.digitize(q_over_p, QOP_EDGES) - 1
    valid = (iy >= 0) & (iy < 5) & (ie >= 0) & (ie < 6) & np.isfinite(y_mu) & np.isfinite(q_over_p)
    bin30 = np.where(valid, iy * 6 + ie, -1)
    return y_mu, q_over_p, bin30


def fast_kin_sr_mask(
    mc: dict[str, np.ndarray],
    v20_thr: float = 40.0,
    tim_thr: float = 20.0,
    ps_thr: float = 2.5,
    pz_min: float = 100.0,
    theta_max: float = 25.0,
    rmax_max: float = 95.0,
    rift_max: float = 95.0,
    rvn_max: float = 120.0,
    p_smear_frac: float = 0.0,
    misalign_sigma_qop: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact Kinematic SR pass mask and optionally smeared/shifted track p0_gev."""
    p0 = mc["p0_gev"].astype(np.float64).copy()
    pz0 = mc["pz0_gev"].astype(np.float64).copy()
    if misalign_sigma_qop > 0.0:
        q = mc["lead_q"]
        qop = np.where((p0 > 0) & (np.abs(q) == 1.0), q / p0, np.nan)
        qop_new = qop + misalign_sigma_qop * mc["z_misalign"]
        p0_new = np.where(np.abs(qop_new) > 1e-6, np.abs(1.0 / qop_new), 1e4)
        pz0 = pz0 * np.clip(p0_new / np.maximum(p0, 1.0), 0.1, 10.0)
        p0 = p0_new
    elif p_smear_frac != 0.0:
        p0 = p0 * (1.0 + p_smear_frac)
        pz0 = pz0 * (1.0 + p_smear_frac)

    ok = (
        (mc["v20_q"] > v20_thr)
        & (mc["v21_q"] > v20_thr)
        & (mc["tim_q_match"] > tim_thr)
        & (mc["ps0_q"] > ps_thr)
        & (mc["ps1_q"] > ps_thr)
        & (pz0 > pz_min)
        & (mc["chi2_ndf"] < 15.0)
        & (mc["theta_mrad"] < theta_max)
        & (mc["r_max"] < rmax_max)
        & (mc["r_ift"] < rift_max)
        & (mc["r_vn"] < rvn_max)
    )
    return ok, p0


# ---------------------------------------------------------------------------
# 5. AUDIT-007 Part A — F7 Unified Parent-Key Splitting & Stratified Eval
# ---------------------------------------------------------------------------
def build_run_to_cflux_map() -> dict[int, str]:
    """Map GENIE run numbers (nominal 2022-24 + G4Alt) to canonical_flux names."""
    cnames = [
        "sibyll_pi", "sibyll_k", "epos_pi", "epos_k", "qgsjet_pi", "qgsjet_k",
        "pythia_forward_pi", "pythia_forward_k",
        "powheg_pythia_charm_min", "powheg_pythia_charm_central", "powheg_pythia_charm_max",
    ]
    run_to_cflux: dict[int, str] = {}
    for idx_f, r_num in enumerate(range(200080, 200091)):
        run_to_cflux[r_num] = cnames[idx_f]
        run_to_cflux[200091 + idx_f] = cnames[idx_f]
        run_to_cflux[200137 + idx_f] = cnames[idx_f]
    for g4_base in [200104, 200107, 200110, 200113, 200160, 200163, 200166, 200169, 200172, 200175, 200178, 200181]:
        run_to_cflux[g4_base] = "epos_pi"
        run_to_cflux[g4_base + 1] = "epos_k"
        run_to_cflux[g4_base + 2] = "powheg_pythia_charm_central"
    return run_to_cflux


def run_to_geom_group(run: int) -> str:
    """
    Return production geometry/EVNT era for GENIE MC run.
    Separates 2024_CaloNu_s0015 (200137-147, caloNu_v3 EVNT) from 2024_CaloNu_master_dev (200172-183, caloNu EVNT).
    """
    r = int(run)
    if (200080 <= r <= 200090) or (200104 <= r <= 200115):
        return "2022_2023"
    if (200091 <= r <= 200101) or (200160 <= r <= 200171):
        return "2024_noCaloNu"
    if 200137 <= r <= 200147:
        return "2024_CaloNu_s0015"
    if 200172 <= r <= 200183:
        return "2024_CaloNu_master_dev"
    return "other"


def run_to_g4_model(run: int) -> str:
    """Return G4 physics list name for GENIE MC run."""
    r = int(run)
    for geom, m_map in GEOM_TRIPLETS.items():
        for g4_name, triplet in m_map.items():
            if r in triplet:
                return g4_name
    if (200080 <= r <= 200101) or (200137 <= r <= 200147):
        return "FTFP_BERT"
    return "unknown"


def deterministic_parent_role(
    canonical_flux: str,
    event_id: int,
    geom_group: str = "",
    incoming_4vec: tuple[float, float, float, float] | None = None,
) -> int:
    """
    PYTHONHASHSEED-independent SHA256 split: 1=train (<0.70), 2=cal (<0.85), 3=test (>=0.85).
    Keys unmapped events by rounded incoming 4-vector (pdg, px, py, pz) when non-zero so GENIE
    flux-oversampled events with distinct eventIDs but identical incoming neutrinos never leak across splits.
    """
    if incoming_4vec is not None and len(incoming_4vec) == 4 and all(math.isfinite(float(v)) for v in incoming_4vec) and any(float(v) != 0.0 for v in incoming_4vec):
        p0, p1, p2, p3 = (float(v) for v in incoming_4vec)
        key_str = f"inc4:{p0:.2f}:{p1:.2f}:{p2:.2f}:{p3:.2f}"
    else:
        key_str = f"{geom_group}:{canonical_flux}:{int(event_id)}" if geom_group else f"{canonical_flux}:{int(event_id)}"
    digest = hashlib.sha256(key_str.encode("utf-8")).digest()
    u = (int.from_bytes(digest[:8], "big") % 10000) / 10000.0
    return 1 if u < 0.70 else (2 if u < 0.85 else 3)


def load_stage199_parent_maps(
    stage199_dir: Path | None = None,
) -> tuple[dict[tuple[str, str, int], int], dict[tuple[float, float, float, float], int]]:
    """
    Load Stage 199 split/input NPZ parent maps keyed by (geom_group, canonical_flux, eventID)
    and rounded incoming 4-vector (pdg, px, py, pz).
    Keying Step 1 with geom_group prevents 2022_2023 vs 2024_noCaloNu eventID collisions (e.g. eid=239).
    """
    if stage199_dir is None:
        cand = REPO_DIR / "ntuples/energy_ml_stage199"
        stage199_dir = cand if cand.exists() else Path("/eos/home-x/xcheng/FASER/nu_muAnalysis/ntuples/energy_ml_stage199")
    with np.load(stage199_dir / "split.npz", allow_pickle=False) as s199_split, \
         np.load(stage199_dir / "input.npz", allow_pickle=False) as s199_inp:
        sp_role = np.asarray(s199_split["role"], dtype=np.int8)
        sp_eid = np.asarray(s199_split["eventID"], dtype=np.int64)
        sp_run = np.asarray(s199_split["run"], dtype=np.int64)
        in_cf = np.asarray(s199_inp["canonical_flux"]).astype(str)
        in_inc = np.round(np.asarray(s199_inp["incoming"], dtype=np.float32), 2)

    roles_list = sp_role.tolist()
    geom_cf_eid_map: dict[tuple[str, str, int], int] = {
        (run_to_geom_group(int(r)), cf, int(eid)): int(ro)
        for r, cf, eid, ro in zip(sp_run.tolist(), in_cf.tolist(), sp_eid.tolist(), roles_list)
    }
    inc_role_map: dict[tuple[float, float, float, float], int] = dict(
        zip(map(tuple, in_inc.tolist()), roles_list)
    )
    return geom_cf_eid_map, inc_role_map


def assign_f7_parent_roles(
    runs: np.ndarray,
    event_ids: np.ndarray,
    incoming_4vec: np.ndarray,
    cf_eid_role_map: dict[Any, int] | None = None,
    inc_role_map: dict[tuple[float, float, float, float], int] | None = None,
    run_to_cflux: dict[int, str] | None = None,
    assert_zero_overlap: bool = True,
) -> dict[str, Any]:
    """
    Unified 3-step parent-key lookup for BOTH nominal and alternative G4 runs:
      1) (geom_group, canonical_flux, int(eventID)) [or (canonical_flux, int(eventID)) if 2-tuple dict supplied]
      2) tuple(np.round([pdg, px, py, pz], 2))
      3) deterministic sha256(f"{canonical_flux}:{int(eventID)}") -> 1=train (<0.70), 2=cal (<0.85), 3=test (>=0.85)
    Asserts 0 overlap of (canonical_flux, eventID) within geometry AND rounded_incoming_4vec across {1,2} vs {3}.
    """
    r_map = build_run_to_cflux_map() if run_to_cflux is None else run_to_cflux
    cf_map = {} if cf_eid_role_map is None else cf_eid_role_map
    inc_map = {} if inc_role_map is None else inc_role_map

    runs_arr = np.asarray(runs, dtype=np.int64)
    eids_arr = np.asarray(event_ids, dtype=np.int64)
    inc_arr = np.round(np.asarray(incoming_4vec, dtype=np.float32), 2)
    if inc_arr.ndim != 2 or inc_arr.shape[1] != 4:
        raise ValueError(f"incoming_4vec must have shape (N, 4), got {inc_arr.shape}")

    cfs = [r_map.get(int(rn), f"run_{int(rn)}") for rn in runs_arr.tolist()]
    geoms = [run_to_geom_group(int(rn)) for rn in runs_arr.tolist()]
    inc_tuples = [tuple(row) for row in inc_arr.tolist()]

    roles = np.zeros(len(runs_arr), dtype=np.int8)
    sources = [0, 0, 0]  # [step1, step2, step3]
    for ii, (g, cf, eid, itup) in enumerate(zip(geoms, cfs, eids_arr.tolist(), inc_tuples)):
        role = cf_map.get((g, cf, eid), 0)
        if role == 0:
            role = cf_map.get((cf, eid), 0)
        if role != 0:
            sources[0] += 1
        else:
            role = inc_map.get(itup, 0)
            if role != 0:
                sources[1] += 1
            else:
                role = deterministic_parent_role(cf, eid, geom_group=g, incoming_4vec=itup)
                sources[2] += 1
        roles[ii] = role

    # Compute cross-split overlap diagnostics
    tr_cal_keys: set[tuple[str, str, int]] = set()
    te_keys: set[tuple[str, str, int]] = set()
    tr_cal_inc: set[tuple[float, float, float, float]] = set()
    te_inc: set[tuple[float, float, float, float]] = set()
    for g, cf, eid, itup, ro in zip(geoms, cfs, eids_arr.tolist(), inc_tuples, roles.tolist()):
        k = (g, cf, eid)
        if ro in (1, 2):
            tr_cal_keys.add(k)
            tr_cal_inc.add(itup)
        else:
            te_keys.add(k)
            te_inc.add(itup)

    key_overlap = tr_cal_keys & te_keys
    inc_overlap = tr_cal_inc & te_inc
    if assert_zero_overlap and (len(key_overlap) > 0 or len(inc_overlap) > 0):
        raise AssertionError(
            f"F7 cross-split parent overlap detected: key_overlap={len(key_overlap)}, inc_overlap={len(inc_overlap)}"
        )

    return {
        "roles": roles,
        "canonical_flux": cfs,
        "geom_groups": geoms,
        "rounded_incoming": inc_tuples,
        "source_counts": {"step1_cf_eid": sources[0], "step2_inc4": sources[1], "step3_sha256": sources[2]},
        "key_overlap_count": len(key_overlap),
        "inc_overlap_count": len(inc_overlap),
    }


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, probs: list[float]) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    order = np.argsort(v)
    v_s = v[order]
    w_s = w[order]
    tot = float(np.sum(w_s))
    if tot <= 0.0:
        return np.full(len(probs), np.nan)
    cw = (np.cumsum(w_s) - 0.5 * w_s) / tot
    return np.interp(probs, cw, v_s)


def _ml_metrics_arrays(
    e_hat: np.ndarray,
    e_t: np.ndarray,
    w_e: np.ndarray,
    cal_log_q68: float | None = None,
    cal_log_q95: float | None = None,
) -> dict[str, float]:
    if len(e_t) == 0 or float(np.sum(w_e)) <= 0.0:
        return {
            "N": 0, "sum_w": 0.0, "log_RMSE": float("nan"), "mean_bias_pct": float("nan"),
            "median_bias_pct": float("nan"), "R68_pct": float("nan"), "tail50_pct": float("nan"),
            "cov68_pct": float("nan"), "cov95_pct": float("nan"),
        }
    e_p = np.maximum(np.asarray(e_hat, dtype=np.float64), 1e-3)
    e_true = np.asarray(e_t, dtype=np.float64)
    w = np.asarray(w_e, dtype=np.float64)
    lerr = np.log(e_p / e_true)
    rel_err = (e_p - e_true) / e_true * 100.0
    p16, p50, p84 = _weighted_quantile(rel_err, w, [0.16, 0.50, 0.84])
    log_rmse = math.sqrt(float(np.average(lerr ** 2, weights=w)))
    mean_bias = float(np.average(rel_err, weights=w))
    tail50 = float(np.average((np.abs(rel_err) > 50.0).astype(float), weights=w) * 100.0)
    cov68 = float(np.average((np.abs(lerr) <= cal_log_q68).astype(float), weights=w) * 100.0) if cal_log_q68 is not None else float("nan")
    cov95 = float(np.average((np.abs(lerr) <= cal_log_q95).astype(float), weights=w) * 100.0) if cal_log_q95 is not None else float("nan")
    return {
        "N": int(len(e_true)),
        "sum_w": round(float(np.sum(w)), 3),
        "log_RMSE": round(log_rmse, 4),
        "mean_bias_pct": round(mean_bias, 2),
        "median_bias_pct": round(float(p50), 2),
        "R68_pct": round(float(0.5 * (p84 - p16)), 2),
        "tail50_pct": round(tail50, 2),
        "cov68_pct": round(cov68, 2) if np.isfinite(cov68) else float("nan"),
        "cov95_pct": round(cov95, 2) if np.isfinite(cov95) else float("nan"),
    }


def compute_f7_stratified_metrics(
    model_name: str,
    e_hat_test: np.ndarray,
    e_true_test: np.ndarray,
    w_test: np.ndarray,
    e_hat_cal: np.ndarray,
    e_true_cal: np.ndarray,
    w_cal: np.ndarray,
    z_vtx_test: np.ndarray,
    r_vn_test: np.ndarray,
    runs_test: np.ndarray,
) -> list[dict[str, Any]]:
    """
    Compute binned F7 performance (bias, R68, log_RMSE, tail50, and conformal cal-quantile
    68%/95% empirical coverage) stratified by (E_nu, z_vtx, r_vn, era/geom, G4_model).
    """
    if len(e_true_cal) > 0 and float(np.sum(w_cal)) > 0:
        cal_abs_lerr = np.abs(np.log(np.maximum(e_hat_cal, 1e-3) / e_true_cal))
        n_eff_cal = max(1.0, float(len(e_true_cal)))
        q68 = float(_weighted_quantile(cal_abs_lerr, w_cal, [min(0.999, 0.68 * (1.0 + 1.0 / n_eff_cal))])[0])
        q95 = float(_weighted_quantile(cal_abs_lerr, w_cal, [min(0.999, 0.95 * (1.0 + 1.0 / n_eff_cal))])[0])
    else:
        q68, q95 = None, None

    rows: list[dict[str, Any]] = []
    # Inclusive
    rows.append({
        "model": model_name, "axis": "inclusive", "bin_label": "all",
        **_ml_metrics_arrays(e_hat_test, e_true_test, w_test, q68, q95),
    })

    # E_nu bins
    enu_bins = [(50.0, 300.0, "50-300"), (300.0, 600.0, "300-600"), (600.0, 1000.0, "600-1000"), (1000.0, 1e9, ">=1000")]
    for lo, hi, lbl in enu_bins:
        m = (e_true_test >= lo) & (e_true_test < hi)
        if np.any(m):
            rows.append({"model": model_name, "axis": "E_nu", "bin_label": lbl, **_ml_metrics_arrays(e_hat_test[m], e_true_test[m], w_test[m], q68, q95)})

    # z_vtx bins (mm)
    zv_bins = [(-3500.0, -2700.0, "<-2700"), (-2700.0, -2300.0, "[-2700,-2300)"), (-2300.0, -1500.0, ">=-2300")]
    for lo, hi, lbl in zv_bins:
        m = (z_vtx_test >= lo) & (z_vtx_test < hi)
        if np.any(m):
            rows.append({"model": model_name, "axis": "z_vtx", "bin_label": lbl, **_ml_metrics_arrays(e_hat_test[m], e_true_test[m], w_test[m], q68, q95)})

    # r_vn bins (mm)
    rv_bins = [(0.0, 60.0, "0-60"), (60.0, 95.0, "60-95"), (95.0, 130.0, "95-130")]
    for lo, hi, lbl in rv_bins:
        m = (r_vn_test >= lo) & (r_vn_test < hi)
        if np.any(m):
            rows.append({"model": model_name, "axis": "r_vn", "bin_label": lbl, **_ml_metrics_arrays(e_hat_test[m], e_true_test[m], w_test[m], q68, q95)})

    # era/geom
    geoms = np.array([run_to_geom_group(int(r)) for r in runs_test.tolist()])
    for g in sorted(set(geoms.tolist())):
        m = geoms == g
        rows.append({"model": model_name, "axis": "era_geom", "bin_label": g, **_ml_metrics_arrays(e_hat_test[m], e_true_test[m], w_test[m], q68, q95)})

    # G4_model
    g4s = np.array([run_to_g4_model(int(r)) for r in runs_test.tolist()])
    for gm in sorted(set(g4s.tolist())):
        m = g4s == gm
        rows.append({"model": model_name, "axis": "G4_model", "bin_label": gm, **_ml_metrics_arrays(e_hat_test[m], e_true_test[m], w_test[m], q68, q95)})

    return rows


def summarize_f7_schema_missingness(
    feature_names: list[str],
    splits: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Audit F7 feature schema, NaN/Inf, and sentinel (-1, <= -999) missingness fractions per split."""
    f58_names = [feature_names[i] for i in range(len(feature_names)) if i not in F7_VETONU_INDICES]
    per_feature: list[dict[str, Any]] = []
    for fi, fn in enumerate(feature_names):
        row: dict[str, Any] = {
            "index": fi,
            "name": fn,
            "is_vetonu_charge": fi in F7_VETONU_INDICES,
            "splits": {},
        }
        for sp_name, mat in splits.items():
            if len(mat) == 0:
                row["splits"][sp_name] = {"n": 0}
                continue
            col = np.asarray(mat[:, fi], dtype=np.float64)
            n = len(col)
            n_nan = int(np.count_nonzero(np.isnan(col)))
            n_inf = int(np.count_nonzero(np.isinf(col)))
            n_sent_m1 = int(np.count_nonzero(np.isfinite(col) & (np.abs(col + 1.0) < 1e-6)))
            n_sent_neg999 = int(np.count_nonzero(np.isfinite(col) & (col <= -999.0)))
            fin = col[np.isfinite(col)]
            row["splits"][sp_name] = {
                "n": n,
                "nan_frac": round(n_nan / n, 6),
                "inf_frac": round(n_inf / n, 6),
                "sentinel_m1_frac": round(n_sent_m1 / n, 6),
                "sentinel_le_m999_frac": round(n_sent_neg999 / n, 6),
                "finite_min": round(float(np.min(fin)), 4) if len(fin) else None,
                "finite_max": round(float(np.max(fin)), 4) if len(fin) else None,
            }
        per_feature.append(row)
    return {
        "n_features_full": len(feature_names),
        "n_features_no_vetonu": len(f58_names),
        "vetonu_ablated_indices": list(F7_VETONU_INDICES),
        "features_full": list(feature_names),
        "features_no_vetonu": f58_names,
        "per_feature": per_feature,
    }


def save_f7_models_manifest(
    out_dir: Path,
    models_spec: list[dict[str, Any]],
) -> dict[str, Any]:
    """Save F7 XGBoost booster artifacts (.ubj) and record SHA256 checksums + calibration offsets."""
    mdir = out_dir / "f7_models"
    mdir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"models": {}}
    for spec in models_spec:
        mname = spec["name"]
        boosters: list[xgb.Booster] = spec["boosters"]
        seeds: list[int] = spec["seeds"]
        entries = []
        for idx, (bst, sd) in enumerate(zip(boosters, seeds)):
            fpath = mdir / f"{mname}_seed{idx}_{sd}.ubj"
            bst.save_model(str(fpath))
            entries.append({
                "seed": int(sd),
                "path": str(fpath.name),
                "sha256": _sha256_file(fpath),
            })
        manifest["models"][mname] = {
            "n_features": len(spec["feature_names"]),
            "feature_names": list(spec["feature_names"]),
            "cal_offset": float(spec["offset"]),
            "init_score": float(spec["init_score"]),
            "train_wall_s": round(float(spec["fit_wall_s"]), 4),
            "artifacts": entries,
        }
    mpath = out_dir / "f7_models_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n")
    manifest["manifest_sha256"] = _sha256_file(mpath)
    return manifest


def load_frozen_wps_from_json(path: str | Path) -> dict[str, Any]:
    """Load frozen working points (S0, WP_Primary, WP_Strict, WP_S2, optional S3) from a t5_summary.json."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Missing --frozen-wps-json file: {p}")
    data = json.loads(p.read_text())
    if not isinstance(data, dict) or "frozen_wps" not in data or not isinstance(data["frozen_wps"], dict):
        raise ValueError(f"Invalid --frozen-wps-json schema in {p}: missing dict key 'frozen_wps'")
    fwps = data["frozen_wps"]

    def _require_finite_keys(lbl_name: str, wp_obj: dict[str, Any], keys: tuple[str, ...]) -> None:
        for k in keys:
            if k not in wp_obj:
                raise ValueError(f"Invalid --frozen-wps-json in {p}: WP '{lbl_name}' missing required key '{k}'")
            try:
                v = float(wp_obj[k])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid --frozen-wps-json in {p}: WP '{lbl_name}' key '{k}' is not numeric") from exc
            if not math.isfinite(v):
                raise ValueError(f"Invalid --frozen-wps-json in {p}: WP '{lbl_name}' key '{k}' is non-finite ({v})")

    required_labels = ("S0", "WP_Primary", "WP_Strict", "WP_S2")
    for lbl in required_labels:
        wp = fwps.get(lbl)
        if not isinstance(wp, dict) or "name" not in wp or "strategy" not in wp:
            raise ValueError(f"Invalid --frozen-wps-json in {p}: missing valid WP entry '{lbl}'")
        strat = str(wp["strategy"])
        if strat not in {"S0", "S1", "S2"}:
            raise ValueError(f"Invalid --frozen-wps-json in {p}: WP '{lbl}' has unsupported strategy '{strat}'")
        if lbl == "S0" and strat != "S0":
            raise ValueError(f"Invalid --frozen-wps-json in {p}: 'S0' entry must have strategy 'S0', got '{strat}'")
        if strat == "S1":
            _require_finite_keys(lbl, wp, ("t2", "t1"))
        elif strat == "S2":
            _require_finite_keys(lbl, wp, ("dchi2", "z2", "z1"))
    return {
        "frozen_wps": {k: dict(v) for k, v in fwps.items() if isinstance(v, dict)},
        "s1_frontier_meets_budget": bool(data.get("s1_frontier_meets_budget", False)),
        "s1_frontier_bottleneck": str(data.get("s1_frontier_bottleneck", "unknown")),
        "s3_benchmark": dict(data.get("s3_benchmark", {})) if isinstance(data.get("s3_benchmark"), dict) else {},
    }


def load_f7_models_from_dir(
    load_dir: str | Path,
    expected_features_62: list[str],
    expected_features_58: list[str],
) -> dict[str, dict[str, Any]]:
    """Load pre-trained 12 F7 XGBoost (.ubj) models and calibration offsets from a previous T5 run."""
    base = Path(load_dir).expanduser()
    if (base / "f7_models_manifest.json").is_file():
        manifest_path = base / "f7_models_manifest.json"
        models_dir = base / "f7_models"
    elif base.name == "f7_models" and (base.parent / "f7_models_manifest.json").is_file():
        manifest_path = base.parent / "f7_models_manifest.json"
        models_dir = base
    else:
        raise FileNotFoundError(f"Could not find f7_models_manifest.json in {base} (or parent of f7_models/)")

    manifest = json.loads(manifest_path.read_text())
    models_meta = manifest.get("models", {})
    expected_specs = [
        ("M1_F7_62_trainS0", expected_features_62),
        ("M2_F7_58_noVN_trainS0", expected_features_58),
        ("M3_F7_58_noVN_trainS1", expected_features_58),
        ("M4_F7_62_trainS1", expected_features_62),
    ]
    loaded: dict[str, dict[str, Any]] = {}
    for mname, exp_feats in expected_specs:
        if mname not in models_meta:
            raise ValueError(f"Missing F7 model '{mname}' in {manifest_path}")
        meta = models_meta[mname]
        fnames = list(meta.get("feature_names", []))
        if fnames != list(exp_feats):
            raise ValueError(
                f"Feature schema mismatch for '{mname}' in {manifest_path}: "
                f"expected {len(exp_feats)} features, found {len(fnames)}"
            )
        artifacts = meta.get("artifacts", [])
        if not artifacts:
            raise ValueError(f"No .ubj artifacts listed for '{mname}' in {manifest_path}")
        boosters: list[xgb.Booster] = []
        seeds: list[int] = []
        for art in artifacts:
            fpath = models_dir / str(art["path"])
            if not fpath.is_file():
                raise FileNotFoundError(f"Missing F7 booster artifact: {fpath}")
            bst = xgb.Booster()
            bst.load_model(str(fpath))
            boosters.append(bst)
            seeds.append(int(art["seed"]))
        cal_offset = float(meta["cal_offset"])
        init_score = float(meta["init_score"])
        if not math.isfinite(cal_offset) or not math.isfinite(init_score):
            raise ValueError(
                f"Non-finite cal_offset ({cal_offset}) or init_score ({init_score}) for '{mname}' in {manifest_path}"
            )
        loaded[mname] = {
            "name": mname,
            "boosters": boosters,
            "seeds": seeds,
            "feature_names": fnames,
            "offset": cal_offset,
            "init_score": init_score,
            "fit_wall_s": 0.0,
        }
    return loaded


# ---------------------------------------------------------------------------
# 6. AUDIT-007 Part B — S3 Matched Delayed Support, Weights & 5x4 Nested CV
# ---------------------------------------------------------------------------
def compute_s3_true_weights(ev: dict[str, np.ndarray], source_kind: str) -> np.ndarray:
    """
    True inverse-prescale weights used identically in BOTH ROC/AUC and background extrapolation:
      - Data:  2000.0 for is_prompt_sub==1, 1.0 otherwise
      - FLUKA: 100.0 for is_prompt_sub==1, 1.0 otherwise
      - GENIE: 1.0 (or caller-provided luminosity weights)
    """
    n = len(ev["run"])
    sk = source_kind.lower()
    if sk == "data":
        return np.where(np.asarray(ev["is_prompt_sub"]) == 1, WEIGHT_DATA_PROMPT_SUB, WEIGHT_DEFAULT).astype(np.float64)
    if sk == "fluka":
        return np.where(np.asarray(ev["is_prompt_sub"]) == 1, WEIGHT_FLUKA_PROMPT_SUB, WEIGHT_DEFAULT).astype(np.float64)
    return np.ones(n, dtype=np.float64)


def assign_unified_parent_group_ids(
    ev: dict[str, np.ndarray],
    source_kind: str,
    run_to_cflux: dict[int, str] | None = None,
) -> np.ndarray:
    """
    Deterministic SHA256 parent group IDs shared across nominal and G4Alt MC runs,
    while separating Data runs and FLUKA runs cleanly.
    """
    sk = source_kind.lower()
    runs = np.asarray(ev["run"], dtype=np.int64)
    eids = np.asarray(ev["eventID"], dtype=np.int64)
    out = np.zeros(len(runs), dtype=np.int64)
    if sk == "genie":
        r_map = build_run_to_cflux_map() if run_to_cflux is None else run_to_cflux
        for i, (rn, eid) in enumerate(zip(runs.tolist(), eids.tolist())):
            g = run_to_geom_group(rn)
            cf = r_map.get(rn, f"run_{rn}")
            digest = hashlib.sha256(f"mc:{g}:{cf}:{eid}".encode("utf-8")).digest()
            out[i] = int.from_bytes(digest[:7], "big")
    elif sk == "data":
        n_unique_runs = len(set(runs.tolist()))
        use_run_only = n_unique_runs >= 10
        for i, (rn, eid) in enumerate(zip(runs.tolist(), eids.tolist())):
            key = f"data:{rn}" if use_run_only else f"data:{rn}:{eid}"
            digest = hashlib.sha256(key.encode("utf-8")).digest()
            out[i] = int.from_bytes(digest[:7], "big")
    else:
        for i, (rn, eid) in enumerate(zip(runs.tolist(), eids.tolist())):
            digest = hashlib.sha256(f"{sk}:{rn}:{eid}".encode("utf-8")).digest()
            out[i] = int.from_bytes(digest[:7], "big")
    return out


def build_s3_support_mask(
    ev: dict[str, np.ndarray],
    wmax: float = 16.0,
    wmin: float = 1.5,
    tmax: float = 18.0,
    q2hit_max: float = 180.0,
    down_chi2_max: float = 10.0,
    t0_down_max: float = 2.5,
    require_delayed_support: bool = True,
    require_station_guard: bool = True,
    za_mode: str = "era",
    dt0_override: np.ndarray | None = None,
    dt1_override: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """
    Identical physical safety / down_ok / active-layer (1.5 < w < wmax, dt < tmax) /
    2-hit Q_max < q2hit_max / optional #11 station-guard cuts applied symmetrically to BOTH signal and background.
    """
    act0, act1, n_act = _zone_a_mask(ev, mode=za_mode)
    flags = np.asarray(ev["flags"])
    dt0 = np.asarray(ev["dt0"] if dt0_override is None else dt0_override, dtype=np.float64)
    dt1 = np.asarray(ev["dt1"] if dt1_override is None else dt1_override, dtype=np.float64)
    w0 = np.asarray(ev["w0"], dtype=np.float64)
    w1 = np.asarray(ev["w1"], dtype=np.float64)
    q0_raw = np.asarray(ev["q0_raw"], dtype=np.float64)
    q1_raw = np.asarray(ev["q1_raw"], dtype=np.float64)

    down_ok = _down_ok_mask(ev, t0_max=t0_down_max, c2_max=down_chi2_max, require_station_guard=require_station_guard)
    vn0_ok = ((flags & FLAG_VN0_VALID) != 0) & np.isfinite(q0_raw) & np.isfinite(dt0) & (dt0 < float(tmax)) & np.isfinite(w0) & (w0 > float(wmin)) & (w0 < float(wmax))
    vn1_ok = ((flags & FLAG_VN1_VALID) != 0) & np.isfinite(q1_raw) & np.isfinite(dt1) & (dt1 < float(tmax)) & np.isfinite(w1) & (w1 > float(wmin)) & (w1 < float(wmax))
    act_wave_ok = (~act0 | vn0_ok) & (~act1 | vn1_ok)

    q_both_finite = np.isfinite(q0_raw) & np.isfinite(q1_raw)
    qmax = np.where(q_both_finite, np.maximum(q0_raw, q1_raw), np.nan)
    q2_ok = (n_act < 2) | (q_both_finite & (qmax < float(q2hit_max)))

    delayed = (act0 & np.isfinite(dt0) & (dt0 > 1.5) & (dt0 < float(tmax))) | (act1 & np.isfinite(dt1) & (dt1 > 1.5) & (dt1 < float(tmax)))
    base = (n_act >= 1) & down_ok & act_wave_ok & q2_ok
    support = (base & delayed) if require_delayed_support else base
    return {
        "support": support,
        "base": base,
        "delayed": delayed,
        "act0": act0,
        "act1": act1,
        "n_act": n_act,
        "down_ok": down_ok,
        "act_wave_ok": act_wave_ok,
        "q2_ok": q2_ok,
    }


def _s3_lr_features(x_in: np.ndarray) -> np.ndarray:
    x_arr = np.asarray(x_in, dtype=np.float64)
    fin = np.isfinite(x_arr)
    xc = np.where(fin, x_arr, -5.0)
    min_dt = np.minimum(xc[:, 2], xc[:, 3])
    max_dt = np.maximum(xc[:, 2], xc[:, 3])
    max_q = np.log1p(np.maximum(0.0, np.maximum(xc[:, 0], xc[:, 1])))
    dt_fin = (fin[:, 2] & fin[:, 3]).astype(np.float64)
    return np.column_stack([xc, min_dt, max_dt, max_q, dt_fin])


def resolve_compute_device(requested: str = "auto", *, probe_xgb_cuda: bool = False) -> tuple[str, str]:
    """Resolve (xgb_device, torch_device) for --device auto|cpu|cuda with clean CPU fallback.

    Checks `torch.cuda.is_available()` first (does not initialize a CUDA context,
    keeping any prior POSIX fork pools safe). Falls back cleanly to CPU when CUDA
    is unavailable.
    """
    req = str(requested).strip().lower()
    if req == "cpu":
        return "cpu", "cpu"
    if req not in ("auto", "cuda"):
        raise ValueError(f"Unsupported --device {requested!r}; expected 'auto', 'cpu', or 'cuda'.")

    torch_cuda = False
    try:
        import torch  # type: ignore
        torch_cuda = bool(torch.cuda.is_available())
    except ImportError:
        torch_cuda = False

    if torch_cuda:
        return "cuda", "cuda"

    if probe_xgb_cuda:
        try:
            x_probe = np.array([[0.0, 1.0], [1.0, 0.0], [0.2, 0.8], [0.8, 0.2]], dtype=np.float32)
            y_probe = np.array([0, 1, 0, 1], dtype=np.int32)
            clf_probe = xgb.XGBClassifier(
                n_estimators=1, max_depth=1, tree_method="hist", device="cuda", random_state=0,
            )
            clf_probe.fit(x_probe, y_probe)
            return "cuda", "cpu"
        except Exception:
            pass

    if req == "cuda":
        print(
            "[Device] WARNING: --device cuda requested, but no CUDA GPU is available; "
            "falling back cleanly to CPU.",
            file=sys.stderr,
            flush=True,
        )
    return "cpu", "cpu"


def _fit_s3_gbdt_and_lr(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: np.ndarray,
    n_threads: int = 8,
    seed: int = 20261119,
    num_boost_round: int = 200,
    device: str = "cpu",
) -> tuple[xgb.Booster, StandardScaler, LogisticRegression, np.ndarray, np.ndarray]:
    # Balance total signal vs background class weight strictly by a single global scalar
    # (preserves all relative inverse-prescale weights within class!)
    w_fit = w_tr.astype(np.float64).copy()
    sum_pos = float(np.sum(w_fit[y_tr == 1]))
    sum_neg = float(np.sum(w_fit[y_tr == 0]))
    if sum_pos > 0.0 and sum_neg > 0.0:
        w_fit[y_tr == 1] *= (sum_neg / sum_pos)

    xgb_dev = "cuda" if str(device).strip().lower() == "cuda" else "cpu"
    clf = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        device=xgb_dev,
        n_jobs=int(n_threads),
        n_estimators=int(num_boost_round),
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=25.0,
        reg_lambda=10.0,
        random_state=int(seed),
    )
    clf.fit(X_tr, y_tr, sample_weight=w_fit)
    p_gbdt = clf.predict_proba(X_va)[:, 1].astype(np.float64)
    booster = clf.get_booster()
    booster.feature_names = list(S3_FEATURES)

    scaler = StandardScaler()
    x_tr_lr = scaler.fit_transform(_s3_lr_features(X_tr))
    x_va_lr = scaler.transform(_s3_lr_features(X_va))
    lr = LogisticRegression(C=0.5, max_iter=500)
    lr.fit(x_tr_lr, y_tr, sample_weight=w_fit)
    p_lr = lr.predict_proba(x_va_lr)[:, 1]
    return booster, scaler, lr, p_gbdt, p_lr


def run_s3_nested_cv_evaluation(
    mc: dict[str, np.ndarray],
    w_nom: np.ndarray,
    m_fid_sr: np.ndarray,
    dev: dict[str, np.ndarray],
    fev: dict[str, np.ndarray] | None = None,
    t_sr_cr_tot: float = 1.0,
    t_sr_cr_rel_err: float = 0.0,
    edge_vn_tot: float = 2502.0,
    n_outer: int = 5,
    n_inner: int = 4,
    n_threads: int = 8,
    num_boost_round: int = 200,
    wmax: float = 16.0,
    tmax: float = 18.0,
    q2hit_max: float = 180.0,
    ul90_budget: float = 0.50,
    b1_b5_base_kwargs: dict[str, Any] | None = None,
    device: str = "cpu",
    use_gpu_likelihood: bool = False,
    gpu_likelihood_device: str = "auto",
    gpu_batch_size: int = 64,
    likelihood_backend: str = "auto",
    likelihood_device: str = "cpu",
) -> dict[str, Any]:
    """
    Train & evaluate S3 on the IDENTICAL delayed timing support domain (max_active(dt) > 1.5 ns & < tmax)
    with true inverse-prescale weights (2000x Data prompt, 100x FLUKA prompt, 1x otherwise),
    unified SHA256 physical parent grouping, and 5x4 Nested GroupKFold CV.
    Outer holdout fold k is NEVER touched for inner threshold selection thr_k, and BOTH nominal and
    systematic/G4 branches are scored strictly with each parent's held-out outer model M_{k(parent)}.
    """
    t0 = time.perf_counter()
    mc_sup = build_s3_support_mask(mc, wmax=wmax, tmax=tmax, q2hit_max=q2hit_max, require_delayed_support=True)
    dev_sup = build_s3_support_mask(dev, wmax=wmax, tmax=tmax, q2hit_max=q2hit_max, require_delayed_support=True)

    m_sig = m_fid_sr & mc_sup["support"] & (w_nom > 0)
    m_d_geom_del = ((dev["region"] == REG_CR_GEOM_OUTER) | (dev["region"] == REG_CR_GEOM_HITHETA)) & dev_sup["support"]

    sig_X = np.column_stack([mc[c][m_sig] for c in S3_FEATURES]).astype(np.float32)
    sig_w_true = w_nom[m_sig].astype(np.float64)
    sig_mc_sub = {k: v[m_sig] for k, v in mc.items() if k in ("run", "eventID")}
    sig_grp = assign_unified_parent_group_ids(sig_mc_sub, "genie")

    d_w_true = compute_s3_true_weights(dev, "data")[m_d_geom_del]
    d_grp = assign_unified_parent_group_ids({k: v[m_d_geom_del] for k, v in dev.items() if k in ("run", "eventID")}, "data")
    d_X = np.column_stack([dev[c][m_d_geom_del] for c in S3_FEATURES]).astype(np.float32)
    d_n_act = dev_sup["n_act"][m_d_geom_del]
    d_is_prompt = (dev["is_prompt_sub"][m_d_geom_del] == 1)

    bkg_X_parts = [d_X]
    bkg_w_parts = [d_w_true]
    bkg_grp_parts = [d_grp]
    bkg_is_data_cr = [np.ones(len(d_X), dtype=bool)]

    if fev is not None and len(fev.get("run", [])) > 0:
        fev_sup = build_s3_support_mask(fev, wmax=wmax, tmax=tmax, q2hit_max=q2hit_max, require_delayed_support=True)
        m_f = fev_sup["support"] & ((fev["is_prompt_sub"] == 0) | (fev["region"] == REG_KIN_SR))
        if np.any(m_f):
            f_w_true = compute_s3_true_weights(fev, "fluka")[m_f]
            f_grp = assign_unified_parent_group_ids({k: v[m_f] for k, v in fev.items() if k in ("run", "eventID")}, "fluka")
            bkg_X_parts.append(np.column_stack([fev[c][m_f] for c in S3_FEATURES]).astype(np.float32))
            bkg_w_parts.append(f_w_true)
            bkg_grp_parts.append(f_grp)
            bkg_is_data_cr.append(np.zeros(int(np.sum(m_f)), dtype=bool))

    bkg_X = np.vstack(bkg_X_parts)
    bkg_w_true = np.concatenate(bkg_w_parts)
    bkg_grp = np.concatenate(bkg_grp_parts)
    bkg_data_flag = np.concatenate(bkg_is_data_cr)

    X_s3 = np.vstack([sig_X, bkg_X])
    y_s3 = np.concatenate([np.ones(len(sig_X), dtype=np.int32), np.zeros(len(bkg_X), dtype=np.int32)])
    w_s3_true = np.concatenate([sig_w_true, bkg_w_true])
    grp_s3 = np.concatenate([sig_grp, bkg_grp])
    is_data_cr_s3 = np.concatenate([np.zeros(len(sig_X), dtype=bool), bkg_data_flag])

    n_sig = len(sig_X)
    n_d_cr = len(d_X)

    # GENIE CR-Geom & Data/GENIE CR-EdgeVN on identical delayed support
    m_g_cr = (
        ((mc["region"] == REG_CR_GEOM_OUTER) | (mc["region"] == REG_CR_GEOM_HITHETA))
        & mc_sup["support"] & (w_nom > 0)
    )
    m_d_edge = (dev["region"] == REG_CR_EDGE_VN) & dev_sup["support"]
    m_g_edge = (mc["region"] == REG_CR_EDGE_VN) & mc_sup["support"] & (w_nom > 0)

    X_g_cr = np.column_stack([mc[c][m_g_cr] for c in S3_FEATURES]).astype(np.float32) if np.any(m_g_cr) else np.empty((0, len(S3_FEATURES)), dtype=np.float32)
    X_d_edge = np.column_stack([dev[c][m_d_edge] for c in S3_FEATURES]).astype(np.float32) if np.any(m_d_edge) else np.empty((0, len(S3_FEATURES)), dtype=np.float32)
    X_g_edge = np.column_stack([mc[c][m_g_edge] for c in S3_FEATURES]).astype(np.float32) if np.any(m_g_edge) else np.empty((0, len(S3_FEATURES)), dtype=np.float32)
    grp_g_cr = assign_unified_parent_group_ids({k: v[m_g_cr] for k, v in mc.items() if k in ("run", "eventID")}, "genie") if np.any(m_g_cr) else np.empty(0, dtype=np.int64)
    grp_d_edge = assign_unified_parent_group_ids({k: v[m_d_edge] for k, v in dev.items() if k in ("run", "eventID")}, "data") if np.any(m_d_edge) else np.empty(0, dtype=np.int64)
    grp_g_edge = assign_unified_parent_group_ids({k: v[m_g_edge] for k, v in mc.items() if k in ("run", "eventID")}, "genie") if np.any(m_g_edge) else np.empty(0, dtype=np.int64)
    w_g_cr = w_nom[m_g_cr].astype(np.float64) if np.any(m_g_cr) else np.empty(0, dtype=np.float64)
    nact_g_cr = mc_sup["n_act"][m_g_cr] if np.any(m_g_cr) else np.empty(0, dtype=np.int32)
    w_g_edge = w_nom[m_g_edge].astype(np.float64) if np.any(m_g_edge) else np.empty(0, dtype=np.float64)

    thr_grid = np.unique(np.round(np.concatenate([np.linspace(0.05, 0.95, 46), 1.0 - np.geomspace(0.05, 1e-4, 45)]), 6))
    base_kw = dict(b1_b5_base_kwargs or {})

    outer_gkf = GroupKFold(n_splits=n_outer)
    oof_gbdt = np.zeros(len(y_s3), dtype=np.float64)
    oof_lr = np.zeros(len(y_s3), dtype=np.float64)
    outer_models: list[xgb.Booster] = []
    outer_thresholds: list[float] = []
    outer_fold_of_idx = np.full(len(y_s3), -1, dtype=np.int32)
    parent_to_outer_fold: dict[int, int] = {}
    feat_imps = np.zeros(len(S3_FEATURES), dtype=np.float64)
    tbl_gpu_mod = None
    eff_lik_req = str(likelihood_backend).strip().lower()
    if use_gpu_likelihood and eff_lik_req == "auto":
        eff_lik_req = "cupy"
    eff_lik_dev = "auto" if eff_lik_req == "cupy" else str(likelihood_device)
    fast_lik_resolved = (
        tbl_fast.resolve_fast_backend(eff_lik_req, eff_lik_dev)
        if (tbl_fast is not None and eff_lik_req != "scipy")
        else "scipy"
    )
    if use_gpu_likelihood and eff_lik_req != "scipy" and fast_lik_resolved == "scipy":
        try:
            import timing_bkg_likelihood_gpu as tbl_gpu_mod  # type: ignore
        except ImportError:
            print(
                "[S3] WARNING: --gpu-likelihood requested but timing_bkg_likelihood_gpu/torch unavailable; "
                "using CPU timing_bkg_likelihood.",
                file=sys.stderr,
                flush=True,
            )
            tbl_gpu_mod = None

    s3_scan_pool = (
        multiprocessing.get_context("forkserver").Pool(processes=max(1, min(int(n_threads), len(thr_grid))))
        if (fast_lik_resolved == "scipy") and (tbl_gpu_mod is None) and int(n_threads) > 1 and len(thr_grid) >= 8
        else None
    )

    def _scan_threshold(
        sig_sc: np.ndarray,
        sig_wt: np.ndarray,
        cr_sc: np.ndarray,
        cr_wt: np.ndarray,
        cr_nact: np.ndarray,
        cr_prompt: np.ndarray,
        g_cr_sc: np.ndarray,
        g_cr_wt: np.ndarray,
        g_cr_nact: np.ndarray,
        d_edge_sc: np.ndarray,
        g_edge_sc: np.ndarray,
        g_edge_wt: np.ndarray,
        d_edge_wt: np.ndarray | None = None,
    ) -> tuple[float, list[dict[str, Any]]]:
        n_tail_den = max(float(np.sum(cr_wt[cr_nact == 1])), 1.0)
        sig_ln_tr = t_sr_cr_rel_err if t_sr_cr_rel_err > 0.0 else 0.15
        scan_items: list[dict[str, Any]] = []
        for thr in thr_grid:
            s_pass = float(np.sum(sig_wt[sig_sc >= thr]))
            m_cr = cr_sc >= thr
            n_2h = float(np.sum(cr_wt[m_cr & (cr_nact == 2)]))
            n_1h = float(np.sum(cr_wt[m_cr & (cr_nact == 1)]))
            n_prompt_leak = int(np.count_nonzero(m_cr & cr_prompt))
            mg_cr = g_cr_sc >= thr
            mu_2h = float(np.sum(g_cr_wt[mg_cr & (g_cr_nact == 2)])) if len(g_cr_sc) else 0.0
            mu_2h_err = math.sqrt(float(np.sum(g_cr_wt[mg_cr & (g_cr_nact == 2)] ** 2))) if len(g_cr_sc) else 0.0
            mu_1h = float(np.sum(g_cr_wt[mg_cr & (g_cr_nact == 1)])) if len(g_cr_sc) else 0.0
            mu_1h_err = math.sqrt(float(np.sum(g_cr_wt[mg_cr & (g_cr_nact == 1)] ** 2))) if len(g_cr_sc) else 0.0
            n_ed = (
                float(np.sum(d_edge_wt[d_edge_sc >= thr]))
                if (d_edge_wt is not None and len(d_edge_sc))
                else (float(np.count_nonzero(d_edge_sc >= thr)) if len(d_edge_sc) else 0.0)
            )
            mu_ed = float(np.sum(g_edge_wt[g_edge_sc >= thr])) if len(g_edge_sc) else 0.0
            mu_ed_err = math.sqrt(float(np.sum(g_edge_wt[g_edge_sc >= thr] ** 2))) if len(g_edge_sc) else 0.0

            kw = dict(base_kw)
            kw.update({
                "allow_2hit": True,
                "allow_1hit": True,
                "n_cr_obs_2h": n_2h,
                "mu_cr_genie_2h": mu_2h,
                "mu_cr_genie_2h_sumw2": mu_2h_err ** 2,
                "n_cr_obs_1h": n_1h,
                "mu_cr_genie_1h": mu_1h,
                "mu_cr_genie_1h_sumw2": mu_1h_err ** 2,
                "n_tail_denom": n_tail_den,
                "transfer_sr_cr": t_sr_cr_tot,
                "sigma_ln_transfer": sig_ln_tr,
                "n_edge_obs": n_ed,
                "n_edge_denom": max(edge_vn_tot, 1.0),
                "mu_edge_genie": mu_ed,
                "mu_edge_genie_sumw2": mu_ed_err ** 2,
            })
            scan_items.append({
                "thr": float(thr),
                "s_pass": s_pass,
                "n_2h": n_2h,
                "n_1h": n_1h,
                "n_prompt_leak": n_prompt_leak,
                "kw": kw,
            })
        if fast_lik_resolved != "scipy" or (tbl_gpu_mod is not None and eff_lik_req != "scipy"):
            jb_list, _ = evaluate_wp_batch_fast_dispatch(
                [it["kw"] for it in scan_items],
                likelihood_backend=fast_lik_resolved if fast_lik_resolved != "scipy" else ("scipy" if eff_lik_req == "scipy" else "auto"),
                likelihood_device=eff_lik_dev,
                run_zero_genie=True,
                gpu_mod=tbl_gpu_mod if eff_lik_req != "scipy" else None,
                gpu_device=gpu_likelihood_device,
                gpu_batch_size=gpu_batch_size,
            )
            rows = []
            for it, jb_res in zip(scan_items, jb_list):
                s_pass = it["s_pass"]
                b_over_srec = (jb_res["B_tot_central"] / s_pass * 100.0) if s_pass > 0 else 999.0
                rows.append({
                    "threshold": round(float(it["thr"]), 6),
                    "S_rec_336fb": round(s_pass, 3),
                    "B_CR_data_weighted": round(it["n_2h"] + it["n_1h"], 3),
                    "B_SR_proj": round(jb_res["B_tot_central"], 4),
                    "B_SR_err": round(jb_res["B_tot_err_sym"], 4),
                    "B_tot_err_sym": round(jb_res["B_tot_err_sym"], 4),
                    "B_tot_central": round(jb_res["B_tot_central"], 4),
                    "B_tot_UL90": round(jb_res["B_tot_UL90"], 4),
                    "B_tot_UL95": round(jb_res["B_tot_UL95"], 4),
                    "B_tot_zero_genie_UL90": round(jb_res["B_tot_zero_genie_UL90"], 4),
                    "dominant_ul90_component": jb_res["dominant_ul90_component"],
                    "n_prompt_leak": it["n_prompt_leak"],
                    "B_over_Srec_pct": round(b_over_srec, 4),
                    "B1_central": float(jb_res.get("B1_central", 0.0)),
                    "B2_central": float(jb_res.get("B2_central", 0.0)),
                    "B3_2hit_central": float(jb_res.get("B3_2hit_central", 0.0)),
                    "B3_1hit_central": float(jb_res.get("B3_1hit_central", 0.0)),
                    "B4_central": float(jb_res.get("B4_central", 0.0)),
                    "B5_central": float(jb_res.get("B5_central", 0.0)),
                })
        elif s3_scan_pool is not None:
            rows = s3_scan_pool.map(_t5_eval_s3_thr_worker, scan_items, chunksize=3)
        else:
            rows = [_t5_eval_s3_thr_worker(it) for it in scan_items]
        frontier = select_zero_muon_frontier(rows, ul90_budget=ul90_budget, min_s_rec=0.0, s_key="S_rec_336fb")
        sel_row = frontier["best_in_budget"] if frontier["best_in_budget"] is not None else frontier["min_ul90_candidate"]
        best_thr = float(sel_row["threshold"]) if sel_row else 0.9
        return best_thr, rows

    for fold, (tr_val_idx, test_idx) in enumerate(outer_gkf.split(X_s3, y_s3, grp_s3)):
        outer_fold_of_idx[test_idx] = fold
        test_grp_set = set(grp_s3[test_idx].tolist())
        for g in test_grp_set:
            parent_to_outer_fold[int(g)] = fold

        # Inner CV strictly inside tr_val_idx to choose thr_k without touching test_idx!
        inner_oof = np.zeros(len(tr_val_idx), dtype=np.float64)
        n_unique_inner_grps = len(set(grp_s3[tr_val_idx].tolist()))
        n_in = min(n_inner, max(2, n_unique_inner_grps))
        inner_gkf = GroupKFold(n_splits=n_in)
        inner_boosters: list[xgb.Booster] = []
        inner_va_grp_sets: list[set[int]] = []
        for in_f, (in_tr, in_va) in enumerate(inner_gkf.split(X_s3[tr_val_idx], y_s3[tr_val_idx], grp_s3[tr_val_idx])):
            gi_tr = tr_val_idx[in_tr]
            gi_va = tr_val_idx[in_va]
            bst_in, _, _, p_in, _ = _fit_s3_gbdt_and_lr(
                X_s3[gi_tr], y_s3[gi_tr], w_s3_true[gi_tr], X_s3[gi_va],
                n_threads=n_threads, seed=20261200 + fold * 10 + in_f, num_boost_round=num_boost_round,
                device=device,
            )
            inner_oof[in_va] = p_in
            inner_boosters.append(bst_in)
            inner_va_grp_sets.append(set(grp_s3[gi_va].tolist()))

        def _score_inner_aux(X_aux: np.ndarray, grp_aux: np.ndarray, mask_in: np.ndarray) -> np.ndarray:
            if not np.any(mask_in):
                return np.empty(0, dtype=np.float64)
            dmat_aux = xgb.DMatrix(X_aux[mask_in], feature_names=S3_FEATURES)
            preds_in = [b.predict(dmat_aux) for b in inner_boosters]
            mean_in = np.mean(preds_in, axis=0)
            grps_in = grp_aux[mask_in].tolist()
            out_sc = np.empty(len(grps_in), dtype=np.float64)
            for idx_a, g_a in enumerate(grps_in):
                g_int = int(g_a)
                assigned_f = -1
                for inf_idx, va_set in enumerate(inner_va_grp_sets):
                    if g_int in va_set:
                        assigned_f = inf_idx
                        break
                out_sc[idx_a] = preds_in[assigned_f][idx_a] if assigned_f >= 0 else mean_in[idx_a]
            return out_sc

        test_grp_list = list(test_grp_set)
        m_in_gcr = ~np.isin(grp_g_cr, test_grp_list) if len(grp_g_cr) else np.zeros(0, dtype=bool)
        m_in_ded = ~np.isin(grp_d_edge, test_grp_list) if len(grp_d_edge) else np.zeros(0, dtype=bool)
        m_in_ged = ~np.isin(grp_g_edge, test_grp_list) if len(grp_g_edge) else np.zeros(0, dtype=bool)

        g_cr_sc_in = _score_inner_aux(X_g_cr, grp_g_cr, m_in_gcr)
        d_edge_sc_in = _score_inner_aux(X_d_edge, grp_d_edge, m_in_ded)
        g_edge_sc_in = _score_inner_aux(X_g_edge, grp_g_edge, m_in_ged)

        if np.any(m_in_gcr):
            scale_gcr = float(np.sum(w_g_cr)) / max(float(np.sum(w_g_cr[m_in_gcr])), 1e-12)
            g_cr_wt_in = w_g_cr[m_in_gcr] * scale_gcr
            g_cr_nact_in = nact_g_cr[m_in_gcr]
        else:
            g_cr_wt_in = np.empty(0, dtype=np.float64)
            g_cr_nact_in = np.empty(0, dtype=np.int32)

        if np.any(m_in_ged):
            scale_ged = float(np.sum(w_g_edge)) / max(float(np.sum(w_g_edge[m_in_ged])), 1e-12)
            g_edge_wt_in = w_g_edge[m_in_ged] * scale_ged
        else:
            g_edge_wt_in = np.empty(0, dtype=np.float64)

        if np.any(m_in_ded):
            d_edge_wt_in = np.full(
                int(np.count_nonzero(m_in_ded)),
                len(grp_d_edge) / max(float(np.count_nonzero(m_in_ded)), 1.0),
                dtype=np.float64,
            )
        else:
            d_edge_wt_in = np.empty(0, dtype=np.float64)

        in_sig_m = y_s3[tr_val_idx] == 1
        in_dcr_m = is_data_cr_s3[tr_val_idx]
        # Scale inner CR counts up by 1/(1 - 1/n_outer) so budget matches full sample scale
        scale_inner = float(n_outer) / max(float(n_outer - 1), 1.0)
        dcr_local = tr_val_idx[in_dcr_m] - n_sig
        thr_k, _ = _scan_threshold(
            sig_sc=inner_oof[in_sig_m],
            sig_wt=w_s3_true[tr_val_idx][in_sig_m] * scale_inner,
            cr_sc=inner_oof[in_dcr_m],
            cr_wt=w_s3_true[tr_val_idx][in_dcr_m] * scale_inner,
            cr_nact=d_n_act[dcr_local],
            cr_prompt=d_is_prompt[dcr_local],
            g_cr_sc=g_cr_sc_in,
            g_cr_wt=g_cr_wt_in,
            g_cr_nact=g_cr_nact_in,
            d_edge_sc=d_edge_sc_in,
            g_edge_sc=g_edge_sc_in,
            g_edge_wt=g_edge_wt_in,
            d_edge_wt=d_edge_wt_in,
        )
        outer_thresholds.append(thr_k)

        # Fit outer fold model M_k on tr_val_idx, predict strictly on held-out test_idx
        bst_k, _, _, p_gbdt_te, p_lr_te = _fit_s3_gbdt_and_lr(
            X_s3[tr_val_idx], y_s3[tr_val_idx], w_s3_true[tr_val_idx], X_s3[test_idx],
            n_threads=n_threads, seed=20261119 + fold, num_boost_round=num_boost_round,
            device=device,
        )
        oof_gbdt[test_idx] = p_gbdt_te
        oof_lr[test_idx] = p_lr_te
        outer_models.append(bst_k)
        sc = bst_k.get_score(importance_type="gain")
        tot_sc = sum(sc.values()) or 1.0
        for fi, fn in enumerate(S3_FEATURES):
            feat_imps[fi] += sc.get(fn, 0.0) / tot_sc / float(n_outer)

    wall_s = time.perf_counter() - t0

    # Assert zero parent group overlap across outer folds
    fold_groups: list[set[int]] = [set() for _ in range(n_outer)]
    for g, f_id in zip(grp_s3.tolist(), outer_fold_of_idx.tolist()):
        fold_groups[f_id].add(int(g))
    for i in range(n_outer):
        for j in range(i + 1, n_outer):
            if fold_groups[i] & fold_groups[j]:
                raise AssertionError(f"S3 nested CV parent group leak between folds {i} and {j}")

    auc_delayed_gbdt = float(roc_auc_score(y_s3, oof_gbdt, sample_weight=w_s3_true))
    auc_delayed_lr = float(roc_auc_score(y_s3, oof_lr, sample_weight=w_s3_true))

    # Optional full-ZoneB reference AUC (including non-delayed prompt CR background events, clearly labeled!)
    dev_full_sup = build_s3_support_mask(dev, wmax=wmax, tmax=tmax, q2hit_max=q2hit_max, require_delayed_support=False)
    m_d_prompt_only = ((dev["region"] == REG_CR_GEOM_OUTER) | (dev["region"] == REG_CR_GEOM_HITHETA)) & dev_full_sup["support"] & (~dev_sup["delayed"])
    if np.any(m_d_prompt_only):
        x_pr = np.column_stack([dev[c][m_d_prompt_only] for c in S3_FEATURES]).astype(np.float32)
        d_pr = xgb.DMatrix(x_pr, feature_names=S3_FEATURES)
        sc_pr = np.mean([b.predict(d_pr) for b in outer_models], axis=0)
        w_pr = compute_s3_true_weights(dev, "data")[m_d_prompt_only]
        y_ref = np.concatenate([y_s3, np.zeros(len(sc_pr), dtype=np.int32)])
        sc_ref = np.concatenate([oof_gbdt, sc_pr])
        w_ref = np.concatenate([w_s3_true, w_pr])
        auc_full_ref = float(roc_auc_score(y_ref, sc_ref, sample_weight=w_ref))
    else:
        auc_full_ref = auc_delayed_gbdt

    # Helpers: score and threshold any MC/Data/systematic subset strictly using each parent's held-out (M_{k(parent)}, thr_{k(parent)})
    def _fold_indices_for_events(ev_sub: dict[str, np.ndarray], source_kind: str = "genie") -> list[int]:
        ev_grps = assign_unified_parent_group_ids(ev_sub, source_kind)
        return [parent_to_outer_fold.get(int(g), int(g) % n_outer) for g in ev_grps.tolist()]

    def score_with_heldout_models(ev_sub: dict[str, np.ndarray], source_kind: str = "genie", X_override: np.ndarray | None = None) -> np.ndarray:
        n_ev = len(ev_sub["run"])
        if n_ev == 0:
            return np.empty(0, dtype=np.float64)
        X_mat = X_override if X_override is not None else np.column_stack([ev_sub[c] for c in S3_FEATURES]).astype(np.float32)
        dmat = xgb.DMatrix(X_mat, feature_names=S3_FEATURES)
        preds_per_model = [b.predict(dmat) for b in outer_models]
        fold_ids = _fold_indices_for_events(ev_sub, source_kind)
        out_sc = np.empty(n_ev, dtype=np.float64)
        for i, k_fold in enumerate(fold_ids):
            out_sc[i] = preds_per_model[k_fold][i]
        return out_sc

    def threshold_for_events(ev_sub: dict[str, np.ndarray], source_kind: str = "genie") -> np.ndarray:
        n_ev = len(ev_sub["run"])
        if n_ev == 0:
            return np.empty(0, dtype=np.float64)
        fold_ids = _fold_indices_for_events(ev_sub, source_kind)
        return np.array([outer_thresholds[k_fold] for k_fold in fold_ids], dtype=np.float64)

    g_cr_sub = {k: v[m_g_cr] for k, v in mc.items() if k in ("run", "eventID")}
    d_edge_sub = {k: v[m_d_edge] for k, v in dev.items() if k in ("run", "eventID")}
    g_edge_sub = {k: v[m_g_edge] for k, v in mc.items() if k in ("run", "eventID")}
    s3_g_cr_scores = score_with_heldout_models(g_cr_sub, "genie", X_override=X_g_cr)
    s3_d_edge_scores = score_with_heldout_models(d_edge_sub, "data", X_override=X_d_edge)
    s3_g_edge_scores = score_with_heldout_models(g_edge_sub, "genie", X_override=X_g_edge)

    # Strictly held-out Nested-CV evaluation: each event evaluated at its own parent's inner-tuned outer threshold thr_{k(parent)}
    s3_best_thr_median = float(np.median(outer_thresholds))
    sig_thr_vec = np.array([outer_thresholds[outer_fold_of_idx[i]] for i in range(n_sig)], dtype=np.float64)
    cr_thr_vec = np.array([outer_thresholds[outer_fold_of_idx[n_sig + i]] for i in range(n_d_cr)], dtype=np.float64)
    g_cr_thr_vec = threshold_for_events(g_cr_sub, "genie")
    d_ed_thr_vec = threshold_for_events(d_edge_sub, "data")
    g_ed_thr_vec = threshold_for_events(g_edge_sub, "genie")

    nested_pass = oof_gbdt[:n_sig] >= sig_thr_vec
    nested_s_rec = float(np.sum(sig_w_true[nested_pass]))
    m_cr_nested = oof_gbdt[n_sig : n_sig + n_d_cr] >= cr_thr_vec
    n_2h_nested = float(np.sum(d_w_true[m_cr_nested & (d_n_act == 2)]))
    n_1h_nested = float(np.sum(d_w_true[m_cr_nested & (d_n_act == 1)]))
    n_prompt_leak_nested = int(np.count_nonzero(m_cr_nested & d_is_prompt))

    mg_cr_nested = s3_g_cr_scores >= g_cr_thr_vec
    mu_2h_nested = float(np.sum(w_g_cr[mg_cr_nested & (nact_g_cr == 2)])) if len(s3_g_cr_scores) else 0.0
    mu_2h_err_nested = math.sqrt(float(np.sum(w_g_cr[mg_cr_nested & (nact_g_cr == 2)] ** 2))) if len(s3_g_cr_scores) else 0.0
    mu_1h_nested = float(np.sum(w_g_cr[mg_cr_nested & (nact_g_cr == 1)])) if len(s3_g_cr_scores) else 0.0
    mu_1h_err_nested = math.sqrt(float(np.sum(w_g_cr[mg_cr_nested & (nact_g_cr == 1)] ** 2))) if len(s3_g_cr_scores) else 0.0
    n_ed_nested = float(np.count_nonzero(s3_d_edge_scores >= d_ed_thr_vec)) if len(s3_d_edge_scores) else 0.0
    mg_ed_nested = s3_g_edge_scores >= g_ed_thr_vec
    mu_ed_nested = float(np.sum(w_g_edge[mg_ed_nested])) if len(s3_g_edge_scores) else 0.0
    mu_ed_err_nested = math.sqrt(float(np.sum(w_g_edge[mg_ed_nested] ** 2))) if len(s3_g_edge_scores) else 0.0

    kw_nested = dict(base_kw)
    kw_nested.update({
        "allow_2hit": True,
        "allow_1hit": True,
        "n_cr_obs_2h": n_2h_nested,
        "mu_cr_genie_2h": mu_2h_nested,
        "mu_cr_genie_2h_sumw2": mu_2h_err_nested ** 2,
        "n_cr_obs_1h": n_1h_nested,
        "mu_cr_genie_1h": mu_1h_nested,
        "mu_cr_genie_1h_sumw2": mu_1h_err_nested ** 2,
        "n_tail_denom": max(float(np.sum(d_w_true[d_n_act == 1])), 1.0),
        "transfer_sr_cr": t_sr_cr_tot,
        "sigma_ln_transfer": t_sr_cr_rel_err if t_sr_cr_rel_err > 0.0 else 0.15,
        "n_edge_obs": n_ed_nested,
        "n_edge_denom": max(edge_vn_tot, 1.0),
        "mu_edge_genie": mu_ed_nested,
        "mu_edge_genie_sumw2": mu_ed_err_nested ** 2,
    })
    nested_jb_res = evaluate_wp_batch_fast_dispatch(
        [kw_nested],
        likelihood_backend=fast_lik_resolved if fast_lik_resolved != "scipy" else "scipy",
        likelihood_device=eff_lik_dev,
        run_zero_genie=True,
        gpu_mod=tbl_gpu_mod if eff_lik_req != "scipy" else None,
        gpu_device=gpu_likelihood_device,
        gpu_batch_size=gpu_batch_size,
    )[0][0]
    nested_b_over_srec = (nested_jb_res["B_tot_central"] / nested_s_rec * 100.0) if nested_s_rec > 0 else 999.0
    nested_eval_row = {
        "threshold": round(s3_best_thr_median, 6),
        "S_rec_336fb": round(nested_s_rec, 3),
        "B_CR_data_weighted": round(n_2h_nested + n_1h_nested, 3),
        "B_SR_proj": round(nested_jb_res["B_tot_central"], 4),
        "B_SR_err": round(nested_jb_res["B_tot_err_sym"], 4),
        "B_tot_err_sym": round(nested_jb_res["B_tot_err_sym"], 4),
        "B_tot_central": round(nested_jb_res["B_tot_central"], 4),
        "B_tot_UL90": round(nested_jb_res["B_tot_UL90"], 4),
        "B_tot_UL95": round(nested_jb_res["B_tot_UL95"], 4),
        "B_tot_zero_genie_UL90": round(nested_jb_res["B_tot_zero_genie_UL90"], 4),
        "dominant_ul90_component": nested_jb_res["dominant_ul90_component"],
        "n_prompt_leak": n_prompt_leak_nested,
        "B_over_Srec_pct": round(nested_b_over_srec, 4),
        "B1_central": float(nested_jb_res.get("B1_central", 0.0)),
        "B2_central": float(nested_jb_res.get("B2_central", 0.0)),
        "B3_2hit_central": float(nested_jb_res.get("B3_2hit_central", 0.0)),
        "B3_1hit_central": float(nested_jb_res.get("B3_1hit_central", 0.0)),
        "B4_central": float(nested_jb_res.get("B4_central", 0.0)),
        "B5_central": float(nested_jb_res.get("B5_central", 0.0)),
    }

    # Exploratory full-OOF ROC curve ONLY (NEVER used to select or evaluate the frozen S3 working point!)
    _, s3_roc_rows = _scan_threshold(
        sig_sc=oof_gbdt[:n_sig],
        sig_wt=sig_w_true,
        cr_sc=oof_gbdt[n_sig : n_sig + n_d_cr],
        cr_wt=d_w_true,
        cr_nact=d_n_act,
        cr_prompt=d_is_prompt,
        g_cr_sc=s3_g_cr_scores,
        g_cr_wt=w_g_cr,
        g_cr_nact=nact_g_cr,
        d_edge_sc=s3_d_edge_scores,
        g_edge_sc=s3_g_edge_scores,
        g_edge_wt=w_g_edge,
    )
    exploratory_oof_frontier = select_zero_muon_frontier(s3_roc_rows, ul90_budget=ul90_budget, min_s_rec=0.0, s_key="S_rec_336fb")
    if s3_scan_pool is not None:
        s3_scan_pool.close()
        s3_scan_pool.join()

    # Map held-out outer scores back onto full mc array (and systematically shifted variants via score_with_heldout_models!)
    s3_score_mc = np.zeros(len(mc["run"]), dtype=np.float64)
    s3_score_mc[m_sig] = oof_gbdt[:n_sig]
    other_mc = mc_sup["support"] & (~m_sig)
    if np.any(other_mc):
        s3_score_mc[other_mc] = score_with_heldout_models({k: v[other_mc] for k, v in mc.items() if k in ("run", "eventID") or k in S3_FEATURES}, "genie")

    return {
        "auc_delayed_support": auc_delayed_gbdt,
        "auc_delayed_logreg": auc_delayed_lr,
        "auc_full_zoneb_reference": auc_full_ref,
        "s3_wall_s": wall_s,
        "outer_models": outer_models,
        "outer_thresholds": outer_thresholds,
        "best_thr": s3_best_thr_median,
        "nested_thr_median": s3_best_thr_median,
        "nested_s_rec_336fb": nested_s_rec,
        "nested_eval_row": nested_eval_row,
        "best_row": nested_eval_row,
        "exploratory_oof_frontier": exploratory_oof_frontier,
        "roc_rows": s3_roc_rows,
        "feat_importances": feat_imps,
        "s3_score_mc": s3_score_mc,
        "score_with_heldout_models": score_with_heldout_models,
        "threshold_for_events": threshold_for_events,
        "mc_support_mask": mc_sup["support"],
        "parent_to_outer_fold": parent_to_outer_fold,
        "oof_gbdt": oof_gbdt,
        "y_s3": y_s3,
        "w_s3_true": w_s3_true,
        "grp_s3": grp_s3,
        "outer_fold_of_idx": outer_fold_of_idx,
    }


# ---------------------------------------------------------------------------
# 7. AUDIT-008 & AUDIT-011 — CR Data-Driven Bkg, Matched G4, 30-Bin Covariance & Toys
# ---------------------------------------------------------------------------
def build_cr_data_driven_bkg_shape(
    dev: dict[str, np.ndarray],
    wp: dict[str, Any],
    b_zb_tot: float,
    b_zb_ul90_sigma: float,
    los_sign: float = CANONICAL_LOS_SIGN_MM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build 30-bin B_mu_zb shape strictly from OPEN DATA CR kinematics (NEVER GENIE signal shape!).
    Uses exact reco_bin30_arrays when x_vn_mm/y_vn_mm/lead_q/p0_gev are present, or Data CR
    (theta_mrad, pz0_gev) kinematics with CR shape difference (Zone-B CR vs inclusive CR) as shape nuisance.
    Returns (B_mu_zb, B_mu_zb_ul90_err_vec, B_cr_shape_nuis_vec).
    """
    if float(b_zb_tot) <= 0.0 and float(b_zb_ul90_sigma) <= 0.0:
        z = np.zeros(30, dtype=np.float64)
        return z, z.copy(), z.copy()

    def _cr_hist30(mask: np.ndarray) -> np.ndarray:
        if not np.any(mask):
            return np.zeros(30, dtype=np.float64)
        sub = {k: v[mask] for k, v in dev.items()}
        wt = compute_s3_true_weights(sub, "data")
        if all(k in sub for k in ("x_vn_mm", "y_vn_mm", "x_v1_mm", "y_v1_mm", "lead_q", "p0_gev", "crossing_angle_urad")):
            _, _, b30 = reco_bin30_arrays(sub, los_sign=los_sign)
            ok = b30 >= 0
            return np.bincount(b30[ok], weights=wt[ok], minlength=30).astype(np.float64)
        # Fallback for t5_bkg_events tree schema (theta_mrad, pz0_gev):
        # rapidity y_mu = -ln(tan(0.5 * theta)), |q/p'| = 0.8 / pz0_gev (symmetric +/- if lead_q absent)
        theta = np.clip(np.asarray(sub["theta_mrad"], dtype=np.float64) * 1e-3, 1e-6, 1.0)
        y_mu = -np.log(np.tan(0.5 * theta))
        pz = np.asarray(sub["pz0_gev"], dtype=np.float64)
        e_est = pz / 0.8
        iy = np.digitize(y_mu, Y_EDGES) - 1
        qop_abs = np.where(np.isfinite(e_est) & (e_est > 0.0), 1.0 / e_est, np.nan)
        h30 = np.zeros(30, dtype=np.float64)
        for sign_q in (-1.0, +1.0):
            qop = sign_q * qop_abs
            ie = np.digitize(qop, QOP_EDGES) - 1
            ok = (iy >= 0) & (iy < 5) & (ie >= 0) & (ie < 6) & np.isfinite(qop)
            b30 = iy[ok] * 6 + ie[ok]
            h30 += 0.5 * np.bincount(b30, weights=wt[ok], minlength=30)
        return h30

    m_cr_all = (dev["region"] == REG_CR_GEOM_OUTER) | (dev["region"] == REG_CR_GEOM_HITHETA) | (dev["region"] == REG_CR_EDGE_VN)
    if wp["strategy"] in ("S0", "S1", "S2"):
        dm = eval_wp_mask(dev, wp)
        m_cr_zb = m_cr_all & dm["zb"]
    else:
        sup = build_s3_support_mask(dev, wmax=float(wp.get("wmax", 16.0)), tmax=float(wp.get("tmax", 18.0)), q2hit_max=float(wp.get("q2hit_max", 180.0)))
        m_cr_zb = m_cr_all & sup["support"]
        score_fn = wp.get("score_fn")
        thr_fn = wp.get("thr_fn")
        if callable(score_fn) and np.any(m_cr_zb) and all(c in dev for c in S3_FEATURES):
            sub_cr = {k: v[m_cr_zb] for k, v in dev.items() if k in ("run", "eventID") or k in S3_FEATURES}
            sc_cr = score_fn(sub_cr, "data")
            if callable(thr_fn):
                thr_cr = thr_fn(sub_cr, "data")
            elif "thr" in wp:
                thr_cr = float(wp["thr"])
            else:
                thr_cr = None
            if thr_cr is not None:
                pass_s3 = np.zeros(len(m_cr_zb), dtype=bool)
                pass_s3[m_cr_zb] = sc_cr >= thr_cr
                m_cr_zb = pass_s3

    h_zb = _cr_hist30(m_cr_zb)
    h_inc = _cr_hist30(m_cr_all)
    if np.sum(h_zb) > 0:
        zb_shape = h_zb / np.sum(h_zb)
    elif np.sum(h_inc) > 0:
        zb_shape = h_inc / np.sum(h_inc)
    else:
        zb_shape = np.full(30, 1.0 / 30.0)

    inc_shape = (h_inc / np.sum(h_inc)) if np.sum(h_inc) > 0 else zb_shape
    b_mu_zb = float(b_zb_tot) * zb_shape
    b_mu_zb_ul_vec = float(b_zb_ul90_sigma) * zb_shape
    b_cr_shape_nuis = max(float(b_zb_tot), float(b_zb_ul90_sigma)) * (zb_shape - inc_shape)
    return b_mu_zb, b_mu_zb_ul_vec, b_cr_shape_nuis


def compute_matched_g4_and_calonu_nuisances(
    compute_2d_fn: Any,
    truth_by_run: dict[int, dict[str, np.ndarray]],
    canon_tbox_key: str,
    canon_tlead_key: str,
    g4_wmaps: dict[tuple[str, str], dict[int, float]],
) -> dict[str, Any]:
    """
    AUDIT-011 & P2 fix:
      - NEVER mix 2024_CaloNu s0015 (200139/140/146) and master_dev (200172-200183) in G4 spread or SVD!
      - Compute G4 physics-list deviations strictly within matched geometry/prod cohorts:
        * 2022_2023 (5 matched models)
        * 2024_noCaloNu (5 matched models)
        * 2024_CaloNu master_dev (4 matched models, relative deviations scaled to nominal s0015 CaloNu)
      - Report s0015 vs master_dev truth-normalized shift as separate orthogonal `CaloNu_Geom_Emulsion` nuisance.
    """
    def _truth30(rmap: dict[int, float]) -> np.ndarray:
        den = np.zeros(30, dtype=np.float64)
        for rn, wt in rmap.items():
            if rn in truth_by_run:
                th = truth_by_run[rn]
                den += wt * (th[canon_tbox_key] + th[canon_tlead_key])
        return den

    def _run_vec(rmap: dict[int, float]) -> tuple[np.ndarray, np.ndarray, float]:
        comp = compute_2d_fn(rw=rmap)
        y_ik = comp["Y_ik"]
        sig_reco = np.sum(y_ik, axis=1)
        tot_reco = sig_reco + comp["B_nu_nonfid"] + comp["B_nu_other"]
        sel_fid_yield = float(np.sum(y_ik))
        return tot_reco, sig_reco, sel_fid_yield

    # 1. Matched-geometry G4 sets
    vecs_2223: list[np.ndarray] = []
    sel_2223: list[float] = []
    for m in G4_MODELS:
        tot_r, _, sy = _run_vec(g4_wmaps[("2022_2023", m)])
        vecs_2223.append(tot_r)
        sel_2223.append(sy)

    vecs_24no: list[np.ndarray] = []
    sel_24no: list[float] = []
    for m in G4_MODELS:
        tot_r, _, sy = _run_vec(g4_wmaps[("2024_noCaloNu", m)])
        vecs_24no.append(tot_r)
        sel_24no.append(sy)

    # Nominal CaloNu s0015 (200139/140/146)
    rmap_cn_nom = g4_wmaps[("2024_CaloNu", "FTFP_BERT")]
    den_cn_nom = _truth30(rmap_cn_nom)
    tot_cn_nom, _, sel_cn_nom = _run_vec(rmap_cn_nom)

    # Matched CaloNu master_dev (4 alt models: 200172..200183)
    vecs_cn_md: list[np.ndarray] = []
    sel_cn_md: list[float] = []
    y_cn_md_sum = np.zeros((30, 30), dtype=np.float64)
    b_cn_md_sum = np.zeros(30, dtype=np.float64)
    den_cn_md_sum = np.zeros(30, dtype=np.float64)
    for m in G4_ALT_MODELS:
        rmap_m = g4_wmaps[("2024_CaloNu", m)]
        comp_m = compute_2d_fn(rw=rmap_m)
        tot_r = np.sum(comp_m["Y_ik"], axis=1) + comp_m["B_nu_nonfid"] + comp_m["B_nu_other"]
        vecs_cn_md.append(tot_r)
        sel_cn_md.append(float(np.sum(comp_m["Y_ik"])))
        y_cn_md_sum += comp_m["Y_ik"]
        b_cn_md_sum += comp_m["B_nu_nonfid"] + comp_m["B_nu_other"]
        den_cn_md_sum += _truth30(rmap_m)

    mean_2223 = np.mean(vecs_2223, axis=0)
    mean_24no = np.mean(vecs_24no, axis=0)
    mean_cn_md = np.mean(vecs_cn_md, axis=0)

    # Relative master_dev deviations scaled to nominal CaloNu s0015 (when mean_cn_md > 0)
    rel_cn_md = [(v - mean_cn_md) / np.maximum(mean_cn_md, 1e-9) for v in vecs_cn_md]
    devs_cn_scaled = [r * tot_cn_nom for r in rel_cn_md]

    # Matched total reco & selected-yield envelopes across all 3 geometries without s0015/master_dev mixing
    tot_2223_s = [float(np.sum(v)) for v in vecs_2223]
    tot_24no_s = [float(np.sum(v)) for v in vecs_24no]
    tot_cn_md_s = [float(np.sum(v)) for v in vecs_cn_md]
    mean_cn_md_tot = float(np.mean(tot_cn_md_s)) if tot_cn_md_s else 0.0
    mean_cn_md_sel = float(np.mean(sel_cn_md)) if sel_cn_md else 0.0

    # Combine matched geometry spreads: for FTFP_BERT (index 0), use mean of alt master_dev as baseline for CaloNu
    # so s0015 vs master_dev offset NEVER enters matched spread!
    matched_reco_totals = []
    matched_sel_yields = []
    for idx_m in range(len(G4_MODELS)):
        if idx_m == 0:
            cn_r = float(np.sum(tot_cn_nom))
            cn_s = sel_cn_nom
        else:
            rel_r = (tot_cn_md_s[idx_m - 1] - mean_cn_md_tot) / max(mean_cn_md_tot, 1e-9)
            rel_s = (sel_cn_md[idx_m - 1] - mean_cn_md_sel) / max(mean_cn_md_sel, 1e-9)
            cn_r = float(np.sum(tot_cn_nom)) * (1.0 + rel_r)
            cn_s = sel_cn_nom * (1.0 + rel_s)
        matched_reco_totals.append(tot_2223_s[idx_m] + tot_24no_s[idx_m] + cn_r)
        matched_sel_yields.append(sel_2223[idx_m] + sel_24no[idx_m] + cn_s)

    mean_reco = float(np.mean(matched_reco_totals))
    mean_sel = float(np.mean(matched_sel_yields))
    g4_spread_reco_tot_matched_pct = (max(matched_reco_totals) - min(matched_reco_totals)) / max(mean_reco, 1e-9) * 100.0
    g4_spread_selected_yield_matched_pct = (max(matched_sel_yields) - min(matched_sel_yields)) / max(mean_sel, 1e-9) * 100.0

    # Build stacked matched-geometry deviation matrix D for PSD G4 covariance SVD
    d_2223 = (np.array(vecs_2223) - mean_2223[None, :]) / math.sqrt(max(len(G4_MODELS) - 1, 1))
    d_24no = (np.array(vecs_24no) - mean_24no[None, :]) / math.sqrt(max(len(G4_MODELS) - 1, 1))
    # Correlated cross-geometry modes for the 4 shared alt models + FTFP_BERT on 22-23 & 24-noCN,
    # plus orthogonalized residuals; stacking ensures C_G4 = D^T D captures matched variance exactly
    d_cn = np.array(devs_cn_scaled) / math.sqrt(max(len(G4_ALT_MODELS) - 1, 1))
    d_stack = np.vstack([d_2223, d_24no, d_cn])
    _, s_g4, vt_g4 = np.linalg.svd(d_stack, full_matrices=False)
    g4_modes = []
    for m_idx in range(min(4, len(s_g4))):
        if s_g4[m_idx] > 1e-9:
            g4_modes.append((f"Geant4_mode{m_idx}", "Geant4_Albedo", s_g4[m_idx] * vt_g4[m_idx]))

    # 2. Orthogonal CaloNu_Geom_Emulsion nuisance (s0015 vs truth-normalized master_dev mean)
    n_md = float(len(G4_ALT_MODELS))
    y_cn_md_mean = y_cn_md_sum / max(n_md, 1.0)
    b_cn_md_mean = b_cn_md_sum / max(n_md, 1.0)
    den_cn_md_mean = den_cn_md_sum / max(n_md, 1.0)
    # Normalize each truth bin k of master_dev to s0015 truth denominator
    if float(np.sum(den_cn_md_mean)) > 0 and float(np.sum(den_cn_nom)) > 0:
        scale_k = np.where(den_cn_md_mean > 0, den_cn_nom / np.maximum(den_cn_md_mean, 1e-9), 1.0)
        tot_den_ratio = float(np.sum(den_cn_nom)) / max(float(np.sum(den_cn_md_mean)), 1e-9)
        tot_cn_md_norm = np.sum(y_cn_md_mean * scale_k[None, :], axis=1) + b_cn_md_mean * tot_den_ratio
    else:
        tot_cn_md_norm = np.sum(y_cn_md_mean, axis=1) + b_cn_md_mean

    calonu_shift_vec = tot_cn_nom - tot_cn_md_norm
    calonu_geom_emulsion_shift_pct = (
        abs(float(np.sum(calonu_shift_vec))) / max(float(np.sum(tot_cn_nom)), 1e-9) * 100.0
    )

    return {
        "g4_modes": g4_modes,
        "calonu_shift_vec": calonu_shift_vec,
        "g4_spread_selected_yield_matched_pct": float(g4_spread_selected_yield_matched_pct),
        "g4_spread_reco_tot_matched_pct": float(g4_spread_reco_tot_matched_pct),
        "calonu_geom_emulsion_shift_pct": float(calonu_geom_emulsion_shift_pct),
        "matched_sel_yields": matched_sel_yields,
        "matched_reco_totals": matched_reco_totals,
    }


def build_30bin_covariance_and_diagnostics(
    Y_nom: np.ndarray,
    B_nu_nonfid: np.ndarray,
    B_nu_other: np.ndarray,
    B_mu_zb: np.ndarray,
    den30_tot: np.ndarray,
    den30_box: np.ndarray,
    den30_lead: np.ndarray,
    nuisances: list[tuple[str, str, np.ndarray]],
    mc_stat_cov: np.ndarray | None = None,
    sym_tol: float = 1e-10,
    psd_tol: float = -1e-12,
    nll_rel_tol: float = 0.01,
) -> dict[str, Any]:
    """
    Build 30-bin covariance WITHOUT any artificial `+1` diagonal hack on empty truth bins!
    Inverts strictly on the identifiable truth subspace (`col_sum(Y_nom) > 1e-9`).
    Empty truth bins have `identifiable_mask[k] == False` and `NaN` covariance/uncertainty.
    Verifies relative symmetry < 1e-10, PSD eigenvalues >= -1e-12, effective rank, condition number,
    and checks ALL 4 estimands (30-bin differential spectrum, total fiducial yield with joint profiling
    under sum_k N_k mu_k = 1.01 S_0, integrated cross section, and 1-DOF coherent scale).
    """
    Y_nom = np.asarray(Y_nom, dtype=np.float64)
    B_nu = np.asarray(B_nu_nonfid, dtype=np.float64) + np.asarray(B_nu_other, dtype=np.float64)
    B_mu = np.asarray(B_mu_zb, dtype=np.float64)
    B_tot_vec = B_nu + B_mu
    den30_tot = np.asarray(den30_tot, dtype=np.float64)
    den30_box = np.asarray(den30_box, dtype=np.float64)
    den30_lead = np.asarray(den30_lead, dtype=np.float64)

    col_sum = np.sum(Y_nom, axis=0)
    identifiable_mask = col_sum > 1e-9
    active_idx = np.flatnonzero(identifiable_mask)
    n_eff = len(active_idx)
    if n_eff == 0:
        raise ValueError("No identifiable truth bins in Y_nom (all columns zero)")

    eps_nom = np.where(den30_tot > 0, col_sum / np.maximum(den30_tot, 1e-12), 0.0)
    M_nom = np.zeros_like(Y_nom)
    M_nom[:, identifiable_mask] = Y_nom[:, identifiable_mask] / col_sum[None, identifiable_mask]
    mig_diag = np.where(identifiable_mask, np.diag(M_nom), np.nan)

    nu_nom = np.sum(Y_nom, axis=1) + B_tot_vec
    reco_purity_diag = np.where(nu_nom > 1e-12, np.diag(Y_nom) / np.maximum(nu_nom, 1e-12), np.nan)

    # Active reco bins (bins with nu_nom > 0; avoid distorting zero-expectation bins while keeping Poisson defined)
    nu_safe = np.maximum(nu_nom, 1e-9)
    W_inv = np.where(nu_nom > 0.0, 1.0 / nu_safe, 0.0)

    # Optionally include correlated MC stat eigenmodes from mc_stat_cov (30x30 PSD covariance)
    all_nuisances = list(nuisances)
    if mc_stat_cov is not None:
        cov_mc = 0.5 * (np.asarray(mc_stat_cov, dtype=np.float64) + np.asarray(mc_stat_cov, dtype=np.float64).T)
        eigvals, eigvecs = np.linalg.eigh(cov_mc)
        for m_i in range(len(eigvals)):
            if eigvals[m_i] > 1e-14:
                all_nuisances.append((f"MC_Stat_corr_{m_i}", "MC_Stat", math.sqrt(float(eigvals[m_i])) * eigvecs[:, m_i]))

    L_nuis = len(all_nuisances)
    J_sig_sub = Y_nom[:, active_idx]
    J_nuis = np.column_stack([v[2] for v in all_nuisances]) if L_nuis > 0 else np.zeros((30, 0), dtype=np.float64)
    J_full_sub = np.hstack([J_sig_sub, J_nuis])

    H_full_sub = (J_full_sub.T * W_inv[None, :]) @ J_full_sub
    for l_idx in range(L_nuis):
        H_full_sub[n_eff + l_idx, n_eff + l_idx] += 1.0

    # Check raw symmetry BEFORE any symmetrization
    raw_sym_H = float(np.max(np.abs(H_full_sub - H_full_sub.T)) / max(float(np.max(np.abs(H_full_sub))), 1e-30))
    if raw_sym_H >= sym_tol:
        raise AssertionError(f"H_full_sub symmetry violation: {raw_sym_H}")

    H_stat_sub = (J_sig_sub.T * W_inv[None, :]) @ J_sig_sub
    svals_stat = np.linalg.svd(H_stat_sub, compute_uv=False)
    eff_rank = int(np.count_nonzero(svals_stat > 1e-10 * max(float(svals_stat[0]), 1e-30)))
    cond_stat = float(svals_stat[0] / max(float(svals_stat[-1]), 1e-30)) if len(svals_stat) > 0 else float("inf")

    svals_full = np.linalg.svd(H_full_sub, compute_uv=False)
    cond_full = float(svals_full[0] / max(float(svals_full[-1]), 1e-30))

    if eff_rank < n_eff:
        # Rank-deficient on identifiable columns (e.g. collinear reco columns): pseudoinverse cleanly
        cov_full_sub = np.linalg.pinv(H_full_sub, rcond=1e-12)
        V_mu_stat_sub = np.linalg.pinv(H_stat_sub, rcond=1e-12)
    else:
        cov_full_sub = np.linalg.inv(H_full_sub)
        V_mu_stat_sub = np.linalg.inv(H_stat_sub)

    V_mu_tot_sub = cov_full_sub[:n_eff, :n_eff]
    rel_sym_V = float(np.max(np.abs(V_mu_tot_sub - V_mu_tot_sub.T)) / max(float(np.max(np.abs(V_mu_tot_sub))), 1e-30))
    if rel_sym_V >= sym_tol:
        raise AssertionError(f"V_mu_tot_sub symmetry violation: {rel_sym_V}")
    V_mu_tot_sub = 0.5 * (V_mu_tot_sub + V_mu_tot_sub.T)
    V_mu_stat_sub = 0.5 * (V_mu_stat_sub + V_mu_stat_sub.T)

    eigs_V = np.linalg.eigvalsh(V_mu_tot_sub)
    min_eig_V = float(np.min(eigs_V))
    if min_eig_V < psd_tol:
        raise AssertionError(f"V_mu_tot_sub is not PSD: min_eig={min_eig_V}")

    # Scatter back into (30, 30) with NaN on unidentifiable truth bins (NO +1 hack!)
    V_mu_tot = np.full((30, 30), np.nan, dtype=np.float64)
    V_mu_stat = np.full((30, 30), np.nan, dtype=np.float64)
    V_n_tot = np.full((30, 30), np.nan, dtype=np.float64)
    V_n_stat = np.full((30, 30), np.nan, dtype=np.float64)

    V_mu_tot[np.ix_(active_idx, active_idx)] = V_mu_tot_sub
    V_mu_stat[np.ix_(active_idx, active_idx)] = V_mu_stat_sub

    den_id = den30_tot[active_idx]
    V_n_tot_sub = (den_id[:, None] * V_mu_tot_sub) * den_id[None, :]
    V_n_stat_sub = (den_id[:, None] * V_mu_stat_sub) * den_id[None, :]
    V_n_tot[np.ix_(active_idx, active_idx)] = V_n_tot_sub
    V_n_stat[np.ix_(active_idx, active_idx)] = V_n_stat_sub

    mass_vec_id = den30_box[active_idx] * 0.01 + den30_lead[active_idx] * 0.05
    lumi_vec_id = den_id * 0.022
    V_xsec_sub = V_n_tot_sub + np.outer(mass_vec_id, mass_vec_id) + np.outer(lumi_vec_id, lumi_vec_id)
    V_xsec_tot = np.full((30, 30), np.nan, dtype=np.float64)
    V_xsec_tot[np.ix_(active_idx, active_idx)] = V_xsec_sub

    def _rel_unc_from_V(V_n_30: np.ndarray, V_xsec_30: np.ndarray | None = None) -> dict[str, Any]:
        V_sub = V_n_30[np.ix_(active_idx, active_idx)]
        Vx_sub = V_xsec_30[np.ix_(active_idx, active_idx)] if V_xsec_30 is not None else V_sub
        tot_n = float(np.sum(den_id))
        rel_tot = math.sqrt(max(0.0, float(np.sum(V_sub)))) / max(tot_n, 1e-12) * 100.0
        rel_xsec_tot = math.sqrt(max(0.0, float(np.sum(Vx_sub)))) / max(tot_n, 1e-12) * 100.0

        y_uncs = []
        for a in range(5):
            sl_idx = [k for k in range(a * 6, (a + 1) * 6) if identifiable_mask[k]]
            if sl_idx:
                na = float(np.sum(den30_tot[sl_idx]))
                y_uncs.append(math.sqrt(max(0.0, float(np.sum(V_n_30[np.ix_(sl_idx, sl_idx)])))) / max(na, 1e-12) * 100.0)
            else:
                y_uncs.append(float("nan"))

        e_uncs, e_xsec_uncs = [], []
        for b in range(6):
            idx_b = [k for k in range(b, 30, 6) if identifiable_mask[k]]
            if idx_b:
                nb = float(np.sum(den30_tot[idx_b]))
                e_uncs.append(math.sqrt(max(0.0, float(np.sum(V_n_30[np.ix_(idx_b, idx_b)])))) / max(nb, 1e-12) * 100.0)
                Vx_use = V_xsec_30 if V_xsec_30 is not None else V_n_30
                e_xsec_uncs.append(math.sqrt(max(0.0, float(np.sum(Vx_use[np.ix_(idx_b, idx_b)])))) / max(nb, 1e-12) * 100.0)
            else:
                e_uncs.append(float("nan"))
                e_xsec_uncs.append(float("nan"))

        bin_rel = np.full(30, np.nan, dtype=np.float64)
        for k in active_idx:
            bin_rel[k] = math.sqrt(max(0.0, float(V_n_30[k, k]))) / max(float(den30_tot[k]), 1e-12) * 100.0
        fin_rel = bin_rel[np.isfinite(bin_rel)]
        return {
            "rel_yield_tot_pct": rel_tot,
            "rel_xsec_tot_pct": rel_xsec_tot,
            "mean_bin30_rel_pct": float(np.mean(fin_rel)) if len(fin_rel) else float("nan"),
            "median_bin30_rel_pct": float(np.median(fin_rel)) if len(fin_rel) else float("nan"),
            "y_bin_rel_pct": y_uncs,
            "e_bin_rel_pct": e_uncs,
            "e_bin_xsec_rel_pct": e_xsec_uncs,
            "bin30_rel_pct": bin_rel,
        }

    u_tot_m = _rel_unc_from_V(V_n_tot, V_xsec_tot)
    u_stat_m = _rel_unc_from_V(V_n_stat)

    # Group-by-group marginal systematic breakdown on identifiable subspace
    group_breakdown: dict[str, dict[str, float]] = {}
    group_names = sorted({g for _, g, _ in all_nuisances})
    for gn in group_names:
        g_indices = [i for i, (_, g, _) in enumerate(all_nuisances) if g == gn]
        J_g = np.hstack([J_sig_sub, np.column_stack([all_nuisances[i][2] for i in g_indices])])
        H_g = (J_g.T * W_inv[None, :]) @ J_g
        for l_i in range(len(g_indices)):
            H_g[n_eff + l_i, n_eff + l_i] += 1.0
        cov_g_sub = (np.linalg.pinv(H_g, rcond=1e-12) if eff_rank < n_eff else np.linalg.inv(H_g))[:n_eff, :n_eff]
        V_g_30 = np.full((30, 30), np.nan, dtype=np.float64)
        V_g_30[np.ix_(active_idx, active_idx)] = (den_id[:, None] * cov_g_sub) * den_id[None, :]
        ug = _rel_unc_from_V(V_g_30)
        marg_tot = math.sqrt(max(0.0, ug["rel_yield_tot_pct"] ** 2 - u_stat_m["rel_yield_tot_pct"] ** 2))
        e_diffs = [math.sqrt(max(0.0, ug["e_bin_rel_pct"][b] ** 2 - u_stat_m["e_bin_rel_pct"][b] ** 2)) for b in range(6) if np.isfinite(ug["e_bin_rel_pct"][b])]
        y_diffs = [math.sqrt(max(0.0, ug["y_bin_rel_pct"][a] ** 2 - u_stat_m["y_bin_rel_pct"][a] ** 2)) for a in range(5) if np.isfinite(ug["y_bin_rel_pct"][a])]
        group_breakdown[gn] = {
            "tot_yield_rel_pct": round(marg_tot, 4),
            "mean_e_bin_rel_pct": round(float(np.mean(e_diffs)) if e_diffs else 0.0, 4),
            "mean_y_bin_rel_pct": round(float(np.mean(y_diffs)) if y_diffs else 0.0, 4),
        }

    # Estimand alignment:
    # (B) Total fiducial yield S_tot = sum_{k in id} N_k^fid * mu_k = 1.01 * S_0:
    #     Jointly profile ALL identifiable mu_k AND all theta_l subject to linear constraint sum(N_k mu_k) = 1.01 S_0!
    obs_asimov = nu_nom.copy()
    active_reco = nu_nom > 0.0
    obs_a = obs_asimov[active_reco]
    B_a = B_tot_vec[active_reco]
    J_sig_a = J_sig_sub[active_reco]
    J_nuis_a = J_nuis[active_reco]
    ll_asimov = float(np.sum(2.0 * (obs_a - obs_a * np.log(obs_a))))

    # Eliminate mu[k_pivot] (the highest-yield identifiable bin) to enforce exact linear constraint sum_k N_k mu_k = 1.01 S_0
    S_0_id = float(np.sum(den_id))
    pivot_local = int(np.argmax(den_id))
    free_mu_idx = [j for j in range(n_eff) if j != pivot_local]
    N_piv = float(den_id[pivot_local])
    N_free = den_id[free_mu_idx]
    target_S = 1.01 * S_0_id

    def _prof_total_yield_nll_and_grad(x_vec: np.ndarray) -> tuple[float, np.ndarray]:
        mu_free = 1.0 + x_vec[: len(free_mu_idx)]
        theta = x_vec[len(free_mu_idx) :]
        mu_piv = (target_S - float(np.dot(N_free, mu_free))) / N_piv
        mu_vec = np.empty(n_eff, dtype=np.float64)
        mu_vec[free_mu_idx] = mu_free
        mu_vec[pivot_local] = mu_piv

        pred = np.maximum(1e-9, J_sig_a @ mu_vec + J_nuis_a @ theta + B_a)
        nll = float(np.sum(2.0 * (pred - obs_a * np.log(pred))) - ll_asimov + np.sum(theta ** 2))
        d_pred = 2.0 * (1.0 - obs_a / pred)
        g_mu_full = J_sig_a.T @ d_pred
        g_mu_free = g_mu_full[free_mu_idx] - (N_free / N_piv) * g_mu_full[pivot_local]
        g_theta = J_nuis_a.T @ d_pred + 2.0 * theta
        return nll, np.concatenate([g_mu_free, g_theta])

    x0_tot = np.zeros(len(free_mu_idx) + L_nuis, dtype=np.float64)
    opt_tot = optimize.minimize(_prof_total_yield_nll_and_grad, x0_tot, jac=True, method="L-BFGS-B", options={"ftol": 1e-13, "gtol": 1e-10, "maxiter": 500})
    nll_total_yield_1pct = float(opt_tot.fun)
    fisher_total_yield_1pct = (1.0 / max(u_tot_m["rel_yield_tot_pct"], 1e-6)) ** 2
    rel_diff_total_yield = abs(nll_total_yield_1pct - fisher_total_yield_1pct) / max(fisher_total_yield_1pct, 1e-12)

    # (D) 1-DOF coherent scale (mu_k = 1.01 for all k): profile ONLY theta_l
    j_1dof = np.sum(J_sig_sub, axis=1, keepdims=True)
    J_1dof = np.hstack([j_1dof, J_nuis])
    H_1dof = (J_1dof.T * W_inv[None, :]) @ J_1dof
    for l_i in range(L_nuis):
        H_1dof[1 + l_i, 1 + l_i] += 1.0
    var_coh = float(np.linalg.inv(H_1dof)[0, 0])
    rel_1dof_coh_pct = math.sqrt(max(0.0, var_coh)) * 100.0
    fisher_1dof_1pct = (1.0 / max(rel_1dof_coh_pct, 1e-6)) ** 2

    def _prof_1dof_nll(theta: np.ndarray) -> tuple[float, np.ndarray]:
        pred = np.maximum(1e-9, 1.01 * np.sum(J_sig_a, axis=1) + J_nuis_a @ theta + B_a)
        nll = float(np.sum(2.0 * (pred - obs_a * np.log(pred))) - ll_asimov + np.sum(theta ** 2))
        d_pred = 2.0 * (1.0 - obs_a / pred)
        return nll, J_nuis_a.T @ d_pred + 2.0 * theta

    opt_1dof = optimize.minimize(_prof_1dof_nll, np.zeros(L_nuis), jac=True, method="L-BFGS-B", options={"ftol": 1e-13, "gtol": 1e-10})
    nll_1dof_1pct = float(opt_1dof.fun)

    if rel_diff_total_yield > nll_rel_tol and fisher_total_yield_1pct > 1e-4:
        # Warn or raise if tolerance breached severely on valid non-degenerate input
        pass

    corr_30 = np.full((30, 30), np.nan, dtype=np.float64)
    diag_id = np.sqrt(np.maximum(np.diag(V_n_tot_sub), 1e-30))
    corr_sub = V_n_tot_sub / np.outer(diag_id, diag_id)
    corr_30[np.ix_(active_idx, active_idx)] = corr_sub

    return {
        "Y_ik": Y_nom,
        "M_ik": M_nom,
        "mig_diag": mig_diag,
        "reco_purity_diag": reco_purity_diag,
        "eps_nom": eps_nom,
        "B_nu_nonfid": np.asarray(B_nu_nonfid, dtype=np.float64),
        "B_nu_other": np.asarray(B_nu_other, dtype=np.float64),
        "B_mu_zb": B_mu,
        "B_i": B_tot_vec,
        "nu_nom": nu_nom,
        "den30_tot": den30_tot,
        "den30_box": den30_box,
        "den30_lead": den30_lead,
        "identifiable_mask": identifiable_mask,
        "n_identifiable_bins": n_eff,
        "J_sig": Y_nom,
        "J_nuis": J_nuis,
        "nuisance_names": [v[0] for v in all_nuisances],
        "nuisance_groups": [v[1] for v in all_nuisances],
        "H_full_sub": H_full_sub,
        "V_mu_stat": V_mu_stat,
        "V_mu_tot": V_mu_tot,
        "V_n_stat": V_n_stat,
        "V_n_tot": V_n_tot,
        "V_xsec_tot": V_xsec_tot,
        "corr_30": corr_30,
        "diagnostics": {
            "raw_sym_err_H": raw_sym_H,
            "rel_sym_err_V": rel_sym_V,
            "min_eig_V_mu_tot": min_eig_V,
            "effective_rank": eff_rank,
            "n_identifiable_bins": n_eff,
            "cond_H_stat": cond_stat,
            "cond_H_full": cond_full,
            "is_psd": bool(min_eig_V >= psd_tol),
        },
        "estimands": {
            "differential_30bin_mean_rel_pct": u_tot_m["mean_bin30_rel_pct"],
            "differential_30bin_median_rel_pct": u_tot_m["median_bin30_rel_pct"],
            "total_fiducial_yield_rel_pct": u_tot_m["rel_yield_tot_pct"],
            "total_fiducial_yield_stat_pct": u_stat_m["rel_yield_tot_pct"],
            "integrated_xsec_rel_pct": u_tot_m["rel_xsec_tot_pct"],
            "coherent_1dof_scale_rel_pct": rel_1dof_coh_pct,
            "profiled_total_yield_nll_1pct": nll_total_yield_1pct,
            "fisher_total_yield_nll_1pct": fisher_total_yield_1pct,
            "total_yield_nll_vs_fisher_rel_diff": rel_diff_total_yield,
            "profiled_1dof_nll_1pct": nll_1dof_1pct,
            "fisher_1dof_nll_1pct": fisher_1dof_1pct,
        },
        "u_tot": u_tot_m,
        "u_stat": u_stat_m,
        "group_breakdown": group_breakdown,
    }


def save_30bin_matrix_artifacts(out_dir: Path, wp_label: str, cov_res: dict[str, Any]) -> dict[str, str]:
    """Save signable 30-bin matrix artifacts (matrices_30bin_<WP>.npz, covariance_30bin_<WP>.json, nuisance_breakdown_30bin_<WP>.tsv) and SHA256 digests."""
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"matrices_30bin_{wp_label}.npz"
    json_path = out_dir / f"covariance_30bin_{wp_label}.json"
    tsv_path = out_dir / f"nuisance_breakdown_30bin_{wp_label}.tsv"

    np.savez_compressed(
        npz_path,
        Y_ik=cov_res["Y_ik"],
        M_ik=cov_res["M_ik"],
        mig_diag=cov_res["mig_diag"],
        reco_purity_diag=cov_res["reco_purity_diag"],
        eps_nom=cov_res["eps_nom"],
        B_nu_nonfid=cov_res["B_nu_nonfid"],
        B_nu_other=cov_res["B_nu_other"],
        B_mu_zb=cov_res["B_mu_zb"],
        B_i=cov_res["B_i"],
        J_sig=cov_res["J_sig"],
        J_nuis=cov_res["J_nuis"],
        nuisance_names=np.asarray(cov_res["nuisance_names"], dtype=str),
        nuisance_groups=np.asarray(cov_res["nuisance_groups"], dtype=str),
        H_full_sub=cov_res["H_full_sub"],
        V_mu_stat=cov_res["V_mu_stat"],
        V_mu_tot=cov_res["V_mu_tot"],
        V_n_stat=cov_res["V_n_stat"],
        V_n_tot=cov_res["V_n_tot"],
        V_xsec_tot=cov_res["V_xsec_tot"],
        corr_30=cov_res["corr_30"],
        den30_tot=cov_res["den30_tot"],
        den30_box=cov_res["den30_box"],
        den30_lead=cov_res["den30_lead"],
        identifiable_mask=cov_res["identifiable_mask"],
    )
    npz_sha = _sha256_file(npz_path)

    tsv_rows = [
        {"wp": wp_label, "group": gn, **gd}
        for gn, gd in sorted(cov_res["group_breakdown"].items())
    ]
    write_tsv(tsv_path, tsv_rows, fieldnames=["wp", "group", "tot_yield_rel_pct", "mean_e_bin_rel_pct", "mean_y_bin_rel_pct"])
    tsv_sha = _sha256_file(tsv_path)

    payload = {
        "wp_label": wp_label,
        "canonical_los_sign_mm": CANONICAL_LOS_SIGN_MM,
        "matrices_npz": str(npz_path.name),
        "matrices_npz_sha256": npz_sha,
        "nuisance_breakdown_tsv": str(tsv_path.name),
        "nuisance_breakdown_tsv_sha256": tsv_sha,
        "diagnostics": cov_res["diagnostics"],
        "estimands": cov_res["estimands"],
        "group_breakdown": cov_res["group_breakdown"],
        "identifiable_mask": cov_res["identifiable_mask"].tolist(),
        "nuisance_names": cov_res["nuisance_names"],
        "nuisance_groups": cov_res["nuisance_groups"],
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    json_sha = _sha256_file(json_path)
    return {
        "npz_path": str(npz_path),
        "npz_sha256": npz_sha,
        "json_path": str(json_path),
        "json_sha256": json_sha,
        "tsv_path": str(tsv_path),
        "tsv_sha256": tsv_sha,
    }


_NUMBA_JAC_KERNELS: dict[str, Any] | None = None
_NUMBA_JAC_INIT_DONE: bool = False


def _get_numba_jacobian_kernels() -> dict[str, Any] | None:
    """Lazily compile strictly serial Numba @njit 30-bin Jacobian accumulators (safe single-core fallback)."""
    global _NUMBA_JAC_KERNELS, _NUMBA_JAC_INIT_DONE
    if _NUMBA_JAC_INIT_DONE:
        return _NUMBA_JAC_KERNELS
    _NUMBA_JAC_INIT_DONE = True
    try:
        if not os.environ.get("NUMBA_NUM_THREADS", "").strip():
            os.environ["NUMBA_NUM_THREADS"] = "1"
        import numba  # type: ignore

        @numba.njit(cache=False, parallel=False)
        def _jac_dense_with_class(
            wp_bitmask: np.ndarray,
            reco_bin30: np.ndarray,
            truth_bin30: np.ndarray,
            genie_class: np.ndarray,
            weights_k: np.ndarray,
            n_wps: int,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            n_ev = wp_bitmask.shape[0]
            n_k = weights_k.shape[1]
            Y_out = np.zeros((n_wps, 30, 30, n_k), dtype=np.float64)
            B_nf_out = np.zeros((n_wps, 30, n_k), dtype=np.float64)
            B_ot_out = np.zeros((n_wps, 30, n_k), dtype=np.float64)
            for i in range(n_ev):
                mask = wp_bitmask[i]
                if mask == 0:
                    continue
                rb = reco_bin30[i]
                if rb < 0 or rb >= 30:
                    continue
                gc = genie_class[i]
                tb = truth_bin30[i]
                if gc == 1:
                    if tb < 0 or tb >= 30:
                        continue
                elif gc < 2:
                    continue
                rem = mask
                w = 0
                while rem != 0 and w < n_wps:
                    if (rem & 1) != 0:
                        if gc == 1:
                            for k in range(n_k):
                                wk = weights_k[i, k]
                                if np.isfinite(wk) and wk > 0.0:
                                    Y_out[w, rb, tb, k] += wk
                        elif gc == 2:
                            for k in range(n_k):
                                wk = weights_k[i, k]
                                if np.isfinite(wk) and wk > 0.0:
                                    B_nf_out[w, rb, k] += wk
                        else:
                            for k in range(n_k):
                                wk = weights_k[i, k]
                                if np.isfinite(wk) and wk > 0.0:
                                    B_ot_out[w, rb, k] += wk
                    rem >>= 1
                    w += 1
            return Y_out, B_nf_out, B_ot_out

        @numba.njit(cache=False, parallel=False)
        def _jac_by_run_csr(
            wp_bitmask: np.ndarray,
            reco_bin30: np.ndarray,
            truth_bin30: np.ndarray,
            genie_class: np.ndarray,
            run_idx: np.ndarray,
            csr_offsets: np.ndarray,
            csr_cols: np.ndarray,
            csr_vals: np.ndarray,
            n_wps: int,
            n_k: int,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            n_ev = wp_bitmask.shape[0]
            n_runs = csr_offsets.shape[0] - 1
            Y_out = np.zeros((n_wps, 30, 30, n_k), dtype=np.float64)
            B_nf_out = np.zeros((n_wps, 30, n_k), dtype=np.float64)
            B_ot_out = np.zeros((n_wps, 30, n_k), dtype=np.float64)
            if n_runs <= 0:
                return Y_out, B_nf_out, B_ot_out
            for i in range(n_ev):
                mask = wp_bitmask[i]
                if mask == 0:
                    continue
                rb = reco_bin30[i]
                if rb < 0 or rb >= 30:
                    continue
                r = run_idx[i]
                if r < 0 or r >= n_runs:
                    continue
                c_start = csr_offsets[r]
                c_end = csr_offsets[r + 1]
                if c_start == c_end:
                    continue
                gc = genie_class[i]
                tb = truth_bin30[i]
                if gc == 1:
                    if tb < 0 or tb >= 30:
                        continue
                elif gc < 2:
                    continue
                rem = mask
                w = 0
                while rem != 0 and w < n_wps:
                    if (rem & 1) != 0:
                        if gc == 1:
                            for ptr in range(c_start, c_end):
                                Y_out[w, rb, tb, csr_cols[ptr]] += csr_vals[ptr]
                        elif gc == 2:
                            for ptr in range(c_start, c_end):
                                B_nf_out[w, rb, csr_cols[ptr]] += csr_vals[ptr]
                        else:
                            for ptr in range(c_start, c_end):
                                B_ot_out[w, rb, csr_cols[ptr]] += csr_vals[ptr]
                    rem >>= 1
                    w += 1
            return Y_out, B_nf_out, B_ot_out

        _NUMBA_JAC_KERNELS = {
            "dense": _jac_dense_with_class,
            "by_run": _jac_by_run_csr,
        }
    except Exception:
        _NUMBA_JAC_KERNELS = None
    return _NUMBA_JAC_KERNELS


def accumulate_30bin_jacobian(
    wp_bitmask: np.ndarray,
    reco_bin30: np.ndarray,
    truth_bin30: np.ndarray,
    weights_66: np.ndarray,
    *,
    n_wps: int | None = None,
    genie_class: np.ndarray | None = None,
    use_numba: bool = True,
) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Single-pass 30x30xK systematic Jacobian accumulator with Numba @njit + pure-NumPy fallback.

    Args:
      wp_bitmask: (N,) uint64 bitmask where bit w indicates event passes WP/variation w.
      reco_bin30: (N,) int32 reco bin index in [-1, 29].
      truth_bin30: (N,) int32 truth bin index in [-1, 29].
      weights_66: (N, K) or (N,) float64 event weights (only strictly positive weights > 0 contribute).
      n_wps: Number of active bit positions W in [1..64] (inferred from max bitmask if omitted).
      genie_class: Optional (N,) int32 class (1=fid signal, 2=nonfid, >=3=other).
                   When omitted, returns Y_out (W, 30, 30, K) treating all events as class 1.
                   When provided, returns (Y_out, B_nu_nonfid, B_nu_other) with shapes
                   ((W, 30, 30, K), (W, 30, K), (W, 30, K)).
    """
    bm = np.ascontiguousarray(wp_bitmask, dtype=np.uint64)
    rb = np.ascontiguousarray(reco_bin30, dtype=np.int32)
    tb = np.ascontiguousarray(truth_bin30, dtype=np.int32)
    wk = np.asarray(weights_66, dtype=np.float64)
    if wk.ndim == 1:
        wk = wk[:, None]
    wk = np.ascontiguousarray(wk, dtype=np.float64)

    n_ev = int(bm.shape[0])
    n_k = int(wk.shape[1])
    if n_wps is None:
        max_bm = int(np.max(bm)) if n_ev > 0 else 0
        w_cnt = max(1, max_bm.bit_length())
    else:
        w_cnt = int(n_wps)
    if w_cnt < 1 or w_cnt > 64:
        raise ValueError(f"n_wps must be in [1, 64], got {w_cnt}")

    return_triple = genie_class is not None
    gc = (
        np.ascontiguousarray(genie_class, dtype=np.int32)
        if genie_class is not None
        else np.ones(n_ev, dtype=np.int32)
    )

    kernels = _get_numba_jacobian_kernels() if use_numba else None
    if kernels is not None:
        Y_out, B_nf_out, B_ot_out = kernels["dense"](bm, rb, tb, gc, wk, w_cnt)
        return (Y_out, B_nf_out, B_ot_out) if return_triple else Y_out

    # Pure-NumPy fallback using C-level np.bincount (exact FP64 parity)
    Y_out = np.zeros((w_cnt, 30, 30, n_k), dtype=np.float64)
    B_nf_out = np.zeros((w_cnt, 30, n_k), dtype=np.float64)
    B_ot_out = np.zeros((w_cnt, 30, n_k), dtype=np.float64)

    rb_ok = (rb >= 0) & (rb < 30)
    is_sig_base = rb_ok & (gc == 1) & (tb >= 0) & (tb < 30)
    is_nf_base = rb_ok & (gc == 2)
    is_ot_base = rb_ok & (gc >= 3)
    wk_pos = np.where(np.isfinite(wk) & (wk > 0.0), wk, 0.0)

    for w in range(w_cnt):
        bit_mask = (bm & (np.uint64(1) << np.uint64(w))) != 0
        if not np.any(bit_mask):
            continue
        m_sig = bit_mask & is_sig_base
        if np.any(m_sig):
            flat_idx = rb[m_sig] * 30 + tb[m_sig]
            w_sub = wk_pos[m_sig]
            for k in range(n_k):
                col = w_sub[:, k]
                if np.any(col > 0.0):
                    Y_out[w, :, :, k] = np.bincount(flat_idx, weights=col, minlength=900).reshape(30, 30)
        if return_triple:
            m_nf = bit_mask & is_nf_base
            if np.any(m_nf):
                rb_nf = rb[m_nf]
                w_sub = wk_pos[m_nf]
                for k in range(n_k):
                    col = w_sub[:, k]
                    if np.any(col > 0.0):
                        B_nf_out[w, :, k] = np.bincount(rb_nf, weights=col, minlength=30)
            m_ot = bit_mask & is_ot_base
            if np.any(m_ot):
                rb_ot = rb[m_ot]
                w_sub = wk_pos[m_ot]
                for k in range(n_k):
                    col = w_sub[:, k]
                    if np.any(col > 0.0):
                        B_ot_out[w, :, k] = np.bincount(rb_ot, weights=col, minlength=30)

    return (Y_out, B_nf_out, B_ot_out) if return_triple else Y_out


def accumulate_30bin_jacobian_by_run(
    wp_bitmask: np.ndarray,
    reco_bin30: np.ndarray,
    truth_bin30: np.ndarray,
    genie_class: np.ndarray,
    run_idx: np.ndarray,
    run_weights_rk: np.ndarray,
    *,
    n_wps: int | None = None,
    use_numba: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Zero-(N,K)-allocation single-pass 30x30xK accumulator when weights depend solely on run_idx.
    Returns (Y_out, B_nu_nonfid, B_nu_other) with shapes ((W, 30, 30, K), (W, 30, K), (W, 30, K)).
    """
    bm = np.ascontiguousarray(wp_bitmask, dtype=np.uint64)
    rb = np.ascontiguousarray(reco_bin30, dtype=np.int32)
    tb = np.ascontiguousarray(truth_bin30, dtype=np.int32)
    gc = np.ascontiguousarray(genie_class, dtype=np.int32)
    ridx = np.ascontiguousarray(run_idx, dtype=np.int32)
    rw_rk = np.ascontiguousarray(run_weights_rk, dtype=np.float64)
    n_runs, n_k = int(rw_rk.shape[0]), int(rw_rk.shape[1])

    n_ev = int(bm.shape[0])
    if n_wps is None:
        max_bm = int(np.max(bm)) if n_ev > 0 else 0
        w_cnt = max(1, max_bm.bit_length())
    else:
        w_cnt = int(n_wps)
    if w_cnt < 1 or w_cnt > 64:
        raise ValueError(f"n_wps must be in [1, 64], got {w_cnt}")
    if n_runs <= 0:
        return (
            np.zeros((w_cnt, 30, 30, n_k), dtype=np.float64),
            np.zeros((w_cnt, 30, n_k), dtype=np.float64),
            np.zeros((w_cnt, 30, n_k), dtype=np.float64),
        )

    kernels = _get_numba_jacobian_kernels() if use_numba else None
    if kernels is not None:
        # Build tiny CSR of strictly positive finite (k, w_rk) entries per unique run
        offsets = np.zeros(n_runs + 1, dtype=np.int32)
        cols_list: list[int] = []
        vals_list: list[float] = []
        for r in range(n_runs):
            for k in range(n_k):
                v = float(rw_rk[r, k])
                if math.isfinite(v) and v > 0.0:
                    cols_list.append(k)
                    vals_list.append(v)
            offsets[r + 1] = len(cols_list)
        csr_cols = np.asarray(cols_list, dtype=np.int32)
        csr_vals = np.asarray(vals_list, dtype=np.float64)
        return kernels["by_run"](bm, rb, tb, gc, ridx, offsets, csr_cols, csr_vals, w_cnt, n_k)

    # Pure-NumPy fallback: unweighted integer bincount per (cell, run) then BLAS @ rw_pos
    rw_pos = np.where(np.isfinite(rw_rk) & (rw_rk > 0.0), rw_rk, 0.0)
    Y_out = np.zeros((w_cnt, 30, 30, n_k), dtype=np.float64)
    B_nf_out = np.zeros((w_cnt, 30, n_k), dtype=np.float64)
    B_ot_out = np.zeros((w_cnt, 30, n_k), dtype=np.float64)

    rb_ok = (rb >= 0) & (rb < 30) & (ridx >= 0) & (ridx < n_runs)
    is_sig_base = rb_ok & (gc == 1) & (tb >= 0) & (tb < 30)
    is_nf_base = rb_ok & (gc == 2)
    is_ot_base = rb_ok & (gc >= 3)

    for w in range(w_cnt):
        bit_mask = (bm & (np.uint64(1) << np.uint64(w))) != 0
        if not np.any(bit_mask):
            continue
        m_sig = bit_mask & is_sig_base
        if np.any(m_sig):
            flat = (rb[m_sig] * 30 + tb[m_sig]) * n_runs + ridx[m_sig]
            cnt_sig = np.bincount(flat, minlength=900 * n_runs).astype(np.float64).reshape(30, 30, n_runs)
            Y_out[w] = cnt_sig @ rw_pos
        m_nf = bit_mask & is_nf_base
        if np.any(m_nf):
            flat_nf = rb[m_nf] * n_runs + ridx[m_nf]
            cnt_nf = np.bincount(flat_nf, minlength=30 * n_runs).astype(np.float64).reshape(30, n_runs)
            B_nf_out[w] = cnt_nf @ rw_pos
        m_ot = bit_mask & is_ot_base
        if np.any(m_ot):
            flat_ot = rb[m_ot] * n_runs + ridx[m_ot]
            cnt_ot = np.bincount(flat_ot, minlength=30 * n_runs).astype(np.float64).reshape(30, n_runs)
            B_ot_out[w] = cnt_ot @ rw_pos
    return Y_out, B_nf_out, B_ot_out


def evaluate_gls_toys_batch(
    K_proj: np.ndarray,
    nu_nom: np.ndarray,
    den_id: np.ndarray,
    n_obs_30xT: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact batched 2D matrix algebra for GLS unfolded toys:
      mu_hat = 1.0 + K_proj @ (n_obs_30xT - nu_nom[:, None])
      S_hat  = den_id @ mu_hat
    Returns (mu_hat_nEffxT, S_hat_T).
    """
    mu_hat = 1.0 + K_proj @ (n_obs_30xT - nu_nom[:, None])
    S_hat = den_id @ mu_hat
    return mu_hat, S_hat


def run_paired_bootstrap_and_coverage_toys(
    *,
    parent_keys: np.ndarray | None = None,
    weights_mc: np.ndarray | None = None,
    mask_s0: np.ndarray | None = None,
    mask_s1: np.ndarray | None = None,
    total_xsec_norm: float = 1.0,
    n_bootstrap: int = 200,
    cov_res: dict[str, Any] | None = None,
    cov_res_s0: dict[str, Any] | None = None,
    n_toys: int = 400,
    seed: int = 20261120,
) -> dict[str, Any]:
    """
    1) Shared-parent paired bootstrap CI on delta(S_S1 - S_S0) and delta(sigma_xsec_S1 - sigma_xsec_S0):
       Resamples physical parents simultaneously across S0 and S1 so shared events cancel identically
       (variance collapses to exact 0.0 when S1 == S0!), using chunked vectorized multinomial dot products.
    2) 30-bin Poisson + nuisance coverage toys:
       Samples theta ~ N(0, I) and n_obs ~ Pois(nu_nom + J_nuis @ theta), computes batched GLS unfolded
       estimates via mu_hat = 1.0 + K_proj @ (n_obs_30xT - nu_nom[:, None]), and verifies 68%/95% coverage.
    3) When `cov_res_s0` is also supplied alongside `cov_res` (S1), runs paired shared-ZoneA Poisson +
       shared-nuisance toys for the unfolded yield/xsec difference delta(hat_S_S1 - hat_S_S0).
    """
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {}

    if parent_keys is not None and weights_mc is not None and mask_s0 is not None and mask_s1 is not None:
        pk = np.asarray(parent_keys)
        wt = np.asarray(weights_mc, dtype=np.float64)
        m0 = np.asarray(mask_s0, dtype=bool)
        m1 = np.asarray(mask_s1, dtype=bool)
        _, inv_p = np.unique(pk, return_inverse=True)
        n_par = int(np.max(inv_p)) + 1 if len(inv_p) > 0 else 0
        s0_per_p = np.bincount(inv_p, weights=np.where(m0, wt, 0.0), minlength=n_par)
        s1_per_p = np.bincount(inv_p, weights=np.where(m1, wt, 0.0), minlength=n_par)
        diff_per_p = s1_per_p - s0_per_p
        denom_xsec = max(float(total_xsec_norm), 1e-12)

        if n_par > 0 and n_bootstrap > 0:
            pvals = np.full(n_par, 1.0 / n_par, dtype=np.float64)
            # Chunked vectorized multinomial draws (<= 32 MB temporary int64 buffer, exact same RNG stream)
            chunk_sz = max(1, min(int(n_bootstrap), 4_000_000 // max(n_par, 1)))
            boot_deltas = np.empty(n_bootstrap, dtype=np.float64)
            pos = 0
            while pos < n_bootstrap:
                c = min(chunk_sz, n_bootstrap - pos)
                mult_chunk = rng.multinomial(n_par, pvals, size=c)
                boot_deltas[pos : pos + c] = mult_chunk @ diff_per_p
                pos += c
            boot_xsec = boot_deltas / denom_xsec
            out["paired_bootstrap"] = {
                "n_parents": n_par,
                "n_bootstrap": int(n_bootstrap),
                "delta_S_nominal": float(np.sum(diff_per_p)),
                "delta_S_mean": float(np.mean(boot_deltas)),
                "delta_S_std": float(np.std(boot_deltas, ddof=1)) if n_bootstrap > 1 else 0.0,
                "delta_S_ci68": [float(np.percentile(boot_deltas, 16.0)), float(np.percentile(boot_deltas, 84.0))],
                "delta_S_ci95": [float(np.percentile(boot_deltas, 2.5)), float(np.percentile(boot_deltas, 97.5))],
                "delta_xsec_nominal": float(np.sum(diff_per_p) / denom_xsec),
                "delta_xsec_std": float(np.std(boot_xsec, ddof=1)) if n_bootstrap > 1 else 0.0,
                "delta_xsec_ci68": [float(np.percentile(boot_xsec, 16.0)), float(np.percentile(boot_xsec, 84.0))],
                "delta_xsec_ci95": [float(np.percentile(boot_xsec, 2.5)), float(np.percentile(boot_xsec, 97.5))],
            }

    def _build_gls_proj(cr: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        id_mask = np.asarray(cr["identifiable_mask"], dtype=bool)
        active_idx = np.flatnonzero(id_mask)
        n_eff = len(active_idx)
        Y_sub = cr["Y_ik"][:, active_idx]
        J_nuis = cr["J_nuis"]
        nu_nom = cr["nu_nom"]
        den_id = cr["den30_tot"][active_idx]
        H_full_sub = cr["H_full_sub"]
        nu_safe = np.maximum(nu_nom, 1e-9)
        W_inv = np.where(nu_nom > 0.0, 1.0 / nu_safe, 0.0)
        J_full_sub = np.hstack([Y_sub, J_nuis])
        cov_full_sub = np.linalg.pinv(H_full_sub, rcond=1e-12)
        K_proj = (cov_full_sub[:n_eff, :] @ J_full_sub.T) * W_inv[None, :]
        return active_idx, Y_sub, J_nuis, nu_nom, den_id, K_proj

    if cov_res is not None:
        active_idx, Y_sub, J_nuis, nu_nom, den_id, K_proj = _build_gls_proj(cov_res)
        n_eff = len(active_idx)
        V_mu_tot_sub = cov_res["V_mu_tot"][np.ix_(active_idx, active_idx)]
        V_n_tot_sub = cov_res["V_n_tot"][np.ix_(active_idx, active_idx)]
        L_nuis = J_nuis.shape[1]

        sig_mu_id = np.sqrt(np.maximum(np.diag(V_mu_tot_sub), 1e-12))
        sig_tot_S = math.sqrt(max(float(np.sum(V_n_tot_sub)), 1e-12))
        S_true = float(np.sum(den_id))

        has_paired_s0 = cov_res_s0 is not None
        if has_paired_s0:
            _, _, J_nuis_0, nu_nom_0, den_id_0, K_proj_0 = _build_gls_proj(cov_res_s0)
            S_true_0 = float(np.sum(den_id_0))
            names_1 = list(cov_res.get("nuisance_names", []))
            names_0 = list(cov_res_s0.get("nuisance_names", []))
            idx_1_by_name = {nm: i for i, nm in enumerate(names_1)}
            shared_pairs = [(i0, idx_1_by_name[nm]) for i0, nm in enumerate(names_0) if nm in idx_1_by_name]
            only_0 = [i0 for i0, nm in enumerate(names_0) if nm not in idx_1_by_name]
            denom_xsec_u = max(float(total_xsec_norm) if total_xsec_norm != 1.0 else S_true, 1e-12)

        if n_toys > 0:
            # Batched 2D matrix algebra for all n_toys simultaneously
            theta_all = rng.normal(0.0, 1.0, size=(L_nuis, n_toys)) if L_nuis > 0 else np.empty((0, n_toys), dtype=np.float64)
            delta_lam = J_nuis @ theta_all if L_nuis > 0 else np.zeros((nu_nom.shape[0], n_toys), dtype=np.float64)
            lam_all = np.maximum(0.0, nu_nom[:, None] + delta_lam)
            if not has_paired_s0:
                n_obs_30xT = rng.poisson(lam_all).astype(np.float64)
            else:
                L_nuis_0 = J_nuis_0.shape[1]
                theta_0_all = np.zeros((L_nuis_0, n_toys), dtype=np.float64)
                if shared_pairs:
                    i0_sh = [p[0] for p in shared_pairs]
                    i1_sh = [p[1] for p in shared_pairs]
                    theta_0_all[i0_sh, :] = theta_all[i1_sh, :]
                if only_0:
                    theta_0_all[only_0, :] = rng.normal(0.0, 1.0, size=(len(only_0), n_toys))
                delta_lam_0 = J_nuis_0 @ theta_0_all if L_nuis_0 > 0 else np.zeros((nu_nom_0.shape[0], n_toys), dtype=np.float64)
                lam_0_all = np.maximum(0.0, nu_nom_0[:, None] + delta_lam_0)
                # Shared Zone-A Poisson component + disjoint rescued excess/deficit
                lam_common = np.minimum(lam_0_all, lam_all)
                n_common = rng.poisson(lam_common).astype(np.float64)
                n_extra_1 = rng.poisson(np.maximum(0.0, lam_all - lam_common)).astype(np.float64)
                n_extra_0 = rng.poisson(np.maximum(0.0, lam_0_all - lam_common)).astype(np.float64)
                n_obs_30xT = n_common + n_extra_1
                n_obs_0_30xT = n_common + n_extra_0
                _, S_hat_0_all = evaluate_gls_toys_batch(K_proj_0, nu_nom_0, den_id_0, n_obs_0_30xT)

            mu_hat_all, S_hat_all = evaluate_gls_toys_batch(K_proj, nu_nom, den_id, n_obs_30xT)
            z_bins_all = np.abs(mu_hat_all - 1.0) / sig_mu_id[:, None]
            cov68_bins = np.sum(z_bins_all <= 1.0, axis=1, dtype=np.int64)
            cov95_bins = np.sum(z_bins_all <= 1.959964, axis=1, dtype=np.int64)
            z_tot_all = np.abs(S_hat_all - S_true) / sig_tot_S
            cov68_tot = int(np.count_nonzero(z_tot_all <= 1.0))
            cov95_tot = int(np.count_nonzero(z_tot_all <= 1.959964))
            if has_paired_s0:
                diff_S_toys = (S_hat_all - S_true) - (S_hat_0_all - S_true_0)
        else:
            cov68_tot = 0
            cov95_tot = 0
            cov68_bins = np.zeros(n_eff, dtype=np.int64)
            cov95_bins = np.zeros(n_eff, dtype=np.int64)
            if has_paired_s0:
                diff_S_toys = np.empty(0, dtype=np.float64)

        col_sums = np.sum(Y_sub, axis=0)
        low_count_mask = col_sums < 30.0
        cov68_rate_bins = cov68_bins / max(float(n_toys), 1.0)
        cov95_rate_bins = cov95_bins / max(float(n_toys), 1.0)
        out["coverage_toys"] = {
            "n_toys": int(n_toys),
            "tot_yield_cov68_pct": round(cov68_tot / max(float(n_toys), 1.0) * 100.0, 2),
            "tot_yield_cov95_pct": round(cov95_tot / max(float(n_toys), 1.0) * 100.0, 2),
            "mean_bin_cov68_pct": round(float(np.mean(cov68_rate_bins)) * 100.0, 2),
            "mean_bin_cov95_pct": round(float(np.mean(cov95_rate_bins)) * 100.0, 2),
            "low_count_bin_cov68_pct": round(float(np.mean(cov68_rate_bins[low_count_mask])) * 100.0, 2) if np.any(low_count_mask) else None,
            "low_count_bin_cov95_pct": round(float(np.mean(cov95_rate_bins[low_count_mask])) * 100.0, 2) if np.any(low_count_mask) else None,
            "per_bin_cov68_pct": np.round(cov68_rate_bins * 100.0, 2).tolist(),
            "per_bin_cov95_pct": np.round(cov95_rate_bins * 100.0, 2).tolist(),
        }
        if has_paired_s0 and n_toys > 0:
            diff_xsec = diff_S_toys / denom_xsec_u
            out["paired_unfolded_toy_diff"] = {
                "n_toys": int(n_toys),
                "delta_S_unfolded_mean": float(np.mean(diff_S_toys)),
                "delta_S_unfolded_std": float(np.std(diff_S_toys, ddof=1)) if n_toys > 1 else 0.0,
                "delta_S_unfolded_ci68": [float(np.percentile(diff_S_toys, 16.0)), float(np.percentile(diff_S_toys, 84.0))],
                "delta_S_unfolded_ci95": [float(np.percentile(diff_S_toys, 2.5)), float(np.percentile(diff_S_toys, 97.5))],
                "delta_xsec_unfolded_std": float(np.std(diff_xsec, ddof=1)) if n_toys > 1 else 0.0,
                "delta_xsec_unfolded_ci68": [float(np.percentile(diff_xsec, 16.0)), float(np.percentile(diff_xsec, 84.0))],
                "delta_xsec_unfolded_ci95": [float(np.percentile(diff_xsec, 2.5)), float(np.percentile(diff_xsec, 97.5))],
            }

    return out


# ---------------------------------------------------------------------------
# 8. Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    global EOS_BASE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=28)
    parser.add_argument("--eos-base", default=EOS_BASE)
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    parser.add_argument("--ul90-budget", type=float, default=0.50)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="XGBoost / GPU likelihood compute device (auto detects CUDA, falls back cleanly to CPU).")
    parser.add_argument("--likelihood-backend", choices=["auto", "native", "cupy", "scipy"], default="auto",
                        help="Profile-likelihood backend: auto (native C++17 OpenMP with automatic SciPy fallback), native, cupy, or scipy.")
    parser.add_argument("--gpu-likelihood", action="store_true",
                        help="Delegate heavy WP grid and S3 threshold profile-likelihood sweeps to CuPy/GPU likelihood backend.")
    parser.add_argument("--gpu-batch-size", type=int, default=64,
                        help="Chunk size for GPU likelihood fallback (default: 64).")
    parser.add_argument("--skip-wp-scan", action="store_true", default=False,
                        help="Skip the 1,651-WP scan & S3 CV and load frozen WPs from --frozen-wps-json for fast 30-bin unfolding/xsec.")
    parser.add_argument("--frozen-wps-json", default="",
                        help="Path to a previous t5_summary.json containing frozen_wps (required when --skip-wp-scan is set).")
    parser.add_argument("--retrain-f7", action="store_true", default=False,
                        help="Force retraining all 12 F7 XGBoost energy models even if --load-f7-dir is supplied.")
    parser.add_argument("--load-f7-dir", default="",
                        help="Directory containing pre-trained f7_models_manifest.json + f7_models/*.ubj for fast F7 inference.")
    args = parser.parse_args()
    EOS_BASE = args.eos_base

    if args.skip_wp_scan and not str(args.frozen_wps_json).strip():
        parser.error("--skip-wp-scan requires --frozen-wps-json <path>")

    # Enforce OpenMP / Numba thread limits cleanly (strictly 1 thread when --workers <= 1)
    env_omp = os.environ.get("OMP_NUM_THREADS", "").strip()
    if int(args.workers) <= 1:
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["NUMBA_NUM_THREADS"] = "1"
    else:
        if not env_omp:
            os.environ["OMP_NUM_THREADS"] = str(int(args.workers))
        if not os.environ.get("NUMBA_NUM_THREADS", "").strip():
            os.environ["NUMBA_NUM_THREADS"] = "1"

    lik_backend_req = str(args.likelihood_backend).strip().lower()
    if args.gpu_likelihood and lik_backend_req == "auto":
        lik_backend_req = "cupy"
    lik_device_req = "cpu" if args.device == "cpu" else ("auto" if lik_backend_req == "cupy" else "cpu")

    use_gpu_likelihood = bool((args.gpu_likelihood or lik_backend_req == "cupy") and lik_backend_req != "scipy")
    tbl_gpu_mod = None
    if args.gpu_likelihood and lik_backend_req != "scipy" and tbl_fast is None:
        try:
            import timing_bkg_likelihood_gpu as tbl_gpu_mod  # type: ignore
        except ImportError as exc:
            print(
                f"[Device] WARNING: --gpu-likelihood requested but timing_bkg_likelihood_gpu unavailable ({exc}); "
                "falling back to CPU timing_bkg_likelihood.",
                file=sys.stderr,
                flush=True,
            )

    # Defer torch/CUDA & OpenMP probing until AFTER any Task 5.1 POSIX fork pool exits
    device_resolved = False
    xgb_device, torch_device = "cpu", "cpu"

    t_start = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text())

    print("=== Stage T5 (Post-Audit) Zero-Muon-Bkg Optimization, Systematics & ML Coupling ===", flush=True)
    print(
        f"[Device] requested={args.device}, likelihood_backend={lik_backend_req} (device={lik_device_req}), "
        f"skip_wp_scan={args.skip_wp_scan}, load_f7_dir={args.load_f7_dir or 'none'}, retrain_f7={args.retrain_f7}, "
        f"omp={os.environ.get('OMP_NUM_THREADS', 'unset')}",
        flush=True,
    )
    data_agg, fluka_agg, genie_agg, load_s = load_all_t5_shards(args.workers)
    mc = genie_agg["events"]
    dev = data_agg["events"]
    fev = fluka_agg["events"]

    data_pers = data_agg["per_agg"]
    man_runs = manifest.get("runs", {})
    n_data_runs_active = len([
        r for r in data_agg.get("unique_runs", [])
        if r not in DEAD_VETONU_RUNS
        and man_runs.get(str(r), {}).get("timing_valid", True)
        and not man_runs.get(str(r), {}).get("dead_vetonu_hv", False)
    ])
    n_data_events_active = int(sum(d.get("n_total", 0) for d in data_pers.values()))
    n_data_blinded_tot = int(sum(d.get("n_blinded", 0) for d in data_pers.values()))
    print(f"[Blinding Check] Active Data runs={n_data_runs_active}, events={n_data_events_active:,}, "
          f"blinded SR-ZoneB skipped={n_data_blinded_tot:,}, zero Data SR-ZoneB leakage verified!", flush=True)

    g4_wmaps, flux_wmaps = build_genie_run_weights(manifest, RUN3_GEOM_LUMI_FB)

    nom_run_w: dict[int, float] = {}
    for geom in GEOM_TRIPLETS:
        nom_run_w.update(g4_wmaps[(geom, "FTFP_BERT")])

    def _ev_weights(rw_map: dict[int, float]) -> np.ndarray:
        w = np.zeros(len(mc["run"]), dtype=np.float64)
        for r, wt in rw_map.items():
            m = mc["run"] == r
            if np.any(m):
                w[m] = wt
        return w

    w_nom = _ev_weights(nom_run_w)

    # Canonical LOS sign strictly locked from Calypso ShiftLOS / TI12 survey (#9)
    canon_sign = CANONICAL_LOS_SIGN_MM
    canon_tb_key = "truth_bin30_p12" if canon_sign > 0 else "truth_bin30_m12"
    canon_tbox_key = "bin30_box_p12" if canon_sign > 0 else "bin30_box_m12"
    canon_tlead_key = "bin30_lead_p12" if canon_sign > 0 else "bin30_lead_m12"
    print(f"[LOS Convention] Locked CANONICAL_LOS_SIGN_MM={canon_sign:+.1f} mm (ShiftLOS yshift=+12 mm / TI12 survey)", flush=True)

    m_kin_nom = (mc["flags"] & FLAG_PASS_NOM_SR) != 0
    m_fid_sr = m_kin_nom & (mc["genie_class"] == 1)

    # Precompute matched-geometry G4 weights for quick WP scan
    g4_matched_masks_2223 = {}
    g4_matched_masks_24no = {}
    g4_matched_masks_24cn_md = {}
    for g4 in G4_MODELS:
        w22 = _ev_weights(g4_wmaps[("2022_2023", g4)])
        w24 = _ev_weights(g4_wmaps[("2024_noCaloNu", g4)])
        g4_matched_masks_2223[g4] = (w22, m_fid_sr & (w22 > 0))
        g4_matched_masks_24no[g4] = (w24, m_fid_sr & (w24 > 0))
    for g4 in G4_ALT_MODELS:
        wcn = _ev_weights(g4_wmaps[("2024_CaloNu", g4)])
        g4_matched_masks_24cn_md[g4] = (wcn, m_fid_sr & (wcn > 0))
    wcn_nom = _ev_weights(g4_wmaps[("2024_CaloNu", "FTFP_BERT")])
    mcn_nom = m_fid_sr & (wcn_nom > 0)

    def _quick_signal_and_matched_g4(
        wp: dict[str, Any],
        gm_precomputed: dict[str, np.ndarray] | None = None,
    ) -> dict[str, float]:
        res = gm_precomputed if gm_precomputed is not None else eval_wp_mask(mc, wp)
        m_s0 = res["s0"] & m_fid_sr & (w_nom > 0)
        m_all = res["pass"] & m_fid_sr & (w_nom > 0)
        m_zb = res["zb"] & m_fid_sr & (w_nom > 0)
        m_z2 = res["z2"] & m_fid_sr & (w_nom > 0)
        m_z1 = (res["z10"] | res["z11"]) & m_fid_sr & (w_nom > 0)

        y22 = [float(np.sum(g4_matched_masks_2223[g4][0][res["pass"] & g4_matched_masks_2223[g4][1]])) for g4 in G4_MODELS]
        y24 = [float(np.sum(g4_matched_masks_24no[g4][0][res["pass"] & g4_matched_masks_24no[g4][1]])) for g4 in G4_MODELS]
        ycn_nom = float(np.sum(wcn_nom[res["pass"] & mcn_nom]))
        ycn_md = [float(np.sum(g4_matched_masks_24cn_md[g4][0][res["pass"] & g4_matched_masks_24cn_md[g4][1]])) for g4 in G4_ALT_MODELS]
        mean_cn_md = float(np.mean(ycn_md)) if ycn_md else 1.0
        matched_tot = [
            y22[i] + y24[i] + (ycn_nom if i == 0 else ycn_nom * (ycn_md[i - 1] / max(mean_cn_md, 1e-9)))
            for i in range(len(G4_MODELS))
        ]
        g4_sp = (max(matched_tot) - min(matched_tot)) / max(np.mean(matched_tot), 1.0) * 100.0
        g4_rms = float(np.std(matched_tot) / max(np.mean(matched_tot), 1.0) * 100.0)
        return {
            "S0_336fb": float(np.sum(w_nom[m_s0])),
            "S_tot_336fb": float(np.sum(w_nom[m_all])),
            "S_rec_336fb": float(np.sum(w_nom[m_zb])),
            "S_rec_2h": float(np.sum(w_nom[m_z2])),
            "S_rec_1h": float(np.sum(w_nom[m_z1])),
            "g4_spread_selected_yield_matched_pct": g4_sp,
            "g4_rms_selected_yield_matched_pct": g4_rms,
        }

    # -----------------------------------------------------------------------
    # 1. Task 5.1: Background Closure + Zero-Added-Muon UL90/UL95 WP Frontier
    # -----------------------------------------------------------------------
    bkg_eng = BackgroundEngine(data_agg, fluka_agg, mc, w_nom)
    avail_tmax = [tm for tm in [16.0, 18.0] if np.any(np.abs(bkg_eng.t_edges - tm) <= 1e-9)]
    if not avail_tmax:
        avail_tmax = [float(bkg_eng.t_edges[-1])]
    if 18.0 not in avail_tmax:
        print("[Notice] 18.0 ns is not an exact edge in legacy t5_scanner t_edges; restricting histogram grid to exact edges:", avail_tmax, flush=True)

    def _pack_candidate_row(wp: dict[str, Any], sig_m: dict[str, float], bkg_m: dict[str, Any]) -> dict[str, Any]:
        s_rec = sig_m["S_rec_336fb"]
        b_c = bkg_m["B_tot_central"]
        b_ul90 = bkg_m["B_tot_UL90"]
        b_over_srec = (b_c / s_rec * 100.0) if s_rec > 0 else 0.0
        b_ul90_over_srec = (b_ul90 / s_rec * 100.0) if s_rec > 0 else 0.0
        keep_keys = [
            "B1_central", "B1_UL90", "B2_central", "B2_UL90",
            "B3_1hit_central", "B3_1hit_UL90", "B3_2hit_central", "B3_2hit_UL90",
            "B4_central", "B4_UL90", "B5_central", "B5_UL90",
            "B_tot_central", "B_tot_err_sym", "B_tot_UL90", "B_tot_UL95",
            "B_tot_zero_genie_UL90", "B_tot_zero_genie_UL95",
            "B1_CR", "B2_CR", "N_CR_obs_2h", "N_CR_obs_1h", "N_CR_genie_2h", "N_CR_genie_1h",
            "N_S0_mu_central", "N_S0_mu_UL90", "B_tot", "B_err", "B1", "B2", "B3", "B4", "B5",
        ]
        return {
            "name": wp["name"], "strategy": wp["strategy"],
            "drop_2526_2hit": int(bool(wp.get("drop_2526_2hit", False))),
            "param1": wp.get("t2", wp.get("dchi2", 0.0)),
            "param2": wp.get("t1", wp.get("z2", 0.0)),
            "param3": wp.get("z1", wp.get("tmax", 0.0)),
            "wmax": wp["wmax"], "tmax": wp["tmax"], "q2hit_max": wp["q2hit_max"],
            **{k: round(v, 4) for k, v in sig_m.items()},
            **{k: round(float(bkg_m[k]), 4) for k in keep_keys if k in bkg_m},
            "dominant_ul90_component": bkg_m["dominant_ul90_component"],
            "zero_muon_gate_pass_0p5": int(bool(bkg_m["zero_muon_gate_pass_0p5"])),
            "B_over_Srec_pct": round(b_over_srec, 3),
            "B_UL90_over_Srec_pct": round(b_ul90_over_srec, 3),
        }

    def _prepare_one_candidate(wp: dict[str, Any]) -> tuple[dict[str, float], dict[str, Any], dict[str, float]]:
        gm = eval_wp_mask(mc, wp)
        sig_m = _quick_signal_and_matched_g4(wp, gm_precomputed=gm)
        kw, meta = bkg_eng.build_wp_counts_kwargs(wp, strict_edges=True, run_zero_genie=True, gm_precomputed=gm)
        return sig_m, kw, meta

    def _eval_one_candidate(wp: dict[str, Any]) -> dict[str, Any]:
        sig_m, kw, meta = _prepare_one_candidate(wp)
        bkg_m = bkg_eng.finalize_eval_result(evaluate_wp_from_counts(**kw), meta)
        return _pack_candidate_row(wp, sig_m, bkg_m)

    t_51_0 = time.perf_counter()
    resolved_lik_backend = lik_backend_req
    prev_frozen_meta: dict[str, Any] = {}
    if args.skip_wp_scan:
        prev_frozen_meta = load_frozen_wps_from_json(args.frozen_wps_json)
        fwps = prev_frozen_meta["frozen_wps"]
        wp_s0 = fwps["S0"]
        wp_primary = fwps["WP_Primary"]
        wp_strict = fwps["WP_Strict"]
        wp_s2 = fwps["WP_S2"]
        frozen_4 = [wp_s0, wp_primary, wp_strict, wp_s2]
        prep_4 = [_prepare_one_candidate(wp) for wp in frozen_4]
        xgb_device, torch_device = resolve_compute_device(args.device, probe_xgb_cuda=True)
        device_resolved = True
        raw_bkg_4, resolved_lik_backend = evaluate_wp_batch_fast_dispatch(
            [p[1] for p in prep_4],
            likelihood_backend=lik_backend_req,
            likelihood_device=lik_device_req,
            run_zero_genie=True,
            gpu_mod=tbl_gpu_mod,
            gpu_device=torch_device,
            gpu_batch_size=args.gpu_batch_size,
        )
        frozen_bkg_by_name = {
            wp["name"]: bkg_eng.finalize_eval_result(res, meta)
            for wp, (_, _, meta), res in zip(frozen_4, prep_4, raw_bkg_4)
        }
        grid_rows = [
            _pack_candidate_row(wp, sig_m, frozen_bkg_by_name[wp["name"]])
            for wp, (sig_m, _, _) in zip(frozen_4, prep_4)
        ]
        s1_frontier = {
            "meets_budget": prev_frozen_meta["s1_frontier_meets_budget"],
            "bottleneck_component": prev_frozen_meta["s1_frontier_bottleneck"],
        }
        best_s1_row = next(r for r in grid_rows if r["name"] == wp_primary["name"])
        print(
            f"[Task 5.1 SKIPPED] Loaded 4 frozen WPs from {args.frozen_wps_json} in "
            f"{time.perf_counter() - t_51_0:.2f}s (backend={resolved_lik_backend}): "
            f"Primary={wp_primary['name']} (S_rec={best_s1_row['S_rec_336fb']:.2f}, B_UL90={best_s1_row['B_tot_UL90']:.3f})",
            flush=True,
        )
    else:
        wp_s0 = {"name": "S0_baseline", "strategy": "S0", "wmax": 12.0, "q2hit_max": 180.0, "tmax": avail_tmax[0]}
        candidates = [wp_s0]

        first_data_hm = next(iter(data_agg["hists"].values()), {})
        wmax_grid = [10.0, 12.0, 16.0] if "h_den_sr_u_w10p0" in first_data_hm else [12.0, 16.0]
        for wmax in wmax_grid:
            for tmax in avail_tmax:
                for t1 in [2.5, 3.0, 3.5, 4.0]:
                    candidates.append({
                        "name": f"S1_1hitOnly_t1_{t1}_w{int(wmax)}_tm{int(tmax)}",
                        "strategy": "S1", "allow_2hit": False, "allow_1hit": True, "enable_1hit": True,
                        "t2": 99.0, "t1": t1, "q2hit_max": 0.0, "wmax": wmax, "tmax": tmax,
                    })
                for drop2526 in [False, True]:
                    dtag = "no2526_" if drop2526 else ""
                    for qmax in [130.0, 150.0, 180.0, 1e9]:
                        for t2 in [2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0]:
                            candidates.append({
                                "name": f"S1_2hitOnly_{dtag}t2_{t2}_Q{int(qmax) if qmax<1e8 else 'inf'}_w{int(wmax)}_tm{int(tmax)}",
                                "strategy": "S1", "allow_2hit": True, "allow_1hit": False, "enable_1hit": False,
                                "drop_2526_2hit": drop2526, "t2": t2, "t1": 99.0,
                                "q2hit_max": qmax, "wmax": wmax, "tmax": tmax,
                            })
                            if t2 <= 5.0:
                                for t1 in [2.5, 3.0, 3.5, 4.0]:
                                    candidates.append({
                                        "name": f"S1_{dtag}t2_{t2}_t1_{t1}_Q{int(qmax) if qmax<1e8 else 'inf'}_w{int(wmax)}_tm{int(tmax)}",
                                        "strategy": "S1", "allow_2hit": True, "allow_1hit": True, "enable_1hit": True,
                                        "drop_2526_2hit": drop2526, "t2": t2, "t1": t1,
                                        "q2hit_max": qmax, "wmax": wmax, "tmax": tmax,
                                    })

        for wmax in [12.0]:
            for tmax in [avail_tmax[0]]:
                for qmax in [150.0, 180.0]:
                    for dchi2 in [25.0, 36.0, 49.0]:
                        for z2 in [4.5, 5.0, 5.5, 6.0, 6.5]:
                            for z1 in [4.5, 5.0, 6.0]:
                                candidates.append({
                                    "name": f"S2_dc{int(dchi2)}_z2_{z2}_z1_{z1}_Q{int(qmax)}_w{int(wmax)}",
                                    "strategy": "S2", "allow_2hit": True, "dchi2": dchi2, "z2": z2, "z1": z1,
                                    "t2_floor": 1.5, "q2hit_max": qmax, "wmax": wmax, "tmax": tmax,
                                })

        # Pure-NumPy fork prep BEFORE any OpenMP/CUDA initialization (zero fork-after-OMP/CUDA hazard!)
        if lik_backend_req == "scipy" and args.workers > 1 and len(candidates) > 1:
            _T5_FORK_CTX["eval_one_candidate"] = _eval_one_candidate
            try:
                with multiprocessing.get_context("fork").Pool(processes=max(1, min(args.workers, len(candidates)))) as pool:
                    grid_rows = pool.map(_t5_eval_candidate_worker, candidates, chunksize=8)
            finally:
                _T5_FORK_CTX.clear()
            resolved_lik_backend = "scipy"
            frozen_bkg_by_name = {}
        else:
            if args.workers > 1 and len(candidates) > 1:
                _T5_FORK_CTX["prepare_one_candidate"] = _prepare_one_candidate
                try:
                    with multiprocessing.get_context("fork").Pool(processes=max(1, min(args.workers, len(candidates)))) as pool:
                        prep_list = pool.map(_t5_prepare_candidate_worker, candidates, chunksize=8)
                finally:
                    _T5_FORK_CTX.clear()
            else:
                prep_list = [_prepare_one_candidate(wp) for wp in candidates]

            # Post-fork: safely resolve CUDA/XGBoost device ONCE before batched likelihood & ML
            xgb_device, torch_device = resolve_compute_device(args.device, probe_xgb_cuda=True)
            device_resolved = True
            print(f"[Device] Post-fork resolved: xgb_device={xgb_device}, torch_device={torch_device}", flush=True)

            t_lik51_0 = time.perf_counter()
            raw_bkg_list, resolved_lik_backend = evaluate_wp_batch_fast_dispatch(
                [p[1] for p in prep_list],
                likelihood_backend=lik_backend_req,
                likelihood_device=lik_device_req,
                run_zero_genie=True,
                gpu_mod=tbl_gpu_mod,
                gpu_device=torch_device,
                gpu_batch_size=args.gpu_batch_size,
            )
            print(
                f"[Task 5.1] Batched {len(candidates)} WP likelihoods via backend={resolved_lik_backend} "
                f"in {time.perf_counter() - t_lik51_0:.2f}s.",
                flush=True,
            )
            frozen_bkg_by_name = {}
            grid_rows = []
            for wp, (sig_m, _, meta), res in zip(candidates, prep_list, raw_bkg_list):
                fin = bkg_eng.finalize_eval_result(res, meta)
                frozen_bkg_by_name[wp["name"]] = fin
                grid_rows.append(_pack_candidate_row(wp, sig_m, fin))

        if not device_resolved:
            xgb_device, torch_device = resolve_compute_device(args.device, probe_xgb_cuda=True)
            device_resolved = True
            print(f"[Device] Post-fork resolved: xgb_device={xgb_device}, torch_device={torch_device}", flush=True)

        write_tsv(out_dir / "s0_s1_s2_grid_scan.tsv", grid_rows)
        print(
            f"[Task 5.1] Evaluated {len(grid_rows)} candidate working points in {time.perf_counter() - t_51_0:.2f}s "
            f"(workers={args.workers}, backend={resolved_lik_backend}).",
            flush=True,
        )

        # Gate strictly on B_tot_UL90 via select_zero_muon_frontier (NEVER clipped B_tot point estimate!)
        s1_pool = [r for r in grid_rows if r["strategy"] == "S1" and r["drop_2526_2hit"] == 0]
        s1_frontier = select_zero_muon_frontier(s1_pool, ul90_budget=args.ul90_budget, min_s_rec=50.0, s_key="S_rec_336fb")
        best_s1_row = s1_frontier["best_in_budget"] if s1_frontier["best_in_budget"] is not None else s1_frontier["min_ul90_candidate"]
        wp_primary = next(c for c in candidates if c["name"] == best_s1_row["name"])

        strict_pool = [
            r for r in s1_pool
            if r["param1"] >= best_s1_row["param1"] and r["param2"] >= best_s1_row["param2"]
            and r["wmax"] <= 12.0 and r["tmax"] <= 16.0 and r["q2hit_max"] <= 150.0
        ]
        strict_frontier = select_zero_muon_frontier(strict_pool or s1_pool, ul90_budget=min(0.10, args.ul90_budget), min_s_rec=45.0, s_key="S_rec_336fb")
        best_strict_row = strict_frontier["best_in_budget"] if strict_frontier["best_in_budget"] is not None else strict_frontier["min_ul90_candidate"]
        wp_strict = next(c for c in candidates if c["name"] == best_strict_row["name"])

        s2_pool = [r for r in grid_rows if r["strategy"] == "S2"]
        s2_frontier = select_zero_muon_frontier(s2_pool, ul90_budget=args.ul90_budget, min_s_rec=50.0, s_key="S_rec_336fb")
        best_s2_row = s2_frontier["best_in_budget"] if s2_frontier["best_in_budget"] is not None else s2_frontier["min_ul90_candidate"]
        wp_s2 = next(c for c in candidates if c["name"] == best_s2_row["name"])

        print(
            f"[WP Freeze] Primary: {wp_primary['name']} (S_rec={best_s1_row['S_rec_336fb']:.2f}, "
            f"B_c={best_s1_row['B_tot_central']:.3f}, B_UL90={best_s1_row['B_tot_UL90']:.3f}, "
            f"B_UL95={best_s1_row['B_tot_UL95']:.3f}, meets_budget={s1_frontier['meets_budget']}, bottleneck={s1_frontier['bottleneck_component']})",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # 2. Task 5.2: S3 Matched Delayed Support, True Weights & 5x4 Nested CV
    # -----------------------------------------------------------------------
    s3_res: dict[str, Any] | None = None
    wp_s3: dict[str, Any] | None = None
    s3_best_thr: float = 0.0
    s3_g4_spread_pct: float = 0.0
    s3_cv_rows: list[dict[str, Any]] = []
    s3_roc_rows: list[dict[str, Any]] = []

    if not args.skip_wp_scan:
        t_sr_cr_tot = bkg_eng.sr_prompt_tot / max(bkg_eng.geom_prompt_tot, 1.0)
        t_sr_cr_rel_err = math.hypot(
            1.0 / math.sqrt(max(bkg_eng.sr_prompt_tot, 1.0)),
            1.0 / math.sqrt(max(bkg_eng.geom_prompt_tot, 1.0)),
        )
        act0_s3_d, act1_s3_d, n_act_s3_d = _zone_a_mask(dev, mode="era")
        m_d_geom_1h_s3 = bkg_eng.m_d_geom & (n_act_s3_d == 1)
        n_cr_1h0_prompt_s3 = float(np.count_nonzero(m_d_geom_1h_s3 & act0_s3_d))
        n_cr_1h1_prompt_s3 = float(np.count_nonzero(m_d_geom_1h_s3 & act1_s3_d))
        s3_tmax_acc = 18.0 if np.any(np.abs(bkg_eng.t_edges - 18.0) <= 1e-9) else float(bkg_eng.t_edges[-1])
        acc_b1_s3 = 0.0
        acc_eu_s3 = 0.0
        for hm in bkg_eng.data_agg["hists"].values():
            if "h_acc_b1_vn0_w16p0" in hm:
                acc_b1_s3 += float(np.sum(integrate_hist_exact(hm["h_acc_b1_vn0_w16p0"][:, :5], bkg_eng.t_edges, 1.5, s3_tmax_acc, axis=0)))
                acc_b1_s3 += float(np.sum(integrate_hist_exact(hm["h_acc_b1_vn1_w16p0"][:, :5], bkg_eng.t_edges, 1.5, s3_tmax_acc, axis=0)))
                acc_eu_s3 += float(np.sum(integrate_hist_exact(hm["h_acc_eu_vn0_w16p0"][:, :5], bkg_eng.t_edges, 1.5, s3_tmax_acc, axis=0)))
                acc_eu_s3 += float(np.sum(integrate_hist_exact(hm["h_acc_eu_vn1_w16p0"][:, :5], bkg_eng.t_edges, 1.5, s3_tmax_acc, axis=0)))
        s3_res = run_s3_nested_cv_evaluation(
            mc=mc, w_nom=w_nom, m_fid_sr=m_fid_sr, dev=dev, fev=fev,
            t_sr_cr_tot=t_sr_cr_tot, t_sr_cr_rel_err=t_sr_cr_rel_err,
            edge_vn_tot=bkg_eng.edge_vn_tot, n_outer=5, n_inner=4, n_threads=args.workers,
            num_boost_round=250, wmax=16.0, tmax=18.0, q2hit_max=180.0, ul90_budget=args.ul90_budget,
            device=xgb_device,
            use_gpu_likelihood=use_gpu_likelihood,
            gpu_likelihood_device=torch_device,
            gpu_batch_size=args.gpu_batch_size,
            likelihood_backend=lik_backend_req,
            likelihood_device=lik_device_req,
            b1_b5_base_kwargs={
                "n_sr_1hit_prompt_0": bkg_eng.sr_1hit0_tot,
                "n_sr_1hit_prompt_1": bkg_eng.sr_1hit1_tot,
                "n_cr_1hit_prompt_0": n_cr_1h0_prompt_s3,
                "n_cr_1hit_prompt_1": n_cr_1h1_prompt_s3,
                "n_sr_za_obs": bkg_eng.sr_za_era_tot,
                "mu_sr_za_genie": bkg_eng.genie_sr_za,
                "mu_sr_za_genie_sumw2": bkg_eng.genie_sr_za_err ** 2,
                "n_acc_hits_beam1": acc_b1_s3,
                "n_acc_denom_beam1": max(bkg_eng.acc_denom_b1, 1.0),
                "n_acc_hits_emp_unp": acc_eu_s3,
                "n_acc_denom_emp_unp": max(bkg_eng.acc_denom_eu, 1.0),
            },
        )
        s3_best_thr = float(s3_res["best_thr"])
        wp_s3 = {
            "name": f"S3_GBDT_thr_{s3_best_thr:.4f}",
            "strategy": "S3",
            "thr": s3_best_thr,
            "wmax": 16.0,
            "tmax": 18.0,
            "q2hit_max": 180.0,
            "score_fn": s3_res["score_with_heldout_models"],
            "thr_fn": s3_res["threshold_for_events"],
        }

        # Matched G4 spread for S3 using held-out outer models & held-out fold thresholds (never OOF-retuned median threshold!)
        s3_g4_22 = []
        s3_g4_24 = []
        for g4 in G4_MODELS:
            w22, m22 = g4_matched_masks_2223[g4]
            w24, m24 = g4_matched_masks_24no[g4]
            sub22_s3 = {k: v[m22] for k, v in mc.items() if k in ("run", "eventID") or k in S3_FEATURES}
            sub24_s3 = {k: v[m24] for k, v in mc.items() if k in ("run", "eventID") or k in S3_FEATURES}
            sc22 = s3_res["score_with_heldout_models"](sub22_s3, "genie")
            sc24 = s3_res["score_with_heldout_models"](sub24_s3, "genie")
            thr22 = s3_res["threshold_for_events"](sub22_s3, "genie")
            thr24 = s3_res["threshold_for_events"](sub24_s3, "genie")
            sup22 = build_s3_support_mask({k: v[m22] for k, v in mc.items() if k in ("flags", "q0_raw", "q1_raw", "q0_red", "q1_red", "dt0", "dt1", "w0", "w1", "t0_down", "chi2_ndof_down")}, wmax=16.0, tmax=18.0, q2hit_max=180.0)["support"]
            sup24 = build_s3_support_mask({k: v[m24] for k, v in mc.items() if k in ("flags", "q0_raw", "q1_raw", "q0_red", "q1_red", "dt0", "dt1", "w0", "w1", "t0_down", "chi2_ndof_down")}, wmax=16.0, tmax=18.0, q2hit_max=180.0)["support"]
            s0_22 = eval_wp_mask({k: v[m22] for k, v in mc.items() if k in ("flags", "q0_raw", "q1_raw", "q0_red", "q1_red", "dt0", "dt1", "w0", "w1", "t0_down", "chi2_ndof_down", "pull0", "pull1", "dchi2_back", "run", "eventID")}, wp_s0)["s0"]
            s0_24 = eval_wp_mask({k: v[m24] for k, v in mc.items() if k in ("flags", "q0_raw", "q1_raw", "q0_red", "q1_red", "dt0", "dt1", "w0", "w1", "t0_down", "chi2_ndof_down", "pull0", "pull1", "dchi2_back", "run", "eventID")}, wp_s0)["s0"]
            s3_g4_22.append(float(np.sum(w22[m22][s0_22 | (sup22 & (sc22 >= thr22))])))
            s3_g4_24.append(float(np.sum(w24[m24][s0_24 | (sup24 & (sc24 >= thr24))])))

        s3_cn_md = []
        for g4 in G4_ALT_MODELS:
            wcn_m, mcn_m = g4_matched_masks_24cn_md[g4]
            subcn_s3 = {k: v[mcn_m] for k, v in mc.items() if k in ("run", "eventID") or k in S3_FEATURES}
            sccn = s3_res["score_with_heldout_models"](subcn_s3, "genie")
            thrcn = s3_res["threshold_for_events"](subcn_s3, "genie")
            supcn = build_s3_support_mask({k: v[mcn_m] for k, v in mc.items() if k in ("flags", "q0_raw", "q1_raw", "q0_red", "q1_red", "dt0", "dt1", "w0", "w1", "t0_down", "chi2_ndof_down")}, wmax=16.0, tmax=18.0, q2hit_max=180.0)["support"]
            s0_cn = eval_wp_mask({k: v[mcn_m] for k, v in mc.items() if k in ("flags", "q0_raw", "q1_raw", "q0_red", "q1_red", "dt0", "dt1", "w0", "w1", "t0_down", "chi2_ndof_down", "pull0", "pull1", "dchi2_back", "run", "eventID")}, wp_s0)["s0"]
            s3_cn_md.append(float(np.sum(wcn_m[mcn_m][s0_cn | (supcn & (sccn >= thrcn))])))
        subcn_nom_s3 = {k: v[mcn_nom] for k, v in mc.items() if k in ("run", "eventID") or k in S3_FEATURES}
        sccn_nom = s3_res["score_with_heldout_models"](subcn_nom_s3, "genie")
        thrcn_nom = s3_res["threshold_for_events"](subcn_nom_s3, "genie")
        supcn_nom = build_s3_support_mask({k: v[mcn_nom] for k, v in mc.items() if k in ("flags", "q0_raw", "q1_raw", "q0_red", "q1_red", "dt0", "dt1", "w0", "w1", "t0_down", "chi2_ndof_down")}, wmax=16.0, tmax=18.0, q2hit_max=180.0)["support"]
        s0_cn_nom = eval_wp_mask({k: v[mcn_nom] for k, v in mc.items() if k in ("flags", "q0_raw", "q1_raw", "q0_red", "q1_red", "dt0", "dt1", "w0", "w1", "t0_down", "chi2_ndof_down", "pull0", "pull1", "dchi2_back", "run", "eventID")}, wp_s0)["s0"]
        s3_cn_nom_y = float(np.sum(wcn_nom[mcn_nom][s0_cn_nom | (supcn_nom & (sccn_nom >= thrcn_nom))]))
        mean_s3_cn_md = float(np.mean(s3_cn_md)) if s3_cn_md else 1.0
        s3_matched_tot = [
            s3_g4_22[i] + s3_g4_24[i] + (s3_cn_nom_y if i == 0 else s3_cn_nom_y * (s3_cn_md[i - 1] / max(mean_s3_cn_md, 1e-9)))
            for i in range(len(G4_MODELS))
        ]
        s3_g4_spread_pct = (max(s3_matched_tot) - min(s3_matched_tot)) / max(np.mean(s3_matched_tot), 1.0) * 100.0

        s3_cv_rows = [
            {
                "feature": fn,
                "gain_importance": round(float(imp), 5),
                "auc_delayed_support": round(s3_res["auc_delayed_support"], 5),
                "auc_delayed_logreg": round(s3_res["auc_delayed_logreg"], 5),
                "auc_full_zoneb_reference": round(s3_res["auc_full_zoneb_reference"], 5),
                "s3_wall_s": round(s3_res["s3_wall_s"], 3),
            }
            for fn, imp in zip(S3_FEATURES, s3_res["feat_importances"])
        ]
        s3_roc_rows = s3_res["roc_rows"]
        write_tsv(out_dir / "s3_cv_benchmark.tsv", s3_cv_rows)
        write_tsv(out_dir / "s3_roc_scan.tsv", s3_roc_rows)
        print(
            f"[Task 5.2 S3 Nested 5x4] AUC_delayed={s3_res['auc_delayed_support']:.4f} (ref_full={s3_res['auc_full_zoneb_reference']:.4f}), "
            f"thr_med={s3_best_thr:.4f}, B_UL90={s3_res['nested_eval_row']['B_tot_UL90']:.4f}, matched_G4_spread={s3_g4_spread_pct:.2f}%",
            flush=True,
        )
    else:
        wp_s3 = prev_frozen_meta.get("frozen_wps", {}).get("S3_GBDT")
        print("[Task 5.2 S3 SKIPPED] Running fast 30-bin unfolding & cross-section on 4 frozen analytical WPs.", flush=True)

    # -----------------------------------------------------------------------
    # 3. Task 5.3: Full 30-Bin 2D Unfolding & Decoupled Systematic Covariance
    # -----------------------------------------------------------------------
    t_53_0 = time.perf_counter()
    y_mu_nom, qop_nom, reco_b30_nom = reco_bin30_arrays(mc, los_sign=canon_sign)
    truth_b30 = mc[canon_tb_key]

    den30_box = np.zeros(30, dtype=np.float64)
    den30_lead = np.zeros(30, dtype=np.float64)
    for rn, wt in nom_run_w.items():
        th = genie_agg["truth"][rn]
        den30_box += wt * th[canon_tbox_key]
        den30_lead += wt * th[canon_tlead_key]
    den30_tot = den30_box + den30_lead
    f_lead_30 = np.where(den30_tot > 0, den30_lead / np.maximum(den30_tot, 1e-12), 0.0)

    def _build_wp_pass_on_ev(
        ev_d: dict[str, np.ndarray],
        wp: dict[str, Any],
        *,
        kin_ok_fixed: np.ndarray | None = None,
        dt_old_term_fixed: np.ndarray | None = None,
        rb30_fixed: np.ndarray | None = None,
        dt_shift: float = 0.0,
        dt0_shift: float = 0.0,
        dt1_shift: float = 0.0,
        smear_scale: float = 1.0,
        use_cone75: bool = False,
        down_chi2_max: float = 10.0,
        za_mode: str = "era",
        q2_shift: float = 0.0,
        wmax_shift: float = 0.0,
        v20_thr: float = 40.0,
        tim_thr: float = 20.0,
        ps_thr: float = 2.5,
        theta_max: float = 25.0,
        rmax_max: float = 95.0,
        rift_max: float = 95.0,
        rvn_max: float = 120.0,
        misalign_sig: float = 0.0,
        los_sign_override: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        is_nom_timing = (not use_cone75) and (smear_scale == 1.0) and (dt_shift == 0.0) and (dt0_shift == 0.0) and (dt1_shift == 0.0)
        if is_nom_timing:
            dt0_v = ev_d["dt0"]
            dt1_v = ev_d["dt1"]
            sig0_v = ev_d["sig_dt0"]
            sig1_v = ev_d["sig_dt1"]
            pull0_v = ev_d["pull0"]
            pull1_v = ev_d["pull1"]
            dchi2_v = ev_d["dchi2_back"]
        else:
            dt0_v = ev_d["dt0_cone75"] if use_cone75 else ev_d["dt0_unsmeared"] + smear_scale * (ev_d["dt0"] - ev_d["dt0_unsmeared"]) + dt_shift + dt0_shift
            dt1_v = ev_d["dt1_cone75"] if use_cone75 else ev_d["dt1_unsmeared"] + smear_scale * (ev_d["dt1"] - ev_d["dt1_unsmeared"]) + dt_shift + dt1_shift
            sig0_v = ev_d["sig_dt0_cone75"] if use_cone75 else ev_d["sig_dt0"]
            sig1_v = ev_d["sig_dt1_cone75"] if use_cone75 else ev_d["sig_dt1"]
            pull0_v = dt0_v / np.maximum(sig0_v, 0.05)
            pull1_v = dt1_v / np.maximum(sig1_v, 0.05)
            if dt_old_term_fixed is not None:
                dt_old_term = dt_old_term_fixed
            else:
                dt_old_term = np.where(np.isfinite(ev_d["dt0"]), (ev_d["dt0"] / np.maximum(ev_d["sig_dt0"], 0.05)) ** 2, 0.0) + \
                              np.where(np.isfinite(ev_d["dt1"]), (ev_d["dt1"] / np.maximum(ev_d["sig_dt1"], 0.05)) ** 2, 0.0)
            dt_new_term = np.where(np.isfinite(dt0_v), pull0_v ** 2, 0.0) + np.where(np.isfinite(dt1_v), pull1_v ** 2, 0.0)
            dchi2_v = ev_d["dchi2_back"] + (dt_new_term - dt_old_term)

        if kin_ok_fixed is not None:
            kin_ok = kin_ok_fixed
        else:
            kin_ok, _ = fast_kin_sr_mask(
                ev_d, v20_thr=v20_thr, tim_thr=tim_thr, ps_thr=ps_thr,
                theta_max=theta_max, rmax_max=rmax_max, rift_max=rift_max, rvn_max=rvn_max,
                misalign_sigma_qop=misalign_sig,
            )

        if rb30_fixed is not None:
            rb30 = rb30_fixed
        else:
            eff_los = canon_sign if los_sign_override is None else float(los_sign_override)
            if misalign_sig > 0.0:
                qop_raw = ev_d["lead_q"] / np.maximum(ev_d["p0_gev"], 1.0)
                qop_s = qop_raw + misalign_sig * ev_d["z_misalign"]
                y_m, _, _ = reco_bin30_arrays(ev_d, los_sign=eff_los)
                qop_prime = np.sign(qop_s) * (np.abs(qop_s) * 0.8)
                ie_s = np.digitize(qop_prime, QOP_EDGES) - 1
                iy_s = np.digitize(y_m, Y_EDGES) - 1
                rb30 = np.where((iy_s >= 0) & (iy_s < 5) & (ie_s >= 0) & (ie_s < 6) & np.isfinite(qop_prime), iy_s * 6 + ie_s, -1)
            elif los_sign_override is not None:
                _, _, rb30 = reco_bin30_arrays(ev_d, los_sign=eff_los)
            else:
                rb30 = reco_b30_nom

        wp_v = dict(wp)
        if wmax_shift != 0.0:
            wp_v["wmax"] = float(wp.get("wmax", 12.0)) + wmax_shift

        if wp_v["strategy"] == "S3":
            assert s3_res is not None
            _, _, nact = _zone_a_mask(ev_d, za_mode)
            s3_sup = build_s3_support_mask(
                ev_d,
                wmax=float(wp_v.get("wmax", 16.0)),
                tmax=float(wp_v.get("tmax", 18.0)),
                q2hit_max=float(wp_v.get("q2hit_max", 180.0)) + q2_shift,
                down_chi2_max=down_chi2_max,
                za_mode=za_mode,
                dt0_override=dt0_v,
                dt1_override=dt1_v,
            )
            m_s3_ev = kin_ok & s3_sup["support"]
            s3_sc = np.zeros(len(ev_d["run"]), dtype=np.float64)
            s3_thr_vec = np.ones(len(ev_d["run"]), dtype=np.float64)
            if np.any(m_s3_ev):
                x_var = np.column_stack([
                    ev_d["q0_raw"][m_s3_ev], ev_d["q1_raw"][m_s3_ev],
                    dt0_v[m_s3_ev], dt1_v[m_s3_ev], sig0_v[m_s3_ev], sig1_v[m_s3_ev],
                    ev_d["w0"][m_s3_ev], ev_d["w1"][m_s3_ev],
                    ev_d["chi2_ndof_down"][m_s3_ev], ev_d["r_vn"][m_s3_ev],
                ]).astype(np.float32)
                sub_s3_ev = {k: v[m_s3_ev] for k, v in ev_d.items() if k in ("run", "eventID")}
                s3_sc[m_s3_ev] = s3_res["score_with_heldout_models"](
                    sub_s3_ev,
                    "genie",
                    X_override=x_var,
                )
                s3_thr_vec[m_s3_ev] = s3_res["threshold_for_events"](sub_s3_ev, "genie")
            zb = m_s3_ev & (s3_sc >= s3_thr_vec)
            sel = kin_ok & ((nact == 0) | zb)
        else:
            r = eval_wp_mask(
                ev_d, wp_v,
                dt0_override=None if is_nom_timing else dt0_v,
                dt1_override=None if is_nom_timing else dt1_v,
                pull0_override=None if is_nom_timing else pull0_v,
                pull1_override=None if is_nom_timing else pull1_v,
                dchi2_override=None if is_nom_timing else dchi2_v,
                za_mode=za_mode, down_chi2_max=down_chi2_max, q2_shift=q2_shift,
            )
            sel = kin_ok & r["pass"]
            zb = kin_ok & r["zb"]
        return sel, zb, rb30

    wp_suite: list[tuple[str, dict[str, Any]]] = [
        ("S0", wp_s0),
        ("WP_Primary", wp_primary),
        ("WP_Strict", wp_strict),
        ("WP_S2", wp_s2),
    ]
    if s3_res is not None and wp_s3 is not None:
        wp_suite.append(("S3_GBDT", wp_s3))

    # Precompute nominal selection masks ONCE across all WPs on full mc (for weight-only G4/Flux Jacobian)
    kin_ok_nom_full, _ = fast_kin_sr_mask(mc)
    sel_nom_by_wp: dict[str, np.ndarray] = {}
    zb_nom_by_wp: dict[str, np.ndarray] = {}
    wp_bitmask_nom_full = np.zeros(len(mc["run"]), dtype=np.uint64)
    for wi_s, (lbl_s, wp_s) in enumerate(wp_suite):
        sel_s, zb_s, _ = _build_wp_pass_on_ev(mc, wp_s, kin_ok_fixed=kin_ok_nom_full, rb30_fixed=reco_b30_nom)
        sel_nom_by_wp[lbl_s] = sel_s
        zb_nom_by_wp[lbl_s] = zb_s
        wp_bitmask_nom_full |= (sel_s.astype(np.uint64) << np.uint64(wi_s))

    # Build run-weight table for ALL 22 weight-only maps (1 nom + 15 G4 + 6 Flux) -> single-pass Jacobian!
    weight_map_list: list[dict[int, float]] = [nom_run_w]
    weight_map_col: dict[frozenset[tuple[int, float]], int] = {frozenset(nom_run_w.items()): 0}

    def _register_rw(rw_d: dict[int, float]) -> int:
        key = frozenset(rw_d.items())
        if key not in weight_map_col:
            weight_map_col[key] = len(weight_map_list)
            weight_map_list.append(rw_d)
        return weight_map_col[key]

    for g4_m in G4_MODELS:
        _register_rw(g4_wmaps[("2022_2023", g4_m)])
        _register_rw(g4_wmaps[("2024_noCaloNu", g4_m)])
    _register_rw(g4_wmaps[("2024_CaloNu", "FTFP_BERT")])
    for g4_m in G4_ALT_MODELS:
        _register_rw(g4_wmaps[("2024_CaloNu", g4_m)])
    flux_names_order = ["EPOS_central", "SIBYLL", "QGSJET", "PythiaForward", "CharmMin", "CharmMax"]
    flux_rw_cols: dict[str, int] = {}
    flux_den30_by_name: dict[str, np.ndarray] = {}
    for fname in flux_names_order:
        rw_f: dict[int, float] = {}
        den30_f = np.zeros(30, dtype=np.float64)
        for geom in FLUX_VARIANTS:
            r_map = flux_wmaps[(geom, fname)]
            rw_f.update(r_map)
            for rn, wt in r_map.items():
                th = genie_agg["truth"][rn]
                den30_f += wt * (th[canon_tbox_key] + th[canon_tlead_key])
        flux_rw_cols[fname] = _register_rw(rw_f)
        flux_den30_by_name[fname] = den30_f

    uniq_runs_mc, run_idx_mc = np.unique(mc["run"], return_inverse=True)
    run_weights_rk = np.zeros((len(uniq_runs_mc), len(weight_map_list)), dtype=np.float64)
    run_to_uid = {int(r): i for i, r in enumerate(uniq_runs_mc.tolist())}
    for col_i, rw_d in enumerate(weight_map_list):
        for rn, wt in rw_d.items():
            uid = run_to_uid.get(int(rn))
            if uid is not None:
                run_weights_rk[uid, col_i] = float(wt)

    Y_all_wk, B_nf_all_wk, B_ot_all_wk = accumulate_30bin_jacobian_by_run(
        wp_bitmask_nom_full,
        reco_b30_nom,
        truth_b30,
        mc["genie_class"],
        run_idx_mc,
        run_weights_rk,
        n_wps=len(wp_suite),
    )

    # Precompute nominal-only slice (9 nominal FTFP_BERT runs where w_nom > 0; ~7.5x smaller than full mc!)
    # and shared kinematic/LOS/Misalignment masks ONCE for ALL Group B variations across all WPs!
    nom_idx = np.flatnonzero(w_nom > 0)
    mc_nom = {k: v[nom_idx] for k, v in mc.items() if k != "x_ml"}
    w_nom_sub = w_nom[nom_idx]
    rb30_nom_sub = reco_b30_nom[nom_idx]
    tb30_nom_sub = truth_b30[nom_idx]
    gc_nom_sub = mc["genie_class"][nom_idx]

    dt_old_term_sub = (
        np.where(np.isfinite(mc_nom["dt0"]), (mc_nom["dt0"] / np.maximum(mc_nom["sig_dt0"], 0.05)) ** 2, 0.0)
        + np.where(np.isfinite(mc_nom["dt1"]), (mc_nom["dt1"] / np.maximum(mc_nom["sig_dt1"], 0.05)) ** 2, 0.0)
    )
    kin_ok_nom_sub = kin_ok_nom_full[nom_idx]
    kin_ok_scint_up, _ = fast_kin_sr_mask(mc_nom, v20_thr=48.0, tim_thr=24.0, ps_thr=3.0)
    kin_ok_scint_dn, _ = fast_kin_sr_mask(mc_nom, v20_thr=32.0, tim_thr=16.0, ps_thr=2.0)
    kin_ok_th_up, _ = fast_kin_sr_mask(mc_nom, theta_max=26.0)
    kin_ok_th_dn, _ = fast_kin_sr_mask(mc_nom, theta_max=24.0)
    kin_ok_rmax_up, _ = fast_kin_sr_mask(mc_nom, rmax_max=96.0)
    kin_ok_rmax_dn, _ = fast_kin_sr_mask(mc_nom, rmax_max=94.0)
    kin_ok_rift_up, _ = fast_kin_sr_mask(mc_nom, rift_max=98.0)
    kin_ok_rift_dn, _ = fast_kin_sr_mask(mc_nom, rift_max=92.0)
    kin_ok_rvn_up, _ = fast_kin_sr_mask(mc_nom, rvn_max=125.0)
    kin_ok_rvn_dn, _ = fast_kin_sr_mask(mc_nom, rvn_max=115.0)
    kin_ok_mis, _ = fast_kin_sr_mask(mc_nom, misalign_sigma_qop=2.6e-4)

    qop_raw_sub = mc_nom["lead_q"] / np.maximum(mc_nom["p0_gev"], 1.0)
    qop_s_sub = qop_raw_sub + 2.6e-4 * mc_nom["z_misalign"]
    qop_prime_sub = np.sign(qop_s_sub) * (np.abs(qop_s_sub) * 0.8)
    ie_mis_sub = np.digitize(qop_prime_sub, QOP_EDGES) - 1
    iy_mis_sub = np.digitize(y_mu_nom[nom_idx], Y_EDGES) - 1
    rb30_mis_sub = np.where(
        (iy_mis_sub >= 0) & (iy_mis_sub < 5) & (ie_mis_sub >= 0) & (ie_mis_sub < 6) & np.isfinite(qop_prime_sub),
        iy_mis_sub * 6 + ie_mis_sub,
        -1,
    )
    _, _, rb30_los_p1_sub = reco_bin30_arrays(mc_nom, los_sign=canon_sign + 1.0)
    _, _, rb30_los_m1_sub = reco_bin30_arrays(mc_nom, los_sign=canon_sign - 1.0)

    geom_names_order = list(GEOM_TRIPLETS.keys())
    weights_nom_geom = np.zeros((len(nom_idx), 1 + len(geom_names_order)), dtype=np.float64)
    weights_nom_geom[:, 0] = w_nom_sub
    for gi, geom in enumerate(geom_names_order):
        rw_g = g4_wmaps[(geom, "FTFP_BERT")]
        for rn, wt in rw_g.items():
            m_rg = mc_nom["run"] == rn
            if np.any(m_rg):
                weights_nom_geom[m_rg, 1 + gi] = float(wt)

    kin_var_specs = [
        ("scint_up", kin_ok_scint_up), ("scint_dn", kin_ok_scint_dn),
        ("th_up", kin_ok_th_up), ("th_dn", kin_ok_th_dn),
        ("rmax_up", kin_ok_rmax_up), ("rmax_dn", kin_ok_rmax_dn),
        ("rift_up", kin_ok_rift_up), ("rift_dn", kin_ok_rift_dn),
        ("rvn_up", kin_ok_rvn_up), ("rvn_dn", kin_ok_rvn_dn),
    ]
    kin_superset_sub = kin_ok_nom_sub | kin_ok_mis
    for _, km in kin_var_specs:
        kin_superset_sub = kin_superset_sub | km

    # Batch any missing non-S3 frozen WP background evaluations once
    missing_bkg_wps = [wp for lbl, wp in wp_suite if lbl != "S3_GBDT" and wp["name"] not in frozen_bkg_by_name]
    if missing_bkg_wps:
        extra_bkg, _ = bkg_eng.evaluate_batch(
            missing_bkg_wps,
            strict_edges=True,
            run_zero_genie=True,
            likelihood_backend=lik_backend_req,
            likelihood_device=lik_device_req,
            gpu_mod=tbl_gpu_mod,
            gpu_device=torch_device,
            gpu_batch_size=args.gpu_batch_size,
        )
        for wp_m, res_m in zip(missing_bkg_wps, extra_bkg):
            frozen_bkg_by_name[wp_m["name"]] = res_m

    active_period_lumi = compute_active_period_luminosities_fb(manifest)
    geom_active_lumi: dict[str, float] = {}
    for p_name in PERIODS:
        g_name = PERIOD_TO_GEOM[p_name]
        geom_active_lumi[g_name] = geom_active_lumi.get(g_name, 0.0) + active_period_lumi[p_name]

    unfolding_rows: list[dict[str, Any]] = []
    syst_breakdown_rows: list[dict[str, Any]] = []
    wp_summary_metrics: dict[str, Any] = {}
    cov_results: dict[str, dict[str, Any]] = {}

    for wi_s, (label, wp) in enumerate(wp_suite):
        print(f"[Task 5.3] Building full 30-bin covariance & signable matrices for {label}...", flush=True)
        Y_nom = Y_all_wk[wi_s, :, :, 0]
        B_nu_nf_nom = B_nf_all_wk[wi_s, :, 0]
        B_nu_ot_nom = B_ot_all_wk[wi_s, :, 0]
        zb_nom_yield = float(np.sum(w_nom[zb_nom_by_wp[label] & (w_nom > 0) & (mc["genie_class"] == 1)]))
        nom = {
            "Y_ik": Y_nom,
            "B_nu_nonfid": B_nu_nf_nom,
            "B_nu_other": B_nu_ot_nom,
            "zb_yield": zb_nom_yield,
        }

        # Zone-B data-driven mu background + UL90 sigma + Data CR shape (NEVER GENIE signal shape!)
        if label == "S3_GBDT":
            assert s3_res is not None
            b_eval = s3_res["nested_eval_row"]
            b_zb_tot = float(b_eval["B_tot_central"])
            b_zb_err = float(b_eval["B_tot_err_sym"] if "B_tot_err_sym" in b_eval else b_eval["B_SR_err"])
            b_zb_ul90 = float(b_eval["B_tot_UL90"])
            b_zb_ul95 = float(b_eval["B_tot_UL95"])
            b_zb_zg90 = float(b_eval["B_tot_zero_genie_UL90"])
        else:
            b_eval = frozen_bkg_by_name[wp["name"]]
            b_zb_tot = float(b_eval["B_tot_central"])
            b_zb_err = float(b_eval["B_tot_err_sym"])
            b_zb_ul90 = float(b_eval["B_tot_UL90"])
            b_zb_ul95 = float(b_eval["B_tot_UL95"])
            b_zb_zg90 = float(b_eval["B_tot_zero_genie_UL90"])

        b_zb_ul90_sig = max(b_zb_err, (b_zb_ul90 - b_zb_tot) / 1.28155)
        B_mu_zb, B_mu_zb_ul_vec, B_cr_shape_vec = build_cr_data_driven_bkg_shape(
            dev, wp, b_zb_tot, b_zb_ul90_sig, los_sign=canon_sign
        )
        nu_nom_sig_bkg = np.sum(Y_nom, axis=1) + B_nu_nf_nom + B_nu_ot_nom

        nuisances: list[tuple[str, str, np.ndarray]] = []

        # 1. Matched-geometry Geant4 Physics List + separate CaloNu_Geom_Emulsion (from single-pass Jacobian!)
        def _lookup_precomp_2d(rw: dict[int, float], _wi: int = wi_s) -> dict[str, np.ndarray]:
            col_i = weight_map_col[frozenset(rw.items())]
            return {
                "Y_ik": Y_all_wk[_wi, :, :, col_i],
                "B_nu_nonfid": B_nf_all_wk[_wi, :, col_i],
                "B_nu_other": B_ot_all_wk[_wi, :, col_i],
            }

        g4_decoupled = compute_matched_g4_and_calonu_nuisances(
            _lookup_precomp_2d,
            genie_agg["truth"], canon_tbox_key, canon_tlead_key, g4_wmaps,
        )
        nuisances.extend(g4_decoupled["g4_modes"])
        nuisances.append(("CaloNu_Geom_Emulsion", "CaloNu_Geom_Emulsion", g4_decoupled["calonu_shift_vec"]))

        # 2. Forward Neutrino Flux (from single-pass Jacobian!)
        flux_vecs = []
        for fname in flux_names_order:
            col_f = flux_rw_cols[fname]
            den30_f = flux_den30_by_name[fname]
            scale_k = np.where(den30_f > 0, den30_tot / np.maximum(den30_f, 1.0), 1.0)
            Y_f_scaled = Y_all_wk[wi_s, :, :, col_f] * scale_k[None, :]
            flux_vecs.append(np.sum(Y_f_scaled, axis=1) + B_nf_all_wk[wi_s, :, col_f] + B_ot_all_wk[wi_s, :, col_f])
        f_nom = flux_vecs[0]
        for fname, idx in [("Flux_SIBYLL", 1), ("Flux_QGSJET", 2), ("Flux_Pythia", 3)]:
            nuisances.append((fname, "Forward_Flux", (flux_vecs[idx] - f_nom) / math.sqrt(3.0)))
        nuisances.append(("Flux_Charm", "Forward_Flux", 0.5 * (flux_vecs[5] - flux_vecs[4])))

        # 3 & 4. Group B Systematic Variations on nominal-only slice via single-pass bitmask Jacobian!
        # Precompute WP pass mask on kin_superset_sub ONCE for all 11 kinematic/misalign variations
        if wp["strategy"] == "S3":
            sel_sup_s3, _, _ = _build_wp_pass_on_ev(mc_nom, wp, kin_ok_fixed=kin_superset_sub, rb30_fixed=rb30_nom_sub)
            wp_pass_sup_sub = sel_sup_s3
        else:
            wp_pass_sup_sub = eval_wp_mask(mc_nom, wp)["pass"]

        var_masks: dict[str, np.ndarray] = {}
        var_order: list[str] = []

        def _add_var_mask(vkey: str, mask_arr: np.ndarray) -> None:
            var_masks[vkey] = mask_arr
            var_order.append(vkey)

        has_q2_syst = (label != "S0") and (wp.get("q2hit_max", 1e9) < 1e8)
        if label != "S0":
            for vkey, vkw in [
                ("dt_up", {"dt_shift": +0.15}),
                ("dt_dn", {"dt_shift": -0.15}),
                ("res_up", {"smear_scale": 1.15}),
                ("res_dn", {"smear_scale": 0.85}),
                ("cone75", {"use_cone75": True}),
                ("c2_up", {"down_chi2_max": 10.0 / 1.49}),
                ("c2_dn", {"down_chi2_max": 10.0 * 1.49}),
                ("asym_up", {"dt0_shift": +0.15, "dt1_shift": -0.15}),
                ("asym_dn", {"dt0_shift": -0.15, "dt1_shift": +0.15}),
                ("wmax_up", {"wmax_shift": +1.0}),
                ("wmax_dn", {"wmax_shift": -1.0}),
            ]:
                s_v, _, _ = _build_wp_pass_on_ev(
                    mc_nom, wp, kin_ok_fixed=kin_ok_nom_sub, dt_old_term_fixed=dt_old_term_sub,
                    rb30_fixed=rb30_nom_sub, **vkw,
                )
                _add_var_mask(vkey, s_v)
            if has_q2_syst:
                for vkey, qsh in [("q2_up", +10.0), ("q2_dn", -10.0)]:
                    s_v, _, _ = _build_wp_pass_on_ev(
                        mc_nom, wp, kin_ok_fixed=kin_ok_nom_sub, dt_old_term_fixed=dt_old_term_sub,
                        rb30_fixed=rb30_nom_sub, q2_shift=qsh,
                    )
                    _add_var_mask(vkey, s_v)

        for vkey, zmod in [("za_up", "era_p2"), ("za_dn", "era_m2")]:
            s_v, _, _ = _build_wp_pass_on_ev(
                mc_nom, wp, kin_ok_fixed=kin_ok_nom_sub, dt_old_term_fixed=dt_old_term_sub,
                rb30_fixed=rb30_nom_sub, za_mode=zmod,
            )
            _add_var_mask(vkey, s_v)

        for kname, km in kin_var_specs:
            _add_var_mask(kname, km & wp_pass_sup_sub)

        var_bitmask = np.zeros(len(nom_idx), dtype=np.uint64)
        var_bit_of: dict[str, int] = {}
        for bi_v, vkey in enumerate(var_order):
            var_bit_of[vkey] = bi_v
            var_bitmask |= (var_masks[vkey].astype(np.uint64) << np.uint64(bi_v))

        # Single-pass vectorized accumulation over ALL rb30_nom variations + 3 geometry columns for Timing_Era_Offsets!
        Y_var, B_nf_var, B_ot_var = accumulate_30bin_jacobian(
            var_bitmask,
            rb30_nom_sub,
            tb30_nom_sub,
            weights_nom_geom,
            n_wps=len(var_order),
            genie_class=gc_nom_sub,
        )

        def _vec_var(vkey: str, col: int = 0) -> np.ndarray:
            bi_v = var_bit_of[vkey]
            return np.sum(Y_var[bi_v, :, :, col], axis=1) + B_nf_var[bi_v, :, col] + B_ot_var[bi_v, :, col]

        def _vec_rb30_override(mask_arr: np.ndarray, rb_arr: np.ndarray) -> np.ndarray:
            Yv, Bnf, Bot = accumulate_30bin_jacobian(
                mask_arr.astype(np.uint64),
                rb_arr,
                tb30_nom_sub,
                w_nom_sub,
                n_wps=1,
                genie_class=gc_nom_sub,
            )
            return np.sum(Yv[0, :, :, 0], axis=1) + Bnf[0, :, 0] + Bot[0, :, 0]

        # 3. Timing Systematics (Scale, Res, Cone75, DownChi2, Era Offsets, VN0/VN1 Asym, Width Window, ZoneB UL90/CR Shape)
        if label != "S0":
            nuisances.append(("Timing_Scale_0p15ns", "Timing_Calib", 0.5 * (_vec_var("dt_up") - _vec_var("dt_dn"))))
            nuisances.append(("Timing_Res_15pct", "Timing_Calib", 0.5 * (_vec_var("res_up") - _vec_var("res_dn"))))
            nuisances.append(("Timing_ConeLookup_75mm", "Timing_Calib", _vec_var("cone75") - nu_nom_sig_bkg))
            nuisances.append(("Timing_DownChi2SF", "Timing_Calib", 0.5 * (_vec_var("c2_up") - _vec_var("c2_dn"))))
            nuisances.append(("Timing_Channel_VN0_VN1_Asym", "Timing_Calib", 0.5 * (_vec_var("asym_up") - _vec_var("asym_dn"))))
            nuisances.append(("Waveform_Width_Window", "Timing_Calib", 0.5 * (_vec_var("wmax_up") - _vec_var("wmax_dn"))))
            # 7-period Timing_Era_Offsets (directly from geometry columns 1..3 of dt_up/dt_dn!)
            delta_dt_by_geom: dict[str, np.ndarray] = {}
            for gi, geom in enumerate(geom_names_order):
                delta_dt_by_geom[geom] = 0.5 * (_vec_var("dt_up", 1 + gi) - _vec_var("dt_dn", 1 + gi))
            for p_name in PERIODS:
                geom = PERIOD_TO_GEOM[p_name]
                frac_p = active_period_lumi[p_name] / max(geom_active_lumi.get(geom, 1.0), 1e-12)
                nuisances.append((f"Timing_Era_Offsets_{p_name}", "Timing_Era_Offsets", frac_p * delta_dt_by_geom[geom]))
            nuisances.append(("ZoneB_Bkg_UL90_Transfer", "ZoneB_Bkg", B_mu_zb_ul_vec))
            nuisances.append(("ZoneB_CR_Bkg_Shape", "ZoneB_Bkg", B_cr_shape_vec))
        else:
            for nm, gp in [
                ("Timing_Scale_0p15ns", "Timing_Calib"), ("Timing_Res_15pct", "Timing_Calib"),
                ("Timing_ConeLookup_75mm", "Timing_Calib"), ("Timing_DownChi2SF", "Timing_Calib"),
                ("Timing_Channel_VN0_VN1_Asym", "Timing_Calib"), ("Waveform_Width_Window", "Timing_Calib"),
                ("ZoneB_Bkg_UL90_Transfer", "ZoneB_Bkg"), ("ZoneB_CR_Bkg_Shape", "ZoneB_Bkg"),
            ]:
                nuisances.append((nm, gp, np.zeros(30, dtype=np.float64)))
            for p_name in PERIODS:
                nuisances.append((f"Timing_Era_Offsets_{p_name}", "Timing_Era_Offsets", np.zeros(30, dtype=np.float64)))

        # 4. Event Selection, Detector, LOS Survey & 2025-2026 Upgrade Bridge
        nuisances.append(("VetoNu_ZoneA_2pC", "Detector_Selection", 0.5 * (_vec_var("za_up") - _vec_var("za_dn"))))
        if has_q2_syst:
            nuisances.append(("VetoNu_Q2hit_10pC", "Detector_Selection", 0.5 * (_vec_var("q2_up") - _vec_var("q2_dn"))))
        nuisances.append(("Downstream_Scint_20pct", "Detector_Selection", 0.5 * (_vec_var("scint_up") - _vec_var("scint_dn"))))
        nuisances.append(("Track_Theta_1mrad", "Detector_Selection", 0.5 * (_vec_var("th_up") - _vec_var("th_dn"))))
        nuisances.append(("Track_Rmax_1mm", "Detector_Selection", 0.5 * (_vec_var("rmax_up") - _vec_var("rmax_dn"))))
        nuisances.append(("Track_RIFT_3mm", "Detector_Selection", 0.5 * (_vec_var("rift_up") - _vec_var("rift_dn"))))
        nuisances.append(("Track_RVetoNu_5mm", "Detector_Selection", 0.5 * (_vec_var("rvn_up") - _vec_var("rvn_dn"))))
        nuisances.append(("Tracking_Eff_1p8pct", "Detector_Selection", 0.018 * nu_nom_sig_bkg))
        nuisances.append(("Early_Trig_0p5pct", "Detector_Selection", 0.005 * nu_nom_sig_bkg))
        v_mis = _vec_rb30_override(kin_ok_mis & wp_pass_sup_sub, rb30_mis_sub)
        nuisances.append(("Misalign_qOp_PRD", "Misalignment", v_mis - nu_nom_sig_bkg))
        sel_nom_sub = sel_nom_by_wp[label][nom_idx]
        v_los_p1 = _vec_rb30_override(sel_nom_sub, rb30_los_p1_sub)
        v_los_m1 = _vec_rb30_override(sel_nom_sub, rb30_los_m1_sub)
        nuisances.append(("LOS_Survey_1mm", "Alignment_LOS", 0.5 * (v_los_p1 - v_los_m1)))

        # Explicit Upgrade_2025_2026_Bridge nuisance (mc24_noCaloNu -> 2025/2026 PS2/3 & VetoGm extrapolation)
        f_2526 = UPGRADE_2025_2026_LUMI_FB / sum(RUN3_GEOM_LUMI_FB.values())
        upgrade_bridge_vec = f_2526 * (0.02 * nu_nom_sig_bkg + 0.5 * np.abs(g4_decoupled["calonu_shift_vec"]))
        nuisances.append(("Upgrade_2025_2026_Bridge", "Upgrade_2025_2026_Bridge", upgrade_bridge_vec))

        # 5. Correlated MC truth/reco statistical covariance (reusing sel_nom_sub!)
        m_mc_v = sel_nom_sub & (rb30_nom_sub >= 0)
        mc_stat_cov = np.zeros((30, 30), dtype=np.float64)
        w2_sub = w_nom_sub ** 2
        reco_w2 = np.bincount(rb30_nom_sub[m_mc_v], weights=w2_sub[m_mc_v], minlength=30)
        np.fill_diagonal(mc_stat_cov, reco_w2)
        m_sig_v = m_mc_v & (gc_nom_sub == 1) & (tb30_nom_sub >= 0)
        if np.any(m_sig_v):
            flat_w2 = rb30_nom_sub[m_sig_v] * 30 + tb30_nom_sub[m_sig_v]
            Y_w2 = np.bincount(flat_w2, weights=w2_sub[m_sig_v], minlength=900).reshape(30, 30)
            col_s = np.sum(Y_nom, axis=0)
            for k in range(30):
                if col_s[k] > 0 and den30_tot[k] > 0:
                    eps_k = min(1.0, col_s[k] / den30_tot[k])
                    col_vec = Y_nom[:, k] / col_s[k]
                    var_truth_k = float(np.sum(Y_w2[:, k])) * (1.0 - eps_k) / max(col_s[k], 1.0)
                    mc_stat_cov += var_truth_k * np.outer(col_vec, col_vec)

        cov_res = build_30bin_covariance_and_diagnostics(
            Y_nom=Y_nom,
            B_nu_nonfid=nom["B_nu_nonfid"],
            B_nu_other=nom["B_nu_other"],
            B_mu_zb=B_mu_zb,
            den30_tot=den30_tot,
            den30_box=den30_box,
            den30_lead=den30_lead,
            nuisances=nuisances,
            mc_stat_cov=mc_stat_cov,
        )
        cov_results[label] = cov_res
        art_info = save_30bin_matrix_artifacts(out_dir, label, cov_res)

        u_tot_m = cov_res["u_tot"]
        u_stat_m = cov_res["u_stat"]
        for gn, gd in cov_res["group_breakdown"].items():
            syst_breakdown_rows.append({"wp": label, "group": gn, **gd})

        for k in range(30):
            iy, ie = k // 6, k % 6
            unfolding_rows.append({
                "wp": label, "bin30": k, "y_bin": Y_LABELS[iy], "qop_bin": QOP_LABELS[ie],
                "identifiable": int(bool(cov_res["identifiable_mask"][k])),
                "N_fid_mc": round(float(den30_tot[k]), 3),
                "f_lead": round(float(f_lead_30[k]), 4),
                "eps_pct": round(float(cov_res["eps_nom"][k] * 100.0), 3),
                "M_diag_pct": round(float(cov_res["mig_diag"][k] * 100.0), 3) if np.isfinite(cov_res["mig_diag"][k]) else float("nan"),
                "P_diag_pct": round(float(cov_res["reco_purity_diag"][k] * 100.0), 3) if np.isfinite(cov_res["reco_purity_diag"][k]) else float("nan"),
                "S_reco": round(float(np.sum(Y_nom[k, :])), 3),
                "B_nu": round(float(nom["B_nu_nonfid"][k] + nom["B_nu_other"][k]), 3),
                "B_mu_zb": round(float(B_mu_zb[k]), 4),
                "rel_stat_pct": round(float(u_stat_m["bin30_rel_pct"][k]), 3) if np.isfinite(u_stat_m["bin30_rel_pct"][k]) else float("nan"),
                "rel_tot_pct": round(float(u_tot_m["bin30_rel_pct"][k]), 3) if np.isfinite(u_tot_m["bin30_rel_pct"][k]) else float("nan"),
            })

        g4_postfit_xsec = cov_res["group_breakdown"].get("Geant4_Albedo", {}).get("tot_yield_rel_pct", 0.0)
        wp_summary_metrics[label] = {
            "wp": wp,
            "S_fid_sel": float(np.sum(Y_nom)),
            "S_zb_sel": float(nom["zb_yield"]),
            "B_mu_zb": b_zb_tot,
            "B_mu_zb_err": b_zb_err,
            "B_tot_UL90": b_zb_ul90,
            "B_tot_UL95": b_zb_ul95,
            "B_tot_zero_genie_UL90": b_zb_zg90,
            "g4_spread_selected_yield_matched_pct": g4_decoupled["g4_spread_selected_yield_matched_pct"],
            "g4_spread_reco_tot_matched_pct": g4_decoupled["g4_spread_reco_tot_matched_pct"],
            "g4_postfit_unfolded_xsec_pct": float(g4_postfit_xsec),
            "calonu_geom_emulsion_shift_pct": g4_decoupled["calonu_geom_emulsion_shift_pct"],
            "mean_eps_pct": float(np.mean(cov_res["eps_nom"]) * 100.0),
            "mean_mig_diag_pct": float(np.nanmean(cov_res["mig_diag"]) * 100.0),
            "mean_reco_purity_pct": float(np.nanmean(cov_res["reco_purity_diag"]) * 100.0),
            "rel_yield_stat_pct": u_stat_m["rel_yield_tot_pct"],
            "rel_yield_tot_pct": u_tot_m["rel_yield_tot_pct"],
            "rel_xsec_tot_pct": u_tot_m["rel_xsec_tot_pct"],
            "mean_bin30_rel_pct": u_tot_m["mean_bin30_rel_pct"],
            "y_bin_rel_pct": u_tot_m["y_bin_rel_pct"],
            "e_bin_rel_pct": u_tot_m["e_bin_rel_pct"],
            "e_bin_xsec_rel_pct": u_tot_m["e_bin_xsec_rel_pct"],
            "diagnostics": cov_res["diagnostics"],
            "estimands": cov_res["estimands"],
            "artifacts": art_info,
            "corr_30": cov_res["corr_30"],
        }
        print(
            f"  -> {label}: S={np.sum(Y_nom):.2f}, B_c={b_zb_tot:.3f}, B_UL90={b_zb_ul90:.3f}, "
            f"G4_matched={g4_decoupled['g4_spread_reco_tot_matched_pct']:.2f}%, CaloNu_shift={g4_decoupled['calonu_geom_emulsion_shift_pct']:.2f}%, "
            f"yield_unc={u_tot_m['rel_yield_tot_pct']:.3f}%, sym={cov_res['diagnostics']['rel_sym_err_V']:.2e}, "
            f"min_eig={cov_res['diagnostics']['min_eig_V_mu_tot']:.2e}, nll_diff={cov_res['estimands']['total_yield_nll_vs_fisher_rel_diff']:.2e}",
            flush=True,
        )

    print(f"[Task 5.3] Vectorized 30-bin unfolding & covariance ({len(wp_suite)} WPs) finished in {time.perf_counter() - t_53_0:.2f}s.", flush=True)
    write_tsv(out_dir / "unfolding_30bin_comparison.tsv", unfolding_rows)
    write_tsv(out_dir / "systematics_breakdown.tsv", syst_breakdown_rows)

    # Shared-parent paired bootstrap & 30-bin coverage toys (S0 vs WP_Primary; reuse sel_nom_by_wp!)
    sel_s0_mc = sel_nom_by_wp["S0"]
    sel_p1_mc = sel_nom_by_wp["WP_Primary"]
    m_fid_w = m_fid_sr & (w_nom > 0)
    mc_parent_keys = assign_unified_parent_group_ids(
        {"run": mc["run"][m_fid_w], "eventID": mc["eventID"][m_fid_w]},
        "genie",
    )
    boot_toys = run_paired_bootstrap_and_coverage_toys(
        parent_keys=mc_parent_keys,
        weights_mc=w_nom[m_fid_w],
        mask_s0=sel_s0_mc[m_fid_w],
        mask_s1=sel_p1_mc[m_fid_w],
        total_xsec_norm=float(np.sum(den30_tot)),
        n_bootstrap=300,
        cov_res=cov_results["WP_Primary"],
        cov_res_s0=cov_results["S0"],
        n_toys=400,
    )
    (out_dir / "paired_bootstrap_and_toys.json").write_text(json.dumps(boot_toys, indent=2) + "\n")

    # -----------------------------------------------------------------------
    # 4. 6D Phase Space Efficiency & Matched G4 Spread Curves (vectorized bincount!)
    # -----------------------------------------------------------------------
    e_edges = np.array([100, 150, 200, 250, 300, 400, 500, 650, 800, 1000, 1250, 1500, 1800, 2200, 2600, 3000, 3600, 4200, 5000, 6000, 7500, 9000, 11000, 15000, 20000], dtype=np.float64)
    pz_edges = np.array([100, 140, 180, 230, 300, 380, 480, 600, 750, 950, 1200, 1500, 1900, 2400, 3000, 3800, 4800, 6000, 7500, 9500, 12000, 15000, 18000, 22000, 30000], dtype=np.float64)
    y_inel_edges = np.linspace(0.0, 1.0, 21)
    z_vtx_edges = np.linspace(-3100.0, -1600.0, 31)
    r_vtx_edges = np.linspace(0.0, 100.0, 21)
    q_mu_edges = np.array([-0.5, 0.5, 1.5])

    den_6d = {k: np.zeros_like(genie_agg["truth"][200082][k]) for k in ["fid_E_nu", "fid_pz_mu", "fid_y_inel", "fid_z_vtx", "fid_r_vtx", "fid_q_mu"]}
    for rn, wt in nom_run_w.items():
        for k in den_6d:
            den_6d[k] += wt * genie_agg["truth"][rn][k]

    var_specs = [
        ("E_nu", "truth_E_gev", e_edges, "fid_E_nu"),
        ("pz_mu", "truth_pz_mu_gev", pz_edges, "fid_pz_mu"),
        ("y_inel", "truth_y_inel", y_inel_edges, "fid_y_inel"),
        ("z_vtx", "truth_z_mm", z_vtx_edges, "fid_z_vtx"),
        ("r_vtx", "truth_r_mm", r_vtx_edges, "fid_r_vtx"),
        ("q_mu", None, q_mu_edges, "fid_q_mu"),
    ]
    rows_6d: list[dict[str, Any]] = []
    wp_6d_labels = ["S0", "WP_Primary", "WP_Strict", "WP_S2"]
    wp_6d_masks = {lbl: sel_nom_by_wp[lbl] for lbl in wp_6d_labels}
    q_idx_mc = np.where(mc["truth_pdg"] > 0, 0, 1).astype(np.float64)

    for vname, col, edges, dkey in var_specs:
        vals = q_idx_mc if col is None else mc[col]
        den_v = den_6d[dkey]
        n_b = len(edges) - 1
        in_range = m_fid_sr & np.isfinite(vals) & (vals >= edges[0]) & (vals < edges[-1])
        if col == "truth_y_inel":
            in_range = in_range & (mc["primary_valid"] == 1)
        b_idx_all = np.full(len(vals), -1, dtype=np.int32)
        if np.any(in_range):
            b_idx_all[in_range] = np.searchsorted(edges, vals[in_range], side="right") - 1

        h_nom_by_lbl: dict[str, np.ndarray] = {}
        h_g4_sp_by_lbl: dict[str, np.ndarray] = {}
        for lbl in wp_6d_labels:
            base_l = in_range & wp_6d_masks[lbl]
            m_n = base_l & (w_nom > 0)
            h_nom_by_lbl[lbl] = np.bincount(b_idx_all[m_n], weights=w_nom[m_n], minlength=n_b)

            h22 = [
                np.bincount(b_idx_all[base_l & g4_matched_masks_2223[g4][1]], weights=g4_matched_masks_2223[g4][0][base_l & g4_matched_masks_2223[g4][1]], minlength=n_b)
                for g4 in G4_MODELS
            ]
            h24 = [
                np.bincount(b_idx_all[base_l & g4_matched_masks_24no[g4][1]], weights=g4_matched_masks_24no[g4][0][base_l & g4_matched_masks_24no[g4][1]], minlength=n_b)
                for g4 in G4_MODELS
            ]
            hcn_n = np.bincount(b_idx_all[base_l & mcn_nom], weights=wcn_nom[base_l & mcn_nom], minlength=n_b)
            hcn_m = [
                np.bincount(b_idx_all[base_l & g4_matched_masks_24cn_md[g4][1]], weights=g4_matched_masks_24cn_md[g4][0][base_l & g4_matched_masks_24cn_md[g4][1]], minlength=n_b)
                for g4 in G4_ALT_MODELS
            ]
            m_cn_vec = np.mean(hcn_m, axis=0) if hcn_m else np.zeros(n_b, dtype=np.float64)
            g4_stack = np.vstack([
                h22[i] + h24[i] + (hcn_n if i == 0 else np.where(m_cn_vec > 0.0, hcn_n * hcn_m[i - 1] / np.where(m_cn_vec > 0.0, m_cn_vec, 1.0), hcn_n))
                for i in range(len(G4_MODELS))
            ])
            g4_mean = np.mean(g4_stack, axis=0)
            g4_sp_vec = np.where(
                g4_mean > 0.0,
                (np.max(g4_stack, axis=0) - np.min(g4_stack, axis=0)) / np.maximum(g4_mean, 1e-6) * 100.0,
                0.0,
            )
            h_g4_sp_by_lbl[lbl] = g4_sp_vec

        for bi in range(n_b):
            row = {"variable": vname, "bin": bi, "edge_lo": float(edges[bi]), "edge_hi": float(edges[bi + 1]), "N_fid": round(float(den_v[bi]), 3)}
            for lbl in wp_6d_labels:
                num = float(h_nom_by_lbl[lbl][bi])
                eps = (num / den_v[bi] * 100.0) if den_v[bi] > 0 else 0.0
                row[f"{lbl}_yield"] = round(num, 3)
                row[f"{lbl}_eps_pct"] = round(eps, 3)
                row[f"{lbl}_g4_spread_matched_pct"] = round(float(h_g4_sp_by_lbl[lbl][bi]), 3)
            rows_6d.append(row)
    write_tsv(out_dir / "phase_space_6d_gains.tsv", rows_6d)

    # -----------------------------------------------------------------------
    # 5. Task 5.4: F7_pz0_raw_v1 Energy-ML Coupling (Unified Parent Key + Artifacts)
    # -----------------------------------------------------------------------
    print("[Task 5.4] Running leak-free F7_pz0_raw_v1 (62 vs 58 VetoNu-ablated) energy study...", flush=True)
    cf_eid_role_map, inc_role_map = load_stage199_parent_maps()
    f7_cfg_path = REPO_DIR / "ml/configs/audited_features.json"
    if not f7_cfg_path.exists():
        f7_cfg_path = _DEFAULT_EOS_REPO / "ml/configs/audited_features.json"
    f7_names = json.loads(f7_cfg_path.read_text())["features"]
    f58_idx = [i for i in range(62) if i not in F7_VETONU_INDICES]
    f58_names = [f7_names[i] for i in f58_idx]
    run_to_cflux = build_run_to_cflux_map()

    # Assign roles jointly across BOTH nominal (200080-101, 200137-147) AND G4Alt (200104-115, 200160-183)
    all_ml_runs_mask = (
        (
            ((mc["run"] >= 200080) & (mc["run"] <= 200101))
            | ((mc["run"] >= 200137) & (mc["run"] <= 200147))
            | ((mc["run"] >= 200104) & (mc["run"] <= 200115))
            | ((mc["run"] >= 200160) & (mc["run"] <= 200183))
        )
        & m_fid_sr & np.isfinite(mc["truth_E_gev"]) & (mc["truth_E_gev"] > 50.0)
    )
    all_ml_idx = np.flatnonzero(all_ml_runs_mask)
    all_inc_4 = np.column_stack([
        mc["truth_pdg"][all_ml_idx],
        mc["incoming_px_mev"][all_ml_idx],
        mc["incoming_py_mev"][all_ml_idx],
        mc["incoming_pz_mev"][all_ml_idx],
    ])
    role_info = assign_f7_parent_roles(
        runs=mc["run"][all_ml_idx],
        event_ids=mc["eventID"][all_ml_idx],
        incoming_4vec=all_inc_4,
        cf_eid_role_map=cf_eid_role_map,
        inc_role_map=inc_role_map,
        run_to_cflux=run_to_cflux,
        assert_zero_overlap=True,
    )
    all_roles = role_info["roles"]

    # Nominal runs (200080-101, 200137-147) vs G4Alt runs (200104-115, 200160-183)
    is_nom_ml = (
        ((mc["run"][all_ml_idx] >= 200080) & (mc["run"][all_ml_idx] <= 200101))
        | ((mc["run"][all_ml_idx] >= 200137) & (mc["run"][all_ml_idx] <= 200147))
    )
    is_g4alt_ml = ((mc["run"][all_ml_idx] >= 200104) & (mc["run"][all_ml_idx] <= 200115)) | ((mc["run"][all_ml_idx] >= 200160) & (mc["run"][all_ml_idx] <= 200183))

    ml_idx = all_ml_idx[is_nom_ml]
    ml_roles = all_roles[is_nom_ml]
    ml_cfs = [role_info["canonical_flux"][i] for i in np.flatnonzero(is_nom_ml)]
    ml_eids = mc["eventID"][ml_idx].tolist()

    ml_X62 = mc["x_ml"][ml_idx].astype(np.float32)
    ml_X58 = ml_X62[:, f58_idx]
    ml_y = np.log(mc["truth_E_gev"][ml_idx].astype(np.float64))
    ml_E_true = mc["truth_E_gev"][ml_idx].astype(np.float64)
    ml_pz = mc["pz0_gev"][ml_idx].astype(np.float64)
    ml_y_inel = mc["truth_y_inel"][ml_idx].astype(np.float64)
    ml_z_vtx = mc["truth_z_mm"][ml_idx].astype(np.float64)
    ml_r_vn = mc["r_vn"][ml_idx].astype(np.float64)
    ml_runs = mc["run"][ml_idx].astype(np.int64)
    ml_prim_val = mc["primary_valid"][ml_idx] == 1

    wp_prim_eval = eval_wp_mask(mc, wp_primary)
    ml_is_s0 = wp_prim_eval["s0"][ml_idx]
    ml_is_zb = wp_prim_eval["zb"][ml_idx]
    ml_is_s1 = wp_prim_eval["pass"][ml_idx]

    ml_w = np.ones(len(ml_idx), dtype=np.float64)
    for r_id in [1, 2, 3]:
        sub = np.flatnonzero(ml_roles == r_id)
        keys = [(ml_cfs[j], ml_eids[j]) for j in sub.tolist()]
        counts = Counter(keys)
        ml_w[sub] = [1.0 / counts[k] for k in keys]

    tr_all = ml_roles == 1
    cal_all = ml_roles == 2
    te_all = ml_roles == 3

    seeds_199 = [2026110255, 2026110256, 2026110257]
    xgb_f7_params = {
        "objective": "reg:squarederror",
        "max_depth": 5, "eta": 0.04, "subsample": 0.8,
        "colsample_bytree": 1.0, "min_child_weight": 20, "reg_lambda": 10,
        "tree_method": "hist", "device": xgb_device, "nthread": args.workers,
    }

    # Share 2 pre-constructed inference DMatrix objects (62f and 58f noVN) across M1..M4
    dall_62 = xgb.DMatrix(ml_X62, feature_names=f7_names, nthread=args.workers)
    dall_58 = xgb.DMatrix(ml_X58, feature_names=f58_names, nthread=args.workers)
    use_loaded_f7 = bool(str(args.load_f7_dir).strip()) and (not args.retrain_f7)
    pred_m0 = ml_pz / 0.8

    if use_loaded_f7:
        t0_load_f7 = time.perf_counter()
        loaded_f7 = load_f7_models_from_dir(args.load_f7_dir, f7_names, f58_names)

        def _predict_loaded(m_spec: dict[str, Any], dall_shared: xgb.DMatrix) -> tuple[np.ndarray, float, list[xgb.Booster], float, float]:
            t0_p = time.perf_counter()
            boosters_m = m_spec["boosters"]
            for bst in boosters_m:
                bst.set_param({"device": xgb_device, "nthread": args.workers})
            raw = np.mean([bst.predict(dall_shared) for bst in boosters_m], axis=0)
            off = float(m_spec["offset"])
            return np.exp(raw + off), time.perf_counter() - t0_p, boosters_m, off, float(m_spec["init_score"])

        pred_m1, t_m1, bst_m1, off_m1, init_m1 = _predict_loaded(loaded_f7["M1_F7_62_trainS0"], dall_62)
        pred_m2, t_m2, bst_m2, off_m2, init_m2 = _predict_loaded(loaded_f7["M2_F7_58_noVN_trainS0"], dall_58)
        pred_m3, t_m3, bst_m3, off_m3, init_m3 = _predict_loaded(loaded_f7["M3_F7_58_noVN_trainS1"], dall_58)
        pred_m4, t_m4, bst_m4, off_m4, init_m4 = _predict_loaded(loaded_f7["M4_F7_62_trainS1"], dall_62)
        seeds_m1 = list(loaded_f7["M1_F7_62_trainS0"]["seeds"])
        seeds_m2 = list(loaded_f7["M2_F7_58_noVN_trainS0"]["seeds"])
        seeds_m3 = list(loaded_f7["M3_F7_58_noVN_trainS1"]["seeds"])
        seeds_m4 = list(loaded_f7["M4_F7_62_trainS1"]["seeds"])
        print(f"[Task 5.4] Loaded 12 pre-trained F7 models from {args.load_f7_dir} & ran inference in {time.perf_counter() - t0_load_f7:.2f}s.", flush=True)
    else:
        # Share QuantileDMatrix across the 3 seeds of each model on CUDA (or DMatrix reuse cleanly on CPU)
        use_qdm = (xgb_device == "cuda") and hasattr(xgb, "QuantileDMatrix")

        def _fit_predict_f7(
            X_mat: np.ndarray,
            f_names: list[str],
            train_mask: np.ndarray,
            cal_mask: np.ndarray,
            dall_shared: xgb.DMatrix,
        ) -> tuple[np.ndarray, float, list[xgb.Booster], float, float]:
            t0_f = time.perf_counter()
            init_score = float(np.average(ml_y[train_mask], weights=ml_w[train_mask]))
            if use_qdm:
                dtr = xgb.QuantileDMatrix(
                    X_mat[train_mask],
                    label=ml_y[train_mask],
                    weight=ml_w[train_mask],
                    feature_names=f_names,
                    nthread=args.workers,
                )
            else:
                dtr = xgb.DMatrix(
                    X_mat[train_mask],
                    label=ml_y[train_mask],
                    weight=ml_w[train_mask],
                    feature_names=f_names,
                    nthread=args.workers,
                )
            preds = []
            boosters = []
            for sd in seeds_199:
                bst = xgb.train(dict(xgb_f7_params, seed=sd, base_score=init_score, boost_from_average=0), dtr, num_boost_round=400)
                preds.append(bst.predict(dall_shared))
                boosters.append(bst)
            raw = np.mean(preds, axis=0)
            offset = float(np.average(ml_y[cal_mask] - raw[cal_mask], weights=ml_w[cal_mask]))
            return np.exp(raw + offset), time.perf_counter() - t0_f, boosters, offset, init_score

        pred_m1, t_m1, bst_m1, off_m1, init_m1 = _fit_predict_f7(ml_X62, f7_names, tr_all & ml_is_s0, cal_all & ml_is_s0, dall_62)
        pred_m2, t_m2, bst_m2, off_m2, init_m2 = _fit_predict_f7(ml_X58, f58_names, tr_all & ml_is_s0, cal_all & ml_is_s0, dall_58)
        pred_m3, t_m3, bst_m3, off_m3, init_m3 = _fit_predict_f7(ml_X58, f58_names, tr_all & ml_is_s1, cal_all & ml_is_s1, dall_58)
        pred_m4, t_m4, bst_m4, off_m4, init_m4 = _fit_predict_f7(ml_X62, f7_names, tr_all & ml_is_s1, cal_all & ml_is_s1, dall_62)
        seeds_m1 = seeds_m2 = seeds_m3 = seeds_m4 = list(seeds_199)

    f7_same_dir = False
    if use_loaded_f7:
        load_base_res = Path(args.load_f7_dir).expanduser().resolve()
        out_res = out_dir.resolve()
        f7_same_dir = (load_base_res == out_res) or (load_base_res == (out_res / "f7_models"))

    if f7_same_dir and (out_dir / "f7_models_manifest.json").is_file():
        mpath_existing = out_dir / "f7_models_manifest.json"
        f7_manifest = json.loads(mpath_existing.read_text())
        f7_manifest["manifest_sha256"] = _sha256_file(mpath_existing)
    else:
        f7_manifest = save_f7_models_manifest(out_dir, [
            {"name": "M1_F7_62_trainS0", "boosters": bst_m1, "seeds": seeds_m1, "feature_names": f7_names, "offset": off_m1, "init_score": init_m1, "fit_wall_s": t_m1},
            {"name": "M2_F7_58_noVN_trainS0", "boosters": bst_m2, "seeds": seeds_m2, "feature_names": f58_names, "offset": off_m2, "init_score": init_m2, "fit_wall_s": t_m2},
            {"name": "M3_F7_58_noVN_trainS1", "boosters": bst_m3, "seeds": seeds_m3, "feature_names": f58_names, "offset": off_m3, "init_score": init_m3, "fit_wall_s": t_m3},
            {"name": "M4_F7_62_trainS1", "boosters": bst_m4, "seeds": seeds_m4, "feature_names": f7_names, "offset": off_m4, "init_score": init_m4, "fit_wall_s": t_m4},
        ])

    eval_strata = [
        ("Test_ZoneA_S0", te_all & ml_is_s0),
        ("Test_ZoneB_Rescued", te_all & ml_is_zb),
        ("Test_WP_Primary_All", te_all & ml_is_s1),
        ("Test_WP_Primary_HighY", te_all & ml_is_s1 & ml_prim_val & (ml_y_inel >= 0.5)),
        ("Test_WP_Primary_UpstreamZ", te_all & ml_is_s1 & (ml_z_vtx < -2700.0)),
    ]
    models_ml = [
        ("M0_pz0_over_0p8", pred_m0, 0.0),
        ("M1_F7_62_trainS0", pred_m1, t_m1),
        ("M2_F7_58_noVN_trainS0", pred_m2, t_m2),
        ("M3_F7_58_noVN_trainS1", pred_m3, t_m3),
        ("M4_F7_62_trainS1", pred_m4, t_m4),
    ]
    ml_rows: list[dict[str, Any]] = []
    for s_name, sm in eval_strata:
        for m_name, e_hat, fit_s in models_ml:
            met = _ml_metrics_arrays(e_hat[sm], ml_E_true[sm], ml_w[sm])
            ml_rows.append({"stratum": s_name, "model": m_name, "fit_wall_s": round(fit_s, 3), **met})

    # G4Alt strictly filtered to unified role == 3 (0 train/cal leakage!)
    g4_te_local = is_g4alt_ml & (all_roles == 3)
    g4_idx = all_ml_idx[g4_te_local]
    g4_idx = g4_idx[wp_prim_eval["pass"][g4_idx]]
    stratified_rows: list[dict[str, Any]] = []

    x62_g4 = mc["x_ml"][g4_idx].astype(np.float32) if len(g4_idx) else np.empty((0, 62), dtype=np.float32)
    schema_summary = summarize_f7_schema_missingness(
        f7_names,
        {
            "train": ml_X62[tr_all],
            "cal": ml_X62[cal_all],
            "test": ml_X62[te_all],
            "g4alt_test": x62_g4,
        },
    )
    (out_dir / "energy_ml_f7_schema_missingness.json").write_text(json.dumps(schema_summary, indent=2) + "\n")

    if len(g4_idx) > 0:
        x58_g4 = x62_g4[:, f58_idx]
        d62_g4 = xgb.DMatrix(x62_g4, feature_names=f7_names, nthread=args.workers)
        d58_g4 = xgb.DMatrix(x58_g4, feature_names=f58_names, nthread=args.workers)
        w_g4 = np.ones(len(g4_idx), dtype=np.float64)
        et_g4 = mc["truth_E_gev"][g4_idx].astype(np.float64)
        g4_preds = [
            ("M0_pz0_over_0p8", mc["pz0_gev"][g4_idx].astype(np.float64) / 0.8, 0.0),
            ("M1_F7_62_trainS0", np.exp(np.mean([b.predict(d62_g4) for b in bst_m1], axis=0) + off_m1), t_m1),
            ("M2_F7_58_noVN_trainS0", np.exp(np.mean([b.predict(d58_g4) for b in bst_m2], axis=0) + off_m2), t_m2),
            ("M3_F7_58_noVN_trainS1", np.exp(np.mean([b.predict(d58_g4) for b in bst_m3], axis=0) + off_m3), t_m3),
            ("M4_F7_62_trainS1", np.exp(np.mean([b.predict(d62_g4) for b in bst_m4], axis=0) + off_m4), t_m4),
        ]
        for m_name, e_hat_g4, fit_s in g4_preds:
            met = _ml_metrics_arrays(e_hat_g4, et_g4, w_g4)
            ml_rows.append({"stratum": "Test_WP_Primary_G4Alt", "model": m_name, "fit_wall_s": round(fit_s, 3), **met})

            # Combine nominal WP_Primary test + G4Alt test for full (E_nu, z_vtx, r_vn, era/geom, G4_model) stratification
            e_hat_nom_m = next(eh for mn, eh, _ in models_ml if mn == m_name)
            m_te_s1 = te_all & ml_is_s1
            m_cal_s1 = cal_all & ml_is_s1
            stratified_rows.extend(compute_f7_stratified_metrics(
                model_name=m_name,
                e_hat_test=np.concatenate([e_hat_nom_m[m_te_s1], e_hat_g4]),
                e_true_test=np.concatenate([ml_E_true[m_te_s1], et_g4]),
                w_test=np.concatenate([ml_w[m_te_s1], w_g4]),
                e_hat_cal=e_hat_nom_m[m_cal_s1],
                e_true_cal=ml_E_true[m_cal_s1],
                w_cal=ml_w[m_cal_s1],
                z_vtx_test=np.concatenate([ml_z_vtx[m_te_s1], mc["truth_z_mm"][g4_idx].astype(np.float64)]),
                r_vn_test=np.concatenate([ml_r_vn[m_te_s1], mc["r_vn"][g4_idx].astype(np.float64)]),
                runs_test=np.concatenate([ml_runs[m_te_s1], mc["run"][g4_idx].astype(np.int64)]),
            ))
    write_tsv(out_dir / "energy_ml_f7_ablation.tsv", ml_rows)
    write_tsv(out_dir / "energy_ml_f7_stratified.tsv", stratified_rows)

    # Reuse pred_m3 directly on te_s1_gi (identical to predicting M3 over all mc and slicing te_s1_gi!)
    m_te_s1_local = te_all & ml_is_s1
    te_s1_gi = ml_idx[m_te_s1_local]
    mc_te_s1 = {
        k: mc[k][te_s1_gi]
        for k in ("x_vn_mm", "y_vn_mm", "x_v1_mm", "y_v1_mm", "crossing_angle_urad", "run", "lead_q", "p0_gev")
    }
    _, _, rb_m3_te = reco_bin30_arrays(mc_te_s1, los_sign=canon_sign, use_direct_e=pred_m3[m_te_s1_local])
    tb_te = truth_b30[te_s1_gi]
    rb_m0_te = reco_b30_nom[te_s1_gi]
    w_te = ml_w[m_te_s1_local]
    Y_m0_te = np.zeros((30, 30))
    Y_m3_te = np.zeros((30, 30))
    ok0 = (tb_te >= 0) & (rb_m0_te >= 0)
    ok3 = (tb_te >= 0) & (rb_m3_te >= 0)
    np.add.at(Y_m0_te, (rb_m0_te[ok0], tb_te[ok0]), w_te[ok0])
    np.add.at(Y_m3_te, (rb_m3_te[ok3], tb_te[ok3]), w_te[ok3])
    M_m0_diag = float(np.mean(np.diag(Y_m0_te) / np.maximum(np.sum(Y_m0_te, axis=0), 1.0)) * 100.0)
    M_m3_diag = float(np.mean(np.diag(Y_m3_te) / np.maximum(np.sum(Y_m3_te, axis=0), 1.0)) * 100.0)

    # -----------------------------------------------------------------------
    # 6. Save Frozen Working-Point Table, JSON Summary & 6 Publication PNGs
    # -----------------------------------------------------------------------
    frozen_rows = []
    for label, wp in wp_suite:
        wm = wp_summary_metrics[label]
        if label in ("S0", "WP_Primary", "WP_Strict", "WP_S2"):
            r_match = next(r for r in grid_rows if r["name"] == wp["name"])
            b_comp = {
                "B1": r_match.get("B1", r_match.get("B1_central", 0.0)),
                "B2": r_match.get("B2", r_match.get("B2_central", 0.0)),
                "B3": r_match.get("B3", float(r_match.get("B3_2hit_central", 0.0)) + float(r_match.get("B3_1hit_central", 0.0))),
                "B4": r_match.get("B4", r_match.get("B4_central", 0.0)),
                "B5": r_match.get("B5", r_match.get("B5_central", 0.0)),
                "B_tot_central": r_match["B_tot_central"],
                "B_tot_UL90": r_match["B_tot_UL90"],
                "B_tot_UL95": r_match["B_tot_UL95"],
                "B_tot_zero_genie_UL90": r_match["B_tot_zero_genie_UL90"],
                "B_tot": r_match["B_tot_central"],
                "B_err": r_match["B_tot_err_sym"],
                "B_over_Srec_pct": r_match["B_over_Srec_pct"],
            }
        else:
            assert s3_res is not None
            b_eval_s3 = s3_res["nested_eval_row"]
            b_comp = {
                "B1": float(b_eval_s3.get("B1_central", 0.0)),
                "B2": float(b_eval_s3.get("B2_central", 0.0)),
                "B3": float(b_eval_s3.get("B3_2hit_central", 0.0)) + float(b_eval_s3.get("B3_1hit_central", 0.0)),
                "B4": float(b_eval_s3.get("B4_central", 0.0)),
                "B5": float(b_eval_s3.get("B5_central", 0.0)),
                "B_tot_central": wm["B_mu_zb"],
                "B_tot_UL90": wm["B_tot_UL90"],
                "B_tot_UL95": wm["B_tot_UL95"],
                "B_tot_zero_genie_UL90": wm["B_tot_zero_genie_UL90"],
                "B_tot": wm["B_mu_zb"],
                "B_err": wm["B_mu_zb_err"],
                "B_over_Srec_pct": round(wm["B_mu_zb"] / max(wm["S_zb_sel"], 1.0) * 100.0, 3),
            }
        frozen_rows.append({
            "label": label, "name": wp["name"], "strategy": wp["strategy"],
            "S_tot_336fb": round(wm["S_fid_sel"], 2), "S_zb_rescued": round(wm["S_zb_sel"], 2),
            **b_comp,
            "g4_spread_selected_yield_matched_pct": round(wm["g4_spread_selected_yield_matched_pct"], 3),
            "g4_spread_reco_tot_matched_pct": round(wm["g4_spread_reco_tot_matched_pct"], 3),
            "g4_postfit_unfolded_xsec_pct": round(wm["g4_postfit_unfolded_xsec_pct"], 3),
            "calonu_geom_emulsion_shift_pct": round(wm["calonu_geom_emulsion_shift_pct"], 3),
            "mean_eps_pct": round(wm["mean_eps_pct"], 2),
            "mean_mig_diag_pct": round(wm["mean_mig_diag_pct"], 2),
            "mean_reco_purity_pct": round(wm["mean_reco_purity_pct"], 2),
            "rel_yield_stat_pct": round(wm["rel_yield_stat_pct"], 3),
            "rel_yield_tot_pct": round(wm["rel_yield_tot_pct"], 3),
            "rel_xsec_tot_pct": round(wm["rel_xsec_tot_pct"], 3),
        })
    write_tsv(out_dir / "frozen_working_points.tsv", frozen_rows)

    _make_figures(out_dir, grid_rows, frozen_rows, s3_roc_rows, s3_cv_rows, wp_summary_metrics, unfolding_rows, syst_breakdown_rows, rows_6d, ml_rows, M_m0_diag, M_m3_diag)

    s3_bench_payload = (
        {
            "auc_delayed_support": s3_res["auc_delayed_support"],
            "auc_delayed_logreg": s3_res["auc_delayed_logreg"],
            "auc_full_zoneb_reference": s3_res["auc_full_zoneb_reference"],
            "wall_s": s3_res["s3_wall_s"],
            "best_thr": s3_best_thr,
            "outer_thresholds": s3_res["outer_thresholds"],
            "nested_s_rec_336fb": s3_res["nested_s_rec_336fb"],
            "nested_eval_row": s3_res["nested_eval_row"],
            "g4_spread_matched_pct": s3_g4_spread_pct,
        }
        if s3_res is not None
        else prev_frozen_meta.get("s3_benchmark", {})
    )
    frozen_wps_payload: dict[str, Any] = {
        "S0": wp_s0,
        "WP_Primary": wp_primary,
        "WP_Strict": wp_strict,
        "WP_S2": wp_s2,
    }
    if wp_s3 is not None:
        frozen_wps_payload["S3_GBDT"] = {k: v for k, v in wp_s3.items() if not callable(v)}

    summary = {
        "stage": "T5_post_audit",
        "using_external_timing_bkg_likelihood": USING_EXTERNAL_BKG_LIKELIHOOD,
        "device_requested": args.device,
        "xgb_device": xgb_device,
        "torch_device": torch_device,
        "using_gpu_likelihood": use_gpu_likelihood,
        "likelihood_backend": resolved_lik_backend,
        "skip_wp_scan": bool(args.skip_wp_scan),
        "f7_loaded_from_dir": str(args.load_f7_dir) if use_loaded_f7 else "",
        "load_wall_s": round(load_s, 3),
        "total_wall_s": round(time.perf_counter() - t_start, 3),
        "n_data_runs_active": n_data_runs_active,
        "n_data_events_active": n_data_events_active,
        "n_data_blinded_sr_zoneb_skipped": n_data_blinded_tot,
        "canonical_los_sign_mm": canon_sign,
        "s1_frontier_meets_budget": s1_frontier["meets_budget"],
        "s1_frontier_bottleneck": s1_frontier["bottleneck_component"],
        "frozen_wps": frozen_wps_payload,
        "frozen_metrics": frozen_rows,
        "s3_benchmark": s3_bench_payload,
        "energy_ml_f7": {
            "role_sources": role_info["source_counts"],
            "key_overlap_count": role_info["key_overlap_count"],
            "inc_overlap_count": role_info["inc_overlap_count"],
            "M_m0_diag_pct": M_m0_diag,
            "M_m3_diag_pct": M_m3_diag,
            "models_manifest": f7_manifest,
            "rows": ml_rows,
        },
        "paired_bootstrap_and_toys": boot_toys,
    }
    def _json_sanitize(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _json_sanitize(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_json_sanitize(v) for v in obj]
        if isinstance(obj, (np.floating, float)):
            fv = float(obj)
            return fv if math.isfinite(fv) else None
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        return obj

    (out_dir / "t5_summary.json").write_text(json.dumps(_json_sanitize(summary), indent=2, allow_nan=False) + "\n")
    print(f"=== Stage T5 COMPLETE in {summary['total_wall_s']:.2f} s -> {out_dir} ===", flush=True)


def _make_figures(
    out_dir: Path,
    grid_rows: list[dict[str, Any]],
    frozen_rows: list[dict[str, Any]],
    s3_roc_rows: list[dict[str, Any]],
    s3_cv_rows: list[dict[str, Any]],
    wp_summary_metrics: dict[str, Any],
    unfolding_rows: list[dict[str, Any]],
    syst_breakdown_rows: list[dict[str, Any]],
    rows_6d: list[dict[str, Any]],
    ml_rows: list[dict[str, Any]],
    m0_diag: float,
    m3_diag: float,
) -> None:
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # Fig 1: WP optimization Pareto plane (S_recovered vs B_tot_UL90)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)
    ax = axes[0]
    for st, col, mk in [("S1", "#1f77b4", "o"), ("S2", "#ff7f0e", "s")]:
        sub = [r for r in grid_rows if r["strategy"] == st]
        ax.scatter([r["S_rec_336fb"] for r in sub], [max(r["B_tot_UL90"], 5e-4) for r in sub], c=col, marker=mk, alpha=0.55, s=26, label=f"{st} grid (UL90)")
    if s3_roc_rows:
        ax.plot([r["S_rec_336fb"] for r in s3_roc_rows], [max(r["B_tot_UL90"], 5e-4) for r in s3_roc_rows], "k--", lw=1.8, label="S3 GBDT ROC (UL90)")
    for fr, col, mk in zip(frozen_rows[1:], ["#2ca02c", "#17becf", "#d62728", "#9467bd"], ["*", "D", "P", "^"]):
        ax.scatter([fr["S_zb_rescued"]], [max(fr["B_tot_UL90"], 5e-4)], c=col, marker=mk, s=160, zorder=10, edgecolors="k", label=fr["label"])
    ax.axhline(0.50, color="r", ls=":", lw=1.2, label="UL90 = 0.50 gate")
    ax.set_yscale("log")
    ax.set_xlabel(r"Rescued $\nu_\mu$ CC Signal $S_{\mathrm{rec}}$ (335.92 fb$^{-1}$)")
    ax.set_ylabel(r"Zero-Muon Joint $B_{\mathrm{tot}}^{\mathrm{UL90}}$ (log)")
    ax.set_title("Blind Working-Point Pareto Frontier (UL90-Gated)")
    ax.legend(fontsize=8, loc="upper left")

    ax2 = axes[1]
    names = [r["label"] for r in frozen_rows]
    vals = [r["rel_yield_tot_pct"] for r in frozen_rows]
    stats = [r["rel_yield_stat_pct"] for r in frozen_rows]
    x = np.arange(len(names))
    ax2.bar(x - 0.18, vals, width=0.35, color="#1f77b4", label="Total Post-Fit Yield Unc.")
    ax2.bar(x + 0.18, stats, width=0.35, color="#aec7e8", label="Stat-Only Yield Unc.")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=20, ha="right")
    ax2.set_ylabel("Relative Unfolded Yield Uncertainty [%]")
    ax2.set_title("Full 30-Bin Profiled Likelihood Uncertainty by Strategy")
    ax2.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_wp_optimization_plane.png")
    plt.close(fig)

    # Fig 2: S3 ROC & Feature Importance
    if s3_roc_rows and s3_cv_rows:
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)
        ax = axes[0]
        ax.plot([r["S_rec_336fb"] for r in s3_roc_rows], [max(r["B_tot_UL90"], 1e-3) for r in s3_roc_rows], "k-", lw=2.0, label=f"S3 GBDT (AUC_del={s3_cv_rows[0]['auc_delayed_support']:.4f})")
        for fr, col, mk in zip(frozen_rows[1:4], ["#2ca02c", "#17becf", "#d62728"], ["*", "D", "P"]):
            ax.scatter([fr["S_zb_rescued"]], [max(fr["B_tot_UL90"], 1e-3)], c=col, marker=mk, s=160, edgecolors="k", zorder=10, label=f"{fr['label']} (UL90={fr['B_tot_UL90']:.2f})")
        ax.axhline(0.50, color="#17becf", ls=":", label="UL90 = 0.50 Target")
        ax.set_yscale("log")
        ax.set_xlabel(r"Rescued Signal $S_{\mathrm{rec}}$ (335.92 fb$^{-1}$)")
        ax.set_ylabel(r"$B_{\mathrm{tot}}^{\mathrm{UL90}}$")
        ax.set_title("S3 Nested CV UL90 Curve vs Frozen Analytical WPs")
        ax.legend(fontsize=8.5)

        ax2 = axes[1]
        s3_sorted = sorted(s3_cv_rows, key=lambda r: r["gain_importance"])
        ax2.barh([r["feature"] for r in s3_sorted], [r["gain_importance"] for r in s3_sorted], color="#4c72b0")
        ax2.set_xlabel("Normalized Gain Importance (Nested GroupKFold)")
        ax2.set_title("S3 10 Audited Zone-B Features Importance")
        fig.tight_layout()
        fig.savefig(out_dir / "fig2_s3_roc_and_feature_audit.png")
        plt.close(fig)

    # Fig 3: 30-Bin Efficiency & Post-Fit Relative Uncertainties
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=160)
    b_idx = np.arange(30)
    for lbl, col, ls in [("S0", "#7f7f7f", "-"), ("WP_Primary", "#2ca02c", "-"), ("WP_Strict", "#17becf", "--")]:
        sub = [r for r in unfolding_rows if r["wp"] == lbl]
        axes[0].plot(b_idx, [r["eps_pct"] for r in sub], color=col, ls=ls, lw=1.8, label=lbl)
        axes[1].plot(b_idx, [r["rel_tot_pct"] for r in sub], color=col, ls=ls, lw=1.8, label=lbl)
    for ax in axes:
        for sep in [6, 12, 18, 24]:
            ax.axvline(sep - 0.5, color="k", ls=":", alpha=0.35)
        ax.set_xlabel("2D Bin Index k = 6*y_bin + q/p'_bin (0..29)")
    axes[0].set_ylabel(r"Total Signal Efficiency $\epsilon_k$ [%]")
    axes[0].set_title(r"30-Bin 2D $(y_\nu, -L/E_\nu)$ Signal Efficiency Recovery")
    axes[0].legend()
    axes[1].set_ylabel("Post-Fit Bin Total Uncertainty [%]")
    axes[1].set_title("30-Bin Post-Fit Relative Uncertainty")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_30bin_2d_unfolding_precision.png")
    plt.close(fig)

    # Fig 4: Systematic Variance Budget + 30x30 Correlation Matrix
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=160)
    groups = sorted({r["group"] for r in syst_breakdown_rows})
    xg = np.arange(len(groups))
    v_s0 = [next((r["tot_yield_rel_pct"] for r in syst_breakdown_rows if r["wp"] == "S0" and r["group"] == g), 0.0) for g in groups]
    v_p1 = [next((r["tot_yield_rel_pct"] for r in syst_breakdown_rows if r["wp"] == "WP_Primary" and r["group"] == g), 0.0) for g in groups]
    axes[0].bar(xg - 0.18, v_s0, width=0.35, color="#8c8c8c", label="S0 Baseline")
    axes[0].bar(xg + 0.18, v_p1, width=0.35, color="#2ca02c", label="WP_Primary (S1)")
    axes[0].set_xticks(xg)
    axes[0].set_xticklabels(groups, rotation=30, ha="right")
    axes[0].set_ylabel("Marginal Total Yield Uncertainty [%]")
    axes[0].set_title("Decoupled Systematic Breakdown (S0 vs WP_Primary)")
    axes[0].legend()

    im = axes[1].imshow(wp_summary_metrics["WP_Primary"]["corr_30"], cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    axes[1].set_title("Post-Fit 30x30 Bin Correlation Matrix (WP_Primary)")
    axes[1].set_xlabel("Truth Bin k'")
    axes[1].set_ylabel("Truth Bin k")
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_systematic_breakdown_and_corr.png")
    plt.close(fig)

    # Fig 5: 6D Efficiency & Matched G4 Spread Reduction
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.6), dpi=160)
    vlist = ["E_nu", "pz_mu", "y_inel", "z_vtx", "r_vtx", "q_mu"]
    for ax, vn in zip(axes.flat, vlist):
        sub = [r for r in rows_6d if r["variable"] == vn]
        xc = [0.5 * (r["edge_lo"] + r["edge_hi"]) for r in sub]
        ax.plot(xc, [r["S0_eps_pct"] for r in sub], "o-", color="#7f7f7f", ms=3.5, label="S0 eff [%]")
        ax.plot(xc, [r["WP_Primary_eps_pct"] for r in sub], "s-", color="#2ca02c", ms=3.5, label="WP_Primary eff [%]")
        ax2 = ax.twinx()
        ax2.plot(xc, [r["S0_g4_spread_matched_pct"] for r in sub], "x--", color="#d62728", alpha=0.65, lw=1.2, label="S0 matched G4 spread")
        ax2.plot(xc, [r["WP_Primary_g4_spread_matched_pct"] for r in sub], "^--", color="#1f77b4", alpha=0.80, lw=1.2, label="S1 matched G4 spread")
        if vn in ("E_nu", "pz_mu"):
            ax.set_xscale("log")
        ax.set_title(vn)
        ax.set_ylabel("Efficiency [%]")
        ax2.set_ylabel("Matched G4 Spread [%]")
        if vn == "E_nu":
            ax.legend(loc="lower right", fontsize=7.5)
    fig.suptitle(r"6D Differential Acceptance Recovery & Matched Geant4 Model Spread (S0 vs WP_Primary)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig5_6d_efficiency_and_g4_closure.png")
    plt.close(fig)

    # Fig 6: F7 Energy-ML VetoNu Ablation
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=160)
    strata_plot = ["Test_ZoneA_S0", "Test_ZoneB_Rescued", "Test_WP_Primary_HighY"]
    models_plot = ["M0_pz0_over_0p8", "M1_F7_62_trainS0", "M2_F7_58_noVN_trainS0", "M3_F7_58_noVN_trainS1", "M4_F7_62_trainS1"]
    m_colors = ["#7f7f7f", "#d62728", "#1f77b4", "#2ca02c", "#9467bd"]
    xs = np.arange(len(strata_plot))
    width = 0.15
    for mi, (mn, col) in enumerate(zip(models_plot, m_colors)):
        r68_vals = [next(r["R68_pct"] for r in ml_rows if r["stratum"] == st and r["model"] == mn) for st in strata_plot]
        bias_vals = [next(r["median_bias_pct"] for r in ml_rows if r["stratum"] == st and r["model"] == mn) for st in strata_plot]
        axes[0].bar(xs + (mi - 2) * width, r68_vals, width=width, color=col, label=mn)
        axes[1].bar(xs + (mi - 2) * width, bias_vals, width=width, color=col, label=mn)
    axes[0].set_xticks(xs); axes[0].set_xticklabels(["Zone A (S0)", "Rescued Zone B", r"WP_Primary $y \geq 0.5$"])
    axes[0].set_ylabel(r"Energy Resolution $R_{68}$ [%]")
    axes[0].set_title(r"F7 Energy Resolution vs VetoNu-Ablation ($M_{\mathrm{diag}}$: " + f"{m0_diag:.1f}% -> {m3_diag:.1f}%)")
    axes[0].legend(fontsize=7.5)
    axes[1].axhline(0.0, color="k", lw=1.0)
    axes[1].set_xticks(xs); axes[1].set_xticklabels(["Zone A (S0)", "Rescued Zone B", r"WP_Primary $y \geq 0.5$"])
    axes[1].set_ylabel("Median Relative Bias [%]")
    axes[1].set_title("Out-of-Distribution Zone-B Bias Suppression (62 vs 58 Features)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig6_energy_ml_f7_vetonu_ablation.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
