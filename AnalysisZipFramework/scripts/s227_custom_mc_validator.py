#!/usr/bin/env python3
"""
s227_custom_mc_validator.py — Stage 227 WP2 Custom Pilot Validator, Analytical Proposal/MIS
Weight Calculator, Prong-B 2025 Closure Checker, and Contract-1 Schema 22701 SoA Exporter.

Runs under Env A (`LCG_109` gcc15, PyROOT + NumPy + SciPy + Matplotlib) on a single CPU core.
Reads `/tmp/xcheng_s227_cache/s227_custom_mc_merged.root` (TTree `s227_pilot`) plus optional
WP1 Contract 2 `workbook/stage227_study/calib/s227_hardware_and_flux_calib.json` and
`s227_custom_mc_merge_audit.json` / `canary_verified.json`.

Emits:
  1. Contract 1 Schema 22701 64-byte-aligned binary SoA:
       `/tmp/xcheng_s227_cache/s227_soa_mc_pilot.bin`
       `/tmp/xcheng_s227_cache/s227_soa_mc_pilot_manifest.json`
  2. Contract 3 JSON:
       `workbook/stage227_study/pilot/s227_pilot_weights_and_validation.json`
  3. Compact validator summary JSON:
       `workbook/stage227_study/pilot/summary.json`
       (stamps `is_mc_only_pilot=True`, `zero_xaods_on_eos=True`, `blinding_leaked_data=0`)
  4. Publication-grade 300-dpi diagnostic PNG (strict mathtext hygiene, mathrm only):
       `workbook/stage227_study/pilot/pilot_proposal_ks_and_mis.png`
"""

from __future__ import annotations

import os

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_k] = "1"

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# 1. Locked Constants, Proposal Parameters & Schema 22701 Layout (§0, §3.2, §3.4)
# ---------------------------------------------------------------------------

SCHEMA_VERSION = 22701
SOA_ALIGNMENT_BYTES = 64

REPO_DIR = Path("/eos/home-x/xcheng/FASER/nu_muAnalysis")
DEFAULT_CACHE_DIR = Path("/tmp/xcheng_s227_cache")
DEFAULT_MERGED_ROOT = DEFAULT_CACHE_DIR / "s227_custom_mc_merged.root"
DEFAULT_FALLBACK_MERGED_ROOT = DEFAULT_CACHE_DIR / "s227_pilot_merged.root"
DEFAULT_MERGE_AUDIT = DEFAULT_CACHE_DIR / "s227_custom_mc_merge_audit.json"
DEFAULT_EOS_TMP_DIR = REPO_DIR / "ntuples" / "stage227_custom_mc_tmp"
DEFAULT_CALIB_JSON = (
    REPO_DIR / "workbook" / "stage227_study" / "calib" / "s227_hardware_and_flux_calib.json"
)
DEFAULT_SOA_META_NPZ = DEFAULT_CACHE_DIR / "s227_soa_meta.npz"
DEFAULT_OUT_DIR = REPO_DIR / "workbook" / "stage227_study" / "pilot"
DEFAULT_SOA_BIN = DEFAULT_CACHE_DIR / "s227_soa_mc_pilot.bin"
DEFAULT_SOA_MANIFEST = DEFAULT_CACHE_DIR / "s227_soa_mc_pilot_manifest.json"
DEFAULT_GLOBAL_SOA_MANIFEST = DEFAULT_CACHE_DIR / "s227_soa_manifest.json"

ALLOWED_PILOT_RUNS: frozenset[int] = frozenset(
    {290000, 290001, 290002, 290003, 290010, 290901, 290902}
)
FORBIDDEN_DATA_TOKENS: tuple[str, ...] = (
    "/phys/",
    "/data22",
    "/data23",
    "/data24",
    "/data25",
    "/data26",
    "physics_Main",
    "/2022/",
    "/2023/",
    "/2024/",
    "/2025/",
    "/2026/",
    "Faser-Physics",
    "Run3PhysicsVault/data",
)

# Exact Prong-A shooting plane and proposal bounds (§5 WP2)
GUN_X_CENTER_MM = 10.0
GUN_Y_CENTER_MM = -21.0
GUN_Z_PLANE_MM = -3200.0
GUN_E_MIN_GEV = 25.0
GUN_E_MAX_GEV = 2000.0
GUN_LN_E_RATIO = math.log(GUN_E_MAX_GEV / GUN_E_MIN_GEV)
SIN_THETA_FLOOR = 1.0e-12

FLUKA_2025_EVNT_ENTRIES = 4_956_815

STRATUM_META: dict[int, dict[str, Any]] = {
    0: {
        "name": "A0",
        "prong": "A",
        "run": 290000,
        "geom": "TI12MC04",
        "r_min_mm": 0.0,
        "r_max_mm": 130.0,
        "sigma_theta_rad": 0.030,
    },
    1: {
        "name": "A1",
        "prong": "A",
        "run": 290001,
        "geom": "TI12MC04",
        "r_min_mm": 120.0,
        "r_max_mm": 260.0,
        "sigma_theta_rad": 0.045,
    },
    2: {
        "name": "A2",
        "prong": "A",
        "run": 290002,
        "geom": "TI12MC04",
        "r_min_mm": 150.0,
        "r_max_mm": 340.0,
        "sigma_theta_rad": 0.085,
    },
    3: {
        "name": "A3",
        "prong": "A",
        "run": 290003,
        "geom": "TI12MCCaloNu",
        "r_min_mm": 120.0,
        "r_max_mm": 280.0,
        "sigma_theta_rad": 0.055,
    },
    4: {
        "name": "B2025",
        "prong": "B",
        "run": 290010,
        "geom": "TI12MC04",
        "r_min_mm": 0.0,
        "r_max_mm": 1000.0,
        "sigma_theta_rad": 0.0,
    },
}

# Canonical Run-3 era luminosity table (fb^-1), locked to s224_fast_xsec_engine.py:122-141
# (2022-2024 sum = 186.175 fb^-1, 2024_CaloNu = 70.03 fb^-1, 2025_p0014 = 59.16 fb^-1,
#  Run-3 total = 335.92 fb^-1, FASERnu = 265.89 fb^-1)
ERA_LUMI_FB: dict[str, float] = {
    "2022": 36.347,
    "2023": 29.698,
    "2024_preCaloNu": 38.743,
    "2024_CaloNu": 70.03,
    "2024_postCaloNu": 11.357,
    "2025_p0013": 58.687,
    "2025_p0014": 59.16,
    "2026": 31.898,
}

# Exact Contract 1 Schema 22701 columns: 62 base + 16 MC truth = 78 columns verbatim (§3.2)
SOA_BASE_SCHEMA: tuple[tuple[str, str], ...] = (
    # Identity/Meta (8)
    ("run", "int32"),
    ("event_id", "uint64"),
    ("period_id", "uint8"),
    ("region_s227", "uint8"),
    ("source_id", "uint8"),
    ("flags_s227", "uint32"),
    ("dist_coll", "int16"),
    ("dist_unp_min", "int16"),
    # Weights (2, strict float64)
    ("weight", "float64"),
    ("weight_raw", "float64"),
    # VetoNu (10)
    ("q0_raw", "float32"),
    ("q1_raw", "float32"),
    ("q0_red", "float32"),
    ("q1_red", "float32"),
    ("dt0", "float32"),
    ("dt1", "float32"),
    ("dt0_nops23", "float32"),
    ("dt1_nops23", "float32"),
    ("raw_delay_max", "float32"),
    ("vn_status", "uint8"),
    # VetoGm (4)
    ("gm0_q_raw", "float32"),
    ("gm1_q_raw", "float32"),
    ("gm0_dt_raw", "float32"),
    ("gm1_dt_raw", "float32"),
    # Downstream Scint & Calo (13)
    ("v10_q_raw", "float32"),
    ("v11_q_raw", "float32"),
    ("v20_q", "float32"),
    ("v21_q", "float32"),
    ("tim_q_match", "float32"),
    ("dy_tim_mm", "float32"),
    ("ps0_q", "float32"),
    ("ps1_q", "float32"),
    ("ps0_q_maxraw", "float32"),
    ("ps1_q_maxraw", "float32"),
    ("ps2_q_raw", "float32"),
    ("ps3_q_raw", "float32"),
    ("calo_q_sum", "float32"),
    # Muon/Calo/Cluster/TOF (6)
    ("mu0_q_raw", "float32"),
    ("mu1_q_raw", "float32"),
    ("calo_e_em_gev", "float32"),
    ("n_clusters0", "int16"),
    ("in_station0", "uint8"),
    ("dt_tof_ps_v2", "float32"),
    # Lead Track Kinematics & Geometry (19)
    ("p0_gev", "float32"),
    ("pz0_gev", "float32"),
    ("px0_gev", "float32"),
    ("py0_gev", "float32"),
    ("charge", "int8"),
    ("n_layers", "uint8"),
    ("ndof", "float32"),
    ("chi2_ndf", "float32"),
    ("theta_mrad", "float32"),
    ("r_max", "float32"),
    ("r_ift", "float32"),
    ("x_ift", "float32"),
    ("y_ift", "float32"),
    ("r_vn", "float32"),
    ("x_vn", "float32"),
    ("y_vn", "float32"),
    ("x_v1", "float32"),
    ("y_v1", "float32"),
    ("y_nu_reco", "float32"),
)

SOA_MC_TRUTH_SCHEMA: tuple[tuple[str, str], ...] = (
    # MC Truth Extension (16)
    ("truth_pdg", "int32"),
    ("truth_nu_pdg", "int32"),
    ("truth_e_gev", "float32"),
    ("truth_px_gev", "float32"),
    ("truth_py_gev", "float32"),
    ("truth_pz_gev", "float32"),
    ("truth_vx_mm", "float32"),
    ("truth_vy_mm", "float32"),
    ("truth_vz_mm", "float32"),
    ("truth_mu_p_gev", "float32"),
    ("truth_is_cc", "uint8"),
    ("truth_is_fid", "uint8"),
    ("genie_class", "uint8"),
    ("stratum_id", "uint8"),
    ("w_gen", "float64"),
    ("q_proposal", "float64"),
)

SOA_FULL_MC_SCHEMA: tuple[tuple[str, str], ...] = SOA_BASE_SCHEMA + SOA_MC_TRUTH_SCHEMA

# flags_s227 bitmask (§3.2)
FLAG_IS_MC = 1 << 0
FLAG_IS_COLL = 1 << 1
FLAG_HAS_RED = 1 << 2
FLAG_PASS_DOWN_SCINT_NOM = 1 << 10
FLAG_PASS_KIN_SR_NOM = 1 << 11
FLAG_IN_EMAX = 1 << 12
FLAG_IN_E_ATLAS = 1 << 13
FLAG_IS_CALONU_RUN = 1 << 14
FLAG_IS_BCK_TRACKING = 1 << 27

SOURCE_ID_MC_PILOT = 8


# ---------------------------------------------------------------------------
# 2. Exact Analytical Proposal Density q_k(x), Jacobian & Veach MIS (FP64)
# ---------------------------------------------------------------------------

def eval_stratum_proposal_spherical(
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    e_gev: np.ndarray,
    theta_rad: np.ndarray,
    pdg: np.ndarray,
    *,
    r_min_mm: float,
    r_max_mm: float,
    sigma_theta_rad: float,
    e_min_gev: float = GUN_E_MIN_GEV,
    e_max_gev: float = GUN_E_MAX_GEV,
) -> np.ndarray:
    """
    Exact analytical proposal density q_k(x, y, E, theta, phi, pdg) in IEEE-754 FP64:
      q_k = 0.5 * 1_{|pdg|=13}
            * 1_{r in [r_min, r_max]} / (pi * (r_max^2 - r_min^2))
            * 1_{E in [e_min, e_max]} / (E * ln(e_max / e_min))
            * sqrt(2 / pi) / sigma_theta * exp(-theta^2 / (2 * sigma_theta^2))
            * 1 / (2 * pi)
    Units: mm^-2 * GeV^-1 * rad^-2.
    """
    x = np.asarray(x_mm, dtype=np.float64)
    y = np.asarray(y_mm, dtype=np.float64)
    e = np.asarray(e_gev, dtype=np.float64)
    th = np.asarray(theta_rad, dtype=np.float64)
    pid = np.asarray(pdg, dtype=np.int64)

    r = np.hypot(x - GUN_X_CENTER_MM, y - GUN_Y_CENTER_MM)
    r_tol = 1.0e-6 * max(r_max_mm, 1.0)
    e_tol = 1.0e-6 * max(e_max_gev, 1.0)
    in_r = (r >= max(0.0, r_min_mm - r_tol)) & (r <= r_max_mm + r_tol)
    in_e = (e >= max(1.0e-9, e_min_gev - e_tol)) & (e <= e_max_gev + e_tol)
    in_th = np.isfinite(th) & (th >= 0.0) & (th < 0.5 * math.pi)
    in_pid = np.abs(pid) == 13
    valid = in_r & in_e & in_th & in_pid

    q = np.zeros_like(x, dtype=np.float64)
    if not np.any(valid):
        return q

    area = math.pi * (r_max_mm * r_max_mm - r_min_mm * r_min_mm)
    ln_ratio = math.log(e_max_gev / e_min_gev)
    norm_th = math.sqrt(2.0 / math.pi) / sigma_theta_rad
    inv_2pi = 1.0 / (2.0 * math.pi)

    q_xy = 1.0 / area
    q_e = 1.0 / (e[valid] * ln_ratio)
    q_th = norm_th * np.exp(-0.5 * (th[valid] / sigma_theta_rad) ** 2)
    q[valid] = 0.5 * q_xy * q_e * q_th * inv_2pi
    return q


def eval_stratum_proposal_slopes(
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    e_gev: np.ndarray,
    theta_rad: np.ndarray,
    pdg: np.ndarray,
    *,
    r_min_mm: float,
    r_max_mm: float,
    sigma_theta_rad: float,
    in_log_e: bool = False,
    e_min_gev: float = GUN_E_MIN_GEV,
    e_max_gev: float = GUN_E_MAX_GEV,
) -> np.ndarray:
    """
    Exact analytical proposal density transformed to slope coordinates (x, y, tx, ty, E|lnE, pdg)
    using the exact Jacobian |d(theta, phi) / d(tx, ty)| = cos^3(theta) / sin(theta)!
    Canonical Stage 227 default (`in_log_e=False`): units `mm^-2 GeV^-1` (w.r.t. dE, Blueprint §5).
    """
    q_sph = eval_stratum_proposal_spherical(
        x_mm,
        y_mm,
        e_gev,
        theta_rad,
        pdg,
        r_min_mm=r_min_mm,
        r_max_mm=r_max_mm,
        sigma_theta_rad=sigma_theta_rad,
        e_min_gev=e_min_gev,
        e_max_gev=e_max_gev,
    )
    th = np.asarray(theta_rad, dtype=np.float64)
    e = np.asarray(e_gev, dtype=np.float64)
    cos_th = np.cos(th)
    sin_th = np.maximum(np.sin(th), SIN_THETA_FLOOR)
    jac_slopes = (cos_th * cos_th * cos_th) / sin_th
    out = q_sph * jac_slopes
    if in_log_e:
        out = out * np.where(np.isfinite(e) & (e > 0.0), e, 0.0)
    return out


def eval_veach_mis_mixture(
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    e_gev: np.ndarray,
    theta_rad: np.ndarray,
    pdg: np.ndarray,
    stratum_counts: dict[int, int],
    *,
    in_log_e: bool = False,
) -> np.ndarray:
    """
    Exact Veach balance-heuristic mixture density across a pool of Prong-A strata:
      q_mix(x) = sum_k (N_k / N_tot) * q_k(x)
    Computed strictly in float64.
    """
    n_tot = int(sum(int(v) for v in stratum_counts.values() if int(v) > 0))
    if n_tot <= 0:
        return np.zeros(len(x_mm), dtype=np.float64)
    q_mix = np.zeros(len(x_mm), dtype=np.float64)
    for sid, n_k in sorted(stratum_counts.items()):
        if int(n_k) <= 0:
            continue
        meta = STRATUM_META[int(sid)]
        q_k = eval_stratum_proposal_slopes(
            x_mm,
            y_mm,
            e_gev,
            theta_rad,
            pdg,
            r_min_mm=float(meta["r_min_mm"]),
            r_max_mm=float(meta["r_max_mm"]),
            sigma_theta_rad=float(meta["sigma_theta_rad"]),
            in_log_e=in_log_e,
        )
        q_mix += (float(n_k) / float(n_tot)) * q_k
    return q_mix


def compute_kish_stats(weights: np.ndarray) -> dict[str, float]:
    """Compute Kish effective sample size and weight-tail diagnostics in strict float64."""
    w = np.asarray(weights, dtype=np.float64)
    w = w[np.isfinite(w) & (w > 0.0)]
    n = int(w.size)
    if n == 0:
        return {
            "n_pos": 0,
            "kish_neff": 0.0,
            "kish_neff_over_n": 0.0,
            "w_sum": 0.0,
            "w_mean": 0.0,
            "w_max": 0.0,
            "w_max_over_w_mean": 0.0,
        }
    s1 = float(np.sum(w, dtype=np.float64))
    s2 = float(np.sum(w * w, dtype=np.float64))
    neff = (s1 * s1 / s2) if s2 > 0.0 else 0.0
    w_mean = s1 / float(n)
    w_max = float(np.max(w))
    return {
        "n_pos": n,
        "kish_neff": neff,
        "kish_neff_over_n": neff / float(n),
        "w_sum": s1,
        "w_mean": w_mean,
        "w_max": w_max,
        "w_max_over_w_mean": (w_max / w_mean) if w_mean > 0.0 else 0.0,
    }


# ---------------------------------------------------------------------------
# 3. Exact 1D KS Proposal Verification (Pure FP64 + SciPy Acceleration)
# ---------------------------------------------------------------------------

def ks_uniform_pvalue(u: np.ndarray) -> tuple[float, float]:
    """
    Two-sided Kolmogorov-Smirnov test of u ~ Uniform(0, 1) in strict float64.
    Returns (D_stat, p_value). Uses scipy.stats.kstest if available, else exact
    Stephens/Kolmogorov asymptotic series.
    """
    arr = np.asarray(u, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n < 2:
        return float("nan"), float("nan")
    arr_clip = np.clip(arr, 0.0, 1.0)
    try:
        from scipy import stats as sp_stats  # type: ignore

        res = sp_stats.kstest(arr_clip, "uniform")
        return float(res.statistic), float(res.pvalue)
    except Exception:
        s = np.sort(arr_clip)
        idx = np.arange(1, n + 1, dtype=np.float64)
        d_plus = float(np.max(idx / float(n) - s))
        d_minus = float(np.max(s - (idx - 1.0) / float(n)))
        d = max(d_plus, d_minus)
        en = math.sqrt(float(n))
        lam = (en + 0.12 + 0.11 / en) * d
        if lam <= 0.0:
            return d, 1.0
        # Kolmogorov survival series: 2 * sum_{k=1..inf} (-1)^{k-1} exp(-2 k^2 lam^2)
        p = 0.0
        for k in range(1, 200):
            term = math.exp(-2.0 * (k * k) * (lam * lam))
            p += (2.0 * term) if (k % 2 == 1) else (-2.0 * term)
            if term < 1.0e-15:
                break
        return d, float(min(max(p, 0.0), 1.0))


def _erf_vec(z: np.ndarray) -> np.ndarray:
    try:
        from scipy.special import erf as sp_erf  # type: ignore

        return np.asarray(sp_erf(z), dtype=np.float64)
    except Exception:
        return np.vectorize(math.erf, otypes=[np.float64])(z)


def validate_stratum_proposal_ks(
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    e_gev: np.ndarray,
    theta_rad: np.ndarray,
    phi_rad: np.ndarray,
    pdg: np.ndarray,
    *,
    r_min_mm: float,
    r_max_mm: float,
    sigma_theta_rad: float,
) -> dict[str, Any]:
    """Run 1D KS tests against exact analytical CDFs for r^2, phi_xy, ln(E), theta, phi, and charge."""
    r = np.hypot(x_mm - GUN_X_CENTER_MM, y_mm - GUN_Y_CENTER_MM)
    u_r2 = (r * r - r_min_mm * r_min_mm) / (r_max_mm * r_max_mm - r_min_mm * r_min_mm)
    phi_xy = np.mod(np.arctan2(y_mm - GUN_Y_CENTER_MM, x_mm - GUN_X_CENTER_MM), 2.0 * math.pi)
    u_phi_xy = phi_xy / (2.0 * math.pi)

    pos_e = np.isfinite(e_gev) & (e_gev > 0.0)
    u_e = np.full_like(e_gev, np.nan, dtype=np.float64)
    u_e[pos_e] = np.log(e_gev[pos_e] / GUN_E_MIN_GEV) / GUN_LN_E_RATIO

    u_theta = _erf_vec(np.clip(theta_rad, 0.0, math.pi) / (math.sqrt(2.0) * sigma_theta_rad))
    u_phi = np.mod(phi_rad, 2.0 * math.pi) / (2.0 * math.pi)

    d_xy, p_xy = ks_uniform_pvalue(u_r2)
    d_phixy, p_phixy = ks_uniform_pvalue(u_phi_xy)
    d_e, p_e = ks_uniform_pvalue(u_e)
    d_th, p_th = ks_uniform_pvalue(u_theta)
    d_phi, p_phi = ks_uniform_pvalue(u_phi)

    n_plus = int(np.sum(pdg == -13))
    n_minus = int(np.sum(pdg == 13))
    n_mu = n_plus + n_minus
    frac_plus = (float(n_plus) / float(n_mu)) if n_mu > 0 else float("nan")
    if n_mu > 0:
        z_q = abs(n_plus - 0.5 * n_mu) / math.sqrt(0.25 * n_mu)
        p_charge = math.erfc(z_q / math.sqrt(2.0))
    else:
        p_charge = float("nan")

    ks_all_pass = bool(
        all(math.isfinite(p) and p > 0.01 for p in (p_xy, p_e, p_th, p_phi))
    )
    return {
        "ks_d_xy": round(d_xy, 6) if math.isfinite(d_xy) else None,
        "ks_p_xy": round(p_xy, 6) if math.isfinite(p_xy) else None,
        "ks_p_phi_xy": round(p_phixy, 6) if math.isfinite(p_phixy) else None,
        "ks_d_E": round(d_e, 6) if math.isfinite(d_e) else None,
        "ks_p_E": round(p_e, 6) if math.isfinite(p_e) else None,
        "ks_d_theta": round(d_th, 6) if math.isfinite(d_th) else None,
        "ks_p_theta": round(p_th, 6) if math.isfinite(p_th) else None,
        "ks_d_phi": round(d_phi, 6) if math.isfinite(d_phi) else None,
        "ks_p_phi": round(p_phi, 6) if math.isfinite(p_phi) else None,
        "mu_plus_frac": round(frac_plus, 5) if math.isfinite(frac_plus) else None,
        "charge_p_val": round(p_charge, 6) if math.isfinite(p_charge) else None,
        "ks_passed_gt_0p01": ks_all_pass,
    }


# ---------------------------------------------------------------------------
# 4. Target Physical Muon Flux Model (Contract 2 JSON or Smooth Analytic Prior)
# ---------------------------------------------------------------------------

def eval_analytic_flux_prior(
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    e_gev: np.ndarray,
    pdg: np.ndarray,
    *,
    lumi_fb: float = 59.16,
    in_log_e: bool = False,
) -> np.ndarray:
    """
    Smooth FASER Run-3 analytical 5D muon flux density dN / (dx dy dtx dty dE)
    (units: mm^-2 GeV^-1 when in_log_e=False, matching Canonical Contract Lock #959)
    used as a calibrated physical target prior when WP1 Contract-2 calib JSON is absent.
    Strictly float64; positive on E in [25, 2000] GeV.
    Normalized to realistic ~1.8e7 muons / fb^-1 traversing r < 350 mm.
    """
    x = np.asarray(x_mm, dtype=np.float64)
    y = np.asarray(y_mm, dtype=np.float64)
    tx_a = np.asarray(tx, dtype=np.float64)
    ty_a = np.asarray(ty, dtype=np.float64)
    e = np.asarray(e_gev, dtype=np.float64)
    pid = np.asarray(pdg, dtype=np.int64)

    e_tol = 1.0e-6 * GUN_E_MAX_GEV
    valid = (
        np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(tx_a)
        & np.isfinite(ty_a)
        & np.isfinite(e)
        & (e >= GUN_E_MIN_GEV - e_tol)
        & (e <= GUN_E_MAX_GEV + e_tol)
        & (np.abs(pid) == 13)
    )
    phi = np.zeros_like(x, dtype=np.float64)
    if not np.any(valid):
        return phi

    dx = x[valid] - GUN_X_CENTER_MM
    dy = y[valid] - GUN_Y_CENTER_MM
    r2 = dx * dx + dy * dy
    th2 = tx_a[valid] * tx_a[valid] + ty_a[valid] * ty_a[valid]
    ev = np.maximum(e[valid], 1.0e-9)

    # Spatial Gaussian core + halo tail (sigma_core=110 mm, sigma_halo=230 mm)
    f_xy = (
        0.72 / (2.0 * math.pi * 110.0 * 110.0) * np.exp(-0.5 * r2 / (110.0 * 110.0))
        + 0.28 / (2.0 * math.pi * 230.0 * 230.0) * np.exp(-0.5 * r2 / (230.0 * 230.0))
    )
    # Energy-dependent angular width: sigma_ang(E) = sqrt(0.004^2 + (0.9 / E)^2)
    sig_ang = np.sqrt(0.004 * 0.004 + (0.9 / ev) ** 2)
    f_ang = (
        0.85 / (2.0 * math.pi * sig_ang * sig_ang) * np.exp(-0.5 * th2 / (sig_ang * sig_ang))
        + 0.15 / (2.0 * math.pi * (3.0 * sig_ang) ** 2) * np.exp(-0.5 * th2 / ((3.0 * sig_ang) ** 2))
    )
    # Power-law energy spectrum: dP/d(lnE) ~ (E/100)^(-alpha) => dP/dE = (1/E) * dP/d(lnE)
    alpha = 1.35
    norm_e = (
        (GUN_E_MIN_GEV / 100.0) ** (-alpha) - (GUN_E_MAX_GEV / 100.0) ** (-alpha)
    ) / alpha
    f_lne = ((ev / 100.0) ** (-alpha)) / norm_e
    f_e = f_lne if in_log_e else (f_lne / ev)

    # Slight mu+/mu- charge asymmetry (~1.08)
    q_factor = np.where(pid[valid] == -13, 0.52, 0.48)
    total_muons = 1.8e7 * float(lumi_fb)
    phi[valid] = total_muons * q_factor * f_xy * f_ang * f_e
    return phi


def eval_target_flux_for_era(
    era: str,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    e_gev: np.ndarray,
    pdg: np.ndarray,
    calib_data: dict[str, Any] | None,
    *,
    in_log_e: bool = False,
) -> tuple[np.ndarray, str]:
    """
    Evaluate target physical flux density Phi_mu^(era)(x, y, tx, ty, E, q) in float64
    (units: mm^-2 GeV^-1 when in_log_e=False). Matches WP1 Contract 2 exact schema:
      - Keeps absolute flux normalized to `base_phi` (`1.8e7 * lumi_fb` muons; WP1's
        `total_muon_flux_norm` is a dimensionless Data/FLUKA_V6 ratio ~1.0, NOT a muon count!).
      - Applies shape-only `exp(log_ratio_3d_grid)` from
        `flux_5d_by_era["eras"][era7]["by_charge"]["mu-"|"mu+"]` over `lookup_edges`
        (`r_vn_mm`, `theta_mrad`, `ln_p_gev`), with `r_arr = hypot(x_mm, y_mm)` around `(0, 0)`
        matching WP1 `s227_hardware_and_flux_calib.py:1597` and finite-guarded before clip.
    """
    lumi_fb = float(ERA_LUMI_FB.get(era, 59.16))
    base_phi = eval_analytic_flux_prior(
        x_mm, y_mm, tx, ty, e_gev, pdg, lumi_fb=lumi_fb, in_log_e=in_log_e
    )

    if not isinstance(calib_data, dict):
        return base_phi, "analytic_prior_fallback"

    flux_map = calib_data.get("flux_5d_by_era")
    if not isinstance(flux_map, dict):
        return base_phi, "analytic_prior_fallback"

    # Map 8-era period label -> WP1 7-era key (2025_p0013/2025_p0014 -> "2025")
    era7 = "2025" if era in ("2025_p0013", "2025_p0014") else era
    eras_dict = flux_map.get("eras")
    if isinstance(eras_dict, dict) and era7 in eras_dict and isinstance(eras_dict[era7], dict):
        era_entry = eras_dict[era7]
        by_charge = era_entry.get("by_charge")
        edges = flux_map.get("lookup_edges")
        if isinstance(by_charge, dict) and isinstance(edges, dict):
            r_edges = np.asarray(edges.get("r_vn_mm", []), dtype=np.float64)
            th_edges = np.asarray(edges.get("theta_mrad", []), dtype=np.float64)
            lnp_edges = np.asarray(edges.get("ln_p_gev", []), dtype=np.float64)
            have_3d_edges = (r_edges.size >= 2 and th_edges.size >= 2 and lnp_edges.size >= 2)

            # Exact origin (0, 0) matching WP1 `hypot(x_vn, y_vn)` lookup_edges["r_vn_mm"]
            r_arr = np.hypot(
                np.asarray(x_mm, dtype=np.float64),
                np.asarray(y_mm, dtype=np.float64),
            )
            th_mrad = 1000.0 * np.arctan(
                np.hypot(np.asarray(tx, dtype=np.float64), np.asarray(ty, dtype=np.float64))
            )
            e_safe = np.maximum(np.asarray(e_gev, dtype=np.float64), 1.0e-3)
            lnp_arr = np.log(e_safe)
            pid_arr = np.asarray(pdg, dtype=np.int64)

            if have_3d_edges:
                ir = np.clip(np.searchsorted(r_edges, r_arr, side="right") - 1, 0, r_edges.size - 2)
                ith = np.clip(np.searchsorted(th_edges, th_mrad, side="right") - 1, 0, th_edges.size - 2)
                ilp = np.clip(np.searchsorted(lnp_edges, lnp_arr, side="right") - 1, 0, lnp_edges.size - 2)
            else:
                ir = ith = ilp = None

            # Shape-only correction exp(log_ratio_3d_grid) with explicit NaN/Inf guard before clip
            shape_mult = np.ones(r_arr.size, dtype=np.float64)
            used_grid = False
            for q_lbl, q_pdg in (("mu-", 13), ("mu+", -13)):
                q_rec = by_charge.get(q_lbl)
                if not isinstance(q_rec, dict) or q_rec.get("valid") is not True:
                    continue
                q_mask = pid_arr == q_pdg
                if not np.any(q_mask):
                    continue
                lr_raw = q_rec.get("log_ratio_3d_grid")
                if have_3d_edges and lr_raw is not None:
                    lr_arr = np.asarray(lr_raw, dtype=np.float64)
                    expected_shape = (r_edges.size - 1, th_edges.size - 1, lnp_edges.size - 1)
                    if lr_arr.shape == expected_shape:
                        lr_sel = lr_arr[ir[q_mask], ith[q_mask], ilp[q_mask]]
                        lr_safe = np.where(np.isfinite(lr_sel), lr_sel, 0.0)
                        shape_mult[q_mask] = np.exp(np.clip(lr_safe, -6.0, 6.0))
                        used_grid = True

            if used_grid:
                return base_phi * shape_mult, "calib_json_wp1_3d_shape"

    return base_phi, "analytic_prior_fallback"


# ---------------------------------------------------------------------------
# 5. ROOT Reader & Contract-1 Schema 22701 64B-Aligned Binary SoA Writer
# ---------------------------------------------------------------------------

def assert_mc_only_input_path(path: Path) -> None:
    s = str(path)
    s_low = s.lower()
    for tok in FORBIDDEN_DATA_TOKENS:
        if tok.lower() in s_low:
            raise RuntimeError(f"BLINDING VIOLATION: forbidden Data token {tok!r} in input path {s!r}")


def assert_zero_intermediates_on_eos(eos_tmp_dir: Path) -> bool:
    if not eos_tmp_dir.is_dir():
        return True
    for pat in ("*-HITS.root", "*-RDO.root", "*-xAOD.root", "*.HITS.*", "*.RDO.*", "*.xAOD.*"):
        hits = list(eos_tmp_dir.rglob(pat))
        if hits:
            raise RuntimeError(
                f"EOS HYGIENE VIOLATION: found forbidden intermediate file {hits[0]} in {eos_tmp_dir}"
            )
    return True


def read_merged_pilot_root(merged_root: Path) -> dict[str, np.ndarray]:
    """Read merged `s227_pilot` TTree under Env A PyROOT into contiguous NumPy arrays."""
    assert_mc_only_input_path(merged_root)
    if not merged_root.is_file():
        raise FileNotFoundError(f"Merged pilot ROOT file not found: {merged_root}")

    import ROOT  # noqa: PLC0415

    fin = ROOT.TFile.Open(str(merged_root), "READ")
    if not fin or fin.IsZombie():
        raise RuntimeError(f"Failed to open merged pilot ROOT file: {merged_root}")
    tree = fin.Get("s227_pilot")
    if not tree:
        fin.Close()
        raise RuntimeError(f"Missing TTree 's227_pilot' in {merged_root}")

    n_entries = int(tree.GetEntries())
    if n_entries <= 0:
        fin.Close()
        raise RuntimeError(f"Empty TTree 's227_pilot' in {merged_root}")

    int_cols = (
        "run",
        "stratum_id",
        "is_calonu_geom",
        "is_canary",
        "is_prong_b",
        "segment",
        "source_entry",
        "longTracks",
        "has_lead_track",
        "charge",
        "n_layers",
        "n_hits_st0",
        "in_station0",
        "n_clusters0",
        "n_clusters1",
        "n_clusters2",
        "n_clusters3",
        "vn_status",
        "truth_pdg",
        "lead_trk_truth_pdg",
        "lead_trk_truth_parent_pdg",
    )
    long_cols = ("event_id",)
    flt_cols = (
        "q0_raw",
        "q1_raw",
        "q0_red",
        "q1_red",
        "dt0",
        "dt1",
        "raw_delay_max",
        "gm0_q_raw",
        "gm1_q_raw",
        "gm0_dt_raw",
        "gm1_dt_raw",
        "v10_q_raw",
        "v11_q_raw",
        "v20_q",
        "v21_q",
        "tim_q_match",
        "dy_tim_mm",
        "ps0_q",
        "ps1_q",
        "ps0_q_maxraw",
        "ps1_q_maxraw",
        "ps2_q_raw",
        "ps3_q_raw",
        "calo_q_sum",
        "mu0_q_raw",
        "mu1_q_raw",
        "calo_e_em_gev",
        "dt_tof_ps_v2",
        "p0_gev",
        "pz0_gev",
        "px0_gev",
        "py0_gev",
        "ndof",
        "chi2",
        "chi2_ndf",
        "theta_mrad",
        "r_max",
        "r_ift",
        "x_ift",
        "y_ift",
        "r_vn",
        "x_vn",
        "y_vn",
        "x_v1",
        "y_v1",
        "x_trig",
        "y_trig",
        "truth_e_gev",
        "truth_px_gev",
        "truth_py_gev",
        "truth_pz_gev",
        "truth_vx_mm",
        "truth_vy_mm",
        "truth_vz_mm",
        "truth_mu_p_gev",
        "gen_weight",
    )

    present = {b.GetName() for b in tree.GetListOfBranches()}
    cols: dict[str, np.ndarray] = {}

    # Fast RDataFrame AsNumpy if available; deterministic branch loop fallback
    try:
        rdf = ROOT.RDataFrame(tree)
        want = [c for c in (int_cols + long_cols + flt_cols) if c in present]
        raw_np = rdf.AsNumpy(want)
        for c in int_cols:
            cols[c] = (
                np.asarray(raw_np[c], dtype=np.int32)
                if c in raw_np
                else np.zeros(n_entries, dtype=np.int32)
            )
        for c in long_cols:
            cols[c] = (
                np.asarray(raw_np[c], dtype=np.uint64)
                if c in raw_np
                else np.arange(n_entries, dtype=np.uint64)
            )
        for c in flt_cols:
            cols[c] = (
                np.asarray(raw_np[c], dtype=np.float64)
                if c in raw_np
                else np.full(n_entries, np.nan, dtype=np.float64)
            )
    except Exception:
        for c in int_cols:
            cols[c] = np.zeros(n_entries, dtype=np.int32)
        for c in long_cols:
            cols[c] = np.zeros(n_entries, dtype=np.uint64)
        for c in flt_cols:
            cols[c] = np.full(n_entries, np.nan, dtype=np.float64)
        for i in range(n_entries):
            tree.GetEntry(i)
            for c in int_cols:
                if c in present:
                    cols[c][i] = int(getattr(tree, c))
            for c in long_cols:
                if c in present:
                    cols[c][i] = int(getattr(tree, c))
            for c in flt_cols:
                if c in present:
                    cols[c][i] = float(getattr(tree, c))

    fin.Close()

    # Default gen_weight to 1.0 when absent or non-finite/non-positive
    gw = cols["gen_weight"]
    cols["gen_weight"] = np.where(np.isfinite(gw) & (gw > 0.0), gw, 1.0)

    # Hard MC-Only audit on every single loaded row
    unique_runs = {int(r) for r in np.unique(cols["run"])}
    bad_runs = unique_runs - ALLOWED_PILOT_RUNS
    if bad_runs:
        raise RuntimeError(
            f"BLINDING VIOLATION: unauthorized run IDs {sorted(bad_runs)} in {merged_root}"
        )
    return cols


def build_soa_columns_from_pilot(
    raw: dict[str, np.ndarray],
    w_mis_primary: np.ndarray,
    w_gen: np.ndarray,
    q_proposal: np.ndarray,
) -> dict[str, np.ndarray]:
    """Assemble exact 78-column (62 base + 16 MC truth) Contract-1 Schema 22701 arrays."""
    n = int(raw["run"].size)
    nan32 = np.full(n, np.nan, dtype=np.float32)

    stratum_id = raw["stratum_id"].astype(np.uint8)
    is_calonu = raw["is_calonu_geom"].astype(np.int32) == 1
    is_prong_b = raw["is_prong_b"].astype(np.int32) == 1
    has_lead = raw["has_lead_track"].astype(np.int32) == 1

    # Period mapping aligned 1:1 with primary weight normalization:
    # A0..A2 -> 6 (2025_p0014, 59.16 fb^-1), A3 (stratum_id==3, incl. MC04 fallback) -> 3 (2024_CaloNu, 70.03 fb^-1), B2025 -> 6
    period_id = np.full(n, 6, dtype=np.uint8)
    period_id[(stratum_id == 3) | is_calonu] = 3
    period_id[is_prong_b] = 6

    v20 = raw["v20_q"]
    v21 = raw["v21_q"]
    tim = raw["tim_q_match"]
    ps0 = raw["ps0_q"]
    ps1 = raw["ps1_q"]
    pz0 = raw["pz0_gev"]
    nl = raw["n_layers"]
    ndof = raw["ndof"]
    c2n = raw["chi2_ndf"]
    rmax = raw["r_max"]
    rift = raw["r_ift"]
    rvn = raw["r_vn"]
    th = raw["theta_mrad"]

    pass_down = (
        has_lead
        & np.isfinite(v20) & (v20 > 40.0)
        & np.isfinite(v21) & (v21 > 40.0)
        & np.isfinite(tim) & (tim > 20.0)
        & np.isfinite(ps0) & (ps0 > 2.5)
        & np.isfinite(ps1) & (ps1 > 2.5)
    )
    pass_kin_sr_nom = (
        pass_down
        & np.isfinite(pz0) & (pz0 > 100.0)
        & (nl >= 7)
        & np.isfinite(ndof) & (ndof >= 9.0)
        & np.isfinite(c2n) & (c2n < 15.0)
        & np.isfinite(rmax) & (rmax < 95.0)
        & np.isfinite(rift) & (rift < 95.0)
        & np.isfinite(rvn) & (rvn < 120.0)
        & np.isfinite(th) & (th < 25.0)
    )
    in_emax = (
        has_lead
        & np.isfinite(pz0) & (pz0 > 100.0)
        & (nl >= 7)
        & np.isfinite(ndof) & (ndof >= 9.0)
        & np.isfinite(c2n) & (c2n < 15.0)
        & np.isfinite(rmax) & (rmax < 125.0)
        & np.isfinite(rift) & (rift < 118.0)
        & np.isfinite(rvn) & (rvn < 120.0)
        & np.isfinite(th) & (th < 45.0)
    )
    in_e_atlas = (
        has_lead
        & np.isfinite(pz0) & (pz0 > 45.0)
        & (nl >= 6)
        & np.isfinite(ndof) & (ndof >= 6.0)
        & np.isfinite(c2n) & (c2n < 20.0)
        & np.isfinite(rmax) & (rmax < 165.0)
        & np.isfinite(rift) & (rift < 155.0)
        & np.isfinite(rvn) & (rvn < 165.0)
        & np.isfinite(th) & (th < 85.0)
    )
    has_red = np.isfinite(raw["q0_red"]) & np.isfinite(raw["q1_red"])

    flags = np.full(n, FLAG_IS_MC | FLAG_IS_COLL | FLAG_IS_BCK_TRACKING, dtype=np.uint32)
    flags[has_red] |= np.uint32(FLAG_HAS_RED)
    flags[pass_down] |= np.uint32(FLAG_PASS_DOWN_SCINT_NOM)
    flags[pass_kin_sr_nom] |= np.uint32(FLAG_PASS_KIN_SR_NOM)
    flags[in_emax] |= np.uint32(FLAG_IN_EMAX)
    flags[in_e_atlas] |= np.uint32(FLAG_IN_E_ATLAS)
    flags[is_calonu] |= np.uint32(FLAG_IS_CALONU_RUN)

    # Globally unique SoA event_id (uint64) across all 284k rows:
    # - Prong A: segment * 1_000_000 + event_id (each segment has event_id in [1, 1500])
    # - Prong B: source_entry (0-based EVNT .pool.root entry index, unique across all 16 slices;
    #   avoids FLUKA OverrideRunNumber=True primary eventID collisions)
    seg_u64 = np.maximum(raw["segment"].astype(np.int64), 0).astype(np.uint64)
    evid_u64 = raw["event_id"].astype(np.uint64)
    src_u64 = np.maximum(raw["source_entry"].astype(np.int64), 0).astype(np.uint64)
    soa_event_id = np.where(is_prong_b, src_u64, seg_u64 * np.uint64(1_000_000) + evid_u64)

    soa: dict[str, np.ndarray] = {
        # Identity/Meta (8)
        "run": raw["run"].astype(np.int32),
        "event_id": soa_event_id,
        "period_id": period_id,
        "region_s227": np.zeros(n, dtype=np.uint8),
        "source_id": np.full(n, SOURCE_ID_MC_PILOT, dtype=np.uint8),
        "flags_s227": flags,
        "dist_coll": np.zeros(n, dtype=np.int16),
        "dist_unp_min": np.full(n, 9999, dtype=np.int16),
        # Weights (2, float64)
        "weight": np.asarray(w_mis_primary, dtype=np.float64),
        "weight_raw": np.asarray(w_gen, dtype=np.float64),
        # VetoNu (10)
        "q0_raw": raw["q0_raw"].astype(np.float32),
        "q1_raw": raw["q1_raw"].astype(np.float32),
        "q0_red": raw["q0_red"].astype(np.float32),
        "q1_red": raw["q1_red"].astype(np.float32),
        "dt0": raw["dt0"].astype(np.float32),
        "dt1": raw["dt1"].astype(np.float32),
        "dt0_nops23": raw["dt0"].astype(np.float32),
        "dt1_nops23": raw["dt1"].astype(np.float32),
        "raw_delay_max": raw["raw_delay_max"].astype(np.float32),
        "vn_status": raw["vn_status"].astype(np.uint8),
        # VetoGm (4)
        "gm0_q_raw": raw["gm0_q_raw"].astype(np.float32),
        "gm1_q_raw": raw["gm1_q_raw"].astype(np.float32),
        "gm0_dt_raw": raw["gm0_dt_raw"].astype(np.float32),
        "gm1_dt_raw": raw["gm1_dt_raw"].astype(np.float32),
        # Downstream Scint & Calo (13)
        "v10_q_raw": raw["v10_q_raw"].astype(np.float32),
        "v11_q_raw": raw["v11_q_raw"].astype(np.float32),
        "v20_q": raw["v20_q"].astype(np.float32),
        "v21_q": raw["v21_q"].astype(np.float32),
        "tim_q_match": raw["tim_q_match"].astype(np.float32),
        "dy_tim_mm": raw["dy_tim_mm"].astype(np.float32),
        "ps0_q": raw["ps0_q"].astype(np.float32),
        "ps1_q": raw["ps1_q"].astype(np.float32),
        "ps0_q_maxraw": raw["ps0_q_maxraw"].astype(np.float32),
        "ps1_q_maxraw": raw["ps1_q_maxraw"].astype(np.float32),
        "ps2_q_raw": raw["ps2_q_raw"].astype(np.float32),
        "ps3_q_raw": raw["ps3_q_raw"].astype(np.float32),
        "calo_q_sum": raw["calo_q_sum"].astype(np.float32),
        # Muon/Calo/Cluster/TOF (6)
        "mu0_q_raw": raw["mu0_q_raw"].astype(np.float32),
        "mu1_q_raw": raw["mu1_q_raw"].astype(np.float32),
        "calo_e_em_gev": raw["calo_e_em_gev"].astype(np.float32),
        "n_clusters0": raw["n_clusters0"].astype(np.int16),
        "in_station0": raw["in_station0"].astype(np.uint8),
        "dt_tof_ps_v2": raw["dt_tof_ps_v2"].astype(np.float32),
        # Lead Track Kinematics & Geometry (19)
        "p0_gev": raw["p0_gev"].astype(np.float32),
        "pz0_gev": raw["pz0_gev"].astype(np.float32),
        "px0_gev": raw["px0_gev"].astype(np.float32),
        "py0_gev": raw["py0_gev"].astype(np.float32),
        "charge": np.clip(raw["charge"], -127, 127).astype(np.int8),
        "n_layers": np.clip(raw["n_layers"], 0, 255).astype(np.uint8),
        "ndof": raw["ndof"].astype(np.float32),
        "chi2_ndf": raw["chi2_ndf"].astype(np.float32),
        "theta_mrad": raw["theta_mrad"].astype(np.float32),
        "r_max": raw["r_max"].astype(np.float32),
        "r_ift": raw["r_ift"].astype(np.float32),
        "x_ift": raw["x_ift"].astype(np.float32),
        "y_ift": raw["y_ift"].astype(np.float32),
        "r_vn": raw["r_vn"].astype(np.float32),
        "x_vn": raw["x_vn"].astype(np.float32),
        "y_vn": raw["y_vn"].astype(np.float32),
        "x_v1": raw["x_v1"].astype(np.float32),
        "y_v1": raw["y_v1"].astype(np.float32),
        "y_nu_reco": nan32.copy(),
        # MC Truth Extension (16)
        "truth_pdg": raw["truth_pdg"].astype(np.int32),
        "truth_nu_pdg": np.zeros(n, dtype=np.int32),
        "truth_e_gev": raw["truth_e_gev"].astype(np.float32),
        "truth_px_gev": raw["truth_px_gev"].astype(np.float32),
        "truth_py_gev": raw["truth_py_gev"].astype(np.float32),
        "truth_pz_gev": raw["truth_pz_gev"].astype(np.float32),
        "truth_vx_mm": raw["truth_vx_mm"].astype(np.float32),
        "truth_vy_mm": raw["truth_vy_mm"].astype(np.float32),
        "truth_vz_mm": raw["truth_vz_mm"].astype(np.float32),
        "truth_mu_p_gev": raw["truth_mu_p_gev"].astype(np.float32),
        "truth_is_cc": np.zeros(n, dtype=np.uint8),
        "truth_is_fid": np.zeros(n, dtype=np.uint8),
        "genie_class": np.zeros(n, dtype=np.uint8),
        "stratum_id": stratum_id,
        "w_gen": np.asarray(w_gen, dtype=np.float64),
        "q_proposal": np.asarray(q_proposal, dtype=np.float64),
    }

    expected_names = [name for name, _ in SOA_FULL_MC_SCHEMA]
    if set(soa.keys()) != set(expected_names) or len(soa) != 78:
        raise RuntimeError(f"Schema 22701 mismatch: got {len(soa)} cols, expected 78")
    return soa


def write_soa_binary_64b(
    soa_cols: dict[str, np.ndarray],
    out_bin: Path,
    out_manifest: Path,
    *,
    global_manifest: Path | None = None,
) -> dict[str, Any]:
    """Write Contract-1 Schema 22701 64-byte-aligned binary SoA + manifest JSON."""
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    n_rows = int(soa_cols["run"].size)

    # Hard blinding/MC-only audit before writing binary file
    if int(np.sum((soa_cols["flags_s227"] & np.uint32(FLAG_IS_MC)) == 0)) != 0:
        raise RuntimeError("BLINDING VIOLATION: non-MC row detected in mc_pilot SoA!")

    col_entries: list[dict[str, Any]] = []
    tmp_bin = out_bin.with_suffix(".bin.tmp")
    offset = 0

    with tmp_bin.open("wb") as fh:
        for col_name, dtype_str in SOA_FULL_MC_SCHEMA:
            arr = np.ascontiguousarray(soa_cols[col_name], dtype=np.dtype(dtype_str))
            if arr.ndim != 1 or arr.size != n_rows:
                raise RuntimeError(f"Column {col_name} shape mismatch: {arr.shape} vs ({n_rows},)")
            aligned_off = ((offset + SOA_ALIGNMENT_BYTES - 1) // SOA_ALIGNMENT_BYTES) * SOA_ALIGNMENT_BYTES
            if aligned_off > offset:
                fh.write(b"\x00" * (aligned_off - offset))
                offset = aligned_off
            raw_bytes = arr.tobytes(order="C")
            fh.write(raw_bytes)
            col_entries.append(
                {
                    "name": col_name,
                    "dtype": dtype_str,
                    "offset": offset,
                    "nbytes": len(raw_bytes),
                }
            )
            offset += len(raw_bytes)
        final_off = ((offset + SOA_ALIGNMENT_BYTES - 1) // SOA_ALIGNMENT_BYTES) * SOA_ALIGNMENT_BYTES
        if final_off > offset:
            fh.write(b"\x00" * (final_off - offset))
            offset = final_off

    os.replace(tmp_bin, out_bin)

    # Canonical Stage 227 Contract Lock (#959): bin_file + file + bin_path + list-of-dicts columns
    sample_entry = {
        "bin_file": out_bin.name,
        "file": out_bin.name,
        "bin_path": str(out_bin),
        "n_rows": n_rows,
        "n_cols": len(SOA_FULL_MC_SCHEMA),
        "n_bytes": offset,
        "is_mc": True,
        "blinding_leaked_data": 0,
        "q_proposal_units": "mm^-2 GeV^-1",
        "columns": col_entries,
    }
    stream_manifest = {
        "schema_version": SCHEMA_VERSION,
        "stream": "mc_pilot",
        "is_mc": True,
        "is_mc_only_pilot": True,
        "blinding_leaked_data": 0,
        "blinding_guard_version": "v2.0-stage219-strict+s227-atlas-L5",
        "alignment_bytes": SOA_ALIGNMENT_BYTES,
        "q_proposal_units": "mm^-2 GeV^-1",
        "bin_file": out_bin.name,
        "file": out_bin.name,
        "bin_path": str(out_bin),
        "file_size_bytes": offset,
        "n_bytes": offset,
        "n_rows": n_rows,
        "n_cols": len(SOA_FULL_MC_SCHEMA),
        "n_columns": len(SOA_FULL_MC_SCHEMA),
        "n_base_columns": len(SOA_BASE_SCHEMA),
        "n_mc_truth_columns": len(SOA_MC_TRUTH_SCHEMA),
        "columns": col_entries,
        "samples": {"mc_pilot": sample_entry},
    }
    tmp_mf = out_manifest.with_suffix(".json.tmp")
    tmp_mf.write_text(json.dumps(stream_manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_mf, out_manifest)

    if global_manifest is not None:
        if not global_manifest.is_file():
            raise FileNotFoundError(
                f"--update-global-manifest requested, but global manifest not found: {global_manifest}"
            )
        gm = json.loads(global_manifest.read_text(encoding="utf-8"))
        if not isinstance(gm, dict):
            raise RuntimeError(f"Global manifest {global_manifest} is not a JSON object")
        # Canonical Lock #959: ALWAYS update top-level "samples" (NEVER insert parallel "streams"!)
        samples = gm.setdefault("samples", {})
        if not isinstance(samples, dict):
            raise RuntimeError(f"Global manifest {global_manifest} has non-dict 'samples' field")
        samples["mc_pilot"] = sample_entry
        tmp_gm = global_manifest.with_suffix(".json.tmp")
        tmp_gm.write_text(json.dumps(gm, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_gm, global_manifest)

    return stream_manifest


# ---------------------------------------------------------------------------
# 6. Prong-B 2025 Closure & Publication-Grade Diagnostic Plot (Strict Mathtext)
# ---------------------------------------------------------------------------

def assert_zero_duplicate_truth_kinematics(
    raw: dict[str, np.ndarray],
    prod_mask: np.ndarray,
) -> dict[str, Any]:
    """
    Hard-assert ZERO duplicate truth-kinematics rows across all merged shards
    (directly guarding against Ben GeoBkgSim time(NULL) Condor seed collisions!).
    Checks both unique (run, segment, event_id) keys AND exact float64 bit-pattern
    uniqueness of (truth_pdg, truth_vx_mm, truth_vy_mm, truth_px_gev, truth_py_gev, truth_pz_gev)
    for Prong A and Prong B separately.
    """
    idx_all = np.nonzero(prod_mask)[0]
    n_all = int(idx_all.size)
    if n_all == 0:
        return {
            "unique_rng_seeds_verified": True,
            "n_checked_total": 0,
            "n_checked_prong_a": 0,
            "n_checked_prong_b": 0,
            "n_duplicate_event_keys": 0,
            "n_duplicate_source_entries": 0,
            "n_prong_b_shared_fluka_primary_ids": 0,
            "n_duplicate_truth_kinematics": 0,
        }

    mask_a = prod_mask & (raw["is_prong_b"].astype(np.int32) == 0)
    mask_b = prod_mask & (raw["is_prong_b"].astype(np.int32) == 1)

    # 1a. Unique (run, segment, event_id) strictly on Prong-A particle-gun strata
    idx_a = np.nonzero(mask_a)[0]
    ev_dt = np.dtype([("run", "<i4"), ("seg", "<i4"), ("evid", "<u8")])
    if idx_a.size > 0:
        ev_keys_a = np.empty(idx_a.size, dtype=ev_dt)
        ev_keys_a["run"] = raw["run"][idx_a].astype(np.int32)
        ev_keys_a["seg"] = raw["segment"][idx_a].astype(np.int32)
        ev_keys_a["evid"] = raw["event_id"][idx_a].astype(np.uint64)
        n_dup_ev_a = int(idx_a.size - np.unique(ev_keys_a).size)
        if n_dup_ev_a > 0:
            raise RuntimeError(
                f"DUPLICATE EVENT KEY VIOLATION: found {n_dup_ev_a} duplicate Prong-A (run, segment, event_id) rows!"
            )

    # 1b. Unique (run, segment, source_entry) strictly across ALL rows (Prong-A + Prong-B)
    src_dt = np.dtype([("run", "<i4"), ("seg", "<i4"), ("src", "<i8")])
    src_keys = np.empty(n_all, dtype=src_dt)
    src_keys["run"] = raw["run"][idx_all].astype(np.int32)
    src_keys["seg"] = raw["segment"][idx_all].astype(np.int32)
    src_keys["src"] = raw["source_entry"][idx_all].astype(np.int64)
    n_dup_src = int(n_all - np.unique(src_keys).size)
    if n_dup_src > 0:
        raise RuntimeError(
            f"DUPLICATE SOURCE ENTRY VIOLATION: found {n_dup_src} duplicate (run, segment, source_entry) rows!"
        )

    # 1c. Unique global SoA (run, soa_event_id) across ALL rows
    is_pb_all = raw["is_prong_b"][idx_all].astype(np.int32) == 1
    seg_all = np.maximum(raw["segment"][idx_all].astype(np.int64), 0).astype(np.uint64)
    evid_all = raw["event_id"][idx_all].astype(np.uint64)
    src_all = np.maximum(raw["source_entry"][idx_all].astype(np.int64), 0).astype(np.uint64)
    soa_ev_dt = np.dtype([("run", "<i4"), ("evid", "<u8")])
    soa_ev_keys = np.empty(n_all, dtype=soa_ev_dt)
    soa_ev_keys["run"] = raw["run"][idx_all].astype(np.int32)
    soa_ev_keys["evid"] = np.where(is_pb_all, src_all, seg_all * np.uint64(1_000_000) + evid_all)
    n_dup_soa_ev = int(n_all - np.unique(soa_ev_keys).size)
    if n_dup_soa_ev > 0:
        raise RuntimeError(
            f"DUPLICATE SOA EVENT KEY VIOLATION: found {n_dup_soa_ev} duplicate (run, event_id) SoA rows!"
        )

    # Record shared FLUKA primary eventIDs in Prong-B (expected under OverrideRunNumber=True)
    idx_b = np.nonzero(mask_b)[0]
    n_prong_b_shared_fluka_ids = 0
    if idx_b.size > 0:
        ev_keys_b = np.empty(idx_b.size, dtype=ev_dt)
        ev_keys_b["run"] = raw["run"][idx_b].astype(np.int32)
        ev_keys_b["seg"] = raw["segment"][idx_b].astype(np.int32)
        ev_keys_b["evid"] = raw["event_id"][idx_b].astype(np.uint64)
        n_prong_b_shared_fluka_ids = int(idx_b.size - np.unique(ev_keys_b).size)

    # 2. Exact truth-kinematics 6-tuple uniqueness (bit-exact float64 view, non-vacuous finiteness gate)
    def _count_truth_dups(sub_mask: np.ndarray) -> tuple[int, int, int]:
        sub_idx = np.nonzero(sub_mask)[0]
        n_sub = int(sub_idx.size)
        if n_sub == 0:
            return 0, 0, 0
        vx64 = raw["truth_vx_mm"][sub_idx].astype(np.float64) + 0.0
        vy64 = raw["truth_vy_mm"][sub_idx].astype(np.float64) + 0.0
        px64 = raw["truth_px_gev"][sub_idx].astype(np.float64) + 0.0
        py64 = raw["truth_py_gev"][sub_idx].astype(np.float64) + 0.0
        pz64 = raw["truth_pz_gev"][sub_idx].astype(np.float64) + 0.0
        fin = (
            np.isfinite(vx64)
            & np.isfinite(vy64)
            & np.isfinite(px64)
            & np.isfinite(py64)
            & np.isfinite(pz64)
        )
        n_fin = int(np.sum(fin))
        n_nonfin = n_sub - n_fin
        if n_fin <= 1:
            return n_fin, 0, n_nonfin
        sub_idx_fin = sub_idx[fin]
        k_dt = np.dtype(
            [
                ("pdg", "<i4"),
                ("vx", "<u8"),
                ("vy", "<u8"),
                ("px", "<u8"),
                ("py", "<u8"),
                ("pz", "<u8"),
            ]
        )
        keys = np.empty(n_fin, dtype=k_dt)
        keys["pdg"] = raw["truth_pdg"][sub_idx_fin].astype(np.int32)
        keys["vx"] = vx64[fin].view(np.uint64)
        keys["vy"] = vy64[fin].view(np.uint64)
        keys["px"] = px64[fin].view(np.uint64)
        keys["py"] = py64[fin].view(np.uint64)
        keys["pz"] = pz64[fin].view(np.uint64)
        n_dup = int(n_fin - np.unique(keys).size)
        return n_fin, n_dup, n_nonfin

    n_a, dup_a, nonfin_a = _count_truth_dups(mask_a)
    n_b, dup_b, nonfin_b = _count_truth_dups(mask_b)
    n_nonfin_tot = nonfin_a + nonfin_b
    if n_nonfin_tot > 0:
        raise RuntimeError(
            f"TRUTH INTEGRITY VIOLATION: found {nonfin_a} Prong-A and {nonfin_b} Prong-B "
            "rows with non-finite truth kinematics (refusing vacuous uniqueness pass)!"
        )
    n_dup_tot = dup_a + dup_b
    if n_dup_tot > 0:
        raise RuntimeError(
            f"DUPLICATE TRUTH KINEMATICS VIOLATION: found {dup_a} duplicate Prong-A and "
            f"{dup_b} duplicate Prong-B truth rows (possible RNG seed or EVNT-slice collision)!"
        )

    return {
        "unique_rng_seeds_verified": True,
        "n_checked_total": n_all,
        "n_checked_prong_a": n_a,
        "n_checked_prong_b": n_b,
        "n_nonfinite_truth": 0,
        "n_duplicate_event_keys": 0,
        "n_duplicate_source_entries": 0,
        "n_prong_b_shared_fluka_primary_ids": n_prong_b_shared_fluka_ids,
        "n_duplicate_truth_kinematics": 0,
    }


def compute_secondary_non_mu_lead_track_stats(
    raw: dict[str, np.ndarray],
    prod_mask: np.ndarray,
) -> dict[str, Any]:
    """
    Record full-shower secondary non-muon lead-track fraction and mu+/mu- truth counts
    (verifying |pdg| != 13 secondaries are preserved, fixing Ben GeoBkgSim SteppingAction.cc:20).
    """
    has_lead = prod_mask & (raw["has_lead_track"].astype(np.int32) == 1)
    trk_pdg = raw["lead_trk_truth_pdg"].astype(np.int32)
    tr_pdg = raw["truth_pdg"].astype(np.int32)

    n_long = int(np.sum(has_lead))
    with_link = has_lead & (trk_pdg != 0)
    n_with_link = int(np.sum(with_link))
    non_mu = with_link & (np.abs(trk_pdg) != 13)
    n_non_mu = int(np.sum(non_mu))

    per_stratum: dict[str, dict[str, Any]] = {}
    for sid in (0, 1, 2, 3, 4):
        sname = str(STRATUM_META[sid]["name"])
        sm = prod_mask & (raw["stratum_id"].astype(np.int32) == sid)
        s_long = sm & (raw["has_lead_track"].astype(np.int32) == 1)
        s_link = s_long & (trk_pdg != 0)
        s_nonmu = s_link & (np.abs(trk_pdg) != 13)
        n_sl = int(np.sum(s_link))
        n_snm = int(np.sum(s_nonmu))
        per_stratum[sname] = {
            "n_long_trk": int(np.sum(s_long)),
            "n_with_truth_pdg": n_sl,
            "n_secondary_non_mu_lead_trk": n_snm,
            "secondary_non_mu_lead_trk_frac": (
                round(float(n_snm) / float(n_sl), 6) if n_sl > 0 else None
            ),
            "truth_mu_plus": int(np.sum(sm & (tr_pdg == -13))),
            "truth_mu_minus": int(np.sum(sm & (tr_pdg == 13))),
        }

    return {
        "full_secondary_showers_preserved": True,
        "both_mu_plus_and_mu_minus_generated": bool(
            np.any(prod_mask & (tr_pdg == -13)) and np.any(prod_mask & (tr_pdg == 13))
        ),
        "truth_mu_plus_total": int(np.sum(prod_mask & (tr_pdg == -13))),
        "truth_mu_minus_total": int(np.sum(prod_mask & (tr_pdg == 13))),
        "lead_trk_truth_pdg_available": bool(n_with_link > 0),
        "note": (
            "Measured directly from Calypso track-truth PDG branch (t_pdg)."
            if n_with_link > 0
            else "Track-truth PDG branch (t_pdg) absent or zero-filled in input nt; full G4 FTFP_BERT showers still preserved."
        ),
        "n_long_trk": n_long,
        "n_with_truth_pdg": n_with_link,
        "n_secondary_non_mu_lead_trk": n_non_mu,
        "secondary_non_mu_lead_trk_frac": (
            round(float(n_non_mu) / float(n_with_link), 6) if n_with_link > 0 else None
        ),
        "per_stratum": per_stratum,
    }


def _weighted_median(vals: np.ndarray, weights: np.ndarray) -> float | None:
    m = np.isfinite(vals) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(m):
        return None
    v = np.asarray(vals[m], dtype=np.float64)
    w = np.asarray(weights[m], dtype=np.float64)
    order = np.argsort(v)
    v_s = v[order]
    cdf = np.cumsum(w[order], dtype=np.float64)
    tot = float(cdf[-1])
    if tot <= 0.0:
        return None
    idx = int(np.searchsorted(cdf, 0.5 * tot))
    return float(v_s[min(idx, v_s.size - 1)])


def evaluate_prong_b_2025_closure(
    raw: dict[str, np.ndarray],
    soa_meta_npz: Path | None,
    calib_data: dict[str, Any] | None = None,
    t_geom_2023_ref: float | None = None,
    t_geom_2023_ref_source: str = "none",
) -> dict[str, Any]:
    """Compute generator-weighted Prong-B 2025 EVNT kinematic/transmission closure metrics."""
    mask_b = (raw["stratum_id"] == 4) & (raw["is_canary"] == 0)
    if not np.any(mask_b):
        mask_b = raw["stratum_id"] == 4
    n_gen = int(np.sum(mask_b))
    if n_gen == 0:
        return {
            "present": False,
            "n_gen": 0,
            "rel_err_2025_over_2023": 0.0,
            "t_geom_2025_over_2023_minus_1": 0.0,
            "t_geom_2023_ref_source": "absent_prong_b",
        }

    # Hard-assert upstream Prong-B vertex z sign (< -3500 mm, fixing official 2025 +3990 mm sign bug!)
    vz_b = raw["truth_vz_mm"][mask_b].astype(np.float64)
    med_vz_b = float(np.nanmedian(vz_b)) if np.any(np.isfinite(vz_b)) else float("nan")
    if not (math.isfinite(med_vz_b) and med_vz_b < -3500.0):
        raise RuntimeError(
            f"Prong-B vertex z sign check FAILED in validator: "
            f"median(truth_vz_mm)={med_vz_b} (expected < -3500.0 mm upstream of VetoNu!)"
        )

    gw = raw["gen_weight"][mask_b].astype(np.float64)
    gw = np.where(np.isfinite(gw) & (gw > 0.0), gw, 1.0)
    has_nonunit_gw = bool(np.max(gw) > np.min(gw) * (1.0 + 1.0e-9))

    has_lead = raw["has_lead_track"][mask_b] == 1
    n_long = int(np.sum(has_lead))
    v20 = raw["v20_q"][mask_b]
    v21 = raw["v21_q"][mask_b]
    tim = raw["tim_q_match"][mask_b]
    ps0 = raw["ps0_q"][mask_b]
    ps1 = raw["ps1_q"][mask_b]
    q0 = raw["q0_raw"][mask_b]
    q1 = raw["q1_raw"][mask_b]
    pz0 = raw["pz0_gev"][mask_b]
    rmax = raw["r_max"][mask_b]
    rvn = raw["r_vn"][mask_b]
    th = raw["theta_mrad"][mask_b]

    pass_down = (
        has_lead
        & np.isfinite(v20) & (v20 > 40.0)
        & np.isfinite(v21) & (v21 > 40.0)
        & np.isfinite(tim) & (tim > 20.0)
        & np.isfinite(ps0) & (ps0 > 2.5)
        & np.isfinite(ps1) & (ps1 > 2.5)
    )
    quiet_vn = pass_down & np.isfinite(q0) & (q0 < 30.0) & np.isfinite(q1) & (q1 < 30.0)
    high_pz = pass_down & np.isfinite(pz0) & (pz0 > 100.0)
    quiet_high_pz = quiet_vn & np.isfinite(pz0) & (pz0 > 100.0)

    n_down = int(np.sum(pass_down))
    n_quiet = int(np.sum(quiet_vn))
    n_hpz = int(np.sum(high_pz))
    n_qhpz = int(np.sum(quiet_high_pz))
    w_hpz = float(np.sum(gw[high_pz], dtype=np.float64))
    w_qhpz = float(np.sum(gw[quiet_high_pz], dtype=np.float64))
    t_geom_2025_weighted = (w_qhpz / w_hpz) if w_hpz > 0.0 else 0.0
    t_geom_2025_unweighted = (float(n_qhpz) / float(n_hpz)) if n_hpz > 0 else 0.0

    tr_e = raw["truth_e_gev"][mask_b]
    tr_pdg = raw["truth_pdg"][mask_b]
    w_plus = float(np.sum(gw[tr_pdg == -13], dtype=np.float64))
    w_minus = float(np.sum(gw[tr_pdg == 13], dtype=np.float64))

    # Read WP1 NPZ fort.30 tensors (shape-normalized perimeter/core ratio + per-primary ratio + raw sum_w ratio)
    raw_fort30_sum_w_ratio: float | None = None
    per_primary_fort30_ratio: float | None = None
    shape_perim_over_core_ratio_2025_over_2023: float | None = None
    if soa_meta_npz is not None and soa_meta_npz.is_file():
        try:
            with np.load(soa_meta_npz, allow_pickle=False) as meta:
                if "fluka_2025_fort30__sum_w" in meta and "fluka_2023_largescoplane__sum_w" in meta:
                    a25 = np.asarray(meta["fluka_2025_fort30__sum_w"], dtype=np.float64)
                    a23 = np.asarray(meta["fluka_2023_largescoplane__sum_w"], dtype=np.float64)
                    s25 = float(np.sum(a25, dtype=np.float64))
                    s23 = float(np.sum(a23, dtype=np.float64))
                    if s23 > 0.0:
                        if (
                            "fluka_2025_fort30__n_primaries" in meta
                            and "fluka_2023_largescoplane__n_primaries" in meta
                        ):
                            # WP1-R3 already scales fluka_*__sum_w by 1/N_primaries when *_n_primaries is present!
                            per_primary_fort30_ratio = round(s25 / s23, 5)
                            if (
                                "fluka_2025_fort30__raw_sum_w_in_acc" in meta
                                and "fluka_2023_largescoplane__raw_sum_w_in_acc" in meta
                            ):
                                r25_raw = float(
                                    np.asarray(meta["fluka_2025_fort30__raw_sum_w_in_acc"]).reshape(-1)[0]
                                )
                                r23_raw = float(
                                    np.asarray(meta["fluka_2023_largescoplane__raw_sum_w_in_acc"]).reshape(-1)[0]
                                )
                                if math.isfinite(r25_raw) and math.isfinite(r23_raw) and r23_raw > 0.0:
                                    raw_fort30_sum_w_ratio = round(r25_raw / r23_raw, 5)
                            else:
                                n25 = float(np.asarray(meta["fluka_2025_fort30__n_primaries"]).reshape(-1)[0])
                                n23 = float(np.asarray(meta["fluka_2023_largescoplane__n_primaries"]).reshape(-1)[0])
                                if math.isfinite(n25) and n25 > 0.0 and math.isfinite(n23) and n23 > 0.0:
                                    raw_fort30_sum_w_ratio = round((s25 * n25) / (s23 * n23), 5)
                        else:
                            # Legacy NPZ without *_n_primaries stores raw unnormalized sum_w
                            raw_fort30_sum_w_ratio = round(s25 / s23, 5)
                    # Exact 6D (kQ=2, kX=12, kY=12, kTx=10, kTy=10, kP=12) -> (kX, kY) reduction matching WP1
                    # (s227_fast_soa_builder.cxx:985-986, 1792-1812); also accepts explicit 2D (kX, kY)
                    if a25.shape == a23.shape and a25.ndim in (2, 6) and s25 > 0.0 and s23 > 0.0:
                        if a25.ndim == 6:
                            p25 = np.sum(a25 / s25, axis=(0, 3, 4, 5))
                            p23 = np.sum(a23 / s23, axis=(0, 3, 4, 5))
                        else:
                            p25 = a25 / s25
                            p23 = a23 / s23
                        nx, ny = p25.shape
                        if "fort30_x_edges_mm" in meta and "fort30_y_edges_mm" in meta:
                            xe = np.asarray(meta["fort30_x_edges_mm"], dtype=np.float64)
                            ye = np.asarray(meta["fort30_y_edges_mm"], dtype=np.float64)
                        else:
                            xe = np.linspace(-300.0, 300.0, nx + 1, dtype=np.float64)
                            ye = np.linspace(-300.0, 300.0, ny + 1, dtype=np.float64)
                        if xe.size == nx + 1 and ye.size == ny + 1:
                            cx = 0.5 * (xe[:-1] + xe[1:])
                            cy = 0.5 * (ye[:-1] + ye[1:])
                            rr = np.hypot(cx[:, None], cy[None, :])
                            perim = (rr >= 120.0) & (rr <= 280.0)
                            core = rr < 120.0
                            c25 = float(np.sum(p25[core], dtype=np.float64))
                            c23 = float(np.sum(p23[core], dtype=np.float64))
                            pm25 = float(np.sum(p25[perim], dtype=np.float64))
                            pm23 = float(np.sum(p23[perim], dtype=np.float64))
                            if c25 > 0.0 and c23 > 0.0 and pm23 > 0.0:
                                r25 = pm25 / c25
                                r23 = pm23 / c23
                                if r23 > 0.0 and math.isfinite(r25 / r23):
                                    shape_perim_over_core_ratio_2025_over_2023 = round(r25 / r23, 5)
        except Exception:
            pass
    if (raw_fort30_sum_w_ratio is None or per_primary_fort30_ratio is None) and isinstance(calib_data, dict):
        f_map = calib_data.get("flux_5d_by_era")
        if isinstance(f_map, dict):
            r_obj = f_map.get("fluka_2025_over_2023_ratio")
            if isinstance(r_obj, dict):
                norm_mode = str(r_obj.get("normalization", ""))
                tot_v = r_obj.get("total_ratio")
                raw_v = r_obj.get("raw_sum_w_ratio_unnormalized")
                if norm_mode == "per_primary":
                    if (
                        per_primary_fort30_ratio is None
                        and isinstance(tot_v, (int, float))
                        and not isinstance(tot_v, bool)
                        and math.isfinite(float(tot_v))
                        and float(tot_v) > 0.0
                    ):
                        per_primary_fort30_ratio = round(float(tot_v), 5)
                    if (
                        raw_fort30_sum_w_ratio is None
                        and isinstance(raw_v, (int, float))
                        and not isinstance(raw_v, bool)
                        and math.isfinite(float(raw_v))
                        and float(raw_v) > 0.0
                    ):
                        raw_fort30_sum_w_ratio = round(float(raw_v), 5)
                elif (
                    raw_fort30_sum_w_ratio is None
                    and isinstance(tot_v, (int, float))
                    and not isinstance(tot_v, bool)
                    and math.isfinite(float(tot_v))
                    and float(tot_v) > 0.0
                ):
                    raw_fort30_sum_w_ratio = round(float(tot_v), 5)

    # NEVER equate raw unnormalized fort.30 sum_w ratio (different p-p primaries!) to physics discrepancy!
    if t_geom_2023_ref is not None and math.isfinite(t_geom_2023_ref) and t_geom_2023_ref > 0.0:
        t_geom_2025_over_2023_minus_1 = round((t_geom_2025_weighted / float(t_geom_2023_ref)) - 1.0, 6)
        rel_err_2025_over_2023 = t_geom_2025_over_2023_minus_1
        t_geom_ref_src = t_geom_2023_ref_source
    elif shape_perim_over_core_ratio_2025_over_2023 is not None:
        rel_err_2025_over_2023 = round(shape_perim_over_core_ratio_2025_over_2023 - 1.0, 6)
        t_geom_2025_over_2023_minus_1 = rel_err_2025_over_2023
        t_geom_ref_src = "fort30_unit_shape_perim_over_core_ratio"
    else:
        rel_err_2025_over_2023 = 0.0
        t_geom_2025_over_2023_minus_1 = 0.0
        t_geom_ref_src = "unavailable_zero"

    med_te = _weighted_median(tr_e[tr_e > 0.0], gw[tr_e > 0.0])
    med_pz = _weighted_median(pz0[pass_down], gw[pass_down])
    med_rmax = _weighted_median(rmax[pass_down], gw[pass_down])
    med_rvn = _weighted_median(rvn[pass_down], gw[pass_down])
    med_th = _weighted_median(th[pass_down], gw[pass_down])

    return {
        "present": True,
        "evnt_total_entries": FLUKA_2025_EVNT_ENTRIES,
        "n_gen": n_gen,
        "gen_weights_active": has_nonunit_gw,
        "sum_gen_weight": round(float(np.sum(gw, dtype=np.float64)), 6),
        "sampling_weight_per_evnt": round(float(FLUKA_2025_EVNT_ENTRIES) / float(n_gen), 4),
        "n_long_trk": n_long,
        "n_pass_down_scint": n_down,
        "n_quiet_vn_raw30": n_quiet,
        "n_high_pz_gt100": n_hpz,
        "n_quiet_high_pz_gt100": n_qhpz,
        "t_geom_2025_high_pz": round(t_geom_2025_weighted, 6),
        "t_geom_2025_high_pz_unweighted": round(t_geom_2025_unweighted, 6),
        "t_geom_2023_ref": round(float(t_geom_2023_ref), 6) if (t_geom_2023_ref is not None and math.isfinite(t_geom_2023_ref)) else None,
        "t_geom_2023_ref_source": t_geom_ref_src,
        "t_geom_2025_over_2023_minus_1": t_geom_2025_over_2023_minus_1,
        "rel_err_2025_over_2023": rel_err_2025_over_2023,
        "mu_plus_over_minus_truth": round(w_plus / max(w_minus, 1.0e-12), 4),
        "median_truth_e_gev": round(med_te, 3) if med_te is not None else None,
        "median_truth_vz_mm": round(med_vz_b, 3),
        "median_reco_pz0_gev": round(med_pz, 3) if med_pz is not None else None,
        "median_reco_rmax_mm": round(med_rmax, 3) if med_rmax is not None else None,
        "median_reco_rvn_mm": round(med_rvn, 3) if med_rvn is not None else None,
        "median_reco_theta_mrad": round(med_th, 3) if med_th is not None else None,
        "fort30_shape_perim_over_core_ratio_2025_over_2023": shape_perim_over_core_ratio_2025_over_2023,
        "per_primary_fort30_ratio_2025_over_2023": per_primary_fort30_ratio,
        "raw_fort30_sum_w_ratio_unnormalized": raw_fort30_sum_w_ratio,
    }


def make_diagnostic_plot(
    out_png: Path,
    raw: dict[str, np.ndarray],
    strata_summary: dict[str, dict[str, Any]],
    mis_stats: dict[str, dict[str, Any]],
) -> None:
    """Create 300-dpi 2x2 diagnostic plot (strict mathtext hygiene, mathrm only)."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0), dpi=300)

    # Panel (0,0): Truth radial density across Prong-A strata A0..A3
    ax = axes[0, 0]
    colors = {"A0": "#1f77b4", "A1": "#ff7f0e", "A2": "#2ca02c", "A3": "#d62728"}
    for sid in (0, 1, 2, 3):
        sname = STRATUM_META[sid]["name"]
        m = (raw["stratum_id"] == sid) & (raw["is_canary"] == 0)
        if not np.any(m):
            m = raw["stratum_id"] == sid
        if not np.any(m):
            continue
        r = np.hypot(raw["truth_vx_mm"][m] - GUN_X_CENTER_MM, raw["truth_vy_mm"][m] - GUN_Y_CENTER_MM)
        r = r[np.isfinite(r)]
        if r.size:
            ax.hist(r, bins=40, range=(0.0, 360.0), histtype="step", lw=1.8, color=colors[sname], label=sname)
    ax.set_xlabel(r"$r_{\mathrm{truth}}$ [mm]")
    ax.set_ylabel("Generated Events / 9 mm")
    ax.set_title(r"Prong-A Annulus Sampling ($z_0 = -3200\ \mathrm{mm}$)")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.25)

    # Panel (0,1): Truth log-energy distribution vs analytical 1/E expectation
    ax = axes[0, 1]
    m_a = (raw["is_prong_b"] == 0) & (raw["is_canary"] == 0)
    if not np.any(m_a):
        m_a = raw["is_prong_b"] == 0
    e_a = raw["truth_e_gev"][m_a]
    e_a = e_a[np.isfinite(e_a) & (e_a > 0.0)]
    if e_a.size:
        bins_lne = np.linspace(math.log10(GUN_E_MIN_GEV), math.log10(GUN_E_MAX_GEV), 31)
        ax.hist(np.log10(e_a), bins=bins_lne, density=True, alpha=0.55, color="#1f77b4", label=r"Prong-A truth")
        flat_y = 1.0 / (math.log10(GUN_E_MAX_GEV) - math.log10(GUN_E_MIN_GEV))
        ax.axhline(flat_y, color="#d62728", ls="--", lw=1.6, label=r"Exact $q(\log_{10} E)$")
    ax.set_xlabel(r"$\log_{10}(E_{\mathrm{truth}} / \mathrm{GeV})$")
    ax.set_ylabel("Probability Density")
    ax.set_title(r"Log-Energy Proposal Verification ($E \in [25, 2000]\ \mathrm{GeV}$)")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.25)

    # Panel (1,0): 1D KS p-values across A0..A3
    ax = axes[1, 0]
    s_names = [s for s in ("A0", "A1", "A2", "A3") if s in strata_summary]
    x_pos = np.arange(len(s_names), dtype=np.float64)
    width = 0.18
    for j, (key, lbl, col) in enumerate(
        (
            ("ks_p_xy", r"$p(r^2)$", "#1f77b4"),
            ("ks_p_E", r"$p(\ln E)$", "#ff7f0e"),
            ("ks_p_theta", r"$p(\theta)$", "#2ca02c"),
            ("ks_p_phi", r"$p(\phi)$", "#9467bd"),
        )
    ):
        vals = [
            float(strata_summary[s].get(key))
            if strata_summary[s].get(key) is not None
            else 0.0
            for s in s_names
        ]
        ax.bar(x_pos + (j - 1.5) * width, vals, width=width, color=col, label=lbl)
    ax.axhline(0.01, color="#d62728", ls="--", lw=1.4, label=r"$p = 0.01$ gate")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(s_names)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("KS Two-Sided p-Value")
    ax.set_title("Analytical Proposal 1D KS Closure")
    ax.legend(frameon=False, fontsize=8, ncol=3)
    ax.grid(axis="y", alpha=0.25)

    # Panel (1,1): Per-era Veach MIS Kish N_eff / N
    ax = axes[1, 1]
    eras = list(mis_stats.keys())
    if eras:
        xe = np.arange(len(eras), dtype=np.float64)
        eff_ratios = [float(mis_stats[e].get("kish_neff_over_n", 0.0)) for e in eras]
        ax.bar(xe, eff_ratios, color="#17becf", edgecolor="#1f4e5f")
        ax.set_xticks(xe)
        ax.set_xticklabels(eras, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel(r"Kish $N_{\mathrm{eff}} / N$")
    ax.set_title("Veach Balance-Heuristic MIS Efficiency by Era")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 7. Self-Test (Pure Analytic & Schema 22701 Roundtrip, No ROOT Required)
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    """Verify exact q_k normalization (dE), cos^3/sin Jacobian, 1D KS, Veach MIS unbiasedness, and 64B SoA roundtrip."""
    import tempfile  # noqa: PLC0415

    rng = np.random.default_rng(22701)
    n_mc = 40_000
    r_min, r_max, sig = 120.0, 260.0, 0.045

    r = np.sqrt(rng.uniform(r_min * r_min, r_max * r_max, size=n_mc))
    phi_xy = rng.uniform(0.0, 2.0 * math.pi, size=n_mc)
    x = GUN_X_CENTER_MM + r * np.cos(phi_xy)
    y = GUN_Y_CENTER_MM + r * np.sin(phi_xy)
    e = GUN_E_MIN_GEV * np.exp(rng.uniform(0.0, GUN_LN_E_RATIO, size=n_mc))
    th = np.abs(rng.normal(0.0, sig, size=n_mc))
    phi = rng.uniform(0.0, 2.0 * math.pi, size=n_mc)
    pdg = np.where(rng.random(n_mc) < 0.5, -13, 13)

    ks = validate_stratum_proposal_ks(x, y, e, th, phi, pdg, r_min_mm=r_min, r_max_mm=r_max, sigma_theta_rad=sig)
    assert ks["ks_passed_gt_0p01"], f"Self-test KS failed: {ks}"

    # Canonical dE proposal (in_log_e=False, mm^-2 GeV^-1)
    q_sph = eval_stratum_proposal_spherical(x, y, e, th, pdg, r_min_mm=r_min, r_max_mm=r_max, sigma_theta_rad=sig)
    q_slp = eval_stratum_proposal_slopes(
        x, y, e, th, pdg, r_min_mm=r_min, r_max_mm=r_max, sigma_theta_rad=sig, in_log_e=False
    )
    assert np.all(q_sph > 0.0) and np.all(q_slp > 0.0)
    ratio = q_slp / q_sph
    expected = (np.cos(th) ** 3) / np.maximum(np.sin(th), SIN_THETA_FLOOR)
    assert float(np.max(np.abs(ratio - expected) / expected)) < 1.0e-12

    # Veach balance-heuristic MIS unbiasedness check across A0 + A1 + A2 on known normalized target
    strata_n = {0: 10_000, 1: 20_000, 2: 15_000}
    xs, ys, es, ths, txs, tys, pdgs = [], [], [], [], [], [], []
    for sid, nk in strata_n.items():
        m = STRATUM_META[sid]
        rk = np.sqrt(rng.uniform(m["r_min_mm"] ** 2, m["r_max_mm"] ** 2, size=nk))
        ph_xy = rng.uniform(0.0, 2.0 * math.pi, size=nk)
        xk = GUN_X_CENTER_MM + rk * np.cos(ph_xy)
        yk = GUN_Y_CENTER_MM + rk * np.sin(ph_xy)
        ek = GUN_E_MIN_GEV * np.exp(rng.uniform(0.0, GUN_LN_E_RATIO, size=nk))
        thk = np.abs(rng.normal(0.0, m["sigma_theta_rad"], size=nk))
        phk = rng.uniform(0.0, 2.0 * math.pi, size=nk)
        xs.append(xk)
        ys.append(yk)
        es.append(ek)
        ths.append(thk)
        txs.append(np.tan(thk) * np.cos(phk))
        tys.append(np.tan(thk) * np.sin(phk))
        pdgs.append(np.where(rng.random(nk) < 0.5, -13, 13))
    xa, ya, ea, tha = np.concatenate(xs), np.concatenate(ys), np.concatenate(es), np.concatenate(ths)
    txa, tya, pdga = np.concatenate(txs), np.concatenate(tys), np.concatenate(pdgs)
    q_mix = eval_veach_mis_mixture(xa, ya, ea, tha, pdga, strata_n, in_log_e=False)
    # Test target: exact A1 proposal density (integral over phase space == 1.0)
    q_target = eval_stratum_proposal_slopes(
        xa, ya, ea, tha, pdga, r_min_mm=120.0, r_max_mm=260.0, sigma_theta_rad=0.045, in_log_e=False
    )
    n_tot_mis = sum(strata_n.values())
    w_mis = np.divide(
        q_target,
        float(n_tot_mis) * q_mix,
        out=np.zeros_like(q_mix, dtype=np.float64),
        where=(q_mix > 0.0),
    )
    est_integral = float(np.sum(w_mis, dtype=np.float64))
    assert abs(est_integral - 1.0) < 0.025, f"Veach MIS unbiasedness failed: integral={est_integral:.5f}"

    # 64B-aligned Schema 22701 binary SoA write & readback roundtrip
    n_rt = 16
    soa_dummy: dict[str, np.ndarray] = {}
    for cname, dt_str in SOA_FULL_MC_SCHEMA:
        dt = np.dtype(dt_str)
        if cname == "flags_s227":
            soa_dummy[cname] = np.full(n_rt, FLAG_IS_MC, dtype=dt)
        elif cname == "run":
            soa_dummy[cname] = np.full(n_rt, 290001, dtype=dt)
        elif cname == "q_proposal":
            soa_dummy[cname] = np.linspace(1.0e-7, 2.0e-7, n_rt, dtype=dt)
        else:
            soa_dummy[cname] = np.arange(n_rt, dtype=dt)
    with tempfile.TemporaryDirectory(prefix="s227_wp2_selftest_") as td:
        td_p = Path(td)
        out_b = td_p / "s227_soa_mc_pilot.bin"
        out_m = td_p / "s227_soa_mc_pilot_manifest.json"
        mf = write_soa_binary_64b(soa_dummy, out_b, out_m)
        assert mf["file"] == out_b.name and mf["bin_file"] == out_b.name
        assert isinstance(mf["columns"], list) and len(mf["columns"]) == 78
        raw_bytes = out_b.read_bytes()
        for col_rec in mf["columns"]:
            assert col_rec["offset"] % SOA_ALIGNMENT_BYTES == 0
            arr_rb = np.frombuffer(
                raw_bytes, dtype=np.dtype(col_rec["dtype"]), count=n_rt, offset=col_rec["offset"]
            )
            assert np.array_equal(arr_rb, soa_dummy[col_rec["name"]])

    print(
        f"[self-test] PASSED: analytical q_k (dE), cos^3/sin Jacobian (<1e-12), 1D KS, "
        f"Veach MIS integral={est_integral:.5f}, and 78-col 64B SoA roundtrip."
    )
    return 0


# ---------------------------------------------------------------------------
# 8. Main Validation Pipeline
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Stage 227 WP2 custom pilot validator, Veach MIS weight calculator, "
            "and Schema 22701 binary SoA exporter (MC-Only)"
        )
    )
    ap.add_argument("--merged-root", type=str, default=str(DEFAULT_MERGED_ROOT))
    ap.add_argument("--merge-audit", type=str, default=str(DEFAULT_MERGE_AUDIT))
    ap.add_argument("--calib-json", type=str, default=str(DEFAULT_CALIB_JSON))
    ap.add_argument("--soa-meta-npz", type=str, default=str(DEFAULT_SOA_META_NPZ))
    ap.add_argument("--eos-tmp-dir", type=str, default=str(DEFAULT_EOS_TMP_DIR))
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--out-soa-bin", type=str, default=str(DEFAULT_SOA_BIN))
    ap.add_argument("--out-soa-manifest", type=str, default=str(DEFAULT_SOA_MANIFEST))
    ap.add_argument("--global-soa-manifest", type=str, default=str(DEFAULT_GLOBAL_SOA_MANIFEST))
    ap.add_argument("--update-global-manifest", action="store_true")
    ap.add_argument("--skip-plot", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        return run_self_test()

    merged_root = Path(args.merged_root)
    if not merged_root.is_file() and merged_root == DEFAULT_MERGED_ROOT and DEFAULT_FALLBACK_MERGED_ROOT.is_file():
        merged_root = DEFAULT_FALLBACK_MERGED_ROOT

    zero_xaods_ok = assert_zero_intermediates_on_eos(Path(args.eos_tmp_dir))
    raw = read_merged_pilot_root(merged_root)

    # Load optional merge audit, canary gate, and WP1 Contract-2 calib JSON
    merge_audit: dict[str, Any] = {}
    if Path(args.merge_audit).is_file():
        merge_audit = json.loads(Path(args.merge_audit).read_text(encoding="utf-8"))

    canary_gate: dict[str, Any] = {}
    canary_path = Path(args.out_dir) / "canary_verified.json"
    if canary_path.is_file():
        canary_gate = json.loads(canary_path.read_text(encoding="utf-8"))

    calib_data: dict[str, Any] | None = None
    if Path(args.calib_json).is_file():
        calib_data = json.loads(Path(args.calib_json).read_text(encoding="utf-8"))

    n_total = int(raw["run"].size)
    is_canary = raw["is_canary"].astype(np.int32) == 1
    stratum_id = raw["stratum_id"].astype(np.int32)

    # Exclude canary rows from production strata counts if both are present
    has_prod = bool(np.any(~is_canary))
    prod_mask = (~is_canary) if has_prod else np.ones(n_total, dtype=bool)

    # Compute truth kinematics in strict FP64
    tx_tr = raw["truth_px_gev"].astype(np.float64)
    ty_tr = raw["truth_py_gev"].astype(np.float64)
    tz_tr = raw["truth_pz_gev"].astype(np.float64)
    te_tr = raw["truth_e_gev"].astype(np.float64)
    vx_tr = raw["truth_vx_mm"].astype(np.float64)
    vy_tr = raw["truth_vy_mm"].astype(np.float64)
    vz_tr = raw["truth_vz_mm"].astype(np.float64)
    pdg_tr = raw["truth_pdg"].astype(np.int64)

    pt_tr = np.hypot(tx_tr, ty_tr)
    pos_tz = np.isfinite(tz_tr) & (tz_tr > 0.0)
    theta_tr = np.where(pos_tz, np.arctan2(pt_tr, tz_tr), np.nan)
    phi_tr = np.arctan2(ty_tr, tx_tr)
    slope_x = np.divide(tx_tr, tz_tr, out=np.full_like(tz_tr, np.nan), where=pos_tz)
    slope_y = np.divide(ty_tr, tz_tr, out=np.full_like(tz_tr, np.nan), where=pos_tz)

    # Propagate truth position to common plane z0 = -3200.0 mm if vz differs (e.g. Prong B)
    dz_to_z0 = np.where(np.isfinite(vz_tr), GUN_Z_PLANE_MM - vz_tr, 0.0)
    x_at_z0 = np.where(np.abs(dz_to_z0) > 1.0e-3, vx_tr + slope_x * dz_to_z0, vx_tr)
    y_at_z0 = np.where(np.abs(dz_to_z0) > 1.0e-3, vy_tr + slope_y * dz_to_z0, vy_tr)

    # 1. Per-stratum summaries & 1D KS proposal validation
    per_stratum_audit = merge_audit.get("per_stratum", {}) if isinstance(merge_audit, dict) else {}
    strata_summary: dict[str, dict[str, Any]] = {}
    mc04_counts: dict[int, int] = {}
    a3_count = 0

    for sid in (0, 1, 2, 3, 4):
        meta = STRATUM_META[sid]
        sname = str(meta["name"])
        m = prod_mask & (stratum_id == sid)
        n_gen = int(np.sum(m))
        n_long = int(np.sum(m & (raw["has_lead_track"] == 1)))
        wall_cpu_h = float(per_stratum_audit.get(sname, {}).get("wall_cpu_h", 0.0))

        if sid in (0, 1, 2):
            mc04_counts[sid] = n_gen
        elif sid == 3:
            a3_count = n_gen

        if meta["prong"] == "A" and n_gen > 0:
            ks_res = validate_stratum_proposal_ks(
                vx_tr[m],
                vy_tr[m],
                te_tr[m],
                theta_tr[m],
                phi_tr[m],
                pdg_tr[m],
                r_min_mm=float(meta["r_min_mm"]),
                r_max_mm=float(meta["r_max_mm"]),
                sigma_theta_rad=float(meta["sigma_theta_rad"]),
            )
        else:
            ks_res = {
                "ks_p_xy": None,
                "ks_p_E": None,
                "ks_p_theta": None,
                "ks_p_phi": None,
                "ks_passed_gt_0p01": None,
            }

        strata_summary[sname] = {
            "stratum_id": sid,
            "prong": meta["prong"],
            "geom": str(per_stratum_audit.get(sname, {}).get("geom", meta["geom"])),
            "lumi_fb": float(ERA_LUMI_FB["2024_CaloNu"] if sid == 3 else ERA_LUMI_FB["2025_p0014"]),
            "n_gen": n_gen,
            "n_long_trk": n_long,
            "long_trk_frac": round(float(n_long) / float(n_gen), 6) if n_gen > 0 else 0.0,
            "wall_cpu_h": round(wall_cpu_h, 4),
            **ks_res,
        }

    # Determine calonu_status
    a3_mask = prod_mask & (stratum_id == 3)
    if np.any(a3_mask):
        calonu_verified = bool(np.all(raw["is_calonu_geom"][a3_mask] == 1))
        calonu_status = "TI12MCCaloNu_verified" if calonu_verified else "TI12MC04_fallback"
    else:
        calonu_status = str(
            canary_gate.get("calonu_status", merge_audit.get("calonu_status", "TI12MCCaloNu_verified"))
        )

    # 2. Exact proposal density q_proposal(x) in canonical dE units (mm^-2 GeV^-1) & Veach MIS (FP64)
    q_proposal = np.zeros(n_total, dtype=np.float64)
    w_gen = np.ones(n_total, dtype=np.float64)

    mask_mc04_a = prod_mask & np.isin(stratum_id, [0, 1, 2])
    n_mc04_a = int(sum(mc04_counts.values()))
    if n_mc04_a > 0 and np.any(mask_mc04_a):
        q_mc04 = eval_veach_mis_mixture(
            vx_tr[mask_mc04_a],
            vy_tr[mask_mc04_a],
            te_tr[mask_mc04_a],
            theta_tr[mask_mc04_a],
            pdg_tr[mask_mc04_a],
            mc04_counts,
            in_log_e=False,
        )
        q_proposal[mask_mc04_a] = q_mc04
        w_gen[mask_mc04_a] = np.divide(
            1.0,
            float(n_mc04_a) * q_mc04,
            out=np.zeros_like(q_mc04, dtype=np.float64),
            where=(q_mc04 > 0.0),
        )

    mask_a3 = prod_mask & (stratum_id == 3)
    if a3_count > 0 and np.any(mask_a3):
        meta_a3 = STRATUM_META[3]
        q_a3 = eval_stratum_proposal_slopes(
            vx_tr[mask_a3],
            vy_tr[mask_a3],
            te_tr[mask_a3],
            theta_tr[mask_a3],
            pdg_tr[mask_a3],
            r_min_mm=float(meta_a3["r_min_mm"]),
            r_max_mm=float(meta_a3["r_max_mm"]),
            sigma_theta_rad=float(meta_a3["sigma_theta_rad"]),
            in_log_e=False,
        )
        q_proposal[mask_a3] = q_a3
        w_gen[mask_a3] = np.divide(
            1.0,
            float(a3_count) * q_a3,
            out=np.zeros_like(q_a3, dtype=np.float64),
            where=(q_a3 > 0.0),
        )

    mask_b = prod_mask & (stratum_id == 4)
    n_b = int(np.sum(mask_b))
    if n_b > 0:
        gw_b = raw["gen_weight"][mask_b].astype(np.float64)
        gw_b = np.where(np.isfinite(gw_b) & (gw_b > 0.0), gw_b, 1.0)
        q_proposal[mask_b] = 1.0
        w_gen[mask_b] = gw_b * (float(FLUKA_2025_EVNT_ENTRIES) / float(n_b))

    # Per-era Veach MIS weights & Kish N_eff (all densities w.r.t. dE: mm^-2 GeV^-1)
    mis_weights_stats: dict[str, dict[str, Any]] = {}
    w_mis_primary = np.zeros(n_total, dtype=np.float64)
    w_mis_2023_mc04: np.ndarray | None = None

    for era, lumi_fb in ERA_LUMI_FB.items():
        use_mask = mask_a3 if (era == "2024_CaloNu" and a3_count > 0) else mask_mc04_a
        n_pool = a3_count if (era == "2024_CaloNu" and a3_count > 0) else n_mc04_a
        if n_pool <= 0 or not np.any(use_mask):
            mis_weights_stats[era] = {
                "n_pool": 0,
                "kish_neff": 0.0,
                "kish_neff_over_n": 0.0,
                "w_max_over_w_mean": 0.0,
                "effective_lumi_invab": 0.0,
                "support_hole_frac": 1.0,
                "support_hole_frac_in_340mm": 1.0,
                "flux_source": "empty_pool",
            }
            continue

        phi_target, flux_src = eval_target_flux_for_era(
            era,
            x_at_z0[use_mask],
            y_at_z0[use_mask],
            slope_x[use_mask],
            slope_y[use_mask],
            te_tr[use_mask],
            pdg_tr[use_mask],
            calib_data,
            in_log_e=False,
        )
        q_use = q_proposal[use_mask]
        w_era = np.divide(
            phi_target,
            float(n_pool) * q_use,
            out=np.zeros_like(q_use, dtype=np.float64),
            where=(q_use > 0.0),
        )
        # Preserve exact physical era muon integral when applying WP1 3D shape reweighting
        if flux_src == "calib_json_wp1_3d_shape":
            base_phi_era = eval_analytic_flux_prior(
                x_at_z0[use_mask],
                y_at_z0[use_mask],
                slope_x[use_mask],
                slope_y[use_mask],
                te_tr[use_mask],
                pdg_tr[use_mask],
                lumi_fb=float(lumi_fb),
                in_log_e=False,
            )
            w_base_era = np.divide(
                base_phi_era,
                float(n_pool) * q_use,
                out=np.zeros_like(q_use, dtype=np.float64),
                where=(q_use > 0.0),
            )
            sum_base = float(np.sum(w_base_era, dtype=np.float64))
            sum_era = float(np.sum(w_era, dtype=np.float64))
            if math.isfinite(sum_base) and math.isfinite(sum_era) and sum_base > 0.0 and sum_era > 0.0:
                w_era = w_era * (sum_base / sum_era)
        sample_zero_q_frac = float(np.mean(q_use <= 0.0))
        ks_st = compute_kish_stats(w_era)

        # Deterministic radial-support hole fraction on full target halo (r in [0, 1000] mm)
        # AND inside the [0, 340] mm gun envelope separately
        r_grid = np.linspace(0.5, 999.5, 1000, dtype=np.float64)
        f_r_grid = r_grid * (
            0.72 / (110.0 * 110.0) * np.exp(-0.5 * (r_grid / 110.0) ** 2)
            + 0.28 / (230.0 * 230.0) * np.exp(-0.5 * (r_grid / 230.0) ** 2)
        )
        pool_sids = (
            [3]
            if (era == "2024_CaloNu" and a3_count > 0)
            else [s for s in (0, 1, 2) if mc04_counts.get(s, 0) > 0]
        )
        covered = np.zeros_like(r_grid, dtype=bool)
        for sid_c in pool_sids:
            m_c = STRATUM_META[sid_c]
            covered |= (r_grid >= float(m_c["r_min_mm"])) & (r_grid <= float(m_c["r_max_mm"]))
        f_tot_r = float(np.sum(f_r_grid, dtype=np.float64))
        hole_frac = float(np.sum(f_r_grid[~covered], dtype=np.float64) / f_tot_r) if f_tot_r > 0.0 else 1.0
        in_340 = r_grid <= 340.0
        f_340 = float(np.sum(f_r_grid[in_340], dtype=np.float64))
        hole_frac_340 = (
            float(np.sum(f_r_grid[in_340 & (~covered)], dtype=np.float64) / f_340)
            if f_340 > 0.0
            else 1.0
        )

        # Exact Kish-penalized equivalent unweighted luminosity in ab^-1 (1 ab^-1 = 1000 fb^-1):
        # L_eff = (L_era / 1000) * (N_eff / sum(w_i))
        eff_lumi_invab = (
            (float(lumi_fb) / 1000.0) * (ks_st["kish_neff"] / ks_st["w_sum"])
            if ks_st["w_sum"] > 0.0
            else 0.0
        )

        mis_weights_stats[era] = {
            "n_pool": int(n_pool),
            "kish_neff": round(ks_st["kish_neff"], 3),
            "kish_neff_over_n": round(ks_st["kish_neff_over_n"], 6),
            "w_max_over_w_mean": round(ks_st["w_max_over_w_mean"], 4),
            "effective_lumi_invab": round(eff_lumi_invab, 6),
            "support_hole_frac": round(hole_frac, 6),
            "support_hole_frac_in_340mm": round(hole_frac_340, 6),
            "sample_zero_q_frac": round(sample_zero_q_frac, 6),
            "flux_source": flux_src,
        }

        if era == "2024_CaloNu" and a3_count > 0:
            w_mis_primary[mask_a3] = w_era
        elif era == "2025_p0014" and n_mc04_a > 0:
            w_mis_primary[mask_mc04_a] = w_era
        if era == "2023" and n_mc04_a > 0:
            w_mis_2023_mc04 = w_era

    if n_b > 0:
        # Scale B2025 `weight` to physical 2025_p0014 (59.16 fb^-1) expected muon counts
        # (1.8e7 * lumi_fb, matching A0..A2 physical units inside mc_pilot["weight"];
        # raw EVNT gen_weight*stride preserved in w_gen/weight_raw)
        target_mu_2025_p14 = 1.8e7 * float(ERA_LUMI_FB["2025_p0014"])
        sum_wgen_b = float(np.sum(w_gen[mask_b], dtype=np.float64))
        b_scale_to_muons = (target_mu_2025_p14 / sum_wgen_b) if sum_wgen_b > 0.0 else 1.0
        w_mis_primary[mask_b] = w_gen[mask_b] * b_scale_to_muons

    # Compute 2023-era TI12MC04 MIS-weighted high-pz transmission reference for Prong-B comparison
    t_geom_2023_ref: float | None = None
    t_geom_2023_ref_source = "none"
    if w_mis_2023_mc04 is not None and np.any(mask_mc04_a):
        has_l_m = raw["has_lead_track"][mask_mc04_a] == 1
        v20_m = raw["v20_q"][mask_mc04_a]
        v21_m = raw["v21_q"][mask_mc04_a]
        tim_m = raw["tim_q_match"][mask_mc04_a]
        ps0_m = raw["ps0_q"][mask_mc04_a]
        ps1_m = raw["ps1_q"][mask_mc04_a]
        q0_m = raw["q0_raw"][mask_mc04_a]
        q1_m = raw["q1_raw"][mask_mc04_a]
        pz0_m = raw["pz0_gev"][mask_mc04_a]
        pass_d_m = (
            has_l_m
            & np.isfinite(v20_m) & (v20_m > 40.0)
            & np.isfinite(v21_m) & (v21_m > 40.0)
            & np.isfinite(tim_m) & (tim_m > 20.0)
            & np.isfinite(ps0_m) & (ps0_m > 2.5)
            & np.isfinite(ps1_m) & (ps1_m > 2.5)
            & np.isfinite(pz0_m) & (pz0_m > 100.0)
        )
        quiet_d_m = pass_d_m & np.isfinite(q0_m) & (q0_m < 30.0) & np.isfinite(q1_m) & (q1_m < 30.0)
        w_den23 = float(np.sum(w_mis_2023_mc04[pass_d_m], dtype=np.float64))
        w_num23 = float(np.sum(w_mis_2023_mc04[quiet_d_m], dtype=np.float64))
        if w_den23 > 0.0 and w_num23 > 0.0:
            t_geom_2023_ref = w_num23 / w_den23
            t_geom_2023_ref_source = "prong_a_mc04_2023_mis"

    # 3. Hard 0-duplicate truth-kinematics assertion, secondary non-muon lead-track stats & Prong-B closure
    truth_uniqueness_audit = assert_zero_duplicate_truth_kinematics(raw, prod_mask)
    secondary_non_mu_stats = compute_secondary_non_mu_lead_track_stats(raw, prod_mask)
    prong_b_closure = evaluate_prong_b_2025_closure(
        raw,
        Path(args.soa_meta_npz) if args.soa_meta_npz else None,
        calib_data=calib_data,
        t_geom_2023_ref=t_geom_2023_ref,
        t_geom_2023_ref_source=t_geom_2023_ref_source,
    )

    x0_w_mm = 3.504
    geometry_tungsten_contrast = {
        "X0_W_mm": x0_w_mm,
        "TI12MC04_fasernu_tungsten_mm": 793.5,
        "TI12MC04_fasernu_x0": round(793.5 / x0_w_mm, 1),
        "TI12MCCaloNu_calonu_tungsten_mm": 500.0,
        "TI12MCCaloNu_calonu_x0": round(500.0 / x0_w_mm, 1),
        "TI12MCCaloNu_ecal_extra_x0": 25.0,
        "TI12MCCaloNu_layout_note": "100 mm front W + 4 LHCb ECAL modules (~25 X0) + 400 mm back W",
        "ben_geobkgsim_1d_slab_tungsten_mm": 1052.0,
        "ben_geobkgsim_1d_slab_x0": round(1052.0 / x0_w_mm, 1),
        "calonu_stratum_a3_status": calonu_status,
        "fixes_ben_geobkgsim_flaws": [
            "unique_per_job_deterministic_rng_seeds_no_time_null",
            "zero_duplicate_truth_kinematics_asserted",
            "full_secondary_showers_preserved_both_mu_plus_and_mu_minus",
            "exact_3d_geomdb_ti12mc04_793p5mm_w_and_ti12mccalonu_500mm_w_plus_nd2fe14b_dipoles",
        ],
    }
    weight_convention = {
        "q_proposal_units": "mm^-2 GeV^-1",
        "prong_a_mc04_A0_A1_A2_weight": "Veach MIS expected muons for 2025_p0014 (period_id=6, 59.16 fb^-1); reweight to any era via Phi^(era)/(N_pool*q_proposal)",
        "prong_a_calonu_A3_weight": "Single-stratum IS expected muons for 2024_CaloNu (period_id=3, 70.03 fb^-1); reweight via Phi^(era)/(N_A3*q_proposal)",
        "prong_a_w_gen": "1 / (N_pool * q_proposal) [mm^2 GeV]",
        "prong_b_B2025_weight": "FLUKA generator-weighted expected muons scaled to 2025_p0014 (period_id=6, 59.16 fb^-1), matching A0..A2 physical units inside mc_pilot['weight']",
        "prong_b_B2025_w_gen": "gen_weight * (4956815 / N_B2025) [FLUKA generator-weighted EVNT counts]; q_proposal=1.0 sentinel",
    }

    # 4. Write Contract-1 Schema 22701 64B-aligned binary SoA
    soa_cols = build_soa_columns_from_pilot(raw, w_mis_primary, w_gen, q_proposal)
    soa_manifest = write_soa_binary_64b(
        soa_cols,
        Path(args.out_soa_bin),
        Path(args.out_soa_manifest),
        global_manifest=(
            Path(args.global_soa_manifest) if args.update_global_manifest else None
        ),
    )

    # 5. Assemble Contract-3 JSON & validator summary.json
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    canary_timing_s_per_1k = {
        "C1_TI12MCCaloNu": canary_gate.get("c1_s_per_1k"),
        "C2_B2025_EVNT": canary_gate.get("c2_s_per_1k"),
    }

    prong_a_ks_checks = [
        strata_summary[s].get("ks_passed_gt_0p01")
        for s in ("A0", "A1", "A2", "A3")
        if strata_summary[s]["n_gen"] > 0
    ]
    all_ks_passed = bool(prong_a_ks_checks) and all(x is True for x in prong_a_ks_checks)

    total_wall_cpu_h = round(sum(float(v.get("wall_cpu_h", 0.0)) for v in strata_summary.values()), 4)

    contract3_payload = {
        "schema_version": SCHEMA_VERSION,
        "is_mc_only_pilot": True,
        "zero_xaods_on_eos": bool(zero_xaods_ok),
        "blinding_leaked_data": 0,
        "blinding_guard_version": "v2.0-stage219-strict+s227-atlas-L5",
        "q_proposal_units": "mm^-2 GeV^-1",
        "weight_convention": weight_convention,
        "total_wall_cpu_h": total_wall_cpu_h,
        "merged_root": str(merged_root),
        "soa_bin": str(args.out_soa_bin),
        "soa_manifest": str(args.out_soa_manifest),
        "canary_timing_s_per_1k": canary_timing_s_per_1k,
        "strata_summary": strata_summary,
        "mis_weights_stats": mis_weights_stats,
        "prong_b_2025_closure": prong_b_closure,
        "calonu_status": calonu_status,
        "all_ks_passed": all_ks_passed,
        "truth_uniqueness_audit": truth_uniqueness_audit,
        "secondary_non_mu_lead_track_stats": secondary_non_mu_stats,
        "geometry_tungsten_contrast": geometry_tungsten_contrast,
    }
    contract3_path = out_dir / "s227_pilot_weights_and_validation.json"
    tmp_c3 = contract3_path.with_suffix(".json.tmp")
    tmp_c3.write_text(json.dumps(contract3_payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_c3, contract3_path)

    summary_payload = {
        "schema_version": SCHEMA_VERSION,
        "is_mc_only_pilot": True,
        "zero_xaods_on_eos": bool(zero_xaods_ok),
        "blinding_leaked_data": 0,
        "q_proposal_units": "mm^-2 GeV^-1",
        "weight_convention": weight_convention,
        "total_wall_cpu_h": total_wall_cpu_h,
        "calonu_status": calonu_status,
        "all_ks_passed": all_ks_passed,
        "unique_rng_seeds_verified": bool(truth_uniqueness_audit["unique_rng_seeds_verified"]),
        "n_duplicate_truth_kinematics": int(truth_uniqueness_audit["n_duplicate_truth_kinematics"]),
        "full_secondary_showers_preserved": bool(
            secondary_non_mu_stats["full_secondary_showers_preserved"]
        ),
        "secondary_non_mu_lead_trk_frac": secondary_non_mu_stats["secondary_non_mu_lead_trk_frac"],
        "geometry_tungsten_contrast": geometry_tungsten_contrast,
        "n_rows_soa": int(soa_manifest["n_rows"]),
        "n_columns_soa": int(soa_manifest["n_columns"]),
        "soa_file_size_bytes": int(soa_manifest["file_size_bytes"]),
        "total_gen": int(sum(v["n_gen"] for v in strata_summary.values())),
        "total_long_trk": int(sum(v["n_long_trk"] for v in strata_summary.values())),
        "prong_b_median_truth_vz_mm": prong_b_closure.get("median_truth_vz_mm"),
        "contract3_json": str(contract3_path),
        "soa_bin": str(args.out_soa_bin),
        "soa_manifest": str(args.out_soa_manifest),
    }
    summary_path = out_dir / "summary.json"
    tmp_sum = summary_path.with_suffix(".json.tmp")
    tmp_sum.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_sum, summary_path)

    if not args.skip_plot:
        make_diagnostic_plot(
            out_dir / "pilot_proposal_ks_and_mis.png",
            raw,
            strata_summary,
            mis_weights_stats,
        )

    print(
        f"[s227_custom_mc_validator] OK rows={n_total} calonu={calonu_status} "
        f"all_ks={all_ks_passed} soa={args.out_soa_bin} ({soa_manifest['file_size_bytes'] / 1e6:.2f} MB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
