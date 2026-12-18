#!/usr/bin/env python3
"""
s228_p1_epsreco_and_vr_closure.py — Stage 228 WP3:
P1 4-Factor B_geom = P_1 * P_2 * eps_reco * eps_cuts, Analytic 8-Module ATLAS
SCT Active Wafer Acceptance, Smooth Regularized eps_reco(r, phi, p_z, theta, q,
era, geom, 3ST/4ST), Rao-Blackwellized FP64 GPU Ray-Tracer f^(2) (Exact CaloNu
400 mm W / 140.31 X0 Override), Non-Circular VR1/VR2 Closure (with Disjoint-CR
VetoGm Cross-Talk p_{01,GM}), 2-Fold Cross-Fitted RB-CV + MFIS Estimator,
Exact 3-Era 2022-24 & Run-3 B_geom, and WP4 Cell LUT.

Strict 3-Env Isolation:
  --stage stage1_extract : Env A (LCG_109, 1-core CPU, lazy uproot) -> staged .npz
  --stage stage1_gpu     : Env B (LCG_109_cuda, T4, ZERO import ROOT) -> LUT, parity, VR1/VR2, mfis_proposal.npz
  --stage stage2         : Env B (LCG_109_cuda, T4, ZERO import ROOT) -> RB-CV+MFIS, VR1/VR2, LUT, TSV/JSON, 4 PNGs
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/xcheng_s228_cache/cupy_cache")

import argparse, csv, glob, hashlib, json, math, sys, time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import beta as scipy_beta, chi2 as scipy_chi2

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from s227_mfmc_geom_muon import (  # noqa: E402
    FNB_X_MAX_MM, FNB_X_MIN_MM, FNB_Y_MAX_MM, FNB_Y_MIN_MM, N_ANALYSIS_BINS,
    VETOGM_LIVE_LUMI_FB, VN_CENTER_X_MM, VN_CENTER_Y_MM,
    VN_X_MAX_MM, VN_X_MIN_MM, VN_Y_MAX_MM, VN_Y_MIN_MM, Z_GEN_PLANE_MM,
    FaserFieldTable, _CUDA_RAYTRACER_SRC as _S227_CUDA_SRC,
    _assign_analysis_bin_30, _configure_strict_fp64_torch, _release_gpu_pools,
    _rng_gauss2_vec, _rng_uniform01_vec, crossfit_mfmc_estimate,
    eval_analytic_flux_prior, eval_target_flux_for_era, eval_total_bfield_cpu,
    load_faser_field_table, mc_gamma_poisson_ul,
)
from s227_unified_bkg_engine import (  # noqa: E402
    FLAG_BLIND_L2, FLAG_BLIND_L3, FLAG_BLIND_L4, FLAG_BLINDED_NOPS23,
    FLAG_DEAD_VN_HV, FLAG_IS_MC, FLAG_IS_W1_PROMPT2H, FLAG_PASS_KIN_SR_NOM, FLAG_VETOGM_ACTIVE,
    REG_KIN_SR, REG_RELAXED_SR_ONLY, REG_VR_OUTER_ATLAS,
    RUN22_24_GEOM_LUMI_FB, RUN3_GEOM_LUMI_FB,
    compute_calibrated_vetogm_dt_arrays, extract_vetogm_offsets_map,
    load_s227_soa, load_transfer_tensors_4st,
)

# ---------------------------------------------------------------------------
# 1. Locked Constants, Exact CaloNu/SCT Overrides & Statistical Helpers
# ---------------------------------------------------------------------------
SCHEMA_VERSION = 22803
DEFAULT_CACHE_DIR = Path("/tmp/xcheng_s228_cache")
DEFAULT_OUT_DIR = REPO_DIR / "workbook" / "stage228_study" / "p1_epsreco_vr"
DEFAULT_S227_CALIB = REPO_DIR / "workbook" / "stage227_study" / "hardware_and_flux" / "s227_hardware_and_flux_calib.json"
DEFAULT_S227_VETOGM_TSV = REPO_DIR / "workbook" / "stage227_study" / "hardware_and_flux" / "vetogm_per_run_calib.tsv"
DEFAULT_S227_ATLAS_SUMMARY = REPO_DIR / "workbook" / "stage227_study" / "atlas_and_benchmark" / "summary.json"
DEFAULT_STAGE15_DIR = Path("/eos/home-x/xcheng/FASER/geoRotation_test_results/stage15_fasernu04_material")
DEFAULT_STAGE16_DIR = Path("/eos/home-x/xcheng/FASER/geoRotation_test_results/stage16_matrix/mc24_mu_merge")
DEFAULT_GRL_DIR = Path("/cvmfs/faser.cern.ch/repo/sw/runlist/v10")

# CaloNu00.gdml tag 107961 exact override (20 SS + 100 W + 10 Al + 132 Pb + 10 Al + 300 W + 20 SS -> 400 mm W, 140.31 X0)
CALONU_S228_W_MM = 400.0
CALONU_S228_TOTAL_X0 = 40.0 / 17.57 + 400.0 / 3.50 + 20.0 / 88.97 + 132.0 / 5.612
CALONU_S228_EFF_X0_MM = 1041.71 / CALONU_S228_TOTAL_X0
CALONU_S228_DEDX = 0.00124
FASERNU_S228_EFF_X0_MM = 1041.71 / 231.32125824616667
FASERNU_S228_DEDX = 0.00185

# Exact 8-module ATLAS SCT active wafer bounds (arXiv:2112.01116, synced with s228_phys_and_mc_extractor.cxx:144-150)
SCT_HALF_X, SCT_HALF_Y, SCT_SEAM_HALF, SCT_ROW_GAP_Y = 128.10, 127.12, 1.00, 63.56
VN_CAD_EDGES = (VN_X_MIN_MM, VN_X_MAX_MM, VN_Y_MIN_MM, VN_Y_MAX_MM)
VN_ENV_SHIFT_MM = 10.0

RUN22_24_TOTAL_FB = float(sum(RUN22_24_GEOM_LUMI_FB.values()))
RUN3_TOTAL_FB = float(sum(RUN3_GEOM_LUMI_FB.values()))
RUN25_26_FASERNU_FB = float(RUN3_GEOM_LUMI_FB["2024_noCaloNu"] - RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"])

EPS4_STAGES = ("all", "P1_missVN", "P2_enterTrk", "P2_enterTrk_oct",
               "P3_reco", "P3_reco_oct", "P4_cuts", "P4_cuts_oct", "ltge1_all")
EPS4_R_EDGES = np.array([0, 70, 80, 85, 90, 95, 100, 105, 110, 120, 135, 150, 165, 180, 220], dtype=np.float64)
EPS4_PZ_EDGES = np.array([0, 25, 50, 100, 200, 400, 800, 1500, 1.0e9], dtype=np.float64)
EPS4_TH_EDGES = np.array([0, 5, 15, 25, 35, 45, 300], dtype=np.float64)
EPS4_R2D_EDGES = np.linspace(0.0, 220.0, 45, dtype=np.float64)
EPS4_PHI2D_EDGES = np.linspace(-math.pi, math.pi, 37, dtype=np.float64)
EPS4_PZ2D_EDGES = np.array([0, 25, 50, 100, 150, 200, 300, 500, 1000, 2000, 5000], dtype=np.float64)
EPS4_TH2D_EDGES = np.array([0, 5, 10, 15, 20, 25, 35, 45, 60, 80, 100, 150, 300], dtype=np.float64)

ERA3_NAMES = ("2022_2023", "2024_noCaloNu", "2024_CaloNu")
ERA3_ROOT_TAGS = ("2223", "24nocn", "24cn")
CALIB_SUBERA_WEIGHTS: dict[str, tuple[tuple[str, float], ...]] = {
    "2022_2023": (("2022", 23.0 / 66.045139), ("2023", 43.045139 / 66.045139)),
    "2024_noCaloNu": (("2024_preCaloNu", 101.0 / 123.0), ("2024_postCaloNu", 22.0 / 123.0)),
    "2024_CaloNu": (("2024_CaloNu", 1.0),),
    "2025_2026": (("2025", 172.0 / 254.0), ("2026", 82.0 / 254.0)),
}
VR1_OUTER_EDGES = np.array([165.0, 172.0, 179.0, 186.0, 193.0, 200.0], dtype=np.float64)
VR1_GM_EDGES = np.array([100.0, 112.5, 125.0, 137.5, 150.0], dtype=np.float64)
VR1_2224_EDGES = np.array([100.0, 110.0, 120.0, 135.0, 150.0, 165.0, 180.0, 200.0], dtype=np.float64)

LUT_RMAX_EDGES = np.array([0, 70, 80, 85, 95, 100, 105, 110, 115, 120, 125, 135, 150, 165, 180, 210], dtype=np.float64)
LUT_PZ_EDGES = np.array([100.0, 200.0, 400.0, 800.0, 1.0e9], dtype=np.float64)
LUT_TH_EDGES = np.array([0.0, 10.0, 18.0, 25.0, 35.0, 45.0], dtype=np.float64)
LUT_PHI_EDGES = np.linspace(-math.pi, math.pi, 9, dtype=np.float64)
LUT_ERA_LABELS = ("2022_2023", "2024_noCaloNu", "2024_CaloNu", "2025_2026")

S227_VR1_REF = {
    "outer_obs": np.array([283221.0, 49058.0, 827.0, 180.0, 154.0]),
    "outer_w2": np.array([16213957.0, 2798216.0, 49559.0, 9070.0, 9018.0]),
    "outer_pred": np.array([3556270.18, 4244886.38, 4938073.23, 5627679.86, 6133963.63]),
    "gm_obs": np.array([1522.0, 34936.0, 54838.0, 40448.0]),
    "gm_pred": np.array([25990.31, 59628.78, 114013.36, 207856.02]),
}
S227_VR2_REF = {"labels": ("gm0_only", "gm1_only", "gm0_and_gm1"),
                "obs": np.array([125298.0, 11204.0, 20.0]), "pred": np.array([387419.01, 129120.96, 0.0])}

WP_SPECS: tuple[dict[str, Any], ...] = (
    {"id": "WP0_q30", "coord": "circle", "r_max": 95.0, "r_ift": 95.0, "r_vn": 120.0, "d_in_vn": -999.0, "d_in_box": -999.0, "theta": 25.0, "pz_min": 100.0, "q_vn": 30.0},
    {"id": "WP0_q40", "coord": "circle", "r_max": 95.0, "r_ift": 95.0, "r_vn": 120.0, "d_in_vn": -999.0, "d_in_box": -999.0, "theta": 25.0, "pz_min": 100.0, "q_vn": 40.0},
    {"id": "WP1_box_q30", "coord": "box_aligned", "r_max": 210.0, "r_ift": 180.0, "r_vn": 280.0, "d_in_vn": 65.0, "d_in_box": 55.0, "theta": 45.0, "pz_min": 100.0, "q_vn": 30.0},
    {"id": "WP1_box_q40", "coord": "box_aligned", "r_max": 210.0, "r_ift": 180.0, "r_vn": 280.0, "d_in_vn": 65.0, "d_in_box": 55.0, "theta": 45.0, "pz_min": 100.0, "q_vn": 40.0},
    {"id": "WP2_circle_q30", "coord": "circle", "r_max": 210.0, "r_ift": 95.0, "r_vn": 110.0, "d_in_vn": -999.0, "d_in_box": -999.0, "theta": 45.0, "pz_min": 100.0, "q_vn": 30.0},
    {"id": "WP2_circle_q40", "coord": "circle", "r_max": 210.0, "r_ift": 95.0, "r_vn": 110.0, "d_in_vn": -999.0, "d_in_box": -999.0, "theta": 45.0, "pz_min": 100.0, "q_vn": 40.0},
)


def clopper_pearson(k: float, n: float, alpha: float = 0.31731050786291415) -> tuple[float, float, float]:
    """Exact 1-sigma (68.27% CL) Clopper-Pearson binomial CI in FP64."""
    kf, nf = max(0.0, float(k)), max(0.0, float(n))
    if nf <= 0.0:
        return float("nan"), float("nan"), float("nan")
    kf = min(kf, nf)
    lo = 0.0 if kf <= 0.0 else float(scipy_beta.ppf(0.5 * alpha, kf, nf - kf + 1.0))
    hi = 1.0 if kf >= nf else float(scipy_beta.ppf(1.0 - 0.5 * alpha, kf + 1.0, nf - kf))
    return float(kf / nf), lo, hi


def baker_cousins_pull(obs: np.ndarray, pred: np.ndarray, var_tot: np.ndarray,
                       obs_w2: np.ndarray | None = None, w_def: float = 1.0) -> tuple[float, np.ndarray, float]:
    """Signed overdispersed pull & chi2 p-value for weighted Data vs MC+syst."""
    o = np.maximum(np.asarray(obs, dtype=np.float64), 0.0)
    m = np.maximum(np.asarray(pred, dtype=np.float64), 0.0)
    v = np.maximum(np.asarray(var_tot, dtype=np.float64), 0.0)
    w2 = np.maximum(np.asarray(obs_w2, dtype=np.float64), 0.0) if obs_w2 is not None else o.copy()
    w_eff = np.where(o > 0.0, np.maximum(w2 / np.maximum(o, 1e-12), 1.0), max(float(w_def), 1.0))
    sig2 = np.maximum(w_eff * np.maximum(m, o) + v, w_eff * w_eff)
    pulls = np.where((o == 0.0) & (m == 0.0), 0.0, (o - m) / np.sqrt(sig2))
    dev = float(np.sum(pulls * pulls))
    return dev, pulls, float(scipy_chi2.sf(dev, max(int(o.size), 1)))


def signed_wafer_margin_mm(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Signed inward distance [mm] to nearest 8-module ATLAS SCT active-wafer edge or dead seam."""
    ax, ay = np.abs(x), np.abs(y)
    return np.minimum.reduce([
        SCT_HALF_X - ax, SCT_HALF_Y - ay, ax - SCT_SEAM_HALF,
        ay - SCT_SEAM_HALF, np.abs(ay - SCT_ROW_GAP_Y) - SCT_SEAM_HALF,
    ])


def in_sct_active_wafer(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.isfinite(x) & np.isfinite(y) & (signed_wafer_margin_mm(x, y) >= 0.0)


def write_tsv(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(header)
        w.writerows(rows)


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf and numpy scalars to strict RFC-8259 JSON values."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _eval_calibrated_era_flux(
    era_group: str, x: np.ndarray, y: np.ndarray, sx: np.ndarray, sy: np.ndarray,
    e: np.ndarray, q: np.ndarray, calib: Mapping[str, Any], *, lumi_fb: float = 1.0,
) -> np.ndarray:
    """Evaluate lumi/run-weighted calibrated 5D flux over exact sub-era keys (asserting zero silent miss)."""
    sub_specs = CALIB_SUBERA_WEIGHTS.get(era_group, ((era_group, 1.0),))
    eras_dict = calib.get("flux_5d_by_era", {}).get("eras", {}) if isinstance(calib, Mapping) else {}
    if eras_dict:
        missing = [se for se, _ in sub_specs if se not in eras_dict]
        if missing:
            raise KeyError(f"Calibrated flux sub-era(s) {missing} missing from flux_5d_by_era['eras'] ({list(eras_dict.keys())})")
    out = np.zeros_like(np.asarray(x, dtype=np.float64), dtype=np.float64)
    for se, w_sub in sub_specs:
        out += float(w_sub) * eval_target_flux_for_era(se, x, y, sx, sy, e, q, calib, lumi_fb=lumi_fb)
    return out


def _load_vetogm_calib(calib: Mapping[str, Any], tsv_path: Path) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    if tsv_path.is_file():
        with open(tsv_path, "r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                try:
                    rn = int(row["run"])
                except (KeyError, ValueError):
                    continue
                v0 = row.get("gm0_valid", "").lower() == "true"
                v1 = row.get("gm1_valid", "").lower() == "true"
                t0 = float(row["gm0_t0_ns"]) if (v0 and row.get("gm0_t0_ns", "")) else float("nan")
                t1 = float(row["gm1_t0_ns"]) if (v1 and row.get("gm1_t0_ns", "")) else float("nan")
                out[rn] = {"gm0_t0_ns": t0, "gm1_t0_ns": t1, "valid": v0 or v1}
    return out if out else dict(extract_vetogm_offsets_map(calib))


# ---------------------------------------------------------------------------
# 2. Stage 1 Extract (Env A LCG_109 ONLY — Lazy uproot -> Compact .npz)
# ---------------------------------------------------------------------------
def run_stage1_extract(args: argparse.Namespace) -> None:
    import uproot  # lazy import: NEVER executed in Env B!

    t0 = time.perf_counter()
    out_npz = Path(args.staged_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "mc_sample_groups": [], "has_data2224_vr1": False,
        "has_mfis_pilot": False, "has_e4st": False, "has_stage15_wafer": False,
        "has_stage16_4st": False, "bookkeeping": {}, "stage15_wafer_bounds": {}, "stage16_3st_4st": {},
    }

    mc_root = Path(args.mc_root)
    if mc_root.is_file():
        with uproot.open(mc_root) as f:
            keys = list(f.keys(cycle=False))
            sgs = sorted({k.split("eps4_", 1)[1].split("/")[0] for k in keys if k.startswith("eps4_")})
            meta["mc_sample_groups"] = sgs
            for sg in sgs:
                bk = f"mc_bookkeeping/h_mc_bookkeeping_{sg}"
                if bk in f:
                    v = np.asarray(f[bk].values(flow=False), dtype=np.float64)
                    meta["bookkeeping"][sg] = {
                        "n_total": float(v[0]), "n_lt0": float(v[1]), "n_lt0_truth_ok": float(v[2]),
                        "n_ltge1": float(v[3]), "n_ltge1_truth_ok": float(v[4]),
                        "n_has_truth_st": float(v[5]), "n_has_hitset": float(v[6]), "n_has_down_veto": float(v[7]),
                        "frac_truth_ok_lt0": float(v[2] / v[1]) if v[1] > 0 else 1.0,
                    }
                h4 = f"eps4_{sg}/h_eps4_4d_{sg}"
                if h4 in f:
                    arrays[f"eps4d__{sg}"] = np.asarray(f[h4].values(flow=False), dtype=np.float64).reshape((9, 2, 14, 8, 6))
                for proj, shp in (("r_phi", (44, 36)), ("r_pz", (44, 10)), ("r_theta", (44, 12)), ("xs1_ys1", (60, 60))):
                    cube, ok = np.zeros((9, 2, shp[0], shp[1]), dtype=np.float64), False
                    for si, stg in enumerate(EPS4_STAGES):
                        for qi, ql in enumerate(("mup", "mum")):
                            hk = f"eps4_{sg}/h_eps4_{proj}_{sg}_{stg}_{ql}"
                            if hk in f:
                                cube[si, qi] = np.asarray(f[hk].values(flow=False), dtype=np.float64)
                                ok = True
                    if ok:
                        arrays[f"eps2d_{proj}__{sg}"] = cube
            # Extract pure track-quality + down-scintillator efficiency vs r_max from t_mc_fake (NO WP0 kinematic cuts!)
            if "t_mc_fake" in f:
                tf = f["t_mc_fake"]
                q_need = ["is_lead", "sample_id", "prescale", "has_down_veto", "r_max",
                          "n_layers", "ndof", "chi2_ndf", "v20_q", "v21_q", "tim_q", "ps0_q", "ps1_q"]
                if all(b in tf.keys() for b in q_need):
                    q_den = np.zeros(14, dtype=np.float64)
                    q_num = np.zeros(14, dtype=np.float64)
                    for ch in tf.iterate(q_need, step_size=500_000, library="np"):
                        m_mu = (np.asarray(ch["is_lead"]) != 0) & (np.asarray(ch["sample_id"]) < 300)
                        if not np.any(m_mu):
                            continue
                        rm = np.asarray(ch["r_max"][m_mu], dtype=np.float64)
                        ps = np.asarray(ch["prescale"][m_mu], dtype=np.float64)
                        ps = np.where(np.isfinite(ps) & (ps > 0.0), ps, 1.0)
                        fin_r = np.isfinite(rm) & (rm >= 0.0) & (rm < 220.0)
                        if not np.any(fin_r):
                            continue
                        ir = np.clip(np.searchsorted(EPS4_R_EDGES, rm[fin_r], side="right") - 1, 0, 13)
                        hdv = np.asarray(ch["has_down_veto"][m_mu][fin_r]) != 0
                        sc_ok = (~hdv) | (
                            (np.asarray(ch["v20_q"][m_mu][fin_r], dtype=np.float64) > 40.0)
                            & (np.asarray(ch["v21_q"][m_mu][fin_r], dtype=np.float64) > 40.0)
                            & (np.asarray(ch["tim_q"][m_mu][fin_r], dtype=np.float64) > 20.0)
                            & (np.asarray(ch["ps0_q"][m_mu][fin_r], dtype=np.float64) > 2.5)
                            & (np.asarray(ch["ps1_q"][m_mu][fin_r], dtype=np.float64) > 2.5)
                        )
                        ql_ok = (
                            sc_ok & (np.asarray(ch["n_layers"][m_mu][fin_r]) >= 7)
                            & (np.asarray(ch["ndof"][m_mu][fin_r], dtype=np.float64) >= 9.0)
                            & (np.asarray(ch["chi2_ndf"][m_mu][fin_r], dtype=np.float64) < 15.0)
                        )
                        w_f = ps[fin_r]
                        np.add.at(q_den, ir, w_f)
                        np.add.at(q_num, ir[ql_ok], w_f[ql_ok])
                    if np.sum(q_den) > 0.0:
                        arrays["qual_scint_den_r"] = q_den
                        arrays["qual_scint_num_r"] = q_num

    d2224_root = Path(args.data2224_root)
    if d2224_root.is_file():
        with uproot.open(d2224_root) as f:
            rm_c = np.zeros((3, 2, 2, 220), dtype=np.float64)
            rp_c = np.zeros((3, 2, 2, 20, 36), dtype=np.float64)
            ok = False
            for ei, (etag, ename) in enumerate(zip(ERA3_ROOT_TAGS, ERA3_NAMES)):
                for si, sl in enumerate(("lt1", "tight")):
                    for vi, vl in enumerate(("quiet_vn", "all")):
                        k1 = f"vr1/h_vr1_rmax_{etag}_{sl}_{vl}"
                        if k1 not in f:
                            k1 = f"vr1/h_vr1_rmax_{ename}_{sl}_{vl}"
                        k2 = f"vr1/h_vr1_rphi_{etag}_{sl}_{vl}"
                        if k2 not in f:
                            k2 = f"vr1/h_vr1_rphi_{ename}_{sl}_{vl}"
                        if k1 in f:
                            rm_c[ei, si, vi] = np.asarray(f[k1].values(flow=False), dtype=np.float64)
                            ok = True
                        if k2 in f:
                            rp_c[ei, si, vi] = np.asarray(f[k2].values(flow=False), dtype=np.float64)
            if not ok:
                raise RuntimeError(f"data2224_root exists ({d2224_root}) but matched 0 vr1/h_vr1_rmax_* histograms!")
            arrays["data2224_vr1_rmax"], arrays["data2224_vr1_rphi"] = rm_c, rp_c
            meta["has_data2224_vr1"] = True

    def _extract_tree(root_p: Path, tname: str, cols: Sequence[str], prefix: str, flag_k: str, n_k: str) -> None:
        if not root_p.is_file():
            return
        with uproot.open(root_p) as f:
            if tname not in f:
                return
            t = f[tname]
            avail = [c for c in cols if c in t.keys()]
            for c, arr in t.arrays(avail, library="np").items():
                arrays[f"{prefix}__{c}"] = np.asarray(arr)
            meta[flag_k], meta[n_k] = True, int(t.num_entries)

    _extract_tree(
        Path(args.pilot_root), "s228_pilot",
        ("run", "event_id", "stratum_id", "is_calonu_geom", "is_canary", "truth_pdg", "has_truth_st",
         "longTracks", "has_lead_track", "charge", "n_layers", "ndof", "chi2_ndf", "theta_mrad", "phi_rad",
         "r_max", "r_ift", "x_ift", "y_ift", "r_vn", "x_vn", "y_vn", "q0_raw", "q1_raw", "q0_red", "q1_red",
         "gm0_q_raw", "gm1_q_raw", "v20_q", "v21_q", "tim_q_match", "ps0_q", "ps1_q", "pz0_gev", "p0_gev",
         "truth_e_gev", "truth_px_gev", "truth_py_gev", "truth_pz_gev", "truth_vx_mm", "truth_vy_mm", "truth_vz_mm",
         "truth_tx", "truth_ty", "truth_sx", "truth_sy", "log_q_stratum_slope", "log_q_mfis_slope", "log_q_mfis_asin",
         "truth_st1_x", "truth_st1_y", "truth_st2_x", "truth_st2_y", "truth_st3_x", "truth_st3_y"),
        "pilot", "has_mfis_pilot", "n_pilot_entries",
    )
    _extract_tree(
        Path(args.e4st_root), "s228_e4st",
        ("longTracks", "has_lead_track", "r_max", "r_ift", "pz0_gev", "theta_mrad", "charge", "n_layers", "ndof", "chi2_ndf",
         "longTracks_4st", "has_lead_4st", "r_max_4st", "r_max_s123_4st", "r_ift_4st", "pz0_4st", "theta_4st",
         "charge_4st", "n_layers_4st", "ndof_4st", "chi2_ndf_4st", "truth_pz_gev", "truth_px_gev", "truth_py_gev",
         "truth_pdg", "truth_vx_mm", "truth_vy_mm", "truth_vz_mm",
         "truth_st1_x", "truth_st1_y", "truth_st2_x", "truth_st2_y", "truth_st3_x", "truth_st3_y"),
        "e4st", "has_e4st", "n_e4st_entries",
    )

    # Empirical SCT wafer bounds from stage15 hits_micro (strided directly over shards, <= 16 files)
    s15_cand = sorted(
        glob.glob(str(Path(args.stage15_dir) / "canary" / "shards" / "*" / "*.root"))
        + glob.glob(str(Path(args.stage15_dir) / "batches" / "*" / "shards" / "*" / "*.root"))
        + glob.glob(str(Path(args.stage15_dir) / "shards" / "*" / "*.root"))
    )
    s15_pick = s15_cand[:: max(1, len(s15_cand) // 16)][:16] if s15_cand else []
    s15_xs, s15_ys = [], []
    for fp in s15_pick:
        try:
            with uproot.open(fp) as f:
                if "hits_micro" in f and all(b in f["hits_micro"].keys() for b in ("sihit_x_F_mm", "sihit_y_F_mm")):
                    d = f["hits_micro"].arrays(["sihit_x_F_mm", "sihit_y_F_mm"], library="np")
                    s15_xs.append(np.asarray(d["sihit_x_F_mm"], dtype=np.float64))
                    s15_ys.append(np.asarray(d["sihit_y_F_mm"], dtype=np.float64))
        except Exception:
            continue
    if s15_xs:
        xh, yh = np.concatenate(s15_xs), np.concatenate(s15_ys)
        fin = np.isfinite(xh) & np.isfinite(yh)
        xh, yh = xh[fin], yh[fin]
        if xh.size > 0:
            meta["has_stage15_wafer"] = True
            meta["stage15_wafer_bounds"] = {
                "n_hits_sampled": int(xh.size), "n_files_sampled": len(s15_xs),
                "x_min_mm": float(np.min(xh)), "x_max_mm": float(np.max(xh)),
                "y_min_mm": float(np.min(yh)), "y_max_mm": float(np.max(yh)),
                "abs_x_p999_mm": float(np.quantile(np.abs(xh), 0.999)),
                "abs_y_p999_mm": float(np.quantile(np.abs(yh), 0.999)),
                "frac_in_analytic_sct": float(np.mean(in_sct_active_wafer(xh, yh))),
            }

    # Stage 16 matrix 3ST vs 4ST summary (strided evenly across shards/*/*.root, <= 25 files)
    r16 = np.array([0.0, 70.0, 85.0, 95.0, 100.0, 105.0, 120.0, 150.0], dtype=np.float64)
    c3, c4, n16 = np.zeros(7), np.zeros(7), 0
    s16_cand = sorted(
        glob.glob(str(Path(args.stage16_dir) / "shards" / "*" / "*.root"))
        + glob.glob(str(Path(args.stage16_dir) / "*.root"))
    )
    s16_files = s16_cand[:: max(1, len(s16_cand) // 25)][:25] if s16_cand else []
    for fp in s16_files:
        try:
            with uproot.open(fp) as f:
                if "mc24_tracks" not in f:
                    continue
                tk = f["mc24_tracks"]
                need = [b for b in ("r_max_mm", "in_st0", "in_st1", "in_st2", "in_st3") if b in tk.keys()]
                if "r_max_mm" not in need or "in_st0" not in need:
                    continue
                d = tk.arrays(need, library="np")
                rm = np.asarray(d["r_max_mm"], dtype=np.float64)
                s123 = (np.asarray(d.get("in_st1", np.ones_like(rm))) > 0) & (np.asarray(d.get("in_st2", np.ones_like(rm))) > 0) & (np.asarray(d.get("in_st3", np.ones_like(rm))) > 0)
                c3 += np.histogram(rm[s123], bins=r16)[0]
                c4 += np.histogram(rm[s123 & (np.asarray(d["in_st0"]) > 0)], bins=r16)[0]
                if "mc24_events" in f:
                    n16 += int(f["mc24_events"].num_entries)
        except Exception:
            continue
    if np.sum(c3) > 0:
        meta["has_stage16_4st"] = True
        meta["stage16_3st_4st"] = {
            "n_files_sampled": len(s16_files), "n_events": int(n16), "r_edges_mm": r16.tolist(),
            "counts_3st": c3.tolist(), "counts_4st": c4.tolist(),
            "ratio_4st_over_3st": [float(a / b) if b > 0 else float("nan") for a, b in zip(c4, c3)],
        }

    meta["grl_v10_check"] = {
        str(yr): {"path": str(DEFAULT_GRL_DIR / f"faser_goodrunlist_{yr}_physics.json"),
                  "exists": (DEFAULT_GRL_DIR / f"faser_goodrunlist_{yr}_physics.json").is_file()}
        for yr in (2022, 2023, 2024)
    }
    meta["extract_wall_s"] = round(time.perf_counter() - t0, 3)
    arrays["meta_json"] = np.array(json.dumps(_sanitize_json(meta), sort_keys=True, allow_nan=False), dtype=np.str_)
    np.savez_compressed(out_npz, **arrays)
    print(f"[stage1_extract] Wrote {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB) in {meta['extract_wall_s']:.2f} s; "
          f"groups={len(meta['mc_sample_groups'])}, data2224={meta['has_data2224_vr1']}, "
          f"pilot={meta['has_mfis_pilot']}, e4st={meta['has_e4st']}")


# ---------------------------------------------------------------------------
# 3. 4-Factor Decomposition, Era/Geom/Charge/3ST-4ST Slices & Smooth LUT
# ---------------------------------------------------------------------------
def _load_staged_npz(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with np.load(path, allow_pickle=False) as npz:
        return ({k: npz[k] for k in npz.files if k != "meta_json"},
                json.loads(str(npz["meta_json"].item())) if "meta_json" in npz else {})


def _sum_eps(staged: Mapping[str, np.ndarray], groups: Sequence[str], prefix: str, shape: tuple[int, ...]) -> np.ndarray | None:
    acc: np.ndarray | None = None
    for g in groups:
        k = f"{prefix}__{g}"
        if k in staged:
            arr = np.asarray(staged[k], dtype=np.float64)
            acc = arr.copy() if acc is None else (acc + arr)
    return acc if acc is not None else (np.zeros(shape, dtype=np.float64) if prefix == "eps4d" else None)


def build_eps_reco_factors_and_lut(staged: Mapping[str, np.ndarray], meta: Mapping[str, Any], out_dir: Path) -> dict[str, Any]:
    sgs = list(meta.get("mc_sample_groups", []))
    wide_mu = [g for g in ("pg_100084_85", "pg_100116_17", "pg_100120", "pg_100123", "pg_100124",
                           "fluka_210012", "fluka_210013", "fluka_210017") if g in sgs]
    all_mu = [g for g in ("pg_100047_48", "pg_100049_50") if g in sgs] + wide_mu
    c_all = _sum_eps(staged, all_mu, "eps4d", (9, 2, 14, 8, 6))
    assert c_all is not None

    slice_defs = (
        ("combined_all_mu", "all_mu", all_mu, None, "full_r_0_220"),
        ("combined_wide_mu", "wide_r_mu", wide_mu, None, "covers_r_80_220_theta_100"),
        ("era_2022_fluka210013", "era", [g for g in ("fluka_210013", "pg_100084_85") if g in sgs], None, "2022_TCL6+mc22_large_r"),
        ("era_2023_100123_210012", "era", [g for g in ("pg_100123", "fluka_210012") if g in sgs], None, "2023_wide_theta+FLUKA"),
        ("era_2024_100124", "era", [g for g in ("pg_100124",) if g in sgs], None, "2024_wide_theta"),
        ("geom_FASERnu_100047_48", "geom", [g for g in ("pg_100047_48",) if g in sgs], None, "r_prod<=100mm_theta<=5mrad_only"),
        ("geom_CaloNu_100049_50", "geom", [g for g in ("pg_100049_50",) if g in sgs], None, "r_prod<=100mm_theta<=5mrad_only"),
        ("charge_mup", "charge", all_mu, 0, "mu+_all_samples"),
        ("charge_mum", "charge", all_mu, 1, "mu-_all_samples"),
    )
    rows_tsv: list[list[Any]] = []
    slices: dict[str, dict[str, Any]] = {}
    rc_14 = 0.5 * (EPS4_R_EDGES[:-1] + EPS4_R_EDGES[1:])
    fmtf = lambda v: f"{v:.6f}" if math.isfinite(v) else "nan"

    for sname, saxis, grps, qi, note in slice_defs:
        arr = _sum_eps(staged, grps, "eps4d", (9, 2, 14, 8, 6))
        assert arr is not None
        rp = np.sum(arr[:, qi] if qi is not None else np.sum(arr, axis=1), axis=(2, 3))
        rp[4], rp[5] = np.minimum(rp[4], rp[2]), np.minimum(rp[5], rp[3])
        rp[6], rp[7] = np.minimum(rp[6], rp[4]), np.minimum(rp[7], rp[5])
        er_l, lo_l, hi_l = [], [], []
        for ir in range(14):
            n0, n1, n2c, n2o, n3c, n3o, n4o = (float(rp[j, ir]) for j in (0, 1, 2, 3, 4, 5, 7))
            p1, _, _ = clopper_pearson(n1, n0)
            p2c, _, _ = clopper_pearson(n2c, n0)
            p2o, _, _ = clopper_pearson(n2o, n0)
            e3c, _, _ = clopper_pearson(n3c, n2c)
            e3o, e3l, e3h = clopper_pearson(n3o, n2o)
            e4o, e4l, e4h = clopper_pearson(n4o, n3o)
            er_l.append(e3o); lo_l.append(e3l); hi_l.append(e3h)
            if n0 > 0.0:
                rows_tsv.append([sname, saxis, f"{EPS4_R_EDGES[ir]:.0f}-{EPS4_R_EDGES[ir+1]:.0f}",
                                 f"{n0:.0f}", f"{n2c:.0f}", f"{n2o:.0f}", f"{n3o:.0f}", f"{n4o:.0f}",
                                 fmtf(p1), fmtf(p2c), fmtf(p2o), fmtf(e3c), fmtf(e3o), fmtf(e3l), fmtf(e3h),
                                 fmtf(e4o), fmtf(e4l), fmtf(e4h), note])
        slices[sname] = {"r_centers_mm": rc_14.tolist(), "eps_reco_oct": er_l, "eps_reco_oct_lo": lo_l,
                         "eps_reco_oct_hi": hi_l, "n_p2_oct": rp[3].tolist(), "n_p3_oct": rp[5].tolist(),
                         "n_all": rp[0].tolist(), "note": note}

    comp_34: dict[str, Any] = {"source": "stage226_fallback", "r_edges_mm": [70, 85, 95, 100, 105, 115, 135]}
    if meta.get("has_e4st") and "e4st__truth_pz_gev" in staged:
        re4 = np.array([70, 85, 95, 100, 105, 115, 135], dtype=np.float64)
        st = [np.asarray(staged.get(f"e4st__truth_st{k}_{c}", []), dtype=np.float64) for k in (1, 2, 3) for c in ("x", "y")]
        rtr = np.maximum.reduce([np.hypot(st[0], st[1]), np.hypot(st[2], st[3]), np.hypot(st[4], st[5])])
        insct = in_sct_active_wafer(st[0], st[1]) & in_sct_active_wafer(st[2], st[3]) & in_sct_active_wafer(st[4], st[5])
        p3 = insct & (np.asarray(staged["e4st__has_lead_track"]) > 0)
        p4 = insct & (np.asarray(staged["e4st__has_lead_4st"]) > 0)
        e3l, e4l, ndl = [], [], []
        for ir in range(len(re4) - 1):
            mb = insct & np.isfinite(rtr) & (rtr >= re4[ir]) & (rtr < re4[ir + 1])
            nd, k3, k4 = int(np.count_nonzero(mb)), int(np.count_nonzero(p3 & mb)), int(np.count_nonzero(p4 & mb))
            v3, _, _ = clopper_pearson(k3, nd)
            v4, l4, h4 = clopper_pearson(k4, nd)
            e3l.append(v3); e4l.append(v4); ndl.append(nd)
            rows_tsv.append(["e4st_3st_vs_4st", "3st_4st", f"{re4[ir]:.0f}-{re4[ir+1]:.0f}", str(nd), str(nd), str(nd),
                             str(k3), str(k4), "nan", "1.000000", "1.000000", fmtf(v3), fmtf(v4), fmtf(l4), fmtf(h4),
                             fmtf(v4 / v3) if (math.isfinite(v3) and v3 > 0 and math.isfinite(v4)) else "nan",
                             "nan", "nan", "E4ST_decoupled_rmax_s123_4st"])
        r4s, r4t = np.asarray(staged["e4st__r_max_s123_4st"], dtype=np.float64), np.asarray(staged["e4st__r_max_4st"], dtype=np.float64)
        comp_34 = {"source": "e4st_merged", "r_edges_mm": re4.tolist(), "eps_3st": e3l, "eps_4st": e4l, "n_den": ndl,
                   "ift_rmax_trap_frac_at_95mm": float(np.mean((r4t[p4] >= 95.0) & (r4s[p4] < 95.0))) if np.any(p4) else float("nan")}
    elif meta.get("has_stage16_4st"):
        comp_34 = {"source": "stage16_matrix", **meta["stage16_3st_4st"]}
    t4_226 = load_transfer_tensors_4st()
    comp_34["stage226_transfer_available"] = bool(t4_226)
    if t4_226:
        comp_34["stage226_c1_4st_clean_frac"] = 0.791637

    write_tsv(out_dir / "eps_reco_factors.tsv",
              ["slice", "axis", "r_bin_mm", "n_all", "n_P2_circ", "n_P2_sct", "n_P3_reco_sct", "n_P4_cuts_sct",
               "P1_missVN", "P2_circ", "P2_sct", "eps_reco_circ", "eps_reco_sct", "eps_reco_lo", "eps_reco_hi",
               "eps_cuts_sct", "eps_cuts_lo", "eps_cuts_hi", "note"], rows_tsv)

    # Smooth empirical-Bayes regularized 3D LUT eps_reco(14 r, 8 pz, 6 theta) + 1D eps_cuts(14 r)
    den3 = np.sum(c_all[3], axis=0)
    num3 = np.minimum(np.sum(c_all[5], axis=0), den3)
    num4 = np.minimum(np.sum(c_all[7], axis=0), num3)
    prior_r = np.clip(0.96 / (1.0 + np.exp((rc_14 - 142.0) / 14.0)), 1e-4, 0.995)
    eps_r1 = (np.sum(num3, axis=(1, 2)) + 12.0 * prior_r) / (np.sum(den3, axis=(1, 2)) + 12.0)
    for ir in range(7, 14):
        eps_r1[ir] = min(eps_r1[ir], eps_r1[ir - 1])
    lut3 = np.clip((num3 + 15.0 * eps_r1[:, None, None]) / (den3 + 15.0), 0.0, 1.0)
    sm = lut3.copy()
    sm[1:-1] = 0.2 * lut3[:-2] + 0.6 * lut3[1:-1] + 0.2 * lut3[2:]
    lut3 = np.clip(sm, 0.0, 1.0)

    # Pure track-quality + down-scintillator efficiency (NO WP0 r_max<95/r_ift<95 kinematic double-counting!)
    d_cr_core, n_cr_core = np.sum(num3[:2, 4:, :2]), np.sum(num4[:2, 4:, :2])  # deep core r<80, pz>200, theta<15
    core_cut = float(np.clip(n_cr_core / max(d_cr_core, 1.0), 0.50, 0.99)) if d_cr_core > 20 else 0.88
    if "qual_scint_den_r" in staged and "qual_scint_num_r" in staged and np.sum(staged["qual_scint_den_r"]) > 0.0:
        qd = np.asarray(staged["qual_scint_den_r"], dtype=np.float64)
        qn = np.minimum(np.asarray(staged["qual_scint_num_r"], dtype=np.float64), qd)
        eps_c1 = np.clip((qn + 25.0 * core_cut) / (qd + 25.0), 0.45, 0.99)
        eps_c1_src = "t_mc_fake_pure_qual_scint"
    else:
        eps_c1 = np.full(14, core_cut, dtype=np.float64)
        eps_c1_src = "deep_core_const_fallback"

    c_rphi = _sum_eps(staged, all_mu, "eps2d_r_phi", (9, 2, 44, 36))
    bend_asym = 0.0
    if c_rphi is not None:
        cp_v = np.cos(0.5 * (EPS4_PHI2D_EDGES[:-1] + EPS4_PHI2D_EDGES[1:]))
        mp, mn = cp_v > 0.3, cp_v < -0.3
        r_ef = lambda q, m: float(np.sum(c_rphi[5, q, 16:27, m]) / max(np.sum(c_rphi[3, q, 16:27, m]), 1.0))
        bend_asym = float(np.clip(0.25 * ((r_ef(0, mp) - r_ef(0, mn)) - (r_ef(1, mp) - r_ef(1, mn))), -0.15, 0.15))

    return {
        "eps_reco_lut_3d": np.ascontiguousarray(lut3, dtype=np.float64),
        "eps_cuts_r_1d": np.ascontiguousarray(eps_c1, dtype=np.float64),
        "eps_reco_r_1d": np.ascontiguousarray(eps_r1, dtype=np.float64),
        "core_cut_eff": core_cut, "eps_cuts_source": eps_c1_src, "bend_asym_coeff": bend_asym, "slices": slices, "comp_3st_4st": comp_34,
        "c_rphi": c_rphi, "c_rpz": _sum_eps(staged, all_mu, "eps2d_r_pz", (9, 2, 44, 10)),
        "c_rth": _sum_eps(staged, all_mu, "eps2d_r_theta", (9, 2, 44, 12)),
    }


# ---------------------------------------------------------------------------
# 4. Rao-Blackwellized FP64 CUDA Kernel (ASCII-ONLY, --fmad=false) + CPU Parity
# ---------------------------------------------------------------------------
_CUDA_S228_RB_SUFFIX = r"""
__device__ __forceinline__ double s228_wafer_margin(double x, double y) {
    double ax = fabs(x), ay = fabs(y);
    double d = 128.10 - ax;
    double d1 = 127.12 - ay; if (d1 < d) d = d1;
    double d2 = ax - 1.0;    if (d2 < d) d = d2;
    double d3 = ay - 1.0;    if (d3 < d) d = d3;
    double d4 = fabs(ay - 63.56) - 1.0; if (d4 < d) d = d4;
    return d;
}

__device__ __forceinline__ void s228_mcs_eloss(
    double &x, double &y, double &tx, double &ty, double &p_gev,
    double dz_mm, double x0_mm, double dedx, double anti_sgn, unsigned long long &rng
) {
    if (dz_mm <= 0.0 || x0_mm <= 0.0 || p_gev <= 0.5) return;
    double ds = dz_mm * sqrt(1.0 + tx * tx + ty * ty);
    double xx0 = ds / x0_mm;
    if (xx0 <= 1e-9) return;
    double lt = 1.0 + 0.038 * log(xx0);
    if (lt < 0.25) lt = 0.25;
    double th0 = (0.0136 / p_gev) * sqrt(xx0) * lt;
    double g0, g1, g2, g3;
    rng_gauss2(rng, g0, g1);
    rng_gauss2(rng, g2, g3);
    double dtx, dty;
    if (rng_uniform01(rng) < 0.02) {
        double tm = 2.5 * th0 / sqrt(rng_uniform01(rng) + 1e-4);
        if (tm > 0.35) tm = 0.35;
        double ph = 6.28318530717958647692 * rng_uniform01(rng);
        dtx = anti_sgn * tm * cos(ph);
        dty = anti_sgn * tm * sin(ph);
    } else {
        dtx = anti_sgn * th0 * g0;
        dty = anti_sgn * th0 * g1;
    }
    x += dz_mm * (0.5 * dtx + anti_sgn * th0 * 0.28867513459481288225 * g2);
    y += dz_mm * (0.5 * dty + anti_sgn * th0 * 0.28867513459481288225 * g3);
    tx += dtx; ty += dty;
    p_gev = p_gev - dedx * ds * (1.0 + 0.0022 * p_gev);
    if (p_gev < 0.5) p_gev = 0.5;
}

__device__ __forceinline__ int s228_find_bin(double v, const double* __restrict__ e, int nb) {
    if (v < e[0]) return 0;
    for (int i = 0; i < nb; ++i) { if (v < e[i + 1]) return i; }
    return nb - 1;
}

__global__ void s228_rb_raytrace_f2_fp64(
    int n_rays, long long idx_offset, int k_rb, int is_calonu, unsigned long long seed_base,
    double cn_eff_x0, double cn_dedx, double bend_asym,
    const double* __restrict__ x0_in, const double* __restrict__ y0_in,
    const double* __restrict__ tx0_in, const double* __restrict__ ty0_in,
    const double* __restrict__ p0_in, const double* __restrict__ q_in,
    const double* __restrict__ bx_tbl, const double* __restrict__ by_tbl, const double* __restrict__ bz_tbl,
    int nx, int ny, int nz, double dx, double dy, double dz_tbl,
    double vn_xl, double vn_xr, double vn_yb, double vn_yt,
    const double* __restrict__ eps_lut, const double* __restrict__ eps_cuts,
    const double* __restrict__ re, const double* __restrict__ pe, const double* __restrict__ te,
    double* __restrict__ out_f17, double* __restrict__ out_vr19,
    int* __restrict__ out_vn_miss, int* __restrict__ out_gm_mask
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rays) return;
    double xi = x0_in[idx], yi = y0_in[idx], txi = tx0_in[idx], tyi = ty0_in[idx], pi = p0_in[idx], q = q_in[idx];

    double x_v0 = xi + txi * 77.5, y_v0 = yi + tyi * 77.5;
    double x_v1p = xi + txi * 98.5, y_v1p = yi + tyi * 98.5;
    bool h0 = (x_v0 >= vn_xl && x_v0 <= vn_xr && y_v0 >= vn_yb && y_v0 <= vn_yt);
    bool h1 = (x_v1p >= vn_xl && x_v1p <= vn_xr && y_v1p >= vn_yb && y_v1p <= vn_yt);
    bool vn_miss = (!h0) && (!h1);

    double x_gm = xi + txi * 150.0, y_gm = yi + tyi * 150.0;
    bool g0 = (x_gm >= vn_xl - 20.0 && x_gm <= vn_xr + 20.0 && y_gm >= vn_yt - 5.0 && y_gm <= vn_yt + 160.0);
    bool g1 = (x_gm >= vn_xr - 5.0 && x_gm <= vn_xr + 160.0 && y_gm >= vn_yb - 20.0 && y_gm <= vn_yt + 20.0);
    int gm_mask = (g0 ? 1 : 0) | (g1 ? 2 : 0);
    out_vn_miss[idx] = vn_miss ? 1 : 0;
    out_gm_mask[idx] = gm_mask;

    double acc_f[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    double acc_vr[19];
    for (int j = 0; j < 19; ++j) acc_vr[j] = 0.0;
    double k0_kin[12];
    for (int j = 0; j < 12; ++j) k0_kin[j] = 0.0;

    double bx0 = (is_calonu != 0) ? cn_eff_x0 : (1041.71 / 231.32125824616667);
    double bde = (is_calonu != 0) ? cn_dedx : 0.00185;
    double box_dz = (-1984.825 - (-3026.535)) / 8.0;
    double mag_dz = (2427.4 - (-1609.65)) / 40.0;
    double back_dz = (-1609.65 - 47.4) / 16.0;
    int ku = (k_rb < 1) ? 1 : k_rb;
    double inv_k = 1.0 / static_cast<double>(ku);
    unsigned long long gidx = static_cast<unsigned long long>(idx_offset + static_cast<long long>(idx) + 1LL);

    for (int kk = 0; kk < ku; ++kk) {
        double asgn = ((kk & 1) == 0) ? 1.0 : -1.0;
        unsigned long long rng = seed_base ^ ((gidx * 64ULL + static_cast<unsigned long long>(kk >> 1)) * 0x9e3779b97f4a7c15ULL);
        double x = xi + txi * 173.465, y = yi + tyi * 173.465, tx = txi, ty = tyi, p = pi, z = -3026.535;
        for (int s = 0; s < 8; ++s) {
            double xm = x + 0.5 * tx * box_dz, ym = y + 0.5 * ty * box_dz;
            x += tx * box_dz; y += ty * box_dz; z += box_dz;
            if (xm >= -115.0 && xm <= 135.0 && ym >= -171.0 && ym <= 129.0) {
                s228_mcs_eloss(x, y, tx, ty, p, box_dz, bx0, bde, asgn, rng);
            }
        }
        double dz_pb = -1744.65 - z; x += tx * dz_pb; y += ty * dz_pb; z = -1744.65;
        for (int s = 0; s < 2; ++s) {
            double xm = x + 0.5 * tx * 50.0, ym = y + 0.5 * ty * 50.0;
            x += tx * 50.0; y += ty * 50.0; z += 50.0;
            if (xm >= -200.0 && xm <= 200.0 && ym >= -175.0 && ym <= 175.0) {
                s228_mcs_eloss(x, y, tx, ty, p, 50.0, 5.612, 0.00127, asgn, rng);
            }
        }
        double dz_v2 = -1609.65 - z; x += tx * dz_v2; y += ty * dz_v2; z = -1609.65;
        double xs1 = 0.0, ys1 = 0.0, xs2 = 0.0, ys2 = 0.0, r_s1 = 0.0, r_s2 = 0.0;
        double tx_s1 = tx, ty_s1 = ty, p_s1 = p;
        bool got1 = false, got2 = false;
        for (int s = 0; s < 40; ++s) {
            double zn = z + mag_dz, zm = z + 0.5 * mag_dz;
            double xm = x + 0.5 * tx * mag_dz, ym = y + 0.5 * ty * mag_dz;
            double bx, by, bz;
            eval_total_bfield(xm, ym, zm, bx_tbl, by_tbl, bz_tbl, nx, ny, nz, dx, dy, dz_tbl, bx, by, bz);
            double km = (q * 0.299792458e-3 / (p > 0.5 ? p : 0.5)) * sqrt(1.0 + tx * tx + ty * ty);
            double dtx = km * (tx * ty * bx - (1.0 + tx * tx) * by + ty * bz) * mag_dz;
            double dty = km * ((1.0 + ty * ty) * bx - tx * ty * by - tx * bz) * mag_dz;
            double xn = x + (tx + 0.5 * dtx) * mag_dz, yn = y + (ty + 0.5 * dty) * mag_dz;
            if (!got1 && z <= 47.4 && zn >= 47.4) {
                double f = (47.4 - z) / mag_dz;
                xs1 = x + f * (xn - x); ys1 = y + f * (yn - y); r_s1 = sqrt(xs1 * xs1 + ys1 * ys1);
                tx_s1 = tx + f * dtx; ty_s1 = ty + f * dty; p_s1 = p; got1 = true;
            }
            if (!got2 && z <= 1237.4 && zn >= 1237.4) {
                double f = (1237.4 - z) / mag_dz;
                xs2 = x + f * (xn - x); ys2 = y + f * (yn - y); r_s2 = sqrt(xs2 * xs2 + ys2 * ys2); got2 = true;
            }
            x = xn; y = yn; tx += dtx; ty += dty; z = zn;
            if ((zm >= -1565.3 && zm <= -65.3) || (zm >= 137.4 && zm <= 1137.4) || (zm >= 1337.4 && zm <= 2337.4)) {
                double rm = sqrt(xm * xm + ym * ym);
                if (rm >= 100.0 && rm <= 215.0) s228_mcs_eloss(x, y, tx, ty, p, mag_dz, 14.5, 0.00105, asgn, rng);
            }
        }
        double xs3 = x, ys3 = y, r_s3 = sqrt(xs3 * xs3 + ys3 * ys3);
        double r_max = (r_s1 > r_s2 ? r_s1 : r_s2);
        if (r_s3 > r_max) r_max = r_s3;
        double th_m = atan(sqrt(tx_s1 * tx_s1 + ty_s1 * ty_s1)) * 1000.0;
        double pz0 = p_s1 / sqrt(1.0 + tx_s1 * tx_s1 + ty_s1 * ty_s1);

        // Deterministic zero-MCS RK2 magnetic back-extrapolation from S1 (47.4 mm) -> IFT (-1609.65 mm) -> VetoNu (-3112.0 mm)
        double xb = xs1, yb = ys1, txb = tx_s1, tyb = ty_s1, zb = 47.4;
        double pb = (p_s1 > 0.5 ? p_s1 : 0.5);
        for (int sb = 0; sb < 16; ++sb) {
            double zbm = zb + 0.5 * back_dz;
            double xbm = xb + 0.5 * txb * back_dz, ybm = yb + 0.5 * tyb * back_dz;
            double bbx, bby, bbz;
            eval_total_bfield(xbm, ybm, zbm, bx_tbl, by_tbl, bz_tbl, nx, ny, nz, dx, dy, dz_tbl, bbx, bby, bbz);
            double kmb = (q * 0.299792458e-3 / pb) * sqrt(1.0 + txb * txb + tyb * tyb);
            double dtxb = kmb * (txb * tyb * bbx - (1.0 + txb * txb) * bby + tyb * bbz) * back_dz;
            double dtyb = kmb * ((1.0 + tyb * tyb) * bbx - txb * tyb * bby - txb * bbz) * back_dz;
            xb += (txb + 0.5 * dtxb) * back_dz;
            yb += (tyb + 0.5 * dtyb) * back_dz;
            txb += dtxb; tyb += dtyb; zb += back_dz;
        }
        double r_ift_e = sqrt(xb * xb + yb * yb);
        double d_box_e = xb + 115.0;
        if (135.0 - xb < d_box_e) d_box_e = 135.0 - xb;
        if (yb + 171.0 < d_box_e) d_box_e = yb + 171.0;
        if (129.0 - yb < d_box_e) d_box_e = 129.0 - yb;
        double x_vn_e = xb + txb * (-1502.35), y_vn_e = yb + tyb * (-1502.35);
        double r_vn_e = sqrt(x_vn_e * x_vn_e + y_vn_e * y_vn_e);
        double d_vn_e = x_vn_e - vn_xl;
        if (vn_xr - x_vn_e < d_vn_e) d_vn_e = vn_xr - x_vn_e;
        if (y_vn_e - vn_yb < d_vn_e) d_vn_e = y_vn_e - vn_yb;
        if (vn_yt - y_vn_e < d_vn_e) d_vn_e = vn_yt - y_vn_e;

        if (kk == 0) {
            k0_kin[0] = r_max; k0_kin[1] = r_ift_e; k0_kin[2] = r_vn_e; k0_kin[3] = th_m; k0_kin[4] = pz0;
            k0_kin[5] = xs1; k0_kin[6] = ys1; k0_kin[7] = xs2; k0_kin[8] = ys2; k0_kin[9] = xs3; k0_kin[10] = ys3;
        }
        double dm = s228_wafer_margin(xs1, ys1);
        double dm2 = s228_wafer_margin(xs2, ys2); if (dm2 < dm) dm = dm2;
        double dm3 = s228_wafer_margin(xs3, ys3); if (dm3 < dm) dm = dm3;
        double p2 = (dm >= 0.0) ? 1.0 : ((dm > -4.0) ? 0.02 * exp(dm / 1.5) : 0.0);
        double p_lt1 = 0.0, p_tht = 0.0;
        if (vn_miss && p2 > 0.0) {
            int ir = s228_find_bin(r_max, re, 14), ip = s228_find_bin(pz0, pe, 8), it = s228_find_bin(th_m, te, 6);
            double cph = (r_s1 > 1e-6) ? (xs1 / r_s1) : 0.0;
            double bm = 1.0 + bend_asym * q * cph * (100.0 / (pz0 > 25.0 ? pz0 : 25.0));
            if (bm < 0.70) bm = 0.70; if (bm > 1.30) bm = 1.30;
            double er = eps_lut[(ir * 8 + ip) * 6 + it] * bm;
            if (er < 0.0) er = 0.0; if (er > 1.0) er = 1.0;
            p_lt1 = p2 * er;
            p_tht = p_lt1 * eps_cuts[ir];
        }
        if (kk == 0) k0_kin[11] = p_tht;
        acc_f[0] += p_lt1; acc_f[1] += p_tht;
        if (p_tht > 0.0 && pz0 > 100.0) {
            if (r_max < 95.0 && r_ift_e < 95.0 && r_vn_e < 120.0 && th_m < 25.0) acc_f[2] += p_tht;
            if (r_max < 210.0 && r_ift_e < 180.0 && d_vn_e >= 65.0 && d_box_e >= 55.0 && th_m < 45.0) acc_f[3] += p_tht;
            if (r_max < 210.0 && r_ift_e < 95.0 && r_vn_e < 110.0 && th_m < 45.0) acc_f[4] += p_tht;
        }
        if (p_lt1 > 0.0) {
            bool in_sr = (pz0 > 100.0 && r_max < 95.0 && r_ift_e < 95.0 && r_vn_e < 120.0 && th_m < 25.0);
            bool in_out = (r_max >= 165.0 || r_ift_e >= 155.0 || th_m >= 85.0 || r_vn_e >= 165.0);
            bool in_ed = (pz0 > 100.0 && r_max < 95.0 && r_ift_e < 95.0 && th_m < 25.0 && r_vn_e >= 120.0 && r_vn_e < 180.0);
            bool in_hl = (pz0 > 100.0 && r_max < 135.0 && r_ift_e < 135.0 && th_m < 55.0 && r_vn_e >= 120.0 && r_vn_e < 280.0);
            bool in_ul = (pz0 >= 12.0 && pz0 <= 40.0);
            if (pz0 > 100.0 && (!in_ed) && (!in_hl)) {
                if (r_max >= 165.0 && r_max < 200.0) {
                    int b = static_cast<int>((r_max - 165.0) / 7.0); if (b >= 0 && b < 5) acc_vr[b] += p_lt1;
                }
                if (gm_mask != 0 && (!in_sr) && r_max >= 100.0 && r_max < 150.0) {
                    int b = static_cast<int>((r_max - 100.0) / 12.5); if (b >= 0 && b < 4) acc_vr[5 + b] += p_lt1;
                }
            }
            if (gm_mask != 0 && (!in_sr) && (!in_out) && (!in_ed) && (!in_hl) && (!in_ul) && pz0 >= 25.0) {
                acc_vr[9 + ((gm_mask == 1) ? 0 : ((gm_mask == 2) ? 1 : 2))] += p_lt1;
            }
            if (pz0 > 100.0 && r_max >= 100.0 && r_max < 200.0) {
                const double e22[8] = {100.0, 110.0, 120.0, 135.0, 150.0, 165.0, 180.0, 200.0};
                acc_vr[12 + s228_find_bin(r_max, e22, 7)] += p_lt1;
            }
        }
    }
    for (int j = 0; j < 5; ++j) out_f17[idx * 17 + j] = acc_f[j] * inv_k;
    for (int j = 0; j < 12; ++j) out_f17[idx * 17 + 5 + j] = k0_kin[j];
    for (int j = 0; j < 19; ++j) out_vr19[idx * 19 + j] = acc_vr[j] * inv_k;
}

}
"""

_S228_CUT = _S227_CUDA_SRC.index("__device__ __forceinline__ void apply_mcs_and_eloss")
_CUDA_S228_RB_SRC = _S227_CUDA_SRC[:_S228_CUT] + _CUDA_S228_RB_SUFFIX
_S228_CP_MOD: Any = None
_S228_CP_KERN: Any = None
_S228_CP_TRIED: bool = False


def _load_s228_rb_kernel() -> tuple[Any, Any] | None:
    global _S228_CP_MOD, _S228_CP_KERN, _S228_CP_TRIED
    if _S228_CP_TRIED:
        return (_S228_CP_MOD, _S228_CP_KERN) if _S228_CP_KERN is not None else None
    _S228_CP_TRIED = True
    try:
        import cupy as cp  # type: ignore

        if cp.cuda.runtime.getDeviceCount() <= 0:
            return None
        mod = cp.RawModule(code=_CUDA_S228_RB_SRC, options=("-std=c++17", "--fmad=false"))
        _S228_CP_MOD, _S228_CP_KERN = cp, mod.get_function("s228_rb_raytrace_f2_fp64")
        return (_S228_CP_MOD, _S228_CP_KERN)
    except Exception:
        return None


def _mcs_cpu_anti(mask: np.ndarray, x: np.ndarray, y: np.ndarray, tx: np.ndarray, ty: np.ndarray, p: np.ndarray,
                  dz_mm: float, x0_mm: float, dedx: float, asgn: float, rng: np.ndarray) -> None:
    idx = np.flatnonzero(mask & (p > 0.5))
    if idx.size == 0 or dz_mm <= 0.0 or x0_mm <= 0.0:
        return
    txi, tyi, pi = tx[idx], ty[idx], p[idx]
    ds = dz_mm * np.sqrt(1.0 + txi * txi + tyi * tyi)
    xx0 = ds / x0_mm
    val = xx0 > 1e-9
    if not np.any(val):
        return
    idx, pi, ds, xx0 = idx[val], pi[val], ds[val], xx0[val]
    th0 = (0.0136 / pi) * np.sqrt(xx0) * np.maximum(0.25, 1.0 + 0.038 * np.log(xx0))
    s = rng[idx]
    s, g0, g1 = _rng_gauss2_vec(s)
    s, g2, g3 = _rng_gauss2_vec(s)
    s, ut = _rng_uniform01_vec(s)
    dtx, dty = asgn * th0 * g0, asgn * th0 * g1
    mt = ut < 0.02
    if np.any(mt):
        st = s[mt]
        st, um = _rng_uniform01_vec(st)
        st, up = _rng_uniform01_vec(st)
        s[mt] = st
        tm = np.minimum(0.35, 2.5 * th0[mt] / np.sqrt(um + 1e-4))
        ph = 6.28318530717958647692 * up
        dtx[mt], dty[mt] = asgn * tm * np.cos(ph), asgn * tm * np.sin(ph)
    rng[idx] = s
    x[idx] += dz_mm * (0.5 * dtx + asgn * th0 * 0.28867513459481288225 * g2)
    y[idx] += dz_mm * (0.5 * dty + asgn * th0 * 0.28867513459481288225 * g3)
    tx[idx] += dtx; ty[idx] += dty
    p[idx] = np.maximum(0.5, pi - dedx * ds * (1.0 + 0.0022 * pi))


def _unpack_rb_outputs(f17: np.ndarray, vr19: np.ndarray, vnm: np.ndarray, gmm: np.ndarray) -> dict[str, np.ndarray]:
    f_cols = ("g_lt1", "g_tight", "g_wp0", "g_wp1", "g_wp2", "r_max_k0", "r_ift_k0", "r_vn_k0",
              "theta_k0", "pz0_k0", "x_s1_k0", "y_s1_k0", "x_s2_k0", "y_s2_k0", "x_s3_k0", "y_s3_k0", "p_tht_k0")
    out = {c: f17[:, i].copy() for i, c in enumerate(f_cols)}
    out["g_vr1_out5"], out["g_vr1_gm4"] = vr19[:, 0:5].copy(), vr19[:, 5:9].copy()
    out["g_vr2_ex3"], out["g_vr1_2224_7"] = vr19[:, 9:12].copy(), vr19[:, 12:19].copy()
    out["vn_miss"], out["gm_mask"] = vnm, gmm
    return out


def raytrace_rb_cpu_fp64(
    x0: np.ndarray, y0: np.ndarray, tx0: np.ndarray, ty0: np.ndarray, p0: np.ndarray, q: np.ndarray,
    ft: FaserFieldTable, eps_lut: np.ndarray, eps_cuts: np.ndarray,
    *, k_rb: int = 32, is_calonu: bool = False, seed_base: int = 2282026,
    vn_edges: tuple[float, float, float, float] = VN_CAD_EDGES, bend_asym: float = 0.0,
) -> dict[str, np.ndarray]:
    n = int(len(x0))
    xi, yi = np.asarray(x0, dtype=np.float64), np.asarray(y0, dtype=np.float64)
    txi, tyi = np.asarray(tx0, dtype=np.float64), np.asarray(ty0, dtype=np.float64)
    pi, qv = np.asarray(p0, dtype=np.float64), np.asarray(q, dtype=np.float64)
    vxl, vxr, vyb, vyt = [float(v) for v in vn_edges]
    xv0, yv0, xv1, yv1 = xi + txi * 77.5, yi + tyi * 77.5, xi + txi * 98.5, yi + tyi * 98.5
    h0 = (xv0 >= vxl) & (xv0 <= vxr) & (yv0 >= vyb) & (yv0 <= vyt)
    h1 = (xv1 >= vxl) & (xv1 <= vxr) & (yv1 >= vyb) & (yv1 <= vyt)
    vn_miss = (~h0) & (~h1)
    xgm, ygm = xi + txi * 150.0, yi + tyi * 150.0
    g0 = (xgm >= vxl - 20.0) & (xgm <= vxr + 20.0) & (ygm >= vyt - 5.0) & (ygm <= vyt + 160.0)
    g1 = (xgm >= vxr - 5.0) & (xgm <= vxr + 160.0) & (ygm >= vyb - 20.0) & (ygm <= vyt + 20.0)
    gmm = np.where(g0, 1, 0) | np.where(g1, 2, 0)

    f17, vr19 = np.zeros((n, 17), dtype=np.float64), np.zeros((n, 19), dtype=np.float64)
    bx0 = CALONU_S228_EFF_X0_MM if is_calonu else FASERNU_S228_EFF_X0_MM
    bde = CALONU_S228_DEDX if is_calonu else FASERNU_S228_DEDX
    box_dz, mag_dz, back_dz = (-1984.825 + 3026.535) / 8.0, (2427.4 + 1609.65) / 40.0, (-1609.65 - 47.4) / 16.0
    ku, gidx = max(1, int(k_rb)), np.arange(1, n + 1, dtype=np.uint64)

    for kk in range(ku):
        asgn = 1.0 if ((kk & 1) == 0) else -1.0
        with np.errstate(over="ignore"):
            rng = np.uint64(seed_base) ^ ((gidx * np.uint64(64) + np.uint64(kk >> 1)) * np.uint64(0x9E3779B97F4A7C15))
        x, y, tx, ty, p, z = xi + txi * 173.465, yi + tyi * 173.465, txi.copy(), tyi.copy(), pi.copy(), -3026.535
        for _ in range(8):
            xm, ym = x + 0.5 * tx * box_dz, y + 0.5 * ty * box_dz
            x += tx * box_dz; y += ty * box_dz; z += box_dz
            _mcs_cpu_anti((xm >= -115.0) & (xm <= 135.0) & (ym >= -171.0) & (ym <= 129.0), x, y, tx, ty, p, box_dz, bx0, bde, asgn, rng)
        dzp = -1744.65 - z; x += tx * dzp; y += ty * dzp; z = -1744.65
        for _ in range(2):
            xm, ym = x + 0.5 * tx * 50.0, y + 0.5 * ty * 50.0
            x += tx * 50.0; y += ty * 50.0; z += 50.0
            _mcs_cpu_anti((xm >= -200.0) & (xm <= 200.0) & (ym >= -175.0) & (ym <= 175.0), x, y, tx, ty, p, 50.0, 5.612, 0.00127, asgn, rng)
        dz2 = -1609.65 - z; x += tx * dz2; y += ty * dz2; z = -1609.65
        xs1 = np.zeros(n); ys1 = np.zeros(n); xs2 = np.zeros(n); ys2 = np.zeros(n)
        rs1 = np.zeros(n); rs2 = np.zeros(n); txs1, tys1, ps1 = tx.copy(), ty.copy(), p.copy()
        got1 = got2 = False
        for _ in range(40):
            zn, zm = z + mag_dz, z + 0.5 * mag_dz
            xm, ym = x + 0.5 * tx * mag_dz, y + 0.5 * ty * mag_dz
            bx, by, bz = eval_total_bfield_cpu(xm, ym, np.full(n, zm), ft)
            km = (qv * 0.299792458e-3 / np.maximum(p, 0.5)) * np.sqrt(1.0 + tx * tx + ty * ty)
            dtx = km * (tx * ty * bx - (1.0 + tx * tx) * by + ty * bz) * mag_dz
            dty = km * ((1.0 + ty * ty) * bx - tx * ty * by - tx * bz) * mag_dz
            xn, yn = x + (tx + 0.5 * dtx) * mag_dz, y + (ty + 0.5 * dty) * mag_dz
            if (not got1) and z <= 47.4 <= zn:
                f = (47.4 - z) / mag_dz
                xs1, ys1 = x + f * (xn - x), y + f * (yn - y)
                rs1, txs1, tys1, ps1, got1 = np.sqrt(xs1 * xs1 + ys1 * ys1), tx + f * dtx, ty + f * dty, p.copy(), True
            if (not got2) and z <= 1237.4 <= zn:
                f = (1237.4 - z) / mag_dz
                xs2, ys2 = x + f * (xn - x), y + f * (yn - y)
                rs2, got2 = np.sqrt(xs2 * xs2 + ys2 * ys2), True
            x, y, tx, ty, z = xn, yn, tx + dtx, ty + dty, zn
            if (-1565.3 <= zm <= -65.3) or (137.4 <= zm <= 1137.4) or (1337.4 <= zm <= 2337.4):
                rm = np.sqrt(xm * xm + ym * ym)
                _mcs_cpu_anti((rm >= 100.0) & (rm <= 215.0), x, y, tx, ty, p, mag_dz, 14.5, 0.00105, asgn, rng)
        xs3, ys3 = x.copy(), y.copy()
        rmax = np.maximum.reduce([rs1, rs2, np.sqrt(xs3 * xs3 + ys3 * ys3)])
        thm = np.arctan(np.sqrt(txs1 * txs1 + tys1 * tys1)) * 1000.0
        pz0 = ps1 / np.sqrt(1.0 + txs1 * txs1 + tys1 * tys1)

        # Deterministic zero-MCS RK2 magnetic back-extrapolation from S1 (47.4 mm) -> IFT (-1609.65 mm) -> VetoNu (-3112.0 mm)
        xb, yb, txb, tyb, zb = xs1.copy(), ys1.copy(), txs1.copy(), tys1.copy(), 47.4
        pb = np.maximum(ps1, 0.5)
        for _ in range(16):
            zbm = zb + 0.5 * back_dz
            xbm, ybm = xb + 0.5 * txb * back_dz, yb + 0.5 * tyb * back_dz
            bbx, bby, bbz = eval_total_bfield_cpu(xbm, ybm, np.full(n, zbm), ft)
            kmb = (qv * 0.299792458e-3 / pb) * np.sqrt(1.0 + txb * txb + tyb * tyb)
            dtxb = kmb * (txb * tyb * bbx - (1.0 + txb * txb) * bby + tyb * bbz) * back_dz
            dtyb = kmb * ((1.0 + tyb * tyb) * bbx - txb * tyb * bby - txb * bbz) * back_dz
            xb += (txb + 0.5 * dtxb) * back_dz
            yb += (tyb + 0.5 * dtyb) * back_dz
            txb += dtxb; tyb += dtyb; zb += back_dz
        rift_e = np.sqrt(xb * xb + yb * yb)
        dbox_e = np.minimum.reduce([xb + 115.0, 135.0 - xb, yb + 171.0, 129.0 - yb])
        xvn_e, yvn_e = xb + txb * (-1502.35), yb + tyb * (-1502.35)
        rvn_e = np.sqrt(xvn_e * xvn_e + yvn_e * yvn_e)
        dvn_e = np.minimum.reduce([xvn_e - vxl, vxr - xvn_e, yvn_e - vyb, vyt - yvn_e])

        if kk == 0:
            for ci, val in enumerate((rmax, rift_e, rvn_e, thm, pz0, xs1, ys1, xs2, ys2, xs3, ys3)):
                f17[:, 5 + ci] = val
        dm = np.minimum.reduce([signed_wafer_margin_mm(xs1, ys1), signed_wafer_margin_mm(xs2, ys2), signed_wafer_margin_mm(xs3, ys3)])
        p2 = np.where(dm >= 0.0, 1.0, np.where(dm > -4.0, 0.02 * np.exp(dm / 1.5), 0.0))
        ir = np.clip(np.searchsorted(EPS4_R_EDGES, rmax, side="right") - 1, 0, 13)
        ip = np.clip(np.searchsorted(EPS4_PZ_EDGES, pz0, side="right") - 1, 0, 7)
        it = np.clip(np.searchsorted(EPS4_TH_EDGES, thm, side="right") - 1, 0, 5)
        cph = np.where(rs1 > 1e-6, xs1 / np.maximum(rs1, 1e-6), 0.0)
        er = np.clip(eps_lut[ir, ip, it] * np.clip(1.0 + bend_asym * qv * cph * (100.0 / np.maximum(pz0, 25.0)), 0.70, 1.30), 0.0, 1.0)
        p_lt1 = np.where(vn_miss & (p2 > 0.0), p2 * er, 0.0)
        p_tht = p_lt1 * eps_cuts[ir]
        if kk == 0:
            f17[:, 16] = p_tht
        f17[:, 0] += p_lt1; f17[:, 1] += p_tht
        mh = (p_tht > 0.0) & (pz0 > 100.0)
        f17[:, 2] += np.where(mh & (rmax < 95.0) & (rift_e < 95.0) & (rvn_e < 120.0) & (thm < 25.0), p_tht, 0.0)
        f17[:, 3] += np.where(mh & (rmax < 210.0) & (rift_e < 180.0) & (dvn_e >= 65.0) & (dbox_e >= 55.0) & (thm < 45.0), p_tht, 0.0)
        f17[:, 4] += np.where(mh & (rmax < 210.0) & (rift_e < 95.0) & (rvn_e < 110.0) & (thm < 45.0), p_tht, 0.0)

        in_sr = (pz0 > 100.0) & (rmax < 95.0) & (rift_e < 95.0) & (rvn_e < 120.0) & (thm < 25.0)
        in_out = (rmax >= 165.0) | (rift_e >= 155.0) | (thm >= 85.0) | (rvn_e >= 165.0)
        in_ed = (pz0 > 100.0) & (rmax < 95.0) & (rift_e < 95.0) & (thm < 25.0) & (rvn_e >= 120.0) & (rvn_e < 180.0)
        in_hl = (pz0 > 100.0) & (rmax < 135.0) & (rift_e < 135.0) & (thm < 55.0) & (rvn_e >= 120.0) & (rvn_e < 280.0)
        mv1 = (p_lt1 > 0.0) & (pz0 > 100.0) & (~in_ed) & (~in_hl)
        for bi in range(5):
            vr19[:, bi] += np.where(mv1 & (rmax >= 165.0 + 7.0 * bi) & (rmax < 172.0 + 7.0 * bi), p_lt1, 0.0)
        for bi in range(4):
            vr19[:, 5 + bi] += np.where(mv1 & (gmm != 0) & (~in_sr) & (rmax >= 100.0 + 12.5 * bi) & (rmax < 112.5 + 12.5 * bi), p_lt1, 0.0)
        mv2 = (p_lt1 > 0.0) & (gmm != 0) & (~in_sr) & (~in_out) & (~in_ed) & (~in_hl) & (~((pz0 >= 12.0) & (pz0 <= 40.0))) & (pz0 >= 25.0)
        for bi, code in enumerate((1, 2, 3)):
            vr19[:, 9 + bi] += np.where(mv2 & (gmm == code), p_lt1, 0.0)
        m22 = (p_lt1 > 0.0) & (pz0 > 100.0) & (rmax >= 100.0) & (rmax < 200.0)
        for bi in range(7):
            vr19[:, 12 + bi] += np.where(m22 & (rmax >= VR1_2224_EDGES[bi]) & (rmax < VR1_2224_EDGES[bi + 1]), p_lt1, 0.0)

    f17[:, :5] /= float(ku)
    vr19 /= float(ku)
    return _unpack_rb_outputs(f17, vr19, vn_miss.astype(np.int32), gmm.astype(np.int32))


def raytrace_rb_fp64(
    x0: np.ndarray, y0: np.ndarray, tx0: np.ndarray, ty0: np.ndarray, p0: np.ndarray, q: np.ndarray,
    ft: FaserFieldTable, eps_lut: np.ndarray, eps_cuts: np.ndarray,
    *, k_rb: int = 32, is_calonu: bool = False, seed_base: int = 2282026,
    vn_edges: tuple[float, float, float, float] = VN_CAD_EDGES, bend_asym: float = 0.0,
    device: str = "cuda", chunk_size: int = 250_000,
) -> dict[str, np.ndarray]:
    n = int(len(x0))
    if device == "cpu" or n == 0:
        return raytrace_rb_cpu_fp64(x0, y0, tx0, ty0, p0, q, ft, eps_lut, eps_cuts,
                                    k_rb=k_rb, is_calonu=is_calonu, seed_base=seed_base, vn_edges=vn_edges, bend_asym=bend_asym)
    loaded = _load_s228_rb_kernel()
    if loaded is None:
        if device == "cuda_strict":
            raise RuntimeError("CuPy CUDA kernel unavailable under device='cuda_strict'")
        return raytrace_rb_cpu_fp64(x0, y0, tx0, ty0, p0, q, ft, eps_lut, eps_cuts,
                                    k_rb=k_rb, is_calonu=is_calonu, seed_base=seed_base, vn_edges=vn_edges, bend_asym=bend_asym)
    cp, kern = loaded

    def _run_gpu() -> dict[str, np.ndarray]:
        d_bx, d_by, d_bz = cp.asarray(ft.bx.ravel()), cp.asarray(ft.by.ravel()), cp.asarray(ft.bz.ravel())
        d_el, d_ec = cp.asarray(np.ascontiguousarray(eps_lut.ravel(), dtype=np.float64)), cp.asarray(np.ascontiguousarray(eps_cuts, dtype=np.float64))
        d_re, d_pe, d_te = cp.asarray(EPS4_R_EDGES), cp.asarray(EPS4_PZ_EDGES), cp.asarray(EPS4_TH_EDGES)
        f17_all, vr19_all, vnm_all, gmm_all = [], [], [], []
        for s in range(0, n, max(1, int(chunk_size))):
            e = min(n, s + max(1, int(chunk_size)))
            m = e - s
            d_in = [cp.asarray(np.ascontiguousarray(a[s:e], dtype=np.float64)) for a in (x0, y0, tx0, ty0, p0, q)]
            d_f17, d_vr19 = cp.empty(m * 17, dtype=cp.float64), cp.empty(m * 19, dtype=cp.float64)
            d_vnm, d_gmm = cp.empty(m, dtype=cp.int32), cp.empty(m, dtype=cp.int32)
            kern(((m + 127) // 128,), (128,), (
                np.int32(m), np.int64(s), np.int32(k_rb), np.int32(1 if is_calonu else 0), np.uint64(seed_base),
                np.float64(CALONU_S228_EFF_X0_MM), np.float64(CALONU_S228_DEDX), np.float64(bend_asym),
                *d_in, d_bx, d_by, d_bz, np.int32(ft.nx), np.int32(ft.ny), np.int32(ft.nz),
                np.float64(ft.dx_mm), np.float64(ft.dy_mm), np.float64(ft.dz_mm),
                *[np.float64(v) for v in vn_edges], d_el, d_ec, d_re, d_pe, d_te, d_f17, d_vr19, d_vnm, d_gmm,
            ))
            cp.cuda.Stream.null.synchronize()
            f17_all.append(cp.asnumpy(d_f17).reshape((m, 17)))
            vr19_all.append(cp.asnumpy(d_vr19).reshape((m, 19)))
            vnm_all.append(cp.asnumpy(d_vnm)); gmm_all.append(cp.asnumpy(d_gmm))
        return _unpack_rb_outputs(np.concatenate(f17_all), np.concatenate(vr19_all),
                                  np.concatenate(vnm_all), np.concatenate(gmm_all))

    try:
        return _run_gpu()
    finally:
        _release_gpu_pools()


def verify_gpu_cpu_fp64_parity(ft: FaserFieldTable, eps_lut: np.ndarray, eps_cuts: np.ndarray,
                               *, n_rays: int = 10_000, k_rb: int = 4, bend_asym: float = 0.0,
                               device: str = "cuda") -> dict[str, Any]:
    if _load_s228_rb_kernel() is None:
        if device == "cuda_strict":
            raise RuntimeError("GPU unavailable under device='cuda_strict' during FP64 parity check")
        return {"gpu_available": False, "n_rays": n_rays, "k_rb": k_rb, "max_rel_diff": float("nan"),
                "passed_lt_1e12": False, "cpu_wall_s": 0.0, "gpu_wall_s": 0.0}
    rng = np.random.default_rng(2280001)
    r = np.sqrt(rng.uniform(90.0 ** 2, 230.0 ** 2, size=n_rays))
    ph = rng.uniform(-math.pi, math.pi, size=n_rays)
    x0, y0 = VN_CENTER_X_MM + r * np.cos(ph), VN_CENTER_Y_MM + r * np.sin(ph)
    tx0, ty0 = rng.normal(0.0, 0.035, size=n_rays), rng.normal(0.0, 0.035, size=n_rays)
    p0 = 25.0 * np.exp(rng.uniform(0.0, math.log(80.0), size=n_rays))
    q = np.where(rng.random(n_rays) < 0.5, -1.0, 1.0)
    all_cols = ("g_lt1", "g_tight", "g_wp0", "g_wp1", "g_wp2", "p_tht_k0",
                "r_max_k0", "r_ift_k0", "r_vn_k0", "theta_k0", "pz0_k0",
                "x_s1_k0", "y_s1_k0", "x_s2_k0", "y_s2_k0", "x_s3_k0", "y_s3_k0",
                "g_vr1_out5", "g_vr1_gm4", "g_vr2_ex3", "g_vr1_2224_7", "vn_miss", "gm_mask")
    per_col, max_rd, t_cpu, t_gpu = {}, 0.0, 0.0, 0.0
    n_half = max(100, n_rays // 2)
    for tag, is_cn, sl in (("fasernu", False, slice(0, n_half)), ("calonu", True, slice(n_half, n_rays))):
        t0 = time.perf_counter()
        cpu_r = raytrace_rb_cpu_fp64(x0[sl], y0[sl], tx0[sl], ty0[sl], p0[sl], q[sl], ft, eps_lut, eps_cuts,
                                     k_rb=k_rb, is_calonu=is_cn, seed_base=2280999 + (1 if is_cn else 0), bend_asym=bend_asym)
        t_cpu += time.perf_counter() - t0
        t1 = time.perf_counter()
        gpu_r = raytrace_rb_fp64(x0[sl], y0[sl], tx0[sl], ty0[sl], p0[sl], q[sl], ft, eps_lut, eps_cuts,
                                 k_rb=k_rb, is_calonu=is_cn, seed_base=2280999 + (1 if is_cn else 0), bend_asym=bend_asym, device="cuda_strict")
        t_gpu += time.perf_counter() - t1
        for c in all_cols:
            a, b = np.asarray(cpu_r[c], dtype=np.float64), np.asarray(gpu_r[c], dtype=np.float64)
            rd = float(np.max(np.abs(a - b) / np.maximum(np.maximum(np.abs(a), np.abs(b)), 1.0)))
            per_col[f"{tag}_{c}"] = rd
            max_rd = max(max_rd, rd)
    if not (math.isfinite(max_rd) and max_rd < 1.0e-12):
        raise RuntimeError(f"GPU vs CPU FP64 parity FAILED: max_rel_diff={max_rd:.3e} >= 1e-12 ({per_col})")
    return {"gpu_available": True, "n_rays": n_rays, "k_rb": k_rb, "geoms_tested": ["fasernu", "calonu"],
            "max_rel_diff": max_rd, "passed_lt_1e12": True, "per_col_mrd": per_col, "cpu_wall_s": t_cpu, "gpu_wall_s": t_gpu}


# ---------------------------------------------------------------------------
# 5. MFIS Proposal (arcsin Coords), log_q_mfis_slope, RB-CV & WP4 Cell LUT
# ---------------------------------------------------------------------------
def _eval_stratum_pdf_asin(st: Mapping[str, Any], vx: np.ndarray, vy: np.ndarray,
                           tx: np.ndarray, ty: np.ndarray, th: np.ndarray, e: np.ndarray) -> np.ndarray:
    rmin, rmax = float(st["r_min_mm"]), float(st["r_max_mm"])
    r2 = (vx - float(st["xpos_mm"])) ** 2 + (vy - float(st["ypos_mm"])) ** 2
    in_re = (r2 >= rmin * rmin - 1e-5) & (r2 <= rmax * rmax + 1e-5) & (e >= float(st["min_e_gev"]) * (1 - 1e-6)) & (e <= float(st["max_e_gev"]) * (1 + 1e-6))
    base = 0.5 / (math.pi * (rmax * rmax - rmin * rmin) * np.maximum(e, 1e-12) * math.log(float(st["max_e_gev"]) / float(st["min_e_gev"])))
    if str(st["ang_mode"]) == "box":
        htx, hty = float(st["half_tx_rad"]), float(st["half_ty_rad"])
        in_a = (np.abs(tx - float(st["tx0_rad"])) <= htx + 1e-9) & (np.abs(ty - float(st["ty0_rad"])) <= hty + 1e-9)
        return np.where(in_re & in_a, base / (4.0 * htx * hty), 0.0)
    sig = float(st["sigma_theta_rad"])
    p_th = math.sqrt(2.0 / math.pi) / sig * np.exp(-0.5 * (th / sig) ** 2)
    return np.where(in_re, base * (p_th / (2.0 * math.pi)) * (np.cos(tx) * np.cos(ty)) / (np.maximum(np.sin(th), 1e-12) * np.maximum(np.cos(th), 1e-12)), 0.0)


def eval_mfis_log_q_slope(strata: Sequence[Mapping[str, Any]], vx: np.ndarray, vy: np.ndarray,
                          sx: np.ndarray, sy: np.ndarray, e: np.ndarray) -> np.ndarray:
    nrm = np.sqrt(1.0 + sx * sx + sy * sy)
    tx, ty = np.arcsin(np.clip(sx / nrm, -1.0 + 1e-12, 1.0 - 1e-12)), np.arcsin(np.clip(sy / nrm, -1.0 + 1e-12, 1.0 - 1e-12))
    th = np.arctan(np.hypot(sx, sy))
    qa = np.zeros_like(vx, dtype=np.float64)
    for st in strata:
        qa += float(st["alpha"]) * _eval_stratum_pdf_asin(st, vx, vy, tx, ty, th, e)
    qs = qa * (np.cos(th) ** 4) / np.maximum(np.cos(tx) * np.cos(ty), 1e-12)
    return np.where(qs > 0.0, np.log(np.maximum(qs, 1e-300)), float("nan"))


def sample_rays_from_mfis_strata(strata: Sequence[Mapping[str, Any]], n_total: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    al = np.array([float(s["alpha"]) for s in strata], dtype=np.float64)
    counts = np.round((al / np.sum(al)) * n_total).astype(np.int64)
    counts[-1] = n_total - int(np.sum(counts[:-1]))
    xs, ys, sxs, sys_l, es, qs = [], [], [], [], [], []
    for st, nk in zip(strata, counts):
        k = int(nk)
        if k <= 0:
            continue
        r = np.sqrt(float(st["r_min_mm"]) ** 2 + rng.random(k) * (float(st["r_max_mm"]) ** 2 - float(st["r_min_mm"]) ** 2))
        ph = 2.0 * math.pi * rng.random(k)
        xs.append(float(st["xpos_mm"]) + r * np.cos(ph)); ys.append(float(st["ypos_mm"]) + r * np.sin(ph))
        es.append(float(st["min_e_gev"]) * np.exp(rng.random(k) * math.log(float(st["max_e_gev"]) / float(st["min_e_gev"]))))
        qs.append(np.where(rng.random(k) < 0.5, -1.0, 1.0))
        if str(st["ang_mode"]) == "box":
            tx = float(st["tx0_rad"]) + rng.uniform(-float(st["half_tx_rad"]), float(st["half_tx_rad"]), size=k)
            ty = float(st["ty0_rad"]) + rng.uniform(-float(st["half_ty_rad"]), float(st["half_ty_rad"]), size=k)
            ux, uy = np.sin(tx), np.sin(ty)
            uz = np.sqrt(np.maximum(1.0 - ux * ux - uy * uy, 1e-12))
            sxs.append(ux / uz); sys_l.append(uy / uz)
        else:
            tth = np.tan(np.minimum(np.abs(rng.normal(0.0, float(st["sigma_theta_rad"]), size=k)), 0.45))
            pd = 2.0 * math.pi * rng.random(k)
            sxs.append(tth * np.cos(pd)); sys_l.append(tth * np.sin(pd))
    x0, y0, sx0, sy0, e0, q0 = (np.concatenate(v) for v in (xs, ys, sxs, sys_l, es, qs))
    return {"x0": x0, "y0": y0, "sx0": sx0, "sy0": sy0, "e0": e0, "q0": q0,
            "log_q_slope": eval_mfis_log_q_slope(strata, x0, y0, sx0, sy0, e0)}


def optimize_and_write_mfis_proposal(ft: FaserFieldTable, eps_lut: np.ndarray, eps_cuts: np.ndarray,
                                     calib: Mapping[str, Any], out_npz: Path,
                                     *, device: str = "cuda", bend_asym: float = 0.0) -> list[dict[str, Any]]:
    strata: list[dict[str, Any]] = [
        {"stratum_id": 0, "name": "grazing_left", "ang_mode": "box", "n_jobs_per_geom": 6, "xpos_mm": -155.0, "ypos_mm": -15.0, "zpos_mm": Z_GEN_PLANE_MM, "r_min_mm": 0.0, "r_max_mm": 45.0, "tx0_rad": 0.042, "ty0_rad": 0.004, "half_tx_rad": 0.032, "half_ty_rad": 0.035, "sigma_theta_rad": 0.0, "min_e_gev": 25.0, "max_e_gev": 2000.0},
        {"stratum_id": 1, "name": "grazing_right", "ang_mode": "box", "n_jobs_per_geom": 6, "xpos_mm": 175.0, "ypos_mm": -15.0, "zpos_mm": Z_GEN_PLANE_MM, "r_min_mm": 0.0, "r_max_mm": 45.0, "tx0_rad": -0.048, "ty0_rad": 0.004, "half_tx_rad": 0.032, "half_ty_rad": 0.035, "sigma_theta_rad": 0.0, "min_e_gev": 25.0, "max_e_gev": 2000.0},
        {"stratum_id": 2, "name": "grazing_top", "ang_mode": "box", "n_jobs_per_geom": 4, "xpos_mm": 5.0, "ypos_mm": 169.0, "zpos_mm": Z_GEN_PLANE_MM, "r_min_mm": 0.0, "r_max_mm": 45.0, "tx0_rad": -0.002, "ty0_rad": -0.046, "half_tx_rad": 0.035, "half_ty_rad": 0.032, "sigma_theta_rad": 0.0, "min_e_gev": 25.0, "max_e_gev": 2000.0},
        {"stratum_id": 3, "name": "grazing_bottom", "ang_mode": "box", "n_jobs_per_geom": 4, "xpos_mm": 5.0, "ypos_mm": -211.0, "zpos_mm": Z_GEN_PLANE_MM, "r_min_mm": 0.0, "r_max_mm": 45.0, "tx0_rad": -0.002, "ty0_rad": 0.056, "half_tx_rad": 0.035, "half_ty_rad": 0.032, "sigma_theta_rad": 0.0, "min_e_gev": 25.0, "max_e_gev": 2000.0},
        {"stratum_id": 4, "name": "defensive_unif_perim", "ang_mode": "iso_gauss", "n_jobs_per_geom": 4, "xpos_mm": VN_CENTER_X_MM, "ypos_mm": VN_CENTER_Y_MM, "zpos_mm": Z_GEN_PLANE_MM, "r_min_mm": 100.0, "r_max_mm": 260.0, "tx0_rad": 0.0, "ty0_rad": 0.0, "half_tx_rad": 0.0, "half_ty_rad": 0.0, "sigma_theta_rad": 0.065, "min_e_gev": 25.0, "max_e_gev": 2000.0},
    ]
    scores = np.ones(4, dtype=np.float64)
    for si in range(4):
        st = strata[si]
        if math.sin(abs(st["tx0_rad"]) + st["half_tx_rad"]) ** 2 + math.sin(abs(st["ty0_rad"]) + st["half_ty_rad"]) ** 2 >= 1.0 - 1e-6:
            raise ValueError(f"MFIS stratum {si} violates unit-sphere arcsin bound")
        smp = sample_rays_from_mfis_strata([{**st, "alpha": 1.0}], 15_000, seed=228500 + si)
        rb = raytrace_rb_fp64(smp["x0"], smp["y0"], smp["sx0"], smp["sy0"], smp["e0"], smp["q0"],
                              ft, eps_lut, eps_cuts, k_rb=8, is_calonu=False, seed_base=228600 + si, bend_asym=bend_asym, device=device)
        phi = _eval_calibrated_era_flux("2024_noCaloNu", smp["x0"], smp["y0"], smp["sx0"], smp["sy0"], smp["e0"], smp["q0"], calib, lumi_fb=1.0)
        w = np.where(np.isfinite(smp["log_q_slope"]) & (phi > 0.0), np.exp(np.log(np.maximum(phi, 1e-300)) - smp["log_q_slope"]), 0.0)
        c = w * (0.5 * rb["g_wp2"] + 0.5 * rb["g_tight"])
        scores[si] = max(float(np.sqrt(np.mean(c * c))), 1e-12)

    alloc = np.full(4, 3, dtype=np.int64)
    probs = scores / float(np.sum(scores))
    extra = np.floor(probs * 8.0).astype(np.int64)
    alloc += extra
    for idx_o in np.argsort(-(probs * 8.0 - extra))[: int(8 - np.sum(extra))]:
        alloc[int(idx_o)] += 1
    for si in range(4):
        strata[si]["n_jobs_per_geom"] = int(alloc[si])
    strata[4]["n_jobs_per_geom"] = 4  # 4/24 = 16.67% defensive uniform perimeter
    for s in strata:
        s["alpha"] = float(s["n_jobs_per_geom"]) / 24.0

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    fkeys = ("xpos_mm", "ypos_mm", "zpos_mm", "r_min_mm", "r_max_mm", "tx0_rad", "ty0_rad",
             "half_tx_rad", "half_ty_rad", "sigma_theta_rad", "min_e_gev", "max_e_gev")
    np.savez(
        out_npz,
        strata_json=np.array(json.dumps(strata, sort_keys=True), dtype=np.str_),
        n_jobs_per_geom=np.array([int(s["n_jobs_per_geom"]) for s in strata], dtype=np.int32),
        ang_mode=np.array([str(s["ang_mode"]) for s in strata], dtype=np.str_),
        **{k: np.array([float(s[k]) for s in strata], dtype=np.float64) for k in fkeys},
    )
    return strata


def _load_proposal_strata(path: Path) -> list[dict[str, Any]]:
    if path.is_file():
        with np.load(path, allow_pickle=False) as npz:
            if "strata_json" in npz:
                return list(json.loads(str(npz["strata_json"].item())))
    from submit_s228_g4_and_pilot_condor import load_mfis_strata
    return load_mfis_strata(None)


def _eval_pilot_wp_mask(pilot: Mapping[str, np.ndarray], wp: Mapping[str, Any]) -> np.ndarray:
    q0, q1 = np.asarray(pilot["q0_raw"], dtype=np.float64), np.asarray(pilot["q1_raw"], dtype=np.float64)
    vn_q = np.isfinite(q0) & np.isfinite(q1) & (q0 < float(wp["q_vn"])) & (q1 < float(wp["q_vn"]))
    scint = (np.isfinite(pilot["v20_q"]) & (pilot["v20_q"] > 40.0) & np.isfinite(pilot["v21_q"]) & (pilot["v21_q"] > 40.0)
             & np.isfinite(pilot["tim_q_match"]) & (pilot["tim_q_match"] > 20.0)
             & np.isfinite(pilot["ps0_q"]) & (pilot["ps0_q"] > 2.5) & np.isfinite(pilot["ps1_q"]) & (pilot["ps1_q"] > 2.5))
    qual = ((np.asarray(pilot["has_lead_track"]) > 0) & (np.asarray(pilot["n_layers"]) >= 7)
            & np.isfinite(pilot["ndof"]) & (pilot["ndof"] >= 9.0) & np.isfinite(pilot["chi2_ndf"]) & (pilot["chi2_ndf"] < 15.0))
    pz, rm, ri, rv, th = (np.asarray(pilot[c], dtype=np.float64) for c in ("pz0_gev", "r_max", "r_ift", "r_vn", "theta_mrad"))
    kin = np.isfinite(pz) & (pz > float(wp["pz_min"])) & np.isfinite(rm) & (rm < float(wp["r_max"])) & np.isfinite(th) & (th < float(wp["theta"]))
    if wp["coord"] == "box_aligned":
        xvn, yvn = np.asarray(pilot["x_vn"], dtype=np.float64), np.asarray(pilot["y_vn"], dtype=np.float64)
        dvn = np.minimum.reduce([xvn - VN_X_MIN_MM, VN_X_MAX_MM - xvn, yvn - VN_Y_MIN_MM, VN_Y_MAX_MM - yvn])
        kin &= np.isfinite(dvn) & (dvn >= float(wp["d_in_vn"])) & np.isfinite(ri) & (ri < float(wp["r_ift"]))
        if "x_ift" in pilot and "y_ift" in pilot:
            xi, yi = np.asarray(pilot["x_ift"], dtype=np.float64), np.asarray(pilot["y_ift"], dtype=np.float64)
            dbox = np.minimum.reduce([xi - FNB_X_MIN_MM, FNB_X_MAX_MM - xi, yi - FNB_Y_MIN_MM, FNB_Y_MAX_MM - yi])
            kin &= np.isfinite(dbox) & (dbox >= float(wp["d_in_box"]))
    else:
        kin &= np.isfinite(ri) & (ri < float(wp["r_ift"])) & np.isfinite(rv) & (rv < float(wp["r_vn"]))
    return vn_q & scint & qual & kin


_ERA_FLUX_SCALE_CACHE: dict[tuple[str, int, int, float, int], tuple[float, float, float]] = {}


def _get_era_flux_scale(
    era_group: str, calib: Mapping[str, Any], n_rays: int = 200_000,
) -> tuple[float, float, float]:
    """
    Proposal-independent per-era scale `sc_era` preserving s227's exact 1.8e7 / fb^-1
    full-domain flux contract (s227_mfmc_geom_muon.py:2477-2486) by direct sampling
    from `eval_analytic_flux_prior`'s exact normalized density (zero truncation, seed 2284241).
    Returns `(sc_era, base_full_int, era_raw_full_int)`.
    """
    fmap = calib.get("flux_5d_by_era") if isinstance(calib, Mapping) else None
    eras_d = fmap.get("eras") if isinstance(fmap, Mapping) else None
    n_eras = len(eras_d) if isinstance(eras_d, Mapping) else 0
    tnorm = float(fmap.get("total_muon_flux_norm", 0.0)) if isinstance(fmap, Mapping) else 0.0
    ckey = (str(era_group), id(calib), n_eras, tnorm, int(n_rays))
    cached = _ERA_FLUX_SCALE_CACHE.get(ckey)
    if cached is not None:
        return cached

    rng = np.random.default_rng(2284241)
    q0 = np.where(rng.random(n_rays) < 0.52, 1.0, -1.0)
    alpha_e = 1.35
    a_min, a_max = (25.0 / 100.0) ** (-alpha_e), (2000.0 / 100.0) ** (-alpha_e)
    e0 = 100.0 * (a_min - rng.random(n_rays) * (a_min - a_max)) ** (-1.0 / alpha_e)
    sig_xy = np.where(rng.random(n_rays) < 0.72, 110.0, 230.0)
    x0 = VN_CENTER_X_MM + rng.normal(0.0, sig_xy)
    y0 = VN_CENTER_Y_MM + rng.normal(0.0, sig_xy)
    sig_ang = np.sqrt(0.004 * 0.004 + (0.9 / e0) ** 2)
    sig_t = np.where(rng.random(n_rays) < 0.85, sig_ang, 3.0 * sig_ang)
    sx0, sy0 = rng.normal(0.0, sig_t), rng.normal(0.0, sig_t)

    bphi = eval_analytic_flux_prior(x0, y0, sx0, sy0, e0, q0, lumi_fb=1.0)
    ephi = _eval_calibrated_era_flux(era_group, x0, y0, sx0, sy0, e0, q0, calib, lumi_fb=1.0)
    ok = np.isfinite(bphi) & (bphi > 0.0) & np.isfinite(ephi) & (ephi > 0.0)
    if not np.any(ok):
        raise RuntimeError(f"Zero valid full-domain flux rays for era_group={era_group!r}")
    base_full_int = 1.8e7
    ratio = np.where(ok, ephi / np.maximum(bphi, 1e-300), 0.0)
    era_raw_full_int = base_full_int * float(np.mean(ratio))
    if not (math.isfinite(era_raw_full_int) and era_raw_full_int > 0.0):
        raise RuntimeError(f"Invalid era_raw_full_int={era_raw_full_int} for era_group={era_group!r}")
    sc_era = base_full_int / era_raw_full_int
    if not (math.isfinite(sc_era) and sc_era > 0.0):
        raise RuntimeError(f"Invalid sc_era={sc_era} for era_group={era_group!r}")
    res = (float(sc_era), float(base_full_int), float(era_raw_full_int))
    _ERA_FLUX_SCALE_CACHE[ckey] = res
    return res


def _compute_flux_norm_ratio(era_group: str, samp: Mapping[str, np.ndarray], calib: Mapping[str, Any]) -> tuple[np.ndarray, float]:
    """Evaluate calibrated 5D era flux with proposal-independent per-era `sc_era` preserving s227's 1.8e7 / fb^-1 contract."""
    sc_era, _, _ = _get_era_flux_scale(era_group, calib)
    ephi = _eval_calibrated_era_flux(era_group, samp["x0"], samp["y0"], samp["sx0"], samp["sy0"], samp["e0"], samp["q0"], calib, lumi_fb=1.0)
    lq = samp["log_q_slope"]
    ok = np.isfinite(lq) & np.isfinite(ephi) & (ephi > 0.0)
    we = np.where(ok, np.exp(np.log(np.maximum(ephi, 1e-300)) - np.where(ok, lq, 0.0)), 0.0)
    we = np.where(np.isfinite(we), we, 0.0)
    return (we * sc_era) / float(max(len(lq), 1)), sc_era


def _compute_core_mu_per_fb_check(calib: Mapping[str, Any], n_rays: int = 50_000) -> dict[str, Any]:
    """Audit core (r<120 mm, theta<25 mrad, E in [100,2000] GeV, both charges) & full-domain integrals per fb^-1."""
    rng = np.random.default_rng(2284242)
    r = 120.0 * np.sqrt(rng.random(n_rays))
    ph = 2.0 * math.pi * rng.random(n_rays)
    x0, y0 = r * np.cos(ph), r * np.sin(ph)
    sr = math.tan(0.025) * np.sqrt(rng.random(n_rays))
    sph = 2.0 * math.pi * rng.random(n_rays)
    sx0, sy0 = sr * np.cos(sph), sr * np.sin(sph)
    e0 = 100.0 * np.exp(rng.random(n_rays) * math.log(2000.0 / 100.0))
    q0 = np.where(rng.random(n_rays) < 0.5, -1.0, 1.0)
    vol = (math.pi * 120.0 ** 2) * (math.pi * math.tan(0.025) ** 2) * math.log(2000.0 / 100.0) * e0 * 2.0
    eras_out: dict[str, dict[str, float]] = {}
    for ename in ("2022_2023", "2024_noCaloNu", "2024_CaloNu", "2025_2026"):
        sc_era, b_full, e_full = _get_era_flux_scale(ename, calib)
        ep = _eval_calibrated_era_flux(ename, x0, y0, sx0, sy0, e0, q0, calib, lumi_fb=1.0)
        c_raw = float(np.mean(ep * vol))
        eras_out[ename] = {
            "sc_era": sc_era,
            "core_raw_sc1": c_raw,
            "core_scaled": c_raw * sc_era,
            "full_domain_base": b_full,
            "full_domain_raw_sc1": e_full,
            "full_domain_scaled": e_full * sc_era,
        }
    return {
        "flux_norm_contract": "s227_exact_1p8e7_proposal_independent_per_era",
        "analytic_prior_core": float(np.mean(eval_analytic_flux_prior(x0, y0, sx0, sy0, e0, q0, lumi_fb=1.0) * vol)),
        "eras": eras_out,
    }


def run_rbcv_mfis_and_export_lut(
    staged: Mapping[str, np.ndarray], meta: Mapping[str, Any], strata: Sequence[Mapping[str, Any]],
    ft: FaserFieldTable, eps_lut: np.ndarray, eps_cuts: np.ndarray, calib: Mapping[str, Any],
    out_dir: Path, lut_out_path: Path, *, m2_per_geom: int = 500_000, k_rb: int = 32,
    device: str = "cuda", bend_asym: float = 0.0,
) -> dict[str, Any]:
    s_fn = sample_rays_from_mfis_strata(strata, m2_per_geom, seed=2281001)
    s_cn = sample_rays_from_mfis_strata(strata, m2_per_geom, seed=2281002)
    rb_fn = raytrace_rb_fp64(s_fn["x0"], s_fn["y0"], s_fn["sx0"], s_fn["sy0"], s_fn["e0"], s_fn["q0"],
                             ft, eps_lut, eps_cuts, k_rb=k_rb, is_calonu=False, seed_base=2282001, bend_asym=bend_asym, device=device)
    rb_cn = raytrace_rb_fp64(s_cn["x0"], s_cn["y0"], s_cn["sx0"], s_cn["sy0"], s_cn["e0"], s_cn["q0"],
                             ft, eps_lut, eps_cuts, k_rb=k_rb, is_calonu=True, seed_base=2282002, bend_asym=bend_asym, device=device)

    # Dedicated wide-radius (r_max = 340 mm, matching s227) VR1/VR2 GPU pool so outer VetoGm [260, 320] mm is never clipped!
    vr_strata = [dict(s) for s in strata]
    for s in vr_strata:
        if s.get("ang_mode") == "iso_gauss":
            s["r_max_mm"] = max(float(s["r_max_mm"]), 340.0)
            s["sigma_theta_rad"] = max(float(s["sigma_theta_rad"]), 0.085)
    m2_vr = max(100_000, m2_per_geom // 2)
    sv_fn = sample_rays_from_mfis_strata(vr_strata, m2_vr, seed=2281501)
    sv_cn = sample_rays_from_mfis_strata(vr_strata, m2_vr, seed=2281502)
    rb_vr_fn = raytrace_rb_fp64(sv_fn["x0"], sv_fn["y0"], sv_fn["sx0"], sv_fn["sy0"], sv_fn["e0"], sv_fn["q0"],
                                ft, eps_lut, eps_cuts, k_rb=k_rb, is_calonu=False, seed_base=2282501, bend_asym=bend_asym, device=device)
    rb_vr_cn = raytrace_rb_fp64(sv_cn["x0"], sv_cn["y0"], sv_cn["sx0"], sv_cn["sy0"], sv_cn["e0"], sv_cn["q0"],
                                ft, eps_lut, eps_cuts, k_rb=k_rb, is_calonu=True, seed_base=2282502, bend_asym=bend_asym, device=device)

    w_fn_22, sc_22 = _compute_flux_norm_ratio("2022_2023", s_fn, calib)
    w_fn_24, sc_24 = _compute_flux_norm_ratio("2024_noCaloNu", s_fn, calib)
    w_fn_25, sc_25 = _compute_flux_norm_ratio("2025_2026", s_fn, calib)
    w_cn_24, sc_cn = _compute_flux_norm_ratio("2024_CaloNu", s_cn, calib)

    wv_fn_22, _ = _compute_flux_norm_ratio("2022_2023", sv_fn, calib)
    wv_fn_24, _ = _compute_flux_norm_ratio("2024_noCaloNu", sv_fn, calib)
    wv_fn_25, _ = _compute_flux_norm_ratio("2025_2026", sv_fn, calib)
    wv_fn_25only, _ = _compute_flux_norm_ratio("2025", sv_fn, calib)
    wv_cn_24, _ = _compute_flux_norm_ratio("2024_CaloNu", sv_cn, calib)
    wv_fn_r3 = RUN3_GEOM_LUMI_FB["2022_2023"] * wv_fn_22 + RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"] * wv_fn_24 + RUN25_26_FASERNU_FB * wv_fn_25
    wv_cn_r3 = RUN3_GEOM_LUMI_FB["2024_CaloNu"] * wv_cn_24

    w_fn_2224 = RUN22_24_GEOM_LUMI_FB["2022_2023"] * w_fn_22 + RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"] * w_fn_24
    w_cn_2224 = RUN22_24_GEOM_LUMI_FB["2024_CaloNu"] * w_cn_24
    w_fn_r3 = RUN3_GEOM_LUMI_FB["2022_2023"] * w_fn_22 + RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"] * w_fn_24 + RUN25_26_FASERNU_FB * w_fn_25
    w_cn_r3 = RUN3_GEOM_LUMI_FB["2024_CaloNu"] * w_cn_24

    has_pilot = bool(meta.get("has_mfis_pilot")) and ("pilot__log_q_mfis_slope" in staged)
    pilot_diag: dict[str, Any] = {"has_mfis_pilot": has_pilot, "n_nan_inf_weights": 0}
    pilot_g: dict[str, dict[str, Any]] = {}
    if has_pilot:
        pa = {k.split("pilot__", 1)[1]: staged[k] for k in staged if k.startswith("pilot__")}
        is_can = np.asarray(pa.get("is_canary", np.zeros(len(pa["pz0_gev"]))), dtype=np.int32) != 0
        is_cnp = np.asarray(pa["is_calonu_geom"], dtype=np.int32) != 0
        for gname, mg, is_cn in (("fasernu", (~is_can) & (~is_cnp), False), ("calonu", (~is_can) & is_cnp, True)):
            idx = np.flatnonzero(mg)
            if idx.size < 20:
                continue
            sub = {k: v[idx] for k, v in pa.items()}
            vx, vy, vz, sx, sy, e0 = (np.asarray(sub[c], dtype=np.float64) for c in
                                      ("truth_vx_mm", "truth_vy_mm", "truth_vz_mm", "truth_sx", "truth_sy", "truth_e_gev"))
            qtr = np.where(np.asarray(sub["truth_pdg"], dtype=np.int32) == 13, -1.0, 1.0)
            dzb = Z_GEN_PLANE_MM - np.where(np.isfinite(vz), vz, Z_GEN_PLANE_MM)
            x0p, y0p, lqs = vx + sx * dzb, vy + sy * dzb, np.asarray(sub["log_q_mfis_slope"], dtype=np.float64)

            def _pw(ename: str, scn: float) -> tuple[np.ndarray, int]:
                pe = _eval_calibrated_era_flux(ename, x0p, y0p, sx, sy, e0, qtr, calib, lumi_fb=1.0)
                bad = (~np.isfinite(lqs)) | (~np.isfinite(pe)) | (pe <= 0.0)
                we = np.where(~bad, np.exp(np.log(np.maximum(pe, 1e-300)) - np.where(~bad, lqs, 0.0)) * scn, 0.0)
                return np.where(np.isfinite(we), we, 0.0), int(np.count_nonzero(bad))

            if not is_cn:
                w22, b22 = _pw("2022_2023", sc_22); w24, b24 = _pw("2024_noCaloNu", sc_24); w25, b25 = _pw("2025_2026", sc_25)
                pilot_diag["n_nan_inf_weights"] += max(b22, b24, b25)
                w2224 = RUN22_24_GEOM_LUMI_FB["2022_2023"] * w22 + RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"] * w24
                wr3 = RUN3_GEOM_LUMI_FB["2022_2023"] * w22 + RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"] * w24 + RUN25_26_FASERNU_FB * w25
            else:
                wcn, bcn = _pw("2024_CaloNu", sc_cn)
                pilot_diag["n_nan_inf_weights"] += bcn
                w2224, wr3 = RUN22_24_GEOM_LUMI_FB["2024_CaloNu"] * wcn, RUN3_GEOM_LUMI_FB["2024_CaloNu"] * wcn
            rb_p = raytrace_rb_fp64(x0p, y0p, sx, sy, e0, qtr, ft, eps_lut, eps_cuts, k_rb=k_rb, is_calonu=is_cn,
                                    seed_base=2283001 + (10 if is_cn else 0), bend_asym=bend_asym, device=device)
            pilot_g[gname] = {"sub": sub, "n": int(idx.size), "w_2224": w2224, "w_r3": wr3, "rb_pair": rb_p,
                              "fold_a": (np.asarray(sub["event_id"], dtype=np.uint64) & np.uint64(1)) == np.uint64(0)}

    wp_gkey = {"WP0": "g_wp0", "WP1": "g_wp1", "WP2": "g_wp2"}
    mfis_rows, wp_results = [], {}
    rb_scale_fn, rb_scale_cn = 1.0, 1.0
    rb_scale_fn_from_pilot, rb_scale_cn_from_pilot = False, False
    for wp in WP_SPECS:
        wid, gk = wp["id"], wp_gkey[wp["id"][:3]]
        per_specs = (
            ("2022_24_exact3era", RUN22_24_TOTAL_FB, w_fn_2224, w_cn_2224, "w_2224"),
            ("Run3_335p92fb", RUN3_TOTAL_FB, w_fn_r3, w_cn_r3, "w_r3"),
        )
        for plbl, ltot, wf_g, wc_g, pwk in per_specs:
            y2f, v2f = float(np.sum(wf_g * rb_fn[gk])), float(np.sum((wf_g * rb_fn[gk]) ** 2))
            y2c, v2c = float(np.sum(wc_g * rb_cn[gk])), float(np.sum((wc_g * rb_cn[gk]) ** 2))
            mu_t = var_t = var_n = 0.0
            rhos, wp_list, pilot_w_supp, npass, ngen, mode = [], [], [], 0, 0, "rb_f2_gpu_only"
            for gn, y2g, v2g in (("fasernu", y2f, v2f), ("calonu", y2c, v2c)):
                if gn in pilot_g:
                    mode = "rbcv_mfis_2fold"
                    pg = pilot_g[gn]
                    mh = _eval_pilot_wp_mask(pg["sub"], wp)
                    wev = pg[pwk]
                    r = crossfit_mfmc_estimate(mh.astype(np.float64) * wev, pg["rb_pair"][gk] * wev, y2g, v2g, fold_mask_a=pg["fold_a"])
                    mg = max(0.0, float(r["mu_mfmc"]))
                    mu_t += mg; var_t += max(0.0, float(r["var_mfmc"])); var_n += max(0.0, float(r["var_hf"]))
                    rhos.append(float(r["rho12_cv"])); npass += int(np.count_nonzero(mh)); ngen += pg["n"]
                    w_unit = wev / float(pg["n"])
                    if np.any(mh):
                        wp_list.append(w_unit[mh])
                    supp = (pg["rb_pair"][gk] > 0.0) & (w_unit > 0.0)
                    pilot_w_supp.append(w_unit[supp] if np.any(supp) else w_unit[w_unit > 0.0])
                    if wid == "WP2_circle_q30" and plbl == "Run3_335p92fb" and y2g > 0.0 and mg > 0.0:
                        if gn == "fasernu":
                            rb_scale_fn, rb_scale_fn_from_pilot = float(np.clip(mg / y2g, 0.25, 4.0)), True
                        else:
                            rb_scale_cn, rb_scale_cn_from_pilot = float(np.clip(mg / y2g, 0.25, 4.0)), True
                else:
                    mu_t += y2g; var_t += v2g; var_n += v2g; ngen += m2_per_geom
            if mode == "rbcv_mfis_2fold":
                if wp_list:
                    wcat = np.concatenate(wp_list)
                    sw, sw2 = float(np.sum(wcat)), float(np.sum(wcat * wcat))
                    neff, wtyp = (sw * sw / sw2) if sw2 > 0 else 0.0, float(np.median(wcat))
                else:
                    # Strictly NEVER substitute surrogate GPU weights when pilot k_pass == 0!
                    neff = 0.0
                    pcat = np.concatenate([a for a in pilot_w_supp if a.size > 0]) if any(a.size > 0 for a in pilot_w_supp) else np.empty(0)
                    wtyp = float(np.median(pcat)) if pcat.size > 0 else 0.0
            else:
                wf2 = np.concatenate([wf_g * rb_fn[gk], wc_g * rb_cn[gk]])
                pos = wf2[wf2 > 0.0]
                sw, sw2 = float(np.sum(pos)), float(np.sum(pos * pos))
                neff, wtyp = (sw * sw / sw2) if sw2 > 0 else 0.0, (float(np.median(pos)) if pos.size > 0 else 0.0)
            m1 = (var_n / var_t) if (var_t > 1e-30 and var_n > 0.0) else 1.0
            rho = float(np.mean(rhos)) if rhos else 0.0
            ul90 = mc_gamma_poisson_ul(mu_t, var_t, cl=0.90, w_typ=wtyp)
            ulr = (ul90 / mu_t) if mu_t > 1e-12 else float("nan")
            wp_results[f"{wid}__{plbl}"] = {
                "wp_id": wid, "period": plbl, "mode": mode, "lumi_fb": ltot, "n_gen": ngen, "n_pass_raw": npass,
                "b_geom": mu_t, "sigma_mc": math.sqrt(max(var_t, 0.0)), "ul90": ul90, "ul90_over_central": ulr,
                "kish_neff": neff, "rho12_cv": rho, "m1_var_reduction": m1, "w_typ_used": wtyp,
            }
            mfis_rows.append([wid, plbl, mode, f"{ltot:.3f}", str(ngen), str(npass), f"{mu_t:.6e}",
                              f"{math.sqrt(max(var_t, 0.0)):.6e}", f"{ul90:.6e}",
                              f"{ulr:.4f}" if math.isfinite(ulr) else "nan", f"{neff:.2f}", f"{rho:.4f}", f"{m1:.4f}"])

    write_tsv(out_dir / "mfis_neff_m1.tsv",
              ["wp_id", "period", "estimator_mode", "lumi_fb", "n_gen", "n_pass_raw", "B_geom", "sigma_mc",
               "UL90", "UL90_over_central", "kish_Neff", "rho12_cv", "M1_var_reduction"], mfis_rows)

    # Export WP4 bgeom_cell_lut.npz using strictly matched kk=0 kinematics & p_tht_k0 (zero kk=0/K_RB coupling bias!)
    cy, cv = np.zeros((15, 4, 5, 8, 2, 4)), np.zeros((15, 4, 5, 8, 2, 4))
    cy110, cv110 = np.zeros((15, 4, 5, 8, 2, 4)), np.zeros((15, 4, 5, 8, 2, 4))
    cb30y, cb30v = np.zeros((15, 4, 5, 2, 4, N_ANALYSIS_BINS)), np.zeros((15, 4, 5, 2, 4, N_ANALYSIS_BINS))
    for ei, smp, rbd, we in (
        (0, s_fn, rb_fn, w_fn_22 * RUN3_GEOM_LUMI_FB["2022_2023"] * rb_scale_fn),
        (1, s_fn, rb_fn, w_fn_24 * RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"] * rb_scale_fn),
        (2, s_cn, rb_cn, w_cn_24 * RUN3_GEOM_LUMI_FB["2024_CaloNu"] * rb_scale_cn),
        (3, s_fn, rb_fn, w_fn_25 * RUN25_26_FASERNU_FB * rb_scale_fn),
    ):
        rm, pz, th, ri, rv = rbd["r_max_k0"], rbd["pz0_k0"], rbd["theta_k0"], rbd["r_ift_k0"], rbd["r_vn_k0"]
        wt = we * rbd["p_tht_k0"]
        mok = (wt > 0.0) & np.isfinite(rm) & np.isfinite(pz) & np.isfinite(th) & (pz >= 100.0) & (rm < 210.0) & (th < 45.0) & (ri < 95.0) & (rv < 120.0)
        if not np.any(mok):
            continue
        ir = np.clip(np.searchsorted(LUT_RMAX_EDGES, rm[mok], side="right") - 1, 0, 14)
        ip = np.clip(np.searchsorted(LUT_PZ_EDGES, pz[mok], side="right") - 1, 0, 3)
        it = np.clip(np.searchsorted(LUT_TH_EDGES, th[mok], side="right") - 1, 0, 4)
        iph = np.clip(np.searchsorted(LUT_PHI_EDGES, np.arctan2(rbd["y_s1_k0"][mok], rbd["x_s1_k0"][mok]), side="right") - 1, 0, 7)
        iq = np.where(smp["q0"][mok] > 0.0, 0, 1)
        b30 = _assign_analysis_bin_30(pz[mok], smp["q0"][mok], th[mok], r_vn_mm=rv[mok])
        wv = wt[mok]
        np.add.at(cy, (ir, ip, it, iph, iq, ei), wv); np.add.at(cv, (ir, ip, it, iph, iq, ei), wv * wv)
        m11 = rv[mok] < 110.0
        if np.any(m11):
            np.add.at(cy110, (ir[m11], ip[m11], it[m11], iph[m11], iq[m11], ei), wv[m11])
            np.add.at(cv110, (ir[m11], ip[m11], it[m11], iph[m11], iq[m11], ei), wv[m11] ** 2)
        np.add.at(cb30y, (ir, ip, it, iq, ei, b30), wv); np.add.at(cb30v, (ir, ip, it, iq, ei, b30), wv * wv)

    wfl = float(np.median(w_fn_24[w_fn_24 > 0.0])) * 100.0 if np.any(w_fn_24 > 0.0) else 1e-4
    lut_out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        lut_out_path, rmax_edges_mm=LUT_RMAX_EDGES, pz_edges_gev=LUT_PZ_EDGES, theta_edges_mrad=LUT_TH_EDGES,
        phi_edges_rad=LUT_PHI_EDGES, charge_labels=np.array(["mup", "mum"], dtype=np.str_),
        era_labels=np.array(LUT_ERA_LABELS, dtype=np.str_), bgeom_yield=cy, bgeom_var_mc=cv,
        bgeom_w_eff=np.where(cy > 0.0, cv / np.maximum(cy, 1e-300), wfl),
        bgeom_yield_rvn110=cy110, bgeom_var_mc_rvn110=cv110, bgeom_bin30_yield=cb30y, bgeom_bin30_var_mc=cb30v,
        rb_scale_fn=np.array([rb_scale_fn]), rb_scale_cn=np.array([rb_scale_cn]),
        wp_summary_json=np.array(json.dumps(_sanitize_json(wp_results), sort_keys=True, allow_nan=False), dtype=np.str_),
    )
    return {
        "pilot_diag": {**pilot_diag, "rb_scale_fn_from_pilot": rb_scale_fn_from_pilot, "rb_scale_cn_from_pilot": rb_scale_cn_from_pilot},
        "wp_results": wp_results, "rb_fn": rb_vr_fn, "rb_cn": rb_vr_cn,
        "w_fn_22": wv_fn_22, "w_fn_24": wv_fn_24, "w_fn_25": wv_fn_25, "w_fn_25only": wv_fn_25only, "w_cn_24": wv_cn_24,
        "w_fn_r3": wv_fn_r3, "w_cn_r3": wv_cn_r3, "rb_scale_fn": rb_scale_fn, "rb_scale_cn": rb_scale_cn,
    }


# ---------------------------------------------------------------------------
# 6. Non-Circular VR1 & VR2 Closure (Before vs After + Disjoint-CR p_{01,GM})
# ---------------------------------------------------------------------------
def _measure_disjoint_vetogm_crosstalk(soa_dir: Path, calib: Mapping[str, Any], vg_off: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    res: dict[str, Any] = {
        "source": "physical_fallback", "p01_gm": 1.55e-4, "p01_lo": 1.0e-4, "p01_hi": 2.3e-4,
        "n_single_cr": 0.0, "n_both_cr": 0.0, "n_dist_coll_dropped": 0,
        "s227_soa_checked": False, "blinding_leaked_2025_26_sr": 0,
    }
    if not (soa_dir / "s227_soa_manifest.json").is_file():
        return res
    try:
        # Fail-closed: ONLY catch FileNotFoundError; NEVER swallow blinding RuntimeError!
        soa = load_s227_soa(soa_dir, streams=("data_vetogm",), calib=calib, vetogm_offsets=vg_off, enforce_blinding=True)
    except FileNotFoundError:
        return res
    manifest = soa.get("manifest", {})
    leaked = int(manifest.get("blinding_leaked_data", -1))
    if leaked != 0:
        raise RuntimeError(f"BLINDING VIOLATION: s227_soa manifest reports blinding_leaked_data={leaked}")
    res["s227_soa_checked"] = True
    res["blinding_leaked_2025_26_sr"] = leaked
    dv = soa.get("data_vetogm")
    if not dv or len(dv.get("pz0_gev", ())) == 0:
        return res
    blind_bits = (FLAG_BLIND_L2 | FLAG_BLIND_L3 | FLAG_BLIND_L4 | FLAG_BLINDED_NOPS23
                  | FLAG_IS_MC | FLAG_DEAD_VN_HV | FLAG_PASS_KIN_SR_NOM)
    n_tot, ns, nb, ndrop = int(len(dv["pz0_gev"])), 0.0, 0.0, 0
    for lo in range(0, n_tot, 4_000_000):
        hi = min(n_tot, lo + 4_000_000)
        fl = np.asarray(dv["flags_s227"][lo:hi], dtype=np.uint32)
        reg = np.asarray(dv["region_s227"][lo:hi], dtype=np.int32) if "region_s227" in dv else np.zeros(hi - lo, dtype=np.int32)
        dc = np.asarray(dv["dist_coll"][lo:hi], dtype=np.int32) if "dist_coll" in dv else np.zeros(hi - lo, dtype=np.int32)
        bad_dc = np.abs(dc) >= 3564
        ndrop += int(np.count_nonzero(bad_dc))
        mcr = ((~bad_dc) & (dc == 0) & ((fl & blind_bits) == 0) & ((fl & FLAG_VETOGM_ACTIVE) != 0)
               & (reg != REG_KIN_SR) & (reg != REG_RELAXED_SR_ONLY)
               & (((fl & FLAG_IS_W1_PROMPT2H) != 0) | (reg == REG_VR_OUTER_ATLAS)))
        idx = np.flatnonzero(mcr)
        if idx.size == 0:
            continue
        q0, q1 = np.asarray(dv["gm0_q_raw"][lo:hi][idx], dtype=np.float64), np.asarray(dv["gm1_q_raw"][lo:hi][idx], dtype=np.float64)
        c0, c1, hc = compute_calibrated_vetogm_dt_arrays(
            np.asarray(dv["run"][lo:hi][idx], dtype=np.int64),
            np.asarray(dv["gm0_dt_raw"][lo:hi][idx], dtype=np.float64),
            np.asarray(dv["gm1_dt_raw"][lo:hi][idx], dtype=np.float64), vg_off)
        h0 = hc & np.isfinite(q0) & (q0 >= 30.0) & np.isfinite(c0) & (np.abs(c0) < 4.5)
        h1 = hc & np.isfinite(q1) & (q1 >= 30.0) & np.isfinite(c1) & (np.abs(c1) < 4.5)
        ns += float(np.count_nonzero(h0 ^ h1)); nb += float(np.count_nonzero(h0 & h1))
    if ns >= 500.0:
        p, lp, hp = clopper_pearson(nb, ns + nb)
        res.update({"source": "data_vetogm_disjoint_W1_outer_CR", "p01_gm": p, "p01_lo": lp, "p01_hi": hp,
                    "n_single_cr": ns, "n_both_cr": nb, "n_dist_coll_dropped": ndrop})
    else:
        res["n_dist_coll_dropped"] = ndrop
    return res


def evaluate_vr1_vr2_closure(staged: Mapping[str, np.ndarray], meta: Mapping[str, Any], eps_res: Mapping[str, Any],
                             rb_res: Mapping[str, Any], s227_atlas: Mapping[str, Any], p01_info: Mapping[str, Any],
                             out_dir: Path) -> dict[str, Any]:
    s227_vrs = {r["vr_id"]: r for r in s227_atlas.get("vr_summary", {}).get("results", []) if isinstance(r, Mapping)}
    d1 = s227_vrs.get("VR1_Halbach_Annulus", {}).get("details", {})
    d2 = s227_vrs.get("VR2_VetoGm_BlindFold", {}).get("details", {})
    obs_out = np.asarray(d1.get("outer_obs_bins", S227_VR1_REF["outer_obs"]), dtype=np.float64)
    w2_out = np.asarray(d1.get("outer_obs_w2_bins", S227_VR1_REF["outer_w2"]), dtype=np.float64)
    s27_out = np.asarray(d1.get("outer_pred_bins", S227_VR1_REF["outer_pred"]), dtype=np.float64)
    obs_gm = np.asarray(d1.get("vetogm_ann_obs_bins", S227_VR1_REF["gm_obs"]), dtype=np.float64)
    s27_gm = np.asarray(d1.get("vetogm_ann_pred_bins", S227_VR1_REF["gm_pred"]), dtype=np.float64)
    obs_v2 = np.asarray(d2.get("obs_bins", S227_VR2_REF["obs"]), dtype=np.float64)
    s27_v2 = np.asarray(d2.get("pred_bins", S227_VR2_REF["pred"]), dtype=np.float64)

    rb_fn, rb_cn = rb_res["rb_fn"], rb_res["rb_cn"]
    wf_r3, wc_r3, w_gm59 = rb_res["w_fn_r3"], rb_res["w_cn_r3"], rb_res["w_fn_25only"] * VETOGM_LIVE_LUMI_FB
    p_out = (wf_r3[:, None] * rb_fn["g_vr1_out5"]).sum(axis=0) + (wc_r3[:, None] * rb_cn["g_vr1_out5"]).sum(axis=0)
    v_out = ((wf_r3[:, None] * rb_fn["g_vr1_out5"]) ** 2).sum(axis=0) + ((wc_r3[:, None] * rb_cn["g_vr1_out5"]) ** 2).sum(axis=0)
    p_gm = (w_gm59[:, None] * rb_fn["g_vr1_gm4"]).sum(axis=0)
    v_gm = ((w_gm59[:, None] * rb_fn["g_vr1_gm4"]) ** 2).sum(axis=0)

    pv2_raw = (w_gm59[:, None] * rb_fn["g_vr2_ex3"]).sum(axis=0)
    vv2_raw = ((w_gm59[:, None] * rb_fn["g_vr2_ex3"]) ** 2).sum(axis=0)
    p01 = float(np.clip(p01_info.get("p01_gm", 1.55e-4), 0.0, 0.05))
    p01_sig = 0.5 * max(float(p01_info.get("p01_hi", p01)) - float(p01_info.get("p01_lo", p01)), 0.3 * p01)
    p_v2 = np.array([pv2_raw[0] * (1.0 - p01), pv2_raw[1] * (1.0 - p01), pv2_raw[2] + p01 * (pv2_raw[0] + pv2_raw[1])])
    v_v2 = np.array([vv2_raw[0], vv2_raw[1], vv2_raw[2] + (p01_sig * (pv2_raw[0] + pv2_raw[1])) ** 2])

    o1_all, w2_all = np.concatenate([obs_out, obs_gm]), np.concatenate([w2_out, 2.0 * obs_gm])
    p1_27, p1_28 = np.concatenate([s27_out, s27_gm]), np.concatenate([p_out, p_gm])
    _, pulls1_27, _ = baker_cousins_pull(o1_all, p1_27, (0.12 * p1_27) ** 2, w2_all, 67.0)
    dev1_28, pulls1_28, pval1_28 = baker_cousins_pull(o1_all, p1_28, np.concatenate([v_out, v_gm]) + (0.12 * p1_28) ** 2, w2_all, 67.0)
    _, pulls2_27, _ = baker_cousins_pull(obs_v2, s27_v2, (0.10 * s27_v2) ** 2, 2.0 * obs_v2, 2.0)
    dev2_28, pulls2_28, pval2_28 = baker_cousins_pull(obs_v2, p_v2, v_v2 + (0.10 * p_v2) ** 2, 2.0 * obs_v2, 2.0)

    rows = []
    for i in range(5):
        rows.append(["VR1_SubA_outer", "lt1_Run3", f"r_max[{VR1_OUTER_EDGES[i]:.0f},{VR1_OUTER_EDGES[i+1]:.0f})",
                     f"{obs_out[i]:.1f}", f"{s27_out[i]:.2f}", f"{p_out[i]:.2f}", f"{s27_out[i]/max(obs_out[i],1e-12):.3f}",
                     f"{p_out[i]/max(obs_out[i],1e-12):.3f}", f"{pulls1_27[i]:.3f}", f"{pulls1_28[i]:.3f}"])
    for i in range(4):
        rows.append(["VR1_SubB_VetoGm", "lt1_2025gm", f"r_max[{VR1_GM_EDGES[i]:.1f},{VR1_GM_EDGES[i+1]:.1f})",
                     f"{obs_gm[i]:.1f}", f"{s27_gm[i]:.2f}", f"{p_gm[i]:.2f}", f"{s27_gm[i]/max(obs_gm[i],1e-12):.3f}",
                     f"{p_gm[i]/max(obs_gm[i],1e-12):.3f}", f"{pulls1_27[5+i]:.3f}", f"{pulls1_28[5+i]:.3f}"])
    for i, bn in enumerate(S227_VR2_REF["labels"]):
        rows.append(["VR2_VetoGm_BlindFold", "lt1_2025gm", bn, f"{obs_v2[i]:.1f}", f"{s27_v2[i]:.2f}", f"{p_v2[i]:.2f}",
                     f"{s27_v2[i]/max(obs_v2[i],1e-12):.3f}", f"{p_v2[i]/max(obs_v2[i],1e-12):.3f}",
                     f"{pulls2_27[i]:.3f}", f"{pulls2_28[i]:.3f}"])
    rows.append(["VR2_VetoGm_BlindFold", "lt1_2025gm_geom_only", "gm0_and_gm1_geom_only",
                 f"{obs_v2[2]:.1f}", f"{s27_v2[2]:.2f}", f"{pv2_raw[2]:.2f}",
                 f"{s27_v2[2]/max(obs_v2[2],1e-12):.3f}", f"{pv2_raw[2]/max(obs_v2[2],1e-12):.3f}", "nan", "nan"])

    vr1_2224: dict[str, Any] = {}
    if meta.get("has_data2224_vr1") and "data2224_vr1_rmax" in staged:
        hrm = np.asarray(staged["data2224_vr1_rmax"], dtype=np.float64)
        rc22 = 0.5 * (VR1_2224_EDGES[:-1] + VR1_2224_EDGES[1:])
        tsc7 = np.asarray(eps_res["eps_cuts_r_1d"], dtype=np.float64)[np.clip(np.searchsorted(EPS4_R_EDGES, rc22, side="right") - 1, 0, 13)]
        for ei, el, we, rbe in (
            (0, "2022_2023", rb_res["w_fn_22"] * RUN22_24_GEOM_LUMI_FB["2022_2023"], rb_fn),
            (1, "2024_noCaloNu", rb_res["w_fn_24"] * RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"], rb_fn),
            (2, "2024_CaloNu", rb_res["w_cn_24"] * RUN22_24_GEOM_LUMI_FB["2024_CaloNu"], rb_cn),
        ):
            plt7 = (we[:, None] * rbe["g_vr1_2224_7"]).sum(axis=0)
            vlt7 = ((we[:, None] * rbe["g_vr1_2224_7"]) ** 2).sum(axis=0)
            for si, sl, sc7 in ((0, "lt1", np.ones(7)), (1, "tight", tsc7)):
                o7 = np.array([float(np.sum(hrm[ei, si, 0, int(VR1_2224_EDGES[b]):int(VR1_2224_EDGES[b + 1])])) for b in range(7)])
                p7 = plt7 * sc7
                _, pl7, _ = baker_cousins_pull(o7, p7, vlt7 * (sc7 ** 2) + (0.12 * p7) ** 2, o7, 1.0)
                vr1_2224[f"{el}__{sl}"] = {"obs": o7.tolist(), "pred_s228": p7.tolist(), "pulls": pl7.tolist(),
                                           "obs_sum": float(np.sum(o7)), "pred_sum": float(np.sum(p7)), "med_abs_pull": float(np.median(np.abs(pl7)))}
                for b in range(7):
                    rows.append([f"VR1_2224_{el}", sl, f"r_max[{VR1_2224_EDGES[b]:.0f},{VR1_2224_EDGES[b+1]:.0f})",
                                 f"{o7[b]:.1f}", "nan", f"{p7[b]:.2f}", "nan", f"{p7[b]/max(o7[b],1e-12):.3f}", "nan", f"{pl7[b]:.3f}"])

    write_tsv(out_dir / "vr_closure_before_after.tsv",
              ["region", "selection_level", "bin", "obs", "pred_s227", "pred_s228",
               "ratio_s227_over_obs", "ratio_s228_over_obs", "pull_s227", "pull_s228"], rows)
    return {
        "vr1_sub_a": {"obs": obs_out.tolist(), "obs_w2": w2_out.tolist(), "pred_s227": s27_out.tolist(), "pred_s228": p_out.tolist(),
                      "ratio_s227": float(np.sum(s27_out) / max(np.sum(obs_out), 1.0)),
                      "ratio_s228": float(np.sum(p_out) / max(np.sum(obs_out), 1.0)),
                      "peak_ratio_s227": float(np.max(s27_out / np.maximum(obs_out, 1.0))),
                      "peak_ratio_s228": float(np.max(p_out / np.maximum(obs_out, 1.0)))},
        "vr1_sub_b": {"obs": obs_gm.tolist(), "obs_w2": (2.0 * obs_gm).tolist(), "pred_s227": s27_gm.tolist(), "pred_s228": p_gm.tolist(),
                      "ratio_s227": float(np.sum(s27_gm) / max(np.sum(obs_gm), 1.0)),
                      "ratio_s228": float(np.sum(p_gm) / max(np.sum(obs_gm), 1.0))},
        "vr1_combined": {"ratio_s227": float(np.sum(p1_27) / max(np.sum(o1_all), 1.0)),
                         "ratio_s228": float(np.sum(p1_28) / max(np.sum(o1_all), 1.0)),
                         "med_abs_pull_s227": float(np.median(np.abs(pulls1_27))),
                         "med_abs_pull_s228": float(np.median(np.abs(pulls1_28))),
                         "pulls_s228": pulls1_28.tolist(), "deviance_s228": dev1_28, "p_value_s228": pval1_28},
        "vr2": {"labels": list(S227_VR2_REF["labels"]), "obs": obs_v2.tolist(), "pred_s227": s27_v2.tolist(), "pred_s228": p_v2.tolist(),
                "pred_s228_geom_only": pv2_raw.tolist(), "pred_s228_plus_crosstalk": p_v2.tolist(),
                "gm_both_geom_only": float(pv2_raw[2]), "gm_both_plus_crosstalk": float(p_v2[2]),
                "ratio_s227": float(np.sum(s27_v2) / max(np.sum(obs_v2), 1.0)), "ratio_s228": float(np.sum(p_v2) / max(np.sum(obs_v2), 1.0)),
                "med_abs_pull_s227": float(np.median(np.abs(pulls2_27))), "med_abs_pull_s228": float(np.median(np.abs(pulls2_28))),
                "pulls_s228": pulls2_28.tolist(), "deviance_s228": dev2_28, "p_value_s228": pval2_28, "p01_gm_info": dict(p01_info)},
        "vr1_2224_by_era": vr1_2224,
    }


# ---------------------------------------------------------------------------
# 7. Four Publication-Grade 300-DPI PNGs (Strict Mathtext-Safe!)
# ---------------------------------------------------------------------------
def make_figures(eps_res: Mapping[str, Any], vr_res: Mapping[str, Any],
                 mfis_res: Mapping[str, Any] | None, out_dir: Path, *, include_fig07: bool = True) -> list[str]:
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
                         "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.0, "savefig.dpi": 300})
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    # fig04_epsreco_r_phi_pz_theta.png
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))
    sa = eps_res["slices"]["combined_all_mu"]
    rc, er = np.asarray(sa["r_centers_mm"]), np.asarray(sa["eps_reco_oct"])
    elo, ehi = np.asarray(sa["eps_reco_oct_lo"]), np.asarray(sa["eps_reco_oct_hi"])
    ax = axes[0, 0]
    ax.plot(rc, np.asarray(sa["n_p2_oct"]) / np.maximum(np.asarray(sa["n_all"]), 1.0), "s--", color="#1f77b4", lw=1.4, ms=4, label=r"$P_2$ (8-mod SCT active)")
    mf = np.isfinite(er)
    if np.any(mf):
        ax.errorbar(rc[mf], er[mf], yerr=[np.maximum(0, er[mf] - elo[mf]), np.maximum(0, ehi[mf] - er[mf])],
                    fmt="o-", color="#d62728", lw=1.6, ms=4.5, capsize=2.5, label=r"$P_3 = \varepsilon_{\mathrm{reco}}$ (SCT)")
    ax.plot(rc, eps_res["eps_reco_r_1d"], "-", color="#2ca02c", lw=1.6, alpha=0.85, label=r"Smooth reg. $\varepsilon_{\mathrm{reco}}(r)$")
    ax.plot(rc, eps_res["eps_cuts_r_1d"], "^:", color="#9467bd", lw=1.3, ms=4, label=r"$P_4 = \varepsilon_{\mathrm{cuts}}$ (WP0 qual)")
    ax.axvline(100.0, color="gray", ls="--", lw=1.0, label=r"$R_{\mathrm{bore}} = 100$ mm")
    ax.axvline(180.5, color="black", ls=":", lw=1.0, label=r"SCT corner $180.5$ mm")
    ax.set(xlabel=r"$r_{\mathrm{truth}}$ [mm]", ylabel="Factor / Efficiency", ylim=(-0.04, 1.15), title="(a) 4-Factor Decomposition vs Radius")
    ax.legend(loc="lower left", frameon=True, framealpha=0.9); ax.grid(alpha=0.25)

    for ax2, ckey, ye, yl, clbl, ttl, cmap, logy, ylim2 in (
        (axes[0, 1], "c_rphi", EPS4_PHI2D_EDGES, r"$\phi_{\mathrm{S1}}$ [rad]", r"$\varepsilon_{\mathrm{reco}}(r, \phi)$", r"(b) $\varepsilon_{\mathrm{reco}}(r, \phi)$ (8-Mod SCT)", "viridis", False, None),
        (axes[1, 0], "c_rpz", EPS4_PZ2D_EDGES, r"$p_z^{\mathrm{truth}}$ [GeV]", r"$\varepsilon_{\mathrm{reco}}(r, p_z)$", r"(c) $\varepsilon_{\mathrm{reco}}(r, p_z)$", "plasma", True, (25.0, 4000.0)),
        (axes[1, 1], "c_rth", EPS4_TH2D_EDGES, r"$\theta_{\mathrm{truth}}$ [mrad]", r"$\varepsilon_{\mathrm{reco}}(r, \theta)$", r"(d) $\varepsilon_{\mathrm{reco}}(r, \theta)$", "magma", False, (0.0, 100.0)),
    ):
        cube = eps_res.get(ckey)
        if cube is not None:
            den = np.sum(cube[3], axis=0)
            rat = np.where(den >= 5.0, np.minimum(np.sum(cube[5], axis=0), den) / np.maximum(den, 1.0), np.nan)
            fig.colorbar(ax2.pcolormesh(EPS4_R2D_EDGES, ye, rat.T, vmin=0.0, vmax=1.0, cmap=cmap), ax=ax2, label=clbl)
        if logy:
            ax2.set_yscale("log")
        if ylim2 is not None:
            ax2.set_ylim(*ylim2)
        ax2.axvline(100.0, color="white", ls="--", lw=1.0)
        ax2.set(xlabel=r"$r_{\mathrm{truth}}$ [mm]", ylabel=yl, title=ttl)
    fig.tight_layout(); p4 = out_dir / "fig04_epsreco_r_phi_pz_theta.png"; fig.savefig(p4, dpi=300); plt.close(fig); written.append(str(p4))

    # fig05_epsreco_era_geom_q_3st4st.png
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))
    def _psl(axi: Any, key: str, lbl: str, fmt: str, col: str) -> None:
        s = eps_res["slices"].get(key)
        if not s:
            return
        x, y, lo, hi = (np.asarray(s[k], dtype=np.float64) for k in ("r_centers_mm", "eps_reco_oct", "eps_reco_oct_lo", "eps_reco_oct_hi"))
        m = np.isfinite(y)
        if np.any(m):
            axi.errorbar(x[m], y[m], yerr=[np.maximum(0, y[m] - lo[m]), np.maximum(0, hi[m] - y[m])], fmt=fmt, color=col, lw=1.4, ms=4, capsize=2, label=lbl)

    for k, l, f, c in (("era_2022_fluka210013", "2022 (210013+100084)", "o-", "#1f77b4"),
                       ("era_2023_100123_210012", "2023 (100123+210012)", "s-", "#ff7f0e"),
                       ("era_2024_100124", "2024 (100124)", "^-", "#2ca02c")):
        _psl(axes[0, 0], k, l, f, c)
    axes[0, 0].axvline(100.0, color="gray", ls="--", lw=1.0)
    axes[0, 0].set(ylim=(-0.04, 1.15), xlabel=r"$r_{\mathrm{truth}}$ [mm]", ylabel=r"$\varepsilon_{\mathrm{reco}}$ (SCT)", title="(a) By Era (2022 vs 2023 vs 2024)")
    axes[0, 0].legend(loc="lower left"); axes[0, 0].grid(alpha=0.25)

    _psl(axes[0, 1], "geom_FASERnu_100047_48", r"FASER$\nu$ (100047/48)", "o-", "#1f77b4")
    _psl(axes[0, 1], "geom_CaloNu_100049_50", "CaloNu (100049/50, 400 mm W)", "s-", "#d62728")
    axes[0, 1].axvspan(104.0, 220.0, color="gray", alpha=0.14, label=r"No PG cov. ($r_{\mathrm{prod}} \leq 100$, $\theta \leq 5$ mrad)")
    axes[0, 1].set(ylim=(-0.04, 1.15), xlabel=r"$r_{\mathrm{truth}}$ [mm]", ylabel=r"$\varepsilon_{\mathrm{reco}}$ (SCT)", title=r"(b) Geometry: FASER$\nu$ vs CaloNu")
    axes[0, 1].legend(loc="lower left", fontsize=7.5); axes[0, 1].grid(alpha=0.25)

    _psl(axes[1, 0], "charge_mup", r"$\mu^+$ ($q = +1$)", "o-", "#d62728")
    _psl(axes[1, 0], "charge_mum", r"$\mu^-$ ($q = -1$)", "s-", "#1f77b4")
    axes[1, 0].axvline(100.0, color="gray", ls="--", lw=1.0)
    axes[1, 0].set(ylim=(-0.04, 1.15), xlabel=r"$r_{\mathrm{truth}}$ [mm]", ylabel=r"$\varepsilon_{\mathrm{reco}}$ (SCT)", title=r"(c) Charge Split ($\mu^+$ vs $\mu^-$, $B_y = -0.576$ T)")
    axes[1, 0].legend(loc="lower left"); axes[1, 0].grid(alpha=0.25)

    c34 = eps_res["comp_3st_4st"]
    r34 = np.asarray(c34.get("r_edges_mm", [70, 85, 95, 100, 105, 115, 135]), dtype=np.float64)
    rc34 = 0.5 * (r34[:-1] + r34[1:])
    if c34.get("source") == "e4st_merged":
        axes[1, 1].plot(rc34, c34["eps_3st"], "o-", color="#1f77b4", lw=1.5, label="3ST (E4ST)")
        axes[1, 1].plot(rc34, c34["eps_4st"], "s-", color="#2ca02c", lw=1.5, label=r"4ST (decoupled $r_{\mathrm{max,S123}}$)")
    elif c34.get("source") == "stage16_matrix":
        axes[1, 1].plot(rc34, c34["ratio_4st_over_3st"], "s-", color="#2ca02c", lw=1.5, label="4ST / 3ST (stage16_matrix)")
    else:
        axes[1, 1].bar(["3ST ref", "4ST clean (s226)"], [1.0, 0.7916], color=["#1f77b4", "#2ca02c"], width=0.5, label="s226 4ST/3ST fallback")
    axes[1, 1].set(ylim=(0.0, 1.18), xlabel=r"$r_{\mathrm{truth}}$ [mm]", ylabel=r"$\varepsilon_{\mathrm{reco}}$ or 4ST/3ST Ratio",
                   title=f"(d) 3ST vs 4ST ({c34.get('source', 'fallback')})")
    axes[1, 1].legend(loc="lower left"); axes[1, 1].grid(alpha=0.25)
    fig.tight_layout(); p5 = out_dir / "fig05_epsreco_era_geom_q_3st4st.png"; fig.savefig(p5, dpi=300); plt.close(fig); written.append(str(p5))

    # fig06_vr1_before_after.png
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.6))
    for axi, edges, blk, yl, ttl, leg_loc, vline in (
        (axes[0], VR1_OUTER_EDGES, vr_res["vr1_sub_a"], "Events / 7 mm", "(a) VR1 Sub-A Outer [165, 200) mm", "lower left", 180.5),
        (axes[1], VR1_GM_EDGES, vr_res["vr1_sub_b"], "Events / 12.5 mm", "(b) VR1 Sub-B VetoGm [100, 150) mm", "lower right", None),
    ):
        xc = 0.5 * (edges[:-1] + edges[1:])
        ob, p27, p28 = np.asarray(blk["obs"]), np.asarray(blk["pred_s227"]), np.maximum(np.asarray(blk["pred_s228"]), 0.5)
        ob_err = np.sqrt(np.maximum(np.asarray(blk.get("obs_w2", ob), dtype=np.float64), 1.0))
        axi.plot(xc, p27, "s--", color="#d62728", lw=1.5, label=f"s227 ({blk['ratio_s227']:.1f}x)")
        axi.plot(xc, p28, "^-", color="#2ca02c", lw=1.7, label=f"s228 RB-f(2) ({blk['ratio_s228']:.2f}x)")
        axi.errorbar(xc, ob, yerr=ob_err, fmt="ko", ms=5, lw=1.3, label="Data obs (lt>=1)")
        if vline is not None:
            axi.axvline(vline, color="gray", ls=":", lw=1.1, label="SCT corner 180.5 mm")
        axi.set_yscale("log")
        axi.set_ylim(1.0, max(float(np.max(p27)), float(np.max(ob)), float(np.max(p28)), 10.0) * 8.0)
        axi.set(xlabel=r"$r_{\mathrm{max}}$ [mm]", ylabel=yl, title=ttl)
        axi.legend(loc=leg_loc, fontsize=7.5); axi.grid(alpha=0.25, which="both")

    xc22, ymax_c = 0.5 * (VR1_2224_EDGES[:-1] + VR1_2224_EDGES[1:]), 100.0
    for el, col in (("2022_2023", "#1f77b4"), ("2024_noCaloNu", "#ff7f0e"), ("2024_CaloNu", "#9467bd")):
        rec = vr_res.get("vr1_2224_by_era", {}).get(f"{el}__lt1")
        if rec:
            od, pd = np.maximum(np.asarray(rec["obs"]), 0.5), np.maximum(np.asarray(rec["pred_s228"]), 0.5)
            axes[2].plot(xc22, od, "o", color=col, ms=4.5, label=f"{el} Data")
            axes[2].plot(xc22, pd, "-", color=col, lw=1.4, alpha=0.85, label=f"{el} s228")
            ymax_c = max(ymax_c, float(np.max(od)), float(np.max(pd)))
    axes[2].set_yscale("log"); axes[2].set_ylim(0.5, ymax_c * 8.0)
    axes[2].set(xlabel=r"$r_{\mathrm{max}}$ [mm]", ylabel="Unprescaled 2022-24 Events", title="(c) 2022-24 VR1 [100, 200) mm by Era")
    axes[2].legend(loc="lower left", ncol=2, fontsize=6.8); axes[2].grid(alpha=0.25, which="both")
    fig.tight_layout(); p6 = out_dir / "fig06_vr1_before_after.png"; fig.savefig(p6, dpi=300); plt.close(fig); written.append(str(p6))

    # fig07_vr2_and_mfis_neff.png
    if include_fig07:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7))
        x2, w = np.arange(3, dtype=np.float64), 0.26
        o2 = np.maximum(np.asarray(vr_res["vr2"]["obs"]), 0.5)
        p27_2 = np.maximum(np.asarray(vr_res["vr2"]["pred_s227"]), 0.1)
        p28_2 = np.maximum(np.asarray(vr_res["vr2"]["pred_s228"]), 0.1)
        axes[0].bar(x2 - w, o2, width=w, color="#333333", label="Data obs")
        axes[0].bar(x2, p27_2, width=w, color="#d62728", alpha=0.85, label=f"s227 ({vr_res['vr2']['ratio_s227']:.2f}x)")
        axes[0].bar(x2 + w, p28_2, width=w, color="#2ca02c", alpha=0.90, label=f"s228 ({vr_res['vr2']['ratio_s228']:.2f}x)")
        axes[0].set_yscale("log")
        axes[0].set_ylim(0.1, max(float(np.max(o2)), float(np.max(p27_2)), float(np.max(p28_2)), 10.0) * 14.0)
        for xi, (vo, v28) in enumerate(zip(vr_res["vr2"]["obs"], vr_res["vr2"]["pred_s228"])):
            axes[0].text(xi - w, max(vo, 0.5) * 1.35, f"{vo:.0f}", ha="center", va="bottom", fontsize=7.5)
            axes[0].text(xi + w, max(v28, 0.1) * 1.35, f"{v28:.0f}" if v28 >= 10 else f"{v28:.1f}", ha="center", va="bottom", fontsize=7.5, color="#1a6b1a")
        axes[0].set_xticks(x2); axes[0].set_xticklabels(["gm0_only", "gm1_only", "both (gm0 & gm1)"])
        axes[0].set(ylabel="Weighted Events (2025 VetoGm)", title="(a) VR2 VetoGm BlindFold Before vs After")
        axes[0].legend(loc="upper right", fontsize=8.0); axes[0].grid(alpha=0.25, axis="y", which="both")

        if mfis_res is not None:
            wpr = mfis_res["wp_results"]
            km = ("WP0_q30__Run3_335p92fb", "WP1_box_q30__Run3_335p92fb", "WP2_circle_q30__Run3_335p92fb", "WP2_circle_q40__Run3_335p92fb")
            neffs = [max(float(wpr[k]["kish_neff"]), 0.1) for k in km]
            m1s = [max(float(wpr[k]["m1_var_reduction"]), 0.1) for k in km]
            xm = np.arange(4, dtype=np.float64)
            axes[1].bar(xm - 0.18, neffs, width=0.34, color="#1f77b4", label=r"Kish $N_{\mathrm{eff}}$")
            axes[1].bar(xm + 0.18, m1s, width=0.34, color="#ff7f0e", label=r"RB-CV $M_1 = \mathrm{Var}_{\mathrm{naive}}/\mathrm{Var}_{\mathrm{RBCV}}$")
            axes[1].axhline(50.0, color="#1f77b4", ls="--", lw=1.0, alpha=0.7, label=r"Target $N_{\mathrm{eff}} > 50$")
            axes[1].set_yscale("log"); axes[1].set_ylim(0.1, max(max(neffs), max(m1s), 100.0) * 12.0)
            for xi, (nv, mv) in enumerate(zip(neffs, m1s)):
                axes[1].text(xi - 0.18, nv * 1.25, f"{nv:.1f}", ha="center", va="bottom", fontsize=7.5, color="#1f77b4")
                axes[1].text(xi + 0.18, mv * 1.25, f"{mv:.2f}x", ha="center", va="bottom", fontsize=7.5, color="#b85600")
            axes[1].set_xticks(xm); axes[1].set_xticklabels(["WP0\n(q<30)", "WP1 box\n(q<30)", "WP2 circ\n(q<30)", "WP2 circ\n(q<40)"])
            axes[1].set(ylabel=r"Effective Sample Size $N_{\mathrm{eff}}$ / Gain $M_1$", title="(b) Stage 228 MFIS + RB-CV Diagnostics (Run-3)")
            axes[1].legend(loc="upper left", fontsize=7.5); axes[1].grid(alpha=0.25, axis="y", which="both")
        fig.tight_layout(); p7 = out_dir / "fig07_vr2_and_mfis_neff.png"; fig.savefig(p7, dpi=300); plt.close(fig); written.append(str(p7))
    return written


# ---------------------------------------------------------------------------
# 8. GPU Stages (Env B LCG_109_cuda — ZERO import ROOT!) & CLI Entry Point
# ---------------------------------------------------------------------------
def run_gpu_stage(args: argparse.Namespace, *, is_stage2: bool) -> None:
    t0 = time.perf_counter()
    _configure_strict_fp64_torch()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    staged, meta = _load_staged_npz(Path(args.staged_npz))
    calib = json.loads(Path(args.s227_calib).read_text(encoding="utf-8")) if Path(args.s227_calib).is_file() else {}
    s227_atlas = json.loads(Path(args.s227_atlas_summary).read_text(encoding="utf-8")) if Path(args.s227_atlas_summary).is_file() else {}
    vg_off = _load_vetogm_calib(calib, Path(args.vetogm_tsv))
    ft = load_faser_field_table(args.fieldtable)

    eps_res = build_eps_reco_factors_and_lut(staged, meta, out_dir)
    parity = verify_gpu_cpu_fp64_parity(ft, eps_res["eps_reco_lut_3d"], eps_res["eps_cuts_r_1d"],
                                        n_rays=int(args.parity_rays), k_rb=4, bend_asym=eps_res["bend_asym_coeff"],
                                        device=args.device)
    prop_path = Path(args.proposal_npz)
    strata = (_load_proposal_strata(prop_path) if is_stage2 else
              optimize_and_write_mfis_proposal(ft, eps_res["eps_reco_lut_3d"], eps_res["eps_cuts_r_1d"], calib, prop_path,
                                               device=args.device, bend_asym=eps_res["bend_asym_coeff"]))
    shash = hashlib.sha256(json.dumps(strata, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]

    # Verify strata_hash & pilot merge audit consistency in stage2 (fail-closed on mismatch!)
    pilot_audit_check: dict[str, Any] = {"checked": False}
    if is_stage2:
        audit_p = Path(args.cache_dir) / "s228_mfis_pilot_merge_audit.json"
        if audit_p.is_file():
            pa_j = json.loads(audit_p.read_text(encoding="utf-8"))
            pilot_audit_check.update({"audit_path": str(audit_p), "n_shards": pa_j.get("n_shards"), "tot_gen": pa_j.get("tot_gen")})
        strata_condor_p = Path.home() / "condor" / "nu_muAnalysis" / "stage228_study" / "mfis_pilot" / "full" / "bundle_src" / "strata.json"
        if strata_condor_p.is_file():
            st_c = json.loads(strata_condor_p.read_text(encoding="utf-8"))
            sh_c = hashlib.sha256(json.dumps(st_c, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
            pilot_audit_check.update({"checked": True, "proposal_strata_hash": shash, "pilot_strata_hash": sh_c, "hash_match": sh_c == shash})
            if sh_c != shash:
                raise RuntimeError(f"MFIS strata_hash mismatch: proposal={shash} vs pilot={sh_c}")

    p01_info = _measure_disjoint_vetogm_crosstalk(Path(args.s227_soa_dir), calib, vg_off)
    core_flux_chk = _compute_core_mu_per_fb_check(calib)
    mfis_res = run_rbcv_mfis_and_export_lut(
        staged, meta, strata, ft, eps_res["eps_reco_lut_3d"], eps_res["eps_cuts_r_1d"], calib,
        out_dir, Path(args.lut_npz), m2_per_geom=int(args.m2_stage2 if is_stage2 else args.m2_stage1),
        k_rb=int(args.k_rb), device=args.device, bend_asym=eps_res["bend_asym_coeff"],
    )
    vr_res = evaluate_vr1_vr2_closure(staged, meta, eps_res, mfis_res, s227_atlas, p01_info, out_dir)

    # VetoNu CAD +/- 10 mm systematic envelope
    env_p = sample_rays_from_mfis_strata(strata, 40_000, seed=2289001)
    w_env, _ = _compute_flux_norm_ratio("2024_noCaloNu", env_p, calib)
    env_y = {}
    for el, dmm in (("nom_0mm", 0.0), ("shrink_m10mm", -VN_ENV_SHIFT_MM), ("expand_p10mm", +VN_ENV_SHIFT_MM)):
        rb_e = raytrace_rb_fp64(env_p["x0"], env_p["y0"], env_p["sx0"], env_p["sy0"], env_p["e0"], env_p["q0"],
                                ft, eps_res["eps_reco_lut_3d"], eps_res["eps_cuts_r_1d"], k_rb=8, is_calonu=False,
                                seed_base=2289010, vn_edges=(VN_X_MIN_MM - dmm, VN_X_MAX_MM + dmm, VN_Y_MIN_MM - dmm, VN_Y_MAX_MM + dmm),
                                bend_asym=eps_res["bend_asym_coeff"], device=args.device)
        env_y[el] = float(np.sum(w_env * rb_e["g_wp2"]) * RUN3_TOTAL_FB)

    figs = make_figures(eps_res, vr_res, mfis_res, out_dir, include_fig07=is_stage2)
    wpr = mfis_res["wp_results"]
    bgeom_2224_alias = {
        "WP0": wpr.get("WP0_q30__2022_24_exact3era", {}),
        "WP0_q30": wpr.get("WP0_q30__2022_24_exact3era", {}),
        "WP0_q40": wpr.get("WP0_q40__2022_24_exact3era", {}),
        "WP2_circle_q30": wpr.get("WP2_circle_q30__2022_24_exact3era", {}),
        "WP2_circle_q40": wpr.get("WP2_circle_q40__2022_24_exact3era", {}),
    }
    summary = {
        "tool": "s228_p1_epsreco_and_vr_closure", "schema_version": SCHEMA_VERSION,
        "stage": "stage2" if is_stage2 else "stage1_gpu",
        "blinding_leaked_2025_26_sr": int(p01_info["blinding_leaked_2025_26_sr"]),
        "s227_soa_blinding_checked": bool(p01_info["s227_soa_checked"]),
        "dist_coll_filter_enforced": "|dist_coll| < 3564 && dist_coll == 0",
        "calonu_override": {"s227_w_mm": 500.0, "s227_total_x0": 167.857143, "s228_gdml_107961_w_mm": CALONU_S228_W_MM,
                            "s228_total_x0": round(CALONU_S228_TOTAL_X0, 4), "s228_eff_x0_mm": round(CALONU_S228_EFF_X0_MM, 4)},
        "lumi_fb": {"2022_24_by_era": dict(RUN22_24_GEOM_LUMI_FB), "2022_24_total": RUN22_24_TOTAL_FB,
                    "run3_by_era": dict(RUN3_GEOM_LUMI_FB), "run3_total": RUN3_TOTAL_FB, "vetogm_2025_live": VETOGM_LIVE_LUMI_FB},
        "field_table": {"source": ft.source_path, "loaded_from_csv": ft.loaded_from_csv},
        "flux_norm_contract": "s227_exact_1p8e7_proposal_independent_per_era",
        "core_mu_per_fb_check": core_flux_chk,
        "gpu_cpu_parity": parity, "gpu_cpu_parity_mrd": float(parity["max_rel_diff"]),
        "stage15_wafer_bounds": meta.get("stage15_wafer_bounds", {}), "comp_3st_4st": eps_res["comp_3st_4st"],
        "eps_reco_fit": {"core_cut_eff": eps_res["core_cut_eff"], "eps_cuts_source": eps_res["eps_cuts_source"],
                         "bend_asym_coeff": eps_res["bend_asym_coeff"], "eps_reco_r_1d": eps_res["eps_reco_r_1d"].tolist(),
                         "eps_cuts_r_1d": eps_res["eps_cuts_r_1d"].tolist()},
        "mfis_proposal": {"path": str(prop_path), "strata_hash": shash, "strata": strata},
        "pilot_audit_check": pilot_audit_check,
        "pilot_diag": mfis_res["pilot_diag"], "wp_results": wpr,
        "bgeom_2224": bgeom_2224_alias, "mfis_wp0": {"WP0": bgeom_2224_alias["WP0"]},
        "vr_closure": vr_res,
        "vetonu_cad_pm10mm_envelope_wp2_run3": env_y, "bgeom_cell_lut_path": str(args.lut_npz),
        "figures": figs, "wall_s": round(time.perf_counter() - t0, 3),
    }
    (out_dir / "summary.json").write_text(json.dumps(_sanitize_json(summary), indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    print(f"[{summary['stage']}] Done in {summary['wall_s']:.2f} s | parity mrd={parity['max_rel_diff']:.2e} | "
          f"VR1 {vr_res['vr1_combined']['ratio_s227']:.1f}x -> {vr_res['vr1_combined']['ratio_s228']:.2f}x | "
          f"VR2 {vr_res['vr2']['ratio_s227']:.2f}x -> {vr_res['vr2']['ratio_s228']:.2f}x | figs={len(figs)}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 228 WP3: P1 4-Factor eps_reco, RB GPU f^(2), VR1/VR2 & MFIS")
    ap.add_argument("--stage", required=True, choices=("stage1_extract", "stage1_gpu", "stage2"))
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--staged-npz", default=str(DEFAULT_CACHE_DIR / "s228_wp3_staged.npz"))
    ap.add_argument("--proposal-npz", default=str(DEFAULT_CACHE_DIR / "mfis_proposal.npz"))
    ap.add_argument("--lut-npz", default=str(DEFAULT_CACHE_DIR / "bgeom_cell_lut.npz"))
    ap.add_argument("--mc-root", default=str(DEFAULT_CACHE_DIR / "s228_mc_merged.root"))
    ap.add_argument("--data2224-root", default=str(DEFAULT_CACHE_DIR / "s228_data2224_merged.root"))
    ap.add_argument("--pilot-root", default=str(DEFAULT_CACHE_DIR / "s228_mfis_pilot_merged.root"))
    ap.add_argument("--e4st-root", default=str(DEFAULT_CACHE_DIR / "s228_e4st_merged.root"))
    ap.add_argument("--s227-soa-dir", default=str(DEFAULT_CACHE_DIR / "s227_soa"))
    ap.add_argument("--s227-calib", default=str(DEFAULT_S227_CALIB))
    ap.add_argument("--vetogm-tsv", default=str(DEFAULT_S227_VETOGM_TSV))
    ap.add_argument("--s227-atlas-summary", default=str(DEFAULT_S227_ATLAS_SUMMARY))
    ap.add_argument("--stage15-dir", default=str(DEFAULT_STAGE15_DIR))
    ap.add_argument("--stage16-dir", default=str(DEFAULT_STAGE16_DIR))
    ap.add_argument("--fieldtable", default=None)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--device", default="cuda", choices=("cuda", "cuda_strict", "cpu"))
    ap.add_argument("--k-rb", type=int, default=32)
    ap.add_argument("--m2-stage1", type=int, default=200_000)
    ap.add_argument("--m2-stage2", type=int, default=500_000)
    ap.add_argument("--parity-rays", type=int, default=10_000)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stage == "stage1_extract":
        run_stage1_extract(args)
    else:
        run_gpu_stage(args, is_stage2=(args.stage == "stage2"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
