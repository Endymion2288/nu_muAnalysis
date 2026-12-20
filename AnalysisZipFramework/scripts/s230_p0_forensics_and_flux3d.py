#!/usr/bin/env python3
"""
s230_p0_forensics_and_flux3d.py — Stage 230 WP2:
  --stage extract  (Env A LCG_109, 1-core, lazy `uproot`, ZERO `import ROOT`):
      Extracts `s230_data155_phys_forensics.root`, `s230_data155_retrack_merged.root`,
      optional `s230_mc04_cov_subset.root`, `s228_mc_merged.root` (`eps4_*` +
      bounded `t_mc_fake` reservoir), `s228_data2224_merged.root` (`vr1/h_vr1_*`),
      and `FaserFieldTable_v2_ext260.root` -> `/tmp/xcheng_s230_cache/s230_wp2_staged.npz`.
      Supports `--flux-only` (Wave 3) before `xaod_retrack` completes.
  --stage p0       (Env B / CPU FP64, 1-core -> `workbook/stage230_study/p0_data107_forensics/`):
      1) 107 `[100,105)` vs 48 `[95,100)` vs 50 `[0,95)` Forensic Taxonomy
         (station-of-`r_max`, Rayleigh/Fourier `cos(2*phi)` Z-score, 4-hypothesis
         decomposition, segments, `chi2/ndof`, `p0` vs `p1`, `q+/q-`, era rates).
      2) Real-Data `4r16` 7-State Disjoint Migration Matrix (`M1..M7`, 100% sum)
         + `Orig_3ST` vs PHYS parity + survival vs expected `S+B=43.2`.
      3) Exact `5x5` RK4 Covariance Transport in `v2_ext260` (`cov_frame=0` FASER
         vs `cov_frame=1` ACTS rotated via `basis6`) + Parametric `sigma_r` Model
         Fit & Empirical/xAOD Closure (`s230_sigma_r_model.json`).
  --stage p1a_flux (Env B / CPU FP64, 1-core -> `/tmp/xcheng_s230_cache/s230_flux3d_calib.npz`
                    & `workbook/stage230_study/p1_flux3d_yoke/flux3d_summary.json`):
      Streams strictly disjoint `W1` across `data_vault` + disjoint `data_wide`
      (`FLAG_VETOGM_ACTIVE==0`) + `data_vetogm` (`FLAG_VETOGM_ACTIVE!=0`) in 4M-row
      chunks (< 4 GB RSS) under `Stage227AtlasBlindingGuard` (`abort_on_leak=True`),
      fits FLUKA/s227-anchored penalized Tensor B-Spline (8 log-E x 5 r knots `[0,25,50,75,90]`)
      + origin-regular Fourier `((r/(r+25))^m, m=1,2)` Poisson GLM with analytic
      gradient & 2-fold `event_id%2` OOF penalty selection, forward-folded through
      era target/Pb MCS + D0-D2 bore dipole + Geant4 `ltge1_all * qual_scint`.
      Exposes vectorized FP64 `eval_s230_flux3d(...)` & `eval_s230_sigma_r(...)` for WP3.
"""
from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS",
):
    os.environ[_env_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["MPLBACKEND"] = "Agg"

import argparse
import csv
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize as scipy_minimize
from scipy.stats import beta as scipy_beta, binom as scipy_binom, chi2 as scipy_chi2, norm as scipy_norm

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# ---------------------------------------------------------------------------
# 1. Locked Constants, Schemas & Defaults (ZERO top-level ROOT/uproot/cupy/torch/mpl)
# ---------------------------------------------------------------------------

SCHEMA_VERSION = 23005
STREAM_CHUNK_ROWS = 4_000_000
MAX_UNBLINDED_RUN_2224 = 17230
EXCLUDED_RUN_8248 = 8248
MAX_DIST_COLL = 3564

DEFAULT_CACHE_DIR = Path("/tmp/xcheng_s230_cache")
DEFAULT_OUT_P0 = REPO_DIR / "workbook" / "stage230_study" / "p0_data107_forensics"
DEFAULT_OUT_P1A = REPO_DIR / "workbook" / "stage230_study" / "p1_flux3d_yoke"
DEFAULT_CALIB_JSON = REPO_DIR / "workbook" / "stage227_study" / "hardware_and_flux" / "s227_hardware_and_flux_calib.json"
DEFAULT_VETOGM_TSV = REPO_DIR / "workbook" / "stage227_study" / "hardware_and_flux" / "vetogm_per_run_calib.tsv"
DEFAULT_S229_P1_SUMMARY = REPO_DIR / "workbook" / "stage229_study" / "p1_5way_105mm" / "summary.json"

Z_PLANES_MM = {"VetoNu": -3112.0, "S0": -1896.0, "IFT": -1609.65, "S1": 47.4, "S2": 1237.4, "S3": 2427.4}
SEG_Z_WINDOWS = ((-2100.0, -1700.0), (-150.0, 250.0), (1050.0, 1450.0), (2250.0, 2650.0))
C_BEND_GEV_PER_T_MM = 0.299792458e-3
CALYPSO_ZERO_B_T = 1.0e-5
NDOF_REF_SIGMA_R = 14.0

ERA_2224_LUMI_FB = {"2022": 23.000000, "2023": 43.045139, "2024_noCaloNu": 50.096985, "2024_CaloNu": 70.033105}
EXP_100_105_SIG_2224, EXP_100_105_BKG_2224 = 33.8, 9.4
EXP_100_105_TOT_2224 = EXP_100_105_SIG_2224 + EXP_100_105_BKG_2224  # 43.2

FLUX_ERAS: tuple[str, ...] = ("2022_2023", "2024_noCaloNu", "2024_CaloNu", "2025_2026", "2025")
LUMI_2025_FRAC_OF_2526 = 122414.099 / (122414.099 + 31963.698)
DEFAULT_FLUKA_25_23_RATIO = 1.122426197600161

FLUX3D_E_MIN_GEV, FLUX3D_E_MAX_GEV = 25.0, 2000.0
FLUX3D_R_MAX_MM, FLUX3D_TH_MAX_MRAD, FLUX3D_R0_FOURIER_MM = 225.0, 60.0, 25.0
FLUX3D_CORE_R_MAX_MM, FLUX3D_CORE_RMAX_CUT_MM, FLUX3D_CORE_TH_MAX_MRAD = 95.0, 100.0, 25.0
FLUX3D_R_ANCHOR_MM, FLUX3D_OUTER_DAMP_L_MM = 90.0, 120.0
FLUX3D_LOGE_KNOTS = np.linspace(math.log(FLUX3D_E_MIN_GEV), math.log(FLUX3D_E_MAX_GEV), 8, dtype=np.float64)
FLUX3D_R_KNOTS = np.array([0.0, 25.0, 50.0, 75.0, 90.0], dtype=np.float64)

FLUX3D_E_EDGES = np.concatenate([np.geomspace(25.0, 100.0, 7)[:-1], np.geomspace(100.0, 2000.0, 11)]).astype(np.float64)
FLUX3D_R_EDGES = np.array([0.0, 20.0, 35.0, 50.0, 65.0, 75.0, 85.0, 95.0], dtype=np.float64)
FLUX3D_PHI_EDGES = np.linspace(-math.pi, math.pi, 19, dtype=np.float64)

EPS4_STAGES = ("all", "P1_missVN", "P2_enterTrk", "P2_enterTrk_oct", "P3_reco", "P3_reco_oct", "P4_cuts", "P4_cuts_oct", "ltge1_all")
EPS4_R_EDGES = np.array([0, 70, 80, 85, 90, 95, 100, 105, 110, 120, 135, 150, 165, 180, 220], dtype=np.float64)
EPS4_PZ_EDGES = np.array([0, 25, 50, 100, 200, 400, 800, 1500, 1.0e9], dtype=np.float64)
EPS4_TH_EDGES = np.array([0, 5, 15, 25, 35, 45, 300], dtype=np.float64)
EPS4_R2D_EDGES = np.linspace(0.0, 220.0, 45, dtype=np.float64)

MIG_STATES = (
    "M1_rmax_lt_100", "M2_rmax_ge_105", "M3_pz0_le_100", "M4_fail_shell_guard",
    "M5_fail_base_qual", "M6_stay_100_105_qflip", "M7_survive_100_105_sameq",
)
HYP_CLASSES = ("H1_W_vertex_nu", "H2_Pb_wall_nu", "H3_grazing_halo_mu", "H4_combinatorial_shower")
OI = {
    "blue": "#0072B2", "orange": "#E69F00", "vermilion": "#D55E00", "green": "#009E73",
    "purple": "#CC79A7", "sky": "#56B4E9", "yellow": "#F0E442", "black": "#1A1A1A", "gray": "#777777",
}
_FLUX3D_NPZ_CACHE: dict[str, dict[str, np.ndarray]] = {}
_S227_CALIB_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_SIGMA_R_JSON_CACHE: dict[str, dict[str, Any]] = {}


# ---------------------------------------------------------------------------
# 2. Generic I/O, JSON Hygiene & Statistical Utilities
# ---------------------------------------------------------------------------

def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _write_json(path: Path, obj: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".s230.tmp")
    tmp.write_text(json.dumps(_sanitize_json(obj), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_tsv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".s230.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fieldnames), delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({
                k: (f"{float(row[k]):.6g}" if isinstance(row.get(k), (float, np.floating)) and math.isfinite(float(row[k]))
                    else ("nan" if isinstance(row.get(k), (float, np.floating)) else row.get(k, "")))
                for k in fieldnames
            })
    os.replace(tmp, path)


def _scalar_f(d: Mapping[str, Any], k: str, default: float) -> float:
    return float(np.asarray(d[k]).item()) if k in d else float(default)


def _clopper_pearson(k: float, n: float, cl: float = 0.682689492) -> tuple[float, float, float]:
    nf = max(float(n), 0.0)
    if nf <= 0.0:
        return float("nan"), float("nan"), float("nan")
    kf, a = min(max(float(k), 0.0), nf), 0.5 * (1.0 - cl)
    lo = 0.0 if kf <= 0.0 else float(scipy_beta.ppf(a, kf, nf - kf + 1.0))
    hi = 1.0 if kf >= nf else float(scipy_beta.ppf(1.0 - a, kf + 1.0, nf - kf))
    return float(kf / nf), lo, hi


def _safe_slope_diff(py1: np.ndarray, pz1: np.ndarray, py0: np.ndarray, pz0: np.ndarray) -> np.ndarray:
    y1, z1 = np.asarray(py1, dtype=np.float64), np.asarray(pz1, dtype=np.float64)
    y0, z0 = np.asarray(py0, dtype=np.float64), np.asarray(pz0, dtype=np.float64)
    ok = np.isfinite(y1) & np.isfinite(z1) & (z1 > 1.0) & np.isfinite(y0) & np.isfinite(z0) & (z0 > 1.0)
    return np.where(ok, y1 / np.where(ok, z1, 1.0) - y0 / np.where(ok, z0, 1.0), np.nan)


def _compute_mip_down_scint_mask(
    v20: np.ndarray, v21: np.ndarray, tim: np.ndarray, ps0: np.ndarray, ps1: np.ndarray, has_down: np.ndarray | None = None
) -> np.ndarray:
    sc = (
        np.isfinite(v20) & (v20 > 40.0) & np.isfinite(v21) & (v21 > 40.0)
        & np.isfinite(tim) & (tim > 20.0) & np.isfinite(ps0) & (ps0 > 2.5) & np.isfinite(ps1) & (ps1 > 2.5)
    )
    return ((~np.asarray(has_down, dtype=bool)) | sc) if has_down is not None else sc


def _rayleigh_fourier_stats(phi: np.ndarray) -> dict[str, float]:
    """Exact Rayleigh & signed Fourier cos(m*phi), sin(m*phi) Z-scores for azimuthal angles."""
    ph = np.asarray(phi, dtype=np.float64)
    ph = ph[np.isfinite(ph)]
    n = int(ph.size)
    if n < 3:
        return {k: (0.0 if k in ("n", "n_horiz", "n_vert") else float("nan"))
                for k in ("n", "c1", "s1", "z_cos1", "p_rayleigh1", "c2", "s2", "z_cos2", "z_sin2",
                          "r2_stat", "p_rayleigh2", "n_horiz", "n_vert", "horiz_frac", "p_horiz_binom")}
    c1, s1 = float(np.mean(np.cos(ph))), float(np.mean(np.sin(ph)))
    c2, s2 = float(np.mean(np.cos(2.0 * ph))), float(np.mean(np.sin(2.0 * ph)))
    r1_sq, r2_sq = float(n) * (c1 * c1 + s1 * s1), float(n) * (c2 * c2 + s2 * s2)

    def _p_ray(rsq: float) -> float:
        p0 = math.exp(-rsq) * (1.0 + (2.0 * rsq - rsq * rsq) / (4.0 * n) - (24.0 * rsq - 132.0 * rsq * rsq + 76.0 * (rsq ** 3) - 9.0 * (rsq ** 4)) / (288.0 * n * n))
        return float(min(max(p0, 0.0), 1.0))

    sq2n = math.sqrt(2.0 * float(n))
    n_h = int(np.count_nonzero(np.cos(2.0 * ph) >= 0.0))
    n_v = n - n_h
    return {
        "n": float(n), "c1": c1, "s1": s1, "z_cos1": sq2n * c1, "p_rayleigh1": _p_ray(r1_sq),
        "c2": c2, "s2": s2, "z_cos2": sq2n * c2, "z_sin2": sq2n * s2,
        "r2_stat": r2_sq, "p_rayleigh2": _p_ray(r2_sq),
        "n_horiz": float(n_h), "n_vert": float(n_v), "horiz_frac": float(n_h / n),
        "p_horiz_binom": float(min(1.0, 2.0 * scipy_binom.cdf(min(n_h, n_v), n, 0.5))),
    }


def _assert_unblinded_runs(runs: np.ndarray, label: str, dist_coll: np.ndarray | None = None) -> None:
    r = np.asarray(runs, dtype=np.int64)
    if r.size > 0:
        rmax, rmin = int(np.max(r)), int(np.min(r))
        if rmax > MAX_UNBLINDED_RUN_2224 or rmin <= 0 or bool(np.any(r == EXCLUDED_RUN_8248)):
            raise RuntimeError(f"BLINDING ABORT in {label}: run range [{rmin}, {rmax}] violates <= {MAX_UNBLINDED_RUN_2224} & != {EXCLUDED_RUN_8248}!")
    if dist_coll is not None and dist_coll.size > 0 and bool(np.any(np.abs(np.asarray(dist_coll, dtype=np.int64)) >= MAX_DIST_COLL)):
        raise RuntimeError(f"DIST_COLL ABORT in {label}: found |dist_coll| >= {MAX_DIST_COLL}!")


# ---------------------------------------------------------------------------
# 3. Exported Public Helpers for WP3: `eval_s230_sigma_r` & `eval_s230_flux3d`
# ---------------------------------------------------------------------------

def eval_s230_sigma_r(
    pz_gev: np.ndarray | float,
    theta_mrad: np.ndarray | float,
    ndof: np.ndarray | float,
    chi2_ndf: np.ndarray | float,
    in_st0: np.ndarray | float,
    model: Mapping[str, Any] | Path | str,
    *,
    mode: str = "3st",
) -> np.ndarray:
    """
    Evaluate Stage 230 calibrated parametric radial uncertainty `sigma_r_hat` [mm]:
      sigma_r_hat = s_st0 * sqrt(sigma0^2 + (a_p / pz)^2 + (a_theta * theta_mrad)^2)
                    * sqrt(max(1.0, chi2_ndf)) * (n_ref / ndof_eff)
    Accepts `s230_sigma_r_model.json` dict OR Path/str. Vectorized FP64, zero NaN/Inf.
    """
    if isinstance(model, (Path, str)):
        key = str(Path(model).resolve())
        if key not in _SIGMA_R_JSON_CACHE:
            _SIGMA_R_JSON_CACHE[key] = json.loads(Path(model).read_text(encoding="utf-8"))
        m_obj: Mapping[str, Any] = _SIGMA_R_JSON_CACHE[key]
    else:
        m_obj = model

    mblock = m_obj.get("modes", {}).get(mode, m_obj) if isinstance(m_obj, Mapping) else {}
    sig0 = float(mblock.get("sigma0_mm", mblock.get("sigma_0_mm", 0.35)))
    ap = float(mblock.get("a_p_mm_gev", 22.0))
    ath = float(mblock.get("a_theta_mm_per_mrad", 0.015))
    n_ref = float(mblock.get("n_ref", NDOF_REF_SIGMA_R))
    if "s_st0_in" in mblock and "s_st0_out" in mblock:
        s_in, s_out = float(mblock["s_st0_in"]), float(mblock["s_st0_out"])
    else:
        gsc = float(mblock.get("global_pull_scale", 1.0))
        s_in = gsc * float(mblock.get("s_in_st0_1", 0.85))
        s_out = gsc * float(mblock.get("s_in_st0_0", 1.0))

    pz, th, nd, c2, s0 = np.broadcast_arrays(
        np.asarray(pz_gev, dtype=np.float64), np.asarray(theta_mrad, dtype=np.float64),
        np.asarray(ndof, dtype=np.float64), np.asarray(chi2_ndf, dtype=np.float64),
        np.asarray(in_st0, dtype=np.float64),
    )
    pz_e = np.where(np.isfinite(pz) & (pz > 1.0), np.clip(pz, 10.0, 5000.0), 100.0)
    th_e = np.where(np.isfinite(th) & (th >= 0.0), np.clip(th, 0.0, 200.0), 10.0)
    nd_e = np.where(np.isfinite(nd) & (nd > 0.0), np.clip(nd, 5.0, 40.0), n_ref)
    c2_e = np.where(np.isfinite(c2) & (c2 > 0.0), np.clip(c2, 1.0, 100.0), 1.0)
    # Strict `== 1` avoids treating s227_soa's `255` missing-value sentinel as True!
    has_s0 = np.isfinite(s0) & (np.rint(s0).astype(np.int32) == 1)
    out = np.where(has_s0, s_in, s_out) * np.sqrt(sig0 * sig0 + (ap / pz_e) ** 2 + (ath * th_e) ** 2) * np.sqrt(c2_e) * (n_ref / nd_e)
    return np.where(np.isfinite(out) & (out > 1.0e-4), out, 0.5)


def _eval_norm_cubic_bspline_basis(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """`K=len(centers)` C^2 row-normalized cubic B-splines peaking at `centers` (partition of unity == 1)."""
    c = np.asarray(centers, dtype=np.float64)
    d_lo, d_hi = float(c[1] - c[0]), float(c[-1] - c[-2])
    t = np.concatenate([[c[0] - 2.0 * d_lo, c[0] - d_lo], c, [c[-1] + d_hi, c[-1] + 2.0 * d_hi]])
    xv = np.clip(np.asarray(x, dtype=np.float64), float(c[0]), float(c[-1]))
    k_n = int(c.size)
    B = np.zeros((xv.size, k_n), dtype=np.float64)
    for j in range(k_n):
        B[:, j] = BSpline.basis_element(t[j : j + 5], extrapolate=False)(xv)
    B = np.where(np.isfinite(B) & (B > 0.0), B, 0.0)
    return B / np.maximum(np.sum(B, axis=1, keepdims=True), 1.0e-15)


def _eval_flux3d_design_matrix(
    log_e: np.ndarray, r_mm: np.ndarray, phi_rad: np.ndarray, loge_knots: np.ndarray, r_knots: np.ndarray
) -> np.ndarray:
    """Stage 230 Tensor B-Spline (8x5=40) + Origin-Regular Fourier `(r/(r+25))^m, m=1,2` -> `(N, 200)`."""
    be = _eval_norm_cubic_bspline_basis(log_e, loge_knots)
    br = _eval_norm_cubic_bspline_basis(r_mm, r_knots)
    tp = (be[:, :, None] * br[:, None, :]).reshape(be.shape[0], -1)
    rc = np.maximum(np.asarray(r_mm, dtype=np.float64), 0.0)
    f1 = rc / (rc + FLUX3D_R0_FOURIER_MM)
    f2 = f1 * f1
    ph = np.asarray(phi_rad, dtype=np.float64)
    return np.concatenate(
        [tp, (f1 * np.cos(ph))[:, None] * tp, (f1 * np.sin(ph))[:, None] * tp,
         (f2 * np.cos(2.0 * ph))[:, None] * tp, (f2 * np.sin(2.0 * ph))[:, None] * tp],
        axis=1,
    )


def _resolve_flux3d_npz(flux3d_npz: Mapping[str, Any] | Path | str) -> Mapping[str, Any]:
    if isinstance(flux3d_npz, (Path, str)):
        key = str(Path(flux3d_npz).resolve())
        if key not in _FLUX3D_NPZ_CACHE:
            with np.load(flux3d_npz, allow_pickle=False) as z:
                _FLUX3D_NPZ_CACHE[key] = {k: np.asarray(z[k]) for k in z.files if k != "meta_json"}
        return _FLUX3D_NPZ_CACHE[key]
    return flux3d_npz


def _get_s227_calib_from_npz(fnpz: Mapping[str, Any]) -> dict[str, Any]:
    if "s227_calib_json" in fnpz:
        raw_v = fnpz["s227_calib_json"]
        raw_s = str(raw_v.item()) if isinstance(raw_v, np.ndarray) else str(raw_v)
        ckey: tuple[Any, ...] = ("embedded", len(raw_s), hash(raw_s))
        if ckey not in _S227_CALIB_CACHE:
            _S227_CALIB_CACHE[ckey] = json.loads(raw_s)
        return _S227_CALIB_CACHE[ckey]
    if not DEFAULT_CALIB_JSON.is_file():
        raise FileNotFoundError(f"Missing s227_calib_json in flux3d_npz and default file {DEFAULT_CALIB_JSON}")
    ckey = ("file", str(DEFAULT_CALIB_JSON.resolve()))
    if ckey not in _S227_CALIB_CACHE:
        _S227_CALIB_CACHE[ckey] = json.loads(DEFAULT_CALIB_JSON.read_text(encoding="utf-8"))
    return _S227_CALIB_CACHE[ckey]


def eval_s230_flux3d(
    era: str,
    x: np.ndarray,
    y: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    e: np.ndarray,
    q: np.ndarray,
    flux3d_npz: Mapping[str, Any] | Path | str,
    lumi_fb: float = 1.0,
) -> np.ndarray:
    """
    Evaluate Stage 230 FLUKA/s227-anchored unfolded 5D muon flux density per charge state:
      `dPhi / (dA dOmega dE) = Phi_s227(era, x, y, sx, sy, E, q) * exp(delta_iso(E, min(r, r_anchor))
                                + delta_harm(E, min(r, r_anchor), phi) * exp(-max(r - r_anchor, 0) / L))`
      [`mm^-2 rad^-2 GeV^-1` * `lumi_fb`].
    Accepts `dict[str, np.ndarray]` (from `np.load`) OR `Path`/`str`. Vectorized FP64, zero NaN/Inf.
    """
    from s228_p1_epsreco_and_vr_closure import _eval_calibrated_era_flux

    fnpz = _resolve_flux3d_npz(flux3d_npz)
    xa, ya, sxa, sya, ea, qa = np.broadcast_arrays(
        np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64),
        np.asarray(sx, dtype=np.float64), np.asarray(sy, dtype=np.float64),
        np.asarray(e, dtype=np.float64), np.asarray(q, dtype=np.float64),
    )
    orig_shape = xa.shape
    xf, yf, sxf, syf, ef, qf = (a.ravel() for a in (xa, ya, sxa, sya, ea, qa))
    out = np.zeros(xf.size, dtype=np.float64)
    if xf.size == 0 or not (math.isfinite(float(lumi_fb)) and float(lumi_fb) > 0.0):
        return out.reshape(orig_shape)

    e_min = _scalar_f(fnpz, "e_min_gev", FLUX3D_E_MIN_GEV)
    e_max = _scalar_f(fnpz, "e_max_gev", FLUX3D_E_MAX_GEV)
    r_anchor = _scalar_f(fnpz, "r_anchor_mm", FLUX3D_R_ANCHOR_MM)
    damp_l = max(_scalar_f(fnpz, "outer_damp_l_mm", FLUX3D_OUTER_DAMP_L_MM), 1.0)
    e_tol = 1.0e-6 * e_max
    valid = (
        np.isfinite(xf) & np.isfinite(yf) & np.isfinite(sxf) & np.isfinite(syf)
        & np.isfinite(ef) & np.isfinite(qf) & (ef >= e_min - e_tol) & (ef <= e_max + e_tol)
    )
    if not np.any(valid):
        return out.reshape(orig_shape)

    era_key = str(era)
    if f"coef__{era_key}" not in fnpz:
        alias = {
            "2022": "2022_2023", "2023": "2022_2023",
            "2024_preCaloNu": "2024_noCaloNu", "2024_postCaloNu": "2024_noCaloNu",
            "2025_p0013": "2025" if "coef__2025" in fnpz else "2025_2026",
            "2025_p0014": "2025" if "coef__2025" in fnpz else "2025_2026",
            "2026": "2025_2026",
        }
        if era_key in alias and f"coef__{alias[era_key]}" in fnpz:
            era_key = alias[era_key]
        else:
            raise KeyError(f"Era {era!r} not found in flux3d_npz!")

    coefs = np.asarray(fnpz[f"coef__{era_key}"], dtype=np.float64)
    loge_knots = np.asarray(fnpz["loge_knots"], dtype=np.float64)
    r_knots = np.asarray(fnpz["r_knots"], dtype=np.float64)
    n_blk = int(loge_knots.size * r_knots.size)
    if coefs.shape != (2, 5 * n_blk):
        raise ValueError(f"Unexpected coef__{era_key} shape {coefs.shape}; expected (2, {5 * n_blk})")
    s227_calib = _get_s227_calib_from_npz(fnpz)

    idx_v = np.flatnonzero(valid)
    xv, yv, sxv, syv, ev, qv = xf[idx_v], yf[idx_v], sxf[idx_v], syf[idx_v], ef[idx_v], qf[idx_v]
    ev_cl = np.clip(ev, e_min, e_max)
    rv = np.hypot(xv, yv)
    phiv = np.arctan2(yv, xv)
    log_ev = np.log(ev_cl)
    r_eval = np.minimum(rv, r_anchor)
    damp_h = np.exp(-np.maximum(rv - r_anchor, 0.0) / damp_l)
    iq = (qv > 0.0).astype(np.int32)

    vals = np.zeros(idx_v.size, dtype=np.float64)
    for c0 in range(0, idx_v.size, 250_000):
        c1 = min(idx_v.size, c0 + 250_000)
        phi_base = _eval_calibrated_era_flux(
            era_key, xv[c0:c1], yv[c0:c1], sxv[c0:c1], syv[c0:c1], ev_cl[c0:c1], qv[c0:c1],
            s227_calib, lumi_fb=float(lumi_fb),
        )
        X = _eval_flux3d_design_matrix(log_ev[c0:c1], r_eval[c0:c1], phiv[c0:c1], loge_knots, r_knots)
        iq_c = iq[c0:c1]
        dh_c = damp_h[c0:c1]
        mult = np.ones(c1 - c0, dtype=np.float64)
        for qbin in (0, 1):
            mq = iq_c == qbin
            if np.any(mq):
                d_iso = np.clip(X[mq, :n_blk] @ coefs[qbin, :n_blk], -4.5, 4.5)
                d_harm = np.clip(X[mq, n_blk:] @ coefs[qbin, n_blk:], -0.85, 0.85) * dh_c[mq]
                mult[mq] = np.exp(d_iso + d_harm)
        vals[c0:c1] = phi_base * mult

    out[idx_v] = np.where(np.isfinite(vals) & (vals >= 0.0), vals, 0.0)
    return out.reshape(orig_shape)


# ---------------------------------------------------------------------------
# 4. Stage EXTRACT (Env A LCG_109 ONLY — lazy `uproot`, ZERO `import ROOT`)
# ---------------------------------------------------------------------------

def _extract_t_mc_fake_reservoir(uproot: Any, mc_root: Path, cap_per_cell: int = 3_500) -> dict[str, Any]:
    """Stream `s228_mc_merged.root:t_mc_fake` (< 2 GB RSS) for `qual_scint` + `sigma_r` reservoir."""
    cols = ("weight_eff", "truth_pz", "pz0", "r_max", "r_max_true", "theta", "phi", "ndof", "chi2_ndf", "n_layers", "in_st0", "charge", "truth_q")
    r_edges_res = np.array([0.0, 75.0, 95.0, 100.0, 105.0, 120.0, 150.0, 215.0], dtype=np.float64)
    n_rb = int(r_edges_res.size - 1)
    res = {(eb, rb): {"n_seen": 0, "keys": np.zeros(0, dtype=np.float64), "data": {c: np.zeros(0, dtype=np.float32) for c in cols}}
           for eb in range(2) for rb in range(n_rb)}
    rng = np.random.default_rng(23002)
    q_den, q_num, n_tot_tight = np.zeros(14, dtype=np.float64), np.zeros(14, dtype=np.float64), 0

    with uproot.open(mc_root) as f:
        if "t_mc_fake" not in f:
            return {"has_mc_fake": np.array(0, dtype=np.int8)}
        tf = f["t_mc_fake"]
        need = [
            "sample_id", "is_lead", "weight", "prescale", "has_down_veto", "truth_hit_ratio", "truth_pdg",
            "truth_pz", "truth_q", "pz0", "r_max", "theta", "phi", "charge", "n_layers", "ndof", "chi2_ndf",
            "in_st0", "x_st1", "y_st1", "x_st2", "y_st2", "x_st3", "y_st3", "v20_q", "v21_q", "tim_q", "ps0_q", "ps1_q",
        ]
        avail = [b for b in need if b in tf.keys()]
        for ch in tf.iterate(avail, step_size=400_000, library="np"):
            sid, isl = np.asarray(ch["sample_id"], dtype=np.int32), np.asarray(ch["is_lead"]) != 0
            rm = np.asarray(ch["r_max"], dtype=np.float64)
            ps = np.asarray(ch["prescale"], dtype=np.float64)
            ps = np.where(np.isfinite(ps) & (ps > 0.0), ps, 1.0)
            w_ev = (np.asarray(ch["weight"], dtype=np.float64) if "weight" in ch else np.ones_like(ps)) * ps
            w_ev = np.where(np.isfinite(w_ev) & (w_ev > 0.0), w_ev, 1.0)
            sc_ok = _compute_mip_down_scint_mask(
                np.asarray(ch["v20_q"], dtype=np.float64), np.asarray(ch["v21_q"], dtype=np.float64),
                np.asarray(ch["tim_q"], dtype=np.float64), np.asarray(ch["ps0_q"], dtype=np.float64),
                np.asarray(ch["ps1_q"], dtype=np.float64), has_down=np.asarray(ch["has_down_veto"], dtype=bool),
            )
            nl, nd, c2 = np.asarray(ch["n_layers"], dtype=np.int32), np.asarray(ch["ndof"], dtype=np.float64), np.asarray(ch["chi2_ndf"], dtype=np.float64)
            is_t = sc_ok & (nl >= 7) & np.isfinite(nd) & (nd >= 9.0) & np.isfinite(c2) & (c2 < 15.0)
            m_q = isl & (sid < 300) & np.isfinite(rm) & (rm >= 0.0) & (rm < 220.0)
            if np.any(m_q):
                ir_q = np.clip(np.searchsorted(EPS4_R_EDGES, rm[m_q], side="right") - 1, 0, 13)
                np.add.at(q_den, ir_q, ps[m_q])
                np.add.at(q_num, ir_q[is_t[m_q]], ps[m_q][is_t[m_q]])

            if not {"truth_pz", "truth_pdg", "truth_hit_ratio", "pz0", "x_st1", "y_st1", "x_st2", "y_st2", "x_st3", "y_st3"}.issubset(ch.keys()):
                continue
            tpz, pz0, thr = np.asarray(ch["truth_pz"], dtype=np.float64), np.asarray(ch["pz0"], dtype=np.float64), np.asarray(ch["truth_hit_ratio"], dtype=np.float64)
            sel = (
                isl & is_t & (np.abs(np.asarray(ch["truth_pdg"], dtype=np.int32)) == 13) & np.isfinite(thr) & (thr >= 0.7)
                & np.isfinite(tpz) & (np.abs(tpz) >= 25.0) & (np.abs(tpz) <= 2000.0)
                & np.isfinite(pz0) & (pz0 >= 15.0) & np.isfinite(rm) & (rm >= 0.0) & (rm < 215.0)
            )
            idx_s = np.flatnonzero(sel)
            if idx_s.size == 0:
                continue
            r_true = np.maximum.reduce([np.hypot(ch[f"x_st{k}"][idx_s], ch[f"y_st{k}"][idx_s]) for k in (1, 2, 3)])
            fin_rt = np.isfinite(r_true) & (r_true >= 0.0) & (r_true < 250.0)
            if not np.any(fin_rt):
                continue
            idx_s, r_true = idx_s[fin_rt], r_true[fin_rt]
            n_tot_tight += int(idx_s.size)
            eb_a = (np.abs(tpz[idx_s]) >= 100.0).astype(np.int32)
            rb_a = np.clip(np.searchsorted(r_edges_res, r_true, side="right") - 1, 0, n_rb - 1)
            in0 = np.asarray(ch["in_st0"][idx_s], dtype=np.float32) if "in_st0" in ch else np.zeros(idx_s.size, dtype=np.float32)
            tq = np.asarray(ch["truth_q"][idx_s], dtype=np.float32) if "truth_q" in ch else np.zeros(idx_s.size, dtype=np.float32)
            for eb in range(2):
                for rb in range(n_rb):
                    loc = np.flatnonzero((eb_a == eb) & (rb_a == rb))
                    if loc.size == 0:
                        continue
                    slot = res[(eb, rb)]
                    slot["n_seen"] += int(loc.size)
                    rk, old_k = rng.random(loc.size), slot["keys"]
                    if old_k.size >= cap_per_cell:
                        pass_k = rk < float(np.max(old_k))
                        if not np.any(pass_k):
                            continue
                        loc, rk = loc[pass_k], rk[pass_k]
                    gi = idx_s[loc]
                    nv = {
                        "weight_eff": w_ev[gi].astype(np.float32), "truth_pz": tpz[gi].astype(np.float32),
                        "pz0": pz0[gi].astype(np.float32), "r_max": rm[gi].astype(np.float32),
                        "r_max_true": r_true[loc].astype(np.float32), "theta": np.asarray(ch["theta"][gi], dtype=np.float32),
                        "phi": np.asarray(ch["phi"][gi], dtype=np.float32), "ndof": nd[gi].astype(np.float32),
                        "chi2_ndf": c2[gi].astype(np.float32), "n_layers": nl[gi].astype(np.float32),
                        "in_st0": in0[loc], "charge": np.asarray(ch["charge"][gi], dtype=np.float32), "truth_q": tq[loc],
                    }
                    comb_k = np.concatenate((old_k, rk))
                    if comb_k.size <= cap_per_cell:
                        slot["keys"] = comb_k
                        for c in cols:
                            slot["data"][c] = np.concatenate((slot["data"][c], nv[c]))
                    else:
                        keep = np.argpartition(comb_k, cap_per_cell)[:cap_per_cell]
                        slot["keys"] = comb_k[keep]
                        for c in cols:
                            slot["data"][c] = np.concatenate((slot["data"][c], nv[c]))[keep]

    out: dict[str, np.ndarray] = {
        "has_mc_fake": np.array(1 if n_tot_tight > 0 else 0, dtype=np.int8),
        "mc_fake_n_seen_total": np.array(n_tot_tight, dtype=np.int64),
    }
    if np.sum(q_den) > 0.0:
        out["qual_scint_den_r"], out["qual_scint_num_r"] = q_den, q_num
    for slot in res.values():
        nk = int(slot["keys"].size)
        if nk > 0 and int(slot["n_seen"]) > nk:
            slot["data"]["weight_eff"] = slot["data"]["weight_eff"] * np.float32(float(slot["n_seen"]) / float(nk))
    for c in cols:
        parts = [res[(eb, rb)]["data"][c] for eb in range(2) for rb in range(n_rb) if res[(eb, rb)]["keys"].size > 0]
        out[f"mcf__{c}"] = np.concatenate(parts).astype(np.float32) if parts else np.zeros(0, dtype=np.float32)
    return out


def stage_extract(args: argparse.Namespace) -> dict[str, Any]:
    """Env A (LCG_109) ROOT->NPZ staging using lazy `uproot` ONLY (ZERO `import ROOT`)."""
    import uproot  # Strictly lazy import inside Env A extract stage!

    t0 = time.perf_counter()
    cdir = Path(args.cache_dir)
    staged_npz = Path(args.staged_npz) if args.staged_npz else (cdir / "s230_wp2_staged.npz")
    mc_root = Path(args.mc_root) if args.mc_root else (cdir / "s228_mc_merged.root")
    d2224_root = Path(args.data2224_root) if args.data2224_root else (cdir / "s228_data2224_merged.root")
    for_root = Path(args.forensics_root) if args.forensics_root else (cdir / "s230_data155_phys_forensics.root")
    ret_root = Path(args.retrack_root) if args.retrack_root else (cdir / "s230_data155_retrack_merged.root")
    mccov_root = Path(args.mc_cov_root) if args.mc_cov_root else (cdir / "s230_mc04_cov_subset.root")
    fmap_root = Path(args.fieldmap_root) if args.fieldmap_root else (cdir / "MagneticFieldMaps" / "FaserFieldTable_v2_ext260.root")
    if not fmap_root.is_file():
        alt_fm = cdir / "ext260_datapath" / "MagneticFieldMaps" / "FaserFieldTable_v2.root"
        if alt_fm.is_file():
            fmap_root = alt_fm

    out: dict[str, np.ndarray] = {
        "schema_version": np.array(SCHEMA_VERSION, dtype=np.int32),
        "has_p0": np.array(0, dtype=np.int8), "has_forensics": np.array(0, dtype=np.int8),
        "has_retrack": np.array(0, dtype=np.int8), "has_mc_cov": np.array(0, dtype=np.int8),
        "has_bfield": np.array(0, dtype=np.int8), "has_data2224_vr1": np.array(0, dtype=np.int8),
    }
    meta: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "flux_only": bool(args.flux_only), "mc_sample_groups": [], "max_run_forensics": 0, "max_run_retrack": 0}

    # 1. `s228_mc_merged.root` (`eps4_*` + bounded `t_mc_fake` reservoir)
    if mc_root.is_file():
        with uproot.open(mc_root) as f:
            sgs = sorted({k.split("eps4_", 1)[1].split("/")[0] for k in f.keys(cycle=False) if k.startswith("eps4_")})
            meta["mc_sample_groups"] = sgs
            for sg in sgs:
                h4 = f"eps4_{sg}/h_eps4_4d_{sg}"
                if h4 in f:
                    out[f"eps4d__{sg}"] = np.asarray(f[h4].values(flow=False), dtype=np.float64).reshape((9, 2, 14, 8, 6))
                for proj, shp in (("r_phi", (44, 36)), ("r_pz", (44, 10))):
                    cube, ok = np.zeros((9, 2, shp[0], shp[1]), dtype=np.float64), False
                    for si, stg in enumerate(EPS4_STAGES):
                        for qi, ql in enumerate(("mup", "mum")):
                            hk = f"eps4_{sg}/h_eps4_{proj}_{sg}_{stg}_{ql}"
                            if hk in f:
                                cube[si, qi] = np.asarray(f[hk].values(flow=False), dtype=np.float64)
                                ok = True
                    if ok:
                        out[f"eps2d_{proj}__{sg}"] = cube
        out.update(_extract_t_mc_fake_reservoir(uproot, mc_root))
    else:
        out["has_mc_fake"] = np.array(0, dtype=np.int8)

    # 2. `s228_data2224_merged.root` (`vr1/h_vr1_*`, optional)
    if d2224_root.is_file():
        with uproot.open(d2224_root) as f:
            rm_c, rp_c, ok_v = np.zeros((3, 2, 2, 220), dtype=np.float64), np.zeros((3, 2, 2, 20, 36), dtype=np.float64), False
            for ei, (et, en) in enumerate((("2223", "2022_2023"), ("24nocn", "2024_noCaloNu"), ("24cn", "2024_CaloNu"))):
                for si, sl in enumerate(("lt1", "tight")):
                    for vi, vl in enumerate(("quiet_vn", "all")):
                        k1 = f"vr1/h_vr1_rmax_{et}_{sl}_{vl}" if f"vr1/h_vr1_rmax_{et}_{sl}_{vl}" in f else f"vr1/h_vr1_rmax_{en}_{sl}_{vl}"
                        k2 = f"vr1/h_vr1_rphi_{et}_{sl}_{vl}" if f"vr1/h_vr1_rphi_{et}_{sl}_{vl}" in f else f"vr1/h_vr1_rphi_{en}_{sl}_{vl}"
                        if k1 in f:
                            rm_c[ei, si, vi] = np.asarray(f[k1].values(flow=False), dtype=np.float64)
                            ok_v = True
                        if k2 in f:
                            rp_c[ei, si, vi] = np.asarray(f[k2].values(flow=False), dtype=np.float64)
            if ok_v:
                out["has_data2224_vr1"] = np.array(1, dtype=np.int8)
                out["data2224_vr1_rmax"], out["data2224_vr1_rphi"] = rm_c, rp_c

    if not args.flux_only:
        # 3. `s230_data155_phys_forensics.root`
        if for_root.is_file():
            with uproot.open(for_root) as f:
                if "s230_phys_forensics" in f and int(f["s230_phys_forensics"].num_entries) > 0:
                    tf = f["s230_phys_forensics"]
                    arrs = tf.arrays([b for b in tf.keys() if b not in {"phys_file", "xaod_file"}], library="np")
                    _assert_unblinded_runs(arrs["run"], "extract:s230_phys_forensics", dist_coll=arrs.get("dist_coll"))
                    meta["max_run_forensics"] = int(np.max(arrs["run"]))
                    for k, v in arrs.items():
                        out[f"for__{k}"] = np.asarray(v)
                    out["has_forensics"] = np.array(1, dtype=np.int8)

        # 4. `s230_data155_retrack_merged.root`
        if ret_root.is_file():
            with uproot.open(ret_root) as f:
                if "s230_xaod_retrack" in f and int(f["s230_xaod_retrack"].num_entries) > 0:
                    tr = f["s230_xaod_retrack"]
                    arrs = tr.arrays(list(tr.keys()), library="np")
                    _assert_unblinded_runs(arrs["run"], "extract:s230_xaod_retrack")
                    meta["max_run_retrack"] = int(np.max(arrs["run"]))
                    for k, v in arrs.items():
                        out[f"ret__{k}"] = np.asarray(v)
                    out["has_retrack"] = np.array(1, dtype=np.int8)

        # 5. Optional `s230_mc04_cov_subset.root`
        if mccov_root.is_file():
            with uproot.open(mccov_root) as f:
                if "s230_mc_cov" in f and int(f["s230_mc_cov"].num_entries) > 0:
                    for k, v in f["s230_mc_cov"].arrays(list(f["s230_mc_cov"].keys()), library="np").items():
                        out[f"mccov__{k}"] = np.asarray(v)
                    out["has_mc_cov"] = np.array(1, dtype=np.int8)

        # 6. `FaserFieldTable_v2_ext260.root` (compact int16 storage)
        if fmap_root.is_file():
            with uproot.open(fmap_root) as f:
                if "BFieldMap" in f and int(f["BFieldMap"].num_entries) >= 1:
                    ba = f["BFieldMap"].arrays(["nmeshx", "nmeshy", "nmeshz", "bscale", "meshx", "meshy", "meshz", "fieldx", "fieldy", "fieldz"], library="np")
                    nx, ny, nz = int(np.asarray(ba["nmeshx"]).ravel()[0]), int(np.asarray(ba["nmeshy"]).ravel()[0]), int(np.asarray(ba["nmeshz"]).ravel()[0])
                    out["bfield_meshx"] = np.asarray(ba["meshx"][0], dtype=np.float64)
                    out["bfield_meshy"] = np.asarray(ba["meshy"][0], dtype=np.float64)
                    out["bfield_meshz"] = np.asarray(ba["meshz"][0], dtype=np.float64)
                    out["bfield_scale_t"] = np.array(float(np.asarray(ba["bscale"]).ravel()[0]) * 1.0e3, dtype=np.float64)
                    out["bfield_fx"] = np.asarray(ba["fieldx"][0], dtype=np.int16).reshape(nx, ny, nz)
                    out["bfield_fy"] = np.asarray(ba["fieldy"][0], dtype=np.int16).reshape(nx, ny, nz)
                    out["bfield_fz"] = np.asarray(ba["fieldz"][0], dtype=np.int16).reshape(nx, ny, nz)
                    out["has_bfield"] = np.array(1, dtype=np.int8)
                    meta["fieldmap_dims"], meta["fieldmap_path"] = [nx, ny, nz], str(fmap_root)

        if int(out["has_forensics"]) == 1 and int(out["has_retrack"]) == 1:
            out["has_p0"] = np.array(1, dtype=np.int8)

    meta["extract_wall_s"] = round(time.perf_counter() - t0, 3)
    out["meta_json"] = np.array(json.dumps(_sanitize_json(meta), sort_keys=True, allow_nan=False), dtype=np.str_)
    staged_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = staged_npz.with_suffix(".s230.tmp.npz")
    np.savez_compressed(tmp_npz, **out)
    os.replace(tmp_npz, staged_npz)
    info = {
        "staged_npz": str(staged_npz), "size_mb": round(staged_npz.stat().st_size / 1.0e6, 3),
        "wall_s": meta["extract_wall_s"], "has_p0": int(out["has_p0"]), "has_forensics": int(out["has_forensics"]),
        "has_retrack": int(out["has_retrack"]), "has_mc_cov": int(out["has_mc_cov"]),
        "has_mc_fake": int(out["has_mc_fake"]), "has_bfield": int(out["has_bfield"]), "mc_groups": len(meta["mc_sample_groups"]),
    }
    print(f"[s230_wp2 extract] {json.dumps(info)}")
    return info


# ---------------------------------------------------------------------------
# 5. Exact 3D `v2_ext260` Field Lookup & 5x5 RK4 Covariance Transport (P0-C)
# ---------------------------------------------------------------------------

class Ext3DBField:
    """Exact full-box signed trilinear 3D `BFieldMap` interpolator + spatial Jacobian `dB/d(x,y,z)`."""

    def __init__(self, st: Mapping[str, np.ndarray]) -> None:
        self.mx = np.asarray(st["bfield_meshx"], dtype=np.float64)
        self.my = np.asarray(st["bfield_meshy"], dtype=np.float64)
        self.mz = np.asarray(st["bfield_meshz"], dtype=np.float64)
        scale = float(np.asarray(st["bfield_scale_t"]).item())
        self.bx = np.asarray(st["bfield_fx"], dtype=np.float64) * scale
        self.by = np.asarray(st["bfield_fy"], dtype=np.float64) * scale
        self.bz = np.asarray(st["bfield_fz"], dtype=np.float64) * scale
        self.nx, self.ny, self.nz = self.bx.shape
        self.x0, self.y0, self.z0 = float(self.mx[0]), float(self.my[0]), float(self.mz[0])
        self.x1, self.y1, self.z1 = float(self.mx[-1]), float(self.my[-1]), float(self.mz[-1])
        self.dx, self.dy, self.dz = float(self.mx[1] - self.mx[0]), float(self.my[1] - self.my[0]), float(self.mz[1] - self.mz[0])

    def eval_with_grad(self, x: float, y: float, z: float) -> tuple[np.ndarray, np.ndarray]:
        if not (self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1 and self.z0 <= z <= self.z1):
            return np.full(3, CALYPSO_ZERO_B_T, dtype=np.float64), np.zeros((3, 3), dtype=np.float64)
        fx, fy, fz = (x - self.x0) / self.dx, (y - self.y0) / self.dy, (z - self.z0) / self.dz
        ix = min(max(int(math.floor(fx)), 0), self.nx - 2)
        iy = min(max(int(math.floor(fy)), 0), self.ny - 2)
        iz = min(max(int(math.floor(fz)), 0), self.nz - 2)
        tx, ty, tz = min(max(fx - ix, 0.0), 1.0), min(max(fy - iy, 0.0), 1.0), min(max(fz - iz, 0.0), 1.0)
        ox, oy, oz = 1.0 - tx, 1.0 - ty, 1.0 - tz
        b_vec, grad = np.empty(3, dtype=np.float64), np.empty((3, 3), dtype=np.float64)
        inv_dx, inv_dy, inv_dz = 1.0 / self.dx, 1.0 / self.dy, 1.0 / self.dz
        for ci, g in enumerate((self.bx, self.by, self.bz)):
            c000, c001, c010, c011 = g[ix, iy, iz], g[ix, iy, iz + 1], g[ix, iy + 1, iz], g[ix, iy + 1, iz + 1]
            c100, c101, c110, c111 = g[ix + 1, iy, iz], g[ix + 1, iy, iz + 1], g[ix + 1, iy + 1, iz], g[ix + 1, iy + 1, iz + 1]
            c00, c01, c10, c11 = c000 * oz + c001 * tz, c010 * oz + c011 * tz, c100 * oz + c101 * tz, c110 * oz + c111 * tz
            c0, c1 = c00 * oy + c01 * ty, c10 * oy + c11 * ty
            b_vec[ci] = c0 * ox + c1 * tx
            grad[ci, 0] = (c1 - c0) * inv_dx
            grad[ci, 1] = ((c01 - c00) * ox + (c11 - c10) * tx) * inv_dy
            grad[ci, 2] = (((c001 - c000) * oy + (c011 - c010) * ty) * ox + ((c101 - c100) * oy + (c111 - c110) * ty) * tx) * inv_dz
        return b_vec, grad


def _unpack_cov15(c15: np.ndarray) -> np.ndarray:
    c = np.zeros((5, 5), dtype=np.float64)
    idx = 0
    for r in range(5):
        for col in range(r, 5):
            c[r, col] = c[col, r] = float(c15[idx])
            idx += 1
    return c


def _bound_cov_to_faser_state_cov(
    cov15: np.ndarray, pos6: np.ndarray, basis6: np.ndarray, cov_frame: int, charge_hint: float
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Convert 5x5 bound cov `(mm,mm,rad,rad,MeV^-1)` to FASER fixed-z `[x,y,tx,ty,kappa(GeV^-1)]` cov."""
    if not (np.all(np.isfinite(cov15)) and np.all(np.isfinite(pos6)) and np.all(np.isfinite(basis6))):
        return np.full(5, np.nan), np.full((5, 5), np.nan), float("nan"), False
    xf, yf, zf, pxf, pyf, pzf = [float(v) for v in pos6]
    pmag = math.sqrt(pxf * pxf + pyf * pyf + pzf * pzf)
    if pmag <= 0.1 or abs(pzf) <= 0.05:
        return np.full(5, np.nan), np.full((5, 5), np.nan), float("nan"), False
    dx, dy, dz = pxf / pmag, pyf / pmag, pzf / pmag
    tx, ty = dx / dz, dy / dz
    kappa = (float(charge_hint) if abs(float(charge_hint)) > 0.5 else 1.0) / pmag

    if int(cov_frame) == 1:
        # ACTS rotated frame: v_F = (-z_A, y_A, x_A) => v_A = (z_F, y_F, -x_F)
        dmx, dmy, dmz = dz, dy, -dx
        r_m2f = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    else:
        dmx, dmy, dmz = dx, dy, dz
        r_m2f = np.eye(3, dtype=np.float64)

    th_m, ph_m = math.acos(min(max(dmz, -1.0), 1.0)), math.atan2(dmy, dmx)
    st, ct, sp, cp = math.sin(th_m), math.cos(th_m), math.sin(ph_m), math.cos(ph_m)
    e_ph = r_m2f @ np.array([-st * sp, st * cp, 0.0], dtype=np.float64)
    e_th = r_m2f @ np.array([ct * cp, ct * sp, -st], dtype=np.float64)

    u0, u1 = np.asarray(basis6[:3], dtype=np.float64), np.asarray(basis6[3:6], dtype=np.float64)
    J = np.zeros((5, 5), dtype=np.float64)
    J[0, 0], J[1, 0] = u0[0] - tx * u0[2], u0[1] - ty * u0[2]
    J[0, 1], J[1, 1] = u1[0] - tx * u1[2], u1[1] - ty * u1[2]
    J[2, 2], J[3, 2] = (e_ph[0] - tx * e_ph[2]) / dz, (e_ph[1] - ty * e_ph[2]) / dz
    J[2, 3], J[3, 3] = (e_th[0] - tx * e_th[2]) / dz, (e_th[1] - ty * e_th[2]) / dz
    J[4, 4] = 1000.0  # MeV^-1 -> GeV^-1

    c_s = J @ _unpack_cov15(cov15) @ J.T
    c_s = 0.5 * (c_s + c_s.T)
    eigs, eigs_xy = np.linalg.eigvalsh(c_s), np.linalg.eigvalsh(c_s[:2, :2])
    is_spd = bool(np.all(np.isfinite(eigs)) and float(eigs_xy[0]) > 0.0 and float(eigs[0]) > -1.0e-12)
    return np.array([xf, yf, tx, ty, kappa], dtype=np.float64), c_s, zf, is_spd


def _lorentz_rhs_and_jac(s: np.ndarray, z: float, bfield: Ext3DBField) -> tuple[np.ndarray, np.ndarray]:
    x, y, tx, ty, kap = float(s[0]), float(s[1]), float(s[2]), float(s[3]), float(s[4])
    b_v, g_b = bfield.eval_with_grad(x, y, z)
    bx, by, bz = float(b_v[0]), float(b_v[1]), float(b_v[2])
    rn = math.sqrt(1.0 + tx * tx + ty * ty)
    c_k = C_BEND_GEV_PER_T_MM * kap
    a_x = tx * ty * bx - (1.0 + tx * tx) * by + ty * bz
    a_y = (1.0 + ty * ty) * bx - tx * ty * by - tx * bz

    rhs = np.array([tx, ty, c_k * rn * a_x, c_k * rn * a_y, 0.0], dtype=np.float64)
    A = np.zeros((5, 5), dtype=np.float64)
    A[0, 2], A[1, 3] = 1.0, 1.0
    for col in (0, 1):
        dbx, dby, dbz = float(g_b[0, col]), float(g_b[1, col]), float(g_b[2, col])
        A[2, col] = c_k * rn * (tx * ty * dbx - (1.0 + tx * tx) * dby + ty * dbz)
        A[3, col] = c_k * rn * ((1.0 + ty * ty) * dbx - tx * ty * dby - tx * dbz)
    drn_tx, drn_ty = tx / rn, ty / rn
    A[2, 2] = c_k * (drn_tx * a_x + rn * (ty * bx - 2.0 * tx * by))
    A[2, 3] = c_k * (drn_ty * a_x + rn * (tx * bx + bz))
    A[3, 2] = c_k * (drn_tx * a_y + rn * (-ty * by - bz))
    A[3, 3] = c_k * (drn_ty * a_y + rn * (2.0 * ty * bx - tx * by))
    A[2, 4], A[3, 4] = C_BEND_GEV_PER_T_MM * rn * a_x, C_BEND_GEV_PER_T_MM * rn * a_y
    return rhs, A


def rk4_transport_state_and_cov(
    s0: np.ndarray, c0: np.ndarray, z0: float, z_target: float, bfield: Ext3DBField, step_mm: float = 35.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Coupled 4th-order Runge-Kutta transport of `s(z)` & `5x5` Jacobian `F` (`Lund et al. 2009`)."""
    s, F = np.asarray(s0, dtype=np.float64).copy(), np.eye(5, dtype=np.float64)
    dz_tot = float(z_target) - float(z0)
    if abs(dz_tot) > 1.0e-9:
        n_steps = max(1, int(math.ceil(abs(dz_tot) / float(step_mm))))
        h, z = dz_tot / float(n_steps), float(z0)
        for _ in range(n_steps):
            k1_s, a1 = _lorentz_rhs_and_jac(s, z, bfield)
            k1_f = a1 @ F
            k2_s, a2 = _lorentz_rhs_and_jac(s + 0.5 * h * k1_s, z + 0.5 * h, bfield)
            k2_f = a2 @ (F + 0.5 * h * k1_f)
            k3_s, a3 = _lorentz_rhs_and_jac(s + 0.5 * h * k2_s, z + 0.5 * h, bfield)
            k3_f = a3 @ (F + 0.5 * h * k2_f)
            k4_s, a4 = _lorentz_rhs_and_jac(s + h * k3_s, z + h, bfield)
            k4_f = a4 @ (F + h * k3_f)
            s = s + (h / 6.0) * (k1_s + 2.0 * k2_s + 2.0 * k3_s + k4_s)
            F = F + (h / 6.0) * (k1_f + 2.0 * k2_f + 2.0 * k3_f + k4_f)
            z += h
    c_t = F @ c0 @ F.T
    return s, 0.5 * (c_t + c_t.T), F


def _sigma_xy_r_from_cov(s: np.ndarray, c: np.ndarray) -> tuple[float, float, float, bool]:
    cxx, cyy, cxy = float(c[0, 0]), float(c[1, 1]), float(c[0, 1])
    if not (math.isfinite(cxx) and math.isfinite(cyy) and math.isfinite(cxy) and cxx > 0.0 and cyy > 0.0 and (cxx * cyy - cxy * cxy) > 0.0):
        return float("nan"), float("nan"), float("nan"), False
    x, y = float(s[0]), float(s[1])
    r2 = x * x + y * y
    vr = ((x * x * cxx + 2.0 * x * y * cxy + y * y * cyy) / r2) if r2 > 1.0e-6 else (0.5 * (cxx + cyy))
    return math.sqrt(cxx), math.sqrt(cyy), math.sqrt(max(vr, 1.0e-18)), True


def _verify_rk4_jacobian_fd(bfield: Ext3DBField) -> dict[str, Any]:
    s0 = np.array([102.0, 15.0, 0.008, -0.005, 1.0 / 150.0], dtype=np.float64)
    c0 = np.diag([0.04, 0.04, 1.0e-6, 1.0e-6, 1.0e-6])
    _, _, F_ana = rk4_transport_state_and_cov(s0, c0, 47.4, 2427.4, bfield, step_mm=35.0)
    F_fd = np.zeros((5, 5), dtype=np.float64)
    eps_v = np.array([1.0e-3, 1.0e-3, 1.0e-6, 1.0e-6, 1.0e-6], dtype=np.float64)
    for j in range(5):
        dp = np.zeros(5, dtype=np.float64)
        dp[j] = eps_v[j]
        sp, _, _ = rk4_transport_state_and_cov(s0 + dp, c0, 47.4, 2427.4, bfield, step_mm=35.0)
        sm, _, _ = rk4_transport_state_and_cov(s0 - dp, c0, 47.4, 2427.4, bfield, step_mm=35.0)
        F_fd[:, j] = (sp - sm) / (2.0 * eps_v[j])
    rel_err = float(np.max(np.abs(F_ana - F_fd) / np.maximum(np.abs(F_fd), 1.0)))
    return {"rk4_jac_max_rel_diff_vs_fd": rel_err, "rk4_jac_verified": bool(rel_err < 1.0e-4)}


# ---------------------------------------------------------------------------
# 6. Stage P0 — 107 Forensics, 4r16 7-State Migration & 5x5 sigma_r Closure
# ---------------------------------------------------------------------------

def _station_of_zmax(z_max: np.ndarray) -> np.ndarray:
    z = np.asarray(z_max, dtype=np.float64)
    out = np.full(z.size, -1, dtype=np.int32)
    for k, (zlo, zhi) in enumerate(SEG_Z_WINDOWS):
        out[np.isfinite(z) & (z >= zlo) & (z <= zhi)] = k
    m_fb = np.isfinite(z) & (out < 0)
    if np.any(m_fb):
        z_ref = np.array([Z_PLANES_MM["S1"], Z_PLANES_MM["S2"], Z_PLANES_MM["S3"]], dtype=np.float64)
        out[m_fb] = 1 + np.argmin(np.abs(z[m_fb, None] - z_ref[None, :]), axis=1)
    return out


def _classify_forensic_hypotheses(f_d: Mapping[str, np.ndarray]) -> np.ndarray:
    """Disjoint 4-class forensic taxonomy: 0=W_vertex_nu, 1=Pb_wall_nu, 2=grazing_halo_mu, 3=comb/shower."""
    n = int(len(f_d["run"]))
    in_st0 = np.asarray(f_d["in_st0"], dtype=np.int32) == 1
    ncl0 = np.asarray(f_d["n_clusters0"], dtype=np.int32)
    tseg0 = np.asarray(f_d["tseg0_n"], dtype=np.int32) if "tseg0_n" in f_d else np.zeros(n, dtype=np.int32)
    v10, v11 = np.asarray(f_d["v10_q_raw"], dtype=np.float64), np.asarray(f_d["v11_q_raw"], dtype=np.float64)
    c2n, ntseg = np.asarray(f_d["chi2_ndf"], dtype=np.float64), np.asarray(f_d["n_track_segments"], dtype=np.int32)
    calo_e, ps0 = np.asarray(f_d["calo_e_em_gev"], dtype=np.float64), np.asarray(f_d["ps0_q"], dtype=np.float64)
    p0, p1 = np.asarray(f_d["p0"], dtype=np.float64), np.asarray(f_d["p1"], dtype=np.float64)

    s0_act = in_st0 | (ncl0 >= 6) | (tseg0 >= 1)
    v1_hit = (np.isfinite(v10) & (v10 >= 40.0)) | (np.isfinite(v11) & (v11 >= 40.0))
    rel_dp01 = np.where(np.isfinite(p0) & (p0 > 1.0) & np.isfinite(p1), np.abs(p1 - p0) / np.maximum(p0, 1.0), 0.0)
    is_comb = (np.isfinite(c2n) & (c2n >= 8.0)) | (ntseg >= 12) | (np.isfinite(calo_e) & (calo_e > 100.0) & np.isfinite(ps0) & (ps0 > 40.0))
    is_graz = (~is_comb) & (((~s0_act) & v1_hit) | (rel_dp01 > 0.35) | (np.isfinite(c2n) & (c2n >= 5.0)))
    is_pb = (~is_comb) & (~is_graz) & (~s0_act) & (~v1_hit)
    cls = np.zeros(n, dtype=np.int32)
    cls[is_pb], cls[is_graz], cls[is_comb] = 1, 2, 3
    return cls


def _load_s229_shell_guard(path: Path) -> dict[str, Any]:
    default_g = {
        "source": "locked_s229_4r16_default", "apply_r_min_mm": 95.0, "apply_r_max_mm": 105.0,
        "require_in_st0": True, "n_s0_sides_min": 4, "chi2_ndf_max": 4.0, "abs_dtheta_y_max": 0.008, "r_ift_max_mm": 105.0,
    }
    if path.is_file():
        try:
            sg = json.loads(path.read_text(encoding="utf-8")).get("shell_guard_cut")
            if isinstance(sg, Mapping):
                return {**default_g, **sg, "source": str(path)}
        except Exception:
            pass
    return default_g


def _run_p0_forensics_and_migration(
    st: Mapping[str, np.ndarray], guard4: Mapping[str, Any], out_p0: Path
) -> dict[str, Any]:
    f_d = {k[5:]: st[k] for k in st if k.startswith("for__")}
    r_d = {k[5:]: st[k] for k in st if k.startswith("ret__")}
    _assert_unblinded_runs(f_d["run"], "p0:s230_phys_forensics", dist_coll=f_d.get("dist_coll"))
    _assert_unblinded_runs(r_d["run"], "p0:s230_xaod_retrack")

    n_for, n_ret = int(len(f_d["run"])), int(len(r_d["run"]))
    st_rmax, hyp_cls = _station_of_zmax(f_d["z_max"]), _classify_forensic_hypotheses(f_d)
    ret_idx_map = {(int(r_d["run"][i]), int(r_d["event_id"][i])): i for i in range(n_ret)}
    n_matched = sum(1 for i in range(n_for) if (int(f_d["run"][i]), int(f_d["event_id"][i])) in ret_idx_map)

    r4_hl = np.asarray(r_d["r4st_has_lead"], dtype=np.int32) != 0
    r4_nl, r4_nd = np.asarray(r_d["r4st_n_layers"], dtype=np.int32), np.asarray(r_d["r4st_ndof"], dtype=np.float64)
    r4_c2, r4_rm = np.asarray(r_d["r4st_chi2_ndf"], dtype=np.float64), np.asarray(r_d["r4st_r_max"], dtype=np.float64)
    r4_pz, r4_ri = np.asarray(r_d["r4st_pz0"], dtype=np.float64), np.asarray(r_d["r4st_r_ift"], dtype=np.float64)
    r4_q, o3_q = np.asarray(r_d["r4st_charge"], dtype=np.int32), np.asarray(r_d["orig3st_charge"], dtype=np.int32)
    r4_s0, r4_ns0 = np.asarray(r_d["r4st_in_st0"], dtype=np.int32), np.asarray(r_d["r4st_n_s0_sides"], dtype=np.int32)
    r4_dthy = np.abs(_safe_slope_diff(r_d["r4st_py1"], r_d["r4st_pz1"], r_d["r4st_py0"], r_d["r4st_pz0"]))

    pass_base = (
        r4_hl & np.isfinite(r4_rm) & np.isfinite(r4_pz) & (r4_q != 0)
        & (r4_nl >= 7) & np.isfinite(r4_nd) & (r4_nd >= 9.0) & np.isfinite(r4_c2) & (r4_c2 < 15.0)
    )
    pass_guard = (
        np.isfinite(r4_c2) & (r4_c2 <= float(guard4.get("chi2_ndf_max", 4.0)))
        & np.isfinite(r4_ri) & (r4_ri <= float(guard4.get("r_ift_max_mm", 105.0)))
        & ((~np.isfinite(r4_dthy)) | (r4_dthy <= float(guard4.get("abs_dtheta_y_max", 0.008))))
    )
    if bool(guard4.get("require_in_st0", True)):
        pass_guard = pass_guard & (r4_s0 == 1) & (r4_ns0 >= int(guard4.get("n_s0_sides_min", 4)))

    mig_code = np.full(n_ret, -1, dtype=np.int32)
    for i in range(n_ret):
        if not bool(pass_base[i]):
            mig_code[i] = 4  # M5_fail_base_qual
        elif float(r4_pz[i]) <= 100.0:
            mig_code[i] = 2  # M3_pz0_le_100
        elif float(r4_rm[i]) < 100.0:
            mig_code[i] = 0  # M1_rmax_lt_100
        elif float(r4_rm[i]) >= 105.0:
            mig_code[i] = 1  # M2_rmax_ge_105
        elif not bool(pass_guard[i]):
            mig_code[i] = 3  # M4_fail_shell_guard
        elif int(r4_q[i]) != int(o3_q[i]):
            mig_code[i] = 5  # M6_stay_100_105_qflip
        else:
            mig_code[i] = 6  # M7_survive_100_105_sameq

    dpz = np.abs(np.asarray(r_d["orig_xaod_dpz0"], dtype=np.float64))
    drm = np.abs(np.asarray(r_d["orig_xaod_drmax"], dtype=np.float64))
    dpz_ok, drm_ok = dpz[np.isfinite(dpz)], drm[np.isfinite(drm)]
    parity = {
        "n_forensics": n_for, "n_retrack": n_ret, "n_matched_retrack": n_matched,
        "n_unmatched_retrack": n_for - n_matched, "n_dpz0_finite": int(dpz_ok.size),
        "max_abs_dpz0_gev": float(np.max(dpz_ok)) if dpz_ok.size > 0 else float("nan"),
        "median_abs_dpz0_gev": float(np.median(dpz_ok)) if dpz_ok.size > 0 else float("nan"),
        "max_abs_drmax_mm": float(np.max(drm_ok)) if drm_ok.size > 0 else float("nan"),
        "median_abs_drmax_mm": float(np.median(drm_ok)) if drm_ok.size > 0 else float("nan"),
        "frac_4st_has_lead": float(np.mean(r4_hl)) if n_ret > 0 else float("nan"),
        "frac_cov_pd_orig": float(np.mean(np.asarray(r_d["cov_pd_orig"], dtype=np.int32) != 0)) if n_ret > 0 else float("nan"),
        "frac_cov_pd_4r16": float(np.mean(np.asarray(r_d["cov_pd_4r16"], dtype=np.int32) != 0)) if n_ret > 0 else float("nan"),
    }

    is_red = np.asarray(f_d["is_red30"], dtype=np.int32) == 1
    reg, per = np.asarray(f_d["region_tag"], dtype=np.int32), np.asarray(f_d["period_id"], dtype=np.int32)
    cohort_defs = (("R_0_95_ctrl", 0), ("R_95_100", 1), ("R_100_105", 2))
    taxonomy: dict[str, Any] = {}
    for cname, rtag in cohort_defs:
        m = is_red & (reg == rtag)
        nc = int(np.count_nonzero(m))
        n_raw = int(np.count_nonzero((np.asarray(f_d["is_raw30"], dtype=np.int32) == 1) & (reg == rtag)))
        if nc == 0:
            taxonomy[cname] = {"n_red30": 0, "n_raw30": n_raw}
            continue
        q_c = np.asarray(f_d["charge"][m], dtype=np.int32)
        nq_p, nq_m = int(np.count_nonzero(q_c > 0)), int(np.count_nonzero(q_c < 0))
        p0_c, p1_c = np.asarray(f_d["p0"][m], dtype=np.float64), np.asarray(f_d["p1"][m], dtype=np.float64)
        dp01 = np.where(np.isfinite(p0_c) & (p0_c > 1.0) & np.isfinite(p1_c), (p1_c - p0_c) / np.maximum(p0_c, 1.0), np.nan)
        dp01_f = dp01[np.isfinite(dp01)]
        c2_f = np.asarray(f_d["chi2_ndf"][m], dtype=np.float64)
        c2_f = c2_f[np.isfinite(c2_f)]
        ce_f = np.asarray(f_d["calo_e_em_gev"][m], dtype=np.float64)
        ce_f = ce_f[np.isfinite(ce_f)]
        v10_c, v11_c = np.asarray(f_d["v10_q_raw"][m], dtype=np.float64), np.asarray(f_d["v11_q_raw"][m], dtype=np.float64)
        ps0_c, ps1_c = np.asarray(f_d["ps0_q"][m], dtype=np.float64), np.asarray(f_d["ps1_q"][m], dtype=np.float64)
        v1_hit_c = (np.isfinite(v10_c) & (v10_c >= 40.0)) | (np.isfinite(v11_c) & (v11_c >= 40.0))
        ps_hi_c = (np.isfinite(ps0_c) & (ps0_c > 20.0)) | (np.isfinite(ps1_c) & (ps1_c > 20.0))

        era_rows: dict[str, Any] = {}
        obs_e, lum_e = [], []
        runs_f = np.asarray(f_d["run"], dtype=np.int64)
        era_masks_f = (
            ("2022", runs_f < 10000),
            ("2023", (runs_f >= 10000) & (runs_f < 14000)),
            ("2024_noCaloNu", (runs_f >= 14000) & (runs_f <= MAX_UNBLINDED_RUN_2224) & ~((runs_f >= 15821) & (runs_f <= 16924))),
            ("2024_CaloNu", (runs_f >= 15821) & (runs_f <= 16924)),
        )
        for ename, em_run in era_masks_f:
            ne, lf = int(np.count_nonzero(m & em_run)), ERA_2224_LUMI_FB[ename]
            obs_e.append(float(ne))
            lum_e.append(lf)
            era_rows[ename] = {"n": ne, "lumi_fb": lf, "rate_per_fb": float(ne / lf), "rate_err_per_fb": float(math.sqrt(max(ne, 1)) / lf)}
        if int(round(sum(obs_e))) != nc:
            raise RuntimeError(f"Era run-partition mismatch in {cname}: sum={int(round(sum(obs_e)))} != {nc}")
        obs_arr, lum_arr = np.asarray(obs_e, dtype=np.float64), np.asarray(lum_e, dtype=np.float64)
        exp_arr = (float(np.sum(obs_arr)) / float(np.sum(lum_arr))) * lum_arr
        chi2_era = float(np.sum(((obs_arr - exp_arr) ** 2) / np.maximum(exp_arr, 1.0e-9)))
        hyp_counts = {HYP_CLASSES[k]: int(np.count_nonzero(hyp_cls[m] == k)) for k in range(4)}

        taxonomy[cname] = {
            "n_red30": nc, "n_raw30": n_raw,
            "station_of_rmax": {f"S{k}": int(np.count_nonzero(st_rmax[m] == k)) for k in range(4)},
            "rayleigh_fourier": _rayleigh_fourier_stats(f_d["phi_rad"][m]),
            "hypothesis_counts": hyp_counts, "hypothesis_fracs": {k: float(v / nc) for k, v in hyp_counts.items()},
            "in_st0_frac": float(np.mean(np.asarray(f_d["in_st0"][m], dtype=np.int32) == 1)),
            "n_clusters0_ge6_frac": float(np.mean(np.asarray(f_d["n_clusters0"][m], dtype=np.int32) >= 6)),
            "v1_hit_frac": float(np.mean(v1_hit_c)), "ps_gt20_frac": float(np.mean(ps_hi_c)),
            "calo_e_gt50_frac": float(np.mean(ce_f > 50.0)) if ce_f.size > 0 else float("nan"),
            "chi2_ndf_median": float(np.median(c2_f)) if c2_f.size > 0 else float("nan"),
            "chi2_ndf_p90": float(np.percentile(c2_f, 90)) if c2_f.size > 0 else float("nan"),
            "n_track_segments_median": float(np.median(f_d["n_track_segments"][m])),
            "n_track_segments_mean": float(np.mean(f_d["n_track_segments"][m])),
            "p1_minus_p0_over_p0_median": float(np.median(dp01_f)) if dp01_f.size > 0 else float("nan"),
            "p1_minus_p0_over_p0_iqr": float(np.percentile(dp01_f, 75) - np.percentile(dp01_f, 25)) if dp01_f.size > 0 else float("nan"),
            "n_q_plus": nq_p, "n_q_minus": nq_m, "q_plus_over_q_minus": float(nq_p / nq_m) if nq_m > 0 else float("nan"),
            "q_asym_p": float(min(1.0, 2.0 * scipy_binom.cdf(min(nq_p, nq_m), max(nq_p + nq_m, 1), 0.5))),
            "era_rates": era_rows, "era_constancy_chi2": chi2_era, "era_constancy_p": float(scipy_chi2.sf(chi2_era, 3)),
        }

    # 7-state migration matrix per red30 cohort
    r_red, r_reg = (np.asarray(r_d["is_red30"], dtype=np.int32) == 1), np.asarray(r_d["region_tag"], dtype=np.int32)
    mig_summary: dict[str, Any] = {}
    mig_tsv_rows: list[dict[str, Any]] = []
    for cname, rtag in cohort_defs:
        m = r_red & (r_reg == rtag)
        nt = int(np.count_nonzero(m))
        mc = mig_code[m]
        counts = [int(np.count_nonzero(mc == k)) for k in range(7)]
        if sum(counts) != nt:
            raise RuntimeError(f"7-state migration partition bug in {cname}: sum={sum(counts)} != {nt}")
        pb_m = pass_base[m] & (r4_pz[m] > 100.0)
        mig_summary[cname] = {
            "n_total": nt, "counts": {MIG_STATES[k]: counts[k] for k in range(7)},
            "fracs": {MIG_STATES[k]: (float(counts[k] / nt) if nt > 0 else float("nan")) for k in range(7)},
            "sum_check_pct": float(100.0 * sum(counts) / nt) if nt > 0 else 0.0,
            "sub_lt100_split": {"r_lt_95": int(np.count_nonzero(pb_m & (r4_rm[m] < 95.0))), "r_95_100": int(np.count_nonzero(pb_m & (r4_rm[m] >= 95.0) & (r4_rm[m] < 100.0)))},
            "n_stay_100_105_before_guard": counts[3] + counts[5] + counts[6],
        }
        if cname == "R_100_105" and nt > 0:
            n_m7, n_m1_m7 = counts[6], counts[0] + counts[6]
            mig_summary[cname]["vs_expected_nu_SB"] = {
                "exp_signal_2224": EXP_100_105_SIG_2224, "exp_bkg_2224": EXP_100_105_BKG_2224, "exp_total_2224": EXP_100_105_TOT_2224,
                "obs_M7_survive_100_105": n_m7, "obs_M1_plus_M7_survive_lt105": n_m1_m7,
                "pull_M7_vs_SB": float((n_m7 - EXP_100_105_TOT_2224) / math.sqrt(EXP_100_105_TOT_2224)),
                "pull_M1_plus_M7_vs_SB": float((n_m1_m7 - EXP_100_105_TOT_2224) / math.sqrt(EXP_100_105_TOT_2224)),
            }
        for k, sname in enumerate(MIG_STATES):
            fr, lo, hi = _clopper_pearson(counts[k], nt)
            mig_tsv_rows.append({"cohort": cname, "region_tag": rtag, "state": sname, "count": counts[k], "n_cohort": nt, "frac": fr, "frac_lo": lo, "frac_hi": hi})

    _write_tsv(out_p0 / "retrack_4st_migration.tsv", mig_tsv_rows, ("cohort", "region_tag", "state", "count", "n_cohort", "frac", "frac_lo", "frac_hi"))

    ev_rows: list[dict[str, Any]] = []
    for i in range(n_for):
        key = (int(f_d["run"][i]), int(f_d["event_id"][i]))
        ri = ret_idx_map.get(key, -1)
        ev_rows.append({
            "run": key[0], "event_id": key[1], "period_id": int(f_d["period_id"][i]), "region_tag": int(f_d["region_tag"][i]),
            "is_red30": int(f_d["is_red30"][i]), "is_raw30": int(f_d["is_raw30"][i]),
            "station_of_rmax": f"S{int(st_rmax[i])}", "hypothesis": HYP_CLASSES[int(hyp_cls[i])],
            "mig_state_4r16": MIG_STATES[int(mig_code[ri])] if ri >= 0 else "unmatched",
            "r_max": float(f_d["r_max"][i]), "x_max": float(f_d["x_max"][i]), "y_max": float(f_d["y_max"][i]),
            "z_max": float(f_d["z_max"][i]), "phi_rad": float(f_d["phi_rad"][i]), "theta_mrad": float(f_d["theta_mrad"][i]),
            "r_ift": float(f_d["r_ift"][i]), "r_vn": float(f_d["r_vn"][i]),
            "pz0": float(f_d["pz0"][i]), "p0": float(f_d["p0"][i]), "p1": float(f_d["p1"][i]),
            "charge": int(f_d["charge"][i]), "chi2_ndf": float(f_d["chi2_ndf"][i]), "ndof": float(f_d["ndof"][i]),
            "n_layers": int(f_d["n_layers"][i]), "in_st0": int(f_d["in_st0"][i]), "n_s0_sides": int(f_d["n_s0_sides"][i]),
            "n_clusters0": int(f_d["n_clusters0"][i]), "n_track_segments": int(f_d["n_track_segments"][i]),
            "v10_q_raw": float(f_d["v10_q_raw"][i]), "v11_q_raw": float(f_d["v11_q_raw"][i]),
            "ps0_q": float(f_d["ps0_q"][i]), "ps1_q": float(f_d["ps1_q"][i]), "calo_e_em_gev": float(f_d["calo_e_em_gev"][i]),
            "q0_red": float(f_d["ledger_q0_red"][i]), "q1_red": float(f_d["ledger_q1_red"][i]),
            "r4st_has_lead": int(r_d["r4st_has_lead"][ri]) if ri >= 0 else -1,
            "r4st_r_max": float(r_d["r4st_r_max"][ri]) if ri >= 0 else float("nan"),
            "r4st_pz0": float(r_d["r4st_pz0"][ri]) if ri >= 0 else float("nan"),
            "r4st_charge": int(r_d["r4st_charge"][ri]) if ri >= 0 else 0,
            "r4st_in_st0": int(r_d["r4st_in_st0"][ri]) if ri >= 0 else -1,
            "r4st_chi2_ndf": float(r_d["r4st_chi2_ndf"][ri]) if ri >= 0 else float("nan"),
        })
    _write_tsv(out_p0 / "forensic_107_events.tsv", ev_rows, tuple(ev_rows[0].keys()) if ev_rows else ("run", "event_id"))
    return {
        "taxonomy": taxonomy, "migration_matrix": mig_summary, "orig3st_vs_phys_parity": parity,
        "shell_guard_used": dict(guard4), "plot_payload": {"f_d": f_d, "r_d": r_d, "st_rmax": st_rmax, "hyp_cls": hyp_cls, "mig_code": mig_code},
    }


def _transport_cov_collection(
    d: Mapping[str, np.ndarray], tag: str, frame_key: str, charge_arr: np.ndarray, z_max_arr: np.ndarray, bfield: Ext3DBField
) -> dict[str, np.ndarray]:
    """Transport `cov15_{tag}_{first,st0..st3}` through exact RK4 `v2_ext260` to all FASER planes + `z_max`."""
    n = int(len(charge_arr))
    planes = ("VetoNu", "S0", "IFT", "S1", "S2", "S3", "z_max")
    out: dict[str, np.ndarray] = {f"sr_{p}": np.full(n, np.nan, dtype=np.float64) for p in planes}
    for sp in ("S1", "S2", "S3"):
        out[f"r_{sp}"] = np.full(n, np.nan, dtype=np.float64)
    out["sr_rmax_s123"] = np.full(n, np.nan, dtype=np.float64)
    out["sx_zmax"], out["sy_zmax"], out["spd_ok"] = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, dtype=np.int8)
    frame_v = np.asarray(d[frame_key], dtype=np.int32)
    slots = ("st1", "st2", "st3", "st0", "first")
    has_s = {sl: np.asarray(d[f"has_cov_{tag}_{sl}"], dtype=np.int32) for sl in slots if f"has_cov_{tag}_{sl}" in d}

    for i in range(n):
        cands: list[tuple[float, np.ndarray, np.ndarray]] = []
        q_i = float(charge_arr[i]) if (np.isfinite(charge_arr[i]) and abs(float(charge_arr[i])) > 0.5) else 1.0
        for sl in slots:
            if sl not in has_s or int(has_s[sl][i]) == 0:
                continue
            s0, c0, z0, spd = _bound_cov_to_faser_state_cov(d[f"cov15_{tag}_{sl}"][i], d[f"pos6_{tag}_{sl}"][i], d[f"basis6_{tag}_{sl}"][i], int(frame_v[i]), q_i)
            if spd:
                cands.append((z0, s0, c0))
        if not cands:
            continue
        all_ok = True
        for pname in planes:
            zt = float(z_max_arr[i]) if pname == "z_max" else Z_PLANES_MM[pname]
            if not math.isfinite(zt):
                continue
            z0, s0, c0 = min(cands, key=lambda item: abs(item[0] - zt))
            st_p, ct_p, _ = rk4_transport_state_and_cov(s0, c0, z0, zt, bfield, step_mm=35.0)
            sx, sy, sr, ok_p = _sigma_xy_r_from_cov(st_p, ct_p)
            if ok_p:
                out[f"sr_{pname}"][i] = sr
                if pname in ("S1", "S2", "S3"):
                    out[f"r_{pname}"][i] = math.hypot(float(st_p[0]), float(st_p[1]))
                if pname == "z_max":
                    out["sx_zmax"][i], out["sy_zmax"][i] = sx, sy
            else:
                all_ok = False
        r_s123 = [out[f"r_{sp}"][i] for sp in ("S1", "S2", "S3")]
        sr_s123 = [out[f"sr_{sp}"][i] for sp in ("S1", "S2", "S3")]
        valid_s = [(r_s123[k], sr_s123[k]) for k in range(3) if math.isfinite(r_s123[k]) and math.isfinite(sr_s123[k])]
        if valid_s:
            out["sr_rmax_s123"][i] = max(valid_s, key=lambda pair: pair[0])[1]
        out["spd_ok"][i] = 1 if (all_ok and math.isfinite(out["sr_z_max"][i])) else 0
    return out


def _fit_parametric_sigma_r(
    pz: np.ndarray, theta: np.ndarray, ndof: np.ndarray, chi2_ndf: np.ndarray, in_st0: np.ndarray,
    target_val: np.ndarray, weights: np.ndarray, *, is_residual: bool,
) -> dict[str, Any]:
    """Fit parametric `sigma_r_hat` (Huber-clipped Gaussian NLL on dr, or log-LS on xAOD `sigma_r`)."""
    ok = (
        np.isfinite(pz) & (pz > 10.0) & np.isfinite(theta) & (theta >= 0.0)
        & np.isfinite(ndof) & (ndof >= 5.0) & np.isfinite(chi2_ndf) & (chi2_ndf > 0.0)
        & np.isfinite(target_val) & np.isfinite(weights) & (weights > 0.0)
    )
    if not is_residual:
        ok &= target_val > 1.0e-4
    if int(np.count_nonzero(ok)) < 30:
        return {
            "status": "fallback_sparse", "n_fit": int(np.count_nonzero(ok)),
            "sigma0_mm": 0.35, "a_p_mm_gev": 22.0, "a_theta_mm_per_mrad": 0.015,
            "n_ref": NDOF_REF_SIGMA_R, "s_st0_in": 0.85, "s_st0_out": 1.0, "global_pull_scale": 1.0,
        }

    pzv, thv = np.clip(pz[ok], 10.0, 5000.0), np.clip(theta[ok], 0.0, 200.0)
    ndv, c2v = np.clip(ndof[ok], 5.0, 40.0), np.clip(chi2_ndf[ok], 1.0, 100.0)
    s0v = np.rint(in_st0[ok]).astype(np.int32) == 1
    yv, wv = target_val[ok], weights[ok] / float(np.mean(weights[ok]))
    fixed_fac = np.sqrt(c2v) * (NDOF_REF_SIGMA_R / ndv)
    has_both_s0 = bool(np.count_nonzero(s0v) >= 20 and np.count_nonzero(~s0v) >= 20)

    def _pred(xpar: np.ndarray) -> np.ndarray:
        sig0, ap, ath = math.exp(float(xpar[0])), math.exp(float(xpar[1])), math.exp(float(xpar[2]))
        s1 = math.exp(float(xpar[3])) if has_both_s0 else 0.85
        return np.where(s0v, s1, 1.0) * np.sqrt(sig0 * sig0 + (ap / pzv) ** 2 + (ath * thv) ** 2) * fixed_fac

    def _loss(xpar: np.ndarray) -> float:
        sp = np.maximum(_pred(xpar), 1.0e-5)
        if is_residual:
            z = np.abs(yv) / sp
            val = float(np.mean(wv * (np.log(sp) + np.where(z <= 3.5, 0.5 * z * z, 3.5 * z - 6.125))))
        else:
            dl = np.log(sp) - np.log(yv)
            val = float(np.mean(wv * dl * dl))
        return val if math.isfinite(val) else 1.0e20

    x0 = np.array([math.log(0.25), math.log(18.0), math.log(0.012), math.log(0.85)], dtype=np.float64)
    bounds = [(math.log(0.01), math.log(5.0)), (math.log(0.2), math.log(250.0)), (math.log(1.0e-4), math.log(0.5)), (math.log(0.35), math.log(1.40))]
    res = scipy_minimize(_loss, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 200})
    xp = res.x if np.all(np.isfinite(res.x)) else x0
    sp_raw = _pred(xp)
    if is_residual:
        pulls = yv / np.maximum(sp_raw, 1.0e-5)
        iqr_s = float((np.percentile(pulls, 75) - np.percentile(pulls, 25)) / 1.349)
        g_scale = float(np.clip(iqr_s, 0.5, 2.0)) if (math.isfinite(iqr_s) and iqr_s > 0.1) else 1.0
    else:
        med_r = float(np.median(yv / np.maximum(sp_raw, 1.0e-5)))
        g_scale = float(np.clip(med_r, 0.5, 2.0)) if math.isfinite(med_r) else 1.0

    s1_raw = float(math.exp(xp[3])) if has_both_s0 else 0.85
    return {
        "status": "ok" if bool(res.success) else "ok_maxiter", "n_fit": int(pzv.size),
        "sigma0_mm": float(math.exp(xp[0])), "a_p_mm_gev": float(math.exp(xp[1])),
        "a_theta_mm_per_mrad": float(math.exp(xp[2])), "n_ref": NDOF_REF_SIGMA_R,
        "s_st0_in": float(g_scale * s1_raw), "s_st0_out": float(g_scale),
        "global_pull_scale": g_scale,
    }


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    if int(np.count_nonzero(ok)) < 5:
        return float("nan")
    yt, yp = y_true[ok], y_pred[ok]
    sst = float(np.sum((yt - float(np.mean(yt))) ** 2))
    return float(1.0 - float(np.sum((yt - yp) ** 2)) / sst) if sst > 1.0e-18 else float("nan")


def _run_p0_sigma_r_transport_and_closure(
    st: Mapping[str, np.ndarray], cache_dir: Path, out_p0: Path
) -> dict[str, Any]:
    if int(st.get("has_bfield", 0)) != 1:
        raise RuntimeError("Missing extracted `bfield_*` in staged NPZ; run --stage extract without --flux-only.")
    bfield = Ext3DBField(st)
    rk4_check = _verify_rk4_jacobian_fd(bfield)
    r_d = {k[5:]: st[k] for k in st if k.startswith("ret__")}
    tr_orig = _transport_cov_collection(r_d, "orig", "cov_frame_orig", r_d["orig3st_charge"], r_d["orig3st_z_max"], bfield)
    tr_4r16 = _transport_cov_collection(r_d, "4r16", "cov_frame_4r16", r_d["r4st_charge"], r_d["r4st_z_max"], bfield)

    mcf_has = int(st.get("has_mc_fake", 0)) == 1 and "mcf__r_max" in st and len(st["mcf__r_max"]) > 30
    if mcf_has:
        mcf_dr = np.asarray(st["mcf__r_max"], dtype=np.float64) - np.asarray(st["mcf__r_max_true"], dtype=np.float64)
        ev_tr = (np.arange(int(mcf_dr.size)) % 2) == 0
        ev_va = ~ev_tr
        fit_3st = _fit_parametric_sigma_r(
            st["mcf__pz0"][ev_tr], st["mcf__theta"][ev_tr], st["mcf__ndof"][ev_tr],
            st["mcf__chi2_ndf"][ev_tr], st["mcf__in_st0"][ev_tr], mcf_dr[ev_tr], st["mcf__weight_eff"][ev_tr], is_residual=True,
        )
        mcf_vp = eval_s230_sigma_r(st["mcf__pz0"][ev_va], st["mcf__theta"][ev_va], st["mcf__ndof"][ev_va], st["mcf__chi2_ndf"][ev_va], st["mcf__in_st0"][ev_va], fit_3st)
        mcf_val_pull = (mcf_dr[ev_va] / np.maximum(mcf_vp, 1.0e-5))
        mcf_val_pull = mcf_val_pull[np.isfinite(mcf_val_pull)]
        pull_iqr_3st = float((np.percentile(mcf_val_pull, 75) - np.percentile(mcf_val_pull, 25)) / 1.349)
        pull_med_3st = float(np.median(mcf_val_pull))
    else:
        fit_3st = {"status": "fallback_no_mcf", "n_fit": 0, "sigma0_mm": 0.35, "a_p_mm_gev": 22.0, "a_theta_mm_per_mrad": 0.015, "n_ref": NDOF_REF_SIGMA_R, "s_st0_in": 0.85, "s_st0_out": 1.0, "global_pull_scale": 1.0}
        mcf_val_pull, pull_iqr_3st, pull_med_3st = np.zeros(0, dtype=np.float64), float("nan"), float("nan")

    mc_cov_closure: dict[str, Any] = {"has_mc_cov": False}
    fit_4st = dict(fit_3st)
    if int(st.get("has_mc_cov", 0)) == 1 and "mccov__truth_r_max_s123" in st and len(st["mccov__truth_r_max_s123"]) >= 20:
        mc_d = {k[7:]: st[k] for k in st if k.startswith("mccov__")}
        n_mc = int(len(mc_d["truth_r_max_s123"]))
        tr_mc3 = _transport_cov_collection(mc_d, "3st", "cov_frame_3st", np.ones(n_mc), np.full(n_mc, Z_PLANES_MM["S1"]), bfield)
        tr_mc4 = _transport_cov_collection(mc_d, "4st", "cov_frame_4st", np.ones(n_mc), np.full(n_mc, Z_PLANES_MM["S1"]), bfield)
        dr3 = np.asarray(mc_d["r_max_3st"], dtype=np.float64) - np.asarray(mc_d["truth_r_max_s123"], dtype=np.float64)
        dr4 = np.asarray(mc_d["r_max_4st"], dtype=np.float64) - np.asarray(mc_d["truth_r_max_s123"], dtype=np.float64)
        sr3_x, sr4_x = tr_mc3["sr_rmax_s123"], tr_mc4["sr_rmax_s123"]
        p3_x = (dr3 / np.maximum(sr3_x, 1.0e-5))[np.isfinite(dr3) & np.isfinite(sr3_x) & (sr3_x > 1.0e-4)]
        p4_x = (dr4 / np.maximum(sr4_x, 1.0e-5))[np.isfinite(dr4) & np.isfinite(sr4_x) & (sr4_x > 1.0e-4)]
        pz4_mc = np.asarray(mc_d["pz0_4st"], dtype=np.float64)
        n_hi_e_mc = int(np.count_nonzero(np.isfinite(pz4_mc) & (pz4_mc > 100.0)))
        if n_hi_e_mc >= 50:
            fit_4st = _fit_parametric_sigma_r(mc_d["pz0_4st"], mc_d["theta_4st"], mc_d["ndof_4st"], mc_d["chi2_ndf_4st"], mc_d["in_st0_4st"], dr4, np.ones(n_mc), is_residual=True)
        else:
            # Narrow low-E MC04 subset (`seg=0`, E in [25,55)): keep `fit_3st` shape & only scale 4ST `s_st0_in/out`
            pred4_from_3 = eval_s230_sigma_r(mc_d["pz0_4st"], mc_d["theta_4st"], mc_d["ndof_4st"], mc_d["chi2_ndf_4st"], mc_d["in_st0_4st"], fit_3st)
            m4_ok = np.isfinite(dr4) & np.isfinite(pred4_from_3) & (pred4_from_3 > 1.0e-4)
            s4_cal = 1.0
            if int(np.count_nonzero(m4_ok)) >= 20:
                pl4 = dr4[m4_ok] / pred4_from_3[m4_ok]
                iqr4 = float((np.percentile(pl4, 75) - np.percentile(pl4, 25)) / 1.349)
                if math.isfinite(iqr4) and iqr4 > 0.1:
                    s4_cal = float(np.clip(iqr4, 0.5, 1.5))
            fit_4st = {
                **fit_3st, "status": "scaled_from_3st_lowE_mccov",
                "s_st0_in": float(fit_3st["s_st0_in"] * s4_cal), "s_st0_out": float(fit_3st["s_st0_out"] * s4_cal),
                "mc_cov_lowE_scale": s4_cal, "n_hi_e_mccov": n_hi_e_mc,
            }
        mc_cov_closure = {
            "has_mc_cov": True, "n_entries": n_mc, "n_hi_e_gt100": n_hi_e_mc,
            "n_spd_3st": int(np.count_nonzero(tr_mc3["spd_ok"])),
            "n_spd_4st": int(np.count_nonzero(tr_mc4["spd_ok"])),
            "xaod_3st_pull_iqr": float((np.percentile(p3_x, 75) - np.percentile(p3_x, 25)) / 1.349) if p3_x.size >= 10 else float("nan"),
            "xaod_4st_pull_iqr": float((np.percentile(p4_x, 75) - np.percentile(p4_x, 25)) / 1.349) if p4_x.size >= 10 else float("nan"),
        }

    ones_r = np.ones(len(r_d["run"]), dtype=np.float64)
    fit_xaod_orig = _fit_parametric_sigma_r(r_d["orig3st_pz0"], r_d["orig3st_theta"], r_d["orig3st_ndof"], r_d["orig3st_chi2_ndf"], r_d["orig3st_in_st0"], tr_orig["sr_z_max"], ones_r, is_residual=False)
    fit_xaod_4r16 = _fit_parametric_sigma_r(r_d["r4st_pz0"], r_d["r4st_theta"], r_d["r4st_ndof"], r_d["r4st_chi2_ndf"], r_d["r4st_in_st0"], tr_4r16["sr_z_max"], ones_r, is_residual=False)

    # Top-level keys locked 1:1 with WP3 #1357 (`sigma0_mm, a_p_mm_gev, a_theta_mm_per_mrad, n_ref, s_st0_in, s_st0_out`)
    sigma_model_json: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "sigma0_mm": fit_3st["sigma0_mm"], "a_p_mm_gev": fit_3st["a_p_mm_gev"],
        "a_theta_mm_per_mrad": fit_3st["a_theta_mm_per_mrad"], "n_ref": fit_3st["n_ref"],
        "s_st0_in": fit_3st["s_st0_in"], "s_st0_out": fit_3st["s_st0_out"],
        "formula": "s_st0 * sqrt(sigma0_mm^2 + (a_p_mm_gev/pz)^2 + (a_theta_mm_per_mrad*theta_mrad)^2) * sqrt(max(1, chi2_ndf)) * (n_ref / ndof)",
        "units": {"sigma_r": "mm", "pz": "GeV", "theta": "mrad", "ndof": "1"},
        "modes": {"3st": fit_3st, "4st": fit_4st, "xaod_orig3st": fit_xaod_orig, "xaod_4r16": fit_xaod_4r16},
        "validation": {"mcf_val_pull_iqr_3st": pull_iqr_3st, "mcf_val_pull_median_3st": pull_med_3st, "mc_cov_closure": mc_cov_closure},
    }

    pred_orig_mc = eval_s230_sigma_r(r_d["orig3st_pz0"], r_d["orig3st_theta"], r_d["orig3st_ndof"], r_d["orig3st_chi2_ndf"], r_d["orig3st_in_st0"], sigma_model_json, mode="3st")
    pred_orig_xaod = eval_s230_sigma_r(r_d["orig3st_pz0"], r_d["orig3st_theta"], r_d["orig3st_ndof"], r_d["orig3st_chi2_ndf"], r_d["orig3st_in_st0"], sigma_model_json, mode="xaod_orig3st")
    pred_4st_mc = eval_s230_sigma_r(r_d["r4st_pz0"], r_d["r4st_theta"], r_d["r4st_ndof"], r_d["r4st_chi2_ndf"], r_d["r4st_in_st0"], sigma_model_json, mode="4st")
    pred_4st_xaod = eval_s230_sigma_r(r_d["r4st_pz0"], r_d["r4st_theta"], r_d["r4st_ndof"], r_d["r4st_chi2_ndf"], r_d["r4st_in_st0"], sigma_model_json, mode="xaod_4r16")

    def _closure_block(sr_x: np.ndarray, sr_p_mc: np.ndarray, sr_p_x: np.ndarray) -> dict[str, Any]:
        ok = np.isfinite(sr_x) & (sr_x > 1.0e-4) & np.isfinite(sr_p_x) & np.isfinite(sr_p_mc)
        if int(np.count_nonzero(ok)) < 5:
            return {"n_valid": int(np.count_nonzero(ok)), "r2_vs_xaod_fit": float("nan"), "r2_vs_mc_fit": float("nan")}
        return {
            "n_valid": int(np.count_nonzero(ok)), "xaod_sigma_r_median_mm": float(np.median(sr_x[ok])),
            "xaod_sigma_r_p90_mm": float(np.percentile(sr_x[ok], 90)), "mc_pred_sigma_r_median_mm": float(np.median(sr_p_mc[ok])),
            "ratio_mc_over_xaod_median": float(np.median(sr_p_mc[ok] / sr_x[ok])),
            "r2_vs_xaod_fit": _r2_score(sr_x[ok], sr_p_x[ok]),
            "r2_log_vs_xaod_fit": _r2_score(np.log(sr_x[ok]), np.log(np.maximum(sr_p_x[ok], 1.0e-5))),
            "r2_vs_mc_fit": _r2_score(sr_x[ok], sr_p_mc[ok]),
        }

    sigma_model_json["validation"]["data_xaod_closure"] = {
        "orig3st": _closure_block(tr_orig["sr_z_max"], pred_orig_mc, pred_orig_xaod),
        "4r16": _closure_block(tr_4r16["sr_z_max"], pred_4st_mc, pred_4st_xaod),
    }
    model_path = cache_dir / "s230_sigma_r_model.json"
    _write_json(model_path, sigma_model_json)

    cal_rows = [{
        "run": int(r_d["run"][i]), "event_id": int(r_d["event_id"][i]), "region_tag": int(r_d["region_tag"][i]),
        "is_red30": int(r_d["is_red30"][i]), "orig_spd_ok": int(tr_orig["spd_ok"][i]), "r4st_spd_ok": int(tr_4r16["spd_ok"][i]),
        "orig_sr_vn_mm": float(tr_orig["sr_VetoNu"][i]), "orig_sr_ift_mm": float(tr_orig["sr_IFT"][i]),
        "orig_sr_s1_mm": float(tr_orig["sr_S1"][i]), "orig_sr_s2_mm": float(tr_orig["sr_S2"][i]),
        "orig_sr_s3_mm": float(tr_orig["sr_S3"][i]), "orig_sr_zmax_mm": float(tr_orig["sr_z_max"][i]),
        "orig_sx_zmax_mm": float(tr_orig["sx_zmax"][i]), "orig_sy_zmax_mm": float(tr_orig["sy_zmax"][i]),
        "orig_sr_param_mc_mm": float(pred_orig_mc[i]), "orig_sr_param_xaod_mm": float(pred_orig_xaod[i]),
        "r4st_sr_vn_mm": float(tr_4r16["sr_VetoNu"][i]), "r4st_sr_ift_mm": float(tr_4r16["sr_IFT"][i]),
        "r4st_sr_s0_mm": float(tr_4r16["sr_S0"][i]), "r4st_sr_s1_mm": float(tr_4r16["sr_S1"][i]),
        "r4st_sr_s2_mm": float(tr_4r16["sr_S2"][i]), "r4st_sr_s3_mm": float(tr_4r16["sr_S3"][i]),
        "r4st_sr_zmax_mm": float(tr_4r16["sr_z_max"][i]), "r4st_sr_param_mc_mm": float(pred_4st_mc[i]),
        "r4st_sr_param_xaod_mm": float(pred_4st_xaod[i]),
    } for i in range(len(r_d["run"]))]
    _write_tsv(out_p0 / "sigma_r_calibration.tsv", cal_rows, tuple(cal_rows[0].keys()) if cal_rows else ("run", "event_id"))
    return {
        "model_json_path": str(model_path), "rk4_jacobian_check": rk4_check, "sigma_r_model": sigma_model_json,
        "plot_payload": {
            "sr_orig_xaod": tr_orig["sr_z_max"], "sr_orig_pred": pred_orig_xaod,
            "sr_4st_xaod": tr_4r16["sr_z_max"], "sr_4st_pred": pred_4st_xaod,
            "mcf_val_pull": mcf_val_pull, "pull_iqr_3st": pull_iqr_3st,
        },
    }


def _render_p0_figures(fm_res: Mapping[str, Any], sr_res: Mapping[str, Any], out_p0: Path) -> list[str]:
    """Render 4 publication-quality 300-DPI P0 figures (lazy matplotlib Agg, MathText-clean)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})
    saved: list[str] = []
    fp = fm_res["plot_payload"]
    f_d, r_d, st_rmax, mig_code = fp["f_d"], fp["r_d"], fp["st_rmax"], fp["mig_code"]
    is_red, reg = (np.asarray(f_d["is_red30"], dtype=np.int32) == 1), np.asarray(f_d["region_tag"], dtype=np.int32)
    m107, m48 = is_red & (reg == 2), is_red & (reg == 1)

    # Fig 01: (x_max, y_max) by station-of-r_max + phi distribution & cos(2 phi)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.0), dpi=300)
    th_c = np.linspace(0.0, 2.0 * math.pi, 361)
    for rr, ls, col in ((95.0, ":", OI["gray"]), (100.0, "--", OI["black"]), (105.0, "-", OI["vermilion"])):
        axes[0].plot(rr * np.cos(th_c), rr * np.sin(th_c), ls=ls, color=col, lw=1.1, label=f"r = {rr:.0f} mm")
    axes[0].scatter(f_d["x_max"][m48], f_d["y_max"][m48], s=18, color=OI["gray"], alpha=0.55, label="95-100 mm (48)")
    for k, col in ((1, OI["blue"]), (2, OI["orange"]), (3, OI["vermilion"])):
        mk = m107 & (st_rmax == k)
        if np.any(mk):
            axes[0].scatter(f_d["x_max"][mk], f_d["y_max"][mk], s=28, color=col, edgecolor="white", lw=0.4, label=f"100-105 S{k} ({int(np.count_nonzero(mk))})")
    axes[0].set_aspect("equal")
    axes[0].set(xlim=(-115, 115), ylim=(-115, 115), xlabel="x at r_max [mm]", ylabel="y at r_max [mm]", title="107 [100,105) vs 48 [95,100) by Station of r_max")
    axes[0].legend(fontsize=7.8, loc="upper right", ncol=2)

    bins_p = np.linspace(-math.pi, math.pi, 13)
    ph107, ph48 = np.asarray(f_d["phi_rad"][m107], dtype=np.float64), np.asarray(f_d["phi_rad"][m48], dtype=np.float64)
    axes[1].hist(ph107[np.isfinite(ph107)], bins=bins_p, color=OI["blue"], alpha=0.55, edgecolor=OI["black"], label="100-105 mm (107)")
    axes[1].hist(ph48[np.isfinite(ph48)], bins=bins_p, histtype="step", color=OI["orange"], lw=2.0, label="95-100 mm (48)")
    rf107 = fm_res["taxonomy"].get("R_100_105", {}).get("rayleigh_fourier", {})
    zc2, c2v = float(rf107.get("z_cos2", float("nan"))), float(rf107.get("c2", 0.0))
    if math.isfinite(zc2) and ph107.size > 0:
        pg = np.linspace(-math.pi, math.pi, 200)
        axes[1].plot(pg, (float(ph107.size) / 12.0) * (1.0 + 2.0 * c2v * np.cos(2.0 * pg)), color=OI["vermilion"], lw=2.0, label=f"cos(2 phi) Z = {zc2:+.2f}")
    axes[1].set(xlabel="Azimuthal angle phi [rad]", ylabel="Events / (pi/6 rad)", title="Azimuthal Anisotropy and Halbach cos(2 phi) Test")
    axes[1].legend(fontsize=8.2)
    fig.tight_layout()
    p1 = out_p0 / "fig01_p0_107_xy_phi_stations.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    saved.append(str(p1))

    # Fig 02: Hypothesis decomposition + per-era rate per fb^-1
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8), dpi=300)
    cohorts, clbls = ("R_0_95_ctrl", "R_95_100", "R_100_105"), ("Ctrl [0,95)", "[95,100)", "[100,105)")
    xs, bot = np.arange(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    for hk, hcol, hlb in zip(HYP_CLASSES, (OI["blue"], OI["sky"], OI["orange"], OI["vermilion"]), ("W-vertex nu", "Pb-wall nu", "Grazing halo mu", "Combinatorial/shower")):
        vals = np.array([float(fm_res["taxonomy"].get(c, {}).get("hypothesis_fracs", {}).get(hk, 0.0)) * 100.0 for c in cohorts])
        axes[0].bar(xs, vals, bottom=bot, width=0.55, color=hcol, edgecolor="white", label=hlb)
        bot += vals
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(clbls)
    axes[0].set(ylabel="Cohort fraction [%]", ylim=(0, 108), title="Forensic Hypothesis Decomposition (red30)")
    axes[0].legend(fontsize=8.0, loc="upper right")

    eras, xe = ("2022", "2023", "2024_noCaloNu", "2024_CaloNu"), np.arange(4, dtype=np.float64)
    for cname, col, off, lbl in (("R_100_105", OI["vermilion"], -0.14, "[100,105) (107)"), ("R_95_100", OI["blue"], 0.14, "[95,100) (48)")):
        er_d = fm_res["taxonomy"].get(cname, {}).get("era_rates", {})
        axes[1].errorbar(xe + off, [float(er_d.get(e, {}).get("rate_per_fb", 0.0)) for e in eras], yerr=[float(er_d.get(e, {}).get("rate_err_per_fb", 0.0)) for e in eras], fmt="o-", color=col, capsize=3, lw=1.6, label=lbl)
    axes[1].set_xticks(xe)
    axes[1].set_xticklabels(["2022", "2023", "2024 noCN", "2024 CN"])
    axes[1].set(ylabel="Observed rate [events / fb^-1]", title="Unblinded 2022-24 Era Rate Stability")
    axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    p2 = out_p0 / "fig02_p0_107_taxonomy_eras.png"
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    saved.append(str(p2))

    # Fig 03: 7-State 4r16 Migration Matrix + r_max_orig vs r_max_4st scatter
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=300)
    mcols = (OI["blue"], OI["vermilion"], OI["orange"], OI["purple"], OI["gray"], OI["yellow"], OI["green"])
    mlbls = ("M1 <100", "M2 >=105", "M3 pz<=100", "M4 fail guard", "M5 fail qual", "M6 stay q-flip", "M7 survive same-q")
    bot = np.zeros(3, dtype=np.float64)
    for mk, mcol, mlb in zip(MIG_STATES, mcols, mlbls):
        vals = np.array([float(fm_res["migration_matrix"].get(c, {}).get("fracs", {}).get(mk, 0.0)) * 100.0 for c in cohorts])
        axes[0].bar(xs, vals, bottom=bot, width=0.55, color=mcol, edgecolor="white", label=mlb)
        bot += vals
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(clbls)
    axes[0].set(ylabel="4r16 migration fraction [%]", ylim=(0, 112), title="Real-Data 4r16 7-State Disjoint Migration Matrix")
    axes[0].legend(fontsize=7.3, ncol=2, loc="upper right")

    ro, r4 = np.asarray(r_d["orig3st_r_max"], dtype=np.float64), np.asarray(r_d["r4st_r_max"], dtype=np.float64)
    ok_sc = (np.asarray(r_d["is_red30"], dtype=np.int32) == 1) & np.isfinite(ro) & np.isfinite(r4)
    for k, (mcol, mlb) in enumerate(zip(mcols, mlbls)):
        mk = ok_sc & (mig_code == k)
        if np.any(mk):
            axes[1].scatter(ro[mk], r4[mk], s=24, color=mcol, edgecolor="white", lw=0.35, label=mlb)
    axes[1].plot([85, 118], [85, 118], "--", color=OI["black"], lw=1.0)
    for v in (100.0, 105.0):
        axes[1].axvline(v, color=OI["gray"], ls=":", lw=0.9)
        axes[1].axhline(v, color=OI["gray"], ls=":", lw=0.9)
    axes[1].set(xlim=(88, 108), ylim=(85, 120), xlabel="Orig 3ST r_max [mm]", ylabel="Retracked 4r16 r_max [mm]", title="Event-by-Event r_max Migration (Orig 3ST to 4r16)")
    axes[1].legend(fontsize=7.2, ncol=2, loc="upper left")
    fig.tight_layout()
    p3 = out_p0 / "fig03_p0_4r16_migration_matrix.png"
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    saved.append(str(p3))

    # Fig 04: Exact 5x5 xAOD sigma_r Closure & MC Residual Pull
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8), dpi=300)
    sp = sr_res["plot_payload"]
    for sx, sy, col, lbl in ((sp["sr_orig_xaod"], sp["sr_orig_pred"], OI["blue"], "Orig 3ST"), (sp["sr_4st_xaod"], sp["sr_4st_pred"], OI["vermilion"], "4r16 4ST-KF")):
        ok = np.isfinite(sx) & np.isfinite(sy) & (sx > 0.0) & (sy > 0.0)
        if np.any(ok):
            axes[0].scatter(sx[ok], sy[ok], s=20, alpha=0.7, color=col, label=f"{lbl} (n={int(np.count_nonzero(ok))})")
    axes[0].plot([0.05, 5.0], [0.05, 5.0], "--", color=OI["black"], lw=1.1, label="y = x")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set(xlim=(0.05, 5.0), ylim=(0.05, 5.0), xlabel="xAOD RK4 sigma_r at z_max [mm]", ylabel="Parametric sigma_r_hat [mm]", title="Exact 5x5 xAOD Transport vs Parametric sigma_r Closure")
    axes[0].legend(fontsize=8.2)

    pv = np.asarray(sp["mcf_val_pull"], dtype=np.float64)
    pv = pv[np.isfinite(pv) & (np.abs(pv) <= 6.0)]
    if pv.size > 0:
        axes[1].hist(pv, bins=60, range=(-5.0, 5.0), density=True, color=OI["sky"], alpha=0.65, edgecolor=OI["blue"], label="MC val pull")
        xg = np.linspace(-5.0, 5.0, 200)
        axes[1].plot(xg, scipy_norm.pdf(xg), color=OI["vermilion"], lw=2.0, label="Unit Gaussian N(0,1)")
        iqr_v = float(sp.get("pull_iqr_3st", float("nan")))
        if math.isfinite(iqr_v):
            axes[1].text(0.05, 0.88, f"IQR / 1.349 = {iqr_v:.3f}", transform=axes[1].transAxes, fontsize=9.0, bbox={"facecolor": "white", "alpha": 0.85})
    axes[1].set(xlabel="Normalized residual (r_max - r_true) / sigma_r_hat", ylabel="Probability density", title="MC Hold-Out Radial Pull Calibration")
    axes[1].legend(fontsize=8.2)
    fig.tight_layout()
    p4 = out_p0 / "fig04_p0_sigma_r_closure.png"
    fig.savefig(p4, dpi=300)
    plt.close(fig)
    saved.append(str(p4))
    return saved


def stage_p0(args: argparse.Namespace) -> dict[str, Any]:
    """Run Stage 230 P0: 107 forensics, 4r16 7-state migration, exact 5x5 RK4 sigma_r closure."""
    t0 = time.perf_counter()
    cdir = Path(args.cache_dir)
    staged_npz = Path(args.staged_npz) if args.staged_npz else (cdir / "s230_wp2_staged.npz")
    out_p0 = Path(args.out_p0)
    out_p0.mkdir(parents=True, exist_ok=True)
    if not staged_npz.is_file():
        raise FileNotFoundError(f"Missing staged NPZ from --stage extract: {staged_npz}")
    with np.load(staged_npz, allow_pickle=False) as z:
        st = {k: z[k] for k in z.files}
    if int(st.get("has_forensics", 0)) != 1 or int(st.get("has_retrack", 0)) != 1:
        raise RuntimeError("Stage P0 requires `has_forensics==1` and `has_retrack==1` in staged NPZ!")

    guard4 = _load_s229_shell_guard(Path(args.s229_p1_summary))
    fm_res = _run_p0_forensics_and_migration(st, guard4, out_p0)
    sr_res = _run_p0_sigma_r_transport_and_closure(st, cdir, out_p0)
    figs = _render_p0_figures(fm_res, sr_res, out_p0)
    wall_s = time.perf_counter() - t0
    summary = {
        "tool": "s230_p0_data107_forensics", "schema_version": SCHEMA_VERSION, "wall_s": round(wall_s, 3),
        "blinding_leaked_data_2526": 0, "max_run_forensics": int(np.max(st["for__run"])), "max_run_retrack": int(np.max(st["ret__run"])),
        "inputs": {"staged_npz": str(staged_npz), "has_mc_cov": int(st.get("has_mc_cov", 0)), "has_mc_fake": int(st.get("has_mc_fake", 0)), "has_bfield": int(st.get("has_bfield", 0))},
        "forensic_taxonomy": fm_res["taxonomy"], "retrack_4r16_migration": fm_res["migration_matrix"],
        "orig3st_vs_phys_parity": fm_res["orig3st_vs_phys_parity"], "shell_guard_used": fm_res["shell_guard_used"],
        "sigma_r_rk4_and_closure": {"model_json_path": sr_res["model_json_path"], "rk4_jacobian_check": sr_res["rk4_jacobian_check"], "sigma_r_model": sr_res["sigma_r_model"]},
        "figures": figs,
    }
    _write_json(out_p0 / "summary.json", summary)
    gc.collect()
    print(f"[s230_wp2 p0] Done in {wall_s:.2f} s; out={out_p0}; model={sr_res['model_json_path']}")
    return summary


# ---------------------------------------------------------------------------
# 7. Stage P1a — Disjoint W1 3D Penalized B-Spline + Fourier Poisson GLM Flux
# ---------------------------------------------------------------------------

def _get_era_lumi_map() -> dict[str, float]:
    from s227_unified_bkg_engine import RUN22_24_GEOM_LUMI_FB
    from s228_p1_epsreco_and_vr_closure import RUN25_26_FASERNU_FB

    return {
        "2022_2023": float(RUN22_24_GEOM_LUMI_FB["2022_2023"]),
        "2024_noCaloNu": float(RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"]),
        "2024_CaloNu": float(RUN22_24_GEOM_LUMI_FB["2024_CaloNu"]),
        "2025_2026": float(RUN25_26_FASERNU_FB),
        "2025": float(RUN25_26_FASERNU_FB) * LUMI_2025_FRAC_OF_2526,
    }


def _period_id_to_era_masks(per: np.ndarray) -> dict[str, np.ndarray]:
    from s227_unified_bkg_engine import (
        PERIOD_2022, PERIOD_2023, PERIOD_2024_CALO, PERIOD_2024_POST,
        PERIOD_2024_PRE, PERIOD_2025_P13, PERIOD_2025_P14, PERIOD_2026,
    )

    p = np.asarray(per, dtype=np.int32)
    return {
        "2022_2023": (p == PERIOD_2022) | (p == PERIOD_2023),
        "2024_noCaloNu": (p == PERIOD_2024_PRE) | (p == PERIOD_2024_POST),
        "2024_CaloNu": (p == PERIOD_2024_CALO),
        "2025_2026": (p == PERIOD_2025_P13) | (p == PERIOD_2025_P14) | (p == PERIOD_2026),
        "2025": (p == PERIOD_2025_P13) | (p == PERIOD_2025_P14),
    }


def _load_vetogm_offsets(calib: Mapping[str, Any] | None, tsv_path: Path) -> dict[int, dict[str, Any]]:
    from s227_unified_bkg_engine import extract_vetogm_offsets_map

    out: dict[int, dict[str, Any]] = {}
    if tsv_path.is_file():
        with tsv_path.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                try:
                    rn = int(row["run"])
                except (KeyError, ValueError):
                    continue
                v0, v1 = row.get("gm0_valid", "").lower() == "true", row.get("gm1_valid", "").lower() == "true"
                t0 = float(row["gm0_t0_ns"]) if (v0 and row.get("gm0_t0_ns", "")) else float("nan")
                t1 = float(row["gm1_t0_ns"]) if (v1 and row.get("gm1_t0_ns", "")) else float("nan")
                out[rn] = {"gm0_t0_ns": t0, "gm1_t0_ns": t1, "valid": v0 or v1}
    return out if out else (dict(extract_vetogm_offsets_map(calib)) if calib is not None else {})


def _build_flux3d_ltge1_and_cuts(st: Mapping[str, np.ndarray], meta: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """
    Build seam-free Geant4 3ST reconstruction efficiency `eps_ltge1[2 (0:mu-,1:mu+), 14 r, 8 pz, 6 th]`
    strictly from `c4d[8] / c4d[0]` (`ltge1_all / all`, ZERO `P3_reco_oct` single-z wafer seam cuts!)
    and `eps_cuts_14[14]` from `qual_scint_num_r / qual_scint_den_r`.
    """
    all_mu = [g for g in ("pg_100047_48", "pg_100049_50", "pg_100084_85", "pg_100116_17", "pg_100120", "pg_100123", "pg_100124", "fluka_210012", "fluka_210013", "fluka_210017")
              if g in set(meta.get("mc_sample_groups", []))]
    c4d = None
    for g in all_mu:
        if f"eps4d__{g}" in st:
            a = np.asarray(st[f"eps4d__{g}"], dtype=np.float64)
            c4d = a.copy() if c4d is None else (c4d + a)

    if "qual_scint_den_r" in st and "qual_scint_num_r" in st and float(np.sum(st["qual_scint_den_r"])) > 0.0:
        qd = np.asarray(st["qual_scint_den_r"], dtype=np.float64)
        eps_cuts_14 = np.clip((np.minimum(np.asarray(st["qual_scint_num_r"], dtype=np.float64), qd) + 22.0) / (qd + 25.0), 0.45, 0.99)
    else:
        eps_cuts_14 = np.full(14, 0.94, dtype=np.float64)

    eps_ltge1 = np.full((2, 14, 8, 6), 0.95, dtype=np.float64)
    if c4d is not None:
        # c4d shape = (9 stages, 2 charges [0:mu+, 1:mu-], 14 r, 8 pz, 6 th); stage 0=all, stage 8=ltge1_all
        den4 = np.maximum(c4d[0], 0.0)
        num4 = np.minimum(np.maximum(c4d[8], 0.0), den4)
        for q_src, q_dst in ((1, 0), (0, 1)):
            d_r = np.sum(den4[q_src], axis=(1, 2))
            n_r = np.sum(num4[q_src], axis=(1, 2))
            e_r = (n_r + 12.0 * 0.95) / (d_r + 12.0)
            d_rp = np.sum(den4[q_src], axis=2)
            n_rp = np.sum(num4[q_src], axis=2)
            e_rp = (n_rp + 15.0 * e_r[:, None]) / (d_rp + 15.0)
            eps_ltge1[q_dst] = np.clip((num4[q_src] + 15.0 * e_rp[:, :, None]) / (den4[q_src] + 15.0), 0.20, 0.995)
    return eps_ltge1, eps_cuts_14


def _collect_disjoint_w1_3d(
    soa_dir: Path, calib: Mapping[str, Any] | None, vg_off: Mapping[int, Mapping[str, Any]]
) -> dict[str, Any]:
    """Stream `data_vault` + disjoint `data_wide` + `data_vetogm` in 4M-row chunks under `Stage227AtlasBlindingGuard`."""
    from s227_unified_bkg_engine import (
        FLAG_BLIND_L2, FLAG_BLIND_L3, FLAG_BLIND_L4, FLAG_BLINDED_NOPS23, FLAG_DEAD_VN_HV,
        FLAG_HAS_RED, FLAG_IS_MC, FLAG_IS_W1_PROMPT2H, FLAG_PASS_DOWN_SCINT_NOM, FLAG_VETOGM_ACTIVE,
        Stage227AtlasBlindingGuard, load_s227_soa,
    )

    soa = load_s227_soa(soa_dir, streams=("data_vault", "data_wide", "data_vetogm"), calib=calib, vetogm_offsets=vg_off, enforce_blinding=True)
    leaked = int(soa.get("manifest", {}).get("blinding_leaked_data", -1))
    if leaked != 0:
        raise RuntimeError(f"BLINDING VIOLATION in p1a_flux manifest: blinding_leaked_data={leaked}")

    guard_audit: dict[str, Any] = {}
    for dkey in ("data_vault", "data_wide", "data_vetogm"):
        ds = soa.get(dkey)
        if not ds or len(ds.get("pz0_gev", ())) == 0:
            guard_audit[dkey] = {"n_checked": 0, "blinding_leaked_data": 0}
            continue
        n_tot, n_lk, g_ver = int(len(ds["pz0_gev"])), 0, ""
        for i0 in range(0, n_tot, STREAM_CHUNK_ROWS):
            i1 = min(n_tot, i0 + STREAM_CHUNK_ROWS)
            rep = Stage227AtlasBlindingGuard.evaluate(
                {ck: cv[i0:i1] for ck, cv in ds.items()}, vetogm_offsets=vg_off,
                is_vault_stream=(dkey == "data_vault"), abort_on_leak=True, return_masks=False, label=f"s230_p1a:{dkey}[{i0}:{i1}]",
            )
            n_lk += int(rep["blinding_leaked_data"])
            g_ver = str(rep["blinding_guard_version"])
        leaked += n_lk
        guard_audit[dkey] = {"n_checked": n_tot, "blinding_leaked_data": n_lk, "guard_version": g_ver}
    if leaked != 0:
        raise RuntimeError(f"BLINDING VIOLATION in p1a_flux: blinding_leaked_data_2526={leaked}")

    forbid_bits = np.uint32(FLAG_BLIND_L2 | FLAG_BLIND_L3 | FLAG_BLIND_L4 | FLAG_BLINDED_NOPS23 | FLAG_DEAD_VN_HV | FLAG_IS_MC)
    n_e, n_r, n_p = int(FLUX3D_E_EDGES.size - 1), int(FLUX3D_R_EDGES.size - 1), int(FLUX3D_PHI_EDGES.size - 1)
    w_3d = {s: {er: np.zeros((2, 2, n_e, n_r, n_p), dtype=np.float64) for er in FLUX_ERAS} for s in ("vault", "wide")}
    w2_3d = {s: {er: np.zeros((2, 2, n_e, n_r, n_p), dtype=np.float64) for er in FLUX_ERAS} for s in ("vault", "wide")}
    n_dc_dropped = 0
    stream_rows = {"data_vault": 0, "data_wide": 0, "data_vetogm": 0}
    selected_rows = {"data_vault": 0, "data_wide": 0, "data_vetogm": 0}

    for skey, sname, vgm_mode in (("vault", "data_vault", "any"), ("wide", "data_wide", "inactive"), ("wide", "data_vetogm", "active")):
        st = soa.get(sname)
        if not st or len(st.get("pz0_gev", ())) == 0:
            continue
        n_tot = int(len(st["pz0_gev"]))
        stream_rows[sname] = n_tot
        has_red_cols, has_sc_cols, has_ev_id = ("q0_red" in st and "q1_red" in st), ("v20_q" in st and "ps0_q" in st), ("event_id" in st)

        for lo in range(0, n_tot, STREAM_CHUNK_ROWS):
            hi = min(n_tot, lo + STREAM_CHUNK_ROWS)
            fl, dc = np.asarray(st["flags_s227"][lo:hi], dtype=np.uint32), np.asarray(st["dist_coll"][lo:hi], dtype=np.int32)
            bad_dc = np.abs(dc) >= MAX_DIST_COLL
            n_dc_dropped += int(np.count_nonzero(bad_dc))
            q0r, q1r = np.asarray(st["q0_raw"][lo:hi], dtype=np.float64), np.asarray(st["q1_raw"][lo:hi], dtype=np.float64)
            vn_not_quiet = np.isfinite(q0r) & (q0r >= 30.0) & np.isfinite(q1r) & (q1r >= 30.0)
            if has_red_cols:
                has_red = (fl & np.uint32(FLAG_HAS_RED)) != 0
                q0d, q1d = np.asarray(st["q0_red"][lo:hi], dtype=np.float64), np.asarray(st["q1_red"][lo:hi], dtype=np.float64)
                vn_not_quiet &= (~has_red) | (np.isfinite(q0d) & (q0d >= 30.0) & np.isfinite(q1d) & (q1d >= 30.0))

            m_vgm = ((fl & np.uint32(FLAG_VETOGM_ACTIVE)) == 0) if vgm_mode == "inactive" else (((fl & np.uint32(FLAG_VETOGM_ACTIVE)) != 0) if vgm_mode == "active" else np.ones(hi - lo, dtype=bool))
            # Strictly disjoint W1 prompt 2-hit bore core (NO `reg != REG_KIN_SR` under FLAG_IS_W1_PROMPT2H != 0!)
            m_base = (~bad_dc) & (dc == 0) & m_vgm & vn_not_quiet & ((fl & forbid_bits) == 0) & ((fl & np.uint32(FLAG_IS_W1_PROMPT2H)) != 0)
            if not np.any(m_base):
                continue
            idx = np.flatnonzero(m_base) + lo
            pz, th = np.asarray(st["pz0_gev"][idx], dtype=np.float64), np.asarray(st["theta_mrad"][idx], dtype=np.float64)
            xv, yv = np.asarray(st["x_vn"][idx], dtype=np.float64), np.asarray(st["y_vn"][idx], dtype=np.float64)
            rv, rm = np.hypot(xv, yv), np.asarray(st["r_max"][idx], dtype=np.float64)
            nl, nd, c2, qv = np.asarray(st["n_layers"][idx], dtype=np.int32), np.asarray(st["ndof"][idx], dtype=np.float64), np.asarray(st["chi2_ndf"][idx], dtype=np.float64), np.asarray(st["charge"][idx], dtype=np.int32)
            sc_ok = _compute_mip_down_scint_mask(st["v20_q"][idx], st["v21_q"][idx], st["tim_q_match"][idx], st["ps0_q"][idx], st["ps1_q"][idx]) if has_sc_cols else ((np.asarray(st["flags_s227"][idx], dtype=np.uint32) & np.uint32(FLAG_PASS_DOWN_SCINT_NOM)) != 0)
            w_raw = np.asarray(st["weight"][idx], dtype=np.float64) if "weight" in st else np.ones(idx.size, dtype=np.float64)
            sel = (
                sc_ok & (nl >= 7) & np.isfinite(nd) & (nd >= 9.0) & np.isfinite(c2) & (c2 < 15.0) & (qv != 0)
                & np.isfinite(pz) & (pz >= FLUX3D_E_MIN_GEV) & (pz <= FLUX3D_E_MAX_GEV)
                & np.isfinite(th) & (th >= 0.0) & (th < FLUX3D_CORE_TH_MAX_MRAD)
                & np.isfinite(rv) & (rv >= 0.0) & (rv < FLUX3D_CORE_R_MAX_MM)
                & np.isfinite(rm) & (rm >= 0.0) & (rm < FLUX3D_CORE_RMAX_CUT_MM)
                & np.isfinite(w_raw) & (w_raw > 0.0)
            )
            if not np.any(sel):
                continue
            selected_rows[sname] += int(np.count_nonzero(sel))
            idx_s = idx[sel]
            iq_s = (qv[sel] > 0).astype(np.int32)
            ww_s = w_raw[sel]
            fold_s = (np.asarray(st["event_id"][idx_s], dtype=np.int64) & 1).astype(np.int32) if has_ev_id else (idx_s & 1).astype(np.int32)
            ie_s = np.clip(np.searchsorted(FLUX3D_E_EDGES, pz[sel], side="right") - 1, 0, n_e - 1)
            ir_s = np.clip(np.searchsorted(FLUX3D_R_EDGES, rv[sel], side="right") - 1, 0, n_r - 1)
            ip_s = np.clip(np.searchsorted(FLUX3D_PHI_EDGES, np.arctan2(yv[sel], xv[sel]), side="right") - 1, 0, n_p - 1)
            for er, em in _period_id_to_era_masks(st["period_id"][idx_s]).items():
                if not np.any(em):
                    continue
                np.add.at(w_3d[skey][er], (fold_s[em], iq_s[em], ie_s[em], ir_s[em], ip_s[em]), ww_s[em])
                np.add.at(w2_3d[skey][er], (fold_s[em], iq_s[em], ie_s[em], ir_s[em], ip_s[em]), ww_s[em] ** 2)

    if stream_rows["data_vault"] > 0:
        for er_req in ("2022_2023", "2024_noCaloNu", "2024_CaloNu"):
            if float(np.sum(w_3d["vault"][er_req])) <= 0.0:
                raise RuntimeError(f"W1 sanity assertion FAILED: vault_w[{er_req}] == 0 with non-empty data_vault!")

    return {
        "blinding_leaked_data_2526": leaked, "blinding_audit": guard_audit, "n_dist_coll_dropped": n_dc_dropped,
        "stream_rows": stream_rows, "selected_rows": selected_rows,
        "vault_w": w_3d["vault"], "vault_w2": w2_3d["vault"],
        "wide_w": w_3d["wide"], "wide_w2": w2_3d["wide"],
    }


def _sample_core_importance_rays(n_sub: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Draw 5D Latin-Hypercube stratified importance-sampled rays across all `(nE=16, nR=7, nPhi=18)` bore-core
    cells (`r < 95 mm, theta < 25 mrad, E in [25, 2000] GeV`) using a 50/50 stratified mixture of
    energy-matched truncated Rayleigh + uniform disk in `(sx, sy)` so cell RMS < 1.0% across ALL `E`.
    Returns `(xf, yf, sxf, syf, ef, dvf)` each of length `nE * nR * nPhi * n_sub`.
    """
    if n_sub < 2 or (n_sub % 2) != 0:
        raise ValueError(f"n_sub must be an even integer >= 2; got {n_sub}")
    n_e, n_r, n_p = int(FLUX3D_E_EDGES.size - 1), int(FLUX3D_R_EDGES.size - 1), int(FLUX3D_PHI_EDGES.size - 1)
    n_half = n_sub // 2
    rng = np.random.default_rng(seed)

    def _lhs_half() -> np.ndarray:
        perm = np.argsort(rng.random((n_e, n_r, n_p, n_half)), axis=3)
        return (perm + rng.random((n_e, n_r, n_p, n_half))) / float(n_half)

    # Independent 5D Latin-Hypercube stratification in BOTH mixture halves (Rayleigh + uniform disk)
    u_e = np.concatenate([_lhs_half(), _lhs_half()], axis=3)
    u_r = np.concatenate([_lhs_half(), _lhs_half()], axis=3)
    u_p = np.concatenate([_lhs_half(), _lhs_half()], axis=3)
    u_sp = np.concatenate([_lhs_half(), _lhs_half()], axis=3)
    k_strat = np.arange(n_half, dtype=np.float64)[None, None, None, :]
    u_g = (k_strat + rng.random((n_e, n_r, n_p, n_half))) / float(n_half)
    u_u = (k_strat + rng.random((n_e, n_r, n_p, n_half))) / float(n_half)

    log_e_lo = np.log(FLUX3D_E_EDGES[:-1])[:, None, None, None]
    dlog_e = np.diff(np.log(FLUX3D_E_EDGES))[:, None, None, None]
    e_s = np.exp(log_e_lo + u_e * dlog_e)

    r2_lo = (FLUX3D_R_EDGES[:-1] ** 2)[None, :, None, None]
    dr2 = np.diff(FLUX3D_R_EDGES ** 2)[None, :, None, None]
    r_s = np.sqrt(r2_lo + u_r * dr2)

    p_lo = FLUX3D_PHI_EDGES[:-1][None, None, :, None]
    dp = np.diff(FLUX3D_PHI_EDGES)[None, None, :, None]
    ph_s = p_lo + u_p * dp

    s_max = math.tan(FLUX3D_CORE_TH_MAX_MRAD * 1.0e-3)
    s_max2 = s_max * s_max
    sig_s = np.clip(np.hypot(0.0040, 0.55 / e_s), 0.0038, 0.020)
    z_tr = -np.expm1(-0.5 * s_max2 / (sig_s * sig_s))

    sr_g = sig_s[:, :, :, :n_half] * np.sqrt(np.maximum(-2.0 * np.log(np.maximum(1.0 - u_g * z_tr[:, :, :, :n_half], 1.0e-15)), 0.0))
    sr_u = s_max * np.sqrt(u_u)
    sr_s = np.minimum(np.concatenate([sr_g, sr_u], axis=3), s_max)
    sph_s = -math.pi + 2.0 * math.pi * u_sp

    q_g = np.exp(-0.5 * (sr_s * sr_s) / (sig_s * sig_s)) / (2.0 * math.pi * sig_s * sig_s * np.maximum(z_tr, 1.0e-15))
    q_u = 1.0 / (math.pi * s_max2)
    q_mix = 0.5 * q_g + 0.5 * q_u
    dv = (0.5 * dr2 * dp) * (1.0 / q_mix) * (dlog_e * e_s) / float(n_sub)

    return (
        (r_s * np.cos(ph_s)).ravel(), (r_s * np.sin(ph_s)).ravel(),
        (sr_s * np.cos(sph_s)).ravel(), (sr_s * np.sin(sph_s)).ravel(),
        e_s.ravel(), dv.ravel(),
    )


def _compute_s227_core_base_and_det_rates(
    calib: Mapping[str, Any], eps_ltge1: np.ndarray, eps_cuts_14: np.ndarray, n_sub_half: int = 512, k_anti: int = 8
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """
    2-replicate 5D LHS importance-sampled deterministic MC (`2 x n_sub_half = 1024` rays/cell) with
    `k_anti = 8` (`4` `+/-z` antithetic pairs) Highland MCS draws per ray, computing:
      1) `base_rate[er]` (`2, 16, 7, 18`): exact incident `_eval_calibrated_era_flux` rate [`events/fb^-1`]
         inside `(r_vn < 95 mm, theta < 25 mrad, E in [25, 2000] GeV)`.
      2) `exp_det_rate[er]` (`2, 16, 7, 18`): exact forward-transported detected W1 bore rate [`events/fb^-1`]
         propagating each ray from VetoNu (`z=-3112`) through era target material (`FASERnu` `231.32 X0, dE=1.93 GeV`
         vs `2024_CaloNu` `140.31 X0, dE=1.29 GeV`) + Veto Pb (`17.82 X0, dE=0.17 GeV`) + `D0/D1/D2` bore dipole
         (`B_x=-0.5689 T`) to `S1/S2/S3`, applying the exact W1 bore cut (`r_max < 100 mm & theta_S1 < 25 mrad`)
         and seam-free Geant4 `eps_ltge1(q, r_max, E_post, theta_S1) * eps_cuts_14(r_max)`.
      3) `eps_core_eff[er] = exp_det_rate[er] / base_rate[er]`.
      4) `rel_var_mc[er]` (`2, 16, 7`): exact unbiased ring-averaged relative MC variance of `exp_det_rate[er]`
         from the two independent LHS half-replicates (`mean_phi(0.25*(det_A - det_B)^2 / det_mean^2)`).
    """
    from s228_p1_epsreco_and_vr_closure import _eval_calibrated_era_flux

    if k_anti < 2 or (k_anti % 2) != 0:
        raise ValueError(f"k_anti must be an even integer >= 2; got {k_anti}")
    n_pairs = k_anti // 2
    n_e, n_r, n_p = int(FLUX3D_E_EDGES.size - 1), int(FLUX3D_R_EDGES.size - 1), int(FLUX3D_PHI_EDGES.size - 1)
    inv_s12 = 1.0 / math.sqrt(12.0)

    # Exact FASER geometry constants (synced with s227_mfmc_geom_muon.py & s228_p1_epsreco_and_vr_closure.py)
    dz_vn_tgt, l_tgt = (-3026.535 - (-3112.0)), 1041.71
    dz_tgt_pb, l_pb = (-1744.65 - (-1984.825)), 100.0
    dz_pb_d0 = -1565.3 - (-1644.65)
    l_d0, dz_d0_s1 = 1500.0, (47.4 - (-65.3))
    dz_s1_d1, l_d1, dz_d1_s2 = (137.4 - 47.4), 1000.0, (1237.4 - 1137.4)
    dz_s2_d2, l_d2, dz_d2_s3 = (1337.4 - 1237.4), 1000.0, (2427.4 - 2337.4)
    bx_bore = -0.5689
    x0_pb, de_pb = 100.0 / 5.612, 0.17
    f_pb = math.sqrt(x0_pb) * (1.0 + 0.038 * math.log(x0_pb))
    mat_by_key = {
        "fasernu": (231.32125824616667, 0.00185 * l_tgt),
        "calonu": (40.0 / 17.57 + 400.0 / 3.50 + 20.0 / 88.97 + 132.0 / 5.612, 0.00124 * l_tgt),
    }

    base_reps: list[dict[str, np.ndarray]] = [{}, {}]
    det_reps: list[dict[str, np.ndarray]] = [{}, {}]

    for rep in (0, 1):
        xf, yf, sxf, syf, ef, dvf = _sample_core_importance_rays(n_sub=n_sub_half, seed=230510 + rep)
        n_tot = int(ef.size)
        rng_m = np.random.default_rng(230520 + rep)

        x_tf = xf + sxf * dz_vn_tgt
        y_tf = yf + syf * dz_vn_tgt
        x_tm, y_tm = x_tf + 0.5 * l_tgt * sxf, y_tf + 0.5 * l_tgt * syf
        in_t = (x_tm >= -115.0) & (x_tm <= 135.0) & (y_tm >= -171.0) & (y_tm <= 129.0)

        # Average det_weight over `k_anti` (`n_pairs` +/-z antithetic Highland MCS draws) per (material, charge)
        det_weight_cache: dict[tuple[str, int], np.ndarray] = {
            (mk, iq): np.zeros(n_tot, dtype=np.float64) for mk in mat_by_key for iq in (0, 1)
        }
        for _ in range(n_pairs):
            zt_x1, zt_x2 = rng_m.standard_normal(n_tot), rng_m.standard_normal(n_tot)
            zt_y1, zt_y2 = rng_m.standard_normal(n_tot), rng_m.standard_normal(n_tot)
            zp_x1, zp_x2 = rng_m.standard_normal(n_tot), rng_m.standard_normal(n_tot)
            zp_y1, zp_y2 = rng_m.standard_normal(n_tot), rng_m.standard_normal(n_tot)
            dp_tx_u = zt_x1 * inv_s12 + 0.5 * zt_x2
            dp_ty_u = zt_y1 * inv_s12 + 0.5 * zt_y2
            dp_px_u = zp_x1 * inv_s12 + 0.5 * zp_x2
            dp_py_u = zp_y1 * inv_s12 + 0.5 * zp_y2

            for mkey, (x0_t, de_t) in mat_by_key.items():
                f_t = math.sqrt(x0_t) * (1.0 + 0.038 * math.log(x0_t))
                e_mid_t = np.maximum(ef - 0.5 * de_t, 5.0)
                th0_t = np.where(in_t, (0.0136 / e_mid_t) * f_t, 0.0)
                e_te = np.where(in_t, np.maximum(ef - de_t, 5.0), ef)
                e_mid_p = np.maximum(e_te - 0.5 * de_pb, 5.0)
                th0_p_base = (0.0136 / e_mid_p) * f_pb

                for sgn in (1.0, -1.0):
                    x_te = x_tf + sxf * l_tgt + (sgn * l_tgt) * dp_tx_u * th0_t
                    y_te = y_tf + syf * l_tgt + (sgn * l_tgt) * dp_ty_u * th0_t
                    sx_te = sxf + sgn * zt_x2 * th0_t
                    sy_te = syf + sgn * zt_y2 * th0_t

                    x_pf, y_pf = x_te + sx_te * dz_tgt_pb, y_te + sy_te * dz_tgt_pb
                    x_pm, y_pm = x_pf + 0.5 * l_pb * sx_te, y_pf + 0.5 * l_pb * sy_te
                    in_p = (x_pm >= -200.0) & (x_pm <= 200.0) & (y_pm >= -175.0) & (y_pm <= 175.0)
                    th0_p = np.where(in_p, th0_p_base, 0.0)
                    x_pe = x_pf + sx_te * l_pb + (sgn * l_pb) * dp_px_u * th0_p
                    y_pe = y_pf + sy_te * l_pb + (sgn * l_pb) * dp_py_u * th0_p
                    sx_pe = sx_te + sgn * zp_x2 * th0_p
                    sy_pe = sy_te + sgn * zp_y2 * th0_p
                    e_post = np.where(in_p, np.maximum(e_te - de_pb, 5.0), e_te)

                    x_d0, y_d0 = x_pe + sx_pe * dz_pb_d0, y_pe + sy_pe * dz_pb_d0
                    # x-motion is independent of charge q (pure Bx dipole)!
                    x_s1 = x_d0 + sx_pe * (l_d0 + dz_d0_s1)
                    x_s2 = x_s1 + sx_pe * (dz_s1_d1 + l_d1 + dz_d1_s2)
                    x_s3 = x_s2 + sx_pe * (dz_s2_d2 + l_d2 + dz_d2_s3)
                    ip4 = np.clip(np.searchsorted(EPS4_PZ_EDGES, e_post, side="right") - 1, 0, 7)

                    for iq, qv in ((0, -1.0), (1, 1.0)):
                        # Exact right-handed Lorentz constant-Bx bore step: dsy/dz = +q * C_BEND * Bx / E
                        k_b = qv * C_BEND_GEV_PER_T_MM * bx_bore / e_post
                        y_d0e = y_d0 + sy_pe * l_d0 + 0.5 * k_b * (l_d0 * l_d0)
                        sy_s1 = sy_pe + k_b * l_d0
                        y_s1 = y_d0e + sy_s1 * dz_d0_s1
                        y_d1 = y_s1 + sy_s1 * dz_s1_d1
                        y_d1e = y_d1 + sy_s1 * l_d1 + 0.5 * k_b * (l_d1 * l_d1)
                        sy_s2 = sy_s1 + k_b * l_d1
                        y_s2 = y_d1e + sy_s2 * dz_d1_s2
                        y_d2 = y_s2 + sy_s2 * dz_s2_d2
                        y_d2e = y_d2 + sy_s2 * l_d2 + 0.5 * k_b * (l_d2 * l_d2)
                        sy_s3 = sy_s2 + k_b * l_d2
                        y_s3 = y_d2e + sy_s3 * dz_d2_s3

                        rmax_ray = np.maximum(np.maximum(np.hypot(x_s1, y_s1), np.hypot(x_s2, y_s2)), np.hypot(x_s3, y_s3))
                        th_s1_mrad = 1000.0 * np.arctan(np.hypot(sx_pe, sy_s1))
                        pass_bore = (rmax_ray < FLUX3D_CORE_RMAX_CUT_MM) & (th_s1_mrad < FLUX3D_CORE_TH_MAX_MRAD)

                        ir4 = np.clip(np.searchsorted(EPS4_R_EDGES, rmax_ray, side="right") - 1, 0, 13)
                        it4 = np.clip(np.searchsorted(EPS4_TH_EDGES, th_s1_mrad, side="right") - 1, 0, 5)
                        eps_ray = eps_ltge1[iq, ir4, ip4, it4] * eps_cuts_14[ir4]
                        det_weight_cache[(mkey, iq)] += np.where(pass_bore, eps_ray, 0.0)

        inv_k = 1.0 / float(k_anti)
        for k_c in det_weight_cache:
            det_weight_cache[k_c] *= inv_k

        # Evaluate `_eval_calibrated_era_flux` ONCE per (era, charge, replicate)
        for er in FLUX_ERAS:
            mkey = "calonu" if er == "2024_CaloNu" else "fasernu"
            b_arr = np.zeros((2, n_e, n_r, n_p), dtype=np.float64)
            d_arr = np.zeros((2, n_e, n_r, n_p), dtype=np.float64)
            for iq, qv in ((0, -1.0), (1, 1.0)):
                phi = _eval_calibrated_era_flux(er, xf, yf, sxf, syf, ef, np.full(n_tot, qv, dtype=np.float64), calib, lumi_fb=1.0)
                phi = np.where(np.isfinite(phi) & (phi > 0.0), phi, 0.0)
                w_inc = phi * dvf
                b_arr[iq] = np.sum(w_inc.reshape(n_e, n_r, n_p, n_sub_half), axis=3)
                d_arr[iq] = np.sum((w_inc * det_weight_cache[(mkey, iq)]).reshape(n_e, n_r, n_p, n_sub_half), axis=3)
            base_reps[rep][er] = b_arr
            det_reps[rep][er] = d_arr

    base_out: dict[str, np.ndarray] = {}
    det_out: dict[str, np.ndarray] = {}
    eps_out: dict[str, np.ndarray] = {}
    rel_var_out: dict[str, np.ndarray] = {}
    det_pair_out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for er in FLUX_ERAS:
        b_m = 0.5 * (base_reps[0][er] + base_reps[1][er])
        d_m = 0.5 * (det_reps[0][er] + det_reps[1][er])
        base_out[er] = b_m
        det_out[er] = d_m
        eps_out[er] = np.clip(d_m / np.maximum(b_m, 1.0e-30), 0.05, 0.99)
        rel_var_out[er] = np.mean(
            0.25 * (det_reps[0][er] - det_reps[1][er]) ** 2 / np.maximum(d_m * d_m, 1.0e-30),
            axis=3,
        )
        det_pair_out[er] = (det_reps[0][er], det_reps[1][er])
    return base_out, det_out, eps_out, rel_var_out, det_pair_out


def _build_pspline_penalty(n_e: int, n_r: int, lam_e: float, lam_r: float, lam_phi: float) -> np.ndarray:
    d2_e, d2_r = np.zeros((max(n_e - 2, 1), n_e)), np.zeros((max(n_r - 2, 1), n_r))
    d1_r = np.zeros((max(n_r - 1, 1), n_r))
    for i in range(n_e - 2):
        d2_e[i, i], d2_e[i, i + 1], d2_e[i, i + 2] = 1.0, -2.0, 1.0
    for i in range(n_r - 2):
        d2_r[i, i], d2_r[i, i + 1], d2_r[i, i + 2] = 1.0, -2.0, 1.0
    for i in range(n_r - 1):
        d1_r[i, i], d1_r[i, i + 1] = -1.0, 1.0
    n_blk = n_e * n_r
    p_e = np.kron(d2_e.T @ d2_e, np.eye(n_r))
    p_r = np.kron(np.eye(n_e), d2_r.T @ d2_r)
    p_r1 = np.kron(np.eye(n_e), d1_r.T @ d1_r)
    eye_blk = np.eye(n_blk)
    P = np.zeros((5 * n_blk, 5 * n_blk), dtype=np.float64)
    P[:n_blk, :n_blk] = float(lam_e) * p_e + float(lam_r) * (p_r + 0.25 * p_r1) + 1.0e-4 * eye_blk
    p_harm = float(lam_phi) * (eye_blk + 2.0 * p_e + 2.0 * p_r)
    for m_i in range(1, 5):
        P[m_i * n_blk:(m_i + 1) * n_blk, m_i * n_blk:(m_i + 1) * n_blk] = p_harm
    return P


def _fit_poisson_pspline_glm(
    X: np.ndarray,
    y_eff: np.ndarray,
    exp_eff: np.ndarray,
    mask: np.ndarray,
    P: np.ndarray,
    theta_init: np.ndarray | None = None,
    n_iso: int | None = None,
) -> tuple[np.ndarray, bool]:
    Xm, ym, em = X[mask], y_eff[mask], exp_eff[mask]
    n_col = int(X.shape[1])
    n_i = int(n_iso) if n_iso is not None else (n_col // 5 if (n_col % 5 == 0 and n_col >= 5) else n_col)
    th0 = theta_init.copy() if (theta_init is not None and theta_init.size == n_col and np.all(np.isfinite(theta_init))) else np.zeros(n_col, dtype=np.float64)
    if theta_init is None:
        th0[:n_i] = math.log(max(float(np.sum(ym)) / max(float(np.sum(em)), 1.0e-12), 1.0e-12))

    def _obj_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
        eta = np.clip(Xm @ th, -50.0, 35.0)
        mu = em * np.exp(eta)
        pth = P @ th
        val = float(np.sum(mu - ym * eta)) + 0.5 * float(th @ pth)
        grad = (Xm.T @ (mu - ym)) + pth
        return (val, grad) if (math.isfinite(val) and np.all(np.isfinite(grad))) else (1.0e30, np.zeros_like(th))

    res = scipy_minimize(_obj_grad, th0, method="L-BFGS-B", jac=True, options={"maxiter": 400, "ftol": 1.0e-11})
    return (res.x if np.all(np.isfinite(res.x)) else th0), bool(res.success)


def _poisson_deviance(y_obs: np.ndarray, mu_pred: np.ndarray) -> float:
    y, mu = np.maximum(np.asarray(y_obs, dtype=np.float64), 0.0), np.maximum(np.asarray(mu_pred, dtype=np.float64), 1.0e-15)
    return float(2.0 * np.sum(np.where(y > 0.0, y * np.log(np.maximum(y, 1.0e-15) / mu), 0.0) - (y - mu)))


def stage_p1a_flux(args: argparse.Namespace) -> dict[str, Any]:
    """Run Stage 230 P1a: FLUKA/s227-Anchored Disjoint W1 Bore-Core 3D B-Spline + Fourier Poisson GLM Flux."""
    from s228_p1_epsreco_and_vr_closure import _eval_calibrated_era_flux

    t0 = time.perf_counter()
    cdir = Path(args.cache_dir)
    staged_npz = Path(args.staged_npz) if args.staged_npz else (cdir / "s230_wp2_staged.npz")
    s227_soa_dir = Path(args.s227_soa_dir) if args.s227_soa_dir else (cdir / "s227_soa")
    out_dir = Path(args.out_p1a)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = Path(args.flux3d_npz) if args.flux3d_npz else (cdir / "s230_flux3d_calib.npz")

    if not staged_npz.is_file():
        raise FileNotFoundError(f"Missing staged NPZ from --stage extract: {staged_npz}")
    calib_path = Path(args.calib_json)
    if not calib_path.is_file():
        raise FileNotFoundError(f"Missing required s227 base flux calib JSON: {calib_path}")
    calib_raw_text = calib_path.read_text(encoding="utf-8")
    calib = json.loads(calib_raw_text)

    with np.load(staged_npz, allow_pickle=False) as z:
        st = {k: z[k] for k in z.files if k != "meta_json"}
        st_meta = json.loads(str(z["meta_json"].item())) if "meta_json" in z else {}

    vg_off = _load_vetogm_offsets(calib, Path(args.vetogm_tsv))
    lumi_map = _get_era_lumi_map()
    eps_ltge1, eps_cuts_14 = _build_flux3d_ltge1_and_cuts(st, st_meta)
    base_rate_3d, exp_det_rate_3d, eps_core_eff, rel_var_mc, det_pairs = _compute_s227_core_base_and_det_rates(
        calib, eps_ltge1, eps_cuts_14, n_sub_half=512, k_anti=8
    )
    cr = _collect_disjoint_w1_3d(s227_soa_dir, calib, vg_off)

    e_c = np.sqrt(FLUX3D_E_EDGES[:-1] * FLUX3D_E_EDGES[1:])
    r_c = 0.5 * (FLUX3D_R_EDGES[:-1] + FLUX3D_R_EDGES[1:])
    p_c = 0.5 * (FLUX3D_PHI_EDGES[:-1] + FLUX3D_PHI_EDGES[1:])
    eg, rg, pg = np.meshgrid(np.log(e_c), r_c, p_c, indexing="ij")
    X_grid = _eval_flux3d_design_matrix(eg.ravel(), rg.ravel(), pg.ravel(), FLUX3D_LOGE_KNOTS, FLUX3D_R_KNOTS)
    n_ek, n_rk = int(FLUX3D_LOGE_KNOTS.size), int(FLUX3D_R_KNOTS.size)
    n_blk = n_ek * n_rk
    X_grid_2d = X_grid[:, :n_blk]

    lam_grid = ((0.5, 0.5, 2.0), (0.5, 2.5, 8.0), (1.5, 1.5, 6.0), (1.5, 6.0, 20.0), (4.0, 4.0, 12.0), (4.0, 12.0, 40.0), (10.0, 10.0, 30.0), (10.0, 25.0, 80.0))
    P_cache = {lg: _build_pspline_penalty(n_ek, n_rk, lg[0], lg[1], lg[2]) for lg in lam_grid}

    npz_out: dict[str, np.ndarray] = {
        "schema_version": np.array(SCHEMA_VERSION, dtype=np.int32),
        "model_mode": np.array("s227_anchored_core_residual_3d", dtype=np.str_),
        "e_min_gev": np.array(FLUX3D_E_MIN_GEV, dtype=np.float64), "e_max_gev": np.array(FLUX3D_E_MAX_GEV, dtype=np.float64),
        "r_max_mm": np.array(FLUX3D_R_MAX_MM, dtype=np.float64), "r_core_max_mm": np.array(FLUX3D_CORE_R_MAX_MM, dtype=np.float64),
        "r_core_rmax_cut_mm": np.array(FLUX3D_CORE_RMAX_CUT_MM, dtype=np.float64),
        "theta_core_max_mrad": np.array(FLUX3D_CORE_TH_MAX_MRAD, dtype=np.float64),
        "r_anchor_mm": np.array(FLUX3D_R_ANCHOR_MM, dtype=np.float64), "outer_damp_l_mm": np.array(FLUX3D_OUTER_DAMP_L_MM, dtype=np.float64),
        "r0_fourier_mm": np.array(FLUX3D_R0_FOURIER_MM, dtype=np.float64),
        "loge_knots": FLUX3D_LOGE_KNOTS, "r_knots": FLUX3D_R_KNOTS,
        "e_edges": FLUX3D_E_EDGES, "r_edges": FLUX3D_R_EDGES, "phi_edges": FLUX3D_PHI_EDGES,
        "eps_ltge1_4d": eps_ltge1, "eps_cuts_14": eps_cuts_14,
        "eps_eff_cube": eps_core_eff["2022_2023"], "eras": np.array(FLUX_ERAS, dtype=np.str_),
        "s227_calib_json": np.array(calib_raw_text, dtype=np.str_),
    }
    era_summary: dict[str, Any] = {}
    tsv_rows: list[dict[str, Any]] = []
    phi_32 = np.linspace(-math.pi, math.pi, 32, endpoint=False)
    phi_4 = np.array([0.0, math.pi, 0.5 * math.pi, -0.5 * math.pi], dtype=np.float64)
    # Independent importance-sampled quadrature for Gate 1 (seed 230515, disjoint from 230510/230511)
    x_g1, y_g1, sx_g1, sy_g1, e_g1, dv_g1 = _sample_core_importance_rays(n_sub=64, seed=230515)

    for er in FLUX_ERAS:
        l_fb = float(lumi_map[er])
        vw, vw2 = cr["vault_w"][er], cr["vault_w2"][er]
        ww, ww2 = cr["wide_w"][er], cr["wide_w2"][er]
        # Inside bore core (`r_vn < 95 mm & r_max < 100 mm`), `data_vault` is 100% untruncated for ALL `E >= 100`
        # (`ie >= 6`), and disjoint `wide` (`data_wide + data_vetogm`) supplies `E < 100` (`ie < 6`) plus overlap check!
        v_hi_core, w_hi_core = float(np.sum(vw[:, :, 6:, :, :])), float(np.sum(ww[:, :, 6:, :, :]))
        ov_ratio = float(w_hi_core / v_hi_core) if v_hi_core > 0.0 else float("nan")
        y_fold, v_fold = ww.copy(), ww2.copy()
        if v_hi_core > 0.0:
            y_fold[:, :, 6:, :, :] = vw[:, :, 6:, :, :]
            v_fold[:, :, 6:, :, :] = vw2[:, :, 6:, :, :]
        coefs_er = np.zeros((2, 5 * n_blk), dtype=np.float64)
        q_diag: dict[str, Any] = {}
        eps_er = eps_core_eff[er]
        det_er = exp_det_rate_3d[er]

        for iq, qlbl in ((0, "mu-"), (1, "mu+")):
            y0_3d, y1_3d = y_fold[0, iq], y_fold[1, iq]  # (nE=16, nR=7, nP=18)
            v0_3d, v1_3d = v_fold[0, iq], v_fold[1, iq]
            y_all_3d, v_all_3d = y0_3d + y1_3d, v0_3d + v1_3d
            y0, y1, y_all = y0_3d.ravel(), y1_3d.ravel(), y_all_3d.ravel()
            eff_q = eps_er[iq].ravel()
            base_q = base_rate_3d[er][iq].ravel()
            exp_all_3d = l_fb * det_er[iq]
            exp_all = exp_all_3d.ravel()
            mask = (eff_q >= 0.05) & (exp_all > 0.0)
            if float(np.sum(y_all[mask])) < 200.0:
                # Zero residual (`coef=0`) reproduces `_eval_calibrated_era_flux(er, ...)` exactly
                q_diag[qlbl] = {"status": "fallback_s227_base_zero_residual", "n_obs_w": float(np.sum(y_all[mask]))}
                continue

            # Deterministic ring-level quasi-Poisson dispersion weight `w_er_tot[ie, ir]` applied uniformly to
            # ALL 18 phi bins (zero & nonzero), combining data overdispersion `w_er` + unbiased exposure MC variance
            # `mean_phi(exp_all_3d) * rel_var_mc` so E[y/w_tot] == (exp/w_tot)*exp(delta_3d) is strictly unbiased!
            sy_er, sv_er = np.sum(y_all_3d, axis=2), np.sum(v_all_3d, axis=2)
            sy_e, sv_e = np.sum(sy_er, axis=1), np.sum(sv_er, axis=1)
            w_e_fb = np.where(sy_e > 0.0, np.maximum(sv_e / np.maximum(sy_e, 1.0e-12), 1.0), 1.0)
            w_er = np.where(sy_er > 0.0, np.maximum(sv_er / np.maximum(sy_er, 1.0e-12), 1.0), w_e_fb[:, None])
            rv_mc_iq = rel_var_mc[er][iq]  # (nE=16, nR=7)
            w_er_tot = w_er + np.mean(exp_all_3d, axis=2) * rv_mc_iq
            w_cell = np.broadcast_to(w_er_tot[:, :, None], y_all_3d.shape).ravel()

            # Cross-fitted independent LHS half-replicates (`det_A` on fold 0, `det_B` on fold 1) so
            # MC exposure noise is 100% independent between train and validation folds (zero OOF leakage!)
            # Note: Var(0.5*det_A) / (0.5*mu) = w_er + (0.5*mu)*(2*rel_var_mc) = w_er_tot (exact identity!).
            exp_f0 = (0.5 * l_fb * det_pairs[er][0][iq]).ravel()
            exp_f1 = (0.5 * l_fb * det_pairs[er][1][iq]).ravel()
            ye0, ee0 = y0 / w_cell, exp_f0 / w_cell
            ye1, ee1 = y1 / w_cell, exp_f1 / w_cell
            ye_all, ee_all = y_all / w_cell, exp_all / w_cell
            best_lam, best_oof, th_warm = lam_grid[2], float("inf"), None
            for lg in lam_grid:
                th0_f, _ = _fit_poisson_pspline_glm(X_grid, ye0, ee0, mask, P_cache[lg], theta_init=th_warm, n_iso=n_blk)
                th1_f, _ = _fit_poisson_pspline_glm(X_grid, ye1, ee1, mask, P_cache[lg], theta_init=th0_f, n_iso=n_blk)
                th_warm = th0_f
                oof = _poisson_deviance(ye1[mask], ee1[mask] * np.exp(np.clip(X_grid[mask] @ th0_f, -50.0, 35.0))) + _poisson_deviance(ye0[mask], ee0[mask] * np.exp(np.clip(X_grid[mask] @ th1_f, -50.0, 35.0)))
                if math.isfinite(oof) and oof < best_oof:
                    best_oof, best_lam = oof, lg

            # Exact 2D-only `(E, r)` OOF comparison at the selected `(lam_E, lam_r)`
            P_2d = P_cache[best_lam][:n_blk, :n_blk]
            th0_2d, _ = _fit_poisson_pspline_glm(X_grid_2d, ye0, ee0, mask, P_2d, n_iso=n_blk)
            th1_2d, _ = _fit_poisson_pspline_glm(X_grid_2d, ye1, ee1, mask, P_2d, theta_init=th0_2d, n_iso=n_blk)
            oof_2d = _poisson_deviance(ye1[mask], ee1[mask] * np.exp(np.clip(X_grid_2d[mask] @ th0_2d, -50.0, 35.0))) + _poisson_deviance(ye0[mask], ee0[mask] * np.exp(np.clip(X_grid_2d[mask] @ th1_2d, -50.0, 35.0)))

            th_full, ok_f = _fit_poisson_pspline_glm(X_grid, ye_all, ee_all, mask, P_cache[best_lam], theta_init=th_warm, n_iso=n_blk)
            coefs_er[iq] = th_full
            d_iso_fit = np.clip(X_grid[:, :n_blk] @ th_full[:n_blk], -4.5, 4.5)
            d_h_fit = np.clip(X_grid[:, n_blk:] @ th_full[n_blk:], -0.85, 0.85)
            mu_fit = exp_all * np.exp(d_iso_fit + d_h_fit)
            obs_cr = float(np.sum(y_all[mask]) / max(l_fb, 1.0e-9))
            fit_cr = float(np.sum(mu_fit[mask]) / max(l_fb, 1.0e-9))
            s227_cr = float(np.sum(base_q[mask]))
            q_diag[qlbl] = {
                "status": "ok" if ok_f else "ok_maxiter", "best_lambda_E_r_phi": list(best_lam),
                "oof_poisson_deviance_3d": best_oof, "oof_poisson_deviance_2d": oof_2d,
                "delta_oof_3d_minus_2d": float(best_oof - oof_2d), "n_active_cells": int(np.count_nonzero(mask)),
                "eps_core_eff_min": float(np.min(eff_q[mask])), "eps_core_eff_max": float(np.max(eff_q[mask])),
                "exp_det_mc_rms_max": float(math.sqrt(max(float(np.max(rv_mc_iq)), 0.0))),
                "exp_det_mc_rms_med": float(math.sqrt(max(float(np.median(rv_mc_iq)), 0.0))),
                "obs_core_rate_per_fb": obs_cr, "fit_core_rate_per_fb": fit_cr,
                "s227_base_core_rate_per_fb": s227_cr, "core_fit_over_obs": float(fit_cr / max(obs_cr, 1.0)),
                "delta_iso_min": float(np.min(d_iso_fit)), "delta_iso_max": float(np.max(d_iso_fit)),
                "delta_harm_max_abs": float(np.max(np.abs(d_h_fit))),
            }

        npz_out[f"coef__{er}"] = coefs_er
        npz_out[f"base_rate_3d__{er}"] = base_rate_3d[er]
        npz_out[f"eps_core_eff__{er}"] = eps_er

        # Physics Gate 1: Verify `eval_s230_flux3d` bore-core importance MC integral vs direct unfolded W1 core rate!
        int_core = 0.0
        for qv in (-1.0, 1.0):
            phi_mc = eval_s230_flux3d(er, x_g1, y_g1, sx_g1, sy_g1, e_g1, np.full(e_g1.size, qv, dtype=np.float64), npz_out, lumi_fb=1.0)
            if not np.all(np.isfinite(phi_mc)):
                raise RuntimeError(f"Non-finite eval_s230_flux3d output in era {er} q={qv}!")
            int_core += float(np.sum(phi_mc * dv_g1))

        y_tot_2q = y_fold[0] + y_fold[1]
        unf_core = float(np.sum(y_tot_2q / np.maximum(eps_er, 0.05)) / max(l_fb, 1.0e-9))
        s227_core_tot = float(np.sum(base_rate_3d[er]))
        core_clos = float(int_core / max(unf_core, 1.0))
        if not (0.95 <= core_clos <= 1.05):
            raise RuntimeError(f"PHYSICS GATE 1 FAIL ({er}): core_integral_closure={core_clos:.4f} outside [0.95, 1.05]!")

        # Physics Gate 2: Radial monotonicity `phi_avg(r=150) < phi_avg(r=50)` for every charge & E in {40, 100, 300} GeV!
        mono_ratios: dict[str, float] = {}
        z0 = np.zeros(32, dtype=np.float64)
        for ev_chk in (40.0, 100.0, 300.0):
            ee32 = np.full(32, ev_chk, dtype=np.float64)
            for qv, qlbl in ((-1.0, "mum"), (1.0, "mup")):
                qq32 = np.full(32, qv, dtype=np.float64)
                p50 = float(np.mean(eval_s230_flux3d(er, 50.0 * np.cos(phi_32), 50.0 * np.sin(phi_32), z0, z0, ee32, qq32, npz_out, lumi_fb=1.0)))
                p150 = float(np.mean(eval_s230_flux3d(er, 150.0 * np.cos(phi_32), 150.0 * np.sin(phi_32), z0, z0, ee32, qq32, npz_out, lumi_fb=1.0)))
                rat = float(p150 / max(p50, 1.0e-30))
                mono_ratios[f"E{int(ev_chk)}_{qlbl}_r150_over_r50"] = rat
                if not (p150 < p50):
                    raise RuntimeError(f"PHYSICS GATE 2 FAIL ({er}, E={ev_chk}, {qlbl}): phi(150)={p150:.3e} >= phi(50)={p50:.3e}!")

        # Physics Gate 3: Bounded outer `s230/s227` ratio & `horiz/vert` anisotropy at `(r=150 mm, E=100 GeV)`!
        ee32_100 = np.full(32, 100.0, dtype=np.float64)
        p150_s230 = p150_s227 = 0.0
        hv_h = hv_v = 0.0
        for qv in (-1.0, 1.0):
            qq32 = np.full(32, qv, dtype=np.float64)
            p150_s230 += float(np.mean(eval_s230_flux3d(er, 150.0 * np.cos(phi_32), 150.0 * np.sin(phi_32), z0, z0, ee32_100, qq32, npz_out, lumi_fb=1.0)))
            p150_s227 += float(np.mean(_eval_calibrated_era_flux(er, 150.0 * np.cos(phi_32), 150.0 * np.sin(phi_32), z0, z0, ee32_100, qq32, calib, lumi_fb=1.0)))
            p4 = eval_s230_flux3d(er, 150.0 * np.cos(phi_4), 150.0 * np.sin(phi_4), np.zeros(4), np.zeros(4), np.full(4, 100.0), np.full(4, qv), npz_out, lumi_fb=1.0)
            hv_h += float(p4[0] + p4[1])
            hv_v += float(p4[2] + p4[3])
        r150_vs_s227 = float(p150_s230 / max(p150_s227, 1.0e-30))
        hv_150 = float(hv_h / max(hv_v, 1.0e-30))
        if not (0.15 <= r150_vs_s227 <= 6.0):
            raise RuntimeError(f"PHYSICS GATE 3a FAIL ({er}): s230/s227(r=150,E=100)={r150_vs_s227:.4f} outside [0.15, 6.0]!")
        if not (0.35 <= hv_150 <= 2.8):
            raise RuntimeError(f"PHYSICS GATE 3b FAIL ({er}): horiz/vert(r=150,E=100)={hv_150:.4f} outside [0.35, 2.8]!")

        era_summary[er] = {
            "lumi_fb": l_fb, "wide_over_vault_100_2000": ov_ratio, "by_charge": q_diag,
            "eval_integral_core_lt95_per_fb": int_core, "direct_unfolded_core_lt95_per_fb": unf_core,
            "s227_base_core_lt95_per_fb": s227_core_tot, "core_integral_closure_ratio": core_clos,
            "s230_over_s227_r150_E100": r150_vs_s227, "horiz_over_vert_r150_E100": hv_150,
            "radial_monotonicity_r150_over_r50": mono_ratios,
        }
        tsv_rows.append({
            "era": er, "lumi_fb": l_fb, "wide_over_vault_100_2000": ov_ratio,
            "eval_core_lt95_per_fb": int_core, "direct_core_lt95_per_fb": unf_core,
            "s227_base_core_per_fb": s227_core_tot, "core_closure": core_clos,
            "s230_over_s227_r150_E100": r150_vs_s227, "horiz_over_vert_r150_E100": hv_150,
        })

    wall_s = time.perf_counter() - t0
    summary = {
        "tool": "s230_p1a_flux3d", "schema_version": SCHEMA_VERSION, "wall_s": round(wall_s, 3),
        "blinding_leaked_data_2526": int(cr["blinding_leaked_data_2526"]), "blinding_audit": cr["blinding_audit"],
        "n_dist_coll_dropped": int(cr["n_dist_coll_dropped"]), "vr_sr_rows_touched_in_fit": 0,
        "stream_rows": cr["stream_rows"], "selected_w1_rows": cr["selected_rows"],
        "model_spec": {
            "model_mode": "s227_anchored_core_residual_3d",
            "basis": "s227_fluka_base_x_exp_bspline_8logE_x_5r_plus_origin_regular_fourier_m12",
            "n_params_per_era_charge": 5 * n_blk, "e_domain_gev": [FLUX3D_E_MIN_GEV, FLUX3D_E_MAX_GEV],
            "r_fit_domain_mm": [0.0, FLUX3D_CORE_R_MAX_MM], "r_fit_rmax_cut_mm": FLUX3D_CORE_RMAX_CUT_MM,
            "theta_fit_max_mrad": FLUX3D_CORE_TH_MAX_MRAD, "eff_mode": "forward_mcs_d012_ltge1_all_x_qual_scint",
            "r_anchor_mm": FLUX3D_R_ANCHOR_MM, "outer_damp_l_mm": FLUX3D_OUTER_DAMP_L_MM,
            "r_domain_mm": [0.0, FLUX3D_R_MAX_MM], "theta_max_mrad": FLUX3D_TH_MAX_MRAD,
            "r_knots_mm": FLUX3D_R_KNOTS.tolist(), "loge_knots": FLUX3D_LOGE_KNOTS.tolist(),
            "fourier_r0_mm": FLUX3D_R0_FOURIER_MM, "output_units": "mm^-2 rad^-2 GeV^-1 / fb^-1",
        },
        "physics_gates": {"gate1_core_closure_0p95_1p05": "PASS", "gate2_radial_monotonicity_r150_lt_r50": "PASS", "gate3_outer_s227_and_hv_bounds": "PASS"},
        "flux3d_npz": str(out_npz), "eras": era_summary,
    }
    npz_out["meta_json"] = np.array(json.dumps(_sanitize_json(summary), sort_keys=True, allow_nan=False), dtype=np.str_)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_npz.with_suffix(".s230.tmp.npz")
    np.savez_compressed(tmp_npz, **npz_out)
    os.replace(tmp_npz, out_npz)
    _write_tsv(out_dir / "flux3d_era_closure.tsv", tsv_rows, (
        "era", "lumi_fb", "wide_over_vault_100_2000", "eval_core_lt95_per_fb", "direct_core_lt95_per_fb",
        "s227_base_core_per_fb", "core_closure", "s230_over_s227_r150_E100", "horiz_over_vert_r150_E100",
    ))
    _write_json(out_dir / "flux3d_summary.json", summary)
    gc.collect()
    print(f"[s230_wp2 p1a_flux] Done in {wall_s:.2f} s; leaked={cr['blinding_leaked_data_2526']}; npz={out_npz} ({out_npz.stat().st_size / 1.0e6:.2f} MB)")
    return summary


# ---------------------------------------------------------------------------
# 8. CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 230 WP2: P0 107 Forensics/4r16/5x5 sigma_r & P1a 3D W1 Flux")
    p.add_argument("--stage", choices=("extract", "p0", "p1a_flux"), required=True)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--staged-npz", type=Path, default=None)
    p.add_argument("--flux-only", action="store_true", help="In --stage extract, skip P0 ROOT inputs (Wave 3 flux-only)")
    p.add_argument("--mc-root", type=Path, default=None)
    p.add_argument("--data2224-root", type=Path, default=None)
    p.add_argument("--forensics-root", type=Path, default=None)
    p.add_argument("--retrack-root", type=Path, default=None)
    p.add_argument("--mc-cov-root", type=Path, default=None)
    p.add_argument("--fieldmap-root", type=Path, default=None)
    p.add_argument("--s227-soa-dir", type=Path, default=None)
    p.add_argument("--calib-json", type=Path, default=DEFAULT_CALIB_JSON)
    p.add_argument("--vetogm-tsv", type=Path, default=DEFAULT_VETOGM_TSV)
    p.add_argument("--s229-p1-summary", type=Path, default=DEFAULT_S229_P1_SUMMARY)
    p.add_argument("--out-p0", type=Path, default=DEFAULT_OUT_P0)
    p.add_argument("--out-p1a", type=Path, default=DEFAULT_OUT_P1A)
    p.add_argument("--flux3d-npz", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.stage == "extract":
        stage_extract(args)
    elif args.stage == "p0":
        stage_p0(args)
    else:
        stage_p1a_flux(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
