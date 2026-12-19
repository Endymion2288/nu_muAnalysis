#!/usr/bin/env python3
"""
s229_p2_flux_mfis_and_p3_r105.py — Stage 229 WP3:
  P2a: Absolute CR_W1_core Unfolded Muon Flux Calibration (Deleting the Forced
       1.8e7 / fb^-1 Cap!) + Blind Before/After VR1/VR2 Closure under
       `calypso_zero` and `halbach_k2`.
  P2b: In-Memory Patched IEEE-754 FP64 GPU/CPU Ray-Tracer f^(2) (`int yoke_mode`
       + Embedded `s229_yoke_kappa_kernel.npz` Smearing + Reco D0 Bore RK2
       Back-Extrapolation), Strict `< 1e-12` GPU/CPU Parity, Gapless Rectangular
       + Annulus MFIS 2-Fold Cross-Fitted RB-CV (`B_geom`, `UL90`, Kish `N_eff`,
       Vehtari Zhang-Stephens PSIS `khat`, `rho_12`, `M_1`, Band-L/H, 3ST/4ST),
       and `15r x 4pz x 5th x 8phi x 2q x 4era` Cell LUT Export.
  P3 : Exact 9-Class + 30-Bin Woodbury + 2-Fold OOF CV across 4 Primary Arms
       (`A0: WP0 r<95 3ST`, `A1: R100 3ST`, `A2: R105 flat 3ST`,
       `A3: R105 + 4ST-KF shell guard`) + `R(p_z, theta)` Refit + `WP1`/`WP2`,
       Strict 4-Way Disjoint Ledger, Unblinded 2022-24 Shell `[95, 105]` Sanity,
       and Explicit 6-Gate GO / CONDITIONAL-GO / NO-GO Verdict.

Strict 2-Env Isolation (ZERO `import ROOT` anywhere in this file!):
  --stage extract  : Env A (LCG_109, 1-core CPU, lazy `uproot`) -> staged `.npz`
  --stage p2a_flux : Env B (LCG_109_cuda, 1-core, TF32 off)     -> abs flux + VR1/VR2
  --stage p2b_mfis : Env B (LCG_109_cuda, `--device cuda_strict`) -> parity + RB-CV MFIS + LUT
  --stage p3_gate  : Env B (LCG_109_cuda, 1-core)               -> 4 arms + 6-gate verdict + PNGs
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
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/xcheng_s229_cache/cupy_cache")

import argparse
import csv
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.special import erfc
from scipy.stats import chi2 as scipy_chi2

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# ---------------------------------------------------------------------------
# 1. Locked Constants, Binning & Defaults (ZERO top-level ROOT/uproot/cupy/torch/mpl)
# ---------------------------------------------------------------------------
SCHEMA_VERSION = 22903
MAX_UNBLINDED_RUN_2224 = 17230
DEFAULT_CACHE_DIR = Path("/tmp/xcheng_s229_cache")
DEFAULT_OUT_DIR = REPO_DIR / "workbook" / "stage229_study" / "p2_p3_flux_r105"
DEFAULT_P0_SUMMARY = REPO_DIR / "workbook" / "stage229_study" / "p0_yoke_resp" / "summary.json"
DEFAULT_P1_SUMMARY = REPO_DIR / "workbook" / "stage229_study" / "p1_5way_105mm" / "summary.json"
DEFAULT_S227_CALIB = REPO_DIR / "workbook" / "stage227_study" / "hardware_and_flux" / "s227_hardware_and_flux_calib.json"
DEFAULT_S227_VETOGM_TSV = REPO_DIR / "workbook" / "stage227_study" / "hardware_and_flux" / "vetogm_per_run_calib.tsv"
DEFAULT_S227_ATLAS_SUMMARY = REPO_DIR / "workbook" / "stage227_study" / "atlas_and_benchmark" / "summary.json"
DEFAULT_S228_WP2_SUMMARY = REPO_DIR / "workbook" / "stage228_study" / "p0_ben_ineff" / "summary.json"
DEFAULT_TRANSFER_4ST = REPO_DIR / "workbook" / "stage226_study" / "georot_4st_pilot" / "transfer_tensors_4st.json"
DEFAULT_GRL_DIR = Path("/cvmfs/faser.cern.ch/repo/sw/runlist/v10")

# Exact 10 log-E bins in [25, 2000] GeV aligned at 100.0 GeV (4 Band-L + 6 Band-H)
FLUX_E_EDGES = np.concatenate([
    np.geomspace(25.0, 100.0, 5)[:-1],
    np.geomspace(100.0, 2000.0, 7),
]).astype(np.float64)
FLUX_R_EDGES = np.array([0.0, 45.0, 75.0, 95.0], dtype=np.float64)
FLUX_TH_EDGES = np.array([0.0, 8.0, 16.0, 25.0], dtype=np.float64)
FLUX_ERAS: tuple[str, ...] = ("2022_2023", "2024_noCaloNu", "2024_CaloNu", "2025_2026", "2025")

# Stage 228 W5 unprescaled core rate benchmarks [events / fb^-1] (`bineff_waterfall.tsv`)
S228_W5_CORE_RATE_FB: dict[str, float] = {
    "2022_2023": 124_123_130.0 / 66.045139,   # 1.87937M / fb^-1
    "2024_noCaloNu": 253_288_920.0 / 50.096985,  # 5.05597M / fb^-1
    "2024_CaloNu": 340_550_580.0 / 70.033105,    # 4.86271M / fb^-1
}

# Exact 2025 fraction of 2025+2026 stable recorded lumi from GRL v10 (122.414 / 154.378 fb^-1)
LUMI_2025_FRAC_OF_2526 = 122414.099 / (122414.099 + 31963.698)
DEFAULT_FLUKA_25_23_RATIO = 1.122426197600161

# Default P0 kappa-kernel radial binning (matches WP2 default schema)
DEFAULT_KAPPA_R_EDGES = np.array([0.0, 80.0, 95.0, 100.0, 105.0, 115.0, 130.0, 150.0, 215.0], dtype=np.float64)
B_REM_HALBACH_T = 0.576084 / math.log(215.0 / 100.0)  # 0.752618 T
BY0_BORE_T = -0.576084
CALYPSO_ZERO_B_T = 1.0e-5

# Working-point specs evaluated in P2b MFIS (both 3ST & 4ST-KF, Band-L/H/all, 2022-24 & Run-3)
S229_WP_SPECS: tuple[dict[str, Any], ...] = (
    {"id": "WP0_95", "coord": "circle", "r_min": 0.0, "r_max": 95.0, "r_ift": 95.0, "r_vn": 120.0, "theta": 25.0, "pz_min": 100.0, "q_vn": 30.0, "gkey": "g_wp0", "guard": False},
    {"id": "R100", "coord": "circle", "r_min": 0.0, "r_max": 100.0, "r_ift": 95.0, "r_vn": 120.0, "theta": 25.0, "pz_min": 100.0, "q_vn": 30.0, "gkey": "g_r100", "guard": False},
    {"id": "R105", "coord": "circle", "r_min": 0.0, "r_max": 105.0, "r_ift": 95.0, "r_vn": 120.0, "theta": 25.0, "pz_min": 100.0, "q_vn": 30.0, "gkey": "g_r105", "guard": False},
    {"id": "R105_shell", "coord": "circle", "r_min": 95.0, "r_max": 105.0, "r_ift": 95.0, "r_vn": 120.0, "theta": 25.0, "pz_min": 100.0, "q_vn": 30.0, "gkey": "g_shell", "guard": False},
    {"id": "R105_guard", "coord": "circle", "r_min": 0.0, "r_max": 105.0, "r_ift": 95.0, "r_vn": 120.0, "theta": 25.0, "pz_min": 100.0, "q_vn": 30.0, "gkey": "g_r105", "guard": True},
    {"id": "R105_shell_guard", "coord": "circle", "r_min": 95.0, "r_max": 105.0, "r_ift": 95.0, "r_vn": 120.0, "theta": 25.0, "pz_min": 100.0, "q_vn": 30.0, "gkey": "g_shell", "guard": True},
    {"id": "WP1_box", "coord": "box_aligned", "r_min": 0.0, "r_max": 210.0, "r_ift": 180.0, "r_vn": 280.0, "d_in_vn": 65.0, "d_in_box": 55.0, "theta": 45.0, "pz_min": 100.0, "q_vn": 30.0, "gkey": "g_wp1", "guard": False},
    {"id": "WP2_circle", "coord": "circle", "r_min": 0.0, "r_max": 210.0, "r_ift": 95.0, "r_vn": 110.0, "theta": 45.0, "pz_min": 100.0, "q_vn": 30.0, "gkey": "g_wp2", "guard": False},
)

# Okabe-Ito colorblind-safe palette
OI = {
    "blue": "#0072B2", "orange": "#E69F00", "vermilion": "#D55E00",
    "green": "#009E73", "purple": "#CC79A7", "sky": "#56B4E9",
    "black": "#1A1A1A", "gray": "#777777",
}


# ---------------------------------------------------------------------------
# 2. Generic I/O, JSON Hygiene & Exact Vehtari Zhang-Stephens PSIS k-hat
# ---------------------------------------------------------------------------
def _safe_float(val: Any, default: float = float("nan")) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else default
    except (TypeError, ValueError):
        return default


def _sanitize_json_local(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json_local(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_local(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json_local(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".s229.tmp")
    tmp.write_text(json.dumps(_sanitize_json_local(obj), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_tsv(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(header)
        w.writerows(rows)


def _load_npz_dict(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with np.load(path, allow_pickle=False) as npz:
        arrs = {k: np.asarray(npz[k]) for k in npz.files if k != "meta_json"}
        meta = json.loads(str(npz["meta_json"].item())) if "meta_json" in npz else {}
    return arrs, meta


def compute_psis_khat(weights: np.ndarray) -> dict[str, float]:
    """
    Exact Vehtari et al. (2024) PSIS tail index `k_hat` via Zhang & Stephens (2009)
    empirical-Bayes GPD fit on the top `M = min(floor(0.2*N), ceil(3*sqrt(N)))`
    positive finite importance weights. Returns `nan` when `N_pos < 5`.
    """
    w = np.asarray(weights, dtype=np.float64)
    w_pos = w[np.isfinite(w) & (w > 0.0)]
    n_pos = int(w_pos.size)
    if n_pos < 5:
        return {"khat": float("nan"), "khat_raw": float("nan"), "sigma_gpd": float("nan"), "n_pos": float(n_pos), "m_tail": 0.0}

    ws = np.sort(w_pos)
    m_raw = min(int(math.floor(0.2 * n_pos)), int(math.ceil(3.0 * math.sqrt(n_pos))))
    m_tail = max(4, min(n_pos - 1, m_raw))
    u_thresh = float(ws[n_pos - m_tail - 1])
    z = ws[n_pos - m_tail:] - u_thresh
    z = z[z > 0.0]
    n_z = int(z.size)
    if n_z < 4:
        return {"khat": 0.0, "khat_raw": 0.0, "sigma_gpd": 0.0, "n_pos": float(n_pos), "m_tail": float(n_z)}

    z_max = float(z[-1])
    x_star = float(z[max(0, min(n_z - 1, int(math.floor(n_z / 4.0 + 0.5)) - 1))])
    if z_max <= 0.0 or x_star <= 0.0:
        return {"khat": 0.0, "khat_raw": 0.0, "sigma_gpd": 0.0, "n_pos": float(n_pos), "m_tail": float(n_z)}

    # Scale-invariant Zhang-Stephens grid on normalized excess z_norm = z / z_max in (0, 1]
    z_norm = z / z_max
    x_star_n = x_star / z_max
    m_grid = 30 + int(math.floor(math.sqrt(n_z)))
    jj = np.arange(1, m_grid + 1, dtype=np.float64)
    b_grid = 1.0 + (1.0 - np.sqrt(float(m_grid) / (jj - 0.5))) / (3.0 * x_star_n)
    # Guard strictly inside support 1 - b * z_norm_max > 0 (z_norm_max == 1.0)
    b_grid = np.minimum(b_grid, 1.0 - 1.0e-12)
    b_grid = b_grid[np.abs(b_grid) > 1.0e-15]
    if b_grid.size == 0:
        return {"khat": 0.0, "khat_raw": 0.0, "sigma_gpd": float(np.mean(z)), "n_pos": float(n_pos), "m_tail": float(n_z)}

    # Profile log-likelihood: k(b) = mean(log(1 - b*z_norm)), sigma_norm(b) = -k(b)/b
    arg = np.maximum(1.0 - b_grid[:, None] * z_norm[None, :], 1.0e-300)
    k_g = np.mean(np.log(arg), axis=1)
    sig_g = -k_g / b_grid
    valid = np.isfinite(k_g) & np.isfinite(sig_g) & (sig_g > 1.0e-300)
    if not np.any(valid):
        return {"khat": float("nan"), "khat_raw": float("nan"), "sigma_gpd": float("nan"), "n_pos": float(n_pos), "m_tail": float(n_z)}

    b_v, k_v, sig_v = b_grid[valid], k_g[valid], sig_g[valid]
    ll = -float(n_z) * (np.log(sig_v) + k_v + 1.0)
    ll_shift = ll - float(np.max(ll))
    w_post = np.exp(np.clip(ll_shift, -700.0, 0.0))
    w_sum = float(np.sum(w_post))
    if not (math.isfinite(w_sum) and w_sum > 0.0):
        return {"khat": float("nan"), "khat_raw": float("nan"), "sigma_gpd": float("nan"), "n_pos": float(n_pos), "m_tail": float(n_z)}
    w_post /= w_sum
    b_hat = float(np.sum(w_post * b_v))
    k_raw = float(np.mean(np.log(np.maximum(1.0 - b_hat * z_norm, 1.0e-300))))
    sig_norm = float(-k_raw / b_hat) if abs(b_hat) > 1.0e-15 else float(np.mean(z_norm))
    sig_hat = sig_norm * z_max
    # Vehtari weakly informative small-sample shrinkage (n_prior=10, k_prior=0.5)
    k_hat = float((float(n_z) * k_raw + 10.0 * 0.5) / (float(n_z) + 10.0))
    return {"khat": k_hat, "khat_raw": k_raw, "sigma_gpd": sig_hat, "n_pos": float(n_pos), "m_tail": float(n_z)}


def load_yoke_kappa_kernel(path: Path) -> dict[str, Any]:
    """
    Load `s229_yoke_kappa_kernel.npz` (default WP2 schema: `r_edges`, `params_3st`,
    `params_4st`, `dth_3st`, `dth_4st`, `calypso_zero_b_t`, `b_rem_t`, `by0_t`,
    `schema_version`), adapting gracefully to shape variants or returning a calibrated
    bore+wall analytic fallback during W3 early P2a runs.
    Normalized arrays returned:
      - `r_edges`: shape (nr+1,)
      - `params_3st`, `params_4st`: shape (nr, 2, 6) -> [w_kink, alpha_eff, sig_core, alpha_kink, sig_kink, nu]
      - `dth_3st`, `dth_4st`: shape (nr, 2, 4) -> [w_tail, sig_core_rad, sig_tail_rad, nu_th]
    """
    def _default_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        re = DEFAULT_KAPPA_R_EDGES.copy()
        nr = re.size - 1
        p3 = np.zeros((nr, 2, 6), dtype=np.float64)
        p4 = np.zeros((nr, 2, 6), dtype=np.float64)
        d3 = np.zeros((nr, 2, 4), dtype=np.float64)
        d4 = np.zeros((nr, 2, 4), dtype=np.float64)
        rc = 0.5 * (re[:-1] + re[1:])
        for ir, rv in enumerate(rc):
            in_wall = rv > 95.0
            frac = min(max((rv - 95.0) / 55.0, 0.0), 1.0)
            for ie, e_ref in enumerate((60.0, 250.0)):
                sig_c = (0.00055 + 0.0022 * frac) if ie == 0 else (0.00022 + 0.00095 * frac)
                sig_k = (0.0030 + 0.0080 * frac) if ie == 0 else (0.0012 + 0.0040 * frac)
                wk = 0.015 + (0.14 * frac if in_wall else 0.0)
                ae = 1.0 - 0.12 * frac
                ak = 0.85 - 0.25 * frac
                p3[ir, ie] = [wk, ae, sig_c, ak, sig_k, 4.0]
                p4[ir, ie] = [0.65 * wk, 1.0 - 0.06 * frac, 0.82 * sig_c, 0.90 - 0.15 * frac, 0.80 * sig_k, 5.0]
                d_c = (0.0008 + 0.0025 * frac) * (100.0 / e_ref)
                d3[ir, ie] = [0.02 + 0.10 * frac, d_c, 3.5 * d_c, 4.0]
                d4[ir, ie] = [0.01 + 0.05 * frac, 0.70 * d_c, 2.8 * d_c, 5.0]
        return re, p3, p4, d3, d4

    def _norm_param_arr(
        raw: np.ndarray, nr: int, target_cols: Sequence[str], src_names: Sequence[str], fallback: np.ndarray,
    ) -> np.ndarray:
        a = np.asarray(raw, dtype=np.float64)
        if a.ndim == 3 and a.shape[0] == 2 and a.shape[1] == nr:
            a = np.transpose(a, (1, 0, 2))
        elif a.ndim == 2 and a.shape[0] == nr:
            a = np.broadcast_to(a[:, None, :], (nr, 2, a.shape[1])).copy()
        if a.ndim != 3 or a.shape[0] != nr or a.shape[1] != 2:
            return fallback.copy()
        name_to_idx = {str(nm): idx for idx, nm in enumerate(src_names)}
        out = fallback.copy()
        for ci, tnm in enumerate(target_cols):
            if tnm in name_to_idx and name_to_idx[tnm] < a.shape[2]:
                col = a[:, :, name_to_idx[tnm]]
                out[:, :, ci] = np.where(np.isfinite(col), col, fallback[:, :, ci])
        return out

    re_d, p3_d, p4_d, d3_d, d4_d = _default_arrays()
    if not path.is_file():
        return {
            "source": "bore_wall_analytic_fallback",
            "path": str(path),
            "r_edges": re_d,
            "params_3st": p3_d,
            "params_4st": p4_d,
            "dth_3st": d3_d,
            "dth_4st": d4_d,
            "calypso_zero_b_t": CALYPSO_ZERO_B_T,
            "b_rem_t": B_REM_HALBACH_T,
            "by0_t": BY0_BORE_T,
            "schema_version": 0,
        }

    wp2_p_names = ("alpha_eff", "sigma_core", "w_kink", "alpha_kink", "sigma_kink", "nu_kink", "f_wall_mean", "de_wall_gev")
    wp2_d_names = ("sigma_th_core", "sigma_th_tail", "w_th_tail", "nu_th")
    canon_p_cols = ("w_kink", "alpha_eff", "sigma_core", "alpha_kink", "sigma_kink", "nu_kink")
    canon_d_cols = ("w_th_tail", "sigma_th_core", "sigma_th_tail", "nu_th")

    with np.load(path, allow_pickle=False) as npz:
        re = np.asarray(npz["r_edges"], dtype=np.float64) if "r_edges" in npz else re_d
        nr = int(re.size - 1)
        if nr != p3_d.shape[0]:
            rc = 0.5 * (re[:-1] + re[1:])
            idx_m = np.clip(np.searchsorted(re_d, rc, side="right") - 1, 0, p3_d.shape[0] - 1)
            p3_f, p4_f, d3_f, d4_f = p3_d[idx_m], p4_d[idx_m], d3_d[idx_m], d4_d[idx_m]
        else:
            p3_f, p4_f, d3_f, d4_f = p3_d, p4_d, d3_d, d4_d
        p_names = [str(x) for x in npz["param_names"].tolist()] if "param_names" in npz else list(wp2_p_names)
        d_names = [str(x) for x in npz["dth_param_names"].tolist()] if "dth_param_names" in npz else list(wp2_d_names)
        p3 = _norm_param_arr(npz["params_3st"], nr, canon_p_cols, p_names, p3_f) if "params_3st" in npz else p3_f.copy()
        p4 = _norm_param_arr(npz["params_4st"], nr, canon_p_cols, p_names, p4_f) if "params_4st" in npz else p4_f.copy()
        d3 = _norm_param_arr(npz["dth_3st"], nr, canon_d_cols, d_names, d3_f) if "dth_3st" in npz else d3_f.copy()
        d4 = _norm_param_arr(npz["dth_4st"], nr, canon_d_cols, d_names, d4_f) if "dth_4st" in npz else d4_f.copy()
        # Clamp physical parameter ranges safely (aligned with WP2 bounds: alpha_kink in [-0.5, 1.3], nu in [2.13, 30.0])
        for arr in (p3, p4):
            arr[:, :, 0] = np.clip(arr[:, :, 0], 0.0, 0.95)
            arr[:, :, 1] = np.clip(arr[:, :, 1], 0.10, 2.0)
            arr[:, :, 2] = np.clip(arr[:, :, 2], 1.0e-6, 0.20)
            arr[:, :, 3] = np.clip(arr[:, :, 3], -0.5, 2.0)
            arr[:, :, 4] = np.clip(arr[:, :, 4], 1.0e-6, 0.50)
            arr[:, :, 5] = np.clip(arr[:, :, 5], 2.05, 30.0)
        for arr in (d3, d4):
            arr[:, :, 0] = np.clip(arr[:, :, 0], 0.0, 0.95)
            arr[:, :, 1] = np.clip(arr[:, :, 1], 1.0e-6, 0.08)
            arr[:, :, 2] = np.clip(arr[:, :, 2], 1.0e-6, 0.20)
            arr[:, :, 3] = np.clip(arr[:, :, 3], 2.05, 30.0)
        fw_fb = np.where((0.5 * (re[:-1] + re[1:])) > 100.0, 0.5, 0.0)[:, None, None]
        fw_fb = np.broadcast_to(fw_fb, (nr, 2, 1)).copy()
        fw3 = _norm_param_arr(npz["params_3st"], nr, ("f_wall_mean",), p_names, fw_fb)[:, :, 0] if "params_3st" in npz else fw_fb[:, :, 0]
        fw3 = np.clip(fw3, 0.0, 1.0)
        cz_b = _safe_float(npz["calypso_zero_b_t"].item() if "calypso_zero_b_t" in npz else CALYPSO_ZERO_B_T, CALYPSO_ZERO_B_T)
        brem = _safe_float(npz["b_rem_t"].item() if "b_rem_t" in npz else B_REM_HALBACH_T, B_REM_HALBACH_T)
        by0 = _safe_float(npz["by0_t"].item() if "by0_t" in npz else BY0_BORE_T, BY0_BORE_T)
        sv = int(npz["schema_version"].item()) if "schema_version" in npz else 22902
    return {
        "source": "s229_yoke_kappa_kernel.npz",
        "path": str(path),
        "r_edges": np.ascontiguousarray(re, dtype=np.float64),
        "params_3st": np.ascontiguousarray(p3, dtype=np.float64),
        "params_4st": np.ascontiguousarray(p4, dtype=np.float64),
        "dth_3st": np.ascontiguousarray(d3, dtype=np.float64),
        "dth_4st": np.ascontiguousarray(d4, dtype=np.float64),
        "f_wall_3st": np.ascontiguousarray(fw3, dtype=np.float64),
        "calypso_zero_b_t": cz_b,
        "b_rem_t": brem,
        "by0_t": by0,
        "schema_version": sv,
    }


# ---------------------------------------------------------------------------
# 3. Stage EXTRACT (Env A LCG_109 ONLY — Lazy `uproot`, ZERO `import ROOT`!)
# ---------------------------------------------------------------------------
def run_stage_extract(args: argparse.Namespace) -> dict[str, Any]:
    import uproot  # Strictly lazy import in Env A ONLY!

    t0 = time.perf_counter()
    cache_dir = Path(args.cache_dir)
    out_npz = Path(args.staged_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "mc_sample_groups": [],
        "has_data2224": False,
        "has_data2224_vr1": False,
        "has_data2224_ledger": False,
        "has_mfis_pilot": False,
        "n_pilot_entries": 0,
        "max_run_2224_ledger": 0,
        "bookkeeping": {},
        "c4_vs_c5_reff_check": {},
    }

    eps_stages = ("all", "P1_missVN", "P2_enterTrk", "P2_enterTrk_oct",
                  "P3_reco", "P3_reco_oct", "P4_cuts", "P4_cuts_oct", "ltge1_all")
    eps_r_edges = np.array([0, 70, 80, 85, 90, 95, 100, 105, 110, 120, 135, 150, 165, 180, 220], dtype=np.float64)
    era3_tags = ("2223", "24nocn", "24cn")
    era3_names = ("2022_2023", "2024_noCaloNu", "2024_CaloNu")
    bfake_shape = (13, 5, 5, 9, 2, 3, 2)

    # 1. `s228_mc_merged.root` -> eps4 histograms + qual_scint + C4 vs C5 r_eff check in [95, 105] mm
    mc_root = Path(args.mc_root) if args.mc_root else (cache_dir / "s228_mc_merged.root")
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
                        "n_ltge1": float(v[3]), "frac_truth_ok_lt0": float(v[2] / v[1]) if v[1] > 0 else 1.0,
                    }
                h4 = f"eps4_{sg}/h_eps4_4d_{sg}"
                if h4 in f:
                    arrays[f"eps4d__{sg}"] = np.asarray(f[h4].values(flow=False), dtype=np.float64).reshape((9, 2, 14, 8, 6))
                for proj, shp in (("r_phi", (44, 36)), ("r_pz", (44, 10)), ("r_theta", (44, 12))):
                    cube, ok = np.zeros((9, 2, shp[0], shp[1]), dtype=np.float64), False
                    for si, stg in enumerate(eps_stages):
                        for qi, ql in enumerate(("mup", "mum")):
                            hk = f"eps4_{sg}/h_eps4_{proj}_{sg}_{stg}_{ql}"
                            if hk in f:
                                cube[si, qi] = np.asarray(f[hk].values(flow=False), dtype=np.float64)
                                ok = True
                    if ok:
                        arrays[f"eps2d_{proj}__{sg}"] = cube

            if "t_mc_fake" in f:
                tf = f["t_mc_fake"]
                tkeys = set(tf.keys())
                q_need = ["is_lead", "sample_id", "weight", "prescale", "has_down_veto", "r_max", "pz0",
                          "n_layers", "ndof", "chi2_ndf", "v20_q", "v21_q", "tim_q", "ps0_q", "ps1_q",
                          "truth_hit_ratio", "truth_pdg", "truth_pz", "truth_q", "charge"]
                avail = [b for b in q_need if b in tkeys]
                if {"is_lead", "sample_id", "prescale", "has_down_veto", "r_max", "n_layers", "ndof", "chi2_ndf"}.issubset(tkeys):
                    q_den = np.zeros(14, dtype=np.float64)
                    q_num = np.zeros(14, dtype=np.float64)
                    # C4 vs C5 r_eff (tight / loose) in [95, 100) and [100, 105) mm + thr<0.7 quality fakes
                    # shape: (shell=2 [95-100, 100-105], cat=3 [thr<0.7, C4_mismeas, C5_good], qual=2 [loose, tight])
                    c45_w = np.zeros((2, 3, 2), dtype=np.float64)
                    c45_n = np.zeros((2, 3, 2), dtype=np.int64)
                    for ch in tf.iterate(avail, step_size=500_000, library="np"):
                        sid = np.asarray(ch["sample_id"], dtype=np.int32)
                        isl = np.asarray(ch["is_lead"]) != 0
                        rm = np.asarray(ch["r_max"], dtype=np.float64)
                        ps = np.asarray(ch["prescale"], dtype=np.float64)
                        ps = np.where(np.isfinite(ps) & (ps > 0.0), ps, 1.0)
                        w_ev = (np.asarray(ch["weight"], dtype=np.float64) if "weight" in ch else np.ones_like(ps)) * ps
                        w_ev = np.where(np.isfinite(w_ev) & (w_ev > 0.0), w_ev, 0.0)
                        hdv = np.asarray(ch["has_down_veto"]) != 0
                        sc_ok = (~hdv) | (
                            (np.asarray(ch.get("v20_q", 100.0), dtype=np.float64) > 40.0)
                            & (np.asarray(ch.get("v21_q", 100.0), dtype=np.float64) > 40.0)
                            & (np.asarray(ch.get("tim_q", 100.0), dtype=np.float64) > 20.0)
                            & (np.asarray(ch.get("ps0_q", 10.0), dtype=np.float64) > 2.5)
                            & (np.asarray(ch.get("ps1_q", 10.0), dtype=np.float64) > 2.5)
                        )
                        nl = np.asarray(ch["n_layers"], dtype=np.int32)
                        nd = np.asarray(ch["ndof"], dtype=np.float64)
                        c2 = np.asarray(ch["chi2_ndf"], dtype=np.float64)
                        is_t = sc_ok & (nl >= 7) & np.isfinite(nd) & (nd >= 9.0) & np.isfinite(c2) & (c2 < 15.0)
                        is_l = sc_ok & (nl >= 6) & np.isfinite(nd) & (nd >= 6.0) & np.isfinite(c2) & (c2 < 20.0)

                        m_mu = isl & (sid < 300) & np.isfinite(rm) & (rm >= 0.0) & (rm < 220.0)
                        if np.any(m_mu):
                            ir = np.clip(np.searchsorted(eps_r_edges, rm[m_mu], side="right") - 1, 0, 13)
                            np.add.at(q_den, ir, ps[m_mu])
                            np.add.at(q_num, ir[is_t[m_mu]], ps[m_mu][is_t[m_mu]])

                        if {"pz0", "truth_hit_ratio", "truth_pdg", "truth_pz", "truth_q", "charge"}.issubset(ch.keys()):
                            pz0 = np.asarray(ch["pz0"], dtype=np.float64)
                            m_sh = is_l & np.isfinite(pz0) & (pz0 > 100.0) & np.isfinite(rm) & (rm >= 95.0) & (rm < 105.0) & (w_ev > 0.0)
                            if np.any(m_sh):
                                idx_s = np.flatnonzero(m_sh)
                                sh_i = (rm[idx_s] >= 100.0).astype(np.int32)
                                hr = np.asarray(ch["truth_hit_ratio"][idx_s], dtype=np.float64)
                                apdg = np.abs(np.asarray(ch["truth_pdg"][idx_s], dtype=np.int32))
                                tpz = np.asarray(ch["truth_pz"][idx_s], dtype=np.float64)
                                tq = np.asarray(ch["truth_q"][idx_s], dtype=np.int8)
                                qrec = np.asarray(ch["charge"][idx_s], dtype=np.int8)
                                rel_dp = np.where(np.isfinite(tpz), np.abs(pz0[idx_s] - tpz) / np.maximum(np.abs(tpz), 1.0), np.inf)
                                q_flip = (qrec != 0) & (tq != 0) & (qrec != tq)
                                is_fake_q = (~np.isfinite(hr)) | (hr < 0.7)
                                is_c4 = (~is_fake_q) & (apdg == 13) & ((~np.isfinite(tpz)) | (rel_dp > 0.5) | q_flip | (tpz < 50.0))
                                is_c5 = (~is_fake_q) & (apdg == 13) & (~is_c4)
                                t_sub = is_t[idx_s]
                                ws_sub = w_ev[idx_s]
                                for ci, cm in ((0, is_fake_q), (1, is_c4), (2, is_c5)):
                                    if np.any(cm):
                                        np.add.at(c45_w[:, ci, 0], sh_i[cm], ws_sub[cm])
                                        np.add.at(c45_n[:, ci, 0], sh_i[cm], 1)
                                        cmt = cm & t_sub
                                        if np.any(cmt):
                                            np.add.at(c45_w[:, ci, 1], sh_i[cmt], ws_sub[cmt])
                                            np.add.at(c45_n[:, ci, 1], sh_i[cmt], 1)

                    if np.sum(q_den) > 0.0:
                        arrays["qual_scint_den_r"] = q_den
                        arrays["qual_scint_num_r"] = q_num
                    arrays["c45_reff_w"] = c45_w
                    arrays["c45_reff_n"] = c45_n
                    c45_chk: dict[str, Any] = {}
                    for si, slbl in ((0, "95_100"), (1, "100_105")):
                        for ci, clbl in ((0, "thr_lt_0p7"), (1, "C4_muon_mismeas"), (2, "C5_good_muon")):
                            wl, wt = float(c45_w[si, ci, 0]), float(c45_w[si, ci, 1])
                            c45_chk[f"{slbl}__{clbl}"] = {
                                "w_loose": wl, "w_tight": wt,
                                "n_loose": int(c45_n[si, ci, 0]), "n_tight": int(c45_n[si, ci, 1]),
                                "r_eff": float(wt / wl) if wl > 0.0 else float("nan"),
                            }
                    meta["c4_vs_c5_reff_check"] = c45_chk

    # 2. `s228_data2224_merged.root` -> VR1 histos + B_fake CR histos + unblinded `t_ben_prd_ledger`
    d2224_root = Path(args.data2224_root) if args.data2224_root else (cache_dir / "s228_data2224_merged.root")
    if d2224_root.is_file():
        with uproot.open(d2224_root) as f:
            rm_c = np.zeros((3, 2, 2, 220), dtype=np.float64)
            rp_c = np.zeros((3, 2, 2, 20, 36), dtype=np.float64)
            ok_vr = False
            for ei, (etag, ename) in enumerate(zip(era3_tags, era3_names)):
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
                            ok_vr = True
                        if k2 in f:
                            rp_c[ei, si, vi] = np.asarray(f[k2].values(flow=False), dtype=np.float64)
            if ok_vr:
                arrays["data2224_vr1_rmax"] = rm_c
                arrays["data2224_vr1_rphi"] = rp_c
                meta["has_data2224_vr1"] = True

            if "bfake/h_bfake_cr_w0" in f:
                for k in ("w0", "w1", "w2"):
                    vals = np.asarray(f[f"bfake/h_bfake_cr_{k}"].values(flow=False), dtype=np.float64)
                    if vals.size != int(np.prod(bfake_shape)):
                        raise ValueError(f"h_bfake_cr_{k} size {vals.size} != {int(np.prod(bfake_shape))}")
                    arrays[f"data_bfake_{k}"] = vals.reshape(bfake_shape)
                tof_t = np.zeros((3, 60, 117), dtype=np.float64)
                tof_l = np.zeros((3, 60, 117), dtype=np.float64)
                for ie, era in enumerate(era3_tags):
                    if f"bfake/h_bck_tof_{era}" in f:
                        tof_t[ie] = np.asarray(f[f"bfake/h_bck_tof_{era}"].values(flow=False), dtype=np.float64)
                    if f"bfake/h_bck_tof_loose_{era}" in f:
                        tof_l[ie] = np.asarray(f[f"bfake/h_bck_tof_loose_{era}"].values(flow=False), dtype=np.float64)
                arrays["data_bck_tof_tight"] = tof_t
                arrays["data_bck_tof_loose"] = tof_l
                arrays["has_data2224"] = np.array(1, dtype=np.int8)
                meta["has_data2224"] = True
            else:
                arrays["has_data2224"] = np.array(0, dtype=np.int8)

            if "t_ben_prd_ledger" in f:
                tl = f["t_ben_prd_ledger"]
                lcols = [c for c in ("run", "period_id", "sel_mask", "pz0", "theta", "r_vn", "r_max", "r_ift",
                                     "charge", "q0_raw", "q1_raw", "q0_red", "q1_red") if c in tl.keys()]
                la = tl.arrays(lcols, library="np")
                max_run = int(np.max(la["run"])) if len(la.get("run", ())) > 0 else 0
                if max_run > MAX_UNBLINDED_RUN_2224:
                    raise RuntimeError(f"BLINDING ABORT: t_ben_prd_ledger has run={max_run} > {MAX_UNBLINDED_RUN_2224}!")
                for c, v in la.items():
                    arrays[f"ledger__{c}"] = np.asarray(v)
                meta["has_data2224_ledger"] = True
                meta["max_run_2224_ledger"] = max_run

    # 3. `s229_mfis_pilot_merged.root` (`s229_pilot` — exact #1264 finalized branch list!)
    pilot_root = Path(args.pilot_root) if args.pilot_root else (cache_dir / "s229_mfis_pilot_merged.root")
    if pilot_root.is_file():
        with uproot.open(pilot_root) as f:
            if "s229_pilot" in f:
                tp = f["s229_pilot"]
                pcols = (
                    "run", "event_id", "stratum_id", "is_calonu_geom", "is_canary", "e_band", "pos_mode_id",
                    "truth_pdg", "has_truth_st", "longTracks", "has_lead_track", "charge",
                    "n_meas", "n_layers", "n_hits_st0", "in_station0", "hit_set",
                    "longTracks_4st", "has_lead_4st", "charge_4st", "n_meas_4st", "n_layers_4st",
                    "in_st0_4st", "n_s0_sides_4st", "hit_set_4st",
                    "log_q_stratum_slope", "log_q_mfis_slope", "log_q_mfis_asin",
                    "truth_e_gev", "truth_px_gev", "truth_py_gev", "truth_pz_gev",
                    "truth_vx_mm", "truth_vy_mm", "truth_vz_mm", "truth_tx", "truth_ty", "truth_sx", "truth_sy",
                    "truth_r_max_wall", "truth_r_max_s123", "truth_hit_ratio",
                    "p0_gev", "pz0_gev", "px0_gev", "py0_gev", "p1_gev", "pz1_gev", "px1_gev", "py1_gev",
                    "ndof", "chi2", "chi2_ndf", "theta_mrad", "phi_rad",
                    "r_max", "r_ift", "x_ift", "y_ift", "r_vn", "x_vn", "y_vn",
                    "q0_raw", "q1_raw", "q0_red", "q1_red",
                    "gm0_q_raw", "gm1_q_raw", "v20_q", "v21_q", "tim_q_match", "ps0_q", "ps1_q",
                    "p0_4st", "pz0_4st", "px0_4st", "py0_4st", "px1_4st", "py1_4st", "pz1_4st",
                    "ndof_4st", "chi2_ndf_4st", "r_max_4st", "r_ift_4st", "x_ift_4st", "y_ift_4st",
                    "r_vn_4st", "x_vn_4st", "y_vn_4st", "thr_4st",
                    "seg0_x", "seg0_y", "seg1_x", "seg1_y", "seg2_x", "seg2_y", "seg3_x", "seg3_y",
                )
                avail_p = [c for c in pcols if c in tp.keys()]
                for c, arr in tp.arrays(avail_p, library="np").items():
                    arrays[f"pilot__{c}"] = np.asarray(arr)
                meta["has_mfis_pilot"] = True
                meta["n_pilot_entries"] = int(tp.num_entries)

    meta["extract_wall_s"] = round(time.perf_counter() - t0, 3)
    arrays["meta_json"] = np.array(json.dumps(_sanitize_json_local(meta), sort_keys=True, allow_nan=False), dtype=np.str_)
    np.savez_compressed(out_npz, **arrays)
    print(
        f"[S229-WP3:extract] Wrote {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB) in {meta['extract_wall_s']:.2f} s | "
        f"mc_groups={len(meta['mc_sample_groups'])}, data2224_vr1={meta['has_data2224_vr1']}, "
        f"ledger={meta['has_data2224_ledger']}, pilot={meta['has_mfis_pilot']} (n={meta['n_pilot_entries']})"
    )
    return meta


# ---------------------------------------------------------------------------
# 4. In-Memory Patched IEEE-754 FP64 GPU/CPU Ray-Tracer (`int yoke_mode` + P0 Kernel)
# ---------------------------------------------------------------------------
_CUDA_S229_BFIELD_AND_RB_SUFFIX = r"""
__device__ __forceinline__ void s229_eval_total_bfield(
    double x, double y, double z,
    const double* __restrict__ bx_tbl,
    const double* __restrict__ by_tbl,
    const double* __restrict__ bz_tbl,
    int nx, int ny, int nz,
    double dx, double dy, double dz,
    int yoke_mode, double calypso_zero_b,
    double &bx_tot, double &by_tot, double &bz_tot
) {
    double ax = fabs(x);
    double ay = fabs(y);
    double r = sqrt(x * x + y * y);
    bool in_table = (yoke_mode == 0) ? (ax <= 100.0 && ay <= 100.0) : (ax <= 100.0 && ay <= 100.0 && r <= 100.0);

    if (in_table) {
        double z_loc = z - 637.4;
        double z_tbl = 0.0;
        double axial_sign = 1.0;
        double decay = 1.0;

        if (z_loc < -2200.0) {
            z_tbl = 700.0;
            axial_sign = 1.0;
            decay = 0.5 * erfc(0.0088 * (-z_loc - 2200.0));
        } else if (z_loc < -1450.0) {
            z_tbl = 2900.0 + z_loc;
            axial_sign = 1.0;
        } else if (z_loc <= 0.0) {
            z_tbl = -z_loc;
            axial_sign = -1.0;
        } else if (z_loc <= 1200.0) {
            z_tbl = z_loc;
            axial_sign = 1.0;
        } else if (z_loc <= 1700.0) {
            z_tbl = 2400.0 - z_loc;
            axial_sign = -1.0;
        } else {
            z_tbl = 700.0;
            axial_sign = -1.0;
            decay = 0.5 * erfc(0.0088 * (z_loc - 1700.0));
        }

        double max_z = dz * static_cast<double>(nz - 1);
        if (z_tbl < 0.0) z_tbl = 0.0;
        if (z_tbl > max_z) z_tbl = max_z;

        double fx = ax / dx;
        double fy = ay / dy;
        double fz = z_tbl / dz;
        int ix = static_cast<int>(fx);
        int iy = static_cast<int>(fy);
        int iz = static_cast<int>(fz);
        if (ix >= nx - 1) ix = nx - 2;
        if (iy >= ny - 1) iy = ny - 2;
        if (iz >= nz - 1) iz = nz - 2;
        double tx = fx - static_cast<double>(ix);
        double ty = fy - static_cast<double>(iy);
        double tz = fz - static_cast<double>(iz);
        if (tx < 0.0) tx = 0.0; if (tx > 1.0) tx = 1.0;
        if (ty < 0.0) ty = 0.0; if (ty > 1.0) ty = 1.0;
        if (tz < 0.0) tz = 0.0; if (tz > 1.0) tz = 1.0;

        int stride_y = nz;
        int stride_x = ny * nz;
        int i000 = ix * stride_x + iy * stride_y + iz;
        int i001 = i000 + 1;
        int i010 = i000 + stride_y;
        int i011 = i010 + 1;
        int i100 = i000 + stride_x;
        int i101 = i100 + 1;
        int i110 = i100 + stride_y;
        int i111 = i110 + 1;

        double w000 = (1.0 - tx) * (1.0 - ty) * (1.0 - tz);
        double w001 = (1.0 - tx) * (1.0 - ty) * tz;
        double w010 = (1.0 - tx) * ty * (1.0 - tz);
        double w011 = (1.0 - tx) * ty * tz;
        double w100 = tx * (1.0 - ty) * (1.0 - tz);
        double w101 = tx * (1.0 - ty) * tz;
        double w110 = tx * ty * (1.0 - tz);
        double w111 = tx * ty * tz;

        double bxt = w000*bx_tbl[i000] + w001*bx_tbl[i001] + w010*bx_tbl[i010] + w011*bx_tbl[i011]
                   + w100*bx_tbl[i100] + w101*bx_tbl[i101] + w110*bx_tbl[i110] + w111*bx_tbl[i111];
        double byt = w000*by_tbl[i000] + w001*by_tbl[i001] + w010*by_tbl[i010] + w011*by_tbl[i011]
                   + w100*by_tbl[i100] + w101*by_tbl[i101] + w110*by_tbl[i110] + w111*by_tbl[i111];
        double bzt = w000*bz_tbl[i000] + w001*bz_tbl[i001] + w010*bz_tbl[i010] + w011*bz_tbl[i011]
                   + w100*bz_tbl[i100] + w101*bz_tbl[i101] + w110*bz_tbl[i110] + w111*bz_tbl[i111];

        double sgn_x = (x < 0.0) ? -1.0 : 1.0;
        double sgn_y = (y < 0.0) ? -1.0 : 1.0;
        bx_tot = decay * sgn_x * sgn_y * bxt;
        by_tot = decay * byt;
        bz_tot = decay * sgn_y * axial_sign * bzt;
        return;
    }

    if (yoke_mode == 0) {
        // Matches Calypso FaserFieldCache.h:160-161 (+1e-5 T sentinel outside |x|<=100 && |y|<=100)
        bx_tot = calypso_zero_b;
        by_tot = calypso_zero_b;
        bz_tot = calypso_zero_b;
        return;
    }

    double bx0, by0, bx1, by1, bx2, by2;
    eval_halbach_wall_dipole(x, y, z - (-815.3), 750.0, bx0, by0);
    eval_halbach_wall_dipole(x, y, z - 637.4, 500.0, bx1, by1);
    eval_halbach_wall_dipole(x, y, z - 1837.4, 500.0, bx2, by2);
    bx_tot = bx0 + bx1 + bx2;
    by_tot = by0 + by1 + by2;
    bz_tot = 0.0;
}

__device__ __forceinline__ double s229_wafer_margin(double x, double y) {
    double ax = fabs(x), ay = fabs(y);
    double d = 128.10 - ax;
    double d1 = 127.12 - ay; if (d1 < d) d = d1;
    double d2 = ax - 1.0;    if (d2 < d) d = d2;
    double d3 = ay - 1.0;    if (d3 < d) d = d3;
    double d4 = fabs(ay - 63.56) - 1.0; if (d4 < d) d = d4;
    return d;
}

__device__ __forceinline__ void s229_mcs_eloss(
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

__device__ __forceinline__ int s229_find_bin(double v, const double* __restrict__ e, int nb) {
    if (v < e[0]) return 0;
    for (int i = 0; i < nb; ++i) { if (v < e[i + 1]) return i; }
    return nb - 1;
}

__device__ __forceinline__ double s229_draw_student_t(unsigned long long &rng, double nu_d, double z0) {
    int nu = static_cast<int>(nu_d + 0.5);
    if (nu < 2) nu = 2;
    if (nu > 30) nu = 30;
    double c2 = 0.0;
    int pairs = nu / 2;
    for (int i = 0; i < pairs; ++i) {
        double a, b;
        rng_gauss2(rng, a, b);
        c2 += a * a + b * b;
    }
    if ((nu & 1) != 0) {
        double a, b;
        rng_gauss2(rng, a, b);
        c2 += a * a;
    }
    double denom = sqrt(c2 / static_cast<double>(nu));
    return (denom > 1e-12) ? (z0 / denom) : z0;
}

__global__ void s229_rb_raytrace_f2_fp64(
    int n_rays, long long idx_offset, int k_rb, int is_calonu, int yoke_mode, unsigned long long seed_base,
    double cn_eff_x0, double cn_dedx, double bend_asym, double calypso_zero_b, double b_rem_t, double by0_t,
    const double* __restrict__ x0_in, const double* __restrict__ y0_in,
    const double* __restrict__ tx0_in, const double* __restrict__ ty0_in,
    const double* __restrict__ p0_in, const double* __restrict__ q_in,
    const double* __restrict__ bx_tbl, const double* __restrict__ by_tbl, const double* __restrict__ bz_tbl,
    int nx, int ny, int nz, double dx, double dy, double dz_tbl,
    double vn_xl, double vn_xr, double vn_yb, double vn_yt,
    const double* __restrict__ eps_lut, const double* __restrict__ eps_cuts,
    const double* __restrict__ re, const double* __restrict__ pe, const double* __restrict__ te,
    const double* __restrict__ rk_edges, int n_rk,
    const double* __restrict__ kp_tbl, const double* __restrict__ dth_tbl,
    double* __restrict__ out_f20, double* __restrict__ out_vr22,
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

    double acc_f[8];
    for (int j = 0; j < 8; ++j) acc_f[j] = 0.0;
    double acc_vr[22];
    for (int j = 0; j < 22; ++j) acc_vr[j] = 0.0;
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
                s229_mcs_eloss(x, y, tx, ty, p, box_dz, bx0, bde, asgn, rng);
            }
        }
        double dz_pb = -1744.65 - z; x += tx * dz_pb; y += ty * dz_pb; z = -1744.65;
        for (int s = 0; s < 2; ++s) {
            double xm = x + 0.5 * tx * 50.0, ym = y + 0.5 * ty * 50.0;
            x += tx * 50.0; y += ty * 50.0; z += 50.0;
            if (xm >= -200.0 && xm <= 200.0 && ym >= -175.0 && ym <= 175.0) {
                s229_mcs_eloss(x, y, tx, ty, p, 50.0, 5.612, 0.00127, asgn, rng);
            }
        }
        double dz_v2 = -1609.65 - z; x += tx * dz_v2; y += ty * dz_v2; z = -1609.65;
        double xs1 = 0.0, ys1 = 0.0, xs2 = 0.0, ys2 = 0.0, r_s1 = 0.0, r_s2 = 0.0;
        double tx_s1 = tx, ty_s1 = ty, p_s1 = p;
        bool got1 = false, got2 = false;
        int n_d12 = 0, n_wall_d12 = 0;
        for (int s = 0; s < 40; ++s) {
            double zn = z + mag_dz, zm = z + 0.5 * mag_dz;
            double xm = x + 0.5 * tx * mag_dz, ym = y + 0.5 * ty * mag_dz;
            double bx, by, bz;
            s229_eval_total_bfield(xm, ym, zm, bx_tbl, by_tbl, bz_tbl, nx, ny, nz, dx, dy, dz_tbl, yoke_mode, calypso_zero_b, bx, by, bz);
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
            bool in_d0 = (zm >= -1565.3 && zm <= -65.3);
            bool in_d12 = ((zm >= 137.4 && zm <= 1137.4) || (zm >= 1337.4 && zm <= 2337.4));
            if (in_d12) {
                n_d12 += 1;
                double rm12 = sqrt(xm * xm + ym * ym);
                if (rm12 >= 100.0 && rm12 <= 215.0) n_wall_d12 += 1;
            }
            if (in_d0 || in_d12) {
                double rm = sqrt(xm * xm + ym * ym);
                if (rm >= 100.0 && rm <= 215.0) s229_mcs_eloss(x, y, tx, ty, p, mag_dz, 14.5, 0.00105, asgn, rng);
            }
        }
        double xs3 = x, ys3 = y, r_s3 = sqrt(xs3 * xs3 + ys3 * ys3);
        double r_max = (r_s1 > r_s2 ? r_s1 : r_s2);
        if (r_s3 > r_max) r_max = r_s3;
        double f_wall = (n_d12 > 0) ? (static_cast<double>(n_wall_d12) / static_cast<double>(n_d12)) : 0.0;

        // Embedded P0 curvature + S1-angle response kernel smearing (independent deterministic PRNG sub-stream)
        unsigned long long rng_k = seed_base ^ ((gidx * 128ULL + static_cast<unsigned long long>(kk) + 0x55AA55ULL) * 0xbf58476d1ce4e5b9ULL);
        int ir_k = s229_find_bin(r_max, rk_edges, n_rk);
        int ie_k = (p_s1 >= 100.0) ? 1 : 0;
        int kp_off = (ir_k * 2 + ie_k) * 6;
        double w_kink = kp_tbl[kp_off + 0];
        double a_eff  = kp_tbl[kp_off + 1];
        double s_core = kp_tbl[kp_off + 2];
        double a_kink = kp_tbl[kp_off + 3];
        double s_kink = kp_tbl[kp_off + 4];
        double nu_k   = kp_tbl[kp_off + 5];
        double k_true = q / (p_s1 > 0.5 ? p_s1 : 0.5);
        double u_k = rng_uniform01(rng_k);
        double gk0, gk1;
        rng_gauss2(rng_k, gk0, gk1);
        double k_reco;
        if (u_k < w_kink) {
            double t_draw = s229_draw_student_t(rng_k, nu_k, gk0);
            k_reco = a_kink * k_true + s_kink * t_draw;
        } else {
            k_reco = a_eff * k_true + s_core * gk0;
        }
        if (yoke_mode == 1 && f_wall > 0.0 && r_max > 100.0 && r_max <= 235.0) {
            double phi_s1 = atan2(ys1, xs1);
            double ln_rr = (r_max < 215.0) ? log(215.0 / r_max) : 0.0;
            double dec = (r_max > 215.0) ? exp(-(r_max - 215.0) / 18.0) : 1.0;
            double by_k2 = dec * b_rem_t * (0.5 * (1.0 + cos(2.0 * phi_s1)) - ln_rr);
            k_reco += f_wall * (by_k2 / by0_t) * k_true;
        }
        double q_reco = (k_reco >= 0.0) ? 1.0 : -1.0;
        double ak_rec = fabs(k_reco);
        double p_reco = (ak_rec > 2.0e-4) ? (1.0 / ak_rec) : 5000.0;
        if (p_reco < 0.5) p_reco = 0.5;
        if (p_reco > 5000.0) p_reco = 5000.0;

        int dth_off = (ir_k * 2 + ie_k) * 4;
        double w_th = dth_tbl[dth_off + 0];
        double st_c = dth_tbl[dth_off + 1];
        double st_t = dth_tbl[dth_off + 2];
        double gd0, gd1;
        rng_gauss2(rng_k, gd0, gd1);
        double st_use = (rng_uniform01(rng_k) < w_th) ? st_t : st_c;
        double tx_rec = tx_s1 + st_use * gd0;
        double ty_rec = ty_s1 + st_use * gd1;
        double th_m = atan(sqrt(tx_rec * tx_rec + ty_rec * ty_rec)) * 1000.0;
        double pz_rec = p_reco / sqrt(1.0 + tx_rec * tx_rec + ty_rec * ty_rec);

        // D0 bore RK2 back-extrapolation with RECO (q_reco, p_reco, tx_rec, ty_rec): S1 (47.4) -> IFT (-1609.65) -> VN (-3112.0)
        double xb = xs1, yb = ys1, txb = tx_rec, tyb = ty_rec, zb = 47.4;
        for (int sb = 0; sb < 16; ++sb) {
            double zbm = zb + 0.5 * back_dz;
            double xbm = xb + 0.5 * txb * back_dz, ybm = yb + 0.5 * tyb * back_dz;
            double bbx, bby, bbz;
            s229_eval_total_bfield(xbm, ybm, zbm, bx_tbl, by_tbl, bz_tbl, nx, ny, nz, dx, dy, dz_tbl, yoke_mode, calypso_zero_b, bbx, bby, bbz);
            double kmb = (q_reco * 0.299792458e-3 / p_reco) * sqrt(1.0 + txb * txb + tyb * tyb);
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

        double dm = s229_wafer_margin(xs1, ys1);
        double dm2 = s229_wafer_margin(xs2, ys2); if (dm2 < dm) dm = dm2;
        double dm3 = s229_wafer_margin(xs3, ys3); if (dm3 < dm) dm = dm3;
        double p2 = (dm >= 0.0) ? 1.0 : ((dm > -4.0) ? 0.02 * exp(dm / 1.5) : 0.0);
        double p_lt1 = 0.0, p_tht = 0.0;
        if (vn_miss && p2 > 0.0) {
            int ir = s229_find_bin(r_max, re, 14), ip = s229_find_bin(pz_rec, pe, 8), it = s229_find_bin(th_m, te, 6);
            double cph = (r_s1 > 1e-6) ? (xs1 / r_s1) : 0.0;
            double bm = 1.0 + bend_asym * q * cph * (100.0 / (p_s1 > 25.0 ? p_s1 : 25.0));
            if (bm < 0.70) bm = 0.70; if (bm > 1.30) bm = 1.30;
            double er = eps_lut[(ir * 8 + ip) * 6 + it] * bm;
            if (er < 0.0) er = 0.0; if (er > 1.0) er = 1.0;
            p_lt1 = p2 * er;
            p_tht = p_lt1 * eps_cuts[ir];
        }
        if (kk == 0) {
            k0_kin[0] = r_max; k0_kin[1] = r_ift_e; k0_kin[2] = r_vn_e; k0_kin[3] = th_m; k0_kin[4] = pz_rec;
            k0_kin[5] = xs1; k0_kin[6] = ys1; k0_kin[7] = q_reco; k0_kin[8] = p_tht;
            k0_kin[9] = f_wall; k0_kin[10] = p_s1; k0_kin[11] = p_lt1;
        }
        acc_f[0] += p_lt1;
        acc_f[1] += p_tht;
        if (p_tht > 0.0 && pz_rec > 100.0) {
            bool base_sr = (r_ift_e < 95.0 && r_vn_e < 120.0 && th_m < 25.0);
            if (base_sr && r_max < 95.0) acc_f[2] += p_tht;
            if (base_sr && r_max < 100.0) acc_f[3] += p_tht;
            if (base_sr && r_max < 105.0) acc_f[4] += p_tht;
            if (base_sr && r_max >= 95.0 && r_max < 105.0) acc_f[5] += p_tht;
            if (r_max < 210.0 && r_ift_e < 180.0 && d_vn_e >= 65.0 && d_box_e >= 55.0 && th_m < 45.0) acc_f[6] += p_tht;
            if (r_max < 210.0 && r_ift_e < 95.0 && r_vn_e < 110.0 && th_m < 45.0) acc_f[7] += p_tht;
        }
        if (p_lt1 > 0.0) {
            bool in_sr = (pz_rec > 100.0 && r_max < 95.0 && r_ift_e < 95.0 && r_vn_e < 120.0 && th_m < 25.0);
            bool in_out = (r_max >= 165.0 || r_ift_e >= 155.0 || th_m >= 85.0 || r_vn_e >= 165.0);
            bool in_ed = (pz_rec > 100.0 && r_max < 95.0 && r_ift_e < 95.0 && th_m < 25.0 && r_vn_e >= 120.0 && r_vn_e < 180.0);
            bool in_hl = (pz_rec > 100.0 && r_max < 135.0 && r_ift_e < 135.0 && th_m < 55.0 && r_vn_e >= 120.0 && r_vn_e < 280.0);
            bool in_ul = (pz_rec >= 12.0 && pz_rec <= 40.0);
            if (pz_rec > 100.0 && (!in_ed) && (!in_hl)) {
                if (r_max >= 165.0 && r_max < 200.0) {
                    int b = static_cast<int>((r_max - 165.0) / 7.0); if (b >= 0 && b < 5) acc_vr[b] += p_lt1;
                }
                if (gm_mask != 0 && (!in_sr) && r_max >= 100.0 && r_max < 150.0) {
                    int b = static_cast<int>((r_max - 100.0) / 12.5); if (b >= 0 && b < 4) acc_vr[5 + b] += p_lt1;
                }
            }
            if (gm_mask != 0 && (!in_sr) && (!in_out) && (!in_ed) && (!in_hl) && (!in_ul) && pz_rec >= 25.0) {
                int c_gm = (gm_mask == 1) ? 0 : ((gm_mask == 2) ? 1 : 2);
                acc_vr[9 + c_gm] += p_lt1;
                if (pz_rec <= 100.0) acc_vr[19 + c_gm] += p_lt1;
            }
            if (pz_rec > 100.0 && r_max >= 100.0 && r_max < 200.0) {
                const double e22[8] = {100.0, 110.0, 120.0, 135.0, 150.0, 165.0, 180.0, 200.0};
                acc_vr[12 + s229_find_bin(r_max, e22, 7)] += p_lt1;
            }
        }
    }
    for (int j = 0; j < 8; ++j) out_f20[idx * 20 + j] = acc_f[j] * inv_k;
    for (int j = 0; j < 12; ++j) out_f20[idx * 20 + 8 + j] = k0_kin[j];
    for (int j = 0; j < 22; ++j) out_vr22[idx * 22 + j] = acc_vr[j] * inv_k;
}

}
"""

_S229_CUDA_SRC_CACHE: str | None = None
_S229_CP_MOD: Any = None
_S229_CP_KERN: Any = None
_S229_CP_TRIED: bool = False
_S229_CP_ERR: str = ""


def build_s229_cuda_source() -> str:
    global _S229_CUDA_SRC_CACHE
    if _S229_CUDA_SRC_CACHE is None:
        from s227_mfmc_geom_muon import _CUDA_RAYTRACER_SRC as _S227_CUDA_SRC

        cut_idx = _S227_CUDA_SRC.index("__device__ __forceinline__ void eval_total_bfield")
        prefix = _S227_CUDA_SRC[:cut_idx].replace("[r_in, r_out)", "[r_in, r_out]")
        src = prefix + _CUDA_S229_BFIELD_AND_RB_SUFFIX
        # Strict ASCII-only verification before NVRTC
        if not src.isascii():
            raise ValueError("Non-ASCII character detected in concatenated S229 CUDA source!")
        _S229_CUDA_SRC_CACHE = src
    return _S229_CUDA_SRC_CACHE


def _load_s229_rb_kernel() -> tuple[Any, Any] | None:
    global _S229_CP_MOD, _S229_CP_KERN, _S229_CP_TRIED, _S229_CP_ERR
    if _S229_CP_TRIED:
        return (_S229_CP_MOD, _S229_CP_KERN) if _S229_CP_KERN is not None else None
    _S229_CP_TRIED = True
    try:
        import cupy as cp  # type: ignore

        if cp.cuda.runtime.getDeviceCount() <= 0:
            _S229_CP_ERR = "No CUDA device detected (getDeviceCount() <= 0)"
            return None
        mod = cp.RawModule(code=build_s229_cuda_source(), options=("-std=c++17", "--fmad=false"))
        _S229_CP_MOD, _S229_CP_KERN = cp, mod.get_function("s229_rb_raytrace_f2_fp64")
        _S229_CP_ERR = ""
        return (_S229_CP_MOD, _S229_CP_KERN)
    except Exception as exc:
        _S229_CP_ERR = f"{type(exc).__name__}: {exc}"
        print(f"[S229-WP3:cuda] Failed to load/compile s229_rb_raytrace_f2_fp64: {_S229_CP_ERR}", file=sys.stderr)
        return None


def eval_total_bfield_s229_cpu(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, ft: Any, *,
    yoke_mode: int = 0, calypso_zero_b: float = CALYPSO_ZERO_B_T,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 1:1 IEEE-754 FP64 CPU mirror of CUDA `s229_eval_total_bfield`."""
    from s227_mfmc_geom_muon import (
        DIPOLE_0_LEN_MM, DIPOLE_0_ZC_MM, DIPOLE_1_LEN_MM, DIPOLE_1_ZC_MM,
        DIPOLE_2_LEN_MM, DIPOLE_2_ZC_MM, _eval_halbach_wall_dipole_cpu,
    )

    n = int(x.shape[0])
    bx_tot = np.zeros(n, dtype=np.float64)
    by_tot = np.zeros(n, dtype=np.float64)
    bz_tot = np.zeros(n, dtype=np.float64)
    ax, ay = np.abs(x), np.abs(y)
    r = np.sqrt(x * x + y * y)
    m_tbl = ((ax <= 100.0) & (ay <= 100.0)) if yoke_mode == 0 else ((ax <= 100.0) & (ay <= 100.0) & (r <= 100.0))

    if np.any(m_tbl):
        xb, yb, zb = x[m_tbl], y[m_tbl], z[m_tbl]
        axb, ayb = ax[m_tbl], ay[m_tbl]
        z_loc = zb - 637.4
        z_tbl = np.zeros_like(z_loc)
        axial_sign = np.ones_like(z_loc)
        decay = np.ones_like(z_loc)
        c0 = z_loc < -2200.0
        c1 = (~c0) & (z_loc < -1450.0)
        c2 = (~c0) & (~c1) & (z_loc <= 0.0)
        c3 = (~c0) & (~c1) & (~c2) & (z_loc <= 1200.0)
        c4 = (~c0) & (~c1) & (~c2) & (~c3) & (z_loc <= 1700.0)
        c5 = ~(c0 | c1 | c2 | c3 | c4)
        z_tbl = np.where(c0, 700.0, z_tbl)
        decay = np.where(c0, 0.5 * erfc(0.0088 * (-z_loc - 2200.0)), decay)
        z_tbl = np.where(c1, 2900.0 + z_loc, z_tbl)
        z_tbl = np.where(c2, -z_loc, z_tbl)
        axial_sign = np.where(c2, -1.0, axial_sign)
        z_tbl = np.where(c3, z_loc, z_tbl)
        z_tbl = np.where(c4, 2400.0 - z_loc, z_tbl)
        axial_sign = np.where(c4, -1.0, axial_sign)
        z_tbl = np.where(c5, 700.0, z_tbl)
        axial_sign = np.where(c5, -1.0, axial_sign)
        decay = np.where(c5, 0.5 * erfc(0.0088 * (z_loc - 1700.0)), decay)
        z_tbl = np.clip(z_tbl, 0.0, ft.dz_mm * float(ft.nz - 1))

        fx, fy, fz = axb / ft.dx_mm, ayb / ft.dy_mm, z_tbl / ft.dz_mm
        ix = np.minimum(fx.astype(np.int64), ft.nx - 2)
        iy = np.minimum(fy.astype(np.int64), ft.ny - 2)
        iz = np.minimum(fz.astype(np.int64), ft.nz - 2)
        tx = np.clip(fx - ix, 0.0, 1.0)
        ty = np.clip(fy - iy, 0.0, 1.0)
        tz = np.clip(fz - iz, 0.0, 1.0)
        w000 = (1.0 - tx) * (1.0 - ty) * (1.0 - tz)
        w001 = (1.0 - tx) * (1.0 - ty) * tz
        w010 = (1.0 - tx) * ty * (1.0 - tz)
        w011 = (1.0 - tx) * ty * tz
        w100 = tx * (1.0 - ty) * (1.0 - tz)
        w101 = tx * (1.0 - ty) * tz
        w110 = tx * ty * (1.0 - tz)
        w111 = tx * ty * tz

        def _tri(arr: np.ndarray) -> np.ndarray:
            return (
                w000 * arr[ix, iy, iz] + w001 * arr[ix, iy, iz + 1]
                + w010 * arr[ix, iy + 1, iz] + w011 * arr[ix, iy + 1, iz + 1]
                + w100 * arr[ix + 1, iy, iz] + w101 * arr[ix + 1, iy, iz + 1]
                + w110 * arr[ix + 1, iy + 1, iz] + w111 * arr[ix + 1, iy + 1, iz + 1]
            )

        sgn_x = np.where(xb < 0.0, -1.0, 1.0)
        sgn_y = np.where(yb < 0.0, -1.0, 1.0)
        bx_tot[m_tbl] = decay * sgn_x * sgn_y * _tri(ft.bx)
        by_tot[m_tbl] = decay * _tri(ft.by)
        bz_tot[m_tbl] = decay * sgn_y * axial_sign * _tri(ft.bz)

    m_out = ~m_tbl
    if np.any(m_out):
        if yoke_mode == 0:
            cz_v = float(calypso_zero_b)
            bx_tot[m_out] = cz_v
            by_tot[m_out] = cz_v
            bz_tot[m_out] = cz_v
        else:
            xw, yw, zw = x[m_out], y[m_out], z[m_out]
            bx0, by0 = _eval_halbach_wall_dipole_cpu(xw, yw, zw - DIPOLE_0_ZC_MM, 0.5 * DIPOLE_0_LEN_MM)
            bx1, by1 = _eval_halbach_wall_dipole_cpu(xw, yw, zw - DIPOLE_1_ZC_MM, 0.5 * DIPOLE_1_LEN_MM)
            bx2, by2 = _eval_halbach_wall_dipole_cpu(xw, yw, zw - DIPOLE_2_ZC_MM, 0.5 * DIPOLE_2_LEN_MM)
            bx_tot[m_out] = bx0 + bx1 + bx2
            by_tot[m_out] = by0 + by1 + by2
    return bx_tot, by_tot, bz_tot


def _draw_student_t_cpu_vec(rng: np.ndarray, nu_arr: np.ndarray, z0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from s227_mfmc_geom_muon import _rng_gauss2_vec

    nu_i = np.clip(np.floor(nu_arr + 0.5).astype(np.int32), 2, 30)
    out = z0.copy()
    s_cur = rng.copy()
    for nu_val in np.unique(nu_i):
        m = nu_i == nu_val
        if not np.any(m):
            continue
        sm = s_cur[m]
        c2 = np.zeros(int(np.count_nonzero(m)), dtype=np.float64)
        for _ in range(int(nu_val) // 2):
            sm, a, b = _rng_gauss2_vec(sm)
            c2 += a * a + b * b
        if (int(nu_val) & 1) != 0:
            sm, a, _ = _rng_gauss2_vec(sm)
            c2 += a * a
        s_cur[m] = sm
        denom = np.sqrt(c2 / float(nu_val))
        out[m] = np.where(denom > 1.0e-12, z0[m] / np.where(denom > 1.0e-12, denom, 1.0), z0[m])
    return s_cur, out


def _unpack_s229_rb_outputs(f20: np.ndarray, vr22: np.ndarray, vnm: np.ndarray, gmm: np.ndarray) -> dict[str, np.ndarray]:
    f_cols = (
        "g_lt1", "g_tight", "g_wp0", "g_r100", "g_r105", "g_shell", "g_wp1", "g_wp2",
        "r_max_k0", "r_ift_k0", "r_vn_k0", "theta_k0", "pz0_k0", "x_s1_k0", "y_s1_k0",
        "q_reco_k0", "p_tht_k0", "f_wall_k0", "p_s1_k0", "p_lt1_k0",
    )
    out = {c: f20[:, i].copy() for i, c in enumerate(f_cols)}
    out["g_vr1_out5"] = vr22[:, 0:5].copy()
    out["g_vr1_gm4"] = vr22[:, 5:9].copy()
    out["g_vr2_ex3"] = vr22[:, 9:12].copy()
    out["g_vr1_2224_7"] = vr22[:, 12:19].copy()
    out["g_vr2_lowE3"] = vr22[:, 19:22].copy()
    out["vn_miss"] = vnm
    out["gm_mask"] = gmm
    return out


def raytrace_s229_rb_cpu_fp64(
    x0: np.ndarray, y0: np.ndarray, tx0: np.ndarray, ty0: np.ndarray, p0: np.ndarray, q: np.ndarray,
    ft: Any, eps_lut: np.ndarray, eps_cuts: np.ndarray, kernel: Mapping[str, Any], *,
    k_rb: int = 32, is_calonu: bool = False, yoke_mode: int = 0, seed_base: int = 2292026,
    vn_edges: tuple[float, float, float, float] | None = None, bend_asym: float = 0.0,
    use_4st_kernel: bool = False,
) -> dict[str, np.ndarray]:
    from s227_mfmc_geom_muon import _rng_gauss2_vec, _rng_uniform01_vec
    from s228_p1_epsreco_and_vr_closure import (
        CALONU_S228_DEDX, CALONU_S228_EFF_X0_MM, EPS4_PZ_EDGES, EPS4_R_EDGES, EPS4_TH_EDGES,
        FASERNU_S228_DEDX, FASERNU_S228_EFF_X0_MM, VN_CAD_EDGES, _mcs_cpu_anti,
        VR1_2224_EDGES, signed_wafer_margin_mm,
    )

    ve = VN_CAD_EDGES if vn_edges is None else vn_edges
    n = int(len(x0))
    xi, yi = np.asarray(x0, dtype=np.float64), np.asarray(y0, dtype=np.float64)
    txi, tyi = np.asarray(tx0, dtype=np.float64), np.asarray(ty0, dtype=np.float64)
    pi, qv = np.asarray(p0, dtype=np.float64), np.asarray(q, dtype=np.float64)
    vxl, vxr, vyb, vyt = [float(v) for v in ve]
    xv0, yv0, xv1, yv1 = xi + txi * 77.5, yi + tyi * 77.5, xi + txi * 98.5, yi + tyi * 98.5
    h0 = (xv0 >= vxl) & (xv0 <= vxr) & (yv0 >= vyb) & (yv0 <= vyt)
    h1 = (xv1 >= vxl) & (xv1 <= vxr) & (yv1 >= vyb) & (yv1 <= vyt)
    vn_miss = (~h0) & (~h1)
    xgm, ygm = xi + txi * 150.0, yi + tyi * 150.0
    g0 = (xgm >= vxl - 20.0) & (xgm <= vxr + 20.0) & (ygm >= vyt - 5.0) & (ygm <= vyt + 160.0)
    g1 = (xgm >= vxr - 5.0) & (xgm <= vxr + 160.0) & (ygm >= vyb - 20.0) & (ygm <= vyt + 20.0)
    gmm = np.where(g0, 1, 0) | np.where(g1, 2, 0)

    rk_e = np.asarray(kernel["r_edges"], dtype=np.float64)
    n_rk = int(rk_e.size - 1)
    kp_tbl = np.asarray(kernel["params_4st" if use_4st_kernel else "params_3st"], dtype=np.float64)
    dth_tbl = np.asarray(kernel["dth_4st" if use_4st_kernel else "dth_3st"], dtype=np.float64)
    cz_b = float(kernel.get("calypso_zero_b_t", CALYPSO_ZERO_B_T))
    brem = float(kernel.get("b_rem_t", B_REM_HALBACH_T))
    by0 = float(kernel.get("by0_t", BY0_BORE_T))

    f20 = np.zeros((n, 20), dtype=np.float64)
    vr22 = np.zeros((n, 22), dtype=np.float64)
    bx0 = CALONU_S228_EFF_X0_MM if is_calonu else FASERNU_S228_EFF_X0_MM
    bde = CALONU_S228_DEDX if is_calonu else FASERNU_S228_DEDX
    box_dz, mag_dz, back_dz = (-1984.825 + 3026.535) / 8.0, (2427.4 + 1609.65) / 40.0, (-1609.65 - 47.4) / 16.0
    ku = max(1, int(k_rb))
    gidx = np.arange(1, n + 1, dtype=np.uint64)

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
        n_d12 = 0
        n_wall_d12 = np.zeros(n, dtype=np.int32)
        for _ in range(40):
            zn, zm = z + mag_dz, z + 0.5 * mag_dz
            xm, ym = x + 0.5 * tx * mag_dz, y + 0.5 * ty * mag_dz
            bx, by, bz = eval_total_bfield_s229_cpu(xm, ym, np.full(n, zm), ft, yoke_mode=yoke_mode, calypso_zero_b=cz_b)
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
            in_d0 = (-1565.3 <= zm <= -65.3)
            in_d12 = (137.4 <= zm <= 1137.4) or (1337.4 <= zm <= 2337.4)
            if in_d12:
                n_d12 += 1
                rm12 = np.sqrt(xm * xm + ym * ym)
                n_wall_d12 += ((rm12 >= 100.0) & (rm12 <= 215.0)).astype(np.int32)
            if in_d0 or in_d12:
                rm = np.sqrt(xm * xm + ym * ym)
                _mcs_cpu_anti((rm >= 100.0) & (rm <= 215.0), x, y, tx, ty, p, mag_dz, 14.5, 0.00105, asgn, rng)

        xs3, ys3 = x.copy(), y.copy()
        rmax = np.maximum.reduce([rs1, rs2, np.sqrt(xs3 * xs3 + ys3 * ys3)])
        f_wall = (n_wall_d12.astype(np.float64) / float(n_d12)) if n_d12 > 0 else np.zeros(n, dtype=np.float64)

        with np.errstate(over="ignore"):
            rng_k = np.uint64(seed_base) ^ ((gidx * np.uint64(128) + np.uint64(kk) + np.uint64(0x55AA55)) * np.uint64(0xBF58476D1CE4E5B9))
        ir_k = np.clip(np.searchsorted(rk_e, rmax, side="right") - 1, 0, n_rk - 1)
        ie_k = (ps1 >= 100.0).astype(np.int32)
        wk = kp_tbl[ir_k, ie_k, 0]
        ae = kp_tbl[ir_k, ie_k, 1]
        sc = kp_tbl[ir_k, ie_k, 2]
        ak = kp_tbl[ir_k, ie_k, 3]
        sk = kp_tbl[ir_k, ie_k, 4]
        nuk = kp_tbl[ir_k, ie_k, 5]
        k_true = qv / np.maximum(ps1, 0.5)
        rng_k, u_k = _rng_uniform01_vec(rng_k)
        rng_k, gk0, _ = _rng_gauss2_vec(rng_k)
        k_reco = ae * k_true + sc * gk0
        m_kink = u_k < wk
        if np.any(m_kink):
            rk_sub, td_sub = _draw_student_t_cpu_vec(rng_k[m_kink], nuk[m_kink], gk0[m_kink])
            rng_k[m_kink] = rk_sub
            k_reco[m_kink] = ak[m_kink] * k_true[m_kink] + sk[m_kink] * td_sub
        if yoke_mode == 1:
            mw_k2 = (f_wall > 0.0) & (rmax > 100.0) & (rmax <= 235.0)
            if np.any(mw_k2):
                rw = rmax[mw_k2]
                phi_s1 = np.arctan2(ys1[mw_k2], xs1[mw_k2])
                ln_rr = np.where(rw < 215.0, np.log(215.0 / np.where(rw < 215.0, rw, 215.0)), 0.0)
                dec = np.where(rw > 215.0, np.exp(-(rw - 215.0) / 18.0), 1.0)
                by_k2 = dec * brem * (0.5 * (1.0 + np.cos(2.0 * phi_s1)) - ln_rr)
                k_reco[mw_k2] += f_wall[mw_k2] * (by_k2 / by0) * k_true[mw_k2]
        q_reco = np.where(k_reco >= 0.0, 1.0, -1.0)
        ak_rec = np.abs(k_reco)
        p_reco = np.clip(np.where(ak_rec > 2.0e-4, 1.0 / np.where(ak_rec > 2.0e-4, ak_rec, 1.0), 5000.0), 0.5, 5000.0)

        w_th = dth_tbl[ir_k, ie_k, 0]
        st_c = dth_tbl[ir_k, ie_k, 1]
        st_t = dth_tbl[ir_k, ie_k, 2]
        rng_k, gd0, gd1 = _rng_gauss2_vec(rng_k)
        rng_k, u_th = _rng_uniform01_vec(rng_k)
        st_use = np.where(u_th < w_th, st_t, st_c)
        tx_rec = txs1 + st_use * gd0
        ty_rec = tys1 + st_use * gd1
        thm = np.arctan(np.sqrt(tx_rec * tx_rec + ty_rec * ty_rec)) * 1000.0
        pz_rec = p_reco / np.sqrt(1.0 + tx_rec * tx_rec + ty_rec * ty_rec)

        # D0 bore RK2 back-extrapolation with RECO (q_reco, p_reco, tx_rec, ty_rec)
        xb, yb, txb, tyb, zb = xs1.copy(), ys1.copy(), tx_rec.copy(), ty_rec.copy(), 47.4
        for _ in range(16):
            zbm = zb + 0.5 * back_dz
            xbm, ybm = xb + 0.5 * txb * back_dz, yb + 0.5 * tyb * back_dz
            bbx, bby, bbz = eval_total_bfield_s229_cpu(xbm, ybm, np.full(n, zbm), ft, yoke_mode=yoke_mode, calypso_zero_b=cz_b)
            kmb = (q_reco * 0.299792458e-3 / p_reco) * np.sqrt(1.0 + txb * txb + tyb * tyb)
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

        dm = np.minimum.reduce([signed_wafer_margin_mm(xs1, ys1), signed_wafer_margin_mm(xs2, ys2), signed_wafer_margin_mm(xs3, ys3)])
        p2 = np.where(dm >= 0.0, 1.0, np.where(dm > -4.0, 0.02 * np.exp(dm / 1.5), 0.0))
        ir = np.clip(np.searchsorted(EPS4_R_EDGES, rmax, side="right") - 1, 0, 13)
        ip = np.clip(np.searchsorted(EPS4_PZ_EDGES, pz_rec, side="right") - 1, 0, 7)
        it = np.clip(np.searchsorted(EPS4_TH_EDGES, thm, side="right") - 1, 0, 5)
        cph = np.where(rs1 > 1e-6, xs1 / np.maximum(rs1, 1e-6), 0.0)
        er = np.clip(eps_lut[ir, ip, it] * np.clip(1.0 + bend_asym * qv * cph * (100.0 / np.maximum(ps1, 25.0)), 0.70, 1.30), 0.0, 1.0)
        p_lt1 = np.where(vn_miss & (p2 > 0.0), p2 * er, 0.0)
        p_tht = p_lt1 * eps_cuts[ir]
        if kk == 0:
            for ci, val in enumerate((rmax, rift_e, rvn_e, thm, pz_rec, xs1, ys1, q_reco, p_tht, f_wall, ps1, p_lt1)):
                f20[:, 8 + ci] = val
        f20[:, 0] += p_lt1
        f20[:, 1] += p_tht
        mh = (p_tht > 0.0) & (pz_rec > 100.0)
        bsr = mh & (rift_e < 95.0) & (rvn_e < 120.0) & (thm < 25.0)
        f20[:, 2] += np.where(bsr & (rmax < 95.0), p_tht, 0.0)
        f20[:, 3] += np.where(bsr & (rmax < 100.0), p_tht, 0.0)
        f20[:, 4] += np.where(bsr & (rmax < 105.0), p_tht, 0.0)
        f20[:, 5] += np.where(bsr & (rmax >= 95.0) & (rmax < 105.0), p_tht, 0.0)
        f20[:, 6] += np.where(mh & (rmax < 210.0) & (rift_e < 180.0) & (dvn_e >= 65.0) & (dbox_e >= 55.0) & (thm < 45.0), p_tht, 0.0)
        f20[:, 7] += np.where(mh & (rmax < 210.0) & (rift_e < 95.0) & (rvn_e < 110.0) & (thm < 45.0), p_tht, 0.0)

        in_sr = (pz_rec > 100.0) & (rmax < 95.0) & (rift_e < 95.0) & (rvn_e < 120.0) & (thm < 25.0)
        in_out = (rmax >= 165.0) | (rift_e >= 155.0) | (thm >= 85.0) | (rvn_e >= 165.0)
        in_ed = (pz_rec > 100.0) & (rmax < 95.0) & (rift_e < 95.0) & (thm < 25.0) & (rvn_e >= 120.0) & (rvn_e < 180.0)
        in_hl = (pz_rec > 100.0) & (rmax < 135.0) & (rift_e < 135.0) & (thm < 55.0) & (rvn_e >= 120.0) & (rvn_e < 280.0)
        mv1 = (p_lt1 > 0.0) & (pz_rec > 100.0) & (~in_ed) & (~in_hl)
        for bi in range(5):
            vr22[:, bi] += np.where(mv1 & (rmax >= 165.0 + 7.0 * bi) & (rmax < 172.0 + 7.0 * bi), p_lt1, 0.0)
        for bi in range(4):
            vr22[:, 5 + bi] += np.where(mv1 & (gmm != 0) & (~in_sr) & (rmax >= 100.0 + 12.5 * bi) & (rmax < 112.5 + 12.5 * bi), p_lt1, 0.0)
        mv2 = (p_lt1 > 0.0) & (gmm != 0) & (~in_sr) & (~in_out) & (~in_ed) & (~in_hl) & (~((pz_rec >= 12.0) & (pz_rec <= 40.0))) & (pz_rec >= 25.0)
        for bi, code in enumerate((1, 2, 3)):
            mc_g = mv2 & (gmm == code)
            vr22[:, 9 + bi] += np.where(mc_g, p_lt1, 0.0)
            vr22[:, 19 + bi] += np.where(mc_g & (pz_rec <= 100.0), p_lt1, 0.0)
        m22 = (p_lt1 > 0.0) & (pz_rec > 100.0) & (rmax >= 100.0) & (rmax < 200.0)
        for bi in range(7):
            vr22[:, 12 + bi] += np.where(m22 & (rmax >= VR1_2224_EDGES[bi]) & (rmax < VR1_2224_EDGES[bi + 1]), p_lt1, 0.0)

    f20[:, :8] /= float(ku)
    vr22 /= float(ku)
    return _unpack_s229_rb_outputs(f20, vr22, vn_miss.astype(np.int32), gmm.astype(np.int32))


def raytrace_s229_rb_fp64(
    x0: np.ndarray, y0: np.ndarray, tx0: np.ndarray, ty0: np.ndarray, p0: np.ndarray, q: np.ndarray,
    ft: Any, eps_lut: np.ndarray, eps_cuts: np.ndarray, kernel: Mapping[str, Any], *,
    k_rb: int = 32, is_calonu: bool = False, yoke_mode: int = 0, seed_base: int = 2292026,
    vn_edges: tuple[float, float, float, float] | None = None, bend_asym: float = 0.0,
    use_4st_kernel: bool = False, device: str = "cuda_strict", chunk_size: int = 200_000,
) -> dict[str, np.ndarray]:
    from s227_mfmc_geom_muon import _release_gpu_pools
    from s228_p1_epsreco_and_vr_closure import (
        CALONU_S228_DEDX, CALONU_S228_EFF_X0_MM, EPS4_PZ_EDGES, EPS4_R_EDGES, EPS4_TH_EDGES, VN_CAD_EDGES,
    )

    ve = VN_CAD_EDGES if vn_edges is None else vn_edges
    n = int(len(x0))
    if device == "cpu" or n == 0:
        return raytrace_s229_rb_cpu_fp64(
            x0, y0, tx0, ty0, p0, q, ft, eps_lut, eps_cuts, kernel,
            k_rb=k_rb, is_calonu=is_calonu, yoke_mode=yoke_mode, seed_base=seed_base,
            vn_edges=ve, bend_asym=bend_asym, use_4st_kernel=use_4st_kernel,
        )
    loaded = _load_s229_rb_kernel()
    if loaded is None:
        if device == "cuda_strict":
            raise RuntimeError(f"CuPy CUDA kernel unavailable under device='cuda_strict': {_S229_CP_ERR}")
        return raytrace_s229_rb_cpu_fp64(
            x0, y0, tx0, ty0, p0, q, ft, eps_lut, eps_cuts, kernel,
            k_rb=k_rb, is_calonu=is_calonu, yoke_mode=yoke_mode, seed_base=seed_base,
            vn_edges=ve, bend_asym=bend_asym, use_4st_kernel=use_4st_kernel,
        )
    cp, kern = loaded
    rk_e = np.ascontiguousarray(kernel["r_edges"], dtype=np.float64)
    n_rk = int(rk_e.size - 1)
    kp_a = np.ascontiguousarray(kernel["params_4st" if use_4st_kernel else "params_3st"].ravel(), dtype=np.float64)
    dt_a = np.ascontiguousarray(kernel["dth_4st" if use_4st_kernel else "dth_3st"].ravel(), dtype=np.float64)
    cz_b = float(kernel.get("calypso_zero_b_t", CALYPSO_ZERO_B_T))
    brem = float(kernel.get("b_rem_t", B_REM_HALBACH_T))
    by0 = float(kernel.get("by0_t", BY0_BORE_T))

    def _run_gpu() -> dict[str, np.ndarray]:
        d_bx, d_by, d_bz = cp.asarray(ft.bx.ravel()), cp.asarray(ft.by.ravel()), cp.asarray(ft.bz.ravel())
        d_el = cp.asarray(np.ascontiguousarray(eps_lut.ravel(), dtype=np.float64))
        d_ec = cp.asarray(np.ascontiguousarray(eps_cuts, dtype=np.float64))
        d_re, d_pe, d_te = cp.asarray(EPS4_R_EDGES), cp.asarray(EPS4_PZ_EDGES), cp.asarray(EPS4_TH_EDGES)
        d_rke, d_kp, d_dt = cp.asarray(rk_e), cp.asarray(kp_a), cp.asarray(dt_a)
        f20_all, vr22_all, vnm_all, gmm_all = [], [], [], []
        for s in range(0, n, max(1, int(chunk_size))):
            e = min(n, s + max(1, int(chunk_size)))
            m = e - s
            d_in = [cp.asarray(np.ascontiguousarray(a[s:e], dtype=np.float64)) for a in (x0, y0, tx0, ty0, p0, q)]
            d_f20, d_vr22 = cp.empty(m * 20, dtype=cp.float64), cp.empty(m * 22, dtype=cp.float64)
            d_vnm, d_gmm = cp.empty(m, dtype=cp.int32), cp.empty(m, dtype=cp.int32)
            kern(((m + 127) // 128,), (128,), (
                np.int32(m), np.int64(s), np.int32(k_rb), np.int32(1 if is_calonu else 0),
                np.int32(yoke_mode), np.uint64(seed_base),
                np.float64(CALONU_S228_EFF_X0_MM), np.float64(CALONU_S228_DEDX),
                np.float64(bend_asym), np.float64(cz_b), np.float64(brem), np.float64(by0),
                *d_in, d_bx, d_by, d_bz, np.int32(ft.nx), np.int32(ft.ny), np.int32(ft.nz),
                np.float64(ft.dx_mm), np.float64(ft.dy_mm), np.float64(ft.dz_mm),
                *[np.float64(v) for v in ve], d_el, d_ec, d_re, d_pe, d_te,
                d_rke, np.int32(n_rk), d_kp, d_dt, d_f20, d_vr22, d_vnm, d_gmm,
            ))
            cp.cuda.Stream.null.synchronize()
            f20_all.append(cp.asnumpy(d_f20).reshape((m, 20)))
            vr22_all.append(cp.asnumpy(d_vr22).reshape((m, 22)))
            vnm_all.append(cp.asnumpy(d_vnm))
            gmm_all.append(cp.asnumpy(d_gmm))
        return _unpack_s229_rb_outputs(
            np.concatenate(f20_all), np.concatenate(vr22_all), np.concatenate(vnm_all), np.concatenate(gmm_all)
        )

    try:
        return _run_gpu()
    finally:
        _release_gpu_pools()


def verify_s229_gpu_cpu_fp64_parity(
    ft: Any, eps_lut: np.ndarray, eps_cuts: np.ndarray, kernel: Mapping[str, Any], *,
    n_rays: int = 10_000, k_rb: int = 4, bend_asym: float = 0.0, device: str = "cuda_strict",
) -> dict[str, Any]:
    """Verify exact `< 1e-12` GPU vs CPU FP64 parity on 10,000 rays across BOTH yoke_mode in {0, 1} & 3ST/4ST."""
    from s227_mfmc_geom_muon import VN_CENTER_X_MM, VN_CENTER_Y_MM

    if _load_s229_rb_kernel() is None:
        if device == "cuda_strict":
            raise RuntimeError(f"GPU unavailable under device='cuda_strict' during S229 FP64 parity check: {_S229_CP_ERR}")
        return {"gpu_available": False, "n_rays": n_rays, "max_abs_diff": float("nan"), "max_rel_diff": float("nan"), "passed_lt_1e12": False}

    rng = np.random.default_rng(2290001)
    r = np.sqrt(rng.uniform(85.0 ** 2, 235.0 ** 2, size=n_rays))
    ph = rng.uniform(-math.pi, math.pi, size=n_rays)
    x0, y0 = VN_CENTER_X_MM + r * np.cos(ph), VN_CENTER_Y_MM + r * np.sin(ph)
    tx0, ty0 = rng.normal(0.0, 0.035, size=n_rays), rng.normal(0.0, 0.035, size=n_rays)
    p0 = 25.0 * np.exp(rng.uniform(0.0, math.log(80.0), size=n_rays))
    q = np.where(rng.random(n_rays) < 0.5, -1.0, 1.0)
    prob_cols = (
        "g_lt1", "g_tight", "g_wp0", "g_r100", "g_r105", "g_shell", "g_wp1", "g_wp2",
        "p_tht_k0", "f_wall_k0", "g_vr1_out5", "g_vr1_gm4", "g_vr2_ex3",
        "g_vr1_2224_7", "g_vr2_lowE3", "vn_miss", "gm_mask",
    )
    kin_cols = ("r_max_k0", "r_ift_k0", "r_vn_k0", "theta_k0", "pz0_k0", "x_s1_k0", "y_s1_k0", "q_reco_k0")
    max_ad_prob, max_ad_kin, max_rd, t_cpu, t_gpu = 0.0, 0.0, 0.0, 0.0, 0.0
    per_mode: dict[str, dict[str, float]] = {}
    q1, q2, q3 = n_rays // 4, n_rays // 2, (3 * n_rays) // 4
    combos = (
        (False, False, slice(0, q1)),
        (False, True, slice(q1, q2)),
        (True, False, slice(q2, q3)),
        (True, True, slice(q3, n_rays)),
    )
    for ym, ytag in ((0, "calypso_zero"), (1, "halbach_k2")):
        adp_m, adk_m, rd_m = 0.0, 0.0, 0.0
        for ci, (is_cn, u4, sl) in enumerate(combos):
            sb = 2290900 + ym * 10 + ci
            tc0 = time.perf_counter()
            cpu_r = raytrace_s229_rb_cpu_fp64(
                x0[sl], y0[sl], tx0[sl], ty0[sl], p0[sl], q[sl], ft, eps_lut, eps_cuts, kernel,
                k_rb=k_rb, is_calonu=is_cn, yoke_mode=ym, seed_base=sb, bend_asym=bend_asym, use_4st_kernel=u4,
            )
            t_cpu += time.perf_counter() - tc0
            tg0 = time.perf_counter()
            gpu_r = raytrace_s229_rb_fp64(
                x0[sl], y0[sl], tx0[sl], ty0[sl], p0[sl], q[sl], ft, eps_lut, eps_cuts, kernel,
                k_rb=k_rb, is_calonu=is_cn, yoke_mode=ym, seed_base=sb, bend_asym=bend_asym,
                use_4st_kernel=u4, device="cuda_strict",
            )
            t_gpu += time.perf_counter() - tg0
            for c in prob_cols:
                a = np.asarray(cpu_r[c], dtype=np.float64)
                b = np.asarray(gpu_r[c], dtype=np.float64)
                ad = float(np.max(np.abs(a - b)))
                rd = float(np.max(np.abs(a - b) / np.maximum(np.maximum(np.abs(a), np.abs(b)), 1.0)))
                adp_m, rd_m = max(adp_m, ad), max(rd_m, rd)
            for c in kin_cols:
                a = np.asarray(cpu_r[c], dtype=np.float64)
                b = np.asarray(gpu_r[c], dtype=np.float64)
                ad = float(np.max(np.abs(a - b)))
                rd = float(np.max(np.abs(a - b) / np.maximum(np.maximum(np.abs(a), np.abs(b)), 1.0)))
                adk_m, rd_m = max(adk_m, ad), max(rd_m, rd)
        per_mode[ytag] = {"max_abs_diff_prob": adp_m, "max_abs_diff_kin": adk_m, "max_rel_diff": rd_m}
        max_ad_prob, max_ad_kin, max_rd = max(max_ad_prob, adp_m), max(max_ad_kin, adk_m), max(max_rd, rd_m)

    if not (math.isfinite(max_ad_prob) and math.isfinite(max_rd) and max_ad_prob < 1.0e-12 and max_rd < 1.0e-12):
        raise RuntimeError(
            f"S229 GPU/CPU FP64 parity FAILED: max_abs_prob={max_ad_prob:.3e}, "
            f"max_abs_kin={max_ad_kin:.3e}, max_rel={max_rd:.3e} ({per_mode})"
        )
    return {
        "gpu_available": True, "n_rays": n_rays, "k_rb": k_rb,
        "yoke_modes_tested": ["calypso_zero", "halbach_k2"],
        "kernels_tested": ["3ST", "4ST-KF"],
        "max_abs_diff": max_ad_prob, "max_abs_diff_prob": max_ad_prob,
        "max_abs_diff_kin": max_ad_kin, "max_rel_diff": max_rd, "passed_lt_1e12": True,
        "per_mode": per_mode, "cpu_wall_s": round(t_cpu, 3), "gpu_wall_s": round(t_gpu, 3),
    }


# ---------------------------------------------------------------------------
# 5. Stage P2a — Disjoint CR_W1_core Absolute Flux Unfolding & Blind VR1/VR2
# ---------------------------------------------------------------------------
def _get_era_lumi_map() -> dict[str, float]:
    from s227_unified_bkg_engine import RUN22_24_GEOM_LUMI_FB
    from s228_p1_epsreco_and_vr_closure import RUN25_26_FASERNU_FB

    l25 = float(RUN25_26_FASERNU_FB) * LUMI_2025_FRAC_OF_2526
    return {
        "2022_2023": float(RUN22_24_GEOM_LUMI_FB["2022_2023"]),
        "2024_noCaloNu": float(RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"]),
        "2024_CaloNu": float(RUN22_24_GEOM_LUMI_FB["2024_CaloNu"]),
        "2025_2026": float(RUN25_26_FASERNU_FB),
        "2025": l25,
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


def _collect_disjoint_cr_w1_core(
    soa_dir: Path, calib: Mapping[str, Any], vg_off: Mapping[int, Mapping[str, Any]],
) -> dict[str, Any]:
    """
    Accumulate disjoint `CR_W1_core` histograms from `data_vault` (`pz0 > 100`, w=1)
    and disjoint Tier-2 `data_wide` (`FLAG_VETOGM_ACTIVE == 0`) + `data_vetogm`
    (`FLAG_VETOGM_ACTIVE != 0`) for `pz0 in [25, 100]` + `[100, 2000]` overlap check.
    Enforces `Stage227AtlasBlindingGuard` via `load_s227_soa(..., enforce_blinding=True)`,
    explicit non-quiet-VN guard (`q0/q1_raw >= 30` and `q0/q1_red >= 30` when `FLAG_HAS_RED`),
    and ZERO `VR1`/`VR2` rows touched (`r_max < 95, r_ift < 95, r_vn < 100, theta < 25`).
    """
    from s227_unified_bkg_engine import (
        FLAG_BLIND_L2, FLAG_BLIND_L3, FLAG_BLIND_L4, FLAG_BLINDED_NOPS23,
        FLAG_DEAD_VN_HV, FLAG_HAS_RED, FLAG_IS_MC, FLAG_IS_W1_PROMPT2H,
        FLAG_PASS_DOWN_SCINT_NOM, FLAG_VETOGM_ACTIVE, load_s227_soa,
    )

    soa = load_s227_soa(
        soa_dir, streams=("data_vault", "data_wide", "data_vetogm"),
        calib=calib, vetogm_offsets=vg_off, enforce_blinding=True,
    )
    manifest = soa.get("manifest", {})
    leaked = int(manifest.get("blinding_leaked_data", -1))
    if leaked != 0:
        raise RuntimeError(f"BLINDING VIOLATION in P2a: blinding_leaked_data={leaked}")

    forbid_bits = np.uint32(FLAG_BLIND_L2 | FLAG_BLIND_L3 | FLAG_BLIND_L4 | FLAG_BLINDED_NOPS23 | FLAG_DEAD_VN_HV | FLAG_IS_MC)
    n_e, n_r, n_t = FLUX_E_EDGES.size - 1, FLUX_R_EDGES.size - 1, FLUX_TH_EDGES.size - 1
    out_w = {s: {er: np.zeros((2, n_e, n_r, n_t), dtype=np.float64) for er in FLUX_ERAS} for s in ("vault", "wide")}
    out_w2 = {s: {er: np.zeros((2, n_e, n_r, n_t), dtype=np.float64) for er in FLUX_ERAS} for s in ("vault", "wide")}
    w5_like_cnt = {er: 0.0 for er in FLUX_ERAS}
    n_dc_dropped = 0
    stream_rows = {"data_vault": 0, "data_wide": 0, "data_vetogm": 0}

    # Disjoint partition of Tier-2 across `data_wide` (FLAG_VETOGM_ACTIVE==0) & `data_vetogm` (FLAG_VETOGM_ACTIVE!=0)
    for skey, sname, vgm_mode in (
        ("vault", "data_vault", "any"),
        ("wide", "data_wide", "inactive"),
        ("wide", "data_vetogm", "active"),
    ):
        st = soa.get(sname)
        if not st or len(st.get("pz0_gev", ())) == 0:
            continue
        n_tot = int(len(st["pz0_gev"]))
        stream_rows[sname] = n_tot
        for lo in range(0, n_tot, 4_000_000):
            hi = min(n_tot, lo + 4_000_000)
            fl = np.asarray(st["flags_s227"][lo:hi], dtype=np.uint32)
            dc = np.asarray(st["dist_coll"][lo:hi], dtype=np.int32)
            q0r = np.asarray(st["q0_raw"][lo:hi], dtype=np.float64)
            q1r = np.asarray(st["q1_raw"][lo:hi], dtype=np.float64)
            bad_dc = np.abs(dc) >= 3564
            n_dc_dropped += int(np.count_nonzero(bad_dc))

            # Explicit non-quiet-VN guard matching s227_unified_bkg_engine:886 (disjoint from ALL quiet-VN SRs!)
            vn_not_quiet = np.isfinite(q0r) & (q0r >= 30.0) & np.isfinite(q1r) & (q1r >= 30.0)
            if "q0_red" in st and "q1_red" in st:
                has_red = (fl & np.uint32(FLAG_HAS_RED)) != 0
                q0d = np.asarray(st["q0_red"][lo:hi], dtype=np.float64)
                q1d = np.asarray(st["q1_red"][lo:hi], dtype=np.float64)
                vn_not_quiet &= (~has_red) | (np.isfinite(q0d) & (q0d >= 30.0) & np.isfinite(q1d) & (q1d >= 30.0))

            if vgm_mode == "inactive":
                m_vgm = (fl & np.uint32(FLAG_VETOGM_ACTIVE)) == 0
            elif vgm_mode == "active":
                m_vgm = (fl & np.uint32(FLAG_VETOGM_ACTIVE)) != 0
            else:
                m_vgm = np.ones(hi - lo, dtype=bool)

            # Strictly disjoint CR_W1_core: W1 prompt 2-hit + non-quiet-VN + tight quality + MIP down-scint!
            m_base = (
                (~bad_dc) & (dc == 0) & m_vgm & vn_not_quiet
                & ((fl & forbid_bits) == 0)
                & ((fl & np.uint32(FLAG_IS_W1_PROMPT2H)) != 0)
            )
            if not np.any(m_base):
                continue
            idx = np.flatnonzero(m_base) + lo
            rm = np.asarray(st["r_max"][idx], dtype=np.float64)
            ri = np.asarray(st["r_ift"][idx], dtype=np.float64)
            rv = np.asarray(st["r_vn"][idx], dtype=np.float64)
            th = np.asarray(st["theta_mrad"][idx], dtype=np.float64)
            pz = np.asarray(st["pz0_gev"][idx], dtype=np.float64)
            nl = np.asarray(st["n_layers"][idx], dtype=np.int32)
            nd = np.asarray(st["ndof"][idx], dtype=np.float64)
            c2 = np.asarray(st["chi2_ndf"][idx], dtype=np.float64)
            fl_i = np.asarray(st["flags_s227"][idx], dtype=np.uint32)
            if "v20_q" in st and "ps0_q" in st:
                sc_ok = (
                    (np.asarray(st["v20_q"][idx], dtype=np.float64) > 40.0)
                    & (np.asarray(st["v21_q"][idx], dtype=np.float64) > 40.0)
                    & (np.asarray(st["tim_q_match"][idx], dtype=np.float64) > 20.0)
                    & (np.asarray(st["ps0_q"][idx], dtype=np.float64) > 2.5)
                    & (np.asarray(st["ps1_q"][idx], dtype=np.float64) > 2.5)
                )
            else:
                sc_ok = (fl_i & np.uint32(FLAG_PASS_DOWN_SCINT_NOM)) != 0

            qual = sc_ok & (nl >= 7) & np.isfinite(nd) & (nd >= 9.0) & np.isfinite(c2) & (c2 < 15.0)
            core = (
                qual & np.isfinite(rm) & (rm < 95.0) & np.isfinite(ri) & (ri < 95.0)
                & np.isfinite(th) & (th < 25.0) & np.isfinite(pz) & (pz >= 25.0) & (pz <= 2000.0)
            )
            if not np.any(core):
                continue
            w_raw = np.asarray(st["weight"][idx], dtype=np.float64) if "weight" in st else np.ones(idx.size, dtype=np.float64)
            w_raw = np.where(np.isfinite(w_raw) & (w_raw > 0.0), w_raw, 0.0)
            per_i = np.asarray(st["period_id"][idx], dtype=np.int32)
            era_ms = _period_id_to_era_masks(per_i)

            # W5-like benchmark check on data_vault (r_max<95, r_ift<95, th<25, pz>100, r_vn<120)
            if skey == "vault":
                m_w5 = core & (pz > 100.0) & np.isfinite(rv) & (rv < 120.0)
                for er, em in era_ms.items():
                    w5_like_cnt[er] += float(np.sum(w_raw[m_w5 & em]))

            m_cr = core & np.isfinite(rv) & (rv < 100.0) & (w_raw > 0.0)
            if not np.any(m_cr):
                continue
            qv_all = np.asarray(st["charge"][idx], dtype=np.int32)
            m_cr = m_cr & (qv_all != 0)
            if not np.any(m_cr):
                continue
            qv = qv_all[m_cr]
            iq = (qv > 0).astype(np.int32)  # 0: mu-, 1: mu+
            ie = np.clip(np.searchsorted(FLUX_E_EDGES, pz[m_cr], side="right") - 1, 0, n_e - 1)
            ir = np.clip(np.searchsorted(FLUX_R_EDGES, rm[m_cr], side="right") - 1, 0, n_r - 1)
            it = np.clip(np.searchsorted(FLUX_TH_EDGES, th[m_cr], side="right") - 1, 0, n_t - 1)
            ww = w_raw[m_cr]
            for er, em in era_ms.items():
                me = em[m_cr]
                if not np.any(me):
                    continue
                np.add.at(out_w[skey][er], (iq[me], ie[me], ir[me], it[me]), ww[me])
                np.add.at(out_w2[skey][er], (iq[me], ie[me], ir[me], it[me]), ww[me] ** 2)

    if stream_rows["data_vault"] > 0:
        for er_req in ("2022_2023", "2024_noCaloNu", "2024_CaloNu"):
            if w5_like_cnt[er_req] <= 0.0:
                raise RuntimeError(
                    f"CR_W1_core sanity assertion FAILED: w5_like_cnt[{er_req}]={w5_like_cnt[er_req]} "
                    f"with non-empty data_vault (n={stream_rows['data_vault']})"
                )

    return {
        "blinding_leaked_data_2526": leaked,
        "n_dist_coll_dropped": n_dc_dropped,
        "stream_rows": stream_rows,
        "vault_w": out_w["vault"], "vault_w2": out_w2["vault"],
        "wide_w": out_w["wide"], "wide_w2": out_w2["wide"],
        "w5_like_cnt": w5_like_cnt,
    }


def _build_bore_energy_response(
    eps_lut: np.ndarray, eps_cuts: np.ndarray, kernel: Mapping[str, Any],
) -> np.ndarray:
    """
    Build `R_E[r_bin=3, th_bin=3, ie_reco=10, ie_true=10]` convolving `eps_reco(r, E, th) * eps_cuts(r)`
    with bore `P0(kappa_reco | kappa_true)` from `s229_yoke_kappa_kernel.npz`.
    """
    from s228_p1_epsreco_and_vr_closure import EPS4_PZ_EDGES, EPS4_R_EDGES, EPS4_TH_EDGES

    n_e, n_r, n_t = FLUX_E_EDGES.size - 1, FLUX_R_EDGES.size - 1, FLUX_TH_EDGES.size - 1
    e_c = np.sqrt(FLUX_E_EDGES[:-1] * FLUX_E_EDGES[1:])
    r_c = 0.5 * (FLUX_R_EDGES[:-1] + FLUX_R_EDGES[1:])
    t_c = 0.5 * (FLUX_TH_EDGES[:-1] + FLUX_TH_EDGES[1:])
    rk_e = np.asarray(kernel["r_edges"], dtype=np.float64)
    kp = np.asarray(kernel["params_3st"], dtype=np.float64)

    resp = np.zeros((n_r, n_t, n_e, n_e), dtype=np.float64)
    rng = np.random.default_rng(2291101)
    n_mc = 400
    for ir in range(n_r):
        ir_e4 = int(np.clip(np.searchsorted(EPS4_R_EDGES, r_c[ir], side="right") - 1, 0, 13))
        ir_k = int(np.clip(np.searchsorted(rk_e, r_c[ir], side="right") - 1, 0, rk_e.size - 2))
        ecut = float(eps_cuts[ir_e4])
        for it in range(n_t):
            it_e4 = int(np.clip(np.searchsorted(EPS4_TH_EDGES, t_c[it], side="right") - 1, 0, 5))
            for jt in range(n_e):
                ip_e4 = int(np.clip(np.searchsorted(EPS4_PZ_EDGES, e_c[jt], side="right") - 1, 0, 7))
                eff = float(np.clip(eps_lut[ir_e4, ip_e4, it_e4] * ecut, 0.05, 0.995))
                ie_b = 1 if e_c[jt] >= 100.0 else 0
                wk, ae, sc, ak, sk, nuk = [float(v) for v in kp[ir_k, ie_b]]
                e_tr = np.exp(rng.uniform(math.log(FLUX_E_EDGES[jt]), math.log(FLUX_E_EDGES[jt + 1]), size=n_mc))
                k_tr = 1.0 / e_tr
                u = rng.random(n_mc)
                g = rng.standard_normal(n_mc)
                # Student-t draw via chi2
                t_v = g / np.sqrt(np.maximum(rng.chisquare(max(2.0, nuk), size=n_mc), 1.0e-9) / max(2.0, nuk))
                k_rec = np.where(u < wk, ak * k_tr + sk * t_v, ae * k_tr + sc * g)
                p_rec = np.clip(1.0 / np.maximum(np.abs(k_rec), 1.0 / 5000.0), 1.0, 5000.0)
                in_rng = (p_rec >= FLUX_E_EDGES[0]) & (p_rec <= FLUX_E_EDGES[-1])
                if np.any(in_rng):
                    h, _ = np.histogram(p_rec[in_rng], bins=FLUX_E_EDGES)
                    resp[ir, it, :, jt] = eff * (h.astype(np.float64) / float(n_mc))
                else:
                    resp[ir, it, jt, jt] = eff
    return resp


def _tikhonov_unfold_1d(y_obs: np.ndarray, var_obs: np.ndarray, r_mat: np.ndarray, f_prior: np.ndarray, lam: float = 0.08) -> np.ndarray:
    """Tikhonov-regularized unfolding around smooth prior `f_prior` with 2nd-difference penalty."""
    n = int(f_prior.size)
    fp = np.maximum(np.asarray(f_prior, dtype=np.float64), 1.0e-6)
    # Solve in dimensionless multiplier space m = f_true / f_prior so scales across 4 decades of E are balanced!
    a_mat = r_mat * fp[None, :]
    w_inv = 1.0 / np.maximum(var_obs, np.maximum(0.05 * y_obs, 1.0) ** 2)
    d2 = np.zeros((max(n - 2, 1), n), dtype=np.float64)
    for i in range(n - 2):
        d2[i, i], d2[i, i + 1], d2[i, i + 2] = 1.0, -2.0, 1.0
    m0 = np.ones(n, dtype=np.float64)
    atw = a_mat.T * w_inv[None, :]
    lhs = atw @ a_mat + lam * (d2.T @ d2) + (0.02 * lam) * np.eye(n)
    rhs = atw @ (y_obs - a_mat @ m0)
    try:
        dm = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        dm = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    m_hat = np.clip(m0 + dm, 0.05, 30.0)
    return fp * m_hat


def _eval_s227_raw_shape_flux(
    era_group: str, x: np.ndarray, y: np.ndarray, sx: np.ndarray, sy: np.ndarray,
    e: np.ndarray, q: np.ndarray, s227_calib: Mapping[str, Any], *, lumi_fb: float = 1.0,
) -> np.ndarray:
    """Raw s227 calibrated 5D shape flux WITHOUT Stage 228's forced `1.8e7 / fb^-1` cap!"""
    from s228_p1_epsreco_and_vr_closure import _eval_calibrated_era_flux

    return _eval_calibrated_era_flux(era_group, x, y, sx, sy, e, q, s227_calib, lumi_fb=lumi_fb)


def eval_s229_abs_flux(
    era_group: str, x: np.ndarray, y: np.ndarray, sx: np.ndarray, sy: np.ndarray,
    e: np.ndarray, q: np.ndarray, s227_calib: Mapping[str, Any], flux_calib: Mapping[str, Any], *,
    lumi_fb: float = 1.0,
) -> np.ndarray:
    """
    Evaluate Stage 229 unfolded absolute 5D muon flux density [`mm^-2 GeV^-1`]:
      Phi_s229(era, x, y, sx, sy, E, q) = Phi_s227_shape(era, ...) * C_abs(era, q, E, r_clamped, th_clamped)
    where `C_abs` is calibrated strictly on disjoint `CR_W1_core` (`r_max < 95, r_ift < 95, r_vn < 100,
    theta < 25`) with ZERO `VR1`/`VR2` rows touched and ZERO forced `1.8e7 / fb^-1` cap!
    """
    base = _eval_s227_raw_shape_flux(era_group, x, y, sx, sy, e, q, s227_calib, lumi_fb=lumi_fb)
    c_key = f"c_abs__{era_group}"
    if c_key not in flux_calib:
        return base
    c_grid = np.asarray(flux_calib[c_key], dtype=np.float64)  # (2, n_e, n_r, n_t)
    e_ed = np.asarray(flux_calib["e_edges"], dtype=np.float64)
    r_ed = np.asarray(flux_calib["r_edges"], dtype=np.float64)
    t_ed = np.asarray(flux_calib["th_edges"], dtype=np.float64)

    r_arr = np.hypot(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    th_mrad = 1000.0 * np.arctan(np.hypot(np.asarray(sx, dtype=np.float64), np.asarray(sy, dtype=np.float64)))
    e_arr = np.asarray(e, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)

    iq = (q_arr > 0.0).astype(np.int32)
    ie = np.clip(np.searchsorted(e_ed, e_arr, side="right") - 1, 0, e_ed.size - 2)
    ir = np.clip(np.searchsorted(r_ed, r_arr, side="right") - 1, 0, r_ed.size - 2)
    it = np.clip(np.searchsorted(t_ed, th_mrad, side="right") - 1, 0, t_ed.size - 2)
    mult = np.where(np.isfinite(c_grid[iq, ie, ir, it]), c_grid[iq, ie, ir, it], 1.0)
    return base * mult


def fit_s229_abs_flux_calib(
    soa_dir: Path, s227_calib: Mapping[str, Any], vg_off: Mapping[int, Mapping[str, Any]],
    eps_lut: np.ndarray, eps_cuts: np.ndarray, kernel: Mapping[str, Any], out_npz: Path, out_dir: Path,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """
    Calibrate absolute era muon flux strictly on disjoint `CR_W1_core` (`data_vault` for pz>100,
    `data_wide` for pz in [25,100]), unfold by `eps_reco x P0(kappa)`, export `s229_abs_flux_calib.npz`.
    """
    lumi_map = _get_era_lumi_map()
    cr = _collect_disjoint_cr_w1_core(soa_dir, s227_calib, vg_off)
    resp = _build_bore_energy_response(eps_lut, eps_cuts, kernel)  # (3, 3, 10, 10)
    n_e, n_r, n_t = FLUX_E_EDGES.size - 1, FLUX_R_EDGES.size - 1, FLUX_TH_EDGES.size - 1

    # Compute s227 raw-shape baseline predicted rate per fb^-1 inside CR_W1_core via direct MC integration
    rng = np.random.default_rng(2291201)
    n_int = 120_000
    r_s = 95.0 * np.sqrt(rng.random(n_int))
    ph_s = 2.0 * math.pi * rng.random(n_int)
    x_s, y_s = r_s * np.cos(ph_s), r_s * np.sin(ph_s)
    sr_s = math.tan(0.025) * np.sqrt(rng.random(n_int))
    sph_s = 2.0 * math.pi * rng.random(n_int)
    sx_s, sy_s = sr_s * np.cos(sph_s), sr_s * np.sin(sph_s)
    e_s = 25.0 * np.exp(rng.random(n_int) * math.log(2000.0 / 25.0))
    q_s = np.where(rng.random(n_int) < 0.5, -1.0, 1.0)
    vol_s = (math.pi * 95.0 ** 2) * (math.pi * math.tan(0.025) ** 2) * math.log(2000.0 / 25.0) * e_s * 2.0 / float(n_int)
    iq_s = (q_s > 0.0).astype(np.int32)
    ie_s = np.clip(np.searchsorted(FLUX_E_EDGES, e_s, side="right") - 1, 0, n_e - 1)
    ir_s = np.clip(np.searchsorted(FLUX_R_EDGES, r_s, side="right") - 1, 0, n_r - 1)
    it_s = np.clip(np.searchsorted(FLUX_TH_EDGES, 1000.0 * np.arctan(sr_s), side="right") - 1, 0, n_t - 1)

    f25_23 = float(s227_calib.get("flux_5d_by_era", {}).get("fluka_2025_over_2023_ratio", {}).get("total_ratio", DEFAULT_FLUKA_25_23_RATIO))
    arrays: dict[str, np.ndarray] = {
        "e_edges": FLUX_E_EDGES, "r_edges": FLUX_R_EDGES, "th_edges": FLUX_TH_EDGES,
    }
    era_summary: dict[str, Any] = {}
    tsv_rows: list[list[Any]] = []

    for er in FLUX_ERAS:
        l_fb = lumi_map[er]
        phi_raw = _eval_s227_raw_shape_flux(er, x_s, y_s, sx_s, sy_s, e_s, q_s, s227_calib, lumi_fb=1.0)
        f_prior = np.zeros((2, n_e, n_r, n_t), dtype=np.float64)
        np.add.at(f_prior, (iq_s, ie_s, ir_s, it_s), phi_raw * vol_s)

        # Splice data_wide ([25, 100] -> bins 0..3) + data_vault ([100, 2000] -> bins 4..9)
        vw, vw2 = cr["vault_w"][er], cr["vault_w2"][er]
        ww, ww2 = cr["wide_w"][er], cr["wide_w2"][er]
        y_comb = np.concatenate([ww[:, :4, :, :], vw[:, 4:, :, :]], axis=1)
        v_comb = np.concatenate([ww2[:, :4, :, :], vw2[:, 4:, :, :]], axis=1)
        # Fallback if vault empty in an era (e.g. partial SoA): use wide
        v_hi_sum = float(np.sum(vw[:, 4:, :, :]))
        w_hi_sum = float(np.sum(ww[:, 4:, :, :]))
        if v_hi_sum <= 0.0 and w_hi_sum > 0.0:
            y_comb[:, 4:, :, :] = ww[:, 4:, :, :]
            v_comb[:, 4:, :, :] = ww2[:, 4:, :, :]

        ov_ratio = float(w_hi_sum / v_hi_sum) if v_hi_sum > 0.0 else float("nan")
        ov_warn = bool(math.isfinite(ov_ratio) and (ov_ratio < 0.95 or ov_ratio > 1.05))
        w5_rate = float(cr["w5_like_cnt"][er] / l_fb) if l_fb > 0.0 else 0.0
        w5_ref = S228_W5_CORE_RATE_FB.get(er, float("nan"))
        w5_ratio = float(w5_rate / w5_ref) if (math.isfinite(w5_ref) and w5_ref > 0.0) else float("nan")
        w5_warn = bool(math.isfinite(w5_ratio) and (w5_ratio < 0.80 or w5_ratio > 1.20))

        # Per-fb observed rate & variance
        rate_obs = y_comb / max(l_fb, 1.0e-9)
        var_rate = v_comb / max(l_fb * l_fb, 1.0e-18)
        f_unfold = np.zeros_like(f_prior)
        c_abs = np.ones_like(f_prior)
        has_obs = float(np.sum(y_comb)) > 50.0
        for iq in range(2):
            for ir in range(n_r):
                for it in range(n_t):
                    fp_1d = np.maximum(f_prior[iq, :, ir, it], 1.0)
                    if has_obs and float(np.sum(y_comb[iq, :, ir, it])) > 10.0:
                        fu = _tikhonov_unfold_1d(rate_obs[iq, :, ir, it], var_rate[iq, :, ir, it], resp[ir, it], fp_1d, lam=0.10)
                    else:
                        # Seed from unfolded 2022_2023 * FLUKA 2025/2023 if 2025/26 data absent
                        if er.startswith("2025") and "f_unfold__2022_2023" in arrays:
                            fu = arrays["f_unfold__2022_2023"][iq, :, ir, it] * f25_23
                        else:
                            fu = fp_1d * (f25_23 if er.startswith("2025") else 1.0)
                    f_unfold[iq, :, ir, it] = fu
                    c_abs[iq, :, ir, it] = np.clip(fu / fp_1d, 0.05, 25.0)

        arrays[f"c_abs__{er}"] = c_abs
        arrays[f"f_unfold__{er}"] = f_unfold
        arrays[f"f_prior__{er}"] = f_prior
        arrays[f"rate_obs__{er}"] = rate_obs

        tot_obs_hi = float(np.sum(rate_obs[:, 4:, :, :]))
        tot_obs_lo = float(np.sum(rate_obs[:, :4, :, :]))
        tot_unf_all = float(np.sum(f_unfold))
        tot_unf_hi = float(np.sum(f_unfold[:, 4:, :, :]))
        tot_pri_all = float(np.sum(f_prior))
        mean_c = float(tot_unf_all / max(tot_pri_all, 1.0))
        era_summary[er] = {
            "lumi_fb": l_fb,
            "cr_w1_obs_rate_lo_per_fb": tot_obs_lo,
            "cr_w1_obs_rate_hi_per_fb": tot_obs_hi,
            "unfolded_core_rate_all_per_fb": tot_unf_all,
            "unfolded_core_rate_hi_per_fb": tot_unf_hi,
            "s227_prior_core_rate_per_fb": tot_pri_all,
            "mean_c_abs_vs_s227_shape": mean_c,
            "wide_over_vault_ratio_100_2000": ov_ratio,
            "wide_over_vault_warn": ov_warn,
            "w5_like_rate_per_fb": w5_rate,
            "s228_w5_ref_rate_per_fb": w5_ref,
            "w5_ratio_vs_s228": w5_ratio,
            "w5_warn_gt_20pct": w5_warn,
            "unfolded_e_spectrum_per_fb": np.sum(f_unfold, axis=(0, 2, 3)).tolist(),
            "obs_e_spectrum_per_fb": np.sum(rate_obs, axis=(0, 2, 3)).tolist(),
        }
        for ie in range(n_e):
            tsv_rows.append([
                er, f"{l_fb:.4f}", f"{FLUX_E_EDGES[ie]:.2f}", f"{FLUX_E_EDGES[ie+1]:.2f}",
                f"{float(np.sum(rate_obs[:, ie])):.2f}", f"{float(np.sum(f_unfold[:, ie])):.2f}",
                f"{float(np.sum(f_prior[:, ie])):.2f}",
                f"{float(np.sum(f_unfold[:, ie]) / max(np.sum(f_prior[:, ie]), 1.0)):.4f}",
                f"{ov_ratio:.4f}" if math.isfinite(ov_ratio) else "nan",
                f"{w5_ratio:.4f}" if math.isfinite(w5_ratio) else "nan",
            ])

    _write_tsv(
        out_dir / "abs_flux_calib_eras.tsv",
        ["era", "lumi_fb", "e_lo_gev", "e_hi_gev", "obs_core_rate_per_fb", "unfolded_core_rate_per_fb",
         "s227_prior_core_rate_per_fb", "c_abs_ratio", "wide_over_vault_100_2000", "w5_ratio_vs_s228"],
        tsv_rows,
    )
    # Export WP2-compatible `flux_density_5d` (4 Run-3 eras, n_e, n_r, n_t, 2 [mu+, mu-]) + `era_lumi_weights`
    r3_eras = ("2022_2023", "2024_noCaloNu", "2024_CaloNu", "2025_2026")
    d_e = np.diff(FLUX_E_EDGES)
    d_a = math.pi * np.diff(FLUX_R_EDGES ** 2)
    d_om = math.pi * np.diff(np.tan(FLUX_TH_EDGES * 1.0e-3) ** 2)
    cell_vol = d_e[:, None, None] * d_a[None, :, None] * d_om[None, None, :]
    flux_5d = np.zeros((len(r3_eras), n_e, n_r, n_t, 2), dtype=np.float64)
    era_lw = np.array([lumi_map[er] for er in r3_eras], dtype=np.float64)
    era_cr = np.array([era_summary[er]["unfolded_core_rate_all_per_fb"] for er in r3_eras], dtype=np.float64)
    for ie_r3, er in enumerate(r3_eras):
        fu_e = arrays[f"f_unfold__{er}"]  # (2 [mu-, mu+], n_e, n_r, n_t)
        flux_5d[ie_r3, :, :, :, 0] = fu_e[1] / np.maximum(cell_vol, 1.0e-30)  # mu+
        flux_5d[ie_r3, :, :, :, 1] = fu_e[0] / np.maximum(cell_vol, 1.0e-30)  # mu-
    arrays["flux_density_5d"] = flux_5d
    arrays["era_lumi_weights"] = era_lw / max(float(np.sum(era_lw)), 1.0)
    arrays["era_core_rate_fb"] = era_cr

    meta = {
        "schema_version": SCHEMA_VERSION,
        "blinding_leaked_data_2526": cr["blinding_leaked_data_2526"],
        "n_dist_coll_dropped": cr["n_dist_coll_dropped"],
        "kernel_source": kernel["source"],
        "fluka_2025_over_2023_ratio": f25_23,
        "forced_1p8e7_cap_deleted": True,
        "vr_rows_touched_in_fit": 0,
        "eras": era_summary,
    }
    arrays["meta_json"] = np.array(json.dumps(_sanitize_json_local(meta), sort_keys=True, allow_nan=False), dtype=np.str_)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **arrays)
    return arrays, meta


# ---------------------------------------------------------------------------
# 6. Rectangular + Annulus MFIS Strata Loader, Density & Sampler
# ---------------------------------------------------------------------------
def load_and_audit_s229_strata(cache_dir: Path, strata_path: Path | None = None) -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
    """
    Load `/tmp/xcheng_s229_cache/s229_mfis_strata.json` (falling back to `submit_s229_condor.py`
    canonical finalized strata during W3 before pilot prep) and fail-closed audit `strata_hash`
    against `s229_mfis_pilot_merge_audit.json` & Condor staging `strata.json`!
    """
    from submit_s229_condor import P2_MFIS_STRATA_SPEC, compute_strata_hash, finalize_strata

    spath = strata_path if strata_path is not None else (cache_dir / "s229_mfis_strata.json")
    audit_info: dict[str, Any] = {"source": "canonical_submit_s229_condor", "hash_verified": False}
    if spath.is_file():
        raw = json.loads(spath.read_text(encoding="utf-8"))
        strata = list(raw["strata"]) if isinstance(raw, Mapping) and "strata" in raw else list(raw)
        shash = compute_strata_hash(strata)
        if isinstance(raw, Mapping) and "strata_hash" in raw and str(raw["strata_hash"]) != shash:
            raise RuntimeError(f"FAIL-CLOSED strata_hash mismatch inside {spath}: {raw['strata_hash']} != {shash}")
        audit_info["source"] = str(spath)
    else:
        strata = finalize_strata(P2_MFIS_STRATA_SPEC, weight_key="units")
        shash = compute_strata_hash(strata)

    # Cross-check against merge audit & Condor staging strata.json if present (fail-closed on mismatch!)
    merge_audit_p = cache_dir / "s229_mfis_pilot_merge_audit.json"
    if merge_audit_p.is_file():
        ma = json.loads(merge_audit_p.read_text(encoding="utf-8"))
        ma_h = str(ma.get("strata_hash", ""))
        audit_info["merge_audit_hash"] = ma_h
        audit_info["merge_audit_tot_gen"] = ma.get("tot_gen")
        if ma_h and ma_h != shash:
            raise RuntimeError(f"FAIL-CLOSED strata_hash mismatch vs merge audit: {shash} != {ma_h}")
        audit_info["hash_verified"] = True

    for cand in (
        Path.home() / "condor" / "nu_muAnalysis" / "stage229_study" / "p2_mfis" / "full" / "strata.json",
        Path.home() / "condor" / "nu_muAnalysis" / "stage229_study" / "p2_mfis" / "full" / "bundle_src" / "strata.json",
    ):
        if cand.is_file():
            cj = json.loads(cand.read_text(encoding="utf-8"))
            ch = str(cj["strata_hash"]) if isinstance(cj, Mapping) and "strata_hash" in cj else compute_strata_hash(list(cj))
            audit_info["condor_strata_path"] = str(cand)
            audit_info["condor_strata_hash"] = ch
            if ch != shash:
                raise RuntimeError(f"FAIL-CLOSED strata_hash mismatch vs {cand}: {shash} != {ch}")
            audit_info["hash_verified"] = True
            break
    audit_info["strata_hash"] = shash
    return strata, shash, audit_info


def _eval_s229_stratum_pdf_asin(
    st: Mapping[str, Any], vx: np.ndarray, vy: np.ndarray,
    tx: np.ndarray, ty: np.ndarray, th: np.ndarray, e: np.ndarray,
) -> np.ndarray:
    """Exact vectorized mirror of `submit_s229_condor.py:_eval_density` (rect + annulus, disjoint E bands)."""
    pm = str(st.get("pos_mode", "annulus"))
    if pm == "rect":
        x1, x2 = float(st["x_min_mm"]), float(st["x_max_mm"])
        y1, y2 = float(st["y_min_mm"]), float(st["y_max_mm"])
        in_xy = (vx >= x1) & (vx <= x2) & (vy >= y1) & (vy <= y2)
        area = (x2 - x1) * (y2 - y1)
    else:
        rmin, rmax = float(st["r_min_mm"]), float(st["r_max_mm"])
        rad = np.hypot(vx - float(st["xpos_mm"]), vy - float(st["ypos_mm"]))
        in_xy = np.isfinite(rad) & (rad >= rmin) & (rad <= rmax)
        area = math.pi * (rmax * rmax - rmin * rmin)

    emin, emax = float(st["min_e_gev"]), float(st["max_e_gev"])
    eb = int(st.get("e_band", -1))
    if eb == 0:
        in_e = (e >= emin * (1.0 - 1.0e-6)) & (e < emax)
    elif eb == 1:
        in_e = (e >= emin) & (e <= emax * (1.0 + 1.0e-6))
    else:
        in_e = (e >= emin * (1.0 - 1.0e-6)) & (e <= emax * (1.0 + 1.0e-6))

    base = 0.5 / (area * np.maximum(e, 1.0e-12) * math.log(emax / emin))
    if str(st["ang_mode"]) == "box":
        htx, hty = float(st["half_tx_rad"]), float(st["half_ty_rad"])
        in_a = (np.abs(tx - float(st["tx0_rad"])) <= htx) & (np.abs(ty - float(st["ty0_rad"])) <= hty)
        return np.where(in_xy & in_e & in_a, base / (4.0 * htx * hty), 0.0)
    sig = float(st["sigma_theta_rad"])
    p_th = math.sqrt(2.0 / math.pi) / sig * np.exp(-0.5 * (th / sig) ** 2)
    return np.where(
        in_xy & in_e,
        base * (p_th / (2.0 * math.pi)) * (np.cos(tx) * np.cos(ty)) / (np.maximum(np.sin(th), 1.0e-12) * np.maximum(np.cos(th), 1.0e-12)),
        0.0,
    )


def eval_s229_mfis_log_q_slope(
    strata: Sequence[Mapping[str, Any]], vx: np.ndarray, vy: np.ndarray,
    sx: np.ndarray, sy: np.ndarray, e: np.ndarray,
) -> np.ndarray:
    nrm = np.sqrt(1.0 + sx * sx + sy * sy)
    tx = np.arcsin(np.clip(sx / nrm, -1.0 + 1.0e-12, 1.0 - 1.0e-12))
    ty = np.arcsin(np.clip(sy / nrm, -1.0 + 1.0e-12, 1.0 - 1.0e-12))
    th = np.arctan(np.hypot(sx, sy))
    qa = np.zeros_like(vx, dtype=np.float64)
    for st in strata:
        qa += float(st["alpha"]) * _eval_s229_stratum_pdf_asin(st, vx, vy, tx, ty, th, e)
    qs = qa * (np.cos(th) ** 4) / np.maximum(np.cos(tx) * np.cos(ty), 1.0e-12)
    return np.where(qs > 0.0, np.log(np.maximum(qs, 1.0e-300)), float("nan"))


def sample_rays_from_s229_strata(strata: Sequence[Mapping[str, Any]], n_total: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    al = np.array([float(s["alpha"]) for s in strata], dtype=np.float64)
    counts = np.round((al / np.sum(al)) * n_total).astype(np.int64)
    counts[-1] = n_total - int(np.sum(counts[:-1]))
    xs, ys, sxs, sys_l, es, qs = [], [], [], [], [], []
    for st, nk in zip(strata, counts):
        k = int(nk)
        if k <= 0:
            continue
        if str(st.get("pos_mode", "annulus")) == "rect":
            xs.append(rng.uniform(float(st["x_min_mm"]), float(st["x_max_mm"]), size=k))
            ys.append(rng.uniform(float(st["y_min_mm"]), float(st["y_max_mm"]), size=k))
        else:
            r1, r2 = float(st["r_min_mm"]), float(st["r_max_mm"])
            r = np.sqrt(r1 * r1 + rng.random(k) * (r2 * r2 - r1 * r1))
            ph = 2.0 * math.pi * rng.random(k)
            xs.append(float(st["xpos_mm"]) + r * np.cos(ph))
            ys.append(float(st["ypos_mm"]) + r * np.sin(ph))
        emin, emax = float(st["min_e_gev"]), float(st["max_e_gev"])
        eb = int(st.get("e_band", -1))
        e_draw = emin * np.exp(rng.random(k) * math.log(emax / emin))
        if eb == 0:
            e_draw = np.minimum(e_draw, emax * (1.0 - 1.0e-9))
        es.append(e_draw)
        qs.append(np.where(rng.random(k) < 0.5, -1.0, 1.0))
        if str(st["ang_mode"]) == "box":
            tx = float(st["tx0_rad"]) + rng.uniform(-float(st["half_tx_rad"]), float(st["half_tx_rad"]), size=k)
            ty = float(st["ty0_rad"]) + rng.uniform(-float(st["half_ty_rad"]), float(st["half_ty_rad"]), size=k)
            ux, uy = np.sin(tx), np.sin(ty)
            uz = np.sqrt(np.maximum(1.0 - ux * ux - uy * uy, 1.0e-12))
            sxs.append(ux / uz)
            sys_l.append(uy / uz)
        else:
            tth = np.tan(np.minimum(np.abs(rng.normal(0.0, float(st["sigma_theta_rad"]), size=k)), 0.45))
            pd = 2.0 * math.pi * rng.random(k)
            sxs.append(tth * np.cos(pd))
            sys_l.append(tth * np.sin(pd))
    x0, y0, sx0, sy0, e0, q0 = (np.concatenate(v) for v in (xs, ys, sxs, sys_l, es, qs))
    return {
        "x0": x0, "y0": y0, "sx0": sx0, "sy0": sy0, "e0": e0, "q0": q0,
        "log_q_slope": eval_s229_mfis_log_q_slope(strata, x0, y0, sx0, sy0, e0),
    }


def _compute_ray_weights(
    era_group: str, samp: Mapping[str, np.ndarray], s227_calib: Mapping[str, Any],
    flux_calib: Mapping[str, Any] | None, *, use_s228_capped: bool = False,
) -> np.ndarray:
    """Compute per-ray importance weight `Phi(era, lumi=1) / q_slope / N` (NO 1.8e7 cap when `flux_calib` given!)."""
    if use_s228_capped or flux_calib is None:
        from s228_p1_epsreco_and_vr_closure import _compute_flux_norm_ratio

        w, _ = _compute_flux_norm_ratio(era_group, samp, s227_calib)
        return w
    phi = eval_s229_abs_flux(era_group, samp["x0"], samp["y0"], samp["sx0"], samp["sy0"], samp["e0"], samp["q0"], s227_calib, flux_calib, lumi_fb=1.0)
    lq = samp["log_q_slope"]
    ok = np.isfinite(lq) & np.isfinite(phi) & (phi > 0.0)
    we = np.where(ok, np.exp(np.log(np.maximum(phi, 1.0e-300)) - np.where(ok, lq, 0.0)), 0.0)
    we = np.where(np.isfinite(we), we, 0.0)
    return we / float(max(len(lq), 1))


# ---------------------------------------------------------------------------
# 7. Blind Before/After VR1 & VR2 Closure (under `calypso_zero` & `halbach_k2`)
# ---------------------------------------------------------------------------
def evaluate_s229_vr_closure(
    staged: Mapping[str, np.ndarray], meta: Mapping[str, Any], eps_res: Mapping[str, Any],
    strata: Sequence[Mapping[str, Any]], ft: Any, s227_calib: Mapping[str, Any],
    flux_calib: Mapping[str, np.ndarray], kernel: Mapping[str, Any],
    s227_atlas: Mapping[str, Any], p01_info: Mapping[str, Any], out_dir: Path, *,
    m2_vr: int = 200_000, k_rb: int = 16, device: str = "cuda_strict",
) -> dict[str, Any]:
    """
    Evaluate blind BEFORE (s228 1.8e7-capped) vs AFTER (s229 unfolded CR_W1_core flux + P0 kernel)
    VR1_2224 (`[100, 200)` 3-era), VR1_SubA_outer (`[165, 200)`), VR1_SubB_VetoGm (`[100, 150)`),
    and low-E VR2 (`[25, 100]` & full `>=25`, `gm_mask != 0`) under BOTH `calypso_zero` and `halbach_k2`!
    """
    from s227_mfmc_geom_muon import VETOGM_LIVE_LUMI_FB
    from s227_unified_bkg_engine import RUN22_24_GEOM_LUMI_FB, RUN3_GEOM_LUMI_FB
    from s228_p1_epsreco_and_vr_closure import (
        EPS4_R_EDGES, RUN25_26_FASERNU_FB, S227_VR1_REF, S227_VR2_REF,
        VR1_2224_EDGES, VR1_GM_EDGES, VR1_OUTER_EDGES, baker_cousins_pull,
    )

    vr_strata = [dict(s) for s in strata]
    for s in vr_strata:
        if s.get("ang_mode") == "iso_gauss":
            s["r_max_mm"] = max(float(s["r_max_mm"]), 380.0)
            s["sigma_theta_rad"] = max(float(s["sigma_theta_rad"]), 0.085)

    sv_fn = sample_rays_from_s229_strata(vr_strata, m2_vr, seed=2291501)
    sv_cn = sample_rays_from_s229_strata(vr_strata, m2_vr, seed=2291502)

    s227_vrs = {r["vr_id"]: r for r in s227_atlas.get("vr_summary", {}).get("results", []) if isinstance(r, Mapping)}
    d1 = s227_vrs.get("VR1_Halbach_Annulus", {}).get("details", {})
    d2 = s227_vrs.get("VR2_VetoGm_BlindFold", {}).get("details", {})
    obs_out = np.asarray(d1.get("outer_obs_bins", S227_VR1_REF["outer_obs"]), dtype=np.float64)
    w2_out = np.asarray(d1.get("outer_obs_w2_bins", S227_VR1_REF["outer_w2"]), dtype=np.float64)
    obs_gm = np.asarray(d1.get("vetogm_ann_obs_bins", S227_VR1_REF["gm_obs"]), dtype=np.float64)
    obs_v2 = np.asarray(d2.get("obs_bins", S227_VR2_REF["obs"]), dtype=np.float64)

    p01 = float(np.clip(p01_info.get("p01_gm", 1.55e-4), 0.0, 0.05))
    p01_sig = 0.5 * max(float(p01_info.get("p01_hi", p01)) - float(p01_info.get("p01_lo", p01)), 0.3 * p01)

    rb_by_ym: dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
    for ym, ytag in ((0, "calypso_zero"), (1, "halbach_k2")):
        rf = raytrace_s229_rb_fp64(
            sv_fn["x0"], sv_fn["y0"], sv_fn["sx0"], sv_fn["sy0"], sv_fn["e0"], sv_fn["q0"],
            ft, eps_res["eps_reco_lut_3d"], eps_res["eps_cuts_r_1d"], kernel,
            k_rb=k_rb, is_calonu=False, yoke_mode=ym, seed_base=2292501 + 10 * ym,
            bend_asym=eps_res["bend_asym_coeff"], device=device,
        )
        rc = raytrace_s229_rb_fp64(
            sv_cn["x0"], sv_cn["y0"], sv_cn["sx0"], sv_cn["sy0"], sv_cn["e0"], sv_cn["q0"],
            ft, eps_res["eps_reco_lut_3d"], eps_res["eps_cuts_r_1d"], kernel,
            k_rb=k_rb, is_calonu=True, yoke_mode=ym, seed_base=2292502 + 10 * ym,
            bend_asym=eps_res["bend_asym_coeff"], device=device,
        )
        rb_by_ym[ytag] = (rf, rc)

    def _eval_vr_variant(use_s228_cap: bool, ytag: str) -> dict[str, Any]:
        rf, rc = rb_by_ym[ytag]
        fc = None if use_s228_cap else flux_calib
        w22 = _compute_ray_weights("2022_2023", sv_fn, s227_calib, fc, use_s228_capped=use_s228_cap)
        w24 = _compute_ray_weights("2024_noCaloNu", sv_fn, s227_calib, fc, use_s228_capped=use_s228_cap)
        w25 = _compute_ray_weights("2025_2026", sv_fn, s227_calib, fc, use_s228_capped=use_s228_cap)
        w25o = _compute_ray_weights("2025", sv_fn, s227_calib, fc, use_s228_capped=use_s228_cap)
        wcn = _compute_ray_weights("2024_CaloNu", sv_cn, s227_calib, fc, use_s228_capped=use_s228_cap)
        wf_r3 = RUN3_GEOM_LUMI_FB["2022_2023"] * w22 + RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"] * w24 + RUN25_26_FASERNU_FB * w25
        wc_r3 = RUN3_GEOM_LUMI_FB["2024_CaloNu"] * wcn
        w_gm59 = w25o * VETOGM_LIVE_LUMI_FB

        p_out = (wf_r3[:, None] * rf["g_vr1_out5"]).sum(axis=0) + (wc_r3[:, None] * rc["g_vr1_out5"]).sum(axis=0)
        v_out = ((wf_r3[:, None] * rf["g_vr1_out5"]) ** 2).sum(axis=0) + ((wc_r3[:, None] * rc["g_vr1_out5"]) ** 2).sum(axis=0)
        p_gm = (w_gm59[:, None] * rf["g_vr1_gm4"]).sum(axis=0)
        v_gm = ((w_gm59[:, None] * rf["g_vr1_gm4"]) ** 2).sum(axis=0)
        pv2_raw = (w_gm59[:, None] * rf["g_vr2_ex3"]).sum(axis=0)
        vv2_raw = ((w_gm59[:, None] * rf["g_vr2_ex3"]) ** 2).sum(axis=0)
        pv2_lo = (w_gm59[:, None] * rf["g_vr2_lowE3"]).sum(axis=0)

        p_v2 = np.array([pv2_raw[0] * (1.0 - p01), pv2_raw[1] * (1.0 - p01), pv2_raw[2] + p01 * (pv2_raw[0] + pv2_raw[1])])
        v_v2 = np.array([vv2_raw[0], vv2_raw[1], vv2_raw[2] + (p01_sig * (pv2_raw[0] + pv2_raw[1])) ** 2])
        p_v2_lo = np.array([pv2_lo[0] * (1.0 - p01), pv2_lo[1] * (1.0 - p01), pv2_lo[2] + p01 * (pv2_lo[0] + pv2_lo[1])])

        o1_all = np.concatenate([obs_out, obs_gm])
        w2_all = np.concatenate([w2_out, 2.0 * obs_gm])
        p1_all = np.concatenate([p_out, p_gm])
        v1_all = np.concatenate([v_out, v_gm])
        dev1, pulls1, pval1 = baker_cousins_pull(o1_all, p1_all, v1_all + (0.12 * p1_all) ** 2, w2_all, 67.0)
        dev2, pulls2, pval2 = baker_cousins_pull(obs_v2, p_v2, v_v2 + (0.10 * p_v2) ** 2, 2.0 * obs_v2, 2.0)

        vr1_2224: dict[str, Any] = {}
        if meta.get("has_data2224_vr1") and "data2224_vr1_rmax" in staged:
            hrm = np.asarray(staged["data2224_vr1_rmax"], dtype=np.float64)
            rc22 = 0.5 * (VR1_2224_EDGES[:-1] + VR1_2224_EDGES[1:])
            tsc7 = np.asarray(eps_res["eps_cuts_r_1d"], dtype=np.float64)[np.clip(np.searchsorted(EPS4_R_EDGES, rc22, side="right") - 1, 0, 13)]
            for ei, el, we, rbe in (
                (0, "2022_2023", w22 * RUN22_24_GEOM_LUMI_FB["2022_2023"], rf),
                (1, "2024_noCaloNu", w24 * RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"], rf),
                (2, "2024_CaloNu", wcn * RUN22_24_GEOM_LUMI_FB["2024_CaloNu"], rc),
            ):
                plt7 = (we[:, None] * rbe["g_vr1_2224_7"]).sum(axis=0)
                vlt7 = ((we[:, None] * rbe["g_vr1_2224_7"]) ** 2).sum(axis=0)
                for si, sl, sc7 in ((0, "lt1", np.ones(7)), (1, "tight", tsc7)):
                    o7 = np.array([float(np.sum(hrm[ei, si, 0, int(VR1_2224_EDGES[b]):int(VR1_2224_EDGES[b + 1])])) for b in range(7)])
                    p7 = plt7 * sc7
                    _, pl7, _ = baker_cousins_pull(o7, p7, vlt7 * (sc7 ** 2) + (0.12 * p7) ** 2, o7, 1.0)
                    # [100, 150) is bins 0..3
                    o_150, p_150 = float(np.sum(o7[:4])), float(np.sum(p7[:4]))
                    vr1_2224[f"{el}__{sl}"] = {
                        "obs": o7.tolist(), "pred": p7.tolist(), "pulls": pl7.tolist(),
                        "obs_sum": float(np.sum(o7)), "pred_sum": float(np.sum(p7)),
                        "ratio_all": float(np.sum(p7) / max(np.sum(o7), 1.0)),
                        "obs_100_150": o_150, "pred_100_150": p_150,
                        "ratio_100_150": float(p_150 / max(o_150, 1.0)),
                        "med_abs_pull": float(np.median(np.abs(pl7))),
                    }

        return {
            "vr1_sub_a": {"obs": obs_out.tolist(), "obs_w2": w2_out.tolist(), "pred": p_out.tolist(),
                          "ratio": float(np.sum(p_out) / max(np.sum(obs_out), 1.0))},
            "vr1_sub_b": {"obs": obs_gm.tolist(), "pred": p_gm.tolist(),
                          "ratio": float(np.sum(p_gm) / max(np.sum(obs_gm), 1.0))},
            "vr1_combined": {"ratio": float(np.sum(p1_all) / max(np.sum(o1_all), 1.0)),
                             "med_abs_pull": float(np.median(np.abs(pulls1))), "pulls": pulls1.tolist(),
                             "deviance": dev1, "p_value": pval1},
            "vr2": {"labels": list(S227_VR2_REF["labels"]), "obs": obs_v2.tolist(),
                    "pred": p_v2.tolist(), "pred_lowE_25_100": p_v2_lo.tolist(),
                    "pred_lowE_25_100_sum": float(np.sum(p_v2_lo)),
                    "pred_lowE_25_100_frac": float(np.sum(p_v2_lo) / max(np.sum(p_v2), 1.0e-12)),
                    "ratio": float(np.sum(p_v2) / max(np.sum(obs_v2), 1.0)),
                    "med_abs_pull": float(np.median(np.abs(pulls2))), "pulls": pulls2.tolist(),
                    "deviance": dev2, "p_value": pval2},
            "vr2_lowE_25_100": {
                "labels": list(S227_VR2_REF["labels"]),
                "pred": p_v2_lo.tolist(),
                "pred_sum": float(np.sum(p_v2_lo)),
                "frac_of_vr2": float(np.sum(p_v2_lo) / max(np.sum(p_v2), 1.0e-12)),
            },
            "vr1_2224_by_era": vr1_2224,
        }

    v_before = _eval_vr_variant(True, "calypso_zero")
    v_cz = _eval_vr_variant(False, "calypso_zero")
    v_k2 = _eval_vr_variant(False, "halbach_k2")

    # Compute Gate 2 closure metric across VR1 [100,150) eras + VR1_SubB + VR2
    g2_ratios: dict[str, float] = {
        "VR1_SubB_VetoGm": float(v_cz["vr1_sub_b"]["ratio"]),
        "VR2_VetoGm_BlindFold": float(v_cz["vr2"]["ratio"]),
    }
    for el in ("2022_2023", "2024_noCaloNu", "2024_CaloNu"):
        rec = v_cz["vr1_2224_by_era"].get(f"{el}__lt1")
        if rec:
            g2_ratios[f"VR1_2224_{el}_100_150"] = float(rec["ratio_100_150"])
    max_abs_err = max((abs(r - 1.0) for r in g2_ratios.values() if math.isfinite(r)), default=1.0)

    # Write unified before/after TSV
    rows: list[list[Any]] = []
    for i in range(5):
        o = obs_out[i]
        rows.append(["VR1_SubA_outer", "lt1_Run3", f"r[{VR1_OUTER_EDGES[i]:.0f},{VR1_OUTER_EDGES[i+1]:.0f})",
                     f"{o:.1f}", f"{v_before['vr1_sub_a']['pred'][i]:.2f}",
                     f"{v_cz['vr1_sub_a']['pred'][i]:.2f}", f"{v_k2['vr1_sub_a']['pred'][i]:.2f}",
                     f"{v_before['vr1_sub_a']['pred'][i]/max(o,1e-12):.3f}",
                     f"{v_cz['vr1_sub_a']['pred'][i]/max(o,1e-12):.3f}",
                     f"{v_k2['vr1_sub_a']['pred'][i]/max(o,1e-12):.3f}",
                     f"{v_cz['vr1_combined']['pulls'][i]:.3f}"])
    for i in range(4):
        o = obs_gm[i]
        rows.append(["VR1_SubB_VetoGm", "lt1_2025gm", f"r[{VR1_GM_EDGES[i]:.1f},{VR1_GM_EDGES[i+1]:.1f})",
                     f"{o:.1f}", f"{v_before['vr1_sub_b']['pred'][i]:.2f}",
                     f"{v_cz['vr1_sub_b']['pred'][i]:.2f}", f"{v_k2['vr1_sub_b']['pred'][i]:.2f}",
                     f"{v_before['vr1_sub_b']['pred'][i]/max(o,1e-12):.3f}",
                     f"{v_cz['vr1_sub_b']['pred'][i]/max(o,1e-12):.3f}",
                     f"{v_k2['vr1_sub_b']['pred'][i]/max(o,1e-12):.3f}",
                     f"{v_cz['vr1_combined']['pulls'][5+i]:.3f}"])
    for i, bn in enumerate(S227_VR2_REF["labels"]):
        o = obs_v2[i]
        rows.append(["VR2_VetoGm_BlindFold", "lt1_2025gm", bn,
                     f"{o:.1f}", f"{v_before['vr2']['pred'][i]:.2f}",
                     f"{v_cz['vr2']['pred'][i]:.2f}", f"{v_k2['vr2']['pred'][i]:.2f}",
                     f"{v_before['vr2']['pred'][i]/max(o,1e-12):.3f}",
                     f"{v_cz['vr2']['pred'][i]/max(o,1e-12):.3f}",
                     f"{v_k2['vr2']['pred'][i]/max(o,1e-12):.3f}",
                     f"{v_cz['vr2']['pulls'][i]:.3f}"])
    for i, bn in enumerate(S227_VR2_REF["labels"]):
        rows.append(["VR2_lowE_25_100", "lt1_2025gm_pred_subband", bn,
                     "nan", f"{v_before['vr2_lowE_25_100']['pred'][i]:.2f}",
                     f"{v_cz['vr2_lowE_25_100']['pred'][i]:.2f}", f"{v_k2['vr2_lowE_25_100']['pred'][i]:.2f}",
                     "nan", "nan", "nan", "nan"])
    for el in ("2022_2023", "2024_noCaloNu", "2024_CaloNu"):
        for sl in ("lt1", "tight"):
            rb, r0, r1 = (d["vr1_2224_by_era"].get(f"{el}__{sl}") for d in (v_before, v_cz, v_k2))
            if r0 is None:
                continue
            for b in range(7):
                o = r0["obs"][b]
                rows.append([f"VR1_2224_{el}", sl, f"r[{VR1_2224_EDGES[b]:.0f},{VR1_2224_EDGES[b+1]:.0f})",
                             f"{o:.1f}", f"{rb['pred'][b]:.2f}", f"{r0['pred'][b]:.2f}", f"{r1['pred'][b]:.2f}",
                             f"{rb['pred'][b]/max(o,1e-12):.3f}", f"{r0['pred'][b]/max(o,1e-12):.3f}",
                             f"{r1['pred'][b]/max(o,1e-12):.3f}", f"{r0['pulls'][b]:.3f}"])

    _write_tsv(
        out_dir / "vr_closure_before_after.tsv",
        ["region", "selection", "bin", "obs", "pred_s228_before", "pred_s229_calypso_zero", "pred_s229_halbach_k2",
         "ratio_before", "ratio_calypso_zero", "ratio_halbach_k2", "pull_calypso_zero"],
        rows,
    )
    return {
        "before_s228_cap": v_before,
        "after_calypso_zero": v_cz,
        "after_halbach_k2": v_k2,
        "g2_ratios": g2_ratios,
        "g2_max_abs_err": max_abs_err,
        "g2_pass_0p25": bool(max_abs_err <= 0.25),
        "g2_soft_0p35": bool(max_abs_err <= 0.35),
        "p01_gm_info": dict(p01_info),
    }


# ---------------------------------------------------------------------------
# 8. Stage P2b — 2-Fold Cross-Fitted RB-CV MFIS + PSIS k-hat + Cell LUT Export
# ---------------------------------------------------------------------------
def _load_shell_guard_spec(p1_summary_path: Path) -> dict[str, Any]:
    """
    Load Pareto-optimal shell guard cuts from WP2 `p1_5way_105mm/summary.json` for BOTH
    4ST-KF (`shell_guard_cut`) and 3ST (`shell_guard_cut_3st`), synced 1:1 with WP2 keys.
    Returns top-level 4ST keys for backward compatibility plus nested `"4ST-KF"` & `"3ST"` dicts.
    """
    base_4st: dict[str, Any] = {
        "source": "default_guard_fallback",
        "r_min_mm": 95.0, "r_max_mm": 105.0,
        "require_in_st0": True, "min_s0_sides": 2, "min_n_meas": 14,
        "max_chi2_ndf": 5.0, "r_ift_max_mm": 95.0, "max_abs_dthy": None,
        "max_abs_dkappa_seg123": None,
        "c5_signal_retention_shell": 0.92, "c4_bkg_rejection_shell": 0.65, "vn_miss_rejection_shell": 0.65,
    }
    base_3st = dict(base_4st)
    base_3st["require_in_st0"] = False
    base_3st["min_s0_sides"] = 0

    def _parse_block(sg: Mapping[str, Any], template: Mapping[str, Any], src: str) -> dict[str, Any]:
        out = dict(template)
        out["source"] = src
        key_map = (
            ("r_min_mm", ("apply_r_min_mm", "r_min_mm")),
            ("r_max_mm", ("apply_r_max_mm", "r_max_mm")),
            ("require_in_st0", ("require_in_st0",)),
            ("min_s0_sides", ("n_s0_sides_min", "min_s0_sides")),
            ("min_n_meas", ("n_meas_min", "min_n_meas")),
            ("max_chi2_ndf", ("chi2_ndf_max", "max_chi2_ndf")),
            ("r_ift_max_mm", ("r_ift_max_mm",)),
            ("max_abs_dthy", ("abs_dtheta_y_max", "max_abs_dthy")),
            ("max_abs_dkappa_seg123", ("abs_dkappa_seg123_max", "max_abs_dkappa_seg123")),
            ("c5_signal_retention_shell", ("c5_retention", "c5_signal_retention_shell")),
            ("c4_bkg_rejection_shell", ("c4_rejection", "c4_bkg_rejection_shell")),
            ("vn_miss_rejection_shell", ("vn_miss_rejection", "vn_miss_rejection_shell", "c4_rejection")),
        )
        for dst, aliases in key_map:
            for src_k in aliases:
                if src_k in sg and sg[src_k] is not None:
                    out[dst] = sg[src_k]
                    break
        return out

    try:
        j = json.loads(p1_summary_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        res = dict(base_4st)
        res["4ST-KF"] = dict(base_4st)
        res["3ST"] = dict(base_3st)
        return res

    sg4 = j.get("shell_guard_cut") or j.get("best_shell_guard") or {}
    sg3 = j.get("shell_guard_cut_3st") or sg4
    s4 = _parse_block(sg4, base_4st, str(p1_summary_path)) if isinstance(sg4, Mapping) and sg4 else dict(base_4st)
    s3 = _parse_block(sg3, base_3st, str(p1_summary_path)) if isinstance(sg3, Mapping) and sg3 else dict(base_3st)
    res = dict(s4)
    res["4ST-KF"] = s4
    res["3ST"] = s3
    return res


def _eval_s229_pilot_wp_mask(
    pilot: Mapping[str, np.ndarray], wp: Mapping[str, Any], *,
    tracking: str = "3ST", guard_spec: Mapping[str, Any] | None = None,
) -> np.ndarray:
    from s227_mfmc_geom_muon import FNB_X_MAX_MM, FNB_X_MIN_MM, FNB_Y_MAX_MM, FNB_Y_MIN_MM, VN_X_MAX_MM, VN_X_MIN_MM, VN_Y_MAX_MM, VN_Y_MIN_MM

    q0 = np.asarray(pilot["q0_raw"], dtype=np.float64)
    q1 = np.asarray(pilot["q1_raw"], dtype=np.float64)
    vn_q = np.isfinite(q0) & np.isfinite(q1) & (q0 < float(wp["q_vn"])) & (q1 < float(wp["q_vn"]))
    scint = (
        np.isfinite(pilot["v20_q"]) & (pilot["v20_q"] > 40.0)
        & np.isfinite(pilot["v21_q"]) & (pilot["v21_q"] > 40.0)
        & np.isfinite(pilot["tim_q_match"]) & (pilot["tim_q_match"] > 20.0)
        & np.isfinite(pilot["ps0_q"]) & (pilot["ps0_q"] > 2.5)
        & np.isfinite(pilot["ps1_q"]) & (pilot["ps1_q"] > 2.5)
    )
    use_4st = (tracking == "4ST-KF") and ("has_lead_4st" in pilot) and ("r_max_4st" in pilot)
    if use_4st:
        has_l = np.asarray(pilot["has_lead_4st"]) > 0
        nl = np.asarray(pilot["n_layers_4st"])
        nd = np.asarray(pilot["ndof_4st"], dtype=np.float64) if "ndof_4st" in pilot else np.full(nl.shape, 12.0, dtype=np.float64)
        c2 = np.asarray(pilot["chi2_ndf_4st"], dtype=np.float64)
        p0 = np.asarray(pilot.get("p0_4st", pilot["p0_gev"]), dtype=np.float64)
        pz = np.asarray(pilot["pz0_4st"], dtype=np.float64)
        chg = np.asarray(pilot.get("charge_4st", pilot["charge"]), dtype=np.float64)
        rm = np.asarray(pilot["r_max_4st"], dtype=np.float64)
        ri = np.asarray(pilot["r_ift_4st"], dtype=np.float64)
        rv = np.asarray(pilot["r_vn_4st"], dtype=np.float64)
        px0 = np.asarray(pilot.get("px0_4st", pilot["px0_gev"]), dtype=np.float64)
        py0 = np.asarray(pilot.get("py0_4st", pilot["py0_gev"]), dtype=np.float64)
        py1 = np.asarray(pilot.get("py1_4st", pilot.get("py1_gev", np.full(nl.shape, np.nan))), dtype=np.float64)
        pz1 = np.asarray(pilot.get("pz1_4st", pilot.get("pz1_gev", np.full(nl.shape, np.nan))), dtype=np.float64)
        xvn = np.asarray(pilot.get("x_vn_4st", pilot["x_vn"]), dtype=np.float64)
        yvn = np.asarray(pilot.get("y_vn_4st", pilot["y_vn"]), dtype=np.float64)
        xift = np.asarray(pilot.get("x_ift_4st", pilot.get("x_ift", np.full(nl.shape, np.nan))), dtype=np.float64)
        yift = np.asarray(pilot.get("y_ift_4st", pilot.get("y_ift", np.full(nl.shape, np.nan))), dtype=np.float64)
        th = np.where(np.isfinite(pz) & (pz > 0.0), 1000.0 * np.arctan2(np.hypot(px0, py0), pz), np.nan)
        qual = has_l & (nl >= 7) & np.isfinite(nd) & (nd >= 9.0) & np.isfinite(c2) & (c2 < 15.0)
        in_s0 = np.asarray(pilot.get("in_st0_4st", np.zeros_like(nl)), dtype=np.int32) == 1
        ns0 = np.asarray(pilot.get("n_s0_sides_4st", np.zeros_like(nl)), dtype=np.int32)
        nmeas = np.asarray(pilot.get("n_meas_4st", np.full_like(nl, 18)), dtype=np.int32)
    else:
        has_l = np.asarray(pilot["has_lead_track"]) > 0
        nl = np.asarray(pilot["n_layers"])
        nd = np.asarray(pilot["ndof"], dtype=np.float64)
        c2 = np.asarray(pilot["chi2_ndf"], dtype=np.float64)
        p0 = np.asarray(pilot["p0_gev"], dtype=np.float64)
        pz = np.asarray(pilot["pz0_gev"], dtype=np.float64)
        chg = np.asarray(pilot["charge"], dtype=np.float64)
        rm = np.asarray(pilot["r_max"], dtype=np.float64)
        ri = np.asarray(pilot["r_ift"], dtype=np.float64)
        rv = np.asarray(pilot["r_vn"], dtype=np.float64)
        py0 = np.asarray(pilot.get("py0_gev", np.full(nl.shape, np.nan)), dtype=np.float64)
        py1 = np.asarray(pilot.get("py1_gev", np.full(nl.shape, np.nan)), dtype=np.float64)
        pz1 = np.asarray(pilot.get("pz1_gev", np.full(nl.shape, np.nan)), dtype=np.float64)
        xvn = np.asarray(pilot["x_vn"], dtype=np.float64)
        yvn = np.asarray(pilot["y_vn"], dtype=np.float64)
        xift = np.asarray(pilot.get("x_ift", np.full(nl.shape, np.nan)), dtype=np.float64)
        yift = np.asarray(pilot.get("y_ift", np.full(nl.shape, np.nan)), dtype=np.float64)
        th = np.asarray(pilot["theta_mrad"], dtype=np.float64)
        qual = has_l & (nl >= 7) & np.isfinite(nd) & (nd >= 9.0) & np.isfinite(c2) & (c2 < 15.0)
        in_s0 = np.asarray(pilot.get("in_station0", np.zeros_like(nl)), dtype=np.int32) == 1
        ns0 = np.asarray(pilot.get("n_hits_st0", np.zeros_like(nl)), dtype=np.int32)
        nmeas = np.asarray(pilot.get("n_meas", np.full_like(nl, 16)), dtype=np.int32)

    kin = (
        np.isfinite(pz) & (pz > float(wp["pz_min"]))
        & np.isfinite(rm) & (rm >= float(wp.get("r_min", 0.0))) & (rm < float(wp["r_max"]))
        & np.isfinite(th) & (th < float(wp["theta"]))
    )
    if wp["coord"] == "box_aligned":
        dvn = np.minimum.reduce([xvn - VN_X_MIN_MM, VN_X_MAX_MM - xvn, yvn - VN_Y_MIN_MM, VN_Y_MAX_MM - yvn])
        kin &= np.isfinite(dvn) & (dvn >= float(wp["d_in_vn"])) & np.isfinite(ri) & (ri < float(wp["r_ift"]))
        if np.any(np.isfinite(xift)) and np.any(np.isfinite(yift)):
            dbox = np.minimum.reduce([xift - FNB_X_MIN_MM, FNB_X_MAX_MM - xift, yift - FNB_Y_MIN_MM, FNB_Y_MAX_MM - yift])
            kin &= np.isfinite(dbox) & (dbox >= float(wp["d_in_box"]))
    else:
        kin &= np.isfinite(ri) & (ri < float(wp["r_ift"])) & np.isfinite(rv) & (rv < float(wp["r_vn"]))

    m_tot = vn_q & scint & qual & kin
    if bool(wp.get("guard", False)) and guard_spec is not None:
        gs = guard_spec.get(tracking, guard_spec) if isinstance(guard_spec.get(tracking), Mapping) else guard_spec
        in_shell = (rm >= float(gs.get("r_min_mm", 95.0))) & (rm < float(gs.get("r_max_mm", 105.0)))
        g_ok = np.ones_like(m_tot, dtype=bool)
        if bool(gs.get("require_in_st0", False)):
            g_ok &= in_s0
            g_ok &= (ns0 >= int(gs.get("min_s0_sides", 0)))
        g_ok &= (nmeas < 0) | (nmeas >= int(gs.get("min_n_meas", 14)))
        g_ok &= (c2 <= float(gs.get("max_chi2_ndf", 5.0)))
        g_ok &= (ri <= float(gs.get("r_ift_max_mm", 95.0)))
        max_dthy = gs.get("max_abs_dthy")
        if max_dthy is not None and math.isfinite(float(max_dthy)):
            ok_dy = np.isfinite(py0) & np.isfinite(pz) & (pz > 1.0) & np.isfinite(py1) & np.isfinite(pz1) & (pz1 > 1.0)
            dthy = np.where(ok_dy, np.abs((py1 / np.where(ok_dy, pz1, 1.0)) - (py0 / np.where(ok_dy, pz, 1.0))), 0.0)
            g_ok &= (~ok_dy) | (dthy <= float(max_dthy))
        max_dk = gs.get("max_abs_dkappa_seg123")
        if max_dk is not None and math.isfinite(float(max_dk)):
            k_rec = np.where(np.isfinite(p0) & (p0 > 0.5) & (chg != 0.0), chg / np.where(p0 > 0.5, p0, 1.0), np.nan)
            if "seg1_tx" in pilot and "seg3_tx" in pilot:
                s1tx = np.asarray(pilot["seg1_tx"], dtype=np.float64)
                s3tx = np.asarray(pilot["seg3_tx"], dtype=np.float64)
                k_bend_d12 = 0.299792458 * abs(BY0_BORE_T) * 2.0
                k_seg = np.where(np.isfinite(s1tx) & np.isfinite(s3tx), (s3tx - s1tx) / k_bend_d12, np.nan)
            elif all(c in pilot for c in ("seg1_x", "seg2_x", "seg3_x")):
                s1x = np.asarray(pilot["seg1_x"], dtype=np.float64)
                s2x = np.asarray(pilot["seg2_x"], dtype=np.float64)
                s3x = np.asarray(pilot["seg3_x"], dtype=np.float64)
                ok_s = np.isfinite(s1x) & np.isfinite(s2x) & np.isfinite(s3x) & (np.abs(s1x) < 1.0e4) & (np.abs(s2x) < 1.0e4) & (np.abs(s3x) < 1.0e4)
                # Chord angle change (S2->S3) - (S1->S2) across 1.19m station arms, L_eff = 1.0 m dipole bend
                dtx_123 = ((s3x - s2x) - (s2x - s1x)) / 1190.0
                k_bend_sag = 0.299792458 * abs(BY0_BORE_T) * 1.0
                k_seg = np.where(ok_s, dtx_123 / k_bend_sag, np.nan)
            else:
                k_seg = np.full_like(k_rec, np.nan)
            ok_dk = np.isfinite(k_rec) & np.isfinite(k_seg)
            abs_dk = np.where(ok_dk, np.abs(k_seg - k_rec), 0.0)
            g_ok &= (~ok_dk) | (abs_dk <= float(max_dk))
        m_tot &= (~in_shell) | g_ok
    return m_tot


def run_s229_rbcv_mfis(
    staged: Mapping[str, np.ndarray], meta: Mapping[str, Any], strata: Sequence[Mapping[str, Any]],
    ft: Any, eps_res: Mapping[str, Any], s227_calib: Mapping[str, Any], flux_calib: Mapping[str, np.ndarray],
    kernel: Mapping[str, Any], guard_spec: Mapping[str, Any], out_dir: Path, lut_out_path: Path, *,
    m2_per_geom: int = 400_000, k_rb: int = 32, device: str = "cuda_strict",
) -> dict[str, Any]:
    """
    2-fold cross-fitted RB-CV MFIS:
      - Pairs `calypso_zero` `f^(2)` with Calypso `s229_pilot` (`is_canary == 0`) for unbiased RB-CV.
      - Computes `halbach_k2` envelope on the exact same high-stat rays.
      - Computes exact Kish `N_eff`, Vehtari PSIS `k_hat`, `rho_12`, `M_1`, Band-L vs Band-H, 3ST vs 4ST-KF.
      - Exports `s229_bgeom_cell_lut.npz` (`15r x 4pz x 5th x 8phi x 2q x 4era`).
    """
    from s227_mfmc_geom_muon import N_ANALYSIS_BINS, Z_GEN_PLANE_MM, _assign_analysis_bin_30, crossfit_mfmc_estimate, mc_gamma_poisson_ul
    from s227_unified_bkg_engine import RUN22_24_GEOM_LUMI_FB, RUN3_GEOM_LUMI_FB
    from s228_p1_epsreco_and_vr_closure import (
        LUT_ERA_LABELS, LUT_PHI_EDGES, LUT_PZ_EDGES, LUT_RMAX_EDGES, LUT_TH_EDGES,
        RUN22_24_TOTAL_FB, RUN25_26_FASERNU_FB, RUN3_TOTAL_FB,
    )

    eps_lut, eps_cuts, bend_asym = eps_res["eps_reco_lut_3d"], eps_res["eps_cuts_r_1d"], eps_res["bend_asym_coeff"]
    s_fn = sample_rays_from_s229_strata(strata, m2_per_geom, seed=2291001)
    s_cn = sample_rays_from_s229_strata(strata, m2_per_geom, seed=2291002)

    rb_fn_cz = raytrace_s229_rb_fp64(
        s_fn["x0"], s_fn["y0"], s_fn["sx0"], s_fn["sy0"], s_fn["e0"], s_fn["q0"],
        ft, eps_lut, eps_cuts, kernel, k_rb=k_rb, is_calonu=False, yoke_mode=0,
        seed_base=2292001, bend_asym=bend_asym, use_4st_kernel=False, device=device,
    )
    rb_cn_cz = raytrace_s229_rb_fp64(
        s_cn["x0"], s_cn["y0"], s_cn["sx0"], s_cn["sy0"], s_cn["e0"], s_cn["q0"],
        ft, eps_lut, eps_cuts, kernel, k_rb=k_rb, is_calonu=True, yoke_mode=0,
        seed_base=2292002, bend_asym=bend_asym, use_4st_kernel=False, device=device,
    )
    rb_fn_k2 = raytrace_s229_rb_fp64(
        s_fn["x0"], s_fn["y0"], s_fn["sx0"], s_fn["sy0"], s_fn["e0"], s_fn["q0"],
        ft, eps_lut, eps_cuts, kernel, k_rb=k_rb, is_calonu=False, yoke_mode=1,
        seed_base=2292001, bend_asym=bend_asym, use_4st_kernel=False, device=device,
    )
    rb_cn_k2 = raytrace_s229_rb_fp64(
        s_cn["x0"], s_cn["y0"], s_cn["sx0"], s_cn["sy0"], s_cn["e0"], s_cn["q0"],
        ft, eps_lut, eps_cuts, kernel, k_rb=k_rb, is_calonu=True, yoke_mode=1,
        seed_base=2292002, bend_asym=bend_asym, use_4st_kernel=False, device=device,
    )
    rb_fn_cz_4st = raytrace_s229_rb_fp64(
        s_fn["x0"], s_fn["y0"], s_fn["sx0"], s_fn["sy0"], s_fn["e0"], s_fn["q0"],
        ft, eps_lut, eps_cuts, kernel, k_rb=k_rb, is_calonu=False, yoke_mode=0,
        seed_base=2292001, bend_asym=bend_asym, use_4st_kernel=True, device=device,
    )
    rb_cn_cz_4st = raytrace_s229_rb_fp64(
        s_cn["x0"], s_cn["y0"], s_cn["sx0"], s_cn["sy0"], s_cn["e0"], s_cn["q0"],
        ft, eps_lut, eps_cuts, kernel, k_rb=k_rb, is_calonu=True, yoke_mode=0,
        seed_base=2292002, bend_asym=bend_asym, use_4st_kernel=True, device=device,
    )
    rb_fn_k2_4st = raytrace_s229_rb_fp64(
        s_fn["x0"], s_fn["y0"], s_fn["sx0"], s_fn["sy0"], s_fn["e0"], s_fn["q0"],
        ft, eps_lut, eps_cuts, kernel, k_rb=k_rb, is_calonu=False, yoke_mode=1,
        seed_base=2292001, bend_asym=bend_asym, use_4st_kernel=True, device=device,
    )
    rb_cn_k2_4st = raytrace_s229_rb_fp64(
        s_cn["x0"], s_cn["y0"], s_cn["sx0"], s_cn["sy0"], s_cn["e0"], s_cn["q0"],
        ft, eps_lut, eps_cuts, kernel, k_rb=k_rb, is_calonu=True, yoke_mode=1,
        seed_base=2292002, bend_asym=bend_asym, use_4st_kernel=True, device=device,
    )

    w_fn_22 = _compute_ray_weights("2022_2023", s_fn, s227_calib, flux_calib)
    w_fn_24 = _compute_ray_weights("2024_noCaloNu", s_fn, s227_calib, flux_calib)
    w_fn_25 = _compute_ray_weights("2025_2026", s_fn, s227_calib, flux_calib)
    w_cn_24 = _compute_ray_weights("2024_CaloNu", s_cn, s227_calib, flux_calib)

    w_fn_2224 = RUN22_24_GEOM_LUMI_FB["2022_2023"] * w_fn_22 + RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"] * w_fn_24
    w_cn_2224 = RUN22_24_GEOM_LUMI_FB["2024_CaloNu"] * w_cn_24
    w_fn_r3 = RUN3_GEOM_LUMI_FB["2022_2023"] * w_fn_22 + RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"] * w_fn_24 + RUN25_26_FASERNU_FB * w_fn_25
    w_cn_r3 = RUN3_GEOM_LUMI_FB["2024_CaloNu"] * w_cn_24

    # Load s229_pilot (strictly is_canary == 0!) and pair with calypso_zero f^(2)
    has_pilot = bool(meta.get("has_mfis_pilot")) and ("pilot__log_q_mfis_slope" in staged)
    pilot_diag: dict[str, Any] = {"has_mfis_pilot": has_pilot, "n_nan_inf_weights": 0, "n_canary_excluded": 0}
    pilot_g: dict[str, dict[str, Any]] = {}
    if has_pilot:
        pa = {k.split("pilot__", 1)[1]: staged[k] for k in staged if k.startswith("pilot__")}
        is_can = np.asarray(pa.get("is_canary", np.zeros(len(pa["log_q_mfis_slope"]))), dtype=np.int32) != 0
        pilot_diag["n_canary_excluded"] = int(np.count_nonzero(is_can))
        is_cnp = np.asarray(pa["is_calonu_geom"], dtype=np.int32) != 0
        for gname, mg, is_cn in (("fasernu", (~is_can) & (~is_cnp), False), ("calonu", (~is_can) & is_cnp, True)):
            idx = np.flatnonzero(mg)
            if idx.size < 20:
                continue
            sub = {k: v[idx] for k, v in pa.items()}
            vx, vy, vz, sx, sy, e0 = (
                np.asarray(sub[c], dtype=np.float64)
                for c in ("truth_vx_mm", "truth_vy_mm", "truth_vz_mm", "truth_sx", "truth_sy", "truth_e_gev")
            )
            qtr = np.where(np.asarray(sub["truth_pdg"], dtype=np.int32) == 13, -1.0, 1.0)
            dzb = Z_GEN_PLANE_MM - np.where(np.isfinite(vz), vz, Z_GEN_PLANE_MM)
            x0p, y0p = vx + sx * dzb, vy + sy * dzb
            lqs = np.asarray(sub["log_q_mfis_slope"], dtype=np.float64)

            def _pw(ename: str) -> tuple[np.ndarray, int]:
                pe = eval_s229_abs_flux(ename, x0p, y0p, sx, sy, e0, qtr, s227_calib, flux_calib, lumi_fb=1.0)
                bad = (~np.isfinite(lqs)) | (~np.isfinite(pe)) | (pe <= 0.0)
                we = np.where(~bad, np.exp(np.log(np.maximum(pe, 1.0e-300)) - np.where(~bad, lqs, 0.0)), 0.0)
                return np.where(np.isfinite(we), we, 0.0), int(np.count_nonzero(bad))

            if not is_cn:
                w22, b22 = _pw("2022_2023")
                w24, b24 = _pw("2024_noCaloNu")
                w25, b25 = _pw("2025_2026")
                pilot_diag["n_nan_inf_weights"] += max(b22, b24, b25)
                w2224 = RUN22_24_GEOM_LUMI_FB["2022_2023"] * w22 + RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"] * w24
                wr3 = RUN3_GEOM_LUMI_FB["2022_2023"] * w22 + RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"] * w24 + RUN25_26_FASERNU_FB * w25
            else:
                wcn, bcn = _pw("2024_CaloNu")
                pilot_diag["n_nan_inf_weights"] += bcn
                w2224 = RUN22_24_GEOM_LUMI_FB["2024_CaloNu"] * wcn
                wr3 = RUN3_GEOM_LUMI_FB["2024_CaloNu"] * wcn

            rb_p = raytrace_s229_rb_fp64(
                x0p, y0p, sx, sy, e0, qtr, ft, eps_lut, eps_cuts, kernel,
                k_rb=k_rb, is_calonu=is_cn, yoke_mode=0, seed_base=2293001 + (10 if is_cn else 0),
                bend_asym=bend_asym, use_4st_kernel=False, device=device,
            )
            rb_p_4st = raytrace_s229_rb_fp64(
                x0p, y0p, sx, sy, e0, qtr, ft, eps_lut, eps_cuts, kernel,
                k_rb=k_rb, is_calonu=is_cn, yoke_mode=0, seed_base=2293001 + (10 if is_cn else 0),
                bend_asym=bend_asym, use_4st_kernel=True, device=device,
            )
            pilot_g[gname] = {
                "sub": sub, "n": int(idx.size), "e_true": e0,
                "w_2224": w2224, "w_r3": wr3, "rb_pair": rb_p, "rb_pair_4st": rb_p_4st,
                "fold_a": (np.asarray(sub["event_id"], dtype=np.uint64) & np.uint64(1)) == np.uint64(0),
            }

    mfis_rows: list[list[Any]] = []
    wp_results: dict[str, dict[str, Any]] = {}
    tail_weights_store: dict[str, np.ndarray] = {}
    rb_scale_fn, rb_scale_cn = 1.0, 1.0
    rb_scale_fn_from_pilot, rb_scale_cn_from_pilot = False, False

    band_defs = (("all", 0.0, 1.0e9), ("Band_L", 25.0, 100.0), ("Band_H", 100.0, 1.0e9))
    per_defs = (
        ("2022_24", RUN22_24_TOTAL_FB, w_fn_2224, w_cn_2224, "w_2224"),
        ("Run3", RUN3_TOTAL_FB, w_fn_r3, w_cn_r3, "w_r3"),
    )
    trk_list = ("3ST", "4ST-KF")

    for wp in S229_WP_SPECS:
        wid, gk = str(wp["id"]), str(wp["gkey"])
        for trk in trk_list:
            # For non-shell WP1/WP2 we only need 3ST unless pilot has 4ST
            if trk == "4ST-KF" and wid in ("WP1_box", "WP2_circle"):
                continue
            rb_fn_cz_t = rb_fn_cz_4st if trk == "4ST-KF" else rb_fn_cz
            rb_cn_cz_t = rb_cn_cz_4st if trk == "4ST-KF" else rb_cn_cz
            rb_fn_k2_t = rb_fn_k2_4st if trk == "4ST-KF" else rb_fn_k2
            rb_cn_k2_t = rb_cn_k2_4st if trk == "4ST-KF" else rb_cn_k2
            gs_trk = guard_spec.get(trk, guard_spec) if isinstance(guard_spec.get(trk), Mapping) else guard_spec
            rb_pk = "rb_pair_4st" if trk == "4ST-KF" else "rb_pair"
            for blbl, elo, ehi in band_defs:
                if trk == "4ST-KF" and blbl != "all":
                    continue
                m_bfn = (s_fn["e0"] >= elo) & (s_fn["e0"] < ehi)
                m_bcn = (s_cn["e0"] >= elo) & (s_cn["e0"] < ehi)
                for plbl, ltot, wf_g, wc_g, pwk in per_defs:
                    if blbl != "all" and plbl != "Run3":
                        continue
                    g_fn_cz = np.where(m_bfn, rb_fn_cz_t[gk], 0.0)
                    g_cn_cz = np.where(m_bcn, rb_cn_cz_t[gk], 0.0)
                    g_fn_k2 = np.where(m_bfn, rb_fn_k2_t[gk], 0.0)
                    g_cn_k2 = np.where(m_bcn, rb_cn_k2_t[gk], 0.0)
                    is_guarded = bool(wp.get("guard", False))
                    g_rej = 1.0
                    if is_guarded:
                        rej_f = _safe_float(gs_trk.get("vn_miss_rejection_shell"), _safe_float(gs_trk.get("c4_bkg_rejection_shell"), 0.65))
                        g_rej = float(np.clip(1.0 - rej_f, 0.02, 1.0))
                        if wid == "R105_shell_guard":
                            g_fn_cz = g_fn_cz * g_rej; g_cn_cz = g_cn_cz * g_rej
                            g_fn_k2 = g_fn_k2 * g_rej; g_cn_k2 = g_cn_k2 * g_rej
                        else:
                            # Guard applies ONLY inside [95, 105] shell
                            g_fn_cz = np.where(m_bfn, rb_fn_cz_t["g_wp0"] + g_rej * rb_fn_cz_t["g_shell"], 0.0)
                            g_cn_cz = np.where(m_bcn, rb_cn_cz_t["g_wp0"] + g_rej * rb_cn_cz_t["g_shell"], 0.0)
                            g_fn_k2 = np.where(m_bfn, rb_fn_k2_t["g_wp0"] + g_rej * rb_fn_k2_t["g_shell"], 0.0)
                            g_cn_k2 = np.where(m_bcn, rb_cn_k2_t["g_wp0"] + g_rej * rb_cn_k2_t["g_shell"], 0.0)

                    y2f_cz, v2f_cz = float(np.sum(wf_g * g_fn_cz)), float(np.sum((wf_g * g_fn_cz) ** 2))
                    y2c_cz, v2c_cz = float(np.sum(wc_g * g_cn_cz)), float(np.sum((wc_g * g_cn_cz) ** 2))
                    y2_cz = y2f_cz + y2c_cz
                    y2_k2 = float(np.sum(wf_g * g_fn_k2)) + float(np.sum(wc_g * g_cn_k2))
                    k2_ratio = float(y2_k2 / y2_cz) if y2_cz > 1.0e-12 else 1.0

                    mu_t = var_t = var_n = 0.0
                    rhos, wp_list, pilot_w_supp = [], [], []
                    npass, ngen, mode = 0, 0, "rb_f2_gpu_only"
                    for gn, y2g, v2g in (("fasernu", y2f_cz, v2f_cz), ("calonu", y2c_cz, v2c_cz)):
                        if gn in pilot_g:
                            mode = "rbcv_mfis_2fold"
                            pg = pilot_g[gn]
                            rb_pr = pg[rb_pk]
                            m_eb = (pg["e_true"] >= elo) & (pg["e_true"] < ehi)
                            mh = m_eb & _eval_s229_pilot_wp_mask(pg["sub"], wp, tracking=trk, guard_spec=guard_spec)
                            # Apply IDENTICAL g_rej transform to paired lf_g as to y2g so E[Y2_m2] == E[Y2_m1] strictly!
                            if is_guarded:
                                if wid == "R105_shell_guard":
                                    lf_g = np.where(m_eb, rb_pr[gk] * g_rej, 0.0)
                                else:
                                    lf_g = np.where(m_eb, rb_pr["g_wp0"] + g_rej * rb_pr["g_shell"], 0.0)
                            else:
                                lf_g = np.where(m_eb, rb_pr[gk], 0.0)
                            wev = pg[pwk]
                            r = crossfit_mfmc_estimate(mh.astype(np.float64) * wev, lf_g * wev, y2g, v2g, fold_mask_a=pg["fold_a"])
                            mg = max(0.0, float(r["mu_mfmc"]))
                            mu_t += mg
                            var_t += max(0.0, float(r["var_mfmc"]))
                            var_n += max(0.0, float(r["var_hf"]))
                            rhos.append(float(r["rho12_cv"]))
                            npass += int(np.count_nonzero(mh))
                            ngen += pg["n"]
                            w_unit = wev / float(pg["n"])
                            if np.any(mh):
                                wp_list.append(w_unit[mh])
                            # Pilot support weights ONLY for k=0 floor (NEVER GPU surrogate weights!)
                            supp = m_eb & (lf_g > 0.0) & (w_unit > 0.0)
                            pilot_w_supp.append(w_unit[supp] if np.any(supp) else w_unit[m_eb & (w_unit > 0.0)])
                            if wid == "R105" and trk == "3ST" and blbl == "all" and plbl == "Run3" and y2g > 0.0 and mg > 0.0:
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
                            neff = (sw * sw / sw2) if sw2 > 0.0 else 0.0
                            wtyp = float(np.median(wcat))
                            psis = compute_psis_khat(wcat)
                            w_store = wcat
                        else:
                            # Strictly NEVER substitute surrogate GPU weights when pilot k_pass == 0!
                            neff = 0.0
                            pcat = np.concatenate([a for a in pilot_w_supp if a.size > 0]) if any(a.size > 0 for a in pilot_w_supp) else np.empty(0)
                            wtyp = float(np.median(pcat)) if pcat.size > 0 else 0.0
                            psis = compute_psis_khat(np.empty(0))
                            w_store = pcat
                    else:
                        wf2 = np.concatenate([wf_g * g_fn_cz, wc_g * g_cn_cz])
                        pos = wf2[wf2 > 0.0]
                        sw, sw2 = float(np.sum(pos)), float(np.sum(pos * pos))
                        neff = (sw * sw / sw2) if sw2 > 0.0 else 0.0
                        wtyp = float(np.median(pos)) if pos.size > 0 else 0.0
                        psis = compute_psis_khat(pos)
                        w_store = pos

                    m1 = (var_n / var_t) if (var_t > 1.0e-30 and var_n > 0.0) else 1.0
                    rho = float(np.mean(rhos)) if rhos else 0.0
                    ul90 = mc_gamma_poisson_ul(mu_t, var_t, cl=0.90, w_typ=wtyp)
                    b_k2_env = mu_t * k2_ratio if mu_t > 0.0 else y2_k2
                    db_k2 = b_k2_env - mu_t
                    k_key = f"{wid}__{trk}__{blbl}__{plbl}"
                    if blbl == "all" and plbl == "Run3" and trk == "3ST" and w_store.size > 0:
                        tail_weights_store[wid] = w_store[:50_000].copy()

                    wp_results[k_key] = {
                        "wp_id": wid, "tracking": trk, "band": blbl, "period": plbl, "mode": mode,
                        "lumi_fb": ltot, "n_gen": ngen, "n_pass_raw": npass,
                        "b_geom": mu_t, "sigma_mc": math.sqrt(max(var_t, 0.0)), "ul90": ul90,
                        "b_geom_halbach_k2": b_k2_env, "delta_b_k2_minus_zero": db_k2, "k2_over_zero_ratio": k2_ratio,
                        "kish_neff": neff, "psis_khat": psis["khat"], "psis_khat_raw": psis["khat_raw"],
                        "psis_m_tail": psis["m_tail"], "rho12_cv": rho, "m1_var_reduction": m1, "w_typ_used": wtyp,
                    }
                    mfis_rows.append([
                        wid, trk, blbl, plbl, mode, f"{ltot:.3f}", str(ngen), str(npass),
                        f"{mu_t:.6e}", f"{math.sqrt(max(var_t, 0.0)):.6e}", f"{ul90:.6e}",
                        f"{b_k2_env:.6e}", f"{k2_ratio:.4f}", f"{neff:.2f}",
                        f"{psis['khat']:.4f}" if math.isfinite(psis["khat"]) else "nan",
                        f"{rho:.4f}", f"{m1:.4f}",
                    ])

    _write_tsv(
        out_dir / "mfis_bgeom_diagnostics.tsv",
        ["wp_id", "tracking", "band", "period", "mode", "lumi_fb", "n_gen", "n_pass_raw",
         "B_geom_calypso_zero", "sigma_mc", "UL90", "B_geom_halbach_k2", "k2_over_zero",
         "kish_Neff", "psis_khat", "rho12_cv", "M1_var_reduction"],
        mfis_rows,
    )

    # Export `s229_bgeom_cell_lut.npz` (`15r x 4pz x 5th x 8phi x 2q x 4era`, compatible with `s228_p2`!)
    cy = np.zeros((15, 4, 5, 8, 2, 4), dtype=np.float64)
    cv = np.zeros((15, 4, 5, 8, 2, 4), dtype=np.float64)
    cy_k2 = np.zeros((15, 4, 5, 8, 2, 4), dtype=np.float64)
    cb30y = np.zeros((15, 4, 5, 2, 4, N_ANALYSIS_BINS), dtype=np.float64)
    cb30v = np.zeros((15, 4, 5, 2, 4, N_ANALYSIS_BINS), dtype=np.float64)
    for ei, rbd_cz, rbd_k2, we in (
        (0, rb_fn_cz, rb_fn_k2, w_fn_22 * RUN3_GEOM_LUMI_FB["2022_2023"] * rb_scale_fn),
        (1, rb_fn_cz, rb_fn_k2, w_fn_24 * RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"] * rb_scale_fn),
        (2, rb_cn_cz, rb_cn_k2, w_cn_24 * RUN3_GEOM_LUMI_FB["2024_CaloNu"] * rb_scale_cn),
        (3, rb_fn_cz, rb_fn_k2, w_fn_25 * RUN25_26_FASERNU_FB * rb_scale_fn),
    ):
        for rbd, dst_y, dst_v, fill_b30 in ((rbd_cz, cy, cv, True), (rbd_k2, cy_k2, None, False)):
            rm, pz, th, ri, rv = rbd["r_max_k0"], rbd["pz0_k0"], rbd["theta_k0"], rbd["r_ift_k0"], rbd["r_vn_k0"]
            qr = rbd["q_reco_k0"]
            wt = we * rbd["p_tht_k0"]
            mok = (wt > 0.0) & np.isfinite(rm) & np.isfinite(pz) & np.isfinite(th) & (pz >= 100.0) & (rm < 210.0) & (th < 45.0) & (ri < 95.0) & (rv < 120.0)
            if not np.any(mok):
                continue
            ir = np.clip(np.searchsorted(LUT_RMAX_EDGES, rm[mok], side="right") - 1, 0, 14)
            ip = np.clip(np.searchsorted(LUT_PZ_EDGES, pz[mok], side="right") - 1, 0, 3)
            it = np.clip(np.searchsorted(LUT_TH_EDGES, th[mok], side="right") - 1, 0, 4)
            iph = np.clip(np.searchsorted(LUT_PHI_EDGES, np.arctan2(rbd["y_s1_k0"][mok], rbd["x_s1_k0"][mok]), side="right") - 1, 0, 7)
            iq = np.where(qr[mok] > 0.0, 0, 1)  # 0=mup, 1=mum (matches s228_p1 & s228_p2!)
            wv = wt[mok]
            np.add.at(dst_y, (ir, ip, it, iph, iq, ei), wv)
            if dst_v is not None:
                np.add.at(dst_v, (ir, ip, it, iph, iq, ei), wv * wv)
            if fill_b30:
                b30 = _assign_analysis_bin_30(pz[mok], qr[mok], th[mok], r_vn_mm=rv[mok])
                np.add.at(cb30y, (ir, ip, it, iq, ei, b30), wv)
                np.add.at(cb30v, (ir, ip, it, iq, ei, b30), wv * wv)

    wfl = float(np.median(w_fn_24[w_fn_24 > 0.0])) * 100.0 if np.any(w_fn_24 > 0.0) else 1.0e-4
    # Canonical s228_p2:1558-1563 keys mapping to `"all"` band (never `"Band_H"`!)
    wp_summary_lut = dict(wp_results)
    for alias_k, src_k in (
        ("WP0_q30__Run3_335p92fb", "WP0_95__3ST__all__Run3"),
        ("WP1_box_q30__Run3_335p92fb", "WP1_box__3ST__all__Run3"),
        ("WP2_circle_q30__Run3_335p92fb", "WP2_circle__3ST__all__Run3"),
    ):
        if src_k in wp_results:
            wp_summary_lut[alias_k] = wp_results[src_k]
    lut_out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        lut_out_path,
        rmax_edges_mm=LUT_RMAX_EDGES, pz_edges_gev=LUT_PZ_EDGES, theta_edges_mrad=LUT_TH_EDGES,
        phi_edges_rad=LUT_PHI_EDGES, charge_labels=np.array(["mup", "mum"], dtype=np.str_),
        era_labels=np.array(LUT_ERA_LABELS, dtype=np.str_),
        bgeom_yield=cy, bgeom_var_mc=cv, bgeom_yield_k2=cy_k2,
        bgeom_w_eff=np.where(cy > 0.0, cv / np.maximum(cy, 1.0e-300), wfl),
        bgeom_bin30_yield=cb30y, bgeom_bin30_var_mc=cb30v,
        rb_scale_fn=np.array([rb_scale_fn]), rb_scale_cn=np.array([rb_scale_cn]),
        wp_summary_json=np.array(json.dumps(_sanitize_json_local(wp_summary_lut), sort_keys=True, allow_nan=False), dtype=np.str_),
    )
    return {
        "pilot_diag": {**pilot_diag, "rb_scale_fn_from_pilot": rb_scale_fn_from_pilot, "rb_scale_cn_from_pilot": rb_scale_cn_from_pilot},
        "wp_results": wp_results,
        "tail_weights": tail_weights_store,
        "lut_path": str(lut_out_path),
    }


# ---------------------------------------------------------------------------
# 9. Stage P3 — 4 Primary Arms, Disjoint Ledger, 2022-24 Shell Sanity & 6-Gate Verdict
# ---------------------------------------------------------------------------
def _fit_fourier_cos2phi(phi_centers: np.ndarray, counts: np.ndarray) -> dict[str, Any]:
    """Fit `c0 + A1 cos(phi) + S1 sin(phi) + A2 cos(2phi) + B2 sin(2phi)` to azimuthal histogram."""
    y = np.asarray(counts, dtype=np.float64)
    ph = np.asarray(phi_centers, dtype=np.float64)
    tot = float(np.sum(y))
    if tot < 10.0 or y.size < 8:
        return {"valid": False, "n_tot": tot, "c0": float("nan"), "A2": float("nan"), "sig_A2": float("nan"),
                "z_A2": float("nan"), "p_cos2phi": 1.0, "p_flat": 1.0, "horiz_over_vert": float("nan")}
    # WLS with Poisson variance floored at mean/2 to avoid zero-bin bias
    var = np.maximum(y, max(tot / float(y.size), 1.0))
    w_inv = 1.0 / var
    x_mat = np.column_stack([np.ones_like(ph), np.cos(ph), np.sin(ph), np.cos(2.0 * ph), np.sin(2.0 * ph)])
    xtw = x_mat.T * w_inv[None, :]
    cov = np.linalg.pinv(xtw @ x_mat)
    beta = cov @ (xtw @ y)
    se = np.sqrt(np.maximum(np.diag(cov), 1.0e-30))
    c0, a2, b2 = float(beta[0]), float(beta[3]), float(beta[4])
    sa2, sb2 = float(se[3]), float(se[4])
    z_a2 = a2 / max(sa2, 1.0e-12)
    # 2-DOF Wald test for (A2, B2) = (0, 0)
    sub_cov = cov[3:5, 3:5]
    sub_b = beta[3:5]
    chi2_2 = float(sub_b @ np.linalg.pinv(sub_cov) @ sub_b)
    p_c2 = float(scipy_chi2.sf(max(chi2_2, 0.0), df=2))
    # Overall flatness chi2
    mu_flat = tot / float(y.size)
    chi2_f = float(np.sum(((y - mu_flat) ** 2) / max(mu_flat, 1.0)))
    p_flat = float(scipy_chi2.sf(max(chi2_f, 0.0), df=max(int(y.size) - 1, 1)))
    m_h = np.abs(np.cos(2.0 * ph)) > 0.5
    m_hor = np.cos(2.0 * ph) > 0.5
    m_ver = np.cos(2.0 * ph) < -0.5
    n_hor, n_ver = float(np.sum(y[m_hor])), float(np.sum(y[m_ver]))
    return {
        "valid": True, "n_tot": tot, "c0": c0, "A1": float(beta[1]), "S1": float(beta[2]),
        "A2": a2, "sig_A2": sa2, "B2": b2, "sig_B2": sb2,
        "A2_rel": a2 / max(c0, 1.0e-9), "z_A2": z_a2, "chi2_2phi": chi2_2,
        "p_cos2phi": p_c2, "p_flat": p_flat,
        "n_horiz_cos2gt0p5": n_hor, "n_vert_cos2ltm0p5": n_ver,
        "horiz_over_vert": float(n_hor / max(n_ver, 1.0)), "n_active_bins": int(np.count_nonzero(m_h)),
    }


def _evaluate_shell_2224_sanity(
    staged: Mapping[str, np.ndarray], meta: Mapping[str, Any], soa: Mapping[str, Any],
    s_pred_2224_by_shell: Mapping[str, float], b_pred_2224_by_shell: Mapping[str, float],
    b_var_2224_by_shell: Mapping[str, float], out_dir: Path,
) -> dict[str, Any]:
    """
    Unblinded `2022-24` (`186.175 fb^-1`, `run <= 17230`) shell sanity in `[95, 100)` & `[100, 105) mm`:
      1. Exact unblinded quiet-VN SR counts from `t_ben_prd_ledger` (`passRed30` bit 9, compared
         against exact 3-era 2022-24 `charge_mode="q_red_prd"` predicted `S + B_tot`).
      2. `baker_cousins_pull` vs exact 3-era `2022-24` `S + B_tot` (`q_red_prd`).
      3. `h_vr1_rphi` `[100, 105)` `cos 2phi` harmonic test (no `phi ~ 0/180 deg` spike).
      4. Disjoint 2022-24 W1 `q_+/q_-` in `[98, 108] mm` via chunked `data_wide` + `data_vetogm`.
    """
    from s227_unified_bkg_engine import (
        FLAG_BLIND_L2, FLAG_BLIND_L3, FLAG_BLIND_L4, FLAG_BLINDED_NOPS23,
        FLAG_DEAD_VN_HV, FLAG_HAS_RED, FLAG_IS_MC, FLAG_IS_W1_PROMPT2H,
        FLAG_VETOGM_ACTIVE, PERIOD_2022, PERIOD_2023, PERIOD_2024_CALO,
        PERIOD_2024_POST, PERIOD_2024_PRE,
    )
    from s228_p1_epsreco_and_vr_closure import RUN22_24_TOTAL_FB, RUN3_TOTAL_FB, baker_cousins_pull

    lumi_sc = float(RUN22_24_TOTAL_FB / RUN3_TOTAL_FB)
    shell_defs = (("core_0_95", 0.0, 95.0), ("shell_95_100", 95.0, 100.0), ("shell_100_105", 100.0, 105.0))
    obs_ledger_red30_and_raw30: dict[str, float] = {k: float("nan") for k, _, _ in shell_defs}
    obs_ledger_red30: dict[str, float] = {k: float("nan") for k, _, _ in shell_defs}
    obs_bfake_cr: dict[str, float] = {k: float("nan") for k, _, _ in shell_defs}
    obs_vr1_rmax: dict[str, float] = {k: float("nan") for k, _, _ in shell_defs}

    if meta.get("has_data2224_ledger") and "ledger__r_max" in staged:
        runs = np.asarray(staged["ledger__run"], dtype=np.int32)
        if runs.size > 0 and int(np.max(runs)) > MAX_UNBLINDED_RUN_2224:
            raise RuntimeError(f"BLINDING ABORT: ledger max run={int(np.max(runs))} > {MAX_UNBLINDED_RUN_2224}")
        sm = np.asarray(staged["ledger__sel_mask"], dtype=np.uint32)
        rm = np.asarray(staged["ledger__r_max"], dtype=np.float64)
        ri = np.asarray(staged["ledger__r_ift"], dtype=np.float64)
        rv = np.asarray(staged["ledger__r_vn"], dtype=np.float64)
        th = np.asarray(staged["ledger__theta"], dtype=np.float64)
        pz = np.asarray(staged["ledger__pz0"], dtype=np.float64)
        q0 = np.asarray(staged["ledger__q0_raw"], dtype=np.float64)
        q1 = np.asarray(staged["ledger__q1_raw"], dtype=np.float64)
        not8248 = (runs != 8248) & ((sm & np.uint32(1 << 12)) == 0)
        # Bit 9 = r_max<105 & r_ift<95 & r_vn<120 & theta<35 & pz>100 & passRed30 & passQual & passDownFit
        base_l = not8248 & ((sm & np.uint32((1 << 9) | (1 << 3))) != 0) & (ri < 95.0) & (rv < 120.0) & (th < 25.0) & (pz > 100.0)
        m_red30 = base_l
        m_red_and_raw = base_l & np.isfinite(q0) & (q0 < 30.0) & np.isfinite(q1) & (q1 < 30.0)
        for k, rlo, rhi in shell_defs:
            obs_ledger_red30[k] = float(np.count_nonzero(m_red30 & (rm >= rlo) & (rm < rhi)))
            obs_ledger_red30_and_raw30[k] = float(np.count_nonzero(m_red_and_raw & (rm >= rlo) & (rm < rhi)))

    if int(staged.get("has_data2224", 0)) == 1 and "data_bfake_w0" in staged:
        h0 = np.asarray(staged["data_bfake_w0"], dtype=np.float64)  # (13, 5, 5, 9, 2, 3, 2)
        # Caveat: vnCat=1 is passRed30 (NOT raw30) and h_bfake_cr omits r_vn < 120 mm cut
        sl = h0[:, 0:2, 0:2, 4:9, 1, 1, 1]
        obs_bfake_cr["core_0_95"] = float(np.sum(sl[0:3]))
        obs_bfake_cr["shell_95_100"] = float(np.sum(sl[3]))
        obs_bfake_cr["shell_100_105"] = float(np.sum(sl[4]))

    if meta.get("has_data2224_vr1") and "data2224_vr1_rmax" in staged:
        hrm = np.asarray(staged["data2224_vr1_rmax"], dtype=np.float64)  # (3, 2[lt1,tight], 2[quiet_vn,all], 220)
        # Caveat: h_vr1_rmax has no r_ift / r_vn / theta cut (inclusive in angle & extrapolation)
        h_tq = np.sum(hrm[:, 1, 0, :], axis=0)
        obs_vr1_rmax["core_0_95"] = float(np.sum(h_tq[0:95]))
        obs_vr1_rmax["shell_95_100"] = float(np.sum(h_tq[95:100]))
        obs_vr1_rmax["shell_100_105"] = float(np.sum(h_tq[100:105]))

    # Compare shell [95, 100) and [100, 105) observed `passRed30` vs exact 3-era 2022-24 `q_red_prd` (S + B_tot)
    obs_vec, pred_vec, var_vec = [], [], []
    tsv_rows: list[list[Any]] = []
    shell_details: dict[str, Any] = {}
    for k, rlo, rhi in shell_defs:
        obs_use = obs_ledger_red30[k] if math.isfinite(obs_ledger_red30[k]) else obs_bfake_cr[k]
        s_2224 = float(s_pred_2224_by_shell.get(k, 0.0))
        b_2224 = float(b_pred_2224_by_shell.get(k, 0.0))
        tot_2224 = s_2224 + b_2224
        v_2224 = float(b_var_2224_by_shell.get(k, 0.0)) + (0.08 * tot_2224) ** 2
        if math.isfinite(obs_use):
            _, pl_arr, pv = baker_cousins_pull(np.array([obs_use]), np.array([tot_2224]), np.array([v_2224]), np.array([obs_use]), 1.0)
            pull_v = float(pl_arr[0])
        else:
            pull_v, pv = float("nan"), float("nan")
        if k in ("shell_95_100", "shell_100_105") and math.isfinite(obs_use):
            obs_vec.append(obs_use); pred_vec.append(tot_2224); var_vec.append(v_2224)
        shell_details[k] = {
            "r_lo_mm": rlo, "r_hi_mm": rhi,
            "obs_ledger_red30": obs_ledger_red30[k],
            "obs_ledger_red30_and_raw30": obs_ledger_red30_and_raw30[k],
            "obs_bfake_cr_tight_qvn": obs_bfake_cr[k], "obs_vr1_rmax_tight_qvn": obs_vr1_rmax[k],
            "pred_S_2224_qred": s_2224, "pred_B_2224_qred": b_2224, "pred_tot_2224": tot_2224,
            "pull": pull_v, "p_val": pv,
        }
        tsv_rows.append([
            k, f"{rlo:.0f}-{rhi:.0f}",
            f"{obs_ledger_red30[k]:.1f}" if math.isfinite(obs_ledger_red30[k]) else "nan",
            f"{obs_ledger_red30_and_raw30[k]:.1f}" if math.isfinite(obs_ledger_red30_and_raw30[k]) else "nan",
            f"{obs_bfake_cr[k]:.1f}" if math.isfinite(obs_bfake_cr[k]) else "nan",
            f"{obs_vr1_rmax[k]:.1f}" if math.isfinite(obs_vr1_rmax[k]) else "nan",
            f"{s_2224:.2f}", f"{b_2224:.3f}", f"{tot_2224:.2f}",
            f"{pull_v:.3f}" if math.isfinite(pull_v) else "nan",
        ])

    if obs_vec:
        dev_sh, pulls_sh, p_shell = baker_cousins_pull(np.array(obs_vec), np.array(pred_vec), np.array(var_vec), np.array(obs_vec), 1.0)
    else:
        dev_sh, pulls_sh, p_shell = float("nan"), np.array([]), float("nan")

    # cos 2phi profile in [100, 105) mm from h_vr1_rphi (bin 0 = [100, 105), 36 phi bins [-pi, pi])
    phi_edges = np.linspace(-math.pi, math.pi, 37, dtype=np.float64)
    phi_c = 0.5 * (phi_edges[:-1] + phi_edges[1:])
    cos2_res: dict[str, Any] = {"valid": False, "p_cos2phi": float("nan"), "counts_36": []}
    if meta.get("has_data2224_vr1") and "data2224_vr1_rphi" in staged:
        hrp = np.asarray(staged["data2224_vr1_rphi"], dtype=np.float64)  # (3, 2, 2, 20, 36)
        c36_tq = np.sum(hrp[:, 1, 0, 0, :], axis=0)  # tight, quiet_vn, r in [100, 105)
        cos2_res = _fit_fourier_cos2phi(phi_c, c36_tq)
        cos2_res["counts_36"] = c36_tq.tolist()
        cos2_res["phi_centers_rad"] = phi_c.tolist()

    # Disjoint 2022-24 W1 q_+/q_- in [98, 108] mm via chunked `data_wide` + `data_vetogm` (blinding-guarded!)
    w1_qratio: dict[str, Any] = {"available": False, "n_pos_w": 0.0, "n_neg_w": 0.0, "q_plus_over_minus": float("nan"), "n_raw": 0}
    forbid = np.uint32(FLAG_BLIND_L2 | FLAG_BLIND_L3 | FLAG_BLIND_L4 | FLAG_BLINDED_NOPS23 | FLAG_DEAD_VN_HV | FLAG_IS_MC)
    np_w = nm_w = 0.0
    n_raw_w1 = 0
    for sname, vgm_mode in (("data_wide", "inactive"), ("data_vetogm", "active")):
        dw = soa.get(sname)
        if not dw or len(dw.get("pz0_gev", ())) == 0:
            continue
        n_tot = int(len(dw["pz0_gev"]))
        for lo in range(0, n_tot, 4_000_000):
            hi = min(n_tot, lo + 4_000_000)
            fl = np.asarray(dw["flags_s227"][lo:hi], dtype=np.uint32)
            dc = np.asarray(dw["dist_coll"][lo:hi], dtype=np.int32)
            q0r = np.asarray(dw["q0_raw"][lo:hi], dtype=np.float64)
            q1r = np.asarray(dw["q1_raw"][lo:hi], dtype=np.float64)
            vn_nq = np.isfinite(q0r) & (q0r >= 30.0) & np.isfinite(q1r) & (q1r >= 30.0)
            if "q0_red" in dw and "q1_red" in dw:
                hr = (fl & np.uint32(FLAG_HAS_RED)) != 0
                q0d = np.asarray(dw["q0_red"][lo:hi], dtype=np.float64)
                q1d = np.asarray(dw["q1_red"][lo:hi], dtype=np.float64)
                vn_nq &= (~hr) | (np.isfinite(q0d) & (q0d >= 30.0) & np.isfinite(q1d) & (q1d >= 30.0))
            m_vgm = ((fl & np.uint32(FLAG_VETOGM_ACTIVE)) == 0) if vgm_mode == "inactive" else ((fl & np.uint32(FLAG_VETOGM_ACTIVE)) != 0)
            per_w = np.asarray(dw["period_id"][lo:hi], dtype=np.int32)
            is_2224 = (
                (per_w == PERIOD_2022) | (per_w == PERIOD_2023)
                | (per_w == PERIOD_2024_PRE) | (per_w == PERIOD_2024_CALO) | (per_w == PERIOD_2024_POST)
            )
            if "run" in dw:
                is_2224 &= np.asarray(dw["run"][lo:hi], dtype=np.int32) <= MAX_UNBLINDED_RUN_2224
            rm_w = np.asarray(dw["r_max"][lo:hi], dtype=np.float64)
            pz_w = np.asarray(dw["pz0_gev"][lo:hi], dtype=np.float64)
            nl_w = np.asarray(dw["n_layers"][lo:hi], dtype=np.int32)
            nd_w = np.asarray(dw["ndof"][lo:hi], dtype=np.float64)
            c2_w = np.asarray(dw["chi2_ndf"][lo:hi], dtype=np.float64)
            q_w = np.asarray(dw["charge"][lo:hi], dtype=np.int32)
            wt_w = np.asarray(dw["weight"][lo:hi], dtype=np.float64)
            m_w1 = (
                is_2224 & m_vgm & vn_nq
                & (dc == 0) & (np.abs(dc) < 3564) & ((fl & forbid) == 0)
                & ((fl & np.uint32(FLAG_IS_W1_PROMPT2H)) != 0)
                & (nl_w >= 7) & np.isfinite(nd_w) & (nd_w >= 9.0) & np.isfinite(c2_w) & (c2_w < 15.0)
                & np.isfinite(rm_w) & (rm_w >= 98.0) & (rm_w <= 108.0) & np.isfinite(pz_w) & (pz_w > 100.0)
                & np.isfinite(wt_w) & (wt_w > 0.0) & (q_w != 0)
            )
            if np.any(m_w1):
                np_w += float(np.sum(wt_w[m_w1 & (q_w > 0)]))
                nm_w += float(np.sum(wt_w[m_w1 & (q_w < 0)]))
                n_raw_w1 += int(np.count_nonzero(m_w1))
    if n_raw_w1 > 0:
        w1_qratio = {
            "available": True, "n_pos_w": np_w, "n_neg_w": nm_w,
            "q_plus_over_minus": float(np_w / max(nm_w, 1.0)),
            "n_raw": n_raw_w1, "era_scope": "2022_24_only",
        }

    _write_tsv(
        out_dir / "shell_2224_sanity.tsv",
        ["shell", "r_range_mm", "obs_ledger_red30", "obs_ledger_red30_and_raw30", "obs_bfake_cr_tight_qvn",
         "obs_vr1_rmax_tight_qvn", "pred_S_2224_qred", "pred_B_2224_qred", "pred_tot_2224", "baker_cousins_pull"],
        tsv_rows,
    )
    return {
        "lumi_scale_2224_over_run3": lumi_sc,
        "charge_mode_matched": "q_red_prd",
        "selection_caveats": {
            "t_ben_prd_ledger_shell": "Bit 9 writes passRed30 (auxOk && rc0/1.zoneA); obs_ledger_red30_and_raw30 adds q0/q1_raw<30.",
            "h_bfake_cr": "vnCat=1 corresponds to passRed30 and omits the r_vn < 120 mm extrapolation cut.",
            "h_vr1_rmax": "Inclusive in r_ift, r_vn, and theta (no angular or upstream-extrapolation cuts).",
        },
        "shells": shell_details,
        "shell_95_105_deviance": dev_sh,
        "shell_95_105_pulls": pulls_sh.tolist(),
        "shell_95_105_p_val": p_shell,
        "cos2phi_100_105": cos2_res,
        "w1_qratio_98_108": w1_qratio,
    }


def run_stage_p3_gate(args: argparse.Namespace) -> dict[str, Any]:
    """
    Stage P3: Exact 9-class + 30-bin Woodbury + 2-fold OOF CV across 4 primary arms
    (`A0..A3`) + `R(p_z, theta)` refit + `WP1`/`WP2`, strict 4-way disjoint ledger,
    unblinded 2022-24 `[95, 105]` shell sanity, explicit 6-gate verdict, and 6 PNGs!
    """
    t0 = time.perf_counter()
    import s227_sat_gpu_scanner as sat_mod
    import s227_unified_bkg_engine as bkg_mod
    import s228_p2_bfake_and_p3_rpz as s228_p2
    from s227_mfmc_geom_muon import _configure_strict_fp64_torch

    _configure_strict_fp64_torch()
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    staged, meta = _load_npz_dict(Path(args.staged_npz))
    s227_calib = json.loads(Path(args.s227_calib).read_text(encoding="utf-8")) if Path(args.s227_calib).is_file() else {}
    p2a_path = out_dir / "p2a_flux_vr_summary.json"
    p2b_path = out_dir / "p2b_mfis_summary.json"
    p2a_sum = json.loads(p2a_path.read_text(encoding="utf-8")) if p2a_path.is_file() else {}
    p2b_sum = json.loads(p2b_path.read_text(encoding="utf-8")) if p2b_path.is_file() else {}
    p0_sum = json.loads(Path(args.p0_summary).read_text(encoding="utf-8")) if Path(args.p0_summary).is_file() else {}
    guard_spec = _load_shell_guard_spec(Path(args.p1_summary))
    kernel = load_yoke_kappa_kernel(cache_dir / "s229_yoke_kappa_kernel.npz")

    soa = bkg_mod.load_s227_soa(Path(args.s227_soa_dir), calib=s227_calib, enforce_blinding=True)
    engine = bkg_mod.UnifiedBkgEngine(
        soa, s227_calib, transfer_4st_path=Path(args.transfer_4st),
        device="cpu", likelihood_backend="auto", likelihood_device="auto", enforce_blinding=True,
    )
    try:
        breps = getattr(engine, "blinding_reports", {})
        has_data_s = any(bool(soa.get(dk)) for dk in ("data_vault", "data_vetogm", "data_wide"))
        if has_data_s and (not isinstance(breps, Mapping) or len(breps) == 0):
            raise RuntimeError("FAIL-CLOSED BLINDING: empty engine.blinding_reports with Data streams loaded!")
        leaked_tot = sum(int(rep["blinding_leaked_data"]) for rep in breps.values() if isinstance(rep, Mapping))
        if leaked_tot != 0:
            raise RuntimeError(f"BLINDING AUDIT FAILURE in P3: leaked_tot={leaked_tot}")

        # 1. Strict 4-way disjoint ledger inputs
        lut_path = cache_dir / "s229_bgeom_cell_lut.npz"
        wp23 = s228_p2._load_wp2_wp3_inputs(Path(args.s228_wp2_summary), p2b_path, lut_path)
        p2d = s228_p2.run_p2d_local_gmm(staged, soa, bkg_mod, out_dir)
        t4 = engine.transfer_4st

        # Map Stage 229 MFIS wp_results cleanly onto our arms
        wpr_229 = p2b_sum.get("wp_results", {})

        def _get_mfis_arm(wp_id: str, trk: str = "3ST") -> dict[str, float] | None:
            rec = wpr_229.get(f"{wp_id}__{trk}__all__Run3") or wpr_229.get(f"{wp_id}__3ST__all__Run3")
            if not isinstance(rec, Mapping):
                return None
            return {
                "yield": _safe_float(rec.get("b_geom"), 0.0),
                "sigma_mc": _safe_float(rec.get("sigma_mc"), 0.0),
                "ul90": _safe_float(rec.get("ul90"), 0.0),
                "neff": _safe_float(rec.get("kish_neff"), 0.0),
                "khat": _safe_float(rec.get("psis_khat"), float("nan")),
                "b_k2": _safe_float(rec.get("b_geom_halbach_k2"), _safe_float(rec.get("b_geom"), 0.0)),
                "db_k2": _safe_float(rec.get("delta_b_k2_minus_zero"), 0.0),
            }

        # 2. Define 4 Primary Arms + WP1/WP2 refs
        arm_specs = (
            ("A0_WP0_r95_3ST", "WP0_95", "3ST", bkg_mod.CutRule(
                rule_id="A0_WP0", coord_mode="circle", r_max_mm=95.0, r_ift_mm=95.0, r_vn_mm=120.0,
                theta_mrad=25.0, pz_min_gev=100.0, charge_mode="q_raw", tracking_mode="3st")),
            ("A1_R100_3ST", "R100", "3ST", bkg_mod.CutRule(
                rule_id="A1_R100", coord_mode="circle", r_max_mm=100.0, r_ift_mm=95.0, r_vn_mm=120.0,
                theta_mrad=25.0, pz_min_gev=100.0, charge_mode="q_raw", tracking_mode="3st")),
            ("A2_R105_flat_3ST", "R105", "3ST", bkg_mod.CutRule(
                rule_id="A2_R105", coord_mode="circle", r_max_mm=105.0, r_ift_mm=95.0, r_vn_mm=120.0,
                theta_mrad=25.0, pz_min_gev=100.0, charge_mode="q_raw", tracking_mode="3st")),
            ("A3_R105_guard_4ST", "R105_guard", "4ST-KF", bkg_mod.CutRule(
                rule_id="A3_R105_4ST", coord_mode="circle", r_max_mm=105.0, r_ift_mm=95.0, r_vn_mm=120.0,
                theta_mrad=25.0, pz_min_gev=100.0, charge_mode="q_raw", tracking_mode="hybrid_43st")),
            ("WP1_box_ref", "WP1_box", "3ST", bkg_mod.CutRule(
                rule_id="WP1_ref", coord_mode="box_aligned", r_max_mm=210.0, r_ift_mm=180.0, r_vn_mm=280.0,
                d_in_vn_mm=65.0, d_in_box_mm=55.0, theta_mrad=45.0, pz_min_gev=100.0,
                charge_mode="q_raw", tracking_mode="hybrid_43st")),
            ("WP2_circle_ref", "WP2_circle", "3ST", bkg_mod.CutRule(
                rule_id="WP2_ref", coord_mode="circle", r_max_mm=210.0, r_ift_mm=95.0, r_vn_mm=110.0,
                theta_mrad=45.0, pz_min_gev=100.0, charge_mode="q_raw", tracking_mode="hybrid_43st")),
        )

        # Evaluate exact 9-class + 30-bin Woodbury for every arm
        s_wp0_30, _ = s228_p2._eval_signal_30_for_rule(engine, bkg_mod, arm_specs[0][3], allow_prd_legacy=False)
        s_wp0_sum = max(float(np.sum(s_wp0_30)), 1.0)
        c5_ret_shell = float(np.clip(guard_spec.get("c5_signal_retention_shell", 0.92), 0.50, 1.0))

        arms_out: dict[str, dict[str, Any]] = {}
        arm_rows: list[list[Any]] = []
        s_by_cut: dict[str, np.ndarray] = {}
        b_tot_by_cut: dict[str, float] = {}
        b_var_by_cut: dict[str, float] = {}

        for aid, mfis_wid, trk_lbl, rule in arm_specs:
            res = engine.evaluate_all(rule, verify_frozen=False, allow_prd_legacy=False)
            s30, vs30 = s228_p2._eval_signal_30_for_rule(engine, bkg_mod, rule, allow_prd_legacy=False)
            s_by_cut[aid] = s30.copy()
            # Apply A3 shell-guard signal retention ONLY on the incremental [95, 105] shell!
            if aid == "A3_R105_guard_4ST":
                ds_shell = np.maximum(s30 - s_wp0_30, 0.0)
                s30 = s_wp0_30 + c5_ret_shell * ds_shell

            bnf30 = np.asarray(res.components["B_nu_nf"].yield_30, dtype=np.float64)
            bot30 = np.asarray(res.components["B_nu_ot"].yield_30, dtype=np.float64)
            b_nh = float(res.components["B_nh"].total_yield)
            b_nh30 = np.asarray(res.components["B_nh"].yield_30, dtype=np.float64)
            b_bgas = float(res.components["B_beamgas_noncoll"].total_yield)
            b_other30 = (
                np.asarray(res.components["B_cosmic"].yield_30, dtype=np.float64)
                + np.asarray(res.components["B_beamgas_noncoll"].yield_30, dtype=np.float64)
                + np.asarray(res.components["B_acc_timing"].yield_30, dtype=np.float64)
            )
            vmc_no_bg = sum(
                np.asarray(res.components[k].var_mc_30, dtype=np.float64)
                for k in bkg_mod.ALL_9_BKG_NAMES if k != "B_geom"
            )
            mf_ov = _get_mfis_arm(mfis_wid, trk_lbl)
            if mf_ov is not None:
                b_geom = mf_ov["yield"]
                bg_ul = max(b_geom, mf_ov["ul90"])
                bg_neff = mf_ov["neff"]
                bg_khat = mf_ov["khat"]
                bg_sig = mf_ov["sigma_mc"]
                # Preserve exact s228_p2:L2190 contract: b_geom == 0.0 -> bg_sig = 0.0 while keeping B_UL90!
                if not math.isfinite(bg_sig) or bg_sig <= 0.0:
                    bg_sig = (b_geom / math.sqrt(max(bg_neff, 1.0))) if b_geom > 0.0 else 0.0
                vmc_bg30 = np.full(30, (bg_sig ** 2) / 30.0, dtype=np.float64)
                db_k2_arm = mf_ov["db_k2"]
            else:
                b_geom = float(res.components["B_geom"].total_yield)
                bg_ul = float(res.components["B_geom"].ul90)
                bg_neff = float(res.components["B_geom"].kish_neff)
                bg_khat = float("nan")
                bg_sig = math.sqrt(max(float(np.sum(res.components["B_geom"].var_mc_30)), 0.0))
                vmc_bg30 = np.asarray(res.components["B_geom"].var_mc_30, dtype=np.float64)
                db_k2_arm = 0.0

            s_ratio = max(float(np.sum(s30)), 1.0) / s_wp0_sum
            b_ineff = float(wp23["bineff_s228_wp0"]) * s_ratio
            bi_ul = max(b_ineff, float(wp23["bineff_s228_ul90_wp0"]) * s_ratio)
            b_fake, bf_ul, bf30 = s228_p2._eval_local_bfake_for_rule(engine, bkg_mod, rule, p2d["f_fake_lut"], p2d["f_fake_ul90_lut_safe"])
            bnn30 = np.full(30, (b_geom + b_ineff) / 30.0, dtype=np.float64) + b_nh30 + b_other30 + bf30
            vmc_bkg = vmc_no_bg + vmc_bg30

            du2_extra = 0.0
            for cname in ("B_cosmic", "B_beamgas_noncoll", "B_acc_timing"):
                comp = res.components[cname]
                if comp.cr_counts.get("tau_type") == "triggered_event_count_ratio_not_bcid_livetime" and float(comp.total_yield) == 0.0:
                    continue
                du2_extra += max(0.0, float(comp.ul90) - float(comp.total_yield)) ** 2
            du = math.sqrt(
                max(0.0, bg_ul - b_geom) ** 2 + max(0.0, bi_ul - b_ineff) ** 2
                + max(0.0, bf_ul - b_fake) ** 2 + max(0.0, float(res.components["B_nh"].ul90) - b_nh) ** 2 + du2_extra
            )
            b_ul90 = float(np.sum(bnn30)) + du

            wb = s228_p2._woodbury_eval_single(
                sat_mod, s30, bnn30, bnf30, bot30, vmc_bkg,
                transfer_4st=t4, tracking_mode=str(rule.tracking_mode), layout_mode=str(rule.layout_mode),
                vs_30=vs30,
            )
            b_tot_by_cut[aid] = float(np.sum(bnn30) + np.sum(bnf30) + np.sum(bot30))
            b_var_by_cut[aid] = float(np.sum(vmc_bkg))

            rec = {
                "arm_id": aid, "tracking_mode": str(rule.tracking_mode),
                "r_max_mm": float(rule.r_max_mm), "r_ift_mm": float(rule.r_ift_mm),
                "r_vn_mm": float(rule.r_vn_mm), "theta_mrad": float(rule.theta_mrad),
                "S": wb["S"], "B_geom": b_geom, "B_geom_ul90": bg_ul, "B_geom_neff": bg_neff,
                "B_geom_psis_khat": bg_khat, "delta_B_geom_k2": db_k2_arm,
                "B_ineff": b_ineff, "B_nh": b_nh, "B_fake": b_fake, "B_beamgas": b_bgas,
                "B_nonnu": float(np.sum(bnn30)), "B_nu": float(np.sum(bnf30 + bot30)),
                "B_UL90": b_ul90, "sigma_xsec_inc": wb["sigma_xsec_inc"],
                "sigma_30bin_tikh": wb["sigma_30bin_tikh"],
                "EW_100_1000": wb["EW_100_1000"], "EW_gt1000": wb["EW_gt1000"],
            }
            arms_out[aid] = rec
            arm_rows.append([
                aid, rec["tracking_mode"], f"{rec['r_max_mm']:.1f}", f"{rec['theta_mrad']:.1f}",
                f"{rec['S']:.2f}", f"{rec['B_geom']:.4f}", f"{rec['B_ineff']:.6f}",
                f"{rec['B_nh']:.4f}", f"{rec['B_fake']:.4f}", f"{rec['B_beamgas']:.4f}",
                f"{rec['B_nonnu']:.4f}", f"{rec['B_nu']:.2f}", f"{rec['B_UL90']:.4f}",
                f"{rec['B_geom_neff']:.2f}",
                f"{rec['B_geom_psis_khat']:.4f}" if math.isfinite(rec["B_geom_psis_khat"]) else "nan",
                f"{rec['sigma_xsec_inc']:.4f}", f"{rec['sigma_30bin_tikh']:.4f}",
                f"{rec['EW_100_1000']:.4f}", f"{rec['EW_gt1000']:.4f}",
            ])

        # 3. Refit monotone R(p_z, theta) under Stage 229 B_geom cell LUT with strict 2-fold OOF CV
        tensors = s228_p2._build_p3_cell_tensors(engine, bkg_mod, p2d, wp23)
        kg_wp0 = np.full((4, 3), 1, dtype=np.int32)
        m_wp0_c = s228_p2._kgrid_to_mask(kg_wp0)
        m_wp0_c[:, :, 2, :, :, :] = False
        rpz_oof: list[dict[str, float]] = []
        rpz_grids: list[np.ndarray] = []
        for tr in (0, 1):
            te = 1 - tr
            mr0 = np.tensordot(np.mean(m_wp0_c.astype(np.float64), axis=(3, 4, 5)), tensors["M_resp"][tr], axes=([0, 1, 2], [0, 1, 2]))
            _, mean_p0, _, k0 = s228_p2._unfolding_metrics(mr0)
            kg_a, _ = s228_p2._fit_tier_a_monotone(tensors, tr, sat_mod, t4, kappa_wp0=k0, pur30_floor=min(0.75, 0.95 * mean_p0))
            rpz_grids.append(s228_p2.P3_R_CANDS[kg_a])
            mr0_te = np.tensordot(np.mean(m_wp0_c.astype(np.float64), axis=(3, 4, 5)), tensors["M_resp"][te], axes=([0, 1, 2], [0, 1, 2]))
            _, _, _, k0_te = s228_p2._unfolding_metrics(mr0_te)
            rpz_oof.append(s228_p2._score_p3_mask(tensors, te, s228_p2._kgrid_to_mask(kg_a), sat_mod, t4, kappa_wp0=k0_te))

        rpz_avg = {k: 0.5 * (rpz_oof[0][k] + rpz_oof[1][k]) for k in rpz_oof[0]}
        arm_rows.append([
            "P3_Rpz_theta_OOF", "hybrid_43st", "R(pz,th)", "35.0",
            f"{rpz_avg['S']:.2f}", f"{rpz_avg['B_geom']:.4f}", f"{rpz_avg['B_ineff']:.6f}",
            f"{rpz_avg['B_nh']:.4f}", f"{rpz_avg['B_fake']:.4f}", "0.0000",
            f"{rpz_avg['B_nonnu']:.4f}", f"{rpz_avg['B_nu']:.2f}", f"{rpz_avg['B_UL90']:.4f}",
            "lut", "nan", f"{rpz_avg['sigma_xsec_inc']:.4f}", f"{rpz_avg['sigma_30bin_tikh']:.4f}",
            f"{rpz_avg['EW_100_1000']:.4f}", f"{rpz_avg['EW_gt1000']:.4f}",
        ])

        _write_tsv(
            out_dir / "p3_arms_verdict.tsv",
            ["arm_id", "tracking_mode", "r_max_mm", "theta_mrad", "S", "B_geom", "B_ineff",
             "B_nh", "B_fake", "B_beamgas", "B_nonnu", "B_nu", "B_UL90", "B_geom_neff",
             "B_geom_psis_khat", "sigma_xsec_inc", "sigma_30bin_tikh", "EW_100_1000", "EW_gt1000"],
            arm_rows,
        )

        # 4. Unblinded 2022-24 Shell Sanity (`[95, 100)` & `[100, 105) mm`, exact 3-era `q_red_prd` matched!)
        from s228_p1_epsreco_and_vr_closure import RUN22_24_TOTAL_FB, RUN3_TOTAL_FB
        lumi_sc_2224 = float(RUN22_24_TOTAL_FB / RUN3_TOTAL_FB)
        g_v7 = engine.soa.get("genie_v7")
        s_2224_qred = {"core_0_95": 0.0, "shell_95_100": 0.0, "shell_100_105": 0.0}
        bnu_2224_qred = {"core_0_95": 0.0, "shell_95_100": 0.0, "shell_100_105": 0.0}
        # Also evaluate direct Halbach k=2 vs calypso_zero signal shift on genie_v7 in [95, 105) for Gate 3
        ds_k2_genie = float("nan")
        ws_flip_genie = float("nan")
        if g_v7 and len(g_v7.get("pz0_gev", ())) > 0:
            w_g = np.where(np.isfinite(g_v7["weight"]) & (g_v7["weight"] > 0.0), np.asarray(g_v7["weight"], dtype=np.float64), 0.0)
            if "run" in g_v7:
                rg = np.asarray(g_v7["run"], dtype=np.int64)
                era_sc = np.full(rg.shape, lumi_sc_2224, dtype=np.float64)
                era_sc = np.where((rg == 200082) | (rg == 200083) | (rg == 200089), 1.0, era_sc)
                era_sc = np.where(
                    (rg == 200093) | (rg == 200094) | (rg == 200100),
                    float(bkg_mod.RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"] / bkg_mod.RUN3_GEOM_LUMI_FB["2024_noCaloNu"]),
                    era_sc,
                )
                era_sc = np.where((rg == 200139) | (rg == 200140) | (rg == 200146), 1.0, era_sc)
            else:
                era_sc = np.full(w_g.shape, lumi_sc_2224, dtype=np.float64)
            w_2224 = w_g * era_sc
            is_sig_g = (
                (np.abs(np.asarray(g_v7["truth_nu_pdg"], dtype=np.int32)) == 14)
                & (np.asarray(g_v7["truth_is_cc"], dtype=np.int32) != 0)
                & (np.asarray(g_v7["truth_is_fid"], dtype=np.int32) != 0)
            )
            rm_g = np.asarray(g_v7["r_max"], dtype=np.float64)
            rule_r105_qred = bkg_mod.CutRule(
                rule_id="S229_2224_qred", coord_mode="circle", r_max_mm=105.0, r_ift_mm=95.0,
                r_vn_mm=120.0, theta_mrad=25.0, pz_min_gev=100.0, charge_mode="q_red_prd", tracking_mode="3st",
            )
            m_qred = bkg_mod.eval_cut_rule_mask(g_v7, rule_r105_qred, engine.calib, apply_vn_quiet=True, allow_prd_legacy=True)
            for sk, rlo, rhi in (("core_0_95", 0.0, 95.0), ("shell_95_100", 95.0, 100.0), ("shell_100_105", 100.0, 105.0)):
                ms_r = m_qred & (rm_g >= rlo) & (rm_g < rhi)
                s_2224_qred[sk] = float(np.sum(w_2224[ms_r & is_sig_g]))
                bnu_2224_qred[sk] = float(np.sum(w_2224[ms_r & (~is_sig_g)]))

            # Direct Gate 3 Halbach k=2 shift on genie_v7 [95, 105) shell (including low-E feed-up [25, 100]!)
            rule_sh_lo = bkg_mod.CutRule(
                rule_id="S229_k2_sh", coord_mode="circle", r_max_mm=105.0, r_ift_mm=95.0,
                r_vn_mm=120.0, theta_mrad=25.0, pz_min_gev=25.0, charge_mode="q_raw", tracking_mode="3st",
            )
            m_sh_k2 = bkg_mod.eval_cut_rule_mask(g_v7, rule_sh_lo, engine.calib, apply_vn_quiet=True, allow_prd_legacy=False) & is_sig_g & (rm_g >= 95.0) & (rm_g < 105.0)
            if np.any(m_sh_k2):
                p0_s = np.asarray(g_v7["p0_gev"][m_sh_k2], dtype=np.float64)
                pz_s = np.asarray(g_v7["pz0_gev"][m_sh_k2], dtype=np.float64)
                th_s = np.asarray(g_v7["theta_mrad"][m_sh_k2], dtype=np.float64) * 1.0e-3
                chg_s = np.asarray(g_v7["charge"][m_sh_k2], dtype=np.float64)
                rm_s = rm_g[m_sh_k2]
                ws_g = w_g[m_sh_k2]
                if "phi_rad" in g_v7:
                    ph_s = np.asarray(g_v7["phi_rad"][m_sh_k2], dtype=np.float64)
                elif "x_vn" in g_v7 and "y_vn" in g_v7:
                    ph_s = np.arctan2(np.asarray(g_v7["y_vn"][m_sh_k2], dtype=np.float64), np.asarray(g_v7["x_vn"][m_sh_k2], dtype=np.float64))
                else:
                    ph_s = np.zeros_like(rm_s)
                k_zero = np.where(p0_s > 0.5, chg_s / np.maximum(p0_s, 0.5), 0.0)
                if "f_wall_3st" in kernel:
                    ir_fw = np.clip(np.searchsorted(kernel["r_edges"], rm_s, side="right") - 1, 0, kernel["f_wall_3st"].shape[0] - 1)
                    ie_fw = (p0_s >= 100.0).astype(np.int32)
                    fw_s = np.where(rm_s > 100.0, kernel["f_wall_3st"][ir_fw, ie_fw], 0.0)
                else:
                    fw_s = np.where(rm_s > 100.0, np.clip((rm_s - 100.0) / 10.0, 0.0, 0.5), 0.0)
                by_k2_s = np.where(
                    (rm_s > 100.0) & (rm_s <= 235.0),
                    float(kernel.get("b_rem_t", B_REM_HALBACH_T)) * (0.5 * (1.0 + np.cos(2.0 * ph_s)) - np.log(215.0 / np.clip(rm_s, 100.001, 215.0))),
                    0.0,
                )
                dk_k2 = fw_s * (by_k2_s / float(kernel.get("by0_t", BY0_BORE_T))) * k_zero
                k_k2 = k_zero + dk_k2
                p_k2 = np.clip(1.0 / np.maximum(np.abs(k_k2), 2.0e-4), 0.5, 5000.0)
                pz_k2 = p_k2 / np.sqrt(1.0 + np.tan(th_s) ** 2)
                s_z_acc = float(np.sum(ws_g[pz_s > 100.0]))
                s_k2_acc = float(np.sum(ws_g[pz_k2 > 100.0]))
                ds_k2_genie = s_k2_acc - s_z_acc
                m_hi_s = pz_s > 100.0
                if np.any(m_hi_s) and float(np.sum(ws_g[m_hi_s])) > 0.0:
                    flipped = (np.sign(k_k2[m_hi_s]) != np.sign(k_zero[m_hi_s])) & (k_zero[m_hi_s] != 0.0)
                    ws_flip_genie = 100.0 * float(np.sum(ws_g[m_hi_s][flipped]) / np.sum(ws_g[m_hi_s]))
        else:
            s_a0 = float(np.sum(s_by_cut["A0_WP0_r95_3ST"]))
            s_a1 = float(np.sum(s_by_cut["A1_R100_3ST"]))
            s_a2 = float(np.sum(s_by_cut["A2_R105_flat_3ST"]))
            s_2224_qred = {
                "core_0_95": s_a0 * lumi_sc_2224,
                "shell_95_100": max(0.0, s_a1 - s_a0) * lumi_sc_2224,
                "shell_100_105": max(0.0, s_a2 - s_a1) * lumi_sc_2224,
            }
            bnu_2224_qred = {
                "core_0_95": arms_out["A0_WP0_r95_3ST"]["B_nu"] * lumi_sc_2224,
                "shell_95_100": max(0.0, arms_out["A1_R100_3ST"]["B_nu"] - arms_out["A0_WP0_r95_3ST"]["B_nu"]) * lumi_sc_2224,
                "shell_100_105": max(0.0, arms_out["A2_R105_flat_3ST"]["B_nu"] - arms_out["A1_R100_3ST"]["B_nu"]) * lumi_sc_2224,
            }

        # Exact 2022-24 non-nu background: exact 2022-24 MFIS B_geom + lumi-scaled (B_ineff + B_nh + B_fake + B_other)
        bg22_a0 = _safe_float(wpr_229.get("WP0_95__3ST__all__2022_24", {}).get("b_geom"), arms_out["A0_WP0_r95_3ST"]["B_geom"] * lumi_sc_2224)
        bg22_a1 = _safe_float(wpr_229.get("R100__3ST__all__2022_24", {}).get("b_geom"), arms_out["A1_R100_3ST"]["B_geom"] * lumi_sc_2224)
        bg22_a2 = _safe_float(wpr_229.get("R105__3ST__all__2022_24", {}).get("b_geom"), arms_out["A2_R105_flat_3ST"]["B_geom"] * lumi_sc_2224)
        bnn_other_a0 = max(0.0, arms_out["A0_WP0_r95_3ST"]["B_nonnu"] - arms_out["A0_WP0_r95_3ST"]["B_geom"]) * lumi_sc_2224
        bnn_other_a1 = max(0.0, arms_out["A1_R100_3ST"]["B_nonnu"] - arms_out["A1_R100_3ST"]["B_geom"]) * lumi_sc_2224
        bnn_other_a2 = max(0.0, arms_out["A2_R105_flat_3ST"]["B_nonnu"] - arms_out["A2_R105_flat_3ST"]["B_geom"]) * lumi_sc_2224
        b_sh_2224 = {
            "core_0_95": bnu_2224_qred["core_0_95"] + bg22_a0 + bnn_other_a0,
            "shell_95_100": bnu_2224_qred["shell_95_100"] + max(0.0, bg22_a1 - bg22_a0) + max(0.0, bnn_other_a1 - bnn_other_a0),
            "shell_100_105": bnu_2224_qred["shell_100_105"] + max(0.0, bg22_a2 - bg22_a1) + max(0.0, bnn_other_a2 - bnn_other_a1),
        }
        bv_sh_2224 = {
            "core_0_95": b_var_by_cut["A0_WP0_r95_3ST"] * (lumi_sc_2224 ** 2),
            "shell_95_100": max(0.0, b_var_by_cut["A1_R100_3ST"] - b_var_by_cut["A0_WP0_r95_3ST"]) * (lumi_sc_2224 ** 2),
            "shell_100_105": max(0.0, b_var_by_cut["A2_R105_flat_3ST"] - b_var_by_cut["A1_R100_3ST"]) * (lumi_sc_2224 ** 2),
        }
        sanity = _evaluate_shell_2224_sanity(staged, meta, soa, s_2224_qred, b_sh_2224, bv_sh_2224, out_dir)
    finally:
        engine.close()

    # 5. Explicit 6-Gate GO / CONDITIONAL-GO / NO-GO Verdict (`s229_plan_xhigh.md:92-98` verbatim)
    a0 = arms_out["A0_WP0_r95_3ST"]
    a2 = arms_out["A2_R105_flat_3ST"]
    a3 = arms_out["A3_R105_guard_4ST"]
    ds_shell_r3 = max(a2["S"] - a0["S"], 1.0)
    sig_stat_ds = math.sqrt(ds_shell_r3)

    # Gate 1: MFIS Tail in [95, 105]
    sh_mfis = _get_mfis_arm("R105_shell", "3ST") or {"yield": 0.0, "ul90": a2["B_geom_ul90"], "neff": a2["B_geom_neff"], "khat": a2["B_geom_psis_khat"], "db_k2": a2["delta_B_geom_k2"]}
    khat_sh = sh_mfis["khat"]
    neff_sh = sh_mfis["neff"]
    ul90_sh = sh_mfis["ul90"]
    g1_tail_ok = bool(math.isfinite(khat_sh) and (khat_sh < 0.5) and (neff_sh >= 30.0))
    g1_small_b = bool(math.isfinite(ul90_sh) and (ul90_sh < 0.10 * ds_shell_r3))
    g1_pass = bool(g1_tail_ok or g1_small_b)
    g1_khat_hard = bool((not math.isfinite(khat_sh)) or (khat_sh < 0.7))

    # Gate 2: VR Closure
    vr_blk = p2a_sum.get("vr_closure", {})
    g2_err = _safe_float(vr_blk.get("g2_max_abs_err"), float("nan"))
    g2_pass = bool(math.isfinite(g2_err) and g2_err <= 0.25)
    g2_soft = bool(math.isfinite(g2_err) and g2_err <= 0.35)

    # Gate 3: Yoke Envelope (`|Delta(S+B)|_{k2-zero}^shell < 0.25 * sigma_stat(Delta S_shell)` & wrong-sign < 2.0%)
    p0_yoke_s = p0_sum.get("shell_95_105_yoke_envelope", {}) if isinstance(p0_sum, Mapping) else {}
    ds_k2_p0 = _safe_float(p0_yoke_s.get("delta_S_k2_minus_zero_shell"), float("nan"))
    if math.isfinite(ds_k2_p0):
        ds_k2, ds_k2_src = ds_k2_p0, "p0_summary"
    elif math.isfinite(ds_k2_genie):
        ds_k2, ds_k2_src = ds_k2_genie, "genie_v7_direct_k2"
    else:
        ds_k2, ds_k2_src = float("nan"), "unmeasured"

    ws_flip_pct = _safe_float(p0_yoke_s.get("wrong_sign_flip_pct_shell"), float("nan"))
    if (not math.isfinite(ws_flip_pct)) and isinstance(p0_sum, Mapping):
        mig_blk = p0_sum.get("lowE_migration") or p0_sum.get("lowE_migration_summary") or {}
        mig_rows = mig_blk.get("rows", []) if isinstance(mig_blk, Mapping) else []
        by_wp = {str(r.get("wp", "")): r for r in mig_rows if isinstance(r, Mapping)}
        r0 = by_wp.get("WP0_95") or by_wp.get("WP0")
        r105 = by_wp.get("R105")
        if r0 is not None and r105 is not None:
            t0_g = _safe_float(r0.get("p0a_genie_tot_run3"), 0.0)
            t1_g = _safe_float(r105.get("p0a_genie_tot_run3"), 0.0)
            ws0 = _safe_float(r0.get("p0a_genie_wrong_sign_frac"), float("nan"))
            ws1 = _safe_float(r105.get("p0a_genie_wrong_sign_frac"), float("nan"))
            if math.isfinite(ws0) and math.isfinite(ws1) and (t1_g > t0_g):
                ws_flip_pct = 100.0 * max(0.0, (t1_g * ws1 - t0_g * ws0) / (t1_g - t0_g))
            elif math.isfinite(ws1):
                ws_flip_pct = 100.0 * ws1
    if (not math.isfinite(ws_flip_pct)) and math.isfinite(ws_flip_genie):
        ws_flip_pct = ws_flip_genie
    if not math.isfinite(ws_flip_pct):
        # Estimate from kernel at [95, 105] bin for E ~ 250 GeV
        kp3 = np.asarray(kernel["params_3st"], dtype=np.float64)
        idx_sh = np.clip(np.searchsorted(kernel["r_edges"], [97.5, 102.5], side="right") - 1, 0, kp3.shape[0] - 1)
        sig_k_sh = float(np.mean(kp3[idx_sh, 1, 2]))
        wk_sh = float(np.mean(kp3[idx_sh, 1, 0]))
        ws_flip_pct = 100.0 * (0.5 * float(erfc(0.004 / max(math.sqrt(2.0) * sig_k_sh, 1.0e-6))) + 0.15 * wk_sh)
    d_sb_k2 = abs(ds_k2 + sh_mfis["db_k2"]) if math.isfinite(ds_k2) else float("nan")
    # Fail-closed when delta_S_k2 is unmeasured!
    g3_pass = bool(math.isfinite(d_sb_k2) and (d_sb_k2 < 0.25 * sig_stat_ds) and math.isfinite(ws_flip_pct) and (ws_flip_pct < 2.0))

    # Gate 4: Precision Gain (`sigma_inc` improves >= 0.20 pp abs OR >= 4% rel over A0 AND `sigma_30bin` improves)
    d_inc_a2 = a0["sigma_xsec_inc"] - a2["sigma_xsec_inc"]
    d_30_a2 = a0["sigma_30bin_tikh"] - a2["sigma_30bin_tikh"]
    d_inc_a3 = a0["sigma_xsec_inc"] - a3["sigma_xsec_inc"]
    d_30_a3 = a0["sigma_30bin_tikh"] - a3["sigma_30bin_tikh"]
    best_arm = "A3_R105_guard_4ST" if (a3["sigma_xsec_inc"] < a2["sigma_xsec_inc"]) else "A2_R105_flat_3ST"
    d_inc_best = max(d_inc_a2, d_inc_a3)
    rel_inc_a2 = d_inc_a2 / max(a0["sigma_xsec_inc"], 1.0e-6)
    rel_inc_a3 = d_inc_a3 / max(a0["sigma_xsec_inc"], 1.0e-6)
    rel_inc_best = d_inc_best / max(a0["sigma_xsec_inc"], 1.0e-6)
    d_30_best = d_30_a3 if best_arm == "A3_R105_guard_4ST" else d_30_a2
    g4_pass_a2 = bool(((d_inc_a2 >= 0.20) or (rel_inc_a2 >= 0.04)) and (d_30_a2 > 0.0))
    g4_pass_a3 = bool(((d_inc_a3 >= 0.20) or (rel_inc_a3 >= 0.04)) and (d_30_a3 > 0.0))
    g4_pass = bool(g4_pass_a2 or g4_pass_a3)
    # Informational soft band (>= 0.05 pp) — strictly logged, NEVER shifts verdict!
    g4_soft_0p05pp = bool((d_inc_best >= 0.05) and (d_30_best > 0.0))

    # Gate 5: Beam-Gas Guard (`r_vn <= 120` & `r_ift <= 105` keeps `B_beamgas < 1.0` evt in Run-3)
    b_bgas_max = max(a2["B_beamgas"], a3["B_beamgas"])
    g5_pass = bool((a2["r_vn_mm"] <= 120.0) and (a2["r_ift_mm"] <= 105.0) and (b_bgas_max < 1.0))

    # Gate 6: Unblinded 2022-24 Shell Data (`S + B_tot` & `cos 2phi` `p > 0.05`, fail-closed on NaN!)
    p_sh_sb = _safe_float(sanity.get("shell_95_105_p_val"), float("nan"))
    p_c2 = _safe_float(sanity.get("cos2phi_100_105", {}).get("p_cos2phi"), float("nan"))
    z_a2_sh = _safe_float(sanity.get("cos2phi_100_105", {}).get("z_A2"), float("nan"))
    g6_pass = bool(
        math.isfinite(p_sh_sb) and (p_sh_sb > 0.05)
        and math.isfinite(p_c2) and (p_c2 > 0.05)
        and math.isfinite(z_a2_sh) and (z_a2_sh < 3.0)
    )

    gates = {
        "G1_MFIS_tail": {"pass": g1_pass, "khat_shell": khat_sh, "khat_lt_0p7": g1_khat_hard, "neff_shell": neff_sh,
                         "b_geom_ul90_shell": ul90_sh, "delta_S_shell": ds_shell_r3, "via_small_b": g1_small_b},
        "G2_VR_closure": {"pass": g2_pass, "soft_0p35_pass": g2_soft, "max_abs_err": g2_err, "ratios": vr_blk.get("g2_ratios", {})},
        "G3_yoke_envelope": {"pass": g3_pass, "delta_S_k2_minus_zero_shell": ds_k2, "delta_S_k2_source": ds_k2_src,
                             "delta_B_k2_minus_zero_shell": sh_mfis["db_k2"],
                             "abs_delta_SB_k2_shell": d_sb_k2, "thresh_0p25_sig_stat": 0.25 * sig_stat_ds,
                             "wrong_sign_flip_pct_shell": ws_flip_pct},
        "G4_precision_gain": {"pass": g4_pass, "pass_A2_flat": g4_pass_a2, "pass_A3_4st_guard": g4_pass_a3,
                              "soft_0p05pp_info_only": g4_soft_0p05pp, "best_arm": best_arm,
                              "delta_sigma_inc_A2_pp": d_inc_a2, "delta_sigma_inc_A3_pp": d_inc_a3,
                              "rel_sigma_inc_best": rel_inc_best, "delta_sigma_30bin_best_pp": d_30_best},
        "G5_beamgas_guard": {"pass": g5_pass, "B_beamgas_max": b_bgas_max, "r_vn_mm": a2["r_vn_mm"], "r_ift_mm": a2["r_ift_mm"]},
        "G6_shell_2224_data": {"pass": g6_pass, "p_val_SB_95_105": p_sh_sb, "p_val_cos2phi_100_105": p_c2, "z_A2": z_a2_sh},
    }
    n_pass = sum(1 for g in gates.values() if bool(g["pass"]))
    hard_fail = (not g1_pass) or (not g3_pass) or (not g5_pass) or (not g6_pass)
    if hard_fail:
        verdict = "NO-GO"
    elif n_pass == 6:
        verdict = "GO" if g4_pass_a2 else "CONDITIONAL-GO"
    elif n_pass == 5 and (not g2_pass) and g2_soft:
        # CONDITIONAL-GO only when G2 is in soft band [0.25, 0.35] (G4_soft NEVER shifts verdict!)
        verdict = "CONDITIONAL-GO"
    else:
        verdict = "NO-GO"

    summary = {
        "tool": "s229_p2_flux_mfis_and_p3_r105",
        "schema_version": SCHEMA_VERSION,
        "blinding_leaked_data_2526": leaked_tot,
        "verdict": verdict,
        "n_gates_passed": n_pass,
        "gates": gates,
        "disjoint_4way_ledger": {
            "P0_A_genie_yoke_source": p0_sum.get("tool", kernel["source"]),
            "P0_B1_mfis_lut": str(lut_path),
            "P0_B2_bineff_source": wp23["bineff_stage_used"],
            "P2d_bfake_c4_vs_c5_reff": meta.get("c4_vs_c5_reff_check", {}),
        },
        "shell_guard_spec": guard_spec,
        "arms": arms_out,
        "rpz_theta_oof": {
            "oof_avg": rpz_avg,
            "r_map_mean_mm": (0.5 * (rpz_grids[0] + rpz_grids[1])).tolist(),
        },
        "shell_2224_sanity": sanity,
        "p2a_flux_vr": p2a_sum,
        "p2b_mfis": p2b_sum,
        "wall_s": round(time.perf_counter() - t0, 3),
    }

    figs = make_s229_figures(summary, p2a_sum, p2b_sum, out_dir)
    summary["figures"] = figs
    _write_json(out_dir / "summary.json", summary)
    print(
        f"[S229-WP3:p3_gate] Verdict={verdict} ({n_pass}/6 gates) | A0={a0['sigma_xsec_inc']:.3f}% -> "
        f"A2={a2['sigma_xsec_inc']:.3f}% / A3={a3['sigma_xsec_inc']:.3f}% | figs={len(figs)} | wall={summary['wall_s']:.2f}s"
    )
    return summary


# ---------------------------------------------------------------------------
# 10. Six Publication-Grade 300-DPI PNGs (`fig07`..`fig12`, Strict Mathtext-Safe!)
# ---------------------------------------------------------------------------
def make_s229_figures(
    p3_sum: Mapping[str, Any], p2a_sum: Mapping[str, Any], p2b_sum: Mapping[str, Any], out_dir: Path,
) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.0, "savefig.dpi": 300,
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    def _sax(ax: Any) -> None:
        ax.grid(True, linestyle=":", alpha=0.40)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # ---- fig07_abs_flux_eras.png ----
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)
    ec = np.sqrt(FLUX_E_EDGES[:-1] * FLUX_E_EDGES[1:])
    eras_d = p2a_sum.get("flux_calib", {}).get("eras", {})
    cols_e = {"2022_2023": OI["blue"], "2024_noCaloNu": OI["orange"], "2024_CaloNu": OI["purple"], "2025_2026": OI["green"], "2025": OI["sky"]}
    ax = axes[0]
    for er in FLUX_ERAS:
        rec = eras_d.get(er)
        if not isinstance(rec, Mapping) or "unfolded_e_spectrum_per_fb" not in rec:
            continue
        yv = np.maximum(np.asarray(rec["unfolded_e_spectrum_per_fb"], dtype=np.float64), 1.0)
        ax.plot(ec, yv, "o-", color=cols_e[er], lw=1.6, ms=4, label=er)
    ax.axvline(100.0, color=OI["gray"], ls="--", lw=1.0, label=r"$p_z = 100$ GeV splice")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set(xlabel=r"Muon Energy $E$ [GeV]", ylabel=r"Unfolded Core Rate [evts / fb$^{-1}$ / bin]",
           title=r"(a) Unfolded CR$_{W1,\mathrm{core}}$ Spectrum by Era (No $1.8\times 10^7$ Cap)")
    ax.legend(frameon=False, loc="best"); _sax(ax)

    ax = axes[1]
    e3 = ("2022_2023", "2024_noCaloNu", "2024_CaloNu")
    x3 = np.arange(len(e3), dtype=np.float64)
    meas_r = [float(eras_d.get(er, {}).get("w5_like_rate_per_fb", 0.0)) / 1.0e6 for er in e3]
    ref_r = [S228_W5_CORE_RATE_FB[er] / 1.0e6 for er in e3]
    ax.bar(x3 - 0.18, ref_r, width=0.34, color=OI["gray"], alpha=0.8, label="S228 W5 benchmark")
    ax.bar(x3 + 0.18, meas_r, width=0.34, color=OI["blue"], label="S229 data_vault W1 core")
    for xi, rv, mv in zip(x3, ref_r, meas_r):
        ax.text(xi + 0.18, max(mv, 0.1) + 0.12, f"{mv:.2f}M", ha="center", va="bottom", fontsize=8.0)
    ax.set_xticks(x3); ax.set_xticklabels(e3)
    ax.set(ylabel=r"Core Rate [$10^6$ muons / fb$^{-1}$]", title="(b) W5-Like Core Rate Closure vs Stage 228")
    ax.set_ylim(0.0, max(max(ref_r + meas_r, default=5.0) * 1.25, 1.0))
    ax.legend(frameon=False, loc="upper left"); _sax(ax)
    fig.tight_layout()
    p7 = out_dir / "fig07_abs_flux_eras.png"; fig.savefig(p7, dpi=300); plt.close(fig); written.append(str(p7))

    # ---- fig08_vr1_vr2_closure.png ----
    from s228_p1_epsreco_and_vr_closure import VR1_2224_EDGES, VR1_GM_EDGES, VR1_OUTER_EDGES

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6), dpi=300)
    vr = p2a_sum.get("vr_closure", {})
    vb = vr.get("before_s228_cap", {})
    v0 = vr.get("after_calypso_zero", {})
    v1 = vr.get("after_halbach_k2", {})
    for axi, edges, key, ttl in (
        (axes[0], VR1_OUTER_EDGES, "vr1_sub_a", "(a) VR1 Sub-A Outer [165, 200) mm"),
        (axes[1], VR1_GM_EDGES, "vr1_sub_b", "(b) VR1 Sub-B VetoGm [100, 150) mm"),
    ):
        xc = 0.5 * (edges[:-1] + edges[1:])
        if key in v0:
            ob = np.maximum(np.asarray(v0[key]["obs"], dtype=np.float64), 0.5)
            pb = np.maximum(np.asarray(vb.get(key, {}).get("pred", ob), dtype=np.float64), 0.5)
            p0 = np.maximum(np.asarray(v0[key]["pred"], dtype=np.float64), 0.5)
            p1 = np.maximum(np.asarray(v1.get(key, {}).get("pred", p0), dtype=np.float64), 0.5)
            axi.plot(xc, pb, "s--", color=OI["vermilion"], lw=1.4, label=f"Before cap ({vb.get(key,{}).get('ratio',0):.2f}x)")
            axi.plot(xc, p0, "^-", color=OI["green"], lw=1.6, label=f"S229 zero ({v0[key].get('ratio',0):.2f}x)")
            axi.plot(xc, p1, "d:", color=OI["blue"], lw=1.5, label=f"S229 k2 ({v1.get(key,{}).get('ratio',0):.2f}x)")
            axi.plot(xc, ob, "ko", ms=5, label="Data obs")
        axi.set_yscale("log"); axi.set(xlabel=r"$r_{\max}$ [mm]", ylabel="Events / bin", title=ttl)
        axi.legend(frameon=False, loc="best", fontsize=7.5); _sax(axi)

    ax = axes[2]
    xc22 = 0.5 * (VR1_2224_EDGES[:-1] + VR1_2224_EDGES[1:])
    for el, col in (("2022_2023", OI["blue"]), ("2024_noCaloNu", OI["orange"]), ("2024_CaloNu", OI["purple"])):
        rec = v0.get("vr1_2224_by_era", {}).get(f"{el}__lt1")
        if rec:
            od = np.maximum(np.asarray(rec["obs"], dtype=np.float64), 0.5)
            pd = np.maximum(np.asarray(rec["pred"], dtype=np.float64), 0.5)
            ax.plot(xc22, od, "o", color=col, ms=4, label=f"{el} Data")
            ax.plot(xc22, pd, "-", color=col, lw=1.4, label=f"{el} S229")
    ax.set_yscale("log"); ax.set(xlabel=r"$r_{\max}$ [mm]", ylabel="Unprescaled 2022-24 Events", title="(c) 2022-24 VR1 [100, 200) mm by Era")
    ax.legend(frameon=False, loc="lower left", ncol=2, fontsize=6.8); _sax(ax)
    fig.tight_layout()
    p8 = out_dir / "fig08_vr1_vr2_closure.png"; fig.savefig(p8, dpi=300); plt.close(fig); written.append(str(p8))

    # ---- fig09_mfis_weights_psis_khat.png ----
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)
    wpr = p2b_sum.get("wp_results", {})
    wids = ("WP0_95", "R100", "R105", "R105_shell", "WP1_box", "WP2_circle")
    xw = np.arange(len(wids), dtype=np.float64)
    khats = [_safe_float(wpr.get(f"{w}__3ST__all__Run3", {}).get("psis_khat"), 0.0) for w in wids]
    neffs = [max(_safe_float(wpr.get(f"{w}__3ST__all__Run3", {}).get("kish_neff"), 0.1), 0.1) for w in wids]
    m1s = [max(_safe_float(wpr.get(f"{w}__3ST__all__Run3", {}).get("m1_var_reduction"), 0.1), 0.1) for w in wids]

    ax = axes[0]
    ax.bar(xw, [k if math.isfinite(k) else 0.0 for k in khats], width=0.55, color=OI["blue"], alpha=0.85)
    ax.axhline(0.5, color=OI["green"], ls="--", lw=1.2, label=r"Target $\hat{k} < 0.5$")
    ax.axhline(0.7, color=OI["vermilion"], ls=":", lw=1.2, label=r"Hard ceiling $\hat{k} < 0.7$")
    ax.set_xticks(xw); ax.set_xticklabels(wids, rotation=20, ha="right")
    ax.set(ylabel=r"Vehtari PSIS $\hat{k}$", title="(a) MFIS Importance Weight Tail Index (Run-3)")
    ax.set_ylim(-0.2, max(max(khats, default=0.8) * 1.25, 0.9))
    ax.legend(frameon=False, loc="upper left"); _sax(ax)

    ax = axes[1]
    ax.bar(xw - 0.18, neffs, width=0.34, color=OI["sky"], label=r"Kish $N_{\mathrm{eff}}$")
    ax.bar(xw + 0.18, m1s, width=0.34, color=OI["orange"], label=r"RB-CV Gain $M_1$")
    ax.axhline(30.0, color=OI["blue"], ls="--", lw=1.1, label=r"Gate 1 $N_{\mathrm{eff}} \geq 30$")
    ax.set_yscale("log"); ax.set_xticks(xw); ax.set_xticklabels(wids, rotation=20, ha="right")
    ax.set(ylabel=r"$N_{\mathrm{eff}}$ / Variance Reduction $M_1$", title="(b) Kish Effective Sample Size and RB-CV Gain")
    ax.legend(frameon=False, loc="upper left"); _sax(ax)
    fig.tight_layout()
    p9 = out_dir / "fig09_mfis_weights_psis_khat.png"; fig.savefig(p9, dpi=300); plt.close(fig); written.append(str(p9))

    # ---- fig10_bgeom_bandLH_yoke.png ----
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=300)
    b_wids = ("WP0_95", "R100", "R105", "R105_guard", "WP1_box", "WP2_circle")
    xb = np.arange(len(b_wids), dtype=np.float64)
    b_l = [max(_safe_float(wpr.get(f"{w}__3ST__Band_L__Run3", {}).get("b_geom"), 1.0e-5), 1.0e-5) for w in b_wids]
    b_h = [max(_safe_float(wpr.get(f"{w}__3ST__Band_H__Run3", {}).get("b_geom"), 1.0e-5), 1.0e-5) for w in b_wids]
    b_cz = [max(_safe_float(wpr.get(f"{w}__3ST__all__Run3", {}).get("b_geom"), 1.0e-5), 1.0e-5) for w in b_wids]
    b_k2 = [max(_safe_float(wpr.get(f"{w}__3ST__all__Run3", {}).get("b_geom_halbach_k2"), 1.0e-5), 1.0e-5) for w in b_wids]
    b_ul = [max(_safe_float(wpr.get(f"{w}__3ST__all__Run3", {}).get("ul90"), 1.0e-5), 1.0e-5) for w in b_wids]

    ax = axes[0]
    ax.bar(xb - 0.18, b_l, width=0.34, color=OI["orange"], label="Band-L [25, 100) GeV")
    ax.bar(xb + 0.18, b_h, width=0.34, color=OI["blue"], label="Band-H [100, 2000] GeV")
    ax.set_yscale("log"); ax.set_xticks(xb); ax.set_xticklabels(b_wids, rotation=20, ha="right")
    ax.set(ylabel=r"Run-3 $B_{\mathrm{geom}}$ [events]", title="(a) Low-E Feed-Up (Band-L) vs High-E (Band-H)")
    ax.legend(frameon=False, loc="upper left"); _sax(ax)

    ax = axes[1]
    ax.bar(xb - 0.22, b_cz, width=0.22, color=OI["green"], label="calypso_zero (RB-CV)")
    ax.bar(xb, b_k2, width=0.22, color=OI["purple"], label="halbach_k2 envelope")
    ax.bar(xb + 0.22, b_ul, width=0.22, color=OI["vermilion"], alpha=0.8, label="90% CL UL90")
    ax.set_yscale("log"); ax.set_xticks(xb); ax.set_xticklabels(b_wids, rotation=20, ha="right")
    ax.set(ylabel=r"Run-3 $B_{\mathrm{geom}}$ [events]", title="(b) Halbach Yoke Envelope and 90% CL Upper Limit")
    ax.legend(frameon=False, loc="upper left"); _sax(ax)
    fig.tight_layout()
    p10 = out_dir / "fig10_bgeom_bandLH_yoke.png"; fig.savefig(p10, dpi=300); plt.close(fig); written.append(str(p10))

    # ---- fig11_p3_arms_woodbury.png ----
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=300)
    arms = p3_sum.get("arms", {})
    akeys = ("A0_WP0_r95_3ST", "A1_R100_3ST", "A2_R105_flat_3ST", "A3_R105_guard_4ST", "WP1_box_ref", "WP2_circle_ref")
    albls = ("A0\nWP0 95", "A1\nR100", "A2\nR105 flat", "A3\nR105+4ST", "WP1\nbox", "WP2\ncircle")
    xa = np.arange(len(akeys), dtype=np.float64)
    s_inc = [_safe_float(arms.get(k, {}).get("sigma_xsec_inc"), 0.0) for k in akeys]
    s_30 = [_safe_float(arms.get(k, {}).get("sigma_30bin_tikh"), 0.0) for k in akeys]
    b_ul = [max(_safe_float(arms.get(k, {}).get("B_UL90"), 1.0e-3), 1.0e-3) for k in akeys]
    b_nn = [max(_safe_float(arms.get(k, {}).get("B_nonnu"), 1.0e-3), 1.0e-3) for k in akeys]

    ax = axes[0]
    ax.bar(xa - 0.17, s_inc, width=0.33, color=OI["blue"], label=r"Inclusive $\sigma_{\mathrm{xsec}}$ [%]")
    ax.bar(xa + 0.17, s_30, width=0.33, color=OI["green"], label=r"30-bin Tikhonov $\sigma$ [%]")
    for xi, v1, v2 in zip(xa, s_inc, s_30):
        ax.text(xi - 0.17, v1 + 0.15, f"{v1:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(xi + 0.17, v2 + 0.15, f"{v2:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xa); ax.set_xticklabels(albls)
    ax.set(ylabel="Relative Uncertainty [%]", title=f"(a) P3 9-Class Woodbury Precision (Verdict: {p3_sum.get('verdict', 'N/A')})")
    ax.set_ylim(0.0, max(max(s_inc + s_30, default=15.0) * 1.25, 1.0))
    ax.legend(frameon=False, loc="upper left"); _sax(ax)

    ax = axes[1]
    ax.bar(xa - 0.17, b_nn, width=0.33, color=OI["orange"], label=r"$B_{\mathrm{non-}\nu}$ central")
    ax.bar(xa + 0.17, b_ul, width=0.33, color=OI["purple"], label=r"$B_{\mathrm{non-}\nu}$ UL90")
    ax.set_yscale("log"); ax.set_xticks(xa); ax.set_xticklabels(albls)
    ax.set(ylabel="Non-Neutrino Background [events]", title="(b) 4-Way Disjoint Non-Neutrino Background Ledger")
    ax.legend(frameon=False, loc="upper left"); _sax(ax)
    fig.tight_layout()
    p11 = out_dir / "fig11_p3_arms_woodbury.png"; fig.savefig(p11, dpi=300); plt.close(fig); written.append(str(p11))

    # ---- fig12_shell_2224_sanity.png ----
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)
    san = p3_sum.get("shell_2224_sanity", {})
    shs = san.get("shells", {})
    skeys = ("core_0_95", "shell_95_100", "shell_100_105")
    slbls = ("[0, 95) mm", "[95, 100) mm", "[100, 105) mm")
    xs = np.arange(3, dtype=np.float64)
    ob_s = [max(_safe_float(shs.get(k, {}).get("obs_ledger_red30"), _safe_float(shs.get(k, {}).get("obs_bfake_cr_tight_qvn"), 0.0)), 0.0) for k in skeys]
    pr_s = [max(_safe_float(shs.get(k, {}).get("pred_tot_2224"), 0.0), 1.0e-2) for k in skeys]

    ax = axes[0]
    ax.bar(xs - 0.17, pr_s, width=0.33, color=OI["sky"], label=r"Predicted $S + B_{\mathrm{tot}}$ (2022-24)")
    ax.errorbar(xs + 0.17, ob_s, yerr=np.sqrt(np.maximum(ob_s, 1.0)), fmt="ko", ms=6, capsize=3, label="Unblinded 2022-24 Data")
    ax.set_yscale("log"); ax.set_xticks(xs); ax.set_xticklabels(slbls)
    ax.set_ylim(0.5, max(max(ob_s + pr_s, default=100.0) * 3.0, 10.0))
    ax.set(ylabel=r"Quiet-VN SR Events ($186.18$ fb$^{-1}$)", title="(a) Unblinded 2022-24 Radial Shell Sanity")
    ax.legend(frameon=False, loc="upper right"); _sax(ax)

    ax = axes[1]
    c2 = san.get("cos2phi_100_105", {})
    if c2.get("valid") and c2.get("counts_36"):
        ph = np.asarray(c2["phi_centers_rad"], dtype=np.float64)
        cnt = np.asarray(c2["counts_36"], dtype=np.float64)
        ax.errorbar(np.degrees(ph), cnt, yerr=np.sqrt(np.maximum(cnt, 1.0)), fmt="o", color=OI["blue"], ms=4, label="Data [100, 105) mm")
        fit_y = c2["c0"] + c2["A1"] * np.cos(ph) + c2["S1"] * np.sin(ph) + c2["A2"] * np.cos(2.0 * ph) + c2["B2"] * np.sin(2.0 * ph)
        ax.plot(np.degrees(ph), fit_y, "-", color=OI["vermilion"], lw=1.6, label=rf"Fourier fit ($p_{{2\phi}} = {c2['p_cos2phi']:.3f}$)")
    else:
        ax.text(0.5, 0.5, "h_vr1_rphi [100, 105) mm not populated", ha="center", va="center", transform=ax.transAxes)
    ax.set(xlabel=r"Azimuth $\phi$ [deg]", ylabel="Quiet-VN Tight Events / 10 deg", title=r"(b) 2022-24 $\cos 2\phi$ Azimuthal Check in [100, 105) mm")
    ax.legend(frameon=False, loc="best"); _sax(ax)
    fig.tight_layout()
    p12 = out_dir / "fig12_shell_2224_sanity.png"; fig.savefig(p12, dpi=300); plt.close(fig); written.append(str(p12))
    return written


# ---------------------------------------------------------------------------
# 11. Stage Orchestrators (`p2a_flux`, `p2b_mfis`) & CLI Entry Point
# ---------------------------------------------------------------------------
def run_stage_p2a_flux(args: argparse.Namespace) -> dict[str, Any]:
    from s227_mfmc_geom_muon import _configure_strict_fp64_torch, load_faser_field_table
    from s228_p1_epsreco_and_vr_closure import (
        _load_vetogm_calib, _measure_disjoint_vetogm_crosstalk, build_eps_reco_factors_and_lut,
    )

    t0 = time.perf_counter()
    _configure_strict_fp64_torch()
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    staged, meta = _load_npz_dict(Path(args.staged_npz))
    s227_calib = json.loads(Path(args.s227_calib).read_text(encoding="utf-8")) if Path(args.s227_calib).is_file() else {}
    s227_atlas = json.loads(Path(args.s227_atlas_summary).read_text(encoding="utf-8")) if Path(args.s227_atlas_summary).is_file() else {}
    vg_off = _load_vetogm_calib(s227_calib, Path(args.vetogm_tsv))
    ft = load_faser_field_table(args.fieldtable)
    eps_res = build_eps_reco_factors_and_lut(staged, meta, out_dir)
    kernel = load_yoke_kappa_kernel(cache_dir / "s229_yoke_kappa_kernel.npz")
    flux_npz = cache_dir / "s229_abs_flux_calib.npz"

    if bool(args.vr_only):
        if not flux_npz.is_file():
            raise FileNotFoundError(f"--vr-only requires existing frozen {flux_npz}!")
        flux_arrs, flux_meta = _load_npz_dict(flux_npz)
    else:
        flux_arrs, flux_meta = fit_s229_abs_flux_calib(
            Path(args.s227_soa_dir), s227_calib, vg_off,
            eps_res["eps_reco_lut_3d"], eps_res["eps_cuts_r_1d"], kernel, flux_npz, out_dir,
        )

    strata, shash, strata_audit = load_and_audit_s229_strata(cache_dir)
    p01_info = _measure_disjoint_vetogm_crosstalk(Path(args.s227_soa_dir), s227_calib, vg_off)
    vr_res = evaluate_s229_vr_closure(
        staged, meta, eps_res, strata, ft, s227_calib, flux_arrs, kernel, s227_atlas, p01_info, out_dir,
        m2_vr=min(200_000, int(args.m2_per_geom)), k_rb=min(16, int(args.k_rb)), device=args.device,
    )
    summary = {
        "tool": "s229_p2_flux_mfis_and_p3_r105",
        "stage": "p2a_flux_vr_only" if bool(args.vr_only) else "p2a_flux",
        "schema_version": SCHEMA_VERSION,
        "blinding_leaked_data_2526": max(int(flux_meta.get("blinding_leaked_data_2526", 0)), int(p01_info.get("blinding_leaked_2025_26_sr", 0))),
        "kernel_source": kernel["source"],
        "flux_calib_path": str(flux_npz),
        "flux_calib": flux_meta,
        "strata_audit": strata_audit,
        "vr_closure": vr_res,
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    _write_json(out_dir / "p2a_flux_vr_summary.json", summary)
    print(
        f"[S229-WP3:{summary['stage']}] Done in {summary['wall_s']:.2f} s | kernel={kernel['source']} | "
        f"VR1_SubB={vr_res['after_calypso_zero']['vr1_sub_b']['ratio']:.3f}x | "
        f"VR2={vr_res['after_calypso_zero']['vr2']['ratio']:.3f}x | G2_max_err={vr_res['g2_max_abs_err']:.3f}"
    )
    return summary


def run_stage_p2b_mfis(args: argparse.Namespace) -> dict[str, Any]:
    from s227_mfmc_geom_muon import _configure_strict_fp64_torch, load_faser_field_table
    from s228_p1_epsreco_and_vr_closure import build_eps_reco_factors_and_lut

    t0 = time.perf_counter()
    _configure_strict_fp64_torch()
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    staged, meta = _load_npz_dict(Path(args.staged_npz))
    s227_calib = json.loads(Path(args.s227_calib).read_text(encoding="utf-8")) if Path(args.s227_calib).is_file() else {}
    flux_npz = cache_dir / "s229_abs_flux_calib.npz"
    if not flux_npz.is_file():
        raise FileNotFoundError(f"Missing {flux_npz}; run `--stage p2a_flux` first!")
    flux_arrs, _ = _load_npz_dict(flux_npz)
    ft = load_faser_field_table(args.fieldtable)
    eps_res = build_eps_reco_factors_and_lut(staged, meta, out_dir)
    kernel = load_yoke_kappa_kernel(cache_dir / "s229_yoke_kappa_kernel.npz")
    guard_spec = _load_shell_guard_spec(Path(args.p1_summary))
    strata, shash, strata_audit = load_and_audit_s229_strata(cache_dir)

    # Mandatory strict < 1e-12 GPU vs CPU FP64 parity gate on 10,000 rays for BOTH yoke_mode in {0, 1}!
    parity = verify_s229_gpu_cpu_fp64_parity(
        ft, eps_res["eps_reco_lut_3d"], eps_res["eps_cuts_r_1d"], kernel,
        n_rays=int(args.parity_rays), k_rb=4, bend_asym=eps_res["bend_asym_coeff"], device=args.device,
    )
    lut_out = cache_dir / "s229_bgeom_cell_lut.npz"
    mfis_res = run_s229_rbcv_mfis(
        staged, meta, strata, ft, eps_res, s227_calib, flux_arrs, kernel, guard_spec, out_dir, lut_out,
        m2_per_geom=int(args.m2_per_geom), k_rb=int(args.k_rb), device=args.device,
    )
    summary = {
        "tool": "s229_p2_flux_mfis_and_p3_r105",
        "stage": "p2b_mfis",
        "schema_version": SCHEMA_VERSION,
        "kernel_source": kernel["source"],
        "guard_spec": guard_spec,
        "strata_audit": strata_audit,
        "gpu_cpu_parity": parity,
        "pilot_diag": mfis_res["pilot_diag"],
        "wp_results": mfis_res["wp_results"],
        "bgeom_cell_lut_path": str(lut_out),
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    _write_json(out_dir / "p2b_mfis_summary.json", summary)
    r105_r3 = mfis_res["wp_results"].get("R105__3ST__all__Run3", {})
    sh_r3 = mfis_res["wp_results"].get("R105_shell__3ST__all__Run3", {})
    print(
        f"[S229-WP3:p2b_mfis] Done in {summary['wall_s']:.2f} s | parity max_abs={parity['max_abs_diff']:.2e} | "
        f"R105={r105_r3.get('b_geom', 0):.4f} (UL90={r105_r3.get('ul90', 0):.4f}) | "
        f"Shell Neff={sh_r3.get('kish_neff', 0):.1f}, khat={sh_r3.get('psis_khat', float('nan')):.3f}"
    )
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 229 WP3: Absolute Flux, RB-CV MFIS & Final R=105 Gate")
    ap.add_argument("--stage", required=True, choices=("extract", "p2a_flux", "p2b_mfis", "p3_gate"))
    ap.add_argument("--vr-only", action="store_true", help="P2a: reload frozen s229_abs_flux_calib.npz and re-evaluate VR1/VR2 only")
    ap.add_argument("--device", default="cuda_strict", choices=("cuda_strict", "cpu"))
    ap.add_argument("--k-rb", type=int, default=32)
    ap.add_argument("--m2-per-geom", type=int, default=400_000)
    ap.add_argument("--parity-rays", type=int, default=10_000)
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--staged-npz", default="")
    ap.add_argument("--mc-root", default="")
    ap.add_argument("--data2224-root", default="")
    ap.add_argument("--pilot-root", default="")
    ap.add_argument("--s227-soa-dir", default="")
    ap.add_argument("--s227-calib", default=str(DEFAULT_S227_CALIB))
    ap.add_argument("--vetogm-tsv", default=str(DEFAULT_S227_VETOGM_TSV))
    ap.add_argument("--s227-atlas-summary", default=str(DEFAULT_S227_ATLAS_SUMMARY))
    ap.add_argument("--s228-wp2-summary", default=str(DEFAULT_S228_WP2_SUMMARY))
    ap.add_argument("--p0-summary", default=str(DEFAULT_P0_SUMMARY))
    ap.add_argument("--p1-summary", default=str(DEFAULT_P1_SUMMARY))
    ap.add_argument("--transfer-4st", default=str(DEFAULT_TRANSFER_4ST))
    ap.add_argument("--fieldtable", default=None)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = ap.parse_args(argv)
    cdir = Path(args.cache_dir)
    if not args.staged_npz:
        args.staged_npz = str(cdir / "s229_wp3_staged.npz")
    if not args.s227_soa_dir:
        args.s227_soa_dir = str(cdir / "s227_soa")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stage == "extract":
        run_stage_extract(args)
    elif args.stage == "p2a_flux":
        run_stage_p2a_flux(args)
    elif args.stage == "p2b_mfis":
        run_stage_p2b_mfis(args)
    elif args.stage == "p3_gate":
        run_stage_p3_gate(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
