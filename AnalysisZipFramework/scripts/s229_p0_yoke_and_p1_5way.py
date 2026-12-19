#!/usr/bin/env python3
"""
Stage 229 WP2 — P0 Halbach Magnet Yoke Response + Real-Data cos(2*phi)/sin(2*phi)
Hardware Test + Low-E Migration Table, and P1 5-Way Paired 105 mm Ablation +
Shell-Guard Edge-Cut Optimizer.

Strict 2-Env Isolation & Blinding Contract:
  - ZERO top-level `ROOT`, `uproot`, `cupy`, `torch`, or `matplotlib` imports!
  - ZERO `import ROOT` anywhere in this module!
  - `--stage extract` (Env A LCG_109, lazy `import uproot`, RAM < 2 GB) -> `s229_wp2_staged.npz`.
  - `--stage run` (Env A/B, lazy `matplotlib` Agg backend, `Stage227AtlasBlindingGuard`,
    streaming 4M-row Data chunks so peak RAM < 2 GB) ->
    `s229_yoke_kappa_kernel.npz` + `p0_yoke_resp/*` + `p1_5way_105mm/*`.
"""
from __future__ import annotations

import os

for _k in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS",
):
    os.environ[_k] = "1"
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
from scipy.optimize import minimize as scipy_minimize
from scipy.stats import (
    beta as scipy_beta,
    binom as scipy_binom,
    chi2 as scipy_chi2,
    kstest as scipy_kstest,
    norm as scipy_norm,
    t as scipy_t,
    wilcoxon as scipy_wilcoxon,
)

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

SCHEMA_VERSION = 22902
STREAM_CHUNK_ROWS = 4_000_000

# Physical magnet constants locked to `s227_mfmc_geom_muon.py:622-770`
R_IN_MM, R_OUT_MM, R_FRINGE_MAX_MM = 100.0, 215.0, 235.0
BY0_T = -0.576084
B_REM_T = 0.576084 / math.log(R_OUT_MM / R_IN_MM)  # 0.752611583... T
CALYPSO_ZERO_B_T = 1.0e-5
L_MAG_D0_M, L_MAG_D12_M = 1.5, 2.0
K_BEND_D12_RAD_GEV = 0.299792458 * abs(BY0_T) * L_MAG_D12_M
L_ARM_VN_IFT_MM, Z_IFT_MM, Z_S0_NOM_MM = 1502.35, -1609.65, -1896.0
DE_WALL_FULL_GEV = 2.4  # Nd2Fe14B ~1.2 GeV/m * 2 m (D1+D2)

# Luminosity defaults (synced with `s227_unified_bkg_engine` at runtime)
LUMI_2224_FB, LUMI_RUN3_FB = 186.175229, 335.919706
POWERLAW_NL_OVER_NH_2P7 = (25.0 ** (-1.7) - 100.0 ** (-1.7)) / (100.0 ** (-1.7) - 2000.0 ** (-1.7))  # 9.619

# P0 Kernel Axes & Schema Contract (shared 1:1 with WP3)
KERNEL_R_EDGES = np.array([0.0, 80.0, 95.0, 100.0, 105.0, 115.0, 130.0, 150.0, 215.0], dtype=np.float64)
KERNEL_E_EDGES = np.array([25.0, 100.0, 2000.0], dtype=np.float64)
KERNEL_PARAM_NAMES = (
    "alpha_eff", "sigma_core", "w_kink", "alpha_kink", "sigma_kink", "nu_kink", "f_wall_mean", "de_wall_gev",
)
KERNEL_DTH_NAMES = ("sigma_th_core", "sigma_th_tail", "w_th_tail", "nu_th")

# P1 5-Way Paired Configs & Radial Shells
P1_CONFIGS = ("3u15", "4u15", "3r15", "4r15", "3r16", "4r16b", "4r16")
P1_SHELL_EDGES = np.array([85.0, 95.0, 100.0, 105.0, 115.0, 135.0], dtype=np.float64)
P1_SHELL_LABELS = ("85-95", "95-100", "100-105", "105-115", "115-135")
P1_MCNEMAR_PAIRS = (
    ("4r16", "3r16"), ("4r16", "4r16b"), ("4r16", "4r15"),
    ("3r16", "3r15"), ("4r15", "4u15"), ("3r15", "3u15"), ("4r16", "3u15"),
)

OI = {
    "blue": "#0072B2", "orange": "#E69F00", "vermilion": "#D55E00", "green": "#009E73",
    "purple": "#CC79A7", "sky": "#56B4E9", "yellow": "#F0E442", "black": "#111111", "gray": "#777777",
}

DEFAULT_CACHE_DIR = Path("/tmp/xcheng_s229_cache")
DEFAULT_OUT_P0 = REPO_DIR / "workbook" / "stage229_study" / "p0_yoke_resp"
DEFAULT_OUT_P1 = REPO_DIR / "workbook" / "stage229_study" / "p1_5way_105mm"
DEFAULT_CALIB_JSON = REPO_DIR / "workbook" / "stage227_study" / "hardware_and_flux" / "s227_hardware_and_flux_calib.json"
DEFAULT_S228_BINEFF_JSON = REPO_DIR / "workbook" / "stage228_study" / "p0_ben_ineff" / "summary.json"


# ---------------------------------------------------------------------------
# 1. Generic JSON / TSV / Statistical & Halbach Physics Helpers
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
    path.write_text(json.dumps(_sanitize_json(obj), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_tsv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fieldnames), delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({
                k: (f"{float(row[k]):.6g}" if isinstance(row.get(k), (float, np.floating)) and math.isfinite(float(row[k]))
                    else ("nan" if isinstance(row.get(k), (float, np.floating)) else row.get(k, "")))
                for k in fieldnames
            })


def _clopper_pearson(k: float, n: float, cl: float = 0.682689492) -> tuple[float, float, float]:
    nf = max(float(n), 0.0)
    if nf <= 0.0:
        return float("nan"), float("nan"), float("nan")
    kf, a = min(max(float(k), 0.0), nf), 0.5 * (1.0 - cl)
    lo = 0.0 if kf <= 0.0 else float(scipy_beta.ppf(a, kf, nf - kf + 1.0))
    hi = 1.0 if kf >= nf else float(scipy_beta.ppf(1.0 - a, kf + 1.0, nf - kf))
    return float(kf / nf), lo, hi


def _exact_mcnemar_pvalue(n01: int, n10: int) -> tuple[float, str]:
    tot = int(n01) + int(n10)
    if tot <= 0:
        return 1.0, "empty"
    if tot < 25:
        return float(min(1.0, 2.0 * scipy_binom.cdf(min(int(n01), int(n10)), tot, 0.5))), "exact_binom"
    chi2_v = float((abs(int(n01) - int(n10)) - 1.0) ** 2) / float(tot)
    return float(scipy_chi2.sf(chi2_v, 1)), "chi2_cc"


def _safe_wilcoxon(x: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    a, b = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    if not np.any(ok):
        return float("nan"), 1.0, 0
    d = a[ok] - b[ok]
    med = float(np.median(d))
    nz = d[np.abs(d) > 1.0e-12]
    if nz.size < 6:
        return med, 1.0, int(nz.size)
    try:
        pv = float(scipy_wilcoxon(nz, zero_method="wilcox", alternative="two-sided").pvalue)
        return med, (pv if math.isfinite(pv) else 1.0), int(nz.size)
    except Exception:
        return med, 1.0, int(nz.size)


def _safe_slope_diff(py1: np.ndarray, pz1: np.ndarray, py0: np.ndarray, pz0: np.ndarray) -> np.ndarray:
    """Compute `py1/pz1 - py0/pz0` mapping non-finite or `pz <= 1.0` strictly to `NaN`."""
    y1, z1 = np.asarray(py1, dtype=np.float64), np.asarray(pz1, dtype=np.float64)
    y0, z0 = np.asarray(py0, dtype=np.float64), np.asarray(pz0, dtype=np.float64)
    ok = np.isfinite(y1) & np.isfinite(z1) & (z1 > 1.0) & np.isfinite(y0) & np.isfinite(z0) & (z0 > 1.0)
    return np.where(ok, y1 / np.where(ok, z1, 1.0) - y0 / np.where(ok, z0, 1.0), np.nan)


def eval_halbach_k2_field_t(r_mm: np.ndarray | float, phi_rad: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Exact divergence-free k=2 Halbach wall return field (`s227_mfmc_geom_muon.py:622-658`)."""
    r_b, ph_b = np.broadcast_arrays(np.asarray(r_mm, dtype=np.float64), np.asarray(phi_rad, dtype=np.float64))
    bx = np.zeros_like(r_b, dtype=np.float64)
    by = np.where(np.isfinite(r_b) & (r_b <= R_IN_MM), BY0_T, 0.0)
    m_w = np.isfinite(r_b) & (r_b > R_IN_MM) & (r_b <= R_FRINGE_MAX_MM)
    if np.any(m_w):
        rw, pw = np.maximum(r_b[m_w], R_IN_MM + 1.0e-6), ph_b[m_w]
        ln_rr = np.where(rw < R_OUT_MM, np.log(R_OUT_MM / rw), 0.0)
        dec = np.where(rw > R_OUT_MM, np.exp(-(rw - R_OUT_MM) / 18.0), 1.0)
        bx[m_w] = dec * (-0.5 * B_REM_T * np.sin(2.0 * pw))
        by[m_w] = dec * (B_REM_T * (0.5 * (1.0 + np.cos(2.0 * pw)) - ln_rr))
    return bx, by


def eval_halbach_dkappa_k2(
    kappa_tilde: np.ndarray, r_mm: np.ndarray, phi_rad: np.ndarray, f_wall: np.ndarray
) -> np.ndarray:
    """Analytical Halbach k=2 shift strictly for yoke wall `r_mm > 100 mm` (ZERO inside bore!)."""
    r = np.asarray(r_mm, dtype=np.float64)
    _, by = eval_halbach_k2_field_t(r, phi_rad)
    fw = np.clip(np.asarray(f_wall, dtype=np.float64), 0.0, 1.0)
    kt = np.asarray(kappa_tilde, dtype=np.float64)
    return np.where(np.isfinite(r) & (r > R_IN_MM), fw * (by / BY0_T) * kt, 0.0)


def eval_halbach_dtheta_y_k2(
    kappa_tilde: np.ndarray, r_mm: np.ndarray, phi_rad: np.ndarray, f_wall: np.ndarray, l_mag_m: float = L_MAG_D12_M
) -> np.ndarray:
    r = np.asarray(r_mm, dtype=np.float64)
    bx, _ = eval_halbach_k2_field_t(r, phi_rad)
    fw = np.clip(np.asarray(f_wall, dtype=np.float64), 0.0, 1.0)
    return np.where(np.isfinite(r) & (r > R_IN_MM), 0.299792458 * np.asarray(kappa_tilde, dtype=np.float64) * fw * float(l_mag_m) * bx, 0.0)


def estimate_f_wall_from_stations(
    r1: np.ndarray, r2: np.ndarray, r3: np.ndarray, r0: np.ndarray | None = None
) -> np.ndarray:
    def _seg(ra: np.ndarray, rb: np.ndarray) -> np.ndarray:
        acc = np.zeros_like(ra, dtype=np.float64)
        for u in (0.1, 0.3, 0.5, 0.7, 0.9):
            ru = (1.0 - u) * ra + u * rb
            acc += ((ru > R_IN_MM) & (ru <= R_OUT_MM)).astype(np.float64)
        return 0.2 * acc

    r1a, r2a, r3a = np.asarray(r1, dtype=np.float64), np.asarray(r2, dtype=np.float64), np.asarray(r3, dtype=np.float64)
    ok = np.isfinite(r1a) & np.isfinite(r2a) & np.isfinite(r3a)
    f12 = _seg(np.where(ok, r1a, 0.0), np.where(ok, r2a, 0.0))
    f23 = _seg(np.where(ok, r2a, 0.0), np.where(ok, r3a, 0.0))
    if r0 is not None:
        r0a = np.asarray(r0, dtype=np.float64)
        ok0 = ok & np.isfinite(r0a)
        f01 = _seg(np.where(ok0, r0a, 0.0), np.where(ok0, r1a, 0.0))
        fw = np.where(ok0, (1.5 * f01 + f12 + f23) / 3.5, 0.5 * (f12 + f23))
    else:
        fw = 0.5 * (f12 + f23)
    return np.where(ok, np.clip(fw, 0.0, 1.0), 0.0)


def _pdg_to_muon_charge(pdg: np.ndarray) -> np.ndarray:
    p = np.asarray(pdg, dtype=np.int32)
    return np.where(p == 13, -1, np.where(p == -13, 1, 0)).astype(np.int8)


def _compute_mip_down_scint_mask(
    v20: np.ndarray, v21: np.ndarray, tim: np.ndarray, ps0: np.ndarray, ps1: np.ndarray, has_down: np.ndarray | None = None
) -> np.ndarray:
    sc = (
        np.isfinite(v20) & (v20 > 40.0) & np.isfinite(v21) & (v21 > 40.0)
        & np.isfinite(tim) & (tim > 20.0) & np.isfinite(ps0) & (ps0 > 2.5) & np.isfinite(ps1) & (ps1 > 2.5)
    )
    if has_down is not None:
        hd = np.asarray(has_down, dtype=bool)
        return (~hd) | sc
    return sc


def _pass_wp_geom(
    wp: str, r_max: np.ndarray, r_ift: np.ndarray, r_vn: np.ndarray, x_vn: np.ndarray, y_vn: np.ndarray, th: np.ndarray
) -> np.ndarray:
    fin = np.isfinite(r_max) & np.isfinite(r_ift) & np.isfinite(r_vn) & np.isfinite(th)
    if wp == "WP0_95":
        return fin & (r_max < 95.0) & (r_ift < 95.0) & (r_vn < 120.0) & (th < 25.0)
    if wp == "R100":
        return fin & (r_max < 100.0) & (r_ift < 100.0) & (r_vn < 120.0) & (th < 25.0)
    if wp in ("R105", "R105_guard"):
        return fin & (r_max < 105.0) & (r_ift < 105.0) & (r_vn < 120.0) & (th < 25.0)
    if wp == "WP1_box":
        d_in = np.minimum.reduce([x_vn + 140.0, 160.0 - x_vn, y_vn + 196.0, 154.0 - y_vn])
        return fin & np.isfinite(d_in) & (r_max < 210.0) & (r_ift < 180.0) & (r_vn < 280.0) & (d_in >= 65.0) & (th < 45.0)
    if wp == "WP2_circle":
        return fin & (r_max < 210.0) & (r_ift < 95.0) & (r_vn < 110.0) & (th < 45.0)
    raise ValueError(f"Unknown WP: {wp}")


# ---------------------------------------------------------------------------
# 2. Stage EXTRACT (Env A LCG_109 — lazy `import uproot`, ZERO `import ROOT`)
# ---------------------------------------------------------------------------


def _extract_t_mc_fake_reservoir(uproot: Any, mc_root: Path, cap_per_cell: int = 35_000) -> dict[str, np.ndarray]:
    """Stream `s228_mc_merged.root:t_mc_fake` with bounded RAM (< 2 GB) via stratified reservoir."""
    cols = (
        "event_id", "sample_id", "weight_eff", "truth_pz", "truth_q", "pz0", "p0", "p1",
        "charge", "r_max", "r_max_true", "phi", "theta", "f_wall", "chi2_ndf", "n_layers", "ndof", "in_st0", "n_cl0",
    )
    res = {
        (eb, rb): {
            "n_seen": 0, "keys": np.zeros(0, dtype=np.float64),
            "data": {c: np.zeros(0, dtype=np.int64 if c == "event_id" else np.float32) for c in cols},
        }
        for eb in range(2) for rb in range(8)
    }
    rng = np.random.default_rng(22902)
    branches = [
        "sample_id", "entry", "is_lead", "weight", "prescale", "has_down_veto",
        "truth_hit_ratio", "truth_pdg", "truth_pz", "truth_q", "pz0", "p0", "p1",
        "r_max", "theta", "phi", "charge", "n_layers", "ndof", "chi2_ndf", "in_st0", "n_cl0",
        "x_st1", "y_st1", "x_st2", "y_st2", "x_st3", "y_st3", "v20_q", "v21_q", "tim_q", "ps0_q", "ps1_q",
    ]
    n_tot_tight = 0
    with uproot.open(mc_root) as f:
        if "t_mc_fake" not in f:
            return {"has_mc_fake": np.array(0, dtype=np.int8)}
        tree = f["t_mc_fake"]
        avail = [b for b in branches if b in tree.keys()]
        for ch in tree.iterate(avail, step_size="120 MB", library="np"):
            tpz = np.asarray(ch["truth_pz"], dtype=np.float64)
            pz0, p0 = np.asarray(ch["pz0"], dtype=np.float64), np.asarray(ch["p0"], dtype=np.float64)
            nl, ndof = np.asarray(ch["n_layers"], dtype=np.int32), np.asarray(ch["ndof"], dtype=np.float64)
            c2, rm = np.asarray(ch["chi2_ndf"], dtype=np.float64), np.asarray(ch["r_max"], dtype=np.float64)
            sc_ok = _compute_mip_down_scint_mask(
                np.asarray(ch["v20_q"], dtype=np.float64), np.asarray(ch["v21_q"], dtype=np.float64),
                np.asarray(ch["tim_q"], dtype=np.float64), np.asarray(ch["ps0_q"], dtype=np.float64),
                np.asarray(ch["ps1_q"], dtype=np.float64), has_down=np.asarray(ch["has_down_veto"], dtype=bool),
            )
            sel = (
                np.asarray(ch["is_lead"], dtype=bool) & (np.abs(np.asarray(ch["truth_pdg"], dtype=np.int32)) == 13)
                & np.isfinite(ch["truth_hit_ratio"]) & (ch["truth_hit_ratio"] >= 0.7)
                & (nl >= 7) & np.isfinite(ndof) & (ndof >= 9.0) & np.isfinite(c2) & (c2 < 15.0) & sc_ok
                & np.isfinite(tpz) & (np.abs(tpz) >= 25.0) & (np.abs(tpz) <= 2000.0)
                & np.isfinite(pz0) & (pz0 >= 15.0) & np.isfinite(p0) & (p0 >= 15.0)
                & np.isfinite(rm) & (rm >= 0.0) & (rm < R_OUT_MM)
            )
            idx_s = np.flatnonzero(sel)
            if idx_s.size == 0:
                continue
            n_tot_tight += int(idx_s.size)
            r1 = np.hypot(ch["x_st1"][idx_s], ch["y_st1"][idx_s])
            r2 = np.hypot(ch["x_st2"][idx_s], ch["y_st2"][idx_s])
            r3 = np.hypot(ch["x_st3"][idx_s], ch["y_st3"][idx_s])
            r_st = np.fmax(np.fmax(r1, r2), r3)
            r_true = np.where(np.isfinite(r_st), r_st, rm[idx_s])
            f_wall = estimate_f_wall_from_stations(r1, r2, r3)
            eb_a = np.where(np.abs(tpz[idx_s]) < 100.0, 0, 1)
            rb_a = np.clip(np.searchsorted(KERNEL_R_EDGES, r_true, side="right") - 1, 0, 7)
            w_eff = np.asarray(ch["weight"][idx_s], dtype=np.float64) * np.asarray(ch["prescale"][idx_s], dtype=np.float64)
            w_eff = np.where(np.isfinite(w_eff) & (w_eff > 0.0), w_eff, 1.0)
            p1_a = np.asarray(ch["p1"][idx_s], dtype=np.float64) if "p1" in ch else np.full(idx_s.size, np.nan)

            for eb in range(2):
                for rb in range(8):
                    loc = np.flatnonzero((eb_a == eb) & (rb_a == rb))
                    if loc.size == 0:
                        continue
                    slot = res[(eb, rb)]
                    slot["n_seen"] += int(loc.size)
                    rk = rng.random(loc.size)
                    old_k = slot["keys"]
                    if old_k.size >= cap_per_cell:
                        pass_k = rk < float(np.max(old_k))
                        if not np.any(pass_k):
                            continue
                        loc, rk = loc[pass_k], rk[pass_k]
                    gi = idx_s[loc]
                    nv = {
                        "event_id": np.asarray(ch["entry"][gi], dtype=np.int64),
                        "sample_id": np.asarray(ch["sample_id"][gi], dtype=np.float32),
                        "weight_eff": w_eff[loc].astype(np.float32), "truth_pz": tpz[gi].astype(np.float32),
                        "truth_q": np.asarray(ch["truth_q"][gi], dtype=np.float32), "pz0": pz0[gi].astype(np.float32),
                        "p0": p0[gi].astype(np.float32), "p1": p1_a[loc].astype(np.float32),
                        "charge": np.asarray(ch["charge"][gi], dtype=np.float32), "r_max": rm[gi].astype(np.float32),
                        "r_max_true": r_true[loc].astype(np.float32), "phi": np.asarray(ch["phi"][gi], dtype=np.float32),
                        "theta": np.asarray(ch["theta"][gi], dtype=np.float32), "f_wall": f_wall[loc].astype(np.float32),
                        "chi2_ndf": c2[gi].astype(np.float32), "n_layers": nl[gi].astype(np.float32),
                        "ndof": ndof[gi].astype(np.float32), "in_st0": np.asarray(ch["in_st0"][gi], dtype=np.float32),
                        "n_cl0": np.asarray(ch["n_cl0"][gi], dtype=np.float32),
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
    for slot in res.values():
        nk = int(slot["keys"].size)
        if nk > 0 and int(slot["n_seen"]) > nk:
            slot["data"]["weight_eff"] = slot["data"]["weight_eff"] * np.float32(float(slot["n_seen"]) / float(nk))
    for c in cols:
        dt = np.int64 if c == "event_id" else np.float32
        parts = [res[(eb, rb)]["data"][c] for eb in range(2) for rb in range(8) if res[(eb, rb)]["keys"].size > 0]
        out[f"mcf__{c}"] = np.concatenate(parts).astype(dt) if parts else np.zeros(0, dtype=dt)
    return out


def stage_extract(args: argparse.Namespace) -> dict[str, Any]:
    """Env A ROOT->NPZ extraction using lazy `uproot` ONLY (ZERO `import ROOT`)."""
    import uproot  # Strictly lazy import inside Env A extract stage!

    t0 = time.perf_counter()
    cdir = Path(args.cache_dir)
    mc_root = Path(args.mc_root) if args.mc_root else (cdir / "s228_mc_merged.root")
    p1_root = Path(args.p1_root) if args.p1_root else (cdir / "s229_p1_5way_merged.root")
    pilot_root = Path(args.pilot_root) if args.pilot_root else (cdir / "s229_mfis_pilot_merged.root")
    d2224_root = Path(args.data2224_root) if args.data2224_root else (cdir / "s228_data2224_merged.root")
    staged_npz = Path(args.staged_npz) if args.staged_npz else (cdir / "s229_wp2_staged.npz")

    if args.require_full:
        missing = [str(p) for p in (mc_root, d2224_root, p1_root, pilot_root) if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"--require-full set, missing required ROOT inputs: {missing}")

    out: dict[str, Any] = {"schema_version": np.array(SCHEMA_VERSION, dtype=np.int32)}
    out.update(_extract_t_mc_fake_reservoir(uproot, mc_root) if mc_root.is_file() else {"has_mc_fake": np.array(0, dtype=np.int8)})

    # 2. Optional `s229_p1_5way`
    out["has_p1_5way"] = np.array(0, dtype=np.int8)
    if p1_root.is_file():
        with uproot.open(p1_root) as f:
            if "s229_p1_5way" in f and int(f["s229_p1_5way"].num_entries) > 0:
                t1 = f["s229_p1_5way"]
                b1 = [
                    "run", "event_id", "segment", "tier_id", "e_band", "truth_pdg", "truth_is_fiducial",
                    "has_truth_st", "vn_status", "n_clusters0", "n_clusters1", "n_clusters2", "n_clusters3",
                    "truth_p_gev", "truth_px_gev", "truth_py_gev", "truth_pz_gev", "truth_e_gev",
                    "truth_vx_mm", "truth_vy_mm", "truth_vz_mm", "truth_r_max_s123", "truth_r_max_wall",
                    "q0_raw", "q1_raw", "v20_q", "v21_q", "tim_q_match", "ps0_q", "ps1_q",
                ]
                b1 += [f"truth_st{k}_{ax}" for k in range(4) for ax in ("x", "y", "z", "px", "py", "pz")]
                b1 += [f"seg{k}_{ax}" for k in range(4) for ax in ("n", "x", "y", "z", "tx", "ty", "chi2_ndf")]
                b1 += [
                    f"{pr}_{c}" for c in P1_CONFIGS for pr in (
                        "longTracks", "has_lead", "charge", "n_meas", "n_layers", "n_holes_proxy",
                        "in_st0", "n_s0_sides", "t_pdg", "prop_err", "is_fwd",
                        "p0", "px0", "py0", "pz0", "x0", "y0", "z0", "p1", "px1", "py1", "pz1", "x1", "y1", "z1",
                        "chi2", "ndof", "chi2_ndf", "r_max", "x_ift", "y_ift", "r_ift", "x_vn", "y_vn", "r_vn", "thr",
                    )
                ]
                for k, v in t1.arrays([c for c in b1 if c in t1.keys()], library="np").items():
                    out[f"p1__{k}"] = np.asarray(v)
                out["has_p1_5way"] = np.array(1, dtype=np.int8)
                out["n_p1_entries"] = np.array(int(t1.num_entries), dtype=np.int64)

    # 3. Optional `s229_pilot` (incl. all 8 additive R2 4ST branches: ndof_4st, x/y_vn/ift_4st, px1/py1/pz1_4st)
    out["has_p2_pilot"] = np.array(0, dtype=np.int8)
    if pilot_root.is_file():
        with uproot.open(pilot_root) as f:
            if "s229_pilot" in f and int(f["s229_pilot"].num_entries) > 0:
                t2 = f["s229_pilot"]
                b2 = [
                    "run", "event_id", "stratum_id", "is_calonu_geom", "is_canary", "e_band", "truth_pdg",
                    "has_truth_st", "longTracks", "has_lead_track", "charge", "n_meas", "n_layers",
                    "in_station0", "n_hits_st0", "n_clusters0", "longTracks_4st", "has_lead_4st",
                    "charge_4st", "n_meas_4st", "n_layers_4st", "in_st0_4st", "n_s0_sides_4st", "ndof_4st",
                    "log_q_mfis_slope", "truth_e_gev", "truth_px_gev", "truth_py_gev", "truth_pz_gev",
                    "truth_vx_mm", "truth_vy_mm", "truth_tx", "truth_ty", "truth_sx", "truth_sy",
                    "truth_st0_x", "truth_st0_y", "truth_st1_x", "truth_st1_y", "truth_st2_x", "truth_st2_y",
                    "truth_st3_x", "truth_st3_y", "truth_r_max_wall", "truth_r_max_s123", "truth_hit_ratio",
                    "p0_gev", "pz0_gev", "px0_gev", "py0_gev", "p1_gev", "pz1_gev", "px1_gev", "py1_gev",
                    "ndof", "chi2_ndf", "theta_mrad", "phi_rad", "r_max", "r_ift", "x_ift", "y_ift",
                    "r_vn", "x_vn", "y_vn", "q0_raw", "q1_raw", "v20_q", "v21_q", "tim_q_match", "ps0_q", "ps1_q",
                    "p0_4st", "pz0_4st", "px0_4st", "py0_4st", "px1_4st", "py1_4st", "pz1_4st",
                    "chi2_ndf_4st", "r_max_4st", "r_ift_4st", "r_vn_4st", "thr_4st",
                    "x_ift_4st", "y_ift_4st", "x_vn_4st", "y_vn_4st",
                ] + [f"seg{k}_{ax}" for k in range(4) for ax in ("x", "y", "tx", "ty")]
                a2 = t2.arrays([c for c in b2 if c in t2.keys()], library="np")
                keep = (np.asarray(a2["is_canary"], dtype=np.int32) == 0) if "is_canary" in a2 else np.ones(int(t2.num_entries), dtype=bool)
                for k, v in a2.items():
                    out[f"p2__{k}"] = np.asarray(v)[keep]
                out["has_p2_pilot"] = np.array(1 if np.any(keep) else 0, dtype=np.int8)
                out["n_p2_entries"] = np.array(int(np.count_nonzero(keep)), dtype=np.int64)

    # 4. Optional `s228_data2224_merged.root:vr1/h_vr1_*`
    out["has_data2224_vr1"] = np.array(0, dtype=np.int8)
    if d2224_root.is_file():
        with uproot.open(d2224_root) as f:
            rm_c = np.zeros((3, 2, 2, 220), dtype=np.float64)
            rp_c = np.zeros((3, 2, 2, 20, 36), dtype=np.float64)
            ok = False
            for ei, (et, en) in enumerate((("2223", "2022_2023"), ("24nocn", "2024_noCaloNu"), ("24cn", "2024_CaloNu"))):
                for si, sl in enumerate(("lt1", "tight")):
                    for vi, vl in enumerate(("quiet_vn", "all")):
                        k1 = f"vr1/h_vr1_rmax_{et}_{sl}_{vl}" if f"vr1/h_vr1_rmax_{et}_{sl}_{vl}" in f else f"vr1/h_vr1_rmax_{en}_{sl}_{vl}"
                        k2 = f"vr1/h_vr1_rphi_{et}_{sl}_{vl}" if f"vr1/h_vr1_rphi_{et}_{sl}_{vl}" in f else f"vr1/h_vr1_rphi_{en}_{sl}_{vl}"
                        if k1 in f:
                            rm_c[ei, si, vi] = np.asarray(f[k1].values(flow=False), dtype=np.float64)
                            ok = True
                        if k2 in f:
                            rp_c[ei, si, vi] = np.asarray(f[k2].values(flow=False), dtype=np.float64)
            if ok:
                out["has_data2224_vr1"] = np.array(1, dtype=np.int8)
                out["data2224_vr1_rmax"], out["data2224_vr1_rphi"] = rm_c, rp_c

    if args.require_full:
        empty = [k for k in ("has_mc_fake", "has_data2224_vr1", "has_p1_5way", "has_p2_pilot") if int(out[k]) != 1]
        if empty:
            raise RuntimeError(f"--require-full set, but extracted empty/missing inputs: {empty}")

    staged_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(staged_npz, **out)
    info = {
        "staged_npz": str(staged_npz), "wall_s": round(time.perf_counter() - t0, 3),
        "has_mc_fake": int(out["has_mc_fake"]), "has_p1_5way": int(out["has_p1_5way"]),
        "has_p2_pilot": int(out["has_p2_pilot"]), "has_data2224_vr1": int(out["has_data2224_vr1"]),
    }
    print(f"[s229_wp2 extract] {json.dumps(info)}")
    return info


# ---------------------------------------------------------------------------
# 3. P0-1: 2-Component Signed-Curvature Kernel + dtheta_S1 Fit & Validation
# ---------------------------------------------------------------------------


def _nll_2comp_kappa(theta: np.ndarray, k_rec: np.ndarray, k_true: np.ndarray, w: np.ndarray) -> float:
    a_eff, log_sc, logit_wk, a_kink, log_sk, log_nu = theta
    sc = math.exp(float(np.clip(log_sc, -10.0, -1.5)))
    sk = max(math.exp(float(np.clip(log_sk, -9.0, -0.7))), 1.25 * sc)
    wk = 1.0 / (1.0 + math.exp(-float(np.clip(logit_wk, -7.0, 3.0))))
    nu = 2.1 + math.exp(float(np.clip(log_nu, -4.0, 3.5)))
    z1 = (k_rec - a_eff * k_true) / sc
    z2 = (k_rec - a_kink * k_true) / sk
    log_p1 = -0.5 * z1 * z1 - math.log(sc) - 0.9189385332046727
    log_c_t = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi) - math.log(sk)
    log_p2 = log_c_t - 0.5 * (nu + 1.0) * np.log1p((z2 * z2) / nu)
    la, lb = math.log(max(1.0 - wk, 1.0e-12)) + log_p1, math.log(max(wk, 1.0e-12)) + log_p2
    m = np.maximum(la, lb)
    val = -float(np.sum(w * (m + np.log(np.exp(la - m) + np.exp(lb - m)))))
    return val if math.isfinite(val) else 1.0e30


def _fit_2comp_kappa_bin(
    k_rec: np.ndarray, k_true: np.ndarray, w: np.ndarray, f_wall: np.ndarray
) -> tuple[np.ndarray, str]:
    ok = np.isfinite(k_rec) & np.isfinite(k_true) & np.isfinite(w) & (w > 0.0) & (np.abs(k_true) > 1.0e-6)
    kr, kt, wt = k_rec[ok], k_true[ok], w[ok]
    fw_mean = float(np.average(np.clip(f_wall[ok], 0.0, 1.0), weights=wt)) if kr.size > 0 else 0.0
    de_wall = float(fw_mean * DE_WALL_FULL_GEV)
    if kr.size < 25:
        a_fb = max(0.25, 1.0 - fw_mean)
        return np.array([a_fb, 0.0025, 0.06, 0.70 * a_fb, 0.015, 4.0, fw_mean, de_wall], dtype=np.float64), "fallback_sparse"
    w_n = wt / float(np.mean(wt))
    if kr.size > 25_000:
        step = max(1, kr.size // 25_000)
        kr, kt, w_n = kr[::step], kt[::step], w_n[::step]
    med_a = float(np.clip(np.median(kr / kt), 0.15, 1.25))
    resid = kr - med_a * kt
    iqr_s = float(np.clip((np.percentile(resid, 75) - np.percentile(resid, 25)) / 1.349, 2.0e-4, 0.04))
    p95_s = float(np.clip(np.percentile(np.abs(resid), 95) / 1.96, 2.0 * iqr_s, 0.12))
    x0 = np.array([med_a, math.log(iqr_s), math.log(0.08 / 0.92), 0.85 * med_a, math.log(p95_s), math.log(2.5)], dtype=np.float64)
    bounds = [(0.10, 1.35), (math.log(1.0e-4), math.log(0.08)), (-5.3, 0.62), (-0.50, 1.30), (math.log(5.0e-4), math.log(0.25)), (-3.5, 3.33)]
    res = scipy_minimize(_nll_2comp_kappa, x0, args=(kr, kt, w_n), method="L-BFGS-B", bounds=bounds, options={"maxiter": 180})
    p = res.x if np.all(np.isfinite(res.x)) else x0
    sc = float(np.clip(math.exp(p[1]), 1.0e-4, 0.08))
    return np.array([
        float(np.clip(p[0], 0.10, 1.35)), sc,
        float(np.clip(1.0 / (1.0 + math.exp(-p[2])), 0.005, 0.65)),
        float(np.clip(p[3], -0.50, 1.30)),
        float(np.clip(max(math.exp(p[4]), 1.25 * sc), 5.0e-4, 0.25)),
        float(np.clip(2.1 + math.exp(p[5]), 2.13, 30.0)), fw_mean, de_wall,
    ], dtype=np.float64), ("ok" if bool(res.success) else "ok_maxiter")


def _nll_2comp_dtheta(theta: np.ndarray, dth: np.ndarray, w: np.ndarray) -> float:
    log_sc, log_st, logit_wt, log_nu = theta
    sc = math.exp(float(np.clip(log_sc, -10.5, -2.5)))
    st = max(math.exp(float(np.clip(log_st, -9.0, -1.0))), 1.5 * sc)
    wt = 1.0 / (1.0 + math.exp(-float(np.clip(logit_wt, -7.0, 2.0))))
    nu = 2.1 + math.exp(float(np.clip(log_nu, -4.0, 3.5)))
    log_p1 = -0.5 * (dth / sc) ** 2 - math.log(sc) - 0.9189385332046727
    log_c_t = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi) - math.log(st)
    log_p2 = log_c_t - 0.5 * (nu + 1.0) * np.log1p(((dth / st) ** 2) / nu)
    la, lb = math.log(max(1.0 - wt, 1.0e-12)) + log_p1, math.log(max(wt, 1.0e-12)) + log_p2
    m = np.maximum(la, lb)
    val = -float(np.sum(w * (m + np.log(np.exp(la - m) + np.exp(lb - m)))))
    return val if math.isfinite(val) else 1.0e30


def _fit_2comp_dtheta_bin(dth: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, str]:
    ok = np.isfinite(dth) & (np.abs(dth) < 0.35) & np.isfinite(w) & (w > 0.0)
    dt, wt = dth[ok], w[ok]
    if dt.size < 25:
        return np.array([0.0012, 0.0060, 0.08, 4.0], dtype=np.float64), "fallback_sparse"
    w_n = wt / float(np.mean(wt))
    if dt.size > 25_000:
        step = max(1, dt.size // 25_000)
        dt, w_n = dt[::step], w_n[::step]
    iqr_s = float(np.clip((np.percentile(dt, 75) - np.percentile(dt, 25)) / 1.349, 8.0e-5, 0.03))
    p95_s = float(np.clip(np.percentile(np.abs(dt), 95) / 1.96, 2.0 * iqr_s, 0.12))
    x0 = np.array([math.log(iqr_s), math.log(p95_s), math.log(0.08 / 0.92), math.log(2.5)], dtype=np.float64)
    bounds = [(math.log(5.0e-5), math.log(0.05)), (math.log(2.0e-4), math.log(0.25)), (-5.3, 0.41), (-3.5, 3.33)]
    res = scipy_minimize(_nll_2comp_dtheta, x0, args=(dt, w_n), method="L-BFGS-B", bounds=bounds, options={"maxiter": 140})
    p = res.x if np.all(np.isfinite(res.x)) else x0
    sc = float(np.clip(math.exp(p[0]), 5.0e-5, 0.05))
    return np.array([
        sc, float(np.clip(max(math.exp(p[1]), 1.5 * sc), 2.0e-4, 0.25)),
        float(np.clip(1.0 / (1.0 + math.exp(-p[2])), 0.005, 0.60)),
        float(np.clip(2.1 + math.exp(p[3]), 2.13, 30.0)),
    ], dtype=np.float64), ("ok" if bool(res.success) else "ok_maxiter")


def _kernel_cdf(k_eval: np.ndarray, k_true: np.ndarray, p: np.ndarray, dk: np.ndarray | float = 0.0) -> np.ndarray:
    return (1.0 - float(p[2])) * scipy_norm.cdf((k_eval - float(p[0]) * k_true - dk) / float(p[1])) + float(p[2]) * scipy_t.cdf((k_eval - float(p[3]) * k_true - dk) / float(p[4]), df=float(p[5]))


def _kernel_pdf(k_eval: np.ndarray, k_true: np.ndarray, p: np.ndarray, dk: np.ndarray | float = 0.0) -> np.ndarray:
    return (1.0 - float(p[2])) * scipy_norm.pdf(k_eval, loc=float(p[0]) * k_true + dk, scale=float(p[1])) + float(p[2]) * scipy_t.pdf(k_eval, df=float(p[5]), loc=float(p[3]) * k_true + dk, scale=float(p[4]))


def _kernel_feedup_prob(k_true: np.ndarray, cos_th: np.ndarray, p: np.ndarray, dk: np.ndarray | float = 0.0) -> np.ndarray:
    kc = np.clip(cos_th, 0.5, 1.0) / 100.0
    return np.clip(_kernel_cdf(kc, k_true, p, dk=dk) - _kernel_cdf(-kc, k_true, p, dk=dk), 0.0, 1.0)


def _kernel_qflip_prob(k_true: np.ndarray, p: np.ndarray, dk: np.ndarray | float = 0.0) -> np.ndarray:
    c0 = _kernel_cdf(np.zeros_like(k_true), k_true, p, dk=dk)
    return np.where(k_true > 0.0, c0, 1.0 - c0)


def _collect_p0_mc_pools(st: Mapping[str, np.ndarray]) -> dict[str, dict[str, np.ndarray]]:
    """Build combined tight high-purity muon pools for `3st` and `4st` kernel fitting."""
    pools: dict[str, list[dict[str, np.ndarray]]] = {"3st": [], "4st": []}
    keys_all = ("src", "event_id", "w", "e_true", "k_true", "k_rec", "pz_rec", "r_true", "r_yoke", "r_rec", "phi", "cos_th", "f_wall", "dth_s1", "q_dthy_d12", "q_dthy_d0")

    # Source 1: `t_mc_fake` (3ST only)
    if int(st.get("has_mc_fake", 0)) == 1 and "mcf__p0" in st and st["mcf__p0"].size > 0:
        n = int(st["mcf__p0"].size)
        tpz = np.asarray(st["mcf__truth_pz"], dtype=np.float64)
        th_r = np.asarray(st["mcf__theta"], dtype=np.float64) * 1.0e-3
        e_t = np.abs(tpz) / np.maximum(np.cos(th_r), 0.5)
        tq = np.asarray(st["mcf__truth_q"], dtype=np.float64)
        tq = np.where(np.abs(tq) > 0.5, np.sign(tq), np.where(tpz >= 0.0, 1.0, -1.0))
        fw = np.asarray(st["mcf__f_wall"], dtype=np.float64)
        rt = np.asarray(st["mcf__r_max_true"], dtype=np.float64)
        pools["3st"].append({
            "src": np.zeros(n, dtype=np.int8), "event_id": np.asarray(st["mcf__event_id"], dtype=np.int64),
            "w": np.asarray(st["mcf__weight_eff"], dtype=np.float64), "e_true": e_t,
            "k_true": tq / np.maximum(e_t - fw * DE_WALL_FULL_GEV, 0.5 * e_t),
            "k_rec": np.asarray(st["mcf__charge"], dtype=np.float64) / np.maximum(np.asarray(st["mcf__p0"], dtype=np.float64), 0.5),
            "pz_rec": np.asarray(st["mcf__pz0"], dtype=np.float64), "r_true": rt, "r_yoke": rt,
            "r_rec": np.asarray(st["mcf__r_max"], dtype=np.float64), "phi": np.asarray(st["mcf__phi"], dtype=np.float64),
            "cos_th": np.cos(th_r), "f_wall": fw, "dth_s1": np.full(n, np.nan),
            "q_dthy_d12": np.full(n, np.nan), "q_dthy_d0": np.full(n, np.nan),
        })

    # Source 2: `s229_p1_5way` (`3r16` for 3ST, `4r16` for 4ST)
    if int(st.get("has_p1_5way", 0)) == 1 and "p1__truth_e_gev" in st:
        tq_a = _pdg_to_muon_charge(st["p1__truth_pdg"]).astype(np.float64)
        te_a = np.asarray(st["p1__truth_e_gev"], dtype=np.float64)
        tpz = np.asarray(st["p1__truth_pz_gev"], dtype=np.float64)
        r0, r1 = np.hypot(st["p1__truth_st0_x"], st["p1__truth_st0_y"]), np.hypot(st["p1__truth_st1_x"], st["p1__truth_st1_y"])
        r2, r3 = np.hypot(st["p1__truth_st2_x"], st["p1__truth_st2_y"]), np.hypot(st["p1__truth_st3_x"], st["p1__truth_st3_y"])
        rt_a = np.asarray(st["p1__truth_r_max_s123"], dtype=np.float64)
        ph_a = np.arctan2(st["p1__truth_st1_y"], st["p1__truth_st1_x"])
        sc_ok = _compute_mip_down_scint_mask(st["p1__v20_q"], st["p1__v21_q"], st["p1__tim_q_match"], st["p1__ps0_q"], st["p1__ps1_q"])
        st1_pz = np.asarray(st["p1__truth_st1_pz"], dtype=np.float64)
        ty_t = np.where(np.isfinite(st1_pz) & (st1_pz > 1.0), st["p1__truth_st1_py"] / np.where(st1_pz > 1.0, st1_pz, 1.0), st["p1__truth_py_gev"] / np.maximum(tpz, 1.0))
        cth_a = np.clip(tpz / np.maximum(np.asarray(st["p1__truth_p_gev"], dtype=np.float64), 1.0), 0.5, 1.0)
        for kp, cfg, use_r0 in (("3st", "3r16", False), ("4st", "4r16", True)):
            if f"p1__p0_{cfg}" not in st:
                continue
            p0, pz0, py0 = [np.asarray(st[f"p1__{k}_{cfg}"], dtype=np.float64) for k in ("p0", "pz0", "py0")]
            pz1, py1, qr = [np.asarray(st[f"p1__{k}_{cfg}"], dtype=np.float64) for k in ("pz1", "py1", "charge")]
            yi, yv = np.asarray(st[f"p1__y_ift_{cfg}"], dtype=np.float64), np.asarray(st[f"p1__y_vn_{cfg}"], dtype=np.float64)
            sel = (
                (np.asarray(st[f"p1__has_lead_{cfg}"], dtype=np.int32) != 0) & (np.abs(tq_a) > 0.5) & sc_ok
                & np.isfinite(st[f"p1__thr_{cfg}"]) & (st[f"p1__thr_{cfg}"] >= 0.7)
                & (np.asarray(st[f"p1__n_layers_{cfg}"], dtype=np.int32) >= 7)
                & np.isfinite(st[f"p1__ndof_{cfg}"]) & (st[f"p1__ndof_{cfg}"] >= 9.0)
                & np.isfinite(st[f"p1__chi2_ndf_{cfg}"]) & (st[f"p1__chi2_ndf_{cfg}"] < 15.0)
                & np.isfinite(p0) & (p0 > 5.0) & np.isfinite(pz0) & (pz0 > 5.0)
                & np.isfinite(te_a) & (te_a >= 25.0) & (te_a <= 2000.0) & np.isfinite(rt_a) & (rt_a >= 0.0) & (rt_a < R_OUT_MM)
            )
            if np.any(sel):
                fw = estimate_f_wall_from_stations(r1[sel], r2[sel], r3[sel], r0=r0[sel] if use_r0 else None)
                ns = int(np.count_nonzero(sel))
                r_yoke = np.fmax(rt_a[sel], r0[sel]) if use_r0 else rt_a[sel]
                qd12 = qr[sel] * _safe_slope_diff(py1[sel], pz1[sel], py0[sel], pz0[sel])
                qd0 = np.where(np.isfinite(yi[sel]) & np.isfinite(yv[sel]), qr[sel] * (py0[sel] / pz0[sel] - (yi[sel] - yv[sel]) / L_ARM_VN_IFT_MM), np.nan)
                pools[kp].append({
                    "src": np.ones(ns, dtype=np.int8), "event_id": np.asarray(st["p1__event_id"][sel], dtype=np.int64),
                    "w": np.ones(ns, dtype=np.float64), "e_true": te_a[sel],
                    "k_true": tq_a[sel] / np.maximum(te_a[sel] - fw * DE_WALL_FULL_GEV, 0.5 * te_a[sel]),
                    "k_rec": qr[sel] / p0[sel], "pz_rec": pz0[sel], "r_true": rt_a[sel], "r_yoke": r_yoke,
                    "r_rec": np.asarray(st[f"p1__r_max_{cfg}"][sel], dtype=np.float64), "phi": ph_a[sel],
                    "cos_th": cth_a[sel], "f_wall": fw, "dth_s1": (py0[sel] / pz0[sel]) - ty_t[sel],
                    "q_dthy_d12": qd12, "q_dthy_d0": qd0,
                })

    # Source 3: `s229_pilot` (3ST + 4ST)
    if int(st.get("has_p2_pilot", 0)) == 1 and "p2__truth_e_gev" in st:
        tq_a = _pdg_to_muon_charge(st["p2__truth_pdg"]).astype(np.float64)
        te_a = np.asarray(st["p2__truth_e_gev"], dtype=np.float64)
        r0, r1 = np.hypot(st["p2__truth_st0_x"], st["p2__truth_st0_y"]), np.hypot(st["p2__truth_st1_x"], st["p2__truth_st1_y"])
        r2, r3 = np.hypot(st["p2__truth_st2_x"], st["p2__truth_st2_y"]), np.hypot(st["p2__truth_st3_x"], st["p2__truth_st3_y"])
        rt_a = np.asarray(st["p2__truth_r_max_s123"], dtype=np.float64)
        ph_a, ty_t = np.arctan2(st["p2__truth_st1_y"], st["p2__truth_st1_x"]), np.asarray(st["p2__truth_sy"], dtype=np.float64)
        cth_a = np.clip(np.asarray(st["p2__truth_pz_gev"], dtype=np.float64) / np.maximum(te_a, 1.0), 0.5, 1.0)
        sc_ok = _compute_mip_down_scint_mask(st["p2__v20_q"], st["p2__v21_q"], st["p2__tim_q_match"], st["p2__ps0_q"], st["p2__ps1_q"])
        specs_p2 = [
            ("3st", False, "p2__has_lead_track", "p2__truth_hit_ratio", "p2__n_layers", "p2__ndof", "p2__chi2_ndf",
             "p2__p0_gev", "p2__pz0_gev", "p2__py0_gev", "p2__pz1_gev", "p2__py1_gev", "p2__charge", "p2__r_max", "p2__y_ift", "p2__y_vn"),
        ]
        if "p2__has_lead_4st" in st:
            specs_p2.append(
                ("4st", True, "p2__has_lead_4st", "p2__thr_4st", "p2__n_layers_4st", "p2__ndof_4st", "p2__chi2_ndf_4st",
                 "p2__p0_4st", "p2__pz0_4st", "p2__py0_4st", "p2__pz1_4st", "p2__py1_4st", "p2__charge_4st", "p2__r_max_4st", "p2__y_ift_4st", "p2__y_vn_4st")
            )
        for kp, use_r0, khl, kthr, knl, knd, kc2, kp0, kpz0, kpy0, kpz1, kpy1, kq, krm, kyi, kyv in specs_p2:
            nd_arr = np.asarray(st[knd], dtype=np.float64) if knd in st else (np.asarray(st["p2__n_meas_4st"], dtype=np.float64) - 5.0)
            p0, pz0, py0 = np.asarray(st[kp0], dtype=np.float64), np.asarray(st[kpz0], dtype=np.float64), np.asarray(st[kpy0], dtype=np.float64)
            qr = np.asarray(st[kq], dtype=np.float64)
            sel = (
                (np.asarray(st[khl], dtype=np.int32) != 0) & (np.abs(tq_a) > 0.5) & sc_ok
                & np.isfinite(st[kthr]) & (st[kthr] >= 0.7) & (np.asarray(st[knl], dtype=np.int32) >= 7)
                & np.isfinite(nd_arr) & (nd_arr >= 9.0) & np.isfinite(st[kc2]) & (st[kc2] < 15.0)
                & np.isfinite(p0) & (p0 > 5.0) & np.isfinite(pz0) & (pz0 > 5.0)
                & np.isfinite(te_a) & (te_a >= 25.0) & (te_a <= 2000.0) & np.isfinite(rt_a) & (rt_a >= 0.0) & (rt_a < R_OUT_MM)
            )
            if np.any(sel):
                fw = estimate_f_wall_from_stations(r1[sel], r2[sel], r3[sel], r0=r0[sel] if use_r0 else None)
                ns = int(np.count_nonzero(sel))
                r_yoke = np.fmax(rt_a[sel], r0[sel]) if use_r0 else rt_a[sel]
                qd12 = (qr[sel] * _safe_slope_diff(st[kpy1][sel], st[kpz1][sel], py0[sel], pz0[sel])) if (kpz1 in st and kpy1 in st) else np.full(ns, np.nan)
                if kyi in st and kyv in st:
                    yis, yvs = np.asarray(st[kyi][sel], dtype=np.float64), np.asarray(st[kyv][sel], dtype=np.float64)
                    qd0 = np.where(np.isfinite(yis) & np.isfinite(yvs), qr[sel] * (py0[sel] / pz0[sel] - (yis - yvs) / L_ARM_VN_IFT_MM), np.nan)
                else:
                    qd0 = np.full(ns, np.nan)
                pools[kp].append({
                    "src": np.full(ns, 2, dtype=np.int8), "event_id": np.asarray(st["p2__event_id"][sel], dtype=np.int64),
                    "w": np.ones(ns, dtype=np.float64), "e_true": te_a[sel],
                    "k_true": tq_a[sel] / np.maximum(te_a[sel] - fw * DE_WALL_FULL_GEV, 0.5 * te_a[sel]),
                    "k_rec": qr[sel] / p0[sel], "pz_rec": pz0[sel], "r_true": rt_a[sel], "r_yoke": r_yoke,
                    "r_rec": np.asarray(st[krm][sel], dtype=np.float64), "phi": ph_a[sel],
                    "cos_th": cth_a[sel], "f_wall": fw, "dth_s1": (py0[sel] / pz0[sel]) - ty_t[sel],
                    "q_dthy_d12": qd12, "q_dthy_d0": qd0,
                })

    return {
        cfg: ({k: np.concatenate([p[k] for p in pools[cfg]]) for k in keys_all}
              if pools[cfg] else {k: np.zeros(0, dtype=np.float64) for k in keys_all})
        for cfg in ("3st", "4st")
    }


def run_p0_kernel_fit(
    st: Mapping[str, np.ndarray], pools: Mapping[str, Mapping[str, np.ndarray]], cache_dir: Path, out_p0: Path
) -> dict[str, Any]:
    """Fit 2-component kappa & dtheta_S1 kernels, validate on held-out 20% split, export `.npz`."""
    params = {"3st": np.zeros((2, 8, 8), dtype=np.float64), "4st": np.zeros((2, 8, 8), dtype=np.float64)}
    dth_p = {"3st": np.zeros((2, 8, 4), dtype=np.float64), "4st": np.zeros((2, 8, 4), dtype=np.float64)}
    n_tr = {"3st": np.zeros((2, 8), dtype=np.int64), "4st": np.zeros((2, 8), dtype=np.int64)}
    n_va = {"3st": np.zeros((2, 8), dtype=np.int64), "4st": np.zeros((2, 8), dtype=np.int64)}
    st_code = {"3st": np.zeros((2, 8), dtype=np.int8), "4st": np.zeros((2, 8), dtype=np.int8)}
    st_lbls: dict[tuple[str, int, int], tuple[str, str]] = {}
    tsv_rows: list[dict[str, Any]] = []
    val_summary: dict[str, Any] = {}

    for cfg in ("3st", "4st"):
        pool = pools[cfg]
        if int(pool["k_rec"].size) == 0 and cfg == "4st" and int(pools["3st"]["k_rec"].size) > 0:
            params["4st"][...], dth_p["4st"][...], st_code["4st"][...] = params["3st"], dth_p["3st"], 2
            for eb in range(2):
                for rb in range(8):
                    st_lbls[("4st", eb, rb)] = ("copied_from_3st", "copied_from_3st")
        else:
            is_val = (np.abs(np.asarray(pool["event_id"], dtype=np.int64)) % 5) == 0
            is_tr = ~is_val
            eb_a = np.where(pool["e_true"] < 100.0, 0, 1)
            rb_a = np.clip(np.searchsorted(KERNEL_R_EDGES, pool["r_true"], side="right") - 1, 0, 7)
            for eb in range(2):
                for rb in range(8):
                    m_tr = is_tr & (eb_a == eb) & (rb_a == rb)
                    n_tr[cfg][eb, rb] = int(np.count_nonzero(m_tr))
                    n_va[cfg][eb, rb] = int(np.count_nonzero(is_val & (eb_a == eb) & (rb_a == rb)))
                    pv, s1 = _fit_2comp_kappa_bin(pool["k_rec"][m_tr], pool["k_true"][m_tr], pool["w"][m_tr], pool["f_wall"][m_tr])
                    dv, s2 = _fit_2comp_dtheta_bin(pool["dth_s1"][m_tr], pool["w"][m_tr])
                    params[cfg][eb, rb], dth_p[cfg][eb, rb] = pv, dv
                    st_code[cfg][eb, rb] = 1 if s1 == "fallback_sparse" else 0
                    st_lbls[(cfg, eb, rb)] = (s1, s2)
                # Borrow nearest populated bin for sparse cells BEFORE TSV & validation so TSV == NPZ!
                good = [rb for rb in range(8) if st_code[cfg][eb, rb] == 0]
                if good:
                    for rb in range(8):
                        if st_code[cfg][eb, rb] == 1:
                            nb = min(good, key=lambda g: abs(g - rb))
                            params[cfg][eb, rb, :6] = params[cfg][eb, nb, :6]
                            # Keep f_wall=0 for bore bins rb <= 2 (r_hi <= 100 mm)
                            if rb >= 3 and params[cfg][eb, rb, 6] == 0.0:
                                params[cfg][eb, rb, 6:8] = params[cfg][eb, nb, 6:8]
                            dth_p[cfg][eb, rb] = dth_p[cfg][eb, nb]

        is_val = (np.abs(np.asarray(pool["event_id"], dtype=np.int64)) % 5) == 0 if pool["k_rec"].size > 0 else np.zeros(0, dtype=bool)
        eb_a = np.where(pool["e_true"] < 100.0, 0, 1) if pool["k_rec"].size > 0 else np.zeros(0, dtype=np.int64)
        rb_a = np.clip(np.searchsorted(KERNEL_R_EDGES, pool["r_true"], side="right") - 1, 0, 7) if pool["k_rec"].size > 0 else np.zeros(0, dtype=np.int64)
        for eb in range(2):
            eb_lbl = "BandL_25_100" if eb == 0 else "BandH_100_2000"
            for rb in range(8):
                pv, dv = params[cfg][eb, rb], dth_p[cfg][eb, rb]
                s1, s2 = st_lbls.get((cfg, eb, rb), ("fallback_sparse", "fallback_sparse"))
                ks_s = ks_p = piqr = fu_o = fu_z = fu_k2 = qf_o = qf_z = qf_k2 = float("nan")
                if int(n_va[cfg][eb, rb]) >= 10:
                    mv = is_val & (eb_a == eb) & (rb_a == rb)
                    kr_v, kt_v = pool["k_rec"][mv], pool["k_true"][mv]
                    u_pit = np.clip(_kernel_cdf(kr_v, kt_v, pv), 1.0e-9, 1.0 - 1.0e-9)
                    ks_r = scipy_kstest(u_pit, "uniform")
                    ks_s, ks_p = float(ks_r.statistic), float(ks_r.pvalue)
                    pull_v = (kr_v - pv[0] * kt_v) / max(pv[1], 1.0e-6)
                    piqr = float((np.percentile(pull_v, 75) - np.percentile(pull_v, 25)) / 1.349)
                    dk2 = eval_halbach_dkappa_k2(kt_v, pool["r_yoke"][mv], pool["phi"][mv], pool["f_wall"][mv])
                    qf_o = float(np.mean(np.sign(kr_v) != np.sign(kt_v)))
                    qf_z = float(np.mean(_kernel_qflip_prob(kt_v, pv)))
                    qf_k2 = float(np.mean(_kernel_qflip_prob(kt_v, pv, dk=dk2)))
                    if eb == 0:
                        fu_o = float(np.mean(pool["pz_rec"][mv] > 100.0))
                        fu_z = float(np.mean(_kernel_feedup_prob(kt_v, pool["cos_th"][mv], pv)))
                        fu_k2 = float(np.mean(_kernel_feedup_prob(kt_v, pool["cos_th"][mv], pv, dk=dk2)))
                tsv_rows.append({
                    "cfg": cfg, "e_band": eb_lbl, "r_lo_mm": float(KERNEL_R_EDGES[rb]), "r_hi_mm": float(KERNEL_R_EDGES[rb + 1]),
                    "n_train": int(n_tr[cfg][eb, rb]), "n_val": int(n_va[cfg][eb, rb]), "fit_status": s1, "dth_status": s2,
                    "alpha_eff": pv[0], "sigma_core": pv[1], "w_kink": pv[2], "alpha_kink": pv[3],
                    "sigma_kink": pv[4], "nu_kink": pv[5], "f_wall_mean": pv[6], "de_wall_gev": pv[7],
                    "sigma_th_core": dv[0], "sigma_th_tail": dv[1], "w_th_tail": dv[2], "nu_th": dv[3],
                    "val_ks_stat": ks_s, "val_ks_p": ks_p, "val_pull_iqr": piqr,
                    "val_feedup_obs": fu_o, "val_feedup_pred_zero": fu_z, "val_feedup_pred_k2": fu_k2,
                    "val_qflip_obs": qf_o, "val_qflip_pred_zero": qf_z, "val_qflip_pred_k2": qf_k2,
                })
        val_summary[cfg] = {
            "n_train_total": int(np.sum(n_tr[cfg])), "n_val_total": int(np.sum(n_va[cfg])),
            "n_sparse_bins": int(np.count_nonzero(st_code[cfg] == 1)),
        }

    for nm, arr in (("params_3st", params["3st"]), ("params_4st", params["4st"]), ("dth_3st", dth_p["3st"]), ("dth_4st", dth_p["4st"])):
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Non-finite kernel value in {nm}!")

    kernel_npz = cache_dir / "s229_yoke_kappa_kernel.npz"
    kernel_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        kernel_npz,
        schema_version=np.array(SCHEMA_VERSION, dtype=np.int32),
        r_edges=KERNEL_R_EDGES, e_band_edges=KERNEL_E_EDGES,
        param_names=np.array(KERNEL_PARAM_NAMES, dtype=np.str_),
        dth_param_names=np.array(KERNEL_DTH_NAMES, dtype=np.str_),
        params_3st=params["3st"], params_4st=params["4st"], dth_3st=dth_p["3st"], dth_4st=dth_p["4st"],
        n_train_3st=n_tr["3st"], n_train_4st=n_tr["4st"], n_val_3st=n_va["3st"], n_val_4st=n_va["4st"],
        fit_status_3st=st_code["3st"], fit_status_4st=st_code["4st"],
        calypso_zero_b_t=np.array(CALYPSO_ZERO_B_T, dtype=np.float64),
        b_rem_t=np.array(B_REM_T, dtype=np.float64), by0_t=np.array(BY0_T, dtype=np.float64),
        r_in_mm=np.array(R_IN_MM, dtype=np.float64), r_out_mm=np.array(R_OUT_MM, dtype=np.float64),
        has_p1_5way=np.array(int(st.get("has_p1_5way", 0)), dtype=np.int8),
        has_p2_pilot=np.array(int(st.get("has_p2_pilot", 0)), dtype=np.int8),
        has_mc_fake=np.array(int(st.get("has_mc_fake", 0)), dtype=np.int8),
    )
    _write_tsv(out_p0 / "kappa_kernel_params.tsv", tsv_rows, (
        "cfg", "e_band", "r_lo_mm", "r_hi_mm", "n_train", "n_val", "fit_status", "dth_status",
        "alpha_eff", "sigma_core", "w_kink", "alpha_kink", "sigma_kink", "nu_kink",
        "f_wall_mean", "de_wall_gev", "sigma_th_core", "sigma_th_tail", "w_th_tail", "nu_th",
        "val_ks_stat", "val_ks_p", "val_pull_iqr", "val_feedup_obs", "val_feedup_pred_zero",
        "val_feedup_pred_k2", "val_qflip_obs", "val_qflip_pred_zero", "val_qflip_pred_k2",
    ))
    return {"kernel_npz": str(kernel_npz), "params_3st": params["3st"], "params_4st": params["4st"], "dth_3st": dth_p["3st"], "dth_4st": dth_p["4st"], "val_summary": val_summary}


# ---------------------------------------------------------------------------
# 4. P0-2: Streaming Real-Data `cos(2*phi)` & `sin(2*phi)` Halbach Test (< 1 GB RSS)
# ---------------------------------------------------------------------------


def _fit_fourier_5param(phi_c: np.ndarray, y: np.ndarray, ye: np.ndarray) -> dict[str, Any]:
    ok = np.isfinite(phi_c) & np.isfinite(y) & np.isfinite(ye) & (ye > 0.0)
    n_ok = int(np.count_nonzero(ok))
    if n_ok < 6:
        return {k: (n_ok if k == "n_bins" else (0 if k == "ndof" else float("nan")))
                for k in ("n_bins", "ndof", "chi2", "p_val", "c0", "s_c0", "A1", "s_A1", "S1", "s_S1", "A2", "s_A2", "Z_A2", "B2", "s_B2", "Z_B2")}
    ph, yv, w = phi_c[ok], y[ok], 1.0 / (ye[ok] ** 2)
    X = np.column_stack([np.ones(n_ok), np.cos(ph), np.sin(ph), np.cos(2.0 * ph), np.sin(2.0 * ph)])
    xtwx = (X.T * w) @ X
    try:
        cov = np.linalg.inv(xtwx)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(xtwx)
    beta = cov @ ((X.T * w) @ yv)
    chi2_v = float(np.sum(w * (yv - X @ beta) ** 2))
    ndof = max(n_ok - 5, 1)
    se = np.sqrt(np.maximum(np.diag(cov), 1.0e-30))
    return {
        "n_bins": n_ok, "ndof": ndof, "chi2": chi2_v, "p_val": float(scipy_chi2.sf(chi2_v, ndof)),
        "c0": float(beta[0]), "s_c0": float(se[0]), "A1": float(beta[1]), "s_A1": float(se[1]),
        "S1": float(beta[2]), "s_S1": float(se[2]), "A2": float(beta[3]), "s_A2": float(se[3]),
        "Z_A2": float(beta[3] / se[3]), "B2": float(beta[4]), "s_B2": float(se[4]), "Z_B2": float(beta[4] / se[4]),
    }


def _new_phi_accum(n_bins: int = 18) -> dict[str, np.ndarray]:
    """Streaming online Chan/West weighted moment accumulator per phi bin (< 4 KB per ring)."""
    return {
        "sum_w": np.zeros(n_bins, dtype=np.float64),
        "n_k": np.zeros(n_bins, dtype=np.int64), "sw_k": np.zeros(n_bins, dtype=np.float64),
        "sw2_k": np.zeros(n_bins, dtype=np.float64), "mu_k": np.zeros(n_bins, dtype=np.float64), "m2_k": np.zeros(n_bins, dtype=np.float64),
        "n_p": np.zeros(n_bins, dtype=np.int64), "sw_p": np.zeros(n_bins, dtype=np.float64), "sw2_p": np.zeros(n_bins, dtype=np.float64),
        "n_m": np.zeros(n_bins, dtype=np.int64), "sw_m": np.zeros(n_bins, dtype=np.float64), "sw2_m": np.zeros(n_bins, dtype=np.float64),
        "n_v": np.zeros(n_bins, dtype=np.int64), "sw_v": np.zeros(n_bins, dtype=np.float64),
        "sw2_v": np.zeros(n_bins, dtype=np.float64), "mu_v": np.zeros(n_bins, dtype=np.float64), "m2_v": np.zeros(n_bins, dtype=np.float64),
    }


def _merge_weighted_mean_var(acc: dict[str, np.ndarray], pfx: str, b: int, x: np.ndarray, w: np.ndarray) -> None:
    """Exact parallel Chan/West update of weighted `(n, sum_w, sum_w2, mean, M2)`."""
    n_b = int(x.size)
    if n_b == 0:
        return
    sw_b = float(np.sum(w))
    if sw_b <= 0.0:
        return
    sw2_b = float(np.sum(w * w))
    mu_b = float(np.sum(w * x) / sw_b)
    m2_b = float(np.sum(w * (x - mu_b) ** 2))
    sw_a = float(acc[f"sw_{pfx}"][b])
    if sw_a <= 0.0:
        acc[f"n_{pfx}"][b] = n_b
        acc[f"sw_{pfx}"][b], acc[f"sw2_{pfx}"][b], acc[f"mu_{pfx}"][b], acc[f"m2_{pfx}"][b] = sw_b, sw2_b, mu_b, m2_b
    else:
        sw_tot = sw_a + sw_b
        delta = mu_b - float(acc[f"mu_{pfx}"][b])
        acc[f"n_{pfx}"][b] += n_b
        acc[f"sw_{pfx}"][b] = sw_tot
        acc[f"sw2_{pfx}"][b] += sw2_b
        acc[f"mu_{pfx}"][b] += delta * (sw_b / sw_tot)
        acc[f"m2_{pfx}"][b] += m2_b + delta * delta * (sw_a * sw_b / sw_tot)


def _accum_phi_chunk(
    acc: dict[str, np.ndarray], phi: np.ndarray, abs_k: np.ndarray, q: np.ndarray, vk: np.ndarray, w: np.ndarray, n_bins: int = 18
) -> None:
    if phi.size == 0:
        return
    edges = np.linspace(-math.pi, math.pi, n_bins + 1, dtype=np.float64)
    ib = np.clip(np.searchsorted(edges, phi, side="right") - 1, 0, n_bins - 1)
    good_w = np.isfinite(w) & (w > 0.0)
    for b in range(n_bins):
        m = (ib == b) & good_w
        if not np.any(m):
            continue
        wb = w[m]
        acc["sum_w"][b] += float(np.sum(wb))
        kb = abs_k[m]
        ok_k = np.isfinite(kb)
        if np.any(ok_k):
            _merge_weighted_mean_var(acc, "k", b, kb[ok_k], wb[ok_k])
        qb = q[m]
        mp, mm = qb > 0.0, qb < 0.0
        if np.any(mp):
            acc["n_p"][b] += int(np.count_nonzero(mp))
            acc["sw_p"][b] += float(np.sum(wb[mp]))
            acc["sw2_p"][b] += float(np.sum(wb[mp] ** 2))
        if np.any(mm):
            acc["n_m"][b] += int(np.count_nonzero(mm))
            acc["sw_m"][b] += float(np.sum(wb[mm]))
            acc["sw2_m"][b] += float(np.sum(wb[mm] ** 2))
        vb = vk[m]
        ok_v = np.isfinite(vb) & (np.abs(vb) < 0.25)
        if np.any(ok_v):
            _merge_weighted_mean_var(acc, "v", b, vb[ok_v], wb[ok_v])


def _combine_phi_accums(a: Mapping[str, np.ndarray], b_acc: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    n_bins = int(a["sum_w"].size)
    out = _new_phi_accum(n_bins)
    out["sum_w"] = a["sum_w"] + b_acc["sum_w"]
    for k in ("n_p", "sw_p", "sw2_p", "n_m", "sw_m", "sw2_m"):
        out[k] = a[k] + b_acc[k]
    for pfx in ("k", "v"):
        for bi in range(n_bins):
            sw_a, sw_b = float(a[f"sw_{pfx}"][bi]), float(b_acc[f"sw_{pfx}"][bi])
            if sw_a <= 0.0 and sw_b <= 0.0:
                continue
            if sw_a <= 0.0:
                for kk in ("n", "sw", "sw2", "mu", "m2"):
                    out[f"{kk}_{pfx}"][bi] = b_acc[f"{kk}_{pfx}"][bi]
            elif sw_b <= 0.0:
                for kk in ("n", "sw", "sw2", "mu", "m2"):
                    out[f"{kk}_{pfx}"][bi] = a[f"{kk}_{pfx}"][bi]
            else:
                sw_t = sw_a + sw_b
                d = float(b_acc[f"mu_{pfx}"][bi]) - float(a[f"mu_{pfx}"][bi])
                out[f"n_{pfx}"][bi] = a[f"n_{pfx}"][bi] + b_acc[f"n_{pfx}"][bi]
                out[f"sw_{pfx}"][bi], out[f"sw2_{pfx}"][bi] = sw_t, float(a[f"sw2_{pfx}"][bi]) + float(b_acc[f"sw2_{pfx}"][bi])
                out[f"mu_{pfx}"][bi] = float(a[f"mu_{pfx}"][bi]) + d * (sw_b / sw_t)
                out[f"m2_{pfx}"][bi] = float(a[f"m2_{pfx}"][bi]) + float(b_acc[f"m2_{pfx}"][bi]) + d * d * (sw_a * sw_b / sw_t)
    return out


def _finalize_phi_accum(acc: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    n_bins = int(acc["sum_w"].size)
    edges = np.linspace(-math.pi, math.pi, n_bins + 1, dtype=np.float64)
    mk, ek = np.full(n_bins, np.nan), np.full(n_bins, np.nan)
    qr, eqr = np.full(n_bins, np.nan), np.full(n_bins, np.nan)
    mv, ev = np.full(n_bins, np.nan), np.full(n_bins, np.nan)
    for b in range(n_bins):
        # Compute neff strictly after finite filtering (sw_k / sw2_k and sw_v / sw2_v!)
        if int(acc["n_k"][b]) >= 8 and acc["sw_k"][b] > 0.0 and acc["sw2_k"][b] > 0.0:
            neff_k = (acc["sw_k"][b] ** 2) / acc["sw2_k"][b]
            if neff_k > 2.0:
                mk[b] = float(acc["mu_k"][b])
                ek[b] = math.sqrt(max(float(acc["m2_k"][b]) / float(acc["sw_k"][b]), 1.0e-14) / max(neff_k, 1.0))
        if int(acc["n_p"][b]) >= 4 and int(acc["n_m"][b]) >= 4 and acc["sw_p"][b] > 0.0 and acc["sw_m"][b] > 0.0:
            sp, sm = float(acc["sw_p"][b]), float(acc["sw_m"][b])
            qr[b] = sp / sm
            eqr[b] = qr[b] * math.sqrt(max(float(acc["sw2_p"][b]) / (sp * sp) + float(acc["sw2_m"][b]) / (sm * sm), 1.0e-12))
        if int(acc["n_v"][b]) >= 8 and acc["sw_v"][b] > 0.0 and acc["sw2_v"][b] > 0.0:
            neff_v = (acc["sw_v"][b] ** 2) / acc["sw2_v"][b]
            if neff_v > 2.0:
                mv[b] = float(acc["mu_v"][b])
                ev[b] = math.sqrt(max(float(acc["m2_v"][b]) / float(acc["sw_v"][b]), 1.0e-14) / max(neff_v, 1.0))
    return {"phi_centers": 0.5 * (edges[:-1] + edges[1:]), "abs_kappa_mean": mk, "abs_kappa_err": ek, "q_ratio": qr, "q_ratio_err": eqr, "vkink_mean": mv, "vkink_err": ev, "sum_w": acc["sum_w"].copy()}


def run_p0_fourier_test(
    st: Mapping[str, np.ndarray], pools: Mapping[str, Mapping[str, np.ndarray]], soa: Mapping[str, Any], bkg_mod: Any, out_p0: Path
) -> dict[str, Any]:
    """Streaming real-data W1 `cos(2*phi)` & `sin(2*phi)` Halbach test (< 1 GB RSS)."""
    rings = (("bore_40_80", 40.0, 80.0), ("yoke_98_150", 98.0, 150.0), ("yoke_98_110", 98.0, 110.0), ("yoke_110_130", 110.0, 130.0), ("yoke_130_150", 130.0, 150.0))
    blind_bits = np.uint32(bkg_mod.FLAG_BLIND_L2 | bkg_mod.FLAG_BLIND_L3 | bkg_mod.FLAG_BLIND_L4 | bkg_mod.FLAG_BLINDED_NOPS23)
    w1_bit, mc_bit, dead_bit = np.uint32(bkg_mod.FLAG_IS_W1_PROMPT2H), np.uint32(bkg_mod.FLAG_IS_MC), np.uint32(bkg_mod.FLAG_DEAD_VN_HV)

    data_acc: dict[tuple[str, int], dict[str, np.ndarray]] = {(rn, eb): _new_phi_accum(18) for rn, _, _ in rings for eb in (0, 1)}
    n_w1_wide = n_w1_vault = 0

    # Stream `data_wide` [25, 100) and `data_vault` [100, 2000] in 4M-row chunks in native float32!
    for sname, pz_lo, pz_hi, hi_incl, eb_id in (("data_wide", 25.0, 100.0, False, 0), ("data_vault", 100.0, 2000.0, True, 1)):
        d = soa.get(sname)
        if not d or "pz0_gev" not in d or len(d["pz0_gev"]) == 0:
            continue
        n_rows = int(len(d["pz0_gev"]))
        for i0 in range(0, n_rows, STREAM_CHUNK_ROWS):
            i1 = min(i0 + STREAM_CHUNK_ROWS, n_rows)
            flags = d["flags_s227"][i0:i1]
            dist = d["dist_coll"][i0:i1]
            pz0 = d["pz0_gev"][i0:i1]
            p0 = d["p0_gev"][i0:i1]
            q0, q1 = d["q0_raw"][i0:i1], d["q1_raw"][i0:i1]
            rm = d["r_max"][i0:i1]
            chg = d["charge"][i0:i1]
            m_hi = (pz0 <= np.float32(pz_hi)) if hi_incl else (pz0 < np.float32(pz_hi))
            m = (
                (np.abs(dist) < 3564) & (dist == 0)
                & ((flags & w1_bit) != 0) & ((flags & mc_bit) == 0) & ((flags & dead_bit) == 0) & ((flags & blind_bits) == 0)
                & np.isfinite(q0) & (q0 >= 30.0) & np.isfinite(q1) & (q1 >= 30.0)
                & (d["n_layers"][i0:i1] >= 7) & np.isfinite(d["ndof"][i0:i1]) & (d["ndof"][i0:i1] >= 9.0)
                & np.isfinite(d["chi2_ndf"][i0:i1]) & (d["chi2_ndf"][i0:i1] < 15.0)
                & np.isfinite(pz0) & (pz0 >= np.float32(pz_lo)) & m_hi & np.isfinite(p0) & (p0 > 5.0)
                & np.isfinite(rm) & (rm >= 35.0) & (rm <= 160.0) & (chg != 0)
            )
            idx = np.flatnonzero(m)
            if idx.size == 0:
                continue
            gidx = idx + i0
            sc_ok = _compute_mip_down_scint_mask(d["v20_q"][gidx], d["v21_q"][gidx], d["tim_q_match"][gidx], d["ps0_q"][gidx], d["ps1_q"][gidx])
            xi_s = np.asarray(d["x_ift"][gidx], dtype=np.float64)
            yi_s = np.asarray(d["y_ift"][gidx], dtype=np.float64)
            yv_s = np.asarray(d["y_vn"][gidx], dtype=np.float64)
            ok2 = sc_ok & np.isfinite(xi_s) & np.isfinite(yi_s) & np.isfinite(yv_s)
            if not np.any(ok2):
                continue
            gidx = gidx[ok2]
            xi_s, yi_s, yv_s = xi_s[ok2], yi_s[ok2], yv_s[ok2]
            cnt_s = int(gidx.size)
            if sname == "data_wide":
                n_w1_wide += cnt_s
            else:
                n_w1_vault += cnt_s
            rm_s = np.asarray(d["r_max"][gidx], dtype=np.float64)
            p0_s = np.asarray(d["p0_gev"][gidx], dtype=np.float64)
            pz0_s = np.asarray(d["pz0_gev"][gidx], dtype=np.float64)
            py0_s = np.asarray(d["py0_gev"][gidx], dtype=np.float64)
            q_s = np.asarray(d["charge"][gidx], dtype=np.float64)
            w_s = np.asarray(d["weight"][gidx], dtype=np.float64)
            w_s = np.where(np.isfinite(w_s) & (w_s > 0.0), w_s, 1.0)
            ph_s = np.arctan2(yi_s, xi_s)
            ak_s = 1.0 / p0_s
            vk_s = q_s * (py0_s / pz0_s - (yi_s - yv_s) / L_ARM_VN_IFT_MM)
            for rn, r_lo, r_hi in rings:
                mr = (rm_s >= r_lo) & (rm_s < r_hi)
                if np.any(mr):
                    _accum_phi_chunk(data_acc[(rn, eb_id)], ph_s[mr], ak_s[mr], q_s[mr], vk_s[mr], w_s[mr])

    w1_bore_sw_L = float(np.sum(data_acc[("bore_40_80", 0)]["sum_w"]))
    w1_bore_sw_H = float(np.sum(data_acc[("bore_40_80", 1)]["sum_w"]))

    mc3 = pools["3st"]
    mc_has = int(mc3["k_rec"].size) > 0
    if mc_has:
        k_k2 = mc3["k_rec"] + eval_halbach_dkappa_k2(mc3["k_true"], mc3["r_yoke"], mc3["phi"], mc3["f_wall"])
        q_k2 = np.where(k_k2 >= 0.0, 1.0, -1.0)
        # Apples-to-apples D0 arm (1.5 m) AND exact D1+D2 arm (2.0 m) vertical kinks
        vk_d0_0 = mc3["q_dthy_d0"]
        vk_d0_2 = vk_d0_0 + np.sign(mc3["k_true"]) * eval_halbach_dtheta_y_k2(mc3["k_true"], mc3["r_yoke"], mc3["phi"], mc3["f_wall"], l_mag_m=L_MAG_D0_M)
        vk_d12_0 = mc3["q_dthy_d12"]
        vk_d12_2 = vk_d12_0 + np.sign(mc3["k_true"]) * eval_halbach_dtheta_y_k2(mc3["k_true"], mc3["r_yoke"], mc3["phi"], mc3["f_wall"], l_mag_m=L_MAG_D12_M)
    else:
        k_k2 = q_k2 = vk_d0_0 = vk_d0_2 = vk_d12_0 = vk_d12_2 = np.zeros(0, dtype=np.float64)

    def _mc_bin(mm: np.ndarray, abs_k: np.ndarray, q: np.ndarray, vk: np.ndarray) -> dict[str, np.ndarray]:
        a = _new_phi_accum(18)
        _accum_phi_chunk(a, mc3["phi"][mm], abs_k[mm], q[mm], vk[mm], mc3["w"][mm])
        return _finalize_phi_accum(a)

    tsv_rows: list[dict[str, Any]] = []
    profiles: dict[str, Any] = {}
    for rn, r_lo, r_hi in rings:
        for eb_n, eb_sel_m in (("all", np.ones(mc3["r_rec"].size, dtype=bool)), ("BandL_25_100", mc3["e_true"] < 100.0), ("BandH_100_2000", mc3["e_true"] >= 100.0)):
            if eb_n == "all":
                bd = _finalize_phi_accum(_combine_phi_accums(data_acc[(rn, 0)], data_acc[(rn, 1)]))
            else:
                bd = _finalize_phi_accum(data_acc[(rn, 0 if eb_n.startswith("BandL") else 1)])
            bm0 = bm2 = bm0_d12 = bm2_d12 = None
            if mc_has:
                mm = eb_sel_m & (mc3["r_rec"] >= r_lo) & (mc3["r_rec"] < r_hi)
                bm0 = _mc_bin(mm, np.abs(mc3["k_rec"]), np.sign(mc3["k_rec"]), vk_d0_0)
                bm2 = _mc_bin(mm, np.abs(k_k2), q_k2, vk_d0_2)
                bm0_d12 = _mc_bin(mm, np.abs(mc3["k_rec"]), np.sign(mc3["k_rec"]), vk_d12_0)
                bm2_d12 = _mc_bin(mm, np.abs(k_k2), q_k2, vk_d12_2)
            if eb_n == "all" and rn in ("bore_40_80", "yoke_98_150"):
                profiles[rn] = {"data": bd, "mc_zero": bm0, "mc_k2": bm2}
            for slbl, bo in (("Data_W1", bd), ("MC_calypso_zero", bm0), ("MC_halbach_k2", bm2)):
                if bo is None:
                    continue
                for olbl, yk, ek in (("abs_kappa", "abs_kappa_mean", "abs_kappa_err"), ("q_plus_over_q_minus", "q_ratio", "q_ratio_err"), ("vert_kink_d0_proxy", "vkink_mean", "vkink_err")):
                    tsv_rows.append({"source": slbl, "ring": rn, "e_band": eb_n, "observable": olbl, "sum_w": float(np.sum(bo["sum_w"])), **_fit_fourier_5param(bo["phi_centers"], bo[yk], bo[ek])})
            for slbl, bo in (("MC_calypso_zero", bm0_d12), ("MC_halbach_k2", bm2_d12)):
                if bo is not None:
                    tsv_rows.append({"source": slbl, "ring": rn, "e_band": eb_n, "observable": "vert_kink_d12_exact", "sum_w": float(np.sum(bo["sum_w"])), **_fit_fourier_5param(bo["phi_centers"], bo["vkink_mean"], bo["vkink_err"])})

    vr1_fourier: dict[str, Any] = {}
    if int(st.get("has_data2224_vr1", 0)) == 1 and "data2224_vr1_rphi" in st:
        rp = np.asarray(st["data2224_vr1_rphi"], dtype=np.float64)
        phi_c = 0.5 * (np.linspace(-math.pi, math.pi, 37)[:-1] + np.linspace(-math.pi, math.pi, 37)[1:])
        for si, sl in enumerate(("lt1", "tight")):
            for vi, vl in enumerate(("quiet_vn", "all")):
                hp = np.sum(rp[:, si, vi, 0:10, :], axis=(0, 1))
                tot = float(np.sum(hp))
                if tot > 50.0:
                    mb = tot / 36.0
                    fit = _fit_fourier_5param(phi_c, hp / mb, np.sqrt(np.maximum(hp, 1.0)) / mb)
                    vr1_fourier[f"vr1_2224_{sl}_{vl}_100_150"] = fit
                    tsv_rows.append({"source": f"VR1_2224_{sl}_{vl}", "ring": "vr1_100_150", "e_band": "pz_gt_100", "observable": "norm_rate_phi", "sum_w": tot, **fit})

    _write_tsv(out_p0 / "yoke_fourier_data_vs_mc.tsv", tsv_rows, (
        "source", "ring", "e_band", "observable", "sum_w", "n_bins", "ndof", "chi2", "p_val",
        "c0", "s_c0", "A1", "s_A1", "S1", "s_S1", "A2", "s_A2", "Z_A2", "B2", "s_B2", "Z_B2",
    ))

    def _pick(src: str, ring: str, obs: str) -> dict[str, Any]:
        return next((r for r in tsv_rows if r["source"] == src and r["ring"] == ring and r["e_band"] == "all" and r["observable"] == obs), {})

    return {
        "n_data_w1_wide": n_w1_wide, "n_data_w1_vault": n_w1_vault,
        "w1_bore_sum_w_bandL": w1_bore_sw_L, "w1_bore_sum_w_bandH": w1_bore_sw_H,
        "headline_data_yoke_abs_kappa": _pick("Data_W1", "yoke_98_150", "abs_kappa"),
        "headline_data_bore_abs_kappa": _pick("Data_W1", "bore_40_80", "abs_kappa"),
        "headline_data_yoke_qratio": _pick("Data_W1", "yoke_98_150", "q_plus_over_q_minus"),
        "headline_data_yoke_vkink_d0": _pick("Data_W1", "yoke_98_150", "vert_kink_d0_proxy"),
        "headline_mc_zero_yoke_abs_kappa": _pick("MC_calypso_zero", "yoke_98_150", "abs_kappa"),
        "headline_mc_k2_yoke_abs_kappa": _pick("MC_halbach_k2", "yoke_98_150", "abs_kappa"),
        "vr1_2224_rphi_fourier": vr1_fourier, "profiles_for_plot": profiles,
    }


# ---------------------------------------------------------------------------
# 5. P0-3: Headline Low-E Migration Table (P0-A GENIE, P0-B1 vn_miss, P0-B2 W1)
# ---------------------------------------------------------------------------


def _eval_p0b1_pilot_weights_by_era(
    st: Mapping[str, np.ndarray],
    flux_npz: Mapping[str, np.ndarray] | None,
    calib: Mapping[str, Any] | None,
    bkg_mod: Any,
) -> tuple[np.ndarray, np.ndarray, str]:
    """
    Evaluate exact era- and geometry-separated `P0-B1` importance weights (`2022-24` & `Run-3`)
    calling WP3 `eval_s229_abs_flux` (proper radial/angular falloff outside core `r > 95 mm`!).
    """
    p2_te = np.asarray(st["p2__truth_e_gev"], dtype=np.float64)
    n = int(p2_te.size)
    if flux_npz is None or n == 0:
        return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64), "no_flux_calib"

    p2_lq = np.asarray(st["p2__log_q_mfis_slope"], dtype=np.float64)
    p2_is_cn = (np.asarray(st["p2__is_calonu_geom"], dtype=np.int32) != 0) if "p2__is_calonu_geom" in st else np.zeros(n, dtype=bool)
    n_fn, n_cn = int(np.count_nonzero(~p2_is_cn)), int(np.count_nonzero(p2_is_cn))
    l2223 = float(bkg_mod.RUN22_24_GEOM_LUMI_FB["2022_2023"])
    l24nocn = float(bkg_mod.RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"])
    l24cn = float(bkg_mod.RUN22_24_GEOM_LUMI_FB["2024_CaloNu"])
    l2526 = float(bkg_mod.RUN3_GEOM_LUMI_FB["2024_noCaloNu"] - bkg_mod.RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"])
    lumi_2224 = l2223 + l24nocn + l24cn
    lumi_run3 = lumi_2224 + l2526
    l_cn_2224, l_cn_run3 = (lumi_2224, lumi_run3) if n_fn == 0 else (l24cn, l24cn)
    fn_s24 = (lumi_2224 / (l2223 + l24nocn)) if n_cn == 0 else 1.0
    fn_sr3 = (lumi_run3 / (l2223 + l24nocn + l2526)) if n_cn == 0 else 1.0

    vx, vy = np.asarray(st["p2__truth_vx_mm"], dtype=np.float64), np.asarray(st["p2__truth_vy_mm"], dtype=np.float64)
    sx, sy = np.asarray(st["p2__truth_sx"], dtype=np.float64), np.asarray(st["p2__truth_sy"], dtype=np.float64)
    tq = _pdg_to_muon_charge(st["p2__truth_pdg"]).astype(np.float64)
    inv_q = np.exp(np.clip(-p2_lq, -60.0, 60.0))

    eval_fn = None
    if calib is not None:
        try:
            from s229_p2_flux_mfis_and_p3_r105 import eval_s229_abs_flux as _wp3_eval
            eval_fn = _wp3_eval
        except Exception:
            eval_fn = None

    if eval_fn is not None:
        phi_2224 = np.zeros(n, dtype=np.float64)
        phi_run3 = np.zeros(n, dtype=np.float64)
        m_fn = ~p2_is_cn
        if np.any(m_fn):
            f_22 = eval_fn("2022_2023", vx[m_fn], vy[m_fn], sx[m_fn], sy[m_fn], p2_te[m_fn], tq[m_fn], calib, flux_npz, lumi_fb=l2223)
            f_24 = eval_fn("2024_noCaloNu", vx[m_fn], vy[m_fn], sx[m_fn], sy[m_fn], p2_te[m_fn], tq[m_fn], calib, flux_npz, lumi_fb=l24nocn)
            f_25 = eval_fn("2025_2026", vx[m_fn], vy[m_fn], sx[m_fn], sy[m_fn], p2_te[m_fn], tq[m_fn], calib, flux_npz, lumi_fb=l2526)
            phi_2224[m_fn] = fn_s24 * (f_22 + f_24) / max(float(n_fn), 1.0)
            phi_run3[m_fn] = fn_sr3 * (f_22 + f_24 + f_25) / max(float(n_fn), 1.0)
        if np.any(p2_is_cn):
            f_cn_1 = eval_fn("2024_CaloNu", vx[p2_is_cn], vy[p2_is_cn], sx[p2_is_cn], sy[p2_is_cn], p2_te[p2_is_cn], tq[p2_is_cn], calib, flux_npz, lumi_fb=1.0)
            phi_2224[p2_is_cn] = (l_cn_2224 * f_cn_1) / max(float(n_cn), 1.0)
            phi_run3[p2_is_cn] = (l_cn_run3 * f_cn_1) / max(float(n_cn), 1.0)
        return phi_2224 * inv_q, phi_run3 * inv_q, "wp3_eval_s229_abs_flux"

    # Graceful analytic fallback if WP3 module or calib JSON is unavailable (explicit radial & angular decay!)
    scale = float(np.mean(flux_npz["era_core_rate_fb"])) if "era_core_rate_fb" in flux_npz else 4.0e6
    r_v = np.hypot(vx, vy)
    th_m = np.hypot(sx, sy) * 1.0e3
    dens_1fb = (scale / (math.pi * 120.0 ** 2 * 25.0e-3 ** 2)) * (np.clip(p2_te, 25.0, 2000.0) / 100.0) ** (-2.7) * 0.015 * np.exp(-np.maximum(r_v - 95.0, 0.0) / 85.0) * np.exp(-((th_m / 35.0) ** 2))
    w24 = np.where(p2_is_cn, (l_cn_2224 / max(float(n_cn), 1.0)) * dens_1fb * inv_q, (fn_s24 * (l2223 + l24nocn) / max(float(n_fn), 1.0)) * dens_1fb * inv_q)
    wr3 = np.where(p2_is_cn, (l_cn_run3 / max(float(n_cn), 1.0)) * dens_1fb * inv_q, (fn_sr3 * (l2223 + l24nocn + l2526) / max(float(n_fn), 1.0)) * dens_1fb * inv_q)
    return w24, wr3, "analytic_fallback"


def _apply_shell_guard_mask(
    guard: Mapping[str, Any] | None,
    r_max: np.ndarray,
    r_ift: np.ndarray,
    chi2_ndf: np.ndarray,
    *,
    n_meas: np.ndarray | None = None,
    in_st0: np.ndarray | None = None,
    n_s0_sides: np.ndarray | None = None,
    abs_dthy: np.ndarray | None = None,
    abs_dk: np.ndarray | None = None,
) -> np.ndarray:
    """Apply `[95, 105] mm` shell-guard cut strictly inside the shell (handling `in_station0==255` sentinel!)."""
    if guard is None:
        return np.ones(r_max.shape, dtype=bool)
    in_sh = (r_max >= float(guard.get("apply_r_min_mm", 95.0))) & (r_max < float(guard.get("apply_r_max_mm", 105.0)))
    ps = (chi2_ndf <= float(guard.get("chi2_ndf_max", 15.0))) & (r_ift <= float(guard.get("r_ift_max_mm", 105.0)))
    if n_meas is not None:
        ps = ps & (n_meas >= float(guard.get("n_meas_min", 0.0)))
    if bool(guard.get("require_in_st0", False)) and in_st0 is not None:
        # Strict `== 1` avoids treating s227_soa's `255` missing-value sentinel as True!
        ps = ps & (np.asarray(in_st0, dtype=np.int32) == 1)
        if n_s0_sides is not None:
            ps = ps & (n_s0_sides >= float(guard.get("n_s0_sides_min", 0.0)))
    if abs_dthy is not None:
        dy_m = float(guard.get("abs_dtheta_y_max", 1.0e9))
        ps = ps & ((~np.isfinite(abs_dthy)) | (abs_dthy <= dy_m))
    if abs_dk is not None:
        dk_m = float(guard.get("abs_dkappa_seg123_max", 1.0e9))
        ps = ps & ((~np.isfinite(abs_dk)) | (abs_dk <= dk_m))
    return (~in_sh) | ps


def run_p0_lowE_migration_table(
    st: Mapping[str, np.ndarray],
    soa: Mapping[str, Any],
    calib: Mapping[str, Any] | None,
    bkg_mod: Any,
    kernel_res: Mapping[str, Any],
    fourier_res: Mapping[str, Any],
    flux_calib_path: Path | None,
    guard_3st: Mapping[str, Any] | None,
    guard_4st: Mapping[str, Any] | None,
    out_p0: Path,
) -> dict[str, Any]:
    """Compute headline low-E migration table (`P0-A` GENIE, `P0-B1` vn_miss, `P0-B2` W1 inside `B_ineff`)."""
    wps = ("WP0_95", "R100", "R105", "R105_guard", "WP1_box", "WP2_circle")
    flux_npz = None
    if flux_calib_path is not None and flux_calib_path.is_file():
        with np.load(flux_calib_path, allow_pickle=False) as fz:
            flux_npz = {k: fz[k] for k in fz.files}
    has_flux = flux_npz is not None

    lumi_2224 = float(sum(bkg_mod.RUN22_24_GEOM_LUMI_FB.values()))
    lumi_run3 = float(sum(bkg_mod.RUN3_GEOM_LUMI_FB.values()))
    b_ineff_2224, b_ineff_run3 = 2.245e-6, 2.245e-6 * (lumi_run3 / lumi_2224)
    if DEFAULT_S228_BINEFF_JSON.is_file():
        try:
            w5 = json.loads(DEFAULT_S228_BINEFF_JSON.read_text(encoding="utf-8")).get("bineff_and_rho01", {}).get("waterfall_stages", {}).get("W5", {})
            if w5.get("b_ineff_fact") is not None:
                b_ineff_2224 = float(w5["b_ineff_fact"])
                b_ineff_run3 = b_ineff_2224 * (lumi_run3 / lumi_2224)
        except Exception:
            pass

    # Derive exact Band-L energy spectrum `w_e` & `N_L / N_H` from `flux_npz` (or measured W1 bore ratio, else E^-2.7)
    e_grid = np.geomspace(25.0, 99.5, 40)
    w_e = (e_grid ** (-2.7)) * np.gradient(e_grid)
    w_e /= np.sum(w_e)
    nl_over_nh = POWERLAW_NL_OVER_NH_2P7
    nl_nh_source = "powerlaw_E_m2p7"
    if has_flux and "e_edges" in flux_npz and any(k.startswith("f_unfold__") for k in flux_npz):
        ee = np.asarray(flux_npz["e_edges"], dtype=np.float64)
        spec_e = np.zeros(ee.size - 1, dtype=np.float64)
        era_lumis = (
            ("2022_2023", float(bkg_mod.RUN3_GEOM_LUMI_FB["2022_2023"])),
            ("2024_noCaloNu", float(bkg_mod.RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"])),
            ("2024_CaloNu", float(bkg_mod.RUN3_GEOM_LUMI_FB["2024_CaloNu"])),
            ("2025_2026", float(bkg_mod.RUN3_GEOM_LUMI_FB["2024_noCaloNu"] - bkg_mod.RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"])),
        )
        for er, lf in era_lumis:
            fk = f"f_unfold__{er}"
            if fk in flux_npz:
                spec_e += lf * np.sum(np.asarray(flux_npz[fk], dtype=np.float64), axis=(0, 2, 3))
        m_bl_e = ee[1:] <= 100.0 + 1.0e-6
        m_bh_e = ee[:-1] >= 100.0 - 1.0e-6
        n_l_f, n_h_f = float(np.sum(spec_e[m_bl_e])), float(np.sum(spec_e[m_bh_e]))
        if n_l_f > 0.0 and n_h_f > 0.0:
            nl_over_nh = n_l_f / n_h_f
            nl_nh_source = "flux_calib_unfolded"
            e_grid = 0.5 * (ee[:-1][m_bl_e] + ee[1:][m_bl_e])
            w_e = spec_e[m_bl_e] / n_l_f
    elif fourier_res.get("w1_bore_sum_w_bandL", 0.0) > 0.0 and fourier_res.get("w1_bore_sum_w_bandH", 0.0) > 0.0:
        nl_over_nh = float(fourier_res["w1_bore_sum_w_bandL"]) / float(fourier_res["w1_bore_sum_w_bandH"])
        nl_nh_source = "measured_data_w1_bore_ratio"

    # P0-A: GENIE V7 (weights already normalized in-place by `normalize_mc_phys_weights_to_335p92_fb(soa, calib)`!)
    g_v7 = soa.get("genie_v7")
    has_genie = bool(g_v7) and ("pz0_gev" in g_v7) and (len(g_v7["pz0_gev"]) > 0)
    if has_genie:
        w_g_run3 = np.asarray(g_v7["weight"], dtype=np.float64)
        w_g_run3 = np.where(np.isfinite(w_g_run3) & (w_g_run3 > 0.0), w_g_run3, 0.0)
        g_pz0, g_rm, g_ri, g_rv = [np.asarray(g_v7[k], dtype=np.float64) for k in ("pz0_gev", "r_max", "r_ift", "r_vn")]
        g_xv, g_yv, g_th = [np.asarray(g_v7[k], dtype=np.float64) for k in ("x_vn", "y_vn", "theta_mrad")]
        g_c2 = np.asarray(g_v7["chi2_ndf"], dtype=np.float64)
        g_sc = _compute_mip_down_scint_mask(g_v7["v20_q"], g_v7["v21_q"], g_v7["tim_q_match"], g_v7["ps0_q"], g_v7["ps1_q"])
        g_mu_p = np.asarray(g_v7["truth_mu_p_gev"], dtype=np.float64) if "truth_mu_p_gev" in g_v7 else np.asarray(g_v7["truth_pz_gev"], dtype=np.float64)
        g_e_mu = np.where(np.isfinite(g_mu_p) & (g_mu_p > 0.0), g_mu_p, np.abs(np.asarray(g_v7["truth_pz_gev"], dtype=np.float64)))
        g_tpdg = np.asarray(g_v7["truth_pdg"], dtype=np.int32)
        g_nupdg = np.asarray(g_v7["truth_nu_pdg"], dtype=np.int32) if "truth_nu_pdg" in g_v7 else np.zeros_like(g_tpdg)
        g_is_cc = np.asarray(g_v7["truth_is_cc"], dtype=np.int32) if "truth_is_cc" in g_v7 else np.ones_like(g_tpdg)
        g_tq = np.where(np.abs(g_tpdg) == 13, _pdg_to_muon_charge(g_tpdg), np.where(g_nupdg == 14, -1, np.where(g_nupdg == -14, 1, 0)))
        g_qrec = np.asarray(g_v7["charge"], dtype=np.int8)
        g_s0 = np.asarray(g_v7["in_station0"], dtype=np.int32) if "in_station0" in g_v7 else None
        g_base = (
            g_sc & (np.asarray(g_v7["n_layers"], dtype=np.int32) >= 7) & (np.asarray(g_v7["ndof"], dtype=np.float64) >= 9.0)
            & np.isfinite(g_c2) & (g_c2 < 15.0)
            & np.isfinite(g_v7["q0_raw"]) & (g_v7["q0_raw"] < 30.0) & np.isfinite(g_v7["q1_raw"]) & (g_v7["q1_raw"] < 30.0)
            & np.isfinite(g_pz0) & (g_pz0 > 100.0) & ((np.abs(g_tpdg) == 13) | ((np.abs(g_nupdg) == 14) & (g_is_cc != 0)))
        )

    # P0-B1: `s229_pilot` low-E vn_miss (both 3ST and 4ST, using WP3 `eval_s229_abs_flux` per era & geom!)
    has_p2 = int(st.get("has_p2_pilot", 0)) == 1 and ("p2__truth_e_gev" in st)
    p0b1_flux_mode = "no_pilot"
    if has_p2:
        p2_te = np.asarray(st["p2__truth_e_gev"], dtype=np.float64)
        p2_lq = np.asarray(st["p2__log_q_mfis_slope"], dtype=np.float64)
        p2_w_2224, p2_w_run3, p0b1_flux_mode = _eval_p0b1_pilot_weights_by_era(st, flux_npz, calib, bkg_mod)
        p2_sc = _compute_mip_down_scint_mask(st["p2__v20_q"], st["p2__v21_q"], st["p2__tim_q_match"], st["p2__ps0_q"], st["p2__ps1_q"])
        p2_vnq = np.isfinite(st["p2__q0_raw"]) & (st["p2__q0_raw"] < 30.0) & np.isfinite(st["p2__q1_raw"]) & (st["p2__q1_raw"] < 30.0) & np.isfinite(p2_lq) & (p2_te >= 25.0) & (p2_te < 100.0)
        p2_base_3 = (
            (np.asarray(st["p2__has_lead_track"], dtype=np.int32) != 0) & p2_vnq & p2_sc
            & np.isfinite(st["p2__pz0_gev"]) & (st["p2__pz0_gev"] > 100.0)
            & (np.asarray(st["p2__n_layers"], dtype=np.int32) >= 7) & np.isfinite(st["p2__ndof"]) & (st["p2__ndof"] >= 9.0)
            & np.isfinite(st["p2__chi2_ndf"]) & (st["p2__chi2_ndf"] < 15.0)
        )
        p2_dy_3 = np.abs(_safe_slope_diff(st["p2__py1_gev"], st["p2__pz1_gev"], st["p2__py0_gev"], st["p2__pz0_gev"])) if ("p2__py1_gev" in st and "p2__pz1_gev" in st) else None
        p2_dk_3 = (
            np.abs((st["p2__seg3_tx"] - st["p2__seg1_tx"]) / K_BEND_D12_RAD_GEV - st["p2__charge"] / np.where(st["p2__p0_gev"] > 0.5, st["p2__p0_gev"], np.nan))
            if ("p2__seg1_tx" in st and "p2__seg3_tx" in st) else None
        )
        has_p2_4 = "p2__has_lead_4st" in st
        if has_p2_4:
            nd4 = np.asarray(st["p2__ndof_4st"], dtype=np.float64) if "p2__ndof_4st" in st else (np.asarray(st["p2__n_meas_4st"], dtype=np.float64) - 5.0)
            p2_base_4 = (
                (np.asarray(st["p2__has_lead_4st"], dtype=np.int32) != 0) & p2_vnq & p2_sc
                & np.isfinite(st["p2__pz0_4st"]) & (st["p2__pz0_4st"] > 100.0)
                & (np.asarray(st["p2__n_layers_4st"], dtype=np.int32) >= 7) & np.isfinite(nd4) & (nd4 >= 9.0)
                & np.isfinite(st["p2__chi2_ndf_4st"]) & (st["p2__chi2_ndf_4st"] < 15.0)
            )
            p2_dy_4 = np.abs(_safe_slope_diff(st["p2__py1_4st"], st["p2__pz1_4st"], st["p2__py0_4st"], st["p2__pz0_4st"])) if ("p2__py1_4st" in st and "p2__pz1_4st" in st) else None
            p2_dk_4 = (
                np.abs((st["p2__seg3_tx"] - st["p2__seg1_tx"]) / K_BEND_D12_RAD_GEV - st["p2__charge_4st"] / np.where(st["p2__p0_4st"] > 0.5, st["p2__p0_4st"], np.nan))
                if ("p2__seg1_tx" in st and "p2__seg3_tx" in st) else None
            )
            p2_th_4 = 1000.0 * np.arctan2(np.hypot(st["p2__px0_4st"], st["p2__py0_4st"]), np.maximum(st["p2__pz0_4st"], 1.0e-3))
            p2_xv_4 = st["p2__x_vn_4st"] if "p2__x_vn_4st" in st else st["p2__x_vn"]
            p2_yv_4 = st["p2__y_vn_4st"] if "p2__y_vn_4st" in st else st["p2__y_vn"]
    else:
        has_p2_4 = False

    params_3st = np.asarray(kernel_res["params_3st"], dtype=np.float64)
    phis = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    guard3_shell_pass_c4 = 1.0 - float(guard_3st.get("c4_rejection", 0.0)) if isinstance(guard_3st, Mapping) else 1.0
    rows: list[dict[str, Any]] = []

    for wp in wps:
        g_tot_r3 = g_fu_r3 = g_fu_f = g_ws_f = g_tot_24 = g_fu_24 = float("nan")
        if has_genie:
            mg = g_base & _pass_wp_geom(wp, g_rm, g_ri, g_rv, g_xv, g_yv, g_th)
            if wp == "R105_guard":
                mg = mg & _apply_shell_guard_mask(guard_3st, g_rm, g_ri, g_c2, in_st0=g_s0)
            g_tot_r3 = float(np.sum(w_g_run3[mg]))
            g_tot_24 = g_tot_r3 * (lumi_2224 / lumi_run3)
            g_fu_r3 = float(np.sum(w_g_run3[mg & np.isfinite(g_e_mu) & (g_e_mu < 100.0)]))
            g_fu_24 = g_fu_r3 * (lumi_2224 / lumi_run3)
            g_fu_f = (g_fu_r3 / g_tot_r3) if g_tot_r3 > 0.0 else 0.0
            g_ws_f = (float(np.sum(w_g_run3[mg & (g_tq != 0) & (g_qrec != 0) & (g_qrec != g_tq)])) / g_tot_r3) if g_tot_r3 > 0.0 else 0.0

        b1_raw = b1_4_raw = 0
        b1_24 = b1_r3 = b1_4_24 = b1_4_r3 = float("nan")
        if has_p2:
            mp2 = p2_base_3 & _pass_wp_geom(wp, st["p2__r_max"], st["p2__r_ift"], st["p2__r_vn"], st["p2__x_vn"], st["p2__y_vn"], st["p2__theta_mrad"])
            if wp == "R105_guard":
                mp2 = mp2 & _apply_shell_guard_mask(
                    guard_3st, st["p2__r_max"], st["p2__r_ift"], st["p2__chi2_ndf"],
                    n_meas=st["p2__n_meas"], in_st0=st["p2__in_station0"], n_s0_sides=st["p2__n_hits_st0"],
                    abs_dthy=p2_dy_3, abs_dk=p2_dk_3,
                )
            b1_raw = int(np.count_nonzero(mp2))
            if has_flux:
                b1_24, b1_r3 = float(np.sum(p2_w_2224[mp2])), float(np.sum(p2_w_run3[mp2]))
            if has_p2_4:
                mp4 = p2_base_4 & _pass_wp_geom(wp, st["p2__r_max_4st"], st["p2__r_ift_4st"], st["p2__r_vn_4st"], p2_xv_4, p2_yv_4, p2_th_4)
                if wp == "R105_guard":
                    mp4 = mp4 & _apply_shell_guard_mask(
                        guard_4st, st["p2__r_max_4st"], st["p2__r_ift_4st"], st["p2__chi2_ndf_4st"],
                        n_meas=st["p2__n_meas_4st"], in_st0=st["p2__in_st0_4st"], n_s0_sides=st["p2__n_s0_sides_4st"],
                        abs_dthy=p2_dy_4, abs_dk=p2_dk_4,
                    )
                b1_4_raw = int(np.count_nonzero(mp4))
                if has_flux:
                    b1_4_24, b1_4_r3 = float(np.sum(p2_w_2224[mp4])), float(np.sum(p2_w_run3[mp4]))

        r_cap = {"WP0_95": 95.0, "R100": 100.0, "R105": 105.0, "R105_guard": 105.0, "WP1_box": 210.0, "WP2_circle": 210.0}[wp]
        num_z = num_k2 = tot_a = 0.0
        for rb in range(8):
            if KERNEL_R_EDGES[rb] >= r_cap:
                continue
            r_hi = min(float(KERNEL_R_EDGES[rb + 1]), r_cap)
            r_mid = 0.5 * (float(KERNEL_R_EDGES[rb]) + r_hi)
            aw = r_hi * r_hi - float(KERNEL_R_EDGES[rb]) ** 2
            pv = params_3st[0, rb]
            kt_g = 1.0 / np.maximum(e_grid - pv[7], 0.5 * e_grid)
            cos_g = np.full_like(e_grid, 0.9998)
            att = guard3_shell_pass_c4 if (wp == "R105_guard" and KERNEL_R_EDGES[rb] >= 95.0 and r_hi <= 105.0) else 1.0
            num_z += aw * att * float(np.sum(w_e * _kernel_feedup_prob(kt_g, cos_g, pv)))
            num_k2 += aw * att * float(np.mean([np.sum(w_e * _kernel_feedup_prob(kt_g, cos_g, pv, dk=eval_halbach_dkappa_k2(kt_g, np.full_like(kt_g, r_mid), np.full_like(kt_g, ph), np.full_like(kt_g, pv[6])))) for ph in phis]))
            tot_a += aw
        fz, fk2 = num_z / max(tot_a, 1.0), num_k2 / max(tot_a, 1.0)
        fmig_z = (nl_over_nh * fz) / (1.0 + nl_over_nh * fz)
        fmig_k2 = (nl_over_nh * fk2) / (1.0 + nl_over_nh * fk2)

        rows.append({
            "wp": wp, "flux_calib_supplied": int(has_flux),
            "p0a_genie_tot_2224": g_tot_24, "p0a_genie_feedup_2224": g_fu_24,
            "p0a_genie_tot_run3": g_tot_r3, "p0a_genie_feedup_run3": g_fu_r3,
            "p0a_genie_feedup_frac": g_fu_f, "p0a_genie_wrong_sign_frac": g_ws_f,
            "p0b1_vnmiss_lowE_raw": b1_raw, "p0b1_vnmiss_lowE_2224": b1_24, "p0b1_vnmiss_lowE_run3": b1_r3,
            "p0b1_vnmiss_lowE_4st_raw": b1_4_raw, "p0b1_vnmiss_lowE_4st_2224": b1_4_24, "p0b1_vnmiss_lowE_4st_run3": b1_4_r3,
            "p0b2_w1_mig_frac_zero": fmig_z, "p0b2_w1_mig_frac_k2": fmig_k2,
            "p0b2_bineff_mig_2224": fmig_z * b_ineff_2224, "p0b2_bineff_mig_run3": fmig_z * b_ineff_run3,
            "p0b2_bineff_mig_2224_k2": fmig_k2 * b_ineff_2224, "p0b2_bineff_mig_run3_k2": fmig_k2 * b_ineff_run3,
        })

    _write_tsv(out_p0 / "lowE_migration_summary.tsv", rows, (
        "wp", "flux_calib_supplied", "p0a_genie_tot_2224", "p0a_genie_feedup_2224",
        "p0a_genie_tot_run3", "p0a_genie_feedup_run3", "p0a_genie_feedup_frac", "p0a_genie_wrong_sign_frac",
        "p0b1_vnmiss_lowE_raw", "p0b1_vnmiss_lowE_2224", "p0b1_vnmiss_lowE_run3",
        "p0b1_vnmiss_lowE_4st_raw", "p0b1_vnmiss_lowE_4st_2224", "p0b1_vnmiss_lowE_4st_run3",
        "p0b2_w1_mig_frac_zero", "p0b2_w1_mig_frac_k2",
        "p0b2_bineff_mig_2224", "p0b2_bineff_mig_run3", "p0b2_bineff_mig_2224_k2", "p0b2_bineff_mig_run3_k2",
    ))
    return {
        "flux_calib_supplied": bool(has_flux), "flux_calib_path": str(flux_calib_path) if flux_calib_path else None,
        "p0b1_flux_mode": p0b1_flux_mode, "nl_over_nh_used": nl_over_nh, "nl_over_nh_source": nl_nh_source,
        "b_ineff_anchor_2224": b_ineff_2224, "b_ineff_anchor_run3": b_ineff_run3, "rows": rows,
    }


# ---------------------------------------------------------------------------
# 6. P1: 7-Config Paired 105 mm Ablation + McNemar/Wilcoxon + Shell-Guard ROC
# ---------------------------------------------------------------------------


def _compute_p1_derived_features(st: Mapping[str, np.ndarray], cfg: str) -> dict[str, np.ndarray]:
    has_l = np.asarray(st[f"p1__has_lead_{cfg}"], dtype=np.int32) != 0
    tq = _pdg_to_muon_charge(st["p1__truth_pdg"]).astype(np.float64)
    te, tpz = np.asarray(st["p1__truth_e_gev"], dtype=np.float64), np.asarray(st["p1__truth_pz_gev"], dtype=np.float64)
    k_true = tq / np.maximum(te, 1.0)
    qr = np.asarray(st[f"p1__charge_{cfg}"], dtype=np.float64)
    p0, pz0, py0 = [np.asarray(st[f"p1__{k}_{cfg}"], dtype=np.float64) for k in ("p0", "pz0", "py0")]
    pz1, py1 = np.asarray(st[f"p1__pz1_{cfg}"], dtype=np.float64), np.asarray(st[f"p1__py1_{cfg}"], dtype=np.float64)
    c2, nm, ndof = [np.asarray(st[f"p1__{k}_{cfg}"], dtype=np.float64) for k in ("chi2_ndf", "n_meas", "ndof")]
    nl, in_s0 = np.asarray(st[f"p1__n_layers_{cfg}"], dtype=np.int32), np.asarray(st[f"p1__in_st0_{cfg}"], dtype=np.int32)
    nh, ns0 = np.asarray(st[f"p1__n_holes_proxy_{cfg}"], dtype=np.float64), np.asarray(st[f"p1__n_s0_sides_{cfg}"], dtype=np.float64)
    rm, ri, thr = [np.asarray(st[f"p1__{k}_{cfg}"], dtype=np.float64) for k in ("r_max", "r_ift", "thr")]
    xi, yi, xv, yv = [np.asarray(st[f"p1__{k}_{cfg}"], dtype=np.float64) for k in ("x_ift", "y_ift", "x_vn", "y_vn")]

    k_rec = np.where(has_l & np.isfinite(p0) & (p0 > 0.5), qr / np.where(p0 > 0.5, p0, 1.0), np.nan)
    k_ratio = np.where(np.isfinite(k_rec) & (np.abs(k_true) > 1.0e-7), k_rec / k_true, np.nan)
    q_misid = has_l & (tq != 0.0) & (qr != 0.0) & (qr != tq)
    feedup = has_l & (te >= 25.0) & (te < 100.0) & np.isfinite(pz0) & (pz0 > 100.0)

    s0_n, s1_n, s3_n = [np.asarray(st[f"p1__seg{k}_n"], dtype=np.int32) for k in (0, 1, 3)]
    s0_tx, s1_tx, s3_tx = [np.asarray(st[f"p1__seg{k}_tx"], dtype=np.float64) for k in (0, 1, 3)]
    k_seg123 = np.where((s1_n > 0) & (s3_n > 0) & np.isfinite(s1_tx) & np.isfinite(s3_tx), (s3_tx - s1_tx) / K_BEND_D12_RAD_GEV, np.nan)
    abs_dk = np.where(np.isfinite(k_seg123) & np.isfinite(k_rec), np.abs(k_seg123 - k_rec), np.nan)
    abs_dy = np.where(has_l, np.abs(_safe_slope_diff(py1, pz1, py0, pz0)), np.nan)
    ok_b = (s0_n > 0) & (s1_n > 0) & (s3_n > 0) & np.isfinite(s0_tx) & np.isfinite(s1_tx) & np.isfinite(s3_tx)
    bd0 = np.abs(s1_tx - s0_tx) * (2.0 / 1.5)
    bend_r = np.where(ok_b & (bd0 > 2.0e-4), np.abs(s3_tx - s1_tx) / np.where(bd0 > 2.0e-4, bd0, 1.0), np.nan)

    s0_x, s0_y, s0_z = [np.asarray(st[f"p1__seg0_{a}"], dtype=np.float64) for a in ("x", "y", "z")]
    dz_s0 = np.where(np.isfinite(s0_z) & (s0_z < -1650.0), s0_z - Z_IFT_MM, Z_S0_NOM_MM - Z_IFT_MM)
    x_s0, y_s0 = xi + ((xi - xv) / L_ARM_VN_IFT_MM) * dz_s0, yi + ((yi - yv) / L_ARM_VN_IFT_MM) * dz_s0
    dr_s0 = np.where(has_l & (s0_n > 0) & np.isfinite(s0_x) & np.isfinite(s0_y) & np.isfinite(x_s0) & np.isfinite(y_s0), np.hypot(s0_x - x_s0, s0_y - y_s0), np.nan)

    tight = has_l & (nl >= 7) & np.isfinite(ndof) & (ndof >= 9.0) & np.isfinite(c2) & (c2 < 15.0)
    rel_dp = np.where(np.isfinite(tpz) & np.isfinite(pz0), np.abs(pz0 - tpz) / np.maximum(np.abs(tpz), 1.0), np.inf)
    is_c4 = tight & np.isfinite(pz0) & (pz0 > 100.0) & ((rel_dp > 0.5) | q_misid | (te < 100.0))
    is_c5 = tight & np.isfinite(pz0) & (pz0 > 100.0) & (te >= 100.0) & np.isfinite(thr) & (thr >= 0.7) & (rel_dp <= 0.5) & (~q_misid)
    return {
        "has_lead": has_l, "tight_q": tight, "r_max": rm, "r_ift": ri, "pz0": pz0, "k_rec": k_rec, "k_ratio": k_ratio,
        "q_misid": q_misid, "feedup": feedup, "chi2_ndf": c2,
        "n_meas": np.where(nm >= 0.0, nm, np.nan), "n_holes": np.where(nh >= 0.0, nh, np.nan),
        "abs_dk_seg123": abs_dk, "abs_dthy": abs_dy, "bend_ratio_d12_d0": bend_r, "in_st0": in_s0,
        "n_s0_sides": np.where(ns0 >= 0.0, ns0, np.nan), "dr_s0": dr_s0, "is_c4": is_c4, "is_c5": is_c5,
    }


def _grid_search_shell_guard(
    feat: Mapping[str, np.ndarray], cfg: str, st: Mapping[str, np.ndarray], compute_weighted_roc: Any
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Grid-search `[95, 105] mm` shell-guard edge cut maximizing C4+vn_miss rejection at >= 90% C5 retention."""
    in_sh = (feat["r_max"] >= 95.0) & (feat["r_max"] < 105.0)
    m_c5, m_c4 = in_sh & feat["is_c5"], in_sh & feat["is_c4"]
    n_c5, n_c4 = int(np.count_nonzero(m_c5)), int(np.count_nonzero(m_c4))

    has_vnm, n_vnm = False, 0
    if int(st.get("has_p2_pilot", 0)) == 1 and "p2__r_max" in st:
        u4 = cfg.startswith("4") and ("p2__r_max_4st" in st)
        v_rm = np.asarray(st["p2__r_max_4st" if u4 else "p2__r_max"], dtype=np.float64)
        v_ri = np.asarray(st["p2__r_ift_4st" if u4 else "p2__r_ift"], dtype=np.float64)
        v_pz = np.asarray(st["p2__pz0_4st" if u4 else "p2__pz0_gev"], dtype=np.float64)
        v_p0 = np.asarray(st["p2__p0_4st" if u4 else "p2__p0_gev"], dtype=np.float64)
        v_q = np.asarray(st["p2__charge_4st" if u4 else "p2__charge"], dtype=np.float64)
        v_c2 = np.asarray(st["p2__chi2_ndf_4st" if u4 else "p2__chi2_ndf"], dtype=np.float64)
        v_nm = np.asarray(st["p2__n_meas_4st" if u4 else "p2__n_meas"], dtype=np.float64)
        v_nl = np.asarray(st["p2__n_layers_4st" if u4 else "p2__n_layers"], dtype=np.int32)
        v_nd = (
            np.asarray(st["p2__ndof_4st"], dtype=np.float64) if (u4 and "p2__ndof_4st" in st)
            else ((v_nm - 5.0) if u4 else np.asarray(st["p2__ndof"], dtype=np.float64))
        )
        v_s0 = np.asarray(st["p2__in_st0_4st" if u4 else "p2__in_station0"], dtype=np.int32)
        v_ns0 = np.asarray(st["p2__n_s0_sides_4st" if u4 else "p2__n_hits_st0"], dtype=np.float64)
        v_sc = _compute_mip_down_scint_mask(st["p2__v20_q"], st["p2__v21_q"], st["p2__tim_q_match"], st["p2__ps0_q"], st["p2__ps1_q"])
        k_py1, k_pz1, k_py0 = ("p2__py1_4st", "p2__pz1_4st", "p2__py0_4st") if u4 else ("p2__py1_gev", "p2__pz1_gev", "p2__py0_gev")
        v_dy = np.abs(_safe_slope_diff(st[k_py1], st[k_pz1], st[k_py0], v_pz)) if (k_py1 in st and k_pz1 in st) else np.full(v_rm.size, np.nan)
        v_dk = (
            np.abs((st["p2__seg3_tx"] - st["p2__seg1_tx"]) / K_BEND_D12_RAD_GEV - v_q / np.where(v_p0 > 0.5, v_p0, np.nan))
            if ("p2__seg1_tx" in st and "p2__seg3_tx" in st) else np.full(v_rm.size, np.nan)
        )
        v_m = (
            (np.asarray(st["p2__has_lead_4st" if u4 else "p2__has_lead_track"], dtype=np.int32) != 0)
            & v_sc & (v_nl >= 7) & np.isfinite(v_nd) & (v_nd >= 9.0) & np.isfinite(v_c2) & (v_c2 < 15.0)
            & (v_rm >= 95.0) & (v_rm < 105.0) & (v_pz > 100.0)
            & np.isfinite(st["p2__q0_raw"]) & (st["p2__q0_raw"] < 30.0)
            & np.isfinite(st["p2__q1_raw"]) & (st["p2__q1_raw"] < 30.0)
        )
        n_vnm = int(np.count_nonzero(v_m))
        has_vnm = n_vnm >= 5

    roc_rows: list[dict[str, Any]] = []
    comb = m_c5 | m_c4
    if n_c5 >= 5 and n_c4 >= 5:
        y_sig, w_one = m_c5[comb], np.ones(int(np.count_nonzero(comb)), dtype=np.float64)
        for fn, hi in (("n_meas", True), ("chi2_ndf", False), ("abs_dthy", False), ("abs_dk_seg123", False), ("in_st0", True), ("n_s0_sides", True), ("r_ift", False), ("dr_s0", False)):
            rc = compute_weighted_roc(np.asarray(feat[fn][comb], dtype=np.float64), y_sig, w_one, higher_is_sig=hi)
            roc_rows.append({
                "cfg": cfg, "kind": "single_feature_roc", "label": fn, "auc": rc["auc"], "auc_raw": rc["auc_raw"],
                "c5_retention": rc["sig_ret_50"], "c4_rejection": 0.50, "sig_ret_80_rej": rc["sig_ret_80"],
                "vn_miss_rejection": float("nan"), "n_c5": n_c5, "n_c4": n_c4, "n_vnm": n_vnm,
                "n_meas_min": "", "chi2_ndf_max": "", "abs_dtheta_y_max": "", "abs_dkappa_seg123_max": "",
                "require_in_st0": "", "n_s0_sides_min": "", "r_ift_max_mm": "",
            })

    best: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "apply_r_min_mm": 95.0, "apply_r_max_mm": 105.0, "config": cfg,
        "n_meas_min": 0, "chi2_ndf_max": 15.0, "abs_dtheta_y_max": 1.0e9, "abs_dkappa_seg123_max": 1.0e9,
        "require_in_st0": False, "n_s0_sides_min": 0, "r_ift_max_mm": 105.0,
        "c5_retention": 1.0, "c4_rejection": 0.0, "vn_miss_rejection": 0.0,
        "n_c5_shell": n_c5, "n_c4_shell": n_c4, "n_vnm_shell": n_vnm,
    }
    if n_c5 == 0 or n_c4 == 0:
        return best, roc_rows

    nm5, nm4 = np.nan_to_num(feat["n_meas"][m_c5], nan=-1.0), np.nan_to_num(feat["n_meas"][m_c4], nan=-1.0)
    c25, c24 = feat["chi2_ndf"][m_c5], feat["chi2_ndf"][m_c4]
    dy5, dy4 = feat["abs_dthy"][m_c5], feat["abs_dthy"][m_c4]
    dk5, dk4 = feat["abs_dk_seg123"][m_c5], feat["abs_dk_seg123"][m_c4]
    s05, s04 = feat["in_st0"][m_c5], feat["in_st0"][m_c4]
    ns5, ns4 = np.nan_to_num(feat["n_s0_sides"][m_c5], nan=0.0), np.nan_to_num(feat["n_s0_sides"][m_c4], nan=0.0)
    ri5, ri4 = feat["r_ift"][m_c5], feat["r_ift"][m_c4]

    pts: list[tuple[float, float, float, dict[str, Any]]] = []
    nm_g = (0, 12, 14, 16, 18) if cfg.startswith("4") else (0, 10, 12, 14, 15)
    s0_g = ((False, 0), (True, 2), (True, 4)) if cfg.startswith("4") else ((False, 0),)
    best_obj = -1.0
    for nm_m in nm_g:
        for c2_m in (15.0, 10.0, 6.0, 4.0):
            p5a, p4a = (nm5 >= nm_m) & (c25 <= c2_m), (nm4 >= nm_m) & (c24 <= c2_m)
            for req_s0, ns_m in s0_g:
                p5b = p5a & (s05 == 1) & (ns5 >= ns_m) if req_s0 else p5a
                p4b = p4a & (s04 == 1) & (ns4 >= ns_m) if req_s0 else p4a
                if float(np.mean(p5b)) < 0.80:
                    continue
                for ri_m in (105.0, 100.0, 95.0):
                    p5c, p4c = p5b & (ri5 <= ri_m), p4b & (ri4 <= ri_m)
                    if float(np.mean(p5c)) < 0.80:
                        continue
                    for dy_m in (1.0e9, 0.015, 0.008, 0.004):
                        q5y, q4y = (~np.isfinite(dy5)) | (dy5 <= dy_m), (~np.isfinite(dy4)) | (dy4 <= dy_m)
                        for dk_m in (1.0e9, 0.015, 0.008, 0.004):
                            ret5 = float(np.mean(p5c & q5y & ((~np.isfinite(dk5)) | (dk5 <= dk_m))))
                            rej4 = 1.0 - float(np.mean(p4c & q4y & ((~np.isfinite(dk4)) | (dk4 <= dk_m))))
                            rej_v = float("nan")
                            if has_vnm:
                                pv = (v_nm[v_m] >= nm_m) & (v_c2[v_m] <= c2_m) & (v_ri[v_m] <= ri_m) & ((~np.isfinite(v_dy[v_m])) | (v_dy[v_m] <= dy_m)) & ((~np.isfinite(v_dk[v_m])) | (v_dk[v_m] <= dk_m))
                                if req_s0:
                                    pv = pv & (v_s0[v_m] == 1) & (v_ns0[v_m] >= ns_m)
                                rej_v = 1.0 - float(np.mean(pv))
                            sp = {"n_meas_min": int(nm_m), "chi2_ndf_max": float(c2_m), "abs_dtheta_y_max": float(dy_m), "abs_dkappa_seg123_max": float(dk_m), "require_in_st0": bool(req_s0), "n_s0_sides_min": int(ns_m), "r_ift_max_mm": float(ri_m)}
                            pts.append((ret5, rej4, rej_v, sp))
                            if ret5 >= 0.90:
                                obj = rej4 + (0.25 * rej_v if math.isfinite(rej_v) else 0.0) + 0.05 * ret5
                                if obj > best_obj:
                                    best_obj = obj
                                    best.update(sp)
                                    best.update({"c5_retention": ret5, "c4_rejection": rej4, "vn_miss_rejection": rej_v if math.isfinite(rej_v) else 0.0})

    pts.sort(key=lambda t: (-t[0], -t[1]))
    mx = -1.0
    for ret5, rej4, rej_v, sp in pts:
        if rej4 > mx + 1.0e-6:
            mx = rej4
            roc_rows.append({
                "cfg": cfg, "kind": "pareto_grid", "label": f"nm{sp['n_meas_min']}_c2{sp['chi2_ndf_max']:g}_ri{sp['r_ift_max_mm']:g}",
                "auc": float("nan"), "auc_raw": float("nan"), "c5_retention": ret5, "c4_rejection": rej4,
                "sig_ret_80_rej": float("nan"), "vn_miss_rejection": rej_v, "n_c5": n_c5, "n_c4": n_c4, "n_vnm": n_vnm, **sp,
            })
    return best, roc_rows


def run_p1_5way_study(st: Mapping[str, np.ndarray], compute_weighted_roc: Any, out_p1: Path) -> dict[str, Any]:
    """Run 7-config paired 105 mm study, McNemar/Wilcoxon tests, and shell-guard Pareto scan."""
    out_p1.mkdir(parents=True, exist_ok=True)
    if int(st.get("has_p1_5way", 0)) != 1 or "p1__truth_e_gev" not in st:
        s = {"tool": "s229_p1_5way_105mm", "schema_version": SCHEMA_VERSION, "status": "skipped_no_p1_5way", "has_p1_5way": 0, "shell_guard_cut": None, "shell_guard_cut_3st": None}
        _write_json(out_p1 / "summary.json", s)
        return s

    te = np.asarray(st["p1__truth_e_gev"], dtype=np.float64)
    r_tr = np.asarray(st["p1__truth_r_max_s123"], dtype=np.float64)
    c2p = np.cos(2.0 * np.arctan2(st["p1__truth_st1_y"], st["p1__truth_st1_x"]))
    n_cl0_raw = np.asarray(st["p1__n_clusters0"], dtype=np.float64)
    n_cl0 = np.where(n_cl0_raw >= 0.0, n_cl0_raw, np.nan)
    sc_ok = _compute_mip_down_scint_mask(st["p1__v20_q"], st["p1__v21_q"], st["p1__tim_q_match"], st["p1__ps0_q"], st["p1__ps1_q"])
    feats = {c: _compute_p1_derived_features(st, c) for c in P1_CONFIGS}

    def _med(a: np.ndarray) -> float:
        v = a[np.isfinite(a)]
        return float(np.median(v)) if v.size > 0 else float("nan")

    def _mean_fin(a: np.ndarray) -> float:
        v = a[np.isfinite(a)]
        return float(np.mean(v)) if v.size > 0 else float("nan")

    mrows: list[dict[str, Any]] = []
    for cfg in P1_CONFIGS:
        f = feats[cfg]
        for r_ax, r_arr in (("r_max_reco", f["r_max"]), ("r_max_truth_s123", r_tr)):
            for ish, shl in enumerate(P1_SHELL_LABELS):
                m_sh = np.isfinite(r_arr) & (r_arr >= P1_SHELL_EDGES[ish]) & (r_arr < P1_SHELL_EDGES[ish + 1])
                for ebl, m_eb in (("all", np.ones_like(m_sh)), ("BandL", (te >= 25.0) & (te < 100.0)), ("BandH", te >= 100.0)):
                    for phl, m_ph in (("all", np.ones_like(m_sh)), ("horiz_cos2gt0p5", c2p > 0.5), ("vert_cos2ltm0p5", c2p < -0.5)):
                        md = m_sh & m_eb & m_ph
                        nd = int(np.count_nonzero(md))
                        if nd == 0:
                            continue
                        mr = md & f["has_lead"] & sc_ok
                        nr = int(np.count_nonzero(mr))
                        qm, qml, qmh = _clopper_pearson(float(np.count_nonzero(mr & f["q_misid"])), float(nr))
                        mbl = mr & (te >= 25.0) & (te < 100.0)
                        fu, ful, fuh = _clopper_pearson(float(np.count_nonzero(mbl & f["feedup"])), float(np.count_nonzero(mbl)))
                        krv = f["k_ratio"][mr][np.isfinite(f["k_ratio"][mr])]
                        c2v = f["chi2_ndf"][mr][np.isfinite(f["chi2_ndf"][mr])]
                        mrows.append({
                            "cfg": cfg, "r_axis": r_ax, "shell": shl, "e_band": ebl, "phi_sector": phl,
                            "n_events": nd, "n_reco": nr, "reco_eff": float(nr / nd),
                            "q_misid": qm, "q_misid_lo": qml, "q_misid_hi": qmh,
                            "k_ratio_med": float(np.median(krv)) if krv.size > 0 else float("nan"),
                            "k_ratio_iqr": float(np.percentile(krv, 75) - np.percentile(krv, 25)) if krv.size > 1 else float("nan"),
                            "feedup_25_100": fu, "feedup_lo": ful, "feedup_hi": fuh,
                            "chi2_ndf_med": float(np.median(c2v)) if c2v.size > 0 else float("nan"),
                            "chi2_lt15_frac": float(np.mean(c2v < 15.0)) if c2v.size > 0 else float("nan"),
                            "n_meas_mean": _mean_fin(f["n_meas"][mr]),
                            "n_holes_mean": _mean_fin(f["n_holes"][mr]),
                            "abs_dk_seg123_med": _med(f["abs_dk_seg123"][mr]),
                            "abs_dthy_med": _med(f["abs_dthy"][mr]),
                            "bend_d12_d0_med": _med(f["bend_ratio_d12_d0"][mr]),
                            "in_st0_frac": float(np.mean(f["in_st0"][mr] == 1)) if nr > 0 else float("nan"),
                            "n_s0_sides_mean": _mean_fin(f["n_s0_sides"][mr]),
                            "n_clusters0_mean": _mean_fin(n_cl0[mr]),
                            "dr_s0_med_mm": _med(f["dr_s0"][mr]),
                        })

    _write_tsv(out_p1 / "p1_paired_metrics.tsv", mrows, (
        "cfg", "r_axis", "shell", "e_band", "phi_sector", "n_events", "n_reco", "reco_eff",
        "q_misid", "q_misid_lo", "q_misid_hi", "k_ratio_med", "k_ratio_iqr", "feedup_25_100", "feedup_lo", "feedup_hi",
        "chi2_ndf_med", "chi2_lt15_frac", "n_meas_mean", "n_holes_mean", "abs_dk_seg123_med", "abs_dthy_med",
        "bend_d12_d0_med", "in_st0_frac", "n_s0_sides_mean", "n_clusters0_mean", "dr_s0_med_mm",
    ))

    is_bandl = (te >= 25.0) & (te < 100.0)
    mc_rows: list[dict[str, Any]] = []
    for ca, cb in P1_MCNEMAR_PAIRS:
        fa, fb = feats[ca], feats[cb]
        both = fa["has_lead"] & fb["has_lead"] & sc_ok
        for r_ax, r_arr in (("r_max_truth_s123", r_tr), ("r_max_reco", fa["r_max"])):
            for shl, r_lo, r_hi in (("95-100", 95.0, 100.0), ("100-105", 100.0, 105.0), ("95-105", 95.0, 105.0), ("105-115", 105.0, 115.0)):
                m_sh = both & np.isfinite(r_arr) & (r_arr >= r_lo) & (r_arr < r_hi)
                for ebl, m_eb in (("BandL", is_bandl), ("BandH", te >= 100.0), ("all", np.ones_like(m_sh))):
                    m = m_sh & m_eb
                    npair = int(np.count_nonzero(m))
                    if npair < 5:
                        continue
                    for bn, aa_full, ab_full in (("q_misid", fa["q_misid"], fb["q_misid"]), ("feedup_25_100", fa["feedup"], fb["feedup"]), ("is_c4_bad", fa["is_c4"], fb["is_c4"])):
                        if bn == "feedup_25_100":
                            if ebl == "BandH":
                                continue
                            mb_use = m & is_bandl
                        else:
                            mb_use = m
                        np_b = int(np.count_nonzero(mb_use))
                        if np_b < 5:
                            continue
                        aa, ab = aa_full[mb_use], ab_full[mb_use]
                        n01, n10 = int(np.count_nonzero((~aa) & ab)), int(np.count_nonzero(aa & (~ab)))
                        pv, meth = _exact_mcnemar_pvalue(n01, n10)
                        mc_rows.append({
                            "cfg_a": ca, "cfg_b": cb, "r_axis": r_ax, "shell": shl, "e_band": ebl, "metric": bn,
                            "test_type": f"mcnemar_{meth}", "n_paired": np_b, "n01_a_better": n01, "n10_b_better": n10,
                            "rate_a": float(np.mean(aa)), "rate_b": float(np.mean(ab)),
                            "med_diff_a_minus_b": float(np.mean(aa) - np.mean(ab)), "p_value": pv,
                        })
                    for cn, va, vb in (
                        ("abs_kratio_err", np.abs(fa["k_ratio"][m] - 1.0), np.abs(fb["k_ratio"][m] - 1.0)),
                        ("chi2_ndf", fa["chi2_ndf"][m], fb["chi2_ndf"][m]), ("n_meas", fa["n_meas"][m], fb["n_meas"][m]),
                        ("abs_dthy", fa["abs_dthy"][m], fb["abs_dthy"][m]), ("abs_dk_seg123", fa["abs_dk_seg123"][m], fb["abs_dk_seg123"][m]),
                    ):
                        md_v, pv_w, nnz = _safe_wilcoxon(va, vb)
                        mc_rows.append({
                            "cfg_a": ca, "cfg_b": cb, "r_axis": r_ax, "shell": shl, "e_band": ebl, "metric": cn,
                            "test_type": "wilcoxon_signed_rank", "n_paired": nnz, "n01_a_better": 0, "n10_b_better": 0,
                            "rate_a": _med(va), "rate_b": _med(vb), "med_diff_a_minus_b": md_v, "p_value": pv_w,
                        })

    _write_tsv(out_p1 / "p1_mcnemar_matrix.tsv", mc_rows, (
        "cfg_a", "cfg_b", "r_axis", "shell", "e_band", "metric", "test_type", "n_paired",
        "n01_a_better", "n10_b_better", "rate_a", "rate_b", "med_diff_a_minus_b", "p_value",
    ))

    guard_4r16, roc_4r16 = _grid_search_shell_guard(feats["4r16"], "4r16", st, compute_weighted_roc)
    guard_3r16, roc_3r16 = _grid_search_shell_guard(feats["3r16"], "3r16", st, compute_weighted_roc)
    roc_all = roc_4r16 + roc_3r16
    _write_tsv(out_p1 / "p1_shell_guard_roc.tsv", roc_all, (
        "cfg", "kind", "label", "auc", "auc_raw", "c5_retention", "c4_rejection", "sig_ret_80_rej",
        "vn_miss_rejection", "n_c5", "n_c4", "n_vnm", "n_meas_min", "chi2_ndf_max",
        "abs_dtheta_y_max", "abs_dkappa_seg123_max", "require_in_st0", "n_s0_sides_min", "r_ift_max_mm",
    ))
    summary = {
        "tool": "s229_p1_5way_105mm", "schema_version": SCHEMA_VERSION, "status": "ok", "has_p1_5way": 1,
        "n_events": int(te.size), "configs": list(P1_CONFIGS),
        "shell_guard_cut": guard_4r16, "shell_guard_cut_3st": guard_3r16,
        "n_paired_metric_rows": len(mrows), "n_mcnemar_wilcoxon_rows": len(mc_rows), "n_roc_rows": len(roc_all),
        "metric_rows_cache": mrows, "roc_rows_cache": roc_all,
    }
    _write_json(out_p1 / "summary.json", {k: v for k, v in summary.items() if not k.endswith("_cache")})
    return summary


# ---------------------------------------------------------------------------
# 7. 300-DPI Plotting (Lazy `matplotlib` Agg, Zero TeX / f-string `$` Bugs)
# ---------------------------------------------------------------------------


def _render_p0_figures(
    pools: Mapping[str, Mapping[str, np.ndarray]], kernel_res: Mapping[str, Any], fourier_res: Mapping[str, Any], out_p0: Path
) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    out_p0.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    p3, p4 = np.asarray(kernel_res["params_3st"], dtype=np.float64), np.asarray(kernel_res["params_4st"], dtype=np.float64)
    r_mid = 0.5 * (KERNEL_R_EDGES[:-1] + KERNEL_R_EDGES[1:])

    # Fig 01: 2-Comp Curvature Kernel
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), dpi=300)
    ax = axes[0, 0]
    for arr, sty, col, lbl in ((p3[0, :, 0], "o-", OI["blue"], "3ST Band-L [25,100)"), (p3[1, :, 0], "s--", OI["sky"], "3ST Band-H [100,2000]"), (p4[0, :, 0], "^-", OI["vermilion"], "4ST-KF Band-L [25,100)"), (p4[1, :, 0], "v--", OI["orange"], "4ST-KF Band-H [100,2000]")):
        ax.plot(r_mid, arr, sty, color=col, label=lbl)
    ax.axvline(100.0, color=OI["gray"], ls=":", lw=1.2)
    ax.set(xlabel="r_max_true [mm]", ylabel="Effective curvature scale alpha_eff", title="Curvature Scale Attenuation in Yoke Wall")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(r_mid, p3[0, :, 1] * 1e3, "o-", color=OI["blue"], label="3ST sigma_core [10^-3 GeV^-1]")
    ax.plot(r_mid, p4[0, :, 1] * 1e3, "^-", color=OI["vermilion"], label="4ST sigma_core [10^-3 GeV^-1]")
    ax2 = ax.twinx()
    ax2.plot(r_mid, p3[0, :, 2], "s--", color=OI["green"], label="3ST w_kink (right)")
    ax2.plot(r_mid, p4[0, :, 2], "d--", color=OI["purple"], label="4ST w_kink (right)")
    ax.axvline(100.0, color=OI["gray"], ls=":", lw=1.2)
    ax.set(xlabel="r_max_true [mm]", ylabel="sigma_core [10^-3 GeV^-1]", title="Core Resolution and Student-t Kink Weight (Band-L)")
    ax2.set_ylabel("Kink tail weight w_kink")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper left")

    pool3 = pools["3st"]
    for idx_p, (r_lo, r_hi, rbi, ttl) in enumerate(((0.0, 80.0, 0, "Held-Out 20% Split: Bore [0, 80) mm (Band-L)"), (105.0, 115.0, 4, "Held-Out 20% Split: Yoke [105, 115) mm (Band-L)"))):
        ax = axes[1, idx_p]
        if pool3["k_rec"].size > 0:
            m = ((np.abs(pool3["event_id"]) % 5) == 0) & (pool3["e_true"] < 100.0) & (pool3["r_true"] >= r_lo) & (pool3["r_true"] < r_hi)
            if np.count_nonzero(m) >= 15:
                dk_r = pool3["k_rec"][m] - p3[0, rbi, 0] * pool3["k_true"][m]
                in_rng = dk_r[(dk_r >= -0.04) & (dk_r <= 0.04)]
                if in_rng.size >= 5:
                    h_cnt, _ = ax.hist(in_rng, bins=np.linspace(-0.04, 0.04, 49), density=True, histtype="stepfilled", alpha=0.35, color=OI["blue"], label="Held-out MC")[:2]
                    xg = np.linspace(-0.04, 0.04, 240)
                    kt_med = float(np.median(np.abs(pool3["k_true"][m])))
                    # Symmetric residual density averaged over +/- median |k_tilde|
                    pdf_g = 0.5 * (
                        _kernel_pdf(xg + p3[0, rbi, 0] * kt_med, np.full_like(xg, kt_med), p3[0, rbi])
                        + _kernel_pdf(xg - p3[0, rbi, 0] * kt_med, np.full_like(xg, -kt_med), p3[0, rbi])
                    )
                    ax.plot(xg, pdf_g, "-", color=OI["vermilion"], lw=1.8, label="2-comp Normal + Student-t fit")
                    peak = max(float(np.max(h_cnt)), float(np.max(pdf_g)), 1.0e-2)
                    ax.set_yscale("log")
                    ax.set_ylim(bottom=min(0.2, 0.05 * peak), top=peak * 2.5)
                    ax.legend(fontsize=8)
        ax.set(xlabel="kappa_reco - alpha_eff * kappa_true [GeV^-1]", ylabel="Density [GeV]", title=ttl)
    fig.tight_layout()
    f1 = out_p0 / "fig01_kappa_kernel_2comp.png"
    fig.savefig(f1, dpi=300)
    plt.close(fig)
    saved.append(str(f1))

    # Fig 02: Feed-up & Charge-Flip vs (r, phi) using exact fitted f_wall (no artificial floor!)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=300)
    phis = np.linspace(-math.pi, math.pi, 73)
    k_ref, c_ref = np.full_like(phis, 1.0 / 50.0), np.full_like(phis, 0.9998)
    for rbi, col, lbl in ((3, OI["blue"], "r=102.5 mm"), (4, OI["orange"], "r=110 mm"), (5, OI["vermilion"], "r=122.5 mm"), (6, OI["purple"], "r=140 mm")):
        rm = 0.5 * (KERNEL_R_EDGES[rbi] + KERNEL_R_EDGES[rbi + 1])
        pv = p3[0, rbi]
        fw_val = float(pv[6])
        dk2 = eval_halbach_dkappa_k2(k_ref, np.full_like(phis, rm), phis, np.full_like(phis, fw_val))
        axes[0].plot(np.degrees(phis), _kernel_feedup_prob(k_ref, c_ref, pv, dk=dk2), "-", color=col, lw=1.7, label=f"{lbl} (f_wall={fw_val:.2f})")
        axes[0].plot(np.degrees(phis), _kernel_feedup_prob(k_ref, c_ref, pv), "--", color=col, lw=1.0, alpha=0.7)
        axes[1].plot(np.degrees(phis), _kernel_qflip_prob(k_ref, pv, dk=dk2), "-", color=col, lw=1.7, label=f"{lbl} (f_wall={fw_val:.2f})")
        axes[1].plot(np.degrees(phis), _kernel_qflip_prob(k_ref, pv), "--", color=col, lw=1.0, alpha=0.7)
    axes[0].set(xlabel="Azimuthal angle phi [deg]", ylabel="Feed-up P(pz_reco > 100 | E_true = 50 GeV)", title="Low-E Feed-Up: Halbach k=2 (solid) vs Calypso-Zero (dashed)")
    axes[1].set(xlabel="Azimuthal angle phi [deg]", ylabel="Charge-flip P(q_reco != q_true | E_true = 50 GeV)", title="Charge Mis-ID Azimuthal Modulation in Yoke")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    f2 = out_p0 / "fig02_feedup_qflip_vs_r_phi.png"
    fig.savefig(f2, dpi=300)
    plt.close(fig)
    saved.append(str(f2))

    # Fig 03: Real-Data W1 cos(2*phi) & sin(2*phi) Hardware Test (apples-to-apples D0 1.5 m arm!)
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.6), dpi=300)
    profs = fourier_res.get("profiles_for_plot", {})
    for ri, (rk, rttl) in enumerate((("bore_40_80", "Bore Control [40, 80] mm"), ("yoke_98_150", "Magnet Yoke [98, 150] mm"))):
        pr = profs.get(rk, {})
        for ci, (yk, ek, ylbl) in enumerate((("abs_kappa_mean", "abs_kappa_err", "Mean |kappa_reco| [GeV^-1]"), ("q_ratio", "q_ratio_err", "Charge ratio q_+ / q_-"), ("vkink_mean", "vkink_err", "Vertical kink D0 proxy (1.5 m arm) [rad]"))):
            ax = axes[ri, ci]
            for sk, cc, mk, lb in (("data", OI["black"], "o", "Data W1"), ("mc_zero", OI["blue"], "s", "MC calypso_zero"), ("mc_k2", OI["vermilion"], "^", "MC halbach_k2 pred")):
                bo = pr.get(sk)
                if bo is not None:
                    ok = np.isfinite(bo[yk]) & np.isfinite(bo[ek])
                    if np.any(ok):
                        ax.errorbar(np.degrees(bo["phi_centers"][ok]), bo[yk][ok], yerr=bo[ek][ok], fmt=mk, ms=4, color=cc, capsize=2, label=lb)
            ax.set(xlabel="phi [deg]", ylabel=ylbl, title=rttl)
            if ri == 0 and ci == 0:
                ax.legend(fontsize=8)
    fig.tight_layout()
    f3 = out_p0 / "fig03_data_cos2phi_sin2phi.png"
    fig.savefig(f3, dpi=300)
    plt.close(fig)
    saved.append(str(f3))
    return saved


def _render_p1_figures(p1_res: Mapping[str, Any], out_p1: Path) -> list[str]:
    if int(p1_res.get("has_p1_5way", 0)) != 1:
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    out_p1.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    mrows, rrows = p1_res.get("metric_rows_cache", []), p1_res.get("roc_rows_cache", [])
    cc = {"3u15": OI["gray"], "4u15": OI["sky"], "3r15": OI["blue"], "4r15": OI["green"], "3r16": OI["orange"], "4r16b": OI["purple"], "4r16": OI["vermilion"]}
    xs = np.arange(len(P1_SHELL_LABELS), dtype=np.float64)

    def _ser(cfg: str, eb: str, col: str) -> np.ndarray:
        v = np.full(len(P1_SHELL_LABELS), np.nan)
        for r in mrows:
            if r["cfg"] == cfg and r["r_axis"] == "r_max_truth_s123" and r["e_band"] == eb and r["phi_sector"] == "all":
                v[P1_SHELL_LABELS.index(r["shell"])] = float(r[col]) if r[col] != "" else np.nan
        return v

    # Fig 04: q mis-ID & feed-up across 7 configs
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), dpi=300)
    for cfg in P1_CONFIGS:
        axes[0].plot(xs, _ser(cfg, "all", "q_misid"), "o-", color=cc[cfg], label=cfg)
        axes[1].plot(xs, _ser(cfg, "BandL", "feedup_25_100"), "s-", color=cc[cfg], label=cfg)
    for ax in axes:
        ax.set_xticks(xs)
        ax.set_xticklabels(P1_SHELL_LABELS)
        ax.set_xlabel("r_max_truth_s123 shell [mm]")
        ax.legend(fontsize=8, ncol=2)
    axes[0].set(ylabel="Charge mis-ID fraction", title="7-Config Paired Charge Mis-ID vs Radial Shell")
    axes[1].set(ylabel="Feed-up P(pz_reco > 100 | E_true in [25, 100))", title="7-Config Paired Low-E Feed-Up vs Radial Shell")
    fig.tight_layout()
    f4 = out_p1 / "fig04_p1_qmisid_migration_7cfg.png"
    fig.savefig(f4, dpi=300)
    plt.close(fig)
    saved.append(str(f4))

    # Fig 05: chi2/ndof, n_meas, |dk_seg123|, |dtheta_y|
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.0), dpi=300)
    for ax, col, ttl in (
        (axes[0, 0], "chi2_ndf_med", "Median chi2/ndof"),
        (axes[0, 1], "n_meas_mean", "Mean n_meas"),
        (axes[1, 0], "abs_dk_seg123_med", "Median |kappa_seg123 - kappa_reco| [GeV^-1]"),
        (axes[1, 1], "abs_dthy_med", "Median |Delta_theta_y| [rad]"),
    ):
        for cfg in P1_CONFIGS:
            ax.plot(xs, _ser(cfg, "all", col), "o-", color=cc[cfg], label=cfg)
        ax.set_xticks(xs)
        ax.set_xticklabels(P1_SHELL_LABELS)
        ax.set(xlabel="r_max_truth_s123 shell [mm]", ylabel=ttl, title=ttl)
        ax.legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    f5 = out_p1 / "fig05_p1_chi2_nmeas_sagitta.png"
    fig.savefig(f5, dpi=300)
    plt.close(fig)
    saved.append(str(f5))

    # Fig 06: Station-0 D0-Bridge & Shell-Guard Pareto ROC
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), dpi=300)
    for cfg in P1_CONFIGS:
        axes[0].plot(xs, _ser(cfg, "all", "in_st0_frac"), "o-", color=cc[cfg], label=cfg)
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(P1_SHELL_LABELS)
    axes[0].set(xlabel="r_max_truth_s123 shell [mm]", ylabel="Station-0 attachment fraction (in_st0)", title="Station-0 D0-Bridge Efficiency Across Radial Shells")
    axes[0].legend(fontsize=8, ncol=2)
    ax = axes[1]
    for cfg, col in (("4r16", OI["vermilion"]), ("3r16", OI["blue"])):
        pts = sorted([(float(r["c5_retention"]), float(r["c4_rejection"])) for r in rrows if r["cfg"] == cfg and r["kind"] == "pareto_grid"])
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=col, lw=1.6, label=f"{cfg} Pareto frontier")
    cut4 = p1_res.get("shell_guard_cut")
    if isinstance(cut4, Mapping):
        ax.scatter([float(cut4.get("c5_retention", 1.0))], [float(cut4.get("c4_rejection", 0.0))], marker="*", s=180, color=OI["black"], zorder=10, label="Chosen 4r16 shell guard")
    ax.axvline(0.90, color=OI["gray"], ls="--", lw=1.1, label="90% C5 floor")
    ax.set(xlabel="C5 good-muon retention in [95, 105] mm", ylabel="C4 mis-measured / feed-up rejection in [95, 105] mm", title="Shell-Guard Edge-Cut Pareto ROC ([95, 105] mm Only)", xlim=(0.78, 1.02), ylim=(-0.02, 1.02))
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    f6 = out_p1 / "fig06_p1_s0_bridge_guard_roc.png"
    fig.savefig(f6, dpi=300)
    plt.close(fig)
    saved.append(str(f6))
    return saved


# ---------------------------------------------------------------------------
# 8. Stage RUN & CLI Entry Point
# ---------------------------------------------------------------------------


def stage_run(args: argparse.Namespace) -> dict[str, Any]:
    """Run P0 (yoke kernel + streaming data cos(2*phi) test + low-E migration) and P1 (5-way + shell guard)."""
    import s227_unified_bkg_engine as bkg_mod
    from s228_p2_bfake_and_p3_rpz import compute_weighted_roc

    t0 = time.perf_counter()
    cdir = Path(args.cache_dir)
    staged_npz = Path(args.staged_npz) if args.staged_npz else (cdir / "s229_wp2_staged.npz")
    s227_soa_dir = Path(args.s227_soa_dir) if args.s227_soa_dir else (cdir / "s227_soa")
    out_p0, out_p1 = Path(args.out_p0), Path(args.out_p1)
    out_p0.mkdir(parents=True, exist_ok=True)
    out_p1.mkdir(parents=True, exist_ok=True)
    if not staged_npz.is_file():
        raise FileNotFoundError(f"Missing staged NPZ from --stage extract: {staged_npz}")
    with np.load(staged_npz, allow_pickle=False) as z:
        st = {k: z[k] for k in z.files}

    calib = json.loads(DEFAULT_CALIB_JSON.read_text(encoding="utf-8")) if DEFAULT_CALIB_JSON.is_file() else None
    blinding_leaked_data_2526 = 0
    blinding_audit: dict[str, Any] = {}
    soa: dict[str, Any] = {}
    genie_norm_audit: dict[str, Any] = {}
    if (s227_soa_dir / "s227_soa_manifest.json").is_file():
        soa = bkg_mod.load_s227_soa(s227_soa_dir, streams=("data_wide", "data_vault", "genie_v7"), calib=calib, enforce_blinding=True)
        # Normalize `soa["genie_v7"]["weight"]` in-place to 335.92 fb^-1 (returns dict[str, float]!)
        if soa.get("genie_v7"):
            genie_norm_audit = bkg_mod.normalize_mc_phys_weights_to_335p92_fb(soa, calib)
        vg_off = bkg_mod.extract_vetogm_offsets_map(calib)
        for dkey in ("data_wide", "data_vault"):
            ds = soa.get(dkey)
            if ds and len(ds.get("pz0_gev", ())) > 0:
                # Chunked guard audit keeps peak RAM < 0.5 GB on 62M-row data_vault
                n_tot = int(len(ds["pz0_gev"]))
                n_leak_d = 0
                g_ver = ""
                for i0 in range(0, n_tot, STREAM_CHUNK_ROWS):
                    i1 = min(i0 + STREAM_CHUNK_ROWS, n_tot)
                    sub = {ck: cv[i0:i1] for ck, cv in ds.items()}
                    rep = bkg_mod.Stage227AtlasBlindingGuard.evaluate(
                        sub, vetogm_offsets=vg_off, is_vault_stream=(dkey == "data_vault"),
                        abort_on_leak=True, return_masks=False, label=f"s229_wp2:{dkey}[{i0}:{i1}]",
                    )
                    n_leak_d += int(rep["blinding_leaked_data"])
                    g_ver = str(rep["blinding_guard_version"])
                blinding_leaked_data_2526 += n_leak_d
                blinding_audit[dkey] = {"n_checked": n_tot, "blinding_leaked_data": n_leak_d, "guard_version": g_ver}
        if blinding_leaked_data_2526 != 0:
            raise RuntimeError(f"BLINDING VIOLATION: blinding_leaked_data_2526={blinding_leaked_data_2526}")
        gc.collect()

    p1_res = run_p1_5way_study(st, compute_weighted_roc, out_p1)
    p1_figs = _render_p1_figures(p1_res, out_p1)
    pools = _collect_p0_mc_pools(st)
    kernel_res = run_p0_kernel_fit(st, pools, cdir, out_p0)
    fourier_res = run_p0_fourier_test(st, pools, soa, bkg_mod, out_p0)
    flux_path = Path(args.flux_calib) if args.flux_calib else None
    mig_res = run_p0_lowE_migration_table(
        st, soa, calib, bkg_mod, kernel_res, fourier_res, flux_path,
        p1_res.get("shell_guard_cut_3st"), p1_res.get("shell_guard_cut"), out_p0,
    )
    p0_figs = _render_p0_figures(pools, kernel_res, fourier_res, out_p0)

    wall_s = time.perf_counter() - t0
    p0_summary = {
        "tool": "s229_p0_yoke_resp", "schema_version": SCHEMA_VERSION, "wall_s": round(wall_s, 3),
        "blinding_leaked_data_2526": int(blinding_leaked_data_2526), "blinding_audit": blinding_audit,
        "genie_norm_audit": genie_norm_audit,
        "inputs": {
            "staged_npz": str(staged_npz), "s227_soa_dir": str(s227_soa_dir),
            "flux_calib": str(flux_path) if flux_path else None,
            "has_mc_fake": int(st.get("has_mc_fake", 0)), "has_p1_5way": int(st.get("has_p1_5way", 0)),
            "has_p2_pilot": int(st.get("has_p2_pilot", 0)), "has_data2224_vr1": int(st.get("has_data2224_vr1", 0)),
        },
        "physics_constants": {
            "r_in_mm": R_IN_MM, "r_out_mm": R_OUT_MM, "by0_t": BY0_T, "b_rem_t": B_REM_T,
            "calypso_zero_b_t": CALYPSO_ZERO_B_T,
            "lumi_2224_fb": float(sum(bkg_mod.RUN22_24_GEOM_LUMI_FB.values())),
            "lumi_run3_fb": float(sum(bkg_mod.RUN3_GEOM_LUMI_FB.values())),
        },
        "kernel_export": {
            "path": kernel_res["kernel_npz"], "schema_version": SCHEMA_VERSION,
            "r_edges_mm": KERNEL_R_EDGES.tolist(), "e_band_edges_gev": KERNEL_E_EDGES.tolist(),
            "param_names": list(KERNEL_PARAM_NAMES), "dth_param_names": list(KERNEL_DTH_NAMES),
            "val_summary": kernel_res["val_summary"],
        },
        "fourier_hardware_test": {k: v for k, v in fourier_res.items() if k != "profiles_for_plot"},
        "lowE_migration": mig_res, "figures_p0": p0_figs, "figures_p1": p1_figs,
    }
    _write_json(out_p0 / "summary.json", p0_summary)
    gc.collect()
    print(f"[s229_wp2 run] Done in {wall_s:.2f} s; blinding_leaked_data_2526={blinding_leaked_data_2526}; kernel={kernel_res['kernel_npz']}")
    return p0_summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 229 WP2: P0 Halbach Yoke Response + P1 5-Way 105 mm Paired Study")
    p.add_argument("--stage", choices=("extract", "run"), required=True)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--staged-npz", type=Path, default=None)
    p.add_argument("--s227-soa-dir", type=Path, default=None)
    p.add_argument("--mc-root", type=Path, default=None)
    p.add_argument("--p1-root", type=Path, default=None)
    p.add_argument("--pilot-root", type=Path, default=None)
    p.add_argument("--data2224-root", type=Path, default=None)
    p.add_argument("--require-full", action="store_true")
    p.add_argument("--flux-calib", type=Path, default=None)
    p.add_argument("--out-p0", type=Path, default=DEFAULT_OUT_P0)
    p.add_argument("--out-p1", type=Path, default=DEFAULT_OUT_P1)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.stage == "extract":
        stage_extract(args)
    else:
        stage_run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
