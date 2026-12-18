#!/usr/bin/env python3
"""
Stage 228 WP4 — P2 B_fake 95–105 mm Dissection & P3 Exact Apples-to-Apples
Baselines + Monotone R(p_z, theta) & 3-DOF R(p_z, theta, phi, q, era) under 2-Fold CV.

Strict Environment Isolation:
  - `--stage extract` (Env A LCG_109, lazy `import uproot`, ZERO `import ROOT`):
    streams `s228_data2224_merged.root`, `s228_mc_merged.root` (`t_mc_fake`),
    `s228_e4st_merged.root`, `stage16_matrix` (`<= 100` `mc24_mu_merge` + `<= 60`
    `gun_mu_{3st,4st}` shards), and `stage15` (`<= 30` shards) into
    `/tmp/xcheng_s228_cache/s228_wp4_staged.npz`.
  - `--stage run` (Env A or Env B, ZERO `import ROOT`, ZERO `import uproot`):
    loads staged `.npz` + `s227_soa` + WP2 `summary.json` + WP3 `bgeom_cell_lut.npz`
    + `s227_unified_bkg_engine` / `s227_sat_gpu_scanner` (read-only reuse!), runs
    P2a..P2d & P3, writes all 6 TSVs, `summary.json`, and 5 300-DPI PNGs under
    `workbook/stage228_study/p2_p3/`.

Blinding Contract:
  - ZERO 2025-26 SR Data counts computed or printed (strict Asimov MC + unblinded
    2022-24 back data + blinded-guard-checked outer CR / `~PASS_KIN_SR_NOM` only).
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
os.environ["MPLBACKEND"] = "Agg"

import argparse
import csv
import gc
import glob
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta as scipy_beta
from scipy.stats import chi2 as scipy_chi2

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

SCHEMA_VERSION = 22804

# Exact `h_bfake_cr` axes locked to `s228_phys_and_mc_extractor.cxx:1303-1307`
BFAKE_RMAX_EDGES = np.array(
    [0.0, 70.0, 85.0, 95.0, 100.0, 105.0, 115.0, 125.0, 135.0, 150.0, 165.0, 180.0, 200.0, 220.0],
    dtype=np.float64,
)
BFAKE_RIFT_EDGES = np.array([0.0, 80.0, 95.0, 105.0, 120.0, 165.0], dtype=np.float64)
BFAKE_TH_EDGES = np.array([0.0, 15.0, 25.0, 35.0, 45.0, 100.0], dtype=np.float64)
BFAKE_PZ_EDGES = np.array([25.0, 45.0, 60.0, 80.0, 100.0, 125.0, 150.0, 200.0, 400.0, 1.0e9], dtype=np.float64)
BFAKE_SHAPE = (13, 5, 5, 9, 2, 3, 2)  # (r_max, r_ift, theta, pz, qual, vn_cat, scint) = 35,100
BCK_TOF_EDGES = np.linspace(-40.0, 20.0, 61, dtype=np.float64)

# P2b 5-class MC truth radial bins & labels
MC5_RMAX_EDGES = np.array([0.0, 85.0, 95.0, 100.0, 105.0, 115.0, 135.0, 165.0], dtype=np.float64)
MC5_RMAX_LABELS = ("0-85", "85-95", "95-100", "100-105", "105-115", "115-135", "135-165")
MC5_FAMILIES = ("GENIE", "FLUKA", "PG")
MC5_CLASSES = (
    "C1_combinatorial",
    "C2_duplicate_split_rev",
    "C3_secondary_material",
    "C4_muon_mismeas_p",
    "C5_good_muon",
)
MC5_QUALS = ("tight", "loose")
C3_PDG_LABELS = ("pi", "e", "K", "p", "other")

# P3 optimization grid
P3_R_CANDS = np.array([85.0, 95.0, 100.0, 105.0, 110.0, 115.0, 120.0, 125.0, 135.0], dtype=np.float64)
P3_R_SHELL_EDGES = np.concatenate(([0.0], P3_R_CANDS))
P3_PZ_EDGES = np.array([100.0, 200.0, 400.0, 800.0, 1.0e9], dtype=np.float64)
P3_PZ_CENTERS = np.array([150.0, 300.0, 600.0, 1200.0], dtype=np.float64)
P3_PZ_LABELS = ("100-200", "200-400", "400-800", ">=800")
P3_TH_EDGES = np.array([0.0, 10.0, 18.0, 35.0], dtype=np.float64)
P3_TH_CENTERS = np.array([5.0, 14.0, 26.5], dtype=np.float64)
P3_TH_LABELS = ("0-10", "10-18", "18-35")
P3_PHI_EDGES = np.linspace(-math.pi, math.pi, 9, dtype=np.float64)
P3_PHI_CENTERS = 0.5 * (P3_PHI_EDGES[:-1] + P3_PHI_EDGES[1:])

# Okabe-Ito colorblind-safe palette
OI = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#111111",
    "gray": "#777777",
}

DEFAULT_DATA2224_ROOT = Path("/tmp/xcheng_s228_cache/s228_data2224_merged.root")
DEFAULT_MC_ROOT = Path("/tmp/xcheng_s228_cache/s228_mc_merged.root")
DEFAULT_E4ST_ROOT = Path("/tmp/xcheng_s228_cache/s228_e4st_merged.root")
DEFAULT_STAGE16_DIR = Path("/eos/home-x/xcheng/FASER/geoRotation_test_results/stage16_matrix")
DEFAULT_STAGE15_DIR = Path("/eos/home-x/xcheng/FASER/geoRotation_test_results/stage15_fasernu04_material")
DEFAULT_STAGED_NPZ = Path("/tmp/xcheng_s228_cache/s228_wp4_staged.npz")
DEFAULT_S227_SOA_DIR = Path("/tmp/xcheng_s228_cache/s227_soa")
DEFAULT_CALIB_JSON = REPO_DIR / "workbook/stage227_study/hardware_and_flux/s227_hardware_and_flux_calib.json"
DEFAULT_TRANSFER_4ST = REPO_DIR / "workbook/stage226_study/georot_4st_pilot/transfer_tensors_4st.json"
DEFAULT_WP_FREEZE_S227 = REPO_DIR / "workbook/stage227_study/atlas_and_benchmark/wp_freeze_comparison.tsv"
DEFAULT_WP2_SUMMARY = REPO_DIR / "workbook/stage228_study/p0_ben_ineff/summary.json"
DEFAULT_WP3_SUMMARY = REPO_DIR / "workbook/stage228_study/p1_epsreco_vr/summary.json"
DEFAULT_BGEOM_LUT = Path("/tmp/xcheng_s228_cache/bgeom_cell_lut.npz")
DEFAULT_OUT_DIR = REPO_DIR / "workbook/stage228_study/p2_p3"


# ---------------------------------------------------------------------------
# 1. Generic Statistical, I/O & Geometry Helpers
# ---------------------------------------------------------------------------

def _safe_float(val: Any, default: float = float("nan")) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _compute_truth_rapidity_los(st: Mapping[str, np.ndarray], mask: np.ndarray) -> np.ndarray:
    """Exact LOS neutrino rapidity matching `UnifiedConsumers.h:128-176` (`ca`, `-12.3 mm`)."""
    vx = np.asarray(st["truth_vx_mm"][mask], dtype=np.float64)
    vy = np.asarray(st["truth_vy_mm"][mask], dtype=np.float64)
    n = vx.size
    run = np.asarray(st["run"][mask], dtype=np.int32) if "run" in st else np.zeros(n, dtype=np.int32)
    ca_def = np.where(((run >= 200080) & (run <= 200090)) | ((run >= 200104) & (run <= 200115)), -160.0, 150.0)
    if "crossing_angle" in st:
        ca_raw = np.asarray(st["crossing_angle"][mask], dtype=np.float64)
        ca = np.where(np.isfinite(ca_raw) & (np.abs(ca_raw) > 1.0e-6), ca_raw, ca_def)
    else:
        ca = ca_def
    y_los = 480000.0 * np.tan(ca * 1.0e-6) - 12.3
    r_rel = np.hypot(vx, vy - y_los)
    valid = np.isfinite(vx) & np.isfinite(vy)
    theta = np.arctan2(np.maximum(r_rel, 1.0e-9), 480000.0)
    return np.where(~valid, np.nan, np.where(r_rel <= 0.0, 20.0, -np.log(np.tan(0.5 * theta))))


def garwood_upper(k: float, cl: float = 0.90) -> float:
    kf = max(0.0, float(k))
    return float(0.5 * scipy_chi2.ppf(cl, 2.0 * (kf + 1.0)))


def clopper_pearson_ci(k: float, n: float, cl: float = 0.682689492) -> tuple[float, float]:
    nf = max(float(n), 0.0)
    kf = min(max(float(k), 0.0), nf)
    if nf <= 0.0:
        return 0.0, 1.0
    alpha = 0.5 * (1.0 - cl)
    lo = 0.0 if kf <= 0.0 else float(scipy_beta.ppf(alpha, kf, nf - kf + 1.0))
    hi = 1.0 if kf >= nf else float(scipy_beta.ppf(1.0 - alpha, kf + 1.0, nf - kf))
    return lo, hi


def kish_neff(sum_w: float, sum_w2: float) -> float:
    if sum_w <= 0.0 or sum_w2 <= 0.0:
        return 0.0
    return float((sum_w * sum_w) / sum_w2)


def r_wafer_sct_mm(phi_rad: np.ndarray | float) -> np.ndarray:
    """Analytic 8-module ATLAS SCT active wafer outer envelope (arXiv:2112.01116)."""
    ph = np.asarray(phi_rad, dtype=np.float64)
    rx = 128.1 / np.maximum(np.abs(np.cos(ph)), 1.0e-6)
    ry = 127.12 / np.maximum(np.abs(np.sin(ph)), 1.0e-6)
    return np.minimum(np.minimum(rx, ry), 135.0)


def compute_weighted_roc(
    scores: np.ndarray,
    is_sig: np.ndarray,
    weights: np.ndarray,
    *,
    higher_is_sig: bool = True,
) -> dict[str, float]:
    """Exact weighted ROC AUC & signal retention at 50% / 80% fake rejection."""
    sc = np.asarray(scores, dtype=np.float64)
    y = np.asarray(is_sig, dtype=bool)
    w = np.asarray(weights, dtype=np.float64)
    ok = np.isfinite(sc) & np.isfinite(w) & (w > 0.0)
    sc, y, w = sc[ok], y[ok], w[ok]
    if sc.size < 4 or (not np.any(y)) or (not np.any(~y)):
        return {"auc": float("nan"), "auc_raw": float("nan"), "sig_ret_50": float("nan"),
                "sig_ret_80": float("nan"), "n_sig": float(np.sum(y)), "n_bkg": float(np.sum(~y))}
    s_eff = sc if higher_is_sig else -sc
    order = np.argsort(-s_eff, kind="mergesort")
    s_ord, y_ord, w_ord = s_eff[order], y[order], w[order]
    ws = np.where(y_ord, w_ord, 0.0)
    wb = np.where(~y_ord, w_ord, 0.0)
    tot_s = float(np.sum(ws))
    tot_b = float(np.sum(wb))
    if tot_s <= 0.0 or tot_b <= 0.0:
        return {"auc": float("nan"), "auc_raw": float("nan"), "sig_ret_50": float("nan"),
                "sig_ret_80": float("nan"), "n_sig": float(np.sum(y)), "n_bkg": float(np.sum(~y))}
    # Collapse tied score groups so AUC and operating points are exact for discrete features
    tie_ends = np.flatnonzero(np.diff(s_ord) != 0.0)
    idx_end = np.concatenate((tie_ends, [s_ord.size - 1]))
    tpr = np.concatenate(([0.0], np.cumsum(ws)[idx_end] / tot_s))
    fpr = np.concatenate(([0.0], np.cumsum(wb)[idx_end] / tot_b))
    auc_raw = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    # Orient ROC so AUC >= 0.5 for ranking, while keeping auc_raw for sign audit
    if auc_raw < 0.5:
        tpr_u = 1.0 - tpr[::-1]
        fpr_u = 1.0 - fpr[::-1]
        auc = 1.0 - auc_raw
    else:
        tpr_u, fpr_u, auc = tpr, fpr, auc_raw
    sig_ret_50 = float(np.interp(0.50, fpr_u, tpr_u))
    sig_ret_80 = float(np.interp(0.20, fpr_u, tpr_u))
    return {
        "auc": auc,
        "auc_raw": auc_raw,
        "sig_ret_50": sig_ret_50,
        "sig_ret_80": sig_ret_80,
        "n_sig": float(np.sum(y)),
        "n_bkg": float(np.sum(~y)),
    }


def _write_tsv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fieldnames), delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating,)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_sanitize_json(obj), indent=2, sort_keys=False, allow_nan=False) + "\n", encoding="utf-8")


def _sample_id_to_family(sample_id: np.ndarray) -> np.ndarray:
    """Map WP1 `sample_id`: 301-304 -> 0 (GENIE), 201-203 -> 1 (FLUKA), 101-107 -> 2 (PG)."""
    sid = np.asarray(sample_id, dtype=np.int32)
    fam = np.full(sid.shape, -1, dtype=np.int8)
    fam[(sid >= 300) & (sid < 400)] = 0
    fam[(sid >= 200) & (sid < 300)] = 1
    fam[(sid >= 100) & (sid < 200)] = 2
    return fam


def _classify_mc_5class_batch(arr: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """
    Exhaustive mutually exclusive 5-class MC truth partition on a chunk containing
    complete `(sample_id, entry)` events:
      0: C1_combinatorial (`truth_hit_ratio < 0.7` or unmatched `bc_key <= 0`)
      1: C2_duplicate_split_rev (matched, duplicate rank >= 1 on `(sample_id, entry, bc_key)` OR `z0 > z1`)
      2: C3_secondary_material (unique matched, `|truth_pdg| != 13`)
      3: C4_muon_mismeas_p (unique matched `|truth_pdg| == 13`, `|pz0 - truth_pz|/max(|truth_pz|,1) > 0.5`
                            OR charge-flip OR `truth_pz < 50 -> pz0 > 100` OR non-finite `truth_pz`)
      4: C5_good_muon (remaining unique matched well-measured `|truth_pdg| == 13`)
    """
    n = int(len(arr["pz0"]))
    sid = np.asarray(arr["sample_id"], dtype=np.uint64)
    ent = np.asarray(arr["entry"], dtype=np.uint64)
    hr = np.asarray(arr["truth_hit_ratio"], dtype=np.float64)
    tbc = np.asarray(arr["truth_bc"], dtype=np.int64)
    # Use track's own truth_bc directly (cxx already falls back to scBc if vTkBc absent; avoids pBc=scBc overwriting G4 secondaries!)
    bc_key = tbc
    tpdg = np.asarray(arr["truth_pdg"], dtype=np.int32)
    tpz = np.asarray(arr["truth_pz"], dtype=np.float64)
    tq = np.asarray(arr["truth_q"], dtype=np.int8)
    pz0 = np.asarray(arr["pz0"], dtype=np.float64)
    q_rec = np.asarray(arr["charge"], dtype=np.int8)
    z0 = np.asarray(arr["z0"], dtype=np.float64)
    z1 = np.asarray(arr["z1"], dtype=np.float64)

    c1 = (~np.isfinite(hr)) | (hr < 0.7) | (bc_key <= 0)
    is_rev = np.isfinite(z0) & np.isfinite(z1) & (z0 > z1)

    # Exact duplicate rank within `(sample_id, entry, bc_key)` among matched tracks (highest pz0 -> rank 0)
    is_dup = np.zeros(n, dtype=bool)
    idx_m = np.flatnonzero(~c1)
    if idx_m.size > 1:
        neg_pz = np.where(np.isfinite(pz0[idx_m]), -pz0[idx_m], 1.0e30)
        ord_m = np.lexsort((neg_pz, bc_key[idx_m], ent[idx_m], sid[idx_m]))
        s_i = idx_m[ord_m]
        same_prev = (
            (sid[s_i[1:]] == sid[s_i[:-1]])
            & (ent[s_i[1:]] == ent[s_i[:-1]])
            & (bc_key[s_i[1:]] == bc_key[s_i[:-1]])
        )
        is_dup[s_i[1:][same_prev]] = True

    c2 = (~c1) & (is_dup | is_rev)
    c3 = (~c1) & (~c2) & (np.abs(tpdg) != 13)
    rel_dp = np.where(np.isfinite(tpz) & np.isfinite(pz0), np.abs(pz0 - tpz) / np.maximum(np.abs(tpz), 1.0), np.inf)
    q_flip = (q_rec != 0) & (tq != 0) & (q_rec != tq)
    ghost_50_100 = np.isfinite(tpz) & (tpz < 50.0) & np.isfinite(pz0) & (pz0 > 100.0)
    c4 = (~c1) & (~c2) & (~c3) & ((~np.isfinite(tpz)) | (~np.isfinite(pz0)) | (rel_dp > 0.5) | q_flip | ghost_50_100)
    c5 = (~c1) & (~c2) & (~c3) & (~c4)

    cls = np.full(n, 4, dtype=np.int8)
    cls[c1] = 0
    cls[c2] = 1
    cls[c3] = 2
    cls[c4] = 3
    cls[c5] = 4

    # Diagnostic flags
    x1, y1 = np.asarray(arr["x_st1"], dtype=np.float64), np.asarray(arr["y_st1"], dtype=np.float64)
    x2, y2 = np.asarray(arr["x_st2"], dtype=np.float64), np.asarray(arr["y_st2"], dtype=np.float64)
    x3, y3 = np.asarray(arr["x_st3"], dtype=np.float64), np.asarray(arr["y_st3"], dtype=np.float64)
    r_max = np.asarray(arr["r_max"], dtype=np.float64)
    r_st = np.fmax(
        np.fmax(np.hypot(x1, y1), np.hypot(x2, y2)),
        np.hypot(x3, y3),
    )
    wall_punch = (np.isfinite(r_st) & (r_st > 100.0)) | (np.isfinite(r_max) & (r_max > 100.0))
    return {
        "cls": cls,
        "wall_punch": wall_punch,
        "ghost_50_100": (~c1) & (~c2) & (np.abs(tpdg) == 13) & ghost_50_100,
        "q_flip": (~c1) & (~c2) & (np.abs(tpdg) == 13) & q_flip,
    }


# ---------------------------------------------------------------------------
# 2. Stage EXTRACT (Env A LCG_109 — lazy `import uproot`, ZERO `import ROOT`)
# ---------------------------------------------------------------------------

def stage_extract(args: argparse.Namespace) -> dict[str, Any]:
    """Extract all ROOT inputs into a compact, Env-B-safe `.npz` bundle."""
    import uproot  # Strictly lazy import in Env A ONLY!

    t0 = time.perf_counter()
    out: dict[str, Any] = {"schema_version": np.array(SCHEMA_VERSION, dtype=np.int32)}

    # 1. Unprescaled 2022-24 Data B_fake CR + backward-TOF histograms
    if args.data2224_root.is_file():
        with uproot.open(args.data2224_root) as f:
            for k in ("w0", "w1", "w2"):
                vals = np.asarray(f[f"bfake/h_bfake_cr_{k}"].values(flow=False), dtype=np.float64)
                if vals.size != int(np.prod(BFAKE_SHAPE)):
                    raise ValueError(f"h_bfake_cr_{k} size {vals.size} != {int(np.prod(BFAKE_SHAPE))}")
                out[f"data_bfake_{k}"] = vals.reshape(BFAKE_SHAPE)
            tof_t = np.zeros((3, 60, 117), dtype=np.float64)
            tof_l = np.zeros((3, 60, 117), dtype=np.float64)
            for ie, era in enumerate(("2223", "24nocn", "24cn")):
                tof_t[ie] = np.asarray(f[f"bfake/h_bck_tof_{era}"].values(flow=False), dtype=np.float64)
                tof_l[ie] = np.asarray(f[f"bfake/h_bck_tof_loose_{era}"].values(flow=False), dtype=np.float64)
            out["data_bck_tof_tight"] = tof_t
            out["data_bck_tof_loose"] = tof_l
            out["has_data2224"] = np.array(1, dtype=np.int8)
    else:
        out["has_data2224"] = np.array(0, dtype=np.int8)

    # 2. Stream `t_mc_fake` -> exact 5-class partition + compact discriminator pool
    mc5_w = np.zeros((3, 2, 7, 5), dtype=np.float64)      # (fam, qual, r_bin, class)
    mc5_raw = np.zeros((3, 2, 7, 5), dtype=np.int64)
    mc5_c3_pdg = np.zeros((3, 2, 7, 5), dtype=np.float64) # (pi, e, K, p, other)
    mc5_diag = np.zeros((3, 2, 7, 3), dtype=np.float64)   # (wall_punch, ghost_50_100, q_flip)

    disc_cols = (
        "fam", "r_band", "cls", "w", "in_st0", "n_cl0", "has_hitset", "hole_proxy",
        "hitset_pop", "chi2_ndf", "n_layers", "ndof", "sagitta_kink", "bend_sign",
        "calo_q", "ps_sum", "long_tracks",
    )
    disc_cap_per_cell = 50_000  # deterministic uniform reservoir per (fam, r_band) across all shards
    disc_res: dict[tuple[int, int], dict[str, Any]] = {
        (fi, rb): {"n_seen": 0, "keys": np.zeros(0, dtype=np.float64), "data": {c: np.zeros(0, dtype=np.float32) for c in disc_cols}}
        for fi in range(3) for rb in range(2)
    }
    rng_disc = np.random.default_rng(22804)

    mc_branches = [
        "sample_id", "entry", "weight", "prescale", "has_hitset", "has_down_veto",
        "truth_hit_ratio", "truth_bc", "truth_part_bc", "truth_pdg", "truth_pz", "truth_q",
        "pz0", "p0", "p1", "r_max", "tx_v2", "tx_ps", "charge", "n_layers", "ndof",
        "chi2_ndf", "hit_set", "in_st0", "n_cl0", "z0", "z1",
        "x_st1", "y_st1", "x_st2", "y_st2", "x_st3", "y_st3",
        "v20_q", "v21_q", "tim_q", "ps0_q", "ps1_q", "calo_q", "long_tracks",
    ]
    if args.mc_root.is_file():
        with uproot.open(args.mc_root) as f:
            tree = f["t_mc_fake"]
            carry: dict[str, np.ndarray] | None = None
            for chunk in tree.iterate(mc_branches, step_size="180 MB", library="np"):
                if carry is not None:
                    chunk = {k: np.concatenate((carry[k], chunk[k])) for k in mc_branches}
                    carry = None
                n_c = int(len(chunk["pz0"]))
                if n_c == 0:
                    continue
                # Carry over trailing `(sample_id, entry)` event so duplicate rank never splits across chunks
                last_sid, last_ent = chunk["sample_id"][-1], chunk["entry"][-1]
                same_last = (chunk["sample_id"] == last_sid) & (chunk["entry"] == last_ent)
                if np.all(same_last):
                    carry = chunk
                    continue
                first_tail = int(n_c - np.argmax((~same_last)[::-1]))
                if 0 < first_tail < n_c:
                    carry = {k: chunk[k][first_tail:] for k in mc_branches}
                    proc = {k: chunk[k][:first_tail] for k in mc_branches}
                else:
                    proc = chunk
                _accum_mc_fake_chunk(proc, mc5_w, mc5_raw, mc5_c3_pdg, mc5_diag, disc_res, disc_cap_per_cell, rng_disc)
            if carry is not None and len(carry["pz0"]) > 0:
                _accum_mc_fake_chunk(carry, mc5_w, mc5_raw, mc5_c3_pdg, mc5_diag, disc_res, disc_cap_per_cell, rng_disc)
        out["has_mc_fake"] = np.array(1, dtype=np.int8)
    else:
        out["has_mc_fake"] = np.array(0, dtype=np.int8)

    out["mc5_w"] = mc5_w
    out["mc5_raw"] = mc5_raw
    out["mc5_c3_pdg"] = mc5_c3_pdg
    out["mc5_diag"] = mc5_diag
    for slot in disc_res.values():
        n_kept = int(slot["keys"].size)
        if n_kept > 0 and int(slot["n_seen"]) > n_kept:
            slot["data"]["w"] = slot["data"]["w"] * np.float32(float(slot["n_seen"]) / float(n_kept))
    for c in disc_cols:
        dt = np.int8 if c in ("fam", "r_band", "cls", "in_st0", "has_hitset") else np.float32
        parts = [disc_res[(fi, rb)]["data"][c] for fi in range(3) for rb in range(2) if disc_res[(fi, rb)]["keys"].size > 0]
        out[f"disc_{c}"] = np.concatenate(parts).astype(dt) if parts else np.zeros(0, dtype=dt)

    # 3. E4ST merged (`s228_e4st_merged.root`) — decoupled `r_max_s123_4st` vs coupled `r_max_4st`
    if args.e4st_root.is_file():
        with uproot.open(args.e4st_root) as f:
            t4 = f["s228_e4st"]
            br4 = [
                "truth_pz_gev", "has_lead_track", "r_max", "r_ift", "pz0_gev", "truth_hit_ratio",
                "n_layers", "ndof", "chi2_ndf", "in_station0",
                "has_lead_4st", "r_max_4st", "r_max_s123_4st", "r_ift_4st", "pz0_4st",
                "truth_hit_ratio_4st", "n_layers_4st", "ndof_4st", "chi2_ndf_4st", "in_st0_4st",
            ]
            av = [b for b in br4 if b in t4.keys()]
            a4 = t4.arrays(av, library="np")
            for k, v in a4.items():
                out[f"e4st_{k}"] = np.asarray(v, dtype=np.float32)
            out["has_e4st"] = np.array(1, dtype=np.int8)
    else:
        out["has_e4st"] = np.array(0, dtype=np.int8)

    # 4. Stage 16 matrix (`<= 100` `mc24_mu_merge` + `<= 60` `gun_mu_{3st,4st}`) & Stage 15 `hits_micro`
    _extract_stage16_and_stage15(uproot, args.stage16_dir, args.stage15_dir, out)

    args.staged_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.staged_npz, **out)
    wall = time.perf_counter() - t0
    return {"staged_npz": str(args.staged_npz), "wall_s": wall, "keys": sorted(out.keys())}


def _accum_mc_fake_chunk(
    proc: Mapping[str, np.ndarray],
    mc5_w: np.ndarray,
    mc5_raw: np.ndarray,
    mc5_c3_pdg: np.ndarray,
    mc5_diag: np.ndarray,
    disc_res: dict[tuple[int, int], dict[str, Any]],
    disc_cap: int,
    rng: np.random.Generator,
) -> None:
    fam = _sample_id_to_family(proc["sample_id"])
    r_max = np.asarray(proc["r_max"], dtype=np.float64)
    pz0 = np.asarray(proc["pz0"], dtype=np.float64)
    nl = np.asarray(proc["n_layers"], dtype=np.int32)
    ndof = np.asarray(proc["ndof"], dtype=np.float64)
    c2 = np.asarray(proc["chi2_ndf"], dtype=np.float64)
    has_dv = np.asarray(proc["has_down_veto"], dtype=bool)
    sc_ok = (~has_dv) | (
        np.isfinite(proc["v20_q"]) & (proc["v20_q"] > 40.0)
        & np.isfinite(proc["v21_q"]) & (proc["v21_q"] > 40.0)
        & np.isfinite(proc["tim_q"]) & (proc["tim_q"] > 20.0)
        & np.isfinite(proc["ps0_q"]) & (proc["ps0_q"] > 2.5)
        & np.isfinite(proc["ps1_q"]) & (proc["ps1_q"] > 2.5)
    )
    w = np.asarray(proc["weight"], dtype=np.float64) * np.asarray(proc["prescale"], dtype=np.float64)
    w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    r_bin = np.searchsorted(MC5_RMAX_EDGES, r_max, side="right") - 1
    valid_r = np.isfinite(r_max) & (r_bin >= 0) & (r_bin < 7) & (fam >= 0) & (w > 0.0)

    res = _classify_mc_5class_batch(proc)
    cls = res["cls"]
    apdg = np.abs(np.asarray(proc["truth_pdg"], dtype=np.int32))
    pdg_cat = np.full(apdg.shape, 4, dtype=np.int8)
    pdg_cat[apdg == 211] = 0
    pdg_cat[apdg == 11] = 1
    pdg_cat[apdg == 321] = 2
    pdg_cat[apdg == 2212] = 3

    m_tight = valid_r & sc_ok & (nl >= 7) & (ndof >= 9.0) & np.isfinite(c2) & (c2 < 15.0) & np.isfinite(pz0) & (pz0 > 100.0)
    m_loose = valid_r & (nl >= 6) & (ndof >= 6.0) & np.isfinite(c2) & (c2 < 20.0) & np.isfinite(pz0) & (pz0 > 25.0)

    for iq, mq in ((0, m_tight), (1, m_loose)):
        idx = np.flatnonzero(mq)
        if idx.size == 0:
            continue
        f_i, r_i, c_i, w_i = fam[idx], r_bin[idx], cls[idx], w[idx]
        np.add.at(mc5_w, (f_i, iq, r_i, c_i), w_i)
        np.add.at(mc5_raw, (f_i, iq, r_i, c_i), 1)
        m_c3 = c_i == 2
        if np.any(m_c3):
            np.add.at(mc5_c3_pdg, (f_i[m_c3], iq, r_i[m_c3], pdg_cat[idx[m_c3]]), w_i[m_c3])
        for idg, key in ((0, "wall_punch"), (1, "ghost_50_100"), (2, "q_flip")):
            md = res[key][idx]
            if np.any(md):
                np.add.at(mc5_diag, (f_i[md], iq, r_i[md], idg), w_i[md])

    # Deterministic uniform top-K reservoir sampling per (fam, r_band) across all shards
    m_disc = m_tight & (r_max >= 95.0) & (r_max < 135.0)
    idx_d = np.flatnonzero(m_disc)
    if idx_d.size == 0:
        return
    r_band_all = np.where(r_max[idx_d] < 105.0, 0, 1).astype(np.int8)
    for fi in range(3):
        for rb in range(2):
            sub = idx_d[(fam[idx_d] == fi) & (r_band_all == rb)]
            if sub.size == 0:
                continue
            rk_new = rng.random(sub.size)
            slot = disc_res[(fi, rb)]
            slot["n_seen"] += int(sub.size)
            old_k = slot["keys"]
            # Fast pre-filter when reservoir is already full
            if old_k.size >= disc_cap:
                k_max = float(np.max(old_k))
                pass_k = rk_new < k_max
                if not np.any(pass_k):
                    continue
                sub = sub[pass_k]
                rk_new = rk_new[pass_k]
            p0 = np.asarray(proc["p0"][sub], dtype=np.float64)
            p1 = np.asarray(proc["p1"][sub], dtype=np.float64)
            tx_v2 = np.asarray(proc["tx_v2"][sub], dtype=np.float64)
            tx_ps = np.asarray(proc["tx_ps"][sub], dtype=np.float64)
            q_rec = np.asarray(proc["charge"][sub], dtype=np.float64)
            hs = np.asarray(proc["hit_set"][sub], dtype=np.uint32)
            has_hs = np.asarray(proc["has_hitset"][sub], dtype=bool)
            nl_k = np.asarray(proc["n_layers"][sub], dtype=np.float64)
            nd_k = np.asarray(proc["ndof"][sub], dtype=np.float64)
            hs18 = hs & np.uint32(0x3FFFF)
            pop = np.zeros(sub.size, dtype=np.float32)
            for b in range(18):
                pop += ((hs18 >> np.uint32(b)) & np.uint32(1)).astype(np.float32)
            hole_proxy = np.where(has_hs, 2.0 * nl_k - (nd_k + 5.0), np.nan)
            sag_kink = np.where(np.isfinite(p0) & np.isfinite(p1), np.abs(p1 - p0) / np.maximum(np.abs(p0), 1.0), np.nan)
            # By = -0.5761 T -> F_x = +q v_z |By|, so (tx_ps - tx_v2) * q > 0 for genuine bending tracks!
            bend_sign = np.where(np.isfinite(tx_ps) & np.isfinite(tx_v2) & (q_rec != 0.0), (tx_ps - tx_v2) * q_rec, np.nan)
            ps_sum = np.asarray(proc["ps0_q"][sub], dtype=np.float64) + np.asarray(proc["ps1_q"][sub], dtype=np.float64)
            new_vals = {
                "fam": np.full(sub.size, fi, dtype=np.float32),
                "r_band": np.full(sub.size, rb, dtype=np.float32),
                "cls": cls[sub].astype(np.float32),
                "w": w[sub].astype(np.float32),
                "in_st0": np.asarray(proc["in_st0"][sub], dtype=np.float32),
                "n_cl0": np.asarray(proc["n_cl0"][sub], dtype=np.float32),
                "has_hitset": has_hs.astype(np.float32),
                "hole_proxy": hole_proxy.astype(np.float32),
                "hitset_pop": np.where(has_hs, pop, np.nan).astype(np.float32),
                "chi2_ndf": np.asarray(proc["chi2_ndf"][sub], dtype=np.float32),
                "n_layers": nl_k.astype(np.float32),
                "ndof": nd_k.astype(np.float32),
                "sagitta_kink": sag_kink.astype(np.float32),
                "bend_sign": bend_sign.astype(np.float32),
                "calo_q": np.asarray(proc["calo_q"][sub], dtype=np.float32),
                "ps_sum": ps_sum.astype(np.float32),
                "long_tracks": np.asarray(proc["long_tracks"][sub], dtype=np.float32),
            }
            comb_k = np.concatenate((old_k, rk_new))
            if comb_k.size <= disc_cap:
                slot["keys"] = comb_k
                for c, nv in new_vals.items():
                    slot["data"][c] = np.concatenate((slot["data"][c], nv))
            else:
                keep = np.argpartition(comb_k, disc_cap)[:disc_cap]
                slot["keys"] = comb_k[keep]
                for c, nv in new_vals.items():
                    slot["data"][c] = np.concatenate((slot["data"][c], nv))[keep]


def _pick_strided_files(pattern: str, max_files: int) -> list[str]:
    fs = sorted(glob.glob(pattern))
    if len(fs) <= max_files:
        return fs
    idx = np.linspace(0, len(fs) - 1, max_files, dtype=np.int64)
    return [fs[int(i)] for i in idx]


def _extract_stage16_and_stage15(
    uproot: Any, s16_dir: Path, s15_dir: Path, out: dict[str, Any]
) -> None:
    """Read evenly-strided direct-shard subsets of `stage16_matrix` & `stage15` (NO recursive EOS walk)."""
    # 4a. stage16 mc24_mu_merge (<= 100 files, evenly strided across all DSIDs)
    mc24_files = _pick_strided_files(str(s16_dir / "mc24_mu_merge" / "shards" / "*" / "*.root"), 100)
    m24_keys = ("col_id", "r_max_mm", "truth_hit_ratio", "n_meas", "n_layers", "ndof", "chi2", "p0_GeV", "p1_GeV", "in_st0")
    m24_buf: dict[str, list[np.ndarray]] = {k: [] for k in m24_keys}
    for fp in mc24_files:
        try:
            with uproot.open(fp) as f:
                if "mc24_tracks" not in f:
                    continue
                t = f["mc24_tracks"]
                a = t.arrays(list(m24_keys), library="np")
                rm = np.asarray(a["r_max_mm"], dtype=np.float64)
                sel = np.isfinite(rm) & (rm >= 85.0) & (rm <= 145.0)
                if np.any(sel):
                    for k in m24_keys:
                        m24_buf[k].append(np.asarray(a[k][sel], dtype=np.float32))
        except Exception:
            continue
    out["has_s16_mc24"] = np.array(1 if m24_buf["r_max_mm"] else 0, dtype=np.int8)
    for k in m24_keys:
        out[f"s16_mc24_{k}"] = np.concatenate(m24_buf[k]) if m24_buf[k] else np.zeros(0, dtype=np.float32)

    # 4b. stage16 gun_mu_{3st,4st} (<= 60 evenly-strided files across all beam energies & charges!)
    g_keys = ("n_holes", "n_outliers", "n_meas", "chi2_ndof", "rmax_hit_mm", "purity", "res_qop_norm", "in_st0", "has_track")
    for tag, sub in (("3st", "gun_mu_3st"), ("4st", "gun_mu_4st")):
        gfiles = _pick_strided_files(str(s16_dir / "gun" / sub / "shards" / "*" / "*.root"), 60)
        gbuf: dict[str, list[np.ndarray]] = {k: [] for k in g_keys}
        per_file_cap = max(1, 250_000 // max(len(gfiles), 1))
        for fp in gfiles:
            try:
                with uproot.open(fp) as f:
                    if "tracks_s16" not in f:
                        continue
                    a = f["tracks_s16"].arrays(list(g_keys), library="np")
                    sel = (np.asarray(a["has_track"]) > 0) & np.isfinite(a["rmax_hit_mm"]) & (a["rmax_hit_mm"] >= 85.0)
                    if np.any(sel):
                        idx = np.flatnonzero(sel)
                        if idx.size > per_file_cap:
                            idx = idx[np.linspace(0, idx.size - 1, per_file_cap, dtype=np.int64)]
                        for k in g_keys:
                            gbuf[k].append(np.asarray(a[k][idx], dtype=np.float32))
            except Exception:
                continue
        out[f"has_s16_gun_{tag}"] = np.array(1 if gbuf["n_holes"] else 0, dtype=np.int8)
        for k in g_keys:
            out[f"s16_gun_{tag}_{k}"] = np.concatenate(gbuf[k]) if gbuf[k] else np.zeros(0, dtype=np.float32)

    # 4c. stage15 hits_micro (<= 30 evenly-strided direct-shard files)
    h15_files = _pick_strided_files(str(s15_dir / "*" / "shards" / "*" / "*.root"), 30)
    h_keys = ("on_track", "du_hit_mc_mm", "meas_chi2")
    hbuf: dict[str, list[np.ndarray]] = {k: [] for k in h_keys}
    per_h_cap = max(1, 200_000 // max(len(h15_files), 1))
    for fp in h15_files:
        try:
            with uproot.open(fp) as f:
                if "hits_micro" not in f:
                    continue
                a = f["hits_micro"].arrays(list(h_keys), library="np")
                n_e = len(a["on_track"])
                take = min(n_e, per_h_cap)
                for k in h_keys:
                    hbuf[k].append(np.asarray(a[k][:take], dtype=np.float32))
        except Exception:
            continue
    out["has_s15_hits"] = np.array(1 if hbuf["on_track"] else 0, dtype=np.int8)
    for k in h_keys:
        out[f"s15_hits_{k}"] = np.concatenate(hbuf[k]) if hbuf[k] else np.zeros(0, dtype=np.float32)


# ---------------------------------------------------------------------------
# 3. P2a — Exact 3 Stage 227 GMM Bug Ablations (`bfake_gmm_bug_ablation.tsv`)
# ---------------------------------------------------------------------------

def _build_wide_cr_superset(
    engine: Any,
    bkg_mod: Any,
    *,
    min_pz_gev: float = 25.0,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Single-pass compact CR superset cache over `engine._iter_data_pool_chunks()` for `r_max > 165` A3 scans."""
    keep_cols = (
        "pz0_gev", "weight", "region_s227", "region", "flags_s227", "flags", "dist_coll",
        "r_max", "r_ift", "r_vn", "theta_mrad",
        "q0_raw", "q1_raw", "q0_red", "q1_red",
        "n_layers", "ndof", "chi2_ndf",
        "v20_q", "v21_q", "tim_q_match", "ps0_q_maxraw", "ps0_q", "ps1_q_maxraw", "ps1_q", "source_id",
    )
    buf: dict[str, list[np.ndarray]] = {}
    m_buf: list[np.ndarray] = []
    for ev_c, mask_nv5 in engine._iter_data_pool_chunks():
        n = len(ev_c["pz0_gev"])
        if n == 0:
            continue
        reg = np.asarray(ev_c.get("region_s227", ev_c.get("region", np.zeros(n, dtype=np.int32))), dtype=np.int32)
        flags = np.asarray(ev_c.get("flags_s227", ev_c.get("flags", np.zeros(n, dtype=np.uint32))), dtype=np.uint32)
        dc = np.asarray(ev_c.get("dist_coll", np.zeros(n, dtype=np.int32)), dtype=np.int32)
        pz0 = np.asarray(ev_c["pz0_gev"], dtype=np.float64)
        rm = np.asarray(ev_c["r_max"], dtype=np.float64)
        ri = np.asarray(ev_c["r_ift"], dtype=np.float64)
        cr_reg = (
            (reg == bkg_mod.REG_CR_EDGE_VN)
            | (reg == bkg_mod.REG_VR_OUTER_ATLAS)
            | ((reg == bkg_mod.REG_CR_ULTRALOWPZ) & (min_pz_gev <= 40.0))
        )
        keep = (
            (dc == 0) & (np.abs(dc) < 3564)
            & ((flags & bkg_mod.FLAG_IS_MC) == 0)
            & ((flags & bkg_mod.FLAG_DEAD_VN_HV) == 0)
            & mask_nv5
            & ((flags & bkg_mod.FLAG_IS_W3_VETOGM_PROMPT) == 0)
            & ((flags & bkg_mod.FLAG_PASS_KIN_SR_NOM) == 0)
            & np.isfinite(pz0) & (pz0 >= min_pz_gev)
            & np.isfinite(rm) & np.isfinite(ri)
            & cr_reg
        )
        if not np.any(keep):
            continue
        for k in keep_cols:
            if k in ev_c:
                buf.setdefault(k, []).append(np.asarray(ev_c[k])[keep].copy())
        m_buf.append(np.asarray(mask_nv5, dtype=bool)[keep].copy())
    if not m_buf:
        return {"pz0_gev": np.zeros(0, dtype=np.float32)}, np.zeros(0, dtype=bool)
    return {k: np.concatenate(vs) for k, vs in buf.items()}, np.concatenate(m_buf)


def _eval_gmm_ablation_on_pool(
    engine: Any,
    bkg_mod: Any,
    rule: Any,
    *,
    mode: str,
    n_cand_sr: float,
    cand_by_r_th: np.ndarray | None = None,
    wide_cr_cache: tuple[dict[str, np.ndarray], np.ndarray] | None = None,
    wide_cr_min_pz: float = 25.0,
) -> dict[str, Any]:
    """
    Reproduce & ablate `s227_unified_bkg_engine.py:4517-4701`:
      - A0_s227_verbatim      : exact s227 (+40 mm cap, use_phys->sid==2, weighted guards, f_fake*S_total)
      - A1_fix_use_phys_stream: disable sid==2 switch (keep all unmasked CR streams)
      - A2_fix_raw_count_guard: A1 + strict raw-count guards (`n_raw >= 25`, NOT sum_w!)
      - A3_fix_radially_local : A2 + zero +40 mm shift, local per-(r_k, theta_j) f_fake * N_cand(r_k, theta_j)
    """
    th_edges = (0.0, 25.0, 45.0, 1.0e9)
    r_edges = np.array([0.0, 85.0, 95.0, 105.0, 115.0, 135.0, 165.0, 220.0], dtype=np.float64)
    nr = len(r_edges) - 1

    # Accumulators for (phys vs all) x 3 theta bins AND local (nr x 3)
    n_l_p = np.zeros(3); n_t_p = np.zeros(3); w1_l_p = np.zeros(3); w1_t_p = np.zeros(3)
    rn_l_p = np.zeros(3, dtype=np.int64); rw1_l_p = np.zeros(3, dtype=np.int64)
    nf_l_p = 0.0; nf_t_p = 0.0; rnf_l_p = 0; sw2_l_p = 0.0; has_raw_phys = False

    n_l_a = np.zeros(3); n_t_a = np.zeros(3); w1_l_a = np.zeros(3); w1_t_a = np.zeros(3)
    rn_l_a = np.zeros(3, dtype=np.int64); rw1_l_a = np.zeros(3, dtype=np.int64)
    nf_l_a = 0.0; nf_t_a = 0.0; rnf_l_a = 0; sw2_l_a = 0.0

    # Radially-local accumulators (nr, 3)
    loc_nl = np.zeros((nr, 3)); loc_nt = np.zeros((nr, 3)); loc_rnl = np.zeros((nr, 3), dtype=np.int64)
    loc_w1l = np.zeros((nr, 3)); loc_w1t = np.zeros((nr, 3)); loc_rw1l = np.zeros((nr, 3), dtype=np.int64)
    loc_nfl = np.zeros(nr); loc_nft = np.zeros(nr); loc_rnfl = np.zeros(nr, dtype=np.int64)
    loc_sw2 = np.zeros((nr, 3))

    rmax_cap = float(rule.r_max_mm) if mode == "A3_fix_radially_local" else min(165.0, float(rule.r_max_mm) + 40.0)
    rift_cap = float(rule.r_ift_mm) if mode == "A3_fix_radially_local" else min(165.0, float(rule.r_ift_mm) + 40.0)
    pz_min_f = float(rule.pz_min_gev)

    use_sub = (pz_min_f >= 25.0) and engine._can_use_subpool_caches() and (not (mode == "A3_fix_radially_local" and float(rule.r_max_mm) > 165.0))
    fake_sub = engine._get_fake_cr_subpool() if use_sub else None
    if fake_sub is not None:
        chunk_iter = [fake_sub] if len(fake_sub[0].get("pz0_gev", ())) > 0 else []
    elif wide_cr_cache is not None and pz_min_f >= wide_cr_min_pz:
        chunk_iter = [wide_cr_cache] if len(wide_cr_cache[0].get("pz0_gev", ())) > 0 else []
    else:
        chunk_iter = engine._iter_data_pool_chunks()

    for ev_c, mask_nv5 in chunk_iter:
        n = len(ev_c["pz0_gev"])
        w = np.asarray(ev_c["weight"], dtype=np.float64) if "weight" in ev_c else np.ones(n, dtype=np.float64)
        w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
        reg = np.asarray(ev_c.get("region_s227", ev_c.get("region", np.zeros(n, dtype=np.int32))), dtype=np.int32)
        flags = np.asarray(ev_c.get("flags_s227", ev_c.get("flags", np.zeros(n, dtype=np.uint32))), dtype=np.uint32)
        dc = np.asarray(ev_c.get("dist_coll", np.zeros(n, dtype=np.int32)), dtype=np.int32)
        is_coll = (dc == 0) & (np.abs(dc) < 3564) & ((flags & bkg_mod.FLAG_IS_MC) == 0) & ((flags & bkg_mod.FLAG_DEAD_VN_HV) == 0) & mask_nv5
        is_w1 = (flags & bkg_mod.FLAG_IS_W1_PROMPT2H) != 0

        pz0 = np.asarray(ev_c["pz0_gev"], dtype=np.float64)
        rm = np.asarray(ev_c["r_max"], dtype=np.float64)
        ri = np.asarray(ev_c["r_ift"], dtype=np.float64)
        th = np.asarray(ev_c.get("theta_mrad", np.zeros(n)), dtype=np.float64)
        cr_reg = (
            (reg == bkg_mod.REG_CR_EDGE_VN)
            | (reg == bkg_mod.REG_VR_OUTER_ATLAS)
            | ((reg == bkg_mod.REG_CR_ULTRALOWPZ) & (pz_min_f <= 40.0))
        )
        is_cr = (
            is_coll & ((flags & bkg_mod.FLAG_IS_W3_VETOGM_PROMPT) == 0)
            & ((flags & bkg_mod.FLAG_PASS_KIN_SR_NOM) == 0)
            & np.isfinite(pz0) & (pz0 >= pz_min_f)
            & np.isfinite(rm) & (rm < rmax_cap)
            & np.isfinite(ri) & (ri < rift_cap) & cr_reg
        )
        if not np.any(is_cr):
            continue

        vq = bkg_mod.eval_vetonu_quiet_mask(ev_c, rule, allow_prd_legacy=False)
        nl = np.asarray(ev_c.get("n_layers", np.full(n, 9)), dtype=np.int32)
        ndof = np.asarray(ev_c.get("ndof", np.full(n, 12.0)), dtype=np.float64)
        c2 = np.asarray(ev_c.get("chi2_ndf", np.full(n, 1.5)), dtype=np.float64)
        v20 = np.asarray(ev_c.get("v20_q", np.full(n, 100.0)), dtype=np.float64)
        v21 = np.asarray(ev_c.get("v21_q", np.full(n, 100.0)), dtype=np.float64)
        tim = np.asarray(ev_c.get("tim_q_match", np.full(n, 100.0)), dtype=np.float64)
        ps0 = np.asarray(ev_c.get("ps0_q_maxraw", ev_c.get("ps0_q", np.full(n, 10.0))), dtype=np.float64)
        ps1 = np.asarray(ev_c.get("ps1_q_maxraw", ev_c.get("ps1_q", np.full(n, 10.0))), dtype=np.float64)
        p_sc = (v20 > 40.0) & (v21 > 40.0) & (tim > 20.0) & (ps0 > 2.5) & (ps1 > 2.5)
        sc_req = p_sc if rule.require_down_scint else np.ones(n, dtype=bool)
        p_tq = (nl >= int(rule.n_layers_min)) & np.isfinite(ndof) & (ndof >= float(rule.ndof_min)) & np.isfinite(c2) & (c2 < float(rule.chi2_ndf_max)) & sc_req
        p_lq = (nl >= max(5, int(rule.n_layers_min) - 1)) & np.isfinite(ndof) & (ndof >= max(6.0, float(rule.ndof_min) - 3.0)) & np.isfinite(c2) & (c2 < float(rule.chi2_ndf_max) + 5.0) & sc_req

        m_cl = is_cr & vq & p_lq
        m_ct = is_cr & vq & p_tq
        m_wl = is_cr & is_w1 & p_lq
        m_wt = is_cr & is_w1 & p_tq
        m_fl = is_cr & vq & (~p_sc) & (nl >= max(5, int(rule.n_layers_min) - 1)) & np.isfinite(ndof) & (ndof >= max(6.0, float(rule.ndof_min) - 3.0)) & np.isfinite(c2) & (c2 < float(rule.chi2_ndf_max) + 5.0)
        m_ft = m_fl & (nl >= int(rule.n_layers_min)) & (ndof >= float(rule.ndof_min)) & (c2 < float(rule.chi2_ndf_max))

        if np.any(m_fl):
            nf_l_a += float(np.sum(w[m_fl])); rnf_l_a += int(np.count_nonzero(m_fl))
        if np.any(m_ft):
            nf_t_a += float(np.sum(w[m_ft]))
        if np.any(m_cl):
            sw2_l_a += float(np.sum(w[m_cl] ** 2))

        if "source_id" in ev_c:
            sid_c = np.asarray(ev_c["source_id"], dtype=np.int32)
            is_rp = (sid_c == 2) & (reg == bkg_mod.REG_VR_OUTER_ATLAS) & (~bkg_mod.compute_in_vault_covered_mask(ev_c))
            if np.any(is_cr & is_rp):
                has_raw_phys = True
        else:
            is_rp = np.zeros(n, dtype=bool)
        if has_raw_phys and np.any(is_rp):
            if np.any(m_fl & is_rp):
                nf_l_p += float(np.sum(w[m_fl & is_rp])); rnf_l_p += int(np.count_nonzero(m_fl & is_rp))
            if np.any(m_ft & is_rp):
                nf_t_p += float(np.sum(w[m_ft & is_rp]))
            if np.any(m_cl & is_rp):
                sw2_l_p += float(np.sum(w[m_cl & is_rp] ** 2))

        for ib in range(3):
            m_th = np.isfinite(th) & (th >= th_edges[ib]) & (th < th_edges[ib + 1])
            if not np.any(is_cr & m_th):
                continue
            for m_arr, dst, rdst in ((m_cl & m_th, n_l_a, rn_l_a), (m_wl & m_th, w1_l_a, rw1_l_a)):
                if np.any(m_arr):
                    dst[ib] += float(np.sum(w[m_arr])); rdst[ib] += int(np.count_nonzero(m_arr))
            if np.any(m_ct & m_th): n_t_a[ib] += float(np.sum(w[m_ct & m_th]))
            if np.any(m_wt & m_th): w1_t_a[ib] += float(np.sum(w[m_wt & m_th]))
            if has_raw_phys and np.any(is_rp & m_th):
                mr = is_rp & m_th
                for m_arr, dst, rdst in ((m_cl & mr, n_l_p, rn_l_p), (m_wl & mr, w1_l_p, rw1_l_p)):
                    if np.any(m_arr):
                        dst[ib] += float(np.sum(w[m_arr])); rdst[ib] += int(np.count_nonzero(m_arr))
                if np.any(m_ct & mr): n_t_p[ib] += float(np.sum(w[m_ct & mr]))
                if np.any(m_wt & mr): w1_t_p[ib] += float(np.sum(w[m_wt & mr]))

        if mode == "A3_fix_radially_local":
            rb_arr = np.searchsorted(r_edges, rm, side="right") - 1
            for ir in range(nr):
                if r_edges[ir] >= float(rule.r_max_mm):
                    continue
                mr = rb_arr == ir
                if not np.any(is_cr & mr):
                    continue
                if np.any(m_fl & mr):
                    loc_nfl[ir] += float(np.sum(w[m_fl & mr])); loc_rnfl[ir] += int(np.count_nonzero(m_fl & mr))
                if np.any(m_ft & mr):
                    loc_nft[ir] += float(np.sum(w[m_ft & mr]))
                for ib in range(3):
                    m_rt = mr & np.isfinite(th) & (th >= th_edges[ib]) & (th < th_edges[ib + 1])
                    if np.any(m_cl & m_rt):
                        loc_nl[ir, ib] += float(np.sum(w[m_cl & m_rt]))
                        loc_rnl[ir, ib] += int(np.count_nonzero(m_cl & m_rt))
                        loc_sw2[ir, ib] += float(np.sum(w[m_cl & m_rt] ** 2))
                    if np.any(m_ct & m_rt): loc_nt[ir, ib] += float(np.sum(w[m_ct & m_rt]))
                    if np.any(m_wl & m_rt):
                        loc_w1l[ir, ib] += float(np.sum(w[m_wl & m_rt]))
                        loc_rw1l[ir, ib] += int(np.count_nonzero(m_wl & m_rt))
                    if np.any(m_wt & m_rt): loc_w1t[ir, ib] += float(np.sum(w[m_wt & m_rt]))

    use_phys = bool(mode == "A0_s227_verbatim" and has_raw_phys and np.sum(n_l_p) > 0.0 and np.sum(w1_l_p) > 0.0)
    n_l = n_l_p if use_phys else n_l_a
    n_t = n_t_p if use_phys else n_t_a
    w1_l = w1_l_p if use_phys else w1_l_a
    w1_t = w1_t_p if use_phys else w1_t_a
    rn_l = rn_l_p if use_phys else rn_l_a
    rw1_l = rw1_l_p if use_phys else rw1_l_a
    nf_l = nf_l_p if use_phys else nf_l_a
    nf_t = nf_t_p if use_phys else nf_t_a
    rnf_l = rnf_l_p if use_phys else rnf_l_a
    sw2_l = sw2_l_p if use_phys else sw2_l_a

    if mode == "A3_fix_radially_local":
        b_comb = 0.0
        n_l_tot = float(np.sum(loc_nl)); n_t_tot = float(np.sum(loc_nt))
        r_tot = int(np.sum(loc_rnl)); rw1_tot = int(np.sum(loc_rw1l)); rnf_tot = int(np.sum(loc_rnfl))
        sw2_tot = float(np.sum(loc_sw2))
        for ir in range(nr):
            if r_edges[ir] >= float(rule.r_max_mm):
                continue
            if loc_rnfl[ir] < 25 or loc_nfl[ir] <= 0.0:
                continue
            f_e = float(np.clip(loc_nft[ir] / loc_nfl[ir], 0.001, 0.90))
            for ib in range(3):
                if loc_rw1l[ir, ib] < 25 or loc_rnl[ir, ib] < 25:
                    continue
                r_e = float(np.clip(loc_w1t[ir, ib] / loc_w1l[ir, ib], 0.05, 0.999))
                if r_e <= f_e + 0.05:
                    continue
                nf_t_loc = max(0.0, f_e * (r_e * loc_nl[ir, ib] - loc_nt[ir, ib]) / max(r_e - f_e, 1.0e-6))
                ff_loc = min(1.0, nf_t_loc / max(loc_nt[ir, ib], 1.0))
                nc_loc = float(cand_by_r_th[ir, ib]) if cand_by_r_th is not None else (n_cand_sr / max(nr * 3, 1))
                b_comb += ff_loc * nc_loc
        r_eff = float(np.sum(loc_w1t) / max(np.sum(loc_w1l), 1.0))
        f_eff = float(np.sum(loc_nft) / max(np.sum(loc_nfl), 1.0))
        return {
            "use_phys": False, "n_raw_l": r_tot, "sum_w_l": n_l_tot, "kish_neff_l": kish_neff(n_l_tot, sw2_tot),
            "nw1_raw_l": rw1_tot, "nw1_w_l": float(np.sum(loc_w1l)), "nf_raw_l": rnf_tot, "nf_w_l": float(np.sum(loc_nfl)),
            "r_eff": r_eff, "f_eff": f_eff, "f_fake_tight": b_comb / max(n_cand_sr, 1.0), "b_comb": b_comb,
        }

    nw1_tot = float(np.sum(w1_l)); nw1_t_tot = float(np.sum(w1_t))
    n_l_tot = float(np.sum(n_l)); n_t_tot = float(np.sum(n_t))
    rw1_tot = int(np.sum(rw1_l)); r_tot = int(np.sum(rn_l))
    raw_guard_ok = (rw1_tot >= 25 and rnf_l >= 25 and r_tot >= 25) if mode == "A2_fix_raw_count_guard" else True
    r_eff = float(np.clip(nw1_t_tot / nw1_tot, 0.05, 0.999)) if nw1_tot > 20.0 else 0.985
    f_eff = float(np.clip(nf_t / nf_l, 0.001, max(0.002, r_eff - 0.05))) if nf_l >= 10.0 else 0.080
    if (not raw_guard_ok) or nw1_tot <= 20.0 or nf_l < 10.0 or r_eff <= f_eff + 0.05:
        n_fake_t = 0.0
    else:
        nf_signed = 0.0; n_vb = 0
        for ib in range(3):
            ok_b = (rw1_l[ib] >= 25 and rn_l[ib] >= 25) if mode == "A2_fix_raw_count_guard" else (w1_l[ib] > 20.0 and n_l[ib] > 0.0)
            if ok_b and w1_l[ib] > 0.0:
                rb = float(np.clip(w1_t[ib] / w1_l[ib], 0.05, 0.999))
                if rb > f_eff + 0.05:
                    nf_signed += f_eff * (rb * n_l[ib] - n_t[ib]) / max(rb - f_eff, 1.0e-6)
                    n_vb += 1
        n_fake_t = max(0.0, nf_signed) if n_vb > 0 else max(0.0, f_eff * (r_eff * n_l_tot - n_t_tot) / max(r_eff - f_eff, 1.0e-6))
    ff = n_fake_t / max(n_t_tot, 1.0)
    return {
        "use_phys": use_phys, "n_raw_l": r_tot, "sum_w_l": n_l_tot, "kish_neff_l": kish_neff(n_l_tot, sw2_l),
        "nw1_raw_l": rw1_tot, "nw1_w_l": nw1_tot, "nf_raw_l": rnf_l, "nf_w_l": nf_l,
        "r_eff": r_eff, "f_eff": f_eff, "f_fake_tight": ff, "b_comb": ff * n_cand_sr,
    }


def run_p2a_gmm_ablation(engine: Any, bkg_mod: Any, out_dir: Path) -> list[dict[str, Any]]:
    """Run all 4 GMM ablation modes along r_max and pz_min scans matching s227 atlas_1d_frontiers."""
    g_v7 = engine.soa.get("genie_v7")
    r_edges = np.array([0.0, 85.0, 95.0, 105.0, 115.0, 135.0, 165.0, 220.0], dtype=np.float64)
    th_edges = np.array([0.0, 25.0, 45.0, 1.0e9], dtype=np.float64)

    def _cand_shell_grid(rule: Any) -> tuple[float, np.ndarray]:
        grid = np.zeros((len(r_edges) - 1, 3), dtype=np.float64)
        if not g_v7 or len(g_v7.get("pz0_gev", ())) == 0:
            return 1300.0, grid
        m = bkg_mod.eval_cut_rule_mask(g_v7, rule, engine.calib, apply_vn_quiet=True, allow_prd_legacy=False)
        if not np.any(m):
            return 1.0, grid
        w = np.asarray(g_v7["weight"], dtype=np.float64)[m]
        rm = np.asarray(g_v7["r_max"], dtype=np.float64)[m]
        th = np.asarray(g_v7["theta_mrad"], dtype=np.float64)[m]
        ir = np.clip(np.searchsorted(r_edges, rm, side="right") - 1, 0, len(r_edges) - 2)
        it = np.clip(np.searchsorted(th_edges, th, side="right") - 1, 0, 2)
        np.add.at(grid, (ir, it), np.where(np.isfinite(w) & (w > 0.0), w, 0.0))
        return max(1.0, float(np.sum(grid))), grid

    scan_pts: list[tuple[str, float, dict[str, Any]]] = []
    for rv in (80.0, 95.0, 105.0, 115.0, 125.0, 135.0, 150.0, 165.0, 185.0, 210.0):
        scan_pts.append(("r_max_mm", rv, dict(r_max_mm=rv, r_ift_mm=95.0, r_vn_mm=110.0, theta_mrad=45.0, pz_min_gev=100.0)))
    for pz in (45.0, 60.0, 80.0, 100.0, 125.0, 150.0, 200.0):
        scan_pts.append(("pz_min_gev", pz, dict(r_max_mm=210.0, r_ift_mm=95.0, r_vn_mm=110.0, theta_mrad=45.0, pz_min_gev=pz)))

    modes = ("A0_s227_verbatim", "A1_fix_use_phys_stream", "A2_fix_raw_count_guard", "A3_fix_radially_local")
    rows: list[dict[str, Any]] = []
    wide_cr_cache: tuple[dict[str, np.ndarray], np.ndarray] | None = None
    wide_cr_min_pz = 25.0
    try:
        for axis, val, kw in scan_pts:
            rule = bkg_mod.CutRule(rule_id=f"P2A_{axis}_{val:g}", coord_mode="circle", tracking_mode="hybrid_43st", **kw)
            n_cand, grid = _cand_shell_grid(rule)
            ref_s227 = engine.evaluate_b_fake_sec(rule, allow_prd_legacy=False, n_cand_sr=n_cand)
            for mode in modes:
                need_wide = (mode == "A3_fix_radially_local") and (float(rule.r_max_mm) > 165.0) and (float(rule.pz_min_gev) >= wide_cr_min_pz)
                if need_wide and wide_cr_cache is None:
                    wide_cr_cache = _build_wide_cr_superset(engine, bkg_mod, min_pz_gev=wide_cr_min_pz)
                res = _eval_gmm_ablation_on_pool(
                    engine, bkg_mod, rule, mode=mode, n_cand_sr=n_cand, cand_by_r_th=grid,
                    wide_cr_cache=wide_cr_cache, wide_cr_min_pz=wide_cr_min_pz,
                )
                rows.append({
                    "scan_axis": axis, "scan_val": f"{val:.1f}", "ablation_mode": mode,
                    "use_phys": int(res["use_phys"]),
                    "n_raw_l": int(res["n_raw_l"]), "sum_w_l": f"{res['sum_w_l']:.2f}",
                    "kish_neff_l": f"{res['kish_neff_l']:.2f}",
                    "nw1_raw_l": int(res["nw1_raw_l"]), "nw1_w_l": f"{res['nw1_w_l']:.2f}",
                    "nf_raw_l": int(res["nf_raw_l"]), "nf_w_l": f"{res['nf_w_l']:.2f}",
                    "r_eff": f"{res['r_eff']:.5f}", "f_eff": f"{res['f_eff']:.5f}",
                    "f_fake_tight": f"{res['f_fake_tight']:.6f}", "n_cand_sr": f"{n_cand:.2f}",
                    "b_comb": f"{res['b_comb']:.4f}",
                    "s227_engine_b_comb": f"{_safe_float(ref_s227.cr_counts.get('b_comb_gmm'), float(ref_s227.total_yield)):.4f}" if mode == "A0_s227_verbatim" else "",
                    "s227_engine_ref": f"{float(ref_s227.total_yield):.4f}" if mode == "A0_s227_verbatim" else "",
                })
    finally:
        if wide_cr_cache is not None:
            del wide_cr_cache
            gc.collect()
    _write_tsv(out_dir / "bfake_gmm_bug_ablation.tsv", rows, list(rows[0].keys()))
    return rows


# ---------------------------------------------------------------------------
# 4. P2b — Exhaustive 5-Class MC Truth Partition (`bfake_mc_5class.tsv`)
# ---------------------------------------------------------------------------

def run_p2b_mc_5class(staged: Mapping[str, np.ndarray], out_dir: Path) -> list[dict[str, Any]]:
    mc5_w = np.asarray(staged["mc5_w"], dtype=np.float64)
    mc5_raw = np.asarray(staged["mc5_raw"], dtype=np.int64)
    mc5_c3 = np.asarray(staged["mc5_c3_pdg"], dtype=np.float64)
    mc5_dg = np.asarray(staged["mc5_diag"], dtype=np.float64)

    rows: list[dict[str, Any]] = []
    fams = [(0, "GENIE"), (1, "FLUKA"), (2, "PG"), (-1, "ALL_MC")]
    for iq, qname in enumerate(MC5_QUALS):
        for fi, fname in fams:
            w_arr = mc5_w[fi, iq] if fi >= 0 else np.sum(mc5_w[:, iq], axis=0)
            r_arr = mc5_raw[fi, iq] if fi >= 0 else np.sum(mc5_raw[:, iq], axis=0)
            c3_arr = mc5_c3[fi, iq] if fi >= 0 else np.sum(mc5_c3[:, iq], axis=0)
            dg_arr = mc5_dg[fi, iq] if fi >= 0 else np.sum(mc5_dg[:, iq], axis=0)
            for ir, rlbl in enumerate(MC5_RMAX_LABELS):
                tot_w = float(np.sum(w_arr[ir]))
                tot_raw = int(np.sum(r_arr[ir]))
                if tot_w > 0.0:
                    pcts = 100.0 * w_arr[ir] / tot_w
                    s_pct = float(np.sum(pcts))
                    if abs(s_pct - 100.0) > 0.01:
                        raise AssertionError(f"5-class sum != 100%: {fname}/{qname}/{rlbl} -> {s_pct:.6f}%")
                    c3_tot = float(np.sum(c3_arr[ir]))
                    c3_p = (100.0 * c3_arr[ir] / c3_tot) if c3_tot > 0.0 else np.zeros(5)
                    dg_p = 100.0 * dg_arr[ir] / tot_w
                else:
                    pcts = np.zeros(5); s_pct = 0.0; c3_p = np.zeros(5); dg_p = np.zeros(3)
                rows.append({
                    "sample_family": fname, "quality": qname, "r_max_bin_mm": rlbl,
                    "n_raw": tot_raw, "sum_w": f"{tot_w:.2f}",
                    "pct_C1_combinatorial": f"{pcts[0]:.4f}",
                    "pct_C2_dup_split_rev": f"{pcts[1]:.4f}",
                    "pct_C3_secondary_mat": f"{pcts[2]:.4f}",
                    "pct_C4_muon_mismeas_p": f"{pcts[3]:.4f}",
                    "pct_C5_good_muon": f"{pcts[4]:.4f}",
                    "sum_pct": f"{s_pct:.4f}",
                    "c3_pct_pi": f"{c3_p[0]:.2f}", "c3_pct_e": f"{c3_p[1]:.2f}",
                    "c3_pct_K": f"{c3_p[2]:.2f}", "c3_pct_p": f"{c3_p[3]:.2f}",
                    "c3_pct_other": f"{c3_p[4]:.2f}",
                    "pct_wall_punch_rgt100": f"{dg_p[0]:.4f}",
                    "pct_ghost_p50_to_100": f"{dg_p[1]:.4f}",
                    "pct_charge_flip": f"{dg_p[2]:.4f}",
                })
    _write_tsv(out_dir / "bfake_mc_5class.tsv", rows, list(rows[0].keys()))
    return rows


# ---------------------------------------------------------------------------
# 5. P2c — Discriminators, IFT & 4ST GeoRotation (`bfake_discriminators.tsv`)
# ---------------------------------------------------------------------------

def run_p2c_discriminators(staged: Mapping[str, np.ndarray], out_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    e4st_summary: dict[str, Any] = {"available": False}

    # 5a. Official MC `t_mc_fake` discriminators in [95, 105] & [105, 135] mm
    if len(staged.get("disc_cls", ())) > 0:
        cls = np.asarray(staged["disc_cls"], dtype=np.int8)
        rb = np.asarray(staged["disc_r_band"], dtype=np.int8)
        w = np.asarray(staged["disc_w"], dtype=np.float64)
        is_sig = cls == 4
        has_hs = np.asarray(staged["disc_has_hitset"], dtype=np.int8) == 1
        in_st0 = np.asarray(staged["disc_in_st0"], dtype=np.float64)
        n_cl0 = np.asarray(staged["disc_n_cl0"], dtype=np.float64)
        ift_clean = ((in_st0 > 0.5) & np.isfinite(n_cl0) & (n_cl0 <= 30.0)).astype(np.float64)

        specs = [
            ("IFT_in_st0", in_st0, True, np.ones_like(is_sig)),
            ("IFT_in_st0_and_ncl0_le30", ift_clean, True, np.ones_like(is_sig)),
            ("IFT_n_cl0", n_cl0, False, np.ones_like(is_sig)),
            ("hitSet_hole_proxy", np.asarray(staged["disc_hole_proxy"], dtype=np.float64), False, has_hs),
            ("hitSet_popcount_s123", np.asarray(staged["disc_hitset_pop"], dtype=np.float64), True, has_hs),
            ("chi2_ndf", np.asarray(staged["disc_chi2_ndf"], dtype=np.float64), False, np.ones_like(is_sig)),
            ("n_layers", np.asarray(staged["disc_n_layers"], dtype=np.float64), True, np.ones_like(is_sig)),
            ("ndof", np.asarray(staged["disc_ndof"], dtype=np.float64), True, np.ones_like(is_sig)),
            ("sagitta_kink_dp_over_p", np.asarray(staged["disc_sagitta_kink"], dtype=np.float64), False, np.ones_like(is_sig)),
            ("bend_sign_dtx_times_q", np.asarray(staged["disc_bend_sign"], dtype=np.float64), True, np.ones_like(is_sig)),
            ("calo_q", np.asarray(staged["disc_calo_q"], dtype=np.float64), False, np.ones_like(is_sig)),
            ("ps0_plus_ps1_q", np.asarray(staged["disc_ps_sum"], dtype=np.float64), False, np.ones_like(is_sig)),
            ("long_tracks", np.asarray(staged["disc_long_tracks"], dtype=np.float64), False, np.ones_like(is_sig)),
        ]
        fam_d = np.asarray(staged["disc_fam"], dtype=np.int8)
        for fam_i, fam_lbl in ((-1, "ALL_MC"), (0, "GENIE"), (1, "FLUKA"), (2, "PG")):
            mfam = np.ones_like(is_sig) if fam_i < 0 else (fam_d == fam_i)
            for rbi, rbl in ((0, "95-105"), (1, "105-135")):
                mb = mfam & (rb == rbi)
                if np.count_nonzero(mb) < 20:
                    continue
                for name, vals, hi_sig, gmask in specs:
                    m = mb & gmask
                    roc = compute_weighted_roc(vals[m], is_sig[m], w[m], higher_is_sig=hi_sig)
                    rows.append({
                        "source": f"mc_t_mc_fake_{fam_lbl}", "r_band_mm": rbl, "feature": name,
                        "higher_is_sig": int(hi_sig), "n_sig": int(roc["n_sig"]), "n_bkg": int(roc["n_bkg"]),
                        "roc_auc": f"{roc['auc']:.4f}", "roc_auc_raw": f"{roc['auc_raw']:.4f}",
                        "sig_ret_at_50_fake_rej": f"{roc['sig_ret_50']:.4f}",
                        "sig_ret_at_80_fake_rej": f"{roc['sig_ret_80']:.4f}",
                    })

    # 5b. Stage 16 `mc24_mu_merge` (3ST vs 4ST `col_id`) & `tracks_s16` exact n_holes / n_outliers
    if int(staged.get("has_s16_mc24", 0)) == 1:
        cid = np.asarray(staged["s16_mc24_col_id"], dtype=np.int32)
        rm = np.asarray(staged["s16_mc24_r_max_mm"], dtype=np.float64)
        hr = np.asarray(staged["s16_mc24_truth_hit_ratio"], dtype=np.float64)
        c2 = np.asarray(staged["s16_mc24_chi2"], dtype=np.float64) / np.maximum(np.asarray(staged["s16_mc24_ndof"], dtype=np.float64), 1.0)
        p0 = np.asarray(staged["s16_mc24_p0_GeV"], dtype=np.float64)
        p1 = np.asarray(staged["s16_mc24_p1_GeV"], dtype=np.float64)
        sk = np.abs(p1 - p0) / np.maximum(np.abs(p0), 1.0)
        is_s = np.isfinite(hr) & (hr >= 0.7)
        w1 = np.ones(rm.size, dtype=np.float64)
        for col_val in sorted({int(x) for x in np.unique(cid)})[:4]:
            mc_c = cid == col_val
            for rbl, rlo, rhi in (("95-105", 95.0, 105.0), ("105-135", 105.0, 135.0)):
                mb = mc_c & np.isfinite(rm) & (rm >= rlo) & (rm < rhi)
                if np.count_nonzero(mb) < 20:
                    continue
                for fn, fv, hi in (
                    ("n_meas", np.asarray(staged["s16_mc24_n_meas"], dtype=np.float64), True),
                    ("chi2_ndf", c2, False),
                    ("sagitta_kink", sk, False),
                    ("in_st0", np.asarray(staged["s16_mc24_in_st0"], dtype=np.float64), True),
                ):
                    roc = compute_weighted_roc(fv[mb], is_s[mb], w1[mb], higher_is_sig=hi)
                    rows.append({
                        "source": f"stage16_mc24_col{col_val}", "r_band_mm": rbl, "feature": fn,
                        "higher_is_sig": int(hi), "n_sig": int(roc["n_sig"]), "n_bkg": int(roc["n_bkg"]),
                        "roc_auc": f"{roc['auc']:.4f}", "roc_auc_raw": f"{roc['auc_raw']:.4f}",
                        "sig_ret_at_50_fake_rej": f"{roc['sig_ret_50']:.4f}",
                        "sig_ret_at_80_fake_rej": f"{roc['sig_ret_80']:.4f}",
                    })

    for tag in ("3st", "4st"):
        if int(staged.get(f"has_s16_gun_{tag}", 0)) == 1:
            pur = np.asarray(staged[f"s16_gun_{tag}_purity"], dtype=np.float64)
            rq = np.asarray(staged[f"s16_gun_{tag}_res_qop_norm"], dtype=np.float64)
            rm = np.asarray(staged[f"s16_gun_{tag}_rmax_hit_mm"], dtype=np.float64)
            is_s = np.isfinite(pur) & (pur >= 0.7) & np.isfinite(rq) & (np.abs(rq) <= 0.5)
            w1 = np.ones(pur.size, dtype=np.float64)
            for rbl, rlo, rhi in (("95-105", 95.0, 105.0), ("105-135", 105.0, 135.0)):
                mb = np.isfinite(rm) & (rm >= rlo) & (rm < rhi)
                for fn, skey, hi in (
                    ("n_holes", "n_holes", False),
                    ("n_outliers", "n_outliers", False),
                    ("n_meas", "n_meas", True),
                    ("chi2_ndf", "chi2_ndof", False),
                    ("in_st0", "in_st0", True),
                ):
                    vals = np.asarray(staged[f"s16_gun_{tag}_{skey}"], dtype=np.float64)
                    roc = compute_weighted_roc(vals[mb], is_s[mb], w1[mb], higher_is_sig=hi)
                    rows.append({
                        "source": f"stage16_gun_{tag}", "r_band_mm": rbl, "feature": fn,
                        "higher_is_sig": int(hi), "n_sig": int(roc["n_sig"]), "n_bkg": int(roc["n_bkg"]),
                        "roc_auc": f"{roc['auc']:.4f}", "roc_auc_raw": f"{roc['auc_raw']:.4f}",
                        "sig_ret_at_50_fake_rej": f"{roc['sig_ret_50']:.4f}",
                        "sig_ret_at_80_fake_rej": f"{roc['sig_ret_80']:.4f}",
                    })

    # 5c. Stage 15 `hits_micro` exact per-wafer residuals
    if int(staged.get("has_s15_hits", 0)) == 1:
        ont = np.asarray(staged["s15_hits_on_track"], dtype=np.float64) > 0.5
        w1 = np.ones(ont.size, dtype=np.float64)
        for fn, vals in (("abs_du_hit_mc_mm", np.abs(staged["s15_hits_du_hit_mc_mm"])),
                         ("meas_chi2", np.asarray(staged["s15_hits_meas_chi2"], dtype=np.float64))):
            roc = compute_weighted_roc(vals, ont, w1, higher_is_sig=False)
            rows.append({
                "source": "stage15_hits_micro", "r_band_mm": "all_wafer", "feature": fn,
                "higher_is_sig": 0, "n_sig": int(roc["n_sig"]), "n_bkg": int(roc["n_bkg"]),
                "roc_auc": f"{roc['auc']:.4f}", "roc_auc_raw": f"{roc['auc_raw']:.4f}",
                "sig_ret_at_50_fake_rej": f"{roc['sig_ret_50']:.4f}",
                "sig_ret_at_80_fake_rej": f"{roc['sig_ret_80']:.4f}",
            })

    # 5d. Stage 228 `E4ST` dual 3ST vs 4ST (decoupling `r_max_s123_4st` from `r_ift_4st`!)
    if int(staged.get("has_e4st", 0)) == 1:
        tpz = np.asarray(staged["e4st_truth_pz_gev"], dtype=np.float64)
        h3 = np.asarray(staged["e4st_has_lead_track"], dtype=np.float64) > 0.5
        h4 = np.asarray(staged["e4st_has_lead_4st"], dtype=np.float64) > 0.5
        rm3 = np.asarray(staged["e4st_r_max"], dtype=np.float64)
        ri3 = np.asarray(staged["e4st_r_ift"], dtype=np.float64)
        rm4_cpl = np.asarray(staged["e4st_r_max_4st"], dtype=np.float64)
        rm4_dec = np.asarray(staged["e4st_r_max_s123_4st"], dtype=np.float64)
        ri4 = np.asarray(staged["e4st_r_ift_4st"], dtype=np.float64)
        pz3 = np.asarray(staged["e4st_pz0_gev"], dtype=np.float64)
        pz4 = np.asarray(staged["e4st_pz0_4st"], dtype=np.float64)
        hr3 = np.asarray(staged["e4st_truth_hit_ratio"], dtype=np.float64)
        hr4 = np.asarray(staged["e4st_truth_hit_ratio_4st"], dtype=np.float64)
        q3_ok = (
            (np.asarray(staged["e4st_n_layers"], dtype=np.float64) >= 7.0)
            & (np.asarray(staged["e4st_ndof"], dtype=np.float64) >= 9.0)
            & (np.asarray(staged["e4st_chi2_ndf"], dtype=np.float64) < 15.0)
            & np.isfinite(pz3) & (pz3 > 100.0)
        )
        q4_ok = (
            (np.asarray(staged["e4st_n_layers_4st"], dtype=np.float64) >= 7.0)
            & (np.asarray(staged["e4st_ndof_4st"], dtype=np.float64) >= 9.0)
            & (np.asarray(staged["e4st_chi2_ndf_4st"], dtype=np.float64) < 15.0)
            & np.isfinite(pz4) & (pz4 > 100.0)
        )
        n_tot_e4 = max(1, int(tpz.size))
        good3 = h3 & np.isfinite(hr3) & (hr3 >= 0.7) & (np.abs(pz3 - tpz) / np.maximum(tpz, 1.0) <= 0.5)
        good4 = h4 & np.isfinite(hr4) & (hr4 >= 0.7) & (np.abs(pz4 - tpz) / np.maximum(tpz, 1.0) <= 0.5)
        e4_bands = []
        for rbl, rlo, rhi in (("85-95", 85.0, 95.0), ("95-105", 95.0, 105.0), ("105-135", 105.0, 135.0)):
            m3 = h3 & q3_ok & np.isfinite(rm3) & (rm3 >= rlo) & (rm3 < rhi) & (ri3 < 95.0)
            m4_dec = h4 & q4_ok & np.isfinite(rm4_dec) & (rm4_dec >= rlo) & (rm4_dec < rhi) & (ri4 < 95.0)
            m4_cpl = h4 & q4_ok & np.isfinite(rm4_cpl) & (rm4_cpl >= rlo) & (rm4_cpl < rhi) & (ri4 < 95.0)
            n3, n4d, n4c = int(np.sum(m3)), int(np.sum(m4_dec)), int(np.sum(m4_cpl))
            f3 = float(np.sum(m3 & (~good3)) / max(n3, 1))
            f4d = float(np.sum(m4_dec & (~good4)) / max(n4d, 1))
            f4c = float(np.sum(m4_cpl & (~good4)) / max(n4c, 1))
            e4_bands.append({
                "r_band_mm": rbl, "n_3st": n3, "fake_frac_3st": f3,
                "n_4st_decoupled": n4d, "fake_frac_4st_decoupled": f4d,
                "n_4st_coupled": n4c, "fake_frac_4st_coupled": f4c,
                "eff_loss_coupled_vs_decoupled_pp": 100.0 * (n4c - n4d) / max(n4d, 1),
            })
        e4st_summary = {"available": True, "selection": "tight_qual_pz_gt100_rift_lt95", "n_events": n_tot_e4, "bands": e4_bands}
        # Also record 4ST `chi2_ndf_4st` and `in_st0_4st` ROC on `e4st`
        for rbl, rlo, rhi in (("95-105", 95.0, 105.0), ("105-135", 105.0, 135.0)):
            m4 = h4 & np.isfinite(rm4_dec) & (rm4_dec >= rlo) & (rm4_dec < rhi)
            w1 = np.ones(tpz.size, dtype=np.float64)
            for fn, key, hi in (("chi2_ndf_4st", "e4st_chi2_ndf_4st", False), ("in_st0_4st", "e4st_in_st0_4st", True)):
                roc = compute_weighted_roc(np.asarray(staged[key], dtype=np.float64)[m4], good4[m4], w1[m4], higher_is_sig=hi)
                rows.append({
                    "source": "s228_e4st_decoupled", "r_band_mm": rbl, "feature": fn,
                    "higher_is_sig": int(hi), "n_sig": int(roc["n_sig"]), "n_bkg": int(roc["n_bkg"]),
                    "roc_auc": f"{roc['auc']:.4f}", "roc_auc_raw": f"{roc['auc_raw']:.4f}",
                    "sig_ret_at_50_fake_rej": f"{roc['sig_ret_50']:.4f}",
                    "sig_ret_at_80_fake_rej": f"{roc['sig_ret_80']:.4f}",
                })

    if rows:
        _write_tsv(out_dir / "bfake_discriminators.tsv", rows, list(rows[0].keys()))
    return rows, e4st_summary


# ---------------------------------------------------------------------------
# 6. P2d — Unprescaled Radially-Local Differential Data GMM (`bfake_local_gmm.tsv`)
# ---------------------------------------------------------------------------

def run_p2d_local_gmm(
    staged: Mapping[str, np.ndarray],
    soa: Mapping[str, Any] | None,
    bkg_mod: Any,
    out_dir: Path,
) -> dict[str, Any]:
    """
    Radially-local differential GMM on unprescaled 2022-24_back (`w=1`) +
    optional `data_vetogm` (`w=2`, strictly `|dist_coll| < 3564` & `~PASS_KIN_SR_NOM`),
    with strict raw-count guard `n_raw >= 25`, Kish N_eff, and backward-TOF splash UL90.
    """
    w0_2224 = np.asarray(staged["data_bfake_w0"], dtype=np.float64) if int(staged.get("has_data2224", 0)) == 1 else np.zeros(BFAKE_SHAPE)
    w1_2224 = np.asarray(staged["data_bfake_w1"], dtype=np.float64) if int(staged.get("has_data2224", 0)) == 1 else np.zeros(BFAKE_SHAPE)
    w2_2224 = np.asarray(staged["data_bfake_w2"], dtype=np.float64) if int(staged.get("has_data2224", 0)) == 1 else np.zeros(BFAKE_SHAPE)

    # Accumulate `data_vetogm` strictly as a SEPARATE outer-CR stream (never mixed with `data2224`!)
    w0_vgm = np.zeros(BFAKE_SHAPE, dtype=np.float64)
    w1_vgm = np.zeros(BFAKE_SHAPE, dtype=np.float64)
    w2_vgm = np.zeros(BFAKE_SHAPE, dtype=np.float64)
    if soa and soa.get("data_vetogm") and len(soa["data_vetogm"].get("pz0_gev", ())) > 0:
        dv = soa["data_vetogm"]
        n_tot = len(dv["pz0_gev"])
        fl_col = dv.get("flags_s227") if "flags_s227" in dv else dv.get("flags")
        reg_col = dv.get("region_s227") if "region_s227" in dv else dv.get("region")
        if fl_col is None or reg_col is None:
            raise RuntimeError("FAIL-CLOSED BLINDING: data_vetogm missing required flags_s227/flags or region_s227/region!")
        blind_bits = (
            bkg_mod.FLAG_BLIND_L2 | bkg_mod.FLAG_BLIND_L3 | bkg_mod.FLAG_BLIND_L4 | bkg_mod.FLAG_BLINDED_NOPS23
        )
        noncoll_bits = bkg_mod.FLAG_IS_UNP_B1 | bkg_mod.FLAG_IS_UNP_B2 | bkg_mod.FLAG_IS_EMPTY_BCID
        forbid_bits = (
            bkg_mod.FLAG_IS_MC | bkg_mod.FLAG_DEAD_VN_HV | bkg_mod.FLAG_PASS_KIN_SR_NOM
            | bkg_mod.FLAG_IS_W3_VETOGM_PROMPT | blind_bits | noncoll_bits
        )
        step = 2_000_000
        for lo in range(0, n_tot, step):
            hi = min(n_tot, lo + step)
            dc = np.asarray(dv["dist_coll"][lo:hi], dtype=np.int32)
            fl = np.asarray(fl_col[lo:hi], dtype=np.uint32)
            reg = np.asarray(reg_col[lo:hi], dtype=np.int32)
            # Fail-closed blinding defense-in-depth: colliding, |dist_coll|<3564, zero blind/SR/noncoll bits!
            m_ok = (
                (dc == 0) & (np.abs(dc) < 3564) & ((fl & forbid_bits) == 0)
                & (reg != bkg_mod.REG_KIN_SR) & (reg != bkg_mod.REG_RELAXED_SR_ONLY)
            )
            if not np.any(m_ok):
                continue
            idx = np.flatnonzero(m_ok) + lo
            rm = np.asarray(dv["r_max"][idx], dtype=np.float64)
            ri = np.asarray(dv["r_ift"][idx], dtype=np.float64)
            th = np.asarray(dv["theta_mrad"][idx], dtype=np.float64)
            pz = np.asarray(dv["pz0_gev"][idx], dtype=np.float64)
            b_rm = np.searchsorted(BFAKE_RMAX_EDGES, rm, side="right") - 1
            b_ri = np.searchsorted(BFAKE_RIFT_EDGES, ri, side="right") - 1
            b_th = np.searchsorted(BFAKE_TH_EDGES, th, side="right") - 1
            b_pz = np.searchsorted(BFAKE_PZ_EDGES, pz, side="right") - 1
            in_b = (b_rm >= 0) & (b_rm < 13) & (b_ri >= 0) & (b_ri < 5) & (b_th >= 0) & (b_th < 5) & (b_pz >= 0) & (b_pz < 9)
            if not np.any(in_b):
                continue
            idx = idx[in_b]; b_rm = b_rm[in_b]; b_ri = b_ri[in_b]; b_th = b_th[in_b]; b_pz = b_pz[in_b]
            w = np.asarray(dv["weight"][idx], dtype=np.float64) if "weight" in dv else np.full(idx.size, 2.0)
            w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
            fl_i = np.asarray(fl_col[idx], dtype=np.uint32) if fl_col is not None else np.zeros(idx.size, dtype=np.uint32)
            q0 = np.asarray(dv["q0_raw"][idx], dtype=np.float64)
            q1 = np.asarray(dv["q1_raw"][idx], dtype=np.float64)
            is_qvn = np.isfinite(q0) & (q0 < 30.0) & np.isfinite(q1) & (q1 < 30.0)
            is_w1 = ((fl_i & bkg_mod.FLAG_IS_W1_PROMPT2H) != 0) & (~is_qvn)
            vn_cat = np.where(is_qvn, 1, np.where(is_w1, 0, 2))
            sc_bit = ((fl_i & bkg_mod.FLAG_PASS_DOWN_SCINT_NOM) != 0).astype(np.int32)
            nl = np.asarray(dv["n_layers"][idx], dtype=np.int32)
            nd = np.asarray(dv["ndof"][idx], dtype=np.float64)
            c2 = np.asarray(dv["chi2_ndf"][idx], dtype=np.float64)
            is_t = (nl >= 7) & np.isfinite(nd) & (nd >= 9.0) & np.isfinite(c2) & (c2 < 15.0) & (w > 0.0)
            is_l = (nl >= 6) & np.isfinite(nd) & (nd >= 6.0) & np.isfinite(c2) & (c2 < 20.0) & (w > 0.0)
            for qb, mq in ((0, is_l), (1, is_t)):
                if np.any(mq):
                    sel = (b_rm[mq], b_ri[mq], b_th[mq], b_pz[mq], qb, vn_cat[mq], sc_bit[mq])
                    np.add.at(w0_vgm, sel, 1.0)
                    np.add.at(w1_vgm, sel, w[mq])
                    np.add.at(w2_vgm, sel, w[mq] ** 2)

    # Backward-TOF splash (`dt_TOF in (-28, -12) ns` -> bins 12..27 in 1-ns [-40, +20))
    tof_t = np.asarray(staged["data_bck_tof_tight"], dtype=np.float64) if int(staged.get("has_data2224", 0)) == 1 else np.zeros((3, 60, 117))
    tof_sb_r = np.zeros(13, dtype=np.float64)
    for ir in range(13):
        sl_y = slice(ir * 9 + 4, ir * 9 + 9)
        tof_sb_r[ir] = float(np.sum(tof_t[:, 12:28, sl_y]))

    # Evaluate local GMM separately on unprescaled `2022-24` (w=1) and outer-CR `data_vetogm` (never mixed!)
    rows: list[dict[str, Any]] = []
    f_fake_lut = np.zeros((13, 5), dtype=np.float64)
    f_fake_ul90_lut = np.full((13, 5), np.nan, dtype=np.float64)

    for stream_lbl, h0, h1, h2 in (
        ("data2224_unprescaled_w1", w0_2224, w1_2224, w2_2224),
        ("data_vetogm_outer_cr", w0_vgm, w1_vgm, w2_vgm),
    ):
        # Slice r_ift < 95 mm (bins 0,1) and pz >= 100 GeV (bins 4..8)
        s0 = np.sum(h0[:, 0:2, :, 4:9, :, :, :], axis=(1, 3))  # (13, 5, 2, 3, 2)
        s1 = np.sum(h1[:, 0:2, :, 4:9, :, :, :], axis=(1, 3))
        s2 = np.sum(h2[:, 0:2, :, 4:9, :, :, :], axis=(1, 3))
        for ir in range(13):
            rlbl = f"{BFAKE_RMAX_EDGES[ir]:.0f}-{BFAKE_RMAX_EDGES[ir + 1]:.0f}"
            r_fl_raw_rad = float(np.sum(s0[ir, :, 0, 1, 0]))
            r_fl_w_rad = float(np.sum(s1[ir, :, 0, 1, 0]))
            r_ft_w_rad = float(np.sum(s1[ir, :, 1, 1, 0]))
            f_eff_rad = float(np.clip(r_ft_w_rad / r_fl_w_rad, 0.001, 0.90)) if (r_fl_raw_rad >= 25.0 and r_fl_w_rad > 0.0) else float("nan")

            for it in range(5):
                tlbl = f"{BFAKE_TH_EDGES[it]:.0f}-{BFAKE_TH_EDGES[it + 1]:.0f}"
                n_raw_l = float(s0[ir, it, 0, 1, 1])
                sum_w_l = float(s1[ir, it, 0, 1, 1])
                sum_w2_l = float(s2[ir, it, 0, 1, 1])
                n_raw_t = float(s0[ir, it, 1, 1, 1])
                sum_w_t = float(s1[ir, it, 1, 1, 1])
                sum_w2_t = float(s2[ir, it, 1, 1, 1])
                nw1_raw_l = float(s0[ir, it, 0, 0, 1])
                nw1_w_l = float(s1[ir, it, 0, 0, 1])
                nw1_w_t = float(s1[ir, it, 1, 0, 1])
                nf_raw_l = float(s0[ir, it, 0, 1, 0])
                nf_w_l = float(s1[ir, it, 0, 1, 0])
                nf_w_t = float(s1[ir, it, 1, 1, 0])
                neff_l = kish_neff(sum_w_l, sum_w2_l)
                w_eff_t = (sum_w2_t / sum_w_t) if sum_w_t > 0.0 else 1.0

                r_eff = float(np.clip(nw1_w_t / nw1_w_l, 0.05, 0.999)) if (nw1_raw_l >= 25.0 and nw1_w_l > 0.0) else float("nan")
                if nf_raw_l >= 25.0 and nf_w_l > 0.0:
                    f_eff = float(np.clip(nf_w_t / nf_w_l, 0.001, 0.90))
                    f_src = "local_r_th"
                elif math.isfinite(f_eff_rad):
                    f_eff = f_eff_rad
                    f_src = "local_r_shell"
                else:
                    f_eff = float("nan")
                    f_src = "guarded_lt25"

                guard_pass = (n_raw_l >= 25.0) and (nw1_raw_l >= 25.0) and math.isfinite(r_eff) and math.isfinite(f_eff) and (r_eff > f_eff + 0.05)
                if guard_pass:
                    nf_t_est = max(0.0, f_eff * (r_eff * sum_w_l - sum_w_t) / max(r_eff - f_eff, 1.0e-6))
                    ff_loc = min(1.0, nf_t_est / max(sum_w_t, 1.0))
                    p_tl = np.clip(sum_w_t / max(sum_w_l, 1.0), 0.0, 1.0)
                    sig_p = math.sqrt(max(p_tl * (1.0 - p_tl) / max(neff_l, 1.0), 1.0e-9))
                    sig_ff = (f_eff / max(r_eff - f_eff, 0.05)) * sig_p / max(p_tl, 0.1)
                    # Kish-scaled Garwood upper limit when effective weight > 1.5
                    g_ul = (
                        w_eff_t * garwood_upper(nf_t_est / w_eff_t, 0.90)
                        if w_eff_t > 1.5
                        else garwood_upper(nf_t_est, 0.90)
                    )
                    ff_ul90 = min(1.0, max(ff_loc + 1.28155 * sig_ff, g_ul / max(sum_w_t, 1.0)))
                else:
                    nf_t_est = 0.0
                    ff_loc = 0.0
                    ff_ul90 = min(1.0, garwood_upper(0.0, 0.90) / max(neff_l, 1.0)) if neff_l > 0.0 else float("nan")

                if stream_lbl == "data2224_unprescaled_w1":
                    f_fake_lut[ir, it] = ff_loc
                    f_fake_ul90_lut[ir, it] = ff_ul90

                rows.append({
                    "stream": stream_lbl, "r_max_bin_mm": rlbl, "theta_bin_mrad": tlbl,
                    "n_raw_l": int(round(n_raw_l)), "sum_w_l": f"{sum_w_l:.2f}",
                    "kish_neff_l": f"{neff_l:.2f}", "n_raw_t": int(round(n_raw_t)),
                    "sum_w_t": f"{sum_w_t:.2f}", "nw1_raw_l": int(round(nw1_raw_l)),
                    "nf_raw_l": int(round(nf_raw_l)), "f_eff_src": f_src,
                    "guard_nraw_ge25": int(guard_pass),
                    "r_eff": f"{r_eff:.5f}" if math.isfinite(r_eff) else "nan",
                    "f_eff": f"{f_eff:.5f}" if math.isfinite(f_eff) else "nan",
                    "f_fake_local": f"{ff_loc:.6f}",
                    "f_fake_ul90": f"{ff_ul90:.6f}" if math.isfinite(ff_ul90) else "nan",
                    "n_bck_tof_raw_rbin": int(round(tof_sb_r[ir])),
                    "bck_tof_ul90_rbin": f"{garwood_upper(tof_sb_r[ir], 0.90):.4f}",
                })

    _write_tsv(out_dir / "bfake_local_gmm.tsv", rows, list(rows[0].keys()))
    return {
        "rows": rows,
        "f_fake_lut": f_fake_lut,
        "f_fake_ul90_lut": f_fake_ul90_lut,
        "f_fake_ul90_lut_safe": np.where(np.isfinite(f_fake_ul90_lut), f_fake_ul90_lut, 0.0),
        "tof_sb_r": tof_sb_r,
        "tof_ul90_r": np.array([garwood_upper(x, 0.90) for x in tof_sb_r], dtype=np.float64),
    }


# ---------------------------------------------------------------------------
# 7. P3 — Exact Full-Precision Baselines & Monotone R(p_z, theta) + 3-DOF CV
# ---------------------------------------------------------------------------

def _load_wp2_wp3_inputs(
    wp2_path: Path, wp3_summary_path: Path, bgeom_lut_path: Path
) -> dict[str, Any]:
    """Load exact Stage 228 WP2 `B_ineff` (W5/W7 q_raw, exact 3-era Run-3) & WP3 `B_geom` LUT/summary."""
    # Exact Run-3 vs 2022-24 3-era scaling matching frozen WP2 ERA3_NAMES ("2223", "24nocn", "24cn") + long aliases
    era_run3_specs: tuple[tuple[tuple[str, ...], float], ...] = (
        (("2223", "2022_2023"), 1.0),
        (("24nocn", "2024_noCaloNu"), 199.841462 / 50.096985),
        (("24cn", "2024_CaloNu"), 1.0),
    )
    info: dict[str, Any] = {
        "wp2_available": False, "wp3_summary_available": False, "bgeom_lut_available": False,
        "bineff_stage_used": "fallback_prd_ref",
        "bineff_s228_wp0": 2.3e-6 * (265.89 / 116.145),
        "bineff_s228_ul90_wp0": 1.0e-4,
        "bgeom_wp0": None, "bgeom_wp1": None, "bgeom_wp2": None,
        "bgeom_cell_lut": None,
    }
    if wp2_path.is_file():
        w2 = json.loads(wp2_path.read_text(encoding="utf-8"))
        info["wp2_available"] = True
        bi = w2.get("bineff_and_rho01", w2.get("bineff", {}))
        wf = bi.get("waterfall_stages", {}) if isinstance(bi, Mapping) else {}
        # Prefer q_raw stages W5 / W7 for flagship q_raw WPs (NOT legacy q_red W8!)
        loaded_bineff = False
        for st_k in ("W5", "W7"):
            by_era = wf.get(f"{st_k}_by_era")
            if isinstance(by_era, Mapping):
                b_sum = 0.0
                du2_sum = 0.0
                n_finite_eras = 0
                for aliases, sc in era_run3_specs:
                    er = next((by_era[a] for a in aliases if a in by_era and isinstance(by_era[a], Mapping)), None)
                    if er is None:
                        continue
                    v = _safe_float(er.get("b_ineff_fact"))
                    if not (math.isfinite(v) and v >= 0.0):
                        continue
                    u = _safe_float(er.get("b_ineff_fact_ul90"), v)
                    b_sum += v * sc
                    du2_sum += (max(0.0, u - v) * sc) ** 2
                    n_finite_eras += 1
                if n_finite_eras > 0:
                    info["bineff_stage_used"] = f"{st_k}_exact_3era_run3"
                    info["bineff_s228_wp0"] = b_sum
                    info["bineff_s228_ul90_wp0"] = b_sum + math.sqrt(du2_sum)
                    loaded_bineff = True
                    break
            if st_k in wf and isinstance(wf[st_k], Mapping):
                v = _safe_float(wf[st_k].get("b_ineff_fact"))
                u = _safe_float(wf[st_k].get("b_ineff_fact_ul90"))
                if math.isfinite(v) and v >= 0.0:
                    non_cn_ratio = 265.89 / 116.145
                    print(f"[WARN][S228-WP4] WP2 {st_k}_by_era unavailable/non-finite; using non-CaloNu fallback ratio!", file=sys.stderr)
                    info["bineff_stage_used"] = f"{st_k}_noncn_scaled"
                    info["bineff_s228_wp0"] = v * non_cn_ratio
                    info["bineff_s228_ul90_wp0"] = max(info["bineff_s228_wp0"], u * non_cn_ratio) if (math.isfinite(u) and u >= 0.0) else info["bineff_s228_wp0"]
                    loaded_bineff = True
                    break
        if not loaded_bineff:
            print("[WARN][S228-WP4] WP2 summary had no finite W5/W7 B_ineff; retaining fallback PRD reference!", file=sys.stderr)

    wp_res_map: dict[str, Any] = {}
    if wp3_summary_path.is_file():
        w3 = json.loads(wp3_summary_path.read_text(encoding="utf-8"))
        info["wp3_summary_available"] = True
        if isinstance(w3.get("wp_results"), Mapping):
            wp_res_map.update(w3["wp_results"])

    if bgeom_lut_path.is_file():
        with np.load(bgeom_lut_path, allow_pickle=False) as npz:
            info["bgeom_lut_available"] = True
            info["bgeom_cell_lut"] = {k: np.asarray(npz[k]) for k in npz.files}
            if (not wp_res_map) and "wp_summary_json" in npz:
                raw_j = npz["wp_summary_json"]
                wp_res_map.update(json.loads(str(raw_j.item()) if getattr(raw_j, "ndim", 0) == 0 else str(raw_j[0])))

    for wp_pfx, dst in (("WP0", "bgeom_wp0"), ("WP1", "bgeom_wp1"), ("WP2", "bgeom_wp2")):
        matched = None
        for k, rec in wp_res_map.items():
            if isinstance(rec, Mapping) and k.startswith(wp_pfx) and ("Run3" in k or "335" in k):
                if "q30" in k or matched is None:
                    matched = rec
        if matched is not None:
            info[dst] = {
                "yield": _safe_float(matched.get("b_geom"), 0.0),
                "sigma_mc": _safe_float(matched.get("sigma_mc"), 0.0),
                "ul90": _safe_float(matched.get("ul90"), 0.0),
                "neff": _safe_float(matched.get("kish_neff"), 0.0),
            }
    return info


def _eval_signal_30_for_rule(
    engine: Any, bkg_mod: Any, rule: Any, *, allow_prd_legacy: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 30-bin fiducial signal yield & MC variance from GENIE V7 (matching s227)."""
    g_v7 = engine.soa.get("genie_v7")
    if not g_v7 or len(g_v7.get("pz0_gev", ())) == 0:
        z = np.zeros(bkg_mod.N_ANALYSIS_BINS, dtype=np.float64)
        return z, z
    n = len(g_v7["pz0_gev"])
    m = bkg_mod.eval_cut_rule_mask(g_v7, rule, engine.calib, apply_vn_quiet=True, allow_prd_legacy=allow_prd_legacy)
    nu_pdg = np.abs(np.asarray(g_v7["truth_nu_pdg"], dtype=np.int32))
    is_cc = np.asarray(g_v7["truth_is_cc"], dtype=np.int32) != 0
    is_fid = np.asarray(g_v7["truth_is_fid"], dtype=np.int32) != 0
    p_mu_t = np.asarray(g_v7.get("truth_mu_p_gev", g_v7["truth_pz_gev"]), dtype=np.float64)
    ms = m & is_cc & (nu_pdg == 14) & is_fid & ((~np.isfinite(p_mu_t)) | (p_mu_t >= float(rule.pz_min_gev)))
    w = np.asarray(g_v7["weight"], dtype=np.float64)
    w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    bins = bkg_mod._assign_analysis_bin_30(
        g_v7["pz0_gev"], np.asarray(g_v7.get("charge", np.full(n, -1.0)), dtype=np.float64),
        g_v7["theta_mrad"], g_v7.get("y_nu_reco"), p0_gev=g_v7.get("p0_gev"), r_vn_mm=g_v7.get("r_vn"),
    )
    s30 = np.bincount(bins[ms], weights=w[ms], minlength=bkg_mod.N_ANALYSIS_BINS).astype(np.float64)
    v30 = np.bincount(bins[ms], weights=(w[ms] ** 2), minlength=bkg_mod.N_ANALYSIS_BINS).astype(np.float64)
    return s30, v30


def _eval_local_bfake_for_rule(
    engine: Any, bkg_mod: Any, rule: Any, f_fake_lut: np.ndarray, f_fake_ul90_lut: np.ndarray
) -> tuple[float, float, np.ndarray]:
    """Apply Stage 228 radially-local differential f_fake(r_k, theta_j) * N_cand(r_k, theta_j)."""
    g_v7 = engine.soa.get("genie_v7")
    if not g_v7 or len(g_v7.get("pz0_gev", ())) == 0:
        return 0.0, 0.0, np.zeros(bkg_mod.N_ANALYSIS_BINS, dtype=np.float64)
    m = bkg_mod.eval_cut_rule_mask(g_v7, rule, engine.calib, apply_vn_quiet=True, allow_prd_legacy=False)
    if not np.any(m):
        return 0.0, 0.0, np.zeros(bkg_mod.N_ANALYSIS_BINS, dtype=np.float64)
    w = np.where(np.isfinite(g_v7["weight"][m]) & (g_v7["weight"][m] > 0.0), g_v7["weight"][m], 0.0)
    ir = np.clip(np.searchsorted(BFAKE_RMAX_EDGES, g_v7["r_max"][m], side="right") - 1, 0, 12)
    it = np.clip(np.searchsorted(BFAKE_TH_EDGES, g_v7["theta_mrad"][m], side="right") - 1, 0, 4)
    n = len(g_v7["pz0_gev"])
    bins = bkg_mod._assign_analysis_bin_30(
        g_v7["pz0_gev"], np.asarray(g_v7.get("charge", np.full(n, -1.0)), dtype=np.float64),
        g_v7["theta_mrad"], g_v7.get("y_nu_reco"), p0_gev=g_v7.get("p0_gev"), r_vn_mm=g_v7.get("r_vn"),
    )[m]
    wf = w * f_fake_lut[ir, it]
    wu = w * f_fake_ul90_lut[ir, it]
    y30 = np.bincount(bins, weights=wf, minlength=bkg_mod.N_ANALYSIS_BINS).astype(np.float64)
    return float(np.sum(wf)), max(float(np.sum(wf)), float(np.sum(wu))), y30


def _woodbury_eval_single(
    sat_mod: Any,
    s_30: np.ndarray,
    b_nonnu_30: np.ndarray,
    b_nf_30: np.ndarray,
    b_ot_30: np.ndarray,
    v_mc_30: np.ndarray,
    *,
    transfer_4st: Mapping[str, Any],
    tracking_mode: str,
    layout_mode: str = "era_split",
    apply_eff_ratio: bool = True,
    vs_30: np.ndarray | None = None,
) -> dict[str, float]:
    tier_key = "T3_hybrid_43st" if tracking_mode == "hybrid_43st" else "T0_master_3st"
    cfg = transfer_4st["override_by_tier"][tier_key]["n_truth_bins_30"]
    eff_r = np.asarray(cfg["eff_ratio_30"], dtype=np.float64) if apply_eff_ratio else np.ones(30, dtype=np.float64)
    pmu = np.asarray(cfg["pilot_mc_rel_unc_30"], dtype=np.float64)
    s_eff = np.maximum(np.asarray(s_30, dtype=np.float64) * eff_r, 0.0)
    v_base = np.maximum(np.asarray(v_mc_30, dtype=np.float64), 0.0)
    if vs_30 is not None:
        v_base = v_base + np.maximum(np.asarray(vs_30, dtype=np.float64), 0.0) * (eff_r ** 2)
    vmc = v_base + (pmu * s_eff) ** 2
    wb = sat_mod.compute_woodbury_asimov_metrics_batch(
        s_eff[None, :], b_nonnu_30[None, :], b_nf_30[None, :], b_ot_30[None, :], vmc[None, :],
        layout_mode=layout_mode,
    )
    return {
        "S": float(np.sum(s_eff)),
        "sigma_xsec_inc": 100.0 * float(wb["sigma_xsec_inc"][0]),
        "sigma_30bin_tikh": 100.0 * float(wb["sigma_30bin_tikh"][0]),
        "EW_100_1000": 100.0 * float(wb["ew_100_1000"][0]),
        "EW_gt1000": 100.0 * float(wb["ew_gt1000"][0]),
    }


def _build_p3_cell_tensors(
    engine: Any,
    bkg_mod: Any,
    p2d: Mapping[str, Any],
    wp23: Mapping[str, Any],
) -> dict[str, Any]:
    """
    Precompute once exact per-cell 30-bin tensors on:
      (fold=2, ir=9, ip=4, it=3, iphi=8, iq=2, iera=2, bin30=30)
    plus exact 30x30 truth-vs-reco unfolding migration matrix `M_resp[fold, 9, 4, 3, 30, 30]`!
    Strict 2-fold split uses `event_id % 2` (weights x 2.0 per fold -> full Run-3 normalization).
    """
    shape8 = (2, 9, 4, 3, 8, 2, 2, 30)
    S_c = np.zeros(shape8, dtype=np.float64)
    vS_c = np.zeros(shape8, dtype=np.float64)
    Bnf_c = np.zeros(shape8, dtype=np.float64)
    vBnf_c = np.zeros(shape8, dtype=np.float64)
    Bot_c = np.zeros(shape8, dtype=np.float64)
    vBot_c = np.zeros(shape8, dtype=np.float64)
    Bnh_c = np.zeros(shape8, dtype=np.float64)
    vBnh_c = np.zeros(shape8, dtype=np.float64)
    Bfake_c = np.zeros(shape8, dtype=np.float64)
    Bfake_ul_c = np.zeros(shape8, dtype=np.float64)
    M_resp = np.zeros((2, 9, 4, 3, 30, 30), dtype=np.float64)

    # Base quality rule covering the entire P3 search domain (r_IFT < 95 decoupled, r_vn < 120, theta < 35, pz >= 100)
    base_rule = bkg_mod.CutRule(
        rule_id="P3_DOMAIN", coord_mode="circle", r_max_mm=135.0, r_ift_mm=95.0, r_vn_mm=120.0,
        theta_mrad=35.0, pz_min_gev=100.0, charge_mode="q_raw", q_vn_cut_pc=30.0,
        tracking_mode="hybrid_43st", layout_mode="era_split",
    )
    tier_cfg = engine.transfer_4st["override_by_tier"]["T3_hybrid_43st"]["n_truth_bins_30"]
    eff_r30 = np.asarray(tier_cfg["eff_ratio_30"], dtype=np.float64)
    pb_supp = float(tier_cfg.get("b_nf_pbmag_suppression", 0.01))
    rw_rat = float(tier_cfg.get("b_nf_radialw_ratio", 1.0))

    def _cell_idx(st: Mapping[str, np.ndarray], m: np.ndarray) -> tuple[np.ndarray, ...]:
        n = len(st["pz0_gev"])
        ev_id = np.asarray(st["event_id"][m], dtype=np.uint64) if "event_id" in st else np.arange(np.sum(m), dtype=np.uint64)
        fold = (ev_id & np.uint64(1)).astype(np.int32)
        rm = np.asarray(st["r_max"][m], dtype=np.float64)
        pz = np.asarray(st["pz0_gev"][m], dtype=np.float64)
        th = np.asarray(st["theta_mrad"][m], dtype=np.float64)
        x_i = np.asarray(st["x_ift"][m], dtype=np.float64) if "x_ift" in st else np.full(rm.size, np.nan)
        y_i = np.asarray(st["y_ift"][m], dtype=np.float64) if "y_ift" in st else np.full(rm.size, np.nan)
        x_v = np.asarray(st["x_vn"][m], dtype=np.float64) if "x_vn" in st else np.zeros(rm.size)
        y_v = np.asarray(st["y_vn"][m], dtype=np.float64) if "y_vn" in st else np.zeros(rm.size)
        phi = np.where(np.isfinite(x_i) & np.isfinite(y_i), np.arctan2(y_i, x_i), np.arctan2(y_v, x_v))
        q = np.asarray(st["charge"][m], dtype=np.float64) if "charge" in st else np.full(rm.size, -1.0)
        per = np.asarray(st["period_id"][m], dtype=np.int32) if "period_id" in st else np.zeros(rm.size, dtype=np.int32)
        fl = np.asarray(st.get("flags_s227", st.get("flags", np.zeros(n, dtype=np.uint32)))[m], dtype=np.uint32)
        iera = ((per == bkg_mod.PERIOD_2024_CALO) | ((fl & bkg_mod.FLAG_IS_CALONU_RUN) != 0)).astype(np.int32)
        ir = np.clip(np.searchsorted(P3_R_SHELL_EDGES, rm, side="right") - 1, 0, 8)
        ip = np.clip(np.searchsorted(P3_PZ_EDGES, pz, side="right") - 1, 0, 3)
        it = np.clip(np.searchsorted(P3_TH_EDGES, th, side="right") - 1, 0, 2)
        iphi = np.clip(np.searchsorted(P3_PHI_EDGES, phi, side="right") - 1, 0, 7)
        iq = (q > 0.0).astype(np.int32)
        b30 = bkg_mod._assign_analysis_bin_30(
            pz, q, th, st["y_nu_reco"][m] if "y_nu_reco" in st else None,
            p0_gev=st["p0_gev"][m] if "p0_gev" in st else None,
            r_vn_mm=st["r_vn"][m] if "r_vn" in st else None,
        )
        return fold, ir, ip, it, iphi, iq, iera, b30, rm, th

    g_v7 = engine.soa.get("genie_v7")
    g_dn = engine.soa.get("genie_down100")
    has_dn = bool(g_dn and len(g_dn.get("pz0_gev", ())) > 0 and np.any(np.asarray(g_dn["weight"]) > 0.0))
    ff_lut = np.asarray(p2d["f_fake_lut"], dtype=np.float64)
    ff_ul = np.asarray(p2d["f_fake_ul90_lut_safe"], dtype=np.float64)

    for st, is_dn in ((g_v7, False), (g_dn, True)):
        if not st or len(st.get("pz0_gev", ())) == 0:
            continue
        m_p = bkg_mod.eval_cut_rule_mask(st, base_rule, engine.calib, apply_vn_quiet=True, allow_prd_legacy=False)
        if not np.any(m_p):
            continue
        fold, ir, ip, it, iphi, iq, iera, b30, rm, th = _cell_idx(st, m_p)
        w = 2.0 * np.where(np.isfinite(st["weight"][m_p]) & (st["weight"][m_p] > 0.0), st["weight"][m_p], 0.0)
        nu_pdg = np.abs(np.asarray(st["truth_nu_pdg"][m_p], dtype=np.int32))
        is_cc = np.asarray(st["truth_is_cc"][m_p], dtype=np.int32) != 0
        is_fid = np.asarray(st["truth_is_fid"][m_p], dtype=np.int32) != 0
        vz = np.asarray(st["truth_vz_mm"][m_p], dtype=np.float64)
        p_t = np.asarray(st.get("truth_mu_p_gev", st["truth_pz_gev"])[m_p], dtype=np.float64)
        in_dz = vz >= -1769.65
        own = in_dz if is_dn else ((~in_dz) | (not has_dn))

        # Local differential B_fake for all quiet-VN candidates
        if not is_dn:
            ir_bf = np.clip(np.searchsorted(BFAKE_RMAX_EDGES, rm, side="right") - 1, 0, 12)
            it_bf = np.clip(np.searchsorted(BFAKE_TH_EDGES, th, side="right") - 1, 0, 4)
            np.add.at(Bfake_c, (fold, ir, ip, it, iphi, iq, iera, b30), w * ff_lut[ir_bf, it_bf])
            np.add.at(Bfake_ul_c, (fold, ir, ip, it, iphi, iq, iera, b30), w * ff_ul[ir_bf, it_bf])

        # Signal (fiducial nu_mu CC, truth p >= 100 GeV) + 30x30 truth-vs-reco unfolding migration matrix
        if not is_dn:
            ms = is_cc & (nu_pdg == 14) & is_fid & ((~np.isfinite(p_t)) | (p_t >= 100.0))
            assert ms.dtype == np.bool_, f"Expected bool mask for signal, got {ms.dtype}"
            if np.any(ms):
                ws = w[ms] * eff_r30[b30[ms]]
                np.add.at(S_c, (fold[ms], ir[ms], ip[ms], it[ms], iphi[ms], iq[ms], iera[ms], b30[ms]), ws)
                np.add.at(vS_c, (fold[ms], ir[ms], ip[ms], it[ms], iphi[ms], iq[ms], iera[ms], b30[ms]), ws ** 2)
                # Truth bin30 using exact LOS rapidity `computeRapidityLOS(truth_vx_mm, truth_vy_mm, ca, -12.3)`
                idx_mp = np.flatnonzero(m_p)
                idx_ms = idx_mp[ms]
                y_tru = _compute_truth_rapidity_los(st, idx_ms)
                t_pdg = np.asarray(st["truth_pdg"][idx_ms], dtype=np.int32)
                t_q = np.where(t_pdg == -13, 1.0, -1.0)
                p_mu_tru = np.where(np.isfinite(p_t[ms]) & (p_t[ms] > 0.0), p_t[ms], np.asarray(st["truth_pz_gev"][idx_ms], dtype=np.float64))
                b30_t = bkg_mod._assign_analysis_bin_30(
                    p_mu_tru, t_q, th[ms], y_tru, p0_gev=p_mu_tru, r_vn_mm=None,
                )
                np.add.at(M_resp, (fold[ms], ir[ms], ip[ms], it[ms], b30_t, b30[ms]), ws)

        # B_nu_ot
        m_ot = own & ((is_cc & ((nu_pdg == 12) | (nu_pdg == 16))) | (~is_cc))
        if np.any(m_ot):
            wo = w[m_ot] * eff_r30[b30[m_ot]]
            np.add.at(Bot_c, (fold[m_ot], ir[m_ot], ip[m_ot], it[m_ot], iphi[m_ot], iq[m_ot], iera[m_ot], b30[m_ot]), wo)
            np.add.at(vBot_c, (fold[m_ot], ir[m_ot], ip[m_ot], it[m_ot], iphi[m_ot], iq[m_ot], iera[m_ot], b30[m_ot]), wo ** 2)

        # B_nu_nf (4a..4d with hybrid_43st suppression)
        m_nc = own & is_cc & (nu_pdg == 14)
        for m_sub, sc in (
            (m_nc & is_fid & (p_t < 100.0) & (not is_dn), 1.0),
            (m_nc & (~is_fid) & (~in_dz) & (not is_dn), rw_rat),
            (m_nc & (~is_fid) & (vz >= -1769.65), pb_supp),
        ):
            if np.any(m_sub):
                wn = w[m_sub] * sc
                np.add.at(Bnf_c, (fold[m_sub], ir[m_sub], ip[m_sub], it[m_sub], iphi[m_sub], iq[m_sub], iera[m_sub], b30[m_sub]), wn)
                np.add.at(vBnf_c, (fold[m_sub], ir[m_sub], ip[m_sub], it[m_sub], iphi[m_sub], iq[m_sub], iera[m_sub], b30[m_sub]), wn ** 2)

    # B_nh normalized PER FOLD (each fold is already x2 full Run-3 lumi!) + vBnh_c from nh_ref.var_mc_30
    nh_ref = engine.evaluate_b_nh(base_rule, allow_prd_legacy=False)
    nh_tot_30 = np.asarray(nh_ref.yield_30, dtype=np.float64)
    nh_var_30 = np.asarray(nh_ref.var_mc_30, dtype=np.float64)
    s_per_fold_bin = np.maximum(np.sum(S_c, axis=(1, 2, 3, 4, 5, 6), keepdims=True), 1.0e-12)
    frac_s = S_c / s_per_fold_bin
    Bnh_c = frac_s * nh_tot_30[None, None, None, None, None, None, None, :]
    vBnh_c = frac_s * nh_var_30[None, None, None, None, None, None, None, :]
    bnh_du_ratio = max(0.0, float(nh_ref.ul90) - float(nh_ref.total_yield)) / max(float(nh_ref.total_yield), 1.0e-12)

    # B_geom cell LUT from WP3 (`bgeom_cell_lut.npz`: 15 r_max x 4 pz x 5 theta x 8 phi x 2 q[mup,mum] x 4 eras!)
    Bgeom_c = np.zeros(shape8, dtype=np.float64)
    vBgeom_c = np.zeros(shape8, dtype=np.float64)
    vBgeom_cell6 = np.zeros((2, 9, 4, 3, 8, 2, 2), dtype=np.float64)
    lut = wp23.get("bgeom_cell_lut")
    if isinstance(lut, Mapping) and "bgeom_yield" in lut:
        raw_y = np.asarray(lut["bgeom_yield"], dtype=np.float64)
        raw_v = np.asarray(lut.get("bgeom_var_mc", np.zeros_like(raw_y)), dtype=np.float64)
        if raw_y.shape != (15, 4, 5, 8, 2, 4):
            raise ValueError(f"Unexpected WP3 bgeom_yield shape {raw_y.shape}; expected (15, 4, 5, 8, 2, 4)")
        q_lbls = [str(x) for x in lut.get("charge_labels", ["mup", "mum"])]
        flip_q = len(q_lbls) == 2 and q_lbls[0].lower().startswith("mup")
        if flip_q:
            raw_y = raw_y[:, :, :, :, ::-1, :]
            raw_v = raw_v[:, :, :, :, ::-1, :]

        def _collapse_axes(arr: np.ndarray, has_phi: bool) -> np.ndarray:
            # Collapse r: 15 -> 9 ([0:3]->0, [3:11]->1..8); th: 5 -> 3 (0, 1, 2+3); era: 4 -> 2 ([0+1+3]->0, 2->1)
            r_sh = (9,) + arr.shape[1:]
            r_o = np.zeros(r_sh, dtype=np.float64)
            r_o[0] = np.sum(arr[0:3], axis=0)
            r_o[1:9] = arr[3:11]
            t_sh = r_o.shape[:2] + (3,) + r_o.shape[3:]
            t_o = np.zeros(t_sh, dtype=np.float64)
            t_o[:, :, 0] = r_o[:, :, 0]
            t_o[:, :, 1] = r_o[:, :, 1]
            t_o[:, :, 2] = r_o[:, :, 2] + r_o[:, :, 3]
            ea = 5 if has_phi else 4
            e_sh = t_o.shape[:ea] + (2,) + t_o.shape[ea + 1 :]
            e_o = np.zeros(e_sh, dtype=np.float64)
            if has_phi:
                e_o[:, :, :, :, :, 0] = t_o[:, :, :, :, :, 0] + t_o[:, :, :, :, :, 1] + t_o[:, :, :, :, :, 3]
                e_o[:, :, :, :, :, 1] = t_o[:, :, :, :, :, 2]
            else:
                e_o[:, :, :, :, 0] = t_o[:, :, :, :, 0] + t_o[:, :, :, :, 1] + t_o[:, :, :, :, 3]
                e_o[:, :, :, :, 1] = t_o[:, :, :, :, 2]
            return e_o

        e_y = _collapse_axes(raw_y, has_phi=True)  # (9, 4, 3, 8, 2, 2)
        e_v = _collapse_axes(raw_v, has_phi=True)
        # Preserve per-(ir, ip, it, iq, iera) 30-bin shape from `bgeom_bin30_yield` when present!
        if "bgeom_bin30_yield" in lut and np.asarray(lut["bgeom_bin30_yield"]).shape == (15, 4, 5, 2, 4, 30):
            raw_b30 = np.asarray(lut["bgeom_bin30_yield"], dtype=np.float64)
            if flip_q:
                raw_b30 = raw_b30[:, :, :, ::-1, :, :]
            e_b30 = _collapse_axes(raw_b30, has_phi=False)  # (9, 4, 3, 2, 2, 30)
            s_cell = np.sum(e_b30, axis=-1, keepdims=True)
            glob_s = np.sum(e_b30, axis=(0, 1, 2, 3, 4))
            glob_p = (glob_s / float(np.sum(glob_s))) if float(np.sum(glob_s)) > 0.0 else np.full(30, 1.0 / 30.0)
            cell_p = np.where(s_cell > 0.0, e_b30 / np.maximum(s_cell, 1.0e-300), glob_p[None, None, None, None, None, :])
        else:
            cell_p = np.full((9, 4, 3, 2, 2, 30), 1.0 / 30.0, dtype=np.float64)
        p_exp = cell_p[:, :, :, None, :, :, :]  # (9, 4, 3, 1, 2, 2, 30)
        # Preserve diagonal total variance across 30 bins using bgeom_bin30_var_mc if present, else linear p_exp!
        if "bgeom_bin30_var_mc" in lut and np.asarray(lut["bgeom_bin30_var_mc"]).shape == (15, 4, 5, 2, 4, 30):
            raw_bv30 = np.asarray(lut["bgeom_bin30_var_mc"], dtype=np.float64)
            if flip_q:
                raw_bv30 = raw_bv30[:, :, :, ::-1, :, :]
            e_bv30 = _collapse_axes(raw_bv30, has_phi=False)
            sv_cell = np.sum(e_bv30, axis=-1, keepdims=True)
            pv_exp = np.where(sv_cell > 0.0, e_bv30 / np.maximum(sv_cell, 1.0e-300), cell_p)[:, :, :, None, :, :, :]
        else:
            pv_exp = p_exp
        for f_i in range(2):
            Bgeom_c[f_i] = e_y[..., None] * p_exp
            vBgeom_c[f_i] = e_v[..., None] * pv_exp
            vBgeom_cell6[f_i] = e_v
    else:
        print("[WARN][S228-WP4] WP3 bgeom_cell_lut.npz not found — using radial proxy fallback!", file=sys.stderr)
        bg_base = float((wp23.get("bgeom_wp0") or {}).get("yield", 0.034))
        for ir_i, rv in enumerate(P3_R_CANDS):
            shell_w = bg_base * (0.04 if rv <= 95.0 else 0.15 * math.exp(0.06 * (rv - 95.0)))
            cell_y = shell_w / (4 * 3 * 8 * 2 * 2)
            Bgeom_c[:, ir_i] = cell_y / 30.0
            vBgeom_cell6[:, ir_i] = (0.25 * cell_y) ** 2
            vBgeom_c[:, ir_i] = ((0.25 * cell_y) ** 2) / 30.0

    # B_ineff from WP2 (tiny ~4e-6 at Run-3, distributed uniformly over cells)
    Bineff_c = np.full(shape8, float(wp23["bineff_s228_wp0"]) / (9 * 4 * 3 * 8 * 2 * 2 * 30), dtype=np.float64)
    bineff_du = max(0.0, float(wp23["bineff_s228_ul90_wp0"]) - float(wp23["bineff_s228_wp0"]))

    Bnn_c = Bgeom_c + Bineff_c + Bnh_c + Bfake_c
    vMC_c = vS_c + vBnf_c + vBot_c + vBnh_c + vBgeom_c
    return {
        "S": S_c, "Bnf": Bnf_c, "Bot": Bot_c, "Bnn": Bnn_c, "vMC": vMC_c,
        "Bgeom": Bgeom_c, "vBgeom_cell6": vBgeom_cell6, "Bnh": Bnh_c, "Bineff": Bineff_c,
        "Bfake": Bfake_c, "Bfake_ul": Bfake_ul_c, "M_resp": M_resp,
        "bnh_du_ratio": np.array(bnh_du_ratio, dtype=np.float64),
        "bineff_du": np.array(bineff_du, dtype=np.float64),
    }


def _unfolding_metrics(m_resp: np.ndarray) -> tuple[float, float, float, float]:
    """Compute (min_pur30, mean_pur30, y_marg_pur5, condition_number_kappa) from 30x30 truth-vs-reco matrix."""
    col_sum = np.sum(m_resp, axis=0)
    row_sum = np.sum(m_resp, axis=1)
    pop = (col_sum > 1.0) & (row_sum > 1.0)
    if not np.any(pop):
        return 0.0, 0.0, 0.0, 1.0e9
    pur30 = np.diag(m_resp)[pop] / col_sum[pop]
    m_sub = m_resp[np.ix_(pop, pop)]
    c_sub = np.maximum(np.sum(m_sub, axis=0, keepdims=True), 1.0e-12)
    sv = np.linalg.svd(m_sub / c_sub, compute_uv=False)
    kappa = float(sv[0] / max(sv[-1], 1.0e-9)) if sv.size > 0 else 1.0e9
    # 5-bin rapidity marginal purity (5 y x 6 q/E -> sum over q/E axes 1 & 3)
    m_y = np.sum(m_resp.reshape(5, 6, 5, 6), axis=(1, 3))
    cy = np.sum(m_y, axis=0)
    pop_y = cy > 1.0
    y_pur = float(np.mean(np.diag(m_y)[pop_y] / cy[pop_y])) if np.any(pop_y) else 0.0
    return float(np.min(pur30)), float(np.mean(pur30)), y_pur, kappa


def _score_p3_mask(
    tensors: Mapping[str, np.ndarray],
    fold: int,
    mask_cell: np.ndarray,
    sat_mod: Any,
    transfer_4st: Mapping[str, Any],
    *,
    kappa_wp0: float,
) -> dict[str, float]:
    """Score any cell selection mask `(9, 4, 3, 8, 2, 2)` on `fold` (0 or 1) via exact Woodbury."""
    m = mask_cell[..., None]
    s30 = np.sum(tensors["S"][fold] * m, axis=(0, 1, 2, 3, 4, 5))
    bnf30 = np.sum(tensors["Bnf"][fold] * m, axis=(0, 1, 2, 3, 4, 5))
    bot30 = np.sum(tensors["Bot"][fold] * m, axis=(0, 1, 2, 3, 4, 5))
    bnn30 = np.sum(tensors["Bnn"][fold] * m, axis=(0, 1, 2, 3, 4, 5))
    vmc30 = np.sum(tensors["vMC"][fold] * m, axis=(0, 1, 2, 3, 4, 5))
    b_geom = float(np.sum(tensors["Bgeom"][fold] * m))
    # Sum B_geom variance BEFORE taking sqrt (never sum sqrt(v) linearly across cells!)
    var_bg = float(np.sum(tensors["vBgeom_cell6"][fold] * mask_cell))
    du_bg = 1.28155 * math.sqrt(max(0.0, var_bg))
    b_nh = float(np.sum(tensors["Bnh"][fold] * m))
    b_ineff = float(np.sum(tensors["Bineff"][fold] * m))
    du_nh = b_nh * float(tensors["bnh_du_ratio"])
    du_in = float(tensors["bineff_du"])
    b_fake = float(np.sum(tensors["Bfake"][fold] * m))
    b_fake_ul = float(np.sum(tensors["Bfake_ul"][fold] * m))
    du_fk = max(0.0, b_fake_ul - b_fake)
    b_ul90 = float(np.sum(bnn30)) + math.sqrt(du_bg ** 2 + du_nh ** 2 + du_in ** 2 + du_fk ** 2)

    wb = _woodbury_eval_single(
        sat_mod, s30, bnn30, bnf30, bot30, vmc30,
        transfer_4st=transfer_4st, tracking_mode="hybrid_43st", apply_eff_ratio=False,
    )
    m_frac = np.mean(mask_cell.astype(np.float64), axis=(3, 4, 5))
    m_resp = np.tensordot(m_frac, tensors["M_resp"][fold], axes=([0, 1, 2], [0, 1, 2]))
    min_p, mean_p, y_pur, kappa = _unfolding_metrics(m_resp)
    return {
        "S": wb["S"], "B_nonnu": float(np.sum(bnn30)), "B_nu": float(np.sum(bnf30 + bot30)),
        "B_geom": b_geom, "B_nh": b_nh, "B_ineff": b_ineff, "B_fake": b_fake, "B_UL90": b_ul90,
        "sigma_xsec_inc": wb["sigma_xsec_inc"], "sigma_30bin_tikh": wb["sigma_30bin_tikh"],
        "EW_100_1000": wb["EW_100_1000"], "EW_gt1000": wb["EW_gt1000"],
        "mean_purity": mean_p, "y_marg_purity": y_pur, "min_purity": min_p, "kappa": kappa,
        "kappa_ratio": kappa / max(kappa_wp0, 1.0e-6),
    }


def _kgrid_to_mask(k_grid: np.ndarray) -> np.ndarray:
    """Convert `(4, 3)` monotone index matrix `k in 0..8` to `(9, 4, 3, 8, 2, 2)` boolean mask."""
    ir = np.arange(9, dtype=np.int32)[:, None, None]
    m3 = ir <= k_grid[None, :, :]
    return np.broadcast_to(m3[:, :, :, None, None, None], (9, 4, 3, 8, 2, 2)).copy()


def _unfolding_feasible(sc: Mapping[str, float], pur30_floor: float) -> bool:
    return (sc["y_marg_purity"] >= 0.75) and (sc["mean_purity"] >= pur30_floor) and (sc["kappa_ratio"] <= 1.10)


def _fit_tier_a_monotone(
    tensors: Mapping[str, np.ndarray],
    train_fold: int,
    sat_mod: Any,
    transfer_4st: Mapping[str, Any],
    *,
    kappa_wp0: float,
    pur30_floor: float,
    lam_l2: float = 0.002,
) -> tuple[np.ndarray, dict[str, float]]:
    """Multi-start exact monotone coordinate descent (`dR/dp_z >= 0`, `dR/dtheta <= 0`) + unfolding caps."""
    def _obj(kg: np.ndarray) -> tuple[float, dict[str, float]]:
        sc = _score_p3_mask(tensors, train_fold, _kgrid_to_mask(kg), sat_mod, transfer_4st, kappa_wp0=kappa_wp0)
        rm = P3_R_CANDS[kg]
        l2 = lam_l2 * (
            float(np.sum(((rm[1:, :] - rm[:-1, :]) / 10.0) ** 2))
            + float(np.sum(((rm[:, 1:] - rm[:, :-1]) / 10.0) ** 2))
        )
        pen = 0.0
        if sc["y_marg_purity"] < 0.75:
            pen += 20.0 * (0.75 - sc["y_marg_purity"])
        if sc["mean_purity"] < pur30_floor:
            pen += 20.0 * (pur30_floor - sc["mean_purity"])
        if sc["kappa_ratio"] > 1.10:
            pen += 10.0 * (sc["kappa_ratio"] - 1.10)
        return sc["sigma_xsec_inc"] + 0.15 * sc["sigma_30bin_tikh"] + l2 + pen, sc

    best_kg = np.full((4, 3), 1, dtype=np.int32)  # WP0 95 mm anchor
    best_val, best_sc = _obj(best_kg)
    starts = [np.full((4, 3), k0, dtype=np.int32) for k0 in (1, 3, 5, 7)]
    starts.append(np.array([[1, 1, 0], [2, 1, 1], [4, 3, 1], [6, 4, 2]], dtype=np.int32))
    for st in starts:
        cur = st.copy()
        cur_val, cur_sc = _obj(cur)
        for _ in range(12):
            improved = False
            for ip in range(4):
                for it in range(3):
                    lo = max(cur[ip - 1, it] if ip > 0 else 0, cur[ip, it + 1] if it < 2 else 0)
                    hi = min(cur[ip + 1, it] if ip < 3 else 8, cur[ip, it - 1] if it > 0 else 8)
                    for kv in range(int(lo), int(hi) + 1):
                        if kv == int(cur[ip, it]):
                            continue
                        cand = cur.copy()
                        cand[ip, it] = kv
                        val, sc = _obj(cand)
                        if val < cur_val - 1.0e-7:
                            cur, cur_val, cur_sc = cand, val, sc
                            improved = True
            if not improved:
                break
        if cur_val < best_val:
            best_kg, best_val, best_sc = cur, cur_val, cur_sc
    return best_kg, best_sc


def _fit_tier_a_smooth(
    tensors: Mapping[str, np.ndarray],
    train_fold: int,
    sat_mod: Any,
    transfer_4st: Mapping[str, Any],
    *,
    kappa_wp0: float,
    pur30_floor: float,
) -> tuple[dict[str, float], np.ndarray, dict[str, float]]:
    """3-DOF smooth benchmark: R(p_z, theta) = clip(R_inf - a / (p_z/100) - b * theta, 85, 135)."""
    best_p = {"R_inf_mm": 95.0, "a_mm": 0.0, "b_mm_per_mrad": 0.0}
    best_kg = np.full((4, 3), 1, dtype=np.int32)
    best_sc = _score_p3_mask(tensors, train_fold, _kgrid_to_mask(best_kg), sat_mod, transfer_4st, kappa_wp0=kappa_wp0)
    best_val = best_sc["sigma_xsec_inc"] + 0.15 * best_sc["sigma_30bin_tikh"]
    seen: set[bytes] = {best_kg.tobytes()}
    for r_inf in (100.0, 105.0, 110.0, 115.0, 120.0, 125.0, 130.0, 135.0):
        for a_v in (0.0, 5.0, 10.0, 15.0, 22.0, 30.0):
            for b_v in (0.0, 0.25, 0.5, 0.8, 1.2):
                r_mat = r_inf - a_v / (P3_PZ_CENTERS[:, None] / 100.0) - b_v * P3_TH_CENTERS[None, :]
                kg = np.clip(np.searchsorted(P3_R_CANDS, np.clip(r_mat, 85.0, 135.0), side="right") - 1, 0, 8).astype(np.int32)
                key = kg.tobytes()
                if key in seen:
                    continue
                seen.add(key)
                sc = _score_p3_mask(tensors, train_fold, _kgrid_to_mask(kg), sat_mod, transfer_4st, kappa_wp0=kappa_wp0)
                if not _unfolding_feasible(sc, pur30_floor):
                    continue
                val = sc["sigma_xsec_inc"] + 0.15 * sc["sigma_30bin_tikh"]
                if val < best_val:
                    best_val, best_kg, best_sc = val, kg, sc
                    best_p = {"R_inf_mm": r_inf, "a_mm": a_v, "b_mm_per_mrad": b_v}
    return best_p, best_kg, best_sc


def _tier_b_mask(r0_mat: np.ndarray, gamma_bend: float, delta_calonu: float) -> np.ndarray:
    """
    3-DOF physics-structured Tier B envelope:
      R(p_z, theta, phi, q, era) = min(R_wafer(phi), R_0(p_z, theta) - gamma_bend * q*cos(phi)/(p_z/100) + delta_CaloNu * I_CaloNu)
    Sign check (By = -0.5761 T): F_x = +q v_z |By|, so outward radial bend is proportional to +q*cos(phi)/p_z;
    gamma_bend >= 0 tightens R on the outward-bending wall and relaxes it on the inward-bending side!
    """
    r_waf = r_wafer_sct_mm(P3_PHI_CENTERS)[None, None, :, None, None]  # (1,1,8,1,1)
    q_arr = np.array([-1.0, +1.0], dtype=np.float64)[None, None, None, :, None]
    era_arr = np.array([0.0, 1.0], dtype=np.float64)[None, None, None, None, :]
    cphi = np.cos(P3_PHI_CENTERS)[None, None, :, None, None]
    pz_inv = (100.0 / P3_PZ_CENTERS)[:, None, None, None, None]
    r_lim = np.minimum(
        r_waf,
        r0_mat[:, :, None, None, None] - float(gamma_bend) * q_arr * cphi * pz_inv + float(delta_calonu) * era_arr,
    )
    r_lim = np.clip(r_lim, 85.0, 135.0)
    k_lim = np.clip(np.searchsorted(P3_R_CANDS, r_lim, side="right") - 1, 0, 8)
    ir = np.arange(9, dtype=np.int32)[:, None, None, None, None, None]
    return ir <= k_lim[None, :, :, :, :, :]


def _fit_tier_b(
    tensors: Mapping[str, np.ndarray],
    train_fold: int,
    r0_mat: np.ndarray,
    sat_mod: Any,
    transfer_4st: Mapping[str, Any],
    *,
    kappa_wp0: float,
    pur30_floor: float,
) -> tuple[dict[str, float], np.ndarray, dict[str, float]]:
    best_p = {"gamma_bend_mm": 0.0, "delta_calonu_mm": 0.0}
    best_m = _tier_b_mask(r0_mat, 0.0, 0.0)
    best_sc = _score_p3_mask(tensors, train_fold, best_m, sat_mod, transfer_4st, kappa_wp0=kappa_wp0)
    best_val = best_sc["sigma_xsec_inc"] + 0.15 * best_sc["sigma_30bin_tikh"]
    for gam in (0.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 20.0):
        for dcn in (-10.0, -5.0, 0.0, 5.0, 10.0):
            m = _tier_b_mask(r0_mat, gam, dcn)
            sc = _score_p3_mask(tensors, train_fold, m, sat_mod, transfer_4st, kappa_wp0=kappa_wp0)
            if not _unfolding_feasible(sc, pur30_floor):
                continue
            val = sc["sigma_xsec_inc"] + 0.15 * sc["sigma_30bin_tikh"]
            if val < best_val:
                best_val, best_m, best_sc = val, m, sc
                best_p = {"gamma_bend_mm": gam, "delta_calonu_mm": dcn}
    return best_p, best_m, best_sc


def run_p3_baselines_and_rpz(
    engine: Any,
    bkg_mod: Any,
    sat_mod: Any,
    p2d: Mapping[str, Any],
    wp23: Mapping[str, Any],
    wp_freeze_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Evaluate all 6 apples-to-apples baselines + Tier A & Tier B under strict 2-fold CV."""
    t4 = engine.transfer_4st
    baseline_rows: list[dict[str, Any]] = []

    # 1. WP0_s227_SAT_ref (explicitly tagged SAT_ONLY_NOT_EXACT!)
    if wp_freeze_path.is_file():
        with wp_freeze_path.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                if r.get("rule_id") == "WP0_PRD_Baseline":
                    baseline_rows.append({
                        "baseline_id": "WP0_s227_SAT_ref", "eval_mode": "SAT_ONLY_NOT_EXACT",
                        "tracking_mode": r["tracking_mode"], "r_max_mm": r["r_max_mm"], "theta_mrad": r["theta_mrad"],
                        "S": f"{float(r['S']):.2f}", "B_geom": f"{float(r['B_geom']):.4f}",
                        "B_ineff": f"{float(r['B_ineff']):.6f}", "B_nh": f"{float(r['B_nh']):.4f}",
                        "B_fake": f"{float(r['B_fake']):.4f}",
                        "B_nonnu": f"{float(r['B_geom']) + float(r['B_ineff']) + float(r['B_nh']) + float(r['B_fake']):.4f}",
                        "B_nu": f"{float(r['B_nu_nf']) + float(r['B_nu_ot']):.2f}",
                        "B_UL90": f"{float(r['B_UL90']):.4f}", "B_geom_neff": "nan",
                        "sigma_xsec_inc": f"{float(r['sigma_xsec_inc']):.4f}",
                        "sigma_30bin_tikh": f"{float(r['sigma_30bin_tikh']):.4f}",
                        "EW_100_1000": f"{float(r['EW_100_1000']):.4f}",
                        "EW_gt1000": f"{float(r['EW_gt1000']):.4f}",
                    })
                    break

    # 2..6. Exact full-precision baselines through IDENTICAL 9-class + 30-bin Woodbury pipeline
    rule_wp0 = bkg_mod.CutRule(rule_id="WP0", coord_mode="circle", r_max_mm=95.0, r_ift_mm=95.0, r_vn_mm=120.0,
                               theta_mrad=25.0, pz_min_gev=100.0, charge_mode="q_raw", tracking_mode="3st")
    rule_wp1 = bkg_mod.CutRule(rule_id="WP1", coord_mode="box_aligned", r_max_mm=210.0, r_ift_mm=180.0, r_vn_mm=280.0,
                               d_in_vn_mm=65.0, d_in_box_mm=55.0, theta_mrad=45.0, pz_min_gev=100.0,
                               charge_mode="q_raw", tracking_mode="hybrid_43st")
    rule_wp2 = bkg_mod.CutRule(rule_id="WP2", coord_mode="circle", r_max_mm=210.0, r_ift_mm=95.0, r_vn_mm=110.0,
                               theta_mrad=45.0, pz_min_gev=100.0, charge_mode="q_raw", tracking_mode="hybrid_43st")

    cache_s227: dict[str, tuple[Any, np.ndarray, np.ndarray]] = {}
    for rk, rule in (("WP0", rule_wp0), ("WP1", rule_wp1), ("WP2", rule_wp2)):
        res = engine.evaluate_all(rule, verify_frozen=False, allow_prd_legacy=False)
        s30, vs30 = _eval_signal_30_for_rule(engine, bkg_mod, rule, allow_prd_legacy=False)
        cache_s227[rk] = (res, s30, vs30)

    s_wp0_sum = max(float(np.sum(cache_s227["WP0"][1])), 1.0)

    def _emit_exact(bid: str, rk: str, rule: Any, *, use_s228: bool) -> dict[str, Any]:
        res, s30, vs30 = cache_s227[rk]
        bnf30 = np.asarray(res.components["B_nu_nf"].yield_30, dtype=np.float64)
        bot30 = np.asarray(res.components["B_nu_ot"].yield_30, dtype=np.float64)
        vmc_bkg_no_bg = sum(
            np.asarray(res.components[k].var_mc_30, dtype=np.float64)
            for k in bkg_mod.ALL_9_BKG_NAMES if k != "B_geom"
        )
        b_nh = float(res.components["B_nh"].total_yield)
        b_nh30 = np.asarray(res.components["B_nh"].yield_30, dtype=np.float64)
        b_other30 = (
            np.asarray(res.components["B_cosmic"].yield_30, dtype=np.float64)
            + np.asarray(res.components["B_beamgas_noncoll"].yield_30, dtype=np.float64)
            + np.asarray(res.components["B_acc_timing"].yield_30, dtype=np.float64)
        )
        if not use_s228:
            b_geom = float(res.components["B_geom"].total_yield)
            b_geom_neff = float(res.components["B_geom"].kish_neff)
            b_ineff = float(res.components["B_ineff"].total_yield)
            b_fake = float(res.components["B_fake_sec"].total_yield)
            bnn30 = sum(np.asarray(res.components[k].yield_30, dtype=np.float64) for k in bkg_mod.NON_NU_BKG_NAMES)
            vmc_bkg = vmc_bkg_no_bg + np.asarray(res.components["B_geom"].var_mc_30, dtype=np.float64)
            b_ul90 = float(res.ul90_nonnu)
        else:
            bg_ov = wp23.get(f"bgeom_{rk.lower()}")
            if bg_ov is not None:
                b_geom = float(bg_ov["yield"]); bg_ul = max(b_geom, float(bg_ov["ul90"])); b_geom_neff = float(bg_ov["neff"])
                bg_sig = float(bg_ov.get("sigma_mc", 0.0))
                if not math.isfinite(bg_sig) or bg_sig <= 0.0:
                    bg_sig = (b_geom / math.sqrt(max(b_geom_neff, 1.0))) if b_geom > 0.0 else 0.0
                vmc_bg30 = np.full(30, (bg_sig ** 2) / 30.0, dtype=np.float64)
            else:
                b_geom = float(res.components["B_geom"].total_yield)
                bg_ul = float(res.components["B_geom"].ul90)
                b_geom_neff = float(res.components["B_geom"].kish_neff)
                vmc_bg30 = np.asarray(res.components["B_geom"].var_mc_30, dtype=np.float64)
            s_ratio = max(float(np.sum(s30)), 1.0) / s_wp0_sum
            b_ineff = float(wp23["bineff_s228_wp0"]) * s_ratio
            bi_ul = max(b_ineff, float(wp23["bineff_s228_ul90_wp0"]) * s_ratio)
            b_fake, bf_ul, bf30 = _eval_local_bfake_for_rule(engine, bkg_mod, rule, p2d["f_fake_lut"], p2d["f_fake_ul90_lut_safe"])
            bnn30 = (
                np.full(30, (b_geom + b_ineff) / 30.0, dtype=np.float64) + b_nh30 + b_other30 + bf30
            )
            vmc_bkg = vmc_bkg_no_bg + vmc_bg30
            # Match s227_unified_bkg_engine.py:4779-4794 exact non-nu UL90 quadrature across ALL 7 non-nu classes!
            du2_extra = 0.0
            for cname in ("B_cosmic", "B_beamgas_noncoll", "B_acc_timing"):
                comp = res.components[cname]
                if comp.cr_counts.get("tau_type") == "triggered_event_count_ratio_not_bcid_livetime" and float(comp.total_yield) == 0.0:
                    continue
                du2_extra += max(0.0, float(comp.ul90) - float(comp.total_yield)) ** 2
            du = math.sqrt(
                max(0.0, bg_ul - b_geom) ** 2 + max(0.0, bi_ul - b_ineff) ** 2 + max(0.0, bf_ul - b_fake) ** 2
                + max(0.0, float(res.components["B_nh"].ul90) - b_nh) ** 2 + du2_extra
            )
            b_ul90 = float(np.sum(bnn30)) + du

        wb = _woodbury_eval_single(
            sat_mod, s30, bnn30, bnf30, bot30, vmc_bkg,
            transfer_4st=t4, tracking_mode=str(rule.tracking_mode), layout_mode=str(rule.layout_mode),
            vs_30=vs30,
        )
        row = {
            "baseline_id": bid,
            "eval_mode": "EXACT_S228_9CLASS_WOODBURY" if use_s228 else "EXACT_S227_9CLASS_WOODBURY",
            "tracking_mode": str(rule.tracking_mode), "r_max_mm": f"{rule.r_max_mm:.1f}", "theta_mrad": f"{rule.theta_mrad:.1f}",
            "S": f"{wb['S']:.2f}", "B_geom": f"{b_geom:.4f}", "B_ineff": f"{b_ineff:.6f}",
            "B_nh": f"{b_nh:.4f}", "B_fake": f"{b_fake:.4f}", "B_nonnu": f"{float(np.sum(bnn30)):.4f}",
            "B_nu": f"{float(np.sum(bnf30 + bot30)):.2f}", "B_UL90": f"{b_ul90:.4f}",
            "B_geom_neff": f"{b_geom_neff:.2f}",
            "sigma_xsec_inc": f"{wb['sigma_xsec_inc']:.4f}", "sigma_30bin_tikh": f"{wb['sigma_30bin_tikh']:.4f}",
            "EW_100_1000": f"{wb['EW_100_1000']:.4f}", "EW_gt1000": f"{wb['EW_gt1000']:.4f}",
        }
        baseline_rows.append(row)
        return row

    _emit_exact("WP0_s227_exact", "WP0", rule_wp0, use_s228=False)
    _emit_exact("WP0_s228_exact", "WP0", rule_wp0, use_s228=True)
    _emit_exact("WP1_s228_exact", "WP1", rule_wp1, use_s228=True)
    _emit_exact("WP2_s227_exact", "WP2", rule_wp2, use_s228=False)
    _emit_exact("WP2_s228_exact", "WP2", rule_wp2, use_s228=True)

    # Precompute compact 2-fold cell tensors for P3 Tier A & Tier B CV
    tensors = _build_p3_cell_tensors(engine, bkg_mod, p2d, wp23)

    # Exact WP0 (`3st, r_max < 95, theta < 25`) per fold for exact kappa(WP0), pur30(WP0), and CV anchor!
    kg_wp0 = np.full((4, 3), 1, dtype=np.int32)
    m_wp0_cell = _kgrid_to_mask(kg_wp0)
    m_wp0_cell[:, :, 2, :, :, :] = False
    kap_f: list[float] = []
    pur30_floor_f: list[float] = []
    wp0_exact_fold: list[dict[str, float]] = []
    g_v7 = engine.soa.get("genie_v7")
    res_wp0_full = cache_s227["WP0"][0]
    bg0_ov = wp23.get("bgeom_wp0")
    b_geom0 = float(bg0_ov["yield"]) if bg0_ov is not None else float(res_wp0_full.components["B_geom"].total_yield)
    bg0_ul = max(b_geom0, float(bg0_ov["ul90"])) if bg0_ov is not None else float(res_wp0_full.components["B_geom"].ul90)
    b_in0 = float(wp23["bineff_s228_wp0"])
    bi0_ul = max(b_in0, float(wp23["bineff_s228_ul90_wp0"]))
    b_fk0, bf0_ul, bf0_30 = _eval_local_bfake_for_rule(engine, bkg_mod, rule_wp0, p2d["f_fake_lut"], p2d["f_fake_ul90_lut_safe"])
    b_nh0_30 = np.asarray(res_wp0_full.components["B_nh"].yield_30, dtype=np.float64)
    b_nh0 = float(np.sum(b_nh0_30))
    bnn0_30 = np.full(30, (b_geom0 + b_in0) / 30.0, dtype=np.float64) + b_nh0_30 + bf0_30
    b_ul0 = float(np.sum(bnn0_30)) + math.sqrt(
        max(0.0, bg0_ul - b_geom0) ** 2 + max(0.0, bi0_ul - b_in0) ** 2
        + max(0.0, bf0_ul - b_fk0) ** 2 + max(0.0, float(res_wp0_full.components["B_nh"].ul90) - b_nh0) ** 2
    )
    for f_i in (0, 1):
        mr_wp0 = np.zeros((30, 30), dtype=np.float64)
        s0_f = np.zeros(30, dtype=np.float64); vs0_f = np.zeros(30, dtype=np.float64)
        bnf0_f = np.zeros(30, dtype=np.float64); bot0_f = np.zeros(30, dtype=np.float64)
        vmc0_f = np.asarray(res_wp0_full.components["B_nh"].var_mc_30, dtype=np.float64).copy()
        if g_v7 and len(g_v7.get("pz0_gev", ())) > 0:
            mw0 = bkg_mod.eval_cut_rule_mask(g_v7, rule_wp0, engine.calib, apply_vn_quiet=True, allow_prd_legacy=False)
            ev_id = np.asarray(g_v7["event_id"], dtype=np.uint64) if "event_id" in g_v7 else np.arange(len(g_v7["pz0_gev"]), dtype=np.uint64)
            mf_all = mw0 & ((ev_id & np.uint64(1)) == f_i)
            if np.any(mf_all):
                idx_a = np.flatnonzero(mf_all)
                w_a = 2.0 * np.where(np.isfinite(g_v7["weight"][idx_a]) & (g_v7["weight"][idx_a] > 0.0), g_v7["weight"][idx_a], 0.0)
                b_rec_a = bkg_mod._assign_analysis_bin_30(
                    g_v7["pz0_gev"][idx_a], np.asarray(g_v7.get("charge", np.full(len(g_v7["pz0_gev"]), -1.0))[idx_a], dtype=np.float64),
                    g_v7["theta_mrad"][idx_a], g_v7["y_nu_reco"][idx_a] if "y_nu_reco" in g_v7 else None,
                    p0_gev=g_v7["p0_gev"][idx_a] if "p0_gev" in g_v7 else None, r_vn_mm=g_v7["r_vn"][idx_a] if "r_vn" in g_v7 else None,
                )
                nu_p = np.abs(np.asarray(g_v7["truth_nu_pdg"][idx_a], dtype=np.int32))
                icc = np.asarray(g_v7["truth_is_cc"][idx_a], dtype=np.int32) != 0
                ifd = np.asarray(g_v7["truth_is_fid"][idx_a], dtype=np.int32) != 0
                pt = np.asarray(g_v7.get("truth_mu_p_gev", g_v7["truth_pz_gev"])[idx_a], dtype=np.float64)
                ms0 = icc & (nu_p == 14) & ifd & ((~np.isfinite(pt)) | (pt >= 100.0))
                if np.any(ms0):
                    s0_f += np.bincount(b_rec_a[ms0], weights=w_a[ms0], minlength=30)
                    vs0_f += np.bincount(b_rec_a[ms0], weights=(w_a[ms0] ** 2), minlength=30)
                    idx_s0 = idx_a[ms0]
                    y_t0 = _compute_truth_rapidity_los(g_v7, idx_s0)
                    tq0 = np.where(np.asarray(g_v7["truth_pdg"][idx_s0], dtype=np.int32) == -13, 1.0, -1.0)
                    pm0 = np.where(np.isfinite(pt[ms0]) & (pt[ms0] > 0.0), pt[ms0], np.asarray(g_v7["truth_pz_gev"][idx_s0], dtype=np.float64))
                    b_tru = bkg_mod._assign_analysis_bin_30(pm0, tq0, g_v7["theta_mrad"][idx_s0], y_t0, p0_gev=pm0, r_vn_mm=None)
                    np.add.at(mr_wp0, (b_tru, b_rec_a[ms0]), w_a[ms0])
                m_ot0 = (icc & ((nu_p == 12) | (nu_p == 16))) | (~icc)
                m_nf0 = icc & (nu_p == 14) & (~ms0)
                if np.any(m_ot0):
                    bot0_f += np.bincount(b_rec_a[m_ot0], weights=w_a[m_ot0], minlength=30)
                    vmc0_f += np.bincount(b_rec_a[m_ot0], weights=(w_a[m_ot0] ** 2), minlength=30)
                if np.any(m_nf0):
                    bnf0_f += np.bincount(b_rec_a[m_nf0], weights=w_a[m_nf0], minlength=30)
                    vmc0_f += np.bincount(b_rec_a[m_nf0], weights=(w_a[m_nf0] ** 2), minlength=30)
        if float(np.sum(mr_wp0)) <= 0.0:
            mr_wp0 = np.tensordot(np.mean(m_wp0_cell.astype(np.float64), axis=(3, 4, 5)), tensors["M_resp"][f_i], axes=([0, 1, 2], [0, 1, 2]))
        min_p0, mean_p0, y_p0, k0 = _unfolding_metrics(mr_wp0)
        kap_f.append(k0)
        pur30_floor_f.append(min(0.75, 0.95 * mean_p0))
        wb0 = _woodbury_eval_single(
            sat_mod, s0_f, bnn0_30, bnf0_f, bot0_f, vmc0_f,
            transfer_4st=t4, tracking_mode="3st", layout_mode="era_split", vs_30=vs0_f,
        )
        wp0_exact_fold.append({
            "S": wb0["S"], "B_nonnu": float(np.sum(bnn0_30)), "B_nu": float(np.sum(bnf0_f + bot0_f)),
            "B_geom": b_geom0, "B_nh": b_nh0, "B_ineff": b_in0, "B_fake": b_fk0, "B_UL90": b_ul0,
            "sigma_xsec_inc": wb0["sigma_xsec_inc"], "sigma_30bin_tikh": wb0["sigma_30bin_tikh"],
            "EW_100_1000": wb0["EW_100_1000"], "EW_gt1000": wb0["EW_gt1000"],
            "mean_purity": mean_p0, "y_marg_purity": y_p0, "min_purity": min_p0, "kappa": k0, "kappa_ratio": 1.0,
        })

    cv_rows: list[dict[str, Any]] = []
    model_oofs: dict[str, list[dict[str, float]]] = {
        "WP0_exact_fold_ref": [], "WP0_r95_th18_43st": [],
        "TierA_Monotone_12cell": [], "TierA_Smooth_3DOF": [], "TierB_3DOF_PhiQEra": [],
    }
    model_ins: dict[str, list[dict[str, float]]] = {k: [] for k in model_oofs}
    fitted_grids: list[np.ndarray] = []
    fitted_params: dict[str, list[dict[str, float]]] = {"TierA_Smooth_3DOF": [], "TierB_3DOF_PhiQEra": []}

    for tr in (0, 1):
        te = 1 - tr
        model_ins["WP0_exact_fold_ref"].append(wp0_exact_fold[tr])
        model_oofs["WP0_exact_fold_ref"].append(wp0_exact_fold[te])

        sc_w0c_in = _score_p3_mask(tensors, tr, m_wp0_cell, sat_mod, t4, kappa_wp0=kap_f[tr])
        sc_w0c_oof = _score_p3_mask(tensors, te, m_wp0_cell, sat_mod, t4, kappa_wp0=kap_f[te])
        model_ins["WP0_r95_th18_43st"].append(sc_w0c_in); model_oofs["WP0_r95_th18_43st"].append(sc_w0c_oof)

        kg_a, sc_a_in = _fit_tier_a_monotone(tensors, tr, sat_mod, t4, kappa_wp0=kap_f[tr], pur30_floor=pur30_floor_f[tr])
        sc_a_oof = _score_p3_mask(tensors, te, _kgrid_to_mask(kg_a), sat_mod, t4, kappa_wp0=kap_f[te])
        fitted_grids.append(P3_R_CANDS[kg_a])
        model_ins["TierA_Monotone_12cell"].append(sc_a_in); model_oofs["TierA_Monotone_12cell"].append(sc_a_oof)

        p_sm, kg_sm, sc_sm_in = _fit_tier_a_smooth(tensors, tr, sat_mod, t4, kappa_wp0=kap_f[tr], pur30_floor=pur30_floor_f[tr])
        sc_sm_oof = _score_p3_mask(tensors, te, _kgrid_to_mask(kg_sm), sat_mod, t4, kappa_wp0=kap_f[te])
        fitted_params["TierA_Smooth_3DOF"].append(p_sm)
        model_ins["TierA_Smooth_3DOF"].append(sc_sm_in); model_oofs["TierA_Smooth_3DOF"].append(sc_sm_oof)

        p_b, m_b, sc_b_in = _fit_tier_b(tensors, tr, P3_R_CANDS[kg_a], sat_mod, t4, kappa_wp0=kap_f[tr], pur30_floor=pur30_floor_f[tr])
        sc_b_oof = _score_p3_mask(tensors, te, m_b, sat_mod, t4, kappa_wp0=kap_f[te])
        fitted_params["TierB_3DOF_PhiQEra"].append(p_b)
        model_ins["TierB_3DOF_PhiQEra"].append(sc_b_in); model_oofs["TierB_3DOF_PhiQEra"].append(sc_b_oof)

        for mname, s_in, s_oof in (
            ("WP0_exact_fold_ref", wp0_exact_fold[tr], wp0_exact_fold[te]),
            ("WP0_r95_th18_43st", sc_w0c_in, sc_w0c_oof),
            ("TierA_Monotone_12cell", sc_a_in, sc_a_oof),
            ("TierA_Smooth_3DOF", sc_sm_in, sc_sm_oof),
            ("TierB_3DOF_PhiQEra", sc_b_in, sc_b_oof),
        ):
            cv_rows.append({
                "model": mname, "train_fold": tr, "test_fold": te,
                "in_sigma_inc": f"{s_in['sigma_xsec_inc']:.4f}", "oof_sigma_inc": f"{s_oof['sigma_xsec_inc']:.4f}",
                "optimism_gap_inc_pp": f"{s_oof['sigma_xsec_inc'] - s_in['sigma_xsec_inc']:+.4f}",
                "in_sigma_30bin": f"{s_in['sigma_30bin_tikh']:.4f}", "oof_sigma_30bin": f"{s_oof['sigma_30bin_tikh']:.4f}",
                "S_oof": f"{s_oof['S']:.2f}", "B_nonnu_oof": f"{s_oof['B_nonnu']:.4f}",
                "B_nu_oof": f"{s_oof['B_nu']:.2f}", "B_UL90_oof": f"{s_oof['B_UL90']:.4f}",
                "y_marg_purity_oof": f"{s_oof['y_marg_purity']:.4f}",
                "mean_purity_oof": f"{s_oof['mean_purity']:.4f}", "kappa_ratio_oof": f"{s_oof['kappa_ratio']:.4f}",
            })

    cv_summary: dict[str, Any] = {}
    for mname in model_oofs:
        o0, o1 = model_oofs[mname][0], model_oofs[mname][1]
        i0, i1 = model_ins[mname][0], model_ins[mname][1]
        oof_inc = 0.5 * (o0["sigma_xsec_inc"] + o1["sigma_xsec_inc"])
        in_inc = 0.5 * (i0["sigma_xsec_inc"] + i1["sigma_xsec_inc"])
        std_inc = 0.5 * abs(o0["sigma_xsec_inc"] - o1["sigma_xsec_inc"])
        oof_30 = 0.5 * (o0["sigma_30bin_tikh"] + o1["sigma_30bin_tikh"])
        std_30 = 0.5 * abs(o0["sigma_30bin_tikh"] - o1["sigma_30bin_tikh"])
        cv_summary[mname] = {
            "in_sigma_inc": in_inc, "oof_sigma_inc": oof_inc, "fold_std_inc": std_inc,
            "optimism_gap_inc_pp": oof_inc - in_inc,
            "oof_sigma_30bin": oof_30, "fold_std_30bin": std_30,
            "S_oof": 0.5 * (o0["S"] + o1["S"]),
            "B_nonnu_oof": 0.5 * (o0["B_nonnu"] + o1["B_nonnu"]),
            "B_nu_oof": 0.5 * (o0["B_nu"] + o1["B_nu"]),
            "B_geom_oof": 0.5 * (o0["B_geom"] + o1["B_geom"]),
            "B_nh_oof": 0.5 * (o0["B_nh"] + o1["B_nh"]),
            "B_ineff_oof": 0.5 * (o0["B_ineff"] + o1["B_ineff"]),
            "B_fake_oof": 0.5 * (o0["B_fake"] + o1["B_fake"]),
            "B_UL90_oof": 0.5 * (o0["B_UL90"] + o1["B_UL90"]),
            "EW_100_1000_oof": 0.5 * (o0["EW_100_1000"] + o1["EW_100_1000"]),
            "EW_gt1000_oof": 0.5 * (o0["EW_gt1000"] + o1["EW_gt1000"]),
            "y_marg_purity_oof": 0.5 * (o0["y_marg_purity"] + o1["y_marg_purity"]),
            "mean_purity_oof": 0.5 * (o0["mean_purity"] + o1["mean_purity"]),
            "kappa_ratio_oof": 0.5 * (o0["kappa_ratio"] + o1["kappa_ratio"]),
        }
        cv_rows.append({
            "model": f"{mname}_AVG", "train_fold": -1, "test_fold": -1,
            "in_sigma_inc": f"{in_inc:.4f}", "oof_sigma_inc": f"{oof_inc:.4f}",
            "optimism_gap_inc_pp": f"{oof_inc - in_inc:+.4f}",
            "in_sigma_30bin": f"{0.5 * (i0['sigma_30bin_tikh'] + i1['sigma_30bin_tikh']):.4f}",
            "oof_sigma_30bin": f"{oof_30:.4f}",
            "S_oof": f"{cv_summary[mname]['S_oof']:.2f}", "B_nonnu_oof": f"{cv_summary[mname]['B_nonnu_oof']:.4f}",
            "B_nu_oof": f"{cv_summary[mname]['B_nu_oof']:.2f}", "B_UL90_oof": f"{cv_summary[mname]['B_UL90_oof']:.4f}",
            "y_marg_purity_oof": f"{cv_summary[mname]['y_marg_purity_oof']:.4f}",
            "mean_purity_oof": f"{cv_summary[mname]['mean_purity_oof']:.4f}",
            "kappa_ratio_oof": f"{cv_summary[mname]['kappa_ratio_oof']:.4f}",
        })

    # Promote Tier B over Tier A ONLY if out-of-sample gain exceeds fold std!
    diff_f0 = model_oofs["TierA_Monotone_12cell"][0]["sigma_xsec_inc"] - model_oofs["TierB_3DOF_PhiQEra"][0]["sigma_xsec_inc"]
    diff_f1 = model_oofs["TierA_Monotone_12cell"][1]["sigma_xsec_inc"] - model_oofs["TierB_3DOF_PhiQEra"][1]["sigma_xsec_inc"]
    gain_b_vs_a = 0.5 * (diff_f0 + diff_f1)
    fold_std_ba = max(0.5 * abs(diff_f0 - diff_f1), cv_summary["TierA_Monotone_12cell"]["fold_std_inc"])
    promote_tier_b = bool(gain_b_vs_a > fold_std_ba and gain_b_vs_a > 0.0)

    # Append OOF Tier A & Tier B rows to `wp_apples_to_apples.tsv` for unified comparison
    for bid, mk in (("P3_TierA_RpzTheta_OOF", "TierA_Monotone_12cell"), ("P3_TierB_PhiQEra_OOF", "TierB_3DOF_PhiQEra")):
        cs = cv_summary[mk]
        baseline_rows.append({
            "baseline_id": bid, "eval_mode": "EXACT_S228_2FOLD_OOF_WOODBURY",
            "tracking_mode": "hybrid_43st", "r_max_mm": "R(pz,th)", "theta_mrad": "35.0",
            "S": f"{cs['S_oof']:.2f}", "B_geom": f"{cs['B_geom_oof']:.4f}",
            "B_ineff": f"{cs['B_ineff_oof']:.6f}", "B_nh": f"{cs['B_nh_oof']:.4f}",
            "B_fake": f"{cs['B_fake_oof']:.4f}", "B_nonnu": f"{cs['B_nonnu_oof']:.4f}",
            "B_nu": f"{cs['B_nu_oof']:.2f}", "B_UL90": f"{cs['B_UL90_oof']:.4f}", "B_geom_neff": "lut",
            "sigma_xsec_inc": f"{cs['oof_sigma_inc']:.4f}", "sigma_30bin_tikh": f"{cs['oof_sigma_30bin']:.4f}",
            "EW_100_1000": f"{cs['EW_100_1000_oof']:.4f}", "EW_gt1000": f"{cs['EW_gt1000_oof']:.4f}",
        })

    _write_tsv(out_dir / "wp_apples_to_apples.tsv", baseline_rows, list(baseline_rows[0].keys()))
    _write_tsv(out_dir / "rpz_theta_cv.tsv", cv_rows, list(cv_rows[0].keys()))

    r_map_mean = 0.5 * (fitted_grids[0] + fitted_grids[1])
    return {
        "baselines": baseline_rows,
        "cv_summary": cv_summary,
        "r_map_fold0_mm": fitted_grids[0].tolist(),
        "r_map_fold1_mm": fitted_grids[1].tolist(),
        "r_map_mean_mm": r_map_mean.tolist(),
        "fitted_params": fitted_params,
        "tier_b_gain_vs_tier_a_pp": gain_b_vs_a,
        "tier_b_fold_std_pp": fold_std_ba,
        "promote_tier_b": promote_tier_b,
        "kappa_wp0_folds": kap_f,
    }


# ---------------------------------------------------------------------------
# 8. Five Publication-Grade 300-DPI PNGs (`fig08`..`fig12`)
# ---------------------------------------------------------------------------

def _style_ax(ax: Any) -> None:
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def make_figures(
    p2a_rows: Sequence[Mapping[str, Any]],
    p2b_rows: Sequence[Mapping[str, Any]],
    p2c_rows: Sequence[Mapping[str, Any]],
    e4st_sum: Mapping[str, Any],
    p2d: Mapping[str, Any],
    p3: Mapping[str, Any],
    out_dir: Path,
) -> list[str]:
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 8.5})
    saved: list[str] = []

    # ---- fig08: GMM Bug Ablation (r_max & p_z) + Unprescaled Local f_fake ----
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=300)
    ab_styles = [
        ("A0_s227_verbatim", "A0: S227 verbatim (3 bugs)", OI["vermilion"], "-o"),
        ("A1_fix_use_phys_stream", "A1: Fix use_phys switch", OI["orange"], "--s"),
        ("A2_fix_raw_count_guard", "A2: + Raw-count >= 25", OI["sky"], "-.^"),
        ("A3_fix_radially_local", "A3: + Radially-local", OI["green"], "-D"),
    ]
    for ax_i, axis_k, xl, ttl in (
        (0, "r_max_mm", r"$r_{\max}$ [mm]", r"(a) GMM Ablation vs $r_{\max}$ ($p_z \geq 100$ GeV)"),
        (1, "pz_min_gev", r"$p_{z,\min}$ [GeV]", r"(b) GMM Ablation vs $p_{z,\min}$ ($r_{\max} < 210$ mm)"),
    ):
        ax = axes[ax_i]
        ymax = 10.0
        for mk, lbl, col, fmt in ab_styles:
            sub = [r for r in p2a_rows if r["scan_axis"] == axis_k and r["ablation_mode"] == mk]
            xs = [float(r["scan_val"]) for r in sub]
            ys = [float(r["b_comb"]) for r in sub]
            if ys:
                ymax = max(ymax, max(ys))
            ax.plot(xs, ys, fmt, color=col, lw=1.9, ms=4.5, label=lbl)
        ax.set_xlabel(xl); ax.set_ylabel(r"Estimated $B_{\mathrm{fake}}$ [events]")
        ax.set_title(ttl); ax.set_ylim(-3.0, ymax * 1.18)
        ax.legend(frameon=False, loc="best"); _style_ax(ax)

    ax = axes[2]
    r_mids = 0.5 * (BFAKE_RMAX_EDGES[:-1] + BFAKE_RMAX_EDGES[1:])
    ff_r = np.mean(p2d["f_fake_lut"][:, :3], axis=1) * 100.0
    ul_sub = p2d["f_fake_ul90_lut"][:, :3] * 100.0
    ul_r = np.where(np.any(np.isfinite(ul_sub), axis=1), np.nanmean(np.where(np.isfinite(ul_sub), ul_sub, np.nan), axis=1), np.nan)
    ax.plot(r_mids, ff_r, "-o", color=OI["blue"], lw=2.0, ms=4.5, label=r"Local $f_{\mathrm{fake}}(r)$ [%]")
    fin_u = np.isfinite(ul_r)
    if np.any(fin_u):
        ax.fill_between(r_mids[fin_u], ff_r[fin_u], ul_r[fin_u], color=OI["sky"], alpha=0.30, label=r"90% CL upper band")
    ax.axvline(95.0, color=OI["gray"], ls="--", lw=1.2, label=r"$r_{\max} = 95$ mm (WP0)")
    ax.set_xlabel(r"$r_{\max}$ bin center [mm]"); ax.set_ylabel(r"Local fake fraction $f_{\mathrm{fake}}$ [%]")
    ax.set_title(r"(c) Unprescaled 2022-24 Local GMM ($n_{\mathrm{raw}} \geq 25$)")
    ymax_c = float(np.nanmax(ul_r)) if np.any(fin_u) else float(np.nanmax(ff_r))
    ax.set_ylim(0.0, max(5.0, ymax_c * 1.25))
    ax.legend(frameon=False, loc="upper left"); _style_ax(ax)
    fig.tight_layout()
    p8 = out_dir / "fig08_bfake_gmm_bugs_and_local.png"
    fig.savefig(p8, dpi=300); plt.close(fig); saved.append(str(p8))

    # ---- fig09: 5-Class Exhaustive MC Truth Partition vs r_max ----
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=300, sharey=True)
    cls_cols = [OI["vermilion"], OI["orange"], OI["purple"], OI["sky"], OI["green"]]
    cls_lbls = ["C1: Combinatorial", "C2: Dup / Split / Rev", "C3: Secondary mat.", "C4: Muon mismeas p", "C5: Good muon"]
    x_pos = np.arange(len(MC5_RMAX_LABELS))
    for fi, fname in enumerate(MC5_FAMILIES):
        ax = axes[fi]
        sub = [r for r in p2b_rows if r["sample_family"] == fname and r["quality"] == "tight"]
        bot = np.zeros(len(MC5_RMAX_LABELS), dtype=np.float64)
        for ci, ck in enumerate(("pct_C1_combinatorial", "pct_C2_dup_split_rev", "pct_C3_secondary_mat",
                                 "pct_C4_muon_mismeas_p", "pct_C5_good_muon")):
            vals = np.array([float(r[ck]) for r in sub], dtype=np.float64)
            ax.bar(x_pos, vals, bottom=bot, color=cls_cols[ci], width=0.72, label=cls_lbls[ci] if fi == 0 else None)
            bot += vals
        ax.set_xticks(x_pos); ax.set_xticklabels(MC5_RMAX_LABELS, rotation=32, ha="right")
        ax.set_xlabel(r"$r_{\max}$ bin [mm]"); ax.set_title(f"{fname} (Tight Quality)")
        ax.set_ylim(0.0, 108.0); _style_ax(ax)
    axes[0].set_ylabel("Track composition [%]")
    fig.legend(loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    p9 = out_dir / "fig09_bfake_mc_5class_vs_rmax.png"
    fig.savefig(p9, dpi=300); plt.close(fig); saved.append(str(p9))

    # ---- fig10: Discriminators ROC AUC & 3ST vs 4ST Decoupled r_max ----
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=300)
    ax = axes[0]
    sub_d = [
        r for r in p2c_rows
        if r["r_band_mm"] == "95-105" and math.isfinite(float(r["roc_auc"]))
        and (not r["source"].startswith("mc_t_mc_fake_") or r["source"] == "mc_t_mc_fake_ALL_MC")
    ]
    sub_d = sorted(sub_d, key=lambda r: float(r["roc_auc"]))[-12:]
    if sub_d:
        yl = [
            f"{r['feature']} ({r['source'].replace('mc_t_mc_fake_ALL_MC', 'MC').replace('stage16_gun_', 'S16-')})"
            for r in sub_d
        ]
        aucs = [float(r["roc_auc"]) for r in sub_d]
        r80 = [float(r["sig_ret_at_80_fake_rej"]) for r in sub_d]
        yp = np.arange(len(sub_d))
        ax.barh(yp - 0.18, aucs, height=0.35, color=OI["blue"], label="ROC AUC")
        ax.barh(yp + 0.18, r80, height=0.35, color=OI["green"], label="Sig. ret. at 80% fake rej.")
        ax.set_yticks(yp); ax.set_yticklabels(yl, fontsize=8.5)
        ax.set_xlim(0.0, 1.15); ax.set_ylim(-0.6, len(sub_d) - 0.3)
        for yi, a_v in zip(yp, aucs):
            ax.text(min(1.02, a_v + 0.015), yi - 0.18, f"{a_v:.3f}", va="center", fontsize=7.5)
    ax.set_xlabel("Score / Retention"); ax.set_title(r"(a) Fake Discriminators ($r_{\max} \in [95, 105]$ mm)")
    ax.legend(frameon=False, loc="lower right"); _style_ax(ax)

    ax = axes[1]
    if e4st_sum.get("available") and e4st_sum.get("bands"):
        bnds = e4st_sum["bands"]
        xb = np.arange(len(bnds))
        f3 = [100.0 * b["fake_frac_3st"] for b in bnds]
        f4d = [100.0 * b["fake_frac_4st_decoupled"] for b in bnds]
        f4c = [100.0 * b["fake_frac_4st_coupled"] for b in bnds]
        w_b = 0.25
        ax.bar(xb - w_b, f3, width=w_b, color=OI["orange"], label="3ST baseline")
        ax.bar(xb, f4d, width=w_b, color=OI["green"], label=r"4ST decoupled ($r_{\max,\mathrm{S123}}$)")
        ax.bar(xb + w_b, f4c, width=w_b, color=OI["vermilion"], label=r"4ST coupled ($r_{\max,\mathrm{all}}$)")
        ax.set_xticks(xb); ax.set_xticklabels([b["r_band_mm"] for b in bnds])
        ymax = max(5.0, max(f3 + f4d + f4c) * 1.28)
        ax.set_ylim(0.0, ymax)
        for xi, b in zip(xb, bnds):
            ax.text(xi + w_b, 100.0 * b["fake_frac_4st_coupled"] + 0.02 * ymax,
                    f"dN={b['eff_loss_coupled_vs_decoupled_pp']:+.1f}%", ha="center", fontsize=7.5)
    else:
        ax.text(0.5, 0.5, "E4ST merged sample not present;\nsee stage16_gun_3st/4st in panel (a)",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_ylim(0.0, 1.0)
    ax.set_xlabel(r"$r_{\max}$ band [mm]"); ax.set_ylabel("Non-good track fraction [%]")
    ax.set_title(r"(b) 3ST vs 4ST GeoRotation (Decoupled $r_{\mathrm{IFT}}$)")
    ax.legend(frameon=False, loc="upper left"); _style_ax(ax)
    fig.tight_layout()
    p10 = out_dir / "fig10_bfake_discriminators_4st.png"
    fig.savefig(p10, dpi=300); plt.close(fig); saved.append(str(p10))

    # ---- fig11: Monotone R(p_z, theta) Heatmap + 2-Fold Out-of-Sample CV ----
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=300)
    ax = axes[0]
    rmap = np.asarray(p3["r_map_mean_mm"], dtype=np.float64)
    im = ax.imshow(rmap, origin="lower", aspect="auto", cmap="viridis", vmin=85.0, vmax=135.0)
    ax.set_xticks(np.arange(len(P3_TH_LABELS))); ax.set_xticklabels(P3_TH_LABELS)
    ax.set_yticks(np.arange(len(P3_PZ_LABELS))); ax.set_yticklabels(P3_PZ_LABELS)
    ax.set_xlabel(r"$\theta$ bin [mrad]"); ax.set_ylabel(r"$p_z$ bin [GeV]")
    ax.set_title(r"(a) Optimized Monotone $R(p_z, \theta)$ [mm] (2-Fold Mean)")
    for ip in range(4):
        for it in range(3):
            v = rmap[ip, it]
            ax.text(it, ip, f"{v:.1f}", ha="center", va="center",
                    color="white" if v < 112.0 else "black", fontweight="bold", fontsize=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.set_label(r"$R_{\max}$ cut [mm]")

    ax = axes[1]
    m_keys = ("WP0_exact_fold_ref", "TierA_Smooth_3DOF", "TierA_Monotone_12cell", "TierB_3DOF_PhiQEra")
    m_lbls = ("WP0 Exact\n(3ST, 95 mm)", "Tier A\nSmooth 3-DOF", "Tier A\nMonotone 12-cell", "Tier B\n3-DOF (phi,q,era)")
    xm = np.arange(len(m_keys))
    cv_s = p3["cv_summary"]
    in_v = [cv_s[k]["in_sigma_inc"] for k in m_keys]
    oof_v = [cv_s[k]["oof_sigma_inc"] for k in m_keys]
    err_v = [cv_s[k]["fold_std_inc"] for k in m_keys]
    ax.bar(xm - 0.17, in_v, width=0.32, color=OI["sky"], label="In-sample (train fold)")
    ax.bar(xm + 0.17, oof_v, width=0.32, yerr=err_v, capsize=4, color=OI["blue"], label="Out-of-sample (2-fold CV)")
    ymin = max(0.0, min(in_v + oof_v) - 0.45)
    ymax = max(in_v + oof_v) + max(err_v) + 0.55
    ax.set_ylim(ymin, ymax)
    for xi, ov, ev in zip(xm, oof_v, err_v):
        ax.text(xi + 0.17, ov + ev + 0.05, f"{ov:.3f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xm); ax.set_xticklabels(m_lbls, fontsize=9)
    ax.set_ylabel(r"Inclusive $\sigma_{\mathrm{xsec}}$ [%]")
    ax.set_title("(b) Strict 2-Fold Out-of-Sample CV (event_id mod 2)")
    ax.legend(frameon=False, loc="upper right"); _style_ax(ax)
    fig.tight_layout()
    p11 = out_dir / "fig11_rpz_theta_map_and_cv.png"
    fig.savefig(p11, dpi=300); plt.close(fig); saved.append(str(p11))

    # ---- fig12: Apples-to-Apples Full-Precision Baselines & P3 Comparison ----
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0), dpi=300)
    brows = p3["baselines"]
    xb = np.arange(len(brows))
    blbls = [r["baseline_id"].replace("_", "\n") for r in brows]
    s_inc = [float(r["sigma_xsec_inc"]) for r in brows]
    s_30 = [float(r["sigma_30bin_tikh"]) for r in brows]
    b_nn = [max(float(r["B_nonnu"]), 1.0e-3) for r in brows]
    b_ul = [max(float(r["B_UL90"]), 1.0e-3) for r in brows]
    cols = [
        OI["gray"] if "SAT" in r["eval_mode"] else (OI["vermilion"] if "s227" in r["baseline_id"] else (OI["green"] if "P3_" in r["baseline_id"] else OI["blue"]))
        for r in brows
    ]

    ax = axes[0]
    s_inc_plot = [max(v, 1.0e-1) for v in s_inc]
    bars = ax.bar(xb, s_inc_plot, width=0.62, color=cols, edgecolor="#222222", lw=0.7)
    for bi, r in enumerate(brows):
        if "SAT" in r["eval_mode"]:
            bars[bi].set_hatch("//")
    ax.set_yscale("log")
    ax.set_ylim(max(1.0, min(s_inc_plot) * 0.6), max(s_inc_plot) * 6.0)
    for xi, sv, svp, s3 in zip(xb, s_inc, s_inc_plot, s_30):
        sv_txt = f"{sv:.2f}%" if sv < 100.0 else f"{sv:.2e}%"
        s3_txt = f"({s3:.1f}%)" if s3 < 1000.0 else f"({s3:.2e}%)"
        ax.text(xi, svp * 1.18, f"{sv_txt}\n{s3_txt}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xb); ax.set_xticklabels(blbls, fontsize=7.5)
    ax.set_ylabel(r"Inclusive $\sigma_{\mathrm{xsec}}$ [%, log] (30-bin Tikh. in parens)")
    ax.set_title("(a) Apples-to-Apples Full-Precision 9-Class Woodbury")
    _style_ax(ax)

    ax = axes[1]
    ax.bar(xb - 0.18, b_nn, width=0.35, color=OI["orange"], label=r"$B_{\mathrm{non-}\nu}$ central")
    ax.bar(xb + 0.18, b_ul, width=0.35, color=OI["purple"], label=r"$B_{\mathrm{non-}\nu}$ UL90")
    ax.set_yscale("log")
    ax.set_ylim(1.0e-3, max(b_ul) * 12.0)
    for xi, bv, uv in zip(xb, b_nn, b_ul):
        ul_txt = f"{uv:.2g}" if uv < 0.1 else (f"{uv:.2e}" if uv >= 1.0e4 else f"{uv:.1f}")
        ax.text(xi + 0.18, uv * 1.25, ul_txt, ha="center", va="bottom", fontsize=7.2, rotation=25)
    ax.set_xticks(xb); ax.set_xticklabels(blbls, fontsize=7.5)
    ax.set_ylabel("Non-neutrino background [events, log]")
    ax.set_title(r"(b) Non-$\nu$ Background & 90% CL Upper Limit")
    ax.legend(frameon=False, loc="upper left"); _style_ax(ax)
    fig.tight_layout()
    p12 = out_dir / "fig12_apples_to_apples_sigma.png"
    fig.savefig(p12, dpi=300); plt.close(fig); saved.append(str(p12))
    return saved


# ---------------------------------------------------------------------------
# 9. Stage RUN Orchestrator & CLI Entry Point
# ---------------------------------------------------------------------------

def stage_run(args: argparse.Namespace) -> dict[str, Any]:
    """Run P2a..P2d & P3 purely in NumPy/SciPy + s227 reuse (ZERO `import ROOT`!)."""
    t0 = time.perf_counter()
    import s227_sat_gpu_scanner as sat_mod
    import s227_unified_bkg_engine as bkg_mod

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.staged_npz.is_file():
        raise FileNotFoundError(f"Missing staged NPZ ({args.staged_npz}); run `--stage extract` in Env A first.")
    with np.load(args.staged_npz, allow_pickle=False) as npz:
        staged = {k: np.asarray(npz[k]) for k in npz.files}

    calib = json.loads(args.calib_json.read_text(encoding="utf-8")) if args.calib_json.is_file() else {}
    soa = bkg_mod.load_s227_soa(args.s227_soa_dir, calib=calib, enforce_blinding=True)
    engine = bkg_mod.UnifiedBkgEngine(
        soa, calib, transfer_4st_path=args.transfer_4st,
        device="cpu", likelihood_backend="auto", likelihood_device=args.likelihood_device,
        enforce_blinding=True,
    )
    try:
        breps = getattr(engine, "blinding_reports", {})
        has_data_stream = any(bool(soa.get(dk)) for dk in ("data_vault", "data_vetogm", "data_wide"))
        if has_data_stream and (not isinstance(breps, Mapping) or len(breps) == 0):
            raise RuntimeError("FAIL-CLOSED BLINDING: empty engine.blinding_reports with Data streams loaded!")
        leaked_tot = sum(
            int(rep["blinding_leaked_data"])
            for rep in breps.values()
            if isinstance(rep, Mapping)
        )
        if leaked_tot != 0:
            raise RuntimeError(f"BLINDING AUDIT FAILURE: leaked_tot={leaked_tot}")

        wp23 = _load_wp2_wp3_inputs(args.wp2_summary, args.wp3_summary, args.bgeom_lut)
        p2a_rows = run_p2a_gmm_ablation(engine, bkg_mod, args.out_dir)
        p2b_rows = run_p2b_mc_5class(staged, args.out_dir)
        p2c_rows, e4st_sum = run_p2c_discriminators(staged, args.out_dir)
        p2d = run_p2d_local_gmm(staged, soa, bkg_mod, args.out_dir)
        p3 = run_p3_baselines_and_rpz(engine, bkg_mod, sat_mod, p2d, wp23, args.wp_freeze_s227, args.out_dir)
        figs = make_figures(p2a_rows, p2b_rows, p2c_rows, e4st_sum, p2d, p3, args.out_dir)
        mc_norm_scales = {str(k): _safe_float(v, 1.0) for k, v in getattr(engine, "_mc_norm_scales", {}).items()}
    finally:
        engine.close()

    summary = {
        "schema_version": SCHEMA_VERSION,
        "blinding_leaked_data_2526": leaked_tot,
        "mc_norm_scales": mc_norm_scales,
        "bineff_stage_used": wp23["bineff_stage_used"],
        "wall_s": time.perf_counter() - t0,
        "inputs": {
            "staged_npz": str(args.staged_npz), "s227_soa_dir": str(args.s227_soa_dir),
            "wp2_available": wp23["wp2_available"], "wp3_summary_available": wp23["wp3_summary_available"],
            "bgeom_lut_available": wp23["bgeom_lut_available"], "e4st_available": e4st_sum["available"],
        },
        "p2a_gmm_ablation_n_rows": len(p2a_rows),
        "p2b_mc_5class_n_rows": len(p2b_rows),
        "p2c_discriminators_n_rows": len(p2c_rows),
        "p2c_e4st_summary": e4st_sum,
        "p2d_local_gmm_n_rows": len(p2d["rows"]),
        "p2d_bck_tof_total_raw_pz100": float(np.sum(p2d["tof_sb_r"])),
        "p3_baselines": p3["baselines"],
        "p3_cv_summary": p3["cv_summary"],
        "p3_r_map_mean_mm": p3["r_map_mean_mm"],
        "p3_fitted_params": p3["fitted_params"],
        "p3_tier_b_gain_vs_tier_a_pp": p3["tier_b_gain_vs_tier_a_pp"],
        "p3_tier_b_fold_std_pp": p3["tier_b_fold_std_pp"],
        "p3_promote_tier_b": p3["promote_tier_b"],
        "figures": figs,
    }
    _write_json(args.out_dir / "summary.json", summary)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 228 WP4: P2 B_fake Dissection & P3 R(p_z, theta) Optimization")
    ap.add_argument("--stage", choices=("extract", "run", "all"), default="run")
    ap.add_argument("--likelihood-device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--data2224-root", type=Path, default=DEFAULT_DATA2224_ROOT)
    ap.add_argument("--mc-root", type=Path, default=DEFAULT_MC_ROOT)
    ap.add_argument("--e4st-root", type=Path, default=DEFAULT_E4ST_ROOT)
    ap.add_argument("--stage16-dir", type=Path, default=DEFAULT_STAGE16_DIR)
    ap.add_argument("--stage15-dir", type=Path, default=DEFAULT_STAGE15_DIR)
    ap.add_argument("--staged-npz", type=Path, default=DEFAULT_STAGED_NPZ)
    ap.add_argument("--s227-soa-dir", type=Path, default=DEFAULT_S227_SOA_DIR)
    ap.add_argument("--calib-json", type=Path, default=DEFAULT_CALIB_JSON)
    ap.add_argument("--transfer-4st", type=Path, default=DEFAULT_TRANSFER_4ST)
    ap.add_argument("--wp-freeze-s227", type=Path, default=DEFAULT_WP_FREEZE_S227)
    ap.add_argument("--wp2-summary", type=Path, default=DEFAULT_WP2_SUMMARY)
    ap.add_argument("--wp3-summary", type=Path, default=DEFAULT_WP3_SUMMARY)
    ap.add_argument("--bgeom-lut", type=Path, default=DEFAULT_BGEOM_LUT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stage in ("extract", "all"):
        res_ex = stage_extract(args)
        print(f"[S228-WP4] extract OK -> {res_ex['staged_npz']} ({res_ex['wall_s']:.1f}s)")
    if args.stage in ("run", "all"):
        res_run = stage_run(args)
        print(
            f"[S228-WP4] run OK -> {args.out_dir} ({res_run['wall_s']:.1f}s), "
            f"promote_tier_b={res_run['p3_promote_tier_b']}, figs={len(res_run['figures'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
