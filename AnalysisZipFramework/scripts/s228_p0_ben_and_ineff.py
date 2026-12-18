#!/usr/bin/env python3
"""
s228_p0_ben_and_ineff.py — Stage 228 WP2 (Schema 22802):
P0 Ben `GeoBkgSim` & PRD-2 `868` exact closure, 8-rung single-switch ablation ladder,
96-bit event-level CR/SR orthogonality decomposition, and `B_ineff` 9-stage purification
waterfall + conditional `rho_01` (`Veto10/11`, 2025 `VetoGm W3`, CaloNu `q_red|q_raw>40`).

Runs in Env A (`LCG_109`), strict 1-core CPU (`OMP/OPENBLAS/MKL/... = 1`), zero `import ROOT`.
Blinding contract:
  - `s228_data2224_merged.root`: asserts `max(run) <= 17230` and `max(|dist_coll|) < 3564`;
    never reads `dt0`/`dt1` from `t_ineff_cand`.
  - `s227_soa` (optional): reads ONLY `data_vetogm` `W3` strictly outside `Kin-SR_nom`
    (`~PASS_KIN_SR_NOM`, `~BLIND_L2/L3/L4`, `|dist_coll| < 3564`, `dist_coll == 0`, `!DEAD_VN_HV`).
    ZERO 2025-26 SR Zone-A/B rows are ever touched, counted, or printed.
"""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS",
):
    os.environ[_env_k] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.stats import beta as scipy_beta
import uproot

# ---------------------------------------------------------------------------
# 1. Canonical Constants, Schema 22802 / 22701 Bitmasks & Benchmarks
# ---------------------------------------------------------------------------

SCHEMA_VERSION = 22802
MAX_UNBLINDED_RUN_2224 = 17230
GENIE_10AB_INVFB = 10_000.0
VN_CAD = (-140.0, 160.0, -196.0, 154.0)  # (x_L, x_R, y_B, y_T) mm at z = -3112 mm

ERA3_NAMES: tuple[str, str, str] = ("2223", "24nocn", "24cn")
ERA3_LUMI_EXACT_FB: dict[str, float] = {"2223": 66.045139, "24nocn": 50.096985, "24cn": 70.033105}
ERA3_LUMI_BEN_FB: dict[str, float] = {"2223": 57.33, "24nocn": 49.66, "24cn": 70.03}
LUMI_2526_MC_FB = 199.841462 - 50.096985  # 149.744477 fb^-1 (MC-only)

PERIOD5_NAMES: tuple[str, ...] = ("2022_pre8651", "2022_ben", "2023", "2024_noCaloNu", "2024_CaloNu")
CUTFLOW_LABELS: tuple[str, ...] = (
    "all", "GRL", "notExcl", "dist_coll_0", "trig", "notDeadVN", "lt_gt_0",
    "caloNuClean", "V20_21_fit_gt40", "Tim_fit", "PS_gt2p5", "pz_gt100",
    "trackQual", "AuxOK", "q_red_lt30_fb40", "q_red_lt9p6", "q_raw_lt30",
    "q_raw_lt40", "PRD_excl8248", "Ben_scint_raw", "Ben_raw40_all",
    "Ben_raw40_inBen3827", "Ben_raw40_excl8248",
)
INEFF_STAGE_DESC: tuple[tuple[str, str], ...] = (
    ("W0", "Colliding lt>0, d_in_vn>30, q_raw>=30 (pre-GRL/clean)"),
    ("W1", "+ GRL, !Excl, trig, !deadVN, caloNuClean"),
    ("W2", "+ run!=8248 (unprescaled w=1 interior)"),
    ("W3", "+ downstream MIP (V20/21_fit>40, Tim_fit, PS>2.5)"),
    ("W4", "+ track quality (nL>=7, ndof>=9, chi2/ndof<15, r_max<95, r_IFT<95)"),
    ("W5", "+ SR kinematics (pz>100 GeV, theta<25 mrad, q_raw>=30)"),
    ("W6", "+ deep interior (d_in_vn>50 mm)"),
    ("W7", "W5 with PRD raw hit cut (q_raw>40 pC)"),
    ("W8", "W5 with AuxOK + PRD reduced charge (q_red<30 / fb<40)"),
)

# `t_ben_prd_ledger` sel_mask bits (`s228_phys_and_mc_extractor.cxx:2025-2032`)
(BIT_CR1_OLD_BEN, BIT_CR2_OLD_BEN, BIT_SR_OLD_BEN, BIT_SR_PRD_868,
 BIT_CR1_PRD_RED30, BIT_CR2_PRD_RED30, BIT_SR_NEW_WP2, BIT_CR1_NEW_WP2,
 BIT_CR2_NEW_WP2, BIT_SR_NEW_WP1_BOX, BIT_SR_RAW30, BIT_SR_RED9P6,
 BIT_IS_RUN_8248, BIT_AUX_OK, BIT_CR1_NEW_WP1_BOX, BIT_CR2_NEW_WP1_BOX) = (1 << k for k in range(16))

# `t_ineff_cand` flags bits (`s228_phys_and_mc_extractor.cxx:2033-2036`)
IFLAG_AUX_OK, IFLAG_RC0_VALID, IFLAG_RC1_VALID = 1 << 1, 1 << 2, 1 << 3
IFLAG_PASS_DOWN_FIT, IFLAG_PASS_PRD_QUAL = 1 << 4, 1 << 5

# Schema 22701 flags for optional `s227_soa` `data_vetogm` W3 cross-check
S227_FLAG_IS_MC, S227_FLAG_DEAD_VN_HV, S227_FLAG_PASS_KIN_SR_NOM = 1 << 0, 1 << 9, 1 << 11
S227_FLAG_BLIND_L2, S227_FLAG_BLIND_L3, S227_FLAG_BLIND_L4 = 1 << 16, 1 << 17, 1 << 18
S227_FLAG_IS_W3_VETOGM_PROMPT, S227_FLAG_BLINDED_NOPS23 = 1 << 21, 1 << 29

# Published / Stage 227 reference benchmarks (`s228_ben_and_ineff_facts.md`)
PRD_REF_ZONE_A, PRD_REF_B_INEFF = 868, 2.3e-6
INT_FIG14_CALONU_LEAKAGE, S227_CALONU_QRED_MEAS = 3.55e-8, 1.439923077929956e-12
_S227_NMU_RUN3, _S227_EPS_U = 853_492_568.5, 3.455273843311411e-9
_S227_EPS_CN = INT_FIG14_CALONU_LEAKAGE * (70.03 / 335.92)
S227_BINEFF_REF: dict[str, float] = {
    "n_mu_prompt_run3": _S227_NMU_RUN3,
    "eps_uncorr_s227": _S227_EPS_U,
    "eps_calonu_offset_s227": _S227_EPS_CN,
    "b_ineff_qraw_run3": _S227_NMU_RUN3 * _S227_EPS_U,
    "b_ineff_qraw_2224": _S227_NMU_RUN3 * _S227_EPS_U * (186.175 / 335.92),
    "b_ineff_calonu_part_2224": _S227_NMU_RUN3 * _S227_EPS_CN * (186.175 / 335.92),
    "b_ineff_qred_2224": _S227_NMU_RUN3 * (_S227_EPS_U + _S227_EPS_CN) * (186.175 / 335.92),
}
BEN_REF_CR2_SUMS = {"2223_pos": 24, "2223_neg": 40, "2024_pos": 116, "2024_neg": 615}
BEN_REF_CR2_VECS = {
    "2223_pos": [12, 2, 3, 0, 1, 2, 1, 2, 1], "2223_neg": [15, 5, 5, 1, 5, 4, 2, 2, 1],
    "2024_pos": [72, 10, 6, 3, 4, 6, 5, 5, 5], "2024_neg": [569, 14, 4, 4, 4, 4, 5, 6, 5],
}
BEN_REF_TAB16_SR = {"2223_pos": 0.0, "2223_neg": 0.02364, "2024_pos": 0.00198, "2024_neg": 0.00812}
BEN_REF_TAB15_SR = {"2223_pos": 0.00134, "2223_neg": 0.00374, "2024_pos": 0.01047, "2024_neg": 0.11471}

# Okabe-Ito colorblind-safe palette
OI_BLUE, OI_ORANGE, OI_VERMILION = "#0072B2", "#E69F00", "#D55E00"
OI_GREEN, OI_SKY, OI_PURPLE, OI_BLACK = "#009E73", "#56B4E9", "#CC79A7", "#1A1A1A"


# ---------------------------------------------------------------------------
# 2. Statistical, I/O & Blinding Utilities
# ---------------------------------------------------------------------------

def clopper_pearson_ci(k: float, n: float, cl: float = 0.90) -> tuple[float, float, float]:
    n_f = float(n)
    k_f = max(0.0, min(float(k), n_f))
    if n_f <= 0.0:
        return (math.nan, math.nan, math.nan)
    a = 1.0 - cl
    lo = 0.0 if k_f <= 0.0 else float(scipy_beta.ppf(0.5 * a, k_f, n_f - k_f + 1.0))
    hi = 1.0 if k_f >= n_f else float(scipy_beta.ppf(1.0 - 0.5 * a, k_f + 1.0, n_f - k_f))
    return (k_f / n_f, lo, hi)


def clopper_pearson_ul(k: float, n: float, cl: float = 0.90) -> float:
    n_f = float(n)
    k_f = max(0.0, min(float(k), n_f))
    if n_f <= 0.0:
        return math.nan
    return 1.0 if k_f >= n_f else float(scipy_beta.ppf(cl, k_f + 1.0, n_f - k_f))


def ratio_with_ci(k_num: float, n_num: float, k_den: float, n_den: float, cl: float = 0.90) -> dict[str, float]:
    p_n, lo_n, hi_n = clopper_pearson_ci(k_num, n_num, cl=cl)
    ul_n = clopper_pearson_ul(k_num, n_num, cl=cl)
    p_d, lo_d, hi_d = clopper_pearson_ci(k_den, n_den, cl=cl)
    if not (math.isfinite(p_n) and math.isfinite(p_d)) or p_d <= 0.0:
        return {"p_num": p_n, "p_num_ul90": ul_n, "rho": math.nan, "rho_lo90": math.nan, "rho_hi90": math.nan, "rho_ul90": math.nan}
    return {
        "p_num": p_n, "p_num_ul90": ul_n, "rho": p_n / p_d,
        "rho_lo90": (lo_n / hi_d) if hi_d > 0.0 else 0.0,
        "rho_hi90": (hi_n / lo_d) if lo_d > 0.0 else math.inf,
        "rho_ul90": (ul_n / lo_d) if lo_d > 0.0 else math.inf,
    }


def write_tsv(path: Path, fields: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields), delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({
                k: ("nan" if math.isnan(float(v)) else ("inf" if math.isinf(float(v)) else f"{float(v):.8g}")) if isinstance(v, (float, np.floating)) else r.get(k, "")
                for k in fields for v in (r.get(k, ""),)
            })


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


def read_hist_vals(rfile: uproot.ReadOnlyDirectory, key: str, flow: bool = False) -> np.ndarray:
    if key not in rfile:
        raise KeyError(f"Missing ROOT histogram '{key}' in {rfile.file_path}")
    return np.asarray(rfile[key].values(flow=flow), dtype=np.float64)


def assert_data2224_blinding(ledger: Mapping[str, np.ndarray], ineff_t: Mapping[str, np.ndarray]) -> dict[str, int]:
    mr_l = int(np.max(ledger["run"])) if len(ledger["run"]) > 0 else 0
    mr_i = int(np.max(ineff_t["run"])) if len(ineff_t["run"]) > 0 else 0
    if mr_l > MAX_UNBLINDED_RUN_2224 or mr_i > MAX_UNBLINDED_RUN_2224:
        raise RuntimeError(f"BLINDING ABORT: run > {MAX_UNBLINDED_RUN_2224} (ledger={mr_l}, ineff={mr_i})!")
    max_dc = int(np.max(np.abs(ineff_t["dist_coll"]))) if len(ineff_t["dist_coll"]) > 0 else 0
    if max_dc >= 3564:
        raise RuntimeError(f"BLINDING ABORT: |dist_coll| = {max_dc} >= 3564 in t_ineff_cand!")
    return {"max_run_ledger": mr_l, "max_run_ineff_cand": mr_i, "max_abs_dist_coll_ineff": max_dc}


# ---------------------------------------------------------------------------
# 3. Module 1 — PRD-2 `868` Exact Cutflow & Recovery Audit
# ---------------------------------------------------------------------------

def analyze_prd868_cutflow(
    f_data: uproot.ReadOnlyDirectory, ledger: Mapping[str, np.ndarray], out_dir: Path
) -> dict[str, Any]:
    h_cf = read_hist_vals(f_data, "h_cutflow_prd", flow=False)
    if h_cf.shape != (len(CUTFLOW_LABELS), len(PERIOD5_NAMES)):
        raise ValueError(f"Unexpected h_cutflow_prd shape {h_cf.shape}")

    rows: list[dict[str, Any]] = []
    by_cut: dict[str, dict[str, int]] = {}
    for idx, label in enumerate(CUTFLOW_LABELS):
        counts = [int(round(h_cf[idx, p])) for p in range(len(PERIOD5_NAMES))]
        tot = int(sum(counts))
        cdict = {p: c for p, c in zip(PERIOD5_NAMES, counts)}
        rows.append({"step_idx": idx + 1, "cut_label": label, **cdict, "total_2224": tot, "delta_vs_868": tot - PRD_REF_ZONE_A})
        by_cut[label] = {**cdict, "total_2224": tot}
    write_tsv(out_dir / "prd868_cutflow.tsv", ["step_idx", "cut_label", *PERIOD5_NAMES, "total_2224", "delta_vs_868"], rows)

    sm = ledger["sel_mask"]
    m_prd = ((sm & BIT_SR_PRD_868) != 0) & ((sm & BIT_IS_RUN_8248) == 0)
    m_8248 = ((sm & BIT_SR_PRD_868) != 0) & ((sm & BIT_IS_RUN_8248) != 0)
    m_9p6_ben = ((sm & BIT_SR_RED9P6) != 0) & ((sm & BIT_IS_RUN_8248) == 0) & (ledger["period_id"] > 0)
    n_prd = by_cut["PRD_excl8248"]["total_2224"]
    return {
        "prd_ref_868": PRD_REF_ZONE_A,
        "prd_excl8248_measured": n_prd,
        "delta_vs_868": n_prd - PRD_REF_ZONE_A,
        "ledger_prd_excl8248_count": int(np.count_nonzero(m_prd)),
        "recovery_625_to_868": {
            "q_red_lt9p6_excl8248_no_pre8651": int(np.count_nonzero(m_9p6_ben)),
            "q_red_lt9p6_all_periods": by_cut["q_red_lt9p6"]["total_2224"],
            "delta_9p6_to_30_pC_backsplash": by_cut["q_red_lt30_fb40"]["total_2224"] - by_cut["q_red_lt9p6"]["total_2224"],
            "early2022_pre8651_in_prd868": by_cut["PRD_excl8248"]["2022_pre8651"],
            "run8248_removed_count": by_cut["q_red_lt30_fb40"]["total_2224"] - n_prd,
            "run8248_events": [
                {"run": int(ledger["run"][i]), "event_id": int(ledger["event_id"][i]), "pz0": float(ledger["pz0"][i])}
                for i in np.flatnonzero(m_8248)
            ],
            "aux_lookup_loss": by_cut["trackQual"]["total_2224"] - by_cut["AuxOK"]["total_2224"],
            "q_raw_lt30": by_cut["q_raw_lt30"]["total_2224"],
            "q_raw_lt40": by_cut["q_raw_lt40"]["total_2224"],
            "ben_raw40_inBen3827": by_cut["Ben_raw40_inBen3827"]["total_2224"],
            "ben_raw40_all": by_cut["Ben_raw40_all"]["total_2224"],
            "ben_raw40_excl8248": by_cut["Ben_raw40_excl8248"]["total_2224"],
        },
        "by_cut": by_cut,
    }


# ---------------------------------------------------------------------------
# 4. Module 2 & 3 — G4 Kernels, GENIE CR1/CR2, Ben Method A & 8-Rung Ablation
# ---------------------------------------------------------------------------

def load_g4_kernels(f_g4: uproot.ReadOnlyDirectory) -> dict[str, dict[str, Any]]:
    variants = (
        "ben_1052mm_W_muminus", "fasernu_793p5mm_W_muminus",
        "fasernu_793p5mm_W_muplus", "calonu_400mm_muminus",
    )
    hyb_edges = np.concatenate([np.linspace(0.0, 0.02, 201), np.linspace(0.021, 0.10, 80)])
    hyb_centers = 0.5 * (hyb_edges[:-1] + hyb_edges[1:])
    kernels: dict[str, dict[str, Any]] = {}
    for v in variants:
        v2_b_fl = read_hist_vals(f_g4, f"h3_mom_theta2_{v}", flow=True).sum(axis=0)
        v2_f_fl = read_hist_vals(f_g4, f"h3_fine_{v}", flow=True).sum(axis=0)
        v2_b, v2_f = v2_b_fl[1:-1, 1:-1], v2_f_fl[1:-1, 1:-1]
        sum_col = v2_b_fl[1:-1, :].sum(axis=1)
        bk = read_hist_vals(f_g4, f"h1_bookkeeping_{v}") if f"h1_bookkeeping_{v}" in f_g4 else np.zeros(4)
        kernels[v] = {
            "h2_ben": v2_b, "sum_col": sum_col,
            "hyb_counts": np.concatenate([v2_f, v2_b[:, 20:100]], axis=1),
            "hyb_edges": hyb_edges, "hyb_centers": hyb_centers,
            "n_gen": float(bk[0]) if len(bk) >= 1 else float(sum_col.sum()),
            "n_exit": float(bk[1]) if len(bk) >= 2 else float(sum_col.sum()),
        }
    return kernels


def load_genie_cr_templates(f_mc: uproot.ReadOnlyDirectory) -> dict[str, Any]:
    """Unscaled 10 ab^-1 (`weight * prescale`) GENIE CR1/CR2 templates & arrays from `t_mc_fake`."""
    cols = [
        "sample_id", "run", "entry", "is_lead", "weight", "prescale",
        "pz0", "theta", "r_vn", "r_max", "r_ift", "charge",
        "n_layers", "ndof", "chi2_ndf", "q0_raw", "q1_raw",
        "v20_q", "v21_q", "tim_q", "ps0_q", "ps1_q",
    ]
    arr = f_mc["t_mc_fake"].arrays(cols, library="np")
    is_g = np.isin(arr["sample_id"], (301, 302, 303)) & np.asarray(arr["is_lead"], dtype=bool)
    if not np.any(is_g):
        raise RuntimeError("No GENIE (sample_id 301/302/303) lead tracks found in t_mc_fake!")
    g = {k: np.asarray(v[is_g]) for k, v in arr.items()}
    w10 = g["weight"].astype(np.float64) * g["prescale"].astype(np.float64)
    pz, th_mrad = g["pz0"].astype(np.float64), g["theta"].astype(np.float64)
    th_rad = th_mrad * 1.0e-3
    rvn, rmax, rift = g["r_vn"].astype(np.float64), g["r_max"].astype(np.float64), g["r_ift"].astype(np.float64)
    q_trk, q0, q1 = g["charge"].astype(np.int8), g["q0_raw"].astype(np.float64), g["q1_raw"].astype(np.float64)
    base_ok = (
        np.isfinite(g["v20_q"]) & (g["v20_q"] > 40.0) & np.isfinite(g["v21_q"]) & (g["v21_q"] > 40.0)
        & np.isfinite(g["tim_q"]) & (g["tim_q"] > 20.0) & np.isfinite(g["ps0_q"]) & (g["ps0_q"] > 2.5)
        & np.isfinite(g["ps1_q"]) & (g["ps1_q"] > 2.5)
        & (g["n_layers"] >= 7) & np.isfinite(g["ndof"]) & (g["ndof"] >= 9.0)
        & np.isfinite(g["chi2_ndf"]) & (g["chi2_ndf"] < 15.0)
        & np.isfinite(pz) & (pz > 0.0) & np.isfinite(th_rad) & np.isfinite(rvn) & np.isfinite(rmax) & np.isfinite(rift)
    )
    vn40 = np.isfinite(q0) & np.isfinite(q1) & (~(q0 > 40.0)) & (~(q1 > 40.0))
    vn30 = np.isfinite(q0) & np.isfinite(q1) & (q0 < 30.0) & (q1 < 30.0)

    pz_e, th_e, c2_e = np.linspace(0.0, 4000.0, 401), np.linspace(0.0, 0.1, 101), np.linspace(0.0, 110.0, 12)
    cr1, cr2 = {}, {}
    for ename, sid_t in (("2223", 301), ("24nocn", 302), ("24cn", 303)):
        me = (g["sample_id"] == sid_t) & base_ok & (rmax < 95.0) & (rift < 95.0)
        for qn, mq in (("pos", q_trk > 0), ("neg", q_trk < 0)):
            for vn, mv in (("raw40", vn40), ("raw30", vn30)):
                mb = me & mq & mv
                m1 = mb & (rvn > 120.0) & (th_rad >= 0.025)
                m2 = mb & (rvn < 120.0) & (th_rad < 0.025)
                cr1[(ename, qn, vn)] = np.histogram2d(pz[m1], th_rad[m1], bins=[pz_e, th_e], weights=w10[m1])[0]
                cr2[(ename, qn, vn)] = np.histogram(np.minimum(pz[m2], 105.0), bins=c2_e, weights=w10[m2])[0]
    return {
        "cr1_10ab": cr1, "cr2_10ab": cr2,
        "arrays": {
            "sample_id": g["sample_id"], "run": g["run"], "entry": g["entry"], "w10ab": w10,
            "pz": pz, "theta_mrad": th_mrad, "r_vn": rvn, "r_max": rmax, "r_ift": rift,
            "base_ok": base_ok, "vn_raw40": vn40, "vn_raw30": vn30,
        },
    }


def convolve_cr1_to_pz(
    h_cr1_d: np.ndarray, h_cr1_mc: np.ndarray | None, kernel: Mapping[str, Any], *,
    theta_cut_rad: float = 0.025, mode: str = "ben_exact", window_rad: float = 0.050,
    subtract_genie: bool = False, pz_min_gev: float = 10.0, pz_max_gev: float = 4000.0,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, float]]]:
    """Convolve 2D CR1 (400x100) into 1D pz template + CR1 Poisson variance (`ben_exact`, `fix_bin0`, `fix_azimuthal`)."""
    src = np.maximum(0.0, h_cr1_d - h_cr1_mc) if (subtract_genie and h_cr1_mc is not None) else h_cr1_d.astype(np.float64)
    out_pz, out_var = np.zeros(400, dtype=np.float64), np.zeros(400, dtype=np.float64)
    hpz: list[dict[str, float]] = []
    h2_b, sum_col = kernel["h2_ben"], kernel["sum_col"]
    h_cnt, h_ed, h_cen = kernel["hyb_counts"], kernel["hyb_edges"], kernel["hyb_centers"]
    bw = h_ed[1:] - h_ed[:-1]
    i_lo, i_hi = max(0, int(round(pz_min_gev / 10.0))), min(400, int(round(pz_max_gev / 10.0)))
    j_start = max(0, int(math.floor(theta_cut_rad / 0.001)))

    for i in range(i_lo, i_hi):
        if float(np.sum(src[i, j_start:])) <= 0.0 or float(sum_col[i]) <= 0.0:
            continue
        denom, pz_c = float(sum_col[i]), 10.0 * i + 5.0
        for j in range(j_start, 100):
            val = float(src[i, j])
            if val <= 0.0:
                continue
            th_c = 0.001 * j + 0.0005
            dth_lo = th_c - theta_cut_rad
            if dth_lo < 0.0:
                continue
            if mode == "ben_exact":
                b0 = max(0, min(int(math.floor(dth_lo / 0.001)), 100))
                b1 = max(b0, min(int(math.floor(min(0.10, dth_lo + window_rad) / 0.001)), 100))
                p_scat = float(np.sum(h2_b[i, b0:b1])) / denom
            elif mode in ("fix_bin0", "fix_azimuthal"):
                dth_hi = min(0.10, (th_c + theta_cut_rad) if mode == "fix_azimuthal" else (dth_lo + window_rad))
                frac = np.clip(np.minimum(h_ed[1:], dth_hi) - np.maximum(h_ed[:-1], dth_lo), 0.0, None) / bw
                if mode == "fix_bin0":
                    p_scat = float(np.dot(h_cnt[i], frac)) / denom
                else:
                    ma = frac > 0.0
                    if np.any(ma):
                        dc = h_cen[ma]
                        cphi = np.clip((th_c * th_c + dc * dc - theta_cut_rad ** 2) / np.maximum(2.0 * th_c * dc, 1e-15), -1.0, 1.0)
                        p_scat = float(np.sum(h_cnt[i, ma] * frac[ma] * (np.arccos(cphi) / math.pi))) / denom
                    else:
                        p_scat = 0.0
            else:
                raise ValueError(f"Unknown mode '{mode}'")
            p_scat = float(np.clip(p_scat, 0.0, 1.0))
            out_pz[i] += val * p_scat
            out_var[i] += float(max(h_cr1_d[i, j], 0.0)) * (p_scat * p_scat)
            if pz_c >= 100.0:
                hpz.append({"pz_gev": pz_c, "theta_rad": th_c, "n_cr1": val, "p_scat": p_scat, "pred_raw": val * p_scat})
    return out_pz, out_var, hpz


def fit_ben_poisson_nll(data_bins: np.ndarray, sig_bins: np.ndarray, bkg_bins: np.ndarray) -> dict[str, Any]:
    """Exact Poisson NLL fit (`errordef=0.5` + Ben `errordef=1.0`, full Baker-Cousins & Ben dropped-zero chi2)."""
    d = np.maximum(np.asarray(data_bins, dtype=np.float64), 0.0)
    s = np.maximum(np.asarray(sig_bins, dtype=np.float64), 0.0)
    b = np.maximum(np.asarray(bkg_bins, dtype=np.float64), 0.0)
    ndof = max(1, int(len(d)) - 2)
    has_s, has_b = float(np.sum(s)) > 1e-30, float(np.sum(b)) > 1e-30
    fit_ok = True
    if not has_b:
        mu_s = float(np.sum(d) / float(np.sum(s))) if has_s else 0.0
        mu_b = 0.0
    elif not has_s:
        mu_s = 0.0
        mu_b = float(np.sum(d) / float(np.sum(b)))
    else:
        mb0 = (d[0] / b[0]) if b[0] > 1e-12 else max(1.0, float(np.sum(d)) / max(float(np.sum(b)), 1e-12))
        def _nll_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
            raw = x[0] * s + x[1] * b
            mod = np.clip(raw, 1e-9, None)
            val = float(np.sum(mod - d * np.log(mod)))
            act = raw > 1e-9
            gf = np.where(act, 1.0 - d / mod, 0.0)
            return val, np.array([float(np.dot(s, gf)), float(np.dot(b, gf))], dtype=np.float64)

        res = minimize(
            _nll_and_grad, x0=np.array([1.0, max(0.0, mb0)], dtype=np.float64), jac=True,
            method="L-BFGS-B", bounds=[(0.0, None), (0.0, None)], options={"ftol": 1e-15, "gtol": 1e-12},
        )
        fit_ok = bool(res.success)
        mu_s, mu_b = max(0.0, float(res.x[0])), max(0.0, float(res.x[1]))

    raw = mu_s * s + mu_b * b
    mod = np.clip(raw, 1e-9, None)
    w2 = np.where((d > 0.0) & (raw > 1e-9), d / (mod * mod), 0.0)
    h_ss, h_bb, h_sb = float(np.dot(s * s, w2)), float(np.dot(b * b, w2)), float(np.dot(s * b, w2))
    det = h_ss * h_bb - h_sb * h_sb
    if det > 1e-18:
        es, eb = math.sqrt(max(0.0, h_bb / det)), math.sqrt(max(0.0, h_ss / det))
    else:
        es = math.sqrt(1.0 / max(h_ss, 1e-12)) if h_ss > 0.0 else 0.0
        eb = math.sqrt(1.0 / max(h_bb, 1e-12)) if h_bb > 0.0 else 0.0
    pos = d > 0.0
    c2_pos = 2.0 * float(np.sum(mod[pos] - d[pos] + d[pos] * np.log(d[pos] / mod[pos]))) if np.any(pos) else 0.0
    c2_full = c2_pos + (2.0 * float(np.sum(mod[~pos])) if np.any(~pos) else 0.0)
    return {
        "fit_success": fit_ok,
        "mu_s": mu_s, "mu_s_err": es, "mu_s_err_ben_errordef1": es * math.sqrt(2.0),
        "mu_b": mu_b, "mu_b_err": eb, "mu_b_err_ben_errordef1": eb * math.sqrt(2.0),
        "chi2_ben_dropped": c2_pos, "chi2_ben_dropped_per_ndof": c2_pos / ndof,
        "chi2_bc_full": c2_full, "chi2_bc_full_per_ndof": c2_full / ndof, "ndof": float(ndof),
    }


def eval_ben_config(
    f_data: uproot.ReadOnlyDirectory, genie: Mapping[str, Any], kernels: Mapping[str, Mapping[str, Any]], *,
    var_sel: str, subset: str, lumi_map: Mapping[str, float], kernel_map: Mapping[tuple[str, str], str],
    conv_mode: str, window_rad: float = 0.050, subtract_genie: bool = False,
    alt_no_vetonu: bool = False, fit_slice: tuple[int, int] = (1, 10),
    pz_max_gev: float = 4000.0, split_3era: bool = False,
) -> dict[str, Any]:
    g_vn = "raw40" if "raw40" in var_sel else "raw30"
    groups = [("2223", ("2223",)), ("24nocn", ("24nocn",)), ("24cn", ("24cn",))] if split_3era else [("2223", ("2223",)), ("2024", ("24nocn", "24cn"))]
    b_lo, b_hi = fit_slice
    channels: dict[str, Any] = {}
    tot_sr, tot_v, tot_v_incl, tot_v1, tot_c1d, tot_c1g = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    all_hpz: list[dict[str, Any]] = []

    for gname, eras in groups:
        for qn in ("pos", "neg"):
            ck = f"{gname}_{qn}"
            h2_d, h2_g, t_raw, t_var = np.zeros(11), np.zeros(11), np.zeros(400), np.zeros(400)
            c1d, c1g = 0.0, 0.0
            for e in eras:
                sc = float(lumi_map[e]) / GENIE_10AB_INVFB
                if alt_no_vetonu:
                    am = "ben_raw" if var_sel == "ben_raw40" else "fit_cleaned"
                    h1d = read_hist_vals(f_data, f"ben_altcr1/h_ben_altcr1_{e}_{qn}_{am}_{subset}")
                else:
                    h1d = read_hist_vals(f_data, f"ben_cr1/h_ben_cr1_{e}_{qn}_{var_sel}_{subset}")
                h2d_e = read_hist_vals(f_data, f"ben_cr2/h_ben_cr2_{e}_{qn}_{var_sel}_{subset}")
                h1g = genie["cr1_10ab"][(e, qn, g_vn)] * sc
                h2g = genie["cr2_10ab"][(e, qn, g_vn)] * sc
                h2_d += h2d_e
                h2_g += h2g
                c1d += float(np.sum(h1d[10:, 25:]))
                c1g += float(np.sum(h1g[10:, 25:]))
                te, ve, ee = convolve_cr1_to_pz(
                    h1d, h1g, kernels[kernel_map[(e, qn)]], theta_cut_rad=0.025, mode=conv_mode,
                    window_rad=window_rad, subtract_genie=subtract_genie, pz_min_gev=10.0 * b_lo, pz_max_gev=pz_max_gev,
                )
                t_raw += te
                t_var += ve
                all_hpz.extend({"channel": ck, "era": e, **r} for r in ee)

            ts = float(np.sum(t_raw[b_lo:]))
            tn = (t_raw / ts) if ts > 0.0 else np.zeros_like(t_raw)
            fit = fit_ben_poisson_nll(h2_d[b_lo:b_hi], h2_g[b_lo:b_hi], tn[b_lo:b_hi])
            srf = float(np.sum(tn[10:]))
            bsr = fit["mu_b"] * srf
            berr_fit = fit["mu_b_err"] * srf
            berr_cr1 = (fit["mu_b"] / ts) * math.sqrt(float(np.sum(t_var[10:]))) if ts > 0.0 else 0.0
            berr_incl = math.hypot(berr_fit, berr_cr1)
            berr1 = fit["mu_b_err_ben_errordef1"] * srf
            tot_sr += bsr
            tot_v += berr_fit * berr_fit
            tot_v_incl += berr_incl * berr_incl
            tot_v1 += berr1 * berr1
            tot_c1d += c1d
            tot_c1g += c1g
            channels[ck] = {
                "cr2_lt10": float(h2_d[0]), "cr2_10_100_vec": [int(round(x)) for x in h2_d[1:10]],
                "cr2_10_100_sum": int(round(float(np.sum(h2_d[1:10])))), "cr2_ge100": float(h2_d[10]),
                "cr2_genie_10_100_sum": float(np.sum(h2_g[1:10])), "cr1_hpz_data": c1d, "cr1_hpz_genie": c1g,
                "sr_frac": srf, "sr_gt100": bsr, "sr_gt100_err": berr_fit,
                "sr_gt100_err_cr2_fit_only": berr_fit, "sr_gt100_err_cr1_stat": berr_cr1,
                "sr_gt100_err_incl_cr1_stat": berr_incl, "sr_gt100_err_ben_ed1": berr1, "fit": fit,
            }
    return {
        "b_sr_total": tot_sr, "b_sr_err": math.sqrt(tot_v), "b_sr_err_cr2_fit_only": math.sqrt(tot_v),
        "b_sr_err_incl_cr1_stat": math.sqrt(tot_v_incl), "b_sr_err_ben_ed1": math.sqrt(tot_v1),
        "cr1_hpz_data_total": tot_c1d, "cr1_hpz_genie_total": tot_c1g, "channels": channels, "hpz_entries": all_hpz,
    }


def diagnose_cr1_12_vs_8(ledger: Mapping[str, np.ndarray]) -> dict[str, Any]:
    sm, pz, ib = ledger["sel_mask"], ledger["pz0"], ledger["in_ben"].astype(bool)
    m_ben = ((sm & BIT_CR1_OLD_BEN) != 0) & ib & (pz >= 100.0)
    m_full = ((sm & BIT_CR1_OLD_BEN) != 0) & (pz >= 100.0)
    m_prd = ((sm & BIT_CR1_PRD_RED30) != 0) & ((sm & BIT_IS_RUN_8248) == 0) & (pz >= 100.0)
    evs = [
        {
            "run": int(ledger["run"][i]), "event_id": int(ledger["event_id"][i]),
            "period_id": int(ledger["period_id"][i]), "in_ben": bool(ib[i]),
            "pz0": float(pz[i]), "theta_mrad": float(ledger["theta"][i]),
            "r_vn": float(ledger["r_vn"][i]), "charge": int(ledger["charge"][i]),
            "q0_raw": float(ledger["q0_raw"][i]), "q1_raw": float(ledger["q1_raw"][i]),
            "q0_red": float(ledger["q0_red"][i]), "q1_red": float(ledger["q1_red"][i]),
            "pass_ben_raw40": bool((sm[i] & BIT_CR1_OLD_BEN) != 0),
            "pass_prd_red30": bool((sm[i] & BIT_CR1_PRD_RED30) != 0),
            "theta_lt_50mrad": bool(ledger["theta"][i] < 50.0),
            "theta_lt_100mrad": bool(ledger["theta"][i] < 100.0),
            "pz_le_600": bool(pz[i] <= 600.0),
        }
        for i in np.flatnonzero(m_ben | m_prd)
    ]
    ben_evs = [e for e in evs if e["pass_ben_raw40"] and e["in_ben"]]
    return {
        "n_ben3827_cr1_ge100": int(np.count_nonzero(m_ben)),
        "n_full4261_cr1_benraw40_ge100": int(np.count_nonzero(m_full)),
        "n_full4261_cr1_prd_red30_ge100": int(np.count_nonzero(m_prd)),
        "n_ben3827_pz_le600_theta_lt50mrad": sum(e["pz_le_600"] and e["theta_lt_50mrad"] for e in ben_evs),
        "n_ben3827_pz_le600_theta_lt100mrad": sum(e["pz_le_600"] and e["theta_lt_100mrad"] for e in ben_evs),
        "n_ben3827_theta_ge100mrad": sum(not e["theta_lt_100mrad"] for e in ben_evs),
        "n_ben3827_pz_gt600": sum(not e["pz_le_600"] for e in ben_evs),
        "n_ben3827_also_qraw_lt30": sum((e["q0_raw"] < 30.0) and (e["q1_raw"] < 30.0) for e in ben_evs),
        "n_ben3827_also_prd_red30": sum(e["pass_prd_red30"] for e in ben_evs),
        "events": evs,
    }


def run_ben_and_ablation(
    f_data: uproot.ReadOnlyDirectory, genie: Mapping[str, Any], kernels: Mapping[str, Mapping[str, Any]],
    ledger: Mapping[str, np.ndarray], wp3_summary: Mapping[str, Any] | None, out_dir: Path,
) -> dict[str, Any]:
    k_ben = {(e, q): "ben_1052mm_W_muminus" for e in ERA3_NAMES for q in ("pos", "neg")}
    k_era = {
        ("2223", "pos"): "fasernu_793p5mm_W_muplus", ("2223", "neg"): "fasernu_793p5mm_W_muminus",
        ("24nocn", "pos"): "fasernu_793p5mm_W_muplus", ("24nocn", "neg"): "fasernu_793p5mm_W_muminus",
        ("24cn", "pos"): "calonu_400mm_muminus", ("24cn", "neg"): "calonu_400mm_muminus",
    }

    tab16_3827 = eval_ben_config(f_data, genie, kernels, var_sel="ben_raw40", subset="in_ben_3827",
                                 lumi_map=ERA3_LUMI_BEN_FB, kernel_map=k_ben, conv_mode="ben_exact", pz_max_gev=600.0)
    tab15_3827 = eval_ben_config(f_data, genie, kernels, var_sel="ben_raw40", subset="in_ben_3827",
                                 lumi_map=ERA3_LUMI_BEN_FB, kernel_map=k_ben, conv_mode="ben_exact", alt_no_vetonu=True, pz_max_gev=600.0)
    tab16_4261 = eval_ben_config(f_data, genie, kernels, var_sel="ben_raw40", subset="full_4261",
                                 lumi_map=ERA3_LUMI_EXACT_FB, kernel_map=k_ben, conv_mode="ben_exact")
    sens_0_100 = eval_ben_config(f_data, genie, kernels, var_sel="ben_raw40", subset="in_ben_3827",
                                 lumi_map=ERA3_LUMI_BEN_FB, kernel_map=k_ben, conv_mode="ben_exact", fit_slice=(0, 10), pz_max_gev=600.0)
    sens_20_100 = eval_ben_config(f_data, genie, kernels, var_sel="ben_raw40", subset="in_ben_3827",
                                  lumi_map=ERA3_LUMI_BEN_FB, kernel_map=k_ben, conv_mode="ben_exact", fit_slice=(2, 10), pz_max_gev=600.0)
    w25_check = eval_ben_config(f_data, genie, kernels, var_sel="ben_raw40", subset="in_ben_3827",
                                lumi_map=ERA3_LUMI_BEN_FB, kernel_map=k_ben, conv_mode="ben_exact", window_rad=0.025, pz_max_gev=600.0)

    rungs_spec: list[tuple[str, str, dict[str, Any]]] = [
        ("R0", "Exact Ben (1052mm W, 3827, raw40, raw scint, bin0 bug, no CR1 GENIE sub)",
         dict(var_sel="ben_raw40", subset="in_ben_3827", lumi_map=ERA3_LUMI_BEN_FB, kernel_map=k_ben, conv_mode="ben_exact", pz_max_gev=600.0)),
        ("R1", "Fix bin0 bug (fine 0.1 mrad kernel, exclude dtheta < theta - 0.025)",
         dict(var_sel="ben_raw40", subset="in_ben_3827", lumi_map=ERA3_LUMI_BEN_FB, kernel_map=k_ben, conv_mode="fix_bin0", pz_max_gev=600.0)),
        ("R2", "Subtract GENIE in CR1 (max(0, data - MC))",
         dict(var_sel="ben_raw40", subset="in_ben_3827", lumi_map=ERA3_LUMI_BEN_FB, kernel_map=k_ben, conv_mode="fix_bin0", subtract_genie=True, pz_max_gev=600.0)),
        ("R3", "Fix 2D azimuthal solid-angle arc + exact [theta-tc, theta+tc] window",
         dict(var_sel="ben_raw40", subset="in_ben_3827", lumi_map=ERA3_LUMI_BEN_FB, kernel_map=k_ben, conv_mode="fix_azimuthal", subtract_genie=True, pz_max_gev=600.0)),
        ("R4", "Full 4261 + !deadVN + caloNuClean + !run8248 + fitted scint + exact 3-era lumi",
         dict(var_sel="ben_raw40_cleaned", subset="full_4261", lumi_map=ERA3_LUMI_EXACT_FB, kernel_map=k_ben, conv_mode="fix_azimuthal", subtract_genie=True)),
        ("R5", "Tighten VetoNu raw cut: q_raw <= 40 -> q_raw < 30 pC",
         dict(var_sel="raw30", subset="full_4261", lumi_map=ERA3_LUMI_EXACT_FB, kernel_map=k_ben, conv_mode="fix_azimuthal", subtract_genie=True)),
        ("R6", "Switch to PRD reduced charge: q_raw < 30 -> q_red < 30 + fallback < 40",
         dict(var_sel="red30", subset="full_4261", lumi_map=ERA3_LUMI_EXACT_FB, kernel_map=k_ben, conv_mode="fix_azimuthal", subtract_genie=True)),
        ("R7", "Era-specific G4 (fasernu_793p5mm_W mu+- & calonu_400mm_muminus) + exact 3-era mix",
         dict(var_sel="red30", subset="full_4261", lumi_map=ERA3_LUMI_EXACT_FB, kernel_map=k_era, conv_mode="fix_azimuthal", subtract_genie=True, split_3era=True)),
    ]

    ab_rows: list[dict[str, Any]] = []
    ab_det: dict[str, Any] = {}
    prev: float | None = None
    for rid, desc, kw in rungs_spec:
        res = eval_ben_config(f_data, genie, kernels, **kw)
        b_sr, chs = res["b_sr_total"], res["channels"]
        ratio = (b_sr / prev) if (prev is not None and prev > 0.0) else math.nan
        prev = b_sr
        b_2223 = chs["2223_pos"]["sr_gt100"] + chs["2223_neg"]["sr_gt100"]
        if kw.get("split_3era"):
            b_24nc = chs["24nocn_pos"]["sr_gt100"] + chs["24nocn_neg"]["sr_gt100"]
            b_24cn = chs["24cn_pos"]["sr_gt100"] + chs["24cn_neg"]["sr_gt100"]
            b_2024 = b_24nc + b_24cn
        else:
            b_2024 = chs["2024_pos"]["sr_gt100"] + chs["2024_neg"]["sr_gt100"]
            b_24nc, b_24cn = math.nan, math.nan
        ab_rows.append({
            "rung": rid, "description": desc, "b_sr_2224": b_sr, "b_sr_err": res["b_sr_err"],
            "b_sr_err_ben_ed1": res["b_sr_err_ben_ed1"], "ratio_vs_prev": ratio,
            "b_2223": b_2223, "b_2024": b_2024, "b_24nocn": b_24nc, "b_24cn": b_24cn,
            "cr1_hpz_data": res["cr1_hpz_data_total"], "cr1_hpz_genie": res["cr1_hpz_genie_total"],
        })
        ab_det[rid] = {
            "description": desc, "b_sr_2224": b_sr, "b_sr_err": res["b_sr_err"],
            "b_sr_err_ben_ed1": res["b_sr_err_ben_ed1"],
            "cr1_hpz_data": res["cr1_hpz_data_total"], "cr1_hpz_genie": res["cr1_hpz_genie_total"],
            "channels": chs,
        }

    r7_4ch = eval_ben_config(f_data, genie, kernels, var_sel="red30", subset="full_4261",
                             lumi_map=ERA3_LUMI_EXACT_FB, kernel_map=k_era, conv_mode="fix_azimuthal", subtract_genie=True)
    ab_det["R7_4ch_era_weighted"] = {
        "description": "Era-specific G4 (793.5mm W mu+- & 400mm CaloNu00.gdml), 4ch 2024-combined CR2 fit",
        "b_sr_2224": r7_4ch["b_sr_total"], "b_sr_err": r7_4ch["b_sr_err"],
        "cr1_hpz_data": r7_4ch["cr1_hpz_data_total"], "cr1_hpz_genie": r7_4ch["cr1_hpz_genie_total"],
    }

    def _sf(d: Mapping[str, Any], *keys: str) -> float:
        for k in keys:
            v = d.get(k)
            if v is not None:
                try:
                    return float(v)
                except (TypeError, ValueError):
                    pass
        return math.nan

    wp3_entry: dict[str, Any] = {"status": "pending_wp3", "b_geom_2224_wp0": "未测量", "ul90_wp0": "未测量", "neff_wp0": "未测量"}
    if wp3_summary is not None:
        wres = wp3_summary.get("wp_results") if isinstance(wp3_summary.get("wp_results"), Mapping) else {}
        w0 = wres.get("WP0_q30__2022_24_exact3era") or wres.get("WP0_q40__2022_24_exact3era")
        if not isinstance(w0, Mapping):
            bsec = wp3_summary.get("bgeom_2224", wp3_summary.get("mfis_wp0", {}))
            w0 = bsec.get("WP0", bsec) if isinstance(bsec, Mapping) else {}
        if isinstance(w0, Mapping) and ("b_geom" in w0 or "total_yield" in w0):
            val = _sf(w0, "b_geom", "total_yield")
            ul90, neff = _sf(w0, "ul90"), _sf(w0, "kish_neff", "n_eff")
            wp3_entry = {
                "status": "loaded_wp3", "source_key": "WP0_q30__2022_24_exact3era" if "WP0_q30__2022_24_exact3era" in wres else "fallback",
                "b_geom_2224_wp0": val, "sigma_mc_wp0": _sf(w0, "sigma_mc"), "ul90_wp0": ul90, "neff_wp0": neff,
                "m1_wp0": _sf(w0, "m1_var_reduction"),
            }
            for tag_k in ("WP0_q40__2022_24_exact3era", "WP2_circle_q30__2022_24_exact3era", "WP2_circle_q40__2022_24_exact3era"):
                blk = wres.get(tag_k)
                if isinstance(blk, Mapping):
                    wp3_entry[tag_k] = {
                        "b_geom": _sf(blk, "b_geom", "total_yield"), "sigma_mc": _sf(blk, "sigma_mc"),
                        "ul90": _sf(blk, "ul90"), "kish_neff": _sf(blk, "kish_neff", "n_eff"),
                        "m1_var_reduction": _sf(blk, "m1_var_reduction"),
                    }
            if math.isfinite(val):
                ab_rows.append({
                    "rung": "WP3_MFIS", "description": f"WP3 4-factor MFIS B_geom(2022-24, WP0_q30) [N_eff={_fmt_g(neff)}, UL90={_fmt_g(ul90)}]",
                    "b_sr_2224": val, "b_sr_err": _sf(w0, "sigma_mc"), "b_sr_err_ben_ed1": math.nan, "ratio_vs_prev": math.nan,
                    "b_2223": math.nan, "b_2024": math.nan, "b_24nocn": math.nan, "b_24cn": math.nan,
                    "cr1_hpz_data": math.nan, "cr1_hpz_genie": math.nan,
                })
            w0_q40 = wp3_entry.get("WP0_q40__2022_24_exact3era")
            if isinstance(w0_q40, Mapping) and math.isfinite(w0_q40["b_geom"]):
                ab_rows.append({
                    "rung": "WP3_MFIS_q40",
                    "description": f"WP3 4-factor MFIS B_geom(2022-24, WP0_q40) [N_eff={_fmt_g(w0_q40['kish_neff'])}, UL90={_fmt_g(w0_q40['ul90'])}]",
                    "b_sr_2224": w0_q40["b_geom"], "b_sr_err": w0_q40["sigma_mc"], "b_sr_err_ben_ed1": math.nan, "ratio_vs_prev": math.nan,
                    "b_2223": math.nan, "b_2024": math.nan, "b_24nocn": math.nan, "b_24cn": math.nan,
                    "cr1_hpz_data": math.nan, "cr1_hpz_genie": math.nan,
                })

    write_tsv(
        out_dir / "ben_ablation_8rung.tsv",
        ["rung", "description", "b_sr_2224", "b_sr_err", "b_sr_err_ben_ed1", "ratio_vs_prev",
         "b_2223", "b_2024", "b_24nocn", "b_24cn", "cr1_hpz_data", "cr1_hpz_genie"],
        ab_rows,
    )

    cr2_closure = {
        ck: {
            "obs_sum": tab16_3827["channels"][ck]["cr2_10_100_sum"], "ref_sum": BEN_REF_CR2_SUMS[ck],
            "delta_sum": tab16_3827["channels"][ck]["cr2_10_100_sum"] - BEN_REF_CR2_SUMS[ck],
            "obs_vec": tab16_3827["channels"][ck]["cr2_10_100_vec"], "ref_vec": BEN_REF_CR2_VECS[ck],
            "obs_lt10": tab16_3827["channels"][ck]["cr2_lt10"], "obs_ge100": tab16_3827["channels"][ck]["cr2_ge100"],
            "tab16_obs_sr": tab16_3827["channels"][ck]["sr_gt100"], "tab16_ref_sr": BEN_REF_TAB16_SR[ck],
            "tab15_obs_sr": tab15_3827["channels"][ck]["sr_gt100"], "tab15_ref_sr": BEN_REF_TAB15_SR[ck],
        }
        for ck in ("2223_pos", "2223_neg", "2024_pos", "2024_neg")
    }
    return {
        "ben_tab16_in_ben_3827": {k: v for k, v in tab16_3827.items() if k != "hpz_entries"},
        "ben_tab16_hpz_entries": tab16_3827["hpz_entries"],
        "ben_tab15_alt_in_ben_3827": {k: v for k, v in tab15_3827.items() if k != "hpz_entries"},
        "ben_tab16_full_4261": {k: v for k, v in tab16_4261.items() if k != "hpz_entries"},
        "cr2_range_sensitivity": {
            "fit_0_100_sr_total": sens_0_100["b_sr_total"],
            "fit_10_100_sr_total": tab16_3827["b_sr_total"],
            "fit_20_100_sr_total": sens_20_100["b_sr_total"],
        },
        "window_overwrite_25mrad_sr_total": w25_check["b_sr_total"],
        "cr2_and_tabs15_16_closure": cr2_closure,
        "cr1_12_vs_8_diagnosis": diagnose_cr1_12_vs_8(ledger),
        "ablation_8rung": ab_det,
        "wp3_side_by_side": wp3_entry,
    }


# ---------------------------------------------------------------------------
# 5. Module 4 — `cr_sr_orthogonality_broken` & Exact 96-bit Event Overlap
# ---------------------------------------------------------------------------

def _keys96(run: np.ndarray, event_id: np.ndarray, mask: np.ndarray) -> set[tuple[int, int]]:
    return {(int(run[i]), int(event_id[i])) for i in np.flatnonzero(mask)}


def analyze_orthogonality_and_overlap(
    ledger: Mapping[str, np.ndarray], genie: Mapping[str, Any], kernels: Mapping[str, Mapping[str, Any]], out_dir: Path,
) -> dict[str, Any]:
    """Decompose `cr_sr_orthogonality_broken` into 4 explicit fields + exact 96-bit `(run, event_id)` overlaps."""
    run, ev, sm = ledger["run"], ledger["event_id"], ledger["sel_mask"]
    not8248 = (sm & BIT_IS_RUN_8248) == 0

    cr1_old = _keys96(run, ev, (sm & BIT_CR1_OLD_BEN) != 0)
    cr2_old = _keys96(run, ev, (sm & BIT_CR2_OLD_BEN) != 0)
    sr_old = _keys96(run, ev, (sm & BIT_SR_OLD_BEN) != 0)
    cr1_prd = _keys96(run, ev, ((sm & BIT_CR1_PRD_RED30) != 0) & not8248)
    sr_prd = _keys96(run, ev, ((sm & BIT_SR_PRD_868) != 0) & not8248)

    ga = genie["arrays"]
    sid = ga["sample_id"]
    w_2224 = np.where(
        sid == 301, ga["w10ab"] * (ERA3_LUMI_EXACT_FB["2223"] / GENIE_10AB_INVFB),
        np.where(sid == 302, ga["w10ab"] * (ERA3_LUMI_EXACT_FB["24nocn"] / GENIE_10AB_INVFB),
                 ga["w10ab"] * (ERA3_LUMI_EXACT_FB["24cn"] / GENIE_10AB_INVFB)),
    )
    w_2526_mc = np.where(sid == 302, ga["w10ab"] * (LUMI_2526_MC_FB / GENIE_10AB_INVFB), 0.0)
    g_base = ga["base_ok"] & ga["vn_raw30"]
    g_old = ga["base_ok"] & ga["vn_raw40"] & (ga["r_max"] < 95.0) & (ga["r_ift"] < 95.0)
    g_prd = g_base & (ga["r_max"] < 95.0) & (ga["r_ift"] < 95.0)
    g_c1_old = g_old & (ga["r_vn"] > 120.0) & (ga["theta_mrad"] >= 25.0)
    g_c2_old = g_old & (ga["r_vn"] < 120.0) & (ga["theta_mrad"] < 25.0) & (ga["pz"] <= 100.0)
    g_sr_old = g_old & (ga["r_vn"] < 120.0) & (ga["theta_mrad"] < 25.0) & (ga["pz"] > 100.0)
    g_c1_prd = g_prd & (ga["r_vn"] > 120.0) & (ga["theta_mrad"] >= 25.0)
    g_sr_prd = g_prd & (ga["r_vn"] < 120.0) & (ga["theta_mrad"] < 25.0) & (ga["pz"] > 100.0)

    rules = [
        ("WP0", False, 120.0, 25.0, 95.0, BIT_CR1_PRD_RED30, BIT_CR2_PRD_RED30, BIT_SR_PRD_868),
        ("WP1_box", True, 120.0, 35.0, 105.0, BIT_CR1_NEW_WP1_BOX, BIT_CR2_NEW_WP1_BOX, BIT_SR_NEW_WP1_BOX),
        ("WP2_circle", True, 110.0, 45.0, 210.0, BIT_CR1_NEW_WP2, BIT_CR2_NEW_WP2, BIT_SR_NEW_WP2),
    ]
    tsv_rows: list[dict[str, Any]] = []
    by_rule: dict[str, Any] = {}

    for rname, ben_exc, rvn_c, th_c, rmax_c, b_c1, b_c2, b_sr in rules:
        m_c1, m_c2, m_sr = ((sm & b_c1) != 0) & not8248, ((sm & b_c2) != 0) & not8248, ((sm & b_sr) != 0) & not8248
        c1_n, c2_n, sr_n = _keys96(run, ev, m_c1), _keys96(run, ev, m_c2), _keys96(run, ev, m_sr)
        if len(c1_n & sr_n) != 0 or len(c2_n & sr_n) != 0:
            raise RuntimeError(f"Zero-overlap invariant violated on {rname}!")

        g_rm = g_base & (ga["r_max"] < rmax_c) & (ga["r_ift"] < 95.0)
        g_core = (ga["r_vn"] < rvn_c) & (ga["theta_mrad"] < th_c)
        g_c1 = (g_rm & (ga["r_vn"] > 120.0) & (ga["theta_mrad"] >= 25.0)) if rname == "WP0" else (g_rm & (~g_core))
        g_c2, g_sr = g_rm & g_core & (ga["pz"] <= 100.0), g_rm & g_core & (ga["pz"] > 100.0)

        c1_hpz_d = int(np.count_nonzero(m_c1 & (ledger["pz0"] >= 100.0)))
        c2_10_d = int(np.count_nonzero(m_c2 & (ledger["pz0"] >= 10.0) & (ledger["pz0"] < 100.0)))
        c1_contam = (float(np.sum(w_2224[g_c1 & (ga["pz"] >= 100.0)])) / float(c1_hpz_d)) if c1_hpz_d > 0 else math.nan
        c2_contam = (float(np.sum(w_2224[g_c2 & (ga["pz"] >= 10.0) & (ga["pz"] < 100.0)])) / float(c2_10_d)) if c2_10_d > 0 else math.nan

        row_d = {
            "rule": rname, "dataset": "data_2022_24_unblinded", "ben_applicability_exceeded": ben_exc,
            "cr1_genie_contamination_frac": c1_contam, "cr2_genie_contamination_frac": c2_contam,
            "n_cr1_new": len(c1_n), "n_cr2_new": len(c2_n), "n_sr_new": len(sr_n),
            "ov_cr1_old_sr_new": len(cr1_old & sr_n), "ov_cr2_old_sr_new": len(cr2_old & sr_n),
            "ov_cr1_new_sr_new": 0, "ov_cr2_new_sr_new": 0,
            "ov_cr1_old_cr1_new": len(cr1_old & c1_n), "ov_sr_old_sr_new": len(sr_old & sr_n),
            "ov_cr1_prd_sr_new": len(cr1_prd & sr_n), "ov_sr_prd_sr_new": len(sr_prd & sr_n),
        }
        tsv_rows.append(row_d)
        for mc_tag, wm in (("mc_genie_2022_24", w_2224), ("mc_genie_2025_26_mc_only", w_2526_mc)):
            tsv_rows.append({
                "rule": rname, "dataset": mc_tag, "ben_applicability_exceeded": ben_exc,
                "cr1_genie_contamination_frac": 1.0 if float(np.sum(wm[g_c1])) > 0.0 else 0.0,
                "cr2_genie_contamination_frac": 1.0 if float(np.sum(wm[g_c2])) > 0.0 else 0.0,
                "n_cr1_new": float(np.sum(wm[g_c1])), "n_cr2_new": float(np.sum(wm[g_c2])), "n_sr_new": float(np.sum(wm[g_sr])),
                "ov_cr1_old_sr_new": float(np.sum(wm[g_c1_old & g_sr])), "ov_cr2_old_sr_new": float(np.sum(wm[g_c2_old & g_sr])),
                "ov_cr1_new_sr_new": float(np.sum(wm[g_c1 & g_sr])), "ov_cr2_new_sr_new": float(np.sum(wm[g_c2 & g_sr])),
                "ov_cr1_old_cr1_new": float(np.sum(wm[g_c1_old & g_c1])), "ov_sr_old_sr_new": float(np.sum(wm[g_sr_old & g_sr])),
                "ov_cr1_prd_sr_new": float(np.sum(wm[g_c1_prd & g_sr])), "ov_sr_prd_sr_new": float(np.sum(wm[g_sr_prd & g_sr])),
            })
        by_rule[rname] = {"ben_applicability_exceeded": ben_exc, "cr1_genie_contamination_frac_hpz": c1_contam,
                          "cr2_genie_contamination_frac_10_100": c2_contam, "data_2224": row_d}

    # Ben Method A on WP2 with 30 pC vs 40 pC charge thresholds (from t_ben_prd_ledger + GENIE MC)
    pz_e, th_e, c2_e = np.linspace(0.0, 4000.0, 401), np.linspace(0.0, 0.1, 101), np.linspace(0.0, 110.0, 12)
    lpz, lth = ledger["pz0"].astype(np.float64), ledger["theta"].astype(np.float64) * 1e-3
    lq0, lq1 = ledger["q0_raw"].astype(np.float64), ledger["q1_raw"].astype(np.float64)
    lm1, lm2 = ((sm & BIT_CR1_NEW_WP2) != 0) & not8248, ((sm & BIT_CR2_NEW_WP2) != 0) & not8248
    g_w2 = g_base & (ga["r_max"] < 210.0) & (ga["r_ift"] < 95.0)
    g_w2c = (ga["r_vn"] < 110.0) & (ga["theta_mrad"] < 45.0)
    h1_gw2 = np.histogram2d(ga["pz"][g_w2 & (~g_w2c)], ga["theta_mrad"][g_w2 & (~g_w2c)] * 1e-3, bins=[pz_e, th_e], weights=w_2224[g_w2 & (~g_w2c)])[0]
    h2_gw2 = np.histogram(np.minimum(ga["pz"][g_w2 & g_w2c & (ga["pz"] <= 100.0)], 105.0), bins=c2_e, weights=w_2224[g_w2 & g_w2c & (ga["pz"] <= 100.0)])[0]

    wp2_30_40: dict[str, Any] = {}
    for qlab, qm in (
        ("wp2_qred30_and_qraw_lt30", np.isfinite(lq0) & np.isfinite(lq1) & (lq0 < 30.0) & (lq1 < 30.0)),
        ("wp2_qred30_and_qraw_le40", np.isfinite(lq0) & np.isfinite(lq1) & (lq0 <= 40.0) & (lq1 <= 40.0)),
        ("wp2_qred30_all_fallback40", np.ones(len(lpz), dtype=bool)),
    ):
        h1_d = np.histogram2d(lpz[lm1 & qm], lth[lm1 & qm], bins=[pz_e, th_e])[0]
        h2_d = np.histogram(np.minimum(lpz[lm2 & qm], 105.0), bins=c2_e)[0]
        t_az, _, _ = convolve_cr1_to_pz(h1_d, h1_gw2, kernels["fasernu_793p5mm_W_muminus"], theta_cut_rad=0.045, mode="fix_azimuthal", subtract_genie=True)
        ts = float(np.sum(t_az[1:]))
        tn = (t_az / ts) if ts > 0.0 else np.zeros_like(t_az)
        fit = fit_ben_poisson_nll(h2_d[1:10], h2_gw2[1:10], tn[1:10])
        srf = float(np.sum(tn[10:]))
        wp2_30_40[qlab] = {
            "n_cr1_ge100_theta_ge45": int(np.count_nonzero(lm1 & qm & (lpz >= 100.0) & (lth >= 0.045))),
            "n_cr2_10_100": int(round(float(np.sum(h2_d[1:10])))), "sr_frac": srf,
            "b_sr_2224": fit["mu_b"] * srf, "b_sr_err": fit["mu_b_err"] * srf, "fit": fit,
        }

    write_tsv(
        out_dir / "overlap_matrix.tsv",
        ["rule", "dataset", "ben_applicability_exceeded", "cr1_genie_contamination_frac",
         "cr2_genie_contamination_frac", "n_cr1_new", "n_cr2_new", "n_sr_new",
         "ov_cr1_old_sr_new", "ov_cr2_old_sr_new", "ov_cr1_new_sr_new", "ov_cr2_new_sr_new",
         "ov_cr1_old_cr1_new", "ov_sr_old_sr_new", "ov_cr1_prd_sr_new", "ov_sr_prd_sr_new"],
        tsv_rows,
    )
    return {"by_rule": by_rule, "wp2_ben_method_a_30pc_vs_40pc": wp2_30_40}


# ---------------------------------------------------------------------------
# 6. Module 5 — `B_ineff` 9-Stage Waterfall, Differential Profiles & `rho_01`
# ---------------------------------------------------------------------------

def _eval_tp(n_t0: float, k_m1: float, n_t1: float, k_m0: float, n_2p: float, k_00: float) -> dict[str, float]:
    p0, p0_lo, p0_hi = clopper_pearson_ci(k_m0, n_t1)
    p1, p1_lo, p1_hi = clopper_pearson_ci(k_m1, n_t0)
    p0_ul, p1_ul = clopper_pearson_ul(k_m0, n_t1), clopper_pearson_ul(k_m1, n_t0)
    eu = (p0 * p1) if (math.isfinite(p0) and math.isfinite(p1)) else math.nan
    eu_ul = (p0_ul * p1_ul) if (math.isfinite(p0_ul) and math.isfinite(p1_ul)) else math.nan
    r10 = ratio_with_ci(k_00, k_m0 + k_00, k_m1, n_t0)
    r01 = ratio_with_ci(k_00, k_m1 + k_00, k_m0, n_t1)
    return {
        "n_tag0": n_t0, "k_miss1": k_m1, "n_tag1": n_t1, "k_miss0": k_m0, "n_2p": n_2p, "k_00": k_00,
        "p_f0": p0, "p_f0_lo90": p0_lo, "p_f0_hi90": p0_hi, "p_f0_ul90": p0_ul,
        "p_f1": p1, "p_f1_lo90": p1_lo, "p_f1_hi90": p1_hi, "p_f1_ul90": p1_ul,
        "eps_uncorr": eu, "eps_uncorr_ul90": eu_ul,
        "b_ineff_fact": (n_2p * eu) if math.isfinite(eu) else math.nan,
        "b_ineff_fact_ul90": (n_2p * eu_ul) if math.isfinite(eu_ul) else math.nan,
        "p_f1_given_f0": r10["p_num"], "p_f1_given_f0_ul90": r10["p_num_ul90"],
        "p_f0_given_f1": r01["p_num"], "p_f0_given_f1_ul90": r01["p_num_ul90"],
        "rho_01": r10["rho"], "rho_01_lo90": r10["rho_lo90"],
        "rho_01_hi90": r10["rho_hi90"], "rho_01_ul90": r10["rho_ul90"], "rho_10": r01["rho"],
    }


def _eval_diff_profile(f_data: uproot.ReadOnlyDirectory, hname: str) -> list[dict[str, Any]]:
    h = f_data[hname]
    vals = np.asarray(h.values(flow=False), dtype=np.float64)
    edges = np.asarray(h.axis(0).edges(), dtype=np.float64)
    return [{"bin_lo": float(edges[i]), "bin_hi": float(edges[i + 1]), **_eval_tp(*vals[i, :6])} for i in range(vals.shape[0])]


def eval_s227_vetogm_w3_rho01(s227_soa_dir: Path | None) -> dict[str, Any]:
    """2025 `VetoGm W3` `rho_01` strictly outside `Kin-SR_nom` (`|dist_coll|<3564`, `~PASS_KIN_SR_NOM`)."""
    if s227_soa_dir is None or not (s227_soa_dir / "s227_soa_manifest.json").is_file():
        return {"status": "未测量", "reason": "s227_soa_manifest.json absent", "blinding_leaked_data_2526": 0}
    manifest = json.loads((s227_soa_dir / "s227_soa_manifest.json").read_text(encoding="utf-8"))
    if int(manifest.get("blinding_leaked_data", -1)) != 0:
        raise RuntimeError(f"BLINDING ABORT: s227_soa manifest missing/nonzero blinding_leaked_data={manifest.get('blinding_leaked_data')}!")

    specs: dict[str, Any] = {**(manifest.get("streams") or {}), **(manifest.get("samples") or {})}
    spec = specs.get("data_vetogm")
    if not isinstance(spec, Mapping) or int(spec.get("n_rows", 0)) <= 0:
        return {"status": "未测量", "reason": "data_vetogm absent/empty", "blinding_leaked_data_2526": 0}
    if int(spec.get("blinding_leaked_data", 0)) != 0:
        raise RuntimeError(f"BLINDING ABORT: data_vetogm spec reports blinding_leaked_data={spec.get('blinding_leaked_data')}!")
    bname = spec.get("bin_file") or spec.get("file") or spec.get("bin_path")
    bpath = Path(str(bname)) if Path(str(bname)).is_absolute() else (s227_soa_dir / str(bname))
    if not bpath.is_file():
        return {"status": "未测量", "reason": f"missing binary {bpath}", "blinding_leaked_data_2526": 0}

    n_rows, raw_cols = int(spec["n_rows"]), spec.get("columns", {})
    cspec = {str(c["name"]): (int(c["offset"]), str(c["dtype"])) for c in raw_cols} if isinstance(raw_cols, list) else {
        str(k): (int(v["offset"]), str(v["dtype"])) for k, v in raw_cols.items()
    }
    need = ("flags_s227", "dist_coll", "q0_raw", "q1_raw", "x_vn", "y_vn", "pz0_gev", "weight")
    if any(c not in cspec for c in need):
        return {"status": "未测量", "reason": "missing required SoA columns", "blinding_leaked_data_2526": 0}
    opt = tuple(c for c in ("r_max", "r_ift", "theta_mrad") if c in cspec)
    mm = {c: np.memmap(bpath, dtype=np.dtype(cspec[c][1]), mode="r", offset=cspec[c][0], shape=(n_rows,)) for c in (*need, *opt)}

    din_e = np.array([0.0, 10.0, 20.0, 30.0, 50.0, 150.0])
    r_acc, w_acc, w2_acc = np.zeros((5, 4), dtype=np.int64), np.zeros((5, 4)), np.zeros((5, 4))
    blind_bits = (
        S227_FLAG_PASS_KIN_SR_NOM | S227_FLAG_BLIND_L2 | S227_FLAG_BLIND_L3
        | S227_FLAG_BLIND_L4 | S227_FLAG_BLINDED_NOPS23
    )

    for lo in range(0, n_rows, 2_000_000):
        hi = min(n_rows, lo + 2_000_000)
        fl, dc = np.asarray(mm["flags_s227"][lo:hi], dtype=np.uint32), np.asarray(mm["dist_coll"][lo:hi], dtype=np.int32)
        q0, q1 = np.asarray(mm["q0_raw"][lo:hi], dtype=np.float64), np.asarray(mm["q1_raw"][lo:hi], dtype=np.float64)
        xv, yv = np.asarray(mm["x_vn"][lo:hi], dtype=np.float64), np.asarray(mm["y_vn"][lo:hi], dtype=np.float64)
        pz, w = np.asarray(mm["pz0_gev"][lo:hi], dtype=np.float64), np.asarray(mm["weight"][lo:hi], dtype=np.float64)
        m = (
            (np.abs(dc) < 3564) & (dc == 0) & ((fl & S227_FLAG_IS_MC) == 0) & ((fl & S227_FLAG_DEAD_VN_HV) == 0)
            & ((fl & blind_bits) == 0) & ((fl & S227_FLAG_IS_W3_VETOGM_PROMPT) != 0)
            & np.isfinite(q0) & np.isfinite(q1) & np.isfinite(xv) & np.isfinite(yv) & np.isfinite(w) & (w > 0.0)
        )
        if len(opt) == 3:
            in_sr = (
                (pz > 100.0) & (np.asarray(mm["r_max"][lo:hi], dtype=np.float64) < 95.0)
                & (np.asarray(mm["r_ift"][lo:hi], dtype=np.float64) < 95.0)
                & (np.hypot(xv, yv) < 120.0) & (np.asarray(mm["theta_mrad"][lo:hi], dtype=np.float64) < 25.0)
            )
            m &= (~in_sr)
        if not np.any(m):
            continue
        xvs, yvs = xv[m], yv[m]
        din = np.minimum(np.minimum(xvs - VN_CAD[0], VN_CAD[1] - xvs), np.minimum(yvs - VN_CAD[2], VN_CAD[3] - yvs))
        mi = din > 0.0
        if not np.any(mi):
            continue
        din, h0, h1, ws = din[mi], q0[m][mi] >= 30.0, q1[m][mi] >= 30.0, w[m][mi]
        bi = np.clip(np.searchsorted(din_e, din, side="right") - 1, 0, 4)
        for ci, cond in enumerate((np.ones_like(h0), (~h0) & h1, h0 & (~h1), (~h0) & (~h1))):
            if np.any(cond):
                r_acc[:, ci] += np.bincount(bi[cond], minlength=5)
                w_acc[:, ci] += np.bincount(bi[cond], weights=ws[cond], minlength=5)
                w2_acc[:, ci] += np.bincount(bi[cond], weights=ws[cond] ** 2, minlength=5)

    ri, wi, w2i = r_acc[3:].sum(axis=0), w_acc[3:].sum(axis=0), w2_acc[3:].sum(axis=0)
    st_int = _eval_tp(float(ri[0] - ri[1] - ri[3]), float(ri[2]), float(ri[0] - ri[2] - ri[3]), float(ri[1]), float(ri[0] - ri[1] - ri[2] - ri[3]), float(ri[3]))
    by_din = [
        {"din_lo": float(din_e[i]), "din_hi": float(din_e[i + 1]), "n_w3_raw": int(r_acc[i, 0]), "n_w3_weighted": float(w_acc[i, 0]),
         **_eval_tp(float(r_acc[i, 0] - r_acc[i, 1] - r_acc[i, 3]), float(r_acc[i, 2]), float(r_acc[i, 0] - r_acc[i, 2] - r_acc[i, 3]),
                    float(r_acc[i, 1]), float(r_acc[i, 0] - r_acc[i, 1] - r_acc[i, 2] - r_acc[i, 3]), float(r_acc[i, 3]))}
        for i in range(5)
    ]
    return {
        "status": "measured_outside_kin_sr_nom", "blinding_leaked_data_2526": 0,
        "interior_din_gt30_raw_counts": {
            "n_w3_tot": int(ri[0]), "k_miss0": int(ri[1]), "k_miss1": int(ri[2]), "k_00": int(ri[3]),
            "n_w3_weighted": float(wi[0]), "kish_neff_tot": float(wi[0] ** 2 / w2i[0]) if w2i[0] > 0.0 else 0.0,
        },
        "interior_din_gt30_metrics": st_int, "by_din": by_din,
    }


def analyze_bineff_and_rho01(
    f_data: uproot.ReadOnlyDirectory, ineff_t: Mapping[str, np.ndarray], s227_soa_dir: Path | None, out_dir: Path,
) -> dict[str, Any]:
    h_wf = read_hist_vals(f_data, "ineff/h_ineff_wf", flow=False)
    if h_wf.shape != (27, 14):
        raise ValueError(f"Unexpected ineff/h_ineff_wf shape {h_wf.shape}")

    wf_rows: list[dict[str, Any]] = []
    wf_sum: dict[str, Any] = {}
    for si, (sn, sd) in enumerate(INEFF_STAGE_DESC):
        slices = [("all_2224", h_wf[si * 3 : (si + 1) * 3, :].sum(axis=0))] + [(en, h_wf[si * 3 + ei, :]) for ei, en in enumerate(ERA3_NAMES)]
        for elab, v in slices:
            tp = _eval_tp(*v[:6])
            nv, km0, km1, k00 = float(v[6]), float(v[7]), float(v[8]), float(v[9])
            v10 = _eval_tp(max(0.0, nv - km0 - k00), km1, max(0.0, nv - km1 - k00), km0, max(0.0, nv - km0 - km1 - k00), k00)
            ncm, cm0, cm1, cm00 = float(v[10]), float(v[11]), float(v[12]), float(v[13])
            p0c = (cm0 + cm00) / ncm if ncm > 0.0 else math.nan
            p1c = (cm1 + cm00) / ncm if ncm > 0.0 else math.nan
            pbc = cm00 / ncm if ncm > 0.0 else math.nan
            row = {
                "stage": sn, "era": elab, "description": sd, **tp,
                "n_v1011_tag": nv, "k_v1011_miss0": km0, "k_v1011_miss1": km1, "k_v1011_00": k00,
                "v1011_rho_01": v10["rho_01"], "v1011_rho_01_ul90": v10["rho_01_ul90"],
                "n_cm_raw40": ncm, "k_cm_red30_m0": cm0, "k_cm_red30_m1": cm1, "k_cm_red30_00": cm00,
                "p_cm_both": pbc, "rho_cm_red_given_raw": (pbc / (p0c * p1c)) if (math.isfinite(p0c) and math.isfinite(p1c) and p0c * p1c > 0.0) else math.nan,
            }
            wf_rows.append(row)
            if elab == "all_2224":
                wf_sum[sn] = row
            else:
                wf_sum.setdefault(f"{sn}_by_era", {})[elab] = row

    write_tsv(
        out_dir / "bineff_waterfall.tsv",
        ["stage", "era", "description", "n_tag0", "k_miss1", "n_tag1", "k_miss0", "n_2p", "k_00",
         "p_f0", "p_f1", "eps_uncorr", "b_ineff_fact", "b_ineff_fact_ul90",
         "p_f1_given_f0", "p_f0_given_f1", "rho_01", "rho_01_lo90", "rho_01_hi90", "rho_01_ul90",
         "n_v1011_tag", "k_v1011_miss0", "k_v1011_miss1", "k_v1011_00", "v1011_rho_01", "v1011_rho_01_ul90",
         "n_cm_raw40", "k_cm_red30_m0", "k_cm_red30_m1", "k_cm_red30_00", "p_cm_both", "rho_cm_red_given_raw"],
        wf_rows,
    )

    diff_prof = {
        wt: {k: _eval_diff_profile(f_data, f"ineff/h_ineff_{k}_{wt}") for k in ("din", "theta", "pz", "qtag", "sec")}
        for wt in ("W2", "W5", "W7", "W8")
    }

    # CaloNu q_red | q_raw > 40 vs pz (flow=True on X captures <20 GeV & >=4000 GeV!)
    h_cm = read_hist_vals(f_data, "ineff/h_ineff_cm_calonu_pz", flow=True)
    cm_labs = ("<20", "20-50", "50-100", "100-200", "200-400", "400-800", "800-4000", ">=4000")
    cm_pz: dict[str, Any] = {}
    for ei, en in enumerate(ERA3_NAMES):
        y0 = 1 + ei * 4
        bins_e = []
        for bi, bl in enumerate(cm_labs):
            nr, k0, k1, kb = (float(h_cm[bi, y0 + c]) for c in range(4))
            p0, _, _ = clopper_pearson_ci(k0, nr)
            p1, _, _ = clopper_pearson_ci(k1, nr)
            pb, pb_lo, pb_hi = clopper_pearson_ci(kb, nr)
            pf = (p0 * p1) if (math.isfinite(p0) and math.isfinite(p1)) else math.nan
            bins_e.append({
                "pz_bin": bl, "n_raw40": nr, "k_incl_rc0": k0, "k_incl_rc1": k1, "k_both": kb,
                "p_rc0": p0, "p_rc1": p1, "p_fact": pf, "p_both": pb, "p_both_lo90": pb_lo,
                "p_both_hi90": pb_hi, "p_both_ul90": clopper_pearson_ul(kb, nr),
                "rho_cm": (pb / pf) if (math.isfinite(pf) and pf > 0.0) else math.nan,
            })
        agg = {}
        for alab, sl in (("pz_lt_100", slice(0, 3)), ("pz_ge_100", slice(3, 8)), ("all_pz", slice(0, 8))):
            nr, k0, k1, kb = (float(np.sum(h_cm[sl, y0 + c])) for c in range(4))
            p0, p1, pb = (k0 / nr if nr > 0 else math.nan), (k1 / nr if nr > 0 else math.nan), (kb / nr if nr > 0 else math.nan)
            pf = (p0 * p1) if (math.isfinite(p0) and math.isfinite(p1)) else math.nan
            agg[alab] = {
                "n_raw40": nr, "k_incl_rc0": k0, "k_incl_rc1": k1, "k_both": kb,
                "p_rc0": p0, "p_rc1": p1, "p_fact": pf, "p_both": pb, "p_both_ul90": clopper_pearson_ul(kb, nr),
                "rho_cm": (pb / pf) if (math.isfinite(pf) and pf > 0.0) else math.nan,
            }
        cm_pz[en] = {"bins": bins_e, "agg": agg}

    # Extra Calo/IFT audit matching h_ineff_wf W5/W7 exact cuts (d_in_vn>30, no r_vn<120) + r_vn<120 subset
    fl = ineff_t["flags"]
    q0r, q1r, q0d, q1d = ineff_t["q0_raw"], ineff_t["q1_raw"], ineff_t["q0_red"], ineff_t["q1_red"]
    m_qual_wf = (
        (ineff_t["n_layers"] >= 7) & np.isfinite(ineff_t["ndof"]) & (ineff_t["ndof"] >= 9.0)
        & np.isfinite(ineff_t["chi2_ndf"]) & (ineff_t["chi2_ndf"] < 15.0)
        & np.isfinite(ineff_t["r_max"]) & (ineff_t["r_max"] < 95.0)
        & np.isfinite(ineff_t["r_ift"]) & (ineff_t["r_ift"] < 95.0)
    )
    m_w5 = ((fl & IFLAG_PASS_DOWN_FIT) != 0) & m_qual_wf & (ineff_t["d_in_vn"] > 30.0) & (ineff_t["pz0"] > 100.0) & (ineff_t["theta"] < 25.0)
    m_w5_rvn120 = m_w5 & ((fl & IFLAG_PASS_PRD_QUAL) != 0)
    m_sm = m_w5 & ((q0r > 40.0) ^ (q1r > 40.0))
    m_sm_rvn120 = m_w5_rvn120 & ((q0r > 40.0) ^ (q1r > 40.0))
    m_calo = np.isfinite(ineff_t["calo_q"]) & (ineff_t["calo_q"] < 200.0)
    m_ift = (ineff_t["is_in_st0"] == 1) & (ineff_t["n_cl0"] >= 0) & (ineff_t["n_cl0"] <= 15)
    m_cmb = (
        (ineff_t["period_id"] == 4) & ((fl & IFLAG_AUX_OK) != 0) & ((fl & IFLAG_RC0_VALID) != 0)
        & ((fl & IFLAG_RC1_VALID) != 0) & ((fl & IFLAG_PASS_DOWN_FIT) != 0)
        & np.isfinite(q0r) & (q0r > 40.0) & np.isfinite(q1r) & (q1r > 40.0)
        & np.isfinite(q0d) & (q0d < 30.0) & np.isfinite(q1d) & (q1d < 30.0)
    )
    cm_evs = [
        {"run": int(ineff_t["run"][i]), "event_id": int(ineff_t["event_id"][i]), "pz0": float(ineff_t["pz0"][i]),
         "theta_mrad": float(ineff_t["theta"][i]), "d_in_vn": float(ineff_t["d_in_vn"][i]),
         "q0_raw": float(q0r[i]), "q1_raw": float(q1r[i]), "q0_red": float(q0d[i]), "q1_red": float(q1d[i])}
        for i in np.flatnonzero(m_cmb)[:50]
    ]

    return {
        "s227_5p135_decomposition": {
            **S227_BINEFF_REF,
            "calonu_offset_frac_of_5p135": S227_BINEFF_REF["b_ineff_calonu_part_2224"] / S227_BINEFF_REF["b_ineff_qred_2224"],
            "loose_tp_frac_of_5p135": S227_BINEFF_REF["b_ineff_qraw_2224"] / S227_BINEFF_REF["b_ineff_qred_2224"],
            "prd_ref_2224": PRD_REF_B_INEFF, "s227_calonu_qred_meas_ref": S227_CALONU_QRED_MEAS, "int_fig14_ref": INT_FIG14_CALONU_LEAKAGE,
        },
        "waterfall_stages": wf_sum,
        "differential_profiles": diff_prof,
        "calonu_cm_qred_given_qraw40": cm_pz,
        "calonu_cm_both_cand_events_count": int(np.count_nonzero(m_cmb)),
        "calonu_cm_both_cand_events_note": "t_ineff_cand inherits pz0>20 GeV & d_in_vn>0 pre-gate; full-pz counts come from h_ineff_cm_calonu_pz (flow=True).",
        "calonu_cm_both_cand_events_sample": cm_evs,
        "calo_and_ift_purification_audit": {
            "n_w7_single_miss_raw40_exact_wf": int(np.count_nonzero(m_sm)),
            "n_after_calo_lt200": int(np.count_nonzero(m_sm & m_calo)),
            "n_after_ift_inSt0_nCl0_le15": int(np.count_nonzero(m_sm & m_ift)),
            "n_after_calo_and_ift": int(np.count_nonzero(m_sm & m_calo & m_ift)),
            "n_w7_single_miss_raw40_rvn_lt120": int(np.count_nonzero(m_sm_rvn120)),
            "n_after_calo_and_ift_rvn_lt120": int(np.count_nonzero(m_sm_rvn120 & m_calo & m_ift)),
        },
        "vetogm_2025_w3_crosscheck": eval_s227_vetogm_w3_rho01(s227_soa_dir),
    }


# ---------------------------------------------------------------------------
# 7. Publication-Grade 300-DPI Figures (ZERO \text{}, \lor, bare \ge/\le!)
# ---------------------------------------------------------------------------

def _configure_mpl() -> None:
    plt.rcParams.update({
        "font.size": 10.5, "axes.titlesize": 11.5, "axes.labelsize": 10.5,
        "legend.fontsize": 8.8, "xtick.labelsize": 9.2, "ytick.labelsize": 9.2,
        "axes.grid": True, "grid.alpha": 0.25, "savefig.dpi": 300,
    })


def _fmt_g(v: Any) -> str:
    if v is None or not isinstance(v, (int, float)) or math.isnan(float(v)):
        return "N/A"
    return "inf" if math.isinf(float(v)) else f"{float(v):.2g}"


def plot_fig01_prd868_and_ben_ablation(prd: Mapping[str, Any], ben: Mapping[str, Any], out_path: Path) -> None:
    _configure_mpl()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4))

    bar_cuts = [
        ("q_red_lt9p6", "q_red < 9.6\n(s227 L2)"), ("q_raw_lt30", "q_raw < 30"),
        ("q_raw_lt40", "q_raw < 40"), ("Ben_raw40_inBen3827", "Ben raw40\n(3,827)"),
        ("PRD_excl8248", "PRD q_red < 30\n(excl 8248)"),
    ]
    colors = [OI_SKY, OI_BLUE, OI_GREEN, OI_ORANGE, OI_VERMILION]
    x, bot = np.arange(len(bar_cuts)), np.zeros(len(bar_cuts))
    for pi, pn in enumerate(PERIOD5_NAMES):
        vals = np.array([prd["by_cut"][ck][pn] for ck, _ in bar_cuts], dtype=np.float64)
        ax1.bar(x, vals, bottom=bot, width=0.62, color=colors[pi], label=pn, edgecolor="white", linewidth=0.5)
        bot += vals
    ax1.axhline(PRD_REF_ZONE_A, color=OI_BLACK, linestyle="--", linewidth=1.3, label="PRD-2 Ref = 868")
    ymax1 = max(float(np.max(bot)), float(PRD_REF_ZONE_A)) * 1.28
    ax1.set_ylim(0.0, ymax1)
    for xi, tot in zip(x, bot):
        ax1.text(xi, tot + ymax1 * 0.02, f"{int(round(tot))}", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lb for _, lb in bar_cuts])
    ax1.set_ylabel("2022-24 Zone-A Candidate Events")
    ax1.set_title("PRD-2 868 Exact Closure & 625 -> 868 Recovery")
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92)

    rids = ["R0", "R1", "R2", "R3", "R4", "R5", "R6", "R7"]
    raw_r = [float(ben["ablation_8rung"][r]["b_sr_2224"]) for r in rids]
    labs_r = list(rids)
    wp3 = ben.get("wp3_side_by_side", {})
    if wp3.get("status") == "loaded_wp3" and isinstance(wp3.get("b_geom_2224_wp0"), (int, float)) and math.isfinite(float(wp3["b_geom_2224_wp0"])):
        labs_r.append("WP3\nMFIS")
        raw_r.append(float(wp3["b_geom_2224_wp0"]))
    vals_r = [max(v, 1e-7) for v in raw_r]
    xr = np.arange(len(labs_r))
    bcols = [OI_VERMILION if i == 0 else (OI_GREEN if i == len(labs_r) - 1 else OI_BLUE) for i in range(len(labs_r))]
    ax2.bar(xr, vals_r, width=0.62, color=bcols, alpha=0.88, edgecolor=OI_BLACK, linewidth=0.6)
    ax2.set_yscale("log")
    ax2.set_ylim(min(min(vals_r) * 0.25, 1e-6), max(max(vals_r) * 20.0, 0.5))
    ax2.axhline(0.03374, color=OI_VERMILION, linestyle=":", linewidth=1.2, label="Ben INT-6 Tab. 16 = 0.03374")
    for xi, vr, vp in zip(xr, raw_r, vals_r):
        lbl = "0" if vr <= 0.0 else (f"{vr:.2e}" if vr < 1e-3 else f"{vr:.4f}")
        ax2.text(xi, vp * 1.45, lbl, ha="center", va="bottom", fontsize=8.0, rotation=22)
    ax2.set_xticks(xr)
    ax2.set_xticklabels(labs_r)
    ax2.set_ylabel(r"$B_{\mathrm{geom}}$ (2022-24, $p_{z} > 100$ GeV)")
    ax2.set_title("Ben Method A 8-Rung Single-Switch Ablation")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig02_bineff_waterfall_and_rho01(bineff: Mapping[str, Any], out_path: Path) -> None:
    _configure_mpl()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.2, 5.2))
    wf, dec = bineff["waterfall_stages"], bineff["s227_5p135_decomposition"]

    stages_x = ["s227\nq_red", "s227\nq_raw"] + [s for s, _ in INEFF_STAGE_DESC]
    y_vals = [dec["b_ineff_qred_2224"], dec["b_ineff_qraw_2224"]]
    is_ul = [False, False]
    for s, _ in INEFF_STAGE_DESC:
        v = float(wf[s]["b_ineff_fact"])
        ul = float(wf[s]["b_ineff_fact_ul90"])
        if math.isfinite(v) and v > 0.0:
            y_vals.append(max(1e-10, v))
            is_ul.append(False)
        else:
            y_vals.append(max(1e-10, ul) if math.isfinite(ul) else 1e-10)
            is_ul.append(True)
    xw = np.arange(len(stages_x))
    bar_cols = [OI_VERMILION, OI_ORANGE] + [OI_BLUE] * 7 + [OI_GREEN, OI_PURPLE]
    bars = ax1.bar(xw, y_vals, width=0.65, color=bar_cols, alpha=0.88, edgecolor=OI_BLACK, linewidth=0.5)
    for b_patch, ul_flag in zip(bars, is_ul):
        if ul_flag:
            b_patch.set_hatch("///")
            b_patch.set_alpha(0.55)
    ax1.axhline(PRD_REF_B_INEFF, color=OI_BLACK, linestyle="--", linewidth=1.3, label=r"PRD-2 = $2.3 \times 10^{-6}$")
    ax1.set_yscale("log")
    ax1.set_ylim(min(min(y_vals) * 0.15, 1e-8), max(max(y_vals) * 45.0, 2e2))
    for xi, v, ul_flag in zip(xw, y_vals, is_ul):
        ax1.text(xi, v * 1.65, (f"<{v:.1e}" if ul_flag else f"{v:.1e}"), ha="center", va="bottom", fontsize=7.2, rotation=38)
    ax1.set_xticks(xw)
    ax1.set_xticklabels(stages_x, fontsize=8.0)
    ax1.set_ylabel(r"Factorized $B_{\mathrm{ineff}}$ (2022-24 Events)")
    ax1.set_title(r"$B_{\mathrm{ineff}}$ Waterfall (5.135 -> $2.3 \times 10^{-6}$)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    pw2, pw7 = bineff["differential_profiles"]["W2"]["din"], bineff["differential_profiles"]["W7"]["din"]
    xc = np.array([0.5 * (b["bin_lo"] + b["bin_hi"]) for b in pw2])
    p0_2 = np.array([max(b["p_f0"], 1e-10) if math.isfinite(b["p_f0"]) else np.nan for b in pw2])
    p1_2 = np.array([max(b["p_f1"], 1e-10) if math.isfinite(b["p_f1"]) else np.nan for b in pw2])
    p0_7 = np.array([max(b["p_f0"] if b["p_f0"] > 0 else b["p_f0_ul90"], 1e-10) if math.isfinite(b["p_f0"]) else np.nan for b in pw7])
    p1_7 = np.array([max(b["p_f1"] if b["p_f1"] > 0 else b["p_f1_ul90"], 1e-10) if math.isfinite(b["p_f1"]) else np.nan for b in pw7])
    ax2.plot(xc, p0_2, "o-", color=OI_BLUE, label="W2 loose P(F0)")
    ax2.plot(xc, p1_2, "s--", color=OI_SKY, label="W2 loose P(F1)")
    ax2.plot(xc, p0_7, "^-", color=OI_VERMILION, label="W7 PRD raw40 P(F0)")
    ax2.plot(xc, p1_7, "v--", color=OI_ORANGE, label="W7 PRD raw40 P(F1)")
    ax2.axvline(30.0, color=OI_BLACK, linestyle=":", linewidth=1.1, label="d_in_vn = 30 mm")
    ax2.set_yscale("log")
    fy = np.concatenate([p0_2, p1_2, p0_7, p1_7])
    fy = fy[np.isfinite(fy) & (fy > 0)]
    ax2.set_ylim(max(float(np.min(fy)) * 0.2, 1e-10) if fy.size else 1e-9, min(float(np.max(fy)) * 12.0, 5.0) if fy.size else 1.0)
    ax2.set_xlabel(r"$d_{\mathrm{in,VN}}$ [mm] (Inward CAD Margin)")
    ax2.set_ylabel("Single-Plane Inefficiency P(F)")
    ax2.set_title("Edge Bypass vs Interior Inefficiency")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

    rw2 = np.array([b["rho_01"] if (math.isfinite(b["rho_01"]) and b["rho_01"] > 0) else np.nan for b in pw2])
    rlo = np.array([b["rho_01_lo90"] if math.isfinite(b["rho_01_lo90"]) else np.nan for b in pw2])
    rhi = np.array([b["rho_01_hi90"] if math.isfinite(b["rho_01_hi90"]) else np.nan for b in pw2])
    mr = np.isfinite(rw2) & np.isfinite(rlo) & np.isfinite(rhi)
    if np.any(mr):
        ax3.errorbar(xc[mr], rw2[mr], yerr=[np.clip(rw2[mr] - rlo[mr], 0.0, None), np.clip(rhi[mr] - rw2[mr], 0.0, None)],
                     fmt="o-", color=OI_BLUE, capsize=3, label="W2 inclusive rho_01 (90% CI)")
    vgm = bineff["vetogm_2025_w3_crosscheck"]
    vgr = np.array([], dtype=np.float64)
    if vgm.get("status") == "measured_outside_kin_sr_nom" and vgm.get("by_din"):
        vgx = np.array([0.5 * (b["din_lo"] + b["din_hi"]) for b in vgm["by_din"]])
        vgr = np.array([b["rho_01"] if (math.isfinite(b["rho_01"]) and b["rho_01"] > 0) else np.nan for b in vgm["by_din"]])
        if np.any(np.isfinite(vgr)):
            ax3.plot(vgx[np.isfinite(vgr)], vgr[np.isfinite(vgr)], "D--", color=OI_VERMILION, label="2025 VetoGm W3 rho_01")
    ax3.axhline(1.0, color=OI_BLACK, linestyle="--", linewidth=1.2, label="Independent (rho_01 = 1)")
    ax3.axvline(30.0, color=OI_BLACK, linestyle=":", linewidth=1.1)
    ax3.set_yscale("log")
    rv_all = np.concatenate([rw2, rlo, rhi, vgr])
    rv = rv_all[np.isfinite(rv_all) & (rv_all > 0)]
    ax3.set_ylim(max(min(float(np.min(rv)) * 0.25, 0.2) if rv.size else 0.1, 1e-2), max(float(np.max(rv)) * 20.0, 1e5) if rv.size else 1e5)
    ax3.set_xlabel(r"$d_{\mathrm{in,VN}}$ [mm]")
    ax3.set_ylabel(r"Conditional Correlation $\rho_{01} = P(F_{1}|F_{0})/P(F_{1})$")
    ax3.set_title(r"Conditional $\rho_{01}$ & 3rd-Plane Cross-Checks")
    vgm_txt = (
        f"2025 VetoGm W3 (d>30): rho_01={_fmt_g(vgm['interior_din_gt30_metrics']['rho_01'])} (UL90 {_fmt_g(vgm['interior_din_gt30_metrics']['rho_01_ul90'])})"
        if vgm.get("status") == "measured_outside_kin_sr_nom" else "2025 VetoGm W3: pending s227_soa"
    )
    ax3.text(0.03, 0.04, f"W5 Veto10/11 MIP-tag: rho_01={_fmt_g(wf['W5']['v1011_rho_01'])} (UL90 {_fmt_g(wf['W5']['v1011_rho_01_ul90'])})\n{vgm_txt}",
             transform=ax3.transAxes, fontsize=8.0, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=OI_BLACK, alpha=0.9))
    ax3.legend(loc="upper right", frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig03_calonu_qred_vs_qraw(f_data: uproot.ReadOnlyDirectory, bineff: Mapping[str, Any], out_path: Path) -> None:
    _configure_mpl()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4))

    cn = bineff["calonu_cm_qred_given_qraw40"]["24cn"]["bins"]
    xi = np.arange(len(cn))
    p0 = np.array([b["p_rc0"] if (math.isfinite(b["p_rc0"]) and b["p_rc0"] > 0) else np.nan for b in cn])
    p1 = np.array([b["p_rc1"] if (math.isfinite(b["p_rc1"]) and b["p_rc1"] > 0) else np.nan for b in cn])
    pf = np.array([b["p_fact"] if (math.isfinite(b["p_fact"]) and b["p_fact"] > 0) else np.nan for b in cn])
    pb = np.array([b["p_both"] if (math.isfinite(b["p_both"]) and b["p_both"] > 0) else np.nan for b in cn])
    pul = np.array([b["p_both_ul90"] if (math.isfinite(b["p_both_ul90"]) and b["p_both_ul90"] > 0) else np.nan for b in cn])

    ax1.plot(xi, p0, "o-", color=OI_BLUE, label="P(q0_red < 30 | raw > 40)")
    ax1.plot(xi, p1, "s--", color=OI_SKY, label="P(q1_red < 30 | raw > 40)")
    ax1.plot(xi, pf, "^-", color=OI_GREEN, label="Factorized P0 * P1")
    if np.any(np.isfinite(pb)):
        ax1.plot(xi[np.isfinite(pb)], pb[np.isfinite(pb)], "D-", color=OI_VERMILION, markersize=6.5, label="Direct Joint P(both < 30)")
    m_ul = (~np.isfinite(pb)) & np.isfinite(pul)
    if np.any(m_ul):
        ax1.plot(xi[m_ul], pul[m_ul], "v", color=OI_ORANGE, markersize=6.0, label="Joint 90% UL (k = 0)")
    ax1.axhline(INT_FIG14_CALONU_LEAKAGE, color=OI_VERMILION, linestyle=":", linewidth=1.3, label=r"INT Fig. 14 = $3.55 \times 10^{-8}$")
    ax1.axhline(S227_CALONU_QRED_MEAS, color=OI_GREEN, linestyle="-.", linewidth=1.3, label=r"s227 factorized = $1.44 \times 10^{-12}$")
    ax1.axvline(2.5, color=OI_BLACK, linestyle="--", linewidth=1.0)
    ax1.set_yscale("log")
    ax1.set_ylim(1e-14, 5e-1)
    ax1.set_xticks(xi)
    ax1.set_xticklabels([b["pz_bin"] for b in cn], rotation=25)
    ax1.set_xlabel(r"$p_{z}$ Bin [GeV] (2024 CaloNu, $Q_{\mathrm{raw}} > 40$ pC Both Layers)")
    ax1.set_ylabel(r"Reduced-Charge Failure Probability ($Q_{\mathrm{red}} < 30$ pC)")
    ax1.set_title("CaloNu Common-Mode q_red | q_raw > 40 vs p_z")
    ax1.legend(loc="lower left", fontsize=8.0, frameon=True, framealpha=0.92)

    h_tag = f_data["ineff/h_ineff_xy_tag_W2"]
    v_tag = np.asarray(h_tag.values(flow=False), dtype=np.float64)
    v_miss = read_hist_vals(f_data, "ineff/h_ineff_xy_miss_W2", flow=False)
    xe, ye = np.asarray(h_tag.axis(0).edges()), np.asarray(h_tag.axis(1).edges())
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(v_tag > 0.0, v_miss / v_tag, np.nan)
        log10_rate = np.where(np.isfinite(rate) & (rate > 0.0), np.log10(rate), np.nan)
    im = ax2.pcolormesh(xe, ye, log10_rate.T, cmap="viridis", vmin=-6.5, vmax=0.0, shading="flat")
    fig.colorbar(im, ax=ax2, label=r"$\log_{10}(\mathrm{Miss\ Rate})$ at W2")
    xL, xR, yB, yT = VN_CAD
    ax2.plot([xL, xR, xR, xL, xL], [yB, yB, yT, yT, yB], color=OI_VERMILION, linewidth=1.8, label="VetoNu CAD Edge")
    ax2.plot([xL + 30, xR - 30, xR - 30, xL + 30, xL + 30], [yB + 30, yB + 30, yT - 30, yT - 30, yB + 30],
             color="white", linestyle="--", linewidth=1.5, label="d_in_vn = 30 mm")
    ax2.set_xlim(-150.0, 170.0)
    ax2.set_ylim(-200.0, 160.0)
    ax2.set_xlabel(r"$x_{\mathrm{VN}}$ [mm]")
    ax2.set_ylabel(r"$y_{\mathrm{VN}}$ [mm]")
    ax2.set_title("2D VetoNu Single-Plane Inefficiency Map (W2)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.88)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 8. CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 228 WP2: P0 Ben/PRD 868 Closure & B_ineff Waterfall")
    ap.add_argument("--data2224-root", type=Path, default=Path("/tmp/xcheng_s228_cache/s228_data2224_merged.root"))
    ap.add_argument("--mc-root", type=Path, default=Path("/tmp/xcheng_s228_cache/s228_mc_merged.root"))
    ap.add_argument("--g4-root", type=Path, default=Path("/tmp/xcheng_s228_cache/s228_g4_kernels.root"))
    ap.add_argument("--s227-soa-dir", type=Path, default=Path("/tmp/xcheng_s228_cache/s227_soa"))
    ap.add_argument("--wp3-summary", type=Path, default=Path("workbook/stage228_study/p1_epsreco_vr/summary.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("workbook/stage228_study/p0_ben_ineff"))
    return ap.parse_args()


def main() -> int:
    t0 = time.perf_counter()
    args = parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for lb, p in (("data2224-root", args.data2224_root), ("mc-root", args.mc_root), ("g4-root", args.g4_root)):
        if not p.is_file():
            raise FileNotFoundError(f"Required input --{lb} not found: {p}")

    wp3 = json.loads(args.wp3_summary.read_text(encoding="utf-8")) if (args.wp3_summary and args.wp3_summary.is_file()) else None
    ineff_cols = [
        "run", "event_id", "period_id", "x_vn", "y_vn", "d_in_vn", "r_max", "r_ift",
        "theta", "pz0", "charge", "q0_raw", "q1_raw", "q0_red", "q1_red",
        "v10_q", "v11_q", "v20_q", "v21_q", "tim_q", "ps0_q", "ps1_q", "calo_q",
        "n_layers", "ndof", "chi2_ndf", "dist_coll", "flags", "is_in_st0", "n_cl0",
    ]
    with uproot.open(args.data2224_root) as f_data, uproot.open(args.mc_root) as f_mc, uproot.open(args.g4_root) as f_g4:
        ledger = f_data["t_ben_prd_ledger"].arrays(library="np")
        ineff_t = f_data["t_ineff_cand"].arrays(ineff_cols, library="np")
        blinding_audit = assert_data2224_blinding(ledger, ineff_t)

        prd_res = analyze_prd868_cutflow(f_data, ledger, out_dir)
        kernels = load_g4_kernels(f_g4)
        genie = load_genie_cr_templates(f_mc)
        ben_res = run_ben_and_ablation(f_data, genie, kernels, ledger, wp3, out_dir)
        ortho_res = analyze_orthogonality_and_overlap(ledger, genie, kernels, out_dir)
        bineff_res = analyze_bineff_and_rho01(f_data, ineff_t, args.s227_soa_dir, out_dir)

        plot_fig01_prd868_and_ben_ablation(prd_res, ben_res, out_dir / "fig01_prd868_and_ben_ablation.png")
        plot_fig02_bineff_waterfall_and_rho01(bineff_res, out_dir / "fig02_bineff_waterfall_and_rho01.png")
        plot_fig03_calonu_qred_vs_qraw(f_data, bineff_res, out_dir / "fig03_calonu_qred_vs_qraw.png")

    wall_s = time.perf_counter() - t0
    summary = {
        "tool": "s228_p0_ben_and_ineff", "schema_version": SCHEMA_VERSION,
        "blinding_leaked_data_2526": 0, "blinding_audit_2224": blinding_audit,
        "inputs": {
            "data2224_root": str(args.data2224_root), "mc_root": str(args.mc_root), "g4_root": str(args.g4_root),
            "s227_soa_dir": str(args.s227_soa_dir) if args.s227_soa_dir else None,
            "wp3_summary": str(args.wp3_summary) if wp3 is not None else "pending_wp3",
        },
        "lumi_2224_exact_fb": ERA3_LUMI_EXACT_FB, "lumi_2224_ben_fb": ERA3_LUMI_BEN_FB,
        "prd868_closure": prd_res, "ben_geobkgsim_and_ablation": ben_res,
        "orthogonality_and_overlap": ortho_res, "bineff_and_rho01": bineff_res, "wall_sec": wall_s,
    }
    (out_dir / "summary.json").write_text(json.dumps(sanitize_json(summary), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[s228_p0_ben_and_ineff] OK wall={wall_s:.2f}s | PRD={prd_res['prd_excl8248_measured']} "
        f"(delta={prd_res['delta_vs_868']:+d}) | Ben R0={ben_res['ablation_8rung']['R0']['b_sr_2224']:.5f} "
        f"-> R7={ben_res['ablation_8rung']['R7']['b_sr_2224']:.5f} | "
        f"W7 B_ineff={bineff_res['waterfall_stages']['W7']['b_ineff_fact']:.3e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
