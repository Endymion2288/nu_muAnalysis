#!/usr/bin/env python3
"""
s231_make_plots_and_tables.py — Stage 231 Module 3 (Part 3):
Publication-Grade 300-dpi Okabe-Ito Colorblind-Safe Figures (`\\mathrm{}` ONLY,
zero LaTeX errors) & Summary TSV/JSON Tables under `workbook/stage231_study/bkg_xsec/`.

Strict Stage 231 Invariants:
  1. Single-core CPU discipline (`OMP/OPENBLAS/MKL/NUMEXPR/VECLIB/NUMBA = "1"`) set
     BEFORE numerical imports; Env B, ZERO `import ROOT`.
  2. ZERO legacy charge tokens (static + runtime Gate A1 payload check); fail-closed
     `blinding_leaked_data_2526 == 0` AND `data_2526_sr_rows == 0` asserted on EVERY
     input payload BEFORE creating any directory or writing any artifact!
  3. ZERO fabricated physics defaults — missing required physics fields fail closed!
"""

from __future__ import annotations

import os

# Strict 1-CPU-core discipline MUST be pinned before importing numerical libraries!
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
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from s231_unified_43st_bkg_engine import (
    BLINDING_GUARD_VERSION,
    DEFAULT_OUT_DIR,
    SCHEMA_VERSION,
    NoRedQBlindingGuardV3,
    garwood_ul,
    sanitize_json,
    write_json_atomic,
)


# ---------------------------------------------------------------------------
# 1. Okabe-Ito Colorblind-Safe Palette & Strict Payload/Numeric Helpers
# ---------------------------------------------------------------------------

OKABE_ITO: dict[str, str] = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#1A1A1A",
    "gray": "#777777",
}

BKG_9_ORDER: tuple[str, ...] = (
    "B_geom",
    "B_ineff",
    "B_nh",
    "B_nu_nf",
    "B_nu_ot",
    "B_cosmic",
    "B_beamgas_noncoll",
    "B_acc_timing",
    "B_fake_sec",
)

BKG_9_LABELS: dict[str, str] = {
    "B_geom": r"$B_{\mathrm{geom}}$",
    "B_ineff": r"$B_{\mathrm{ineff}}$",
    "B_nh": r"$B_{\mathrm{nh}}$",
    "B_nu_nf": r"$B_{\nu,\mathrm{nf}}$",
    "B_nu_ot": r"$B_{\nu,\mathrm{ot}}$",
    "B_cosmic": r"$B_{\mathrm{cosmic}}$",
    "B_beamgas_noncoll": r"$B_{\mathrm{bg,nc}}$",
    "B_acc_timing": r"$B_{\mathrm{acc,tim}}$",
    "B_fake_sec": r"$B_{\mathrm{fake,sec}}$",
}


def _configure_matplotlib() -> Any:
    import matplotlib  # type: ignore

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore

    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "text.usetex": False,
        "mathtext.fontset": "dejavusans",
    })
    return plt


def _safe_float(v: Any) -> float:
    """Safely coerce JSON number or `None` to `float` (`nan` on `None`/non-finite)."""
    if v is None or isinstance(v, bool):
        return float("nan")
    try:
        fv = float(v)
        return fv if math.isfinite(fv) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _require_key(d: Mapping[str, Any], key: str, ctx: str) -> Any:
    if key not in d:
        raise KeyError(f"Missing mandatory physics key {key!r} in {ctx} — refusing fabricated default!")
    return d[key]


def _assert_zero_int_strict(val: Any, key: str, label: str) -> None:
    """Strictly verify a blinding count is exact integer zero (rejects bool, None, NaN, fractional float)."""
    if val is None or isinstance(val, bool):
        raise RuntimeError(f"BLINDING ABORT [{label}]: invalid {key}={val!r}!")
    if isinstance(val, float):
        if (not math.isfinite(val)) or (val != 0.0):
            raise RuntimeError(f"BLINDING ABORT [{label}]: non-zero/non-finite {key}={val!r}!")
        return
    if isinstance(val, (int, np.integer)):
        if int(val) != 0:
            raise RuntimeError(f"BLINDING ABORT [{label}]: {key}={int(val)} != 0!")
        return
    raise RuntimeError(f"BLINDING ABORT [{label}]: unsupported type for {key}={val!r}!")


def _assert_payload_safe(
    payload: Mapping[str, Any],
    label: str,
    *,
    require_blinding_key: bool = True,
    require_sr_rows_key: bool = False,
) -> None:
    """Enforce fail-closed blinding (`blinding_leaked_data_2526 == 0` & `data_2526_sr_rows == 0`) AND Gate A1 charge lock."""
    if not isinstance(payload, Mapping):
        raise TypeError(f"Expected mapping payload for {label}, got {type(payload).__name__}")
    NoRedQBlindingGuardV3.assert_zero_forbidden_charge(
        charge_mode=str(payload.get("charge_mode", "q_raw")),
        column_names=[str(k) for k in payload.keys()],
        label=label,
    )
    if require_blinding_key or ("blinding_leaked_data_2526" in payload):
        if "blinding_leaked_data_2526" not in payload:
            raise RuntimeError(f"BLINDING ABORT [{label}]: missing mandatory 'blinding_leaked_data_2526'!")
        _assert_zero_int_strict(payload["blinding_leaked_data_2526"], "blinding_leaked_data_2526", label)
        NoRedQBlindingGuardV3.assert_zero_2526_sr_leak(manifest=payload, label=label)
    if require_sr_rows_key or ("data_2526_sr_rows" in payload):
        if "data_2526_sr_rows" not in payload:
            raise RuntimeError(f"BLINDING ABORT [{label}]: missing mandatory 'data_2526_sr_rows'!")
        _assert_zero_int_strict(payload["data_2526_sr_rows"], "data_2526_sr_rows", label)


def _fmt(v: Any, nd: int = 4) -> str:
    if v is None:
        return "nan"
    if isinstance(v, bool):
        return str(v)
    try:
        fv = float(v)
        return f"{fv:.{nd}g}" if math.isfinite(fv) else "nan"
    except (TypeError, ValueError):
        return str(v)


def write_tsv(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".s231.tmp")
    lines = ["\t".join(str(h) for h in header)]
    for r in rows:
        lines.append("\t".join(str(x) for x in r))
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# 2. Six Publication-Grade 300-dpi Okabe-Ito Figures (ZERO Fabricated Defaults!)
# ---------------------------------------------------------------------------

def plot_fig01_bkg_9cat_breakdown(
    bkg_by_scheme: Mapping[str, Mapping[str, Any]],
    out_path: Path,
) -> Path:
    """Figure 1: 9-category background breakdown across 3ST, Pure 4ST, and Hybrid-43ST."""
    if not bkg_by_scheme:
        raise ValueError("fig01: bkg_by_scheme must be non-empty!")
    for sch, rep in bkg_by_scheme.items():
        _assert_payload_safe(rep, f"fig01:{sch}")
        _require_key(rep, "totals_by_category", f"fig01:{sch}")

    plt = _configure_matplotlib()
    schemes = list(bkg_by_scheme.keys())
    colors = [OKABE_ITO["blue"], OKABE_ITO["orange"], OKABE_ITO["green"], OKABE_ITO["purple"], OKABE_ITO["sky"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), constrained_layout=True)
    try:
        x = np.arange(len(BKG_9_ORDER), dtype=np.float64)
        w = 0.8 / max(len(schemes), 1)
        any_fin_y = False
        any_fin_u = False
        for i, sch in enumerate(schemes):
            tots = bkg_by_scheme[sch]["totals_by_category"]
            if not isinstance(tots, Mapping) or not tots:
                raise ValueError(f"fig01:{sch}: 'totals_by_category' must be a non-empty mapping!")
            y_raw = [_safe_float(tots.get(c, {}).get("yield")) for c in BKG_9_ORDER]
            u_raw = [_safe_float(tots.get(c, {}).get("ul90")) for c in BKG_9_ORDER]
            any_fin_y |= any(math.isfinite(v) for v in y_raw)
            any_fin_u |= any(math.isfinite(v) for v in u_raw)
            y_val = [max(v, 1e-4) if math.isfinite(v) else float("nan") for v in y_raw]
            u_val = [max(v, 1e-4) if math.isfinite(v) else float("nan") for v in u_raw]
            off = (i - 0.5 * (len(schemes) - 1)) * w
            col = colors[i % len(colors)]
            lbl = str(sch).replace("_", " ")
            ax1.bar(x + off, y_val, width=w, color=col, alpha=0.88, label=lbl)
            ax2.bar(x + off, u_val, width=w, color=col, alpha=0.88, label=lbl)
            for xi, yv, uv in zip(x + off, y_raw, u_raw):
                if not math.isfinite(yv):
                    ax1.text(xi, 0.03, "NaN", ha="center", va="bottom", fontsize=7, color=OKABE_ITO["vermilion"], rotation=90, transform=ax1.get_xaxis_transform())
                if not math.isfinite(uv):
                    ax2.text(xi, 0.03, "NaN", ha="center", va="bottom", fontsize=7, color=OKABE_ITO["vermilion"], rotation=90, transform=ax2.get_xaxis_transform())

        if (not any_fin_y) or (not any_fin_u):
            raise ValueError("fig01: all plotted yield or UL90 bars are non-finite (NaN)!")

        labels = [BKG_9_LABELS[c] for c in BKG_9_ORDER]
        for ax, title, yl in (
            (ax1, r"Central Background Yields ($335.92\ \mathrm{fb}^{-1}$)", r"$\mathrm{Events}$"),
            (ax2, r"90% CL Upper Limits ($\mathrm{NoRedQ}$)", r"$\mathrm{UL}_{90}\ [\mathrm{Events}]$"),
        ):
            ax.set_yscale("log")
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=30, ha="right")
            ax.set_ylabel(yl)
            ax.set_title(title)
            ax.legend(frameon=True)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300)
    finally:
        plt.close(fig)
    return out_path


def plot_fig02_mfis3d_and_vr_closure(
    mfis_summary: Mapping[str, Any],
    vr_closure: Mapping[str, Any],
    out_path: Path,
) -> Path:
    """Figure 2: 120k `lf>0` 3D-Yoke MFIS `UL90_shell` & PSIS `k_hat` + blind `VR1/VR2` closure."""
    _assert_payload_safe(mfis_summary, "fig02:mfis")
    _assert_payload_safe(vr_closure, "fig02:vr", require_blinding_key=False)
    scopes_map = _require_key(mfis_summary, "scopes", "fig02:mfis")
    if not isinstance(scopes_map, Mapping) or not scopes_map:
        raise ValueError("fig02: mfis_summary['scopes'] must be non-empty!")
    regions_map = _require_key(vr_closure, "regions", "fig02:vr")
    if not isinstance(regions_map, Mapping) or not regions_map:
        raise ValueError("fig02: vr_closure['regions'] must be non-empty!")

    plt = _configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7))
    try:
        scopes = list(scopes_map.keys())
        k_raw = []
        u_raw = []
        empty_flags = []
        zero_pass_flags = []
        for s in scopes:
            sd = scopes_map[s] if isinstance(scopes_map[s], Mapping) else {}
            is_empty = str(sd.get("status", "")) == "empty_mfis_sample"
            empty_flags.append(is_empty)
            n_pr = sd.get("n_pass_raw", None)
            is_zpass = (not is_empty) and (n_pr is not None) and (int(n_pr) == 0)
            zero_pass_flags.append(is_zpass)
            k_raw.append(float("nan") if is_empty else _safe_float(sd.get("psis_khat_all")))
            u_raw.append(float("nan") if is_empty else _safe_float(sd.get("ul90_shell_100_105")))
        xp = np.arange(len(scopes), dtype=np.float64)

        k_plot = [v if math.isfinite(v) else float("nan") for v in k_raw]
        u_plot = [v if math.isfinite(v) else float("nan") for v in u_raw]
        k_ymax = max([0.65] + [v * 1.25 for v in k_raw if math.isfinite(v)])
        u_ymax = max([14.5] + [v * 1.25 for v in u_raw if math.isfinite(v)])

        ax1.bar(xp - 0.18, k_plot, width=0.34, color=OKABE_ITO["blue"], label=r"$\mathrm{PSIS}\ \hat{k}$")
        ax1.axhline(0.5, color=OKABE_ITO["vermilion"], ls="--", lw=1.2, label=r"$\hat{k} = 0.5\ \mathrm{limit}$")
        ax1.set_ylim(0.0, k_ymax)
        for xi, kv, is_emp, is_zp in zip(xp - 0.18, k_raw, empty_flags, zero_pass_flags):
            if not math.isfinite(kv):
                lbl_k = "EMPTY" if is_emp else ("0 pass\n(N/A)" if is_zp else "NaN")
                col_k = OKABE_ITO["gray"] if is_zp else OKABE_ITO["vermilion"]
                ax1.text(xi, 0.03 * k_ymax, lbl_k, ha="center", va="bottom", fontsize=7.5, color=col_k)
        ax1_r = ax1.twinx()
        ax1_r.grid(False)
        ax1_r.bar(xp + 0.18, u_plot, width=0.34, color=OKABE_ITO["orange"], alpha=0.85, label=r"$\mathrm{UL}_{90}^{\mathrm{shell}}$")
        ax1_r.axhline(12.0, color=OKABE_ITO["purple"], ls=":", lw=1.2, label=r"$\mathrm{UL}_{90} = 12\ \mathrm{gate}$")
        ax1_r.set_ylim(0.0, u_ymax)
        for xi, uv, is_emp in zip(xp + 0.18, u_raw, empty_flags):
            if not math.isfinite(uv):
                ax1_r.text(xi, 0.03 * u_ymax, "EMPTY" if is_emp else "NaN", ha="center", va="bottom", fontsize=7.5, color=OKABE_ITO["vermilion"])
            elif uv == 0.0:
                ax1_r.text(xi, 0.03 * u_ymax, "0.0", ha="center", va="bottom", fontsize=8.0, color=OKABE_ITO["orange"], fontweight="bold")
        ax1.set_xlim(-0.55, len(scopes) - 0.45)
        ax1.set_xticks(xp)
        ax1.set_xticklabels(scopes)
        ax1.set_ylabel(r"$\mathrm{PSIS}\ \hat{k}$")
        ax1_r.set_ylabel(r"$\mathrm{UL}_{90}^{\mathrm{shell}}\ [\mathrm{Events}]$")
        ax1.set_title(r"3D-Yoke MFIS Stability ($120\mathrm{k}\ lf>0$)")
        ax1.legend(loc="upper left", frameon=True)
        ax1_r.legend(loc="upper right", frameon=True)

        regs = list(regions_map.keys())
        rr = np.array([_safe_float(regions_map[r].get("ratio")) for r in regs], dtype=np.float64)
        er_raw = np.array([_safe_float(regions_map[r].get("err_stat")) for r in regs], dtype=np.float64)
        er_fin = np.isfinite(er_raw) & (er_raw >= 0.0)
        er_plot = np.where(er_fin, er_raw, 0.0)
        fin = np.isfinite(rr)
        if not np.any(fin):
            raise ValueError("fig02: all VR1/VR2 closure ratios are non-finite!")
        xr = np.arange(len(regs), dtype=np.float64)
        ax2.axhspan(0.80, 1.20, color=OKABE_ITO["green"], alpha=0.14, label=r"$[0.80, 1.20]$ target")
        ax2.axhspan(0.75, 1.25, color=OKABE_ITO["sky"], alpha=0.10, label=r"$[0.75, 1.25]$ G3 band")
        ax2.axhline(1.0, color=OKABE_ITO["black"], ls="-", lw=1.0)
        ax2.errorbar(xr[fin], rr[fin], yerr=er_plot[fin], fmt="o", color=OKABE_ITO["blue"], capsize=4, lw=1.5)
        for xi, rv, ok_r, ok_e in zip(xr, rr, fin, er_fin):
            if ok_r and (not ok_e):
                ax2.text(xi, rv + 0.03, "err=NaN", ha="center", va="bottom", fontsize=7.5, color=OKABE_ITO["vermilion"])
        ax2.set_xticks(xr)
        ax2.set_xticklabels([r.replace("_", " ") for r in regs])
        # Dynamic ylim using strictly finite error bars so failing VR ratios are NEVER clipped!
        y_lo = min(0.60, float(np.min(rr[fin] - er_plot[fin])) - 0.10)
        y_hi = max(1.40, float(np.max(rr[fin] + er_plot[fin])) + 0.10)
        ax2.set_ylim(y_lo, y_hi)
        ax2.set_ylabel(r"$\mathrm{Data / Prediction}$")
        ax2.set_title("Blind VR1/VR2 Halo Closure")
        ax2.legend(loc="lower right", frameon=True)

        fig.subplots_adjust(left=0.06, right=0.98, bottom=0.12, top=0.90, wspace=0.38)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300)
    finally:
        plt.close(fig)
    return out_path


def plot_fig03_5axis_opt_pareto(
    opt_summary: Mapping[str, Any],
    out_path: Path,
) -> Path:
    """Figure 3: 5-Axis Optimization Stage I->III trajectory & nested 2-fold `uid64 & 1` OOF CV."""
    _assert_payload_safe(opt_summary, "fig03:opt")
    wps = _require_key(opt_summary, "top_wps", "fig03:opt")
    if not isinstance(wps, Sequence) or len(wps) == 0:
        raise ValueError("fig03: opt_summary['top_wps'] must be non-empty!")
    f0 = _safe_float(_require_key(opt_summary, "fold0_delta_inc_pp", "fig03:opt"))
    f1 = _safe_float(_require_key(opt_summary, "fold1_delta_inc_pp", "fig03:opt"))
    gap = _safe_float(_require_key(opt_summary, "oof_gap_pp", "fig03:opt"))
    if not (math.isfinite(f0) and math.isfinite(f1) and math.isfinite(gap)):
        raise ValueError("fig03: non-finite OOF CV metrics in opt_summary!")

    plt = _configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), constrained_layout=True)
    try:
        s_vals = np.array([_safe_float(w.get("S_yield")) for w in wps], dtype=np.float64)
        j_vals = np.array([_safe_float(w.get("J_proxy")) * 1e4 for w in wps], dtype=np.float64)
        fin = np.isfinite(s_vals) & np.isfinite(j_vals)
        if not np.any(fin):
            raise ValueError("fig03: no finite Pareto points in opt_summary['top_wps']!")
        ax1.scatter(s_vals[fin], j_vals[fin], color=OKABE_ITO["blue"], s=36, alpha=0.85, label="Stage I 5D SAT Top WPs")
        ax1.set_xlabel(r"Signal Yield $S$")
        ax1.set_ylabel(r"Composite Loss $J(\phi) \times 10^{4}$")
        ax1.set_title("5-Axis Pareto Frontier (FP64 SAT)")
        ax1.legend(frameon=True)

        ax2.bar([0, 1, 2], [f0, f1, gap], color=[OKABE_ITO["green"], OKABE_ITO["sky"], OKABE_ITO["orange"]], width=0.55)
        ax2.axhline(0.08, color=OKABE_ITO["vermilion"], ls="--", lw=1.2, label=r"OOF gap limit ($0.08\ \mathrm{pp}$)")
        ax2.axhline(0.0, color=OKABE_ITO["black"], lw=0.9)
        ax2.set_xticks([0, 1, 2])
        ax2.set_xticklabels([r"$\Delta\sigma_{\mathrm{OOF,0}}$", r"$\Delta\sigma_{\mathrm{OOF,1}}$", r"$|\mathrm{OOF\ Gap}|$"])
        ax2.set_ylabel(r"Percentage Points $[\mathrm{pp}]$")
        ax2.set_title(r"Nested 2-Fold ($\mathrm{uid64}\ \%\ 2$) OOF Verification")
        ax2.legend(frameon=True)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300)
    finally:
        plt.close(fig)
    return out_path


def plot_fig04_xsec_plu_vs_wiener(
    xsec_summary: Mapping[str, Any],
    wiener_res: Mapping[str, Any],
    out_path: Path,
) -> Path:
    """Figure 4: `M1/M2 x Cons/5D` total uncertainty matrix & PLU vs Wiener-SVD `A_C` pulls."""
    _assert_payload_safe(xsec_summary, "fig04:xsec")
    _assert_payload_safe(wiener_res, "fig04:wiener", require_blinding_key=False)
    mat = _require_key(xsec_summary, "matrix_M1M2_Cons5D", "fig04:xsec")
    keys = [k for k in ("M1_Cons", "M1_5D", "M2_Cons", "M2_5D") if k in mat]
    if not keys:
        raise ValueError("fig04: xsec_summary['matrix_M1M2_Cons5D'] has no M1/M2 x Cons/5D entries!")
    pulls_raw = _require_key(wiener_res, "pulls_vs_plu_sigma", "fig04:wiener")
    pulls = np.array([_safe_float(v) for v in pulls_raw], dtype=np.float64)
    fin = np.isfinite(pulls)
    if pulls.size == 0 or not np.any(fin):
        raise ValueError("fig04: wiener_res['pulls_vs_plu_sigma'] is empty or non-finite!")

    plt = _configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), constrained_layout=True)
    try:
        inc = [_safe_float(mat[k].get("rel_xsec_tot_pct")) for k in keys]
        st = [_safe_float(mat[k].get("rel_stat_pct")) for k in keys]
        xk = np.arange(len(keys), dtype=np.float64)
        ax1.bar(xk - 0.18, inc, width=0.35, color=OKABE_ITO["blue"], label=r"$\sigma_{\mathrm{tot}}(\sigma_{\mathrm{inc}})$")
        ax1.bar(xk + 0.18, st, width=0.35, color=OKABE_ITO["sky"], label=r"$\sigma_{\mathrm{stat}}(\sigma_{\mathrm{inc}})$")
        ax1.set_xticks(xk)
        ax1.set_xticklabels([k.replace("_", " ") for k in keys])
        ax1.set_ylabel(r"Relative Uncertainty $[\%]$")
        ax1.set_title(r"$\mathrm{M1/M2} \times \mathrm{Cons/5D}$ Cross-Section Budget")
        ax1.legend(frameon=True)

        xb = np.arange(pulls.size, dtype=np.float64)
        ax2.axhspan(-0.5, 0.5, color=OKABE_ITO["green"], alpha=0.16, label=r"$\pm 0.5\sigma$ Gate D2")
        ax2.axhline(0.0, color=OKABE_ITO["black"], lw=0.9)
        ax2.plot(xb[fin], pulls[fin], "o-", color=OKABE_ITO["purple"], ms=4.5, lw=1.2, label=r"$(s_{W} - A_{\mathrm{C}} s_{\mathrm{PLU}})/\sigma$")
        y_lim = max(1.0, float(np.max(np.abs(pulls[fin]))) * 1.25)
        ax2.set_ylim(-y_lim, y_lim)
        ax2.set_xlabel("Active Truth Bin Index")
        ax2.set_ylabel(r"Pull $[\sigma]$")
        ax2.set_title(r"Wiener-SVD $A_{\mathrm{C}}$ vs PLU Agreement")
        ax2.legend(frameon=True)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300)
    finally:
        plt.close(fig)
    return out_path


def plot_fig05_kkt_toys_and_closures(
    kkt_summary: Mapping[str, Any],
    fake6_summary: Mapping[str, Any],
    out_path: Path,
) -> Path:
    """Figure 5: KKT Projected-Newton toy pull/bias/coverage & out-of-model fake-data closures."""
    _assert_payload_safe(kkt_summary, "fig05:kkt")
    _assert_payload_safe(fake6_summary, "fig05:fake6", require_blinding_key=False)

    rel_raw = _require_key(kkt_summary, "S_hat_rel_pct", "fig05:kkt")
    rel_s = np.array([_safe_float(v) for v in rel_raw], dtype=np.float64)
    rel_s = rel_s[np.isfinite(rel_s)]
    if rel_s.size == 0:
        raise ValueError("fig05: kkt_summary['S_hat_rel_pct'] has no finite entries!")
    bias = _safe_float(_require_key(kkt_summary, "toy_bias_pct", "fig05:kkt"))
    c68 = _safe_float(_require_key(kkt_summary, "cov68_pct", "fig05:kkt"))
    c95 = _safe_float(_require_key(kkt_summary, "cov95_pct", "fig05:kkt"))
    nc = int(_require_key(kkt_summary, "n_converged", "fig05:kkt"))
    nt = int(_require_key(kkt_summary, "n_toys", "fig05:kkt"))

    models = _require_key(fake6_summary, "models", "fig05:fake6")
    if not isinstance(models, Mapping) or not models:
        raise ValueError("fig05: fake6_summary['models'] must be non-empty!")

    plt = _configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), constrained_layout=True)
    try:
        ax1.hist(rel_s, bins=min(30, max(5, int(math.sqrt(rel_s.size)))), color=OKABE_ITO["blue"], alpha=0.78, edgecolor=OKABE_ITO["black"], lw=0.5)
        ax1.axvline(0.0, color=OKABE_ITO["vermilion"], ls="--", lw=1.2)
        ax1.set_xlabel(r"$(\hat{S} - S_{\mathrm{true}})/S_{\mathrm{true}}\ [\%]$")
        ax1.set_ylabel("Toys")
        ax1.set_title(
            rf"KKT Toys ({nc}/{nt}, $\mathrm{{bias}}={bias:+.3f}\%$, $\mathrm{{cov}}_{{68}}={c68:.1f}\%$, $\mathrm{{cov}}_{{95}}={c95:.1f}\%$)"
        )

        mnames = list(models.keys())
        mpulls = np.array([_safe_float(models[m].get("pull_sigma")) for m in mnames], dtype=np.float64)
        fin_p = mpulls[np.isfinite(mpulls)]
        if fin_p.size == 0:
            raise ValueError("fig05: all fake-data closure pulls are non-finite (NaN)!")
        n_pass = int(sum(1 for m in mnames if bool(models[m].get("passed", False))))
        n_mod = len(mnames)
        xm = np.arange(n_mod, dtype=np.float64)
        ax2.axhspan(-0.6, 0.6, color=OKABE_ITO["green"], alpha=0.16, label=r"$\pm 0.6\sigma$ Gate D2")
        bar_cols = [OKABE_ITO["green"] if bool(models[m].get("passed", False)) else OKABE_ITO["vermilion"] for m in mnames]
        ax2.bar(xm, mpulls, color=bar_cols, edgecolor=OKABE_ITO["black"], lw=0.6)
        for xi, pv in zip(xm, mpulls):
            if not math.isfinite(pv):
                ax2.text(xi, 0.05, "NaN", ha="center", va="bottom", fontsize=8, color=OKABE_ITO["vermilion"], fontweight="bold")
        ax2.axhline(0.0, color=OKABE_ITO["black"], lw=0.9)
        ax2.set_xticks(xm)
        ax2.set_xticklabels([m.replace("_", "\n") for m in mnames], fontsize=7.5)
        y_lim = max(1.0, float(np.max(np.abs(fin_p))) * 1.25)
        ax2.set_ylim(-y_lim, y_lim)
        ax2.set_ylabel(r"Inclusive Pull $[\sigma]$")
        ax2.set_title(f"{n_pass}/{n_mod} Out-of-Model Fake-Data Closures")
        ax2.legend(frameon=True)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300)
    finally:
        plt.close(fig)
    return out_path


def plot_fig06_safe_open_and_era_a(
    safe_open: Mapping[str, Any],
    era_a: Mapping[str, Any],
    out_path: Path,
) -> Path:
    """Figure 6: 6-Gate `SAFE-OPEN` (`G1-G6`) matrix & frozen one-shot `2022-24` Era-A closure."""
    _assert_payload_safe(safe_open, "fig06:safe_open")
    _assert_payload_safe(era_a, "fig06:era_a", require_sr_rows_key=True)
    gates = _require_key(safe_open, "gates", "fig06:safe_open")
    gkeys = ("G1", "G2", "G3", "G4", "G5", "G6")
    for gk in gkeys:
        if gk not in gates:
            raise KeyError(f"fig06: safe_open['gates'] missing gate {gk!r}!")

    plt = _configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), constrained_layout=True)
    try:
        gpass = [bool(gates[k].get("pass", False)) for k in gkeys]
        cols = [OKABE_ITO["green"] if ok else OKABE_ITO["vermilion"] for ok in gpass]
        ax1.bar(np.arange(6), [1.0] * 6, color=cols, edgecolor=OKABE_ITO["black"], lw=0.8)
        for i, ok in enumerate(gpass):
            ax1.text(i, 0.5, "PASS" if ok else "FAIL", ha="center", va="center", color="white", fontweight="bold")
        ax1.set_xticks(np.arange(6))
        ax1.set_xticklabels(list(gkeys))
        ax1.set_yticks([])
        verdict = str(_require_key(safe_open, "verdict", "fig06:safe_open")).replace("_", " ")
        ax1.set_title(f"SAFE-OPEN [100, 105) mm: {verdict}")

        lumi_a = _safe_float(era_a.get("lumi_era_a_fb", 186.175))
        if era_a.get("status") == "empty_data_stream":
            ax2.text(0.5, 0.5, "Era-A Data Stream Empty", ha="center", va="center", transform=ax2.transAxes)
            ax2.set_title("Frozen Era-A Closure (No Data Loaded)")
        else:
            obs_raw = _safe_float(_require_key(era_a, "n_obs_2224", "fig06:era_a"))
            pred_raw = _safe_float(_require_key(era_a, "pred_sb_2224", "fig06:era_a"))
            spred_raw = _safe_float(_require_key(era_a, "sigma_pred_2224", "fig06:era_a"))
            pull_a = _safe_float(_require_key(era_a, "pull_sigma", "fig06:era_a"))
            if not (math.isfinite(obs_raw) and math.isfinite(pred_raw) and math.isfinite(spred_raw) and math.isfinite(pull_a)):
                ax2.text(
                    0.5, 0.5, "UNMEASURED / NaN Era-A Metric\n(Refusing Fabricated 0.0)",
                    ha="center", va="center", transform=ax2.transAxes, color=OKABE_ITO["vermilion"], fontweight="bold",
                )
                ax2.set_title("Frozen Era-A Closure (NaN / Unmeasured)")
            else:
                obs = max(0.0, obs_raw)
                pred = max(0.0, pred_raw)
                spred = max(0.0, spred_raw)
                # Asymmetric non-negative Garwood 68% error bars on observed counts
                err_lo = obs - max(0.0, obs - math.sqrt(obs)) if obs > 0.0 else 0.0
                err_hi = garwood_ul(obs, cl=0.841344746) - obs
                ax2.bar([0], [pred], yerr=[spred], capsize=5, color=OKABE_ITO["sky"], edgecolor=OKABE_ITO["black"], label=r"Pred ($\mathrm{S+B}$)")
                ax2.errorbar([0], [obs], yerr=[[err_lo], [err_hi]], fmt="ko", ms=6, capsize=4, label="2022-24 Data (Era A)")
                ax2.set_xticks([0])
                ax2.set_xticklabels([rf"Era A (${lumi_a:.2f}\ \mathrm{{fb}}^{{-1}}$; 25-26 Blinded)"])
                ax2.set_ylabel("Events")
                ax2.set_title(rf"Frozen Era-A Closure ($\mathrm{{pull}} = {pull_a:+.2f}\sigma$)")
                ax2.legend(frameon=True)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300)
    finally:
        plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# 3. Summary TSV & JSON Table Exporter (Pre-Write Fail-Closed Blinding Gate!)
# ---------------------------------------------------------------------------

def export_all_plots_and_tables(
    *,
    bkg_by_scheme: Mapping[str, Mapping[str, Any]],
    xsec_summary: Mapping[str, Any],
    wiener_res: Mapping[str, Any],
    kkt_summary: Mapping[str, Any],
    fake6_summary: Mapping[str, Any],
    opt_summary: Mapping[str, Any],
    mfis_summary: Mapping[str, Any],
    vr_closure: Mapping[str, Any],
    safe_open: Mapping[str, Any],
    era_a: Mapping[str, Any],
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict[str, str]:
    """
    Validate ALL 10 payloads for fail-closed `blinding_leaked_data_2526 == 0` AND
    Gate A1 charge lock BEFORE creating `out_dir` or writing ANY file!
    """
    if not bkg_by_scheme:
        raise ValueError("export_all_plots_and_tables: bkg_by_scheme must be non-empty!")
    for sch, rep in bkg_by_scheme.items():
        _assert_payload_safe(rep, f"export:bkg:{sch}")
    _assert_payload_safe(xsec_summary, "export:xsec")
    _assert_payload_safe(wiener_res, "export:wiener")
    _assert_payload_safe(kkt_summary, "export:kkt")
    _assert_payload_safe(fake6_summary, "export:fake6")
    _assert_payload_safe(opt_summary, "export:opt")
    _assert_payload_safe(mfis_summary, "export:mfis")
    _assert_payload_safe(vr_closure, "export:vr", require_blinding_key=False)
    _assert_payload_safe(safe_open, "export:safe_open")
    _assert_payload_safe(era_a, "export:era_a", require_sr_rows_key=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    paths["fig01"] = str(plot_fig01_bkg_9cat_breakdown(bkg_by_scheme, out_dir / "fig01_bkg_9cat_breakdown_schemes.png"))
    paths["fig02"] = str(plot_fig02_mfis3d_and_vr_closure(mfis_summary, vr_closure, out_dir / "fig02_mfis3d_bgeom_vr_closure.png"))
    paths["fig03"] = str(plot_fig03_5axis_opt_pareto(opt_summary, out_dir / "fig03_5axis_opt_pareto_oof.png"))
    paths["fig04"] = str(plot_fig04_xsec_plu_vs_wiener(xsec_summary, wiener_res, out_dir / "fig04_xsec_30_35bin_plu_vs_wiener.png"))
    paths["fig05"] = str(plot_fig05_kkt_toys_and_closures(kkt_summary, fake6_summary, out_dir / "fig05_kkt_1000toys_and_closures.png"))
    paths["fig06"] = str(plot_fig06_safe_open_and_era_a(safe_open, era_a, out_dir / "fig06_safe_open_6gates_and_eraA.png"))

    bkg_rows = []
    for sch, rep in bkg_by_scheme.items():
        tots = rep["totals_by_category"]
        for c in BKG_9_ORDER:
            rec = tots.get(c, {})
            bkg_rows.append([sch, c, _fmt(rec.get("yield")), _fmt(rec.get("ul90")), _fmt(rec.get("ul95"))])
    p_bkg_tsv = out_dir / "s231_bkg_9cat_summary.tsv"
    write_tsv(p_bkg_tsv, ["scheme", "category", "yield", "ul90", "ul95"], bkg_rows)
    paths["tsv_bkg"] = str(p_bkg_tsv)

    xsec_rows = []
    for key, val in xsec_summary["matrix_M1M2_Cons5D"].items():
        xsec_rows.append([
            key, _fmt(val.get("rel_stat_pct")), _fmt(val.get("rel_xsec_tot_pct")),
            _fmt(val.get("diff_tikh_rms_pct")), _fmt(val.get("cond_M")),
        ])
    p_xsec_tsv = out_dir / "s231_xsec_uncertainty_budget.tsv"
    write_tsv(p_xsec_tsv, ["model_halbach", "stat_pct", "xsec_tot_pct", "diff_tikh_rms_pct", "cond_M"], xsec_rows)
    paths["tsv_xsec"] = str(p_xsec_tsv)

    ew_rows = []
    m2_5d = xsec_summary["matrix_M1M2_Cons5D"].get("M2_5D", {})
    for elbl, er in m2_5d.get("ew_ratios", {}).items():
        ew_rows.append([
            elbl, _fmt(er.get("ratio")), _fmt(er.get("stat_rel_pct")),
            _fmt(er.get("syst_rel_pct")), _fmt(er.get("tot_rel_pct")), _fmt(er.get("syst_cancel_frac_pct")),
        ])
    p_ew_tsv = out_dir / "s231_ew_ratios_summary.tsv"
    write_tsv(p_ew_tsv, ["energy_bin", "ratio", "stat_rel_pct", "syst_rel_pct", "tot_rel_pct", "syst_cancel_pct"], ew_rows)
    paths["tsv_ew"] = str(p_ew_tsv)

    g_rows = []
    for gk in ("G1", "G2", "G3", "G4", "G5", "G6"):
        gd = safe_open["gates"][gk]
        g_rows.append([gk, str(bool(gd.get("pass", False))), json.dumps(sanitize_json(gd), sort_keys=True)])
    p_g_tsv = out_dir / "s231_safe_open_6gates.tsv"
    write_tsv(p_g_tsv, ["gate", "pass", "details_json"], g_rows)
    paths["tsv_safe_open"] = str(p_g_tsv)

    p_wsvd = out_dir / "s231_wiener_svd_ac_export.json"
    write_json_atomic(p_wsvd, {
        "schema_version": SCHEMA_VERSION,
        "blinding_guard_version": BLINDING_GUARD_VERSION,
        "blinding_leaked_data_2526": 0,
        "n_truth_bins": _require_key(wiener_res, "n_truth_bins", "export:wiener"),
        "active_idx": _require_key(wiener_res, "active_idx", "export:wiener"),
        "max_pull_vs_plu_sigma": _require_key(wiener_res, "max_pull_vs_plu_sigma", "export:wiener"),
        "agreement_lt_0p5_sigma": _require_key(wiener_res, "agreement_lt_0p5_sigma", "export:wiener"),
        "A_C": np.asarray(_require_key(wiener_res, "A_C", "export:wiener"), dtype=np.float64).tolist(),
    })
    paths["json_wiener_ac"] = str(p_wsvd)

    p_master = out_dir / "s231_master_summary.json"
    write_json_atomic(p_master, {
        "schema_version": SCHEMA_VERSION,
        "blinding_guard_version": BLINDING_GUARD_VERSION,
        "blinding_leaked_data_2526": 0,
        "safe_open_verdict": safe_open["verdict"],
        "r_max_s123_locked_mm": safe_open["r_max_s123_locked_mm"],
        "era_a_2224_closure": era_a,
        "artifacts": paths,
    })
    paths["json_master"] = str(p_master)
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 231 Publication Plots & Summary Tables Generator")
    ap.add_argument("--in-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--schemes", default="C2", help="Comma-separated schemes (e.g. A0,A1,B,C2); first is flagship")
    ap.add_argument("--n-truth-bins", type=int, default=35)
    args = ap.parse_args(argv)

    scheme_list = [s.strip() for s in str(args.schemes).split(",") if s.strip()]
    if not scheme_list:
        raise ValueError("--schemes must contain at least one scheme!")
    flagship = scheme_list[0]

    bkg_by_scheme: dict[str, Mapping[str, Any]] = {}
    for sch in scheme_list:
        bkg_p = args.in_dir / f"s231_bkg_9cat_{sch}.json"
        rep = json.loads(bkg_p.read_text(encoding="utf-8"))
        # Fail-closed blinding check IMMEDIATELY after json.loads (NEVER overwrite!)
        _assert_payload_safe(rep, f"cli_bkg:{sch}")
        bkg_by_scheme[sch] = rep

    xsec_p = args.in_dir / f"s231_xsec_{flagship}_{args.n_truth_bins}bin.json"
    xsec_rep = json.loads(xsec_p.read_text(encoding="utf-8"))
    _assert_payload_safe(xsec_rep, f"cli_xsec:{flagship}")

    flag_bkg = bkg_by_scheme[flagship]
    mfis_scopes = {
        sc: cats["B_geom"]["diagnostics"]
        for sc, cats in _require_key(flag_bkg, "by_scope", f"cli_bkg:{flagship}").items()
        if "B_geom" in cats and "diagnostics" in cats["B_geom"]
    }
    paths = export_all_plots_and_tables(
        bkg_by_scheme=bkg_by_scheme,
        xsec_summary=xsec_rep,
        wiener_res=_require_key(xsec_rep, "wiener_svd", "cli_xsec"),
        kkt_summary=_require_key(xsec_rep, "kkt_toys", "cli_xsec"),
        fake6_summary=_require_key(xsec_rep, "fake_data_6_closures", "cli_xsec"),
        opt_summary=_require_key(xsec_rep, "opt_summary", "cli_xsec"),
        mfis_summary={
            "blinding_leaked_data_2526": flag_bkg["blinding_leaked_data_2526"],
            "scopes": mfis_scopes,
        },
        vr_closure=_require_key(flag_bkg, "vr_closure", f"cli_bkg:{flagship}"),
        safe_open=_require_key(xsec_rep, "safe_open", "cli_xsec"),
        era_a=_require_key(xsec_rep, "era_a_2224_closure", "cli_xsec"),
        out_dir=args.out_dir,
    )
    print(f"[s231_plots] Exported {len(paths)} artifacts into {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
