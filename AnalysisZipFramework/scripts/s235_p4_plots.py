#!/usr/bin/env python3
"""
s235_p4_plots.py — Stage 235 Track 4 Pillar-4 Publication Figures (`fig07`–`fig10`)
(Vector PDF + 300-DPI PNG, Okabe-Ito colorblind-safe palette, `\\mathrm{}` ONLY):

  - `fig07_p4_cat_a2_rho_info_closure.{pdf,png}`:
      Blind CR_Prompt + Era-A `f_info` vs `rho_info` across 2022–24post + Cat-A2
      closure pull (`+6.55 sigma -> < 1.5 sigma`) + counterfactual `f_info_m27_equiv`.
  - `fig08_p4_altg4_eb_conservation.{pdf,png}`:
      4-list `r_tot^EB`, zero-sum `Delta_p_c^EB` (`< 1e-15`), 500-toy pure-Poisson
      null bias Stage 233 (`1.06%`) vs Stage 235 (`< 0.10%`), and `Geant4` systematic
      bar chart across all 6 schemes.
  - `fig09_p4_kkt_1000_closure.{pdf,png}`:
      Stage 233 (`873/1000`) vs Stage 235 (`1000/1000`) KKT convergence,
      `max ||g_KKT||_inf`, `cov68`/`cov95`, and `toy_bias` across all 6 schemes x 35b/30b.
  - `fig10_p4_final_xsec_syst_budget.{pdf,png}`:
      Complete Stage 235 vs Stage 233 `M2_5D` & `M1_Cons` 35-bin & 30-bin total
      uncertainty breakdown, `6/6` fake-data closure scorecard, & EW ratio precision.

Strict Stage 235 Invariants:
  - Pin ALL 8 single-thread CPU env vars to `"1"` BEFORE importing numpy/matplotlib.
  - `matplotlib.use("Agg")`, ZERO `import ROOT`/`uproot`/`lightgbm`/`shap`, ZERO
    disallowed LaTeX text macros in active Matplotlib strings.
  - Fail-closed recursive pre-`mkdir` blinding & Gate A2 firewall across ALL inputs!
  - Atomic writes (`.s235.tmp` -> `os.replace`) and `allow_nan=False` manifest JSON.
"""

from __future__ import annotations

import os

# Pin ALL 8 single-thread CPU env vars BEFORE importing numerical libraries
for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "ROOT_MAX_THREADS",
    "NUMBA_NUM_THREADS",
    "BLIS_NUM_THREADS",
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

from s231_make_plots_and_tables import OKABE_ITO
from s233_xsec_reintegration import (
    _assert_zero_int_strict_s233,
    assert_gate_a2_noredq_s233,
    canonicalize_s233_scheme_tag,
)
from s235_xsec_reintegration import (
    ALTG4_PHYSICS_LISTS,
    BLINDING_GUARD_VERSION_S235,
    S235_SIX_SCHEMES,
    SCHEMA_VERSION_S235,
    STAGE_VERSION_S235,
    write_json_atomic_s235,
)


DEFAULT_S235_PLOTS_DIR = REPO_DIR / "workbook" / "stage235_study" / "plots"
ERA_A_SUBERAS: tuple[str, ...] = ("2022", "2023", "24pre", "24CN", "24post")

# Reference Stage 233 observed benchmark values (recorded from workbook/stage233_study/ for comparison overlay)
S233_REF_GEANT4_35_PCT: dict[str, float] = {
    "R0": 0.1560,
    "92edaf0d-Bi": 0.2078,
    "S232-Opt": 0.8275,
    "M8-Math": 0.2410,
    "M9-Hybrid": 0.8892,
    "M10-Opt": 0.8879,
}
S233_REF_KKT35_CONV: dict[str, int] = {
    "R0": 1000,
    "92edaf0d-Bi": 717,
    "S232-Opt": 915,
    "M8-Math": 934,
    "M9-Hybrid": 878,
    "M10-Opt": 873,
}
S233_REF_TOT35_PCT: dict[str, float] = {
    "R0": 5.1737,
    "92edaf0d-Bi": 5.0285,
    "S232-Opt": 5.1901,
    "M8-Math": 5.0925,
    "M9-Hybrid": 5.1785,
    "M10-Opt": 5.1775,
}
S233_REF_TOT35_M1_PCT: dict[str, float] = {
    "R0": 5.3346,
    "92edaf0d-Bi": 5.0912,
    "S232-Opt": 5.2515,
    "M8-Math": 5.1548,
    "M9-Hybrid": 5.2401,
    "M10-Opt": 5.2391,
}
S233_REF_CATA2_SUBERA_FRAC_PCT: dict[str, float] = {
    "2022": 17.44,
    "2023": 10.86,
    "24pre": 9.81,
    "24CN": 9.69,
    "24post": 8.93,
}


def _configure_matplotlib() -> Any:
    import matplotlib  # type: ignore

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore

    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.size": 9.5,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.3,
        "legend.fontsize": 7.8,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "axes.grid": True,
        "grid.alpha": 0.24,
        "text.usetex": False,
        "mathtext.fontset": "dejavusans",
    })
    return plt


def _safe_float(v: Any) -> float:
    if v is None or isinstance(v, bool):
        return float("nan")
    try:
        fv = float(v)
        return fv if math.isfinite(fv) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


_AUDITED_NAME_LIST_KEYS: frozenset[str] = frozenset({
    "active_features",
    "columns",
    "branches",
    "replaced_t4_cols",
    "updated_score_cols",
    "s235_added_scores",
    "s235_injected_systematics",
})


def _ordered_schemes_s235(xsec_map: Mapping[str, Any]) -> list[str]:
    schemes = [s for s in S235_SIX_SCHEMES if s in xsec_map] + [
        s for s in xsec_map if s not in S235_SIX_SCHEMES
    ]
    if not schemes:
        raise ValueError("xsec35_by_scheme must contain at least one scheme!")
    return schemes


def _walk_and_audit_nested_s235(obj: Any, path: str) -> None:
    if isinstance(obj, Mapping):
        keys = [str(k) for k in obj.keys()]
        assert_gate_a2_noredq_s233(
            charge_mode=str(obj.get("charge_mode", "q_raw")),
            names=keys,
            label=path,
        )
        for bk in (
            "blinding_leaked_data_2526",
            "data_2526_sr_rows",
            "n_sr_events_in_align_fit",
            "n_era_a_sr_in_ml_train",
            "n_eraA_sr_in_train_or_coral",
            "n_2526_sr_in_train_or_coral",
            "n_eraA_sr_used",
        ):
            if bk in obj:
                _assert_zero_int_strict_s233(obj[bk], bk, f"{path}.{bk}")
        if "used_eraA_sr_in_optimization" in obj and obj["used_eraA_sr_in_optimization"] is not False:
            raise RuntimeError(
                f"BLINDING/OPT ABORT [{path}]: used_eraA_sr_in_optimization={obj['used_eraA_sr_in_optimization']!r}!"
            )
        for k, v in obj.items():
            ks = str(k)
            if ks in _AUDITED_NAME_LIST_KEYS and isinstance(v, (list, tuple)):
                str_items = [str(x) for x in v if isinstance(x, str)]
                if str_items:
                    assert_gate_a2_noredq_s233(
                        charge_mode="q_raw",
                        names=str_items,
                        label=f"{path}.{ks}",
                    )
            if isinstance(v, (Mapping, list, tuple)):
                _walk_and_audit_nested_s235(v, f"{path}.{ks}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            if isinstance(item, (Mapping, list, tuple)):
                _walk_and_audit_nested_s235(item, f"{path}[{i}]")


def assert_payload_safe_s235(payload: Mapping[str, Any], label: str) -> None:
    if not isinstance(payload, Mapping):
        raise TypeError(f"Expected mapping payload for {label}, got {type(payload).__name__}")
    if "blinding_leaked_data_2526" not in payload:
        raise RuntimeError(f"BLINDING ABORT [{label}]: missing mandatory 'blinding_leaked_data_2526'!")
    if "data_2526_sr_rows" not in payload:
        raise RuntimeError(f"BLINDING ABORT [{label}]: missing mandatory 'data_2526_sr_rows'!")
    _walk_and_audit_nested_s235(payload, label)


def _save_pdf_and_png_atomic(fig: Any, out_pdf: Path) -> tuple[Path, Path]:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    out_png = out_pdf.with_suffix(".png")
    pid = os.getpid()
    tmp_pdf = out_pdf.with_name(f".{out_pdf.stem}.{pid}.s235.tmp.pdf")
    tmp_png = out_png.with_name(f".{out_png.stem}.{pid}.s235.tmp.png")
    try:
        fig.savefig(tmp_pdf, dpi=300)
        fig.savefig(tmp_png, dpi=300)
        os.replace(tmp_pdf, out_pdf)
        os.replace(tmp_png, out_png)
    finally:
        tmp_pdf.unlink(missing_ok=True)
        tmp_png.unlink(missing_ok=True)
    return out_pdf, out_png


def plot_fig07_cat_a2_rho_info_closure(
    xsec35_m10: Mapping[str, Any],
    out_pdf: Path,
    *,
    xsec35_m9: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Fig 07: Cure 1 — `rho_info` Cat-A1/A2 closure across Era-A sub-eras & categories."""
    assert_payload_safe_s235(xsec35_m10, "fig07:xsec35_m10")
    if xsec35_m9 is not None:
        assert_payload_safe_s235(xsec35_m9, "fig07:xsec35_m9")

    plt = _configure_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), constrained_layout=True)
    try:
        ax00, ax01 = axes[0, 0], axes[0, 1]
        ax10, ax11 = axes[1, 0], axes[1, 1]

        ea = xsec35_m10.get("era_a_2224_closure", {})
        cr_cal = xsec35_m10.get("cr_prompt_a1a2_calib", {})
        cats = ea.get("categories", {})
        sub = ea.get("by_subera", {})
        tag_lbl = str(xsec35_m10.get("scheme_tag", "M10-Opt"))
        rho_cut = _safe_float(xsec35_m10.get("rho_gold_min", 0.78))
        if not math.isfinite(rho_cut):
            rho_cut = 0.78

        # (0,0) Blind CR_Prompt Data vs FLUKA Gold/Silver fraction
        d_cr = cr_cal.get("data_cr_prompt", {})
        f_cr = cr_cal.get("fluka_cr_prompt", {})
        labels_cr = [r"$\mathrm{Data}\ \mathrm{CR\_Prompt}$", r"$\mathrm{FLUKA}\ \mathrm{MC}$"]
        silv_vals = [100.0 * _safe_float(d_cr.get("silver_frac")), 100.0 * _safe_float(f_cr.get("silver_frac"))]
        silv_errs = [100.0 * _safe_float(d_cr.get("err_frac")), 100.0 * _safe_float(f_cr.get("err_frac"))]
        x0 = np.arange(2, dtype=np.float64)
        for idx in range(2):
            v, e = silv_vals[idx], silv_errs[idx]
            if math.isfinite(v):
                ax00.bar(
                    x0[idx], v, yerr=(e if math.isfinite(e) else None), width=0.45,
                    color=OKABE_ITO["blue"] if idx == 0 else OKABE_ITO["sky"],
                    edgecolor=OKABE_ITO["black"], capsize=4,
                )
        ax00.axhline(13.71, color=OKABE_ITO["vermilion"], ls="--", lw=1.1, label=r"$\mathrm{S233\ Data\ Cat-A2}\ (13.71\%)$")
        ax00.axhline(5.86, color=OKABE_ITO["orange"], ls=":", lw=1.1, label=r"$\mathrm{S233\ FLUKA\ Cat-A2}\ (5.86\%)$")
        ax00.set_xticks(x0)
        ax00.set_xticklabels(labels_cr)
        ax00.set_ylabel(r"$\mathrm{Cat-A2\ Silver\ Fraction}\ [\%]$")
        ax00.set_title(rf"Blind $\mathrm{{CR\_Prompt}}$ Closure ($\rho_{{\mathrm{{info}}}} \geq {rho_cut:.2f}$, $N_{{\mathrm{{SR}}}} = 0$)")
        ax00.legend(frameon=True, loc="best")

        # (0,1) Era-A sub-era Cat-A2 fraction: Stage 233 vs Stage 235
        xe = np.arange(len(ERA_A_SUBERAS), dtype=np.float64)
        s233_f = [S233_REF_CATA2_SUBERA_FRAC_PCT[e] for e in ERA_A_SUBERAS]
        s235_f = [_safe_float(sub.get(e, {}).get("cat_a2_frac_pct")) for e in ERA_A_SUBERAS]
        ax01.bar(xe - 0.18, s233_f, width=0.34, color=OKABE_ITO["vermilion"], alpha=0.80, edgecolor=OKABE_ITO["black"], label=r"$\mathrm{S233}\ (f_{\mathrm{info}} \geq 0.50)$")
        f_ok = np.isfinite(s235_f)
        if np.any(f_ok):
            ax01.bar(xe[f_ok] + 0.18, np.asarray(s235_f)[f_ok], width=0.34, color=OKABE_ITO["blue"], edgecolor=OKABE_ITO["black"], label=rf"$\mathrm{{S235}}\ (\rho_{{\mathrm{{info}}}} \geq {rho_cut:.2f})$")
        ax01.set_xticks(xe)
        ax01.set_xticklabels(list(ERA_A_SUBERAS))
        ax01.set_ylabel(r"$\mathrm{Era-A\ Cat-A2 / Cat-A}\ [\%]$")
        ax01.set_title(r"Era-A 5-Sub-Period Silver Fraction (2022–24post)")
        ax01.legend(frameon=True, loc="best")

        # (1,0) Era-A category closure pulls (S233 +6.55 sigma vs S235 < 1.5 sigma)
        cat_order = ["Cat-A", "Cat-A1", "Cat-A2", "Cat-B1", "Cat-B2", "Inclusive_C2"]
        xc = np.arange(len(cat_order), dtype=np.float64)
        pulls_235 = [_safe_float(cats.get(c, {}).get("pull_sigma")) for c in cat_order]
        ax10.axhspan(-2.0, 2.0, color=OKABE_ITO["green"], alpha=0.14, label=r"$\pm 2\sigma$ Closure Band")
        ax10.axhline(0.0, color=OKABE_ITO["black"], lw=0.9, ls="--")
        ok_p = np.isfinite(pulls_235)
        if np.any(ok_p):
            ax10.bar(xc[ok_p], np.asarray(pulls_235)[ok_p], width=0.45, color=OKABE_ITO["blue"], edgecolor=OKABE_ITO["black"], label=f"S235 {tag_lbl}")
        ax10.scatter([2.0], [6.545], marker="x", s=70, color=OKABE_ITO["vermilion"], lw=2.0, zorder=5, label=r"$\mathrm{S233\ Cat-A2}\ (+6.55\sigma)$")
        ax10.set_xticks(xc)
        ax10.set_xticklabels([c.replace("_", "\n") for c in cat_order])
        ax10.set_ylabel(r"$\mathrm{Baker-Cousins\ Pull}\ [\sigma]$")
        ax10.set_title(r"Era-A Category Closure Pulls ($186.18\ \mathrm{fb}^{-1}$)")
        ax10.legend(frameon=True, loc="best")

        # (1,1) Unified Cat-A (M9-Hybrid) vs Split Cat-A1/A2 (ref scheme) + counterfactual m27_equiv
        m27 = ea.get("counterfactual_m27_equiv_diag") or {}
        m10_tot = _safe_float(xsec35_m10.get("matrix_M1M2_Cons5D", {}).get("M2_5D", {}).get("rel_xsec_tot_pct"))
        m9_tot = _safe_float((xsec35_m9 or {}).get("matrix_M1M2_Cons5D", {}).get("M2_5D", {}).get("rel_xsec_tot_pct"))
        bars_lbl = ["M9-Hybrid\n(Unified Cat-A)", f"{tag_lbl}\n(Split A1/A2)"]
        bv = [m9_tot, m10_tot]
        xb = np.arange(2, dtype=np.float64)
        fin_bv = [val for val in bv if math.isfinite(val)]
        for bi, val in enumerate(bv):
            if math.isfinite(val):
                ax11.bar(xb[bi], val, width=0.45, color=OKABE_ITO["sky"] if bi == 0 else OKABE_ITO["blue"], edgecolor=OKABE_ITO["black"])
                ax11.text(xb[bi], val + 0.08, f"{val:.3f}%", ha="center", va="bottom", fontsize=8.5)
        if fin_bv:
            ax11.set_ylim(0.0, max(fin_bv) * 1.15)
        ax11.set_xticks(xb)
        ax11.set_xticklabels(bars_lbl)
        ax11.set_ylabel(r"$\sigma_{\mathrm{tot}}\ (35\mathrm{-bin}\ M2\_5D)\ [\%]$")
        agree_str = (
            f"{_safe_float(m27.get('agreement_with_rho_info_pct')):.1f}%"
            if m27.get("available") and math.isfinite(_safe_float(m27.get("agreement_with_rho_info_pct")))
            else "n/a"
        )
        ax11.set_title(rf"Unified vs Split Cat-A ($f_{{\mathrm{{info}}}}^{{(-27\mathrm{{mm}})}} \leftrightarrow \rho_{{\mathrm{{info}}}}$: {agree_str})")

        return _save_pdf_and_png_atomic(fig, out_pdf)
    finally:
        plt.close(fig)


def plot_fig08_altg4_eb_conservation(
    xsec35_by_scheme: Mapping[str, Mapping[str, Any]],
    null500_payload: Mapping[str, Any],
    out_pdf: Path,
) -> tuple[Path, Path]:
    """Fig 08: Cure 2 — `r_tot^EB`, zero-sum `Delta_p_c^EB`, 500-toy null bias, & 6-scheme Geant4 syst."""
    assert_payload_safe_s235(null500_payload, "fig08:null500")
    for sch, p in xsec35_by_scheme.items():
        assert_payload_safe_s235(p, f"fig08:{sch}")

    plt = _configure_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), constrained_layout=True)
    try:
        ax00, ax01 = axes[0, 0], axes[0, 1]
        ax10, ax11 = axes[1, 0], axes[1, 1]

        ref_sch = "M10-Opt" if "M10-Opt" in xsec35_by_scheme else next(iter(xsec35_by_scheme))
        eb_diag = xsec35_by_scheme[ref_sch].get("altg4_eb_svd_diagnostics", {})
        per_list = eb_diag.get("per_list", {})

        # (0,0) 4-list coherent r_bar_shift_pct vs net_yield_shift_pct
        xl = np.arange(len(ALTG4_PHYSICS_LISTS), dtype=np.float64)
        rb_vals = [_safe_float(per_list.get(g, {}).get("r_bar_shift_pct")) for g in ALTG4_PHYSICS_LISTS]
        net_vals = [_safe_float(per_list.get(g, {}).get("net_yield_shift_pct")) for g in ALTG4_PHYSICS_LISTS]
        ax00.axhline(0.0, color=OKABE_ITO["black"], lw=0.9, ls="--")
        ok_rb = np.isfinite(rb_vals)
        ok_nt = np.isfinite(net_vals)
        if np.any(ok_rb):
            ax00.bar(xl[ok_rb] - 0.17, np.asarray(rb_vals)[ok_rb], width=0.32, color=OKABE_ITO["sky"], edgecolor=OKABE_ITO["black"], label=r"Global $\bar{r}_g - 1$")
        if np.any(ok_nt):
            ax00.bar(xl[ok_nt] + 0.17, np.asarray(net_vals)[ok_nt], width=0.32, color=OKABE_ITO["blue"], edgecolor=OKABE_ITO["black"], label=r"EB Net $\sum \delta^{\mathrm{EB}}_g / S$")
        ax00.set_xticks(xl)
        ax00.set_xticklabels([g.replace("FTFP_BERT_HP_", "HP_") for g in ALTG4_PHYSICS_LISTS], rotation=12)
        ax00.set_ylabel(r"$\mathrm{Relative\ Yield\ Shift}\ [\%]$")
        ax00.set_title(r"4-List Coherent $r_{\mathrm{tot}}^{\mathrm{EB}}$ Shifts")
        ax00.legend(frameon=True, loc="best")

        # (0,1) Zero-sum Delta_p_c^EB conservation verification (log10 max|sum_c dp|, upward from floor!)
        dp_res = [max(_safe_float(per_list.get(g, {}).get("max_abs_sum_dp")), 1e-17) for g in ALTG4_PHYSICS_LISTS]
        ok_dp = np.isfinite(dp_res)
        y_floor = -17.5
        if np.any(ok_dp):
            log_dp = np.log10(np.asarray(dp_res, dtype=np.float64)[ok_dp])
            ax01.bar(
                xl[ok_dp],
                np.maximum(log_dp - y_floor, 0.05),
                bottom=y_floor,
                width=0.45,
                color=OKABE_ITO["green"],
                edgecolor=OKABE_ITO["black"],
            )
            ax01.set_ylim(y_floor, max(-13.0, float(np.max(log_dp)) + 0.5))
        else:
            ax01.set_ylim(y_floor, -13.0)
        ax01.axhline(-15.0, color=OKABE_ITO["vermilion"], ls="--", lw=1.2, label=r"$10^{-15}$ Conservation Bound")
        ax01.set_xticks(xl)
        ax01.set_xticklabels([g.replace("FTFP_BERT_HP_", "HP_") for g in ALTG4_PHYSICS_LISTS], rotation=12)
        ax01.set_ylabel(r"$\log_{10}(\max_i |\sum_c \Delta p_{c,i,g}^{\mathrm{EB}}|)$")
        ax01.set_title(r"Single-Scalar-$w_p$ Exact Zero-Sum Verification")
        ax01.legend(frameon=True, loc="best")

        # (1,0) 500-toy pure-Poisson null bias distribution (S233 vs S235)
        s235_arr = np.asarray(null500_payload.get("s235_null_samples_pct") or [], dtype=np.float64).ravel()
        s235_arr = s235_arr[np.isfinite(s235_arr)]
        s233_arr = np.asarray(null500_payload.get("s233_legacy_null_samples_pct") or [], dtype=np.float64).ravel()
        s233_arr = s233_arr[np.isfinite(s233_arr)]
        if s233_arr.size > 0 and s235_arr.size > 0:
            hi_b = max(float(np.percentile(s233_arr, 98.0)), float(np.percentile(s235_arr, 98.0)), 0.5)
            bins = np.linspace(0.0, hi_b, 35)
            ax10.hist(s233_arr, bins=bins, alpha=0.55, color=OKABE_ITO["vermilion"], edgecolor=OKABE_ITO["black"], lw=0.4,
                      label=rf"S233 argmax (med={_safe_float(null500_payload.get('s233_legacy_median_null_bias_pct')):.2f}%)")
            ax10.hist(s235_arr, bins=bins, alpha=0.75, color=OKABE_ITO["blue"], edgecolor=OKABE_ITO["black"], lw=0.4,
                      label=rf"S235 EB+SVD (med={_safe_float(null500_payload.get('s235_median_null_bias_pct')):.3f}%)")
        ax10.axvline(0.10, color=OKABE_ITO["green"], ls="--", lw=1.2, label=r"$0.10\%$ Target Gate")
        ax10.set_xlabel(r"$|\mathrm{Null\ Toy\ Net\ Shift}|\ [\%]$")
        ax10.set_ylabel("Toys")
        ax10.set_title("500-Toy Pure-Poisson Null Bias (Winner's-Curse Cure)")
        ax10.legend(frameon=True, loc="best")

        # (1,1) Geant4 systematic across all schemes (S233 vs S235)
        schemes = _ordered_schemes_s235(xsec35_by_scheme)
        xs = np.arange(len(schemes), dtype=np.float64)
        g4_233 = [S233_REF_GEANT4_35_PCT.get(s, float("nan")) for s in schemes]
        g4_235 = [
            _safe_float(xsec35_by_scheme[s].get("matrix_M1M2_Cons5D", {}).get("M2_5D", {}).get("group_impacts_pct", {}).get("Geant4"))
            for s in schemes
        ]
        ax11.bar(xs - 0.18, g4_233, width=0.34, color=OKABE_ITO["vermilion"], alpha=0.80, edgecolor=OKABE_ITO["black"], label=r"$\mathrm{S233}$ (Legacy argmax)")
        ok_g4 = np.isfinite(g4_235)
        if np.any(ok_g4):
            ax11.bar(xs[ok_g4] + 0.18, np.asarray(g4_235)[ok_g4], width=0.34, color=OKABE_ITO["blue"], edgecolor=OKABE_ITO["black"], label=r"$\mathrm{S235}$ (EB + 4-List SVD)")
        fin_g4 = [v for v in (g4_233 + g4_235) if math.isfinite(v)]
        y_max = max(fin_g4) if fin_g4 else 0.0
        ax11.set_ylim(0.0, max(2.15, y_max * 1.28))
        no_vn_map = eb_diag.get("no_vn_tracking_eff_shift_pct")
        if isinstance(no_vn_map, Mapping):
            no_vn_vals = [_safe_float(v) for v in no_vn_map.values()]
            no_vn_vals = [v for v in no_vn_vals if math.isfinite(v)]
            if no_vn_vals:
                no_vn_rms = math.sqrt(sum(v * v for v in no_vn_vals) / len(no_vn_vals))
                ax11.text(
                    0.02,
                    0.94,
                    f"Tracking-only RMS (no VetoNu): {no_vn_rms:.2f}%",
                    transform=ax11.transAxes,
                    ha="left",
                    va="top",
                    fontsize=7.8,
                    bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": OKABE_ITO["gray"], "alpha": 0.90},
                )
        ax11.set_xticks(xs)
        ax11.set_xticklabels(schemes, rotation=15)
        ax11.set_ylabel(r"$\mathrm{Geant4\ Systematic}\ (35\mathrm{b}\ M2\_5D)\ [\%]$")
        ax11.set_title("Geant4 Systematic Across All 6 Schemes (Coherent EB+SVD)")
        ax11.legend(frameon=True, loc="upper right")

        return _save_pdf_and_png_atomic(fig, out_pdf)
    finally:
        plt.close(fig)


def plot_fig09_kkt_1000_closure(
    xsec35_by_scheme: Mapping[str, Mapping[str, Any]],
    xsec30_by_scheme: Mapping[str, Mapping[str, Any]],
    out_pdf: Path,
) -> tuple[Path, Path]:
    """Fig 09: Cure 3 — Stage 233 vs Stage 235 1,000-Toy KKT convergence, `max_kkt_inf`, `cov68/95`, & bias."""
    for sch, p in xsec35_by_scheme.items():
        assert_payload_safe_s235(p, f"fig09:35:{sch}")
    for sch, p in xsec30_by_scheme.items():
        assert_payload_safe_s235(p, f"fig09:30:{sch}")

    plt = _configure_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), constrained_layout=True)
    try:
        ax00, ax01 = axes[0, 0], axes[0, 1]
        ax10, ax11 = axes[1, 0], axes[1, 1]

        schemes = _ordered_schemes_s235(xsec35_by_scheme)
        xs = np.arange(len(schemes), dtype=np.float64)

        # (0,0) Convergence rate [%] (S233 vs S235 35b & 30b)
        c233 = [0.1 * S233_REF_KKT35_CONV[s] if s in S233_REF_KKT35_CONV else float("nan") for s in schemes]
        c235_35 = [_safe_float(xsec35_by_scheme[s].get("kkt_toys", {}).get("convergence_rate_pct")) for s in schemes]
        c235_30 = [_safe_float(xsec30_by_scheme.get(s, {}).get("kkt_toys", {}).get("convergence_rate_pct")) for s in schemes]
        ok233 = np.isfinite(c233)
        if np.any(ok233):
            ax00.bar(xs[ok233] - 0.25, np.asarray(c233)[ok233], width=0.24, color=OKABE_ITO["vermilion"], alpha=0.80, edgecolor=OKABE_ITO["black"], label="S233 35-bin")
        ax00.bar(xs, c235_35, width=0.24, color=OKABE_ITO["blue"], edgecolor=OKABE_ITO["black"], label="S235 35-bin")
        ok30 = np.isfinite(c235_30)
        if np.any(ok30):
            ax00.bar(xs[ok30] + 0.25, np.asarray(c235_30)[ok30], width=0.24, color=OKABE_ITO["sky"], edgecolor=OKABE_ITO["black"], label="S235 30-bin")
        ax00.axhline(100.0, color=OKABE_ITO["green"], ls="--", lw=1.1)
        ax00.set_ylim(65.0, 103.5)
        ax00.set_xticks(xs)
        ax00.set_xticklabels(schemes, rotation=15)
        ax00.set_ylabel(r"$\mathrm{KKT\ Convergence\ Rate}\ [\%]$")
        ax00.set_title("1,000-Toy KKT Convergence (Station-Rigid + Hardened Solver)")
        ax00.legend(frameon=True, loc="lower right")

        # (0,1) log10(max_kkt_inf)
        mk35 = [max(_safe_float(xsec35_by_scheme[s].get("kkt_toys", {}).get("max_kkt_inf")), 1e-16) for s in schemes]
        mk30 = [max(_safe_float(xsec30_by_scheme.get(s, {}).get("kkt_toys", {}).get("max_kkt_inf")), 1e-16) for s in schemes]
        ax01.axhline(-8.0, color=OKABE_ITO["vermilion"], ls="--", lw=1.2, label=r"$10^{-8}$ KKT Tolerance")
        ax01.plot(xs, np.log10(mk35), "o-", color=OKABE_ITO["blue"], lw=1.6, ms=6, label="S235 35-bin")
        ok_m30 = np.isfinite(mk30)
        if np.any(ok_m30):
            ax01.plot(xs[ok_m30], np.log10(np.asarray(mk30)[ok_m30]), "s--", color=OKABE_ITO["sky"], lw=1.4, ms=5.5, label="S235 30-bin")
        ax01.set_xticks(xs)
        ax01.set_xticklabels(schemes, rotation=15)
        ax01.set_ylabel(r"$\log_{10}(\max \|g_{\mathrm{KKT}}\|_\infty)$")
        ax01.set_title("Worst-Toy KKT Residual Across All 6 Schemes")
        ax01.legend(frameon=True, loc="best")

        # (1,0) cov68 and cov95 calibration (35b & 30b!)
        cov68_35 = [_safe_float(xsec35_by_scheme[s].get("kkt_toys", {}).get("cov68_pct")) for s in schemes]
        cov95_35 = [_safe_float(xsec35_by_scheme[s].get("kkt_toys", {}).get("cov95_pct")) for s in schemes]
        cov68_30 = [_safe_float(xsec30_by_scheme.get(s, {}).get("kkt_toys", {}).get("cov68_pct")) for s in schemes]
        cov95_30 = [_safe_float(xsec30_by_scheme.get(s, {}).get("kkt_toys", {}).get("cov95_pct")) for s in schemes]
        ax10.axhspan(66.8, 69.8, color=OKABE_ITO["blue"], alpha=0.14, label=r"$68.3\% \pm 1.5\%$ Target")
        ax10.axhspan(94.2, 96.6, color=OKABE_ITO["green"], alpha=0.14, label=r"$95.4\% \pm 1.2\%$ Target")
        ax10.plot(xs, cov68_35, "o-", color=OKABE_ITO["blue"], lw=1.5, ms=6, label=r"$\mathrm{cov}_{68}$ (35b)")
        ax10.plot(xs, cov95_35, "s-", color=OKABE_ITO["green"], lw=1.5, ms=6, label=r"$\mathrm{cov}_{95}$ (35b)")
        ok_c68_30 = np.isfinite(cov68_30)
        if np.any(ok_c68_30):
            ax10.plot(xs[ok_c68_30], np.asarray(cov68_30)[ok_c68_30], "^--", color=OKABE_ITO["sky"], lw=1.3, ms=5.5, label=r"$\mathrm{cov}_{68}$ (30b)")
        ok_c95_30 = np.isfinite(cov95_30)
        if np.any(ok_c95_30):
            ax10.plot(xs[ok_c95_30], np.asarray(cov95_30)[ok_c95_30], "v--", color=OKABE_ITO["orange"], lw=1.3, ms=5.5, label=r"$\mathrm{cov}_{95}$ (30b)")
        ax10.set_xticks(xs)
        ax10.set_xticklabels(schemes, rotation=15)
        ax10.set_ylabel(r"$\mathrm{Empirical\ Coverage}\ [\%]$")
        ax10.set_ylim(55.0, 100.0)
        ax10.set_title(r"35-Bin & 30-Bin 1,000-Toy Coverage Calibration")
        ax10.legend(frameon=True, loc="best", ncol=2)

        # (1,1) Toy bias [%] (35b & 30b grouped bars!)
        bias35 = [_safe_float(xsec35_by_scheme[s].get("kkt_toys", {}).get("toy_bias_pct")) for s in schemes]
        bias30 = [_safe_float(xsec30_by_scheme.get(s, {}).get("kkt_toys", {}).get("toy_bias_pct")) for s in schemes]
        ax11.axhspan(-0.25, 0.25, color=OKABE_ITO["green"], alpha=0.16, label=r"$\pm 0.25\%$ Bias Band")
        ax11.axhline(0.0, color=OKABE_ITO["black"], lw=0.9, ls="--")
        ok_b30 = np.isfinite(bias30)
        if np.any(ok_b30):
            ax11.bar(xs - 0.17, bias35, width=0.32, color=OKABE_ITO["blue"], edgecolor=OKABE_ITO["black"], label="S235 35-bin Bias")
            ax11.bar(xs[ok_b30] + 0.17, np.asarray(bias30)[ok_b30], width=0.32, color=OKABE_ITO["sky"], edgecolor=OKABE_ITO["black"], label="S235 30-bin Bias")
        else:
            ax11.bar(xs, bias35, width=0.45, color=OKABE_ITO["blue"], edgecolor=OKABE_ITO["black"], label="S235 35-bin Bias")
        ax11.set_xticks(xs)
        ax11.set_xticklabels(schemes, rotation=15)
        ax11.set_ylabel(r"$\mathrm{Toy\ Mean\ Bias}\ [\%]$")
        ax11.set_title("Unfolding Estimator Mean Bias (1,000 Toys, 35b & 30b)")
        ax11.legend(frameon=True, loc="best")

        return _save_pdf_and_png_atomic(fig, out_pdf)
    finally:
        plt.close(fig)


def plot_fig10_final_xsec_syst_budget(
    xsec35_by_scheme: Mapping[str, Mapping[str, Any]],
    xsec30_by_scheme: Mapping[str, Mapping[str, Any]],
    out_pdf: Path,
) -> tuple[Path, Path]:
    """Fig 10: Complete Stage 235 vs Stage 233 `M2_5D`/`M1_Cons` budget & `6/6` fake-data closure."""
    for sch, p in xsec35_by_scheme.items():
        assert_payload_safe_s235(p, f"fig10:35:{sch}")
    for sch, p in xsec30_by_scheme.items():
        assert_payload_safe_s235(p, f"fig10:30:{sch}")

    plt = _configure_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), constrained_layout=True)
    try:
        ax00, ax01 = axes[0, 0], axes[0, 1]
        ax10, ax11 = axes[1, 0], axes[1, 1]

        schemes = _ordered_schemes_s235(xsec35_by_scheme)
        xs = np.arange(len(schemes), dtype=np.float64)
        ref_sch = "M10-Opt" if "M10-Opt" in xsec35_by_scheme else schemes[-1]

        # (0,0) Systematic group breakdown for M10-Opt 35-bin M2_5D
        gi = xsec35_by_scheme[ref_sch].get("matrix_M1M2_Cons5D", {}).get("M2_5D", {}).get("group_impacts_pct", {})
        g_sorted = sorted(
            [(str(k), _safe_float(v)) for k, v in gi.items() if math.isfinite(_safe_float(v))],
            key=lambda kv: -kv[1],
        )
        if g_sorted:
            yg = np.arange(len(g_sorted), dtype=np.float64)
            ax00.barh(yg, [kv[1] for kv in g_sorted], color=OKABE_ITO["blue"], edgecolor=OKABE_ITO["black"], height=0.65)
            ax00.set_yticks(yg)
            ax00.set_yticklabels([kv[0] for kv in g_sorted])
            ax00.invert_yaxis()
        ax00.set_xlabel(r"$\mathrm{Impact\ on\ Total\ Cross\ Section}\ [\%]$")
        ax00.set_title(rf"Stage 235 {ref_sch} 35-Bin $M2\_5D$ Systematic Breakdown")

        # (0,1) Total xsec uncertainty across all 6 schemes: M2_5D bars + M1_Cons markers (S233 & S235 35b/30b!)
        t233 = [S233_REF_TOT35_PCT.get(s, float("nan")) for s in schemes]
        t235_35 = [_safe_float(xsec35_by_scheme[s].get("matrix_M1M2_Cons5D", {}).get("M2_5D", {}).get("rel_xsec_tot_pct")) for s in schemes]
        t235_30 = [_safe_float(xsec30_by_scheme.get(s, {}).get("matrix_M1M2_Cons5D", {}).get("M2_5D", {}).get("rel_xsec_tot_pct")) for s in schemes]
        m1_233 = [S233_REF_TOT35_M1_PCT.get(s, float("nan")) for s in schemes]
        m1_235_35 = [_safe_float(xsec35_by_scheme[s].get("matrix_M1M2_Cons5D", {}).get("M1_Cons", {}).get("rel_xsec_tot_pct")) for s in schemes]
        m1_235_30 = [_safe_float(xsec30_by_scheme.get(s, {}).get("matrix_M1M2_Cons5D", {}).get("M1_Cons", {}).get("rel_xsec_tot_pct")) for s in schemes]

        ok_t233 = np.isfinite(t233)
        if np.any(ok_t233):
            ax01.bar(xs[ok_t233] - 0.25, np.asarray(t233)[ok_t233], width=0.24, color=OKABE_ITO["gray"], edgecolor=OKABE_ITO["black"], label="S233 35b M2_5D")
        ax01.bar(xs, t235_35, width=0.24, color=OKABE_ITO["blue"], edgecolor=OKABE_ITO["black"], label="S235 35b M2_5D")
        ok30 = np.isfinite(t235_30)
        if np.any(ok30):
            ax01.bar(xs[ok30] + 0.25, np.asarray(t235_30)[ok30], width=0.24, color=OKABE_ITO["sky"], edgecolor=OKABE_ITO["black"], label="S235 30b M2_5D")
        ok_m1_233 = np.isfinite(m1_233)
        if np.any(ok_m1_233):
            ax01.scatter(xs[ok_m1_233] - 0.25, np.asarray(m1_233)[ok_m1_233], marker="^", s=34, color=OKABE_ITO["vermilion"], zorder=5, label="S233 35b M1_Cons")
        ok_m1_35 = np.isfinite(m1_235_35)
        if np.any(ok_m1_35):
            ax01.scatter(xs[ok_m1_35], np.asarray(m1_235_35)[ok_m1_35], marker="D", s=32, color=OKABE_ITO["orange"], edgecolor=OKABE_ITO["black"], lw=0.5, zorder=5, label="S235 35b M1_Cons")
        ok_m1_30 = np.isfinite(m1_235_30)
        if np.any(ok_m1_30):
            ax01.scatter(xs[ok_m1_30] + 0.25, np.asarray(m1_235_30)[ok_m1_30], marker="v", s=32, color=OKABE_ITO["purple"], edgecolor=OKABE_ITO["black"], lw=0.5, zorder=5, label="S235 30b M1_Cons")
        ax01.set_xticks(xs)
        ax01.set_xticklabels(schemes, rotation=15)
        ax01.set_ylabel(r"$\sigma_{\mathrm{tot}}\ [\%]$")
        ax01.set_title(r"Total Cross-Section Uncertainty ($M2\_5D$ & $M1\_Cons$)")
        ax01.legend(frameon=True, loc="best", ncol=2, fontsize=7.0)

        # (1,0) 6/6 Fake-Data Closure Pulls for ref_sch (35b & 30b)
        f6_35 = xsec35_by_scheme[ref_sch].get("fake_data_6_closures", {}).get("by_model", {})
        f6_30 = xsec30_by_scheme.get(ref_sch, {}).get("fake_data_6_closures", {}).get("by_model", {})
        m_names = list(f6_35.keys())
        xm = np.arange(len(m_names), dtype=np.float64)
        p35 = [_safe_float(f6_35[m].get("pull_sigma")) for m in m_names]
        p30 = [_safe_float(f6_30.get(m, {}).get("pull_sigma")) for m in m_names]
        ax10.axhspan(-0.6, 0.6, color=OKABE_ITO["green"], alpha=0.16, label=r"$\pm 0.6\sigma$ Closure Gate")
        ax10.axhline(0.0, color=OKABE_ITO["black"], lw=0.9, ls="--")
        if m_names:
            ax10.bar(xm - 0.17, p35, width=0.32, color=OKABE_ITO["blue"], edgecolor=OKABE_ITO["black"], label="35-bin")
            ok_p30 = np.isfinite(p30)
            if np.any(ok_p30):
                ax10.bar(xm[ok_p30] + 0.17, np.asarray(p30)[ok_p30], width=0.32, color=OKABE_ITO["sky"], edgecolor=OKABE_ITO["black"], label="30-bin")
            ax10.set_xticks(xm)
            ax10.set_xticklabels([m.split("_", 1)[0] for m in m_names])
        ax10.set_ylabel(r"$\mathrm{Closure\ Pull}\ [\sigma]$")
        ax10.set_title(rf"6/6 Out-of-Model Fake-Data Closures ({ref_sch})")
        ax10.legend(frameon=True, loc="best")

        # (1,1) EW numubar/numu ratios precision (tot_rel_pct & syst_cancel_frac_pct)
        ew = xsec35_by_scheme[ref_sch].get("matrix_M1M2_Cons5D", {}).get("M2_5D", {}).get("ew_ratios", {})
        ew_keys = [k for k in ew.keys() if math.isfinite(_safe_float(ew[k].get("tot_rel_pct")))]
        xew = np.arange(len(ew_keys), dtype=np.float64)
        if ew_keys:
            ew_st = [_safe_float(ew[k].get("stat_rel_pct")) for k in ew_keys]
            ew_to = [_safe_float(ew[k].get("tot_rel_pct")) for k in ew_keys]
            ax11.bar(xew - 0.17, ew_st, width=0.32, color=OKABE_ITO["sky"], edgecolor=OKABE_ITO["black"], label="Stat")
            ax11.bar(xew + 0.17, ew_to, width=0.32, color=OKABE_ITO["blue"], edgecolor=OKABE_ITO["black"], label="Stat + Syst")
            ax11.set_xticks(xew)
            ax11.set_xticklabels([k.replace("_GeV", "").replace("_", "\n") for k in ew_keys])
        ax11.set_ylabel(r"$\mathrm{Rel.\ Unc.\ on}\ R = \sigma(\bar{\nu}_\mu)/\sigma(\nu_\mu)\ [\%]$")
        ax11.set_title(rf"EW $\bar{{\nu}}_\mu / \nu_\mu$ Ratio Precision ({ref_sch}, 35b)")
        ax11.legend(frameon=True, loc="best")

        return _save_pdf_and_png_atomic(fig, out_pdf)
    finally:
        plt.close(fig)


def export_all_s235_p4_plots(
    *,
    xsec35_by_scheme: Mapping[str, Mapping[str, Any]],
    xsec30_by_scheme: Mapping[str, Mapping[str, Any]],
    null500_payload: Mapping[str, Any],
    out_dir: Path = DEFAULT_S235_PLOTS_DIR,
) -> dict[str, Any]:
    """
    Fail-closed Pillar 4 figure exporter: audits EVERY payload BEFORE creating `out_dir`,
    then atomically writes `fig07`–`fig10` (`.pdf` + `.png`) and `s235_p4_plots_manifest.json`.
    """
    if not xsec35_by_scheme:
        raise ValueError("xsec35_by_scheme must be non-empty!")
    assert_payload_safe_s235(null500_payload, "export_p4:null500")
    for sch, p in xsec35_by_scheme.items():
        assert_payload_safe_s235(p, f"export_p4:35:{sch}")
    for sch, p in xsec30_by_scheme.items():
        assert_payload_safe_s235(p, f"export_p4:30:{sch}")

    ref_m10 = xsec35_by_scheme.get("M10-Opt", next(iter(xsec35_by_scheme.values())))
    ref_m9 = xsec35_by_scheme.get("M9-Hybrid")

    out_dir.mkdir(parents=True, exist_ok=True)
    f07_pdf, f07_png = plot_fig07_cat_a2_rho_info_closure(
        ref_m10, out_dir / "fig07_p4_cat_a2_rho_info_closure.pdf", xsec35_m9=ref_m9
    )
    f08_pdf, f08_png = plot_fig08_altg4_eb_conservation(
        xsec35_by_scheme, null500_payload, out_dir / "fig08_p4_altg4_eb_conservation.pdf"
    )
    f09_pdf, f09_png = plot_fig09_kkt_1000_closure(
        xsec35_by_scheme, xsec30_by_scheme, out_dir / "fig09_p4_kkt_1000_closure.pdf"
    )
    f10_pdf, f10_png = plot_fig10_final_xsec_syst_budget(
        xsec35_by_scheme, xsec30_by_scheme, out_dir / "fig10_p4_final_xsec_syst_budget.pdf"
    )

    manifest = {
        "schema_version": SCHEMA_VERSION_S235,
        "stage_version": STAGE_VERSION_S235,
        "blinding_guard_version": BLINDING_GUARD_VERSION_S235,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "figures": {
            "fig07": {"pdf": str(f07_pdf), "png": str(f07_png)},
            "fig08": {"pdf": str(f08_pdf), "png": str(f08_png)},
            "fig09": {"pdf": str(f09_pdf), "png": str(f09_png)},
            "fig10": {"pdf": str(f10_pdf), "png": str(f10_png)},
        },
    }
    write_json_atomic_s235(out_dir / "s235_p4_plots_manifest.json", manifest)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 235 Track 4 Pillar-4 Publication Plotter (fig07-fig10)")
    ap.add_argument("--xsec-dir", type=Path, default=REPO_DIR / "workbook" / "stage235_study" / "xsec")
    ap.add_argument("--null500-json", type=Path, default=None)
    ap.add_argument("--schemes", default=",".join(S235_SIX_SCHEMES))
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_S235_PLOTS_DIR)
    args = ap.parse_args(argv)

    x35: dict[str, dict[str, Any]] = {}
    x30: dict[str, dict[str, Any]] = {}
    for raw_sch in [s.strip() for s in str(args.schemes).split(",") if s.strip()]:
        sch = canonicalize_s233_scheme_tag(raw_sch)
        st = sch.replace("-", "_")
        p35 = args.xsec_dir / f"s235_xsec_{st}_35bin.json"
        p30 = args.xsec_dir / f"s235_xsec_{st}_30bin.json"
        if p35.is_file():
            x35[sch] = json.loads(p35.read_text(encoding="utf-8"))
        if p30.is_file():
            x30[sch] = json.loads(p30.read_text(encoding="utf-8"))
    if not x35:
        raise FileNotFoundError(f"No s235_xsec_*_35bin.json found in {args.xsec_dir}")

    if args.null500_json is not None:
        if not args.null500_json.is_file():
            raise FileNotFoundError(f"--null500-json not found: {args.null500_json}")
        null_p = json.loads(args.null500_json.read_text(encoding="utf-8"))
    else:
        p_null = args.xsec_dir / "s235_altg4_null500.json"
        if p_null.is_file():
            null_p = json.loads(p_null.read_text(encoding="utf-8"))
        else:
            null_p = {
                "blinding_leaked_data_2526": 0,
                "data_2526_sr_rows": 0,
                "s235_null_samples_pct": [],
                "s233_legacy_null_samples_pct": [],
            }

    man = export_all_s235_p4_plots(
        xsec35_by_scheme=x35,
        xsec30_by_scheme=x30,
        null500_payload=null_p,
        out_dir=args.out_dir,
    )
    print(f"[s235_p4_plots] Wrote 4 figures (PDF+PNG) to {args.out_dir} ({len(man['figures'])} figs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
