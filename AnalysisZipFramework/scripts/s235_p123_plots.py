#!/usr/bin/env python3
"""
s235_p123_plots.py — Stage 235 Track 2 Publication-Grade Vector PDF + 300-DPI PNG
Figure Generator for Pillars 1, 2 & 3 (`fig01`–`fig06`) under `workbook/stage235_study/plots/`.

Generated Figures (PDF + 300-DPI PNG + `s235_p123_plots_manifest.json`):
  1. `fig01_p1_5yr_schemes_abcd.{pdf,png}`        : 5-yr `dqop/dty4`, `dz_opt(y)` (exact single-sample
                                                    errors), Scheme A/B/C/D tomography & Gate P1 scorecard.
  2. `fig02_p1_mc_truth_year_residual.{pdf,png}`  : `8x5` `p x |ty|` heatmaps of `Delta IQR68`,
                                                    `<p_reco/p_true - 1>`, and `Delta q_misID` vs `dz_inj`.
  3. `fig03_p2_exp2a_dual_env_cliffs.{pdf,png}`   : `env=2.0` vs `7.0 mm` 19-pt `dz_cool` scan (`side=0`
                                                    vs `side=1`, `x_F<0/>0`, `Delta_nav_skip`, `road_out`).
  4. `fig04_p2_exp2b_5iter_convergence.{pdf,png}` : `Iter 0 -> 5` trajectories across 3 seeds x 4 modes
                                                    (`fixed5`, `free6-raw`, `free6-dqop`, `legacy-rx`).
  5. `fig05_p2_exp2c_safe_phase_diagram.{pdf,png}`: 2D `(envMargin, dz_cool)` analytic 4-barrier safe
                                                    phase diagram + Exp 2A cliffs + `6x6` corr/VIF heatmap.
  6. `fig06_p3_g4_overlap_and_finfo_proof.{pdf,png}`: `Emulsion`/`VetoNu`/`IFT`/`Trench` overlap schematic
                                                    + `3B-TargetExit`/`3B-GenieCC` raw `f_info` vs `rho_info`.

Hard Invariants:
  - All 8 single-thread CPU env vars pinned to `"1"` and `MPLBACKEND="Agg"` BEFORE `numpy`/`matplotlib`.
  - ZERO `ROOT` or `uproot` imports.
  - Pre-`mkdir` recursive `NoRedQBlindingGuard-v3.2` + Gate A2 validation on all loaded JSONs.
  - Atomic writes (`allow_nan=False` for JSON; `.tmp` + `os.replace` for PDF/PNG); honest unmeasured panels.
"""

from __future__ import annotations

import os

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
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPTS_DIR.parent.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from s234_tracking_tomography_analyzer import (  # noqa: E402
    assert_gate_a2_noredq_s234,
    assert_zero_int_strict,
)
from s234_worker_compact_vault import GUARD_VERSION, SCHEMA_VERSION  # noqa: E402
from s235_compact_merge import write_json_atomic_strict  # noqa: E402
from s235_p123_analysis import (  # noqa: E402
    DEFAULT_ANALYSIS_DIR,
    P1_P_BINS_8,
    P1_TY_BINS_5_MRAD,
    compute_acts_4barrier_safe_bounds,
)
from s235_p12_condor_submit import P1_MC_INJ_GRID  # noqa: E402

DEFAULT_PLOTS_DIR = REPO_DIR / "workbook" / "stage235_study" / "plots"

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


def _configure_matplotlib() -> Any:
    import matplotlib  # type: ignore

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore

    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.size": 9.2,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.0,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "axes.grid": True,
        "grid.alpha": 0.24,
        "text.usetex": False,
        "mathtext.fontset": "dejavusans",
    })
    return plt


def _sf(v: Any) -> float:
    if v is None or isinstance(v, bool):
        return float("nan")
    try:
        fv = float(v)
        return fv if math.isfinite(fv) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _audit_json_recursive(obj: Any, label: str) -> None:
    if isinstance(obj, Mapping):
        # Allow explicit legacy geometry span key "safe_width_mm" while keeping all other *width* keys blocked
        keys_check = [str(k) for k in obj.keys() if str(k) != "safe_width_mm"]
        assert_gate_a2_noredq_s234(keys_check, label=label)
        if "blinding_leaked_data_2526" in obj:
            assert_zero_int_strict(obj["blinding_leaked_data_2526"], "blinding_leaked_data_2526", label)
        if "data_2526_sr_rows" in obj:
            assert_zero_int_strict(obj["data_2526_sr_rows"], "data_2526_sr_rows", label)
        for v in obj.values():
            _audit_json_recursive(v, label)
    elif isinstance(obj, list):
        for elem in obj:
            _audit_json_recursive(elem, label)


def _load_audited_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"Expected JSON object in {path}")
    # Unconditional top-level blinding counters (fail-closed if omitted!)
    assert_zero_int_strict(doc.get("blinding_leaked_data_2526"), "blinding_leaked_data_2526", str(path))
    assert_zero_int_strict(doc.get("data_2526_sr_rows"), "data_2526_sr_rows", str(path))
    _audit_json_recursive(doc, str(path))
    return doc


def _max_excess_directional_nav_skip(
    colls: Mapping[str, Any],
    base_colls: Mapping[str, Any],
) -> float:
    """Compute max_{dir in (Bi, Fwd, Bwd)} (delta_nav_skip(dz, dir) - delta_nav_skip(0.0, dir))."""
    diffs: list[float] = []
    for cname in ("CKF_4ST_Bi", "CKF_4ST_Fwd", "CKF_4ST_Bwd"):
        cur = _sf(colls.get(cname, {}).get("delta_nav_skip"))
        ref = _sf(base_colls.get(cname, {}).get("delta_nav_skip"))
        if math.isfinite(cur) and math.isfinite(ref):
            diffs.append(cur - ref)
    return max(diffs) if diffs else float("nan")


def _save_fig_atomic_dual(fig: Any, out_dir: Path, stem: str) -> dict[str, str]:
    """Save figure atomically to both vector PDF and 300-DPI PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}
    for ext in ("pdf", "png"):
        dst = out_dir / f"{stem}.{ext}"
        tmp = out_dir / f".tmp_{stem}.{os.getpid()}.{ext}"
        try:
            fig.savefig(str(tmp), format=ext, dpi=300, bbox_inches="tight")
            os.replace(tmp, dst)
        finally:
            tmp.unlink(missing_ok=True)
        saved[ext] = str(dst)
    return saved


def _annotate_unmeasured(ax: Any, msg: str = "Data not yet measured") -> None:
    ax.text(
        0.5, 0.5, msg, transform=ax.transAxes,
        ha="center", va="center", fontsize=9.5, color=OKABE_ITO["gray"],
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F4F4F4", "edgecolor": "#CCCCCC"},
    )


# ---------------------------------------------------------------------------
# Figure 1: Pillar 1 5-Year Scheme A/B/C/D & Gate P1 Scorecard
# ---------------------------------------------------------------------------

def plot_fig01_p1_schemes(
    plt: Any,
    p1_doc: Mapping[str, Any] | None,
    gate_p1: Mapping[str, Any] | None,
    out_dir: Path,
) -> dict[str, str]:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
    years = ["2022", "2023", "2024", "2025", "2026"]
    x_yr = np.arange(len(years), dtype=np.float64)

    # Panel (a): dqop/dty4 across Schemes A, B, C, D
    ax = axes[0, 0]
    if p1_doc and p1_doc.get("per_year"):
        offsets = {"A": -0.18, "B": -0.06, "C": +0.06, "D": +0.18}
        colors = {"A": OKABE_ITO["vermilion"], "B": OKABE_ITO["blue"], "C": OKABE_ITO["green"], "D": OKABE_ITO["purple"]}
        any_pt = False
        for sk in ("A", "B", "C", "D"):
            ys, es = [], []
            for y in years:
                sc = p1_doc["per_year"].get(y, {}).get("schemes", {}).get(sk, {})
                bi = sc.get("collections", {}).get("CKF_4ST_Bi", {}) if sc.get("measured") else {}
                ys.append(_sf(bi.get("dqop_dty4")) * 1e3)
                es.append(_sf(bi.get("dqop_dty4_err")) * 1e3)
            ys_a, es_a = np.array(ys), np.array(es)
            m = np.isfinite(ys_a)
            if np.any(m):
                any_pt = True
                ax.errorbar(
                    x_yr[m] + offsets[sk], ys_a[m], yerr=np.where(np.isfinite(es_a[m]), es_a[m], 0.0),
                    fmt="o", ms=5.0, capsize=2.8, color=colors[sk], label=f"Scheme {sk}",
                )
        ax.axhline(0.0, color=OKABE_ITO["black"], ls="--", lw=0.9)
        if not any_pt:
            _annotate_unmeasured(ax, "Wave 2A vaults pending")
        else:
            ax.legend(loc="best", frameon=True)
    else:
        _annotate_unmeasured(ax, "s235_p1_schemes_abcd.json missing")
    ax.set_xticks(x_yr)
    ax.set_xticklabels(years)
    ax.set_ylabel(r"$\mathrm{d}(q/p)_{43}/\mathrm{d}t_{y,4}\;[10^{-3}\,\mathrm{GeV}^{-1}/\mathrm{rad}]$")
    ax.set_title(r"(a) 5-Year $\mathrm{dqop}/\mathrm{d}t_{y,4}$ Across Schemes A/B/C/D (0 SR)")

    # Panel (b): Unbiased single-sample dz_opt(year) vs -27.000 mm
    ax = axes[0, 1]
    if p1_doc and p1_doc.get("per_year"):
        dz_o, dz_e = [], []
        for y in years:
            ss = p1_doc["per_year"].get(y, {}).get("single_sample_dz_opt", {})
            dz_o.append(_sf(ss.get("dz_opt_mm")))
            dz_e.append(_sf(ss.get("sigma_dz_mm")))
        dz_o_a, dz_e_a = np.array(dz_o), np.array(dz_e)
        m = np.isfinite(dz_o_a)
        if np.any(m):
            ax.errorbar(
                x_yr[m], dz_o_a[m], yerr=np.where(np.isfinite(dz_e_a[m]), dz_e_a[m], 0.0),
                fmt="s", ms=6.0, capsize=3.5, color=OKABE_ITO["blue"], label=r"Single-sample $dz_{\mathrm{opt}}(y)$",
            )
            ax.axhline(-27.000, color=OKABE_ITO["green"], ls="-", lw=1.3, label=r"Scheme B ($-27.000\,\mathrm{mm}$)")
            ax.axhspan(-27.750, -26.250, color=OKABE_ITO["green"], alpha=0.14, label=r"$\pm 0.75\,\mathrm{mm}$ YETS band")
            ax.legend(loc="best", frameon=True)
        else:
            _annotate_unmeasured(ax, "Wave 2A vaults pending")
    else:
        _annotate_unmeasured(ax, "s235_p1_schemes_abcd.json missing")
    ax.set_xticks(x_yr)
    ax.set_xticklabels(years)
    ax.set_ylabel(r"$dz_{\mathrm{opt}}\;[\mathrm{mm}]$")
    ax.set_title(r"(b) Exact Single-Sample $dz_{\mathrm{opt}}(\mathrm{year})$ (2022–2026)")

    # Panel (c): Delta chi2_43 parity across Schemes A/B/C/D
    ax = axes[1, 0]
    if p1_doc and p1_doc.get("per_year"):
        offsets = {"A": -0.18, "B": -0.06, "C": +0.06, "D": +0.18}
        colors = {"A": OKABE_ITO["vermilion"], "B": OKABE_ITO["blue"], "C": OKABE_ITO["green"], "D": OKABE_ITO["purple"]}
        any_pt = False
        for sk in ("A", "B", "C", "D"):
            ys, es = [], []
            for y in years:
                sc = p1_doc["per_year"].get(y, {}).get("schemes", {}).get(sk, {})
                bi = sc.get("collections", {}).get("CKF_4ST_Bi", {}) if sc.get("measured") else {}
                ys.append(_sf(bi.get("delta_chi2_43")))
                es.append(_sf(bi.get("delta_chi2_43_err")))
            ys_a, es_a = np.array(ys), np.array(es)
            m = np.isfinite(ys_a)
            if np.any(m):
                any_pt = True
                ax.errorbar(
                    x_yr[m] + offsets[sk], ys_a[m], yerr=np.where(np.isfinite(es_a[m]), es_a[m], 0.0),
                    fmt="o", ms=5.0, capsize=2.6, color=colors[sk], label=f"Scheme {sk}",
                )
        if any_pt:
            ax.legend(loc="best", frameon=True)
        else:
            _annotate_unmeasured(ax, "Wave 2A vaults pending")
    else:
        _annotate_unmeasured(ax, "s235_p1_schemes_abcd.json missing")
    ax.set_xticks(x_yr)
    ax.set_xticklabels(years)
    ax.set_ylabel(r"$\langle \Delta\chi^2_{43} \rangle$")
    ax.set_title(r"(c) Tracking $\Delta\chi^2_{43}$ Across Schemes A/B/C/D")

    # Panel (d): Gate P1 Decision Scorecard
    ax = axes[1, 1]
    ax.axis("off")
    if gate_p1:
        gates = gate_p1.get("gates", {})
        w_scheme = str(gate_p1.get("winning_scheme", "?"))
        all_5yr = bool(gate_p1.get("all_5yr_measured", False))
        w_label = (
            w_scheme
            if (all_5yr or ("PENDING" in w_scheme) or ("FAILED" in w_scheme))
            else f"{w_scheme} (PENDING)"
        )
        lines = [
            f"Gate P1 Winning Scheme:  {w_label}",
            f"apply_yets_sigma_mm:     {gate_p1.get('apply_yets_sigma_mm', 'N/A')} mm",
            f"All 5 Years Measured:    {all_5yr}",
            "",
            "Sequential Gate Checklist:",
        ]
        for gk, gv in gates.items():
            st_str = "PASS" if gv.get("pass") else "FAIL / PENDING"
            lines.append(f"  - {gk}: {st_str}")
        ax.text(
            0.03, 0.94, "\n".join(lines), transform=ax.transAxes,
            va="top", ha="left", family="monospace", fontsize=8.4,
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F8FAFC", "edgecolor": OKABE_ITO["blue"]},
        )
    else:
        _annotate_unmeasured(ax, "s235_gate_p1_decision.json missing")
    ax.set_title("(d) Pre-Registered Gate P1 Scorecard")

    fig.suptitle("Stage 235 Pillar 1: Apples-to-Apples Scheme A vs B vs C vs D (2022–2026, 0 SR)", y=0.99)
    fig.tight_layout()
    saved = _save_fig_atomic_dual(fig, out_dir, "fig01_p1_5yr_schemes_abcd")
    plt.close(fig)
    return saved


# ---------------------------------------------------------------------------
# Figure 2: Pillar 1 MC Truth Year-Residual Offset Injection (8x5 Heatmaps)
# ---------------------------------------------------------------------------

def plot_fig02_p1_mc_truth(
    plt: Any,
    p1_doc: Mapping[str, Any] | None,
    out_dir: Path,
) -> dict[str, str]:
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.6))
    mc_pts = (p1_doc or {}).get("mc_truth_injection", {})
    p_labels = [x[2] for x in P1_P_BINS_8]
    ty_labels = [x[2] for x in P1_TY_BINS_5_MRAD]

    ref = mc_pts.get("0000", {})
    pt_p1 = mc_pts.get("p0100", {})
    hm_axes = (axes[0, 0], axes[0, 1], axes[1, 0])
    if ref.get("measured") and pt_p1.get("measured"):
        g0 = ref["mc_truth"]["grid_8x5"]
        g1 = pt_p1["mc_truth"]["grid_8x5"]
        mat_diqr = np.full((len(p_labels), len(ty_labels)), np.nan)
        mat_pbias = np.full((len(p_labels), len(ty_labels)), np.nan)
        mat_dqm = np.full((len(p_labels), len(ty_labels)), np.nan)
        for i in range(len(p_labels)):
            for j in range(len(ty_labels)):
                r0 = _sf(g0[i][j].get("iqr68_dqop"))
                r1 = _sf(g1[i][j].get("iqr68_dqop"))
                if math.isfinite(r0) and r0 > 0.0 and math.isfinite(r1):
                    mat_diqr[i, j] = 100.0 * (r1 - r0) / r0
                pb = g1[i][j].get("median_rel_p_bias", g1[i][j].get("mean_rel_p_bias"))
                mat_pbias[i, j] = 100.0 * _sf(pb)
                q0, q1 = _sf(g0[i][j].get("q_misid")), _sf(g1[i][j].get("q_misid"))
                if math.isfinite(q0) and math.isfinite(q1):
                    mat_dqm[i, j] = 100.0 * (q1 - q0)

        for ax, mat, ttl, cmap, sym_zero in (
            (hm_axes[0], mat_diqr, r"(a) $\Delta\mathrm{IQR}_{68}/\mathrm{IQR}_{68}(0)\;[\%]$ ($\delta z = +1\,\mathrm{mm}$)", "RdBu_r", True),
            (hm_axes[1], mat_pbias, r"(b) Median $(p_{\mathrm{reco}}/p_{\mathrm{true}} - 1)\;[\%]$ ($\delta z = +1\,\mathrm{mm}$)", "RdBu_r", True),
            (hm_axes[2], mat_dqm, r"(c) $\Delta q_{\mathrm{misID}}\;[\mathrm{pp}]$ ($\delta z = +1\,\mathrm{mm}$)", "viridis", False),
        ):
            kw: dict[str, Any] = {"aspect": "auto", "origin": "lower", "cmap": cmap}
            if sym_zero and np.any(np.isfinite(mat)):
                vabs = max(float(np.nanmax(np.abs(mat))), 1.0e-4)
                kw["vmin"] = -vabs
                kw["vmax"] = +vabs
            im = ax.imshow(mat, **kw)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_xticks(np.arange(len(ty_labels)))
            ax.set_xticklabels(ty_labels, rotation=30)
            ax.set_yticks(np.arange(len(p_labels)))
            ax.set_yticklabels(p_labels)
            ax.set_xlabel(r"$|t_y|\;[\mathrm{mrad}]$")
            ax.set_ylabel(r"$p_{\mathrm{true}}\;[\mathrm{GeV}]$")
            ax.set_title(ttl)
            ax.grid(False)
    else:
        for ax, ttl in zip(
            hm_axes,
            (
                r"(a) $\Delta\mathrm{IQR}_{68}/\mathrm{IQR}_{68}(0)$ ($\delta z=+1\,\mathrm{mm}$)",
                r"(b) Median $(p_{\mathrm{reco}}/p_{\mathrm{true}} - 1)$ ($\delta z=+1\,\mathrm{mm}$)",
                r"(c) $\Delta q_{\mathrm{misID}}$ ($\delta z=+1\,\mathrm{mm}$)",
            ),
        ):
            _annotate_unmeasured(ax, "Wave 2A MC truth injection pending")
            ax.set_title(ttl)

    # Panel (d): Scan vs dz_inj in [-2, +2] mm (+ -27.0 mm benchmark callout)
    ax = axes[1, 1]
    if ref.get("measured"):
        ref_mc = ref["mc_truth"]
        dz_xs, max_diqr_pct, genie_dqm_pp = [], [], []
        m27_summary: tuple[float, float] | None = None
        for _, _, dz_tag, dz_val in P1_MC_INJ_GRID:
            pt = mc_pts.get(dz_tag, {})
            if not pt.get("measured"):
                continue
            cur = pt["mc_truth"]
            rels = []
            for (_, _, plbl) in P1_P_BINS_8:
                r0 = _sf(ref_mc["by_p_bin"][plbl].get("iqr68_dqop"))
                r1 = _sf(cur["by_p_bin"][plbl].get("iqr68_dqop"))
                if math.isfinite(r0) and r0 > 0.0 and math.isfinite(r1):
                    rels.append(100.0 * abs((r1 - r0) / r0))
            mdiqr = max(rels) if rels else float("nan")
            dqm = 100.0 * abs(_sf(cur.get("genie_weighted_q_misid")) - _sf(ref_mc.get("genie_weighted_q_misid")))
            if dz_tag == "m2700":
                m27_summary = (mdiqr, dqm)
            else:
                dz_xs.append(float(dz_val))
                max_diqr_pct.append(mdiqr)
                genie_dqm_pp.append(dqm)
        if dz_xs:
            order = np.argsort(dz_xs)
            xz = np.asarray(dz_xs)[order]
            yi = np.asarray(max_diqr_pct)[order]
            yq = np.asarray(genie_dqm_pp)[order]
            ax.plot(xz, yi, "o-", color=OKABE_ITO["blue"], ms=5.0, label=r"$\max_p |\Delta\mathrm{IQR}_{68}|/\mathrm{IQR}_{68}(0)\;[\%]$")
            ax.axhline(1.5, color=OKABE_ITO["blue"], ls=":", lw=1.0, label=r"Gate P1-2(ii) $1.5\%$ bound")
            yi_max = float(np.nanmax(yi)) if np.any(np.isfinite(yi)) else 4.5
            ax.set_ylim(-0.25, max(5.6, yi_max * 1.26))
            ax2 = ax.twinx()
            ax2.plot(xz, yq, "s--", color=OKABE_ITO["vermilion"], ms=4.5, label=r"GENIE $|\Delta q_{\mathrm{misID}}|\;[\mathrm{pp}]$")
            ax2.axhline(0.1, color=OKABE_ITO["vermilion"], ls=":", lw=1.0)
            yq_max = float(np.nanmax(yq)) if np.any(np.isfinite(yq)) else 0.1
            ax2.set_ylim(-0.005, max(0.122, yq_max * 1.25))
            ax2.set_ylabel(r"GENIE $|\Delta q_{\mathrm{misID}}|\;[\mathrm{pp}]$", color=OKABE_ITO["vermilion"])
            ax2.tick_params(axis="y", labelcolor=OKABE_ITO["vermilion"])
            if m27_summary is not None and math.isfinite(m27_summary[0]):
                ax2.text(
                    0.03, 0.97,
                    f"Benchmark dz=-27 mm:\nmax|dIQR68|={m27_summary[0]:.1f}%, d(q_misID)={m27_summary[1]:.2f} pp",
                    transform=ax2.transAxes, va="top", ha="left", fontsize=7.5,
                    bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FFF7ED", "edgecolor": OKABE_ITO["orange"]},
                )
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax2.legend(
                h1 + h2, l1 + l2,
                loc="upper center", bbox_to_anchor=(0.50, 0.79),
                frameon=True, framealpha=0.95, fontsize=7.2,
            )
        else:
            _annotate_unmeasured(ax, "Wave 2A dz_inj scan points pending")
    else:
        _annotate_unmeasured(ax, "Wave 2A MC truth injection pending")
    ax.set_xlabel(r"Injected Residual $\delta z_{\mathrm{inj}}\;[\mathrm{mm}]$")
    ax.set_ylabel(r"$\max_p |\Delta\mathrm{IQR}_{68}|/\mathrm{IQR}_{68}(0)\;[\%]$", color=OKABE_ITO["blue"])
    ax.set_title(r"(d) MC Truth Degradation vs $\delta z_{\mathrm{inj}} \in [-2,+2]\,\mathrm{mm}$ (& $-27\,\mathrm{mm}$)")

    fig.suptitle(r"Stage 235 Pillar 1: MC Truth $p \times |t_y|$ Year-Residual Sensitivity ($\mathrm{env}=7.0\,\mathrm{mm}$)", y=0.99)
    fig.tight_layout()
    saved = _save_fig_atomic_dual(fig, out_dir, "fig02_p1_mc_truth_year_residual")
    plt.close(fig)
    return saved


# ---------------------------------------------------------------------------
# Figure 3: Pillar 2 Exp 2A Dual-Envelope COOL dz_cool Cliffs
# ---------------------------------------------------------------------------

def plot_fig03_p2_exp2a_cliffs(
    plt: Any,
    exp2a_doc: Mapping[str, Any] | None,
    out_dir: Path,
) -> dict[str, str]:
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.0))
    sample_data = (exp2a_doc or {}).get("samples", {}).get("016661", {})

    panels = [
        (axes[0, 0], "e20", "CKF_4ST_Fwd", r"(a) $\mathrm{env}=2.0\,\mathrm{mm}$: Fwd Hit Eff (side=0 vs side=1)"),
        (axes[0, 1], "e20", "CKF_4ST_Bwd", r"(b) $\mathrm{env}=2.0\,\mathrm{mm}$: Bwd Hit Eff (side=0 vs side=1)"),
        (axes[1, 0], "e70", "CKF_4ST_Bi",  r"(c) $\mathrm{env}=7.0\,\mathrm{mm}$: Bi Hit Eff (side=0 vs side=1)"),
    ]
    for ax, etag, cname, ttl in panels:
        pts = sample_data.get(etag, {}).get("points", [])
        xs, s0_neg, s0_pos, s1_all = [], [], [], []
        for p in pts:
            if not p.get("measured"):
                continue
            sq = p["tracking"]["collections"].get(cname, {}).get("side_quad_hit_eff", {})
            xs.append(_sf(p["dz_cool_mm"]))
            s0_neg.append(_sf(sq.get("side0_x_neg")))
            s0_pos.append(_sf(sq.get("side0_x_pos")))
            s1_all.append(_sf(sq.get("side1_all")))
        if xs:
            ax.plot(xs, s0_neg, "o-", color=OKABE_ITO["vermilion"], ms=4.5, label=r"$\mathrm{side}=0\;(\mathrm{Pl0,2,4}),\;x_F<0$")
            ax.plot(xs, s0_pos, "s--", color=OKABE_ITO["orange"], ms=4.2, label=r"$\mathrm{side}=0\;(\mathrm{Pl0,2,4}),\;x_F>0$")
            ax.plot(xs, s1_all, "^-", color=OKABE_ITO["blue"], ms=4.2, label=r"$\mathrm{side}=1\;(\mathrm{Pl1,3,5})$")
            ax.axvspan(-2.0, +2.0, color=OKABE_ITO["green"], alpha=0.10, label=r"$\pm 2\,\mathrm{mm}$ window")
            ax.legend(loc="lower center", frameon=True)
        else:
            _annotate_unmeasured(ax, "Wave 2B Exp 2A vaults pending")
        ax.set_xlabel(r"$dz_{\mathrm{cool}}\;[\mathrm{mm}]$")
        ax.set_ylabel("Live-Wafer Hit Efficiency")
        ax.set_title(ttl)

    # Panel (d): Directional Fwd/Bwd & Bi Silent Navigator Skip (Delta_nav_skip = geoH - tsosH) & road_out
    ax = axes[1, 1]
    any_d = False
    for etag, col, lbl in (("e20", OKABE_ITO["vermilion"], r"$\mathrm{env}=2.0\,\mathrm{mm}$"),
                           ("e70", OKABE_ITO["blue"], r"$\mathrm{env}=7.0\,\mathrm{mm}$")):
        pts = sample_data.get(etag, {}).get("points", [])
        xs, nav_bi, nav_fwd, nav_bwd, roads = [], [], [], [], []
        for p in pts:
            if not p.get("measured"):
                continue
            colls = p["tracking"]["collections"]
            xs.append(_sf(p["dz_cool_mm"]))
            nav_bi.append(_sf(colls.get("CKF_4ST_Bi", {}).get("delta_nav_skip")))
            nav_fwd.append(_sf(colls.get("CKF_4ST_Fwd", {}).get("delta_nav_skip")))
            nav_bwd.append(_sf(colls.get("CKF_4ST_Bwd", {}).get("delta_nav_skip")))
            roads.append(_sf(colls.get("CKF_4ST_Bi", {}).get("road_out")))
        if xs:
            any_d = True
            ax.plot(xs, nav_fwd, "^--", color=col, ms=3.8, alpha=0.85, label=lbl + r" Fwd $\Delta_{\mathrm{nav\_skip}}$")
            ax.plot(xs, nav_bwd, "v-.", color=col, ms=3.8, alpha=0.85, label=lbl + r" Bwd $\Delta_{\mathrm{nav\_skip}}$")
            ax.plot(xs, nav_bi, "o-", color=col, ms=4.2, label=lbl + r" Bi $\Delta_{\mathrm{nav\_skip}}$")
            ax.plot(xs, roads, "s:", color=col, ms=3.4, alpha=0.65, label=lbl + r" Bi $\mathrm{road\_out}$")
    if any_d:
        ax.legend(loc="best", frameon=True, ncol=2, fontsize=6.6)
    else:
        _annotate_unmeasured(ax, "Wave 2B Exp 2A vaults pending")
    ax.set_xlabel(r"$dz_{\mathrm{cool}}\;[\mathrm{mm}]$")
    ax.set_ylabel(r"Silent Skip $\Delta_{\mathrm{nav\_skip}}$ / $\mathrm{road\_out}$")
    ax.set_title(r"(d) Directional Silent Navigator Skip ($\mathrm{geoH}_{\mathrm{live}} - \mathrm{tsosH}$) & Road Outliers")

    fig.suptitle(r"Stage 235 Pillar 2 (Exp 2A): Dual-Envelope COOL $dz_{\mathrm{cool}}$ Stability Cliffs", y=0.99)
    fig.tight_layout()
    saved = _save_fig_atomic_dual(fig, out_dir, "fig03_p2_exp2a_dual_env_cliffs")
    plt.close(fig)
    return saved


# ---------------------------------------------------------------------------
# Figure 4: Pillar 2 Exp 2B 5-Iteration Alignment Convergence
# ---------------------------------------------------------------------------

def plot_fig04_p2_exp2b_convergence(
    plt: Any,
    traj_doc: Mapping[str, Any] | None,
    out_dir: Path,
) -> dict[str, str]:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0))
    trajs = (traj_doc or {}).get("trajectories", {})

    mode_styles = {
        "fixed5_rigid":     (OKABE_ITO["gray"], "--", "Fixed-5DOF (Rigid)"),
        "free6_rigid_raw":  (OKABE_ITO["orange"], "-.", "Free-6DOF Raw (EIV)"),
        "free6_rigid_dqop": (OKABE_ITO["blue"], "-", "Free-6DOF dqop-Anchored"),
        "legacy_local_rx":  (OKABE_ITO["vermilion"], ":", "Legacy Local-rx"),
    }
    seed_markers = {"seed0": "o", "seed_minus": "v", "seed_plus": "^"}

    sample_panels = [
        (axes[0, 0], "016661",       2, r"(a) 2024 016661 (Pb): $tz^{(k)}\;[\mathrm{mm}]$", r"$\Delta t_z^{(k)}\;[\mathrm{mm}]$"),
        (axes[0, 1], "raw25_cr",     2, r"(b) 2025 raw25 CR (W+C, 0 SR): $tz^{(k)}\;[\mathrm{mm}]$", r"$\Delta t_z^{(k)}\;[\mathrm{mm}]$"),
        (axes[1, 0], "mc_lowp_logE", 2, r"(c) MC Truth ($\alpha_{\mathrm{true}}\equiv 0$): $tz^{(k)}\;[\mathrm{mm}]$", r"$\Delta t_z^{(k)}\;[\mathrm{mm}]$"),
        (axes[1, 1], "016661",       0, r"(d) 2024 016661: $tx^{(k)}\;[\mathrm{mm}]$ (Rigid vs Legacy Weak-Mode)", r"$\Delta t_x^{(k)}\;[\mathrm{mm}]$"),
    ]

    for ax, sample, comp_idx, ttl, ylab in sample_panels:
        any_curve = False
        seen_lbls: set[str] = set()
        for md, (col, ls, mlbl) in mode_styles.items():
            for sd, mk in seed_markers.items():
                tkey = f"{sample}__{sd}__{md}"
                entry = trajs.get(tkey)
                if not entry:
                    continue
                hist = [h for h in entry.get("history", []) if h.get("status") == "ok"]
                if not hist:
                    continue
                xs = [int(hist[0]["iter"])] + [int(h["iter"]) + 1 for h in hist]
                ys = [_sf(hist[0]["alpha_6_before"][comp_idx])] + [_sf(h["alpha_6_after"][comp_idx]) for h in hist]
                lbl = mlbl if mlbl not in seen_lbls else None
                if lbl:
                    seen_lbls.add(mlbl)
                ax.plot(xs, ys, marker=mk, ls=ls, color=col, ms=4.5, lw=1.4, label=lbl)
                any_curve = True
        if any_curve:
            ax.axhline(0.0, color=OKABE_ITO["black"], ls="--", lw=0.8)
            for sd_lbl, mk in (("seed0", "o"), ("seed_minus", "v"), ("seed_plus", "^")):
                ax.plot([], [], marker=mk, ls="none", color=OKABE_ITO["black"], ms=4.5, label=f"Marker: {sd_lbl}")
            ax.legend(loc="best", frameon=True, fontsize=6.6, ncol=2)
        else:
            _annotate_unmeasured(ax, "Wave 3 Exp 2B iterations pending")
        ax.set_xlabel("Iteration $k$")
        ax.set_ylabel(ylab)
        ax.set_title(ttl)

    fig.suptitle("Stage 235 Pillar 2 (Exp 2B): 5-Iteration Closed-Loop Alignment Convergence (3 Seeds x 4 Modes)", y=0.99)
    fig.tight_layout()
    saved = _save_fig_atomic_dual(fig, out_dir, "fig04_p2_exp2b_5iter_convergence")
    plt.close(fig)
    return saved


# ---------------------------------------------------------------------------
# Figure 5: Pillar 2 Exp 2C 2D Safe Phase Diagram + 6x6 Correlation/VIF Heatmap
# ---------------------------------------------------------------------------

def plot_fig05_p2_phase_diagram(
    plt: Any,
    phase_doc: Mapping[str, Any] | None,
    exp2a_doc: Mapping[str, Any] | None,
    out_dir: Path,
) -> dict[str, str]:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2))

    # Panel (a): 2D (IFTLayerEnvelopeMarginMm, dz_cool) Analytic 4-Barrier Phase Diagram
    ax = axes[0]
    envs = np.linspace(0.0, 9.0, 37)
    bounds = [compute_acts_4barrier_safe_bounds(float(e)) for e in envs]
    ef_neg = np.array([b["entry_fwd_neg_mm"] for b in bounds])
    eb_pos = np.array([b["entry_bwd_pos_mm"] for b in bounds])
    fb_neg = np.array([b["far_bwd_neg_mm"] for b in bounds])
    ff_pos = np.array([b["far_fwd_pos_mm"] for b in bounds])
    adj_neg = np.array([b["adj_bwd_neg_mm"] for b in bounds])
    adj_pos = np.array([b["adj_fwd_pos_mm"] for b in bounds])
    vol_neg = np.array([b["vol_up_neg_mm"] for b in bounds])
    vol_pos = np.array([b["vol_dn_pos_mm"] for b in bounds])
    safe_lo = np.array([b["dz_safe_min_mm"] for b in bounds])
    safe_hi = np.array([b["dz_safe_max_mm"] for b in bounds])

    ax.fill_between(
        envs, safe_lo, safe_hi, where=(safe_hi > safe_lo), interpolate=True,
        color=OKABE_ITO["green"], alpha=0.18, label="100% Safe ACTS Window (Survey Tilt)",
    )
    ax.plot(envs, ef_neg, "-", color=OKABE_ITO["blue"], lw=1.6, label=r"(a) Entry Approach Skip ($-dz$ Fwd / $+dz$ Bwd)")
    ax.plot(envs, eb_pos, "-", color=OKABE_ITO["blue"], lw=1.6)
    ax.plot(envs, fb_neg, "-.", color=OKABE_ITO["sky"], lw=1.4, label=r"(b1) Exit $\mathrm{farLimit}=3H$")
    ax.plot(envs, ff_pos, "-.", color=OKABE_ITO["sky"], lw=1.4)
    ax.plot(envs, adj_neg, "--", color=OKABE_ITO["vermilion"], lw=1.5, label=r"(b2) Adj-Layer Entry Overshoot")
    ax.plot(envs, adj_pos, "--", color=OKABE_ITO["vermilion"], lw=1.5)
    ax.plot(envs, vol_neg, ":", color=OKABE_ITO["purple"], lw=1.5, label=r"(c) Station 0 $\mathrm{vol}=2$ ($\pm 50\,\mathrm{mm}$)")
    ax.plot(envs, vol_pos, ":", color=OKABE_ITO["purple"], lw=1.5)
    ax.axvline(2.0, color=OKABE_ITO["orange"], ls="-.", lw=1.1, label=r"Legacy $\mathrm{env}=2.0\,\mathrm{mm}$")
    ax.axvline(7.0, color=OKABE_ITO["black"], ls="-", lw=1.3, label=r"92edaf0d Pareto Opt $\mathrm{env}=7.0\,\mathrm{mm}$")

    # Overlay Exp 2A empirical pass/fail points using excess skip relative to dz_cool = 0.0 mm!
    if exp2a_doc:
        s_dat = exp2a_doc.get("samples", {}).get("016661", {})
        pass_x, pass_y, skip_x, skip_y = [], [], [], []
        for etag, emm in (("e20", 2.0), ("e70", 7.0)):
            pts = [p for p in s_dat.get(etag, {}).get("points", []) if p.get("measured")]
            base_pt = next(
                (p for p in pts if math.isfinite(_sf(p.get("dz_cool_mm"))) and abs(_sf(p.get("dz_cool_mm"))) < 1.0e-6),
                None,
            )
            if base_pt is None:
                continue
            base_colls = base_pt["tracking"]["collections"]
            for p in pts:
                excess_skip = _max_excess_directional_nav_skip(p["tracking"]["collections"], base_colls)
                dz_v = _sf(p.get("dz_cool_mm"))
                if not (math.isfinite(excess_skip) and math.isfinite(dz_v)):
                    continue
                if excess_skip > 0.05:
                    skip_x.append(emm)
                    skip_y.append(dz_v)
                else:
                    pass_x.append(emm)
                    pass_y.append(dz_v)
        if pass_x:
            ax.scatter(
                pass_x, pass_y, facecolors="white", edgecolors=OKABE_ITO["green"],
                marker="o", s=34, linewidths=1.4, zorder=5,
                label=r"Exp 2A Safe Plateau ($\leq 0.05$)",
            )
        if skip_x:
            ax.scatter(
                skip_x, skip_y, c=OKABE_ITO["vermilion"], marker="x", s=36, linewidths=1.5, zorder=6,
                label=r"Exp 2A Excess Skip ($\Delta_{\mathrm{nav\_skip}} - \Delta_0 > 0.05$)",
            )

    ax.set_xlim(0.0, 9.0)
    ax.set_ylim(-14.5, +13.5)
    ax.set_xlabel(r"$\mathrm{IFTLayerEnvelopeMarginMm}\;[\mathrm{mm}]$")
    ax.set_ylabel(r"COOL $dz_{\mathrm{cool}}\;[\mathrm{mm}]$")
    ax.set_title("(a) 2D Analytic 4-Barrier ACTS v32.0.2 Safe Phase Diagram")
    ax.legend(
        loc="lower left", bbox_to_anchor=(0.255, 0.012),
        frameon=True, framealpha=0.94, fontsize=6.0, labelspacing=0.28, handlelength=1.8,
    )

    # Panel (b): 6x6 Station-Rigid Correlation Matrix & VIF Heatmap from Exp 2C Fisher Atlas
    ax = axes[1]
    atlas = (phase_doc or {}).get("exp2c_fisher_atlas")
    corr_mat = None
    vif_vals = None
    cond_h = float("nan")
    cond_r = float("nan")
    yr_used = "2024"
    if isinstance(atlas, Mapping):
        by_yr = atlas.get("by_year")
        if isinstance(by_yr, Mapping) and by_yr:
            yr_used = "2024" if "2024" in by_yr else sorted(str(k) for k in by_yr.keys())[0]
            yr_blk = by_yr.get(yr_used, {})
            rigid = yr_blk.get("station_rigid_woodbury_unreg", {}) if isinstance(yr_blk, Mapping) else {}
            if isinstance(rigid, Mapping) and isinstance(rigid.get("corr_6x6"), list):
                corr_mat = np.asarray(rigid["corr_6x6"], dtype=np.float64)
                vif_vals = rigid.get("vif_6dof")
                cond_h = _sf(rigid.get("cond_H_phys"))
                cond_r = _sf(rigid.get("cond_R"))
        if corr_mat is None:
            for k_try in ("rigid_2024_corr_6x6", "corr_6x6_rigid", "2024_rigid"):
                v = atlas.get(k_try)
                if isinstance(v, list) and len(v) == 6:
                    corr_mat = np.asarray(v, dtype=np.float64)
                    vif_vals = atlas.get("rigid_2024_vif_6dof")
                    cond_h = _sf(atlas.get("rigid_2024_cond_H_phys"))
                    cond_r = _sf(atlas.get("rigid_2024_cond_R"))
                    break
                if isinstance(v, Mapping) and isinstance(v.get("corr_6x6"), list):
                    corr_mat = np.asarray(v["corr_6x6"], dtype=np.float64)
                    vif_vals = v.get("vif_6dof")
                    cond_h = _sf(v.get("cond_H_phys"))
                    cond_r = _sf(v.get("cond_R"))
                    break
    dof_base = [r"$t_x$", r"$t_y$", r"$t_z$", r"$r_x$", r"$r_y$", r"$r_z$"]
    if corr_mat is not None and corr_mat.shape == (6, 6):
        im = ax.imshow(corr_mat, vmin=-1.0, vmax=1.0, cmap="RdBu_r")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        for i in range(6):
            for j in range(6):
                ax.text(j, i, f"{corr_mat[i, j]:+.2f}", ha="center", va="center", fontsize=7.6)
        dof_keys = ("tx", "ty", "tz", "rx", "ry", "rz")
        vif_list: list[float] | None = None
        if isinstance(vif_vals, Mapping):
            cand_v = [_sf(vif_vals.get(k)) for k in dof_keys]
            if all(math.isfinite(x) for x in cand_v):
                vif_list = cand_v
        elif isinstance(vif_vals, Sequence) and not isinstance(vif_vals, (str, bytes)) and len(vif_vals) == 6:
            cand_v = [_sf(x) for x in vif_vals]
            if all(math.isfinite(x) for x in cand_v):
                vif_list = cand_v
        if vif_list is not None:
            x_lbls = [f"{b}\nVIF={v:.2f}" for b, v in zip(dof_base, vif_list)]
            y_lbls = [f"{b} ({v:.2f})" for b, v in zip(dof_base, vif_list)]
        else:
            x_lbls = dof_base
            y_lbls = dof_base
        ax.set_xticks(range(6))
        ax.set_xticklabels(x_lbls, fontsize=7.2)
        ax.set_yticks(range(6))
        ax.set_yticklabels(y_lbls, fontsize=7.5)
        ax.grid(False)
        cond_str = ""
        if math.isfinite(cond_h) and math.isfinite(cond_r):
            ch_s = f"{cond_h:.2e}" if cond_h >= 1.0e4 else f"{cond_h:.1f}"
            cr_s = f"{cond_r:.2e}" if cond_r >= 1.0e4 else f"{cond_r:.1f}"
            cond_str = f" | cond(H)={ch_s}, cond(R)={cr_s}"
        ax.set_title(rf"(b) Station-Rigid {yr_used} $6\times 6$ Corr & VIF{cond_str}")
    else:
        _annotate_unmeasured(ax, "s235_fisher_6x6_atlas.json pending")
        ax.set_title(r"(b) Station-Rigid $\pm 31.5\,\mathrm{mm}$ $6\times 6$ Correlation & VIF")

    fig.suptitle("Stage 235 Pillar 2 (Exp 2C): Safe COOL Phase Diagram & Station-Rigid Fisher Decoupling", y=1.01)
    fig.tight_layout()
    saved = _save_fig_atomic_dual(fig, out_dir, "fig05_p2_exp2c_safe_phase_diagram")
    plt.close(fig)
    return saved


# ---------------------------------------------------------------------------
# Figure 6: Pillar 3 G4 Overlap Clearance Cross-Section & f_info vs rho_info Proof
# ---------------------------------------------------------------------------

def plot_fig06_p3_g4_validation(
    plt: Any,
    p3_doc: Mapping[str, Any] | None,
    out_dir: Path,
) -> dict[str, str]:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0))

    # Panel (a): Analytical + Verified Exp 3A G4-1..G4-6 Inter-Volume Clearances
    ax = axes[0]
    cfg_specs = [
        ("G4-1",  "G4-1\nNom0",      +30.257, +5.815, +18.125),
        ("G4-2",  "G4-2\nUnmit-27",  +30.257, +5.815,  -8.875),
        ("G4-3",  "G4-3\nCaloNu-27", +30.257, +5.815,  -8.875),
        ("G4-3b", "G4-3b\nEmulOnly", +30.257, -4.185,  +1.125),
        ("G4-4",  "G4-4\nCoSh-27",    +3.257, +5.815, +18.125),
        ("G4-4b", "G4-4b\nCN-CoSh",   +3.257, +5.815, +18.125),
        ("G4-5",  "G4-5\nFNU05-27",   +3.257, +5.815, +18.125),
        ("G4-6",  "G4-6\nMinCoSh",   +25.257, +0.815,  +1.125),
    ]
    x = np.arange(len(cfg_specs), dtype=np.float64)
    w = 0.25
    ax.bar(x - w, [c[2] for c in cfg_specs], width=w, color=OKABE_ITO["sky"], label=r"$\mathrm{Trench} \to \mathrm{VetoNu}$")
    ax.bar(x,     [c[3] for c in cfg_specs], width=w, color=OKABE_ITO["orange"], label=r"$\mathrm{VetoNu} \to \mathrm{Emulsion}$")
    ax.bar(x + w, [c[4] for c in cfg_specs], width=w, color=OKABE_ITO["blue"], label=r"$\mathrm{Emulsion}/\mathrm{CaloNu} \to \mathrm{IFT}$")
    ax.axhline(0.0, color=OKABE_ITO["vermilion"], ls="-", lw=1.3, label="Overlap Boundary (0 mm)")

    # Overlay measured Exp 3A FaserVolumeDebuggerTool verdicts & -max_penetration_mm when present!
    ov_measured = bool((p3_doc or {}).get("exp3a_overlap_matrix_measured"))
    ov_mat = (p3_doc or {}).get("exp3a_overlap_matrix") or {}
    checks_raw = ov_mat.get("checks") if isinstance(ov_mat, Mapping) else None
    checks_by_cfg: dict[str, Mapping[str, Any]] = {}
    if isinstance(checks_raw, Mapping):
        for rec in checks_raw.values():
            if not isinstance(rec, Mapping):
                continue
            cid = str(rec.get("config_id", ""))
            res = int(rec.get("resolution", 0))
            prev = checks_by_cfg.get(cid)
            if prev is None or res > int(prev.get("resolution", 0)):
                checks_by_cfg[cid] = rec
    elif isinstance(checks_raw, list):
        for rec in checks_raw:
            if not isinstance(rec, Mapping):
                continue
            cid = str(rec.get("config_id", ""))
            res = int(rec.get("resolution", 0))
            prev = checks_by_cfg.get(cid)
            if prev is None or res > int(prev.get("resolution", 0)):
                checks_by_cfg[cid] = rec

    if ov_measured and checks_by_cfg:
        pen_x, pen_y = [], []
        for idx_c, (cid, _, c1, c2, c3) in enumerate(cfg_specs):
            rec = checks_by_cfg.get(cid)
            if rec is None:
                continue
            verdict = str(rec.get("verdict", ""))
            n_ovl = int(rec.get("n_overlaps_parsed", 0))
            max_pen = _sf(rec.get("max_penetration_mm"))
            is_free = (verdict == "OVERLAP_FREE") and (n_ovl == 0)
            overlaps_list = rec.get("overlaps") if isinstance(rec.get("overlaps"), list) else []
            has_ift_emul_ovl = any(
                any(tok in str(o.get(k, "")) for tok in ("SCT__", "Emulsion__", "VetoNu__", "Trench"))
                for o in overlaps_list if isinstance(o, Mapping)
                for k in ("vol_a", "vol_b")
            )
            all_calonu_int = bool(overlaps_list) and all(
                str(o.get("vol_a", "")).startswith("CaloNu__")
                and str(o.get("vol_b", "")).startswith("CaloNu__")
                for o in overlaps_list if isinstance(o, Mapping)
            )
            y_top = max(c1, c2, c3, 0.0) + 1.0
            if is_free:
                tag_txt = "G4 OK"
                tag_col = OKABE_ITO["green"]
            elif n_ovl > 0 and overlaps_list and not has_ift_emul_ovl:
                tag_txt = f"0 IFT\n({n_ovl} CN)" if all_calonu_int else f"0 IFT\n({n_ovl} st.)"
                tag_col = OKABE_ITO["blue"]
            elif n_ovl > 0:
                tag_txt = f"OVL({n_ovl})"
                tag_col = OKABE_ITO["vermilion"]
            else:
                tag_txt = "FAIL"
                tag_col = OKABE_ITO["vermilion"]
            ax.text(
                idx_c, y_top, tag_txt,
                ha="center", va="bottom", fontsize=6.4, fontweight="bold",
                color=tag_col, linespacing=0.95,
            )
            if (not is_free) and math.isfinite(max_pen) and max_pen > 0.0:
                pen_x.append(idx_c)
                pen_y.append(-max_pen)
        if pen_x:
            ax.scatter(
                pen_x, pen_y, marker="D", s=34, color=OKABE_ITO["vermilion"], zorder=6,
                label=r"Exp 3A Measured $-\mathrm{max\_penetration}$",
            )
        y_lo = min(-13.8, (min(pen_y) - 1.8) if pen_y else -13.8)
        y_hi = max(44.5, ax.get_ylim()[1])
        ax.set_ylim(y_lo, y_hi)
    else:
        ax.set_ylim(-13.8, 44.5)
        ax.text(
            0.02, 0.03,
            "Analytic GeoModel clearances only — Exp 3A G4OverlapCheck pending",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=7.2,
            color=OKABE_ITO["vermilion"],
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFF7ED", "edgecolor": OKABE_ITO["orange"]},
        )

    ax.text(
        0.50, -0.22,
        "Nominal Z [mm]: Trench -3162.76 | VetoNu [-3132.51, -3091.50] | Emul/CaloNu [-3085.68, -1925.68] | IFT [-1907.56, -1812.75]",
        transform=ax.transAxes, ha="center", va="top", fontsize=6.6, color=OKABE_ITO["gray"],
    )
    ax.set_xticks(x)
    ax.set_xticklabels([c[1] for c in cfg_specs], fontsize=7.5)
    ax.set_ylabel("Axial Clearance [mm]")
    ax.set_title("(a) G4-1..G4-6 Sub-Volume Clearances (Negative = Physical Overlap)")
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=6.6)

    # Panel (b): Exp 3B-TargetExit & 3B-GenieCC raw f_info (-20.8% shift) vs normalized rho_info (<0.5% invariant!)
    ax = axes[1]
    sim3b = (p3_doc or {}).get("exp3b_full_sim", {})
    te = sim3b.get("3B_TargetExit", {})
    gn = sim3b.get("3B_GenieCC", {})
    te_ok = bool(te.get("Nom0", {}).get("measured_m8") and te.get("CoShiftM27", {}).get("measured_m8"))
    gn_ok = bool(gn.get("Nom0", {}).get("measured_m8") and gn.get("CoShiftM27", {}).get("measured_m8"))
    if te_ok or gn_ok:
        bars_spec = [
            (r"140 GeV $f_{\mathrm{info}}$",
             _sf(te["Nom0"].get("med_f_info_140gev")) if te_ok else float("nan"),
             _sf(te["CoShiftM27"].get("med_f_info_140gev")) if te_ok else float("nan")),
            (r"400 GeV $f_{\mathrm{info}}$",
             _sf(te["Nom0"].get("med_f_info_400gev")) if te_ok else float("nan"),
             _sf(te["CoShiftM27"].get("med_f_info_400gev")) if te_ok else float("nan")),
            (r"140 GeV $\rho_{\mathrm{info}}$",
             _sf(te["Nom0"].get("med_rho_info_140gev")) if te_ok else float("nan"),
             _sf(te["CoShiftM27"].get("med_rho_info_140gev")) if te_ok else float("nan")),
            (r"400 GeV $\rho_{\mathrm{info}}$",
             _sf(te["Nom0"].get("med_rho_info_400gev")) if te_ok else float("nan"),
             _sf(te["CoShiftM27"].get("med_rho_info_400gev")) if te_ok else float("nan")),
            (r"GenieCC $f_{\mathrm{Gold}}(\rho \geq 0.78)$",
             _sf(gn["Nom0"].get("gold_frac_rho078")) if gn_ok else float("nan"),
             _sf(gn["CoShiftM27"].get("gold_frac_rho078")) if gn_ok else float("nan")),
        ]
        xb = np.arange(len(bars_spec), dtype=np.float64)
        plotted_any = False
        for i_b, (_, v0, v27) in enumerate(bars_spec):
            if math.isfinite(v0) and math.isfinite(v27):
                ax.bar(
                    i_b - 0.18, v0, width=0.34, color=OKABE_ITO["blue"],
                    label=(None if plotted_any else "G4-1 Nom0 (0 mm)"),
                )
                ax.bar(
                    i_b + 0.18, v27, width=0.34, color=OKABE_ITO["green"],
                    label=(None if plotted_any else "G4-4 CoShiftM27 (-27 mm)"),
                )
                plotted_any = True
            else:
                ax.text(
                    i_b, 0.5, "Pending", ha="center", va="center", fontsize=7.6, color=OKABE_ITO["gray"],
                    transform=ax.get_xaxis_transform(),
                    bbox={"boxstyle": "round,pad=0.2", "facecolor": "#F4F4F4", "edgecolor": "#CCCCCC"},
                )
        ax.set_xlim(-0.55, len(bars_spec) - 0.45)
        ax.set_xticks(xb)
        ax.set_xticklabels([b[0] for b in bars_spec], fontsize=7.4, rotation=12)
        ax.set_ylabel("Median Fisher Metric / Fraction")
        if plotted_any:
            ax.legend(loc="best", frameon=True)
    else:
        _annotate_unmeasured(ax, "Wave 1B / 4B 3B-TargetExit & 3B-GenieCC M8 NPZs pending")
    ax.set_title(r"(b) Full-G4 Proof: Raw $f_{\mathrm{info}}$ Shift vs $\rho_{\mathrm{info}}$ Invariance")

    fig.suptitle("Stage 235 Pillar 3: Geant4 0-Overlap Co-Shift & Full-Sim Fisher Invariance Proof", y=1.01)
    fig.tight_layout()
    saved = _save_fig_atomic_dual(fig, out_dir, "fig06_p3_g4_overlap_and_finfo_proof")
    plt.close(fig)
    return saved


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def generate_all_p123_plots(analysis_dir: Path, out_dir: Path) -> dict[str, Any]:
    # Pre-mkdir fail-closed blinding & Gate A2 audit on ALL input JSONs first!
    p1_doc = _load_audited_json(analysis_dir / "s235_p1_schemes_abcd.json")
    gate_p1 = _load_audited_json(analysis_dir / "s235_gate_p1_decision.json")
    exp2a_doc = _load_audited_json(analysis_dir / "s235_p2_exp2a_cliffs.json")
    traj_doc = _load_audited_json(analysis_dir / "s235_exp2b_iter_trajectories.json")
    phase_doc = _load_audited_json(analysis_dir / "s235_p2_exp2c_phase_diagram.json")
    p3_doc = _load_audited_json(analysis_dir / "s235_p3_g4_validation.json")

    plt = _configure_matplotlib()
    figures = {
        "fig01_p1_5yr_schemes_abcd": plot_fig01_p1_schemes(plt, p1_doc, gate_p1, out_dir),
        "fig02_p1_mc_truth_year_residual": plot_fig02_p1_mc_truth(plt, p1_doc, out_dir),
        "fig03_p2_exp2a_dual_env_cliffs": plot_fig03_p2_exp2a_cliffs(plt, exp2a_doc, out_dir),
        "fig04_p2_exp2b_5iter_convergence": plot_fig04_p2_exp2b_convergence(plt, traj_doc, out_dir),
        "fig05_p2_exp2c_safe_phase_diagram": plot_fig05_p2_phase_diagram(plt, phase_doc, exp2a_doc, out_dir),
        "fig06_p3_g4_overlap_and_finfo_proof": plot_fig06_p3_g4_validation(plt, p3_doc, out_dir),
    }
    manifest = {
        "status": "ok",
        "schema_version": SCHEMA_VERSION,
        "guard_version": GUARD_VERSION,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "analysis_dir": str(analysis_dir),
        "plots_dir": str(out_dir),
        "figures": figures,
    }
    write_json_atomic_strict(out_dir / "s235_p123_plots_manifest.json", manifest)
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Stage 235 Track 2 Pillars 1–3 Publication Plot Generator")
    ap.add_argument("--analysis-dir", default=str(DEFAULT_ANALYSIS_DIR))
    ap.add_argument("--out-dir", default=str(DEFAULT_PLOTS_DIR))
    return ap


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()
    manifest = generate_all_p123_plots(Path(args.analysis_dir).expanduser(), Path(args.out_dir).expanduser())
    print(json.dumps(manifest, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
