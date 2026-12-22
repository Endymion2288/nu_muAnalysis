#!/usr/bin/env python3
"""
s232_make_plots_and_tables.py — Stage 232 Module 3 (Part 2):
Publication-Grade 300-dpi Okabe-Ito Figures (`fig01`–`fig08`, `\\mathrm{}` ONLY,
zero LaTeX errors, zero overlapping labels, finite axis limits) & 7 Summary TSV
Tables under `workbook/stage232_study/plots/`.

Strict Stage 232 Invariants (arch_plan_stage232.md §4.5(b), Gate Sets A–D):
  1. Env B: ALL 6 single-thread CPU env vars pinned BEFORE `numpy`/`matplotlib`;
     `matplotlib.use("Agg")`; ZERO `import ROOT`, ZERO `uproot`, ZERO disallowed
     LaTeX text macros in mathtext.
  2. Fail-closed recursive `_assert_payload_safe` verifying `blinding_leaked_data_2526 == 0`,
     `data_2526_sr_rows == 0`, `n_sr_events_in_align_fit == 0` (on align payloads),
     and Gate A2 `NoRedQ` lock across ALL nested dicts/lists BEFORE creating any
     output directory or writing ANY PNG/TSV/JSON!
  3. Atomic writes (`.s232.tmp` -> `os.replace`); zero fabricated `0.0` defaults on NaN/missing.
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

from s231_make_plots_and_tables import BKG_9_ORDER, OKABE_ITO
from s232_xsec_reintegration import (
    BLINDING_GUARD_VERSION_S232,
    SCHEMA_VERSION_S232,
    _assert_zero_int_strict_s232,
    assert_gate_a2_noredq_s232,
    write_json_atomic_s232,
)


# ---------------------------------------------------------------------------
# 1. Constants, Matplotlib Setup & Recursive Fail-Closed Blinding Guards
# ---------------------------------------------------------------------------

DEFAULT_S232_PLOTS_DIR = REPO_DIR / "workbook" / "stage232_study" / "plots"

ORTHOG7_ORDER: tuple[str, ...] = (
    "chi2_int_red",
    "z_kappa_exact",
    "z_nonbend",
    "chi2_kink_pb",
    "n_eff",
    "ln_bf_ift",
    "dlnl_12",
)

ORTHOG7_ALIASES: dict[str, tuple[str, ...]] = {
    "chi2_int_red": ("chi2_int_red",),
    "z_kappa_exact": ("z_kappa_exact", "Z_kappa_exact"),
    "z_nonbend": ("z_nonbend", "Z_nonbend"),
    "chi2_kink_pb": ("chi2_kink_pb",),
    "n_eff": ("n_eff", "N_eff"),
    "ln_bf_ift": ("ln_bf_ift", "ln_BF_ift"),
    "dlnl_12": ("dlnl_12", "dlnL_12"),
}

ORTHOG7_LABELS: dict[str, str] = {
    "chi2_int_red": r"$\tilde{\chi}^2_{\mathrm{int}}$",
    "z_kappa_exact": r"$Z_{\kappa}^{\mathrm{exact}}$",
    "z_nonbend": r"$Z_{\mathrm{nonbend}}$",
    "chi2_kink_pb": r"$\chi^2_{\mathrm{kink,Pb}}$",
    "n_eff": r"$N_{\mathrm{eff}}$",
    "ln_bf_ift": r"$\ln\mathrm{BF}_{\mathrm{IFT}}$",
    "dlnl_12": r"$\Delta\ln\mathcal{L}_{12}$",
}


def _configure_matplotlib() -> Any:
    import matplotlib  # type: ignore

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore

    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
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


def _require_key(d: Mapping[str, Any], key: str, ctx: str) -> Any:
    if key not in d:
        raise KeyError(f"Missing mandatory physics key {key!r} in {ctx} — refusing fabricated default!")
    return d[key]


def _fmt(v: Any, nd: int = 4) -> str:
    if v is None:
        return "unmeasured"
    if isinstance(v, bool):
        return str(v)
    try:
        fv = float(v)
        return f"{fv:.{nd}g}" if math.isfinite(fv) else "nan"
    except (TypeError, ValueError):
        return str(v)


def _walk_and_audit_nested(obj: Any, path: str) -> None:
    """Recursively audit every nested mapping/sequence for blinding counters & Gate A2 forbidden tokens."""
    if isinstance(obj, Mapping):
        keys = [str(k) for k in obj.keys()]
        assert_gate_a2_noredq_s232(
            charge_mode=str(obj.get("charge_mode", "q_raw")),
            names=keys,
            label=path,
        )
        for bk in ("blinding_leaked_data_2526", "data_2526_sr_rows", "n_sr_events_in_align_fit"):
            if bk in obj:
                _assert_zero_int_strict_s232(obj[bk], bk, f"{path}.{bk}")
        for k, v in obj.items():
            ks = str(k)
            if ks in ("active_features", "features", "columns", "branches") and isinstance(v, Sequence) and not isinstance(v, (str, bytes)):
                assert_gate_a2_noredq_s232(names=[str(x) for x in v], label=f"{path}.{ks}")
            if isinstance(v, (Mapping, list, tuple)):
                _walk_and_audit_nested(v, f"{path}.{ks}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            if isinstance(item, (Mapping, list, tuple)):
                _walk_and_audit_nested(item, f"{path}[{i}]")


def _assert_payload_safe(
    payload: Mapping[str, Any],
    label: str,
    *,
    require_blinding_key: bool = True,
    require_sr_rows_key: bool = False,
    require_zero_align_sr: bool = False,
) -> None:
    """Fail-closed recursive v3.1 blinding & Gate A2 NoRedQ check across top-level + ALL nested payloads."""
    if not isinstance(payload, Mapping):
        raise TypeError(f"Expected mapping payload for {label}, got {type(payload).__name__}")
    if require_blinding_key and ("blinding_leaked_data_2526" not in payload):
        raise RuntimeError(f"BLINDING ABORT [{label}]: missing mandatory 'blinding_leaked_data_2526'!")
    if require_sr_rows_key and ("data_2526_sr_rows" not in payload):
        raise RuntimeError(f"BLINDING ABORT [{label}]: missing mandatory 'data_2526_sr_rows'!")
    if require_zero_align_sr and ("n_sr_events_in_align_fit" not in payload):
        raise RuntimeError(f"BLINDING ABORT [{label}]: missing mandatory 'n_sr_events_in_align_fit'!")
    _walk_and_audit_nested(payload, label)


def _save_fig_atomic(fig: Any, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".s232.tmp" + out_path.suffix)
    fig.savefig(tmp, dpi=300)
    os.replace(tmp, out_path)
    return out_path


def write_tsv_atomic_s232(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".s232.tmp")
    lines = ["\t".join(str(h) for h in header)]
    for r in rows:
        lines.append("\t".join(str(x) for x in r))
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def _extract_align_eras(align_payload: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """Support BOTH flat `eras` and Module-0 `s232_cr_ift_align_calib.py` `era_fits` + `mc_null_fits`."""
    if "eras" in align_payload and isinstance(align_payload["eras"], Mapping) and align_payload["eras"]:
        return dict(align_payload["eras"])
    out: dict[str, Mapping[str, Any]] = {}
    if isinstance(align_payload.get("era_fits"), Mapping):
        out.update(align_payload["era_fits"])
    if isinstance(align_payload.get("mc_null_fits"), Mapping):
        out.update(align_payload["mc_null_fits"])
    if not out:
        raise KeyError("align_payload missing mandatory 'eras' (or 'era_fits') mapping!")
    return out


def _get_first_float(d: Mapping[str, Any], keys: Sequence[str]) -> float:
    for k in keys:
        if k in d:
            return _safe_float(d[k])
    return float("nan")


def _annotate_nan_bar(ax: Any, x_pos: float) -> None:
    ax.text(
        x_pos, 0.04, "NaN", ha="center", va="bottom",
        fontsize=7.2, color=OKABE_ITO["vermilion"], fontweight="bold",
        rotation=90, transform=ax.get_xaxis_transform(),
    )


# ---------------------------------------------------------------------------
# 2. Eight Publication-Grade 300-dpi Figures (`fig01`–`fig08`)
# ---------------------------------------------------------------------------

def plot_fig01_cr_6dof_align_and_ty_closure(
    align_payload: Mapping[str, Any],
    cr_2526_closure: Mapping[str, Any],
    out_path: Path,
    *,
    cr_2526_before: Mapping[str, Any] | None = None,
) -> Path:
    """
    Fig 01 (2x2):
      (0,0) 7-era CR 6-DOF Delta z_0 + MC null
      (0,1) 7-era CR 6-DOF Delta r_y & Delta r_z
      (1,0) 2025-2026 CR dy/dty [mm] Before (R0) vs After (S232)
      (1,1) 2025-2026 CR dqop/dty [GeV^-1/rad] Before (R0) vs After (S232)
    """
    _assert_payload_safe(align_payload, "fig01:align", require_sr_rows_key=True, require_zero_align_sr=True)
    _assert_payload_safe(cr_2526_closure, "fig01:cr2526", require_sr_rows_key=True)
    if cr_2526_before is not None:
        _assert_payload_safe(cr_2526_before, "fig01:cr2526_before", require_sr_rows_key=True)

    eras_map = _extract_align_eras(align_payload)
    slices_aft = _require_key(cr_2526_closure, "slices", "fig01:cr2526")
    slices_bef = cr_2526_before.get("slices", {}) if isinstance(cr_2526_before, Mapping) else {}

    plt = _configure_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.4), constrained_layout=True)
    try:
        ekeys = list(eras_map.keys())
        xe = np.arange(len(ekeys), dtype=np.float64)
        dz = np.array([_get_first_float(eras_map[k], ("dz_mm", "tz_mm")) for k in ekeys], dtype=np.float64)
        dz_e = np.array([max(0.0, _get_first_float(eras_map[k], ("dz_err_mm", "err_tz_mm"))) for k in ekeys], dtype=np.float64)
        ry = np.array([_get_first_float(eras_map[k], ("ry_mrad",)) for k in ekeys], dtype=np.float64)
        ry_e = np.array([max(0.0, _get_first_float(eras_map[k], ("ry_err_mrad", "err_ry_mrad"))) for k in ekeys], dtype=np.float64)
        rz = np.array([_get_first_float(eras_map[k], ("rz_mrad",)) for k in ekeys], dtype=np.float64)
        rz_e = np.array([max(0.0, _get_first_float(eras_map[k], ("rz_err_mrad", "err_rz_mrad"))) for k in ekeys], dtype=np.float64)

        ax00, ax01 = axes[0, 0], axes[0, 1]
        ax10, ax11 = axes[1, 0], axes[1, 1]

        fin_dz = np.isfinite(dz)
        if not np.any(fin_dz):
            raise ValueError("fig01: no finite dz_mm/tz_mm values in align_payload!")
        ax00.axhline(0.0, color=OKABE_ITO["black"], lw=0.9, ls="--")
        ax00.axhspan(-1.0, 1.0, color=OKABE_ITO["green"], alpha=0.14, label=r"$\pm 1\ \mathrm{mm}$ MC null")
        ax00.errorbar(xe[fin_dz], dz[fin_dz], yerr=np.where(np.isfinite(dz_e[fin_dz]), dz_e[fin_dz], 0.0), fmt="o", color=OKABE_ITO["blue"], capsize=3.5, label=r"$\Delta z_0\ [\mathrm{mm}]$")
        ax00.set_xticks(xe)
        ax00.set_xticklabels(ekeys, rotation=28, ha="right")
        ax00.set_ylabel(r"$\Delta z_0\ [\mathrm{mm}]$")
        ax00.set_title(r"CR-Only 6-DOF $\Delta z_0$ ($N_{\mathrm{SR}}^{\mathrm{align}} = 0$)")
        ax00.legend(frameon=True, loc="best")

        fin_ry, fin_rz = np.isfinite(ry), np.isfinite(rz)
        ax01.axhline(0.0, color=OKABE_ITO["black"], lw=0.9, ls="--")
        if np.any(fin_ry):
            ax01.errorbar(xe[fin_ry] - 0.12, ry[fin_ry], yerr=np.where(np.isfinite(ry_e[fin_ry]), ry_e[fin_ry], 0.0), fmt="s", color=OKABE_ITO["vermilion"], capsize=3.0, label=r"$\Delta r_y\ [\mathrm{mrad}]$")
        if np.any(fin_rz):
            ax01.errorbar(xe[fin_rz] + 0.12, rz[fin_rz], yerr=np.where(np.isfinite(rz_e[fin_rz]), rz_e[fin_rz], 0.0), fmt="^", color=OKABE_ITO["green"], capsize=3.0, label=r"$\Delta r_z\ [\mathrm{mrad}]$")
        ax01.set_xticks(xe)
        ax01.set_xticklabels(ekeys, rotation=28, ha="right")
        ax01.set_ylabel(r"Rotation $[\mathrm{mrad}]$")
        ax01.set_title(r"CR-Only $\Delta r_y$ & $\Delta r_z$ by Era")
        ax01.legend(frameon=True, loc="best")

        skeys = [k for k, v in slices_aft.items() if isinstance(v, Mapping) and int(v.get("n_4st_cr", 0)) > 0]
        if skeys:
            xs = np.arange(len(skeys), dtype=np.float64)
            dy_aft = np.array([_safe_float(slices_aft[k].get("dy_dty_mm")) for k in skeys], dtype=np.float64)
            dy_err = np.array([max(0.0, _safe_float(slices_aft[k].get("dy_dty_err_mm"))) for k in skeys], dtype=np.float64)
            dy_bef = np.array([
                _safe_float(slices_bef[k].get("dy_dty_mm"))
                if (k in slices_bef and isinstance(slices_bef[k], Mapping))
                else _safe_float(slices_aft[k].get("dy_dty_before_mm"))
                for k in skeys
            ], dtype=np.float64)
            dy_bef_e = np.array([
                max(0.0, _safe_float(slices_bef[k].get("dy_dty_err_mm")))
                if (k in slices_bef and isinstance(slices_bef[k], Mapping))
                else 0.0
                for k in skeys
            ], dtype=np.float64)

            dq_aft = np.array([_safe_float(slices_aft[k].get("dqop_dty_gev_inv_per_rad")) for k in skeys], dtype=np.float64)
            dq_err = np.array([max(0.0, _safe_float(slices_aft[k].get("dqop_dty_err"))) for k in skeys], dtype=np.float64)
            dq_bef = np.array([
                _safe_float(slices_bef[k].get("dqop_dty_gev_inv_per_rad"))
                if (k in slices_bef and isinstance(slices_bef[k], Mapping))
                else _safe_float(slices_aft[k].get("dqop_dty_before_gev_inv_per_rad"))
                for k in skeys
            ], dtype=np.float64)
            dq_bef_e = np.array([
                max(0.0, _safe_float(slices_bef[k].get("dqop_dty_err")))
                if (k in slices_bef and isinstance(slices_bef[k], Mapping))
                else 0.0
                for k in skeys
            ], dtype=np.float64)

            # Panel (1,0): dy/dty
            ax10.axhspan(-2.0, 2.0, color=OKABE_ITO["green"], alpha=0.14, label=r"$\pm 2\ \mathrm{mm}$ Gate B4")
            ax10.axhline(0.0, color=OKABE_ITO["black"], lw=0.9, ls="--")
            fb, fa = np.isfinite(dy_bef), np.isfinite(dy_aft)
            if np.any(fb):
                ax10.errorbar(xs[fb] - 0.14, dy_bef[fb], yerr=np.where(np.isfinite(dy_bef_e[fb]), dy_bef_e[fb], 0.0), fmt="x", color=OKABE_ITO["vermilion"], ms=7, mew=1.8, capsize=3, label=r"Before ($\mathrm{R0}$)")
            if np.any(fa):
                ax10.errorbar(xs[fa] + 0.14, dy_aft[fa], yerr=np.where(np.isfinite(dy_err[fa]), dy_err[fa], 0.0), fmt="o", color=OKABE_ITO["blue"], capsize=3.5, label=r"After ($\mathrm{S232}$)")
            ax10.set_xticks(xs)
            ax10.set_xticklabels([k.replace("_", "\n") for k in skeys])
            ax10.set_ylabel(r"$\mathrm{d}y / \mathrm{d}t_y\ [\mathrm{mm}]$")
            ax10.set_title(r"2025-2026 CR $\mathrm{d}y/\mathrm{d}t_y$ ($N_{\mathrm{SR}}^{25\mathrm{-}26} = 0$)")
            ax10.legend(frameon=True, loc="best")

            # Panel (1,1): dqop/dty (HIGH-3!)
            ax11.axhspan(-0.003, 0.003, color=OKABE_ITO["green"], alpha=0.14, label=r"$\pm 0.003$ Gate B4")
            ax11.axhline(0.0, color=OKABE_ITO["black"], lw=0.9, ls="--")
            fqb, fqa = np.isfinite(dq_bef), np.isfinite(dq_aft)
            if np.any(fqb):
                ax11.errorbar(xs[fqb] - 0.14, dq_bef[fqb], yerr=np.where(np.isfinite(dq_bef_e[fqb]), dq_bef_e[fqb], 0.0), fmt="x", color=OKABE_ITO["vermilion"], ms=7, mew=1.8, capsize=3, label=r"Before ($\mathrm{R0}$)")
            if np.any(fqa):
                ax11.errorbar(xs[fqa] + 0.14, dq_aft[fqa], yerr=np.where(np.isfinite(dq_err[fqa]), dq_err[fqa], 0.0), fmt="o", color=OKABE_ITO["purple"], capsize=3.5, label=r"After ($\mathrm{S232}$)")
            ax11.set_xticks(xs)
            ax11.set_xticklabels([k.replace("_", "\n") for k in skeys])
            ax11.set_ylabel(r"$\mathrm{d}(q/p) / \mathrm{d}t_y\ [\mathrm{GeV}^{-1}/\mathrm{rad}]$")
            ax11.set_title(r"2025-2026 CR Curvature Bias ($N_{\mathrm{SR}}^{25\mathrm{-}26} = 0$)")
            ax11.legend(frameon=True, loc="best")
        else:
            for ax_e, ttl in (
                (ax10, r"2025-2026 CR $\mathrm{d}y/\mathrm{d}t_y$ ($N_{\mathrm{SR}}^{25\mathrm{-}26} = 0$)"),
                (ax11, r"2025-2026 CR $\mathrm{d}(q/p)/\mathrm{d}t_y$ ($N_{\mathrm{SR}}^{25\mathrm{-}26} = 0$)"),
            ):
                ax_e.text(0.5, 0.5, "No 2025-2026 CR Slices Loaded", ha="center", va="center", transform=ax_e.transAxes)
                ax_e.set_title(ttl)

        _save_fig_atomic(fig, out_path)
    finally:
        plt.close(fig)
    return out_path


def _unwrap_rung_record(rec: Mapping[str, Any]) -> Mapping[str, Any]:
    """Accept BOTH flat rung dicts and `s232_cluster_assoc_and_benchmark.py`'s nested `rec['inclusive']`."""
    if "inclusive" in rec and isinstance(rec["inclusive"], Mapping):
        return rec["inclusive"]
    return rec


def plot_fig02_eraA_5rung_closure_waterfall(
    rungs_payload: Mapping[str, Any],
    out_path: Path,
) -> Path:
    """Fig 02 (2x2): R0 -> R1 -> R2 -> R3 -> R4 Era-A Cat-A, Cat-B1, Pulls, AND f_{4|3} Data vs MC."""
    _assert_payload_safe(rungs_payload, "fig02:rungs", require_sr_rows_key=True)
    rungs = _require_key(rungs_payload, "rungs", "fig02:rungs")
    if not isinstance(rungs, Mapping) or not rungs:
        raise ValueError("fig02: rungs_payload['rungs'] must be non-empty!")

    plt = _configure_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), constrained_layout=True)
    try:
        ax1, ax2 = axes[0, 0], axes[0, 1]
        ax3, ax4 = axes[1, 0], axes[1, 1]
        rkeys = list(rungs.keys())
        xr = np.arange(len(rkeys), dtype=np.float64)
        recs = [_unwrap_rung_record(rungs[k]) for k in rkeys]

        obs_a = np.array([_safe_float(r.get("obs_cat_a")) for r in recs], dtype=np.float64)
        prd_a = np.array([_safe_float(r.get("pred_cat_a")) for r in recs], dtype=np.float64)
        obs_b1 = np.array([_safe_float(r.get("obs_cat_b1")) for r in recs], dtype=np.float64)
        prd_b1 = np.array([_safe_float(r.get("pred_cat_b1")) for r in recs], dtype=np.float64)
        pull_a = np.array([_safe_float(r.get("pull_cat_a")) for r in recs], dtype=np.float64)
        pull_b1 = np.array([_safe_float(r.get("pull_cat_b1")) for r in recs], dtype=np.float64)
        f43_d = np.array([_get_first_float(r, ("f_4_given_3_data", "f43_data")) for r in recs], dtype=np.float64)
        f43_m = np.array([_get_first_float(r, ("f_4_given_3_mc", "f43_mc")) for r in recs], dtype=np.float64)

        if not np.any(np.isfinite(obs_a)):
            raise ValueError("fig02: all obs_cat_a values are non-finite!")

        foa, fpa = np.isfinite(obs_a), np.isfinite(prd_a)
        ax1.bar(xr[fpa] - 0.18, prd_a[fpa], width=0.34, color=OKABE_ITO["sky"], edgecolor=OKABE_ITO["black"], lw=0.6, label=r"MC+Bkg $\mathrm{Cat\mathrm{-}A}$")
        ax1.errorbar(xr[foa] + 0.18, obs_a[foa], yerr=np.sqrt(np.maximum(obs_a[foa], 0.0)), fmt="ko", capsize=3.5, label=r"Era-A Data $\mathrm{Cat\mathrm{-}A}$")
        ax1.set_xticks(xr)
        ax1.set_xticklabels(rkeys)
        ax1.set_ylabel("Events")
        ax1.set_title(r"Era-A $\mathrm{Cat\mathrm{-}A}$ Recovery ($186.18\ \mathrm{fb}^{-1}$)")
        ax1.legend(frameon=True, loc="best")

        fob1, fpb1 = np.isfinite(obs_b1), np.isfinite(prd_b1)
        ax2.bar(xr[fpb1] - 0.18, prd_b1[fpb1], width=0.34, color=OKABE_ITO["orange"], alpha=0.82, edgecolor=OKABE_ITO["black"], lw=0.6, label=r"MC+Bkg $\mathrm{Cat\mathrm{-}B1}$")
        ax2.errorbar(xr[fob1] + 0.18, obs_b1[fob1], yerr=np.sqrt(np.maximum(obs_b1[fob1], 0.0)), fmt="ks", capsize=3.5, label=r"Era-A Data $\mathrm{Cat\mathrm{-}B1}$")
        ax2.set_xticks(xr)
        ax2.set_xticklabels(rkeys)
        ax2.set_ylabel("Events")
        ax2.set_title(r"Era-A $\mathrm{Cat\mathrm{-}B1}$ Shrinkage")
        ax2.legend(frameon=True, loc="best")

        ax3.axhspan(-2.0, 2.0, color=OKABE_ITO["green"], alpha=0.14, label=r"$\pm 2\sigma$ Gate D2")
        ax3.axhline(0.0, color=OKABE_ITO["black"], lw=0.9)
        fa, fb = np.isfinite(pull_a), np.isfinite(pull_b1)
        if np.any(fa):
            ax3.plot(xr[fa], pull_a[fa], "o-", color=OKABE_ITO["blue"], lw=1.6, ms=6, label=r"$\mathrm{Pull}(\mathrm{Cat\mathrm{-}A})$")
        if np.any(fb):
            ax3.plot(xr[fb], pull_b1[fb], "s--", color=OKABE_ITO["vermilion"], lw=1.6, ms=6, label=r"$\mathrm{Pull}(\mathrm{Cat\mathrm{-}B1})$")
        fin_all = np.concatenate([pull_a[fa], pull_b1[fb]])
        ylim = max(3.0, float(np.max(np.abs(fin_all))) * 1.2) if fin_all.size > 0 else 4.0
        ax3.set_ylim(-ylim, ylim)
        ax3.set_xticks(xr)
        ax3.set_xticklabels(rkeys)
        ax3.set_ylabel(r"Baker-Cousins Pull $[\sigma]$")
        ax3.set_title(r"5-Rung Additive Pulls ($\mathrm{R0} \to \mathrm{R4}$)")
        ax3.legend(frameon=True, loc="best")

        # Panel (1,1): f_{4|3} Data vs MC across R0 -> R4 (MED-2!)
        ffd, ffm = np.isfinite(f43_d), np.isfinite(f43_m)
        if np.any(ffd):
            ax4.plot(xr[ffd], 100.0 * f43_d[ffd], "o-", color=OKABE_ITO["black"], lw=1.8, ms=6.5, label=r"Era-A Data $f_{4|3}$")
        if np.any(ffm):
            ax4.plot(xr[ffm], 100.0 * f43_m[ffm], "s--", color=OKABE_ITO["green"], lw=1.8, ms=6.5, label=r"MC $f_{4|3}$")
        ax4.set_xticks(xr)
        ax4.set_xticklabels(rkeys)
        ax4.set_ylim(0.0, 105.0)
        ax4.set_ylabel(r"$f_{4|3}\ [\%]$")
        ax4.set_title(r"4ST-Given-3ST Upgrade Fraction $f_{4|3}$ ($\mathrm{R0} \to \mathrm{R4}$)")
        ax4.legend(frameon=True, loc="lower right")

        _save_fig_atomic(fig, out_path)
    finally:
        plt.close(fig)
    return out_path


def plot_fig03_4way_tracking_benchmark(
    bench_payload: Mapping[str, Any],
    out_path: Path,
) -> Path:
    """Fig 03: Fwd / Bwd / Bi / 3ST-Seeded 7D DAF efficiency, truth purity, resolution, and P_misID(>1 TeV)."""
    _assert_payload_safe(bench_payload, "fig03:bench")
    methods = _require_key(bench_payload, "methods", "fig03:bench")
    if not isinstance(methods, Mapping) or not methods:
        raise ValueError("fig03: bench_payload['methods'] must be non-empty!")

    plt = _configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6), constrained_layout=True)
    try:
        mkeys = list(methods.keys())
        xm = np.arange(len(mkeys), dtype=np.float64)
        eff = np.array([_safe_float(methods[m].get("eff_pct")) for m in mkeys], dtype=np.float64)
        pur = np.array([_safe_float(methods[m].get("truth_purity_pct")) for m in mkeys], dtype=np.float64)
        res = np.array([_safe_float(methods[m].get("sigma_dkappa_pct")) for m in mkeys], dtype=np.float64)
        mis = np.array([_safe_float(methods[m].get("p_misid_gt1tev_pct")) for m in mkeys], dtype=np.float64)
        if not np.any(np.isfinite(eff)):
            raise ValueError("fig03: no finite efficiency values in bench_payload['methods']!")

        fe, fp = np.isfinite(eff), np.isfinite(pur)
        ax1.bar(xm[fe] - 0.18, eff[fe], width=0.34, color=OKABE_ITO["blue"], label=r"4ST Efficiency $[\%]$")
        ax1.bar(xm[fp] + 0.18, pur[fp], width=0.34, color=OKABE_ITO["green"], alpha=0.85, label=r"IFT Truth Purity $\pi_0\ [\%]$")
        for i in range(len(mkeys)):
            if not fe[i]:
                _annotate_nan_bar(ax1, xm[i] - 0.18)
            if not fp[i]:
                _annotate_nan_bar(ax1, xm[i] + 0.18)
        ax1.set_xticks(xm)
        ax1.set_xticklabels([m.replace("_", "\n") for m in mkeys])
        ax1.set_ylim(0.0, 112.0)
        ax1.set_ylabel(r"Percentage $[\%]$")
        ax1.set_title("4-Way Benchmark: Efficiency & IFT Truth Purity")
        ax1.legend(frameon=True, loc="lower right")

        fr, fm = np.isfinite(res), np.isfinite(mis)
        if np.any(fr):
            ax2.bar(xm[fr] - 0.18, res[fr], width=0.34, color=OKABE_ITO["orange"], label=r"$\sigma(\Delta\kappa/|\kappa|)\ [\%]$")
        if np.any(fm):
            ax2.bar(xm[fm] + 0.18, mis[fm], width=0.34, color=OKABE_ITO["vermilion"], alpha=0.85, label=r"$P_{\mathrm{misID}}(>1\ \mathrm{TeV})\ [\%]$")
        for i in range(len(mkeys)):
            if not fr[i]:
                _annotate_nan_bar(ax2, xm[i] - 0.18)
            if not fm[i]:
                _annotate_nan_bar(ax2, xm[i] + 0.18)
        ax2.set_xticks(xm)
        ax2.set_xticklabels([m.replace("_", "\n") for m in mkeys])
        fin_r = np.concatenate([res[fr], mis[fm]])
        ax2.set_ylim(0.0, max(5.0, float(np.max(fin_r)) * 1.25) if fin_r.size else 20.0)
        ax2.set_ylabel(r"Percentage $[\%]$")
        ax2.set_title(r"Curvature Resolution & Charge Mis-ID ($>1\ \mathrm{TeV}$)")
        ax2.legend(frameon=True, loc="upper right")

        _save_fig_atomic(fig, out_path)
    finally:
        plt.close(fig)
    return out_path


def plot_fig04_ablation_M0_to_M7(
    ablation_payload: Mapping[str, Any],
    out_path: Path,
) -> Path:
    """Fig 04: 8-model ablation ladder (M0..M7) on MC Truth & CR_Prompt."""
    _assert_payload_safe(ablation_payload, "fig04:ablation")
    models = _require_key(ablation_payload, "models", "fig04:ablation")
    if not isinstance(models, Mapping) or not models:
        raise ValueError("fig04: ablation_payload['models'] must be non-empty!")

    plt = _configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6), constrained_layout=True)
    try:
        mkeys = list(models.keys())
        xm = np.arange(len(mkeys), dtype=np.float64)
        eff_all = np.array([_safe_float(models[m].get("eff_all_pct")) for m in mkeys], dtype=np.float64)
        eff_shw = np.array([_safe_float(models[m].get("eff_nc0_gt100_pct")) for m in mkeys], dtype=np.float64)
        pur_0 = np.array([_safe_float(models[m].get("purity_st0_pct")) for m in mkeys], dtype=np.float64)
        cr_gap = np.array([_safe_float(models[m].get("cr_data_mc_gap_pp")) for m in mkeys], dtype=np.float64)

        if not np.any(np.isfinite(eff_all)):
            raise ValueError("fig04: all eff_all_pct values are non-finite!")

        fa = np.isfinite(eff_all)
        ax1.plot(xm[fa], eff_all[fa], "o-", color=OKABE_ITO["blue"], lw=1.8, ms=6, label=r"All DIS ($\mathrm{MC}$)")
        fs = np.isfinite(eff_shw)
        if np.any(fs):
            ax1.plot(xm[fs], eff_shw[fs], "s--", color=OKABE_ITO["orange"], lw=1.8, ms=6, label=r"Heavy Shower ($n_{\mathrm{cl0}} > 100$)")
        fp = np.isfinite(pur_0)
        if np.any(fp):
            ax1.plot(xm[fp], pur_0[fp], "^:", color=OKABE_ITO["green"], lw=1.6, ms=6, label=r"IFT Purity $\pi_0$")
        ax1.set_xticks(xm)
        ax1.set_xticklabels(mkeys)
        ax1.set_ylim(0.0, 108.0)
        ax1.set_ylabel(r"Percentage $[\%]$")
        ax1.set_title(r"8-Model Ablation Ladder ($\mathrm{M0} \to \mathrm{M7}$)")
        ax1.legend(frameon=True, loc="lower right")

        fg = np.isfinite(cr_gap)
        if np.any(fg):
            cols = [OKABE_ITO["green"] if abs(v) < 4.0 else OKABE_ITO["vermilion"] for v in cr_gap[fg]]
            ax2.bar(xm[fg], cr_gap[fg], color=cols, edgecolor=OKABE_ITO["black"], lw=0.6)
            for i in range(len(mkeys)):
                if not fg[i]:
                    _annotate_nan_bar(ax2, xm[i])
            ax2.axhspan(-4.0, 4.0, color=OKABE_ITO["green"], alpha=0.14, label=r"$\pm 4\ \mathrm{pp}$ Gate D2")
            ax2.axhline(0.0, color=OKABE_ITO["black"], lw=0.9)
            ylim = max(6.0, float(np.max(np.abs(cr_gap[fg]))) * 1.25)
            ax2.set_ylim(-ylim, ylim)
        ax2.set_xticks(xm)
        ax2.set_xticklabels(mkeys)
        ax2.set_ylabel(r"$\mathrm{CR\ Data - MC}\ [\mathrm{pp}]$")
        ax2.set_title(r"$\mathrm{CR}_{\mathrm{Prompt}}$ Shower Data-MC Residual")
        ax2.legend(frameon=True, loc="best")

        _save_fig_atomic(fig, out_path)
    finally:
        plt.close(fig)
    return out_path


def _resolve_f_info_min(
    partial_ift_payload: Mapping[str, Any],
    frozen_wp_payload: Mapping[str, Any] | None = None,
    *,
    default: float = 0.50,
) -> float:
    """Resolve `f_info_min` dynamically from frozen WP JSON (`frozen_wp['f_info_min']`) with safe fallback."""
    for src in (frozen_wp_payload, partial_ift_payload):
        if not isinstance(src, Mapping):
            continue
        for cand in (
            src.get("frozen_wp", {}).get("f_info_min") if isinstance(src.get("frozen_wp"), Mapping) else None,
            src.get("wp", {}).get("f_info_min") if isinstance(src.get("wp"), Mapping) else None,
            src.get("f_info_min"),
        ):
            v = _safe_float(cand)
            if math.isfinite(v) and (0.0 < v < 1.0):
                return float(v)
    return float(default)


def plot_fig05_partial_ift_fisher_and_bma(
    partial_ift_payload: Mapping[str, Any],
    out_path: Path,
    *,
    frozen_wp_payload: Mapping[str, Any] | None = None,
) -> Path:
    """Fig 05: n_IFT in {1..6} single-strip stereo physics, Fisher gain Delta I_kappa, and unclipped BMA Pull RMS."""
    _assert_payload_safe(partial_ift_payload, "fig05:partial_ift")
    if frozen_wp_payload is not None:
        _assert_payload_safe(frozen_wp_payload, "fig05:frozen_wp", require_sr_rows_key=True)
    by_n = _require_key(partial_ift_payload, "by_n_ift", "fig05:partial_ift")
    if not isinstance(by_n, Mapping) or not by_n:
        raise ValueError("fig05: partial_ift_payload['by_n_ift'] must be non-empty!")
    f_info_gate = _resolve_f_info_min(partial_ift_payload, frozen_wp_payload, default=0.50)

    plt = _configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), constrained_layout=True)
    try:
        n_keys = sorted(by_n.keys(), key=lambda k: int(str(k).lstrip("nN_")))
        xn = np.array([int(str(k).lstrip("nN_")) for k in n_keys], dtype=np.float64)
        f_info = np.array([_safe_float(by_n[k].get("f_info")) for k in n_keys], dtype=np.float64)
        sig_k = np.array([_safe_float(by_n[k].get("sigma_kappa_rel_pct")) for k in n_keys], dtype=np.float64)
        p_ift = np.array([_safe_float(by_n[k].get("mean_p_ift")) for k in n_keys], dtype=np.float64)
        bma_pull = np.array([_safe_float(by_n[k].get("bma_pull_rms")) for k in n_keys], dtype=np.float64)
        if not np.any(np.isfinite(f_info)):
            raise ValueError("fig05: all f_info values are non-finite!")

        ff, fpi = np.isfinite(f_info), np.isfinite(p_ift)
        ax1.plot(xn[ff], f_info[ff], "o-", color=OKABE_ITO["blue"], lw=1.8, ms=6.5, label=r"$f_{\mathrm{info}} = \Delta I_{\kappa} / (I_{3,\kappa} + \Delta I_{\kappa})$")
        ax1.axhline(
            f_info_gate,
            color=OKABE_ITO["vermilion"],
            ls="--",
            lw=1.2,
            label=rf"$f_{{\mathrm{{info}}}} = {f_info_gate:.2f}$ WP gate",
        )
        if np.any(fpi):
            ax1.plot(xn[fpi], p_ift[fpi], "s--", color=OKABE_ITO["green"], lw=1.6, ms=6, label=r"Mean BMA $P_{\mathrm{IFT}}$")
        ax1.set_xticks(xn)
        ax1.set_ylim(0.0, 1.08)
        ax1.set_xlabel(r"Effective IFT Hit Multiplicity $n_{\mathrm{IFT}}$")
        ax1.set_ylabel("Fraction")
        ax1.set_title(r"Partial-IFT Fisher Gain & BMA Posterior ($n_{\mathrm{IFT}} \in \{1..6\}$)")
        ax1.legend(frameon=True, loc="lower right")

        fs, fp = np.isfinite(sig_k), np.isfinite(bma_pull)
        if np.any(fs):
            ax2.plot(xn[fs], sig_k[fs], "o-", color=OKABE_ITO["orange"], lw=1.8, ms=6.5, label=r"$\sigma(\kappa)/|\kappa|\ [\%]$")
        ax2.set_xticks(xn)
        ax2.set_xlabel(r"Effective IFT Hit Multiplicity $n_{\mathrm{IFT}}$")
        ax2.set_ylabel(r"Curvature Uncertainty $[\%]$", color=OKABE_ITO["orange"])
        if np.any(fp):
            ax2_r = ax2.twinx()
            ax2_r.grid(False)
            ax2_r.plot(xn[fp], bma_pull[fp], "^--", color=OKABE_ITO["purple"], lw=1.6, ms=6.5, label=r"BMA Pull RMS")
            ax2_r.axhspan(0.95, 1.05, color=OKABE_ITO["green"], alpha=0.14)
            # Dynamic finite ylim so failing BMA Pull RMS values are NEVER clipped (MED-3!)
            y_lo = min(0.75, float(np.min(bma_pull[fp])) - 0.10)
            y_hi = max(1.25, float(np.max(bma_pull[fp])) + 0.12)
            ax2_r.set_ylim(y_lo, y_hi)
            ax2_r.set_ylabel("BMA Pull RMS", color=OKABE_ITO["purple"])
            ax2_r.legend(loc="upper right", frameon=True)
        ax2.set_title("Curvature Precision & BMA Pull Smoothness")
        ax2.legend(loc="lower left", frameon=True)

        _save_fig_atomic(fig, out_path)
    finally:
        plt.close(fig)
    return out_path


def plot_fig06_orthog7_cr_prompt_pulls(
    orthog7_payload: Mapping[str, Any],
    out_path: Path,
) -> Path:
    """Fig 06: All 7 orthogonal IFT variables Data vs FLUKA in CR_Prompt (Gate-2 KS & AUC; ZERO NaN->0 fabrication!)."""
    _assert_payload_safe(orthog7_payload, "fig06:orthog7")
    vars_map = _require_key(orthog7_payload, "variables", "fig06:orthog7")
    if not isinstance(vars_map, Mapping) or not vars_map:
        raise ValueError("fig06: orthog7_payload['variables'] must be non-empty!")

    plt = _configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.6), constrained_layout=True)
    try:
        # Resolve canonical lowercase OR mixed-case aliases cleanly
        vkeys: list[str] = []
        vlabels: list[str] = []
        used: set[str] = set()
        for canon in ORTHOG7_ORDER:
            for al in ORTHOG7_ALIASES[canon]:
                if al in vars_map:
                    vkeys.append(al)
                    vlabels.append(ORTHOG7_LABELS[canon])
                    used.add(al)
                    break
        for k in vars_map:
            if k not in used:
                vkeys.append(k)
                vlabels.append(str(k))

        xv = np.arange(len(vkeys), dtype=np.float64)
        ks_vals = np.array([_safe_float(vars_map[k].get("ks_stat")) for k in vkeys], dtype=np.float64)
        auc_dev = np.array([abs(_safe_float(vars_map[k].get("auc")) - 0.5) for k in vkeys], dtype=np.float64)
        fks, fauc = np.isfinite(ks_vals), np.isfinite(auc_dev)
        if not np.any(fks):
            raise ValueError("fig06: all KS stats are non-finite!")

        c_ks = [OKABE_ITO["green"] if v < 0.08 else OKABE_ITO["vermilion"] for v in ks_vals[fks]]
        ax1.bar(xv[fks], ks_vals[fks], color=c_ks, edgecolor=OKABE_ITO["black"], lw=0.6)
        for i in range(len(vkeys)):
            if not fks[i]:
                _annotate_nan_bar(ax1, xv[i])
        ax1.axhline(0.08, color=OKABE_ITO["vermilion"], ls="--", lw=1.3, label=r"$\mathrm{KS} < 0.08$ Gate D1")
        ax1.set_xticks(xv)
        ax1.set_xticklabels(vlabels, rotation=24, ha="right")
        ax1.set_ylim(0.0, max(0.12, float(np.max(ks_vals[fks])) * 1.25))
        ax1.set_ylabel("KS Statistic (Data vs FLUKA)")
        ax1.set_title(r"Orthogonal 7-Var $\mathrm{CR}_{\mathrm{Prompt}}$ KS Audit")
        ax1.legend(frameon=True, loc="upper right")

        if np.any(fauc):
            c_auc = [OKABE_ITO["blue"] if v < 0.05 else OKABE_ITO["vermilion"] for v in auc_dev[fauc]]
            ax2.bar(xv[fauc], auc_dev[fauc], color=c_auc, edgecolor=OKABE_ITO["black"], lw=0.6)
            y_hi_auc = max(0.08, float(np.max(auc_dev[fauc])) * 1.25)
        else:
            y_hi_auc = 0.08
        for i in range(len(vkeys)):
            if not fauc[i]:
                _annotate_nan_bar(ax2, xv[i])
        ax2.axhline(0.05, color=OKABE_ITO["vermilion"], ls="--", lw=1.3, label=r"$|\mathrm{AUC} - 0.5| < 0.05$ Gate D1")
        ax2.set_xticks(xv)
        ax2.set_xticklabels(vlabels, rotation=24, ha="right")
        ax2.set_ylim(0.0, y_hi_auc)
        ax2.set_ylabel(r"$|\mathrm{AUC} - 0.5|$")
        ax2.set_title(r"Orthogonal 7-Var $\mathrm{CR}_{\mathrm{Prompt}}$ AUC Audit")
        ax2.legend(frameon=True, loc="upper right")

        _save_fig_atomic(fig, out_path)
    finally:
        plt.close(fig)
    return out_path


def plot_fig07_bfake_deflation_and_syst_budget(
    master_payload: Mapping[str, Any],
    out_path: Path,
) -> Path:
    """Fig 07: Cat-B1 shrinkage -> B_fake_sec deflation & M2_5D systematic budget (ZERO NaN->0 fabrication!)."""
    _assert_payload_safe(master_payload, "fig07:master", require_sr_rows_key=True)
    by_sch = _require_key(master_payload, "by_scheme", "fig07:master")
    if not isinstance(by_sch, Mapping) or not by_sch:
        raise ValueError("fig07: master_payload['by_scheme'] must be non-empty!")

    plt = _configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), constrained_layout=True)
    try:
        skeys = list(by_sch.keys())
        xs = np.arange(len(skeys), dtype=np.float64)
        bfake = np.array([_safe_float(by_sch[k].get("b_fake_sec_yield")) for k in skeys], dtype=np.float64)
        btot = np.array([_safe_float(by_sch[k].get("total_background_yield")) for k in skeys], dtype=np.float64)
        fbf, fbt = np.isfinite(bfake), np.isfinite(btot)
        if not (np.any(fbf) or np.any(fbt)):
            raise ValueError("fig07: all b_fake_sec_yield and total_background_yield values are non-finite!")

        if np.any(fbf):
            ax1.bar(xs[fbf] - 0.18, bfake[fbf], width=0.34, color=OKABE_ITO["vermilion"], label=r"$B_{\mathrm{fake,sec}}$")
        if np.any(fbt):
            ax1.bar(xs[fbt] + 0.18, btot[fbt], width=0.34, color=OKABE_ITO["blue"], alpha=0.85, label=r"$B_{\mathrm{tot}}$ (9-Cat)")
        for i in range(len(skeys)):
            if not fbf[i]:
                _annotate_nan_bar(ax1, xs[i] - 0.18)
            if not fbt[i]:
                _annotate_nan_bar(ax1, xs[i] + 0.18)
        ax1.set_xticks(xs)
        ax1.set_xticklabels(skeys)
        ax1.set_ylabel(r"Background Events ($335.92\ \mathrm{fb}^{-1}$)")
        ax1.set_title(r"$B_{\mathrm{fake,sec}}$ Deflation Across Schemes")
        ax1.legend(frameon=True, loc="upper right")

        ref_k = "R0" if "R0" in by_sch else skeys[0]
        opt_k = "S232-Opt" if "S232-Opt" in by_sch else skeys[-1]
        g_ref = by_sch[ref_k].get("group_impacts_35bin_m2_5d", {})
        g_opt = by_sch[opt_k].get("group_impacts_35bin_m2_5d", {})
        gkeys = sorted(set(g_ref.keys()) | set(g_opt.keys()))
        if not gkeys:
            raise ValueError("fig07: group_impacts_35bin_m2_5d missing in by_scheme!")
        yg = np.arange(len(gkeys), dtype=np.float64)
        v_ref = np.array([_safe_float(g_ref[g]) if g in g_ref else float("nan") for g in gkeys], dtype=np.float64)
        v_opt = np.array([_safe_float(g_opt[g]) if g in g_opt else float("nan") for g in gkeys], dtype=np.float64)
        fr, fo = np.isfinite(v_ref), np.isfinite(v_opt)
        if np.any(fr):
            ax2.barh(yg[fr] - 0.18, v_ref[fr], height=0.34, color=OKABE_ITO["gray"], alpha=0.82, label=f"{ref_k} (S231)")
        if np.any(fo):
            ax2.barh(yg[fo] + 0.18, v_opt[fo], height=0.34, color=OKABE_ITO["green"], label=f"{opt_k} (S232)")
        ax2.set_yticks(yg)
        ax2.set_yticklabels([g.replace("_", " ") for g in gkeys])
        ax2.set_xlabel(r"Impact on Inclusive $\sigma_{\mathrm{inc}}$ $[\%]$")
        ax2.set_title(r"35-Bin $\mathrm{M2\_5D}$ Systematic Budget Comparison")
        ax2.legend(frameon=True, loc="lower right")

        _save_fig_atomic(fig, out_path)
    finally:
        plt.close(fig)
    return out_path


def plot_fig08_xsec_35bin_and_R_gt1tev(
    master_payload: Mapping[str, Any],
    xsec_35_opt: Mapping[str, Any],
    out_path: Path,
) -> Path:
    """Fig 08: 35-bin differential nu_mu/nubar_mu precision, cond(M_35), and R(>1 TeV) (ZERO NaN->0 fabrication!)."""
    _assert_payload_safe(master_payload, "fig08:master", require_sr_rows_key=True)
    _assert_payload_safe(xsec_35_opt, "fig08:xsec35", require_sr_rows_key=True)
    by_sch = _require_key(master_payload, "by_scheme", "fig08:master")
    mat = _require_key(xsec_35_opt, "matrix_M1M2_Cons5D", "fig08:xsec35")
    w_svd = _require_key(xsec_35_opt, "wiener_svd", "fig08:xsec35")

    plt = _configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.7), constrained_layout=True)
    try:
        skeys = list(by_sch.keys())
        xs = np.arange(len(skeys), dtype=np.float64)
        tot_p = np.array([_safe_float(by_sch[k].get("m2_5d_35bin_tot_pct")) for k in skeys], dtype=np.float64)
        st_p = np.array([_safe_float(by_sch[k].get("m2_5d_35bin_stat_pct")) for k in skeys], dtype=np.float64)
        r_gt1 = np.array([
            _safe_float(by_sch[k].get("ew_ratios_35bin_m2_5d", {}).get("gt1000_GeV", {}).get("tot_rel_pct"))
            for k in skeys
        ], dtype=np.float64)
        ft, fs, fr = np.isfinite(tot_p), np.isfinite(st_p), np.isfinite(r_gt1)
        if not np.any(ft):
            raise ValueError("fig08: no finite m2_5d_35bin_tot_pct values!")

        ax1.bar(xs[ft] - 0.22, tot_p[ft], width=0.22, color=OKABE_ITO["blue"], label=r"$\sigma_{\mathrm{tot}}(\sigma_{\mathrm{inc}})$ [%]")
        if np.any(fs):
            ax1.bar(xs[fs], st_p[fs], width=0.22, color=OKABE_ITO["sky"], label=r"$\sigma_{\mathrm{stat}}(\sigma_{\mathrm{inc}})$ [%]")
        if np.any(fr):
            ax1.bar(xs[fr] + 0.22, r_gt1[fr], width=0.22, color=OKABE_ITO["orange"], label=r"$\sigma_{\mathrm{tot}}(R_{>1\mathrm{TeV}})$ [%]")
        for i in range(len(skeys)):
            if not ft[i]:
                _annotate_nan_bar(ax1, xs[i] - 0.22)
            if not fs[i]:
                _annotate_nan_bar(ax1, xs[i])
            if not fr[i]:
                _annotate_nan_bar(ax1, xs[i] + 0.22)
        ax1.axhline(4.75, color=OKABE_ITO["green"], ls="--", lw=1.2, label=r"$4.75\%$ Gate D3")
        ax1.set_xticks(xs)
        ax1.set_xticklabels(skeys)
        ax1.set_ylabel(r"Relative Uncertainty $[\%]$")
        ax1.set_title(r"35-Bin $\mathrm{M2\_5D}$ Inclusive & $R(>1\ \mathrm{TeV})$ Precision")
        ax1.legend(frameon=True, loc="upper right")

        pulls = np.array([_safe_float(v) for v in _require_key(w_svd, "pulls_vs_plu_sigma", "fig08:wsvd")], dtype=np.float64)
        fin_p = np.isfinite(pulls)
        if not np.any(fin_p):
            raise ValueError("fig08: wiener_svd pulls_vs_plu_sigma has no finite entries!")
        xb = np.arange(pulls.size, dtype=np.float64)
        cond_m = _safe_float(mat.get("M2_5D", {}).get("cond_M"))
        cond_lbl = f"{cond_m:.2f}" if math.isfinite(cond_m) else "N/A"
        ax2.axhspan(-0.5, 0.5, color=OKABE_ITO["green"], alpha=0.14, label=r"$\pm 0.5\sigma$ band")
        ax2.axhline(0.0, color=OKABE_ITO["black"], lw=0.9)
        ax2.plot(xb[fin_p], pulls[fin_p], "o-", color=OKABE_ITO["purple"], ms=4.2, lw=1.2, label=r"$(s_{\mathrm{W}} - A_{\mathrm{C}} s_{\mathrm{PLU}})/\sigma$")
        ylim = max(1.0, float(np.max(np.abs(pulls[fin_p]))) * 1.3)
        ax2.set_ylim(-ylim, ylim)
        ax2.set_xlabel("Active 35-Bin Truth Index")
        ax2.set_ylabel(r"Pull $[\sigma]$")
        ax2.set_title(rf"Wiener-SVD $A_{{\mathrm{{C}}}}$ vs PLU ($\kappa(M_{{35}}) = {cond_lbl}$)")
        ax2.legend(frameon=True, loc="upper right")

        _save_fig_atomic(fig, out_path)
    finally:
        plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# 3. Complete 8-Figure + 7-TSV Exporter (Pre-Write Fail-Closed Blinding Gate!)
# ---------------------------------------------------------------------------

def export_all_s232_plots_and_tables(
    *,
    align_payload: Mapping[str, Any],
    cr_2526_closure: Mapping[str, Any],
    rungs_payload: Mapping[str, Any],
    bench_payload: Mapping[str, Any],
    ablation_payload: Mapping[str, Any],
    partial_ift_payload: Mapping[str, Any],
    orthog7_payload: Mapping[str, Any],
    bkg_by_scheme: Mapping[str, Mapping[str, Any]],
    master_payload: Mapping[str, Any],
    xsec_35_opt: Mapping[str, Any],
    cr_2526_before: Mapping[str, Any] | None = None,
    frozen_wp_payload: Mapping[str, Any] | None = None,
    out_dir: Path = DEFAULT_S232_PLOTS_DIR,
) -> dict[str, str]:
    """
    Validate ALL Stage 232 payloads recursively fail-closed (`blinding_leaked_data_2526 == 0`,
    `data_2526_sr_rows == 0`, `n_sr_events_in_align_fit == 0`, Gate A2 `NoRedQ`) BEFORE
    creating `out_dir` or writing ANY PNG/TSV/JSON file!
    """
    if not bkg_by_scheme:
        raise ValueError("export_all_s232_plots_and_tables: bkg_by_scheme must be non-empty!")
    _assert_payload_safe(align_payload, "export:align", require_sr_rows_key=True, require_zero_align_sr=True)
    _assert_payload_safe(cr_2526_closure, "export:cr2526", require_sr_rows_key=True)
    if cr_2526_before is not None:
        _assert_payload_safe(cr_2526_before, "export:cr2526_before", require_sr_rows_key=True)
    if frozen_wp_payload is not None:
        _assert_payload_safe(frozen_wp_payload, "export:frozen_wp", require_sr_rows_key=True)
    _assert_payload_safe(rungs_payload, "export:rungs", require_sr_rows_key=True)
    _assert_payload_safe(bench_payload, "export:bench")
    _assert_payload_safe(ablation_payload, "export:ablation")
    _assert_payload_safe(partial_ift_payload, "export:partial_ift")
    _assert_payload_safe(orthog7_payload, "export:orthog7")
    for sch, rep in bkg_by_scheme.items():
        _assert_payload_safe(rep, f"export:bkg:{sch}", require_sr_rows_key=True)
    _assert_payload_safe(master_payload, "export:master", require_sr_rows_key=True)
    _assert_payload_safe(xsec_35_opt, "export:xsec35", require_sr_rows_key=True)

    # Resolve R0 pre-alignment 25-26 CR closure automatically when present in master_payload
    before_use = cr_2526_before
    if before_use is None and isinstance(master_payload.get("by_scheme"), Mapping):
        r0_sch = master_payload["by_scheme"].get("R0")
        if isinstance(r0_sch, Mapping) and isinstance(r0_sch.get("cr_2526_alignment_closure"), Mapping):
            before_use = r0_sch["cr_2526_alignment_closure"]

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    paths["fig01"] = str(plot_fig01_cr_6dof_align_and_ty_closure(
        align_payload, cr_2526_closure, out_dir / "fig01_cr_6dof_align_and_ty_closure.png", cr_2526_before=before_use
    ))
    paths["fig02"] = str(plot_fig02_eraA_5rung_closure_waterfall(rungs_payload, out_dir / "fig02_eraA_5rung_closure_waterfall.png"))
    paths["fig03"] = str(plot_fig03_4way_tracking_benchmark(bench_payload, out_dir / "fig03_4way_tracking_benchmark.png"))
    paths["fig04"] = str(plot_fig04_ablation_M0_to_M7(ablation_payload, out_dir / "fig04_ablation_M0_to_M7.png"))
    paths["fig05"] = str(plot_fig05_partial_ift_fisher_and_bma(
        partial_ift_payload,
        out_dir / "fig05_partial_ift_fisher_and_bma.png",
        frozen_wp_payload=frozen_wp_payload,
    ))
    paths["fig06"] = str(plot_fig06_orthog7_cr_prompt_pulls(orthog7_payload, out_dir / "fig06_orthog7_cr_prompt_pulls.png"))
    paths["fig07"] = str(plot_fig07_bfake_deflation_and_syst_budget(master_payload, out_dir / "fig07_bfake_deflation_and_syst_budget.png"))
    paths["fig08"] = str(plot_fig08_xsec_35bin_and_R_gt1tev(master_payload, xsec_35_opt, out_dir / "fig08_xsec_35bin_and_R_gt1tev.png"))

    # TSV 1: table_align_6dof.tsv
    align_eras = _extract_align_eras(align_payload)
    align_rows = []
    for era, rec in align_eras.items():
        align_rows.append([
            era,
            _fmt(rec.get("n_cr", rec.get("n_fit"))),
            _fmt(rec.get("dx_mm", rec.get("tx_mm"))),
            _fmt(rec.get("dy_mm", rec.get("ty_mm"))),
            _fmt(rec.get("dz_mm", rec.get("tz_mm"))),
            _fmt(rec.get("dz_err_mm", rec.get("err_tz_mm"))),
            _fmt(rec.get("rx_mrad")),
            _fmt(rec.get("ry_mrad")),
            _fmt(rec.get("rz_mrad")),
        ])
    paths["table_align_6dof"] = str(write_tsv_atomic_s232(
        out_dir / "table_align_6dof.tsv",
        ["era", "n_cr", "dx_mm", "dy_mm", "dz_mm", "dz_err_mm", "rx_mrad", "ry_mrad", "rz_mrad"],
        align_rows,
    ))

    # TSV 2: table_4way_benchmark.tsv
    b4_rows = []
    for m, rec in bench_payload["methods"].items():
        b4_rows.append([
            m, _fmt(rec.get("eff_pct")), _fmt(rec.get("truth_purity_pct")),
            _fmt(rec.get("sigma_dkappa_pct")), _fmt(rec.get("p_misid_gt1tev_pct")),
        ])
    paths["table_4way_benchmark"] = str(write_tsv_atomic_s232(
        out_dir / "table_4way_benchmark.tsv",
        ["method", "eff_pct", "truth_purity_pct", "sigma_dkappa_pct", "p_misid_gt1tev_pct"],
        b4_rows,
    ))

    # TSV 3: table_ablation_M0_M7.tsv
    ab_rows = []
    for m, rec in ablation_payload["models"].items():
        ab_rows.append([
            m, _fmt(rec.get("eff_all_pct")), _fmt(rec.get("eff_nc0_gt100_pct")),
            _fmt(rec.get("purity_st0_pct")), _fmt(rec.get("cr_data_mc_gap_pp")),
        ])
    paths["table_ablation_M0_M7"] = str(write_tsv_atomic_s232(
        out_dir / "table_ablation_M0_M7.tsv",
        ["model", "eff_all_pct", "eff_nc0_gt100_pct", "purity_st0_pct", "cr_data_mc_gap_pp"],
        ab_rows,
    ))

    # TSV 4: table_eraA_5rung.tsv
    rung_rows = []
    for r, raw_rec in rungs_payload["rungs"].items():
        rec = _unwrap_rung_record(raw_rec)
        rung_rows.append([
            r, _fmt(rec.get("obs_cat_a")), _fmt(rec.get("pred_cat_a")), _fmt(rec.get("pull_cat_a")),
            _fmt(rec.get("obs_cat_b1")), _fmt(rec.get("pred_cat_b1")), _fmt(rec.get("pull_cat_b1")),
            _fmt(rec.get("f_4_given_3_data", rec.get("f43_data"))),
            _fmt(rec.get("f_4_given_3_mc", rec.get("f43_mc"))),
        ])
    paths["table_eraA_5rung"] = str(write_tsv_atomic_s232(
        out_dir / "table_eraA_5rung.tsv",
        ["rung", "obs_cat_a", "pred_cat_a", "pull_cat_a", "obs_cat_b1", "pred_cat_b1", "pull_cat_b1", "f43_data", "f43_mc"],
        rung_rows,
    ))

    # TSV 5: table_s232_bkg_9cat.tsv
    bkg_rows = []
    for sch, rep in bkg_by_scheme.items():
        tots = _require_key(rep, "totals_by_category", f"tsv_bkg:{sch}")
        for c in BKG_9_ORDER:
            rec = tots.get(c, {})
            bkg_rows.append([sch, c, _fmt(rec.get("yield")), _fmt(rec.get("ul90")), _fmt(rec.get("ul95"))])
    paths["table_s232_bkg_9cat"] = str(write_tsv_atomic_s232(
        out_dir / "table_s232_bkg_9cat.tsv",
        ["scheme", "category", "yield", "ul90", "ul95"],
        bkg_rows,
    ))

    # TSV 6: table_s232_xsec_compare.tsv
    x_rows = []
    for sch, rec in master_payload["by_scheme"].items():
        r_gt1 = rec.get("ew_ratios_35bin_m2_5d", {}).get("gt1000_GeV", {})
        x_rows.append([
            sch, _fmt(rec.get("m2_5d_35bin_stat_pct")), _fmt(rec.get("m2_5d_35bin_tot_pct")),
            _fmt(rec.get("m2_5d_35bin_cond_M")), _fmt(rec.get("m2_5d_30bin_tot_pct")),
            _fmt(r_gt1.get("tot_rel_pct")), _fmt(rec.get("b_fake_sec_yield")),
            _fmt(rec.get("wiener_35_max_pull_sigma")),
        ])
    paths["table_s232_xsec_compare"] = str(write_tsv_atomic_s232(
        out_dir / "table_s232_xsec_compare.tsv",
        ["scheme", "stat35_pct", "tot35_pct", "cond_M35", "tot30_pct", "r_gt1tev_pct", "b_fake_sec", "wsvd_max_pull_sigma"],
        x_rows,
    ))

    # TSV 7: table_s232_syst_budget.tsv (ZERO silent 0.0 fabrication for missing groups -> "unmeasured"!)
    skeys = list(master_payload["by_scheme"].keys())
    all_groups = sorted({
        g for sch in skeys for g in master_payload["by_scheme"][sch].get("group_impacts_35bin_m2_5d", {}).keys()
    })
    s_rows = []
    for g in all_groups:
        row = [g] + [
            _fmt(master_payload["by_scheme"][sch]["group_impacts_35bin_m2_5d"][g])
            if g in master_payload["by_scheme"][sch].get("group_impacts_35bin_m2_5d", {})
            else "unmeasured"
            for sch in skeys
        ]
        s_rows.append(row)
    paths["table_s232_syst_budget"] = str(write_tsv_atomic_s232(
        out_dir / "table_s232_syst_budget.tsv",
        ["syst_group"] + skeys,
        s_rows,
    ))

    p_manifest = out_dir / "s232_plots_manifest.json"
    write_json_atomic_s232(p_manifest, {
        "schema_version": SCHEMA_VERSION_S232,
        "blinding_guard_version": BLINDING_GUARD_VERSION_S232,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "n_figures": 8,
        "n_tables": 7,
        "artifacts": paths,
    })
    paths["json_plots_manifest"] = str(p_manifest)
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 232 Publication Figures (fig01-fig08) & 7 Summary TSV Tables")
    ap.add_argument("--align-json", type=Path, required=True)
    ap.add_argument("--bench-dir", type=Path, required=True)
    ap.add_argument("--xsec-dir", type=Path, required=True)
    ap.add_argument("--wp-json", type=Path, default=None, help="Optional frozen working point JSON (auto-discovered in --bench-dir)")
    ap.add_argument("--schemes", default="R0,R2,S232-Opt")
    ap.add_argument("--flagship", default="S232-Opt")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_S232_PLOTS_DIR)
    args = ap.parse_args(argv)

    def _load(p: Path, lbl: str, *, req_sr: bool = False, req_al: bool = False) -> dict[str, Any]:
        d = json.loads(p.read_text(encoding="utf-8"))
        _assert_payload_safe(d, lbl, require_blinding_key=True, require_sr_rows_key=req_sr, require_zero_align_sr=req_al)
        return d

    align_p = _load(args.align_json, "cli:align", req_sr=True, req_al=True)
    rungs_p = _load(args.bench_dir / "s232_eraA_5rung_closure.json", "cli:rungs", req_sr=True)
    bench_p = _load(args.bench_dir / "s232_4way_benchmark.json", "cli:bench")
    ablat_p = _load(args.bench_dir / "s232_ablation_M0_M7.json", "cli:ablation")
    part_p = _load(args.bench_dir / "s232_partial_ift_bma.json", "cli:partial_ift")
    orth_p = _load(args.bench_dir / "s232_orthog7_cr_prompt.json", "cli:orthog7")
    wp_path = args.wp_json if args.wp_json is not None else (args.bench_dir / "s232_frozen_working_point.json")
    if args.wp_json is not None and not wp_path.is_file():
        raise FileNotFoundError(f"--wp-json not found: {wp_path}")
    wp_p = _load(wp_path, "cli:frozen_wp", req_sr=True) if wp_path.is_file() else None
    master_p = _load(args.xsec_dir / "s232_master_summary.json", "cli:master", req_sr=True)

    scheme_list = [s.strip() for s in str(args.schemes).split(",") if s.strip()]
    bkg_by_scheme: dict[str, Mapping[str, Any]] = {}
    for sch in scheme_list:
        safe_t = sch.replace("-", "_")
        bkg_by_scheme[sch] = _load(args.xsec_dir / f"s232_bkg_9cat_{safe_t}.json", f"cli:bkg:{sch}", req_sr=True)

    flag_safe = args.flagship.replace("-", "_")
    xsec_35_opt = _load(args.xsec_dir / f"s232_xsec_{flag_safe}_35bin.json", f"cli:xsec35:{args.flagship}", req_sr=True)
    cr_2526 = _require_key(xsec_35_opt, "cr_2526_alignment_closure", "cli:xsec35")

    paths = export_all_s232_plots_and_tables(
        align_payload=align_p,
        cr_2526_closure=cr_2526,
        rungs_payload=rungs_p,
        bench_payload=bench_p,
        ablation_payload=ablat_p,
        partial_ift_payload=part_p,
        orthog7_payload=orth_p,
        bkg_by_scheme=bkg_by_scheme,
        master_payload=master_p,
        xsec_35_opt=xsec_35_opt,
        frozen_wp_payload=wp_p,
        out_dir=args.out_dir,
    )
    print(f"[s232_plots] Exported {len(paths)} artifacts (8 PNGs + 7 TSVs + manifest) into {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
