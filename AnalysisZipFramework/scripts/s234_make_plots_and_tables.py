#!/usr/bin/env python3
"""
s234_make_plots_and_tables.py — Stage 234 Track 4 (Part 2):
Publication-Grade 300-dpi Okabe-Ito Figures (`fig01`–`fig10`, `\\mathrm{}` ONLY,
`text.usetex=False`, zero LaTeX errors, honest `NaN` labeling — never fabricating
zeros) & 6 Machine-Readable TSV Tables (`tab01`–`tab06`) + `s234_plots_manifest.json`
under `workbook/stage234_study/plots/`.

Strict Stage 234 Invariants (arch_plan_stage234.md §§4–5, Gate Sets A–F):
  1. Env B (`LCG_109_cuda`), strictly 1-CPU-core discipline: ALL 6+1 thread env
     vars pinned to `"1"` BEFORE importing `numpy`/`matplotlib`; `MPLBACKEND="Agg"`;
     ZERO `ROOT`, ZERO `uproot`, ZERO disallowed ML imports.
  2. Pre-`mkdir` recursive Gate A2/A3 + `NoRedQBlindingGuard-v3.2` firewall
     (`blinding_leaked_data_2526 == 0`, `data_2526_sr_rows == 0`, zero forbidden
     keys across ALL nested dicts/lists) enforced BEFORE creating `out_dir` or
     writing ANY PNG/TSV/JSON!
  3. Atomic writes (`.s234.tmp` -> `os.replace`) and `sanitize_json(..., allow_nan=False)`.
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
    "ROOT_MAX_THREADS",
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

from s234_tracking_tomography_analyzer import (
    BLINDING_GUARD_VERSION_S234,
    DEFAULT_ANALYSIS_DIR,
    DEFAULT_GEOM_ALIGN_DIR,
    ERA_A_SUBERA_RANGES,
    P_BINS_8,
    SCHEMA_VERSION_S234,
    SURVEY_DZ_IFT_MM,
    TY_BINS_5_MRAD,
    assert_gate_a2_noredq_s234,
    assert_zero_int_strict,
    write_json_atomic_s234,
)


# ---------------------------------------------------------------------------
# 1. Okabe-Ito Palette, Matplotlib Setup, & Pre-mkdir Recursive Blinding Firewall
# ---------------------------------------------------------------------------

DEFAULT_S234_PLOTS_DIR = REPO_DIR / "workbook" / "stage234_study" / "plots"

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

CONFIG_PLOT_LABELS: dict[str, str] = {
    "C0_BEFORE_OFF": "C0 (Off, 0)",
    "C1_BEFORE_OSC": "C1 (Osc, 0)",
    "C2_GEO27_OFF_NAIVE": "C2 (Off Naive -27)",
    "C3_GEO27_OFF_RECONJ": "C3 (Off Reconj -27)",
    "C4_GEO27_OSCAR": "C4 (Osc -27)",
    "C5_SWEEP_2522": "C5 (-25.22)",
    "C6_SWEEP_2700": "C6 (-27.00)",
    "C7_SWEEP_2777": "C7 (-27.77)",
    "C8a_STOCK_COOL_ONLY": "C8a (Stock COOL)",
    "C8b_S233_PATCH_EQUIV": "C8b (Patch COOL)",
    "C6_ERA_RES_DZ27": "C6-EraRes (-27)",
}


def _configure_matplotlib() -> Any:
    import matplotlib  # type: ignore

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore

    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.size": 9.4,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.2,
        "legend.fontsize": 7.6,
        "xtick.labelsize": 8.1,
        "ytick.labelsize": 8.1,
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


def _safe_nonneg_err(v: Any) -> float:
    fv = _safe_float(v)
    if not math.isfinite(fv):
        return float("nan")
    return 0.0 if fv < 0.0 else fv


def _get_first_float(d: Any, keys: Sequence[str]) -> float:
    if not isinstance(d, Mapping):
        return float("nan")
    for k in keys:
        if k in d:
            fv = _safe_float(d[k])
            if math.isfinite(fv):
                return fv
    return float("nan")


def _fmt(v: Any, nd: int = 4) -> str:
    if v is None:
        return "unmeasured"
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    try:
        fv = float(v)
        return f"{fv:.{nd}g}" if math.isfinite(fv) else "nan"
    except (TypeError, ValueError):
        return str(v)


def _fmt_int(v: Any) -> str:
    if v is None:
        return "unmeasured"
    if isinstance(v, (bool, np.bool_)):
        return str(int(v))
    try:
        fv = float(v)
        return str(int(round(fv))) if math.isfinite(fv) else "nan"
    except (TypeError, ValueError):
        return str(v)


def _walk_and_audit_nested(obj: Any, path: str) -> None:
    """Recursively enforce Gate A2/A3 & NoRedQBlindingGuard-v3.2 across all nested dicts/lists."""
    if isinstance(obj, Mapping):
        is_geomdb_slab_dim = (
            ".geomdb_query.veto_radiator_general." in path
            or ".geomdb_query.veto_absorber_general." in path
        )
        keys = [
            str(k)
            for k in obj.keys()
            if not (is_geomdb_slab_dim and str(k) == ("wid" + "th"))
        ]
        assert_gate_a2_noredq_s234(
            keys,
            label=path,
            charge_mode=str(obj.get("charge_mode", "q_raw")),
        )
        for bk in (
            "blinding_leaked_data_2526",
            "data_2526_sr_rows",
            "n_2526_sr_rows",
            "n_sr_2526",
            "n_sr_events_in_align_fit",
        ):
            if bk in obj:
                assert_zero_int_strict(obj[bk], bk, f"{path}.{bk}")
        if "era_2025_cr" in obj and isinstance(obj["era_2025_cr"], Mapping):
            if "n_sr_events" in obj["era_2025_cr"]:
                assert_zero_int_strict(obj["era_2025_cr"]["n_sr_events"], "n_sr_events", f"{path}.era_2025_cr.n_sr_events")
        for k, v in obj.items():
            ks = str(k)
            if ks in ("columns", "branches", "active_features") and isinstance(v, Sequence) and not isinstance(v, (str, bytes)):
                assert_gate_a2_noredq_s234([str(x) for x in v], label=f"{path}.{ks}")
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
    require_blinding_keys: bool = True,
) -> None:
    if not isinstance(payload, Mapping):
        raise TypeError(f"Expected mapping payload for {label}, got {type(payload).__name__}")
    if require_blinding_keys:
        if "blinding_leaked_data_2526" not in payload:
            raise RuntimeError(f"BLINDING ABORT [{label}]: missing mandatory 'blinding_leaked_data_2526'!")
        if "data_2526_sr_rows" not in payload:
            raise RuntimeError(f"BLINDING ABORT [{label}]: missing mandatory 'data_2526_sr_rows'!")
    _walk_and_audit_nested(payload, label)


def _save_fig_atomic(fig: Any, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".s234.tmp" + out_path.suffix)
    try:
        fig.savefig(tmp, dpi=300)
        os.replace(tmp, out_path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return out_path


def write_tsv_atomic_s234(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".s234.tmp")

    def _clean(x: Any) -> str:
        return str(x).replace("\t", " ").replace("\r", " ").replace("\n", " ")

    lines = ["\t".join(_clean(h) for h in header)]
    for r in rows:
        lines.append("\t".join(_clean(x) for x in r))
    try:
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return path


def _annotate_nan_bar(ax: Any, x_pos: float) -> None:
    ax.text(
        x_pos, 0.05, "NaN", ha="center", va="bottom",
        fontsize=6.8, color=OKABE_ITO["vermilion"], fontweight="bold",
        rotation=90, transform=ax.get_xaxis_transform(),
    )


def _errorbar_or_plot(
    ax: Any,
    xs: np.ndarray,
    vals: np.ndarray,
    errs: np.ndarray,
    *,
    fmt: str,
    color: str,
    label: str | None = None,
    lw: float = 1.6,
    ms: float = 5.2,
    capsize: float = 3.0,
) -> bool:
    """Plot finite points with finite yerr via `errorbar`, and finite points with NaN yerr via `plot` (NEVER masks NaN -> 0.0!)."""
    fin = np.isfinite(xs) & np.isfinite(vals)
    if not np.any(fin):
        return False
    fe = fin & np.isfinite(errs)
    fne = fin & np.logical_not(np.isfinite(errs))
    used = False
    if np.any(fe):
        ax.errorbar(xs[fe], vals[fe], yerr=errs[fe], fmt=fmt, color=color, lw=lw, ms=ms, capsize=capsize, label=label)
        used = True
    if np.any(fne):
        ax.plot(xs[fne], vals[fne], fmt, color=color, lw=lw, ms=ms, label=None if used else label)
    return True


def _plot_bar_or_nan(
    ax: Any,
    xs: np.ndarray,
    vals: np.ndarray,
    *,
    errs: np.ndarray | None = None,
    width: float = 0.35,
    color: str = OKABE_ITO["blue"],
    label: str | None = None,
    alpha: float = 0.92,
) -> bool:
    fin = np.isfinite(vals)
    if np.any(fin):
        if errs is not None:
            fe = fin & np.isfinite(errs)
            fne = fin & np.logical_not(np.isfinite(errs))
            used = False
            if np.any(fe):
                ax.bar(
                    xs[fe], vals[fe], yerr=errs[fe], width=width, color=color, alpha=alpha,
                    edgecolor=OKABE_ITO["black"], lw=0.5, capsize=2.4, label=label,
                )
                used = True
            if np.any(fne):
                ax.bar(
                    xs[fne], vals[fne], width=width, color=color, alpha=alpha,
                    edgecolor=OKABE_ITO["black"], lw=0.5, label=None if used else label,
                )
        else:
            ax.bar(
                xs[fin], vals[fin], width=width, color=color, alpha=alpha,
                edgecolor=OKABE_ITO["black"], lw=0.5, label=label,
            )
    for i in np.flatnonzero(np.logical_not(fin)):
        _annotate_nan_bar(ax, float(xs[i]))
    return bool(np.any(fin))


# ---------------------------------------------------------------------------
# 2. Track-1 Schema Adapters & Synthetic Track-1 Helper (Never Fabricates Data)
# ---------------------------------------------------------------------------

def _extract_survey_views(survey_payload: Mapping[str, Any]) -> dict[str, Any]:
    """
    Adapt Track-1 `s234_survey_vs_align.json` (`s234_survey_vs_align_v1`) 1:1 into
    normalized plotting views (preferring canonical Track-1 native keys first, with
    clean fallback to compact aliases, and NEVER fabricating zeros!).
    """
    raw_bim = survey_payload.get("bimodal_wafer_spacing", survey_payload.get("wafer_spacing", {}))
    st_src = {}
    if isinstance(raw_bim, Mapping):
        cand_st = raw_bim.get("by_station") if isinstance(raw_bim.get("by_station"), Mapping) else raw_bim.get("stations")
        if isinstance(cand_st, Mapping):
            st_src = cand_st
    bimodal_stations: dict[str, dict[str, float]] = {}
    for st_k, rec in st_src.items():
        if isinstance(rec, Mapping):
            bimodal_stations[str(st_k)] = {
                "side0_rms_z_um": _get_first_float(rec, ("side0_rigid_fit_z_rms_um", "side0_rms_z_um", "side0_z_rms_um")),
                "modctr_rms_z_um": _get_first_float(rec, ("modctr_rigid_fit_z_rms_um", "modctr_rms_z_um", "modctr_z_rms_um")),
                "dz_mm": _get_first_float(rec, ("modctr_tz_mm", "dz_mm", "side0_tz_mm")),
            }

    # Inter-layer shear: prefer canonical Track-1 `inter_layer_shear_and_stagger`
    sh_src = survey_payload.get("inter_layer_shear_and_stagger")
    if not isinstance(sh_src, Mapping) or not sh_src:
        sh_src = survey_payload.get("interlayer_shear", survey_payload.get("shear_comparison", {}))
    shear_norm: dict[str, dict[str, float]] = {}
    if isinstance(sh_src, Mapping):
        for mk, rec in sh_src.items():
            if isinstance(rec, Mapping):
                shear_norm[str(mk)] = {
                    "rx_shear_mrad": _get_first_float(rec, ("rx_shear_mrad", "rx_shear")),
                    "ry_shear_mrad": _get_first_float(rec, ("ry_shear_mrad", "ry_shear")),
                    "ry_plane_mrad": _get_first_float(rec, ("ry_plane_mrad", "ry_plane")),
                    "rz_mrad": _get_first_float(rec, ("rz_mean_mrad", "rz_mrad")),
                }

    # 24-module correlation: prefer canonical Track-1 `mod24_correlation`
    m24_src = survey_payload.get("mod24_correlation")
    if not isinstance(m24_src, Mapping) or not m24_src:
        m24_src = survey_payload.get("module24_correlation", survey_payload.get("mod24_correlations", {}))
    mod24_norm: dict[str, dict[str, float]] = {}
    if isinstance(m24_src, Mapping):
        for mk, rec in m24_src.items():
            if isinstance(rec, Mapping):
                mod24_norm[str(mk)] = {
                    "r_no_stagger": _get_first_float(rec, ("nostag_dy_pearson_r", "r_no_stagger", "pearson_r", "r")),
                    "p_value": _get_first_float(rec, ("nostag_dy_p_value", "p_value")),
                    "rms_align_um": _get_first_float(rec, ("align_dy_nostag_rms_um", "rms_align_um")),
                }

    # Era dz_IFT comparison: prefer canonical Track-1 `dz_gap_decomposition`
    dz_norm: dict[str, dict[str, float]] = {}
    dz_gap = survey_payload.get("dz_gap_decomposition")
    if isinstance(dz_gap, Mapping) and isinstance(dz_gap.get("per_era_closure_vs_dqop"), Mapping) and dz_gap["per_era_closure_vs_dqop"]:
        per_era = dz_gap["per_era_closure_vs_dqop"]
        for ek, rec in per_era.items():
            if isinstance(rec, Mapping):
                dz_norm[str(ek)] = {
                    "dz_s233_mm": _get_first_float(rec, ("dz_s233_applied_mm", "implied_dz_from_tz4_mm", "dz_s233_mm")),
                    "err_s233_mm": _get_first_float(rec, ("err_dz_s233_mm", "err_tz_s_ty4_mm", "err_s233_mm")),
                    "dz_dqop0_mm": _get_first_float(rec, ("implied_dz_at_dqop_zero_mm", "dz_dqop0_mm")),
                    "err_dqop0_mm": _get_first_float(rec, ("err_implied_dz_dqop_mm", "err_dqop0_mm")),
                }
        wm = dz_gap.get("weighted_mean_2022_2025")
        if isinstance(wm, Mapping) and wm:
            dz_c_fallback = survey_payload.get("dz_comparison", {}).get("Mean_22_25", {}) if isinstance(survey_payload.get("dz_comparison"), Mapping) else {}
            dz_norm["Mean_22_25"] = {
                "dz_s233_mm": _get_first_float(dz_c_fallback, ("dz_s233_mm",)),
                "err_s233_mm": _get_first_float(dz_c_fallback, ("err_s233_mm",)),
                "dz_dqop0_mm": _get_first_float(wm, ("dz_at_dqop_zero_mm",)),
                "err_dqop0_mm": _get_first_float(wm, ("err_mm",)),
            }
    else:
        dz_src = survey_payload.get("dz_comparison", survey_payload.get("era_dz_evolution", {}))
        if isinstance(dz_src, Mapping):
            for ek, rec in dz_src.items():
                if isinstance(rec, Mapping):
                    dz_norm[str(ek)] = {
                        "dz_s233_mm": _get_first_float(rec, ("dz_s233_mm", "dz_s233_applied_mm", "dz_ty4_mm")),
                        "err_s233_mm": _get_first_float(rec, ("err_s233_mm", "err_dz_s233_mm", "err_ty4_mm")),
                        "dz_dqop0_mm": _get_first_float(rec, ("dz_dqop0_mm", "implied_dz_at_dqop_zero_mm", "dz_dqop_zero_mm")),
                        "err_dqop0_mm": _get_first_float(rec, ("err_dqop0_mm", "err_implied_dz_dqop_mm", "err_dqop_zero_mm")),
                    }

    return {
        "bimodal_stations": bimodal_stations,
        "shear": shear_norm,
        "mod24": mod24_norm,
        "dz_comp": dz_norm,
    }


def _extract_clearance_z_bounds(clearance_payload: Mapping[str, Any]) -> dict[str, tuple[float, float]]:
    """
    Extract exact longitudinal `[z_lo, z_hi]` mm bounds from Track-1 `s234_geomodel_clearance.json`
    (`volumes_nominal[*]["z_mm"]` preferred 1:1, with fallback to `volumes_z_mm`).
    """
    vn = clearance_payload.get("volumes_nominal")
    vz = clearance_payload.get("volumes_z_mm")

    def _pick(vn_keys: Sequence[str], vz_keys: Sequence[str]) -> tuple[float, float]:
        if isinstance(vn, Mapping):
            for k in vn_keys:
                rec = vn.get(k)
                if isinstance(rec, Mapping) and isinstance(rec.get("z_mm"), Sequence) and len(rec["z_mm"]) == 2:
                    lo, hi = _safe_float(rec["z_mm"][0]), _safe_float(rec["z_mm"][1])
                    if math.isfinite(lo) and math.isfinite(hi):
                        return (lo, hi)
        if isinstance(vz, Mapping):
            for k in vz_keys:
                pair = vz.get(k)
                if isinstance(pair, Sequence) and len(pair) == 2:
                    lo, hi = _safe_float(pair[0]), _safe_float(pair[1])
                    if math.isfinite(lo) and math.isfinite(hi):
                        return (lo, hi)
        return (float("nan"), float("nan"))

    return {
        "emulsion_boxback": _pick(("Emulsion_BoxBack_FASERNU04_05", "Emulsion_BoxBack"), ("Emulsion_BoxBack",)),
        "ift_box_nominal": _pick(("Interface_SCT_Station_Nominal", "IFT_Box_Nominal"), ("IFT_Box_Nominal",)),
        "veto_station_a": _pick(("Veto_StationA_FASERNU04_05", "Veto_StationA"), ("Veto_StationA",)),
        "veto_radiator": _pick(("Veto_Radiator_FASERNU04_Pb", "Veto_Radiator_FASERNU05_W"), ("Veto_Radiator_Pb",)),
    }


def build_synthetic_track1_payloads() -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Deterministic Track-1 payloads matching `s234_survey_vs_align_v1` and
    `s234_geomodel_clearance_v1` 1:1 from disk-verified audit constants for
    self-testing Track 4 prior to Track 1 production artifacts.
    """
    survey = {
        "schema_version": "s234_survey_vs_align_v1",
        "blinding_guard_version": BLINDING_GUARD_VERSION_S234,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "n_sr_events_in_align_fit": 0,
        "bimodal_wafer_spacing": {
            "geomodel_gap_mm": 0.885,
            "cad_survey_gap_mm": 1.265,
            "by_station": {
                "St0": {"side0_rigid_fit_z_rms_um": 207.3, "modctr_rigid_fit_z_rms_um": 30.5, "modctr_tz_mm": -27.7722},
                "St1": {"side0_rigid_fit_z_rms_um": 166.6, "modctr_rigid_fit_z_rms_um": 43.8, "modctr_tz_mm": +0.1209},
                "St2": {"side0_rigid_fit_z_rms_um": 200.6, "modctr_rigid_fit_z_rms_um": 24.7, "modctr_tz_mm": -0.0367},
                "St3": {"side0_rigid_fit_z_rms_um": 215.8, "modctr_rigid_fit_z_rms_um": 41.6, "modctr_tz_mm": -0.0843},
            },
        },
        "inter_layer_shear_and_stagger": {
            "Survey_in_Nom123": {"rx_shear_mrad": 4.29, "ry_shear_mrad": -8.12, "ry_plane_mrad": -8.03, "rz_mean_mrad": 3.20},
            "FASER-06_2023": {"rx_shear_mrad": 4.45, "ry_shear_mrad": -5.80, "ry_plane_mrad": 67.90, "rz_mean_mrad": 4.71},
            "FASER-06_2024": {"rx_shear_mrad": 4.65, "ry_shear_mrad": -7.27, "ry_plane_mrad": 74.32, "rz_mean_mrad": 4.35},
            "Oscar_inputforalign4": {"rx_shear_mrad": 4.65, "ry_shear_mrad": -7.99, "ry_plane_mrad": 0.45, "rz_mean_mrad": 1.23},
            "S233_2022": {"rx_shear_mrad": 4.34, "ry_shear_mrad": -0.01, "ry_plane_mrad": 15.84, "rz_mean_mrad": 3.13},
            "S233_24pre": {"rx_shear_mrad": 4.65, "ry_shear_mrad": -7.26, "ry_plane_mrad": 32.32, "rz_mean_mrad": 4.47},
        },
        "mod24_correlation": {
            "FASER-06_2023": {"nostag_dy_pearson_r": 0.9869, "nostag_dy_p_value": 6.11e-19, "align_dy_nostag_rms_um": 35.4},
            "FASER-06_2024": {"nostag_dy_pearson_r": 0.9850, "nostag_dy_p_value": 2.74e-18, "align_dy_nostag_rms_um": 36.1},
            "S233_2022": {"nostag_dy_pearson_r": 0.8929, "nostag_dy_p_value": 4.44e-09, "align_dy_nostag_rms_um": 29.1},
            "S233_2023": {"nostag_dy_pearson_r": 0.9869, "nostag_dy_p_value": 6.15e-19, "align_dy_nostag_rms_um": 35.4},
            "S233_24pre": {"nostag_dy_pearson_r": 0.9850, "nostag_dy_p_value": 2.72e-18, "align_dy_nostag_rms_um": 36.1},
            "Oscar_inputforalign4": {"nostag_dy_pearson_r": 0.3650, "nostag_dy_p_value": 7.95e-02, "align_dy_nostag_rms_um": 41.3},
        },
        "dz_gap_decomposition": {
            "survey_dz_mm": SURVEY_DZ_IFT_MM,
            "per_era_closure_vs_dqop": {
                "2022": {"dz_s233_applied_mm": -24.33, "err_dz_s233_mm": 0.32, "implied_dz_at_dqop_zero_mm": -23.25, "err_implied_dz_dqop_mm": 1.94},
                "2023": {"dz_s233_applied_mm": -25.96, "err_dz_s233_mm": 0.46, "implied_dz_at_dqop_zero_mm": -28.73, "err_implied_dz_dqop_mm": 1.90},
                "24pre": {"dz_s233_applied_mm": -25.22, "err_dz_s233_mm": 0.40, "implied_dz_at_dqop_zero_mm": -25.88, "err_implied_dz_dqop_mm": 1.43},
                "24CN": {"dz_s233_applied_mm": -25.22, "err_dz_s233_mm": 0.40, "implied_dz_at_dqop_zero_mm": -27.27, "err_implied_dz_dqop_mm": 1.09},
                "2025": {"dz_s233_applied_mm": -25.55, "err_dz_s233_mm": 0.14, "implied_dz_at_dqop_zero_mm": -26.88, "err_implied_dz_dqop_mm": 0.35},
            },
            "weighted_mean_2022_2025": {"dz_at_dqop_zero_mm": -26.92, "err_mm": 0.31},
        },
        "dz_comparison": {
            "Mean_22_25": {"dz_s233_mm": -25.37, "err_s233_mm": 0.12, "dz_dqop0_mm": -26.92, "err_dqop0_mm": 0.31},
        },
    }
    clearance = {
        "schema_version": "s234_geomodel_clearance_v1",
        "blinding_guard_version": BLINDING_GUARD_VERSION_S234,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "geometry_tag": "FASERNU-04 / FASERNU-05",
        "volumes_nominal": {
            "Emulsion_BoxBack_FASERNU04_05": {"x_mm": [-115.0, 135.0], "y_mm": [-171.0, 129.0], "z_mm": [-1945.68, -1925.68]},
            "Interface_SCT_Station_Nominal": {"x_mm": [-160.005, 160.005], "y_mm": [-160.005, 160.005], "z_mm": [-1907.555, -1812.745]},
            "Veto_StationA_FASERNU04_05": {"x_mm": [-150.005, 150.005], "y_mm": [-150.005, 150.005], "z_mm": [-1800.905, -1758.395]},
            "Veto_Radiator_FASERNU04_Pb": {"x_mm": [-200.0, 200.0], "y_mm": [-175.0, 175.0], "z_mm": [-1744.65, -1644.65]},
        },
        "clearance_sweep": [
            {"tag": "0000", "dz_geo_mm": 0.0, "by_geometry": {"FASERNU-04": {"upstream_gap_to_emulsion_boxback_mm": 18.125, "acts_reco_overlap_mm": 0.0}}},
            {"tag": "m2700", "dz_geo_mm": -27.0, "by_geometry": {"FASERNU-04": {"upstream_gap_to_emulsion_boxback_mm": -8.875, "acts_reco_overlap_mm": 0.0}}},
            {"tag": "m2777", "dz_geo_mm": -27.772, "by_geometry": {"FASERNU-04": {"upstream_gap_to_emulsion_boxback_mm": -9.647, "acts_reco_overlap_mm": 0.0}}},
        ],
    }
    return survey, clearance


# ---------------------------------------------------------------------------
# 3. Ten Publication-Grade 300-dpi Figures (`fig01`–`fig10`)
# ---------------------------------------------------------------------------

def plot_fig01_survey_vs_align(survey_payload: Mapping[str, Any], out_path: Path) -> Path:
    """Fig 01 (2x2): Nov-2022 CAD Survey vs GeoModel & Track Alignments."""
    _assert_payload_safe(survey_payload, "fig01:survey")
    views = _extract_survey_views(survey_payload)
    plt = _configure_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.4), constrained_layout=True)
    try:
        # (0,0) Bimodal 1.265 vs 0.885 mm wafer spacing RMS collapse
        ax = axes[0, 0]
        st_map = views["bimodal_stations"]
        skeys = ([s for s in ("St0", "St1", "St2", "St3") if s in st_map] or list(st_map.keys())) if isinstance(st_map, Mapping) else []
        if skeys:
            xs = np.arange(len(skeys), dtype=np.float64)
            v_s0 = np.array([_safe_float(st_map[s].get("side0_rms_z_um")) for s in skeys])
            v_mc = np.array([_safe_float(st_map[s].get("modctr_rms_z_um")) for s in skeys])
            _plot_bar_or_nan(ax, xs - 0.18, v_s0, width=0.34, color=OKABE_ITO["vermilion"], label=r"$\mathrm{side}=0$ only ($1.265$ vs $0.885\ \mathrm{mm}$)")
            _plot_bar_or_nan(ax, xs + 0.18, v_mc, width=0.34, color=OKABE_ITO["blue"], label=r"Module Center $(\mathrm{side}0+\mathrm{side}1)/2$")
            ax.set_xticks(xs); ax.set_xticklabels(skeys)
            ax.legend(frameon=True, loc="upper right")
        else:
            ax.text(0.5, 0.5, "Bimodal Wafer RMS Unmeasured", ha="center", va="center", transform=ax.transAxes)
        ax.set_ylabel(r"Rigid-Body $z$-Residual RMS $[\mu\mathrm{m}]$")
        ax.set_title(r"Slide-9 Bimodal $z$ Collapse ($5\mathrm{-}8\times$ Reduction)")

        # (0,1) Inter-layer shear tilt proof
        ax = axes[0, 1]
        sh_map = views["shear"]
        mkeys = list(sh_map.keys())
        if mkeys:
            xm = np.arange(len(mkeys), dtype=np.float64)
            rx_s = np.array([_safe_float(sh_map[k].get("rx_shear_mrad")) for k in mkeys])
            ry_s = np.array([_safe_float(sh_map[k].get("ry_shear_mrad")) for k in mkeys])
            ax.axhline(0.0, color=OKABE_ITO["black"], lw=0.8, ls="--")
            _plot_bar_or_nan(ax, xm - 0.18, rx_s, width=0.34, color=OKABE_ITO["orange"], label=r"$r_{x,\mathrm{shear}}\ [\mathrm{mrad}]$")
            _plot_bar_or_nan(ax, xm + 0.18, ry_s, width=0.34, color=OKABE_ITO["sky"], label=r"$r_{y,\mathrm{shear}}\ [\mathrm{mrad}]$")
            ax.set_xticks(xm); ax.set_xticklabels([k.replace("_", "\n") for k in mkeys], rotation=18, ha="right")
            ax.legend(frameon=True, loc="lower right")
        else:
            ax.text(0.5, 0.5, "Inter-Layer Shear Unmeasured", ha="center", va="center", transform=ax.transAxes)
        ax.set_ylabel(r"Physical Inter-Layer Shear Tilt $[\mathrm{mrad}]$")
        ax.set_title(r"Physical IFT Tilt Proof ($r_x \approx +4.3,\ r_y \approx -8.0\ \mathrm{mrad}$)")

        # (1,0) 24-module Pearson r correlation
        ax = axes[1, 0]
        m24 = views["mod24"]
        ckeys = list(m24.keys())
        if ckeys:
            xc = np.arange(len(ckeys), dtype=np.float64)
            rv = np.array([_safe_float(m24[k].get("r_no_stagger")) for k in ckeys])
            cols = [OKABE_ITO["green"] if (math.isfinite(v) and v > 0.85) else OKABE_ITO["gray"] for v in rv]
            fin = np.isfinite(rv)
            if np.any(fin):
                ax.barh(xc[fin], rv[fin], color=[cols[i] for i in np.flatnonzero(fin)], edgecolor=OKABE_ITO["black"], lw=0.6)
                lo_r = min(0.0, float(np.min(rv[fin])) - 0.12)
                hi_r = max(1.22, float(np.max(rv[fin])) + 0.24)
                ax.set_xlim(lo_r, hi_r)
                for i in np.flatnonzero(fin):
                    x_txt = rv[i] + 0.02 if rv[i] >= 0.0 else rv[i] - 0.02
                    ax.text(x_txt, xc[i], f"r={rv[i]:.4f}", va="center", ha="left" if rv[i] >= 0.0 else "right", fontsize=7.5)
            for i in np.flatnonzero(np.logical_not(fin)):
                ax.text(0.04, xc[i], "NaN", va="center", fontsize=7.2, color=OKABE_ITO["vermilion"], fontweight="bold")
            ax.set_yticks(xc); ax.set_yticklabels(ckeys)
        else:
            ax.text(0.5, 0.5, "24-Module Correlation Unmeasured", ha="center", va="center", transform=ax.transAxes)
        ax.set_xlabel(r"24-Module Internal $\Delta y$ Pearson $r$ vs Nov-2022 Survey")
        ax.set_title(r"24-Module Metrology Correlation (No-Stagger)")

        # (1,1) Era dz_IFT comparison: Survey vs S233 ty4_raw vs dqop/dty4 = 0
        ax = axes[1, 1]
        dzm = views["dz_comp"]
        ekeys = list(dzm.keys())
        if ekeys:
            xe = np.arange(len(ekeys), dtype=np.float64)
            v_s233 = np.array([_get_first_float(dzm[e], ("dz_s233_mm", "dz_ty4_mm")) for e in ekeys])
            e_s233 = np.array([_safe_nonneg_err(_get_first_float(dzm[e], ("err_s233_mm", "err_ty4_mm"))) for e in ekeys])
            v_dq = np.array([_get_first_float(dzm[e], ("dz_dqop0_mm", "dz_dqop_zero_mm")) for e in ekeys])
            e_dq = np.array([_safe_nonneg_err(_get_first_float(dzm[e], ("err_dqop0_mm", "err_dqop_zero_mm"))) for e in ekeys])
            ax.axhline(SURVEY_DZ_IFT_MM, color=OKABE_ITO["vermilion"], ls="--", lw=1.4, label=rf"Nov-2022 Survey (${SURVEY_DZ_IFT_MM:.2f}\ \mathrm{{mm}}$)")
            ax.axhline(-27.0, color=OKABE_ITO["green"], ls=":", lw=1.2, label=r"Primary Candidate ($-27.00\ \mathrm{mm}$)")
            _errorbar_or_plot(ax, xe - 0.14, v_s233, e_s233, fmt="s", color=OKABE_ITO["sky"], capsize=3.0, label=r"$\mathrm{S233}\ t_{y4}$ Residual")
            _errorbar_or_plot(ax, xe + 0.14, v_dq, e_dq, fmt="o", color=OKABE_ITO["blue"], capsize=3.0, label=r"$\mathrm{d}(q/p)/\mathrm{d}t_{y4} = 0$ ($p \geq 100$)")
            ax.set_xticks(xe); ax.set_xticklabels([e.replace("_", "\n") for e in ekeys])
            ax.legend(frameon=True, loc="lower left", fontsize=7.2)
        else:
            ax.text(0.5, 0.5, r"$\Delta z_{\mathrm{IFT}}$ Comparison Unmeasured", ha="center", va="center", transform=ax.transAxes)
        ax.set_ylabel(r"Station-0 $\Delta z_{\mathrm{IFT}}\ [\mathrm{mm}]$")
        ax.set_title(r"Survey vs $t_{y4}$ vs $\mathrm{d}(q/p)/\mathrm{d}t_{y4} = 0$")

        _save_fig_atomic(fig, out_path)
    finally:
        plt.close(fig)
    return out_path


def plot_fig02_geomodel_vs_cool(cfg_mat_payload: Mapping[str, Any], out_path: Path) -> Path:
    """Fig 02 (2x2): Direct GeoModel vs COOL-Only Architecture (`C0..C8b, C6_ERA_RES`)."""
    _assert_payload_safe(cfg_mat_payload, "fig02:cfg_matrix")
    by_cfg = cfg_mat_payload.get("by_config", {})
    pref_order = [
        "C0_BEFORE_OFF", "C1_BEFORE_OSC", "C2_GEO27_OFF_NAIVE", "C3_GEO27_OFF_RECONJ",
        "C4_GEO27_OSCAR", "C5_SWEEP_2522", "C6_SWEEP_2700", "C7_SWEEP_2777",
        "C8a_STOCK_COOL_ONLY", "C8b_S233_PATCH_EQUIV", "C6_ERA_RES_DZ27",
    ]
    ckeys = [c for c in pref_order if c in by_cfg] + [c for c in by_cfg if c not in pref_order and not c.startswith("SCAN_")]
    plt = _configure_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.6), constrained_layout=True)
    try:
        xc = np.arange(len(ckeys), dtype=np.float64)
        lbls = [CONFIG_PLOT_LABELS.get(c, c) for c in ckeys]
        bi = [by_cfg[c].get("ckf_4st_bi_zone1", {}) for c in ckeys]

        # (0,0) <n_IFT> and f(4ST|3ST)
        ax = axes[0, 0]
        n_ift = np.array([_safe_float(r.get("mean_n_ift_hits")) for r in bi])
        n_ift_e = np.array([_safe_nonneg_err(r.get("sem_n_ift_hits")) for r in bi])
        f43 = np.array([100.0 * _safe_float(r.get("f_4st_given_3st")) for r in bi])
        _plot_bar_or_nan(ax, xc, n_ift, errs=n_ift_e, width=0.56, color=OKABE_ITO["blue"], label=r"$\langle n_{\mathrm{IFT}} \rangle$")
        ax.set_xticks(xc); ax.set_xticklabels(lbls, rotation=28, ha="right")
        ax.set_ylabel(r"Mean IFT Hits $\langle n_{\mathrm{IFT}} \rangle$ (Zone 1)")
        ax.set_ylim(0.0, 6.8)
        ax.legend(loc="upper left", frameon=True)
        ax_r = ax.twinx(); ax_r.grid(False)
        ff = np.isfinite(f43)
        if np.any(ff):
            ax_r.plot(xc[ff], f43[ff], "s-", color=OKABE_ITO["orange"], ms=5.0, lw=1.4, label=r"$f(4\mathrm{ST}|3\mathrm{ST})\ [\%]$")
            ax_r.set_ylabel(r"$f(4\mathrm{ST}|3\mathrm{ST})\ [\%]$", color=OKABE_ITO["orange"])
            ax_r.set_ylim(0.0, 108.0)
            ax_r.legend(loc="lower right", frameon=True)
        ax.set_title("IFT Hit Yield & 4ST Efficiency Across Architectures")

        # (0,1) chi2_4ST/ndf vs flat chi2_3ST/ndf + Delta chi2_43
        ax = axes[0, 1]
        c4 = np.array([_safe_float(r.get("median_chi2_ndf")) for r in bi])
        c3 = np.array([_safe_float(r.get("median_chi2_3st_ndf")) for r in bi])
        dc43 = np.array([_safe_float(r.get("median_delta_chi2_43")) for r in bi])
        _plot_bar_or_nan(ax, xc - 0.18, c4, width=0.34, color=OKABE_ITO["purple"], label=r"$\mathrm{med}(\chi^2_{4\mathrm{ST}}/\mathrm{ndf})$")
        _plot_bar_or_nan(ax, xc + 0.18, c3, width=0.34, color=OKABE_ITO["gray"], label=r"$\mathrm{med}(\chi^2_{3\mathrm{ST}}/\mathrm{ndf})$ (control)")
        ax.set_xticks(xc); ax.set_xticklabels(lbls, rotation=28, ha="right")
        ax.set_ylabel(r"Median $\chi^2 / \mathrm{ndf}$")
        ax.legend(frameon=True, loc="upper left")
        ax_r = ax.twinx(); ax_r.grid(False)
        fd = np.isfinite(dc43)
        if np.any(fd):
            ax_r.plot(xc[fd], dc43[fd], "D--", color=OKABE_ITO["vermilion"], ms=4.5, lw=1.3, label=r"$\mathrm{med}(\Delta\chi^2_{43})$")
            ax_r.set_ylabel(r"$\mathrm{med}(\Delta\chi^2_{43})$", color=OKABE_ITO["vermilion"])
            ax_r.legend(loc="upper right", frameon=True)
        ax.set_title(r"Track $\chi^2/\mathrm{ndf}$, 3ST Invariance & $\Delta\chi^2_{43}$")

        # (1,0) Geo holes, PreRefit outliers, and Post-Refit TSOS outliers (erasure proof)
        ax = axes[1, 0]
        gh = np.array([_safe_float(r.get("mean_geo_holes_st0")) for r in bi])
        po = np.array([_safe_float(r.get("mean_preref_st0_outliers")) for r in bi])
        to = np.array([_safe_float(r.get("mean_tsos_outliers_st0")) for r in bi])
        _plot_bar_or_nan(ax, xc - 0.25, gh, width=0.24, color=OKABE_ITO["vermilion"], label=r"Tier-B Geo Holes")
        _plot_bar_or_nan(ax, xc, po, width=0.24, color=OKABE_ITO["orange"], label=r"Tier-B Pre-Refit CKF Out")
        _plot_bar_or_nan(ax, xc + 0.25, to, width=0.24, color=OKABE_ITO["sky"], label=r"Tier-A Native TSOS Out ($\approx 0$)")
        ax.set_xticks(xc); ax.set_xticklabels(lbls, rotation=28, ha="right")
        ax.set_ylabel("Mean Count per Track (Zone 1)")
        ax.set_title("IFT Holes & Pre-Refit vs Post-Refit Outliers")
        ax.legend(frameon=True, loc="upper right")

        # (1,1) Pl0..Pl5 efficiency highlighting C8a stock COOL-only Plane-0 clipping vs C8b & C6_ERA_RES
        ax = axes[1, 1]
        xp = np.arange(6, dtype=np.float64)
        pl_cfgs = [
            ("C0_BEFORE_OFF", OKABE_ITO["gray"], "s:", "C0 (Before)"),
            ("C8a_STOCK_COOL_ONLY", OKABE_ITO["vermilion"], "x--", "C8a (Stock COOL Clip!)"),
            ("C8b_S233_PATCH_EQUIV", OKABE_ITO["orange"], "o-", "C8b (S233 Patch COOL)"),
            ("C6_ERA_RES_DZ27", OKABE_ITO["blue"], "^-", "C6-EraRes (Direct GeoModel)"),
            ("C6_SWEEP_2700", OKABE_ITO["green"], "d-", "C6 (-27.0 mm Direct)"),
        ]
        plotted = False
        for ck, col, fmt, lbl in pl_cfgs:
            if ck not in by_cfg:
                continue
            eff = np.array([100.0 * _safe_float(v) for v in (by_cfg[ck].get("ckf_4st_bi_zone1", {}).get("pl6_hit_eff") or [])])
            if eff.size == 6 and np.any(np.isfinite(eff)):
                fe = np.isfinite(eff)
                ax.plot(xp[fe], eff[fe], fmt, color=col, lw=1.6, ms=5.5, label=lbl)
                plotted = True
        par = cfg_mat_payload.get("c8b_vs_c6_era_res_wafer_parity", {})
        if isinstance(par, Mapping) and par.get("measured"):
            dm = _safe_float(par.get("max_3d_wafer_diff_mm"))
            ax.text(
                0.03, 0.08, rf"$\mathrm{{C8b\ vs\ C6{{-}}EraRes}}:\ \max|\Delta\vec{{r}}_{{192}}| = {dm:.2e}\ \mathrm{{mm}}$",
                transform=ax.transAxes, fontsize=7.6,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.88, "edgecolor": OKABE_ITO["green"]},
            )
        ax.set_xticks(xp); ax.set_xticklabels([f"Pl{i}\n(L{i//2}S{i%2})" for i in range(6)])
        ax.set_ylim(0.0, 108.0)
        ax.set_ylabel(r"Per-Plane Live Hit Efficiency $[\%]$")
        ax.set_title(r"$\mathrm{Pl0..Pl5}$ Tomography: Stock COOL Clipping vs Direct GeoModel")
        if plotted:
            ax.legend(frameon=True, loc="lower right")

        _save_fig_atomic(fig, out_path)
    finally:
        plt.close(fig)
    return out_path


def plot_fig03_hits_holes_outliers_vs_p(lowp_payload: Mapping[str, Any], out_path: Path) -> Path:
    """Fig 03 (2x2): Unbiased CleanAlignment3ST IFT Hits, 5-Way Conservation, Holes & 3-Tier Outliers vs p."""
    _assert_payload_safe(lowp_payload, "fig03:lowp_tomo")
    by_cfg = lowp_payload.get("by_config", {})
    p_lbls = [lbl for _, _, lbl in P_BINS_8]
    xp = np.arange(len(p_lbls), dtype=np.float64)
    plt = _configure_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.6), constrained_layout=True)
    try:
        curve_specs = [
            ("C0_BEFORE_OFF", OKABE_ITO["gray"], "s--", "C0 (Before Off)"),
            ("C1_BEFORE_OSC", OKABE_ITO["orange"], "d:", "C1 (Before Osc)"),
            ("C3_GEO27_OFF_RECONJ", OKABE_ITO["sky"], "^-", "C3 (Off Reconj -27)"),
            ("C4_GEO27_OSCAR", OKABE_ITO["purple"], "v-", "C4 (Osc -27)"),
            ("C6_SWEEP_2700", OKABE_ITO["blue"], "o-", "C6 (Direct -27.0)"),
        ]

        # (0,0) <n_IFT> and f(n_IFT == 6) vs p
        ax = axes[0, 0]
        for ck, col, fmt, lbl in curve_specs:
            bp = by_cfg.get(ck, {}).get("CKF_4ST_Bi", {}).get("by_p", {})
            if not bp:
                continue
            vals = np.array([_safe_float(bp.get(pl, {}).get("mean_n_ift_hits")) for pl in p_lbls])
            errs = np.array([_safe_nonneg_err(bp.get(pl, {}).get("sem_n_ift_hits")) for pl in p_lbls])
            _errorbar_or_plot(ax, xp, vals, errs, fmt=fmt, color=col, lw=1.6, ms=5.0, capsize=2.5, label=lbl)
        ax.set_xticks(xp); ax.set_xticklabels(p_lbls, rotation=24, ha="right")
        ax.set_xlabel(r"Track Momentum $p\ [\mathrm{GeV}]$")
        ax.set_ylabel(r"Mean IFT Hits $\langle n_{\mathrm{IFT}} \rangle$")
        ax.set_title(r"Zone-1 $\langle n_{\mathrm{IFT}} \rangle$ & $f(n_{\mathrm{IFT}}=6)$ vs $p$ ($\mathrm{CleanAlignment3ST}$)")
        ax.legend(frameon=True, loc="lower left", fontsize=6.9)
        ax_f6 = ax.twinx(); ax_f6.grid(False)
        plotted_f6 = False
        for ck, col, ls_f6, lbl_f6 in (
            ("C0_BEFORE_OFF", OKABE_ITO["vermilion"], ":", r"C0 $f(6)\ [\%]$"),
            ("C6_SWEEP_2700", OKABE_ITO["green"], "-.", r"C6 $f(6)\ [\%]$"),
        ):
            bp = by_cfg.get(ck, {}).get("CKF_4ST_Bi", {}).get("by_p", {})
            f6v = np.array([100.0 * _safe_float(bp.get(pl, {}).get("frac_n_ift_eq6")) for pl in p_lbls])
            ff6 = np.isfinite(f6v)
            if np.any(ff6):
                ax_f6.plot(xp[ff6], f6v[ff6], ls=ls_f6, marker="x", color=col, lw=1.3, ms=4.5, label=lbl_f6)
                plotted_f6 = True
        if plotted_f6:
            ax_f6.set_ylabel(r"$f(n_{\mathrm{IFT}} = 6)\ [\%]$", color=OKABE_ITO["green"])
            ax_f6.set_ylim(0.0, 108.0)
            ax_f6.legend(frameon=True, loc="lower right", fontsize=6.9)

        # (0,1) Exact 100% 5-Way Per-Wafer Conservation stack: C0 (left bar) vs C6 (right bar)
        ax = axes[0, 1]
        c_bef = "C0_BEFORE_OFF" if "C0_BEFORE_OFF" in by_cfg else next(iter(by_cfg), "")
        c_aft = "C6_SWEEP_2700" if "C6_SWEEP_2700" in by_cfg else next(reversed(by_cfg), "")
        parts = [
            ("good_hit_pct", OKABE_ITO["blue"], r"Good Hit ($\chi^2 < 9$)"),
            ("strained_hit_pct", OKABE_ITO["sky"], r"Strained Hit ($\chi^2 \geq 9$)"),
            ("unatt_ingate_pct", OKABE_ITO["yellow"], r"Unatt In-Gate ($\chi^2_{\mathrm{road}} < 25$)"),
            ("unatt_outlier_pct", OKABE_ITO["orange"], r"Unatt Outlier ($\chi^2_{\mathrm{road}} \geq 25$)"),
            ("empty_hole_pct", OKABE_ITO["vermilion"], r"True Empty Hole"),
        ]
        for side_off, ck_use, hatch_s in ((-0.19, c_bef, "//"), (+0.19, c_aft, "")):
            bp = by_cfg.get(ck_use, {}).get("CKF_4ST_Bi", {}).get("by_p", {})
            bottom = np.zeros(len(p_lbls), dtype=np.float64)
            for pk, col, plbl in parts:
                arr = np.array([_safe_float(bp.get(pl, {}).get("five_way_conservation", {}).get(pk)) for pl in p_lbls])
                f = np.isfinite(arr)
                if np.any(f):
                    ax.bar(
                        xp[f] + side_off, arr[f], bottom=bottom[f], width=0.34,
                        color=col, edgecolor=OKABE_ITO["black"], lw=0.4,
                        hatch=hatch_s, label=plbl if side_off > 0 else None,
                    )
                    bottom[f] += arr[f]
        ax.set_xticks(xp); ax.set_xticklabels(p_lbls, rotation=24, ha="right")
        ax.set_ylim(0.0, 108.0)
        ax.set_xlabel(r"Track Momentum $p\ [\mathrm{GeV}]$ (Left hatched: C0; Right solid: C6)")
        ax.set_ylabel(r"5-Way Live-Wafer Partition $[\%]$")
        ax.set_title(r"Exact $100\%$ 5-Way $\mathrm{Pl0..Pl5}$ Conservation vs $p$")
        ax.legend(frameon=True, loc="lower left", fontsize=7.0, ncol=2)

        # (1,0) Tier-B Geo Holes vs Tier-A Native TSOS Holes vs p
        ax = axes[1, 0]
        for ck, col, lbl_base in (("C0_BEFORE_OFF", OKABE_ITO["vermilion"], "C0"), ("C6_SWEEP_2700", OKABE_ITO["blue"], "C6")):
            bp = by_cfg.get(ck, {}).get("CKF_4ST_Bi", {}).get("by_p", {})
            if not bp:
                continue
            gh = np.array([_safe_float(bp.get(pl, {}).get("mean_geo_holes_st0")) for pl in p_lbls])
            th = np.array([_safe_float(bp.get(pl, {}).get("mean_tsos_holes_st0")) for pl in p_lbls])
            fg, ft = np.isfinite(gh), np.isfinite(th)
            if np.any(fg):
                ax.plot(xp[fg], gh[fg], "o-", color=col, lw=1.7, ms=5.2, label=f"{lbl_base}: Tier-B Geo Live Holes")
            if np.any(ft):
                ax.plot(xp[ft], th[ft], "s--", color=col, alpha=0.65, lw=1.2, ms=4.2, label=f"{lbl_base}: Tier-A Native TSOS Holes")
        ax.set_xticks(xp); ax.set_xticklabels(p_lbls, rotation=24, ha="right")
        ax.set_xlabel(r"Track Momentum $p\ [\mathrm{GeV}]$")
        ax.set_ylabel("Mean IFT Holes per Track")
        ax.set_title("IFT Holes: Live-Wafer Geometric (Tier B) vs Native TSOS (Tier A)")
        ax.legend(frameon=True, loc="upper right", fontsize=7.2)

        # (1,1) 3-Tier Outliers vs p (Tier-B Pre-Refit CKF + Tier-C Road vs Tier-A ~0% Erasure Proof)
        ax = axes[1, 1]
        for ck, col, lbl_base in (("C0_BEFORE_OFF", OKABE_ITO["vermilion"], "C0"), ("C6_SWEEP_2700", OKABE_ITO["blue"], "C6")):
            bp = by_cfg.get(ck, {}).get("CKF_4ST_Bi", {}).get("by_p", {})
            if not bp:
                continue
            pre_o = np.array([_safe_float(bp.get(pl, {}).get("mean_preref_st0_outliers")) for pl in p_lbls])
            rd_o = np.array([100.0 * _safe_float(bp.get(pl, {}).get("frac_unatt_chi2_ge25")) for pl in p_lbls])
            ts_o = np.array([_safe_float(bp.get(pl, {}).get("mean_tsos_outliers_st0")) for pl in p_lbls])
            fp, ft = np.isfinite(pre_o), np.isfinite(ts_o)
            if np.any(fp):
                ax.plot(xp[fp], pre_o[fp], "o-", color=col, lw=1.7, ms=5.2, label=f"{lbl_base}: Tier-B Pre-Refit Shadow Out")
            if np.any(ft):
                ax.plot(xp[ft], ts_o[ft], "x:", color=col, alpha=0.75, lw=1.3, ms=5.0, label=rf"{lbl_base}: Tier-A Post-Refit TSOS ($\approx 0$)")
            fr = np.isfinite(rd_o)
            if np.any(fr):
                ax.plot(xp[fr], rd_o[fr] / 100.0, "^--", color=col, alpha=0.75, lw=1.2, ms=4.2, label=rf"{lbl_base}: Tier-C Road $\chi^2 \geq 25$ Frac")
        ax.set_xticks(xp); ax.set_xticklabels(p_lbls, rotation=24, ha="right")
        ax.set_xlabel(r"Track Momentum $p\ [\mathrm{GeV}]$")
        ax.set_ylabel("Outlier Count / Fraction per Track")
        ax.set_title("3-Tier IFT Outliers vs $p$ (Refit-Erasure Proof)")
        ax.legend(frameon=True, loc="upper right", fontsize=6.9)

        _save_fig_atomic(fig, out_path)
    finally:
        plt.close(fig)
    return out_path


def plot_fig04_chi2_decomposition(lowp_payload: Mapping[str, Any], out_path: Path) -> Path:
    """Fig 04 (2x2): chi2_4ST/ndf, 3ST control, Delta chi2_43, per-station chi2_st0..3 vs p & |ty|."""
    _assert_payload_safe(lowp_payload, "fig04:lowp_tomo")
    by_cfg = lowp_payload.get("by_config", {})
    p_lbls = [lbl for _, _, lbl in P_BINS_8]
    ty_lbls = [lbl for _, _, lbl in TY_BINS_5_MRAD]
    xp = np.arange(len(p_lbls), dtype=np.float64)
    xt = np.arange(len(ty_lbls), dtype=np.float64)

    plt = _configure_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.6), constrained_layout=True)
    try:
        curves = [
            ("C0_BEFORE_OFF", OKABE_ITO["gray"], "s--", "C0 (Before Off)"),
            ("C1_BEFORE_OSC", OKABE_ITO["orange"], "d:", "C1 (Before Osc)"),
            ("C3_GEO27_OFF_RECONJ", OKABE_ITO["sky"], "^-", "C3 (Off Reconj -27)"),
            ("C4_GEO27_OSCAR", OKABE_ITO["purple"], "v-", "C4 (Osc -27)"),
            ("C6_SWEEP_2700", OKABE_ITO["blue"], "o-", "C6 (Direct -27.0)"),
        ]

        # (0,0) chi2_4ST/ndf & flat chi2_3ST/ndf control vs p
        ax = axes[0, 0]
        for ck, col, fmt, lbl in curves:
            bp = by_cfg.get(ck, {}).get("CKF_4ST_Bi", {}).get("by_p", {})
            if not bp:
                continue
            v = np.array([_safe_float(bp.get(pl, {}).get("median_chi2_ndf")) for pl in p_lbls])
            f = np.isfinite(v)
            if np.any(f):
                ax.plot(xp[f], v[f], fmt, color=col, lw=1.6, ms=5.0, label=lbl)
        if "C6_SWEEP_2700" in by_cfg:
            bp6 = by_cfg["C6_SWEEP_2700"].get("CKF_4ST_Bi", {}).get("by_p", {})
            v3 = np.array([_safe_float(bp6.get(pl, {}).get("median_chi2_3st_ndf")) for pl in p_lbls])
            f3 = np.isfinite(v3)
            if np.any(f3):
                ax.plot(xp[f3], v3[f3], "k:", lw=1.4, label=r"$\mathrm{CKF\_3ST}$ Control")
        ax.set_xticks(xp); ax.set_xticklabels(p_lbls, rotation=24, ha="right")
        ax.set_xlabel(r"Track Momentum $p\ [\mathrm{GeV}]$")
        ax.set_ylabel(r"Median $\chi^2 / \mathrm{ndf}$")
        ax.set_title(r"$4\mathrm{ST}$ vs $3\mathrm{ST}$ $\chi^2/\mathrm{ndf}$ vs $p$")
        ax.legend(frameon=True, loc="upper right", fontsize=7.2)

        # (0,1) Delta chi2_43 vs p
        ax = axes[0, 1]
        ax.axhline(6.0, color=OKABE_ITO["green"], ls="--", lw=1.2, label=r"Ideal $\Delta\chi^2_{43} = 6.0$")
        for ck, col, fmt, lbl in curves:
            bp = by_cfg.get(ck, {}).get("CKF_4ST_Bi", {}).get("by_p", {})
            if not bp:
                continue
            v = np.array([_safe_float(bp.get(pl, {}).get("median_delta_chi2_43")) for pl in p_lbls])
            f = np.isfinite(v)
            if np.any(f):
                ax.plot(xp[f], v[f], fmt, color=col, lw=1.6, ms=5.0, label=lbl)
        ax.set_xticks(xp); ax.set_xticklabels(p_lbls, rotation=24, ha="right")
        ax.set_xlabel(r"Track Momentum $p\ [\mathrm{GeV}]$")
        ax.set_ylabel(r"Median $\Delta\chi^2_{43} = \chi^2_{4\mathrm{ST}} - \chi^2_{3\mathrm{ST}}$")
        ax.set_title(r"Incremental $\Delta\chi^2_{43}$ Collapse vs $p$")
        ax.legend(frameon=True, loc="upper right", fontsize=7.2)

        # (1,0) Per-station chi2_st{0..3}/n_st vs p (C0 vs C6)
        ax = axes[1, 0]
        st_specs = [
            ("median_chi2_st0_per_hit", OKABE_ITO["blue"], "St0 (IFT)"),
            ("median_chi2_st1_per_hit", OKABE_ITO["vermilion"], "St1 (Forward KF tension)"),
            ("median_chi2_st2_per_hit", OKABE_ITO["green"], "St2"),
            ("median_chi2_st3_per_hit", OKABE_ITO["gray"], "St3"),
        ]
        bp0 = by_cfg.get("C0_BEFORE_OFF", {}).get("CKF_4ST_Bi", {}).get("by_p", {})
        bp6 = by_cfg.get("C6_SWEEP_2700", {}).get("CKF_4ST_Bi", {}).get("by_p", {})
        for sk, col, slbl in st_specs:
            v0 = np.array([_safe_float(bp0.get(pl, {}).get(sk)) for pl in p_lbls])
            v6 = np.array([_safe_float(bp6.get(pl, {}).get(sk)) for pl in p_lbls])
            f0, f6 = np.isfinite(v0), np.isfinite(v6)
            if np.any(f0):
                ax.plot(xp[f0], v0[f0], "s--", color=col, alpha=0.65, lw=1.2, ms=4.0, label=f"C0 {slbl}")
            if np.any(f6):
                ax.plot(xp[f6], v6[f6], "o-", color=col, lw=1.7, ms=4.8, label=f"C6 {slbl}")
        ax.set_xticks(xp); ax.set_xticklabels(p_lbls, rotation=24, ha="right")
        ax.set_xlabel(r"Track Momentum $p\ [\mathrm{GeV}]$")
        ax.set_ylabel(r"Median $\chi^2_{\mathrm{st}} / n_{\mathrm{hit,st}}$")
        ax.set_title(r"Per-Station $\chi^2_{\mathrm{st0..3}}/n_{\mathrm{st}}$ (C0 Dashed vs C6 Solid)")
        ax.legend(frameon=True, loc="upper right", fontsize=6.6, ncol=2)

        # (1,1) chi2_4ST/ndf & Delta chi2_43 vs |ty| [mrad]
        ax = axes[1, 1]
        for ck, col, fmt, lbl in (
            ("C0_BEFORE_OFF", OKABE_ITO["vermilion"], "s--", "C0 (Before)"),
            ("C3_GEO27_OFF_RECONJ", OKABE_ITO["sky"], "^-", "C3 (Off Reconj -27)"),
            ("C6_SWEEP_2700", OKABE_ITO["blue"], "o-", "C6 (Direct -27.0)"),
        ):
            bt = by_cfg.get(ck, {}).get("CKF_4ST_Bi", {}).get("by_abs_ty_mrad", {})
            if not bt:
                continue
            v = np.array([_safe_float(bt.get(tl, {}).get("median_delta_chi2_43")) for tl in ty_lbls])
            f = np.isfinite(v)
            if np.any(f):
                ax.plot(xt[f], v[f], fmt, color=col, lw=1.7, ms=5.5, label=lbl)
        ax.axhline(6.0, color=OKABE_ITO["green"], ls=":", lw=1.2, label=r"Ideal $\Delta\chi^2_{43} = 6.0$")
        ax.set_xticks(xt); ax.set_xticklabels([f"{tl} mrad" for tl in ty_lbls])
        ax.set_xlabel(r"Track Bending-Plane Slope $|t_y|$")
        ax.set_ylabel(r"Median $\Delta\chi^2_{43}$")
        ax.set_title(r"$\Delta\chi^2_{43}$ vs $|t_y|$ (Wide-Angle Lever Arm)")
        ax.legend(frameon=True, loc="upper left")

        _save_fig_atomic(fig, out_path)
    finally:
        plt.close(fig)
    return out_path


def plot_fig05_radiator_lab_2024_vs_2025(rad_payload: Mapping[str, Any], out_path: Path) -> Path:
    """Fig 05 (2x2): 2023-24 (17.82 X0 Pb) vs 2025 CR (1.28 X0 W+Graphite, 0 SR) Radiator Lab."""
    _assert_payload_safe(rad_payload, "fig05:radiator_lab")
    e24 = rad_payload.get("era_2023_24_pb", {})
    e25 = rad_payload.get("era_2025_wc_cr", {})
    p_lbls = [lbl for _, _, lbl in P_BINS_8]
    xp = np.arange(len(p_lbls), dtype=np.float64)

    plt = _configure_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.6), constrained_layout=True)
    try:
        series = [
            (e24, "C0_BEFORE_OFF", OKABE_ITO["vermilion"], "s--", r"2023-24 Pb ($17.82\ X_0$) C0"),
            (e24, "C6_SWEEP_2700", OKABE_ITO["orange"], "o-", r"2023-24 Pb ($17.82\ X_0$) C6"),
            (e25, "C0_BEFORE_OFF", OKABE_ITO["sky"], "^--", r"2025 W+C CR ($1.28\ X_0$) C0"),
            (e25, "C6_SWEEP_2700", OKABE_ITO["blue"], "D-", r"2025 W+C CR ($1.28\ X_0$) C6"),
        ]

        # (0,0) Low-p road-outlier cliff
        ax = axes[0, 0]
        for era_d, ck, col, fmt, lbl in series:
            bp = era_d.get(ck, {}).get("by_p", {})
            v = np.array([100.0 * _safe_float(bp.get(pl, {}).get("frac_unatt_chi2_ge25")) for pl in p_lbls])
            f = np.isfinite(v)
            if np.any(f):
                ax.plot(xp[f], v[f], fmt, color=col, lw=1.6, ms=5.0, label=lbl)
        ax.set_xticks(xp); ax.set_xticklabels(p_lbls, rotation=24, ha="right")
        ax.set_xlabel(r"Track Momentum $p\ [\mathrm{GeV}]$")
        ax.set_ylabel(r"Road Outlier Fraction ($\chi^2_{\mathrm{road}} \geq 25$) $[\%]$")
        ax.set_title(r"Low-$p$ Outlier Cliff: $17.82\ X_0$ Pb vs $1.28\ X_0$ W+Graphite")
        ax.legend(frameon=True, loc="upper right", fontsize=7.2)

        # (0,1) Delta chi2_43 vs p
        ax = axes[0, 1]
        ax.axhline(6.0, color=OKABE_ITO["green"], ls=":", lw=1.2, label=r"Ideal $\Delta\chi^2_{43} = 6.0$")
        for era_d, ck, col, fmt, lbl in series:
            bp = era_d.get(ck, {}).get("by_p", {})
            v = np.array([_safe_float(bp.get(pl, {}).get("median_delta_chi2_43")) for pl in p_lbls])
            f = np.isfinite(v)
            if np.any(f):
                ax.plot(xp[f], v[f], fmt, color=col, lw=1.6, ms=5.0, label=lbl)
        ax.set_xticks(xp); ax.set_xticklabels(p_lbls, rotation=24, ha="right")
        ax.set_xlabel(r"Track Momentum $p\ [\mathrm{GeV}]$")
        ax.set_ylabel(r"Median $\Delta\chi^2_{43}$")
        ax.set_title(r"$\Delta\chi^2_{43}(p)$: $13.95\times$ Radiator Budget Reduction")
        ax.legend(frameon=True, loc="upper right", fontsize=7.2)

        # (1,0) Empirical Pb-MCS EIV bias tz_s_ty4(p) vs p
        ax = axes[1, 0]
        ax.axhline(0.0, color=OKABE_ITO["black"], ls="--", lw=0.9)
        for era_d, ck, col, fmt, lbl in (
            (e24, "C6_SWEEP_2700", OKABE_ITO["vermilion"], "o-", r"2023-24 Pb ($17.82\ X_0$) Post-$dz$ C6"),
            (e25, "C6_SWEEP_2700", OKABE_ITO["blue"], "D-", r"2025 W+C CR ($1.28\ X_0$) Post-$dz$ C6"),
        ):
            bp = era_d.get(ck, {}).get("by_p", {})
            v = np.array([_safe_float(bp.get(pl, {}).get("tz_s_ty4_mm")) for pl in p_lbls])
            e = np.array([_safe_nonneg_err(bp.get(pl, {}).get("err_tz_s_ty4_mm")) for pl in p_lbls])
            _errorbar_or_plot(ax, xp, v, e, fmt=fmt, color=col, lw=1.7, ms=5.5, capsize=3.0, label=lbl)
        ax.set_xticks(xp); ax.set_xticklabels(p_lbls, rotation=24, ha="right")
        ax.set_xlabel(r"Track Momentum $p\ [\mathrm{GeV}]$")
        ax.set_ylabel(r"Empirical $\hat{t}_z^{\mathrm{ty4}}(p)\ [\mathrm{mm}]$")
        ax.set_title(r"Direct Proof of Positive Pb-MCS EIV Bias ($N_{\mathrm{SR}}^{25} = 0$)")
        ax.legend(frameon=True, loc="upper right")

        # (1,1) IFT residual IQR68 [um] vs p
        ax = axes[1, 1]
        for era_d, ck, col, fmt, lbl in series:
            bp = era_d.get(ck, {}).get("by_p", {})
            v = np.array([_safe_float(bp.get(pl, {}).get("ift_du_iqr68_um")) for pl in p_lbls])
            f = np.isfinite(v)
            if np.any(f):
                ax.plot(xp[f], v[f], fmt, color=col, lw=1.6, ms=5.0, label=lbl)
        ax.set_xticks(xp); ax.set_xticklabels(p_lbls, rotation=24, ha="right")
        ax.set_xlabel(r"Track Momentum $p\ [\mathrm{GeV}]$")
        ax.set_ylabel(r"IFT Hit Residual $\mathrm{IQR}_{68}\ [\mu\mathrm{m}]$")
        ax.set_title(r"IFT Residual Width vs $p$ (Pb vs W+Graphite)")
        ax.legend(frameon=True, loc="upper right", fontsize=7.2)

        _save_fig_atomic(fig, out_path)
    finally:
        plt.close(fig)
    return out_path


def plot_fig06_fwd_bwd_bi_asymmetry(cfg_mat_payload: Mapping[str, Any], out_path: Path) -> Path:
    """Fig 06 (2x2): Forward vs Backward vs Bi-Directional CKF Asymmetry & 3-Zone Acceptance."""
    _assert_payload_safe(cfg_mat_payload, "fig06:cfg_matrix")
    fbb = cfg_mat_payload.get("fwd_bwd_bi_vs_p", {})
    z_vs_p = cfg_mat_payload.get("zone_acceptance_vs_p", {})
    by_cfg = cfg_mat_payload.get("by_config", {})
    p_lbls = [lbl for _, _, lbl in P_BINS_8]
    xp = np.arange(len(p_lbls), dtype=np.float64)

    plt = _configure_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.6), constrained_layout=True)
    try:
        coll_styles = [
            ("CKF_4ST_Fwd", OKABE_ITO["vermilion"], "s"),
            ("CKF_4ST_Bwd", OKABE_ITO["orange"], "^"),
            ("CKF_4ST_Bi", OKABE_ITO["blue"], "o"),
        ]

        # (0,0) <n_IFT> vs p for Fwd, Bwd, Bi (C0 dashed vs C6 solid)
        ax = axes[0, 0]
        for ck, ls_s, tag in (("C0_BEFORE_OFF", "--", "C0"), ("C6_SWEEP_2700", "-", "C6")):
            for cname, col, mk in coll_styles:
                bp = fbb.get(ck, {}).get(cname, {}).get("by_p", {})
                v = np.array([_safe_float(bp.get(pl, {}).get("mean_n_ift_hits")) for pl in p_lbls])
                f = np.isfinite(v)
                if np.any(f):
                    ax.plot(xp[f], v[f], ls=ls_s, marker=mk, color=col, lw=1.5 if tag == "C6" else 1.1, ms=4.6, label=f"{tag} {cname.replace('CKF_4ST_', '')}")
        ax.set_xticks(xp); ax.set_xticklabels(p_lbls, rotation=24, ha="right")
        ax.set_xlabel(r"Track Momentum $p\ [\mathrm{GeV}]$")
        ax.set_ylabel(r"Mean IFT Hits $\langle n_{\mathrm{IFT}} \rangle$")
        ax.set_title(r"$\mathrm{Fwd}$ vs $\mathrm{Bwd}$ vs $\mathrm{Bi}$ $\langle n_{\mathrm{IFT}} \rangle$ vs $p$")
        ax.legend(frameon=True, loc="lower right", ncol=2, fontsize=7.0)

        # (0,1) chi2/ndf vs p + f_fwd_bwd_exact_24match
        ax = axes[0, 1]
        for ck, ls_s, tag in (("C0_BEFORE_OFF", "--", "C0"), ("C6_SWEEP_2700", "-", "C6")):
            for cname, col, mk in coll_styles:
                bp = fbb.get(ck, {}).get(cname, {}).get("by_p", {})
                v = np.array([_safe_float(bp.get(pl, {}).get("median_chi2_ndf")) for pl in p_lbls])
                f = np.isfinite(v)
                if np.any(f):
                    ax.plot(xp[f], v[f], ls=ls_s, marker=mk, color=col, lw=1.5 if tag == "C6" else 1.1, ms=4.6, label=f"{tag} {cname.replace('CKF_4ST_', '')}")
        ax.set_xticks(xp); ax.set_xticklabels(p_lbls, rotation=24, ha="right")
        ax.set_xlabel(r"Track Momentum $p\ [\mathrm{GeV}]$")
        ax.set_ylabel(r"Median $\chi^2 / \mathrm{ndf}$")
        ax.set_title(r"$\mathrm{Fwd/Bwd/Bi}$ $\chi^2/\mathrm{ndf}$ & $f_{\mathrm{Fwd=Bwd}}$ Match vs $p$")
        ax.legend(frameon=True, loc="upper left", ncol=2, fontsize=6.8)
        ax_m24 = ax.twinx(); ax_m24.grid(False)
        plotted_m24 = False
        for ck, col, ls_m, lbl_m in (
            ("C0_BEFORE_OFF", OKABE_ITO["gray"], ":", r"C0 $f_{\mathrm{exact24}}$"),
            ("C6_SWEEP_2700", OKABE_ITO["green"], "-.", r"C6 $f_{\mathrm{exact24}}$"),
        ):
            bp_bi = fbb.get(ck, {}).get("CKF_4ST_Bi", {}).get("by_p", {})
            fmv = np.array([100.0 * _safe_float(bp_bi.get(pl, {}).get("frac_fwd_bwd_exact_24match")) for pl in p_lbls])
            ffm = np.isfinite(fmv)
            if np.any(ffm):
                ax_m24.plot(xp[ffm], fmv[ffm], ls=ls_m, marker="d", color=col, lw=1.3, ms=4.2, label=lbl_m)
                plotted_m24 = True
        if plotted_m24:
            ax_m24.set_ylabel(r"$f_{\mathrm{Fwd=Bwd\ exact\ 24}}\ [\%]$", color=OKABE_ITO["green"])
            ax_m24.set_ylim(-5.0, 110.0)
            ax_m24.legend(frameon=True, loc="lower right", fontsize=6.8)

        # (1,0) Per-plane Pl0..Pl5 efficiency for Fwd, Bwd, Bi (C0 vs C6)
        ax = axes[1, 0]
        xpl = np.arange(6, dtype=np.float64)
        for ck, ls_s, tag in (("C0_BEFORE_OFF", "--", "C0"), ("C6_SWEEP_2700", "-", "C6")):
            bc = by_cfg.get(ck, {}).get("by_collection", {})
            for cname, col, mk in coll_styles:
                eff = np.array([100.0 * _safe_float(v) for v in (bc.get(cname, {}).get("pl6_hit_eff") or [])])
                if eff.size == 6 and np.any(np.isfinite(eff)):
                    fe = np.isfinite(eff)
                    ax.plot(xpl[fe], eff[fe], ls=ls_s, marker=mk, color=col, lw=1.5, ms=4.8, label=f"{tag} {cname.replace('CKF_4ST_', '')}")
        ax.set_xticks(xpl); ax.set_xticklabels([f"Pl{i}" for i in range(6)])
        ax.set_ylim(0.0, 108.0)
        ax.set_ylabel(r"Per-Plane Hit Efficiency $[\%]$")
        ax.set_title(r"$\mathrm{Pl0..Pl5}$ Directional Asymmetry")
        ax.legend(frameon=True, loc="lower right", ncol=2, fontsize=7.0)

        # (1,1) 3-Zone Dipole-0 Acceptance separation vs p (C6)
        ax = axes[1, 1]
        z_cfg = "C6_SWEEP_2700" if "C6_SWEEP_2700" in z_vs_p else next(iter(z_vs_p), "")
        z_specs = [
            ("Zone1_CoreFiducial", OKABE_ITO["blue"], "o-", r"Zone 1: Core Fiducial ($|x,y|<110,\ n_{\mathrm{live}}\geq 5$)"),
            ("Zone2_ApertureBoundary", OKABE_ITO["orange"], "s-", r"Zone 2: Aperture Boundary"),
            ("Zone3_OutOfIFT", OKABE_ITO["vermilion"], "^--", r"Zone 3: Out-of-IFT Control"),
        ]
        for zk, col, fmt, zlbl in z_specs:
            bp = z_vs_p.get(z_cfg, {}).get(zk, {}).get("by_p", {})
            v = np.array([100.0 * _safe_float(bp.get(pl, {}).get("f_4st_given_3st")) for pl in p_lbls])
            f = np.isfinite(v)
            if np.any(f):
                ax.plot(xp[f], v[f], fmt, color=col, lw=1.7, ms=5.2, label=zlbl)
        ax.set_xticks(xp); ax.set_xticklabels(p_lbls, rotation=24, ha="right")
        ax.set_ylim(-4.0, 108.0)
        ax.set_xlabel(r"Track Momentum $p\ [\mathrm{GeV}]$")
        ax.set_ylabel(r"$f(4\mathrm{ST}|3\mathrm{ST})\ [\%]$")
        ax.set_title(r"3-Zone Dipole-0 Acceptance Separation (C6)")
        ax.legend(frameon=True, loc="center right", fontsize=7.2)

        _save_fig_atomic(fig, out_path)
    finally:
        plt.close(fig)
    return out_path


def plot_fig07_7pt_parabola_and_dqop(scan_payload: Mapping[str, Any], out_path: Path) -> Path:
    """Fig 07 (2x2): 7-Point Parabolic dz_geo Scan (`0..-30 mm`) & dqop/dty4 = 0 Resolution."""
    _assert_payload_safe(scan_payload, "fig07:7pt_scan")
    s24 = scan_payload.get("scan_2024_016661", {})
    s25 = scan_payload.get("scan_2025_raw25_cr", {})
    plt = _configure_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.6), constrained_layout=True)
    try:
        z_line = np.linspace(-31.5, 1.5, 180)
        refs = [(-25.22, OKABE_ITO["orange"], ":"), (-27.00, OKABE_ITO["green"], "--"), (SURVEY_DZ_IFT_MM, OKABE_ITO["vermilion"], "-.")]

        def _add_ref_lines(ax_t: Any) -> None:
            for rv, rc, rls in refs:
                ax_t.axvline(rv, color=rc, ls=rls, lw=1.0, alpha=0.8)

        # (0,0) dqop/dty4 (p >= 100 GeV) vs dz_geo
        ax = axes[0, 0]
        ax.axhline(0.0, color=OKABE_ITO["black"], lw=0.9, ls="--")
        _add_ref_lines(ax)
        for sd, col, mk, tag in ((s24, OKABE_ITO["sky"], "s", "2024 016661"), (s25, OKABE_ITO["blue"], "o", "2025 raw25 CR")):
            pts = sd.get("points", [])
            if not pts:
                continue
            z = np.array([_safe_float(p.get("dz_geo_mm")) for p in pts])
            y = np.array([1.0e3 * _safe_float(p.get("dqop_dty4_p100")) for p in pts])
            e = np.array([1.0e3 * _safe_nonneg_err(p.get("err_dqop_dty4_p100")) for p in pts])
            _errorbar_or_plot(ax, z, y, e, fmt=mk, color=col, capsize=3.0, ms=5.5, label=tag)
            lf = sd.get("dqop_linear_fit", {})
            slp, ic, z0, ez0 = _safe_float(lf.get("slope")), _safe_float(lf.get("intercept")), _safe_float(lf.get("z_zero_mm")), _safe_float(lf.get("err_z_zero_mm"))
            if math.isfinite(slp) and math.isfinite(ic):
                ax.plot(z_line, 1.0e3 * (slp * z_line + ic), "-", color=col, lw=1.3, label=rf"{tag}: $z_0 = {z0:.2f} \pm {ez0:.2f}\ \mathrm{{mm}}$")
        ax.set_xlabel(r"GeoModel $\Delta z_{\mathrm{IFT}}\ [\mathrm{mm}]$")
        ax.set_ylabel(r"$\mathrm{d}(q/p)/\mathrm{d}t_{y4}\ [10^{-3}\ \mathrm{GeV}^{-1}/\mathrm{rad}]$")
        ax.set_title(r"7-Point Linear $\mathrm{d}(q/p)/\mathrm{d}t_{y4} = 0$ Intercept ($p \geq 100\ \mathrm{GeV}$)")
        ax.legend(frameon=True, loc="upper left", fontsize=7.0)

        # (0,1) med(Delta chi2_43) parabola
        ax = axes[0, 1]
        _add_ref_lines(ax)
        for sd, col, mk, tag in ((s24, OKABE_ITO["sky"], "s", "2024 016661"), (s25, OKABE_ITO["blue"], "o", "2025 raw25 CR")):
            pts = sd.get("points", [])
            if not pts:
                continue
            z = np.array([_safe_float(p.get("dz_geo_mm")) for p in pts])
            y = np.array([_safe_float(p.get("median_delta_chi2_43")) for p in pts])
            e = np.array([_safe_nonneg_err(p.get("err_median_delta_chi2_43")) for p in pts])
            _errorbar_or_plot(ax, z, y, e, fmt=mk, color=col, capsize=3.0, ms=5.2, label=tag)
            pf = sd.get("delta_chi2_43_parabola", {})
            a, b, c = _safe_float(pf.get("a")), _safe_float(pf.get("b")), _safe_float(pf.get("c"))
            zm, ezm = _safe_float(pf.get("z_min_mm")), _safe_float(pf.get("err_z_min_mm"))
            if all(math.isfinite(v) for v in (a, b, c)):
                lbl_p = rf"{tag}: $z_{{\min}} = {zm:.2f} \pm {ezm:.2f}$" if (pf.get("is_convex") and math.isfinite(zm) and math.isfinite(ezm)) else f"{tag} quad fit"
                ax.plot(z_line, a * z_line * z_line + b * z_line + c, "-", color=col, lw=1.3, label=lbl_p)
        ax.set_xlabel(r"GeoModel $\Delta z_{\mathrm{IFT}}\ [\mathrm{mm}]$")
        ax.set_ylabel(r"Median $\Delta\chi^2_{43}$")
        ax.set_title(r"7-Point Parabolic $\Delta\chi^2_{43}$ Minimum")
        ax.legend(frameon=True, loc="upper left", fontsize=7.0)

        # (1,0) med(chi2_st1/n_st1) parabola
        ax = axes[1, 0]
        _add_ref_lines(ax)
        for sd, col, mk, tag in ((s24, OKABE_ITO["sky"], "s", "2024 016661"), (s25, OKABE_ITO["blue"], "o", "2025 raw25 CR")):
            pts = sd.get("points", [])
            if not pts:
                continue
            z = np.array([_safe_float(p.get("dz_geo_mm")) for p in pts])
            y = np.array([_safe_float(p.get("median_chi2_st1_per_hit")) for p in pts])
            e = np.array([_safe_nonneg_err(p.get("err_median_chi2_st1_per_hit")) for p in pts])
            _errorbar_or_plot(ax, z, y, e, fmt=mk, color=col, capsize=3.0, ms=5.2, label=tag)
            pf = sd.get("chi2_st1_parabola", {})
            a, b, c = _safe_float(pf.get("a")), _safe_float(pf.get("b")), _safe_float(pf.get("c"))
            zm, ezm = _safe_float(pf.get("z_min_mm")), _safe_float(pf.get("err_z_min_mm"))
            if all(math.isfinite(v) for v in (a, b, c)):
                lbl_p = rf"{tag}: $z_{{\min}} = {zm:.2f} \pm {ezm:.2f}$" if (pf.get("is_convex") and math.isfinite(zm) and math.isfinite(ezm)) else f"{tag} quad fit"
                ax.plot(z_line, a * z_line * z_line + b * z_line + c, "-", color=col, lw=1.3, label=lbl_p)
        ax.set_xlabel(r"GeoModel $\Delta z_{\mathrm{IFT}}\ [\mathrm{mm}]$")
        ax.set_ylabel(r"Median $\chi^2_{\mathrm{St1}} / n_{\mathrm{St1}}$")
        ax.set_title(r"Forward-KF Station-1 Tension $\chi^2_{\mathrm{St1}}$ Minimum")
        ax.legend(frameon=True, loc="upper left", fontsize=7.0)

        # (1,1) Road outlier rate parabola & reference vertical markers
        ax = axes[1, 1]
        for rv, rc, rls, rlbl in (
            (-25.22, OKABE_ITO["orange"], ":", r"$-25.22$ (S233 $t_{y4}$)"),
            (-27.00, OKABE_ITO["green"], "--", r"$-27.00$ (Primary)"),
            (SURVEY_DZ_IFT_MM, OKABE_ITO["vermilion"], "-.", r"$-27.77$ (Survey)"),
        ):
            ax.axvline(rv, color=rc, ls=rls, lw=1.1, label=rlbl)
        for sd, col, mk, tag in ((s24, OKABE_ITO["sky"], "s", "2024 016661"), (s25, OKABE_ITO["blue"], "o", "2025 raw25 CR")):
            pts = sd.get("points", [])
            if not pts:
                continue
            z = np.array([_safe_float(p.get("dz_geo_mm")) for p in pts])
            y = np.array([100.0 * _safe_float(p.get("frac_unatt_chi2_ge25")) for p in pts])
            e = np.array([100.0 * _safe_nonneg_err(p.get("err_frac_unatt_chi2_ge25")) for p in pts])
            _errorbar_or_plot(ax, z, y, e, fmt=mk, color=col, capsize=3.0, ms=5.0, lw=1.4, label=tag)
            pf = sd.get("road_outlier_parabola", {})
            a, b, c = _safe_float(pf.get("a")), _safe_float(pf.get("b")), _safe_float(pf.get("c"))
            zm, ezm = _safe_float(pf.get("z_min_mm")), _safe_float(pf.get("err_z_min_mm"))
            if all(math.isfinite(v) for v in (a, b, c)):
                lbl_p = rf"{tag}: $z_{{\min}} = {zm:.2f} \pm {ezm:.2f}$" if (pf.get("is_convex") and math.isfinite(zm) and math.isfinite(ezm)) else None
                ax.plot(z_line, 100.0 * (a * z_line * z_line + b * z_line + c), "-", color=col, lw=1.3, label=lbl_p)
        ax.set_xlabel(r"GeoModel $\Delta z_{\mathrm{IFT}}\ [\mathrm{mm}]$")
        ax.set_ylabel(r"Road Outlier Fraction ($\chi^2_{\mathrm{road}} \geq 25$) $[\%]$")
        ax.set_title(r"Road-Outlier Minimum ($-25.22$ vs $-27.00$ vs $-27.77\ \mathrm{mm}$)")
        ax.legend(frameon=True, loc="upper left", fontsize=6.9, ncol=2)

        _save_fig_atomic(fig, out_path)
    finally:
        plt.close(fig)
    return out_path


def plot_fig08_faser06_pivot_bug_and_fix(cfg_mat_payload: Mapping[str, Any], out_path: Path) -> Path:
    """Fig 08 (2x2): FASER-06 +75 mrad rotY Pivot-Arm Trap (C2) vs Exact Re-Conjugation Cure (C3)."""
    _assert_payload_safe(cfg_mat_payload, "fig08:cfg_matrix")
    by_cfg = cfg_mat_payload.get("by_config", {})
    cfgs_use = [c for c in ("C0_BEFORE_OFF", "C2_GEO27_OFF_NAIVE", "C3_GEO27_OFF_RECONJ", "C4_GEO27_OSCAR") if c in by_cfg]
    plt = _configure_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.4), constrained_layout=True)
    try:
        # (0,0) Layer-by-layer L0, L1, L2 median du [um] showing ~150 um shear in C2 vs flat cure in C3
        ax = axes[0, 0]
        xl = np.arange(3, dtype=np.float64)
        ax.axhline(0.0, color=OKABE_ITO["black"], ls="--", lw=0.8)
        styles = {
            "C0_BEFORE_OFF": (OKABE_ITO["gray"], "s--", "C0 (Before Off)"),
            "C2_GEO27_OFF_NAIVE": (OKABE_ITO["vermilion"], "x-", "C2 (Naive Pivot Bug!)"),
            "C3_GEO27_OFF_RECONJ": (OKABE_ITO["blue"], "o-", "C3 (Exact Re-Conjugated Cure)"),
            "C4_GEO27_OSCAR": (OKABE_ITO["green"], "^-", "C4 (Oscar -27, Zero Kick)"),
        }
        for ck in cfgs_use:
            col, fmt, lbl = styles[ck]
            dl = np.array([_safe_float(v) for v in (by_cfg[ck].get("ckf_4st_bi_zone1", {}).get("du_layer_um") or [])])
            if dl.size == 3 and np.any(np.isfinite(dl)):
                f = np.isfinite(dl)
                ax.plot(xl[f], dl[f], fmt, color=col, lw=1.8, ms=6.2, label=lbl)
        ax.set_xticks(xl); ax.set_xticklabels(["Layer 0 (Pl0-1)", "Layer 1 (Pl2-3)", "Layer 2 (Pl4-5)"])
        ax.set_ylabel(r"Median Layer Residual $\Delta u\ [\mu\mathrm{m}]$")
        ax.set_title(r"Intra-IFT Layer Shear ($\mathrm{C2\ Naive\ Bug}$ vs $\mathrm{C3\ Cure}$)")
        ax.legend(frameon=True, loc="best")

        # (0,1) u_hat.x-signed stereo split (signature of Delta x ~ -2 mm lever-arm kick!)
        ax = axes[0, 1]
        xc = np.arange(len(cfgs_use), dtype=np.float64)
        lbls = [CONFIG_PLOT_LABELS.get(c, c) for c in cfgs_use]
        s0 = np.array([_safe_float(by_cfg[c].get("ckf_4st_bi_zone1", {}).get("du_side0_um")) for c in cfgs_use])
        s1 = np.array([_safe_float(by_cfg[c].get("ckf_4st_bi_zone1", {}).get("du_side1_um")) for c in cfgs_use])
        ax.axhline(0.0, color=OKABE_ITO["black"], ls="--", lw=0.8)
        _plot_bar_or_nan(ax, xc - 0.18, s0, width=0.34, color=OKABE_ITO["sky"], label=r"$\hat{u}_x < 0$ ($-20\ \mathrm{mrad}$)")
        _plot_bar_or_nan(ax, xc + 0.18, s1, width=0.34, color=OKABE_ITO["orange"], label=r"$\hat{u}_x > 0$ ($+20\ \mathrm{mrad}$)")
        ax.set_xticks(xc); ax.set_xticklabels(lbls, rotation=18, ha="right")
        ax.set_ylabel(r"Median Residual $\Delta u\ [\mu\mathrm{m}]$")
        ax.set_title(r"Signed Stereo Split ($\Delta x \approx -2\ \mathrm{mm}$ Lever-Arm Proof)")
        ax.legend(frameon=True, loc="best")

        # (1,0) <n_IFT>, Geo Holes, & Road Outliers across C0, C2, C3, C4
        ax = axes[1, 0]
        gh = np.array([_safe_float(by_cfg[c].get("ckf_4st_bi_zone1", {}).get("mean_geo_holes_st0")) for c in cfgs_use])
        po = np.array([_safe_float(by_cfg[c].get("ckf_4st_bi_zone1", {}).get("mean_preref_st0_outliers")) for c in cfgs_use])
        _plot_bar_or_nan(ax, xc - 0.18, gh, width=0.34, color=OKABE_ITO["vermilion"], label="Tier-B Geo Holes")
        _plot_bar_or_nan(ax, xc + 0.18, po, width=0.34, color=OKABE_ITO["purple"], label="Tier-B Pre-Refit Outliers")
        ax.set_xticks(xc); ax.set_xticklabels(lbls, rotation=18, ha="right")
        ax.set_ylabel("Mean Count per Track")
        ax.set_title(r"Pivot-Trap Damage ($\mathrm{C2}$) & Complete Recovery ($\mathrm{C3, C4}$)")
        ax.legend(frameon=True, loc="upper right")

        # (1,1) Delta chi2_43 & IFT IQR68 [um]
        ax = axes[1, 1]
        dc = np.array([_safe_float(by_cfg[c].get("ckf_4st_bi_zone1", {}).get("median_delta_chi2_43")) for c in cfgs_use])
        iq = np.array([_safe_float(by_cfg[c].get("ckf_4st_bi_zone1", {}).get("ift_du_iqr68_um")) for c in cfgs_use])
        _plot_bar_or_nan(ax, xc, dc, width=0.48, color=OKABE_ITO["blue"], label=r"$\mathrm{med}(\Delta\chi^2_{43})$")
        ax.set_xticks(xc); ax.set_xticklabels(lbls, rotation=18, ha="right")
        ax.set_ylabel(r"Median $\Delta\chi^2_{43}$", color=OKABE_ITO["blue"])
        ax.legend(loc="upper left", frameon=True)
        ax_r = ax.twinx(); ax_r.grid(False)
        fi = np.isfinite(iq)
        if np.any(fi):
            ax_r.plot(xc[fi], iq[fi], "D-", color=OKABE_ITO["vermilion"], ms=6.0, lw=1.6, label=r"IFT $\mathrm{IQR}_{68}\ [\mu\mathrm{m}]$")
            ax_r.set_ylabel(r"IFT $\mathrm{IQR}_{68}\ [\mu\mathrm{m}]$", color=OKABE_ITO["vermilion"])
            ax_r.legend(loc="upper right", frameon=True)
        ax.set_title(r"$\Delta\chi^2_{43}$ & Residual Width Across Pivot Controls")

        _save_fig_atomic(fig, out_path)
    finally:
        plt.close(fig)
    return out_path


def plot_fig09_mc_truth_closure(mc_eraA_payload: Mapping[str, Any], out_path: Path) -> Path:
    """Fig 09 (2x2): Controlled Low-p MC Truth Closure (MC_MATCHED, MC_MISMATCH_M27, MC_CANCEL_P27)."""
    _assert_payload_safe(mc_eraA_payload, "fig09:mc_eraA")
    mc = mc_eraA_payload.get("mc_truth_closure", {})
    by_cfg = mc.get("by_config", {})
    p_lbls = [lbl for _, _, lbl in P_BINS_8]
    xp = np.arange(len(p_lbls), dtype=np.float64)

    plt = _configure_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.6), constrained_layout=True)
    try:
        mc_specs = [
            ("MC_MATCHED", OKABE_ITO["blue"], "o-", r"MC Matched ($\Delta z_{\mathrm{geo}} = 0$)"),
            ("MC_MISMATCH_M27", OKABE_ITO["vermilion"], "s--", r"MC Mismatch ($\Delta z_{\mathrm{geo}} = -27\ \mathrm{mm}$)"),
            ("MC_CANCEL_P27", OKABE_ITO["green"], "^:", r"MC Cancel ($\Delta z_{\mathrm{geo}} = -27$, COOL $+27$)"),
        ]

        # (0,0) p_reco / p_true median & IQR68 resolution vs p_true
        ax = axes[0, 0]
        ax.axhline(1.0, color=OKABE_ITO["black"], ls="--", lw=0.9)
        for ck, col, fmt, lbl in mc_specs:
            bp = by_cfg.get(ck, {}).get("by_p_true", {})
            v = np.array([_safe_float(bp.get(pl, {}).get("p_reco_over_p_true_median")) for pl in p_lbls])
            f = np.isfinite(v)
            if np.any(f):
                ax.plot(xp[f], v[f], fmt, color=col, lw=1.6, ms=5.0, label=lbl)
        ax.set_xticks(xp); ax.set_xticklabels(p_lbls, rotation=24, ha="right")
        ax.set_xlabel(r"Truth Momentum $p_{\mathrm{true}}\ [\mathrm{GeV}]$")
        ax.set_ylabel(r"Median $p_{\mathrm{reco}} / p_{\mathrm{true}}$")
        ax.set_title(r"MC Momentum Scale & $\mathrm{IQR}_{68}$ Resolution vs $p_{\mathrm{true}}$")
        ax.legend(frameon=True, loc="upper left", fontsize=6.9)
        ax_iq = ax.twinx(); ax_iq.grid(False)
        plotted_iq = False
        for ck, col, ls_q, lbl_q in (
            ("MC_MATCHED", OKABE_ITO["sky"], ":", r"Matched $\mathrm{IQR}_{68}$"),
            ("MC_MISMATCH_M27", OKABE_ITO["orange"], "-.", r"Mismatch $\mathrm{IQR}_{68}$"),
        ):
            bp = by_cfg.get(ck, {}).get("by_p_true", {})
            iqv = np.array([_safe_float(bp.get(pl, {}).get("p_reco_over_p_true_iqr68")) for pl in p_lbls])
            fiq = np.isfinite(iqv)
            if np.any(fiq):
                ax_iq.plot(xp[fiq], iqv[fiq], ls=ls_q, marker="x", color=col, lw=1.3, ms=4.2, label=lbl_q)
                plotted_iq = True
        if plotted_iq:
            ax_iq.set_ylabel(r"$\mathrm{IQR}_{68}(p_{\mathrm{reco}} / p_{\mathrm{true}})$", color=OKABE_ITO["orange"])
            ax_iq.legend(frameon=True, loc="lower right", fontsize=6.9)

        # (0,1) Charge mis-ID q_misID [%] vs p_true
        ax = axes[0, 1]
        for ck, col, fmt, lbl in mc_specs:
            bp = by_cfg.get(ck, {}).get("by_p_true", {})
            v = np.array([_safe_float(bp.get(pl, {}).get("q_misid_pct")) for pl in p_lbls])
            f = np.isfinite(v)
            if np.any(f):
                ax.plot(xp[f], v[f], fmt, color=col, lw=1.6, ms=5.0, label=lbl)
        ax.set_xticks(xp); ax.set_xticklabels(p_lbls, rotation=24, ha="right")
        ax.set_xlabel(r"Truth Momentum $p_{\mathrm{true}}\ [\mathrm{GeV}]$")
        ax.set_ylabel(r"Charge Mis-ID Rate $q_{\mathrm{misID}}\ [\%]$")
        ax.set_title(r"MC Charge Mis-ID vs $p_{\mathrm{true}}$")
        ax.legend(frameon=True, loc="upper left", fontsize=7.2)

        # (1,0) True IFT hit efficiency & fake-hit rate vs p_true
        ax = axes[1, 0]
        for ck, col, fmt, lbl in mc_specs:
            bp = by_cfg.get(ck, {}).get("by_p_true", {})
            v = np.array([_safe_float(bp.get(pl, {}).get("true_st0_hit_eff_pct")) for pl in p_lbls])
            f = np.isfinite(v)
            if np.any(f):
                ax.plot(xp[f], v[f], fmt, color=col, lw=1.6, ms=5.0, label=lbl)
        ax.set_xticks(xp); ax.set_xticklabels(p_lbls, rotation=24, ha="right")
        ax.set_ylim(0.0, 108.0)
        ax.set_xlabel(r"Truth Momentum $p_{\mathrm{true}}\ [\mathrm{GeV}]$")
        ax.set_ylabel(r"True-Hit IFT Efficiency ($\mathrm{bc}_0=\mathrm{bc}_{123}$) $[\%]$")
        ax.set_title(r"MC True-Hit Efficiency & Fake-Hit Rate vs $p_{\mathrm{true}}$")
        ax.legend(frameon=True, loc="lower left", fontsize=6.9)
        ax_fk = ax.twinx(); ax_fk.grid(False)
        plotted_fk = False
        for ck, col, ls_f, lbl_f in (
            ("MC_MATCHED", OKABE_ITO["sky"], ":", "Matched Fake [%]"),
            ("MC_MISMATCH_M27", OKABE_ITO["orange"], "-.", "Mismatch Fake [%]"),
        ):
            bp = by_cfg.get(ck, {}).get("by_p_true", {})
            fv = np.array([_safe_float(bp.get(pl, {}).get("fake_st0_hit_rate_pct")) for pl in p_lbls])
            ffk = np.isfinite(fv)
            if np.any(ffk):
                ax_fk.plot(xp[ffk], fv[ffk], ls=ls_f, marker="d", color=col, lw=1.3, ms=4.2, label=lbl_f)
                plotted_fk = True
        if plotted_fk:
            ax_fk.set_ylabel(r"Fake-IFT-Hit Rate $[\%]$", color=OKABE_ITO["orange"])
            ax_fk.legend(frameon=True, loc="upper right", fontsize=6.9)

        # (1,1) dqop/dty4 null & -27 mm mismatch sensitivity validation
        ax = axes[1, 1]
        mkeys = [ck for ck, _, _, _ in mc_specs if ck in by_cfg]
        if mkeys:
            xm = np.arange(len(mkeys), dtype=np.float64)
            vals = np.array([1.0e3 * _safe_float(by_cfg[k].get("inclusive", {}).get("dqop_dty4_p100")) for k in mkeys])
            errs = np.array([1.0e3 * _safe_nonneg_err(by_cfg[k].get("inclusive", {}).get("err_dqop_dty4_p100")) for k in mkeys])
            ax.axhline(0.0, color=OKABE_ITO["black"], ls="--", lw=0.9)
            _plot_bar_or_nan(ax, xm, vals, errs=errs, width=0.46, color=OKABE_ITO["purple"], label=r"Measured $\mathrm{d}(q/p)/\mathrm{d}t_{y4}$")
            sens = mc.get("dqop_sensitivity_check", {})
            km = _safe_float(sens.get("kappa_measured_gev_inv_rad_per_mm"))
            kref = _safe_float(sens.get("kappa_expected_reference"))
            if math.isfinite(km):
                ax.text(
                    0.04, 0.84, rf"$\kappa_{{\mathrm{{MC}}}} = {1e3*km:.2f}\ \mathrm{{vs}}\ \kappa_{{\mathrm{{ref}}}} = {1e3*kref:.2f}\times 10^{{-3}}$",
                    transform=ax.transAxes, fontsize=7.8,
                    bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.88},
                )
            ax.set_xticks(xm); ax.set_xticklabels([k.replace("_", "\n") for k in mkeys])
        else:
            ax.text(0.5, 0.5, "MC Truth dqop/dty4 Unmeasured", ha="center", va="center", transform=ax.transAxes)
        ax.set_ylabel(r"$\mathrm{d}(q/p)/\mathrm{d}t_{y4}\ [10^{-3}\ \mathrm{GeV}^{-1}/\mathrm{rad}]$")
        ax.set_title(r"MC Truth $\mathrm{d}(q/p)/\mathrm{d}t_{y4}$ Null & Sensitivity")

        _save_fig_atomic(fig, out_path)
    finally:
        plt.close(fig)
    return out_path


def plot_fig10_eraA_and_g4_schematic(
    mc_eraA_payload: Mapping[str, Any],
    clearance_payload: Mapping[str, Any],
    out_path: Path,
) -> Path:
    """Fig 10 (1x2): Era-A Real Neutrinos (run <= 17230) & 3D GeoModel/G4 Emulsion Clearance Schematic."""
    _assert_payload_safe(mc_eraA_payload, "fig10:mc_eraA")
    _assert_payload_safe(clearance_payload, "fig10:clearance")
    eraA = mc_eraA_payload.get("eraA_neutrinos_2224", {})
    by_cfg = eraA.get("by_config", {})
    c_aft = "C6_ERA_RES_DZ27" if "C6_ERA_RES_DZ27" in by_cfg else ("C6_SWEEP_2700" if "C6_SWEEP_2700" in by_cfg else "")

    plt = _configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2), constrained_layout=True)
    try:
        # Left: Era-A real neutrino SR sub-era Delta chi2_43 & <n_IFT> (C0 vs C6_ERA_RES_DZ27)
        suberas = [e for e, _, _ in ERA_A_SUBERA_RANGES]
        xe = np.arange(len(suberas), dtype=np.float64)
        sr0 = by_cfg.get("C0_BEFORE_OFF", {}).get("by_stream", {}).get("SR_stream1", {}).get("by_subera", {})
        sr6 = by_cfg.get(c_aft, {}).get("by_stream", {}).get("SR_stream1", {}).get("by_subera", {}) if c_aft else {}
        dc0 = np.array([_safe_float(sr0.get(e, {}).get("median_delta_chi2_43")) for e in suberas])
        dc6 = np.array([_safe_float(sr6.get(e, {}).get("median_delta_chi2_43")) for e in suberas])
        n0 = np.array([_safe_float(sr0.get(e, {}).get("mean_n_ift_hits")) for e in suberas])
        n6 = np.array([_safe_float(sr6.get(e, {}).get("mean_n_ift_hits")) for e in suberas])

        has_any = _plot_bar_or_nan(ax1, xe - 0.18, dc0, width=0.34, color=OKABE_ITO["gray"], label=r"C0 Before ($\Delta\chi^2_{43}$)")
        has_any |= _plot_bar_or_nan(ax1, xe + 0.18, dc6, width=0.34, color=OKABE_ITO["blue"], label=r"C6-EraRes $-27\ \mathrm{mm}$ ($\Delta\chi^2_{43}$)")
        ax1.axhline(6.0, color=OKABE_ITO["green"], ls=":", lw=1.2)
        ax1.set_xticks(xe); ax1.set_xticklabels(suberas)
        ax1.set_xlabel(r"Era-A Unblinded Sub-Period ($\mathrm{run} \leq 17230,\ N_{\mathrm{SR}}^{25\mathrm{-}26} = 0$)")
        ax1.set_ylabel(r"SR Median $\Delta\chi^2_{43}$", color=OKABE_ITO["blue"])
        ax1_r = ax1.twinx(); ax1_r.grid(False)
        fn0, fn6 = np.isfinite(n0), np.isfinite(n6)
        if np.any(fn0):
            ax1_r.plot(xe[fn0] - 0.18, n0[fn0], "s--", color=OKABE_ITO["vermilion"], ms=5.0, lw=1.2, label=r"C0 $\langle n_{\mathrm{IFT}} \rangle$")
        if np.any(fn6):
            ax1_r.plot(xe[fn6] + 0.18, n6[fn6], "o-", color=OKABE_ITO["orange"], ms=5.2, lw=1.5, label=r"C6 $\langle n_{\mathrm{IFT}} \rangle$")
        if np.any(fn0) or np.any(fn6):
            ax1_r.set_ylabel(r"SR Mean $\langle n_{\mathrm{IFT}} \rangle$", color=OKABE_ITO["orange"])
            ax1_r.set_ylim(0.0, 6.8)
            ax1_r.legend(loc="lower right", frameon=True, fontsize=7.2)
        if has_any:
            ax1.legend(loc="upper right", frameon=True, fontsize=7.4)
        ax1.set_title(r"Era-A Real Neutrino Candidates ($\mathrm{run} \leq 17230$): Before vs After $dz$")

        # Right: Exact 3D GeoModel / G4 longitudinal clearance schematic (1:1 Track-1 volumes_nominal!)
        zb = _extract_clearance_z_bounds(clearance_payload)
        em_bb = zb["emulsion_boxback"]
        ift_nom = zb["ift_box_nominal"]
        veto_a = zb["veto_station_a"]
        veto_pb = zb["veto_radiator"]
        if not all(math.isfinite(x) for pair in (em_bb, ift_nom, veto_a, veto_pb) for x in pair):
            raise KeyError("fig10: clearance_payload missing mandatory z_mm bounds in volumes_nominal / volumes_z_mm!")

        rows_y = [
            (2.2, 0.0, r"Nominal ($\Delta z = 0$)"),
            (1.1, -27.0, r"Direct $\Delta z = -27.0\ \mathrm{mm}$"),
            (0.0, -27.772, r"Survey $\Delta z = -27.77\ \mathrm{mm}$"),
        ]
        for y0, dz, rlbl in rows_y:
            # Emulsion BoxBack (G4 only, NOT in ACTS)
            ax2.barh(y0, em_bb[1] - em_bb[0], left=em_bb[0], height=0.55, color=OKABE_ITO["gray"], alpha=0.65, edgecolor=OKABE_ITO["black"], lw=0.7, label=r"$\mathrm{Emulsion\ BoxBack}$ (G4 only)" if y0 > 2.0 else None)
            # Shifted IFT SCT_Station box
            i_lo, i_hi = ift_nom[0] + dz, ift_nom[1] + dz
            ax2.barh(y0, i_hi - i_lo, left=i_lo, height=0.55, color=OKABE_ITO["blue"], alpha=0.72, edgecolor=OKABE_ITO["black"], lw=0.8, label=r"$\mathrm{Interface}$ (IFT Box)" if y0 > 2.0 else None)
            # Highlight exact G4 overlap if i_lo < em_bb[1]
            if i_lo < em_bb[1]:
                ov = em_bb[1] - i_lo
                ax2.barh(y0, ov, left=i_lo, height=0.55, color=OKABE_ITO["vermilion"], alpha=0.92, edgecolor=OKABE_ITO["black"], lw=0.9, hatch="///", label="G4 Steel Overlap (0 ACTS!)" if abs(dz + 27.0) < 0.1 else None)
                ax2.text(i_lo + 0.5 * ov, y0 + 0.33, f"-{ov:.2f} mm", ha="center", va="bottom", fontsize=7.4, color=OKABE_ITO["vermilion"], fontweight="bold")
            else:
                gap = i_lo - em_bb[1]
                ax2.text(em_bb[1] + 0.5 * gap, y0 + 0.33, f"+{gap:.1f} mm", ha="center", va="bottom", fontsize=7.3, color=OKABE_ITO["green"], fontweight="bold")
            # Downstream Veto.StationA & start of Veto.Radiator
            ax2.barh(y0, veto_a[1] - veto_a[0], left=veto_a[0], height=0.55, color=OKABE_ITO["sky"], alpha=0.75, edgecolor=OKABE_ITO["black"], lw=0.7, label=r"$\mathrm{Veto.StationA}$" if y0 > 2.0 else None)
            ax2.barh(y0, min(veto_pb[1], -1725.0) - veto_pb[0], left=veto_pb[0], height=0.55, color=OKABE_ITO["orange"], alpha=0.65, edgecolor=OKABE_ITO["black"], lw=0.7, label=r"$\mathrm{Veto.Radiator}$" if y0 > 2.0 else None)

        ax2.set_yticks([r[0] for r in rows_y])
        ax2.set_yticklabels([r[2] for r in rows_y])
        ax2.set_xlim(-1962.0, -1722.0)
        ax2.set_ylim(-0.6, 3.0)
        ax2.set_xlabel(r"Global Longitudinal Coordinate $z\ [\mathrm{mm}]$ ($\mathrm{FASERNU\mathrm{-}04/05}$)")
        ov_27 = max(0.0, float(em_bb[1]) - (float(ift_nom[0]) - 27.0))
        ov_2777 = max(0.0, float(em_bb[1]) - (float(ift_nom[0]) - 27.772))
        ax2.set_title(rf"GeoModel Clearance: ${ov_27:.2f}\mathrm{{-}}{ov_2777:.2f}\ \mathrm{{mm}}$ G4 BoxBack Overlap vs $0$ ACTS Overlap")
        ax2.legend(frameon=True, loc="upper right", fontsize=6.9, ncol=2)

        _save_fig_atomic(fig, out_path)
    finally:
        plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# 4. Complete 10-PNG + 6-TSV Exporter (Pre-mkdir Recursive Blinding Firewall!)
# ---------------------------------------------------------------------------

def export_all_s234_plots_and_tables(
    *,
    survey_payload: Mapping[str, Any],
    clearance_payload: Mapping[str, Any],
    config_matrix_payload: Mapping[str, Any],
    lowp_tomography_payload: Mapping[str, Any],
    radiator_payload: Mapping[str, Any],
    scan_7pt_payload: Mapping[str, Any],
    mc_eraA_payload: Mapping[str, Any],
    out_dir: Path = DEFAULT_S234_PLOTS_DIR,
) -> dict[str, str]:
    """
    Fail-closed recursive blinding & Gate A2/A3 validation across ALL 7 payloads
    BEFORE creating `out_dir` or writing ANY PNG/TSV/manifest!
    """
    _assert_payload_safe(survey_payload, "export:survey")
    _assert_payload_safe(clearance_payload, "export:clearance")
    _assert_payload_safe(config_matrix_payload, "export:config_matrix")
    _assert_payload_safe(lowp_tomography_payload, "export:lowp_tomography")
    _assert_payload_safe(radiator_payload, "export:radiator_2024_vs_2025")
    _assert_payload_safe(scan_7pt_payload, "export:scan_7pt")
    _assert_payload_safe(mc_eraA_payload, "export:mc_eraA")

    # All payloads certified safe -> create out_dir and write atomically!
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    paths["fig01"] = str(plot_fig01_survey_vs_align(survey_payload, out_dir / "fig01_s234_survey_vs_align_6dof_and_mod24.png"))
    paths["fig02"] = str(plot_fig02_geomodel_vs_cool(config_matrix_payload, out_dir / "fig02_s234_geomodel_vs_cool_architecture.png"))
    paths["fig03"] = str(plot_fig03_hits_holes_outliers_vs_p(lowp_tomography_payload, out_dir / "fig03_s234_ift_hits_holes_outliers_vs_p.png"))
    paths["fig04"] = str(plot_fig04_chi2_decomposition(lowp_tomography_payload, out_dir / "fig04_s234_chi2_decomposition_vs_p_and_ty.png"))
    paths["fig05"] = str(plot_fig05_radiator_lab_2024_vs_2025(radiator_payload, out_dir / "fig05_s234_radiator_lab_2024pb_vs_2025w.png"))
    paths["fig06"] = str(plot_fig06_fwd_bwd_bi_asymmetry(config_matrix_payload, out_dir / "fig06_s234_fwd_vs_bwd_vs_bi_asymmetry.png"))
    paths["fig07"] = str(plot_fig07_7pt_parabola_and_dqop(scan_7pt_payload, out_dir / "fig07_s234_7pt_parabola_and_dqop_resolution.png"))
    paths["fig08"] = str(plot_fig08_faser06_pivot_bug_and_fix(config_matrix_payload, out_dir / "fig08_s234_faser06_pivot_bug_and_fix.png"))
    paths["fig09"] = str(plot_fig09_mc_truth_closure(mc_eraA_payload, out_dir / "fig09_s234_mc_truth_closure_lowp.png"))
    paths["fig10"] = str(plot_fig10_eraA_and_g4_schematic(mc_eraA_payload, clearance_payload, out_dir / "fig10_s234_eraA_neutrinos_and_g4_emulsion_schematic.png"))

    # TSV 1: tab01_survey_vs_align.tsv (1:1 Track-1 native keys + dz_gap_decomposition!)
    sv = _extract_survey_views(survey_payload)
    t1_rows: list[list[str]] = []
    for st, rec in sv["bimodal_stations"].items():
        if isinstance(rec, Mapping):
            t1_rows.append(["bimodal_rms", st, _fmt(rec.get("side0_rms_z_um")), _fmt(rec.get("modctr_rms_z_um")), _fmt(rec.get("dz_mm"), 6)])
    for mk, rec in sv["shear"].items():
        if isinstance(rec, Mapping):
            t1_rows.append(["interlayer_shear", mk, _fmt(rec.get("rx_shear_mrad")), _fmt(rec.get("ry_shear_mrad")), _fmt(rec.get("rz_mrad"))])
    for mk, rec in sv["mod24"].items():
        if isinstance(rec, Mapping):
            t1_rows.append(["mod24_corr", mk, _fmt(rec.get("r_no_stagger")), _fmt(rec.get("p_value")), _fmt(rec.get("rms_align_um"))])
    for ek, rec in sv["dz_comp"].items():
        if isinstance(rec, Mapping):
            t1_rows.append(["dz_gap_decomp", ek, _fmt(rec.get("dz_s233_mm"), 5), _fmt(rec.get("dz_dqop0_mm"), 5), _fmt(rec.get("err_dqop0_mm"))])
    paths["tab01_survey_vs_align"] = str(write_tsv_atomic_s234(
        out_dir / "tab01_survey_vs_align.tsv",
        ["section", "entry", "val_1", "val_2", "val_3"],
        t1_rows,
    ))

    # TSV 2: tab02_config_matrix_summary.tsv
    t2_rows: list[list[str]] = []
    for ck, crec in config_matrix_payload.get("by_config", {}).items():
        bi = crec.get("ckf_4st_bi_zone1", {})
        fw = bi.get("five_way_conservation", {})
        t2_rows.append([
            ck, _fmt(crec.get("dz_geo_mm"), 5), _fmt_int(bi.get("n_tracks")),
            _fmt(bi.get("f_4st_given_3st")), _fmt(bi.get("mean_n_ift_hits")),
            _fmt(bi.get("mean_geo_holes_st0")), _fmt(bi.get("mean_tsos_holes_st0")),
            _fmt(bi.get("mean_preref_st0_outliers")), _fmt(bi.get("mean_tsos_outliers_st0")),
            _fmt(bi.get("frac_unatt_chi2_ge25")), _fmt(bi.get("median_chi2_ndf")),
            _fmt(bi.get("median_delta_chi2_43")), _fmt(bi.get("ift_du_iqr68_um")),
            _fmt(bi.get("stereo_split_um")), _fmt(bi.get("layer_shear_l2_minus_l0_um")),
            _fmt(bi.get("dqop_dty4_p100")), _fmt(bi.get("frac_fwd_bwd_exact_24match")),
            _fmt(fw.get("sum_pct")),
        ])
    paths["tab02_config_matrix_summary"] = str(write_tsv_atomic_s234(
        out_dir / "tab02_config_matrix_summary.tsv",
        [
            "config", "dz_geo_mm", "n_tracks", "f_4st_given_3st", "mean_n_ift",
            "mean_geo_holes", "mean_tsos_holes", "mean_preref_out", "mean_tsos_out",
            "frac_road_out_ge25", "med_chi2_ndf", "med_delta_chi2_43", "iqr68_um",
            "stereo_split_um", "layer_shear_um", "dqop_dty4_p100", "frac_fwd_bwd_exact_24match",
            "five_way_sum_pct",
        ],
        t2_rows,
    ))

    # TSV 3: tab03_lowp_tomography.tsv
    t3_rows: list[list[str]] = []
    for ck, crec in lowp_tomography_payload.get("by_config", {}).items():
        bp = crec.get("CKF_4ST_Bi", {}).get("by_p", {})
        for _, _, pl in P_BINS_8:
            rec = bp.get(pl, {})
            fw = rec.get("five_way_conservation", {})
            t3_rows.append([
                ck, "p_gev", pl, _fmt_int(rec.get("n_tracks")), _fmt(rec.get("mean_n_ift_hits")),
                _fmt(rec.get("frac_n_ift_eq6")), _fmt(rec.get("mean_geo_holes_st0")),
                _fmt(rec.get("mean_preref_st0_outliers")), _fmt(rec.get("frac_unatt_chi2_ge25")),
                _fmt(rec.get("median_chi2_ndf")), _fmt(rec.get("median_delta_chi2_43")),
                _fmt(rec.get("median_chi2_st1_per_hit")),
                _fmt(fw.get("good_hit_pct")), _fmt(fw.get("unatt_outlier_pct")), _fmt(fw.get("empty_hole_pct")),
            ])
        bt = crec.get("CKF_4ST_Bi", {}).get("by_abs_ty_mrad", {})
        for _, _, tl in TY_BINS_5_MRAD:
            rec = bt.get(tl, {})
            fw = rec.get("five_way_conservation", {})
            t3_rows.append([
                ck, "abs_ty_mrad", tl, _fmt_int(rec.get("n_tracks")), _fmt(rec.get("mean_n_ift_hits")),
                _fmt(rec.get("frac_n_ift_eq6")), _fmt(rec.get("mean_geo_holes_st0")),
                _fmt(rec.get("mean_preref_st0_outliers")), _fmt(rec.get("frac_unatt_chi2_ge25")),
                _fmt(rec.get("median_chi2_ndf")), _fmt(rec.get("median_delta_chi2_43")),
                _fmt(rec.get("median_chi2_st1_per_hit")),
                _fmt(fw.get("good_hit_pct")), _fmt(fw.get("unatt_outlier_pct")), _fmt(fw.get("empty_hole_pct")),
            ])
    paths["tab03_lowp_tomography"] = str(write_tsv_atomic_s234(
        out_dir / "tab03_lowp_tomography.tsv",
        [
            "config", "axis", "bin", "n_tracks", "mean_n_ift", "frac_n_ift_eq6", "mean_geo_holes",
            "mean_preref_out", "frac_road_out_ge25", "med_chi2_ndf", "med_delta_chi2_43",
            "med_chi2_st1_hit", "fiveway_good_pct", "fiveway_out_pct", "fiveway_hole_pct",
        ],
        t3_rows,
    ))

    # TSV 4: tab04_radiator_2024_vs_2025.tsv
    t4_rows: list[list[str]] = []
    for era_lbl, era_d in (("2023_24_Pb_17p82X0", radiator_payload.get("era_2023_24_pb", {})), ("2025_WC_CR_1p28X0", radiator_payload.get("era_2025_wc_cr", {}))):
        for ck, crec in era_d.items():
            bp = crec.get("by_p", {})
            for _, _, pl in P_BINS_8:
                rec = bp.get(pl, {})
                t4_rows.append([
                    era_lbl, ck, pl, _fmt_int(rec.get("n_tracks")),
                    _fmt(rec.get("frac_unatt_chi2_ge25")), _fmt(rec.get("median_delta_chi2_43")),
                    _fmt(rec.get("ift_du_iqr68_um")), _fmt(rec.get("tz_s_ty4_mm")), _fmt(rec.get("err_tz_s_ty4_mm")),
                ])
    paths["tab04_radiator_2024_vs_2025"] = str(write_tsv_atomic_s234(
        out_dir / "tab04_radiator_2024_vs_2025.tsv",
        ["radiator_era", "config", "p_bin_gev", "n_tracks", "frac_road_out_ge25", "med_delta_chi2_43", "iqr68_um", "tz_s_ty4_mm", "err_tz_s_ty4_mm"],
        t4_rows,
    ))

    # TSV 5: tab05_7pt_dz_scan.tsv
    t5_rows: list[list[str]] = []
    for ds_lbl, sd in (("2024_016661", scan_7pt_payload.get("scan_2024_016661", {})), ("2025_raw25_cr", scan_7pt_payload.get("scan_2025_raw25_cr", {}))):
        for pt in sd.get("points", []):
            t5_rows.append([
                ds_lbl, pt.get("config_name", ""), _fmt(pt.get("dz_geo_mm"), 5),
                _fmt_int(pt.get("n_tracks")), _fmt(pt.get("dqop_dty4_p100")), _fmt(pt.get("err_dqop_dty4_p100")),
                _fmt(pt.get("median_delta_chi2_43")), _fmt(pt.get("median_chi2_st1_per_hit")),
                _fmt(pt.get("frac_unatt_chi2_ge25")), _fmt(pt.get("mean_geo_holes_st0")),
            ])
    paths["tab05_7pt_dz_scan"] = str(write_tsv_atomic_s234(
        out_dir / "tab05_7pt_dz_scan.tsv",
        ["dataset", "config", "dz_geo_mm", "n_tracks", "dqop_dty4_p100", "err_dqop_dty4", "med_delta_chi2_43", "med_chi2_st1_hit", "frac_road_out_ge25", "mean_geo_holes"],
        t5_rows,
    ))

    # TSV 6: tab06_mc_and_eraA_impact.tsv (explicit non-overloaded columns!)
    t6_rows: list[list[str]] = []
    for ck, crec in mc_eraA_payload.get("mc_truth_closure", {}).get("by_config", {}).items():
        inc = crec.get("inclusive", {})
        t6_rows.append([
            "MC_Truth", ck, "inclusive", _fmt_int(inc.get("n_tracks")),
            _fmt(inc.get("p_reco_over_p_true_median")), _fmt(inc.get("p_reco_over_p_true_iqr68")),
            _fmt(inc.get("q_misid_pct")), _fmt(inc.get("true_st0_hit_eff_pct")), _fmt(inc.get("fake_st0_hit_rate_pct")),
            "unmeasured", "unmeasured", "unmeasured",
            _fmt(inc.get("median_delta_chi2_43")), _fmt(inc.get("dqop_dty4_p100")),
        ])
        for slbl, srec in crec.get("by_sample", {}).items():
            t6_rows.append([
                "MC_Truth", ck, slbl, _fmt_int(srec.get("n_tracks")),
                _fmt(srec.get("p_reco_over_p_true_median")), _fmt(srec.get("p_reco_over_p_true_iqr68")),
                _fmt(srec.get("q_misid_pct")), _fmt(srec.get("true_st0_hit_eff_pct")), _fmt(srec.get("fake_st0_hit_rate_pct")),
                "unmeasured", "unmeasured", "unmeasured",
                _fmt(srec.get("median_delta_chi2_43")), _fmt(srec.get("dqop_dty4_p100")),
            ])
    for ck, crec in mc_eraA_payload.get("eraA_neutrinos_2224", {}).get("by_config", {}).items():
        for slbl, srec in crec.get("by_stream", {}).items():
            inc = srec.get("inclusive", {})
            t6_rows.append([
                f"EraA_{slbl}", ck, "inclusive", _fmt_int(inc.get("n_tracks")),
                "unmeasured", "unmeasured", "unmeasured", "unmeasured", "unmeasured",
                _fmt(inc.get("mean_n_ift_hits")), _fmt(inc.get("mean_geo_holes_st0")), _fmt(inc.get("f_4st_given_3st")),
                _fmt(inc.get("median_delta_chi2_43")), _fmt(inc.get("dqop_dty4_p100")),
            ])
    paths["tab06_mc_and_eraA_impact"] = str(write_tsv_atomic_s234(
        out_dir / "tab06_mc_and_eraA_impact.tsv",
        [
            "domain", "config", "slice", "n_tracks",
            "p_reco_over_p_true_med", "p_reco_over_p_true_iqr68", "q_misid_pct",
            "true_st0_hit_eff_pct", "fake_st0_hit_rate_pct",
            "mean_n_ift", "mean_geo_holes", "f_4st_given_3st",
            "med_delta_chi2_43", "dqop_dty4_p100",
        ],
        t6_rows,
    ))

    p_manifest = out_dir / "s234_plots_manifest.json"
    write_json_atomic_s234(p_manifest, {
        "schema_version": SCHEMA_VERSION_S234,
        "blinding_guard_version": BLINDING_GUARD_VERSION_S234,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "noredq_schema_verified": True,
        "n_figures": 10,
        "n_tables": 6,
        "artifacts": paths,
    })
    paths["json_plots_manifest"] = str(p_manifest)
    return paths


def _load_checked_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required input JSON not found for {label}: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    _assert_payload_safe(data, label)
    return data


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 234 Track 4: Publication Figures (fig01-fig10) & 6 TSV Tables")
    ap.add_argument("--analysis-dir", type=Path, default=DEFAULT_ANALYSIS_DIR, help="Directory with Track 4 analysis JSONs")
    ap.add_argument("--geom-align-dir", type=Path, default=DEFAULT_GEOM_ALIGN_DIR, help="Directory with Track 1 survey & clearance JSONs")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_S234_PLOTS_DIR, help="Output directory for PNGs, TSVs, and manifest")
    ap.add_argument("--allow-synthetic-track1", action="store_true", help="Fallback to disk-verified synthetic Track-1 JSONs if absent")
    args = ap.parse_args(argv)

    p_surv = args.geom_align_dir / "s234_survey_vs_align.json"
    p_clr = args.geom_align_dir / "s234_geomodel_clearance.json"
    if p_surv.is_file() and p_clr.is_file():
        survey_p = _load_checked_json(p_surv, "cli:survey")
        clearance_p = _load_checked_json(p_clr, "cli:clearance")
    elif args.allow_synthetic_track1:
        survey_p, clearance_p = build_synthetic_track1_payloads()
    else:
        raise FileNotFoundError(f"Track-1 JSONs missing under {args.geom_align_dir}: {p_surv.name}, {p_clr.name}")

    cfg_mat_p = _load_checked_json(args.analysis_dir / "s234_config_matrix_summary.json", "cli:config_matrix")
    lowp_p = _load_checked_json(args.analysis_dir / "s234_lowp_tomography.json", "cli:lowp_tomography")
    rad_p = _load_checked_json(args.analysis_dir / "s234_radiator_2024_vs_2025.json", "cli:radiator")
    scan_p = _load_checked_json(args.analysis_dir / "s234_7pt_dz_scan.json", "cli:scan_7pt")
    mc_eraA_p = _load_checked_json(args.analysis_dir / "s234_mc_truth_and_eraA.json", "cli:mc_eraA")

    paths = export_all_s234_plots_and_tables(
        survey_payload=survey_p,
        clearance_payload=clearance_p,
        config_matrix_payload=cfg_mat_p,
        lowp_tomography_payload=lowp_p,
        radiator_payload=rad_p,
        scan_7pt_payload=scan_p,
        mc_eraA_payload=mc_eraA_p,
        out_dir=args.out_dir,
    )
    print(f"[s234_plots] Exported {len(paths)} artifacts (10 PNGs + 6 TSVs + manifest) into {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
