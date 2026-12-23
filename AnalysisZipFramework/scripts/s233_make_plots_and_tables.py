#!/usr/bin/env python3
"""
s233_make_plots_and_tables.py — Stage 233 Track 5 / Module 3 (Part 2):
Publication-Grade 300-dpi Okabe-Ito Figures (`fig01`–`fig10`, `\\mathrm{}` ONLY,
zero LaTeX errors, zero overlapping labels, finite axis limits) & 8 Summary TSV
Tables (`tab01`–`tab08`) + JSON Manifest under `workbook/stage233_study/plots/`.

Strict Stage 233 Invariants (arch_plan_stage233.md §6.2, Gate Sets A–F):
  1. Env B: ALL 6 single-thread CPU env vars pinned to `"1"` BEFORE `numpy`/`matplotlib`;
     `matplotlib.use("Agg")`; ZERO `import ROOT`, ZERO `uproot`, ZERO `lightgbm`,
     ZERO `shap`, ZERO disallowed LaTeX text macros in mathtext.
  2. Fail-closed recursive `_assert_payload_safe` verifying `blinding_leaked_data_2526 == 0`,
     `data_2526_sr_rows == 0`, `n_sr_events_in_align_fit == 0`, `n_eraA_sr_in_train_or_coral == 0`,
     `used_eraA_sr_in_optimization is False`, Gate A2 `NoRedQ`, AND Gate A3 `cl_time_bin` ban on
     ML feature/SHAP payloads across ALL nested dicts/lists BEFORE creating `out_dir` or writing
     ANY PNG/TSV/JSON!
  3. Atomic writes (`.s233.tmp` -> `os.replace`); zero fabricated `0.0` defaults on NaN/missing.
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
from s233_xsec_reintegration import (
    BLINDING_GUARD_VERSION_S233,
    ERA_A_SUBERA_LUMI_FB_EXACT,
    SCHEMA_VERSION_S233,
    _assert_zero_int_strict_s233,
    assert_gate_a2_noredq_s233,
    assert_no_banned_ml_features_s233,
    canonicalize_s233_scheme_tag,
    write_json_atomic_s233,
)


# ---------------------------------------------------------------------------
# 1. Constants, Aliases, Matplotlib Setup & Pre-mkdir Recursive Firewall
# ---------------------------------------------------------------------------

DEFAULT_S233_PLOTS_DIR = REPO_DIR / "workbook" / "stage233_study" / "plots"

ORTHOG8_ORDER: tuple[str, ...] = (
    "chi2_int_red",
    "z_kappa_exact",
    "z_nonbend",
    "chi2_kink_gsf",
    "chi2_kink_pb",
    "n_eff",
    "ln_bf_gsf",
    "ln_bf_ift",
    "dlnl_12",
    "ml_logodds",
)

ORTHOG8_ALIASES: dict[str, tuple[str, ...]] = {
    "chi2_int_red": ("chi2_int_red",),
    "z_kappa_exact": ("Z_kappa_exact", "z_kappa_exact"),
    "z_nonbend": ("Z_nonbend", "z_nonbend"),
    "chi2_kink_gsf": ("chi2_kink_gsf",),
    "chi2_kink_pb": ("chi2_kink_pb",),
    "n_eff": ("N_eff", "n_eff"),
    "ln_bf_gsf": ("ln_BF_gsf", "ln_bf_gsf"),
    "ln_bf_ift": ("ln_BF_ift", "ln_bf_ift"),
    "dlnl_12": ("dlnL_12", "dlnl_12"),
    "ml_logodds": ("ml_log_odds_mean", "ml_logodds_mean", "ml_logodds"),
}

ORTHOG8_LABELS: dict[str, str] = {
    "chi2_int_red": r"$\tilde{\chi}^2_{\mathrm{int}}$",
    "z_kappa_exact": r"$Z_{\kappa}^{\mathrm{exact}}$",
    "z_nonbend": r"$Z_{\mathrm{nonbend}}$",
    "chi2_kink_gsf": r"$\chi^2_{\mathrm{kink,GSF}}$",
    "chi2_kink_pb": r"$\chi^2_{\mathrm{kink,Pb}}$",
    "n_eff": r"$N_{\mathrm{eff}}$",
    "ln_bf_gsf": r"$\ln\mathrm{BF}_{\mathrm{GSF}}$",
    "ln_bf_ift": r"$\ln\mathrm{BF}_{\mathrm{IFT}}$",
    "dlnl_12": r"$\Delta\ln\mathcal{L}_{12}$",
    "ml_logodds": r"$\ell^{\mathrm{ML}}$",
}

CLASS5_NAMES: tuple[str, ...] = (
    "Signal_mu",
    "DIS_Hadron",
    "EM_Conv",
    "Delta_Ray",
    "Pb_Albedo_Noise",
)

CLASS5_ALIASES: dict[str, tuple[str, ...]] = {
    "Signal_mu": ("Signal_mu", "Signal_Muon", "signal_mu"),
    "DIS_Hadron": ("DIS_Hadron", "Primary_Hadron", "dis_hadron"),
    "EM_Conv": ("EM_Conv", "EM_Conversion", "em_conv"),
    "Delta_Ray": ("Delta_Ray", "Delta_ray", "delta_ray"),
    "Pb_Albedo_Noise": ("Pb_Albedo_Noise", "Pb_Albedo", "pb_albedo_noise"),
}

CLASS5_DISPLAY: dict[str, str] = {
    "Signal_mu": r"Signal $\mu$",
    "DIS_Hadron": r"DIS Hadron",
    "EM_Conv": r"EM / Conv",
    "Delta_Ray": r"$\delta$-ray",
    "Pb_Albedo_Noise": r"Pb-Albedo / Noise",
}

ERA_A_ORDER: tuple[str, ...] = ("2022", "2023", "24pre", "24CN", "24post")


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
        "legend.fontsize": 7.6,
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


def _safe_nonneg_err(v: Any) -> float:
    """Return finite non-negative error or `NaN` (NEVER masks `NaN` into `0.0`!)."""
    fv = _safe_float(v)
    if not math.isfinite(fv):
        return float("nan")
    return 0.0 if fv < 0.0 else fv


def _require_key(d: Mapping[str, Any], key: str, ctx: str) -> Any:
    if key not in d:
        raise KeyError(f"Missing mandatory physics key {key!r} in {ctx} — refusing fabricated default!")
    return d[key]


def _get_first_float(d: Mapping[str, Any], keys: Sequence[str]) -> float:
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
    if isinstance(v, bool):
        return str(v)
    try:
        fv = float(v)
        return f"{fv:.{nd}g}" if math.isfinite(fv) else "nan"
    except (TypeError, ValueError):
        return str(v)


def _walk_and_audit_nested(obj: Any, path: str) -> None:
    """Recursively audit every nested mapping/sequence for v3.2 blinding, Gate A2, & Gate A3 ML bans."""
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
        ):
            if bk in obj:
                _assert_zero_int_strict_s233(obj[bk], bk, f"{path}.{bk}")
        if "used_eraA_sr_in_optimization" in obj:
            if obj["used_eraA_sr_in_optimization"] is not False:
                raise RuntimeError(
                    f"BLINDING/OPT ABORT [{path}]: used_eraA_sr_in_optimization={obj['used_eraA_sr_in_optimization']!r} (MUST be False)!"
                )
        for k, v in obj.items():
            ks = str(k)
            if ks == "banned_features_verified_absent":
                continue
            if ks in ("active_features", "columns", "branches") and isinstance(v, Sequence) and not isinstance(v, (str, bytes)):
                assert_gate_a2_noredq_s233(names=[str(x) for x in v], label=f"{path}.{ks}")
            if ks in ("feature_allowlist_14", "feature_names", "features") and isinstance(v, Sequence) and not isinstance(v, (str, bytes)):
                ctx_only = not (isinstance(obj.get("mode"), str) and "full" in str(obj.get("mode")).lower())
                assert_no_banned_ml_features_s233([str(x) for x in v], label=f"{path}.{ks}", context_only=ctx_only)
            if ks == "treeshap_mean_abs" and isinstance(v, Mapping):
                assert_no_banned_ml_features_s233([str(fk) for fk in v.keys()], label=f"{path}.{ks}", context_only=True)
            if ks == "treeshap_ranking" and isinstance(v, Sequence) and not isinstance(v, (str, bytes)):
                f_list = [str(it["feature"]) for it in v if isinstance(it, Mapping) and ("feature" in it)]
                if f_list:
                    assert_no_banned_ml_features_s233(f_list, label=f"{path}.{ks}", context_only=True)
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
    require_ml_no_era_a_sr: bool = False,
) -> None:
    """Fail-closed recursive v3.2 blinding, Gate A2, & Gate A3 check across top-level + ALL nested payloads."""
    if not isinstance(payload, Mapping):
        raise TypeError(f"Expected mapping payload for {label}, got {type(payload).__name__}")
    if require_blinding_key and ("blinding_leaked_data_2526" not in payload):
        raise RuntimeError(f"BLINDING ABORT [{label}]: missing mandatory 'blinding_leaked_data_2526'!")
    if require_sr_rows_key and ("data_2526_sr_rows" not in payload):
        raise RuntimeError(f"BLINDING ABORT [{label}]: missing mandatory 'data_2526_sr_rows'!")
    if require_zero_align_sr and ("n_sr_events_in_align_fit" not in payload):
        raise RuntimeError(f"BLINDING ABORT [{label}]: missing mandatory 'n_sr_events_in_align_fit'!")
    if require_ml_no_era_a_sr:
        if ("n_eraA_sr_in_train_or_coral" not in payload) and ("n_era_a_sr_in_ml_train" not in payload):
            raise RuntimeError(f"BLINDING ABORT [{label}]: missing mandatory Era-A ML train SR count key!")
        if ("used_eraA_sr_in_optimization" not in payload) or (payload["used_eraA_sr_in_optimization"] is not False):
            raise RuntimeError(f"BLINDING ABORT [{label}]: missing or non-False 'used_eraA_sr_in_optimization'!")
    _walk_and_audit_nested(payload, label)


def _save_fig_atomic(fig: Any, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".s233.tmp" + out_path.suffix)
    fig.savefig(tmp, dpi=300)
    os.replace(tmp, out_path)
    return out_path


def write_tsv_atomic_s233(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".s233.tmp")

    def _clean(x: Any) -> str:
        return str(x).replace("\t", " ").replace("\r", " ").replace("\n", " ")

    lines = ["\t".join(_clean(h) for h in header)]
    for r in rows:
        lines.append("\t".join(_clean(x) for x in r))
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def _annotate_nan_bar(ax: Any, x_pos: float) -> None:
    ax.text(
        x_pos, 0.04, "NaN", ha="center", va="bottom",
        fontsize=7.0, color=OKABE_ITO["vermilion"], fontweight="bold",
        rotation=90, transform=ax.get_xaxis_transform(),
    )


# ---------------------------------------------------------------------------
# 2. Upstream Track 1 / Track 4 Schema Adapters
# ---------------------------------------------------------------------------

def _extract_align_4way_configs(align_4way_payload: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Accept BOTH flat `configs[cfg]['by_era'][era]` AND Track 1 `matrix[era][cfg]`."""
    cfgs = align_4way_payload.get("configs", align_4way_payload.get("methods"))
    if isinstance(cfgs, Mapping) and cfgs:
        return {str(k): dict(v) for k, v in cfgs.items() if isinstance(v, Mapping)}
    mat = align_4way_payload.get("matrix")
    if isinstance(mat, Mapping) and mat:
        out: dict[str, dict[str, Any]] = {}
        for ek, era_map in mat.items():
            if not isinstance(era_map, Mapping):
                continue
            for ck, rec in era_map.items():
                if not isinstance(rec, Mapping):
                    continue
                out.setdefault(str(ck), {"by_era": {}})["by_era"][str(ek)] = dict(rec)
        if out:
            return out
    raise KeyError("fig01: align_4way_payload missing mandatory 'configs' / 'methods' / 'matrix' mapping!")


def _extract_module24_2022_recovery(
    align_4way_payload: Mapping[str, Any],
    align_params_payload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Extract 2022 24-module recovery from `align_4way_payload` OR real Track-1
    `s233_ift_align_params.json` (`eb_fit["per_module"][*]["med_res_pre_um"/"med_res_post_um"]`,
    `eb_oof["oof_pre_um"/"oof_post_um"]`, `eb_fit["iqr68_pre_um"/"iqr68_post_um"]`).
    Never short-circuits on empty `[]` lists and NEVER fabricates `[0.0]*24`!
    """
    def _nonempty_equal(b_seq: Any, a_seq: Any) -> bool:
        return (
            isinstance(b_seq, Sequence) and not isinstance(b_seq, (str, bytes))
            and isinstance(a_seq, Sequence) and not isinstance(a_seq, (str, bytes))
            and len(b_seq) > 0 and len(b_seq) == len(a_seq)
        )

    m22 = align_4way_payload.get("module24_2022_recovery")
    if isinstance(m22, Mapping) and _nonempty_equal(m22.get("before_mod_du_um"), m22.get("after_mod_du_um")):
        return dict(m22)

    if isinstance(align_params_payload, Mapping):
        ef = align_params_payload.get("era_fits", align_params_payload.get("eras", {}))
        if isinstance(ef, Mapping):
            rec22 = ef.get("2022") or ef.get("2022_008294")
            if isinstance(rec22, Mapping):
                mod_eb = rec22.get("module_24_eb", {})
                if isinstance(mod_eb, Mapping):
                    if _nonempty_equal(mod_eb.get("before_mod_du_um"), mod_eb.get("after_mod_du_um")):
                        return dict(mod_eb)
                    eb_fit = mod_eb.get("eb_fit", {})
                    eb_oof = mod_eb.get("oof_2fold", mod_eb.get("eb_oof", {}))
                    iq_b = _get_first_float(eb_oof if isinstance(eb_oof, Mapping) else {}, ("oof_pre_um", "iqr68_before_um", "iqr68_oof_before_um"))
                    iq_a = _get_first_float(eb_oof if isinstance(eb_oof, Mapping) else {}, ("oof_post_um", "iqr68_after_um", "iqr68_oof_after_um"))
                    if not math.isfinite(iq_b) and isinstance(eb_fit, Mapping):
                        iq_b = _get_first_float(eb_fit, ("iqr68_pre_um", "iqr68_before_um"))
                    if not math.isfinite(iq_a) and isinstance(eb_fit, Mapping):
                        iq_a = _get_first_float(eb_fit, ("iqr68_post_um", "iqr68_after_um"))

                    # Canonical Track-1 schema: eb_fit["per_module"][*]["med_res_pre_um"/"med_res_post_um"]
                    if isinstance(eb_fit, Mapping) and eb_fit.get("per_module"):
                        pm = eb_fit["per_module"]
                        bef: list[float] = []
                        aft: list[float] = []
                        if isinstance(pm, Mapping):
                            keys_sorted = sorted(pm.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x))
                            for mk in keys_sorted:
                                item = pm[mk]
                                if isinstance(item, Mapping):
                                    bef.append(_get_first_float(item, ("med_res_pre_um", "pre_med_res_um", "before_um")))
                                    aft.append(_get_first_float(item, ("med_res_post_um", "post_med_res_um", "after_um")))
                        elif isinstance(pm, Sequence) and not isinstance(pm, (str, bytes)):
                            for item in pm:
                                if isinstance(item, Mapping):
                                    bef.append(_get_first_float(item, ("med_res_pre_um", "pre_med_res_um", "before_um")))
                                    aft.append(_get_first_float(item, ("med_res_post_um", "post_med_res_um", "after_um")))
                        if bef and len(bef) == len(aft):
                            return {
                                "before_mod_du_um": bef,
                                "after_mod_du_um": aft,
                                "iqr68_before_um": iq_b,
                                "iqr68_after_um": iq_a,
                            }

                    # Legacy fallback: eb_fit["mod_du_mm"] (NEVER fabricate 0.0 for missing after -> NaN!)
                    if isinstance(eb_fit, Mapping) and isinstance(eb_fit.get("mod_du_mm"), Mapping):
                        du_mm = eb_fit["mod_du_mm"]
                        bef = [1000.0 * _safe_float(du_mm.get(str(m))) for m in range(24)]
                        aft = [float("nan") for _ in range(24)]
                        if isinstance(eb_fit.get("post_mod_resid_mm"), Mapping):
                            aft = [1000.0 * _safe_float(eb_fit["post_mod_resid_mm"].get(str(m))) for m in range(24)]
                        elif isinstance(eb_oof, Mapping) and isinstance(eb_oof.get("resid_after_um"), Sequence) and len(eb_oof["resid_after_um"]) == 24:
                            aft = [_safe_float(x) for x in eb_oof["resid_after_um"]]
                        return {
                            "before_mod_du_um": bef,
                            "after_mod_du_um": aft,
                            "iqr68_before_um": iq_b,
                            "iqr68_after_um": iq_a,
                        }
    return {}


def _canonicalize_class5_dict(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Map Track-4 `Signal_Muon`/`EM_Conversion` OR `Signal_mu`/`EM_Conv` onto canonical `CLASS5_NAMES`."""
    out: dict[str, Any] = {}
    for canon, aliases in CLASS5_ALIASES.items():
        for al in aliases:
            if al in raw:
                out[canon] = raw[al]
                break
    for k, v in raw.items():
        if not any(k in als for als in CLASS5_ALIASES.values()):
            out[str(k)] = v
    return out


def _extract_ml_summary_views(
    ml_metrics_payload: Mapping[str, Any],
) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, Any]]:
    """
    Support BOTH flat (`m9a_xgb_roc_auc_by_class`, `treeshap_mean_abs`, `cross_g4_reliability`)
    AND Track 4 `s233_ml_ift_hit_discriminator.py`'s nested (`m9a_xgboost_ctx14`,
    `m9b_seedformer_ctx14`, `per_class[*]['roc_auc_ovr']`, `mean_abs_shap_signal_muon`,
    `reliability_bins_post`) schemas!
    """
    def _parse_roc(src_flat: Any, nested_key: str) -> dict[str, float]:
        if isinstance(src_flat, Mapping) and src_flat:
            return {k: _safe_float(v) for k, v in _canonicalize_class5_dict(src_flat).items()}
        blk = ml_metrics_payload.get(nested_key)
        if not isinstance(blk, Mapping):
            return {}
        mo = blk.get("metrics_oof", {})
        if not isinstance(mo, Mapping):
            return {}
        if isinstance(mo.get("per_class"), Mapping) and mo["per_class"]:
            pc = _canonicalize_class5_dict(mo["per_class"])
            return {
                k: _get_first_float(v, ("roc_auc_ovr", "roc_auc", "auc")) if isinstance(v, Mapping) else _safe_float(v)
                for k, v in pc.items()
            }
        if isinstance(mo.get("per_class_roc_auc"), Mapping) and mo["per_class_roc_auc"]:
            return {k: _safe_float(v) for k, v in _canonicalize_class5_dict(mo["per_class_roc_auc"]).items()}
        return {}

    roc_a = _parse_roc(ml_metrics_payload.get("m9a_xgb_roc_auc_by_class"), "m9a_xgboost_ctx14")
    roc_b = _parse_roc(ml_metrics_payload.get("m9b_seedformer_roc_auc_by_class"), "m9b_seedformer_ctx14")

    shap_map: dict[str, float] = {}
    raw_shap = ml_metrics_payload.get("treeshap_mean_abs")
    if isinstance(raw_shap, Mapping) and raw_shap:
        shap_map = {str(k): _safe_float(v) for k, v in raw_shap.items()}
    elif isinstance(ml_metrics_payload.get("m9a_xgboost_ctx14"), Mapping):
        rank_l = ml_metrics_payload["m9a_xgboost_ctx14"].get("treeshap_ranking", [])
        if isinstance(rank_l, Sequence) and not isinstance(rank_l, (str, bytes)):
            for item in rank_l:
                if isinstance(item, Mapping) and ("feature" in item):
                    shap_map[str(item["feature"])] = _get_first_float(
                        item, ("mean_abs_shap_signal_muon", "mean_abs_shap", "mean_abs", "importance")
                    )

    rel_out: dict[str, Any] = {}
    raw_rel = ml_metrics_payload.get("cross_g4_reliability")
    if isinstance(raw_rel, Mapping) and raw_rel:
        rel_out = dict(raw_rel)
    elif isinstance(ml_metrics_payload.get("m9b_seedformer_ctx14"), Mapping):
        g_cal = ml_metrics_payload["m9b_seedformer_ctx14"].get("guo_calibration", {})
        if isinstance(g_cal, Mapping):
            bc = g_cal.get("bin_conf")
            ba_u = g_cal.get("bin_acc_uncal", g_cal.get("bin_acc_pre"))
            ba_c = g_cal.get("bin_acc_cal", g_cal.get("bin_acc_post"))
            if (not bc or not ba_c) and isinstance(g_cal.get("reliability_bins_post"), Sequence):
                rb = [b for b in g_cal["reliability_bins_post"] if isinstance(b, Mapping)]
                bc = [_safe_float(b.get("mean_pred")) for b in rb]
                ba_c = [_safe_float(b.get("emp_pos")) for b in rb]
            rel_out = {
                "bin_conf": bc if bc is not None else [],
                "bin_acc_uncal": ba_u if ba_u is not None else [],
                "bin_acc_cal": ba_c if ba_c is not None else [],
                "ece_cal": _get_first_float(g_cal, ("ece_post_heldout", "ece_post_guo", "ece_cal")),
                "t_star": _get_first_float(g_cal, ("temperature_star", "t_star")),
            }
    return roc_a, roc_b, shap_map, rel_out


def _synthesize_hit_anatomy_from_ml(ml_metrics_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Synthesize Fig-02 5-class hit anatomy directly from Track 4 `s233_ml_hit_metrics.json`."""
    m9b = ml_metrics_payload.get("m9b_seedformer_ctx14", {})
    m9a = ml_metrics_payload.get("m9a_xgboost_ctx14", {})
    mo = m9b.get("metrics_oof", {}) if isinstance(m9b, Mapping) else {}
    if not (isinstance(mo, Mapping) and mo.get("per_class")) and isinstance(m9a, Mapping):
        mo = m9a.get("metrics_oof", {})
    classes_out: dict[str, dict[str, float]] = {}
    if isinstance(mo, Mapping) and isinstance(mo.get("per_class"), Mapping):
        pc = _canonicalize_class5_dict(mo["per_class"])
        tot_n = sum(max(0.0, _safe_float(v.get("n_pos"))) for v in pc.values() if isinstance(v, Mapping) and math.isfinite(_safe_float(v.get("n_pos"))))
        for c, rec in pc.items():
            if isinstance(rec, Mapping):
                np_c = _safe_float(rec.get("n_pos"))
                classes_out[c] = {
                    "frac_all_pct": (100.0 * np_c / tot_n) if (tot_n > 0.0 and math.isfinite(np_c)) else float("nan"),
                    "roc_auc_ovr": _get_first_float(rec, ("roc_auc_ovr", "roc_auc")),
                }
    roc_a, roc_b, shap_map, _ = _extract_ml_summary_views(ml_metrics_payload)
    disc: dict[str, dict[str, float]] = {}
    if "Signal_mu" in roc_a and math.isfinite(roc_a["Signal_mu"]):
        disc["M9a_XGBoost"] = {"auc": roc_a["Signal_mu"]}
    if "Signal_mu" in roc_b and math.isfinite(roc_b["Signal_mu"]):
        disc["M9b_SeedFormer"] = {"auc": roc_b["Signal_mu"]}
    return {
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "classes": classes_out,
        "discriminators": disc,
        "treeshap_preview": shap_map,
    }


def _synthesize_gsf_from_ablation(ablation10_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Synthesize Fig-03 GSF tail compression & charge ECE directly from Track 4 `s233_ablation_10method.json`."""
    models = ablation10_payload.get("models", {})
    q95_map: dict[str, dict[str, float]] = {}
    for mk, rec in (models.items() if isinstance(models, Mapping) else ()):
        if not isinstance(rec, Mapping):
            continue
        q95_map[str(mk)] = {
            "q95_all_pct": _get_first_float(rec, ("q95_abs_tail_tungsten_pct", "q95_abs_tail_sr_pct", "q95_all_pct")),
            "q95_gt2tev_pct": _get_first_float(rec, ("q95_abs_tail_tungsten_ge2tev_pct", "q95_gt2tev_pct")),
            "p_gsf_charge_ece": _safe_float(rec.get("p_gsf_charge_ece")),
        }
    return {
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "q95_by_model": q95_map,
    }


def _synthesize_gamma_scan(
    ml_metrics_payload: Mapping[str, Any],
    wp_payload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Synthesize Fig-05(1,1) gamma homotopy scan from `s233_frozen_working_point.json` & `s233_ml_hit_metrics.json`."""
    frozen_g = float("nan")
    if isinstance(wp_payload, Mapping):
        fwp = wp_payload.get("frozen_wp", wp_payload.get("wp", {}))
        if isinstance(fwp, Mapping):
            frozen_g = _get_first_float(fwp, ("ml_gamma", "gamma"))
        if not math.isfinite(frozen_g):
            frozen_g = _get_first_float(wp_payload, ("frozen_gamma", "ml_gamma"))

    # 1. Preferred Track-4 `s233_frozen_working_point.json`: `gamma_scan_points` (or `gamma_scan`)
    if isinstance(wp_payload, Mapping):
        raw_pts = wp_payload.get("gamma_scan_points", wp_payload.get("gamma_scan"))
        if isinstance(raw_pts, Sequence) and not isinstance(raw_pts, (str, bytes)) and len(raw_pts) > 0:
            return {
                "blinding_leaked_data_2526": 0,
                "data_2526_sr_rows": 0,
                "frozen_gamma": frozen_g,
                "scan_points": [dict(p) for p in raw_pts if isinstance(p, Mapping)],
            }

    # 2. Fallback: `ml_metrics_payload["gamma_scan"]["scan_points"]`
    gs = ml_metrics_payload.get("gamma_scan")
    if isinstance(gs, Mapping) and isinstance(gs.get("scan_points"), Sequence) and len(gs["scan_points"]) > 0:
        fg_m = _get_first_float(gs, ("frozen_gamma",))
        return {
            "blinding_leaked_data_2526": 0,
            "data_2526_sr_rows": 0,
            "frozen_gamma": fg_m if math.isfinite(fg_m) else frozen_g,
            "scan_points": list(gs["scan_points"]),
        }

    # 3. Fallback: `wp_payload["gamma_scan_gate2_audits"]`
    pts: list[dict[str, float]] = []
    if isinstance(wp_payload, Mapping) and isinstance(wp_payload.get("gamma_scan_gate2_audits"), Mapping):
        for gk, rec in wp_payload["gamma_scan_gate2_audits"].items():
            if not isinstance(rec, Mapping):
                continue
            pts.append({
                "gamma": _safe_float(gk),
                "eff_nc0_gt100_pct": _get_first_float(rec, ("eff_tungsten_nc0_gt100_pct", "eff_nc0_gt100_pct", "eff_all_pct")),
                "wrong_bc_nc0_gt100_pct": _get_first_float(rec, ("wrong_bc_tungsten_nc0_gt100_pct", "wrong_bc_nc0_gt100_pct")),
            })
    return {
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "frozen_gamma": frozen_g,
        "scan_points": pts,
    }


# ---------------------------------------------------------------------------
# 3. Ten Publication-Grade 300-dpi Figures (`fig01`–`fig10`)
# ---------------------------------------------------------------------------

def _get_primary_tz_and_err_mm(rec: Any) -> tuple[float, float]:
    """
    Resolve primary residual `tz_s` and its uncertainty [mm] matching Track-1 estimator consistency:
      - When `primary_slope_mode == "ty4_raw"`: strictly prefer `tz_s_mm` / `tz_s_ty4_mm` (and
        `err_tz_mm` / `err_tz_s_ty4_mm`) without falling back to `tz_s_eiv_mm` (never mix
        `ty3_eiv` `tz` with `ty4_raw` `(rx, ry)`!).
      - Otherwise: prefer `tz_s_mm` -> `tz_s_ty4_mm` -> `tz_s_eiv_mm` -> `dy_dty_mm` -> `dz_res_mm`.
    """
    if not isinstance(rec, Mapping):
        return (float("nan"), float("nan"))
    if str(rec.get("primary_slope_mode", "")).strip() == "ty4_raw":
        tz_val = _get_first_float(rec, ("tz_s_mm", "tz_s_ty4_mm"))
        err_val = _safe_nonneg_err(_get_first_float(rec, ("err_tz_mm", "err_tz_s_ty4_mm")))
        return (tz_val, err_val)
    tz_val = _get_first_float(rec, ("tz_s_mm", "tz_s_ty4_mm", "tz_s_eiv_mm", "dy_dty_mm", "dz_res_mm"))
    err_val = _safe_nonneg_err(_get_first_float(rec, ("err_tz_mm", "err_tz_s_ty4_mm", "err_tz_s_eiv_mm")))
    return (tz_val, err_val)


def plot_fig01_align_4way_cleanalign(
    align_4way_payload: Mapping[str, Any],
    out_path: Path,
    *,
    align_params_payload: Mapping[str, Any] | None = None,
) -> Path:
    """
    Fig 01 (2x2): 4-Way End-to-End 92edaf0d Alignment Benchmark (Official, literal Oscar,
    S232, S233) on CleanAlignment (008294/011705/016661) with Gate B3/B4 yerr bars + 2022
    24-module Empirical-Bayes recovery.
    """
    _assert_payload_safe(align_4way_payload, "fig01:align_4way", require_sr_rows_key=True, require_zero_align_sr=True)
    if align_params_payload is not None:
        _assert_payload_safe(align_params_payload, "fig01:align_params", require_sr_rows_key=True, require_zero_align_sr=True)
    cfgs = _extract_align_4way_configs(align_4way_payload)

    plt = _configure_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.5), constrained_layout=True)
    try:
        ax00, ax01 = axes[0, 0], axes[0, 1]
        ax10, ax11 = axes[1, 0], axes[1, 1]
        ckeys = list(cfgs.keys())
        palette = [OKABE_ITO["gray"], OKABE_ITO["orange"], OKABE_ITO["sky"], OKABE_ITO["blue"]]

        era_set: list[str] = []
        for ck in ckeys:
            eb = cfgs[ck].get("by_era", cfgs[ck])
            if isinstance(eb, Mapping):
                for ek in eb:
                    if isinstance(eb[ek], Mapping) and ek not in era_set:
                        era_set.append(ek)
        if not era_set:
            raise ValueError("fig01: no per-era alignment entries found in align_4way_payload!")

        xe = np.arange(len(era_set), dtype=np.float64)
        bw = 0.78 / max(len(ckeys), 1)
        any_finite_tz = False

        # (0,0) tz_s [mm] with yerr (prefers unbiased primary `tz_s_mm` / `tz_s_ty4_mm` before `tz_s_eiv_mm`!)
        ax00.axhspan(-2.0, 2.0, color=OKABE_ITO["green"], alpha=0.14, label=r"$\pm 2\ \mathrm{mm}$ Gate B3")
        ax00.axhline(0.0, color=OKABE_ITO["black"], lw=0.9, ls="--")
        for ci, ck in enumerate(ckeys):
            eb = cfgs[ck].get("by_era", cfgs[ck])
            tz_pairs = [
                _get_primary_tz_and_err_mm(eb.get(ek, {})) if isinstance(eb, Mapping) else (float("nan"), float("nan"))
                for ek in era_set
            ]
            vals = np.array([p[0] for p in tz_pairs], dtype=np.float64)
            errs = np.array([p[1] for p in tz_pairs], dtype=np.float64)
            f = np.isfinite(vals)
            offs = (ci - 0.5 * (len(ckeys) - 1)) * bw
            if np.any(f):
                any_finite_tz = True
                f_e = f & np.isfinite(errs)
                f_ne = f & (~np.isfinite(errs))
                lbl_used = False
                if np.any(f_e):
                    ax00.bar(
                        xe[f_e] + offs, vals[f_e], yerr=errs[f_e], width=bw * 0.90,
                        color=palette[ci % len(palette)], edgecolor=OKABE_ITO["black"], lw=0.5, capsize=2.5, label=ck,
                    )
                    lbl_used = True
                if np.any(f_ne):
                    ax00.bar(
                        xe[f_ne] + offs, vals[f_ne], width=bw * 0.90,
                        color=palette[ci % len(palette)], edgecolor=OKABE_ITO["black"], lw=0.5,
                        label=None if lbl_used else ck,
                    )
            for idx_e in np.flatnonzero(~f):
                _annotate_nan_bar(ax00, xe[idx_e] + offs)
        if not any_finite_tz:
            raise ValueError("fig01: all tz_s_eiv_mm / tz_s_mm values are non-finite!")
        ax00.set_xticks(xe)
        ax00.set_xticklabels([e.replace("_", "\n") for e in era_set])
        ax00.set_ylabel(r"Residual $\Delta z_0\ [\mathrm{mm}]$")
        ax00.set_title(r"4-Way 92edaf0d $\Delta z_0$ on CleanAlignment ($N_{\mathrm{SR}} = 0$)")
        ax00.legend(frameon=True, loc="best", ncol=2)

        # (0,1) dqop/dty4 [GeV^-1/rad] with yerr
        ax01.axhspan(-0.005, 0.005, color=OKABE_ITO["green"], alpha=0.14, label=r"$\pm 0.005$ Gate B3")
        ax01.axhline(0.0, color=OKABE_ITO["black"], lw=0.9, ls="--")
        for ci, ck in enumerate(ckeys):
            eb = cfgs[ck].get("by_era", cfgs[ck])
            vals = np.array([
                _get_first_float(eb.get(ek, {}), ("dqop_dty4_p100_gev_inv_rad", "dqop_dty4_gev_inv_per_rad", "dqop_dty_gev_inv_per_rad"))
                if isinstance(eb, Mapping) else float("nan")
                for ek in era_set
            ], dtype=np.float64)
            errs = np.array([
                _safe_nonneg_err(eb.get(ek, {}).get("err_dqop_dty4_p100", eb.get(ek, {}).get("dqop_dty_err")))
                if isinstance(eb, Mapping) and isinstance(eb.get(ek), Mapping) else float("nan")
                for ek in era_set
            ], dtype=np.float64)
            f = np.isfinite(vals)
            offs = (ci - 0.5 * (len(ckeys) - 1)) * bw
            if np.any(f):
                f_e = f & np.isfinite(errs)
                f_ne = f & (~np.isfinite(errs))
                lbl_used = False
                if np.any(f_e):
                    ax01.bar(
                        xe[f_e] + offs, vals[f_e], yerr=errs[f_e], width=bw * 0.90,
                        color=palette[ci % len(palette)], edgecolor=OKABE_ITO["black"], lw=0.5, capsize=2.5, label=ck,
                    )
                    lbl_used = True
                if np.any(f_ne):
                    ax01.bar(
                        xe[f_ne] + offs, vals[f_ne], width=bw * 0.90,
                        color=palette[ci % len(palette)], edgecolor=OKABE_ITO["black"], lw=0.5,
                        label=None if lbl_used else ck,
                    )
            for idx_e in np.flatnonzero(~f):
                _annotate_nan_bar(ax01, xe[idx_e] + offs)
        ax01.set_xticks(xe)
        ax01.set_xticklabels([e.replace("_", "\n") for e in era_set])
        ax01.set_ylabel(r"$\mathrm{d}(q/p)/\mathrm{d}t_{y4}\ [\mathrm{GeV}^{-1}/\mathrm{rad}]$")
        ax01.set_title(r"High-$p$ Curvature Bias vs $t_{y4}$ ($p \geq 100\ \mathrm{GeV}$)")
        ax01.legend(frameon=True, loc="best", ncol=2)

        # (1,0) Wide-angle iqr68 [um]
        for ci, ck in enumerate(ckeys):
            eb = cfgs[ck].get("by_era", cfgs[ck])
            vals = np.array([
                _get_first_float(eb.get(ek, {}), ("iqr68_wide_um", "wide_iqr68_um", "iqr68_all_um", "iqr68_um"))
                if isinstance(eb, Mapping) else float("nan")
                for ek in era_set
            ], dtype=np.float64)
            f = np.isfinite(vals)
            offs = (ci - 0.5 * (len(ckeys) - 1)) * bw
            if np.any(f):
                ax10.bar(xe[f] + offs, vals[f], width=bw * 0.90, color=palette[ci % len(palette)], edgecolor=OKABE_ITO["black"], lw=0.5, label=ck)
            for idx_e in np.flatnonzero(~f):
                _annotate_nan_bar(ax10, xe[idx_e] + offs)
        ax10.axhline(145.0, color=OKABE_ITO["vermilion"], ls="--", lw=1.2, label=r"$145\ \mu\mathrm{m}$ Gate B4")
        ax10.set_xticks(xe)
        ax10.set_xticklabels([e.replace("_", "\n") for e in era_set])
        ax10.set_ylabel(r"Wide-Angle $|t_y| \geq 5\ \mathrm{mrad}$ $\mathrm{IQR}_{68}\ [\mu\mathrm{m}]$")
        ax10.set_title("4-Way Wide-Angle Residual Width")
        ax10.legend(frameon=True, loc="best", ncol=2)

        # (1,1) 2022 24-module Empirical-Bayes recovery OR explicit 2022 era summary
        mod22 = _extract_module24_2022_recovery(align_4way_payload, align_params_payload)
        bef_raw = mod22.get("before_mod_du_um") if mod22 else None
        aft_raw = mod22.get("after_mod_du_um") if mod22 else None
        has_mod22 = (
            isinstance(bef_raw, Sequence) and not isinstance(bef_raw, (str, bytes))
            and isinstance(aft_raw, Sequence) and not isinstance(aft_raw, (str, bytes))
            and len(bef_raw) > 0 and len(bef_raw) == len(aft_raw)
        )
        if has_mod22:
            bef = np.asarray(bef_raw, dtype=np.float64)
            aft = np.asarray(aft_raw, dtype=np.float64)
            fb, fa = np.isfinite(bef), np.isfinite(aft)
            has_mod22 = bool(np.any(fb) or np.any(fa))
        if has_mod22:
            xm = np.arange(len(bef), dtype=np.float64)
            ax11.axhline(0.0, color=OKABE_ITO["black"], lw=0.9, ls="--")
            if np.any(fb):
                ax11.plot(xm[fb], bef[fb], "s-", color=OKABE_ITO["vermilion"], lw=1.3, ms=4.5, label="Before (FASER-04 / S232)")
            if np.any(fa):
                ax11.plot(xm[fa], aft[fa], "o-", color=OKABE_ITO["blue"], lw=1.5, ms=4.8, label="After (S233 24-Module EB)")
            ax11.set_xlabel("IFT Module Index (0..23)")
            ax11.set_ylabel(r"Module Residual $\Delta u_m\ [\mu\mathrm{m}]$")
            iq_b = _safe_float(mod22.get("iqr68_before_um"))
            iq_a = _safe_float(mod22.get("iqr68_after_um"))
            ax11.set_title(rf"2022 (008294) 24-Mod Recovery ($\mathrm{{IQR}}_{{68}}: {_fmt(iq_b, 4)} \to {_fmt(iq_a, 4)}\ \mu\mathrm{{m}}$)")
            ax11.legend(frameon=True, loc="best")
        else:
            era22 = next((e for e in era_set if "2022" in e or "008294" in e), era_set[0])
            xc = np.arange(len(ckeys), dtype=np.float64)
            iq22 = np.array([
                _get_first_float(
                    (cfgs[ck].get("by_era", cfgs[ck]).get(era22, {}) if isinstance(cfgs[ck].get("by_era", cfgs[ck]), Mapping) else {}),
                    ("iqr68_all_um", "iqr68_um", "iqr68_wide_um", "wide_iqr68_um"),
                )
                for ck in ckeys
            ], dtype=np.float64)
            f22 = np.isfinite(iq22)
            if np.any(f22):
                ax11.bar(xc[f22], iq22[f22], color=[palette[i % len(palette)] for i in np.flatnonzero(f22)], edgecolor=OKABE_ITO["black"], lw=0.6)
            for idx_c in np.flatnonzero(~f22):
                _annotate_nan_bar(ax11, xc[idx_c])
            ax11.axhline(145.0, color=OKABE_ITO["vermilion"], ls="--", lw=1.2, label=r"$145\ \mu\mathrm{m}$ Gate B4")
            ax11.set_xticks(xc)
            ax11.set_xticklabels(ckeys)
            ax11.set_ylabel(r"$\mathrm{IQR}_{68}\ [\mu\mathrm{m}]$")
            ax11.set_title(f"Era {era22} Residual Collapse")
            ax11.legend(frameon=True, loc="best")

        _save_fig_atomic(fig, out_path)
    finally:
        plt.close(fig)
    return out_path


def plot_fig02_ift_hit_5class_anatomy(
    hit_anatomy_payload: Mapping[str, Any],
    out_path: Path,
) -> Path:
    """
    Fig 02 (1x2): 5-Class IFT Cluster Truth Anatomy & Physics Feature Separation Power
    (dynamically formatted AUC, ZERO Gate-A2-violating fallback keys!).
    """
    _assert_payload_safe(hit_anatomy_payload, "fig02:hit_anatomy")
    raw_classes = _require_key(hit_anatomy_payload, "classes", "fig02:hit_anatomy")
    if not isinstance(raw_classes, Mapping) or not raw_classes:
        raise ValueError("fig02: hit_anatomy_payload['classes'] must be non-empty!")
    classes = _canonicalize_class5_dict(raw_classes)

    plt = _configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7), constrained_layout=True)
    try:
        ckeys = [c for c in CLASS5_NAMES if c in classes] + [c for c in classes if c not in CLASS5_NAMES]
        xc = np.arange(len(ckeys), dtype=np.float64)
        frac_all = np.array([_get_first_float(classes[c], ("frac_all_pct", "fraction_pct")) for c in ckeys], dtype=np.float64)
        frac_hi = np.array([_get_first_float(classes[c], ("frac_nc0_gt100_pct",)) for c in ckeys], dtype=np.float64)
        fa, fh = np.isfinite(frac_all), np.isfinite(frac_hi)
        if not np.any(fa):
            raise ValueError("fig02: all frac_all_pct values are non-finite!")

        ax1.bar(xc[fa] - 0.18, frac_all[fa], width=0.34, color=OKABE_ITO["blue"], edgecolor=OKABE_ITO["black"], lw=0.6, label="Inclusive IFT Corridor")
        if np.any(fh):
            ax1.bar(xc[fh] + 0.18, frac_hi[fh], width=0.34, color=OKABE_ITO["orange"], alpha=0.85, edgecolor=OKABE_ITO["black"], lw=0.6, label=r"Heavy Shower ($n_{\mathrm{cl0}} > 100$)")
        for i in range(len(ckeys)):
            if not fa[i]:
                _annotate_nan_bar(ax1, xc[i] - 0.18)
        ax1.set_xticks(xc)
        ax1.set_xticklabels([CLASS5_DISPLAY.get(c, c.replace("_", " ")) for c in ckeys], rotation=20, ha="right")
        ax1.set_ylabel(r"Cluster Composition $[\%]$")
        ax1.set_title("5-Class SCT_SDO_Map IFT Hit Truth Anatomy")
        ax1.legend(frameon=True, loc="upper right")

        disc = hit_anatomy_payload.get("discriminators", {})
        if isinstance(disc, Mapping) and disc:
            dkeys = list(disc.keys())
            xd = np.arange(len(dkeys), dtype=np.float64)
            aucs = np.array([_get_first_float(disc[k], ("auc", "roc_auc")) for k in dkeys], dtype=np.float64)
            fd = np.isfinite(aucs)
            cols = [OKABE_ITO["green"] if v >= 0.85 else OKABE_ITO["sky"] for v in aucs[fd]]
            ax2.barh(xd[fd], aucs[fd], color=cols, edgecolor=OKABE_ITO["black"], lw=0.6)
            ax2.axvline(0.5, color=OKABE_ITO["black"], ls="--", lw=0.9)
            ax2.set_yticks(xd)
            ax2.set_yticklabels([k.replace("_", " ") for k in dkeys])
            ax2.set_xlim(0.45, 1.03)
            ax2.set_xlabel(r"Single-Cluster Signal $\mu$ vs Background ROC-AUC")
            dty_auc = _get_first_float(disc.get("trklt_dty_pull", {}), ("auc", "roc_auc"))
            if math.isfinite(dty_auc):
                ax2.set_title(rf"Physics Feature Separation ($|\Delta t_y|$ $\mathrm{{AUC}} = {dty_auc:.3f}$)")
            else:
                ax2.set_title("Physics & ML Hit Separation ROC-AUC")
        else:
            w3_pct = np.array([_get_first_float(classes[c], ("frac_w_ge3_pct", "cl_width", "roc_auc_ovr")) for c in ckeys], dtype=np.float64)
            fw = np.isfinite(w3_pct)
            if np.any(fw):
                ax2.bar(xc[fw], w3_pct[fw], color=OKABE_ITO["vermilion"], edgecolor=OKABE_ITO["black"], lw=0.6)
            for i in np.flatnonzero(~fw):
                _annotate_nan_bar(ax2, xc[i])
            ax2.set_xticks(xc)
            ax2.set_xticklabels([CLASS5_DISPLAY.get(c, c) for c in ckeys], rotation=20, ha="right")
            ax2.set_ylabel(r"Wide Clusters $w \geq 3\ [\%]$ / Metric")
            ax2.set_title("Cluster Topology by Hit Class")

        _save_fig_atomic(fig, out_path)
    finally:
        plt.close(fig)
    return out_path


def plot_fig03_gsf_moliere_pb_kink(
    gsf_payload: Mapping[str, Any],
    out_path: Path,
) -> Path:
    """
    Fig 03 (1x2): Geant4 MuonGun 17.82 X0 Pb Moliere Kink Tail vs 3-Comp GSF Fit (or q95 tail
    compression) + Non-Gaussian P_GSF(q) Calibration (auto-ranged [0,1] vs [0.5,1]).
    """
    _assert_payload_safe(gsf_payload, "fig03:gsf")
    plt = _configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.7), constrained_layout=True)
    try:
        z_grid = np.asarray(gsf_payload.get("z_pb_centers", []), dtype=np.float64)
        g4_pdf = np.asarray(gsf_payload.get("geant4_pdf", []), dtype=np.float64)
        gsf_pdf = np.asarray(gsf_payload.get("gsf3_pdf", []), dtype=np.float64)
        gauss_pdf = np.asarray(gsf_payload.get("gauss1_pdf", []), dtype=np.float64)

        if z_grid.size > 0 and g4_pdf.size == z_grid.size:
            f1 = np.isfinite(z_grid) & np.isfinite(g4_pdf) & (g4_pdf > 0.0)
            ax1.semilogy(z_grid[f1], g4_pdf[f1], "ko", ms=4.0, label=r"Geant4 MuonGun ($17.82\ X_0$ Pb)")
            if gsf_pdf.size == z_grid.size:
                fg = np.isfinite(gsf_pdf) & (gsf_pdf > 0.0)
                ax1.semilogy(z_grid[fg], gsf_pdf[fg], "-", color=OKABE_ITO["blue"], lw=2.0, label=r"3-Comp Moliere GSF ($\mathrm{M8a}$)")
            if gauss_pdf.size == z_grid.size:
                f0 = np.isfinite(gauss_pdf) & (gauss_pdf > 0.0)
                ax1.semilogy(z_grid[f0], gauss_pdf[f0], "--", color=OKABE_ITO["vermilion"], lw=1.5, label=r"Single-Gaussian Highland ($\mathrm{M7}$)")
            ax1.set_xlabel(r"$|z_{\mathrm{Pb}}| = |\Delta t_y| / \sigma_{\mathrm{Highland}}(p)$")
            ax1.set_ylabel("Probability Density")
            ax1.set_title(r"$100\ \mathrm{mm}$ Pb Moliere Tail vs 3-Comp GSF")
            ax1.legend(frameon=True, loc="upper right")
        elif isinstance(gsf_payload.get("quantiles_z_pb"), Mapping) and gsf_payload["quantiles_z_pb"]:
            qmap = gsf_payload["quantiles_z_pb"]
            qkeys = list(qmap.keys())
            xq = np.arange(len(qkeys), dtype=np.float64)
            qv = np.array([_safe_float(qmap[k]) for k in qkeys], dtype=np.float64)
            fq = np.isfinite(qv)
            if np.any(fq):
                ax1.bar(xq[fq], qv[fq], color=OKABE_ITO["blue"], edgecolor=OKABE_ITO["black"], lw=0.6)
            for i in np.flatnonzero(~fq):
                _annotate_nan_bar(ax1, xq[i])
            ax1.set_xticks(xq); ax1.set_xticklabels(qkeys)
            ax1.set_ylabel(r"$|z_{\mathrm{Pb}}|$ Quantile")
            ax1.set_title(r"$17.82\ X_0$ Pb Kink Tail Quantiles")
        elif isinstance(gsf_payload.get("q95_by_model"), Mapping) and gsf_payload["q95_by_model"]:
            q95_map = gsf_payload["q95_by_model"]
            mk = list(q95_map.keys())
            xm = np.arange(len(mk), dtype=np.float64)
            v_all = np.array([_get_first_float(q95_map[k], ("q95_all_pct",)) for k in mk], dtype=np.float64)
            v_2t = np.array([_get_first_float(q95_map[k], ("q95_gt2tev_pct",)) for k in mk], dtype=np.float64)
            fa_q, f2_q = np.isfinite(v_all), np.isfinite(v_2t)
            if np.any(fa_q):
                ax1.bar(xm[fa_q] - 0.18, v_all[fa_q], width=0.34, color=OKABE_ITO["blue"], label=r"$q_{95}$ All")
            if np.any(f2_q):
                ax1.bar(xm[f2_q] + 0.18, v_2t[f2_q], width=0.34, color=OKABE_ITO["orange"], label=r"$q_{95}$ ($>2\ \mathrm{TeV}$)")
            for i in range(len(mk)):
                if not fa_q[i]:
                    _annotate_nan_bar(ax1, xm[i] - 0.18)
                if not f2_q[i]:
                    _annotate_nan_bar(ax1, xm[i] + 0.18)
            ax1.set_xticks(xm); ax1.set_xticklabels(mk, rotation=26, ha="right")
            ax1.set_ylabel(r"$q_{95}(|\Delta\kappa/\kappa|)\ [\%]$")
            ax1.set_title(r"Moliere GSF Tail Compression ($\mathrm{M7} \to \mathrm{M9}$)")
            ax1.legend(frameon=True, loc="upper right")
        else:
            ax1.text(0.5, 0.5, "GSF Pb Kink Profile Unmeasured", ha="center", va="center", transform=ax1.transAxes)
            ax1.set_title(r"$17.82\ X_0$ Pb Moliere GSF Profile")

        cal = gsf_payload.get("p_gsf_calibration", {})
        if isinstance(cal, Mapping) and ("bin_conf" in cal) and ("bin_acc" in cal):
            bc = np.asarray(cal["bin_conf"], dtype=np.float64)
            ba = np.asarray(cal["bin_acc"], dtype=np.float64)
            fc = np.isfinite(bc) & np.isfinite(ba)
            ece = _safe_float(cal.get("ece"))
            lo_x = 0.0 if (np.any(fc) and float(np.min(bc[fc])) < 0.48) else 0.48
            ax2.plot([lo_x, 1.0], [lo_x, 1.0], "--", color=OKABE_ITO["black"], lw=1.0, label="Ideal Calibration")
            if np.any(fc):
                ax2.plot(bc[fc], ba[fc], "o-", color=OKABE_ITO["green"], lw=1.8, ms=6.0, label=rf"$P_{{\mathrm{{GSF}}}}(q = \hat{{q}})$ ($\mathrm{{ECE}} = {_fmt(ece, 3)}$)")
            ax2.set_xlim(lo_x - 0.02, 1.02)
            ax2.set_ylim(lo_x - 0.02, 1.02)
            ax2.set_xlabel(r"Predicted $P_{\mathrm{GSF}}(q)$")
            ax2.set_ylabel("Empirical True-Charge Accuracy")
            ax2.set_title(r"Non-Gaussian $P_{\mathrm{GSF}}(q)$ Reliability ($>1\ \mathrm{TeV}$)")
            ax2.legend(frameon=True, loc="lower right")
        elif isinstance(gsf_payload.get("q95_by_model"), Mapping) and gsf_payload["q95_by_model"]:
            q95_map = gsf_payload["q95_by_model"]
            mk = list(q95_map.keys())
            xm = np.arange(len(mk), dtype=np.float64)
            eces = np.array([_safe_float(q95_map[k].get("p_gsf_charge_ece")) for k in mk], dtype=np.float64)
            fe = np.isfinite(eces)
            if np.any(fe):
                ax2.bar(xm[fe], eces[fe], color=OKABE_ITO["green"], edgecolor=OKABE_ITO["black"], lw=0.6, label=r"$P_{\mathrm{GSF}}(q)$ ECE")
                ax2.axhline(0.015, color=OKABE_ITO["vermilion"], ls="--", lw=1.2, label=r"$\mathrm{ECE} < 0.015$ Gate D4")
                ax2.legend(frameon=True, loc="upper right")
            for i in np.flatnonzero(~fe):
                _annotate_nan_bar(ax2, xm[i])
            ax2.set_xticks(xm); ax2.set_xticklabels(mk, rotation=26, ha="right")
            ax2.set_ylabel("Charge-Sign Calibration ECE")
            ax2.set_title(r"$P_{\mathrm{GSF}}(q)$ Expected Calibration Error")
        else:
            ax2.text(0.5, 0.5, r"$P_{\mathrm{GSF}}(q)$ Calibration Unmeasured", ha="center", va="center", transform=ax2.transAxes)
            ax2.set_title(r"Non-Gaussian $P_{\mathrm{GSF}}(q)$ Calibration")

        _save_fig_atomic(fig, out_path)
    finally:
        plt.close(fig)
    return out_path


def plot_fig04_ablation_ladder_m7_to_m9(
    ablation_payload: Mapping[str, Any],
    out_path: Path,
) -> Path:
    """
    Fig 04 (2x2): 10-Method Ablation Ladder supporting Track 4's EXACT keys
    (`eff_tungsten_nc0_gt100_pct`, `wrong_bc_tungsten_nc0_gt100_pct`,
    `q95_abs_tail_tungsten_ge2tev_pct`, `p_misid_ge1tev_nominal_pct`,
    `p_misid_ge1tev_primary_mu_flip_pct`) plus flat aliases!
    """
    _assert_payload_safe(ablation_payload, "fig04:ablation10", require_sr_rows_key=True)
    models = _require_key(ablation_payload, "models", "fig04:ablation10")
    if not isinstance(models, Mapping) or not models:
        raise ValueError("fig04: ablation_payload['models'] must be non-empty!")

    plt = _configure_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.4), constrained_layout=True)
    try:
        mkeys = list(models.keys())
        xm = np.arange(len(mkeys), dtype=np.float64)
        eff100 = np.array([
            _get_first_float(models[m], ("eff_tungsten_nc0_gt100_pct", "eff_nc0_gt100_pct", "eff_sr_pct", "eff_all_pct"))
            for m in mkeys
        ], dtype=np.float64)
        wbc100 = np.array([
            _get_first_float(models[m], ("wrong_bc_tungsten_nc0_gt100_pct", "wrong_bc_nc0_gt100_pct"))
            for m in mkeys
        ], dtype=np.float64)
        q95_2t = np.array([
            _get_first_float(models[m], ("q95_abs_tail_tungsten_ge2tev_pct", "q95_gt2tev_pct", "q95_abs_tail_sr_pct", "sigma_dkappa_pct"))
            for m in mkeys
        ], dtype=np.float64)
        pmis_tot = np.array([
            _get_first_float(models[m], ("p_misid_ge1tev_nominal_pct", "p_misid_gt1tev_pct"))
            for m in mkeys
        ], dtype=np.float64)
        pmis_mu = np.array([
            _get_first_float(models[m], ("p_misid_ge1tev_primary_mu_flip_pct", "primary_mu_misid_gt1tev_pct"))
            for m in mkeys
        ], dtype=np.float64)

        if not np.any(np.isfinite(eff100)):
            raise ValueError("fig04: no finite efficiency values in ablation_payload['models']!")

        ax = axes[0, 0]
        f = np.isfinite(eff100)
        ax.plot(xm[f], eff100[f], "o-", color=OKABE_ITO["blue"], lw=1.8, ms=6.0, label=r"Tungsten $n_{\mathrm{cl0}} > 100$ Eff")
        ax.axhline(91.0, color=OKABE_ITO["green"], ls="--", lw=1.2, label=r"$91.0\%$ Gate D4")
        ax.set_xticks(xm); ax.set_xticklabels(mkeys, rotation=32, ha="right")
        ax.set_ylabel(r"Efficiency $[\%]$")
        ax.set_title(r"Heavy-Shower Recovery ($n_{\mathrm{cl0}} > 100$)")
        ax.legend(frameon=True, loc="lower right")

        ax = axes[0, 1]
        f = np.isfinite(wbc100)
        if np.any(f):
            cols = [OKABE_ITO["green"] if v < 0.75 else OKABE_ITO["orange"] for v in wbc100[f]]
            ax.bar(xm[f], wbc100[f], color=cols, edgecolor=OKABE_ITO["black"], lw=0.6)
        for i in np.flatnonzero(~f):
            _annotate_nan_bar(ax, xm[i])
        ax.axhline(0.75, color=OKABE_ITO["vermilion"], ls="--", lw=1.2, label=r"$0.75\%$ Gate D4")
        ax.set_xticks(xm); ax.set_xticklabels(mkeys, rotation=32, ha="right")
        ax.set_ylabel(r"Wrong-Barcode Rate $[\%]$")
        ax.set_title(r"Heavy-Shower Wrong-BC Suppression ($n_{\mathrm{cl0}} > 100$)")
        ax.legend(frameon=True, loc="upper right")

        ax = axes[1, 0]
        f = np.isfinite(q95_2t)
        if np.any(f):
            ax.plot(xm[f], q95_2t[f], "s-", color=OKABE_ITO["purple"], lw=1.8, ms=6.0, label=r"True-$\mu$ $q_{95}(>2\ \mathrm{TeV})$")
        ax.axhline(18.0, color=OKABE_ITO["green"], ls="--", lw=1.2, label=r"$18.0\%$ Gate D4")
        ax.set_xticks(xm); ax.set_xticklabels(mkeys, rotation=32, ha="right")
        ax.set_ylabel(r"$q_{95}(|\Delta\kappa/\kappa|)\ [\%]$")
        ax.set_title(r"Multi-TeV Tail Resolution Compression ($>2\ \mathrm{TeV}$)")
        ax.legend(frameon=True, loc="upper right")

        ax = axes[1, 1]
        ft, fm = np.isfinite(pmis_tot), np.isfinite(pmis_mu)
        if np.any(ft):
            ax.bar(xm[ft] - 0.18, pmis_tot[ft], width=0.34, color=OKABE_ITO["orange"], edgecolor=OKABE_ITO["black"], lw=0.5, label=r"Nominal $P_{\mathrm{misID}}(>1\ \mathrm{TeV})$")
        if np.any(fm):
            ax.bar(xm[fm] + 0.18, pmis_mu[fm], width=0.34, color=OKABE_ITO["blue"], edgecolor=OKABE_ITO["black"], lw=0.5, label=r"True-$\mu$ Recon Flip")
        for i in range(len(mkeys)):
            if not ft[i]:
                _annotate_nan_bar(ax, xm[i] - 0.18)
            if not fm[i]:
                _annotate_nan_bar(ax, xm[i] + 0.18)
        ax.set_xticks(xm); ax.set_xticklabels(mkeys, rotation=32, ha="right")
        ax.set_ylabel(r"Charge Mis-ID $[\%]$")
        ax.set_title(r"$>1\ \mathrm{TeV}$ Charge Mis-ID: Primary $\mu$ vs Nominal")
        ax.legend(frameon=True, loc="upper right")

        _save_fig_atomic(fig, out_path)
    finally:
        plt.close(fig)
    return out_path


def plot_fig05_ml_roc_shap_and_gamma(
    ml_metrics_payload: Mapping[str, Any],
    gamma_scan_payload: Mapping[str, Any],
    out_path: Path,
) -> Path:
    """
    Fig 05 (2x2): 5-Class ROC-AUC (`M9a XGBoost 2.1.3` vs `M9b IFT-SeedFormer`), Native
    TreeSHAP, Cross-G4 Guo Reliability, & sorted `gamma in [0, 1]` Homotopy Scan.
    """
    _assert_payload_safe(ml_metrics_payload, "fig05:ml_metrics", require_sr_rows_key=True, require_ml_no_era_a_sr=True)
    _assert_payload_safe(gamma_scan_payload, "fig05:gamma_scan")

    plt = _configure_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.4), constrained_layout=True)
    try:
        roc_m9a, roc_m9b, shap_map, rel = _extract_ml_summary_views(ml_metrics_payload)

        # (0,0) 5-class ROC-AUC
        ax = axes[0, 0]
        ckeys = [c for c in CLASS5_NAMES if (c in roc_m9a or c in roc_m9b)]
        if not ckeys:
            ckeys = sorted(set(roc_m9a.keys()) | set(roc_m9b.keys()))
        if ckeys:
            xc = np.arange(len(ckeys), dtype=np.float64)
            va = np.array([_safe_float(roc_m9a.get(c)) for c in ckeys], dtype=np.float64)
            vb = np.array([_safe_float(roc_m9b.get(c)) for c in ckeys], dtype=np.float64)
            fa, fb = np.isfinite(va), np.isfinite(vb)
            if np.any(fa):
                ax.bar(xc[fa] - 0.18, va[fa], width=0.34, color=OKABE_ITO["sky"], edgecolor=OKABE_ITO["black"], lw=0.5, label=r"$\mathrm{M9a}$ XGBoost 2.1.3")
            if np.any(fb):
                ax.bar(xc[fb] + 0.18, vb[fb], width=0.34, color=OKABE_ITO["blue"], edgecolor=OKABE_ITO["black"], lw=0.5, label=r"$\mathrm{M9b}$ IFT-SeedFormer")
            for i in range(len(ckeys)):
                if not fa[i]:
                    _annotate_nan_bar(ax, xc[i] - 0.18)
                if not fb[i]:
                    _annotate_nan_bar(ax, xc[i] + 0.18)
            ax.set_xticks(xc); ax.set_xticklabels([CLASS5_DISPLAY.get(c, c) for c in ckeys], rotation=20, ha="right")
            ax.set_ylim(0.5, 1.03)
            ax.legend(frameon=True, loc="lower right")
        else:
            ax.text(0.5, 0.5, "5-Class ROC-AUC Unmeasured", ha="center", va="center", transform=ax.transAxes)
        ax.set_ylabel("OOF One-vs-Rest ROC-AUC")
        ax.set_title("5-Class OOF Hit Classification (2-Fold uid64 & 1)")

        # (0,1) Native TreeSHAP
        ax = axes[0, 1]
        if isinstance(shap_map, Mapping) and shap_map:
            items = sorted(
                [(str(k), _safe_float(v)) for k, v in shap_map.items() if math.isfinite(_safe_float(v))],
                key=lambda kv: kv[1],
                reverse=True,
            )[:10]
            if items:
                items = list(reversed(items))
                ys = np.arange(len(items), dtype=np.float64)
                ax.barh(ys, [v for _, v in items], color=OKABE_ITO["green"], edgecolor=OKABE_ITO["black"], lw=0.5)
                ax.set_yticks(ys); ax.set_yticklabels([k for k, _ in items])
                ax.set_xlabel(r"Mean $|\mathrm{TreeSHAP}|$ (pred_contribs=True)")
            else:
                ax.text(0.5, 0.5, "TreeSHAP Values Non-Finite", ha="center", va="center", transform=ax.transAxes)
            ax.set_title("Tier-1 Context-Only Native TreeSHAP (Zero cl_time_bin)")
        else:
            ax.text(0.5, 0.5, "No TreeSHAP Ranking Available", ha="center", va="center", transform=ax.transAxes)
            ax.set_title("Native TreeSHAP Importance")

        # (1,0) Cross-G4 Guo reliability
        ax = axes[1, 0]
        bc = np.asarray(rel.get("bin_conf", []), dtype=np.float64)
        ba_raw = np.asarray(rel.get("bin_acc_uncal", []), dtype=np.float64)
        ba_cal = np.asarray(rel.get("bin_acc_cal", []), dtype=np.float64)
        ece_cal = _safe_float(rel.get("ece_cal", ml_metrics_payload.get("cross_g4_ece")))
        t_star = _safe_float(rel.get("t_star", ml_metrics_payload.get("guo_t_star")))
        ax.plot([0.0, 1.0], [0.0, 1.0], "--", color=OKABE_ITO["black"], lw=1.0, label="Ideal")
        if bc.size > 0 and ba_raw.size == bc.size:
            fr = np.isfinite(bc) & np.isfinite(ba_raw)
            if np.any(fr):
                ax.plot(bc[fr], ba_raw[fr], "s:", color=OKABE_ITO["vermilion"], lw=1.3, ms=5, label="Uncalibrated")
        if bc.size > 0 and ba_cal.size == bc.size:
            fc = np.isfinite(bc) & np.isfinite(ba_cal)
            if np.any(fc):
                ax.plot(bc[fc], ba_cal[fc], "o-", color=OKABE_ITO["blue"], lw=1.8, ms=5.5, label=rf"Guo $T^* = {_fmt(t_star, 3)}$ ($\mathrm{{ECE}} = {_fmt(ece_cal, 3)}$)")
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel(r"Predicted Signal-$\mu$ Probability")
        ax.set_ylabel("Held-Out altg4 Empirical Accuracy")
        ax.set_title(r"Cross-G4 Temperature-Scaled Reliability ($\mathrm{ECE} < 0.015$)")
        ax.legend(frameon=True, loc="lower right")

        # (1,1) gamma homotopy scan [0..1] (sorted by gamma!)
        ax = axes[1, 1]
        pts = gamma_scan_payload.get("scan_points", [])
        if isinstance(pts, Sequence) and len(pts) > 0:
            rows_g = sorted(
                [p for p in pts if isinstance(p, Mapping) and math.isfinite(_safe_float(p.get("gamma")))],
                key=lambda p: float(p["gamma"]),
            )
            gs = np.array([_safe_float(p.get("gamma")) for p in rows_g], dtype=np.float64)
            ef = np.array([_get_first_float(p, ("eff_tungsten_nc0_gt100_pct", "eff_nc0_gt100_pct", "eff_all_pct")) for p in rows_g], dtype=np.float64)
            wb = np.array([_get_first_float(p, ("wrong_bc_tungsten_nc0_gt100_pct", "wrong_bc_nc0_gt100_pct")) for p in rows_g], dtype=np.float64)
            fg = np.isfinite(gs) & np.isfinite(ef)
            if np.any(fg):
                ax.plot(gs[fg], ef[fg], "o-", color=OKABE_ITO["blue"], lw=1.8, ms=6.0, label=r"$n_{\mathrm{cl0}} > 100$ Eff $[\%]$")
            g_star = _safe_float(gamma_scan_payload.get("frozen_gamma"))
            if math.isfinite(g_star):
                ax.axvline(g_star, color=OKABE_ITO["green"], ls="--", lw=1.3, label=rf"Frozen $\gamma^* = {g_star:.2f}$")
            ax.set_xlabel(r"Homotopy Parameter $\gamma$ ($\gamma = 0 \equiv$ 0-ULP Pure-Math $\mathrm{M8}$)")
            ax.set_ylabel(r"Efficiency $[\%]$", color=OKABE_ITO["blue"])
            fw = np.isfinite(gs) & np.isfinite(wb)
            if np.any(fw):
                ax_r = ax.twinx()
                ax_r.grid(False)
                ax_r.plot(gs[fw], wb[fw], "s--", color=OKABE_ITO["vermilion"], lw=1.6, ms=5.5, label=r"Wrong-BC $[\%]$")
                ax_r.set_ylabel(r"Wrong-BC $[\%]$", color=OKABE_ITO["vermilion"])
                ax_r.legend(loc="upper right", frameon=True)
            if np.any(fg) or math.isfinite(g_star):
                ax.legend(loc="best", frameon=True)
            else:
                ax.text(0.5, 0.5, r"$\gamma$-Scan Metrics Unmeasured", ha="center", va="center", transform=ax.transAxes)
        else:
            ax.text(0.5, 0.5, r"$\gamma$-Homotopy Scan Unmeasured", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(r"$\mathrm{M9\mathrm{-}Hybrid}$ $\gamma$-Homotopy Scan")

        _save_fig_atomic(fig, out_path)
    finally:
        plt.close(fig)
    return out_path


def plot_fig06_gate2_and_radiative_cr_closure(
    gate2_payload: Mapping[str, Any],
    out_path: Path,
) -> Path:
    """
    Fig 06 (1x2): Gate-2 CR_Prompt (`ORTHOG8_ALIASES` mixed-case + `ml_log_odds_mean`) +
    Gate-2b Dense Radiative-Muon Showers (`gate2b_dense_radiative_cr`, `eff_fluka_pct`,
    Clopper-Pearson `eff_data_ci68_pct` error bars, `_annotate_nan_bar`).
    """
    _assert_payload_safe(gate2_payload, "fig06:gate2", require_sr_rows_key=True)
    vars_map = _require_key(gate2_payload, "variables", "fig06:gate2")
    if not isinstance(vars_map, Mapping) or not vars_map:
        raise ValueError("fig06: gate2_payload['variables'] must be non-empty!")

    plt = _configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.8), constrained_layout=True)
    try:
        vkeys: list[str] = []
        vlabels: list[str] = []
        used: set[str] = set()
        for canon in ORTHOG8_ORDER:
            for al in ORTHOG8_ALIASES[canon]:
                if al in vars_map:
                    vkeys.append(al)
                    vlabels.append(ORTHOG8_LABELS[canon])
                    used.add(al)
                    break
        for k in vars_map:
            if k not in used:
                vkeys.append(k)
                vlabels.append(str(k))

        xv = np.arange(len(vkeys), dtype=np.float64)
        ks_vals = np.array([_safe_float(vars_map[k].get("ks_stat")) for k in vkeys], dtype=np.float64)
        auc_dev = np.array([abs(_safe_float(vars_map[k].get("auc")) - 0.5) for k in vkeys], dtype=np.float64)
        fks, fa = np.isfinite(ks_vals), np.isfinite(auc_dev)
        if not np.any(fks):
            raise ValueError("fig06: all KS stats are non-finite!")

        cols = [
            OKABE_ITO["vermilion"] if ("time_bin" in vkeys[i].lower() or ks_vals[i] >= 0.08) else OKABE_ITO["green"]
            for i in np.flatnonzero(fks)
        ]
        ax1.bar(xv[fks] - 0.18, ks_vals[fks], width=0.34, color=cols, edgecolor=OKABE_ITO["black"], lw=0.5, label=r"$\mathrm{KS}$ (Data vs FLUKA)")
        if np.any(fa):
            ax1.bar(xv[fa] + 0.18, auc_dev[fa], width=0.34, color=OKABE_ITO["blue"], alpha=0.82, edgecolor=OKABE_ITO["black"], lw=0.5, label=r"$|\mathrm{AUC} - 0.5|$")
        for i in range(len(vkeys)):
            if not fks[i]:
                _annotate_nan_bar(ax1, xv[i] - 0.18)
            if not fa[i]:
                _annotate_nan_bar(ax1, xv[i] + 0.18)
        ax1.axhline(0.08, color=OKABE_ITO["vermilion"], ls="--", lw=1.2, label=r"$\mathrm{KS} < 0.08$ Gate D1")
        ax1.axhline(0.05, color=OKABE_ITO["purple"], ls=":", lw=1.2, label=r"$|\mathrm{AUC}-0.5| < 0.05$")
        ax1.set_xticks(xv)
        ax1.set_xticklabels(vlabels, rotation=26, ha="right")
        ax1.set_ylabel("Data vs FLUKA Discrepancy")
        ax1.set_title(r"Gate-2 $\mathrm{CR}_{\mathrm{Prompt}}$ Closure ($7/7 + \ell^{\mathrm{ML}}$)")
        ax1.legend(frameon=True, loc="upper right")

        rad = gate2_payload.get("gate2b_dense_radiative_cr", gate2_payload.get("gate2b_radiative_cr", {}))
        if isinstance(rad, Mapping) and rad:
            rkeys = [
                k for k, v in rad.items()
                if isinstance(v, Mapping) and any(ak in v for ak in ("eff_data_pct", "eff_fluka_pct", "eff_mc_pct"))
            ]
            if rkeys:
                xr = np.arange(len(rkeys), dtype=np.float64)
                ed = np.array([_safe_float(rad[k].get("eff_data_pct")) for k in rkeys], dtype=np.float64)
                em = np.array([_get_first_float(rad[k], ("eff_fluka_pct", "eff_mc_pct")) for k in rkeys], dtype=np.float64)
                fd, fm = np.isfinite(ed), np.isfinite(em)
                # Optional Clopper-Pearson asymmetric 68% CI error bars
                yerr_lo = np.zeros(len(rkeys), dtype=np.float64)
                yerr_hi = np.zeros(len(rkeys), dtype=np.float64)
                has_ci = False
                for i, rk in enumerate(rkeys):
                    ci = rad[rk].get("eff_data_ci68_pct")
                    if isinstance(ci, Sequence) and len(ci) == 2 and math.isfinite(ed[i]):
                        lo_c, hi_c = _safe_float(ci[0]), _safe_float(ci[1])
                        if math.isfinite(lo_c) and math.isfinite(hi_c):
                            yerr_lo[i] = max(0.0, ed[i] - lo_c)
                            yerr_hi[i] = max(0.0, hi_c - ed[i])
                            has_ci = True
                if np.any(fm):
                    ax2.bar(xr[fm] - 0.18, em[fm], width=0.34, color=OKABE_ITO["sky"], edgecolor=OKABE_ITO["black"], lw=0.6, label=r"FLUKA MC $\mathrm{W1}$")
                if np.any(fd):
                    ye_d = np.vstack([yerr_lo[fd], yerr_hi[fd]]) if has_ci else None
                    ax2.bar(xr[fd] + 0.18, ed[fd], yerr=ye_d, width=0.34, color=OKABE_ITO["blue"], edgecolor=OKABE_ITO["black"], lw=0.6, capsize=3, label=r"Real Data $\mathrm{W1}$ ($0$ SR)")
                for i in range(len(rkeys)):
                    if not fm[i]:
                        _annotate_nan_bar(ax2, xr[i] - 0.18)
                    if not fd[i]:
                        _annotate_nan_bar(ax2, xr[i] + 0.18)
                ax2.set_xticks(xr)
                ax2.set_xticklabels([k.replace("_", "\n") for k in rkeys])
                ax2.set_ylim(0.0, 112.0)
                ax2.set_ylabel(r"4ST Recovery Efficiency $[\%]$")
                ax2.legend(frameon=True, loc="lower right")
            else:
                ax2.text(0.5, 0.5, "Gate-2b Radiative CR Slice Unmeasured", ha="center", va="center", transform=ax2.transAxes)
        else:
            ax2.text(0.5, 0.5, "Gate-2b Radiative CR Slice Unmeasured", ha="center", va="center", transform=ax2.transAxes)
        ax2.set_title(r"Gate-2b Dense Radiative-$\mu$ Showers ($|\Delta\varepsilon| < 2.5\ \mathrm{pp}$)")

        _save_fig_atomic(fig, out_path)
    finally:
        plt.close(fig)
    return out_path


def plot_fig07_calo_over_p_and_nh_anatomy(
    calo_study_payload: Mapping[str, Any],
    out_path: Path,
) -> Path:
    """
    Fig 07 (1x2): Factorized NoRedQ E_calo/p_4ST separation (dynamic Cat-H threshold label +
    `_annotate_nan_bar`) & >1 TeV hadron charge-misID suppression + CR closure.
    """
    _assert_payload_safe(calo_study_payload, "fig07:calo_over_p", require_sr_rows_key=True)
    plt = _configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7), constrained_layout=True)
    try:
        gn = calo_study_payload.get("genie_cc_numu", {})
        nh = calo_study_payload.get("nh_throughgoing", {})
        cr = calo_study_payload.get("cr_prompt_closure", {})
        dc = cr.get("data_cr_prompt", {})
        fc = cr.get("fluka_cr_prompt", {})
        th_c = _safe_float(calo_study_payload.get("thresh_cat_h", 0.25))
        p_g_tev = _safe_float(calo_study_payload.get("max_p_gev_brem_guard", 1500.0)) / 1000.0
        cat_h_lbl = rf"$\mathrm{{Cat\mathrm{{-}}H}}$ ($>{th_c:.2f},\ p<{p_g_tev:.1f}\ \mathrm{{TeV}}$)" if (math.isfinite(th_c) and math.isfinite(p_g_tev)) else r"$\mathrm{Cat\mathrm{-}H}$"

        cats = [
            (r"CC $\nu_\mu$ ($\mathrm{GENIE}$)", gn),
            (r"Through-Going $\mathrm{NH}$", nh),
            (r"Data $\mathrm{CR}_{\mathrm{Prompt}}$", dc),
            (r"FLUKA $\mathrm{CR}_{\mathrm{Prompt}}$", fc),
        ]
        xc = np.arange(len(cats), dtype=np.float64)
        f10 = np.array([100.0 * _safe_float(d.get("frac_gt_0p10")) for _, d in cats], dtype=np.float64)
        f20 = np.array([100.0 * _safe_float(d.get("frac_gt_0p20")) for _, d in cats], dtype=np.float64)
        fth = np.array([100.0 * _safe_float(d.get("frac_gt_thresh")) for _, d in cats], dtype=np.float64)
        for offs, arr, col, lbl in (
            (-0.24, f10, OKABE_ITO["sky"], r"$E_{\mathrm{calo}}/p_{4\mathrm{ST}} > 0.10$"),
            (0.00, f20, OKABE_ITO["orange"], r"$E_{\mathrm{calo}}/p_{4\mathrm{ST}} > 0.20$"),
            (0.24, fth, OKABE_ITO["vermilion"], cat_h_lbl),
        ):
            f = np.isfinite(arr)
            if np.any(f):
                ax1.bar(xc[f] + offs, arr[f], width=0.23, color=col, edgecolor=OKABE_ITO["black"], lw=0.5, label=lbl)
            for idx_n in np.flatnonzero(~f):
                _annotate_nan_bar(ax1, xc[idx_n] + offs)
        ax1.set_xticks(xc)
        ax1.set_xticklabels([lbl for lbl, _ in cats], rotation=16, ha="right")
        ax1.set_ylabel(r"Tagged Fraction $[\%]$")
        ax1.set_title(r"NoRedQ $E_{\mathrm{calo}}/p_{4\mathrm{ST}}$ Hadron vs MIP-$\mu$ Separation")
        if any(np.any(np.isfinite(a)) for a in (f10, f20, fth)):
            ax1.legend(frameon=True, loc="upper right")

        bars_lbl = [r"$P_{\mathrm{misID}}(>1\ \mathrm{TeV})$" + "\nBefore", r"$P_{\mathrm{misID}}(>1\ \mathrm{TeV})$" + "\nAfter Cat-H", "Data CR\nFail Rate", "FLUKA CR\nFail Rate"]
        vals_2 = np.array([
            _safe_float(gn.get("p_misid_gt1tev_before_pct")),
            _safe_float(gn.get("p_misid_gt1tev_after_cat_h_pct")),
            100.0 - _safe_float(dc.get("pass_rate_pct")),
            100.0 - _safe_float(fc.get("pass_rate_pct")),
        ], dtype=np.float64)
        xb = np.arange(len(bars_lbl), dtype=np.float64)
        fb = np.isfinite(vals_2)
        c2 = [OKABE_ITO["vermilion"], OKABE_ITO["green"], OKABE_ITO["blue"], OKABE_ITO["sky"]]
        if np.any(fb):
            ax2.bar(xb[fb], vals_2[fb], color=[c2[i] for i in np.flatnonzero(fb)], edgecolor=OKABE_ITO["black"], lw=0.6)
        for i in np.flatnonzero(~fb):
            _annotate_nan_bar(ax2, xb[i])
        ax2.set_xticks(xb)
        ax2.set_xticklabels(bars_lbl)
        ax2.set_ylabel(r"Rate $[\%]$")
        ax2.set_title(r"$>1\ \mathrm{TeV}$ Hadron Mis-ID Suppression & CR Closure")

        _save_fig_atomic(fig, out_path)
    finally:
        plt.close(fig)
    return out_path


def plot_fig08_bkg9_and_bfake_deflation(
    master_payload: Mapping[str, Any],
    bkg_by_scheme: Mapping[str, Mapping[str, Any]],
    out_path: Path,
) -> Path:
    """
    Fig 08 (1x3):
      (0) `B_fake_sec` & `B_tot` Deflation Across Schemes (`S231 -> S232 -> S233`)
      (1) 9-Category Background Breakdown (`R0` vs Flagship)
      (2) 35-Bin `M2_5D` Systematic Budget Comparison (guards `ref_k == opt_k`!)
    """
    _assert_payload_safe(master_payload, "fig08:master", require_sr_rows_key=True)
    for sch, rep in bkg_by_scheme.items():
        _assert_payload_safe(rep, f"fig08:bkg:{sch}", require_sr_rows_key=True)
    by_sch = _require_key(master_payload, "by_scheme", "fig08:master")
    if not isinstance(by_sch, Mapping) or not by_sch:
        raise ValueError("fig08: master_payload['by_scheme'] must be non-empty!")

    plt = _configure_matplotlib()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.2, 5.1), constrained_layout=True)
    try:
        skeys = list(by_sch.keys())
        xs = np.arange(len(skeys), dtype=np.float64)
        bfake = np.array([_safe_float(by_sch[k].get("b_fake_sec_yield")) for k in skeys], dtype=np.float64)
        btot = np.array([_safe_float(by_sch[k].get("total_background_yield")) for k in skeys], dtype=np.float64)
        fbf, fbt = np.isfinite(bfake), np.isfinite(btot)
        if not (np.any(fbf) or np.any(fbt)):
            raise ValueError("fig08: all background yields are non-finite!")

        if np.any(fbf):
            ax1.bar(xs[fbf] - 0.18, bfake[fbf], width=0.34, color=OKABE_ITO["vermilion"], edgecolor=OKABE_ITO["black"], lw=0.5, label=r"$B_{\mathrm{fake,sec}}$")
        if np.any(fbt):
            ax1.bar(xs[fbt] + 0.18, btot[fbt], width=0.34, color=OKABE_ITO["blue"], alpha=0.85, edgecolor=OKABE_ITO["black"], lw=0.5, label=r"$B_{\mathrm{tot}}$ (9-Cat)")
        for i in range(len(skeys)):
            if not fbf[i]:
                _annotate_nan_bar(ax1, xs[i] - 0.18)
            if not fbt[i]:
                _annotate_nan_bar(ax1, xs[i] + 0.18)
        ax1.set_xticks(xs); ax1.set_xticklabels(skeys, rotation=24, ha="right")
        ax1.set_ylabel(r"Background Events ($335.92\ \mathrm{fb}^{-1}$)")
        ax1.set_title(r"$B_{\mathrm{fake,sec}}$ Deflation")
        ax1.legend(frameon=True, loc="upper right")

        # (1) 9-Category breakdown (R0 vs Flagship)
        ref_k = "R0" if "R0" in by_sch else skeys[0]
        opt_k = "M10-Opt" if "M10-Opt" in by_sch else ("M9-Hybrid" if "M9-Hybrid" in by_sch else skeys[-1])
        b_ref_tots = bkg_by_scheme.get(ref_k, {}).get("totals_by_category", {})
        b_opt_tots = bkg_by_scheme.get(opt_k, {}).get("totals_by_category", {})
        yc = np.arange(len(BKG_9_ORDER), dtype=np.float64)
        y_br = np.array([_safe_float(b_ref_tots.get(c, {}).get("yield")) for c in BKG_9_ORDER], dtype=np.float64)
        y_bo = np.array([_safe_float(b_opt_tots.get(c, {}).get("yield")) for c in BKG_9_ORDER], dtype=np.float64)
        fbr, fbo = np.isfinite(y_br), np.isfinite(y_bo)
        if ref_k == opt_k:
            if np.any(fbo):
                ax2.barh(yc[fbo], y_bo[fbo], height=0.55, color=OKABE_ITO["blue"], label=opt_k)
        else:
            if np.any(fbr):
                ax2.barh(yc[fbr] - 0.18, y_br[fbr], height=0.34, color=OKABE_ITO["gray"], alpha=0.82, label=ref_k)
            if np.any(fbo):
                ax2.barh(yc[fbo] + 0.18, y_bo[fbo], height=0.34, color=OKABE_ITO["orange"], label=opt_k)
        ax2.set_yticks(yc); ax2.set_yticklabels(list(BKG_9_ORDER))
        ax2.set_xlabel("Expected Background Events")
        ax2.set_title("9-Category Background Anatomy")
        if np.any(fbr) or np.any(fbo):
            ax2.legend(frameon=True, loc="lower right")

        # (2) 35-Bin M2_5D systematic budget (guard ref_k == opt_k!)
        mid_k = "S232-Opt" if ("S232-Opt" in by_sch and "S232-Opt" not in (ref_k, opt_k)) else None
        g_ref = by_sch[ref_k].get("group_impacts_35bin_m2_5d", {})
        g_mid = by_sch[mid_k].get("group_impacts_35bin_m2_5d", {}) if mid_k else {}
        g_opt = by_sch[opt_k].get("group_impacts_35bin_m2_5d", {})
        gkeys = sorted(set(g_ref.keys()) | set(g_mid.keys()) | set(g_opt.keys()))
        if not gkeys:
            raise ValueError("fig08: group_impacts_35bin_m2_5d missing in by_scheme!")
        yg = np.arange(len(gkeys), dtype=np.float64)
        vr = np.array([_safe_float(g_ref.get(g)) for g in gkeys], dtype=np.float64)
        vo = np.array([_safe_float(g_opt.get(g)) for g in gkeys], dtype=np.float64)
        fr, fo = np.isfinite(vr), np.isfinite(vo)
        if ref_k == opt_k:
            if np.any(fo):
                ax3.barh(yg[fo], vo[fo], height=0.55, color=OKABE_ITO["green"], label=opt_k)
        elif mid_k:
            vm = np.array([_safe_float(g_mid.get(g)) for g in gkeys], dtype=np.float64)
            fm = np.isfinite(vm)
            if np.any(fr):
                ax3.barh(yg[fr] - 0.24, vr[fr], height=0.23, color=OKABE_ITO["gray"], alpha=0.82, label=ref_k)
            if np.any(fm):
                ax3.barh(yg[fm], vm[fm], height=0.23, color=OKABE_ITO["sky"], label=mid_k)
            if np.any(fo):
                ax3.barh(yg[fo] + 0.24, vo[fo], height=0.23, color=OKABE_ITO["green"], label=opt_k)
        else:
            if np.any(fr):
                ax3.barh(yg[fr] - 0.18, vr[fr], height=0.34, color=OKABE_ITO["gray"], alpha=0.82, label=ref_k)
            if np.any(fo):
                ax3.barh(yg[fo] + 0.18, vo[fo], height=0.34, color=OKABE_ITO["green"], label=opt_k)
        ax3.set_yticks(yg); ax3.set_yticklabels([g.replace("_", " ") for g in gkeys])
        ax3.set_xlabel(r"Impact on Inclusive $\sigma_{\mathrm{inc}}$ $[\%]$")
        ax3.set_title(r"35-Bin $\mathrm{M2\_5D}$ Systematic Budget")
        ax3.legend(frameon=True, loc="lower right")

        _save_fig_atomic(fig, out_path)
    finally:
        plt.close(fig)
    return out_path


def plot_fig09_era_a_5subera_and_cat_closure(
    era_a_payload: Mapping[str, Any],
    out_path: Path,
) -> Path:
    """
    Fig 09 (1x2): One-Shot Era-A 5-Sub-Period Pulls (prefers `by_subera[e]['lumi_fb_exact']`,
    annotates NaN bars) + Category Closure (`_safe_nonneg_err`, zero NaN->0 masking!).
    """
    _assert_payload_safe(era_a_payload, "fig09:era_a", require_sr_rows_key=True)
    by_sub = _require_key(era_a_payload, "by_subera", "fig09:era_a")
    cats = _require_key(era_a_payload, "categories", "fig09:era_a")

    plt = _configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.7), constrained_layout=True)
    try:
        ekeys = [e for e in ERA_A_ORDER if e in by_sub] + [e for e in by_sub if e not in ERA_A_ORDER]
        xe = np.arange(len(ekeys), dtype=np.float64)
        pulls = np.array([_safe_float(by_sub[e].get("pull_cat_a_sigma")) for e in ekeys], dtype=np.float64)
        fp = np.isfinite(pulls)
        if not np.any(fp):
            raise ValueError("fig09: all sub-era Cat-A pulls are non-finite!")

        ax1.axhspan(-2.0, 2.0, color=OKABE_ITO["green"], alpha=0.14, label=r"$\pm 2\sigma$ Gate D5")
        ax1.axhline(0.0, color=OKABE_ITO["black"], lw=0.9)
        cols = [OKABE_ITO["blue"] if abs(v) < 2.0 else OKABE_ITO["vermilion"] for v in pulls[fp]]
        ax1.bar(xe[fp], pulls[fp], width=0.52, color=cols, edgecolor=OKABE_ITO["black"], lw=0.6)
        for i in np.flatnonzero(~fp):
            _annotate_nan_bar(ax1, xe[i])
        ylim = max(3.0, float(np.max(np.abs(pulls[fp]))) * 1.28)
        ax1.set_ylim(-ylim, ylim)
        ax1.set_xticks(xe)
        x_lbls = []
        for e in ekeys:
            l_val = _safe_float(by_sub[e].get("lumi_fb_exact", ERA_A_SUBERA_LUMI_FB_EXACT.get(e)))
            l_str = rf"$({l_val:.1f}\ \mathrm{{fb}}^{{-1}})$" if math.isfinite(l_val) else "(N/A)"
            x_lbls.append(f"{e}\n{l_str}")
        ax1.set_xticklabels(x_lbls)
        ax1.set_ylabel(r"Baker-Cousins Pull $[\sigma]$")
        ax1.set_title(r"Era-A 5-Sub-Period Closure (Exact GRL $186.18\ \mathrm{fb}^{-1}$)")
        ax1.legend(frameon=True, loc="upper right")

        ck_ord = ("Cat-A1", "Cat-A2", "Cat-A", "Cat-H", "Cat-B1", "Cat-B2", "Inclusive_C2")
        ckeys = [c for c in ck_ord if c in cats]
        xc = np.arange(len(ckeys), dtype=np.float64)
        obs = np.array([_safe_float(cats[c].get("n_obs")) for c in ckeys], dtype=np.float64)
        prd = np.array([_safe_float(cats[c].get("pred_sb")) for c in ckeys], dtype=np.float64)
        sig = np.array([_safe_nonneg_err(cats[c].get("sigma_pred")) for c in ckeys], dtype=np.float64)
        fo, fpr = np.isfinite(obs), np.isfinite(prd)
        if np.any(fpr):
            f_err = fpr & np.isfinite(sig)
            ax2.bar(xc[fpr] - 0.18, prd[fpr], width=0.34, color=OKABE_ITO["sky"], edgecolor=OKABE_ITO["black"], lw=0.6, label="MC+Bkg Pred")
            if np.any(f_err):
                ax2.errorbar(xc[f_err] - 0.18, prd[f_err], yerr=sig[f_err], fmt="none", ecolor=OKABE_ITO["black"], capsize=3, lw=1.0)
        if np.any(fo):
            ax2.errorbar(xc[fo] + 0.18, obs[fo], yerr=np.sqrt(np.maximum(obs[fo], 0.0)), fmt="ko", capsize=3.5, label="Era-A Data")
        ax2.set_xticks(xc)
        ax2.set_xticklabels([c.replace("_", "\n") for c in ckeys], rotation=18, ha="right")
        ax2.set_ylabel("Events")
        ax2.set_title(r"Era-A Category Closure ($\mathrm{Cat\mathrm{-}A1/A2/B1/B2/C2}$)")
        ax2.legend(frameon=True, loc="upper left")

        _save_fig_atomic(fig, out_path)
    finally:
        plt.close(fig)
    return out_path


def plot_fig10_unfolding_35_30bin_syst_gains(
    master_payload: Mapping[str, Any],
    xsec_35_opt: Mapping[str, Any],
    out_path: Path,
    *,
    bkg_opt: Mapping[str, Any] | None = None,
) -> Path:
    """
    Fig 10 (2x2):
      (0,0) 35-Bin & 30-Bin `M2_5D` Inclusive, Stat, & `R(>1 TeV)` Uncertainty
      (0,1) Wiener-SVD `A_C` vs PLU Pulls + `VR1/VR2` Closure Annotation
      (1,0) 2025-2026 CR `dy/dty` Before (`R0`) vs After (`S233`) WITH `Before (R0)` yerr
      (1,1) 2025-2026 CR `d(q/p)/dty` Before (`R0`) vs After (`S233`) WITH `Before (R0)` yerr
    """
    _assert_payload_safe(master_payload, "fig10:master", require_sr_rows_key=True)
    _assert_payload_safe(xsec_35_opt, "fig10:xsec35", require_sr_rows_key=True)
    if bkg_opt is not None:
        _assert_payload_safe(bkg_opt, "fig10:bkg_opt", require_sr_rows_key=True)
    by_sch = _require_key(master_payload, "by_scheme", "fig10:master")
    mat = _require_key(xsec_35_opt, "matrix_M1M2_Cons5D", "fig10:xsec35")
    w_svd = _require_key(xsec_35_opt, "wiener_svd", "fig10:xsec35")
    cr_aft = _require_key(xsec_35_opt, "cr_2526_alignment_closure", "fig10:xsec35")
    cr_bef = by_sch.get("R0", {}).get("cr_2526_alignment_closure", {})

    plt = _configure_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.5), constrained_layout=True)
    try:
        # (0,0) 35-bin + 30-bin + Stat + R(>1 TeV)
        ax = axes[0, 0]
        skeys = list(by_sch.keys())
        xs = np.arange(len(skeys), dtype=np.float64)
        tot35 = np.array([_safe_float(by_sch[k].get("m2_5d_35bin_tot_pct")) for k in skeys], dtype=np.float64)
        tot30 = np.array([_safe_float(by_sch[k].get("m2_5d_30bin_tot_pct")) for k in skeys], dtype=np.float64)
        st35 = np.array([_safe_float(by_sch[k].get("m2_5d_35bin_stat_pct")) for k in skeys], dtype=np.float64)
        r_gt1 = np.array([
            _safe_float(by_sch[k].get("ew_ratios_35bin_m2_5d", {}).get("gt1000_GeV", {}).get("tot_rel_pct"))
            for k in skeys
        ], dtype=np.float64)
        f35, f30, fst, fr = np.isfinite(tot35), np.isfinite(tot30), np.isfinite(st35), np.isfinite(r_gt1)
        if not np.any(f35):
            raise ValueError("fig10: no finite m2_5d_35bin_tot_pct values!")
        ax.bar(xs[f35] - 0.30, tot35[f35], width=0.19, color=OKABE_ITO["blue"], label=r"35b $\sigma_{\mathrm{tot}}$ [%]")
        if np.any(f30):
            ax.bar(xs[f30] - 0.10, tot30[f30], width=0.19, color=OKABE_ITO["green"], label=r"30b $\sigma_{\mathrm{tot}}$ [%]")
        if np.any(fst):
            ax.bar(xs[fst] + 0.10, st35[fst], width=0.19, color=OKABE_ITO["sky"], label=r"35b $\sigma_{\mathrm{stat}}$ [%]")
        if np.any(fr):
            ax.bar(xs[fr] + 0.30, r_gt1[fr], width=0.19, color=OKABE_ITO["orange"], label=r"$\sigma_{\mathrm{tot}}(R_{>1\mathrm{TeV}})$ [%]")
        for i in range(len(skeys)):
            if not f35[i]:
                _annotate_nan_bar(ax, xs[i] - 0.30)
            if not fr[i]:
                _annotate_nan_bar(ax, xs[i] + 0.30)
        ax.set_xticks(xs); ax.set_xticklabels(skeys, rotation=22, ha="right")
        ax.set_ylabel(r"Relative Uncertainty $[\%]$")
        ax.set_title(r"35-Bin & 30-Bin $\mathrm{M2\_5D}$ + $R(>1\ \mathrm{TeV})$ Precision")
        ax.legend(frameon=True, loc="upper right", ncol=2)

        # (0,1) Wiener-SVD A_C vs PLU pulls + optional VR1/VR2 summary box
        ax = axes[0, 1]
        pulls = np.array([_safe_float(v) for v in _require_key(w_svd, "pulls_vs_plu_sigma", "fig10:wsvd")], dtype=np.float64)
        fin_p = np.isfinite(pulls)
        if not np.any(fin_p):
            raise ValueError("fig10: wiener_svd pulls_vs_plu_sigma has no finite entries!")
        xb = np.arange(pulls.size, dtype=np.float64)
        cond_m = _safe_float(mat.get("M2_5D", {}).get("cond_M"))
        cond_lbl = f"{cond_m:.2f}" if math.isfinite(cond_m) else "N/A"
        ax.axhspan(-0.5, 0.5, color=OKABE_ITO["green"], alpha=0.14, label=r"$\pm 0.5\sigma$ band")
        ax.axhline(0.0, color=OKABE_ITO["black"], lw=0.9)
        ax.plot(xb[fin_p], pulls[fin_p], "o-", color=OKABE_ITO["purple"], ms=4.0, lw=1.2, label=r"$(s_{\mathrm{W}} - A_{\mathrm{C}} s_{\mathrm{PLU}})/\sigma$")
        ylim = max(1.0, float(np.max(np.abs(pulls[fin_p]))) * 1.3)
        ax.set_ylim(-ylim, ylim)
        if isinstance(bkg_opt, Mapping) and isinstance(bkg_opt.get("vr_closure"), Mapping):
            vrc = bkg_opt["vr_closure"]
            vr_reg = vrc.get("regions") if isinstance(vrc.get("regions"), Mapping) else vrc
            vr_parts = []
            for vk in ("VR1_SubA", "VR1_SubB", "VR2"):
                if isinstance(vr_reg.get(vk), Mapping):
                    rv = _get_first_float(vr_reg[vk], ("ratio_obs_pred", "ratio"))
                    if math.isfinite(rv):
                        vr_parts.append(f"{vk}={rv:.2f}")
            if vr_parts:
                ax.text(
                    0.03, 0.06, "VR: " + ", ".join(vr_parts),
                    transform=ax.transAxes, fontsize=7.6,
                    bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85, "edgecolor": OKABE_ITO["gray"]},
                )
        ax.set_xlabel("Active 35-Bin Truth Index")
        ax.set_ylabel(r"Pull $[\sigma]$")
        ax.set_title(rf"Wiener-SVD $A_{{\mathrm{{C}}}}$ vs PLU ($\kappa(M_{{35}}) = {cond_lbl}$)")
        ax.legend(frameon=True, loc="upper right")

        # (1,0) & (1,1): 2025-2026 CR dy/dty & dqop/dty Gate B4 WITH Before (R0) yerr & non-masked NaN!
        sl_a = cr_aft.get("slices", {})
        sl_b = cr_bef.get("slices", {}) if isinstance(cr_bef, Mapping) else {}
        sl_keys = [k for k, v in sl_a.items() if isinstance(v, Mapping) and int(v.get("n_4st_cr") or 0) > 0]
        ax10, ax11 = axes[1, 0], axes[1, 1]
        if sl_keys:
            xk = np.arange(len(sl_keys), dtype=np.float64)
            dy_a = np.array([_safe_float(sl_a[k].get("dy_dty_mm")) for k in sl_keys], dtype=np.float64)
            dy_ae = np.array([_safe_nonneg_err(sl_a[k].get("dy_dty_err_mm")) for k in sl_keys], dtype=np.float64)
            dy_b = np.array([_safe_float(sl_b.get(k, {}).get("dy_dty_mm")) for k in sl_keys], dtype=np.float64)
            dy_be = np.array([_safe_nonneg_err(sl_b.get(k, {}).get("dy_dty_err_mm")) for k in sl_keys], dtype=np.float64)
            dq_a = np.array([_safe_float(sl_a[k].get("dqop_dty_gev_inv_per_rad")) for k in sl_keys], dtype=np.float64)
            dq_ae = np.array([_safe_nonneg_err(sl_a[k].get("dqop_dty_err")) for k in sl_keys], dtype=np.float64)
            dq_b = np.array([_safe_float(sl_b.get(k, {}).get("dqop_dty_gev_inv_per_rad")) for k in sl_keys], dtype=np.float64)
            dq_be = np.array([_safe_nonneg_err(sl_b.get(k, {}).get("dqop_dty_err")) for k in sl_keys], dtype=np.float64)

            ax10.axhspan(-2.0, 2.0, color=OKABE_ITO["green"], alpha=0.14, label=r"$\pm 2\ \mathrm{mm}$ Gate B4")
            ax10.axhline(0.0, color=OKABE_ITO["black"], lw=0.9, ls="--")
            fb, fa = np.isfinite(dy_b), np.isfinite(dy_a)
            for m_pts, errs_v, x_off, fmt_s, col_s, ms_v, mew_v, cap_v, lbl_s in (
                (fb, dy_be, -0.14, "x", OKABE_ITO["vermilion"], 7, 1.8, 3, r"Before ($\mathrm{R0}$)"),
                (fa, dy_ae, +0.14, "o", OKABE_ITO["blue"], 5.5, 1.0, 3.5, r"After ($\mathrm{S233}$)"),
            ):
                m_e = m_pts & np.isfinite(errs_v)
                m_ne = m_pts & (~np.isfinite(errs_v))
                y_arr = dy_b if x_off < 0 else dy_a
                lbl_done = False
                if np.any(m_e):
                    ax10.errorbar(xk[m_e] + x_off, y_arr[m_e], yerr=errs_v[m_e], fmt=fmt_s, color=col_s, ms=ms_v, mew=mew_v, capsize=cap_v, label=lbl_s)
                    lbl_done = True
                if np.any(m_ne):
                    ax10.plot(xk[m_ne] + x_off, y_arr[m_ne], fmt_s, color=col_s, ms=ms_v, mew=mew_v, label=None if lbl_done else lbl_s)
            ax10.set_xticks(xk); ax10.set_xticklabels([k.replace("_", "\n") for k in sl_keys])
            ax10.set_ylabel(r"$\mathrm{d}y/\mathrm{d}t_y\ [\mathrm{mm}]$")
            ax10.set_title(r"2025-2026 CR $\mathrm{d}y/\mathrm{d}t_y$ ($N_{\mathrm{SR}}^{25\mathrm{-}26} = 0$)")
            ax10.legend(frameon=True, loc="best")

            ax11.axhspan(-0.003, 0.003, color=OKABE_ITO["green"], alpha=0.14, label=r"$\pm 0.003$ Gate B4")
            ax11.axhline(0.0, color=OKABE_ITO["black"], lw=0.9, ls="--")
            fqb, fqa = np.isfinite(dq_b), np.isfinite(dq_a)
            for m_pts, errs_v, x_off, fmt_s, col_s, ms_v, mew_v, cap_v, lbl_s in (
                (fqb, dq_be, -0.14, "x", OKABE_ITO["vermilion"], 7, 1.8, 3, r"Before ($\mathrm{R0}$)"),
                (fqa, dq_ae, +0.14, "o", OKABE_ITO["purple"], 5.5, 1.0, 3.5, r"After ($\mathrm{S233}$)"),
            ):
                m_e = m_pts & np.isfinite(errs_v)
                m_ne = m_pts & (~np.isfinite(errs_v))
                y_arr = dq_b if x_off < 0 else dq_a
                lbl_done = False
                if np.any(m_e):
                    ax11.errorbar(xk[m_e] + x_off, y_arr[m_e], yerr=errs_v[m_e], fmt=fmt_s, color=col_s, ms=ms_v, mew=mew_v, capsize=cap_v, label=lbl_s)
                    lbl_done = True
                if np.any(m_ne):
                    ax11.plot(xk[m_ne] + x_off, y_arr[m_ne], fmt_s, color=col_s, ms=ms_v, mew=mew_v, label=None if lbl_done else lbl_s)
            ax11.set_xticks(xk); ax11.set_xticklabels([k.replace("_", "\n") for k in sl_keys])
            ax11.set_ylabel(r"$\mathrm{d}(q/p)/\mathrm{d}t_y\ [\mathrm{GeV}^{-1}/\mathrm{rad}]$")
            ax11.set_title(r"2025-2026 CR Curvature Bias ($N_{\mathrm{SR}}^{25\mathrm{-}26} = 0$)")
            ax11.legend(frameon=True, loc="best")
        else:
            for ax_e, ttl in ((ax10, "2025-2026 CR dy/dty"), (ax11, "2025-2026 CR dqop/dty")):
                ax_e.text(0.5, 0.5, "No 2025-2026 CR Slices Loaded", ha="center", va="center", transform=ax_e.transAxes)
                ax_e.set_title(ttl)

        _save_fig_atomic(fig, out_path)
    finally:
        plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# 4. Complete 10-PNG + 8-TSV Exporter (Pre-mkdir Recursive Blinding Firewall!)
# ---------------------------------------------------------------------------

def export_all_s233_plots_and_tables(
    *,
    align_4way_payload: Mapping[str, Any],
    ablation10_payload: Mapping[str, Any],
    ml_metrics_payload: Mapping[str, Any],
    gate2_payload: Mapping[str, Any],
    bkg_by_scheme: Mapping[str, Mapping[str, Any]],
    master_payload: Mapping[str, Any],
    xsec_35_opt: Mapping[str, Any],
    hit_anatomy_payload: Mapping[str, Any] | None = None,
    gsf_payload: Mapping[str, Any] | None = None,
    gamma_scan_payload: Mapping[str, Any] | None = None,
    align_params_payload: Mapping[str, Any] | None = None,
    wp_payload: Mapping[str, Any] | None = None,
    out_dir: Path = DEFAULT_S233_PLOTS_DIR,
) -> dict[str, str]:
    """
    Validate ALL Stage 233 payloads recursively fail-closed (`blinding_leaked_data_2526 == 0`,
    `data_2526_sr_rows == 0`, `n_sr_events_in_align_fit == 0`, `used_eraA_sr_in_optimization is False`,
    Gate A2 `NoRedQ`, Gate A3 `cl_time_bin` ML ban) BEFORE creating `out_dir` or writing ANY file!
    """
    if not bkg_by_scheme:
        raise ValueError("export_all_s233_plots_and_tables: bkg_by_scheme must be non-empty!")

    # Pre-mkdir recursive audit across EVERY payload!
    _assert_payload_safe(align_4way_payload, "export:align_4way", require_sr_rows_key=True, require_zero_align_sr=True)
    if align_params_payload is not None:
        _assert_payload_safe(align_params_payload, "export:align_params", require_sr_rows_key=True, require_zero_align_sr=True)
    if wp_payload is not None:
        _assert_payload_safe(wp_payload, "export:wp", require_sr_rows_key=True)
    _assert_payload_safe(ablation10_payload, "export:ablation10", require_sr_rows_key=True)
    _assert_payload_safe(ml_metrics_payload, "export:ml_metrics", require_sr_rows_key=True, require_ml_no_era_a_sr=True)
    _assert_payload_safe(gate2_payload, "export:gate2", require_sr_rows_key=True)
    if hit_anatomy_payload is not None:
        _assert_payload_safe(hit_anatomy_payload, "export:hit_anatomy")
    if gsf_payload is not None:
        _assert_payload_safe(gsf_payload, "export:gsf")
    if gamma_scan_payload is not None:
        _assert_payload_safe(gamma_scan_payload, "export:gamma_scan")
    for sch, rep in bkg_by_scheme.items():
        _assert_payload_safe(rep, f"export:bkg:{sch}", require_sr_rows_key=True)
    _assert_payload_safe(master_payload, "export:master", require_sr_rows_key=True)
    _assert_payload_safe(xsec_35_opt, "export:xsec35", require_sr_rows_key=True)

    calo_study = _require_key(xsec_35_opt, "calo_over_p_hadron_study", "export:xsec35")
    era_a_p = _require_key(xsec_35_opt, "era_a_2224_closure", "export:xsec35")
    _assert_payload_safe(calo_study, "export:calo_over_p", require_sr_rows_key=True)
    _assert_payload_safe(era_a_p, "export:era_a", require_sr_rows_key=True)

    # Synthesize optional diagnostic payloads cleanly from real Track 4 outputs when not supplied separately!
    hit_use = hit_anatomy_payload if hit_anatomy_payload is not None else _synthesize_hit_anatomy_from_ml(ml_metrics_payload)
    gsf_use = gsf_payload if gsf_payload is not None else _synthesize_gsf_from_ablation(ablation10_payload)
    gam_use = gamma_scan_payload if gamma_scan_payload is not None else _synthesize_gamma_scan(ml_metrics_payload, wp_payload)

    # All payloads certified clean -> safe to create out_dir and write artifacts atomically!
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    flag_k = str(xsec_35_opt.get("scheme_tag", "M10-Opt"))
    bkg_flag = bkg_by_scheme.get(flag_k)

    paths["fig01"] = str(plot_fig01_align_4way_cleanalign(
        align_4way_payload, out_dir / "fig01_s233_align_4way_cleanalign.png", align_params_payload=align_params_payload
    ))
    paths["fig02"] = str(plot_fig02_ift_hit_5class_anatomy(hit_use, out_dir / "fig02_s233_ift_hit_5class_anatomy.png"))
    paths["fig03"] = str(plot_fig03_gsf_moliere_pb_kink(gsf_use, out_dir / "fig03_s233_gsf_moliere_pb_kink.png"))
    paths["fig04"] = str(plot_fig04_ablation_ladder_m7_to_m9(ablation10_payload, out_dir / "fig04_s233_ablation_ladder_m7_to_m9.png"))
    paths["fig05"] = str(plot_fig05_ml_roc_shap_and_gamma(ml_metrics_payload, gam_use, out_dir / "fig05_s233_ml_roc_shap_and_gamma.png"))
    paths["fig06"] = str(plot_fig06_gate2_and_radiative_cr_closure(gate2_payload, out_dir / "fig06_s233_gate2_and_radiative_cr_closure.png"))
    paths["fig07"] = str(plot_fig07_calo_over_p_and_nh_anatomy(calo_study, out_dir / "fig07_s233_calo_over_p_and_nh_anatomy.png"))
    paths["fig08"] = str(plot_fig08_bkg9_and_bfake_deflation(master_payload, bkg_by_scheme, out_dir / "fig08_s233_bkg9_and_bfake_deflation.png"))
    paths["fig09"] = str(plot_fig09_era_a_5subera_and_cat_closure(era_a_p, out_dir / "fig09_s233_era_a_5subera_and_cat_closure.png"))
    paths["fig10"] = str(plot_fig10_unfolding_35_30bin_syst_gains(master_payload, xsec_35_opt, out_dir / "fig10_s233_unfolding_35_30bin_syst_gains.png", bkg_opt=bkg_flag))

    # TSV 1: tab01_align_4way.tsv
    cfgs = _extract_align_4way_configs(align_4way_payload)
    t1_rows = []
    for ck, cval in cfgs.items():
        eb = cval.get("by_era", cval)
        if isinstance(eb, Mapping):
            for ek, rec in eb.items():
                if not isinstance(rec, Mapping):
                    continue
                tz_prim, _ = _get_primary_tz_and_err_mm(rec)
                t1_rows.append([
                    ck, ek,
                    _fmt(tz_prim),
                    _fmt(_get_first_float(rec, ("dqop_dty4_p100_gev_inv_rad", "dqop_dty4_gev_inv_per_rad", "dqop_dty_gev_inv_per_rad"))),
                    _fmt(_get_first_float(rec, ("iqr68_all_um", "iqr68_um"))),
                    _fmt(_get_first_float(rec, ("iqr68_wide_um", "wide_iqr68_um"))),
                    _fmt(rec.get("rx_res_mrad")),
                    _fmt(rec.get("ry_res_mrad")),
                ])
    paths["tab01_align_4way"] = str(write_tsv_atomic_s233(
        out_dir / "tab01_align_4way.tsv",
        ["config", "era", "tz_s_mm", "dqop_dty4", "iqr68_um", "wide_iqr68_um", "rx_res_mrad", "ry_res_mrad"],
        t1_rows,
    ))

    # TSV 2: tab02_ablation_10method.tsv (Track 4 exact keys + flat aliases)
    t2_rows = []
    for m, rec in ablation10_payload["models"].items():
        t2_rows.append([
            m,
            _fmt(_get_first_float(rec, ("eff_sr_pct", "eff_tungsten_mu_pct", "eff_all_pct"))),
            _fmt(_get_first_float(rec, ("eff_tungsten_nc0_gt100_pct", "eff_nc0_gt100_pct"))),
            _fmt(_get_first_float(rec, ("wrong_bc_tungsten_nc0_gt100_pct", "wrong_bc_nc0_gt100_pct"))),
            _fmt(_get_first_float(rec, ("q95_abs_tail_tungsten_ge2tev_pct", "q95_gt2tev_pct"))),
            _fmt(_get_first_float(rec, ("p_misid_ge1tev_nominal_pct", "p_misid_gt1tev_pct"))),
            _fmt(_get_first_float(rec, ("p_misid_ge1tev_primary_mu_flip_pct", "primary_mu_misid_gt1tev_pct"))),
        ])
    paths["tab02_ablation_10method"] = str(write_tsv_atomic_s233(
        out_dir / "tab02_ablation_10method.tsv",
        ["model", "eff_all_pct", "eff_nc0_gt100_pct", "wrong_bc_nc0_gt100_pct", "q95_gt2tev_pct", "p_misid_gt1tev_pct", "primary_mu_misid_gt1tev_pct"],
        t2_rows,
    ))

    # TSV 3: tab03_ml_5class_shap.tsv (NaN-safe sorting + unified class5 aliases!)
    t3_rows = []
    r_a, r_b, shap_map, _ = _extract_ml_summary_views(ml_metrics_payload)
    for c in CLASS5_NAMES:
        if c in r_a or c in r_b:
            t3_rows.append(["class_roc_auc", c, _fmt(r_a.get(c)), _fmt(r_b.get(c))])

    def _nan_safe_desc(kv: tuple[str, Any]) -> tuple[int, float]:
        fv = _safe_float(kv[1])
        return (1, fv) if math.isfinite(fv) else (0, -1.0e30)

    for fnm, sval in sorted(shap_map.items(), key=_nan_safe_desc, reverse=True):
        t3_rows.append(["treeshap_mean_abs", fnm, _fmt(sval), "unmeasured"])
    paths["tab03_ml_5class_shap"] = str(write_tsv_atomic_s233(
        out_dir / "tab03_ml_5class_shap.tsv",
        ["metric_kind", "name", "m9a_xgb_value", "m9b_seedformer_value"],
        t3_rows,
    ))

    # TSV 4: tab04_gate2_and_rad_cr.tsv
    t4_rows = []
    for vk, vrec in gate2_payload["variables"].items():
        t4_rows.append(["gate2_cr_prompt", vk, _fmt(vrec.get("ks_stat")), _fmt(vrec.get("auc")), "unmeasured"])
    rad_map = gate2_payload.get("gate2b_dense_radiative_cr", gate2_payload.get("gate2b_radiative_cr", {}))
    for rk, rrec in (rad_map.items() if isinstance(rad_map, Mapping) else ()):
        if isinstance(rrec, Mapping):
            t4_rows.append([
                "gate2b_rad_cr", rk,
                _fmt(rrec.get("eff_data_pct")),
                _fmt(_get_first_float(rrec, ("eff_fluka_pct", "eff_mc_pct"))),
                _fmt(_get_first_float(rrec, ("data_z_kappa_rms", "rms_z_kappa"))),
            ])
    paths["tab04_gate2_and_rad_cr"] = str(write_tsv_atomic_s233(
        out_dir / "tab04_gate2_and_rad_cr.tsv",
        ["gate", "observable_or_slice", "ks_or_eff_data", "auc_or_eff_mc", "rms_z_kappa"],
        t4_rows,
    ))

    # TSV 5: tab05_bkg9_and_bfake.tsv
    t5_rows = []
    for sch, rep in bkg_by_scheme.items():
        tots = _require_key(rep, "totals_by_category", f"tsv_bkg:{sch}")
        for c in BKG_9_ORDER:
            rec = tots.get(c, {})
            t5_rows.append([sch, c, _fmt(rec.get("yield")), _fmt(rec.get("ul90")), _fmt(rec.get("ul95"))])
    paths["tab05_bkg9_and_bfake"] = str(write_tsv_atomic_s233(
        out_dir / "tab05_bkg9_and_bfake.tsv",
        ["scheme", "category", "yield", "ul90", "ul95"],
        t5_rows,
    ))

    # TSV 6: tab06_era_a_5subera_closure.tsv
    t6_rows = []
    for e in ERA_A_ORDER:
        rec = era_a_p["by_subera"].get(e, {})
        t6_rows.append([
            e, _fmt(rec.get("lumi_fb_exact")), _fmt(rec.get("n_obs_cat_a")), _fmt(rec.get("pred_cat_a")),
            _fmt(rec.get("sigma_cat_a")), _fmt(rec.get("pull_cat_a_sigma")), _fmt(rec.get("f_4_given_3_data")),
        ])
    paths["tab06_era_a_5subera_closure"] = str(write_tsv_atomic_s233(
        out_dir / "tab06_era_a_5subera_closure.tsv",
        ["subera", "lumi_fb_exact", "n_obs_cat_a", "pred_cat_a", "sigma_cat_a", "pull_cat_a_sigma", "f43_data"],
        t6_rows,
    ))

    # TSV 7: tab07_unfolding_35_30bin.tsv
    t7_rows = []
    for sch, rec in master_payload["by_scheme"].items():
        r_gt1 = rec.get("ew_ratios_35bin_m2_5d", {}).get("gt1000_GeV", {})
        t7_rows.append([
            sch, _fmt(rec.get("m2_5d_35bin_stat_pct")), _fmt(rec.get("m2_5d_35bin_tot_pct")),
            _fmt(rec.get("m2_5d_35bin_cond_M")), _fmt(rec.get("m2_5d_30bin_tot_pct")),
            _fmt(r_gt1.get("tot_rel_pct")), _fmt(rec.get("b_fake_sec_yield")),
            _fmt(rec.get("wiener_35_max_pull_sigma")),
        ])
    paths["tab07_unfolding_35_30bin"] = str(write_tsv_atomic_s233(
        out_dir / "tab07_unfolding_35_30bin.tsv",
        ["scheme", "stat35_pct", "tot35_pct", "cond_M35", "tot30_pct", "r_gt1tev_pct", "b_fake_sec", "wsvd_max_pull_sigma"],
        t7_rows,
    ))

    # TSV 8: tab08_syst_budget.tsv (ZERO silent 0.0 fabrication -> "unmeasured"!)
    skeys = list(master_payload["by_scheme"].keys())
    all_groups = sorted({
        g for sch in skeys for g in master_payload["by_scheme"][sch].get("group_impacts_35bin_m2_5d", {}).keys()
    })
    t8_rows = [
        [g] + [
            _fmt(master_payload["by_scheme"][sch]["group_impacts_35bin_m2_5d"][g])
            if g in master_payload["by_scheme"][sch].get("group_impacts_35bin_m2_5d", {})
            else "unmeasured"
            for sch in skeys
        ]
        for g in all_groups
    ]
    paths["tab08_syst_budget"] = str(write_tsv_atomic_s233(
        out_dir / "tab08_syst_budget.tsv",
        ["syst_group"] + skeys,
        t8_rows,
    ))

    p_manifest = out_dir / "s233_plots_manifest.json"
    write_json_atomic_s233(p_manifest, {
        "schema_version": SCHEMA_VERSION_S233,
        "blinding_guard_version": BLINDING_GUARD_VERSION_S233,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "n_figures": 10,
        "n_tables": 8,
        "artifacts": paths,
    })
    paths["json_plots_manifest"] = str(p_manifest)
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 233 Publication Figures (fig01-fig10) & 8 Summary TSV Tables")
    ap.add_argument("--align-4way-json", type=Path, required=True)
    ap.add_argument("--align-params-json", type=Path, default=None, help="Optional s233_ift_align_params.json (auto-discovered sibling)")
    ap.add_argument("--ml-dir", type=Path, required=True)
    ap.add_argument("--bench-dir", type=Path, required=True)
    ap.add_argument("--xsec-dir", type=Path, required=True)
    ap.add_argument("--wp-json", type=Path, default=None, help="Optional s233_frozen_working_point.json (auto-discovered in --bench-dir)")
    ap.add_argument("--hit-anatomy-json", type=Path, default=None, help="Optional standalone 5-class hit anatomy JSON")
    ap.add_argument("--gsf-json", type=Path, default=None, help="Optional standalone GSF Moliere calibration JSON")
    ap.add_argument("--gamma-scan-json", type=Path, default=None, help="Optional standalone gamma homotopy scan JSON")
    ap.add_argument("--schemes", default="R0,S232-Opt,92edaf0d-Bi,M8-Math,M9-Hybrid,M10-Opt")
    ap.add_argument("--flagship", default="M10-Opt")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_S233_PLOTS_DIR)
    args = ap.parse_args(argv)

    def _load(
        p: Path, lbl: str, *, req_sr: bool = False, req_al: bool = False, req_ml: bool = False
    ) -> dict[str, Any]:
        d = json.loads(p.read_text(encoding="utf-8"))
        _assert_payload_safe(
            d, lbl, require_blinding_key=True,
            require_sr_rows_key=req_sr, require_zero_align_sr=req_al, require_ml_no_era_a_sr=req_ml,
        )
        return d

    def _load_opt(explicit: Path | None, auto_cand: Path, lbl: str, *, req_sr: bool = False, req_al: bool = False) -> dict[str, Any] | None:
        if explicit is not None:
            if not explicit.is_file():
                raise FileNotFoundError(f"Requested optional file not found for {lbl}: {explicit}")
            return _load(explicit, lbl, req_sr=req_sr, req_al=req_al)
        return _load(auto_cand, lbl, req_sr=req_sr, req_al=req_al) if auto_cand.is_file() else None

    align_p = _load(args.align_4way_json, "cli:align_4way", req_sr=True, req_al=True)
    align_params_p = _load_opt(
        args.align_params_json, args.align_4way_json.parent / "s233_ift_align_params.json",
        "cli:align_params", req_sr=True, req_al=True,
    )
    wp_p = _load_opt(args.wp_json, args.bench_dir / "s233_frozen_working_point.json", "cli:wp", req_sr=True)
    hit_p = _load_opt(args.hit_anatomy_json, args.bench_dir / "s233_ift_hit_5class_anatomy.json", "cli:hit_anatomy")
    gsf_p = _load_opt(args.gsf_json, args.bench_dir / "s233_gsf_moliere_calibration.json", "cli:gsf")
    gam_p = _load_opt(args.gamma_scan_json, args.bench_dir / "s233_gamma_homotopy_scan.json", "cli:gamma_scan")

    ab10_p = _load(args.bench_dir / "s233_ablation_10method.json", "cli:ablation10", req_sr=True)
    ml_p = _load(args.ml_dir / "s233_ml_hit_metrics.json", "cli:ml_metrics", req_sr=True, req_ml=True)
    g2_p = _load(args.bench_dir / "s233_gate2_and_rad_cr.json", "cli:gate2", req_sr=True)
    master_p = _load(args.xsec_dir / "s233_master_summary.json", "cli:master", req_sr=True)

    scheme_list = [canonicalize_s233_scheme_tag(s) for s in str(args.schemes).split(",") if s.strip()]
    flagship = canonicalize_s233_scheme_tag(args.flagship)

    bkg_by_scheme: dict[str, Mapping[str, Any]] = {}
    for sch in scheme_list:
        safe_t = sch.replace("-", "_")
        bkg_by_scheme[sch] = _load(args.xsec_dir / f"s233_bkg_9cat_{safe_t}.json", f"cli:bkg:{sch}", req_sr=True)

    flag_safe = flagship.replace("-", "_")
    xsec_35_opt = _load(args.xsec_dir / f"s233_xsec_{flag_safe}_35bin.json", f"cli:xsec35:{flagship}", req_sr=True)

    paths = export_all_s233_plots_and_tables(
        align_4way_payload=align_p,
        align_params_payload=align_params_p,
        wp_payload=wp_p,
        hit_anatomy_payload=hit_p,
        gsf_payload=gsf_p,
        ablation10_payload=ab10_p,
        ml_metrics_payload=ml_p,
        gamma_scan_payload=gam_p,
        gate2_payload=g2_p,
        bkg_by_scheme=bkg_by_scheme,
        master_payload=master_p,
        xsec_35_opt=xsec_35_opt,
        out_dir=args.out_dir,
    )
    print(f"[s233_plots] Exported {len(paths)} artifacts (10 PNGs + 8 TSVs + manifest) into {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
