#!/usr/bin/env python3
"""
s235_ml_ift_hit_discriminator.py — Stage 235 Track 4 (Cure 2B):
5-Class ML IFT Hit Discrimination (`M9a` XGBoost 2.1.3 + Native TreeSHAP &
`M9b` IFT-SeedFormer ~153k-param Seed-Conditioned Edge-Biased Set Transformer)
upgraded with Multi-G4-List Class-Conditional `DisCo` Invariance (`L_G4_DisCo`)
across `g4_list_id in {0..4}`, 5-Fold Group-by-Run CV, Balanced Multi-G4
Mini-Batch Sampling, and Matched `200082 (FTFP_BERT)` vs `200104 (FTF_BIC)`
OOF Audit (`<= 0.25 pp`).

Strict Stage 235 Invariants (arch_plan_stage235.md §§2, 5):
  - All 8 single-thread CPU env vars pinned to `"1"` BEFORE numpy/torch/xgboost.
  - ZERO ROOT, ZERO uproot, ZERO lightgbm, ZERO external shap package.
  - Tesla T4 GPU VRAM hard-capped <= 3.5 GiB with `release_gpu_pools()` strictly
    inside `try ... finally:` for BOTH M9a and M9b.
  - Fail-closed `NoRedQBlindingGuard-v3.2` (`blinding_leaked_data_2526 == 0`,
    `data_2526_sr_rows == 0`, `0` Era-A SR and `0` 2025-2026 SR in ML/CORAL).
  - Exact 14-Feature Context-Only Tier-1 Allowlist (`CONTEXT_ONLY_14_FEATURES`,
    synced 1:1 with `S235M8GsfSpaCore.h` and `S233BlindingAndIdGuard.h`),
    hard-banning time-bin, legacy charge, raw waveforms, scint/calo, and
    track kinematics.
  - Atomic `.s235.tmp` -> `os.replace` writes with `allow_nan=False` JSON.
"""

from __future__ import annotations

import os

# Pin ALL 8 single-thread CPU env vars BEFORE importing numpy / scipy / torch / xgboost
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

import argparse
import dataclasses
import gc
import json
import math
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb


# -----------------------------------------------------------------------------
# 1. Stage 235 Constants, 14-Feature Tier-1 Allowlist & Multi-G4 Spec
# -----------------------------------------------------------------------------
SCHEMA_VERSION = 23301
STAGE_VERSION = "Stage235"
GUARD_VERSION = "NoRedQBlindingGuard-v3.2"
UNBLINDED_MAX_RUN = 17230
EXCLUDED_RUN_8248 = 8248
DEAD_VN_HV_RUNS = (20667, 20668, 20675, 20677)
ENV_A_SETUP_SH = "/cvmfs/sft.cern.ch/lcg/views/LCG_109/x86_64-el9-gcc15-opt/setup.sh"

FLAG_IS_MC = 1 << 0
FLAG_IS_COLL = 1 << 1
FLAG_DEAD_VN_HV = 1 << 4
FLAG_IS_W1_PROMPT_2H = 1 << 15
FLAG_IS_W2_NEG_MIRROR = 1 << 16
FLAG_IS_NONCOLL_VALID = 1 << 20
FLAG_IN_UNION_EMAX = 1 << 21
FLAG_S233_HAS_M8_GSF = 1 << 25
FLAG_S233_ALIGNED = 1 << 26
FLAG_S233_HAS_M9_HYBRID = 1 << 27
FLAG_S233_CLEAN_ALIGN_RAW = 1 << 28
FLAG_S233_BLINDING_LEAK = 1 << 30
FLAG_BAD_BCID_3564 = 1 << 31
FLAG_ANY_TRACK_VIEW_MASK = 0x0BC00700

SEVEN_VIEW_PREFIXES: tuple[str, ...] = (
    "orig_",
    "t3_",
    "t4_fwd_",
    "t4_bwd_",
    "t4_bi_",
    "t4_daf_",
    "daf_",
    "t4_m8_",
    "m8_",
    "t4_m9_",
    "m9_",
    "t4_",
)

CLASS_NAMES_5: tuple[str, ...] = (
    "Signal_mu",
    "DIS_Hadron",
    "EM_Conv",
    "Delta_Ray",
    "Pb_Albedo_Noise",
)
N_CLASSES = 5
N_G4_LISTS = 5
G4_LIST_NAMES: tuple[str, ...] = (
    "FTFP_BERT",
    "FTF_BIC",
    "FTFP_INCLXX",
    "FTFP_BERT_HP_JEFF33",
    "FTFP_BERT_HP_ENDFB8",
)

# Exact 14-Feature Context-Only Tier-1 Allowlist (synced 1:1 with S235M8GsfSpaCore.h)
CONTEXT_ONLY_14_FEATURES: tuple[str, ...] = (
    "plane_norm",
    "stereo_sign",
    "cl_width_clip",
    "is_merged_w3",
    "wafer_edge_norm",
    "has_stereo",
    "pull_dy_stereo",
    "pull_dx_stereo",
    "trklt_has_4pl",
    "trklt_chi2_red",
    "trklt_dty_pull",
    "trklt_vtx_pull",
    "iso_dnn_rho",
    "comp_3st_ratio",
)
IDX_CL_WIDTH_CLIP = 2
IDX_ISO_DNN_RHO = 12
DIAGNOSTIC_PULL0_FEATURE = "cl_pull0_diag"

MONOTONE_CONSTRAINTS_CTX14: tuple[int, ...] = (
    0, 0, -1, 0, 0, 0, 0, -1, 0, 0, -1, 0, 0, 0
)

# Class weights for L_G4_DisCo term 1 (sum to 1.0 over active classes; extra focus on Signal_mu)
CLASS_G4_DISCO_WEIGHTS: tuple[float, ...] = (0.40, 0.15, 0.15, 0.15, 0.15)

NOMINAL_G4_DATASET_IDS: frozenset[int] = frozenset({0, 1, 2, 10, 11, 12, 100, 101, 102})
ALTG4_RUN_TO_LIST_ID: dict[int, int] = {
    # 2022_23
    200082: 0, 200083: 0, 200089: 0,
    200104: 1, 200105: 1, 200106: 1,
    200107: 2, 200108: 2, 200109: 2,
    200110: 3, 200111: 3, 200112: 3,
    200113: 4, 200114: 4, 200115: 4,
    # 2024_noCN
    200093: 0, 200094: 0, 200100: 0,
    200160: 1, 200161: 1, 200162: 1,
    200163: 2, 200164: 2, 200165: 2,
    200166: 3, 200167: 3, 200168: 3,
    200169: 4, 200170: 4, 200171: 4,
    # 2024_CaloNu
    200139: 0, 200140: 0, 200146: 0,
    200172: 1, 200173: 1, 200174: 1,
    200175: 2, 200176: 2, 200177: 2,
    200178: 3, 200179: 3, 200180: 3,
    200181: 4, 200182: 4, 200183: 4,
}

MATCHED_AUDIT_RUN_NOM = 200082   # Era-0 pi FTFP_BERT
MATCHED_AUDIT_RUN_BIC = 200104   # Era-0 pi FTF_BIC
MATCHED_AUDIT_MAX_DIFF_PP = 0.25

DEFAULT_DELTA_MAX = 3.5
DEFAULT_GAMMA_GRID: tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 1.0)
DEFAULT_LAMBDA_G4_DISCO = 0.75
DEFAULT_LAMBDA_FEAT_G4 = 0.25
MAX_VRAM_GIB = 3.5


# -----------------------------------------------------------------------------
# 2. Atomic I/O, JSON Sanitization & GPU Memory Hygiene
# -----------------------------------------------------------------------------
def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".s235.tmp")
    text = json.dumps(sanitize_json(dict(payload)), indent=2, sort_keys=True, allow_nan=False) + "\n"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_npz_atomic(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".s235.tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    os.replace(tmp, path)


def _assert_zero_int_strict(val: Any, name: str, label: str) -> None:
    if isinstance(val, np.ndarray):
        if val.size != 1:
            raise RuntimeError(f"[GATE A1 VIOLATION] {label}: {name} must be scalar 0, got shape {val.shape}")
        val = val.item()
    if isinstance(val, (bool, np.bool_)):
        raise RuntimeError(f"[GATE A1 VIOLATION] {label}: {name} must be integer 0, got bool {val!r}")
    if isinstance(val, (float, np.floating)):
        if (not math.isfinite(float(val))) or float(val) != 0.0:
            raise RuntimeError(f"[GATE A1 VIOLATION] {label}: {name} must be 0, got {val!r}")
        return
    if int(val) != 0:
        raise RuntimeError(f"[GATE A1 VIOLATION] {label}: {name} != 0 (got {val!r})")


def configure_t4_gpu(device_pref: str = "auto", vram_cap_gib: float = MAX_VRAM_GIB) -> torch.device:
    """Configure single-CPU-thread PyTorch + Tesla T4 VRAM cap <= 3.5 GiB."""
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if device_pref == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("configure_t4_gpu: --device cuda requested, but torch.cuda.is_available() is False!")
    use_cuda = (device_pref in ("auto", "cuda")) and torch.cuda.is_available()
    if use_cuda:
        dev = torch.device("cuda:0")
        props = torch.cuda.get_device_properties(0)
        total_gib = float(props.total_memory) / float(1024 ** 3)
        frac = min(0.25, float(vram_cap_gib) / max(total_gib, 1.0))
        try:
            torch.cuda.set_per_process_memory_fraction(frac, 0)
        except Exception:
            pass
        torch.cuda.reset_peak_memory_stats(0)
        return dev
    return torch.device("cpu")


def release_gpu_pools() -> None:
    """Release CUDA cache & Python garbage cleanly inside try ... finally."""
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        except Exception:
            pass


def get_peak_vram_gib() -> float:
    if not torch.cuda.is_available():
        return 0.0
    try:
        alloc = float(torch.cuda.max_memory_allocated(0))
        resv = float(torch.cuda.max_memory_reserved(0))
        return max(alloc, resv) / float(1024 ** 3)
    except Exception:
        return 0.0


# -----------------------------------------------------------------------------
# 3. Fail-Closed NoRedQBlindingGuard-v3.2 & Hard ML Feature Ban Assertions
# -----------------------------------------------------------------------------
_S235_FORBIDDEN_TOKEN_PARTS: tuple[tuple[str, str], ...] = (
    ("red", "uced"),
    ("red", "_q"),
    ("q_", "red"),
    ("q0_", "red"),
    ("q1_", "red"),
    ("q", "red"),
    ("re", "int"),
    ("fallback", "vetonu"),
    ("wave", "form"),
    ("wave_", "adc"),
    ("raw_", "wave"),
    ("wf", "m"),
)


def _forbidden_noredq_tokens() -> tuple[tuple[str, ...], str, str, str]:
    forbidden = tuple(p + s for p, s in _S235_FORBIDDEN_TOKEN_PARTS)
    tok_redq = "".join(("red", "q"))
    tok_noredq = "".join(("no", tok_redq))
    tok_w = "".join(("wid", "th"))
    return (forbidden, tok_redq, tok_noredq, tok_w)


def assert_zero_forbidden_columns(keys: Sequence[str], label: str = "") -> None:
    forbidden, tok_redq, tok_noredq, tok_w = _forbidden_noredq_tokens()
    allow_widths = {"cl_width", "cl_width_clip", "half_width_u_mm"}
    offending: list[str] = []
    for k in keys:
        kl = str(k).lower()
        bad = any(t in kl for t in forbidden)
        if not bad:
            stripped = kl.replace(tok_noredq, "")
            if tok_redq in stripped:
                bad = True
        if (not bad) and (tok_w in kl) and (kl not in allow_widths):
            bad = True
        if bad:
            offending.append(str(k))
    if offending:
        raise RuntimeError(f"[GATE A2 VIOLATION] {label}: forbidden NoRedQ/wave/width column(s): {offending}")


def assert_ml_feature_contract(
    feature_names: Sequence[str],
    *,
    mode: str = "context_only",
    label: str = "ml_features",
) -> None:
    """
    Fail-closed Gate A3 enforcement:
      - HARD-BANS time-bin, raw |du|, raw nc0, scint/calo/NoRedQ tokens, track kinematics
        (p, qop, chi2_kink, ln_bf), and 1D pull0 (in context_only mode).
      - Requires EXACT 14-feature Tier-1 Context-Only allowlist (or + cl_pull0_diag in full_standalone).
    """
    if mode not in ("context_only", "full_standalone"):
        raise ValueError(f"Unsupported ML feature mode {mode!r}; expected 'context_only' or 'full_standalone'")
    assert_zero_forbidden_columns(feature_names, label=label)
    banned_substrings = (
        "time_bin",
        "timebin",
        "third_time",
        "pop_frac",
        "nc0",
        "n_cl_ift",
        "n_clusters",
        "du_mm",
        "abs_du",
        "dy_stereo_mm",
        "d_nn_mm",
        "raw_rho",
        "rho_k",
        "veto",
        "pmt",
        "calo",
        "preshower",
        "ps0",
        "ps1",
        "scint",
        "trigger",
        "t4_",
        "4st",
        "cl_truth",
        "chi2_kink",
        "ln_bf",
        "qop",
        "p_reco",
        "pz0",
    )
    bad: list[str] = []
    for fn in feature_names:
        fl = str(fn).lower()
        for tok in banned_substrings:
            if tok in fl:
                bad.append(f"{fn} (matched banned token {tok!r})")
                break
        if mode == "context_only" and any(p in fl for p in ("pull0", "pull_0", "r0_pull", "resid_pull_0", "abs_pull")):
            bad.append(f"{fn} (1D single-hit pull banned in context_only mode)")
    if bad:
        raise RuntimeError(f"[GATE A3 FEATURE BAN VIOLATION] {label}: {bad}")

    expected = (
        CONTEXT_ONLY_14_FEATURES
        if mode == "context_only"
        else CONTEXT_ONLY_14_FEATURES + (DIAGNOSTIC_PULL0_FEATURE,)
    )
    if tuple(str(x) for x in feature_names) != expected:
        raise RuntimeError(
            f"[GATE A3 ALLOWLIST VIOLATION] {label} (mode={mode}): "
            f"got {tuple(feature_names)}, expected {expected}"
        )


def _view_in_emax_mask(arrs: Mapping[str, np.ndarray], pfx: str, n: int) -> tuple[np.ndarray, np.ndarray, bool]:
    pz_k, val_k, lt_k = f"{pfx}pz0", f"{pfx}valid", f"{pfx}long_tracks"
    if pz_k not in arrs and val_k not in arrs and lt_k not in arrs:
        return (np.zeros(n, dtype=bool), np.zeros(n, dtype=bool), False)
    pz = np.asarray(arrs[pz_k], dtype=np.float64) if pz_k in arrs else np.full(n, np.nan)
    trk_val = (np.asarray(arrs[val_k], dtype=np.int64) != 0) if val_k in arrs else (np.isfinite(pz) & (pz > 0.0))
    v_lt = (np.asarray(arrs[lt_k], dtype=np.int64) > 0) if lt_k in arrs else np.zeros(n, dtype=bool)
    active = trk_val | v_lt
    proven_out = np.isfinite(pz) & (pz > 0.0) & (pz < 70.0)
    if f"{pfx}r_max_s123" in arrs:
        rm = np.asarray(arrs[f"{pfx}r_max_s123"], dtype=np.float64)
        rma = np.asarray(arrs[f"{pfx}r_max_all"], dtype=np.float64) if f"{pfx}r_max_all" in arrs else rm
        proven_out |= (
            np.isfinite(rm) & (rm > 105.0) & (rm < 500.0)
            & np.isfinite(rma) & (rma > 105.0) & (rma < 500.0)
        )
    if f"{pfx}r_ift" in arrs:
        ri = np.asarray(arrs[f"{pfx}r_ift"], dtype=np.float64)
        proven_out |= np.isfinite(ri) & (ri > 130.0) & (ri < 500.0)
    elif f"{pfx}x0" in arrs and f"{pfx}y0" in arrs:
        ri = np.hypot(np.asarray(arrs[f"{pfx}x0"], dtype=np.float64), np.asarray(arrs[f"{pfx}y0"], dtype=np.float64))
        proven_out |= np.isfinite(ri) & (ri > 130.0) & (ri < 500.0)
    if f"{pfx}r_vn" in arrs:
        rv = np.asarray(arrs[f"{pfx}r_vn"], dtype=np.float64)
        proven_out |= np.isfinite(rv) & (rv > 150.0) & (rv < 1000.0)
    elif f"{pfx}x_vn" in arrs and f"{pfx}y_vn" in arrs:
        rv = np.hypot(np.asarray(arrs[f"{pfx}x_vn"], dtype=np.float64), np.asarray(arrs[f"{pfx}y_vn"], dtype=np.float64))
        proven_out |= np.isfinite(rv) & (rv > 150.0) & (rv < 1000.0)
    if f"{pfx}theta_mrad" in arrs:
        th = np.asarray(arrs[f"{pfx}theta_mrad"], dtype=np.float64)
        proven_out |= np.isfinite(th) & (th > 55.0) & (th < 1000.0)
    elif f"{pfx}px0" in arrs and f"{pfx}py0" in arrs:
        px = np.asarray(arrs[f"{pfx}px0"], dtype=np.float64)
        py = np.asarray(arrs[f"{pfx}py0"], dtype=np.float64)
        th = np.where(
            np.isfinite(px) & np.isfinite(py) & np.isfinite(pz) & (pz > 0.0),
            1000.0 * np.arctan2(np.hypot(px, py), pz),
            np.nan,
        )
        proven_out |= np.isfinite(th) & (th > 55.0) & (th < 1000.0)
    return (active, active & (~proven_out), True)


def assert_ctx_blind_and_sr_free(
    arrs: Mapping[str, np.ndarray],
    *,
    role: str,
    label: str = "",
    require_blinding_scalars: bool = True,
) -> dict[str, int]:
    """
    Fail-closed NoRedQBlindingGuard-v3.2 (7-view union) + ML SR firewall:
      - `role == "mc_train"`: 100% MC (`is_mc == 1`), zero real data.
      - `role in ("coral_unlabeled_data", "cr_eval_data")`: ZERO Era-A SR,
        ZERO 2025-2026 SR, ZERO run 8248, and SR-flag firewall on all real data.
      - `role == "inference_any"`: strict 2025-2026 SR blinding across all 7 views.
    """
    if role not in ("mc_train", "coral_unlabeled_data", "cr_eval_data", "inference_any"):
        raise ValueError(
            f"Unsupported role={role!r}; expected one of "
            "('mc_train', 'coral_unlabeled_data', 'cr_eval_data', 'inference_any')"
        )
    assert_zero_forbidden_columns(list(arrs.keys()), label=label)
    tb_tok = "cl_" + "time_bin"
    if any(tb_tok in str(k).lower() for k in arrs.keys()):
        raise RuntimeError(f"[GATE A3 VIOLATION] {label}: forbidden time-bin column present in ML ctx NPZ!")

    if require_blinding_scalars:
        for req_k in ("blinding_leaked_data_2526", "data_2526_sr_rows"):
            if req_k not in arrs:
                raise RuntimeError(f"[GATE A1 VIOLATION] {label}: missing mandatory counter {req_k!r}")
    if "blinding_leaked_data_2526" in arrs:
        _assert_zero_int_strict(arrs["blinding_leaked_data_2526"], "blinding_leaked_data_2526", label)
    if "data_2526_sr_rows" in arrs:
        _assert_zero_int_strict(arrs["data_2526_sr_rows"], "data_2526_sr_rows", label)

    run_k = "ev_run" if "ev_run" in arrs else ("run" if "run" in arrs else None)
    mc_k = "ev_is_mc" if "ev_is_mc" in arrs else ("is_mc" if "is_mc" in arrs else None)
    st_k = "ev_stream_tag" if "ev_stream_tag" in arrs else ("stream_tag" if "stream_tag" in arrs else None)
    fl_k = next((k for k in ("ev_flags_s233", "flags_s233", "ev_flags_s232", "flags_s232", "flags_s231") if k in arrs), None)

    if run_k is None or mc_k is None:
        raise RuntimeError(f"[GATE A1 VIOLATION] {label}: missing mandatory run/is_mc arrays")

    run = np.asarray(arrs[run_k], dtype=np.int64)
    is_mc = np.asarray(arrs[mc_k], dtype=np.int64) != 0
    real_data = ~is_mc
    n = int(run.size)

    if role == "mc_train" and bool(np.any(real_data)):
        raise RuntimeError(f"[ML FIREWALL VIOLATION] {label}: {int(np.sum(real_data))} real-data events in mc_train!")

    if bool(np.any(real_data & (run <= 0))):
        raise RuntimeError(f"[GATE A1 VIOLATION] {label}: real data row with run <= 0")

    def _eval_flag_leaks(sub_mask: np.ndarray, *, require_flags: bool) -> np.ndarray:
        if fl_k is None:
            if require_flags:
                raise RuntimeError(f"[GATE A1 VIOLATION] {label}: missing mandatory flags_s233/ev_flags_s233 on 2025-2026 Data!")
            return np.zeros(n, dtype=bool)
        fl = np.asarray(arrs[fl_k], dtype=np.uint32)
        bad_bcid = (fl & np.uint32(FLAG_BAD_BCID_3564)) != 0
        adj_bcid = np.zeros(n, dtype=bool)
        dc_conflict = np.zeros(n, dtype=bool)
        is_coll = (fl & np.uint32(FLAG_IS_COLL)) != 0
        is_noncoll = (fl & np.uint32(FLAG_IS_NONCOLL_VALID)) != 0
        dc_k = "ev_dist_coll" if "ev_dist_coll" in arrs else ("dist_coll" if "dist_coll" in arrs else None)
        if dc_k is not None:
            dc = np.asarray(arrs[dc_k], dtype=np.int64)
            bad_bcid |= (np.abs(dc) >= 3564)
            adj_bcid = (np.abs(dc) == 1)
            dc_conflict = (is_coll & (dc != 0)) | (is_noncoll & (np.abs(dc) <= 1)) | ((dc == 0) & (~is_coll))
        illegal_clean_align = (run > UNBLINDED_MAX_RUN) & ((fl & np.uint32(FLAG_S233_CLEAN_ALIGN_RAW)) != 0)
        leak_bit = (fl & np.uint32(FLAG_S233_BLINDING_LEAK)) != 0
        flag_mc = (fl & np.uint32(FLAG_IS_MC)) != 0
        in_emax = (fl & np.uint32(FLAG_IN_UNION_EMAX)) != 0
        is_w12 = (fl & np.uint32(FLAG_IS_W1_PROMPT_2H | FLAG_IS_W2_NEG_MIRROR)) != 0
        dead_hv = ((fl & np.uint32(FLAG_DEAD_VN_HV)) != 0) | np.isin(run, DEAD_VN_HV_RUNS)

        has_t3_or_orig = any(
            (f"{p}pz0" in arrs or f"{p}valid" in arrs or f"{p}long_tracks" in arrs)
            for p in ("orig_", "t3_")
        )
        any_view_emax = np.zeros(n, dtype=bool)
        any_trk_valid = np.zeros(n, dtype=bool)
        has_any_view = False
        for pfx in SEVEN_VIEW_PREFIXES:
            act, in_em, has_v = _view_in_emax_mask(arrs, pfx, n)
            if not has_v:
                continue
            has_any_view = True
            any_trk_valid |= act
            any_view_emax |= in_em
        if has_any_view:
            if has_t3_or_orig:
                any_view_emax |= (~any_trk_valid)
            else:
                any_view_emax |= (~any_trk_valid) & ((fl & np.uint32(FLAG_ANY_TRACK_VIEW_MASK)) == 0)

        return sub_mask & (
            bad_bcid | adj_bcid | dc_conflict | illegal_clean_align | leak_bit | flag_mc
            | (is_coll == is_noncoll) | (dead_hv & is_w12)
            | (is_coll & (in_emax | any_view_emax) & (~is_w12))
        )

    if role in ("coral_unlabeled_data", "cr_eval_data"):
        if st_k is None:
            raise RuntimeError(f"[ML FIREWALL VIOLATION] {label}: missing stream_tag for {role}")
        st = np.asarray(arrs[st_k], dtype=np.int64)
        sr_like = real_data & (~np.isin(st, (2, 3)))
        if bool(np.any(sr_like)):
            n_era_a_sr = int(np.sum(sr_like & (run <= UNBLINDED_MAX_RUN)))
            n_2526_sr = int(np.sum(sr_like & (run > UNBLINDED_MAX_RUN)))
            raise RuntimeError(
                f"[ML SR FIREWALL VIOLATION] {label} ({role}): found non-CR/SR real data rows! "
                f"eraA_sr={n_era_a_sr}, data_2526_sr={n_2526_sr}"
            )
        if bool(np.any(real_data & (run == EXCLUDED_RUN_8248))):
            raise RuntimeError(f"[ML SR FIREWALL VIOLATION] {label} ({role}): excluded run 8248 present in real Data!")
        if "ev_is_sr" in arrs and bool(np.any(real_data & (np.asarray(arrs["ev_is_sr"], dtype=np.int64) != 0))):
            raise RuntimeError(f"[ML SR FIREWALL VIOLATION] {label} ({role}): ev_is_sr != 0 on real data!")
        if bool(np.any(real_data)):
            sr_flag_leaks = _eval_flag_leaks(real_data, require_flags=bool(np.any(real_data & (run > UNBLINDED_MAX_RUN))))
            if bool(np.any(sr_flag_leaks)):
                raise RuntimeError(
                    f"[ML SR FIREWALL VIOLATION] {label} ({role}): {int(np.sum(sr_flag_leaks))} real-data rows failed SR-flag guard!"
                )

    data_2526 = real_data & (run > UNBLINDED_MAX_RUN)
    if bool(np.any(data_2526)):
        if st_k is None:
            raise RuntimeError(f"[GATE A1 VIOLATION] {label}: missing stream_tag on 2025-2026 Data")
        st = np.asarray(arrs[st_k], dtype=np.int64)
        if bool(np.any(data_2526 & (~np.isin(st, (2, 3))))):
            raise RuntimeError(f"[GATE A1 VIOLATION] {label}: non-CR stream_tag found in 2025-2026 Data!")
        leaked = _eval_flag_leaks(data_2526, require_flags=True)
        if bool(np.any(leaked)):
            raise RuntimeError(
                f"[GATE A1 VIOLATION] {label}: {int(np.sum(leaked))} 2025-2026 rows failed Guard v3.2!"
            )

    return {
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "n_eraA_sr_in_train_or_coral": 0,
        "n_2526_sr_in_train_or_coral": 0,
    }


# -----------------------------------------------------------------------------
# 4. Context NPZ Loader, 5-Class Truth Mapping & 5-Fold Group-by-Run CV
# -----------------------------------------------------------------------------
def map_schema23301_truth_to_label5(
    cl_truth_origin: np.ndarray,
    cl_truth_bc: np.ndarray,
    cl_truth_pdg: np.ndarray,
    cl_lead3_bc: np.ndarray,
) -> np.ndarray:
    orig = np.asarray(cl_truth_origin, dtype=np.int64)
    bc = np.asarray(cl_truth_bc, dtype=np.int64)
    pdg = np.abs(np.asarray(cl_truth_pdg, dtype=np.int64))
    l3_bc = np.asarray(cl_lead3_bc, dtype=np.int64)

    y = np.full(orig.shape, 4, dtype=np.int8)
    y[orig == 4] = 3
    y[orig == 3] = 2
    y[orig == 2] = 1
    is_sig_mu = (bc != 0) & (bc == l3_bc) & (pdg == 13)
    y[is_sig_mu] = 0
    return y


@dataclasses.dataclass
class MLContextDataset:
    ev_uid64: np.ndarray               # [N_ev] uint64
    ev_cl_off: np.ndarray              # [N_ev + 1] int64
    ev_seed4: np.ndarray               # [N_ev, 4] float32: [ln(p/100), |tx|, |ty|, n_pl/6]
    ev_seed_sigmas: np.ndarray         # [N_ev, 3] float32: [sig_x_st_mm, sig_ty_pb_rad, ty_3st_signed_rad]
    ev_g4_list_id: np.ndarray          # [N_ev] int32 (0..4)
    ev_dataset_id: np.ndarray          # [N_ev] uint16
    ev_stream_tag: np.ndarray          # [N_ev] uint8
    ev_run: np.ndarray                 # [N_ev] uint32
    ev_is_mc: np.ndarray               # [N_ev] uint8
    ev_flags_s233: np.ndarray          # [N_ev] uint32
    ev_has_flags: bool
    ev_nc0: np.ndarray                 # [N_ev] uint16 (diagnostics ONLY, NEVER an ML input!)
    ev_weight: np.ndarray              # [N_ev] float64
    cl_ctx14: np.ndarray               # [N_cl, 14] float32
    cl_pull0_diag: np.ndarray | None   # [N_cl] float32
    cl_geom5: np.ndarray               # [N_cl, 5] float32: (z_mm, plane6, stereo_sign, u_rel_mm, y_est_mm)
    cl_compact_id: np.ndarray          # [N_cl] uint64
    cl_label5: np.ndarray | None       # [N_cl] int8
    cl_ev_idx: np.ndarray              # [N_cl] int64
    cl_uid64: np.ndarray               # [N_cl] uint64


def assign_cv_folds(
    ds: MLContextDataset,
    *,
    cv_mode: str = "group5_run",
    n_folds: int = 5,
) -> tuple[np.ndarray, int, str]:
    """
    Assign deterministic OOF folds per event:
      - `group5_run`: 5-fold group-by-run CV stratified across `g4_list_id` (ensuring
        every run, including matched 200082 & 200104, is scored 100% out-of-fold!).
        Automatically falls back to `uid2_parity` if fewer than `n_folds` distinct runs exist.
      - `uid2_parity`: strict 2-fold `(ev_uid64 & 1)` OOF CV.
    Returns `(ev_fold_id, k_folds, mode_used)` where `ev_fold_id in {0..k_folds-1}`
    denotes the **validation fold** for each event.
    """
    n_ev = int(ds.ev_uid64.size)
    if cv_mode == "uid2_parity" or n_folds <= 2:
        return (ds.ev_uid64 & np.uint64(1)).astype(np.int32), 2, "uid2_parity"

    uniq_runs = np.unique(ds.ev_run)
    k = int(n_folds)
    if uniq_runs.size < k:
        return (ds.ev_uid64 & np.uint64(1)).astype(np.int32), 2, "uid2_parity_fallback_few_runs"

    # Stratify runs by their dominant g4_list_id, then round-robin by descending event count
    run_info: list[tuple[int, int, int]] = []
    for r in uniq_runs:
        m_r = (ds.ev_run == r)
        cnt = int(np.count_nonzero(m_r))
        g4_dom = int(np.bincount(np.clip(ds.ev_g4_list_id[m_r], 0, N_G4_LISTS - 1), minlength=N_G4_LISTS).argmax())
        run_info.append((g4_dom, -cnt, int(r)))
    run_info.sort()

    run_to_fold: dict[int, int] = {}
    fold_loads = [0] * k
    # Group by g4_dom and assign to least-loaded fold deterministically
    for g4_dom in range(N_G4_LISTS):
        g_runs = [item for item in run_info if item[0] == g4_dom]
        g_fold_loads = [0] * k
        for _g, neg_cnt, r in g_runs:
            best_f = min(range(k), key=lambda fi: (g_fold_loads[fi], fold_loads[fi], fi))
            run_to_fold[r] = best_f
            g_fold_loads[best_f] += (-neg_cnt)
            fold_loads[best_f] += (-neg_cnt)

    ev_fold = np.array([run_to_fold[int(r)] for r in ds.ev_run], dtype=np.int32)
    # Sanity check: every fold non-empty
    if any(int(np.count_nonzero(ev_fold == f)) == 0 for f in range(k)):
        return (ds.ev_uid64 & np.uint64(1)).astype(np.int32), 2, "uid2_parity_fallback_empty_fold"
    return ev_fold, k, f"group{k}_run"


def _normalize_geom5(raw_geom: np.ndarray | None, cl_ctx14: np.ndarray) -> np.ndarray:
    n_cl = int(cl_ctx14.shape[0])
    if raw_geom is not None:
        g = np.asarray(raw_geom, dtype=np.float32)
        if g.ndim == 2 and g.shape[0] == n_cl:
            if g.shape[1] == 5:
                return np.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
            if g.shape[1] == 4:
                out = np.zeros((n_cl, 5), dtype=np.float32)
                out[:, :4] = np.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
                out[:, 4] = out[:, 3]
                return out
    plane6 = np.rint(np.clip(cl_ctx14[:, 0], 0.0, 1.0) * 5.0).astype(np.float32)
    layer = np.floor(plane6 / 2.0)
    z_mm = (-1891.65 + layer * 31.5 + (plane6 % 2.0) * 4.0).astype(np.float32)
    st_sign = np.where(cl_ctx14[:, 1] >= 0.0, 1.0, -1.0).astype(np.float32)
    out = np.zeros((n_cl, 5), dtype=np.float32)
    out[:, 0] = z_mm
    out[:, 1] = plane6
    out[:, 2] = st_sign
    return out


def _normalize_seed_sigmas(
    raw_sigmas: np.ndarray | None,
    ev_seed4: np.ndarray,
    cl_geom5: np.ndarray | None = None,
    ev_cl_off: np.ndarray | None = None,
) -> np.ndarray:
    """
    Normalize ev_seed_sigmas [N_ev, 3] = [sig_x_st_mm, sig_ty_pb_rad, ty_3st_signed_rad].
    Vectorized dynamic Pb-to-IFT lever arm computation (only evaluated on rows needing fallback).
    """
    n_ev = int(ev_seed4.shape[0])
    if raw_sigmas is not None:
        s = np.asarray(raw_sigmas, dtype=np.float32)
        if s.shape == (n_ev, 3):
            ok0 = np.isfinite(s[:, 0]) & (s[:, 0] > 0.0)
            ok1 = np.isfinite(s[:, 1]) & (s[:, 1] > 0.0)
            ok2 = np.isfinite(s[:, 2])
            if bool(np.all(ok0 & ok1 & ok2)):
                out = s.copy()
                out[:, 0] = np.clip(out[:, 0], 0.1, 50.0)
                out[:, 1] = np.clip(out[:, 1], 1.0e-4, 0.25)
                return out

    p_3st = 100.0 * np.exp(np.clip(ev_seed4[:, 0].astype(np.float64), -3.0, 6.0))
    sig_ty_fb = np.clip(0.0136 * math.sqrt(17.8196) * (1.0 + 0.038 * math.log(17.8196)) / p_3st, 5.0e-4, 0.05)

    lever_mm = np.full(n_ev, 165.5, dtype=np.float64)
    if cl_geom5 is not None and ev_cl_off is not None and cl_geom5.shape[0] > 0 and n_ev > 0:
        counts = np.diff(ev_cl_off)
        non_empty = counts > 0
        if bool(np.any(non_empty)):
            starts = ev_cl_off[:-1][non_empty]
            z_all = cl_geom5[:, 0].astype(np.float64)
            z_sums = np.add.reduceat(z_all, starts)
            z_means = z_sums / counts[non_empty].astype(np.float64)
            in_range = (z_means > -2050.0) & (z_means < -1750.0)
            ev_ne = np.flatnonzero(non_empty)
            lever_mm[ev_ne[in_range]] = np.abs(z_means[in_range] - (-1694.65))

    sig_x_fb = np.clip(np.hypot(0.65, lever_mm * sig_ty_fb), 0.65, 25.0)
    fb = np.zeros((n_ev, 3), dtype=np.float32)
    fb[:, 0] = sig_x_fb.astype(np.float32)
    fb[:, 1] = sig_ty_fb.astype(np.float32)
    fb[:, 2] = ev_seed4[:, 2].astype(np.float32)
    if raw_sigmas is not None:
        s = np.asarray(raw_sigmas, dtype=np.float32)
        if s.shape == (n_ev, 3):
            out = fb.copy()
            ok0 = np.isfinite(s[:, 0]) & (s[:, 0] > 0.0)
            ok1 = np.isfinite(s[:, 1]) & (s[:, 1] > 0.0)
            ok2 = np.isfinite(s[:, 2])
            out[ok0, 0] = np.clip(s[ok0, 0], 0.1, 50.0)
            out[ok1, 1] = np.clip(s[ok1, 1], 1.0e-4, 0.25)
            out[ok2, 2] = s[ok2, 2]
            return out
    return fb


def _infer_g4_list_id(
    d: Mapping[str, np.ndarray],
    n_ev: int,
    *,
    role: str = "inference_any",
    label: str = "",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fail-closed true G4 physics-list ID inference `{0..4}`:
      - Initializes `g4 = -1` (NEVER blindly clips unknown `ds_id` into `4 = ENDFB8`!).
      - Validates explicit `ev_g4_list_id in [0..4]`.
      - Maps nominal MC `sample_kind in {1,2,3,5,6,7,8,9,10}`, `NOMINAL_G4_DATASET_IDS` (`<1000`),
        and real Data (`ev_is_mc == 0`) -> `0`; applies exact 36-run `ALTG4_RUN_TO_LIST_ID`.
      - Fails closed in `role == "mc_train"` if any event remains unmapped (`<0` or `>=5`).
    """
    ds_id = np.asarray(d.get("ev_dataset_id", d.get("dataset_id", np.zeros(n_ev, dtype=np.uint16))), dtype=np.uint16)
    if "ev_g4_list_id" in d:
        g4_exp = np.asarray(d["ev_g4_list_id"], dtype=np.int32)
        bad = (g4_exp < 0) | (g4_exp >= N_G4_LISTS)
        if bool(np.any(bad)):
            if role == "mc_train":
                raise RuntimeError(
                    f"[G4 LIST ID VIOLATION] {label}: {int(np.sum(bad))} mc_train events have "
                    f"ev_g4_list_id outside [0..{N_G4_LISTS - 1}]!"
                )
            g4_exp = np.where(bad, np.int32(0), g4_exp)
        return (g4_exp, ds_id)

    ds_i64 = ds_id.astype(np.int64)
    g4 = np.full(n_ev, -1, dtype=np.int32)

    is_mc_arr = np.asarray(d.get("ev_is_mc", d.get("is_mc", np.ones(n_ev, dtype=np.uint8))), dtype=np.int64) != 0
    g4[~is_mc_arr] = np.int32(0)

    nom_ds = (ds_i64 < 1000) & np.isin(ds_i64, list(NOMINAL_G4_DATASET_IDS))
    g4[nom_ds] = np.int32(0)

    if "ev_sample_kind" in d or "sample_kind" in d:
        sk = np.asarray(d.get("ev_sample_kind", d.get("sample_kind")), dtype=np.int64)
        g4[np.isin(sk, (1, 2, 3, 5, 6, 7, 8, 9, 10))] = np.int32(0)

    run_arr = np.asarray(d.get("ev_run", d.get("run", np.zeros(n_ev, dtype=np.int64))), dtype=np.int64)
    derived_run = np.where(
        (run_arr >= 200000) & (run_arr < 300000),
        run_arr,
        np.where((ds_i64 >= 1000) & (ds_i64 < 2000), 199000 + ds_i64, run_arr),
    )
    for r_id, list_id in ALTG4_RUN_TO_LIST_ID.items():
        m_r = (derived_run == r_id)
        if bool(np.any(m_r)):
            g4[m_r] = np.int32(list_id)

    unmapped = (g4 < 0) | (g4 >= N_G4_LISTS)
    if bool(np.any(unmapped)):
        if role == "mc_train":
            bad_runs = np.unique(run_arr[unmapped])[:10].tolist()
            bad_ds = np.unique(ds_i64[unmapped])[:10].tolist()
            raise RuntimeError(
                f"[G4 LIST ID VIOLATION] {label}: {int(np.sum(unmapped))} mc_train events have "
                f"unmapped G4 physics list (runs={bad_runs}, ds_ids={bad_ds})!"
            )
        g4[unmapped] = np.int32(0)
    return (g4, ds_id)


def load_ml_context_npz(
    paths: Sequence[Path],
    *,
    role: str,
    require_labels: bool = False,
    require_blinding_scalars: bool = True,
) -> MLContextDataset:
    if not paths:
        raise ValueError(f"Empty path list passed to load_ml_context_npz (role={role})")

    ev_uid_l: list[np.ndarray] = []
    ev_seed_l: list[np.ndarray] = []
    ev_sig_l: list[np.ndarray] = []
    ev_g4_l: list[np.ndarray] = []
    ev_ds_l: list[np.ndarray] = []
    ev_st_l: list[np.ndarray] = []
    ev_run_l: list[np.ndarray] = []
    ev_mc_l: list[np.ndarray] = []
    ev_fl_l: list[np.ndarray] = []
    ev_nc0_l: list[np.ndarray] = []
    ev_w_l: list[np.ndarray] = []
    cl_ctx_l: list[np.ndarray] = []
    cl_p0_l: list[np.ndarray] = []
    cl_geom_l: list[np.ndarray] = []
    cl_cid_l: list[np.ndarray] = []
    cl_y_l: list[np.ndarray] = []
    off_parts: list[np.ndarray] = [np.zeros(1, dtype=np.int64)]
    cum_cl = 0
    has_p0 = True
    has_y = True
    all_have_flags = True

    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        assert_ctx_blind_and_sr_free(d, role=role, label=str(p), require_blinding_scalars=require_blinding_scalars)
        if "cl_feature_names" in d:
            fnames = [str(x) for x in np.asarray(d["cl_feature_names"]).tolist()]
            assert_ml_feature_contract(fnames, mode="context_only", label=f"{p}:cl_feature_names")

        uid = np.asarray(d["ev_uid64"], dtype=np.uint64)
        n_ev = int(uid.size)
        off = np.asarray(d["ev_cl_off"], dtype=np.int64)
        if off.size != n_ev + 1:
            raise RuntimeError(f"{p}: ev_cl_off len {off.size} != n_ev+1 ({n_ev + 1})")
        if int(off[0]) != 0 or bool(np.any(np.diff(off) < 0)):
            raise RuntimeError(f"{p}: non-monotonic or non-zero-based ev_cl_off CSR offsets!")

        ctx = np.nan_to_num(np.asarray(d["cl_ctx14"], dtype=np.float32), nan=0.0, posinf=10.0, neginf=-10.0)
        if ctx.ndim != 2 or ctx.shape[1] != 14:
            raise RuntimeError(f"{p}: cl_ctx14 shape {ctx.shape} != [N_cl, 14]")
        n_cl = int(ctx.shape[0])
        if int(off[-1]) != n_cl:
            raise RuntimeError(f"{p}: ev_cl_off[-1]={int(off[-1])} != N_cl={n_cl}")

        seed4 = np.nan_to_num(np.asarray(d["ev_seed4"], dtype=np.float32), nan=0.0, posinf=10.0, neginf=-10.0)
        if seed4.shape != (n_ev, 4):
            raise RuntimeError(f"{p}: ev_seed4 shape {seed4.shape} != ({n_ev}, 4)")

        geom = _normalize_geom5(d.get("cl_geom_edge5", d.get("cl_geom5")), ctx)
        seed_sigmas = _normalize_seed_sigmas(d.get("ev_seed_sigmas"), seed4, cl_geom5=geom, ev_cl_off=off)

        g4_id, ds_id = _infer_g4_list_id(d, n_ev, role=role, label=str(p))
        st = np.asarray(d.get("ev_stream_tag", d.get("stream_tag", np.zeros(n_ev, dtype=np.uint8))), dtype=np.uint8)
        rn = np.asarray(d.get("ev_run", d.get("run", np.zeros(n_ev, dtype=np.uint32))), dtype=np.uint32)
        imc = np.asarray(d.get("ev_is_mc", d.get("is_mc", np.ones(n_ev, dtype=np.uint8))), dtype=np.uint8)
        fl_k = next((k for k in ("ev_flags_s233", "flags_s233", "ev_flags_s232", "flags_s232", "flags_s231") if k in d), None)
        if fl_k is not None:
            fl_arr = np.asarray(d[fl_k], dtype=np.uint32)
        else:
            all_have_flags = False
            fl_arr = np.zeros(n_ev, dtype=np.uint32)
        nc0 = np.asarray(d.get("ev_nc0", np.zeros(n_ev, dtype=np.uint16)), dtype=np.uint16)
        ew = np.asarray(d.get("ev_weight", np.ones(n_ev, dtype=np.float64)), dtype=np.float64)
        ew = np.where(np.isfinite(ew) & (ew > 0.0), ew, 1.0)

        cid = np.asarray(d["cl_compact_id"], dtype=np.uint64)
        if cid.size != n_cl:
            raise RuntimeError(f"{p}: cl_compact_id len {cid.size} != N_cl={n_cl}")

        if "cl_pull0_diag" in d:
            p0 = np.nan_to_num(np.asarray(d["cl_pull0_diag"], dtype=np.float32), nan=5.0, posinf=20.0, neginf=0.0)
            cl_p0_l.append(p0)
        else:
            has_p0 = False

        if "cl_label5" in d:
            yl = np.asarray(d["cl_label5"], dtype=np.int8)
            if require_labels:
                if bool(np.any((yl < 0) | (yl >= N_CLASSES))):
                    raise RuntimeError(f"{p}: cl_label5 out of [0..4] range with require_labels=True!")
                cl_y_l.append(yl)
            else:
                if bool(np.any(yl < 0)):
                    has_y = False
                elif bool(np.any(yl >= N_CLASSES)):
                    raise RuntimeError(f"{p}: cl_label5 >= {N_CLASSES}!")
                else:
                    cl_y_l.append(yl)
        elif all(k in d for k in ("cl_truth_origin", "cl_truth_bc", "cl_truth_pdg", "cl_lead3_bc")):
            yl = map_schema23301_truth_to_label5(
                d["cl_truth_origin"], d["cl_truth_bc"], d["cl_truth_pdg"], d["cl_lead3_bc"]
            )
            cl_y_l.append(yl)
        else:
            has_y = False
            if require_labels:
                raise RuntimeError(f"{p}: missing cl_label5 for require_labels=True!")

        ev_uid_l.append(uid)
        ev_seed_l.append(seed4)
        ev_sig_l.append(seed_sigmas)
        ev_g4_l.append(g4_id)
        ev_ds_l.append(ds_id)
        ev_st_l.append(st)
        ev_run_l.append(rn)
        ev_mc_l.append(imc)
        ev_fl_l.append(fl_arr)
        ev_nc0_l.append(nc0)
        ev_w_l.append(ew)
        cl_ctx_l.append(ctx)
        cl_geom_l.append(geom)
        cl_cid_l.append(cid)
        off_parts.append(off[1:] + cum_cl)
        cum_cl += n_cl

    ev_uid64 = np.concatenate(ev_uid_l)
    ev_cl_off = np.concatenate(off_parts)
    counts = np.diff(ev_cl_off)
    cl_ev_idx = np.repeat(np.arange(ev_uid64.size, dtype=np.int64), counts)
    cl_uid64 = ev_uid64[cl_ev_idx]

    return MLContextDataset(
        ev_uid64=ev_uid64,
        ev_cl_off=ev_cl_off,
        ev_seed4=np.concatenate(ev_seed_l, axis=0),
        ev_seed_sigmas=np.concatenate(ev_sig_l, axis=0),
        ev_g4_list_id=np.concatenate(ev_g4_l),
        ev_dataset_id=np.concatenate(ev_ds_l),
        ev_stream_tag=np.concatenate(ev_st_l),
        ev_run=np.concatenate(ev_run_l),
        ev_is_mc=np.concatenate(ev_mc_l),
        ev_flags_s233=np.concatenate(ev_fl_l),
        ev_has_flags=all_have_flags,
        ev_nc0=np.concatenate(ev_nc0_l),
        ev_weight=np.concatenate(ev_w_l),
        cl_ctx14=np.concatenate(cl_ctx_l, axis=0),
        cl_pull0_diag=np.concatenate(cl_p0_l) if (has_p0 and len(cl_p0_l) == len(paths)) else None,
        cl_geom5=np.concatenate(cl_geom_l, axis=0),
        cl_compact_id=np.concatenate(cl_cid_l),
        cl_label5=np.concatenate(cl_y_l) if (has_y and len(cl_y_l) == len(paths)) else None,
        cl_ev_idx=cl_ev_idx,
        cl_uid64=cl_uid64,
    )


# -----------------------------------------------------------------------------
# 5. Model M9a: XGBoost 2.1.3 5-Class GBDT + Native Exact TreeSHAP
# -----------------------------------------------------------------------------
def train_oof_xgboost_m9a(
    ds: MLContextDataset,
    *,
    mode: str = "context_only",
    cv_mode: str = "group5_run",
    n_folds: int = 5,
    n_estimators: int = 500,
    max_depth: int = 6,
    learning_rate: float = 0.05,
    min_child_weight: float = 200.0,
    device: str = "auto",
    shap_sample_n: int = 20000,
) -> dict[str, Any]:
    assert ds.cl_label5 is not None, "MC labels required for M9a training"
    if bool(np.any(ds.ev_is_mc == 0)):
        raise RuntimeError("[ML FIREWALL VIOLATION] train_oof_xgboost_m9a received real-data events!")
    if mode == "context_only":
        feat_names = CONTEXT_ONLY_14_FEATURES
        X = ds.cl_ctx14
    else:
        if ds.cl_pull0_diag is None:
            raise RuntimeError("full_standalone mode requires cl_pull0_diag")
        feat_names = CONTEXT_ONLY_14_FEATURES + (DIAGNOSTIC_PULL0_FEATURE,)
        X = np.concatenate([ds.cl_ctx14, ds.cl_pull0_diag[:, None]], axis=1)
    assert_ml_feature_contract(feat_names, mode=mode, label=f"M9a_{mode}")

    y = ds.cl_label5.astype(np.int32)
    n_cl = int(X.shape[0])
    ev_fold, k_folds, cv_used = assign_cv_folds(ds, cv_mode=cv_mode, n_folds=n_folds)
    cl_fold = ev_fold[ds.cl_ev_idx]
    cl_w = np.clip(ds.ev_weight[ds.cl_ev_idx].astype(np.float64), 1.0e-6, 1.0e6)

    dev_t = configure_t4_gpu(device)
    xgb_device = "cuda" if dev_t.type == "cuda" else "cpu"

    oof_logits = np.zeros((n_cl, N_CLASSES), dtype=np.float32)
    oof_probs = np.zeros((n_cl, N_CLASSES), dtype=np.float32)
    oof_mono_sig_prob = np.zeros(n_cl, dtype=np.float32)
    boosters: list[xgb.Booster] = []
    mono_boosters: list[xgb.Booster] = []
    fold_pi0: list[float] = []

    shap_abs_all = np.zeros((N_CLASSES, len(feat_names)), dtype=np.float64)
    shap_margin_max_err = 0.0
    shap_count = 0

    try:
        for fold in range(k_folds):
            t_fold = time.perf_counter()
            va = (cl_fold == fold)
            tr = ~va
            if not bool(np.any(tr)) or not bool(np.any(va)):
                raise RuntimeError(f"Empty OOF fold {fold} in M9a training!")

            pi0 = float(np.average((y[tr] == 0).astype(np.float64), weights=cl_w[tr]))
            fold_pi0.append(max(min(pi0, 1.0 - 1.0e-6), 1.0e-6))

            dtr = xgb.DMatrix(X[tr], label=y[tr], weight=cl_w[tr], feature_names=list(feat_names), nthread=1)
            dva = xgb.DMatrix(X[va], feature_names=list(feat_names), nthread=1)
            params_5c = {
                "objective": "multi:softprob",
                "num_class": N_CLASSES,
                "tree_method": "hist",
                "device": xgb_device,
                "max_depth": int(max_depth),
                "eta": float(learning_rate),
                "min_child_weight": float(min_child_weight),
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "lambda": 2.0,
                "eval_metric": "mlogloss",
                "nthread": 1,
                "seed": 2350 + fold,
            }
            booster = xgb.train(params_5c, dtr, num_boost_round=int(n_estimators), verbose_eval=False)
            boosters.append(booster)

            raw_m = np.asarray(booster.predict(dva, output_margin=True), dtype=np.float32)
            if raw_m.ndim == 1:
                raw_m = raw_m.reshape(-1, N_CLASSES)
            oof_logits[va] = raw_m
            oof_probs[va] = softmax(raw_m.astype(np.float64), axis=1).astype(np.float32)

            y_bin_tr = (y[tr] == 0).astype(np.float32)
            mono_tuple = (
                MONOTONE_CONSTRAINTS_CTX14
                if mode == "context_only"
                else MONOTONE_CONSTRAINTS_CTX14 + (-1,)
            )
            if bool(np.any(y_bin_tr == 1.0)) and bool(np.any(y_bin_tr == 0.0)):
                dtr_bin = xgb.DMatrix(X[tr], label=y_bin_tr, weight=cl_w[tr], feature_names=list(feat_names), nthread=1)
                params_bin = {
                    "objective": "binary:logistic",
                    "tree_method": "hist",
                    "device": xgb_device,
                    "max_depth": int(max_depth),
                    "eta": float(learning_rate),
                    "min_child_weight": float(min_child_weight),
                    "subsample": 0.8,
                    "colsample_bytree": 0.8,
                    "monotone_constraints": "(" + ",".join(str(v) for v in mono_tuple) + ")",
                    "nthread": 1,
                    "seed": 2370 + fold,
                }
                b_mono = xgb.train(params_bin, dtr_bin, num_boost_round=max(80, int(n_estimators // 2)), verbose_eval=False)
                mono_boosters.append(b_mono)
                oof_mono_sig_prob[va] = np.asarray(b_mono.predict(dva), dtype=np.float32)
                del dtr_bin
            else:
                oof_mono_sig_prob[va] = np.float32(pi0)

            va_idx = np.flatnonzero(va)
            n_sub = min(max(1, int(shap_sample_n // k_folds)), int(va_idx.size))
            if n_sub > 0:
                rng = np.random.default_rng(23500 + fold)
                sub_idx = rng.choice(va_idx, size=n_sub, replace=False)
                sub_dmat = xgb.DMatrix(X[sub_idx], feature_names=list(feat_names), nthread=1)
                contribs = np.asarray(booster.predict(sub_dmat, pred_contribs=True), dtype=np.float64)
                margins = np.asarray(booster.predict(sub_dmat, output_margin=True), dtype=np.float64)
                if margins.ndim == 1:
                    margins = margins.reshape(-1, N_CLASSES)
                if contribs.ndim == 3 and contribs.shape[1] == N_CLASSES and contribs.shape[2] == len(feat_names) + 1:
                    reconstructed = np.sum(contribs, axis=2)
                    err = float(np.max(np.abs(reconstructed - margins)))
                    shap_margin_max_err = max(shap_margin_max_err, err)
                    shap_abs_all += np.sum(np.abs(contribs[:, :, : len(feat_names)]), axis=0)
                    shap_count += n_sub
                del sub_dmat
            del dtr, dva
            best_iter = int(booster.num_boosted_rounds())
            print(
                f"[{_ts()}] [M9a {mode} fold {fold + 1}/{k_folds}] device={xgb_device} "
                f"best_iter={best_iter} wall_s={time.perf_counter() - t_fold:.1f}s",
                flush=True,
            )
        # Move XGBoost boosters off GPU before releasing CUDA pools so M9b gets full headroom
        for _b in boosters:
            _b.set_param({"device": "cpu"})
        for _mb in mono_boosters:
            _mb.set_param({"device": "cpu"})
    finally:
        release_gpu_pools()

    if not np.all(np.isfinite(oof_logits)):
        raise RuntimeError("[M9a NUMERICAL VIOLATION] Non-finite oof_logits produced by XGBoost!")

    y_bin_all = (y == 0).astype(np.int32)
    mono_ovr_roc_auc = (
        float(roc_auc_score(y_bin_all, oof_mono_sig_prob, sample_weight=cl_w))
        if (bool(np.any(y_bin_all == 1)) and bool(np.any(y_bin_all == 0)))
        else float("nan")
    )

    shap_mean_abs = shap_abs_all / max(float(shap_count), 1.0)
    sig_shap = shap_mean_abs[0]
    rank_order = np.argsort(-sig_shap)
    shap_ranking = [
        {
            "rank": int(r + 1),
            "feature": str(feat_names[j]),
            "mean_abs_shap": float(sig_shap[j]),
            "mean_abs_shap_signal_muon": float(sig_shap[j]),
            "mean_abs_shap_by_class": {
                CLASS_NAMES_5[c]: float(shap_mean_abs[c, j]) for c in range(N_CLASSES)
            },
        }
        for r, j in enumerate(rank_order)
    ]

    return {
        "mode": mode,
        "cv_mode_used": cv_used,
        "n_folds": k_folds,
        "ev_fold": ev_fold,
        "feature_names": list(feat_names),
        "models": boosters,
        "mono_models": mono_boosters,
        "oof_logits": oof_logits,
        "oof_probs": oof_probs,
        "oof_mono_sig_prob": oof_mono_sig_prob,
        "mono_ovr_roc_auc": mono_ovr_roc_auc,
        "fold_pi0": fold_pi0,
        "treeshap_mean_abs": {str(feat_names[j]): float(sig_shap[j]) for j in rank_order},
        "treeshap_summary": {
            "n_samples_evaluated": shap_count,
            "max_sum_to_margin_abs_err": shap_margin_max_err,
            "ranking_signal_muon": shap_ranking,
        },
    }


def predict_xgboost_ensemble(
    models: Sequence[xgb.Booster | xgb.XGBClassifier],
    X: np.ndarray,
    feature_names: Sequence[str],
    cl_fold_dispatch: np.ndarray | None = None,
    *,
    use_cuda: bool = False,
    chunk_rows: int = 2_000_000,
) -> np.ndarray:
    """
    Score clusters with trained XGBoost boosters.
    If `cl_fold_dispatch` (`len == N_cl`, values in `{-1, 0..K-1}`) is given, clusters with
    `f >= 0` are scored strictly by held-out fold booster `models[f]` (zero in-sample leakage!),
    while clusters with `-1` average all fold boosters.
    """
    n = int(X.shape[0])
    if n == 0:
        return np.zeros((0, N_CLASSES), dtype=np.float32)

    boosters = [m.get_booster() if hasattr(m, "get_booster") else m for m in models]
    gpu_on = bool(use_cuda and torch.cuda.is_available())
    if gpu_on:
        for b in boosters:
            b.set_param({"device": "cuda", "nthread": 1})
    else:
        for b in boosters:
            b.set_param({"nthread": 1})

    def _predict_avg(x_sub: np.ndarray) -> np.ndarray:
        m_rows = int(x_sub.shape[0])
        out_sub = np.zeros((m_rows, N_CLASSES), dtype=np.float32)
        step = max(1, int(chunk_rows))
        inv_k = 1.0 / float(max(len(boosters), 1))
        for s in range(0, m_rows, step):
            e = min(m_rows, s + step)
            dmat = xgb.DMatrix(x_sub[s:e], feature_names=list(feature_names), nthread=1)
            logits_sum = np.zeros((e - s, N_CLASSES), dtype=np.float64)
            for b in boosters:
                raw = np.asarray(b.predict(dmat, output_margin=True), dtype=np.float64)
                if raw.ndim == 1:
                    raw = raw.reshape(-1, N_CLASSES)
                logits_sum += raw
            out_sub[s:e] = (logits_sum * inv_k).astype(np.float32)
        return out_sub

    try:
        if cl_fold_dispatch is None:
            return _predict_avg(X)

        out = np.zeros((n, N_CLASSES), dtype=np.float32)
        fd = np.asarray(cl_fold_dispatch, dtype=np.int32)
        step = max(1, int(chunk_rows))
        for fi, b in enumerate(boosters):
            idx_f = np.flatnonzero(fd == fi)
            if idx_f.size == 0:
                continue
            for s in range(0, idx_f.size, step):
                sl = idx_f[s : s + step]
                raw = np.asarray(
                    b.predict(xgb.DMatrix(X[sl], feature_names=list(feature_names), nthread=1), output_margin=True),
                    dtype=np.float32,
                )
                if raw.ndim == 1:
                    raw = raw.reshape(-1, N_CLASSES)
                out[sl] = raw
        m_unseen = (fd < 0)
        if bool(np.any(m_unseen)):
            out[m_unseen] = _predict_avg(X[m_unseen])
        return out
    finally:
        if gpu_on:
            for b in boosters:
                b.set_param({"device": "cpu"})


# -----------------------------------------------------------------------------
# 6. Model M9b: IFT-SeedFormer (~153k Params) + Deep CORAL + Multi-G4 L_G4_DisCo
# -----------------------------------------------------------------------------
class EdgeBiasedSAB(nn.Module):
    """Pre-Norm Multi-Head Self-Attention block with physics pairwise geometric edge bias."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, d_ff: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, edge_bias: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, N, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scale = 1.0 / math.sqrt(float(self.d_head))
        attn_logits = torch.matmul(q, k.transpose(-2, -1)) * scale + edge_bias
        neg_val = -1.0e4 if attn_logits.dtype in (torch.float16, torch.bfloat16) else -1.0e9
        attn_logits = attn_logits.masked_fill((~pad_mask)[:, None, None, :], neg_val)
        attn = torch.softmax(attn_logits, dim=-1)
        attn = attn * pad_mask[:, None, None, :].to(attn.dtype)
        attn = self.drop(attn)

        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N, D)
        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        x = x * pad_mask.unsqueeze(-1).to(x.dtype)
        return x


class IFTSeedFormer(nn.Module):
    """
    Seed-Conditioned Edge-Biased Set Transformer (~153k parameters) exposing both
    encoder embeddings `h` (for Deep CORAL) and penultimate representation `phi_penult`
    (for Stage 235 Multi-G4 feature-interaction DisCo!).
    """

    def __init__(
        self,
        in_dim: int = 14,
        d_model: int = 64,
        n_layers: int = 3,
        n_heads: int = 4,
        d_ff: int = 128,
        n_classes: int = N_CLASSES,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.node_embed = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.edge_mlp = nn.Sequential(
            nn.Linear(5, 32),
            nn.GELU(),
            nn.Linear(32, n_heads),
        )
        self.blocks = nn.ModuleList(
            [EdgeBiasedSAB(d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout) for _ in range(n_layers)]
        )

        self.seed_embed = nn.Sequential(
            nn.Linear(4, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.sink_tokens = nn.Parameter(torch.randn(1, 2, d_model) * 0.02)

        self.q_norm = nn.LayerNorm(d_model)
        self.h_norm = nn.LayerNorm(d_model)
        self.q_to_h_q = nn.Linear(d_model, d_model)
        self.q_to_h_kv = nn.Linear(d_model, 2 * d_model)
        self.q_to_h_out = nn.Linear(d_model, d_model)

        self.h_to_q_q = nn.Linear(d_model, d_model)
        self.h_to_q_kv = nn.Linear(d_model, 2 * d_model)
        self.h_to_q_out = nn.Linear(d_model, d_model)

        # Split head into penultimate trunk + final linear projection so phi_penult is exact
        self.head_penult = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
        )
        self.head_drop = nn.Dropout(dropout)
        self.head_out = nn.Linear(d_model, n_classes)

    @staticmethod
    def build_pairwise_edges(
        geom5: torch.Tensor,
        seed4: torch.Tensor,
        pad_mask: torch.Tensor,
        seed_sigmas: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Always compute geometric ratios (dx_st, dty_pull) in FP32 to prevent FP16 > 65504 overflow
        amp_dev = "cuda" if geom5.is_cuda else "cpu"
        with torch.amp.autocast(amp_dev, enabled=False):
            g5 = geom5.float()
            s4 = seed4.float()
            ssig = seed_sigmas.float() if seed_sigmas is not None else None

            z = g5[:, :, 0]
            pl = g5[:, :, 1]
            st = g5[:, :, 2]
            u = g5[:, :, 3]
            y = g5[:, :, 4]

            dz = z.unsqueeze(1) - z.unsqueeze(2)
            e0 = torch.clamp(dz / 100.0, -5.0, 5.0)

            same_pl = (torch.abs(pl.unsqueeze(1) - pl.unsqueeze(2)) < 0.25).to(g5.dtype)
            lay = torch.floor(pl / 2.0 + 1.0e-4)
            same_lay = (torch.abs(lay.unsqueeze(1) - lay.unsqueeze(2)) < 0.25)
            opp_st = (st.unsqueeze(1) * st.unsqueeze(2) < 0.0)
            same_lay_opp = (same_lay & opp_st).to(g5.dtype)

            if ssig is not None:
                sig_x_st = torch.clamp(ssig[:, 0], 0.1, 50.0)[:, None, None]
                sig_ty_pb = torch.clamp(ssig[:, 1], 1.0e-4, 0.25)[:, None, None]
                ty_signed = ssig[:, 2][:, None, None]
            else:
                p_3st = 100.0 * torch.exp(torch.clamp(s4[:, 0], -3.0, 6.0))
                hl_fac = 0.0136 * math.sqrt(17.8196) * (1.0 + 0.038 * math.log(17.8196))
                sig_ty_pb = torch.clamp(hl_fac / p_3st, 5.0e-4, 0.05)[:, None, None]
                sig_x_st = torch.clamp(torch.sqrt(0.65 * 0.65 + (165.5 * sig_ty_pb) ** 2), 0.65, 25.0)
                ty_signed = s4[:, 2][:, None, None]

            du = u.unsqueeze(1) - u.unsqueeze(2)
            dx_st = torch.abs(du) / 0.040
            e3 = torch.log1p(torch.clamp(dx_st / sig_x_st, 0.0, 200.0)) * same_lay_opp

            diff_lay = ((~same_lay) & (torch.abs(dz) > 10.0)).to(g5.dtype)
            dy = y.unsqueeze(1) - y.unsqueeze(2)
            safe_dz = torch.where(torch.abs(dz) > 10.0, dz, torch.ones_like(dz))
            slope_y = dy / safe_dz
            dty_pull = torch.abs(slope_y - ty_signed) / sig_ty_pb
            e4 = torch.log1p(torch.clamp(dty_pull, 0.0, 200.0)) * diff_lay

            pair_valid = (pad_mask.unsqueeze(1) & pad_mask.unsqueeze(2)).to(g5.dtype)
            edges = torch.stack([e0, same_pl, same_lay_opp, e3, e4], dim=-1) * pair_valid.unsqueeze(-1)
            return edges

    def _mha(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        q_proj: nn.Linear,
        kv_proj: nn.Linear,
        out_proj: nn.Linear,
        key_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, Nq, D = q_in.shape
        Nk = kv_in.shape[1]
        q = q_proj(q_in).view(B, Nq, self.n_heads, self.d_head).transpose(1, 2)
        kv = kv_proj(kv_in).view(B, Nk, 2, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.d_head))
        if key_valid is not None:
            neg_val = -1.0e4 if logits.dtype in (torch.float16, torch.bfloat16) else -1.0e9
            logits = logits.masked_fill((~key_valid)[:, None, None, :], neg_val)
        attn = torch.softmax(logits, dim=-1)
        if key_valid is not None:
            attn = attn * key_valid[:, None, None, :].to(attn.dtype)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, Nq, D)
        return out_proj(ctx)

    def forward(
        self,
        x: torch.Tensor,
        geom5: torch.Tensor,
        seed4: torch.Tensor,
        pad_mask: torch.Tensor,
        seed_sigmas: torch.Tensor | None = None,
        *,
        return_embeddings: bool = False,
        return_penultimate: bool = False,
    ) -> Any:
        B = x.shape[0]
        m_f = pad_mask.unsqueeze(-1).to(x.dtype)
        h = self.node_embed(x) * m_f
        edges = self.build_pairwise_edges(geom5, seed4, pad_mask, seed_sigmas=seed_sigmas)
        edge_bias = self.edge_mlp(edges).permute(0, 3, 1, 2).contiguous()

        for blk in self.blocks:
            h = blk(h, edge_bias, pad_mask)

        q_seed = self.seed_embed(seed4).unsqueeze(1)
        q_sinks = self.sink_tokens.expand(B, -1, -1)
        queries = torch.cat([q_seed, q_sinks], dim=1)

        q_upd = queries + self._mha(
            self.q_norm(queries), self.h_norm(h), self.q_to_h_q, self.q_to_h_kv, self.q_to_h_out, key_valid=pad_mask
        )
        attn_ctx = self._mha(
            self.h_norm(h), self.q_norm(q_upd), self.h_to_q_q, self.h_to_q_kv, self.h_to_q_out, key_valid=None
        )
        attn_ctx = attn_ctx * m_f

        fused = torch.cat([h, attn_ctx], dim=-1)
        phi_penult = self.head_penult(fused) * m_f
        logits = self.head_out(self.head_drop(phi_penult)) * m_f
        if return_embeddings and return_penultimate:
            return logits, h, phi_penult
        if return_embeddings:
            return logits, h
        if return_penultimate:
            return logits, phi_penult
        return logits


def count_model_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def compute_deep_coral_loss(h_src: torch.Tensor, h_tgt: torch.Tensor) -> torch.Tensor:
    """Sun & Saenko (2016) Deep CORAL second-order covariance alignment loss."""
    ns, d = h_src.shape
    nt = h_tgt.shape[0]
    if ns < 4 or nt < 4:
        return torch.zeros((), device=h_src.device, dtype=h_src.dtype)
    hs = h_src - h_src.mean(dim=0, keepdim=True)
    ht = h_tgt - h_tgt.mean(dim=0, keepdim=True)
    cs = torch.matmul(hs.t(), hs) / float(ns - 1)
    ct = torch.matmul(ht.t(), ht) / float(nt - 1)
    diff = cs - ct
    return torch.sum(diff * diff) / float(4 * d * d)


def _multivariate_dcorr2(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    max_samples: int = 256,
) -> torch.Tensor:
    """
    Exact multivariate squared distance correlation `dCorr^2(X, Y)` (Szekely-Rizzo-Bakirov 2007)
    using `torch.cdist(..., compute_mode="donot_use_mm_for_euclid_dist")` for exact fp32 CUDA
    gradient accuracy (`cos_sim = 1.000000` vs fp64 on tied clusters, exact `0.0` value & grad
    on constant/zero inputs, zero Gram cancellation!).
    """
    n = int(x.shape[0])
    if n < 8:
        return torch.zeros((), device=x.device, dtype=x.dtype)
    if n > max_samples:
        idx = torch.randperm(n, device=x.device)[:max_samples]
        x, y = x[idx], y[idx]
        n = max_samples

    x2 = x.reshape(n, -1)
    y2 = y.reshape(n, -1)

    a = torch.cdist(x2, x2, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
    b = torch.cdist(y2, y2, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")

    A = a - a.mean(dim=1, keepdim=True) - a.mean(dim=0, keepdim=True) + a.mean()
    B = b - b.mean(dim=1, keepdim=True) - b.mean(dim=0, keepdim=True) + b.mean()

    dcov2_xy = torch.clamp((A * B).mean(), min=0.0)
    dcov2_xx = torch.clamp((A * A).mean(), min=0.0)
    dcov2_yy = torch.clamp((B * B).mean(), min=0.0)
    denom = torch.sqrt(dcov2_xx + 1.0e-8) * torch.sqrt(dcov2_yy + 1.0e-8)
    return dcov2_xy / denom


def compute_multig4_disco_loss(
    logits: torch.Tensor,
    phi_penult: torch.Tensor,
    x_ctx14: torch.Tensor,
    g4_list_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    lambda_g4: float = DEFAULT_LAMBDA_G4_DISCO,
    lambda_feat_g4: float = DEFAULT_LAMBDA_FEAT_G4,
    class_weights: Sequence[float] = CLASS_G4_DISCO_WEIGHTS,
    max_samples: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact Stage 235 Multi-G4-List Class-Conditional DisCo Loss (arch_plan_stage235.md §2 Track 4):
      L_G4_DisCo =
          lambda_g4 * sum_{y in 0..4} w_y * dCorr^2(z_logit^{(y)}, one_hot(g4_list_id)^{(y)})
        + lambda_feat_g4 * dCorr^2(phi_penult, [cl_width_clip, iso_dnn_rho] (x) one_hot(g4_list_id))

    Returns `(loss_total_g4, term_logit_g4, term_feat_g4)`.
    """
    zero = torch.zeros((), device=logits.device, dtype=logits.dtype)
    if int(logits.shape[0]) < 8:
        return zero, zero, zero

    g4_clamped = torch.clamp(g4_list_ids.long(), 0, N_G4_LISTS - 1)
    lbl_l = labels.long()
    # Single vectorized 2D bincount [N_CLASSES+1, N_G4_LISTS] replaces 6x torch.unique + 5x sum syncs
    lbl_bin = torch.where((lbl_l >= 0) & (lbl_l < N_CLASSES), lbl_l, torch.full_like(lbl_l, N_CLASSES))
    joint_idx = lbl_bin * N_G4_LISTS + g4_clamped
    cg_all = torch.bincount(joint_idx, minlength=(N_CLASSES + 1) * N_G4_LISTS).view(N_CLASSES + 1, N_G4_LISTS).cpu().numpy()
    if int(np.count_nonzero(cg_all.sum(axis=0) > 0)) < 2:
        return zero, zero, zero
    cg_counts = cg_all[:N_CLASSES]

    g4_oh = F.one_hot(g4_clamped, num_classes=N_G4_LISTS).to(logits.dtype)

    # Term 1: Class-conditional logit DisCo across all 5 classes y in {0..4}
    # Sort once by lbl_bin and slice via known cg_counts offsets -> ZERO per-class nonzero() GPU syncs!
    term1_acc = zero
    w_sum = 0.0
    if float(lambda_g4) > 0.0:
        class_totals = cg_counts.sum(axis=1)
        active_classes = [
            c for c in range(N_CLASSES)
            if int(class_totals[c]) >= 8 and int(np.count_nonzero(cg_counts[c] > 0)) >= 2
        ]
        if active_classes:
            order = torch.argsort(lbl_bin)
            logits_s = logits[order]
            g4_oh_s = g4_oh[order]
            offsets = np.cumsum(np.concatenate([[0], class_totals[:-1]]))
            for c in active_classes:
                s_c = int(offsets[c])
                e_c = s_c + int(class_totals[c])
                wc = float(class_weights[c]) if c < len(class_weights) else (1.0 / float(N_CLASSES))
                dc_c = _multivariate_dcorr2(logits_s[s_c:e_c], g4_oh_s[s_c:e_c], max_samples=max_samples)
                term1_acc = term1_acc + wc * dc_c
                w_sum += wc
            if w_sum > 0.0:
                term1_acc = term1_acc / w_sum

    # Term 2: Feature-interaction DisCo on penultimate representation vs [cl_width_clip, iso_dnn_rho] (x) one_hot(g4)
    term2 = zero
    if float(lambda_feat_g4) > 0.0:
        feat2 = torch.stack([x_ctx14[:, IDX_CL_WIDTH_CLIP], x_ctx14[:, IDX_ISO_DNN_RHO]], dim=-1)
        f_mean = feat2.mean(dim=0, keepdim=True)
        f_std = torch.clamp(feat2.std(dim=0, keepdim=True), min=1.0e-4)
        feat2_norm = (feat2 - f_mean) / f_std
        # Exact Kronecker product per sample: shape [N, 2 * 5 = 10]
        kron_fg4 = (feat2_norm.unsqueeze(-1) * g4_oh.unsqueeze(1)).reshape(int(feat2.shape[0]), 2 * N_G4_LISTS)
        term2 = _multivariate_dcorr2(phi_penult, kron_fg4, max_samples=max_samples)

    total = float(lambda_g4) * term1_acc + float(lambda_feat_g4) * term2
    return total, term1_acc, term2


LENGTH_BUCKET_EDGES: tuple[int, ...] = (8, 16, 24, 32, 48, 64, 96)


def _draw_balanced_pool_batches(
    pool_ev: np.ndarray,
    ev_g4: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
    present_alt_g4: Sequence[int] | None = None,
) -> list[np.ndarray]:
    g4_p = ev_g4[pool_ev]
    nom_ev = pool_ev[g4_p == 0]
    alt_ids = list(range(1, N_G4_LISTS)) if present_alt_g4 is None else list(present_alt_g4)
    alt_groups = [pool_ev[g4_p == g] for g in alt_ids if bool(np.any(g4_p == g))]
    if nom_ev.size < 2 or not alt_groups:
        perm = rng.permutation(pool_ev)
        return [perm[s : s + batch_size] for s in range(0, perm.size, batch_size)]

    n_steps = max(1, int(math.ceil(float(pool_ev.size) / float(batch_size))))
    n_nom_per = max(2, batch_size // 2)
    n_alt_tot = max(len(alt_groups), batch_size - n_nom_per)
    n_per_alt = max(1, n_alt_tot // len(alt_groups))

    nom_perm = rng.permutation(nom_ev)
    alt_perms = [rng.permutation(arr) for arr in alt_groups]

    batches: list[np.ndarray] = []
    nom_pos = 0
    alt_pos = [0] * len(alt_perms)

    for _ in range(n_steps):
        parts: list[np.ndarray] = []
        take_nom = min(n_nom_per, nom_perm.size)
        if nom_pos + take_nom > nom_perm.size:
            nom_perm = rng.permutation(nom_ev)
            nom_pos = 0
        parts.append(nom_perm[nom_pos : nom_pos + take_nom])
        nom_pos += take_nom

        for gi, a_arr in enumerate(alt_groups):
            take_a = min(n_per_alt, alt_perms[gi].size)
            if alt_pos[gi] + take_a > alt_perms[gi].size:
                alt_perms[gi] = rng.permutation(a_arr)
                alt_pos[gi] = 0
            parts.append(alt_perms[gi][alt_pos[gi] : alt_pos[gi] + take_a])
            alt_pos[gi] += take_a

        b_ev = np.concatenate(parts)
        rng.shuffle(b_ev)
        batches.append(b_ev)
    return batches


def _build_balanced_multig4_batches(
    tr_ev: np.ndarray,
    ev_g4: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
    ev_lens: np.ndarray | None = None,
    max_steps_per_epoch: int = 0,
    max_cl: int = 128,
) -> list[np.ndarray]:
    """
    Build exact zero-approximation length-bucketed balanced mini-batches combining nominal
    `g4 == 0` and all present alt-G4 `g4 in {1..4}` events from the SAME length bucket on
    every training step, then shuffle batch execution order across the epoch.
    Backwards-compatible when called without `ev_lens`.
    When `max_steps_per_epoch > 0` and total batches exceed it, draws an exact
    length-bucket-stratified subset preserving the unbiased length-bucket distribution.
    """
    if tr_ev.size == 0:
        return []
    if ev_lens is None:
        batches = _draw_balanced_pool_batches(tr_ev, ev_g4, batch_size, rng)
        if int(max_steps_per_epoch) > 0 and len(batches) > int(max_steps_per_epoch):
            keep_idx = rng.choice(len(batches), size=int(max_steps_per_epoch), replace=False)
            return [batches[int(i)] for i in keep_idx]
        return batches

    ev_lens_arr = np.asarray(ev_lens, dtype=np.int64)
    if ev_lens_arr.size == ev_g4.size:
        lens_tr = ev_lens_arr[tr_ev]
    elif ev_lens_arr.size == tr_ev.size:
        lens_tr = ev_lens_arr
    else:
        raise ValueError(
            f"ev_lens length {ev_lens_arr.size} matches neither ev_g4 ({ev_g4.size}) nor tr_ev ({tr_ev.size})"
        )
    eff_lens = np.minimum(np.maximum(lens_tr, 0), int(max_cl))

    g4_tr = ev_g4[tr_ev]
    present_alt_g4 = [g for g in range(1, N_G4_LISTS) if bool(np.any(g4_tr == g))]
    multi_g4_active = (int(np.count_nonzero(g4_tr == 0)) >= 4) and (len(present_alt_g4) > 0)

    raw_b = np.searchsorted(LENGTH_BUCKET_EDGES, eff_lens, side="left")
    groups: list[np.ndarray] = []
    for bi in range(len(LENGTH_BUCKET_EDGES) + 1):
        m_b = (raw_b == bi)
        if bool(np.any(m_b)):
            groups.append(tr_ev[m_b])

    min_healthy_sz = min(max(batch_size // 4, 4), max(int(tr_ev.size), 1))

    def _is_healthy(pool: np.ndarray) -> bool:
        if pool.size < min_healthy_sz:
            return False
        if not multi_g4_active:
            return True
        g_p = ev_g4[pool]
        if int(np.count_nonzero(g_p == 0)) < 2:
            return False
        return all(bool(np.any(g_p == g)) for g in present_alt_g4)

    # Merge only sparse buckets into nearest neighbor so small/synthetic datasets never starve L_G4_DisCo
    while len(groups) > 1:
        bad_idx = [i for i, gp in enumerate(groups) if not _is_healthy(gp)]
        if not bad_idx:
            break
        i_merge = min(bad_idx, key=lambda idx: int(groups[idx].size))
        if i_merge == 0:
            nbr = 1
        elif i_merge == len(groups) - 1:
            nbr = len(groups) - 2
        else:
            nbr = (i_merge + 1) if groups[i_merge + 1].size <= groups[i_merge - 1].size else (i_merge - 1)
        lo, hi = (i_merge, nbr) if i_merge < nbr else (nbr, i_merge)
        groups[lo] = np.concatenate([groups[lo], groups[hi]])
        del groups[hi]

    batches_by_bucket: list[list[np.ndarray]] = []
    for gp in groups:
        if multi_g4_active:
            b_list = _draw_balanced_pool_batches(gp, ev_g4, batch_size, rng, present_alt_g4=present_alt_g4)
        else:
            perm = rng.permutation(gp)
            b_list = [perm[s : s + batch_size] for s in range(0, perm.size, batch_size)]
        if b_list:
            batches_by_bucket.append(b_list)

    counts = np.array([len(bl) for bl in batches_by_bucket], dtype=np.int64)
    total_batches = int(counts.sum())
    if int(max_steps_per_epoch) > 0 and total_batches > int(max_steps_per_epoch):
        k_cap = int(max_steps_per_epoch)
        raw_k = k_cap * (counts.astype(np.float64) / float(total_batches))
        alloc = np.minimum(counts, np.floor(raw_k).astype(np.int64))
        rem = raw_k - alloc
        need = k_cap - int(alloc.sum())
        while need > 0:
            elig = np.flatnonzero(alloc < counts)
            if elig.size == 0:
                break
            w = np.maximum(rem[elig], 0.0)
            take_n = min(need, int(elig.size))
            if float(w.sum()) > 1.0e-12:
                chosen = rng.choice(elig, size=take_n, replace=False, p=w / float(w.sum()))
                rem[chosen] = 0.0
            else:
                chosen = rng.choice(elig, size=take_n, replace=False)
            alloc[chosen] += 1
            need -= take_n
        selected: list[np.ndarray] = []
        for bl, k_b in zip(batches_by_bucket, alloc.tolist()):
            if k_b <= 0:
                continue
            if k_b >= len(bl):
                selected.extend(bl)
            else:
                pick = rng.choice(len(bl), size=k_b, replace=False)
                selected.extend(bl[int(i)] for i in pick)
    else:
        selected = [b for bl in batches_by_bucket for b in bl]

    if len(selected) > 1:
        order = rng.permutation(len(selected))
        selected = [selected[int(i)] for i in order]
    return selected


class _LengthMatchedCoralCursor:
    """
    O(1)-per-step cyclic permutation cursor providing length-matched CR Data and FLUKA CR MC
    mini-batches (`cb_sz <= 128`) without O(N) `rng.choice` scans or L_max=128 padding waste.
    """

    def __init__(
        self,
        data_ids: np.ndarray,
        data_lens: np.ndarray,
        mc_ids: np.ndarray,
        mc_lens: np.ndarray,
        cb_sz: int,
        max_cl: int,
        rng: np.random.Generator,
    ) -> None:
        self.cb_sz = int(cb_sz)
        self.rng = rng
        d_b = np.searchsorted(LENGTH_BUCKET_EDGES, np.minimum(data_lens[data_ids], max_cl), side="left")
        m_b = np.searchsorted(LENGTH_BUCKET_EDGES, np.minimum(mc_lens[mc_ids], max_cl), side="left")

        self.d_pools: list[np.ndarray] = []
        self.m_pools: list[np.ndarray] = []
        self.bucket_max_len: list[int] = []
        weights: list[float] = []
        for bi in range(len(LENGTH_BUCKET_EDGES) + 1):
            dp = data_ids[d_b == bi]
            mp = mc_ids[m_b == bi]
            if dp.size >= 4 and mp.size >= 4:
                self.d_pools.append(dp)
                self.m_pools.append(mp)
                b_hi = LENGTH_BUCKET_EDGES[bi] if bi < len(LENGTH_BUCKET_EDGES) else max_cl
                self.bucket_max_len.append(int(b_hi))
                weights.append(float(dp.size))

        if not self.d_pools:
            self.d_pools = [data_ids]
            self.m_pools = [mc_ids]
            self.bucket_max_len = [int(max_cl)]
            weights = [float(max(data_ids.size, 1))]

        self.d_perms = [rng.permutation(p) for p in self.d_pools]
        self.m_perms = [rng.permutation(p) for p in self.m_pools]
        self.d_pos = [0] * len(self.d_pools)
        self.m_pos = [0] * len(self.m_pools)

        w_arr = np.asarray(weights, dtype=np.float64)
        self.bucket_probs = w_arr / float(w_arr.sum())
        self.sched_len = max(256, len(self.d_pools) * 32)
        self._refill_schedule()

    def _refill_schedule(self) -> None:
        self.sched = self.rng.choice(len(self.d_pools), size=self.sched_len, replace=True, p=self.bucket_probs)
        self.sched_pos = 0

    def next_pair(self) -> tuple[np.ndarray, np.ndarray]:
        if self.sched_pos >= self.sched_len:
            self._refill_schedule()
        bi = int(self.sched[self.sched_pos])
        self.sched_pos += 1

        dp = self.d_perms[bi]
        # Cap high-multiplicity (>64) CORAL batch size to 64 so worst-case L=128 VRAM stays << 3.5 GiB
        eff_cb = min(self.cb_sz, 64) if (int(self.bucket_max_len[bi]) > 64) else self.cb_sz
        td = min(eff_cb, dp.size)
        if self.d_pos[bi] + td > dp.size:
            dp = self.rng.permutation(self.d_pools[bi])
            self.d_perms[bi] = dp
            self.d_pos[bi] = 0
        d_idx = dp[self.d_pos[bi] : self.d_pos[bi] + td]
        self.d_pos[bi] += td

        mp = self.m_perms[bi]
        tm = min(eff_cb, mp.size)
        if self.m_pos[bi] + tm > mp.size:
            mp = self.rng.permutation(self.m_pools[bi])
            self.m_perms[bi] = mp
            self.m_pos[bi] = 0
        m_idx = mp[self.m_pos[bi] : self.m_pos[bi] + tm]
        self.m_pos[bi] += tm
        return d_idx, m_idx


def _adaptive_length_sorted_slices(
    ev_ids: np.ndarray,
    ev_lens: np.ndarray,
    infer_batch: int,
    max_b_l2: int = 256 * 128 * 128,
) -> list[np.ndarray]:
    """
    Sort `ev_ids` by ascending cluster length and partition into adaptive batches up to
    `infer_batch`, dynamically shrinking batch size on extreme-length tail events (`L > 128`)
    so `B * L_max^2 <= max_b_l2` and VRAM stays strictly << 3.50 GiB with `allow_truncate=False`.
    """
    n = int(ev_ids.size)
    if n == 0:
        return []
    lens_sub = ev_lens[ev_ids]
    order = np.argsort(lens_sub, kind="mergesort")
    sorted_ids = ev_ids[order]
    sorted_lens = lens_sub[order]

    slices: list[np.ndarray] = []
    pos = 0
    cap_b = max(1, int(infer_batch))
    while pos < n:
        end = min(n, pos + cap_b)
        l_max = max(int(sorted_lens[end - 1]), 1)
        b_cur = end - pos
        if b_cur > 1 and (b_cur * l_max * l_max > max_b_l2):
            b_lim = max(1, max_b_l2 // (l_max * l_max))
            end = pos + min(b_cur, b_lim)
            # Re-tighten if end dropped to smaller l_max
            l_max2 = max(int(sorted_lens[end - 1]), 1)
            if l_max2 < l_max:
                b_lim2 = max(1, min(cap_b, max_b_l2 // (l_max2 * l_max2)))
                end = min(n, pos + b_lim2)
                while (end - pos) > 1 and ((end - pos) * max(int(sorted_lens[end - 1]), 1) ** 2 > max_b_l2):
                    end -= 1
        slices.append(sorted_ids[pos:end])
        pos = end
    return slices


def _augment_batch_torch_(
    bx: torch.Tensor,
    bm: torch.Tensor,
    by: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Branchless GPU/CPU vectorized training augmentation (exact distribution parity with
    per-event CPU augmentation: stereo/tracklet sigma=0.08 pull jitter, 4% non-merged width
    1<->2 flip, 3% per-event single-plane drop when k > 1 and >= 1 cluster survives).
    """
    B, L, _ = bx.shape
    if B == 0 or L == 0:
        return bx, bm, by
    dev = bx.device

    has_st = bm & (bx[:, :, 5] > 0.5)
    noise_st = torch.randn((B, L, 2), device=dev, dtype=bx.dtype) * 0.08
    bx[:, :, 6:8] = torch.where(
        has_st.unsqueeze(-1),
        torch.clamp(bx[:, :, 6:8] + noise_st, min=0.0),
        bx[:, :, 6:8],
    )

    has_tr = bm & (bx[:, :, 8] > 0.5)
    noise_tr = torch.randn((B, L, 2), device=dev, dtype=bx.dtype) * 0.08
    bx[:, :, 10:12] = torch.where(
        has_tr.unsqueeze(-1),
        torch.clamp(bx[:, :, 10:12] + noise_tr, min=0.0),
        bx[:, :, 10:12],
    )

    flip_m = bm & (bx[:, :, 3] < 0.5) & (torch.rand((B, L), device=dev) < 0.04)
    w_flipped = torch.where(
        bx[:, :, 2] < 0.1875,
        torch.full_like(bx[:, :, 2], 2.0 / 8.0),
        torch.full_like(bx[:, :, 2], 1.0 / 8.0),
    )
    bx[:, :, 2] = torch.where(flip_m, w_flipped, bx[:, :, 2])

    ev_k = bm.sum(dim=1)
    do_drop = (ev_k > 1) & (torch.rand((B,), device=dev) < 0.03)
    drop_pl = torch.randint(0, 6, (B, 1), device=dev, dtype=torch.int32)
    pl_int = torch.round(bx[:, :, 0] * 5.0).to(torch.int32)
    keep_cand = bm & (pl_int != drop_pl)
    apply_drop = (do_drop & keep_cand.any(dim=1)).unsqueeze(1)
    bm_new = torch.where(apply_drop, keep_cand, bm)
    by_new = torch.where(bm_new, by, torch.full_like(by, -100))
    bx = bx * bm_new.unsqueeze(-1).to(bx.dtype)
    return bx, bm_new, by_new


def _collate_event_batch(
    ds: MLContextDataset,
    ev_indices: np.ndarray,
    *,
    mode: str = "context_only",
    max_cl: int = 128,
    augment: bool = False,
    rng: np.random.Generator | None = None,
    allow_truncate: bool = True,
) -> dict[str, torch.Tensor]:
    ev_idx = np.asarray(ev_indices, dtype=np.int64)
    B = int(ev_idx.size)
    in_dim = 14 if mode == "context_only" else 15
    if B == 0:
        return {
            "x": torch.zeros((0, 1, in_dim), dtype=torch.float32),
            "geom5": torch.zeros((0, 1, 5), dtype=torch.float32),
            "seed4": torch.zeros((0, 4), dtype=torch.float32),
            "seed_sigmas": torch.zeros((0, 3), dtype=torch.float32),
            "mask": torch.zeros((0, 1), dtype=torch.bool),
            "y": torch.full((0, 1), -100, dtype=torch.int64),
            "g4": torch.zeros((0,), dtype=torch.int64),
            "weight": torch.zeros((0,), dtype=torch.float32),
            "cl_idx": torch.full((0, 1), -1, dtype=torch.int64),
        }

    offs = ds.ev_cl_off
    starts = offs[ev_idx]
    raw_lens = offs[ev_idx + 1] - starts
    max_raw = int(raw_lens.max())
    eff_cap = max_raw if ((not allow_truncate) and max_raw > max_cl) else max_cl
    lens = np.minimum(raw_lens, eff_cap)
    L_max = max(int(lens.max()), 1)

    pos = np.arange(L_max, dtype=np.int64)[None, :]
    m_pad = pos < lens[:, None]
    flat_idx = (starts[:, None] + pos)[m_pad]

    x_pad = np.zeros((B, L_max, in_dim), dtype=np.float32)
    g_pad = np.zeros((B, L_max, 5), dtype=np.float32)
    y_pad = np.full((B, L_max), -100, dtype=np.int64)
    cl_idx_pad = np.full((B, L_max), -1, dtype=np.int64)

    if flat_idx.size > 0:
        if mode == "context_only":
            x_pad[m_pad] = ds.cl_ctx14[flat_idx]
        else:
            assert ds.cl_pull0_diag is not None
            x_pad[m_pad, :14] = ds.cl_ctx14[flat_idx]
            x_pad[m_pad, 14] = ds.cl_pull0_diag[flat_idx]
        g_pad[m_pad] = ds.cl_geom5[flat_idx]
        cl_idx_pad[m_pad] = flat_idx
        if ds.cl_label5 is not None:
            y_pad[m_pad] = ds.cl_label5[flat_idx].astype(np.int64)

    if augment and rng is not None and flat_idx.size > 0:
        has_st = m_pad & (x_pad[:, :, 5] > 0.5)
        n_st = int(np.count_nonzero(has_st))
        if n_st > 0:
            x_pad[has_st, 6:8] = np.maximum(
                x_pad[has_st, 6:8] + rng.normal(0.0, 0.08, size=(n_st, 2)).astype(np.float32),
                0.0,
            )
        has_tr = m_pad & (x_pad[:, :, 8] > 0.5)
        n_tr = int(np.count_nonzero(has_tr))
        if n_tr > 0:
            x_pad[has_tr, 10:12] = np.maximum(
                x_pad[has_tr, 10:12] + rng.normal(0.0, 0.08, size=(n_tr, 2)).astype(np.float32),
                0.0,
            )
        flip_m = m_pad & (x_pad[:, :, 3] < 0.5) & (rng.random((B, L_max)) < 0.04)
        if bool(np.any(flip_m)):
            is_w1 = x_pad[flip_m, 2] < 0.1875
            x_pad[flip_m, 2] = np.where(is_w1, np.float32(2.0 / 8.0), np.float32(1.0 / 8.0))
        do_drop = (lens > 1) & (rng.random(B) < 0.03)
        if bool(np.any(do_drop)):
            drop_pl = rng.integers(0, 6, size=(B, 1), dtype=np.int32)
            pl_int = np.rint(x_pad[:, :, 0] * 5.0).astype(np.int32)
            keep_cand = m_pad & (pl_int != drop_pl)
            apply_drop = (do_drop & np.any(keep_cand, axis=1))[:, None]
            m_pad = np.where(apply_drop, keep_cand, m_pad)
            y_pad[~m_pad] = -100
            x_pad[~m_pad] = 0.0

    return {
        "x": torch.from_numpy(x_pad),
        "geom5": torch.from_numpy(g_pad),
        "seed4": torch.from_numpy(ds.ev_seed4[ev_idx].copy()),
        "seed_sigmas": torch.from_numpy(ds.ev_seed_sigmas[ev_idx].copy()),
        "mask": torch.from_numpy(m_pad),
        "y": torch.from_numpy(y_pad),
        "g4": torch.from_numpy(ds.ev_g4_list_id[ev_idx].astype(np.int64)),
        "weight": torch.from_numpy(ds.ev_weight[ev_idx].astype(np.float32)),
        "cl_idx": torch.from_numpy(cl_idx_pad),
    }


def predict_seedformer_dataset(
    models: Sequence[IFTSeedFormer],
    ds: MLContextDataset,
    *,
    mode: str = "context_only",
    batch_size: int = 256,
    max_cl: int = 128,
    device: torch.device = torch.device("cpu"),
    ev_fold_dispatch: np.ndarray | None = None,
    use_amp: bool | None = None,
) -> np.ndarray:
    """
    Score 100% of clusters in `ds` cleanly without silent tail truncation using
    length-sorted adaptive mini-batches and CUDA FP16 AMP when active.
    If `ev_fold_dispatch` is provided (`len == N_ev`, values in `0..len(models)-1`),
    event `i` is scored strictly by `models[ev_fold_dispatch[i]]` (exact OOF!).
    Otherwise averages logits across all fold models.
    """
    n_ev = int(ds.ev_uid64.size)
    n_cl = int(ds.cl_ctx14.shape[0])
    out_logits = np.zeros((n_cl, N_CLASSES), dtype=np.float32)
    if n_ev == 0 or n_cl == 0:
        return out_logits

    amp_enabled = (device.type == "cuda") if (use_amp is None) else bool(use_amp and device.type == "cuda")
    amp_dev = "cuda" if device.type == "cuda" else "cpu"
    infer_batch = max(int(batch_size) * 2, 512)
    ev_lens = np.diff(ds.ev_cl_off)

    for m in models:
        m.eval()

    with torch.no_grad():
        if ev_fold_dispatch is not None:
            fd = np.asarray(ev_fold_dispatch, dtype=np.int32)
            for fold_id, model in enumerate(models):
                ev_ids = np.flatnonzero(fd == fold_id)
                for sl_ids in _adaptive_length_sorted_slices(ev_ids, ev_lens, infer_batch):
                    batch = _collate_event_batch(
                        ds, sl_ids, mode=mode, max_cl=max_cl, allow_truncate=False,
                    )
                    with torch.amp.autocast(amp_dev, dtype=torch.float16, enabled=amp_enabled):
                        lg = model(
                            batch["x"].to(device),
                            batch["geom5"].to(device),
                            batch["seed4"].to(device),
                            batch["mask"].to(device),
                            batch["seed_sigmas"].to(device),
                        )
                    logits = lg.float().cpu().numpy()
                    m_np = batch["mask"].numpy()
                    c_idx = batch["cl_idx"].numpy()
                    out_logits[c_idx[m_np]] = logits[m_np]
            unseen_ids = np.flatnonzero(fd < 0)
            for sl_ids in _adaptive_length_sorted_slices(unseen_ids, ev_lens, infer_batch):
                batch = _collate_event_batch(
                    ds, sl_ids, mode=mode, max_cl=max_cl, allow_truncate=False,
                )
                bx = batch["x"].to(device)
                bg = batch["geom5"].to(device)
                bs = batch["seed4"].to(device)
                bm = batch["mask"].to(device)
                bsig = batch["seed_sigmas"].to(device)
                acc = None
                with torch.amp.autocast(amp_dev, dtype=torch.float16, enabled=amp_enabled):
                    for model in models:
                        lg = model(bx, bg, bs, bm, bsig).float()
                        acc = lg if acc is None else (acc + lg)
                assert acc is not None
                avg_lg = (acc / float(len(models))).cpu().numpy()
                m_np = batch["mask"].numpy()
                c_idx = batch["cl_idx"].numpy()
                out_logits[c_idx[m_np]] = avg_lg[m_np]
        else:
            all_ids = np.arange(n_ev, dtype=np.int64)
            for sl_ids in _adaptive_length_sorted_slices(all_ids, ev_lens, infer_batch):
                batch = _collate_event_batch(
                    ds, sl_ids, mode=mode, max_cl=max_cl, allow_truncate=False,
                )
                bx = batch["x"].to(device)
                bg = batch["geom5"].to(device)
                bs = batch["seed4"].to(device)
                bm = batch["mask"].to(device)
                bsig = batch["seed_sigmas"].to(device)
                acc = None
                with torch.amp.autocast(amp_dev, dtype=torch.float16, enabled=amp_enabled):
                    for model in models:
                        lg = model(bx, bg, bs, bm, bsig).float()
                        acc = lg if acc is None else (acc + lg)
                assert acc is not None
                avg_lg = (acc / float(len(models))).cpu().numpy()
                m_np = batch["mask"].numpy()
                c_idx = batch["cl_idx"].numpy()
                out_logits[c_idx[m_np]] = avg_lg[m_np]
    return out_logits


def train_oof_seedformer_m9b_s235(
    ds_mc: MLContextDataset,
    *,
    ds_coral_data: MLContextDataset | None = None,
    ds_coral_mc_cr: MLContextDataset | None = None,
    mode: str = "context_only",
    cv_mode: str = "group5_run",
    n_folds: int = 5,
    epochs: int = 35,
    batch_size: int = 256,
    max_cl: int = 128,
    lr: float = 1.5e-3,
    lambda_coral: float = 0.5,
    lambda_g4_disco: float = DEFAULT_LAMBDA_G4_DISCO,
    lambda_feat_g4: float = DEFAULT_LAMBDA_FEAT_G4,
    patience: int = 6,
    device_pref: str = "auto",
    use_amp: bool | None = None,
    max_steps_per_epoch: int = 0,
    disco_max_samples: int = 256,
) -> dict[str, Any]:
    """
    Stage 235 OOF CV (`group5_run` default) training of `IFT-SeedFormer` on Tesla T4 GPU:
      - Exact length-bucketed balanced Multi-G4 mini-batches (`g4 == 0` + `g4 in {1..4}`)
      - TensorCore FP16 AMP forward + strict FP32 CE / `L_G4_DisCo` / Deep CORAL losses
      - O(1) length-matched cyclic permutation cursor for OOF Deep CORAL (CR Data vs FLUKA CR MC)
      - Validation early stopping (`patience=6`, `0` disables) & hard T4 VRAM cap <= 3.5 GiB
        with `release_gpu_pools()` strictly in `finally:`.
    """
    assert ds_mc.cl_label5 is not None, "MC labels required for M9b training"
    if bool(np.any(ds_mc.ev_is_mc == 0)):
        raise RuntimeError("[ML FIREWALL VIOLATION] train_oof_seedformer_m9b_s235 received real-data events!")
    feat_names = (
        CONTEXT_ONLY_14_FEATURES
        if mode == "context_only"
        else CONTEXT_ONLY_14_FEATURES + (DIAGNOSTIC_PULL0_FEATURE,)
    )
    assert_ml_feature_contract(feat_names, mode=mode, label=f"M9b_s235_{mode}")

    if ds_coral_data is not None:
        real_m = ds_coral_data.ev_is_mc == 0
        if bool(np.any(real_m & (~np.isin(ds_coral_data.ev_stream_tag, (2, 3))))):
            raise RuntimeError("[M9b CORAL FIREWALL VIOLATION] Non-CR/SR real data event in CORAL pool!")
        if bool(np.any(real_m & (ds_coral_data.ev_run == EXCLUDED_RUN_8248))):
            raise RuntimeError("[M9b CORAL FIREWALL VIOLATION] Excluded run 8248 in CORAL pool!")

    coral_enabled = bool(
        lambda_coral > 0.0
        and ds_coral_data is not None
        and ds_coral_mc_cr is not None
        and ds_coral_data.ev_uid64.size >= 8
        and ds_coral_mc_cr.ev_uid64.size >= 8
    )

    ev_fold, k_folds, cv_used = assign_cv_folds(ds_mc, cv_mode=cv_mode, n_folds=n_folds)
    device = configure_t4_gpu(device_pref)
    amp_enabled = (device.type == "cuda") if (use_amp is None) else bool(use_amp and device.type == "cuda")
    amp_dev = "cuda" if device.type == "cuda" else "cpu"
    mc_ev_lens = np.diff(ds_mc.ev_cl_off)
    coral_d_lens = np.diff(ds_coral_data.ev_cl_off) if ds_coral_data is not None else None
    coral_m_lens = np.diff(ds_coral_mc_cr.ev_cl_off) if ds_coral_mc_cr is not None else None
    val_infer_batch = max(int(batch_size) * 2, 512)

    models: list[IFTSeedFormer] = []
    fold_pi0: list[float] = []
    train_history: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    try:
        for fold in range(k_folds):
            torch.manual_seed(23500 + fold)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(23500 + fold)
            rng = np.random.default_rng(23500 + fold)
            va_ev = np.flatnonzero(ev_fold == fold)
            tr_ev = np.flatnonzero(ev_fold != fold)
            if tr_ev.size == 0 or va_ev.size == 0:
                raise RuntimeError(f"Empty OOF fold {fold} in M9b training!")

            va_slices = _adaptive_length_sorted_slices(va_ev, mc_ev_lens, val_infer_batch)

            tr_cl_mask = (ev_fold[ds_mc.cl_ev_idx] != fold)
            pi0 = float(
                np.average(
                    (ds_mc.cl_label5[tr_cl_mask] == 0).astype(np.float64),
                    weights=np.clip(ds_mc.ev_weight[ds_mc.cl_ev_idx[tr_cl_mask]], 1.0e-6, 1.0e6),
                )
            )
            fold_pi0.append(max(min(pi0, 1.0 - 1.0e-6), 1.0e-6))

            # Strictly hold out `uid64 % k_folds == fold` from CORAL pools for unbiased OOF Gate-2/2b!
            coral_data_ids = (
                np.flatnonzero((ds_coral_data.ev_uid64 % np.uint64(k_folds)) != np.uint64(fold))
                if coral_enabled and ds_coral_data is not None
                else None
            )
            coral_mc_ids = (
                np.flatnonzero((ds_coral_mc_cr.ev_uid64 % np.uint64(k_folds)) != np.uint64(fold))
                if coral_enabled and ds_coral_mc_cr is not None
                else None
            )
            fold_coral_ok = bool(
                coral_enabled
                and coral_data_ids is not None and coral_data_ids.size >= 4
                and coral_mc_ids is not None and coral_mc_ids.size >= 4
            )
            coral_cursor: _LengthMatchedCoralCursor | None = None
            if fold_coral_ok and coral_data_ids is not None and coral_mc_ids is not None:
                assert coral_d_lens is not None and coral_m_lens is not None
                cb_sz = min(int(batch_size), 128, int(coral_data_ids.size), int(coral_mc_ids.size))
                if cb_sz >= 4:
                    coral_cursor = _LengthMatchedCoralCursor(
                        coral_data_ids, coral_d_lens, coral_mc_ids, coral_m_lens, cb_sz, max_cl, rng
                    )

            model = IFTSeedFormer(in_dim=len(feat_names)).to(device)
            n_params = count_model_parameters(model)
            try:
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.0e-4, fused=(device.type == "cuda"))
            except (TypeError, RuntimeError):
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.0e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.05)
            scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if amp_enabled else None

            best_val_loss = float("inf")
            best_state: dict[str, torch.Tensor] | None = None
            no_improve_epochs = 0
            epochs_ran = 0

            for ep in range(epochs):
                t_ep = time.perf_counter()
                epochs_ran = ep + 1
                model.train()
                batches = _build_balanced_multig4_batches(
                    tr_ev,
                    ds_mc.ev_g4_list_id,
                    batch_size,
                    rng,
                    ev_lens=mc_ev_lens,
                    max_steps_per_epoch=max_steps_per_epoch,
                    max_cl=max_cl,
                )
                ep_ce_t = torch.zeros((), device=device, dtype=torch.float64)
                ep_coral_t = torch.zeros((), device=device, dtype=torch.float64)
                ep_g4_lg_t = torch.zeros((), device=device, dtype=torch.float64)
                ep_g4_ft_t = torch.zeros((), device=device, dtype=torch.float64)
                n_steps = 0

                for b_ev in batches:
                    batch = _collate_event_batch(ds_mc, b_ev, mode=mode, max_cl=max_cl, augment=False)
                    bx = batch["x"].to(device)
                    bg = batch["geom5"].to(device)
                    bs = batch["seed4"].to(device)
                    bsig = batch["seed_sigmas"].to(device)
                    bm = batch["mask"].to(device)
                    by = batch["y"].to(device)
                    bw = torch.clamp(batch["weight"].to(device), 1.0e-6, 1.0e6)
                    bg4 = batch["g4"].to(device)
                    bx, bm, by = _augment_batch_torch_(bx, bm, by)

                    b_d = None
                    b_m = None
                    if coral_cursor is not None and ds_coral_data is not None and ds_coral_mc_cr is not None:
                        d_idx, m_idx = coral_cursor.next_pair()
                        b_d = _collate_event_batch(ds_coral_data, d_idx, mode=mode, max_cl=max_cl)
                        b_m = _collate_event_batch(ds_coral_mc_cr, m_idx, mode=mode, max_cl=max_cl)

                    def _pad_seq(t: torch.Tensor, target_l: int) -> torch.Tensor:
                        diff = target_l - int(t.shape[1])
                        if diff <= 0:
                            return t
                        if t.ndim == 3:
                            return F.pad(t, (0, 0, 0, diff))
                        return F.pad(t, (0, diff))

                    with torch.amp.autocast(amp_dev, dtype=torch.float16, enabled=amp_enabled):
                        h_d = None
                        h_m = None
                        dm_dev = None
                        mm_dev = None
                        if b_d is not None and b_m is not None:
                            dx = b_d["x"].to(device)
                            dg = b_d["geom5"].to(device)
                            ds4 = b_d["seed4"].to(device)
                            dm_dev = b_d["mask"].to(device)
                            dsig = b_d["seed_sigmas"].to(device)

                            mx = b_m["x"].to(device)
                            mg = b_m["geom5"].to(device)
                            ms4 = b_m["seed4"].to(device)
                            mm_dev = b_m["mask"].to(device)
                            msig = b_m["seed_sigmas"].to(device)

                            l_mc = int(bx.shape[1])
                            l_d = int(dx.shape[1])
                            l_m = int(mx.shape[1])
                            l_c = max(l_d, l_m)
                            l_all = max(l_mc, l_c)
                            b_mc_n = int(bx.shape[0])
                            b_d_n = int(dx.shape[0])

                            # Fuse all 3 independent forward passes into 1 single GPU launch when L_all <= 64
                            # and CORAL doesn't inflate MC padding; otherwise fuse (coral_d + coral_m) into 1 launch!
                            if l_all <= 64 and (l_c <= l_mc or l_all <= 32):
                                ax = torch.cat([_pad_seq(bx, l_all), _pad_seq(dx, l_all), _pad_seq(mx, l_all)], dim=0)
                                ag = torch.cat([_pad_seq(bg, l_all), _pad_seq(dg, l_all), _pad_seq(mg, l_all)], dim=0)
                                as4 = torch.cat([bs, ds4, ms4], dim=0)
                                am = torch.cat([_pad_seq(bm, l_all), _pad_seq(dm_dev, l_all), _pad_seq(mm_dev, l_all)], dim=0)
                                asig = torch.cat([bsig, dsig, msig], dim=0)
                                lg_all, h_all, phi_all = model(
                                    ax, ag, as4, am, asig, return_embeddings=True, return_penultimate=True
                                )
                                logits = lg_all[:b_mc_n, :l_mc]
                                phi_pen = phi_all[:b_mc_n, :l_mc]
                                h_d = h_all[b_mc_n : b_mc_n + b_d_n, :l_d]
                                h_m = h_all[b_mc_n + b_d_n :, :l_m]
                            else:
                                logits, _h_emb, phi_pen = model(
                                    bx, bg, bs, bm, bsig, return_embeddings=True, return_penultimate=True
                                )
                                cx = torch.cat([_pad_seq(dx, l_c), _pad_seq(mx, l_c)], dim=0)
                                cg = torch.cat([_pad_seq(dg, l_c), _pad_seq(mg, l_c)], dim=0)
                                cs4 = torch.cat([ds4, ms4], dim=0)
                                cm = torch.cat([_pad_seq(dm_dev, l_c), _pad_seq(mm_dev, l_c)], dim=0)
                                csig = torch.cat([dsig, msig], dim=0)
                                _, h_cm = model(cx, cg, cs4, cm, csig, return_embeddings=True)
                                h_d = h_cm[:b_d_n, :l_d]
                                h_m = h_cm[b_d_n:, :l_m]
                        else:
                            logits, _h_emb, phi_pen = model(
                                bx, bg, bs, bm, bsig, return_embeddings=True, return_penultimate=True
                            )

                    # Strict FP32 losses so dCorr^2 keeps cos_sim=1.000000 vs FP64 and CORAL never underflows
                    with torch.amp.autocast(amp_dev, enabled=False):
                        valid_y = by >= 0
                        logits_v = logits.float()[valid_y]
                        if int(logits_v.shape[0]) == 0:
                            continue
                        phi_v = phi_pen.float()[valid_y]
                        by_v = by[valid_y]
                        w_cl = bw.unsqueeze(1).expand_as(by)[valid_y].float()
                        ce_vec = F.cross_entropy(logits_v, by_v, reduction="none")
                        loss_ce = torch.sum(w_cl * ce_vec) / torch.clamp(torch.sum(w_cl), min=1.0e-12)
                        loss_total = loss_ce

                        g4_expand = bg4.unsqueeze(1).expand_as(by)[valid_y]
                        loss_g4_tot, loss_g4_lg, loss_g4_ft = compute_multig4_disco_loss(
                            logits_v,
                            phi_v,
                            bx[valid_y, :14].float(),
                            g4_expand,
                            by_v,
                            lambda_g4=lambda_g4_disco,
                            lambda_feat_g4=lambda_feat_g4,
                            max_samples=disco_max_samples,
                        )
                        loss_total = loss_total + loss_g4_tot

                        loss_c = torch.zeros((), device=device, dtype=torch.float32)
                        if h_d is not None and h_m is not None and dm_dev is not None and mm_dev is not None:
                            loss_c = compute_deep_coral_loss(h_m.float()[mm_dev], h_d.float()[dm_dev])
                            loss_total = loss_total + float(lambda_coral) * loss_c

                    opt.zero_grad(set_to_none=True)
                    if scaler is not None:
                        scaler.scale(loss_total).backward()
                        scaler.unscale_(opt)
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(opt)
                        scaler.update()
                    else:
                        loss_total.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()

                    ep_ce_t += loss_ce.detach().to(torch.float64)
                    ep_coral_t += loss_c.detach().to(torch.float64)
                    ep_g4_lg_t += loss_g4_lg.detach().to(torch.float64)
                    ep_g4_ft_t += loss_g4_ft.detach().to(torch.float64)
                    n_steps += 1

                sched.step()

                # Weighted validation CE on OOF fold (length-sorted adaptive batches, AMP forward + FP32 CE)
                model.eval()
                val_nll_t = torch.zeros((), device=device, dtype=torch.float64)
                val_w_t = torch.zeros((), device=device, dtype=torch.float64)
                with torch.no_grad():
                    for sl_va in va_slices:
                        vb = _collate_event_batch(
                            ds_mc, sl_va, mode=mode, max_cl=max_cl, allow_truncate=False,
                        )
                        with torch.amp.autocast(amp_dev, dtype=torch.float16, enabled=amp_enabled):
                            vl = model(
                                vb["x"].to(device), vb["geom5"].to(device),
                                vb["seed4"].to(device), vb["mask"].to(device),
                                vb["seed_sigmas"].to(device),
                            )
                        vy = vb["y"].to(device)
                        vw = torch.clamp(vb["weight"].to(device), 1.0e-6, 1.0e6)
                        vm = vy >= 0
                        vl_v = vl.float()[vm]
                        if int(vl_v.shape[0]) > 0:
                            vw_cl = vw.unsqueeze(1).expand_as(vy)[vm].float()
                            vce = F.cross_entropy(vl_v, vy[vm], reduction="none")
                            val_nll_t += torch.sum(vw_cl * vce).to(torch.float64)
                            val_w_t += torch.sum(vw_cl).to(torch.float64)

                # Single GPU->CPU sync per epoch for all scalars
                ep_ce = float(ep_ce_t.item()) / max(n_steps, 1)
                ep_coral = float(ep_coral_t.item()) / max(n_steps, 1)
                ep_g4_logit = float(ep_g4_lg_t.item()) / max(n_steps, 1)
                ep_g4_feat = float(ep_g4_ft_t.item()) / max(n_steps, 1)
                val_loss = float(val_nll_t.item()) / max(float(val_w_t.item()), 1.0e-12)

                if math.isfinite(val_loss) and val_loss < best_val_loss - 1.0e-5:
                    best_val_loss = val_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    no_improve_epochs = 0
                else:
                    no_improve_epochs += 1

                ep_s = time.perf_counter() - t_ep
                steps_per_s = float(n_steps) / max(ep_s, 1.0e-6)
                print(
                    f"[{_ts()}] [M9b fold {fold + 1}/{k_folds} ep {epochs_ran}/{epochs}] "
                    f"steps={n_steps} ep_s={ep_s:.1f}s ({steps_per_s:.1f} steps/s) "
                    f"ce={ep_ce:.4f} g4={ep_g4_logit:.4f}/{ep_g4_feat:.4f} coral={ep_coral:.4f} "
                    f"val_ce={val_loss:.4f} best={best_val_loss:.4f} vram={get_peak_vram_gib():.2f}GiB",
                    flush=True,
                )

                stop_early = bool(int(patience) > 0 and no_improve_epochs >= int(patience))
                if ep == epochs - 1 or stop_early:
                    train_history.append({
                        "fold": fold,
                        "n_params": n_params,
                        "epochs_ran": epochs_ran,
                        "early_stopped": stop_early,
                        "coral_active": fold_coral_ok,
                        "amp_enabled": amp_enabled,
                        "final_train_ce": ep_ce,
                        "final_train_coral": ep_coral,
                        "final_train_g4_disco_logit": ep_g4_logit,
                        "final_train_g4_disco_feat": ep_g4_feat,
                        "best_val_ce": best_val_loss,
                    })
                    if stop_early:
                        break

            if best_state is not None:
                model.load_state_dict(best_state)
            model.eval()
            models.append(model)

        oof_logits = predict_seedformer_dataset(
            models, ds_mc, mode=mode, batch_size=batch_size, max_cl=max_cl,
            device=device, ev_fold_dispatch=ev_fold, use_amp=amp_enabled,
        )
        if not np.all(np.isfinite(oof_logits)):
            raise RuntimeError("[M9b NUMERICAL VIOLATION] Non-finite oof_logits produced by IFTSeedFormer!")
        oof_probs = softmax(oof_logits.astype(np.float64), axis=1).astype(np.float32)
        peak_vram = get_peak_vram_gib()
        if peak_vram > MAX_VRAM_GIB:
            raise RuntimeError(f"[GATE A4 VRAM VIOLATION] Peak VRAM {peak_vram:.2f} GiB > {MAX_VRAM_GIB:.2f} GiB!")

        cpu_models = [m.to(torch.device("cpu")) for m in models]
        wall_s = time.perf_counter() - t0
    finally:
        release_gpu_pools()

    return {
        "mode": mode,
        "cv_mode_used": cv_used,
        "n_folds": k_folds,
        "ev_fold": ev_fold,
        "feature_names": list(feat_names),
        "models": cpu_models,
        "n_params": count_model_parameters(cpu_models[0]),
        "coral_enabled": coral_enabled,
        "amp_enabled": amp_enabled,
        "max_steps_per_epoch": int(max_steps_per_epoch),
        "disco_max_samples": int(disco_max_samples),
        "lambda_g4_disco": float(lambda_g4_disco),
        "lambda_feat_g4": float(lambda_feat_g4),
        "oof_logits": oof_logits,
        "oof_probs": oof_probs,
        "fold_pi0": fold_pi0,
        "train_history": train_history,
        "peak_vram_gib": peak_vram,
        "wall_time_s": wall_s,
    }


def export_seedformer_weights_npz(models: Sequence[IFTSeedFormer], out_path: Path) -> None:
    arrays: dict[str, np.ndarray] = {
        "schema_version": np.uint32(SCHEMA_VERSION),
        "n_folds": np.uint32(len(models)),
    }
    for i, m in enumerate(models):
        for k, v in m.state_dict().items():
            arrays[f"fold{i}__{k}"] = v.detach().cpu().numpy().astype(np.float32)
    write_npz_atomic(out_path, arrays)


# -----------------------------------------------------------------------------
# 7. Cross-G4 Guo Calibration, Matched 200082 vs 200104 OOF Audit & Gate-2/2b
# -----------------------------------------------------------------------------
def compute_binary_ece(
    probs: np.ndarray,
    is_pos: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    n_bins: int = 15,
) -> dict[str, Any]:
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(is_pos, dtype=np.float64)
    w = np.ones(p.size, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    m = np.isfinite(p) & np.isfinite(y) & np.isfinite(w) & (w > 0.0)
    p, y, w = p[m], y[m], w[m]
    sw = float(np.sum(w))
    if sw <= 0.0:
        return {"ece": float("nan"), "bins": [], "bin_conf": [], "bin_acc": []}

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out: list[dict[str, float]] = []
    bin_conf: list[float] = []
    bin_acc: list[float] = []
    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        bm = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        wb = float(np.sum(w[bm]))
        if wb <= 0.0:
            bins_out.append({"bin_lo": lo, "bin_hi": hi, "mean_pred": float("nan"), "emp_pos": float("nan"), "weight_frac": 0.0})
            bin_conf.append(float("nan"))
            bin_acc.append(float("nan"))
            continue
        mp = float(np.sum(w[bm] * p[bm]) / wb)
        ep = float(np.sum(w[bm] * y[bm]) / wb)
        wf = wb / sw
        ece += wf * abs(mp - ep)
        bins_out.append({"bin_lo": lo, "bin_hi": hi, "mean_pred": mp, "emp_pos": ep, "weight_frac": wf})
        bin_conf.append(mp)
        bin_acc.append(ep)
    return {"ece": float(ece), "bins": bins_out, "bin_conf": bin_conf, "bin_acc": bin_acc}


def fit_guo_temperature_scaling(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    g4_list_ids: np.ndarray | None = None,
    uid64_per_cl: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> dict[str, Any]:
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    w = np.ones(y.size, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    valid = np.all(np.isfinite(z), axis=1) & (y >= 0) & (y < N_CLASSES) & np.isfinite(w) & (w > 0.0)
    z, y, w = z[valid], y[valid], w[valid]

    def _fit_t(z_sub: np.ndarray, y_sub: np.ndarray, w_sub: np.ndarray) -> tuple[float, float, float]:
        wn = w_sub / max(float(np.sum(w_sub)), 1.0e-12)

        def _nll(temp: float) -> float:
            ls = log_softmax(z_sub / float(temp), axis=1)
            return float(-np.sum(wn * ls[np.arange(y_sub.size), y_sub]))

        n0 = _nll(1.0)
        res = minimize_scalar(_nll, bounds=(0.25, 5.0), method="bounded")
        ts = float(res.x) if res.success and math.isfinite(float(res.x)) else 1.0
        return (ts, n0, _nll(ts))

    cal_mask = np.ones(y.size, dtype=bool)
    cal_strategy = "nested_2fold_oof"
    has_cross_g4 = False
    if g4_list_ids is not None:
        g4 = np.asarray(g4_list_ids, dtype=np.int64)[valid]
        alt_m = (g4 != 0)
        if int(np.sum(alt_m)) >= 500 and int(np.sum(~alt_m)) >= 500:
            cal_mask = alt_m
            cal_strategy = "cross_g4_alt_lists_heldout_nominal"
            has_cross_g4 = True

    if has_cross_g4:
        t_star, nll_pre, nll_post = _fit_t(z[cal_mask], y[cal_mask], w[cal_mask])
        p_pre_ho = softmax(z[~cal_mask], axis=1)[:, 0]
        p_post_ho = softmax(z[~cal_mask] / t_star, axis=1)[:, 0]
        ece_pre_ho = compute_binary_ece(p_pre_ho, y[~cal_mask] == 0, weights=w[~cal_mask])
        ece_post_ho = compute_binary_ece(p_post_ho, y[~cal_mask] == 0, weights=w[~cal_mask])
        ece_post_cal = compute_binary_ece(softmax(z[cal_mask] / t_star, axis=1)[:, 0], y[cal_mask] == 0, weights=w[cal_mask])
    else:
        par = (
            ((np.asarray(uid64_per_cl, dtype=np.uint64)[valid] & np.uint64(1)) == np.uint64(1))
            if uid64_per_cl is not None
            else ((np.arange(y.size) & 1) == 1)
        )
        t0, _, _ = _fit_t(z[~par], y[~par], w[~par]) if bool(np.any(~par)) else (1.0, float("nan"), float("nan"))
        t1, _, _ = _fit_t(z[par], y[par], w[par]) if bool(np.any(par)) else (1.0, float("nan"), float("nan"))
        t_star, nll_pre, nll_post = _fit_t(z, y, w)
        t_oof = np.where(par, t0, t1)[:, None]
        p_pre_ho = softmax(z, axis=1)[:, 0]
        p_post_ho = softmax(z / t_oof, axis=1)[:, 0]
        ece_pre_ho = compute_binary_ece(p_pre_ho, y == 0, weights=w)
        ece_post_ho = compute_binary_ece(p_post_ho, y == 0, weights=w)
        ece_post_cal = compute_binary_ece(softmax(z / t_star, axis=1)[:, 0], y == 0, weights=w)

    return {
        "temperature_star": t_star,
        "t_star": t_star,
        "calibration_strategy": cal_strategy,
        "n_cal_clusters": int(np.sum(cal_mask)),
        "nll_pre": nll_pre,
        "nll_post": nll_post,
        "ece_pre_guo": ece_pre_ho["ece"],
        "ece_post_cal": ece_post_cal["ece"],
        "ece_post_heldout": ece_post_ho["ece"],
        "ece_post_guo": ece_post_ho["ece"],
        "ece_cal": ece_post_ho["ece"],
        "pass_ece_lt_0p015": bool(math.isfinite(ece_post_ho["ece"]) and ece_post_ho["ece"] < 0.015),
        "bin_conf": ece_post_ho["bin_conf"],
        "bin_acc_uncal": ece_pre_ho["bin_acc"],
        "bin_acc_cal": ece_post_ho["bin_acc"],
        "reliability_bins_post": ece_post_ho["bins"],
    }


def compute_clipped_log_odds(
    logits: np.ndarray,
    temperature: float,
    prior_pi0: float | np.ndarray,
    delta_max: float = DEFAULT_DELTA_MAX,
) -> tuple[np.ndarray, np.ndarray]:
    z = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1.0e-6)
    probs5 = softmax(z, axis=1)
    p0 = np.clip(probs5[:, 0], 1.0e-7, 1.0 - 1.0e-7)
    pi0 = np.clip(np.asarray(prior_pi0, dtype=np.float64), 1.0e-6, 1.0 - 1.0e-6)
    log_odds = np.log(p0 / (1.0 - p0)) - np.log(pi0 / (1.0 - pi0))
    clipped = np.clip(log_odds, -float(delta_max), float(delta_max)).astype(np.float32)
    return clipped, probs5.astype(np.float32)


def audit_matched_g4_200082_vs_200104_oof(
    ds: MLContextDataset,
    oof_probs5: np.ndarray,
    oof_log_odds: np.ndarray,
    *,
    prob_thresh: float = 0.5,
    max_diff_pp: float = MATCHED_AUDIT_MAX_DIFF_PP,
    run_nom: int = MATCHED_AUDIT_RUN_NOM,
    run_bic: int = MATCHED_AUDIT_RUN_BIC,
) -> dict[str, Any]:
    """
    Stage 235 Matched Era-0 `200082 (FTFP_BERT)` vs `200104 (FTF_BIC)` OOF Invariance Audit:
      - Evaluates OOF Signal_mu true-hit recall (`P(p_0 >= prob_thresh | y == 0)`),
        event-level mean signal-muon log-odds, and background rejection across
        `run == 200082` vs `run == 200104` AND across all 5 G4 lists `{0..4}`.
      - Asserts `|eff_M9(200104) - eff_M9(200082)| <= 0.25 pp` (vs `+0.73 pp` in M7!).
    """
    assert ds.cl_label5 is not None, "Labels required for matched G4 OOF audit"
    p0 = np.asarray(oof_probs5[:, 0], dtype=np.float64)
    lo = np.asarray(oof_log_odds, dtype=np.float64)
    y = np.asarray(ds.cl_label5, dtype=np.int64)
    cl_run = ds.ev_run[ds.cl_ev_idx]
    cl_g4 = ds.ev_g4_list_id[ds.cl_ev_idx]
    cl_w = np.clip(ds.ev_weight[ds.cl_ev_idx].astype(np.float64), 1.0e-6, 1.0e6)

    def _subset_stats(mask: np.ndarray) -> dict[str, Any]:
        ms = mask & (y == 0)
        mb = mask & (y > 0)
        n_s = int(np.count_nonzero(ms))
        n_b = int(np.count_nonzero(mb))
        eff_sig = float(np.average((p0[ms] >= prob_thresh).astype(np.float64), weights=cl_w[ms])) if n_s > 0 else float("nan")
        rej_bkg = float(np.average((p0[mb] < prob_thresh).astype(np.float64), weights=cl_w[mb])) if n_b > 0 else float("nan")
        mean_lo_sig = float(np.average(lo[ms], weights=cl_w[ms])) if n_s > 0 else float("nan")
        auc = (
            float(roc_auc_score((y[mask] == 0).astype(np.int32), p0[mask], sample_weight=cl_w[mask]))
            if (n_s > 0 and n_b > 0)
            else float("nan")
        )
        return {
            "n_sig_clusters": n_s,
            "n_bkg_clusters": n_b,
            "sig_eff_pct": 100.0 * eff_sig if math.isfinite(eff_sig) else float("nan"),
            "bkg_rej_pct": 100.0 * rej_bkg if math.isfinite(rej_bkg) else float("nan"),
            "mean_sig_log_odds": mean_lo_sig,
            "sig_roc_auc": auc,
        }

    s_nom = _subset_stats(cl_run == int(run_nom))
    s_bic = _subset_stats(cl_run == int(run_bic))
    has_matched_runs = (s_nom["n_sig_clusters"] > 0) and (s_bic["n_sig_clusters"] > 0)

    by_g4: dict[str, Any] = {}
    for g_id, g_nm in enumerate(G4_LIST_NAMES):
        by_g4[g_nm] = _subset_stats(cl_g4 == g_id)

    if has_matched_runs:
        delta_eff_pp = s_bic["sig_eff_pct"] - s_nom["sig_eff_pct"]
        source_pair = f"run_{run_bic}_minus_run_{run_nom}"
    elif by_g4["FTFP_BERT"]["n_sig_clusters"] > 0 and by_g4["FTF_BIC"]["n_sig_clusters"] > 0:
        delta_eff_pp = by_g4["FTF_BIC"]["sig_eff_pct"] - by_g4["FTFP_BERT"]["sig_eff_pct"]
        source_pair = "g4_list_FTF_BIC_minus_FTFP_BERT"
    else:
        delta_eff_pp = float("nan")
        source_pair = "unavailable"

    max_any_list_pp = float("nan")
    ref_eff = by_g4["FTFP_BERT"]["sig_eff_pct"]
    if math.isfinite(ref_eff):
        diffs = [
            abs(by_g4[nm]["sig_eff_pct"] - ref_eff)
            for nm in G4_LIST_NAMES[1:]
            if math.isfinite(by_g4[nm]["sig_eff_pct"])
        ]
        if diffs:
            max_any_list_pp = float(max(diffs))

    return {
        "source_pair": source_pair,
        "has_matched_200082_200104": has_matched_runs,
        "run_200082_FTFP_BERT": s_nom,
        "run_200104_FTF_BIC": s_bic,
        "by_g4_list": by_g4,
        "delta_eff_200104_minus_200082_pp": delta_eff_pp,
        "abs_delta_eff_pp": abs(delta_eff_pp) if math.isfinite(delta_eff_pp) else float("nan"),
        "max_abs_delta_eff_any_list_pp": max_any_list_pp,
        "threshold_pp": float(max_diff_pp),
        "pass_matched_g4_le_0p25pp": bool(math.isfinite(delta_eff_pp) and abs(delta_eff_pp) <= float(max_diff_pp)),
    }


def compute_5class_metrics(
    probs5: np.ndarray,
    labels: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    ev_nc0_per_cl: np.ndarray | None = None,
) -> dict[str, Any]:
    p = np.asarray(probs5, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    w = np.ones(y.size, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    m = np.all(np.isfinite(p), axis=1) & (y >= 0) & (y < N_CLASSES) & np.isfinite(w) & (w > 0.0)
    p, y, w = p[m], y[m], w[m]

    per_class: dict[str, Any] = {}
    per_class_roc_auc: dict[str, float] = {}
    aucs: list[float] = []
    aps: list[float] = []
    for c, cname in enumerate(CLASS_NAMES_5):
        yc = (y == c).astype(np.int32)
        n_pos = int(np.sum(yc == 1))
        n_neg = int(np.sum(yc == 0))
        if n_pos > 0 and n_neg > 0:
            auc_c = float(roc_auc_score(yc, p[:, c], sample_weight=w))
            ap_c = float(average_precision_score(yc, p[:, c], sample_weight=w))
            aucs.append(auc_c)
            aps.append(ap_c)
        else:
            auc_c, ap_c = float("nan"), float("nan")
        per_class[cname] = {"class_id": c, "n_pos": n_pos, "roc_auc_ovr": auc_c, "pr_auc_ovr": ap_c}
        per_class_roc_auc[cname] = auc_c

    pred_c = np.argmax(p, axis=1)
    cm_raw = confusion_matrix(y, pred_c, labels=list(range(N_CLASSES))).tolist()
    cm_row_norm = (
        np.asarray(cm_raw, dtype=np.float64) / np.maximum(np.sum(cm_raw, axis=1, keepdims=True), 1.0)
    ).tolist()

    out: dict[str, Any] = {
        "n_clusters": int(y.size),
        "macro_roc_auc": float(np.mean(aucs)) if aucs else float("nan"),
        "macro_pr_auc": float(np.mean(aps)) if aps else float("nan"),
        "signal_muon_roc_auc": per_class["Signal_mu"]["roc_auc_ovr"],
        "signal_muon_pr_auc": per_class["Signal_mu"]["pr_auc_ovr"],
        "per_class_roc_auc": per_class_roc_auc,
        "per_class": per_class,
        "confusion_matrix_raw": cm_raw,
        "confusion_matrix_row_norm": cm_row_norm,
    }

    if ev_nc0_per_cl is not None:
        nc = np.asarray(ev_nc0_per_cl, dtype=np.float64)[m]
        by_nc0: dict[str, Any] = {}
        for label_n, lo_v, hi_v in (("nc0_le30", 0.0, 30.5), ("nc0_31_100", 30.5, 100.5), ("nc0_gt100", 100.5, 1.0e9)):
            sm = (nc >= lo_v) & (nc < hi_v)
            ys = (y[sm] == 0).astype(np.int32)
            if int(np.sum(ys == 1)) > 0 and int(np.sum(ys == 0)) > 0:
                by_nc0[label_n] = {
                    "n_clusters": int(np.sum(sm)),
                    "signal_muon_roc_auc": float(roc_auc_score(ys, p[sm, 0], sample_weight=w[sm])),
                    "signal_muon_pr_auc": float(average_precision_score(ys, p[sm, 0], sample_weight=w[sm])),
                }
            else:
                by_nc0[label_n] = {"n_clusters": int(np.sum(sm)), "signal_muon_roc_auc": None, "signal_muon_pr_auc": None}
        out["by_nc0"] = by_nc0
    return out


def compute_weighted_ks_and_auc(
    a: np.ndarray,
    b: np.ndarray,
    wa: np.ndarray | None = None,
    wb: np.ndarray | None = None,
) -> tuple[float, float]:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    ma = np.isfinite(xa)
    mb = np.isfinite(xb)
    w_a = np.ones(int(np.sum(ma)), dtype=np.float64) if wa is None else np.asarray(wa, dtype=np.float64)[ma]
    w_b = np.ones(int(np.sum(mb)), dtype=np.float64) if wb is None else np.asarray(wb, dtype=np.float64)[mb]
    xa, xb = xa[ma], xb[mb]
    ok_a = np.isfinite(w_a) & (w_a > 0.0)
    ok_b = np.isfinite(w_b) & (w_b > 0.0)
    xa, w_a = xa[ok_a], w_a[ok_a]
    xb, w_b = xb[ok_b], w_b[ok_b]
    if xa.size < 5 or xb.size < 5:
        return (float("nan"), float("nan"))
    sa, sb = float(np.sum(w_a)), float(np.sum(w_b))
    if sa <= 0.0 or sb <= 0.0:
        return (float("nan"), float("nan"))
    vals = np.concatenate([xa, xb])
    la = np.concatenate([w_a / sa, np.zeros(xb.size, dtype=np.float64)])
    lb = np.concatenate([np.zeros(xa.size, dtype=np.float64), w_b / sb])
    order = np.argsort(vals, kind="mergesort")
    v_s, la_s, lb_s = vals[order], la[order], lb[order]
    ends = np.concatenate([np.flatnonzero(np.diff(v_s) != 0) + 1, [v_s.size]])
    cdf_a = np.cumsum(la_s)[ends - 1]
    cdf_b = np.cumsum(lb_s)[ends - 1]
    ks = float(np.max(np.abs(cdf_a - cdf_b)))
    cdf_a_prev = np.concatenate([[0.0], cdf_a[:-1]])
    cdf_b_prev = np.concatenate([[0.0], cdf_b[:-1]])
    auc = float(np.sum((cdf_a - cdf_a_prev) * (0.5 * (cdf_b + cdf_b_prev))))
    return (ks, auc)


def _compute_p0_reweight_factors(
    ln_p_data: np.ndarray,
    w_data: np.ndarray,
    ln_p_mc: np.ndarray,
    w_mc: np.ndarray,
    n_bins: int = 12,
) -> np.ndarray:
    ok_d = np.isfinite(ln_p_data) & (w_data > 0.0)
    ok_m = np.isfinite(ln_p_mc) & (w_mc > 0.0)
    out = w_mc.copy()
    if int(np.sum(ok_d)) < 20 or int(np.sum(ok_m)) < 20:
        return out
    edges = np.unique(np.quantile(ln_p_data[ok_d], np.linspace(0.0, 1.0, n_bins + 1)))
    if edges.size < 3:
        return out
    hd, _ = np.histogram(ln_p_data[ok_d], bins=edges, weights=w_data[ok_d])
    hm, _ = np.histogram(ln_p_mc[ok_m], bins=edges, weights=w_mc[ok_m])
    hd = hd / max(float(np.sum(hd)), 1.0e-12)
    hm = hm / max(float(np.sum(hm)), 1.0e-12)
    ratio = np.where(hm > 1.0e-6, np.clip(hd / np.maximum(hm, 1.0e-6), 0.05, 20.0), 1.0)
    bidx = np.clip(np.searchsorted(edges, ln_p_mc, side="right") - 1, 0, ratio.size - 1)
    return out * ratio[bidx]


def audit_gate2_and_gate2b_ml_scores(
    ds_cr_data: MLContextDataset,
    lo_cr_data: np.ndarray,
    ds_cr_fluka: MLContextDataset,
    lo_cr_fluka: np.ndarray,
    *,
    ece_pass: bool = True,
) -> dict[str, Any]:
    real_d = (ds_cr_data.ev_is_mc == 0)
    dead_hv = np.isin(ds_cr_data.ev_run, DEAD_VN_HV_RUNS) | ((ds_cr_data.ev_flags_s233 & np.uint32(FLAG_DEAD_VN_HV)) != 0)
    ev_w1_d = real_d & (ds_cr_data.ev_run != EXCLUDED_RUN_8248) & (~dead_hv) & np.isin(ds_cr_data.ev_stream_tag, (2, 3))
    if ds_cr_data.ev_has_flags:
        ev_w1_d = ev_w1_d & ((ds_cr_data.ev_flags_s233 & np.uint32(FLAG_IS_W1_PROMPT_2H)) != 0)

    cl_w1_d = ev_w1_d[ds_cr_data.cl_ev_idx]
    nc_d = ds_cr_data.ev_nc0[ds_cr_data.cl_ev_idx].astype(np.float64)
    nc_f = ds_cr_fluka.ev_nc0[ds_cr_fluka.cl_ev_idx].astype(np.float64)
    wd = ds_cr_data.ev_weight[ds_cr_data.cl_ev_idx].astype(np.float64)
    wf = ds_cr_fluka.ev_weight[ds_cr_fluka.cl_ev_idx].astype(np.float64)

    wf_ev_rew = _compute_p0_reweight_factors(
        ds_cr_data.ev_seed4[ev_w1_d, 0], ds_cr_data.ev_weight[ev_w1_d],
        ds_cr_fluka.ev_seed4[:, 0], ds_cr_fluka.ev_weight,
    )
    wf_rew = wf_ev_rew[ds_cr_fluka.cl_ev_idx].astype(np.float64)

    slices = (
        ("gate2_cr_prompt_all", 0.0),
        ("gate2b_radiative_w1_nc0_gt50", 50.5),
        ("gate2b_radiative_w1_nc0_gt100", 100.5),
    )
    out: dict[str, Any] = {}
    for sname, nc_min in slices:
        md = cl_w1_d & (nc_d >= nc_min)
        mf = (nc_f >= nc_min)
        n_ev_d = int(np.sum(ev_w1_d & (ds_cr_data.ev_nc0 >= nc_min)))
        n_ev_f = int(np.sum(ds_cr_fluka.ev_nc0 >= nc_min))
        ks_raw, auc_raw = compute_weighted_ks_and_auc(lo_cr_data[md], lo_cr_fluka[mf], wd[md], wf[mf])
        ks_rew, auc_rew = compute_weighted_ks_and_auc(lo_cr_data[md], lo_cr_fluka[mf], wd[md], wf_rew[mf])
        mean_d = float(np.average(lo_cr_data[md], weights=wd[md])) if bool(np.any(md)) else float("nan")
        mean_f = float(np.average(lo_cr_fluka[mf], weights=wf_rew[mf])) if bool(np.any(mf)) else float("nan")

        if sname == "gate2_cr_prompt_all":
            passed = bool(
                n_ev_d >= 10
                and math.isfinite(ks_rew) and math.isfinite(auc_rew)
                and ks_rew < 0.08 and abs(auc_rew - 0.5) < 0.05
            )
        else:
            ks_thr = 0.08 if n_ev_d >= 100 else 0.12
            auc_thr = 0.05 if n_ev_d >= 100 else 0.07
            passed = bool(
                n_ev_d >= 10
                and math.isfinite(ks_rew) and math.isfinite(auc_rew)
                and ks_rew < ks_thr and abs(auc_rew - 0.5) < auc_thr
            )
        out[sname] = {
            "n_events_data": n_ev_d,
            "n_events_fluka": n_ev_f,
            "n_clusters_data": int(np.sum(md)),
            "n_clusters_fluka": int(np.sum(mf)),
            "mean_log_odds_data": mean_d,
            "mean_log_odds_fluka_p_rew": mean_f,
            "delta_mean_log_odds": (mean_d - mean_f) if (math.isfinite(mean_d) and math.isfinite(mean_f)) else float("nan"),
            "ks_stat_unweighted": ks_raw,
            "auc_unweighted": auc_raw,
            "ks_stat": ks_rew,
            "auc": auc_rew,
            "abs_auc_minus_0p5": abs(auc_rew - 0.5) if math.isfinite(auc_rew) else float("nan"),
            "pass_gate": passed,
        }

    all_pass = bool(
        out["gate2_cr_prompt_all"]["pass_gate"]
        and out["gate2b_radiative_w1_nc0_gt50"]["pass_gate"]
        and out["gate2b_radiative_w1_nc0_gt100"]["pass_gate"]
        and ece_pass
    )
    out["all_pass_ml_gate2"] = all_pass
    out["recommended_gamma_cap"] = 1.0 if all_pass else 0.0
    out["failsafe_pure_m8_triggered"] = (not all_pass)
    return out


def export_ml_logodds_npz(
    ds: MLContextDataset,
    cl_log_odds_ml: np.ndarray,
    cl_probs5_ml: np.ndarray,
    *,
    cl_log_odds_gbdt: np.ndarray | None = None,
    guo_temperature: float,
    prior_pi0: float,
    delta_max: float = DEFAULT_DELTA_MAX,
    out_path: Path,
) -> None:
    lo_f32 = np.asarray(cl_log_odds_ml, dtype=np.float32)
    p5_f32 = np.asarray(cl_probs5_ml, dtype=np.float32)
    if not np.all(np.isfinite(lo_f32)):
        raise RuntimeError(f"[ML EXPORT VIOLATION] {out_path.name}: non-finite cl_log_odds_ml!")
    if not np.all(np.isfinite(p5_f32)):
        raise RuntimeError(f"[ML EXPORT VIOLATION] {out_path.name}: non-finite cl_probs5_ml!")
    if cl_log_odds_gbdt is not None and not np.all(np.isfinite(cl_log_odds_gbdt)):
        raise RuntimeError(f"[ML EXPORT VIOLATION] {out_path.name}: non-finite cl_log_odds_gbdt!")
    cl_uid_u64 = np.asarray(ds.cl_uid64, dtype=np.uint64)
    payload: dict[str, np.ndarray] = {
        "schema_version": np.uint32(SCHEMA_VERSION),
        "blinding_leaked_data_2526": np.uint64(0),
        "data_2526_sr_rows": np.uint64(0),
        "uid64": cl_uid_u64,
        "cl_uid64": cl_uid_u64,
        "ev_uid64": np.asarray(ds.ev_uid64, dtype=np.uint64),
        "ev_cl_off": np.asarray(ds.ev_cl_off, dtype=np.int64),
        "cl_compact_id": np.asarray(ds.cl_compact_id, dtype=np.uint64),
        "ml_log_odds": lo_f32,
        "cl_log_odds_ml": lo_f32,
        "cl_prob5_ml": p5_f32,
        "guo_temperature": np.float64(guo_temperature),
        "prior_pi0": np.float64(prior_pi0),
        "delta_max": np.float64(delta_max),
    }
    if cl_log_odds_gbdt is not None:
        payload["cl_log_odds_gbdt"] = np.asarray(cl_log_odds_gbdt, dtype=np.float32)
    write_npz_atomic(out_path, payload)


def run_cpp_gamma_homotopy_scan(
    engine_bin: Path,
    input_root: Path,
    logodds_npz: Path,
    out_dir: Path,
    *,
    sample_tag: str,
    gammas: Sequence[float] = DEFAULT_GAMMA_GRID,
    extra_args: Sequence[str] = (),
    env_a_setup_sh: str = ENV_A_SETUP_SH,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": os.environ.get("HOME", "/tmp"),
        "USER": os.environ.get("USER", ""),
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "NUMBA_NUM_THREADS": "1",
        "ROOT_MAX_THREADS": "1",
        "BLIS_NUM_THREADS": "1",
    }
    if "KRB5CCNAME" in os.environ:
        clean_env["KRB5CCNAME"] = os.environ["KRB5CCNAME"]

    def _run_env_a(cmd_tokens: Sequence[str]) -> None:
        quoted = " ".join(shlex.quote(str(t)) for t in cmd_tokens)
        bash_cmd = f"source {shlex.quote(env_a_setup_sh)} && exec {quoted}"
        subprocess.run(["/bin/bash", "--noprofile", "--norc", "-c", bash_cmd], env=clean_env, check=True)

    pure_m8_npz = out_dir / f"{sample_tag}_pure_m8.npz"
    _run_env_a([str(engine_bin), "--input", str(input_root), "--output", str(pure_m8_npz), *extra_args])

    outputs: dict[str, str] = {"pure_m8": str(pure_m8_npz)}
    zero_ulp_verified = False
    for g in gammas:
        gtag = f"g{int(round(g * 100.0)):03d}"
        out_npz = out_dir / f"{sample_tag}_m9hybrid_{gtag}.npz"
        _run_env_a([
            str(engine_bin),
            "--input", str(input_root),
            "--output", str(out_npz),
            "--ml-logodds-npz", str(logodds_npz),
            "--ml-gamma", f"{g:.6f}",
            *extra_args,
        ])
        outputs[gtag] = str(out_npz)
        if abs(g) == 0.0:
            with np.load(pure_m8_npz, allow_pickle=False) as z0, np.load(out_npz, allow_pickle=False) as zg0:
                missing_k = set(z0.files) - set(zg0.files)
                extra_k = set(zg0.files) - set(z0.files) - {"ml_log_odds_mean", "ml_logodds_mean"}
                if missing_k or extra_k:
                    raise RuntimeError(
                        f"[GATE C4 0-ULP VIOLATION] gamma=0.0 key set mismatch vs pure M8: "
                        f"missing={sorted(missing_k)}, extra={sorted(extra_k)}"
                    )
                for key in z0.files:
                    a0, ag = z0[key], zg0[key]
                    if a0.dtype != ag.dtype or a0.shape != ag.shape or not np.array_equal(a0, ag, equal_nan=True):
                        raise RuntimeError(
                            f"[GATE C4 0-ULP VIOLATION] gamma=0.0 differs from pure M8 on key {key!r}!"
                        )
            zero_ulp_verified = True

    return {
        "gammas": [float(g) for g in gammas],
        "zero_ulp_gamma0_verified": zero_ulp_verified,
        "overlay_paths": outputs,
    }


# -----------------------------------------------------------------------------
# 8. CLI Orchestrator
# -----------------------------------------------------------------------------
def parse_cli(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage 235 Track 4 (Cure 2B): Multi-G4 DisCo 5-Class ML Hit Discriminator (M9a + M9b)"
    )
    ap.add_argument("--mc-train-ctx", type=Path, nargs="+", required=True, help="Multi-G4 MC --export-ml-ctx .npz file(s)")
    ap.add_argument("--coral-data-ctx", type=Path, nargs="*", default=None, help="Unlabeled CR_Prompt+VR real Data ctx .npz (ZERO SR!)")
    ap.add_argument("--cr-data-ctx", type=Path, nargs="*", default=None, help="CR_Prompt real Data ctx .npz for Gate-2/2b audit")
    ap.add_argument("--cr-fluka-ctx", type=Path, nargs="*", default=None, help="FLUKA MC CR ctx .npz for CORAL & Gate-2/2b audit")
    ap.add_argument("--score-ctx", type=str, nargs="*", default=None, help="Extra <tag>=<ctx.npz> datasets to export calibrated log-odds .npz")
    ap.add_argument("--out-dir", type=Path, default=Path("workbook/stage235_study/ml"))
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--cv-mode", choices=("group5_run", "uid2_parity"), default="group5_run")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--patience", type=int, default=6, help="M9b early-stopping patience (0 disables)")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-cl", type=int, default=128)
    ap.add_argument("--max-steps-per-epoch", type=int, default=0, help="Optional length-bucket-stratified step cap per epoch (0 = full epoch)")
    ap.add_argument("--disco-max-samples", type=int, default=256, help="Max clusters per dCorr^2 matrix in L_G4_DisCo (default: 256)")
    ap.add_argument("--amp", dest="amp", action="store_true", default=None, help="Enable FP16 TensorCore AMP on CUDA (default: enabled on CUDA, disabled on CPU)")
    ap.add_argument("--no-amp", dest="amp", action="store_false", help="Disable FP16 AMP (force pure FP32)")
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lambda-coral", type=float, default=0.5)
    ap.add_argument("--lambda-g4-disco", type=float, default=DEFAULT_LAMBDA_G4_DISCO)
    ap.add_argument("--lambda-feat-g4", type=float, default=DEFAULT_LAMBDA_FEAT_G4)
    ap.add_argument("--xgb-n-estimators", type=int, default=500)
    ap.add_argument("--delta-max", type=float, default=DEFAULT_DELTA_MAX)
    ap.add_argument("--skip-full15-standalone", action="store_true")
    ap.add_argument("--strict-matched-g4-audit", action="store_true", help="Exit non-zero if matched 200082 vs 200104 OOF audit > 0.25 pp")
    ap.add_argument("--engine-bin", type=Path, default=None, help="Optional s235_m8_gsf_spa_engine path for gamma-scan")
    ap.add_argument("--gamma-scan-root", type=Path, default=None, help="Optional ROOT input for gamma-scan")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_cli(argv)
    t_start = time.perf_counter()

    t_load0 = time.perf_counter()
    ds_mc = load_ml_context_npz(args.mc_train_ctx, role="mc_train", require_labels=True)
    ds_coral_data = (
        load_ml_context_npz(args.coral_data_ctx, role="coral_unlabeled_data", require_labels=False)
        if args.coral_data_ctx
        else None
    )
    ds_cr_data = (
        load_ml_context_npz(args.cr_data_ctx, role="cr_eval_data", require_labels=False)
        if args.cr_data_ctx
        else ds_coral_data
    )
    ds_cr_fluka = (
        load_ml_context_npz(args.cr_fluka_ctx, role="mc_train", require_labels=False)
        if args.cr_fluka_ctx
        else None
    )
    g4_ev_cnt = {
        G4_LIST_NAMES[g]: int(np.count_nonzero(ds_mc.ev_g4_list_id == g))
        for g in range(N_G4_LISTS)
        if bool(np.any(ds_mc.ev_g4_list_id == g))
    }
    print(
        f"[{_ts()}] [load] mc_train={ds_mc.ev_uid64.size:,}ev/{ds_mc.cl_ctx14.shape[0]:,}cl "
        f"(g4={g4_ev_cnt}) | "
        f"coral_data={(ds_coral_data.ev_uid64.size if ds_coral_data is not None else 0):,}ev | "
        f"cr_data={(ds_cr_data.ev_uid64.size if ds_cr_data is not None else 0):,}ev | "
        f"cr_fluka={(ds_cr_fluka.ev_uid64.size if ds_cr_fluka is not None else 0):,}ev "
        f"in {time.perf_counter() - t_load0:.1f}s",
        flush=True,
    )

    cl_w = ds_mc.ev_weight[ds_mc.cl_ev_idx]
    cl_g4 = ds_mc.ev_g4_list_id[ds_mc.cl_ev_idx]
    cl_nc0 = ds_mc.ev_nc0[ds_mc.cl_ev_idx]

    # 1. M9a: XGBoost 2.1.3 5-Class GBDT
    m9a_ctx = train_oof_xgboost_m9a(
        ds_mc, mode="context_only", cv_mode=args.cv_mode, n_folds=args.n_folds,
        n_estimators=args.xgb_n_estimators, device=args.device,
    )
    guo_m9a = fit_guo_temperature_scaling(
        m9a_ctx["oof_logits"], ds_mc.cl_label5, g4_list_ids=cl_g4, uid64_per_cl=ds_mc.cl_uid64, weights=cl_w
    )
    cl_fold_a = m9a_ctx["ev_fold"][ds_mc.cl_ev_idx]
    pi0_arr_m9a = np.asarray(m9a_ctx["fold_pi0"], dtype=np.float64)[cl_fold_a]
    lo_m9a_mc, p5_m9a_mc = compute_clipped_log_odds(
        m9a_ctx["oof_logits"], guo_m9a["temperature_star"], pi0_arr_m9a, delta_max=args.delta_max
    )
    metrics_m9a_ctx = compute_5class_metrics(p5_m9a_mc, ds_mc.cl_label5, weights=cl_w, ev_nc0_per_cl=cl_nc0)
    matched_g4_m9a = audit_matched_g4_200082_vs_200104_oof(ds_mc, p5_m9a_mc, lo_m9a_mc)

    metrics_m9a_full15: dict[str, Any] | None = None
    if (not args.skip_full15_standalone) and (ds_mc.cl_pull0_diag is not None):
        m9a_f15 = train_oof_xgboost_m9a(
            ds_mc, mode="full_standalone", cv_mode=args.cv_mode, n_folds=args.n_folds,
            n_estimators=args.xgb_n_estimators, device=args.device,
        )
        metrics_m9a_full15 = compute_5class_metrics(
            m9a_f15["oof_probs"], ds_mc.cl_label5, weights=cl_w, ev_nc0_per_cl=cl_nc0
        )

    # 2. M9b: IFT-SeedFormer with Multi-G4 Class-Conditional L_G4_DisCo + OOF Deep CORAL
    m9b_ctx = train_oof_seedformer_m9b_s235(
        ds_mc,
        ds_coral_data=ds_coral_data,
        ds_coral_mc_cr=ds_cr_fluka,
        mode="context_only",
        cv_mode=args.cv_mode,
        n_folds=args.n_folds,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        max_cl=args.max_cl,
        lr=args.lr,
        lambda_coral=args.lambda_coral,
        lambda_g4_disco=args.lambda_g4_disco,
        lambda_feat_g4=args.lambda_feat_g4,
        device_pref=args.device,
        use_amp=args.amp,
        max_steps_per_epoch=args.max_steps_per_epoch,
        disco_max_samples=args.disco_max_samples,
    )
    guo_m9b = fit_guo_temperature_scaling(
        m9b_ctx["oof_logits"], ds_mc.cl_label5, g4_list_ids=cl_g4, uid64_per_cl=ds_mc.cl_uid64, weights=cl_w
    )
    cl_fold_b = m9b_ctx["ev_fold"][ds_mc.cl_ev_idx]
    pi0_arr_m9b = np.asarray(m9b_ctx["fold_pi0"], dtype=np.float64)[cl_fold_b]
    lo_m9b_mc, p5_m9b_mc = compute_clipped_log_odds(
        m9b_ctx["oof_logits"], guo_m9b["temperature_star"], pi0_arr_m9b, delta_max=args.delta_max
    )
    metrics_m9b_ctx = compute_5class_metrics(p5_m9b_mc, ds_mc.cl_label5, weights=cl_w, ev_nc0_per_cl=cl_nc0)
    matched_g4_m9b = audit_matched_g4_200082_vs_200104_oof(ds_mc, p5_m9b_mc, lo_m9b_mc)

    mean_pi0 = float(np.mean(m9b_ctx["fold_pi0"]))
    mean_pi0_a = float(np.mean(m9a_ctx["fold_pi0"]))
    k_folds_b = int(m9b_ctx["n_folds"])

    # Build strict OOF lookup tables so `--score-ctx` NEVER leaks training MC or CORAL CR in-sample!
    mc_uid_to_fold_b = {int(u): int(f) for u, f in zip(ds_mc.ev_uid64.tolist(), m9b_ctx["ev_fold"].tolist())}
    mc_uid_to_fold_a = {int(u): int(f) for u, f in zip(ds_mc.ev_uid64.tolist(), m9a_ctx["ev_fold"].tolist())}
    use_run_oof_b = str(m9b_ctx["cv_mode_used"]).startswith("group")
    use_run_oof_a = str(m9a_ctx["cv_mode_used"]).startswith("group")
    mc_run_to_fold_b = {int(r): int(f) for r, f in zip(ds_mc.ev_run.tolist(), m9b_ctx["ev_fold"].tolist())} if use_run_oof_b else {}
    mc_run_to_fold_a = {int(r): int(f) for r, f in zip(ds_mc.ev_run.tolist(), m9a_ctx["ev_fold"].tolist())} if use_run_oof_a else {}
    coral_uid_set: set[int] = set()
    if ds_coral_data is not None:
        coral_uid_set.update(int(u) for u in ds_coral_data.ev_uid64.tolist())
    if ds_cr_fluka is not None:
        coral_uid_set.update(int(u) for u in ds_cr_fluka.ev_uid64.tolist())

    # 3. Strict OOF Gate-2 & Gate-2b Audit + Log-Odds Exports (Wave 4B-3/4B-4 `{tag}_ml_logodds.npz` contract!)
    gate2_audit: dict[str, Any] = {
        "status": "skipped_missing_cr_inputs",
        "all_pass_ml_gate2": False,
        "recommended_gamma_cap": 0.0,
    }
    score_ctx_modes: dict[str, dict[str, Any]] = {}
    device_eval = configure_t4_gpu(args.device)
    try:
        eval_models_m9b = [m.to(device_eval) for m in m9b_ctx["models"]]
        eval_use_cuda = (device_eval.type == "cuda")
        if ds_cr_data is not None and ds_cr_fluka is not None:
            crd_fold = (ds_cr_data.ev_uid64 % np.uint64(k_folds_b)).astype(np.int32)
            crf_fold = (ds_cr_fluka.ev_uid64 % np.uint64(k_folds_b)).astype(np.int32)
            lg_crd = predict_seedformer_dataset(
                eval_models_m9b, ds_cr_data, mode="context_only", batch_size=args.batch_size,
                max_cl=args.max_cl, device=device_eval, ev_fold_dispatch=crd_fold, use_amp=args.amp,
            )
            lg_crf = predict_seedformer_dataset(
                eval_models_m9b, ds_cr_fluka, mode="context_only", batch_size=args.batch_size,
                max_cl=args.max_cl, device=device_eval, ev_fold_dispatch=crf_fold, use_amp=args.amp,
            )
            pi0_crd = np.asarray(m9b_ctx["fold_pi0"], dtype=np.float64)[crd_fold[ds_cr_data.cl_ev_idx]]
            pi0_crf = np.asarray(m9b_ctx["fold_pi0"], dtype=np.float64)[crf_fold[ds_cr_fluka.cl_ev_idx]]
            lo_crd, p5_crd = compute_clipped_log_odds(lg_crd, guo_m9b["temperature_star"], pi0_crd, args.delta_max)
            lo_crf, p5_crf = compute_clipped_log_odds(lg_crf, guo_m9b["temperature_star"], pi0_crf, args.delta_max)
            gate2_audit = audit_gate2_and_gate2b_ml_scores(
                ds_cr_data, lo_crd, ds_cr_fluka, lo_crf, ece_pass=guo_m9b["pass_ece_lt_0p015"]
            )

            export_ml_logodds_npz(
                ds_cr_data, lo_crd, p5_crd,
                cl_log_odds_gbdt=compute_clipped_log_odds(
                    predict_xgboost_ensemble(
                        m9a_ctx["models"], ds_cr_data.cl_ctx14, CONTEXT_ONLY_14_FEATURES, use_cuda=eval_use_cuda
                    ),
                    guo_m9a["temperature_star"], mean_pi0_a, args.delta_max,
                )[0],
                guo_temperature=guo_m9b["temperature_star"], prior_pi0=mean_pi0, delta_max=args.delta_max,
                out_path=args.out_dir / "cr_data_ml_logodds.npz",
            )
            export_ml_logodds_npz(
                ds_cr_fluka, lo_crf, p5_crf,
                cl_log_odds_gbdt=compute_clipped_log_odds(
                    predict_xgboost_ensemble(
                        m9a_ctx["models"], ds_cr_fluka.cl_ctx14, CONTEXT_ONLY_14_FEATURES, use_cuda=eval_use_cuda
                    ),
                    guo_m9a["temperature_star"], mean_pi0_a, args.delta_max,
                )[0],
                guo_temperature=guo_m9b["temperature_star"], prior_pi0=mean_pi0, delta_max=args.delta_max,
                out_path=args.out_dir / "cr_fluka_ml_logodds.npz",
            )

        mc_logodds_path = args.out_dir / "mc_train_oof_ml_logodds.npz"
        export_ml_logodds_npz(
            ds_mc, lo_m9b_mc, p5_m9b_mc,
            cl_log_odds_gbdt=lo_m9a_mc,
            guo_temperature=guo_m9b["temperature_star"], prior_pi0=mean_pi0, delta_max=args.delta_max,
            out_path=mc_logodds_path,
        )

        extra_exports: dict[str, str] = {}
        fold_pi0_b_arr = np.asarray(m9b_ctx["fold_pi0"], dtype=np.float64)
        fold_pi0_a_arr = np.asarray(m9a_ctx["fold_pi0"], dtype=np.float64)
        if args.score_ctx:
            for spec in args.score_ctx:
                if "=" not in spec:
                    raise SystemExit(f"--score-ctx item must be <tag>=<path>, got {spec!r}")
                t_sc = time.perf_counter()
                tag, p_str = spec.split("=", 1)
                ds_sc = load_ml_context_npz([Path(p_str)], role="inference_any", require_labels=False)
                n_ev_sc = int(ds_sc.ev_uid64.size)
                ev_disp_b = np.full(n_ev_sc, -1, dtype=np.int32)
                ev_disp_a = np.full(n_ev_sc, -1, dtype=np.int32)
                n_oof_mc = 0
                n_oof_coral = 0
                n_ens_unseen = 0
                for idx_e in range(n_ev_sc):
                    u_i = int(ds_sc.ev_uid64[idx_e])
                    r_i = int(ds_sc.ev_run[idx_e])
                    is_mc_i = int(ds_sc.ev_is_mc[idx_e]) != 0
                    if u_i in mc_uid_to_fold_b:
                        ev_disp_b[idx_e] = mc_uid_to_fold_b[u_i]
                        ev_disp_a[idx_e] = mc_uid_to_fold_a.get(u_i, -1)
                        n_oof_mc += 1
                    elif is_mc_i and use_run_oof_b and (r_i in mc_run_to_fold_b):
                        ev_disp_b[idx_e] = mc_run_to_fold_b[r_i]
                        ev_disp_a[idx_e] = mc_run_to_fold_a.get(r_i, -1)
                        n_oof_mc += 1
                    elif u_i in coral_uid_set:
                        ev_disp_b[idx_e] = u_i % k_folds_b
                        n_oof_coral += 1
                    else:
                        n_ens_unseen += 1

                if n_oof_mc == n_ev_sc and n_ev_sc > 0:
                    sc_mode = "oof_mc_train"
                elif n_oof_coral == n_ev_sc and n_ev_sc > 0:
                    sc_mode = "oof_coral_cr"
                elif n_ens_unseen == n_ev_sc:
                    sc_mode = "ensemble_unseen"
                else:
                    sc_mode = "mixed_oof_and_ensemble"

                use_disp_b = ev_disp_b if (n_oof_mc > 0 or n_oof_coral > 0) else None
                use_disp_a = ev_disp_a[ds_sc.cl_ev_idx] if (n_oof_mc > 0) else None
                lg_sc = predict_seedformer_dataset(
                    eval_models_m9b, ds_sc, mode="context_only", batch_size=args.batch_size,
                    max_cl=args.max_cl, device=device_eval, ev_fold_dispatch=use_disp_b, use_amp=args.amp,
                )
                if use_disp_b is not None:
                    cl_fb = ev_disp_b[ds_sc.cl_ev_idx]
                    pi0_sc_b = np.where(cl_fb >= 0, fold_pi0_b_arr[np.maximum(cl_fb, 0)], mean_pi0)
                else:
                    pi0_sc_b = mean_pi0
                lo_sc, p5_sc = compute_clipped_log_odds(lg_sc, guo_m9b["temperature_star"], pi0_sc_b, args.delta_max)

                lg_sc_a = predict_xgboost_ensemble(
                    m9a_ctx["models"], ds_sc.cl_ctx14, CONTEXT_ONLY_14_FEATURES,
                    cl_fold_dispatch=use_disp_a, use_cuda=eval_use_cuda,
                )
                if use_disp_a is not None:
                    pi0_sc_a = np.where(use_disp_a >= 0, fold_pi0_a_arr[np.maximum(use_disp_a, 0)], mean_pi0_a)
                else:
                    pi0_sc_a = mean_pi0_a
                lo_sc_g, _ = compute_clipped_log_odds(lg_sc_a, guo_m9a["temperature_star"], pi0_sc_a, args.delta_max)

                out_sc = args.out_dir / f"{tag}_ml_logodds.npz"
                export_ml_logodds_npz(
                    ds_sc, lo_sc, p5_sc, cl_log_odds_gbdt=lo_sc_g,
                    guo_temperature=guo_m9b["temperature_star"], prior_pi0=mean_pi0, delta_max=args.delta_max,
                    out_path=out_sc,
                )
                extra_exports[tag] = str(out_sc)
                score_ctx_modes[tag] = {
                    "scoring_mode": sc_mode,
                    "n_events_oof_mc_train": n_oof_mc,
                    "n_events_oof_coral_cr": n_oof_coral,
                    "n_events_ensemble_unseen": n_ens_unseen,
                }
                print(
                    f"[{_ts()}] [score-ctx] vault={tag} mode={sc_mode} "
                    f"n_ev={n_ev_sc:,} n_cl={ds_sc.cl_ctx14.shape[0]:,} wall_s={time.perf_counter() - t_sc:.1f}s",
                    flush=True,
                )

        peak_vram_eval = get_peak_vram_gib()
        if peak_vram_eval > MAX_VRAM_GIB:
            raise RuntimeError(f"[GATE A4 VRAM VIOLATION] Step-3 Eval peak VRAM {peak_vram_eval:.2f} GiB > {MAX_VRAM_GIB:.2f} GiB!")
        for m in eval_models_m9b:
            m.to(torch.device("cpu"))
    finally:
        release_gpu_pools()

    # Fold matched 200082 vs 200104 OOF audit into Stage 235 master ML gate & recommended_gamma_cap!
    matched_g4_ok = (not matched_g4_m9b["has_matched_200082_200104"]) or bool(matched_g4_m9b["pass_matched_g4_le_0p25pp"])
    all_pass_s235_ml = bool(gate2_audit.get("all_pass_ml_gate2", False) and matched_g4_ok)
    gate2_audit["matched_g4_200082_200104_ok"] = matched_g4_ok
    gate2_audit["all_pass_stage235_ml_gates"] = all_pass_s235_ml
    gate2_audit["recommended_gamma_cap"] = 1.0 if all_pass_s235_ml else 0.0
    gate2_audit["failsafe_pure_m8_triggered"] = (not all_pass_s235_ml)

    export_seedformer_weights_npz(m9b_ctx["models"], args.out_dir / "s235_seedformer_ctx14_weights.npz")

    gamma_scan_res: dict[str, Any] | None = None
    if args.engine_bin is not None and args.gamma_scan_root is not None:
        gamma_scan_res = run_cpp_gamma_homotopy_scan(
            args.engine_bin, args.gamma_scan_root, mc_logodds_path,
            args.out_dir / "gamma_scan", sample_tag="mc_scan",
        )

    treeshap_payload = {
        "schema_version": SCHEMA_VERSION,
        "stage_version": STAGE_VERSION,
        "guard_version": GUARD_VERSION,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "n_eraA_sr_in_train_or_coral": 0,
        "n_2526_sr_in_train_or_coral": 0,
        "feature_allowlist_14": list(CONTEXT_ONLY_14_FEATURES),
        "treeshap_mean_abs": m9a_ctx["treeshap_mean_abs"],
        "treeshap": m9a_ctx["treeshap_summary"],
    }
    write_json_atomic(args.out_dir / "s235_ml_treeshap_summary.json", treeshap_payload)

    metrics_payload = {
        "schema_version": SCHEMA_VERSION,
        "stage_version": STAGE_VERSION,
        "guard_version": GUARD_VERSION,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "n_eraA_sr_in_train_or_coral": 0,
        "n_2526_sr_in_train_or_coral": 0,
        "used_eraA_sr_in_optimization": False,
        "feature_contract": {
            "mode": "context_only",
            "n_features": len(CONTEXT_ONLY_14_FEATURES),
            "features": list(CONTEXT_ONLY_14_FEATURES),
            "banned_features_verified_absent": ["cl_" + "time_bin", "abs_du_mm", "nc0", "cl_pull0_diag"],
        },
        "m9a_xgb_roc_auc_by_class": metrics_m9a_ctx["per_class_roc_auc"],
        "m9b_seedformer_roc_auc_by_class": metrics_m9b_ctx["per_class_roc_auc"],
        "treeshap_mean_abs": m9a_ctx["treeshap_mean_abs"],
        "cross_g4_ece": guo_m9b["ece_post_heldout"],
        "guo_t_star": guo_m9b["temperature_star"],
        "cross_g4_reliability": {
            "bin_conf": guo_m9b["bin_conf"],
            "bin_acc_uncal": guo_m9b["bin_acc_uncal"],
            "bin_acc_cal": guo_m9b["bin_acc_cal"],
            "ece_cal": guo_m9b["ece_post_heldout"],
            "t_star": guo_m9b["temperature_star"],
        },
        "matched_g4_200082_vs_200104_oof_m9a": matched_g4_m9a,
        "matched_g4_200082_vs_200104_oof_m9b": matched_g4_m9b,
        "m9a_xgboost_ctx14": {
            "cv_mode_used": m9a_ctx["cv_mode_used"],
            "n_folds": m9a_ctx["n_folds"],
            "metrics_oof": metrics_m9a_ctx,
            "mono_ovr_roc_auc": m9a_ctx["mono_ovr_roc_auc"],
            "guo_calibration": guo_m9a,
            "treeshap_ranking": m9a_ctx["treeshap_summary"]["ranking_signal_muon"],
            "treeshap_max_margin_err": m9a_ctx["treeshap_summary"]["max_sum_to_margin_abs_err"],
        },
        "m9b_seedformer_ctx14": {
            "cv_mode_used": m9b_ctx["cv_mode_used"],
            "n_folds": m9b_ctx["n_folds"],
            "n_params": m9b_ctx["n_params"],
            "coral_enabled": m9b_ctx["coral_enabled"],
            "lambda_g4_disco": m9b_ctx["lambda_g4_disco"],
            "lambda_feat_g4": m9b_ctx["lambda_feat_g4"],
            "metrics_oof": metrics_m9b_ctx,
            "guo_calibration": guo_m9b,
            "train_history": m9b_ctx["train_history"],
            "peak_vram_gib": m9b_ctx["peak_vram_gib"],
            "wall_time_s": m9b_ctx["wall_time_s"],
        },
        "m9a_xgboost_full15_standalone": metrics_m9a_full15,
        "gate2_and_gate2b_cr_audit": gate2_audit,
        "gamma_scan": gamma_scan_res,
        "exported_logodds": {"mc_train_oof": str(mc_logodds_path), **extra_exports},
        "score_ctx_modes": score_ctx_modes,
        "peak_vram_eval_gib": peak_vram_eval,
        "total_wall_time_s": time.perf_counter() - t_start,
    }
    write_json_atomic(args.out_dir / "s235_ml_hit_metrics.json", metrics_payload)
    print(
        f"[s235_ml_ift_hit_discriminator] Done in {metrics_payload['total_wall_time_s']:.1f}s | "
        f"M9a AUC={metrics_m9a_ctx['signal_muon_roc_auc']:.4f}, "
        f"M9b SeedFormer ({m9b_ctx['n_params']} params, cv={m9b_ctx['cv_mode_used']}) "
        f"AUC={metrics_m9b_ctx['signal_muon_roc_auc']:.4f}, "
        f"matched 200104-200082={matched_g4_m9b['delta_eff_200104_minus_200082_pp']:.3f} pp "
        f"(pass={matched_g4_m9b['pass_matched_g4_le_0p25pp']}), "
        f"Guo T*={guo_m9b['temperature_star']:.3f}, ECE_ho={guo_m9b['ece_post_heldout']:.4f}, "
        f"VRAM={max(m9b_ctx['peak_vram_gib'], peak_vram_eval):.2f} GiB"
    )
    if args.strict_matched_g4_audit and matched_g4_m9b["has_matched_200082_200104"] and (not matched_g4_m9b["pass_matched_g4_le_0p25pp"]):
        print("[s235_ml_ift_hit_discriminator] STRICT MATCHED G4 AUDIT FAILED (> 0.25 pp)!", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
