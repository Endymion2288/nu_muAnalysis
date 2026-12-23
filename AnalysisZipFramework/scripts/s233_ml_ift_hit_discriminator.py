#!/usr/bin/env python3
"""
Stage 233 Track 4 (Module 2B, Part 1): 5-Class ML IFT Hit Discrimination
(`M9a` XGBoost 2.1.3 + Native TreeSHAP, `M9b` IFT-SeedFormer ~153k-param
Seed-Conditioned Edge-Biased Set Transformer with Deep CORAL + Class-Conditioned
DisCo on Tesla T4 GPU, Cross-G4 Guo Temperature Scaling, & `M9c` Bayesian
M9-Hybrid gamma-Homotopy Export + Gate-2 / Gate-2b Dense Radiative CR Audit).

Strict Env B (`LCG_109_cuda`) & Constitutional Invariants:
  - All 6+1 single-thread CPU env vars pinned BEFORE importing numpy/torch/xgboost.
  - ZERO ROOT, ZERO uproot, ZERO lightgbm, ZERO external shap package.
    Uses verified `xgboost 2.1.3` (`tree_method="hist"`, built-in exact
    TreeSHAP via `pred_contribs=True`) and `torch 2.10.0` on Tesla T4 GPU.
  - GPU VRAM hard-capped <= 3.5 GiB with `release_gpu_pools()` strictly inside
    `try ... finally:` for BOTH M9a and M9b.
  - Fail-closed `NoRedQBlindingGuard-v3.2` (7-view union):
    `blinding_leaked_data_2526 == 0`, `data_2526_sr_rows == 0`,
    `0` Era-A SR and `0` 2025-2026 SR events in training or CORAL batches.
  - Hard-enforced 14-Feature Context-Only Tier-1 Allowlist: explicitly rejects
    time-bin (`KS = 0.388`), raw `|du|`, raw `nc0`, single-hit 1D pull (in
    Context-Only mode), and all 12 Gate-A2 forbidden legacy charge / raw-signal /
    scintillator-width tokens synced 1:1 with `S233BlindingAndIdGuard.h`.
  - Atomic `.s233.tmp` -> `os.replace` writes for all JSON / NPZ artifacts.
"""

from __future__ import annotations

import os

# Pin ALL 6+1 single-thread CPU env vars BEFORE importing numpy / scipy / torch / xgboost
for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
    "ROOT_MAX_THREADS",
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
# 1. Stage 233 Constants, 14-Feature Tier-1 Allowlist & 5-Class Truth Spec
# -----------------------------------------------------------------------------
SCHEMA_VERSION = 23301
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
FLAG_ANY_TRACK_VIEW_MASK = 0x0BC00700  # Orig/3ST/4ST (8..10) | Fwd/Bwd/Bi (22..24) | M8 (25) | M9 (27)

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

# Canonical 5-class names synced with `s233_make_plots_and_tables.py::CLASS5_NAMES`
CLASS_NAMES_5: tuple[str, ...] = (
    "Signal_mu",
    "DIS_Hadron",
    "EM_Conv",
    "Delta_Ray",
    "Pb_Albedo_Noise",
)
N_CLASSES = 5

# Exact 14-Feature Context-Only Tier-1 Allowlist (synced 1:1 with S233BlindingAndIdGuard.h)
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

# Strictly diagnostic 15th pull feature for standalone M9a/M9b AUC comparison ONLY
DIAGNOSTIC_PULL0_FEATURE = "cl_pull0_diag"

# Physics monotonicity constraints for Signal Muon (Class 0) OvR binary head:
# cl_width_clip (idx 2) <= 0, pull_dx_stereo (idx 7) <= 0, trklt_dty_pull (idx 10) <= 0
MONOTONE_CONSTRAINTS_CTX14: tuple[int, ...] = (
    0, 0, -1, 0, 0, 0, 0, -1, 0, 0, -1, 0, 0, 0
)

# Known synthetic nominal-G4 dataset IDs (< 1000) + exact 36-run Stage-231/233 ALTG4 table
# (synced 1:1 with s231_unified_43st_bkg_engine.py:113-134: 0=FTFP_BERT, 1=FTF_BIC,
#  2=FTFP_INCLXX, 3=FTFP_BERT_HP_JEFF33, 4=FTFP_BERT_HP_ENDFB8)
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

DEFAULT_DELTA_MAX = 3.5
DEFAULT_GAMMA_GRID: tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 1.0)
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


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".s233.tmp")
    text = json.dumps(sanitize_json(dict(payload)), indent=2, sort_keys=True, allow_nan=False) + "\n"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_npz_atomic(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".s233.tmp")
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
    use_cuda = (device_pref in ("auto", "cuda")) and torch.cuda.is_available()
    if use_cuda:
        dev = torch.device("cuda:0")
        props = torch.cuda.get_device_properties(0)
        total_gib = float(props.total_memory) / float(1024 ** 3)
        frac = min(0.25, max(0.05, float(vram_cap_gib) / max(total_gib, 1.0)))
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
_S233_FORBIDDEN_TOKEN_PARTS: tuple[tuple[str, str], ...] = (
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
    """Full 12-token Gate A2 blocklist synced 1:1 with S233BlindingAndIdGuard.h."""
    forbidden = tuple(p + s for p, s in _S233_FORBIDDEN_TOKEN_PARTS)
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
      - Validates `mode in ("context_only", "full_standalone")`.
      - HARD-BANS time-bin (`KS = 0.388`), raw `|du|`, raw `nc0`, scint/calo/NoRedQ tokens.
      - In `context_only` mode: requires EXACT 14-feature Tier-1 Context-Only allowlist
        (ZERO single-hit 1D pull `pull0` -> anti-double-counting guarantee for M9-Hybrid!).
      - In `full_standalone` mode: requires EXACT 14-feature allowlist + `cl_pull0_diag`.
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
      - `role == "mc_train"`: enforces 100% MC (`is_mc == 1`), zero real data.
      - `role in ("coral_unlabeled_data", "cr_eval_data")`: enforces ZERO Era-A SR,
        ZERO 2025-2026 SR, ZERO run 8248, and SR-flag firewall on all real data!
      - `role == "inference_any"`: enforces strict 2025-2026 SR blinding across all 7 views.
    """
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
            raise RuntimeError(f"[ML FIREWALL VIOLATION] {label} ({role}): excluded run 8248 present in real Data!")
        if "ev_is_sr" in arrs and bool(np.any(real_data & (np.asarray(arrs["ev_is_sr"], dtype=np.int64) != 0))):
            raise RuntimeError(f"[ML SR FIREWALL VIOLATION] {label} ({role}): ev_is_sr != 0 on real data!")
        # Also enforce SR-flag firewall on ALL real data (Era-A AND 2025-2026) when flags present!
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
# 4. Context NPZ Loader, 5-Class Truth Mapping & Event Packing Utilities
# -----------------------------------------------------------------------------
def map_schema23301_truth_to_label5(
    cl_truth_origin: np.ndarray,
    cl_truth_bc: np.ndarray,
    cl_truth_pdg: np.ndarray,
    cl_lead3_bc: np.ndarray,
) -> np.ndarray:
    """
    Deterministic mapping from Schema 23301 6-code parent-lineage truth to the
    exact 5-class ML target:
      0: Signal_mu (bc != 0 & bc == lead3_bc & |pdg| == 13)
      1: DIS_Hadron (origin == 2)
      2: EM_Conv (origin == 3)
      3: Delta_Ray (origin == 4)
      4: Pb_Albedo_Noise (origin in {0, 5} or non-seed)
    """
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
    ev_g4_list_id: np.ndarray          # [N_ev] int32 (true G4 physics list ID; 0 = nominal FTFP_BERT)
    ev_dataset_id: np.ndarray          # [N_ev] uint16
    ev_stream_tag: np.ndarray          # [N_ev] uint8
    ev_run: np.ndarray                 # [N_ev] uint32
    ev_is_mc: np.ndarray               # [N_ev] uint8
    ev_flags_s233: np.ndarray          # [N_ev] uint32
    ev_has_flags: bool                 # whether flags were present in source NPZ
    ev_nc0: np.ndarray                 # [N_ev] uint16 (diagnostics/slicing ONLY, NEVER an ML input!)
    ev_weight: np.ndarray              # [N_ev] float64
    cl_ctx14: np.ndarray               # [N_cl, 14] float32
    cl_pull0_diag: np.ndarray | None   # [N_cl] float32 (standalone diagnostic ONLY!)
    cl_geom5: np.ndarray               # [N_cl, 5] float32: (z_mm, plane6, stereo_sign, u_rel_mm, y_est_mm)
    cl_compact_id: np.ndarray          # [N_cl] uint64
    cl_label5: np.ndarray | None       # [N_cl] int8 (MC only)
    cl_ev_idx: np.ndarray              # [N_cl] int64
    cl_uid64: np.ndarray               # [N_cl] uint64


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


def _normalize_seed_sigmas(raw_sigmas: np.ndarray | None, ev_seed4: np.ndarray) -> np.ndarray:
    """
    Normalize ev_seed_sigmas [N_ev, 3] = [sig_x_st_mm, sig_ty_pb_rad, ty_3st_signed_rad].
    Uses exact Pb-to-IFT lever arm `165.5 mm` (`|z_pivot - z_pb_center|`) for fallback
    and replaces any zero/non-finite rows cleanly with the physics estimate.
    """
    n_ev = int(ev_seed4.shape[0])
    p_3st = 100.0 * np.exp(np.clip(ev_seed4[:, 0].astype(np.float64), -3.0, 6.0))
    sig_ty_fb = np.clip(0.0136 * math.sqrt(17.8196) * (1.0 + 0.038 * math.log(17.8196)) / p_3st, 5.0e-4, 0.05)
    sig_x_fb = np.clip(np.hypot(0.65, 165.5 * sig_ty_fb), 0.65, 25.0)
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


def _infer_g4_list_id(d: Mapping[str, np.ndarray], n_ev: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Return `(ev_g4_list_id, ev_dataset_id)` with true G4 physics-list grouping `{0..4}`:
      - If `ev_g4_list_id` is explicitly present, use it verbatim.
      - Otherwise map real Stage-233 `ev_sample_kind in {1, 2, 3, 5}` (NOM/HS100/DOWN/FLUXCHK) -> 0
        and map `ev_run` (or `199000 + ev_dataset_id` for `1000 <= ds_id < 2000`) via the exact
        36-run `ALTG4_RUN_TO_LIST_ID` table to `{0..4}`.
      - Keep `NOMINAL_G4_DATASET_IDS` strictly for synthetic `ds_id < 1000`.
    """
    ds_id = np.asarray(d.get("ev_dataset_id", d.get("dataset_id", np.zeros(n_ev, dtype=np.uint16))), dtype=np.uint16)
    if "ev_g4_list_id" in d:
        return (np.asarray(d["ev_g4_list_id"], dtype=np.int32), ds_id)

    ds_i64 = ds_id.astype(np.int64)
    g4 = np.where((ds_i64 < 1000) & np.isin(ds_i64, list(NOMINAL_G4_DATASET_IDS)), np.int32(0), ds_i64.astype(np.int32))

    # Real Stage-233 sample_kind mapping: {1=NOM, 2=HS100, 3=DOWN, 5=FLUXCHK} share nominal FTFP_BERT (0)
    if "ev_sample_kind" in d or "sample_kind" in d:
        sk = np.asarray(d.get("ev_sample_kind", d.get("sample_kind")), dtype=np.int64)
        g4 = np.where(np.isin(sk, (1, 2, 3, 5)), np.int32(0), g4)

    # Exact 36-run ALTG4 lookup via ev_run (and fallback 199000 + ev_dataset_id for 1000 <= ds_id < 2000)
    run_arr = np.asarray(d.get("ev_run", d.get("run", np.zeros(n_ev, dtype=np.int64))), dtype=np.int64)
    derived_run = np.where((run_arr >= 200000) & (run_arr < 300000), run_arr, np.where((ds_i64 >= 1000) & (ds_i64 < 2000), 199000 + ds_i64, run_arr))
    for r_id, list_id in ALTG4_RUN_TO_LIST_ID.items():
        m_r = (derived_run == r_id)
        if bool(np.any(m_r)):
            g4[m_r] = np.int32(list_id)
    return (g4, ds_id)


def load_ml_context_npz(
    paths: Sequence[Path],
    *,
    role: str,
    require_labels: bool = False,
    require_blinding_scalars: bool = True,
) -> MLContextDataset:
    """Load and concatenate C++ `--export-ml-ctx` .npz file(s) with fail-closed CSR & Guard v3.2 checks."""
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
        seed_sigmas = _normalize_seed_sigmas(d.get("ev_seed_sigmas"), seed4)

        g4_id, ds_id = _infer_g4_list_id(d, n_ev)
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
        geom = _normalize_geom5(d.get("cl_geom_edge5", d.get("cl_geom5")), ctx)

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
                # Allow sentinel -1 on non-MC Data exports when labels are not required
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
    n_estimators: int = 500,
    max_depth: int = 6,
    learning_rate: float = 0.05,
    min_child_weight: float = 200.0,
    device: str = "auto",
    shap_sample_n: int = 20000,
) -> dict[str, Any]:
    """
    2-fold `uid64 & 1` strict OOF CV training of 5-class XGBoost 2.1.3 GBDT
    + exact built-in TreeSHAP (`pred_contribs=True`) + monotonic Signal-vs-Bkg check.
    Uses `xgb.train` directly so sparse/missing-class folds never crash, with GPU
    hygiene strictly wrapped in `try ... finally: release_gpu_pools()`.
    """
    assert ds.cl_label5 is not None, "MC labels required for M9a training"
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
    ev_fold = (ds.ev_uid64 & np.uint64(1)).astype(np.int8)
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
        for fold in (0, 1):
            tr = (cl_fold == fold)
            va = ~tr
            if not bool(np.any(tr)) or not bool(np.any(va)):
                raise RuntimeError(f"Empty OOF fold {fold} in M9a training!")

            pi0 = float(np.average((y[tr] == 0).astype(np.float64), weights=cl_w[tr]))
            fold_pi0.append(max(min(pi0, 1.0 - 1.0e-6), 1.0e-6))

            dtr = xgb.DMatrix(X[tr], label=y[tr], weight=cl_w[tr], feature_names=list(feat_names))
            dva = xgb.DMatrix(X[va], feature_names=list(feat_names))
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
                "seed": 2330 + fold,
            }
            booster = xgb.train(params_5c, dtr, num_boost_round=int(n_estimators), verbose_eval=False)
            boosters.append(booster)

            raw_m = np.asarray(booster.predict(dva, output_margin=True), dtype=np.float32)
            if raw_m.ndim == 1:
                raw_m = raw_m.reshape(-1, N_CLASSES)
            oof_logits[va] = raw_m
            oof_probs[va] = softmax(raw_m.astype(np.float64), axis=1).astype(np.float32)

            # Monotonic-constrained Signal-Muon OvR binary head (width <= 0, stereo <= 0, dty <= 0)
            y_bin_tr = (y[tr] == 0).astype(np.float32)
            mono_tuple = (
                MONOTONE_CONSTRAINTS_CTX14
                if mode == "context_only"
                else MONOTONE_CONSTRAINTS_CTX14 + (-1,)
            )
            if bool(np.any(y_bin_tr == 1.0)) and bool(np.any(y_bin_tr == 0.0)):
                dtr_bin = xgb.DMatrix(X[tr], label=y_bin_tr, weight=cl_w[tr], feature_names=list(feat_names))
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
                    "seed": 2350 + fold,
                }
                b_mono = xgb.train(params_bin, dtr_bin, num_boost_round=max(80, int(n_estimators // 2)), verbose_eval=False)
                mono_boosters.append(b_mono)
                oof_mono_sig_prob[va] = np.asarray(b_mono.predict(dva), dtype=np.float32)
            else:
                oof_mono_sig_prob[va] = np.float32(pi0)

            # Exact Native TreeSHAP via built-in pred_contribs=True (ZERO external shap library!)
            va_idx = np.flatnonzero(va)
            n_sub = min(int(shap_sample_n // 2), int(va_idx.size))
            if n_sub > 0:
                rng = np.random.default_rng(23300 + fold)
                sub_idx = rng.choice(va_idx, size=n_sub, replace=False)
                sub_dmat = xgb.DMatrix(X[sub_idx], feature_names=list(feat_names))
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
    finally:
        release_gpu_pools()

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
) -> np.ndarray:
    """Average raw margin logits across trained 2-fold XGBoost boosters for Data/unseen inference."""
    n = int(X.shape[0])
    if n == 0:
        return np.zeros((0, N_CLASSES), dtype=np.float32)
    dmat = xgb.DMatrix(X, feature_names=list(feature_names))
    logits_sum = np.zeros((n, N_CLASSES), dtype=np.float64)
    for m in models:
        booster = m.get_booster() if hasattr(m, "get_booster") else m
        raw = np.asarray(booster.predict(dmat, output_margin=True), dtype=np.float64)
        if raw.ndim == 1:
            raw = raw.reshape(-1, N_CLASSES)
        logits_sum += raw
    return (logits_sum / float(max(len(models), 1))).astype(np.float32)


# -----------------------------------------------------------------------------
# 6. Model M9b: IFT-SeedFormer (~153k Params) + Deep CORAL + Class-Cond DisCo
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
        neg_val = -1.0e4 if attn_logits.dtype == torch.float16 else -1.0e9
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
    Seed-Conditioned Edge-Biased Set Transformer (~153k parameters):
      - Node embedder: 14 (or 15) -> 64 -> 64
      - On-the-fly pairwise geometric edge bias MLP: 5 -> 32 -> 4 heads
      - L = 3 Pre-Norm Edge-Biased Self-Attention blocks (d=64, H=4, d_ff=128)
      - 3ST Seed + Hadron/Albedo Sink Cross-Attention Decoder -> 5-class logits
      - Strictly permutation-equivariant & pad-mask invariant!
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

        self.head = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes),
        )

    @staticmethod
    def build_pairwise_edges(
        geom5: torch.Tensor,
        seed4: torch.Tensor,
        pad_mask: torch.Tensor,
        seed_sigmas: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Build scale-invariant pairwise geometric edge tensor e_ab in R^{B x N x N x 5}:
          0: (z_b - z_a) / 100.0 mm
          1: 1_{plane_a == plane_b}
          2: 1_{same_layer & opposite_stereo}
          3: ln(1 + |dx_stereo_ab| / sig_x_st) for same-layer opp-stereo pairs (else 0)
          4: ln(1 + |dy_ab/dz_ab - ty_3st_signed| / sig_ty_pb) for diff-layer pairs (else 0)
        Uses exact `ev_seed_sigmas = [sig_x_st, sig_ty_pb, ty_3st_signed]` exported by
        `s233_m8_gsf_spa_engine` so there is ZERO sign fold-over and ZERO momentum shift!
        """
        z = geom5[:, :, 0]
        pl = geom5[:, :, 1]
        st = geom5[:, :, 2]
        u = geom5[:, :, 3]
        y = geom5[:, :, 4]

        dz = z.unsqueeze(1) - z.unsqueeze(2)
        e0 = torch.clamp(dz / 100.0, -5.0, 5.0)

        same_pl = (torch.abs(pl.unsqueeze(1) - pl.unsqueeze(2)) < 0.25).to(geom5.dtype)
        lay = torch.floor(pl / 2.0 + 1.0e-4)
        same_lay = (torch.abs(lay.unsqueeze(1) - lay.unsqueeze(2)) < 0.25)
        opp_st = (st.unsqueeze(1) * st.unsqueeze(2) < 0.0)
        same_lay_opp = (same_lay & opp_st).to(geom5.dtype)

        if seed_sigmas is not None:
            sig_x_st = torch.clamp(seed_sigmas[:, 0], 0.1, 50.0)[:, None, None]
            sig_ty_pb = torch.clamp(seed_sigmas[:, 1], 1.0e-4, 0.25)[:, None, None]
            ty_signed = seed_sigmas[:, 2][:, None, None]
        else:
            p_3st = 100.0 * torch.exp(torch.clamp(seed4[:, 0], -3.0, 6.0))
            hl_fac = 0.0136 * math.sqrt(17.8196) * (1.0 + 0.038 * math.log(17.8196))
            sig_ty_pb = torch.clamp(hl_fac / p_3st, 5.0e-4, 0.05)[:, None, None]
            sig_x_st = torch.clamp(torch.sqrt(0.65 * 0.65 + (165.5 * sig_ty_pb) ** 2), 0.65, 25.0)
            ty_signed = seed4[:, 2][:, None, None]

        # Stereo x estimate from +/- 20 mrad stereo angle normalized by momentum-matched sig_x_st
        du = u.unsqueeze(1) - u.unsqueeze(2)
        dx_st = torch.abs(du) / 0.040
        e3 = torch.log1p(torch.clamp(dx_st / sig_x_st, 0.0, 200.0)) * same_lay_opp

        # Signed inter-layer bending slope pull relative to signed 3ST slope (ZERO fold-over, excludes same-layer stagger!)
        diff_lay = ((~same_lay) & (torch.abs(dz) > 10.0)).to(geom5.dtype)
        dy = y.unsqueeze(1) - y.unsqueeze(2)
        safe_dz = torch.where(torch.abs(dz) > 10.0, dz, torch.ones_like(dz))
        slope_y = dy / safe_dz
        dty_pull = torch.abs(slope_y - ty_signed) / sig_ty_pb
        e4 = torch.log1p(torch.clamp(dty_pull, 0.0, 200.0)) * diff_lay

        pair_valid = (pad_mask.unsqueeze(1) & pad_mask.unsqueeze(2)).to(geom5.dtype)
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
            neg_val = -1.0e4 if logits.dtype == torch.float16 else -1.0e9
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
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        B = x.shape[0]
        h = self.node_embed(x) * pad_mask.unsqueeze(-1).to(x.dtype)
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
        attn_ctx = attn_ctx * pad_mask.unsqueeze(-1).to(h.dtype)

        fused = torch.cat([h, attn_ctx], dim=-1)
        logits = self.head(fused) * pad_mask.unsqueeze(-1).to(h.dtype)
        if return_embeddings:
            return logits, h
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


def compute_disco_loss(
    scores: torch.Tensor,
    group_ids: torch.Tensor,
    labels: torch.Tensor | None = None,
    max_samples: int = 512,
) -> torch.Tensor:
    """
    Class-conditioned Kasieczka & Shih (2020) squared distance correlation
    `0.5 * (dCorr^2[y==0] + dCorr^2[y!=0])` with numerically stable backward gradients.
    Conditioning on signal vs background prevents DisCo from fighting signal/bkg
    separation when G4 lists have slightly different multiplicity priors!
    """
    def _dcorr2_single(sc: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        n = int(sc.shape[0])
        if n < 8 or torch.unique(g).numel() < 2:
            return torch.zeros((), device=sc.device, dtype=sc.dtype)
        if n > max_samples:
            idx = torch.randperm(n, device=sc.device)[:max_samples]
            sc, g = sc[idx], g[idx]
            n = max_samples
        x = sc.view(n, 1)
        a = torch.abs(x - x.t())
        b = (g.view(n, 1) != g.view(1, n)).to(sc.dtype)
        A = a - a.mean(dim=1, keepdim=True) - a.mean(dim=0, keepdim=True) + a.mean()
        B = b - b.mean(dim=1, keepdim=True) - b.mean(dim=0, keepdim=True) + b.mean()
        dcov2_xy = torch.clamp((A * B).mean(), min=0.0)
        dcov2_xx = torch.clamp((A * A).mean(), min=0.0)
        dcov2_yy = torch.clamp((B * B).mean(), min=0.0)
        denom = torch.sqrt(dcov2_xx + 1.0e-8) * torch.sqrt(dcov2_yy + 1.0e-8)
        return dcov2_xy / denom

    if labels is None:
        return _dcorr2_single(scores, group_ids)
    sig_m = (labels == 0)
    bkg_m = (labels > 0)
    parts: list[torch.Tensor] = []
    if int(sig_m.sum().item()) >= 8:
        parts.append(_dcorr2_single(scores[sig_m], group_ids[sig_m]))
    if int(bkg_m.sum().item()) >= 8:
        parts.append(_dcorr2_single(scores[bkg_m], group_ids[bkg_m]))
    if not parts:
        return torch.zeros((), device=scores.device, dtype=scores.dtype)
    return sum(parts) / float(len(parts))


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
    """Pack a ragged mini-batch of events into padded tensors [B, L_max, ...]."""
    B = int(ev_indices.size)
    in_dim = 14 if mode == "context_only" else 15
    offs = ds.ev_cl_off
    raw_lens = offs[ev_indices + 1] - offs[ev_indices]
    if (not allow_truncate) and B > 0 and int(np.max(raw_lens)) > max_cl:
        eff_cap = int(np.max(raw_lens))
    else:
        eff_cap = max_cl
    lens = np.minimum(raw_lens, eff_cap)
    L_max = max(int(np.max(lens)) if B > 0 else 1, 1)

    x_pad = np.zeros((B, L_max, in_dim), dtype=np.float32)
    g_pad = np.zeros((B, L_max, 5), dtype=np.float32)
    y_pad = np.full((B, L_max), -100, dtype=np.int64)
    m_pad = np.zeros((B, L_max), dtype=bool)
    cl_idx_pad = np.full((B, L_max), -1, dtype=np.int64)

    for b, ei in enumerate(ev_indices):
        s = int(offs[ei])
        e = min(int(offs[ei + 1]), s + eff_cap)
        k = e - s
        if k <= 0:
            continue
        x_ev = ds.cl_ctx14[s:e].copy()
        if mode != "context_only":
            assert ds.cl_pull0_diag is not None
            x_ev = np.concatenate([x_ev, ds.cl_pull0_diag[s:e, None]], axis=1)
        g_ev = ds.cl_geom5[s:e].copy()
        valid_ev = np.ones(k, dtype=bool)

        if augment and rng is not None:
            # 1) Pull jitter N(0, 0.08^2) strictly masked to valid stereo (cols 6,7) & tracklet (cols 10,11) hits
            has_st = x_ev[:, 5] > 0.5
            has_tr = x_ev[:, 8] > 0.5
            if bool(np.any(has_st)):
                x_ev[has_st, 6:8] = np.maximum(
                    x_ev[has_st, 6:8] + rng.normal(0.0, 0.08, size=(int(np.sum(has_st)), 2)).astype(np.float32),
                    0.0,
                )
            if bool(np.any(has_tr)):
                x_ev[has_tr, 10:12] = np.maximum(
                    x_ev[has_tr, 10:12] + rng.normal(0.0, 0.08, size=(int(np.sum(has_tr)), 2)).astype(np.float32),
                    0.0,
                )
            # 2) 4% stochastic w: 1 <-> 2 charge-sharing flip on non-merged clusters
            flip_m = (rng.random(k) < 0.04) & (x_ev[:, 3] < 0.5)
            if bool(np.any(flip_m)):
                is_w1 = x_ev[flip_m, 2] < 0.1875
                x_ev[flip_m, 2] = np.where(is_w1, np.float32(2.0 / 8.0), np.float32(1.0 / 8.0))
            # 3) 3% random single-plane drop (preserving >= 1 valid cluster)
            if rng.random() < 0.03 and k > 1:
                drop_pl = int(rng.integers(0, 6))
                pl_int = np.rint(x_ev[:, 0] * 5.0).astype(np.int32)
                keep = pl_int != drop_pl
                if bool(np.any(keep)):
                    valid_ev = keep

        x_pad[b, :k] = x_ev
        g_pad[b, :k] = g_ev
        m_pad[b, :k] = valid_ev
        cl_idx_pad[b, :k] = np.arange(s, e, dtype=np.int64)
        if ds.cl_label5 is not None:
            y_ev = ds.cl_label5[s:e].astype(np.int64)
            y_ev[~valid_ev] = -100
            y_pad[b, :k] = y_ev

    return {
        "x": torch.from_numpy(x_pad),
        "geom5": torch.from_numpy(g_pad),
        "seed4": torch.from_numpy(ds.ev_seed4[ev_indices].copy()),
        "seed_sigmas": torch.from_numpy(ds.ev_seed_sigmas[ev_indices].copy()),
        "mask": torch.from_numpy(m_pad),
        "y": torch.from_numpy(y_pad),
        "g4": torch.from_numpy(ds.ev_g4_list_id[ev_indices].astype(np.int64)),
        "weight": torch.from_numpy(ds.ev_weight[ev_indices].astype(np.float32)),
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
    fold_dispatch: bool = False,
) -> np.ndarray:
    """
    Score 100% of clusters in `ds` cleanly without silent tail truncation
    (`allow_truncate=False` expands batch padding if any event exceeds `max_cl`).
    If `fold_dispatch=True`, event `(uid64 & 1) == p` is scored strictly by model `1 - p` (OOF!).
    """
    n_ev = int(ds.ev_uid64.size)
    n_cl = int(ds.cl_ctx14.shape[0])
    out_logits = np.zeros((n_cl, N_CLASSES), dtype=np.float32)
    if n_ev == 0 or n_cl == 0:
        return out_logits

    for m in models:
        m.eval()

    ev_fold = (ds.ev_uid64 & np.uint64(1)).astype(np.int8)
    with torch.no_grad():
        if fold_dispatch:
            assert len(models) == 2
            for val_p in (0, 1):
                model = models[1 - val_p]
                ev_ids = np.flatnonzero(ev_fold == val_p)
                for start in range(0, ev_ids.size, batch_size):
                    batch = _collate_event_batch(
                        ds, ev_ids[start : start + batch_size],
                        mode=mode, max_cl=max_cl, allow_truncate=False,
                    )
                    logits = model(
                        batch["x"].to(device),
                        batch["geom5"].to(device),
                        batch["seed4"].to(device),
                        batch["mask"].to(device),
                        batch["seed_sigmas"].to(device),
                    ).cpu().numpy()
                    m_np = batch["mask"].numpy()
                    c_idx = batch["cl_idx"].numpy()
                    out_logits[c_idx[m_np]] = logits[m_np]
        else:
            all_ids = np.arange(n_ev, dtype=np.int64)
            for start in range(0, n_ev, batch_size):
                batch = _collate_event_batch(
                    ds, all_ids[start : start + batch_size],
                    mode=mode, max_cl=max_cl, allow_truncate=False,
                )
                bx = batch["x"].to(device)
                bg = batch["geom5"].to(device)
                bs = batch["seed4"].to(device)
                bm = batch["mask"].to(device)
                bsig = batch["seed_sigmas"].to(device)
                acc = None
                for model in models:
                    lg = model(bx, bg, bs, bm, bsig)
                    acc = lg if acc is None else (acc + lg)
                assert acc is not None
                avg_lg = (acc / float(len(models))).cpu().numpy()
                m_np = batch["mask"].numpy()
                c_idx = batch["cl_idx"].numpy()
                out_logits[c_idx[m_np]] = avg_lg[m_np]
    return out_logits


def train_oof_seedformer_m9b(
    ds_mc: MLContextDataset,
    *,
    ds_coral_data: MLContextDataset | None = None,
    ds_coral_mc_cr: MLContextDataset | None = None,
    mode: str = "context_only",
    epochs: int = 35,
    batch_size: int = 256,
    max_cl: int = 128,
    lr: float = 1.5e-3,
    lambda_coral: float = 0.5,
    lambda_disco: float = 0.2,
    device_pref: str = "auto",
) -> dict[str, Any]:
    """
    2-fold `uid64 & 1` strict OOF CV training of `IFT-SeedFormer` on Tesla T4 GPU:
      - Weighted 5-class CE & weighted val NLL (matching `ev_weight` & `fold_pi0`).
      - Class-conditioned DisCo in exact log-space over true G4 physics lists.
      - Deep CORAL strictly splits BOTH `ds_coral_data` and `ds_coral_mc_cr` by
        `(ev_uid64 & 1) == fold` (zero OOF leakage into Gate-2/2b!) and NEVER
        falls back to SR MC `ds_mc` when `ds_coral_mc_cr is None`!
    """
    assert ds_mc.cl_label5 is not None, "MC labels required for M9b training"
    feat_names = (
        CONTEXT_ONLY_14_FEATURES
        if mode == "context_only"
        else CONTEXT_ONLY_14_FEATURES + (DIAGNOSTIC_PULL0_FEATURE,)
    )
    assert_ml_feature_contract(feat_names, mode=mode, label=f"M9b_{mode}")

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

    device = configure_t4_gpu(device_pref)
    ev_fold = (ds_mc.ev_uid64 & np.uint64(1)).astype(np.int8)
    models: list[IFTSeedFormer] = []
    fold_pi0: list[float] = []
    train_history: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    try:
        for fold in (0, 1):
            torch.manual_seed(23300 + fold)
            rng = np.random.default_rng(23300 + fold)
            tr_ev = np.flatnonzero(ev_fold == fold)
            va_ev = np.flatnonzero(ev_fold == (1 - fold))
            if tr_ev.size == 0 or va_ev.size == 0:
                raise RuntimeError(f"Empty OOF fold {fold} in M9b training!")

            tr_cl_mask = (ev_fold[ds_mc.cl_ev_idx] == fold)
            pi0 = float(
                np.average(
                    (ds_mc.cl_label5[tr_cl_mask] == 0).astype(np.float64),
                    weights=np.clip(ds_mc.ev_weight[ds_mc.cl_ev_idx[tr_cl_mask]], 1.0e-6, 1.0e6),
                )
            )
            fold_pi0.append(max(min(pi0, 1.0 - 1.0e-6), 1.0e-6))

            # Strictly split CORAL CR pools by (ev_uid64 & 1) == fold so validation fold is 100% unseen!
            coral_data_ids = (
                np.flatnonzero((ds_coral_data.ev_uid64 & np.uint64(1)) == np.uint64(fold))
                if coral_enabled and ds_coral_data is not None
                else None
            )
            coral_mc_ids = (
                np.flatnonzero((ds_coral_mc_cr.ev_uid64 & np.uint64(1)) == np.uint64(fold))
                if coral_enabled and ds_coral_mc_cr is not None
                else None
            )
            fold_coral_ok = bool(
                coral_enabled
                and coral_data_ids is not None and coral_data_ids.size >= 4
                and coral_mc_ids is not None and coral_mc_ids.size >= 4
            )

            model = IFTSeedFormer(in_dim=len(feat_names)).to(device)
            n_params = count_model_parameters(model)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.0e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.05)

            best_val_loss = float("inf")
            best_state: dict[str, torch.Tensor] | None = None

            for ep in range(epochs):
                model.train()
                perm = rng.permutation(tr_ev)
                ep_ce = 0.0
                ep_coral = 0.0
                ep_disco = 0.0
                n_steps = 0

                for start in range(0, perm.size, batch_size):
                    b_ev = perm[start : start + batch_size]
                    batch = _collate_event_batch(ds_mc, b_ev, mode=mode, max_cl=max_cl, augment=True, rng=rng)
                    bx = batch["x"].to(device)
                    bg = batch["geom5"].to(device)
                    bs = batch["seed4"].to(device)
                    bsig = batch["seed_sigmas"].to(device)
                    bm = batch["mask"].to(device)
                    by = batch["y"].to(device)
                    bw = torch.clamp(batch["weight"].to(device), 1.0e-6, 1.0e6)

                    logits, _h_emb = model(bx, bg, bs, bm, bsig, return_embeddings=True)
                    valid_y = by >= 0
                    if not bool(valid_y.any()):
                        continue

                    w_cl = bw.unsqueeze(1).expand_as(by)[valid_y]
                    ce_vec = F.cross_entropy(logits[valid_y], by[valid_y], reduction="none")
                    loss_ce = torch.sum(w_cl * ce_vec) / torch.clamp(torch.sum(w_cl), min=1.0e-12)
                    loss_total = loss_ce

                    # Class-conditioned DisCo in exact log-space over true G4-list IDs
                    loss_d = torch.zeros((), device=device)
                    if lambda_disco > 0.0:
                        lv = logits[valid_y]
                        lo0 = lv[:, 0] - torch.logsumexp(lv[:, 1:], dim=-1)
                        g4_expand = batch["g4"].to(device).unsqueeze(1).expand_as(by)[valid_y]
                        loss_d = compute_disco_loss(lo0, g4_expand, labels=by[valid_y])
                        loss_total = loss_total + float(lambda_disco) * loss_d

                    # Deep CORAL strictly between same-fold CR Data and same-fold CR FLUKA MC
                    loss_c = torch.zeros((), device=device)
                    if fold_coral_ok and ds_coral_data is not None and ds_coral_mc_cr is not None:
                        assert coral_data_ids is not None and coral_mc_ids is not None
                        cb_sz = min(batch_size, int(coral_data_ids.size), int(coral_mc_ids.size))
                        if cb_sz >= 4:
                            d_idx = rng.choice(coral_data_ids, size=cb_sz, replace=False)
                            m_idx = rng.choice(coral_mc_ids, size=cb_sz, replace=False)
                            b_d = _collate_event_batch(ds_coral_data, d_idx, mode=mode, max_cl=max_cl)
                            b_m = _collate_event_batch(ds_coral_mc_cr, m_idx, mode=mode, max_cl=max_cl)
                            _, h_d = model(
                                b_d["x"].to(device), b_d["geom5"].to(device),
                                b_d["seed4"].to(device), b_d["mask"].to(device),
                                b_d["seed_sigmas"].to(device), return_embeddings=True,
                            )
                            _, h_m = model(
                                b_m["x"].to(device), b_m["geom5"].to(device),
                                b_m["seed4"].to(device), b_m["mask"].to(device),
                                b_m["seed_sigmas"].to(device), return_embeddings=True,
                            )
                            loss_c = compute_deep_coral_loss(h_m[b_m["mask"].to(device)], h_d[b_d["mask"].to(device)])
                            loss_total = loss_total + float(lambda_coral) * loss_c

                    opt.zero_grad(set_to_none=True)
                    loss_total.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()

                    ep_ce += float(loss_ce.detach().cpu().item())
                    ep_coral += float(loss_c.detach().cpu().item())
                    ep_disco += float(loss_d.detach().cpu().item())
                    n_steps += 1

                sched.step()

                # Weighted validation CE on OOF fold
                model.eval()
                val_nll_sum = 0.0
                val_w_sum = 0.0
                with torch.no_grad():
                    for start in range(0, va_ev.size, batch_size):
                        vb = _collate_event_batch(
                            ds_mc, va_ev[start : start + batch_size],
                            mode=mode, max_cl=max_cl, allow_truncate=False,
                        )
                        vl = model(
                            vb["x"].to(device), vb["geom5"].to(device),
                            vb["seed4"].to(device), vb["mask"].to(device),
                            vb["seed_sigmas"].to(device),
                        )
                        vy = vb["y"].to(device)
                        vw = torch.clamp(vb["weight"].to(device), 1.0e-6, 1.0e6)
                        vm = vy >= 0
                        if bool(vm.any()):
                            vw_cl = vw.unsqueeze(1).expand_as(vy)[vm]
                            vce = F.cross_entropy(vl[vm], vy[vm], reduction="none")
                            val_nll_sum += float(torch.sum(vw_cl * vce).item())
                            val_w_sum += float(torch.sum(vw_cl).item())
                val_loss = val_nll_sum / max(val_w_sum, 1.0e-12)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

                if ep == epochs - 1:
                    train_history.append({
                        "fold": fold,
                        "n_params": n_params,
                        "coral_active": fold_coral_ok,
                        "final_train_ce": ep_ce / max(n_steps, 1),
                        "final_train_coral": ep_coral / max(n_steps, 1),
                        "final_train_disco": ep_disco / max(n_steps, 1),
                        "best_val_ce": best_val_loss,
                    })

            if best_state is not None:
                model.load_state_dict(best_state)
            model.eval()
            models.append(model)

        oof_logits = predict_seedformer_dataset(
            models, ds_mc, mode=mode, batch_size=batch_size, max_cl=max_cl, device=device, fold_dispatch=True
        )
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
        "feature_names": list(feat_names),
        "models": cpu_models,
        "n_params": count_model_parameters(cpu_models[0]),
        "coral_enabled": coral_enabled,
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
# 7. Cross-G4 Guo Temperature Scaling, ECE, Log-Odds Export & Metrics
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
    """
    Fit scalar Guo (2017) temperature T* > 0 minimizing weighted multi-class NLL.
    Reports BOTH `ece_post_cal` AND strictly out-of-sample `ece_post_heldout`
    (evaluated on held-out G4 split `~cal_mask`, or nested 2-fold `uid64 & 1`
    out-of-fold temperatures when only a single G4 list is present!).
    """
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
        # Strict nested 2-fold OOF temperature calibration for unbiased heldout ECE!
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
    """
    Compute calibrated 5-class probabilities and prior-subtracted clipped Signal-Muon
    log Bayes factor `l_ml = clip(logit(p_0) - logit(pi_0), -delta_max, +delta_max)`.
    """
    z = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1.0e-6)
    probs5 = softmax(z, axis=1)
    p0 = np.clip(probs5[:, 0], 1.0e-7, 1.0 - 1.0e-7)
    pi0 = np.clip(np.asarray(prior_pi0, dtype=np.float64), 1.0e-6, 1.0 - 1.0e-6)
    log_odds = np.log(p0 / (1.0 - p0)) - np.log(pi0 / (1.0 - pi0))
    clipped = np.clip(log_odds, -float(delta_max), float(delta_max)).astype(np.float32)
    return clipped, probs5.astype(np.float32)


def compute_5class_metrics(
    probs5: np.ndarray,
    labels: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    ev_nc0_per_cl: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact 5-class OvR ROC-AUC, PR-AUC, macro averages, and 5x5 confusion matrix."""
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
        for label_n, lo, hi in (("nc0_le30", 0.0, 30.5), ("nc0_31_100", 30.5, 100.5), ("nc0_gt100", 100.5, 1.0e9)):
            sm = (nc >= lo) & (nc < hi)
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
    """Reweight MC events to match Data momentum spectrum `ln(p/100)` for unbiased Gate-2/2b KS/AUC."""
    ok_d = np.isfinite(ln_p_data) & (w_data > 0.0)
    ok_m = np.isfinite(ln_p_mc) & (w_mc > 0.0)
    out = w_mc.copy()
    if int(np.sum(ok_d)) < 20 or int(np.sum(ok_m)) < 20:
        return out
    edges = np.quantile(ln_p_data[ok_d], np.linspace(0.0, 1.0, n_bins + 1))
    edges = np.unique(edges)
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
    """
    Fail-closed Gate-2 (CR_Prompt inclusive) AND Gate-2b (Dense Radiative-Muon W1
    nc0 > 50 AND nc0 > 100) Data vs FLUKA invariance audit of ML log-odds:
      - Filters real Data on `FLAG_IS_W1_PROMPT_2H`, `run != 8248`, `~dead_hv`.
      - Reports BOTH raw and `p0`-reweighted KS / AUC.
      - Fail-closed (`pass_gate = False`) when `n_ev_d < 10`.
      - Emits fail-safe `recommended_gamma_cap = 0.0` on any Gate-2/2b or ECE failure!
    """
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

    # Event-level p0-reweighting of FLUKA to match Data W1 momentum spectrum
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
    """
    Export calibrated clipped per-cluster log-odds .npz consumed directly by
    `s233_m8_gsf_spa_engine --ml-logodds-npz <path> --ml-gamma <g>`.
    Exports BOTH `ml_log_odds` AND `cl_log_odds_ml`, plus flat `uid64 = ds.cl_uid64`
    (`uint64`, length `N_cl`) so C++ lookup `(uid64[i], cl_compact_id[i])` is 100%
    exact even if `N_ev == N_cl`!
    """
    lo_f32 = np.asarray(cl_log_odds_ml, dtype=np.float32)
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
        "cl_prob5_ml": np.asarray(cl_probs5_ml, dtype=np.float32),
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
    """
    Invoke Env-A `s233_m8_gsf_spa_engine` inside a clean scrubbed Env-A subshell
    (`LCG_109` gcc15, ZERO `LCG_109_cuda` contamination, all 6+1 thread vars = 1)
    across `gamma in {0.0, 0.25, 0.50, 0.75, 1.0}`, asserting exact 0-ULP bit-for-bit
    identity (including identical key sets & dtypes) between `gamma=0.0` and pure M8!
    """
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
        description="Stage 233 Track 4 (Module 2B): 5-Class ML Hit Discrimination (M9a XGBoost + M9b IFT-SeedFormer + M9c Hybrid)"
    )
    ap.add_argument("--mc-train-ctx", type=Path, nargs="+", required=True, help="Multi-altg4 MC --export-ml-ctx .npz file(s)")
    ap.add_argument("--coral-data-ctx", type=Path, nargs="*", default=None, help="Unlabeled CR_Prompt+VR real Data ctx .npz (ZERO SR!)")
    ap.add_argument("--cr-data-ctx", type=Path, nargs="*", default=None, help="CR_Prompt real Data ctx .npz for Gate-2/2b audit")
    ap.add_argument("--cr-fluka-ctx", type=Path, nargs="*", default=None, help="FLUKA MC CR ctx .npz for CORAL & Gate-2/2b audit")
    ap.add_argument("--score-ctx", type=str, nargs="*", default=None, help="Extra <tag>=<ctx.npz> datasets to export calibrated log-odds .npz")
    ap.add_argument("--out-dir", type=Path, default=Path("workbook/stage233_study/ml"))
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-cl", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lambda-coral", type=float, default=0.5)
    ap.add_argument("--lambda-disco", type=float, default=0.2)
    ap.add_argument("--xgb-n-estimators", type=int, default=500)
    ap.add_argument("--delta-max", type=float, default=DEFAULT_DELTA_MAX)
    ap.add_argument("--run-coral-disco-ablation", action="store_true", help="Also run CORAL/DisCo ablation variants")
    ap.add_argument("--skip-full15-standalone", action="store_true", help="Skip 15-feature standalone comparison")
    ap.add_argument("--engine-bin", type=Path, default=None, help="Optional s233_m8_gsf_spa_engine path for gamma-scan")
    ap.add_argument("--gamma-scan-root", type=Path, default=None, help="Optional ROOT input for gamma-scan")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_cli(argv)
    t_start = time.perf_counter()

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

    ev_fold = (ds_mc.ev_uid64 & np.uint64(1)).astype(np.int8)
    cl_fold = ev_fold[ds_mc.cl_ev_idx]
    cl_w = ds_mc.ev_weight[ds_mc.cl_ev_idx]
    cl_g4 = ds_mc.ev_g4_list_id[ds_mc.cl_ev_idx]
    cl_nc0 = ds_mc.ev_nc0[ds_mc.cl_ev_idx]

    # 1. M9a: XGBoost 2.1.3 5-Class GBDT (Context-Only 14 features + optional Full-15 standalone)
    m9a_ctx = train_oof_xgboost_m9a(
        ds_mc, mode="context_only", n_estimators=args.xgb_n_estimators, device=args.device
    )
    guo_m9a = fit_guo_temperature_scaling(
        m9a_ctx["oof_logits"], ds_mc.cl_label5, g4_list_ids=cl_g4, uid64_per_cl=ds_mc.cl_uid64, weights=cl_w
    )
    pi0_arr_m9a = np.where(cl_fold == 0, m9a_ctx["fold_pi0"][1], m9a_ctx["fold_pi0"][0])
    lo_m9a_mc, p5_m9a_mc = compute_clipped_log_odds(
        m9a_ctx["oof_logits"], guo_m9a["temperature_star"], pi0_arr_m9a, delta_max=args.delta_max
    )
    metrics_m9a_ctx = compute_5class_metrics(p5_m9a_mc, ds_mc.cl_label5, weights=cl_w, ev_nc0_per_cl=cl_nc0)

    metrics_m9a_full15: dict[str, Any] | None = None
    if (not args.skip_full15_standalone) and (ds_mc.cl_pull0_diag is not None):
        m9a_f15 = train_oof_xgboost_m9a(
            ds_mc, mode="full_standalone", n_estimators=args.xgb_n_estimators, device=args.device
        )
        metrics_m9a_full15 = compute_5class_metrics(
            m9a_f15["oof_probs"], ds_mc.cl_label5, weights=cl_w, ev_nc0_per_cl=cl_nc0
        )

    # 2. M9b: IFT-SeedFormer (~153k params) with strict OOF Deep CORAL + Class-Conditioned DisCo
    m9b_ctx = train_oof_seedformer_m9b(
        ds_mc,
        ds_coral_data=ds_coral_data,
        ds_coral_mc_cr=ds_cr_fluka,
        mode="context_only",
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_cl=args.max_cl,
        lr=args.lr,
        lambda_coral=args.lambda_coral,
        lambda_disco=args.lambda_disco,
        device_pref=args.device,
    )
    guo_m9b = fit_guo_temperature_scaling(
        m9b_ctx["oof_logits"], ds_mc.cl_label5, g4_list_ids=cl_g4, uid64_per_cl=ds_mc.cl_uid64, weights=cl_w
    )
    pi0_arr_m9b = np.where(cl_fold == 0, m9b_ctx["fold_pi0"][1], m9b_ctx["fold_pi0"][0])
    lo_m9b_mc, p5_m9b_mc = compute_clipped_log_odds(
        m9b_ctx["oof_logits"], guo_m9b["temperature_star"], pi0_arr_m9b, delta_max=args.delta_max
    )
    metrics_m9b_ctx = compute_5class_metrics(p5_m9b_mc, ds_mc.cl_label5, weights=cl_w, ev_nc0_per_cl=cl_nc0)

    metrics_m9b_full15: dict[str, Any] | None = None
    if (not args.skip_full15_standalone) and (ds_mc.cl_pull0_diag is not None):
        m9b_f15 = train_oof_seedformer_m9b(
            ds_mc,
            ds_coral_data=ds_coral_data,
            ds_coral_mc_cr=ds_cr_fluka,
            mode="full_standalone",
            epochs=max(10, args.epochs // 2),
            batch_size=args.batch_size,
            max_cl=args.max_cl,
            lr=args.lr,
            lambda_coral=args.lambda_coral,
            lambda_disco=args.lambda_disco,
            device_pref=args.device,
        )
        metrics_m9b_full15 = compute_5class_metrics(
            m9b_f15["oof_probs"], ds_mc.cl_label5, weights=cl_w, ev_nc0_per_cl=cl_nc0
        )

    # 3. Optional CORAL / DisCo Domain-Invariance Ablation (incl. per-variant OOF Gate-2/2b KS/AUC!)
    mean_pi0 = float(np.mean(m9b_ctx["fold_pi0"]))
    coral_disco_ablation: dict[str, Any] = {}
    if args.run_coral_disco_ablation:
        for tag, lc, ld in (
            ("no_coral", 0.0, args.lambda_disco),
            ("no_disco", args.lambda_coral, 0.0),
            ("ce_only", 0.0, 0.0),
        ):
            ab = train_oof_seedformer_m9b(
                ds_mc,
                ds_coral_data=ds_coral_data if lc > 0.0 else None,
                ds_coral_mc_cr=ds_cr_fluka if lc > 0.0 else None,
                mode="context_only",
                epochs=max(10, args.epochs // 2),
                batch_size=args.batch_size,
                max_cl=args.max_cl,
                lr=args.lr,
                lambda_coral=lc,
                lambda_disco=ld,
                device_pref=args.device,
            )
            ab_guo = fit_guo_temperature_scaling(
                ab["oof_logits"], ds_mc.cl_label5, g4_list_ids=cl_g4, uid64_per_cl=ds_mc.cl_uid64, weights=cl_w
            )
            _ab_lo, ab_p5 = compute_clipped_log_odds(
                ab["oof_logits"], ab_guo["temperature_star"], pi0_arr_m9b, delta_max=args.delta_max
            )
            ab_m = compute_5class_metrics(ab_p5, ds_mc.cl_label5, weights=cl_w, ev_nc0_per_cl=cl_nc0)
            ab_g2: dict[str, Any] | None = None
            if ds_cr_data is not None and ds_cr_fluka is not None:
                dev_ab = configure_t4_gpu(args.device)
                try:
                    ab_mods = [m.to(dev_ab) for m in ab["models"]]
                    lg_d = predict_seedformer_dataset(
                        ab_mods, ds_cr_data, mode="context_only", batch_size=args.batch_size,
                        max_cl=args.max_cl, device=dev_ab, fold_dispatch=True,
                    )
                    lg_f = predict_seedformer_dataset(
                        ab_mods, ds_cr_fluka, mode="context_only", batch_size=args.batch_size,
                        max_cl=args.max_cl, device=dev_ab, fold_dispatch=True,
                    )
                    lo_d, _ = compute_clipped_log_odds(lg_d, ab_guo["temperature_star"], mean_pi0, args.delta_max)
                    lo_f, _ = compute_clipped_log_odds(lg_f, ab_guo["temperature_star"], mean_pi0, args.delta_max)
                    ab_g2 = audit_gate2_and_gate2b_ml_scores(
                        ds_cr_data, lo_d, ds_cr_fluka, lo_f, ece_pass=ab_guo["pass_ece_lt_0p015"]
                    )
                    for m in ab_mods:
                        m.to(torch.device("cpu"))
                finally:
                    release_gpu_pools()
            coral_disco_ablation[tag] = {
                "lambda_coral": lc,
                "lambda_disco": ld,
                "signal_muon_roc_auc": ab_m["signal_muon_roc_auc"],
                "macro_roc_auc": ab_m["macro_roc_auc"],
                "ece_post_heldout": ab_guo["ece_post_heldout"],
                "gate2_cr_ks": None if ab_g2 is None else ab_g2["gate2_cr_prompt_all"]["ks_stat"],
                "gate2_cr_auc": None if ab_g2 is None else ab_g2["gate2_cr_prompt_all"]["auc"],
                "gate2b_gt50_ks": None if ab_g2 is None else ab_g2["gate2b_radiative_w1_nc0_gt50"]["ks_stat"],
            }

    # 4. Strict OOF (`fold_dispatch=True`) Gate-2 & Gate-2b Audit + Log-Odds Exports
    gate2_audit: dict[str, Any] = {
        "status": "skipped_missing_cr_inputs",
        "all_pass_ml_gate2": False,
        "recommended_gamma_cap": 0.0,
    }
    device_eval = configure_t4_gpu(args.device)
    try:
        eval_models_m9b = [m.to(device_eval) for m in m9b_ctx["models"]]
        if ds_cr_data is not None and ds_cr_fluka is not None:
            # Strict OOF scoring (`fold_dispatch=True`) so CORAL-aligned CR events are NEVER scored in-sample!
            lg_crd = predict_seedformer_dataset(
                eval_models_m9b, ds_cr_data, mode="context_only", batch_size=args.batch_size,
                max_cl=args.max_cl, device=device_eval, fold_dispatch=True,
            )
            lg_crf = predict_seedformer_dataset(
                eval_models_m9b, ds_cr_fluka, mode="context_only", batch_size=args.batch_size,
                max_cl=args.max_cl, device=device_eval, fold_dispatch=True,
            )
            pi0_crd = np.where((ds_cr_data.cl_uid64 & np.uint64(1)) == np.uint64(0), m9b_ctx["fold_pi0"][1], m9b_ctx["fold_pi0"][0])
            pi0_crf = np.where((ds_cr_fluka.cl_uid64 & np.uint64(1)) == np.uint64(0), m9b_ctx["fold_pi0"][1], m9b_ctx["fold_pi0"][0])
            lo_crd, p5_crd = compute_clipped_log_odds(lg_crd, guo_m9b["temperature_star"], pi0_crd, args.delta_max)
            lo_crf, p5_crf = compute_clipped_log_odds(lg_crf, guo_m9b["temperature_star"], pi0_crf, args.delta_max)
            gate2_audit = audit_gate2_and_gate2b_ml_scores(
                ds_cr_data, lo_crd, ds_cr_fluka, lo_crf, ece_pass=guo_m9b["pass_ece_lt_0p015"]
            )

            export_ml_logodds_npz(
                ds_cr_data, lo_crd, p5_crd,
                cl_log_odds_gbdt=compute_clipped_log_odds(
                    predict_xgboost_ensemble(m9a_ctx["models"], ds_cr_data.cl_ctx14, CONTEXT_ONLY_14_FEATURES),
                    guo_m9a["temperature_star"], float(np.mean(m9a_ctx["fold_pi0"])), args.delta_max,
                )[0],
                guo_temperature=guo_m9b["temperature_star"], prior_pi0=mean_pi0, delta_max=args.delta_max,
                out_path=args.out_dir / "cr_data_ml_logodds.npz",
            )
            export_ml_logodds_npz(
                ds_cr_fluka, lo_crf, p5_crf,
                cl_log_odds_gbdt=compute_clipped_log_odds(
                    predict_xgboost_ensemble(m9a_ctx["models"], ds_cr_fluka.cl_ctx14, CONTEXT_ONLY_14_FEATURES),
                    guo_m9a["temperature_star"], float(np.mean(m9a_ctx["fold_pi0"])), args.delta_max,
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
        if args.score_ctx:
            for spec in args.score_ctx:
                if "=" not in spec:
                    raise SystemExit(f"--score-ctx item must be <tag>=<path>, got {spec!r}")
                tag, p_str = spec.split("=", 1)
                ds_sc = load_ml_context_npz([Path(p_str)], role="inference_any", require_labels=False)
                lg_sc = predict_seedformer_dataset(
                    eval_models_m9b, ds_sc, mode="context_only", batch_size=args.batch_size,
                    max_cl=args.max_cl, device=device_eval, fold_dispatch=False,
                )
                lo_sc, p5_sc = compute_clipped_log_odds(lg_sc, guo_m9b["temperature_star"], mean_pi0, args.delta_max)
                lo_sc_g, _ = compute_clipped_log_odds(
                    predict_xgboost_ensemble(m9a_ctx["models"], ds_sc.cl_ctx14, CONTEXT_ONLY_14_FEATURES),
                    guo_m9a["temperature_star"], float(np.mean(m9a_ctx["fold_pi0"])), args.delta_max,
                )
                out_sc = args.out_dir / f"{tag}_ml_logodds.npz"
                export_ml_logodds_npz(
                    ds_sc, lo_sc, p5_sc, cl_log_odds_gbdt=lo_sc_g,
                    guo_temperature=guo_m9b["temperature_star"], prior_pi0=mean_pi0, delta_max=args.delta_max,
                    out_path=out_sc,
                )
                extra_exports[tag] = str(out_sc)
        for m in eval_models_m9b:
            m.to(torch.device("cpu"))
    finally:
        release_gpu_pools()

    export_seedformer_weights_npz(m9b_ctx["models"], args.out_dir / "s233_seedformer_ctx14_weights.npz")

    gamma_scan_res: dict[str, Any] | None = None
    if args.engine_bin is not None and args.gamma_scan_root is not None:
        gamma_scan_res = run_cpp_gamma_homotopy_scan(
            args.engine_bin, args.gamma_scan_root, mc_logodds_path,
            args.out_dir / "gamma_scan", sample_tag="mc_scan",
        )

    # 5. Write TreeSHAP summary & master ML metrics JSON atomically (aligned 1:1 with Track-5 fig05/tab03!)
    treeshap_payload = {
        "schema_version": SCHEMA_VERSION,
        "guard_version": GUARD_VERSION,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "n_eraA_sr_in_train_or_coral": 0,
        "n_2526_sr_in_train_or_coral": 0,
        "feature_allowlist_14": list(CONTEXT_ONLY_14_FEATURES),
        "treeshap_mean_abs": m9a_ctx["treeshap_mean_abs"],
        "treeshap": m9a_ctx["treeshap_summary"],
    }
    write_json_atomic(args.out_dir / "s233_ml_treeshap_summary.json", treeshap_payload)

    metrics_payload = {
        "schema_version": SCHEMA_VERSION,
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
        # Flat Track-5 `s233_make_plots_and_tables.py::plot_fig05` & `tab03` keys:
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
        # Full nested scientific breakdown:
        "m9a_xgboost_ctx14": {
            "metrics_oof": metrics_m9a_ctx,
            "mono_ovr_roc_auc": m9a_ctx["mono_ovr_roc_auc"],
            "guo_calibration": guo_m9a,
            "treeshap_ranking": m9a_ctx["treeshap_summary"]["ranking_signal_muon"],
            "treeshap_max_margin_err": m9a_ctx["treeshap_summary"]["max_sum_to_margin_abs_err"],
        },
        "m9a_xgboost_full15_standalone": metrics_m9a_full15,
        "m9b_seedformer_ctx14": {
            "n_params": m9b_ctx["n_params"],
            "coral_enabled": m9b_ctx["coral_enabled"],
            "metrics_oof": metrics_m9b_ctx,
            "guo_calibration": guo_m9b,
            "train_history": m9b_ctx["train_history"],
            "peak_vram_gib": m9b_ctx["peak_vram_gib"],
            "wall_time_s": m9b_ctx["wall_time_s"],
        },
        "m9b_seedformer_full15_standalone": metrics_m9b_full15,
        "coral_disco_ablation": coral_disco_ablation,
        "gate2_and_gate2b_cr_audit": gate2_audit,
        "gamma_scan": gamma_scan_res,
        "exported_logodds": {"mc_train_oof": str(mc_logodds_path), **extra_exports},
        "total_wall_time_s": time.perf_counter() - t_start,
    }
    write_json_atomic(args.out_dir / "s233_ml_hit_metrics.json", metrics_payload)
    print(
        f"[s233_ml_ift_hit_discriminator] Done in {metrics_payload['total_wall_time_s']:.1f}s | "
        f"M9a AUC={metrics_m9a_ctx['signal_muon_roc_auc']:.4f} (mono={m9a_ctx['mono_ovr_roc_auc']:.4f}), "
        f"M9b SeedFormer ({m9b_ctx['n_params']} params) AUC={metrics_m9b_ctx['signal_muon_roc_auc']:.4f}, "
        f"Guo T*={guo_m9b['temperature_star']:.3f}, ECE_ho={guo_m9b['ece_post_heldout']:.4f}, "
        f"rec_gamma_cap={gate2_audit['recommended_gamma_cap']}, VRAM={m9b_ctx['peak_vram_gib']:.2f} GiB"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
