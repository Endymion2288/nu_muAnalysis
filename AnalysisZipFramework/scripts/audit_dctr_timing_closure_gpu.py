#!/usr/bin/env python3
"""
audit_dctr_timing_closure_gpu.py

Stage 220 WP5 GPU 10D DCTR (Deep Classifier Two-Sample Reweighting) Timing Closure Audit.

Trains both:
  1. 3-layer PyTorch MLP (D -> 128 -> 128 -> 64 -> 1, LayerNorm + SiLU, AdamW + Cosine LR)
  2. CUDA XGBClassifier (tree_method="hist", device="cuda"|"cpu")
under 5-fold run-grouped stratified CV (`StratifiedGroupKFold(run)` with clean fallback)
to distinguish unblinded Data vs smeared MC on the 10 CR-LowPz / CR-Prompt features:
  `t0_down, chi2_ndof, split_dt, vn0_dt, vn1_dt, dt10, q_vn0, q_vn1, r_vn, pz`
(plus a 6D timing-only subset: `t0_down, chi2_ndof, split_dt, vn0_dt, vn1_dt, dt10`).

Hard Blinding Assertion (AUD-08, v2.0-stage219-strict):
  - Imports `timing_blinding_guard.py` (never bypasses or alters it).
  - Immediately aborts with RuntimeError if ANY Data row has `pz > 90.0 GeV`,
    non-finite `pz`, `is_blinded != 0`, or triggers `timing_blinding_guard.compute_blinded_mask`.

Outputs (in `--out-dir`):
  - `dctr_closure_summary.json` (blinding receipt, 5-fold ROC-AUC, DCTR weight quantiles & ESS, timing)
  - `dctr_closure_auc.tsv`
  - `dctr_feature_importance.tsv` (per-feature OOF permutation importance)
  - `dctr_weight_quantiles.tsv` (`w = p/(1-p)` quantiles `p05, p50, p95, p99` & Kish ESS)
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

try:
    import torch
    import torch.nn as nn
except ImportError as exc:  # pragma: no cover - environment dependent
    raise ImportError(
        "PyTorch is required for audit_dctr_timing_closure_gpu.py. "
        "Source /cvmfs/sft.cern.ch/lcg/views/LCG_109_cuda/x86_64-el9-gcc13-opt/setup.sh"
    ) from exc

try:
    import uproot
except ImportError:  # pragma: no cover - optional if only .npz inputs are used
    uproot = None  # type: ignore

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import timing_blinding_guard as tbg

DCTR_FEATURES: list[str] = [
    "t0_down",
    "chi2_ndof",
    "split_dt",
    "vn0_dt",
    "vn1_dt",
    "dt10",
    "q_vn0",
    "q_vn1",
    "r_vn",
    "pz",
]

TIMING_ONLY_FEATURES: list[str] = [
    "t0_down",
    "chi2_ndof",
    "split_dt",
    "vn0_dt",
    "vn1_dt",
    "dt10",
]

# Canonical feature aliases for flexible ROOT/NPZ loading
FEATURE_ALIASES: dict[str, tuple[str, ...]] = {
    "t0_down": ("t0_down", "Downstream_t0", "t0_down_ns"),
    "chi2_ndof": ("chi2_ndof", "chi2_ndof_down", "Downstream_chi2_ndof", "down_chi2_ndof"),
    "split_dt": ("split_dt", "split_diff_ns", "Downstream_split_dt", "split_dt_ns"),
    "vn0_dt": ("vn0_dt", "dt0", "VetoNu0_dt", "vetonu0_dt"),
    "vn1_dt": ("vn1_dt", "dt1", "VetoNu1_dt", "vetonu1_dt"),
    "dt10": ("dt10", "VetoNu_dt10", "vn_dt10"),
    "q_vn0": ("q_vn0", "q0_raw", "VetoNu0_raw_charge", "vetonu0_raw_charge"),
    "q_vn1": ("q_vn1", "q1_raw", "VetoNu1_raw_charge", "vetonu1_raw_charge"),
    "r_vn": ("r_vn", "r_vetonu", "LeadTrack_r_atVetoNu", "lead_r_vetonu"),
    "pz": ("pz", "pz0_gev", "LeadTrack_pz0", "lead_pz0_gev"),
    "run": ("run", "Run", "runNumber", "run_number"),
    "weight": ("weight", "event_weight", "mc_weight"),
}

DATA_MAX_PZ_GEV = 90.0

_REPO_ROOT = SCRIPT_DIR.parent.parent
DEFAULT_OUT_DIR = _REPO_ROOT / "workbook/stage220_timing_quirk_upgrade/dctr_closure"


# ---------------------------------------------------------------------------
# 1. Device Resolution & Blinding Enforcement (AUD-08)
# ---------------------------------------------------------------------------

def resolve_devices(requested: str = "auto") -> tuple[torch.device, str]:
    """Return (torch_device, xgb_device_str) with clean CPU fallback."""
    req = str(requested).strip().lower()
    if req == "cpu":
        return torch.device("cpu"), "cpu"
    if req in ("auto", "cuda"):
        if torch.cuda.is_available():
            return torch.device("cuda"), "cuda"
        if req == "cuda":
            print(
                "[audit_dctr_timing_closure_gpu] WARNING: --device cuda requested "
                "but CUDA is unavailable; falling back cleanly to CPU.",
                file=sys.stderr,
                flush=True,
            )
        return torch.device("cpu"), "cpu"
    raise ValueError(f"Unsupported --device {requested!r}; expected 'auto', 'cpu', or 'cuda'.")


def enforce_data_blinding_guard(data: dict[str, np.ndarray], source_label: str) -> dict[str, Any]:
    """HARD BLINDING ASSERTION (AUD-08 / v2.0-stage219-strict).

    Aborts immediately with RuntimeError if:
      1. Data is empty or missing `pz`.
      2. Any Data row has non-finite `pz` or `pz > 90.0 GeV` (strictly below 100 GeV SR boundary).
      3. Any explicit `is_blinded`/`blinded` branch is non-zero.
      4. Full `timing_blinding_guard.compute_blinded_mask` (when required branches exist) flags >0 rows.
      5. Any `region == 1` (REG_KIN_SR) or `is_kin_sr == 1` Data row has active delayed VetoNu hits.
    """
    if "pz" not in data or len(data["pz"]) == 0:
        raise RuntimeError(f"BLINDING VIOLATION ({source_label}): missing or empty Data `pz` array.")

    pz = np.asarray(data["pz"], dtype=np.float64)
    n_rows = int(len(pz))
    n_nonfinite = int(np.count_nonzero(~np.isfinite(pz)))
    if n_nonfinite > 0:
        raise RuntimeError(
            f"BLINDING VIOLATION ({source_label}): {n_nonfinite}/{n_rows} Data rows have non-finite `pz`."
        )

    n_gt_90 = int(np.count_nonzero(pz > DATA_MAX_PZ_GEV))
    max_pz = float(np.max(pz))
    if n_gt_90 > 0:
        raise RuntimeError(
            f"BLINDING VIOLATION ({source_label}): {n_gt_90}/{n_rows} Data rows violate CR-LowPz "
            f"blinding boundary `pz <= {DATA_MAX_PZ_GEV:.1f} GeV` (max pz = {max_pz:.3f} GeV)!"
        )

    for bcol in ("is_blinded", "blinded"):
        if bcol in data:
            b_arr = np.asarray(data[bcol])
            n_b = int(np.count_nonzero(b_arr != 0))
            if n_b > 0:
                raise RuntimeError(
                    f"BLINDING VIOLATION ({source_label}): {n_b} Data rows marked `{bcol} != 0`."
                )

    # Run exact timing_blinding_guard.compute_blinded_mask if full guard columns are available
    # (accepting canonical DCTR feature fallbacks r_vn / q_vn0 / q_vn1 as well)
    r_vn_arr = data.get("lead_r_vetonu", data.get("r_vn"))
    q0_arr = data.get("vetonu0_raw_charge", data.get("q_vn0"))
    q1_arr = data.get("vetonu1_raw_charge", data.get("q_vn1"))
    full_guard_req_cols = (
        "distance_to_colliding_bcid",
        "long_tracks",
        "veto20_charge",
        "veto21_charge",
        "timing_charge_top",
        "timing_charge_bottom",
        "preshower0_charge",
        "preshower1_charge",
        "lead_y_at_trig",
        "lead_n_layers",
        "lead_ndof",
        "lead_chi2_ndf",
        "lead_r_max",
        "lead_r_ift",
        "lead_theta_mrad",
    )
    used_full_guard = (
        all(c in data for c in full_guard_req_cols)
        and (r_vn_arr is not None)
        and (q0_arr is not None)
        and (q1_arr is not None)
    )
    n_guard_blinded = 0
    if used_full_guard:
        blinded_mask = tbg.compute_blinded_mask(
            is_mc=False,
            distance_to_colliding_bcid=data["distance_to_colliding_bcid"],
            long_tracks=data["long_tracks"],
            veto20_charge=data["veto20_charge"],
            veto21_charge=data["veto21_charge"],
            timing_charge_top=data["timing_charge_top"],
            timing_charge_bottom=data["timing_charge_bottom"],
            preshower0_charge=data["preshower0_charge"],
            preshower1_charge=data["preshower1_charge"],
            lead_y_at_trig=data["lead_y_at_trig"],
            lead_pz0_gev=pz,
            lead_n_layers=data["lead_n_layers"],
            lead_ndof=data["lead_ndof"],
            lead_chi2_ndf=data["lead_chi2_ndf"],
            lead_r_max=data["lead_r_max"],
            lead_r_ift=data["lead_r_ift"],
            lead_r_vetonu=r_vn_arr,
            lead_theta_mrad=data["lead_theta_mrad"],
            vetonu0_raw_charge=q0_arr,
            vetonu1_raw_charge=q1_arr,
            vetonu0_reduced_charge=data.get("vetonu0_reduced_charge", data.get("q0_red")),
            vetonu1_reduced_charge=data.get("vetonu1_reduced_charge", data.get("q1_red")),
            preshower0_charge_eff=data.get("preshower0_charge_eff"),
            preshower1_charge_eff=data.get("preshower1_charge_eff"),
            has_calibrated_time=True,
            valid_downstream_ref=np.isfinite(data["t0_down"]),
            valid_cal0=np.isfinite(data["vn0_dt"]),
            dt0_ns=data["vn0_dt"],
            valid_cal1=np.isfinite(data["vn1_dt"]),
            dt1_ns=data["vn1_dt"],
        )
        n_guard_blinded = int(np.count_nonzero(blinded_mask))
        if n_guard_blinded > 0:
            raise RuntimeError(
                f"BLINDING VIOLATION ({source_label}): timing_blinding_guard ({tbg.GUARD_VERSION}) "
                f"flagged {n_guard_blinded} SR-ZoneB Data events!"
            )

    # Secondary check using timing_blinding_guard's Zone-B activity predicate if is_kin_sr / region is present
    if "is_kin_sr" in data or "region" in data:
        kin_sr_m = (
            (np.asarray(data["is_kin_sr"]) != 0)
            if "is_kin_sr" in data
            else (np.asarray(data["region"]) == 1)
        )
        if np.any(kin_sr_m):
            q0 = np.asarray(data["q_vn0"], dtype=np.float64)[kin_sr_m]
            q1 = np.asarray(data["q_vn1"], dtype=np.float64)[kin_sr_m]
            r0_src = data.get("q0_red", data.get("vetonu0_reduced_charge"))
            r1_src = data.get("q1_red", data.get("vetonu1_reduced_charge"))
            r0 = np.asarray(r0_src if r0_src is not None else np.full(n_rows, -1.0), dtype=np.float64)[kin_sr_m]
            r1 = np.asarray(r1_src if r1_src is not None else np.full(n_rows, -1.0), dtype=np.float64)[kin_sr_m]
            act0 = tbg.is_vetonu_zone_b_active_arrays(q0, r0)
            act1 = tbg.is_vetonu_zone_b_active_arrays(q1, r1)
            t0_sr = np.asarray(data["t0_down"], dtype=np.float64)[kin_sr_m]
            dt0 = np.asarray(data["vn0_dt"], dtype=np.float64)[kin_sr_m]
            dt1 = np.asarray(data["vn1_dt"], dtype=np.float64)[kin_sr_m]
            delayed_zb = (
                ((act0 | act1) & (~np.isfinite(t0_sr)))
                | (act0 & ((~np.isfinite(dt0)) | (dt0 > 1.5)))
                | (act1 & ((~np.isfinite(dt1)) | (dt1 > 1.5)))
            )
            if np.any(delayed_zb):
                raise RuntimeError(
                    f"BLINDING VIOLATION ({source_label}): {int(np.count_nonzero(delayed_zb))} "
                    f"delayed SR-ZoneB Data rows found in kin_sr subset!"
                )

    return {
        "blinding_guard_version": tbg.GUARD_VERSION,
        "source": source_label,
        "n_data_rows": n_rows,
        "max_data_pz_gev": round(max_pz, 4),
        "n_data_pz_gt_90": n_gt_90,
        "n_data_nonfinite_pz": n_nonfinite,
        "used_full_guard_mask": used_full_guard,
        "leaked": n_guard_blinded,
        "status": "PASS",
    }


# ---------------------------------------------------------------------------
# 2. Input Loading (.root via uproot OR .npz)
# ---------------------------------------------------------------------------

def _expand_input_paths(spec: str) -> list[Path]:
    """Expand comma-separated paths, directories, or glob patterns into sorted file list."""
    out: list[Path] = []
    for part in str(spec).split(","):
        p_str = part.strip()
        if not p_str:
            continue
        p = Path(p_str)
        if p.is_dir():
            files = sorted(list(p.glob("*.root")) + list(p.glob("*.npz")))
            out.extend(files)
        elif any(ch in p_str for ch in ("*", "?", "[")):
            out.extend(Path(m) for m in sorted(glob.glob(p_str)))
        elif p.exists():
            out.append(p)
        else:
            raise FileNotFoundError(f"DCTR input path does not exist: {p_str}")
    if not out:
        raise FileNotFoundError(f"No .root or .npz files matched input specification: {spec!r}")
    return out


def _pick_branch(available: Sequence[str], canonical: str) -> str | None:
    avail_set = set(available)
    for cand in FEATURE_ALIASES.get(canonical, (canonical,)):
        if cand in avail_set:
            return cand
    return None


BLINDING_META_BRANCHES: frozenset[str] = frozenset({
    "is_blinded", "blinded", "is_kin_sr", "region", "q0_red", "q1_red",
    "distance_to_colliding_bcid", "long_tracks", "veto20_charge", "veto21_charge",
    "timing_charge_top", "timing_charge_bottom", "preshower0_charge", "preshower1_charge",
    "preshower0_charge_eff", "preshower1_charge_eff",
    "lead_y_at_trig", "lead_n_layers", "lead_ndof", "lead_chi2_ndf",
    "lead_r_max", "lead_r_ift", "lead_r_vetonu", "lead_theta_mrad",
    "vetonu0_raw_charge", "vetonu1_raw_charge", "vetonu0_reduced_charge", "vetonu1_reduced_charge",
})


def _load_single_file(path: Path, tree_name: str) -> dict[str, np.ndarray]:
    suf = path.suffix.lower()
    raw: dict[str, np.ndarray] = {}
    if suf == ".npz":
        with np.load(path, allow_pickle=False) as f:
            keys = list(f.files)
            for k in keys:
                raw[k] = np.asarray(f[k])
    elif suf == ".root":
        if uproot is None:
            raise ImportError("`uproot` is required to read ROOT files for DCTR audit.")
        with uproot.open(path) as f:
            tname = None
            clean_keys = [k.split(";")[0] for k in f.keys()]
            if tree_name in clean_keys:
                tname = tree_name
            else:
                for cand in ("dctr_tree", "dctr_events", "timing_dctr", "t_dctr", "timing_tree"):
                    if cand in clean_keys:
                        tname = cand
                        break
                if tname is None:
                    for k in clean_keys:
                        if hasattr(f[k], "arrays"):
                            tname = k
                            break
            if tname is None:
                raise KeyError(f"No TTree found in {path} (requested {tree_name!r}; keys={clean_keys[:10]})")
            tree = f[tname]
            tree_avail = list(tree.keys())
            needed_branches: list[str] = []
            for feat in DCTR_FEATURES:
                src = _pick_branch(tree_avail, feat)
                if src is None:
                    raise KeyError(
                        f"Required DCTR feature {feat!r} (aliases {FEATURE_ALIASES[feat]}) not found in {path} "
                        f"(available: {tree_avail[:20]})"
                    )
                if src not in needed_branches:
                    needed_branches.append(src)
            for opt_col in ("run", "weight"):
                src = _pick_branch(tree_avail, opt_col)
                if src is not None and src not in needed_branches:
                    needed_branches.append(src)
            for k in tree_avail:
                if k in BLINDING_META_BRANCHES and k not in needed_branches:
                    needed_branches.append(k)
            raw = tree.arrays(needed_branches, library="np")
    else:
        raise ValueError(f"Unsupported file format {path.suffix!r} for {path}; expected .root or .npz.")

    out: dict[str, np.ndarray] = {}
    avail = list(raw.keys())
    for feat in DCTR_FEATURES:
        src = _pick_branch(avail, feat)
        if src is None:
            raise KeyError(
                f"Required DCTR feature {feat!r} (aliases {FEATURE_ALIASES[feat]}) not found in {path} "
                f"(available: {avail[:20]})"
            )
        out[feat] = np.asarray(raw[src], dtype=np.float64)

    n = len(out["pz"])
    run_src = _pick_branch(avail, "run")
    out["run"] = np.asarray(raw[run_src], dtype=np.int64) if run_src is not None else np.zeros(n, dtype=np.int64)

    wt_src = _pick_branch(avail, "weight")
    out["weight"] = np.asarray(raw[wt_src], dtype=np.float64) if wt_src is not None else np.ones(n, dtype=np.float64)

    # Preserve all blinding metadata branches if present
    for k in avail:
        if k not in out and k in BLINDING_META_BRANCHES:
            out[k] = np.asarray(raw[k])

    return out


def load_dataset(
    spec: str,
    *,
    tree_name: str = "dctr_tree",
    max_events: int = 0,
    seed: int = 20261204,
    enforce_blinding_before_subsample: bool = False,
    blinding_receipt_out: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Load and concatenate all files from `spec`, with per-shard pre-merge blinding & optional subsampling."""
    paths = _expand_input_paths(spec)
    chunks: list[dict[str, np.ndarray]] = []
    skipped_empty_shards = 0
    tot_pre_rows = 0
    max_pre_pz = -float("inf")
    all_full_guard = True

    for p in paths:
        chunk = _load_single_file(p, tree_name)
        n_shard = len(chunk["pz"])
        if any(len(v) != n_shard for v in chunk.values()):
            raise ValueError(f"Mismatched column lengths in shard {p}: expected {n_shard} rows.")
        if n_shard == 0:
            skipped_empty_shards += 1
            continue
        # Enforce blinding on EVERY non-empty Data shard BEFORE common_keys intersection or subsampling
        # so a shard-specific `is_blinded`/`is_kin_sr`/`region` column can NEVER be dropped!
        if enforce_blinding_before_subsample:
            rec = enforce_data_blinding_guard(chunk, str(p))
            tot_pre_rows += int(rec["n_data_rows"])
            max_pre_pz = max(max_pre_pz, float(rec["max_data_pz_gev"]))
            all_full_guard = all_full_guard and bool(rec["used_full_guard_mask"])
        chunks.append(chunk)

    if skipped_empty_shards > 0:
        print(
            f"[DCTR] Skipped {skipped_empty_shards}/{len(paths)} empty (0-entry) shard(s) in {spec}",
            file=sys.stderr,
        )

    if not chunks:
        if enforce_blinding_before_subsample:
            raise RuntimeError(
                f"BLINDING VIOLATION ({spec}): 0 total Data rows across {len(paths)} shard(s) "
                f"(skipped_empty_shards={skipped_empty_shards})."
            )
        raise ValueError(
            f"Dataset {spec!r} has 0 total rows across {len(paths)} shard(s) "
            f"(skipped_empty_shards={skipped_empty_shards})."
        )

    common_keys = list(chunks[0].keys())
    for c in chunks[1:]:
        common_keys = [k for k in common_keys if k in c]
    merged = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in common_keys}

    if enforce_blinding_before_subsample and blinding_receipt_out is not None:
        blinding_receipt_out.clear()
        blinding_receipt_out.update({
            "blinding_guard_version": tbg.GUARD_VERSION,
            "source": str(spec),
            "n_shards": len(paths),
            "n_nonempty_shards": len(chunks),
            "skipped_empty_shards": skipped_empty_shards,
            "n_data_rows": tot_pre_rows,
            "max_data_pz_gev": round(max_pre_pz, 4),
            "n_data_pz_gt_90": 0,
            "n_data_nonfinite_pz": 0,
            "used_full_guard_mask": all_full_guard,
            "leaked": 0,
            "status": "PASS",
        })

    n = len(merged["pz"])
    if max_events > 0 and n > max_events:
        rng = np.random.default_rng(int(seed))
        sel = np.sort(rng.choice(n, size=int(max_events), replace=False))
        merged = {k: v[sel] for k, v in merged.items()}
    return merged


# ---------------------------------------------------------------------------
# 3. 3-Layer PyTorch MLP (10 -> 128 -> 128 -> 64 -> 1, LayerNorm + SiLU)
# ---------------------------------------------------------------------------

class DctrMlp(nn.Module):
    """3-hidden-layer MLP with LayerNorm + SiLU for DCTR Data-vs-MC classification."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _impute_and_scale_fold(
    X_tr: np.ndarray,
    X_va: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold-isolated median imputation + StandardScaler (zero validation leakage)."""
    tr = np.asarray(X_tr, dtype=np.float64).copy()
    va = np.asarray(X_va, dtype=np.float64).copy()
    for j in range(tr.shape[1]):
        fin_tr = np.isfinite(tr[:, j])
        med = float(np.median(tr[fin_tr, j])) if np.any(fin_tr) else 0.0
        tr[~fin_tr, j] = med
        va[~np.isfinite(va[:, j]), j] = med
    scaler = StandardScaler()
    tr_s = scaler.fit_transform(tr).astype(np.float32)
    va_s = scaler.transform(va).astype(np.float32)
    return tr_s, va_s


def _sanitize_weights(w: np.ndarray) -> np.ndarray:
    """Replace non-finite (NaN/Inf) or negative event weights with 0.0."""
    w_arr = np.asarray(w, dtype=np.float64)
    return np.where(np.isfinite(w_arr) & (w_arr > 0.0), w_arr, 0.0)


def _balance_class_weights(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Scale class 1 vs class 0 by a single global scalar so sum(w[y==1]) == sum(w[y==0])."""
    w_out = _sanitize_weights(w).copy()
    m1 = y == 1
    m0 = y == 0
    s1 = float(np.sum(w_out[m1]))
    s0 = float(np.sum(w_out[m0]))
    if s1 > 0.0 and s0 > 0.0:
        w_out[m1] *= (0.5 * (s0 + s1) / s1)
        w_out[m0] *= (0.5 * (s0 + s1) / s0)
    mean_w = float(np.mean(w_out))
    if mean_w > 0.0:
        w_out /= mean_w
    return w_out


def _train_predict_mlp_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: np.ndarray,
    *,
    device: torch.device,
    epochs: int = 30,
    batch_size: int = 2048,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 20261204,
) -> tuple[DctrMlp, np.ndarray, np.ndarray, np.ndarray]:
    """Train 3-layer MLP on one CV fold and return (model, X_va_scaled, probs_va, medians)."""
    torch.manual_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    X_tr_s, X_va_s = _impute_and_scale_fold(X_tr, X_va)
    w_bal = _balance_class_weights(y_tr, w_tr).astype(np.float32)
    y_f = y_tr.astype(np.float32)

    model = DctrMlp(in_dim=X_tr_s.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(epochs)))
    criterion = nn.BCEWithLogitsLoss(reduction="none")

    x_tr_t = torch.from_numpy(X_tr_s).to(device)
    y_tr_t = torch.from_numpy(y_f).to(device)
    w_tr_t = torch.from_numpy(w_bal).to(device)

    n_tr = x_tr_t.shape[0]
    bs = max(64, min(int(batch_size), n_tr))
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    model.train()
    for _ in range(int(epochs)):
        perm = torch.randperm(n_tr, generator=gen, device=device)
        for start in range(0, n_tr, bs):
            idx = perm[start : start + bs]
            optimizer.zero_grad(set_to_none=True)
            logits = model(x_tr_t[idx])
            loss = torch.mean(criterion(logits, y_tr_t[idx]) * w_tr_t[idx])
            loss.backward()
            optimizer.step()
        scheduler.step()

    probs_va = _predict_mlp_probs(model, X_va_s, device=device, batch_size=max(4096, bs))
    return model, X_va_s, probs_va, np.zeros(0, dtype=np.float64)


@torch.no_grad()
def _predict_mlp_probs(
    model: DctrMlp,
    X_scaled: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 8192,
) -> np.ndarray:
    model.eval()
    n = X_scaled.shape[0]
    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(X_scaled[start : start + batch_size], dtype=np.float32)).to(device)
        out[start : start + batch_size] = torch.sigmoid(model(xb)).detach().cpu().numpy().astype(np.float64)
    return out


# ---------------------------------------------------------------------------
# 4. 5-Fold CV Evaluation, Permutation Importance & DCTR Weights / ESS
# ---------------------------------------------------------------------------

def _build_cv_splits(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    n_splits: int = 5,
    seed: int = 20261204,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
    """Use StratifiedGroupKFold(run) when both classes have >= n_splits unique runs, else StratifiedKFold."""
    n_u_data = len(np.unique(groups[y == 1]))
    n_u_mc = len(np.unique(groups[y == 0]))
    if n_u_data >= n_splits and n_u_mc >= n_splits:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
        splits = list(sgkf.split(X, y, groups))
        # Verify every validation fold has both classes
        if all(len(np.unique(y[va])) == 2 for _, va in splits):
            return splits, f"StratifiedGroupKFold(n_splits={n_splits}, runs_data={n_u_data}, runs_mc={n_u_mc})"
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    return list(skf.split(X, y)), f"StratifiedKFold(n_splits={n_splits}, runs_data={n_u_data}, runs_mc={n_u_mc})"


def _compute_dctr_weight_stats(
    p_mc: np.ndarray,
    base_w_mc: np.ndarray,
) -> dict[str, float]:
    """Compute DCTR likelihood-ratio weight w = p/(1-p) quantiles (p05,p50,p95,p99) and Kish ESS."""
    p_clip = np.clip(np.asarray(p_mc, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    w_raw = p_clip / (1.0 - p_clip)
    wb = _sanitize_weights(base_w_mc)
    mean_raw = float(np.average(w_raw, weights=wb)) if float(np.sum(wb)) > 0.0 else float(np.mean(w_raw))
    w_norm = w_raw / max(mean_raw, 1e-12)

    q05, q50, q95, q99 = np.percentile(w_norm, [5.0, 50.0, 95.0, 99.0])
    w_eff = wb * w_norm
    sum_w = float(np.sum(w_eff))
    sum_w2 = float(np.sum(w_eff * w_eff))
    ess = (sum_w * sum_w / sum_w2) if sum_w2 > 0.0 else 0.0
    base_sum = float(np.sum(wb))
    base_sum2 = float(np.sum(wb * wb))
    base_ess = (base_sum * base_sum / base_sum2) if base_sum2 > 0.0 else float(len(w_norm))

    return {
        "n_mc": int(len(w_norm)),
        "w_p05": round(float(q05), 5),
        "w_p50": round(float(q50), 5),
        "w_p95": round(float(q95), 5),
        "w_p99": round(float(q99), 5),
        "w_mean": round(float(np.mean(w_norm)), 5),
        "w_std": round(float(np.std(w_norm)), 5),
        "ess": round(float(ess), 2),
        "ess_frac_vs_n": round(float(ess / max(len(w_norm), 1)), 5),
        "ess_frac_vs_base_ess": round(float(ess / max(base_ess, 1.0)), 5),
    }


def evaluate_variant_dctr(
    variant_name: str,
    data: dict[str, np.ndarray],
    mc: dict[str, np.ndarray],
    feature_names: Sequence[str],
    *,
    feature_set_name: str,
    torch_device: torch.device,
    xgb_device: str,
    n_splits: int = 5,
    epochs: int = 30,
    batch_size: int = 2048,
    lr: float = 1e-3,
    xgb_estimators: int = 300,
    n_perm: int = 5,
    n_jobs: int = 4,
    seed: int = 20261204,
) -> dict[str, Any]:
    """Run 5-fold MLP + CUDA XGBoost DCTR audit for one (Data, MC variant, feature_set)."""
    if int(n_splits) < 2:
        raise ValueError(f"DCTR CV requires n_splits >= 2, got {n_splits}.")
    feats = list(feature_names)
    X_data = np.column_stack([np.asarray(data[f], dtype=np.float64) for f in feats])
    X_mc = np.column_stack([np.asarray(mc[f], dtype=np.float64) for f in feats])
    n_d = X_data.shape[0]
    n_m = X_mc.shape[0]
    if n_d == 0 or n_m == 0:
        raise ValueError(f"DCTR variant {variant_name!r} has empty dataset (n_data={n_d}, n_mc={n_m}).")

    X = np.vstack([X_data, X_mc])
    y = np.concatenate([np.ones(n_d, dtype=np.int32), np.zeros(n_m, dtype=np.int32)])
    w_raw = np.concatenate([
        _sanitize_weights(data["weight"]),
        _sanitize_weights(mc["weight"]),
    ])
    # Offset MC runs by +10_000_000 to guarantee disjoint group IDs between Data and MC runs
    groups = np.concatenate([
        np.asarray(data["run"], dtype=np.int64),
        np.asarray(mc["run"], dtype=np.int64) + 10_000_000,
    ])

    splits, cv_strategy = _build_cv_splits(X, y, groups, n_splits=n_splits, seed=seed)

    oof_mlp = np.zeros(len(y), dtype=np.float64)
    oof_xgb = np.zeros(len(y), dtype=np.float64)
    fold_aucs_mlp: list[float] = []
    fold_aucs_xgb: list[float] = []
    perm_imp_mlp = np.zeros((n_splits, len(feats)), dtype=np.float64)
    perm_imp_xgb = np.zeros((n_splits, len(feats)), dtype=np.float64)

    if torch_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(torch_device)

    t_mlp_tot = 0.0
    t_xgb_tot = 0.0
    t_perm_tot = 0.0
    rng_perm = np.random.default_rng(int(seed) + 777)

    for fold_i, (tr_idx, va_idx) in enumerate(splits):
        X_tr, y_tr, w_tr = X[tr_idx], y[tr_idx], w_raw[tr_idx]
        X_va, y_va, w_va = X[va_idx], y[va_idx], w_raw[va_idx]
        w_va_bal = _balance_class_weights(y_va, w_va)

        # 1. PyTorch 3-layer MLP
        t0 = time.perf_counter()
        mlp_model, X_va_scaled, p_mlp, _ = _train_predict_mlp_fold(
            X_tr, y_tr, w_tr, X_va,
            device=torch_device,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            seed=seed + fold_i * 17,
        )
        if torch_device.type == "cuda":
            torch.cuda.synchronize(torch_device)
        t_mlp_tot += time.perf_counter() - t0
        oof_mlp[va_idx] = p_mlp
        auc_m = float(roc_auc_score(y_va, p_mlp, sample_weight=w_va_bal))
        fold_aucs_mlp.append(auc_m)

        # 2. CUDA / CPU XGBClassifier (sanitize +-inf -> nan for XGBoost while preserving NaN missingness)
        t1 = time.perf_counter()
        w_tr_bal = _balance_class_weights(y_tr, w_tr)
        X_tr_f32 = np.where(np.isinf(X_tr), np.nan, X_tr).astype(np.float32)
        X_va_f32 = np.where(np.isinf(X_va), np.nan, X_va).astype(np.float32)
        clf = xgb.XGBClassifier(
            n_estimators=int(xgb_estimators),
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=20.0,
            reg_lambda=5.0,
            tree_method="hist",
            device=xgb_device,
            eval_metric="logloss",
            random_state=int(seed + fold_i * 31),
            n_jobs=int(n_jobs),
        )
        clf.fit(X_tr_f32, y_tr, sample_weight=w_tr_bal)
        p_xgb = clf.predict_proba(X_va_f32)[:, 1].astype(np.float64)
        t_xgb_tot += time.perf_counter() - t1
        oof_xgb[va_idx] = p_xgb
        auc_x = float(roc_auc_score(y_va, p_xgb, sample_weight=w_va_bal))
        fold_aucs_xgb.append(auc_x)

        # 3. Held-out OOF per-feature permutation importance
        t2 = time.perf_counter()
        for fi in range(len(feats)):
            dm_list = []
            dx_list = []
            for _ in range(max(1, int(n_perm))):
                perm_idx = rng_perm.permutation(len(va_idx))
                xm_p = X_va_scaled.copy()
                xm_p[:, fi] = xm_p[perm_idx, fi]
                pm_p = _predict_mlp_probs(mlp_model, xm_p, device=torch_device)
                dm_list.append(auc_m - float(roc_auc_score(y_va, pm_p, sample_weight=w_va_bal)))

                xx_p = X_va_f32.copy()
                xx_p[:, fi] = xx_p[perm_idx, fi]
                px_p = clf.predict_proba(xx_p)[:, 1].astype(np.float64)
                dx_list.append(auc_x - float(roc_auc_score(y_va, px_p, sample_weight=w_va_bal)))
            perm_imp_mlp[fold_i, fi] = float(np.mean(dm_list))
            perm_imp_xgb[fold_i, fi] = float(np.mean(dx_list))
        t_perm_tot += time.perf_counter() - t2

    w_all_bal = _balance_class_weights(y, w_raw)
    oof_auc_mlp = float(roc_auc_score(y, oof_mlp, sample_weight=w_all_bal))
    oof_auc_xgb = float(roc_auc_score(y, oof_xgb, sample_weight=w_all_bal))

    # DCTR weights on MC events (indices n_d .. n_d + n_m - 1)
    dctr_mlp = _compute_dctr_weight_stats(oof_mlp[n_d:], w_raw[n_d:])
    dctr_xgb = _compute_dctr_weight_stats(oof_xgb[n_d:], w_raw[n_d:])

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(torch_device)) / (1024.0 * 1024.0)
        if torch_device.type == "cuda" else 0.0
    )

    feat_rows = []
    for fi, fname in enumerate(feats):
        feat_rows.append({
            "variant": variant_name,
            "feature_set": feature_set_name,
            "feature": fname,
            "mlp_perm_delta_auc_mean": round(float(np.mean(perm_imp_mlp[:, fi])), 6),
            "mlp_perm_delta_auc_std": round(float(np.std(perm_imp_mlp[:, fi])), 6),
            "xgb_perm_delta_auc_mean": round(float(np.mean(perm_imp_xgb[:, fi])), 6),
            "xgb_perm_delta_auc_std": round(float(np.std(perm_imp_xgb[:, fi])), 6),
        })

    return {
        "variant": variant_name,
        "feature_set": feature_set_name,
        "features": feats,
        "n_data": n_d,
        "n_mc": n_m,
        "cv_strategy": cv_strategy,
        "mlp": {
            "oof_roc_auc": round(oof_auc_mlp, 6),
            "fold_roc_auc_mean": round(float(np.mean(fold_aucs_mlp)), 6),
            "fold_roc_auc_std": round(float(np.std(fold_aucs_mlp)), 6),
            "fold_aucs": [round(a, 6) for a in fold_aucs_mlp],
            "train_eval_wall_s": round(t_mlp_tot, 4),
            "dctr_weights": dctr_mlp,
        },
        "xgb": {
            "oof_roc_auc": round(oof_auc_xgb, 6),
            "fold_roc_auc_mean": round(float(np.mean(fold_aucs_xgb)), 6),
            "fold_roc_auc_std": round(float(np.std(fold_aucs_xgb)), 6),
            "fold_aucs": [round(a, 6) for a in fold_aucs_xgb],
            "train_eval_wall_s": round(t_xgb_tot, 4),
            "dctr_weights": dctr_xgb,
        },
        "perm_importance_wall_s": round(t_perm_tot, 4),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "feature_importance": feat_rows,
    }


def _generate_synthetic_smoke_datasets(seed: int = 20261204) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]]]:
    """Explicit opt-in synthetic dataset strictly for dry smoke testing (`--synthetic-smoke`)."""
    rng = np.random.default_rng(int(seed))
    n = 3000

    def _make(t0_shift: float, chi2_scale: float, tail_frac: float, run_base: int) -> dict[str, np.ndarray]:
        t0 = rng.normal(t0_shift, 0.30, size=n)
        chi2 = rng.gamma(shape=2.5, scale=0.45 * chi2_scale, size=n)
        split = rng.normal(0.0, 0.25, size=n)
        vn0 = rng.normal(0.0, 0.40, size=n)
        vn1 = rng.normal(0.0, 0.40, size=n)
        if tail_frac > 0.0:
            m_tail = rng.random(n) < tail_frac
            vn0[m_tail] += rng.exponential(1.2, size=int(np.sum(m_tail)))
        dt10 = vn1 - vn0
        q0 = rng.lognormal(mean=4.4, sigma=0.35, size=n)
        q1 = rng.lognormal(mean=4.4, sigma=0.35, size=n)
        rvn = rng.uniform(10.0, 110.0, size=n)
        pz = rng.uniform(25.0, 88.0, size=n)  # strictly <= 90 GeV!
        runs = rng.integers(run_base, run_base + 10, size=n, dtype=np.int64)
        return {
            "t0_down": t0, "chi2_ndof": chi2, "split_dt": split,
            "vn0_dt": vn0, "vn1_dt": vn1, "dt10": dt10,
            "q_vn0": q0, "q_vn1": q1, "r_vn": rvn, "pz": pz,
            "run": runs, "weight": np.ones(n, dtype=np.float64),
        }

    data = _make(t0_shift=0.0, chi2_scale=1.0, tail_frac=0.03, run_base=14000)
    mc_map = {
        "stage219_baseline_mc": _make(t0_shift=+0.17, chi2_scale=0.85, tail_frac=0.0, run_base=200000),
        "stage220_cholesky_tail_mc": _make(t0_shift=+0.01, chi2_scale=0.99, tail_frac=0.028, run_base=200100),
        "stage220_hw_emulated_mc": _make(t0_shift=+0.005, chi2_scale=1.00, tail_frac=0.03, run_base=200200),
    }
    return data, mc_map


def _write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fieldnames = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------
# 5. CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 220 WP5 GPU 10D DCTR Timing Closure Audit (MLP + CUDA XGBoost)."
    )
    parser.add_argument("--data", default="", help="Unblinded CR-LowPz/CR-Prompt Data .root/.npz path, dir, or glob.")
    parser.add_argument("--mc-stage219", default="", help="Stage 219 baseline MC .root/.npz path, dir, or glob.")
    parser.add_argument("--mc-stage220", default="", help="Stage 220 Cholesky+tail MC .root/.npz path, dir, or glob.")
    parser.add_argument("--mc-stage220-hw", default="", help="Stage 220 HW-emulated MC .root/.npz path, dir, or glob.")
    parser.add_argument("--mc", action="append", default=[], help="Custom MC variant as label=path (repeatable).")
    parser.add_argument("--tree", default="dctr_tree", help="ROOT TTree name (default: dctr_tree).")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Output directory for JSON/TSV results.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="Compute device.")
    parser.add_argument("--folds", type=int, default=5, help="Number of CV folds (default: 5).")
    parser.add_argument("--epochs", type=int, default=30, help="MLP training epochs per fold (default: 30).")
    parser.add_argument("--batch-size", type=int, default=2048, help="MLP mini-batch size (default: 2048).")
    parser.add_argument("--lr", type=float, default=1e-3, help="MLP peak learning rate (default: 1e-3).")
    parser.add_argument("--xgb-estimators", type=int, default=300, help="XGBoost boosting rounds (default: 300).")
    parser.add_argument("--n-perm", type=int, default=5, help="Permutation repeats per feature per fold (default: 5).")
    parser.add_argument("--max-events", type=int, default=0, help="Optional max events per sample (0 = all).")
    parser.add_argument("--workers", type=int, default=1, help="CPU threads for XGBoost/data prep (default: 1 for lxplus safety; pass 4 on Condor).")
    parser.add_argument("--seed", type=int, default=20261204, help="Deterministic RNG seed.")
    parser.add_argument("--synthetic-smoke", action="store_true", help="Explicit opt-in synthetic dry smoke run.")
    args = parser.parse_args()

    if args.folds < 2:
        raise ValueError(f"--folds must be >= 2, got {args.folds}.")

    t_start = time.perf_counter()
    torch_dev, xgb_dev = resolve_devices(args.device)
    if torch_dev.type == "cpu":
        torch.set_num_threads(max(1, int(args.workers)))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gpu_name = torch.cuda.get_device_name(torch_dev) if torch_dev.type == "cuda" else "CPU"
    print(f"[audit_dctr_timing_closure_gpu] torch_device={torch_dev} ({gpu_name}), xgb_device={xgb_dev}", flush=True)

    pre_subsample_receipt: dict[str, Any] = {}
    if args.synthetic_smoke:
        data_dict, mc_variants = _generate_synthetic_smoke_datasets(seed=args.seed)
        data_src_label = "synthetic_smoke"
    else:
        if not args.data:
            raise ValueError("Missing --data input (or pass --synthetic-smoke for an explicit dry test).")
        data_dict = load_dataset(
            args.data,
            tree_name=args.tree,
            max_events=args.max_events,
            seed=args.seed,
            enforce_blinding_before_subsample=True,
            blinding_receipt_out=pre_subsample_receipt,
        )
        data_src_label = str(args.data)
        mc_specs: list[tuple[str, str]] = []
        if args.mc_stage219:
            mc_specs.append(("stage219_baseline_mc", args.mc_stage219))
        if args.mc_stage220:
            mc_specs.append(("stage220_cholesky_tail_mc", args.mc_stage220))
        if args.mc_stage220_hw:
            mc_specs.append(("stage220_hw_emulated_mc", args.mc_stage220_hw))
        for item in args.mc:
            if "=" not in item:
                raise ValueError(f"Expected --mc label=path, got {item!r}")
            lbl, path_s = item.split("=", 1)
            mc_specs.append((lbl.strip(), path_s.strip()))
        if not mc_specs:
            raise ValueError("Provide at least one MC dataset via --mc-stage219 / --mc-stage220 / --mc-stage220-hw / --mc.")
        mc_variants = {
            lbl: load_dataset(ps, tree_name=args.tree, max_events=args.max_events, seed=args.seed + 101 * (i + 1))
            for i, (lbl, ps) in enumerate(mc_specs)
        }

    # HARD BLINDING ASSERTION ON FINAL DATA ROWS BEFORE ANY TRAINING (preserving pre-subsample receipt!)
    post_receipt = enforce_data_blinding_guard(data_dict, data_src_label)
    if pre_subsample_receipt:
        blinding_receipt = {
            **pre_subsample_receipt,
            "n_data_rows_post_subsample": post_receipt["n_data_rows"],
            "max_data_pz_gev_post_subsample": post_receipt["max_data_pz_gev"],
        }
    else:
        blinding_receipt = {
            **post_receipt,
            "n_data_rows_post_subsample": post_receipt["n_data_rows"],
            "max_data_pz_gev_post_subsample": post_receipt["max_data_pz_gev"],
        }
    print(
        f"[Blinding Audit] PASS ({blinding_receipt['blinding_guard_version']}): "
        f"n_data_full={blinding_receipt['n_data_rows']:,} (used={blinding_receipt['n_data_rows_post_subsample']:,}), "
        f"max_pz={blinding_receipt['max_data_pz_gev']:.2f} GeV <= 90.0 GeV, "
        f"leaked={blinding_receipt['leaked']}",
        flush=True,
    )

    auc_rows: list[dict[str, Any]] = []
    feat_imp_rows: list[dict[str, Any]] = []
    weight_rows: list[dict[str, Any]] = []
    results_nested: dict[str, dict[str, Any]] = {}

    feature_sets = [
        ("full_10d", DCTR_FEATURES),
        ("timing_only_6d", TIMING_ONLY_FEATURES),
    ]

    for v_idx, (v_name, mc_dict) in enumerate(mc_variants.items()):
        results_nested[v_name] = {}
        for fs_idx, (fs_name, fs_cols) in enumerate(feature_sets):
            print(f"[DCTR] Evaluating variant={v_name}, feature_set={fs_name} ({len(fs_cols)}D)...", flush=True)
            res = evaluate_variant_dctr(
                v_name,
                data_dict,
                mc_dict,
                fs_cols,
                feature_set_name=fs_name,
                torch_device=torch_dev,
                xgb_device=xgb_dev,
                n_splits=args.folds,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                xgb_estimators=args.xgb_estimators,
                n_perm=args.n_perm,
                n_jobs=args.workers,
                seed=args.seed + v_idx * 1000 + fs_idx * 100,
            )
            results_nested[v_name][fs_name] = res
            feat_imp_rows.extend(res["feature_importance"])

            auc_rows.append({
                "variant": v_name,
                "feature_set": fs_name,
                "n_features": len(fs_cols),
                "n_data": res["n_data"],
                "n_mc": res["n_mc"],
                "mlp_oof_auc": res["mlp"]["oof_roc_auc"],
                "mlp_fold_mean": res["mlp"]["fold_roc_auc_mean"],
                "mlp_fold_std": res["mlp"]["fold_roc_auc_std"],
                "mlp_wall_s": res["mlp"]["train_eval_wall_s"],
                "xgb_oof_auc": res["xgb"]["oof_roc_auc"],
                "xgb_fold_mean": res["xgb"]["fold_roc_auc_mean"],
                "xgb_fold_std": res["xgb"]["fold_roc_auc_std"],
                "xgb_wall_s": res["xgb"]["train_eval_wall_s"],
                "peak_vram_mb": res["peak_vram_mb"],
            })
            for model_lbl in ("mlp", "xgb"):
                dw = res[model_lbl]["dctr_weights"]
                weight_rows.append({
                    "variant": v_name,
                    "feature_set": fs_name,
                    "model": model_lbl,
                    **dw,
                })
            print(
                f"  -> {v_name} [{fs_name}]: MLP AUC={res['mlp']['oof_roc_auc']:.4f} "
                f"(ESS_frac={res['mlp']['dctr_weights']['ess_frac_vs_n']:.3f}, {res['mlp']['train_eval_wall_s']:.2f}s) | "
                f"XGB AUC={res['xgb']['oof_roc_auc']:.4f} "
                f"(ESS_frac={res['xgb']['dctr_weights']['ess_frac_vs_n']:.3f}, {res['xgb']['train_eval_wall_s']:.2f}s)",
                flush=True,
            )

    total_wall_s = time.perf_counter() - t_start
    summary = {
        "torch_device": str(torch_dev),
        "xgb_device": xgb_dev,
        "gpu_name": gpu_name,
        "torch_version": str(torch.__version__),
        "xgboost_version": str(xgb.__version__),
        "total_wall_s": round(total_wall_s, 3),
        "blinding_audit": blinding_receipt,
        "variants": results_nested,
    }
    _write_tsv(out_dir / "dctr_closure_auc.tsv", auc_rows)
    _write_tsv(out_dir / "dctr_feature_importance.tsv", feat_imp_rows)
    _write_tsv(out_dir / "dctr_weight_quantiles.tsv", weight_rows)
    (out_dir / "dctr_closure_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[audit_dctr_timing_closure_gpu] Done in {total_wall_s:.2f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
