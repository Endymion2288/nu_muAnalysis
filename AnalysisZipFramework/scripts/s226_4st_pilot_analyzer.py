#!/usr/bin/env python3
"""
s226_4st_pilot_analyzer.py — Stage 226 WP4 Matched-Event 4-Station Geometry Rotation
(`exp_stage16_kf_merge_fix`) vs 3-Station (`WithoutIFT`) Analyzer, `Hybrid-43ST` Suite,
Contract-4 Transfer Tensor Exporter & Full Run-3 30/35-Bin `MultiCatXsecEngineV2` Projector.

Strict Invariants (Stage 226 Blueprint §1, §2.4.4, §2.4.5, Contracts 1/3/4, Checklist A-WP4):
  1. Single-CPU-core discipline (`OMP/OPENBLAS/MKL/NUMEXPR/VECLIB/NUMBA = 1`) set BEFORE
     importing NumPy / SciPy / Matplotlib / ROOT.
  2. MC-Only Blinding Lock: hard-asserts every run in `s226_4st_pilot_merged.root` is in
     the 6 GENIE (`200082/83/89/93/94/100`) + 3 FLUKA (`210012/13/16`) pilot runs and
     asserts `schema_version == 22601` & `blinding_leaked_data == 0` on the SoA cache.
  3. Exact Stage 16 unified analytic Gluckstern curvature uncertainties (`3.813e-16` closure),
     Gauss-Markov `Z_IFT`, `dchi2_ift` shower-splash guard, seamless Rotated 3ST fallback
     (`+0.19 GeV` Pb dE/dx), decoupled `r_max_S123` vs `r_IFT_true < 117 mm`, curvature
     significance guard `S_q = |q/p| / sigma >= 2.0`, `nClusters0` stratification, and
     `B_nu_nf` `z_mm` vertex veto.
  4. Explicit unit-sanity check on matched `(run, eventID)` (`median(|p_3st_s16/p_vault - 1|) < 0.10`).
  5. Exports all 10 deliverables in `workbook/stage226_study/georot_4st_pilot/` including
     Contract-4 `transfer_tensors_4st.json` and 4 300-dpi PNGs using `\mathrm{}` only.
"""

from __future__ import annotations

import os

# Enforce strict 1-CPU-core discipline BEFORE importing NumPy / SciPy / Matplotlib / ROOT!
for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_env_k] = "1"

import argparse
import inspect
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import beta as scipy_beta

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# ---------------------------------------------------------------------------
# 1. Locked Constants, Binning, and Exact Stage 16 Gluckstern Functions
# ---------------------------------------------------------------------------

SCHEMA_VERSION_S226 = 22601
DEFAULT_PILOT_ROOT = Path("/tmp/xcheng_s226_cache/s226_4st_pilot_merged.root")
DEFAULT_PILOT_AUDIT = Path("/tmp/xcheng_s226_cache/s226_4st_pilot_merge_audit.json")
DEFAULT_SOA_DIR = Path("/tmp/xcheng_s226_cache")
DEFAULT_HARDWARE_TOMO_JSON = REPO_DIR / "workbook/stage226_study/hardware_tomo/summary.json"
DEFAULT_BKG_SUMMARY_JSON = REPO_DIR / "workbook/stage226_study/bkg_and_engine/summary.json"
DEFAULT_OUT_DIR = REPO_DIR / "workbook/stage226_study/georot_4st_pilot"

ALLOWED_GENIE_RUNS: frozenset[int] = frozenset({200082, 200083, 200089, 200093, 200094, 200100})
ALLOWED_FLUKA_RUNS: frozenset[int] = frozenset({210012, 210013, 210016})
ALLOWED_MC_RUNS: frozenset[int] = ALLOWED_GENIE_RUNS | ALLOWED_FLUKA_RUNS

TIER_NAMES: tuple[str, ...] = (
    "T0_master_3st",
    "T1_s16_rot_3st",
    "T2_s16_rot_4st_naive",
    "T3_hybrid_43st",
)

TIER_LABELS: dict[str, str] = {
    "T0_master_3st": "T0: Official Master 3ST (Vault)",
    "T1_s16_rot_3st": "T1: S16 Rotated 3ST",
    "T2_s16_rot_4st_naive": "T2: S16 Rotated 4ST (Naive)",
    "T3_hybrid_43st": "T3: Hybrid-43ST + 6 Cuts",
}

# Exact physical constants from Blueprint §2.4.4 & Stage 16
PB_DEDX_GEV = 0.19
EXTRAP_SENTINEL_ABS = 1.0e5
W_TGT_V1 = 0.474
W_TGT_VN = 0.526
CANONICAL_LOS_SIGN_MM = -12.0

# Exact 30-bin (5 y x 6 q/E) and 35-bin (5 y x 7 q/E) edges
Y_EDGES = np.array([8.5, 9.0, 9.25, 9.5, 10.0, 99.0], dtype=np.float64)
QOP_EDGES_6 = np.array(
    [-1.0 / 100.0, -1.0 / 300.0, -1.0 / 600.0, -1.0 / 1000.0, +1.0 / 1000.0, +1.0 / 300.0, +1.0 / 100.0],
    dtype=np.float64,
)
# 7 q/E bins: 0: numu [100,300), 1: numu [300,600), 2: numu [600,1000),
#             3: numu >=1000 (3-), 4: numubar >=1000 (3+),
#             5: numubar [300,1000), 6: numubar [100,300)
QOP_EDGES_7 = np.array(
    [-1.0 / 100.0, -1.0 / 300.0, -1.0 / 600.0, -1.0 / 1000.0, 0.0, +1.0 / 1000.0, +1.0 / 300.0, +1.0 / 100.0],
    dtype=np.float64,
)
QOP7_NAMES: tuple[str, ...] = (
    "numu_100_300",
    "numu_300_600",
    "numu_600_1000",
    "numu_gt1000",
    "numubar_gt1000",
    "numubar_300_1000",
    "numubar_100_300",
)

# Truth energy slices for matched metrics
ENERGY_SLICES: tuple[tuple[str, float, float], ...] = (
    ("100_300", 100.0, 300.0),
    ("300_600", 300.0, 600.0),
    ("600_1000", 600.0, 1000.0),
    ("1000_2000", 1000.0, 2000.0),
    ("ge_2000", 2000.0, 1.0e9),
    ("ge_1000", 1000.0, 1.0e9),
    ("all_ge100", 100.0, 1.0e9),
)

NCLUSTERS0_STRATA: tuple[tuple[str, int, int], ...] = (
    ("all", -999, 10**9),
    ("le_12", 0, 12),
    ("13_30", 13, 30),
    ("gt_30", 31, 10**9),
)


def gluckstern_sigma_qop_3st(p_gev: np.ndarray | float) -> np.ndarray:
    """Exact Stage 16 unified 3-station analytic Gluckstern curvature uncertainty (GeV^-1)."""
    p = np.clip(np.asarray(p_gev, dtype=np.float64), 25.0, 1.0e4)
    return np.sqrt((1.1480e-4 * p) ** 2 + (0.011244) ** 2) / p


def gluckstern_sigma_qop_4st(p_gev: np.ndarray | float) -> np.ndarray:
    """Exact Stage 16 unified 4-station analytic Gluckstern curvature uncertainty (GeV^-1)."""
    p = np.clip(np.asarray(p_gev, dtype=np.float64), 25.0, 1.0e4)
    p2 = p * p
    num = 9.8868e-10 * (p2 * p2) + 3.7346e-4 * p2 + 3.3754
    return np.sqrt(num / (p2 + 30771.6)) / p


def gluckstern_rel_3st(p_gev: np.ndarray | float) -> np.ndarray:
    """Relative 3-station Gluckstern resolution delta_3st(p) = p * sigma_3st(q/p)."""
    p = np.clip(np.asarray(p_gev, dtype=np.float64), 25.0, 1.0e4)
    return np.sqrt((1.1480e-4 * p) ** 2 + (0.011244) ** 2)


def gluckstern_rel_4st(p_gev: np.ndarray | float) -> np.ndarray:
    """Relative 4-station Gluckstern resolution delta_4st(p) = p * sigma_4st(q/p)."""
    p = np.clip(np.asarray(p_gev, dtype=np.float64), 25.0, 1.0e4)
    p2 = p * p
    return np.sqrt((9.8868e-10 * (p2 * p2) + 3.7346e-4 * p2 + 3.3754) / (p2 + 30771.6))


def iqr68(arr: np.ndarray) -> float:
    """Robust 68% half-interquantile width (q84.13 - q15.87) / 2."""
    x = np.asarray(arr, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size < 4:
        return float("nan")
    q16, q84 = np.percentile(x, [15.865525, 84.134475])
    return float(0.5 * (q84 - q16))


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.3173105) -> tuple[float, float, float]:
    """Exact Clopper-Pearson binomial rate and 68% CI (default alpha=1-0.6826895)."""
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    p = float(k) / float(n)
    lo = 0.0 if k <= 0 else float(scipy_beta.ppf(0.5 * alpha, k, n - k + 1))
    hi = 1.0 if k >= n else float(scipy_beta.ppf(1.0 - 0.5 * alpha, k + 1, n - k))
    return p, lo, hi


def _safe_float(val: Any, default: float = float("nan")) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def _sanitize_extrap(arr: np.ndarray) -> np.ndarray:
    """Convert NtupleDumperAlg 999999.0 extrapolation failure sentinel (abs >= 1e5) to NaN."""
    a = np.asarray(arr, dtype=np.float64)
    return np.where(np.isfinite(a) & (np.abs(a) < EXTRAP_SENTINEL_ABS), a, np.nan)


def _req_col(
    mapping: Mapping[str, np.ndarray],
    candidates: Sequence[str],
    *,
    dtype: Any = np.float64,
    sanitize_extrap: bool = False,
) -> np.ndarray:
    """Require one of `candidates` to exist in `mapping` (NEVER silently fill NaN!)."""
    for k in candidates:
        if k in mapping:
            arr = np.asarray(mapping[k], dtype=dtype)
            return _sanitize_extrap(arr) if sanitize_extrap else arr
    raise KeyError(f"Missing required SoA column; tried {list(candidates)}")


# ---------------------------------------------------------------------------
# 2. Loaders (Pilot ROOT + Contract-1 SoA Cache) & Exact (run, eventID) Join
# ---------------------------------------------------------------------------

PILOT_BRANCHES: tuple[str, ...] = (
    "run",
    "eventID",
    "source_entry",
    "is_fluka",
    "nClusters0",
    "nClusters1",
    "nClusters2",
    "nClusters3",
    "longTracks_3st",
    "longTracks_4st",
    "valid_3st",
    "charge_3st",
    "nLayers_3st",
    "isForward_3st",
    "nHitsSt0_3st",
    "inSt0_3st",
    "inSt1_3st",
    "inSt2_3st",
    "inSt3_3st",
    "p0_gev_3st",
    "px0_gev_3st",
    "py0_gev_3st",
    "pz0_gev_3st",
    "x0_mm_3st",
    "y0_mm_3st",
    "z0_mm_3st",
    "nDoF_3st",
    "chi2_3st",
    "r_max_mm_3st",
    "z_atMaxR_mm_3st",
    "x_vn_mm_3st",
    "y_vn_mm_3st",
    "x_v1_mm_3st",
    "y_v1_mm_3st",
    "x_v2_mm_3st",
    "y_v2_mm_3st",
    "x_trig_mm_3st",
    "y_trig_mm_3st",
    "valid_4st",
    "charge_4st",
    "nLayers_4st",
    "isForward_4st",
    "nHitsSt0_4st",
    "inSt0_4st",
    "inSt1_4st",
    "inSt2_4st",
    "inSt3_4st",
    "p0_gev_4st",
    "px0_gev_4st",
    "py0_gev_4st",
    "pz0_gev_4st",
    "x0_mm_4st",
    "y0_mm_4st",
    "z0_mm_4st",
    "nDoF_4st",
    "chi2_4st",
    "r_max_mm_4st",
    "z_atMaxR_mm_4st",
    "x_vn_mm_4st",
    "y_vn_mm_4st",
    "x_v1_mm_4st",
    "y_v1_mm_4st",
    "x_v2_mm_4st",
    "y_v2_mm_4st",
    "x_trig_mm_4st",
    "y_trig_mm_4st",
)


def load_pilot_merged_root(pilot_root: Path) -> dict[str, np.ndarray]:
    """Load `s226_4st_pilot` TTree single-threaded and enforce MC-Only Blinding Lock."""
    if not pilot_root.is_file():
        raise FileNotFoundError(f"Missing merged WP4 pilot ROOT file: {pilot_root}")

    data: dict[str, np.ndarray] = {}
    loaded_via = ""
    try:
        import uproot

        with uproot.open(str(pilot_root)) as f:
            tree = f["s226_4st_pilot"]
            avail = set(tree.keys())
            missing = [b for b in PILOT_BRANCHES if b not in avail]
            if missing:
                raise RuntimeError(f"Missing required branches in s226_4st_pilot: {missing}")
            arrs = tree.arrays(list(PILOT_BRANCHES), library="np")
            for b in PILOT_BRANCHES:
                data[b] = np.asarray(arrs[b])
            loaded_via = "uproot"
    except ImportError:
        import ROOT

        rdf = ROOT.RDataFrame("s226_4st_pilot", str(pilot_root))
        npy = rdf.AsNumpy(list(PILOT_BRANCHES))
        for b in PILOT_BRANCHES:
            data[b] = np.asarray(npy[b])
        loaded_via = "pyroot_rdf_1core"

    # Hard MC-Only Blinding Lock
    runs = np.asarray(data["run"], dtype=np.int64)
    if runs.size == 0:
        raise RuntimeError(f"Empty s226_4st_pilot tree in {pilot_root}")
    uniq_runs = set(int(r) for r in np.unique(runs).tolist())
    bad_runs = uniq_runs - ALLOWED_MC_RUNS
    if bad_runs:
        raise RuntimeError(
            f"BLINDING VIOLATION: unauthorized / non-MC run IDs in WP4 pilot ROOT: {sorted(bad_runs)}"
        )

    is_fluka = np.asarray(data["is_fluka"], dtype=np.int8)
    genie_runs_seen = set(int(r) for r in np.unique(runs[is_fluka == 0]).tolist())
    fluka_runs_seen = set(int(r) for r in np.unique(runs[is_fluka == 1]).tolist())
    if not genie_runs_seen.issubset(ALLOWED_GENIE_RUNS):
        raise RuntimeError(f"BLINDING VIOLATION: unexpected GENIE runs {sorted(genie_runs_seen)}")
    if not fluka_runs_seen.issubset(ALLOWED_FLUKA_RUNS):
        raise RuntimeError(f"BLINDING VIOLATION: unexpected FLUKA runs {sorted(fluka_runs_seen)}")

    print(
        f"[load_pilot] Loaded {runs.size} rows via {loaded_via} "
        f"(genie_runs={sorted(genie_runs_seen)}, fluka_runs={sorted(fluka_runs_seen)})"
    )
    return data


def load_s226_soa_cache(soa_dir: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Load Contract-1 `schema_version == 22601` SoA cache with fail-closed blinding assertions."""
    try:
        import s226_xsec_engine as s226_xe

        if hasattr(s226_xe, "load_soa_cache_v2"):
            soa_data, soa_fluka, soa_genie, meta = s226_xe.load_soa_cache_v2(soa_dir)
            sv = int(meta.get("schema_version", -1))
            if sv != SCHEMA_VERSION_S226:
                raise RuntimeError(f"SoA schema_version={sv} != {SCHEMA_VERSION_S226}")
            if int(meta.get("blinding_leaked_data", 1)) != 0:
                raise RuntimeError("BLINDING VIOLATION: meta.blinding_leaked_data != 0")
            return soa_data, soa_fluka, soa_genie, meta
    except ImportError:
        pass

    manifest_path = soa_dir / "s226_soa_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing Contract-1 SoA manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sv = int(manifest.get("schema_version", -1))
    if sv != SCHEMA_VERSION_S226:
        raise RuntimeError(f"SoA manifest schema_version={sv} != {SCHEMA_VERSION_S226}")
    if int(manifest.get("blinding_leaked_data", 1)) != 0:
        raise RuntimeError("BLINDING VIOLATION: SoA manifest blinding_leaked_data != 0")

    def _mmap_sample(name: str) -> dict[str, np.ndarray]:
        sinfo = manifest["samples"][name]
        bin_path = soa_dir / sinfo.get("bin_file", sinfo.get("file", f"s226_soa_{name}.bin"))
        n_rows = int(sinfo["n_rows"])
        cols: dict[str, np.ndarray] = {}
        cols_spec = sinfo["columns"]
        if isinstance(cols_spec, dict):
            items = cols_spec.items()
        else:
            items = [(c["name"], c) for c in cols_spec]
        for cname, cmeta in items:
            dtype = np.dtype(cmeta["dtype"])
            offset = int(cmeta["offset"])
            cols[cname] = np.memmap(bin_path, dtype=dtype, mode="r", offset=offset, shape=(n_rows,))
        return cols

    soa_data = _mmap_sample("data")
    soa_fluka = _mmap_sample("fluka")
    soa_genie = _mmap_sample("genie")
    return soa_data, soa_fluka, soa_genie, manifest


def _composite_key(run: np.ndarray, event_id: np.ndarray) -> np.ndarray:
    r = np.asarray(run, dtype=np.int64)
    ev = np.asarray(event_id, dtype=np.int64)
    if np.any(ev < 0) or np.any(ev >= (1 << 40)):
        raise RuntimeError("eventID out of [0, 2^40) composite key range")
    return (r << np.int64(40)) | ev


def join_pilot_with_soa(
    pilot: Mapping[str, np.ndarray],
    soa_genie: Mapping[str, np.ndarray],
    soa_fluka: Mapping[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """
    Exact event-by-event join on (run, eventID) between WP4 pilot ROOT and Contract-1 SoA
    `s226_soa_{genie,fluka}.bin`, plus mandatory MeV->GeV unit verification (`< 10%` median error).
    """
    is_fluka = np.asarray(pilot["is_fluka"], dtype=np.int8)
    m_g = is_fluka == 0
    m_f = is_fluka == 1

    def _join_one(
        pilot_mask: np.ndarray,
        soa: Mapping[str, np.ndarray],
        label: str,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        p_idx_all = np.flatnonzero(pilot_mask)
        n_pilot = int(p_idx_all.size)
        if n_pilot == 0:
            return {}, {
                "pilot_total": 0,
                "vault_matched": 0,
                "match_fraction": 0.0,
                "pilot_lt3_pos": 0,
                "vault_matched_lt3_pos": 0,
                "match_fraction_lt3_pos": 0.0,
                "duplicate_pilot_keys": 0,
            }

        p_runs = np.asarray(pilot["run"][p_idx_all], dtype=np.int64)
        p_eids = np.asarray(pilot["eventID"][p_idx_all], dtype=np.int64)
        p_keys = _composite_key(p_runs, p_eids)

        # Deduplicate pilot keys if any overlap existed across chunks
        uniq_p_keys, first_p_pos = np.unique(p_keys, return_index=True)
        n_dup_pilot = int(p_keys.size - uniq_p_keys.size)
        if n_dup_pilot > 0:
            p_idx_all = p_idx_all[first_p_pos]
            p_runs = p_runs[first_p_pos]
            p_eids = p_eids[first_p_pos]
            p_keys = uniq_p_keys

        # Restrict SoA scan to exact pilot runs for fast O(N log N) join
        pilot_run_set = np.unique(p_runs)
        s_runs = np.asarray(soa["run"], dtype=np.int64)
        in_pilot_runs = np.isin(s_runs, pilot_run_set)
        s_sub_idx = np.flatnonzero(in_pilot_runs)
        s_keys = _composite_key(s_runs[s_sub_idx], np.asarray(soa["eventID"][s_sub_idx], dtype=np.int64))

        order = np.argsort(s_keys)
        s_keys_sorted = s_keys[order]
        s_sub_sorted = s_sub_idx[order]

        pos = np.searchsorted(s_keys_sorted, p_keys)
        in_bounds = pos < s_keys_sorted.size
        pos_safe = np.where(in_bounds, pos, 0)
        hit = in_bounds & (s_keys_sorted[pos_safe] == p_keys)

        matched_p_idx = p_idx_all[hit]
        matched_s_idx = s_sub_sorted[pos_safe[hit]]

        # Sanity: verify exact (run, eventID) equality on every matched row
        if matched_p_idx.size > 0:
            assert np.array_equal(
                np.asarray(pilot["run"][matched_p_idx], dtype=np.int64),
                np.asarray(soa["run"][matched_s_idx], dtype=np.int64),
            )
            assert np.array_equal(
                np.asarray(pilot["eventID"][matched_p_idx], dtype=np.int64),
                np.asarray(soa["eventID"][matched_s_idx], dtype=np.int64),
            )

        out: dict[str, np.ndarray] = {}
        for k, arr in pilot.items():
            out[f"p_{k}"] = np.asarray(arr[matched_p_idx])
        for k, arr in soa.items():
            out[f"v_{k}"] = np.asarray(arr[matched_s_idx])

        lt3_mask = np.asarray(pilot["longTracks_3st"][p_idx_all], dtype=np.int32) > 0
        n_lt3 = int(np.sum(lt3_mask))
        n_lt3_hit = int(np.sum(hit & lt3_mask))

        # Per-run match diagnostics
        per_run_match: dict[str, dict[str, Any]] = {}
        for r in pilot_run_set.tolist():
            rm = p_runs == int(r)
            n_r = int(np.sum(rm))
            n_rh = int(np.sum(rm & hit))
            per_run_match[str(int(r))] = {
                "pilot": n_r,
                "matched": n_rh,
                "match_fraction": float(n_rh / n_r) if n_r > 0 else 0.0,
            }

        stats = {
            "sample": label,
            "pilot_total": int(p_idx_all.size),
            "vault_matched": int(matched_p_idx.size),
            "match_fraction": float(matched_p_idx.size / p_idx_all.size) if p_idx_all.size > 0 else 0.0,
            "pilot_lt3_pos": n_lt3,
            "vault_matched_lt3_pos": n_lt3_hit,
            "match_fraction_lt3_pos": float(n_lt3_hit / n_lt3) if n_lt3 > 0 else 0.0,
            "duplicate_pilot_keys": n_dup_pilot,
            "per_run": per_run_match,
        }
        return out, stats

    def _join_fluka_bucketed(
        pilot_mask: np.ndarray,
        soa: Mapping[str, np.ndarray],
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """
        FLUKA x50 oversampled samples (210012/210016, plus 210013) reuse eventIDs across
        multiple physical muons. Do NOT deduplicate pilot rows on (run, eventID): match
        1-to-1 within each (run, eventID) Vault bucket by nearest (x_vn, y_vn, p0, charge).
        """
        p_idx_all = np.flatnonzero(pilot_mask)
        n_pilot = int(p_idx_all.size)
        if n_pilot == 0:
            return {}, {
                "sample": "fluka",
                "pilot_total": 0,
                "vault_matched": 0,
                "match_fraction": 0.0,
                "pilot_lt3_pos": 0,
                "vault_matched_lt3_pos": 0,
                "match_fraction_lt3_pos": 0.0,
                "join_mode": "bucket_nearest_track_1to1",
                "per_run": {},
            }

        p_runs = np.asarray(pilot["run"][p_idx_all], dtype=np.int64)
        p_eids = np.asarray(pilot["eventID"][p_idx_all], dtype=np.int64)
        p_keys = _composite_key(p_runs, p_eids)

        pilot_run_set = np.unique(p_runs)
        s_runs = np.asarray(soa["run"], dtype=np.int64)
        s_sub_idx = np.flatnonzero(np.isin(s_runs, pilot_run_set))
        s_keys = _composite_key(s_runs[s_sub_idx], np.asarray(soa["eventID"][s_sub_idx], dtype=np.int64))
        order = np.argsort(s_keys, kind="mergesort")
        s_keys_sorted = s_keys[order]
        s_sub_sorted = s_sub_idx[order]

        # Pre-load FLUKA matching coordinates on pilot & Vault slice
        v_xvn_all = _req_col(soa, ("trk_x_vn", "x_vn", "x_vn_mm"), sanitize_extrap=True)
        v_yvn_all = _req_col(soa, ("trk_y_vn", "y_vn", "y_vn_mm"), sanitize_extrap=True)
        v_p0_all = np.asarray(soa["lead_p0_gev"], dtype=np.float64)
        v_q_all = np.asarray(soa["lead_q"], dtype=np.float64)

        p_v3 = np.asarray(pilot["valid_3st"][p_idx_all], dtype=np.int32) == 1
        p_xvn = np.where(
            p_v3,
            _sanitize_extrap(pilot["x_vn_mm_3st"][p_idx_all]),
            _sanitize_extrap(pilot["x_vn_mm_4st"][p_idx_all]),
        )
        p_yvn = np.where(
            p_v3,
            _sanitize_extrap(pilot["y_vn_mm_3st"][p_idx_all]),
            _sanitize_extrap(pilot["y_vn_mm_4st"][p_idx_all]),
        )
        p_p0 = np.where(
            p_v3,
            np.asarray(pilot["p0_gev_3st"][p_idx_all], dtype=np.float64),
            np.asarray(pilot["p0_gev_4st"][p_idx_all], dtype=np.float64),
        )
        p_q = np.where(
            p_v3,
            np.asarray(pilot["charge_3st"][p_idx_all], dtype=np.int32),
            np.asarray(pilot["charge_4st"][p_idx_all], dtype=np.int32),
        )

        # Match within each (run, eventID) bucket greedily by smallest distance (1-to-1)
        left_all = np.searchsorted(s_keys_sorted, p_keys, side="left")
        right_all = np.searchsorted(s_keys_sorted, p_keys, side="right")

        # Group pilot indices by composite key so greedy matching inside each bucket is globally optimal
        bucket_to_p: dict[int, list[int]] = {}
        for local_i in range(n_pilot):
            if right_all[local_i] > left_all[local_i]:
                bucket_to_p.setdefault(int(p_keys[local_i]), []).append(local_i)

        matched_p_list: list[int] = []
        matched_s_list: list[int] = []
        hit = np.zeros(n_pilot, dtype=bool)

        for _key, p_locals in bucket_to_p.items():
            lo = int(left_all[p_locals[0]])
            hi = int(right_all[p_locals[0]])
            cand_s = s_sub_sorted[lo:hi]
            # Build all valid (cost, local_i, s_idx) pairs within tolerance
            edges: list[tuple[float, int, int]] = []
            for li in p_locals:
                px = float(p_xvn[li])
                py = float(p_yvn[li])
                pp = float(p_p0[li])
                pq = int(p_q[li])
                if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pp) and pp > 0.0):
                    continue
                for s_i in cand_s.tolist():
                    vx = float(v_xvn_all[s_i])
                    vy = float(v_yvn_all[s_i])
                    vp = float(v_p0_all[s_i])
                    vq_raw = float(v_q_all[s_i])
                    if not (math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vp) and vp > 0.0):
                        continue
                    dx = abs(px - vx)
                    dy = abs(py - vy)
                    rel_p = abs(pp / vp - 1.0)
                    if dx >= 20.0 or dy >= 20.0 or rel_p >= 0.25:
                        continue
                    q_pen = 0.0
                    if abs(pq) == 1 and math.isfinite(vq_raw) and abs(round(vq_raw)) == 1:
                        if pq != int(round(vq_raw)):
                            q_pen = 100.0
                    cost = (dx / 5.0) ** 2 + (dy / 5.0) ** 2 + (5.0 * rel_p) ** 2 + q_pen
                    edges.append((cost, li, s_i))
            edges.sort(key=lambda t: t[0])
            used_p: set[int] = set()
            used_s: set[int] = set()
            for _cost, li, s_i in edges:
                if li in used_p or s_i in used_s:
                    continue
                used_p.add(li)
                used_s.add(s_i)
                hit[li] = True
                matched_p_list.append(int(p_idx_all[li]))
                matched_s_list.append(int(s_i))

        matched_p_idx = np.asarray(matched_p_list, dtype=np.int64)
        matched_s_idx = np.asarray(matched_s_list, dtype=np.int64)
        if matched_p_idx.size > 0:
            assert np.array_equal(
                np.asarray(pilot["run"][matched_p_idx], dtype=np.int64),
                np.asarray(soa["run"][matched_s_idx], dtype=np.int64),
            )
            assert np.array_equal(
                np.asarray(pilot["eventID"][matched_p_idx], dtype=np.int64),
                np.asarray(soa["eventID"][matched_s_idx], dtype=np.int64),
            )

        out: dict[str, np.ndarray] = {}
        for k, arr in pilot.items():
            out[f"p_{k}"] = np.asarray(arr[matched_p_idx])
        for k, arr in soa.items():
            out[f"v_{k}"] = np.asarray(arr[matched_s_idx])

        lt3_mask = np.asarray(pilot["longTracks_3st"][p_idx_all], dtype=np.int32) > 0
        n_lt3 = int(np.sum(lt3_mask))
        n_lt3_hit = int(np.sum(hit & lt3_mask))
        per_run_match: dict[str, dict[str, Any]] = {}
        for r in pilot_run_set.tolist():
            rm = p_runs == int(r)
            n_r = int(np.sum(rm))
            n_rh = int(np.sum(rm & hit))
            per_run_match[str(int(r))] = {
                "pilot": n_r,
                "matched": n_rh,
                "match_fraction": float(n_rh / n_r) if n_r > 0 else 0.0,
            }

        stats = {
            "sample": "fluka",
            "pilot_total": n_pilot,
            "vault_matched": int(matched_p_idx.size),
            "match_fraction": float(matched_p_idx.size / n_pilot) if n_pilot > 0 else 0.0,
            "pilot_lt3_pos": n_lt3,
            "vault_matched_lt3_pos": n_lt3_hit,
            "match_fraction_lt3_pos": float(n_lt3_hit / n_lt3) if n_lt3 > 0 else 0.0,
            "join_mode": "bucket_nearest_track_1to1",
            "per_run": per_run_match,
        }
        return out, stats

    matched_g, stats_g = _join_one(m_g, soa_genie, "genie")
    matched_f, stats_f = _join_fluka_bucketed(m_f, soa_fluka)

    # Mandatory MeV->GeV unit verification on matched GENIE (Checklist A-WP4)
    unit_check: dict[str, Any] = {
        "n_pairs": 0,
        "median_abs_rel_p3st_vs_vault": float("nan"),
        "median_ratio_p3st_over_vault": float("nan"),
        "passed_lt_10pct": False,
    }
    if matched_g and "p_p0_gev_3st" in matched_g and "v_lead_p0_gev" in matched_g:
        p3 = np.asarray(matched_g["p_p0_gev_3st"], dtype=np.float64)
        pv = np.asarray(matched_g["v_lead_p0_gev"], dtype=np.float64)
        v3 = np.asarray(matched_g["p_valid_3st"], dtype=np.int32) == 1
        ok = v3 & np.isfinite(p3) & np.isfinite(pv) & (p3 > 10.0) & (pv > 10.0)
        if int(np.sum(ok)) > 0:
            ratio = p3[ok] / pv[ok]
            med_abs_rel = float(np.median(np.abs(ratio - 1.0)))
            med_ratio = float(np.median(ratio))
            unit_check = {
                "n_pairs": int(np.sum(ok)),
                "median_abs_rel_p3st_vs_vault": med_abs_rel,
                "median_ratio_p3st_over_vault": med_ratio,
                "passed_lt_10pct": bool(med_abs_rel < 0.10),
            }
            if med_abs_rel >= 0.10:
                raise RuntimeError(
                    f"UNIT SANITY FAILURE (MeV->GeV check): median |p_3st_s16 / p_vault - 1| = "
                    f"{med_abs_rel:.4f} >= 0.10 (median ratio = {med_ratio:.4f})"
                )

    join_summary = {
        "genie_pilot_total": stats_g["pilot_total"],
        "genie_vault_matched": stats_g["vault_matched"],
        "match_fraction": stats_g["match_fraction"],
        "fluka_pilot_total": stats_f["pilot_total"],
        "fluka_vault_matched": stats_f["vault_matched"],
        "fluka_match_fraction": stats_f["match_fraction"],
        "genie_details": stats_g,
        "fluka_details": stats_f,
        "unit_check_mev_to_gev": unit_check,
    }
    print(
        f"[join] GENIE matched={stats_g['vault_matched']}/{stats_g['pilot_total']} "
        f"({100.0 * stats_g['match_fraction']:.2f}%), "
        f"FLUKA matched={stats_f['vault_matched']}/{stats_f['pilot_total']} "
        f"({100.0 * stats_f['match_fraction']:.2f}%), "
        f"unit_check med|p3/pv-1|={unit_check['median_abs_rel_p3st_vs_vault']:.4f}"
    )
    return matched_g, matched_f, join_summary


# ---------------------------------------------------------------------------
# 3. Exact Tier Reconstruction, `Hybrid-43ST` 6-Cut Suite & `B_nu_nf` z-Veto
# ---------------------------------------------------------------------------

def _compute_rapidity_and_bins(
    x_vn: np.ndarray,
    y_vn: np.ndarray,
    x_v1: np.ndarray,
    y_v1: np.ndarray,
    p0_gev: np.ndarray,
    charge: np.ndarray,
    runs: np.ndarray,
    crossing_angle: np.ndarray,
    los_sign: float = CANONICAL_LOS_SIGN_MM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact PRD rapidity y_mu, q/E_est, 30-bin index, 35-bin index, and 7-bin q/E index."""
    x_avg = 0.5 * (x_vn + x_v1)
    y_avg = 0.5 * (y_vn + y_v1)
    ca = np.where(
        np.abs(crossing_angle) > 1.0,
        crossing_angle,
        np.where((runs <= 200090) | ((runs >= 200104) & (runs <= 200115)), -160.0, 150.0),
    )
    y_los = 480000.0 * np.tan(ca * 1e-6) + float(los_sign)
    r_rel = np.hypot(x_avg, y_avg - y_los)
    theta = np.arctan2(np.maximum(r_rel, 1e-6), 480000.0)
    y_mu = -np.log(np.tan(0.5 * theta))

    e_est = p0_gev / 0.8
    q_f = charge.astype(np.float64)
    qop_est = np.where((np.abs(q_f) == 1.0) & np.isfinite(e_est) & (e_est > 0.0), q_f / e_est, np.nan)

    iy = np.digitize(y_mu, Y_EDGES) - 1
    ie6 = np.digitize(qop_est, QOP_EDGES_6) - 1
    ie7 = np.digitize(qop_est, QOP_EDGES_7) - 1
    ok_y = (iy >= 0) & (iy < 5) & np.isfinite(y_mu)
    ok6 = ok_y & (ie6 >= 0) & (ie6 < 6) & np.isfinite(qop_est)
    ok7 = ok_y & (ie7 >= 0) & (ie7 < 7) & np.isfinite(qop_est)

    b30 = np.where(ok6, iy * 6 + ie6, -1).astype(np.int32)
    b35 = np.where(ok7, iy * 7 + ie7, -1).astype(np.int32)
    ie7_out = np.where((ie7 >= 0) & (ie7 < 7) & np.isfinite(qop_est), ie7, -1).astype(np.int32)
    return y_mu, qop_est, b30, b35, ie7_out


def evaluate_tiers_on_matched(
    matched: Mapping[str, np.ndarray],
    *,
    is_genie: bool = True,
) -> dict[str, Any]:
    """
    Build exact matched-event observables for all 4 tiers:
      - T0_master_3st        : Official Master 3ST from Run3PhysicsVault (`s226_soa`)
      - T1_s16_rot_3st       : Stage 16B Rotated 3ST (`phys_3st_merge`)
      - T2_s16_rot_4st_naive : Naive Stage 16B Rotated 4ST (`phys_4st_merge`, naive `r_max_4st`)
      - T3_hybrid_43st       : `Hybrid-43ST` + all 6 new 4ST cuts + seamless 3ST fallback (+0.19 GeV)
    """
    n = int(len(matched["p_run"])) if matched else 0
    if n == 0:
        return {"n": 0, "tiers": {}, "diag": {}}

    runs = np.asarray(matched["p_run"], dtype=np.int64)
    ca_raw = (
        np.asarray(matched["v_crossing_angle"], dtype=np.float64)
        if "v_crossing_angle" in matched
        else np.zeros(n, dtype=np.float64)
    )
    nc0 = np.asarray(matched["p_nClusters0"], dtype=np.int32)

    # Vault baseline T0 arrays
    p0_v = np.asarray(matched["v_lead_p0_gev"], dtype=np.float64)
    pz0_v = np.asarray(matched["v_lead_pz0_gev"], dtype=np.float64)
    q_v = np.asarray(matched["v_lead_q"], dtype=np.float64)
    q_v_int = np.where(np.isfinite(q_v), np.rint(q_v), 0).astype(np.int32)
    nl_v = np.asarray(matched["v_lead_n_layers"], dtype=np.int32)
    ndof_v = np.asarray(matched["v_lead_ndof"], dtype=np.float64)
    chi2_ndf_v = np.asarray(matched["v_lead_chi2_ndf"], dtype=np.float64)
    rmax_v = _sanitize_extrap(matched["v_r_max"])
    rift_v = _sanitize_extrap(matched["v_r_ift"])
    rvn_v = _sanitize_extrap(matched["v_r_vn"])
    theta_v = np.asarray(matched["v_theta_mrad"], dtype=np.float64)
    # Exact Contract-1 SoA column names (`s226_fast_soa_builder.cxx:545-548`): trk_x_vn/y_vn, x_v1/y_v1
    xvn_v = _req_col(matched, ("v_trk_x_vn", "v_x_vn", "v_x_vn_mm"), sanitize_extrap=True)
    yvn_v = _req_col(matched, ("v_trk_y_vn", "v_y_vn", "v_y_vn_mm"), sanitize_extrap=True)
    xv1_v = _req_col(matched, ("v_x_v1", "v_x_v1_mm", "v_trk_x_v1"), sanitize_extrap=True)
    yv1_v = _req_col(matched, ("v_y_v1", "v_y_v1_mm", "v_trk_y_v1"), sanitize_extrap=True)
    rtgt_v = np.hypot(W_TGT_V1 * xv1_v + W_TGT_VN * xvn_v, W_TGT_V1 * yv1_v + W_TGT_VN * yvn_v)

    # Pilot 3ST (`phys_3st_merge`) arrays — sanitize NtupleDumperAlg 999999.0 sentinel!
    v3 = np.asarray(matched["p_valid_3st"], dtype=np.int32) == 1
    p0_3 = np.asarray(matched["p_p0_gev_3st"], dtype=np.float64)
    px0_3 = np.asarray(matched["p_px0_gev_3st"], dtype=np.float64)
    py0_3 = np.asarray(matched["p_py0_gev_3st"], dtype=np.float64)
    pz0_3 = np.asarray(matched["p_pz0_gev_3st"], dtype=np.float64)
    q_3 = np.asarray(matched["p_charge_3st"], dtype=np.int32)
    nl_3 = np.asarray(matched["p_nLayers_3st"], dtype=np.int32)
    ndof_3 = np.asarray(matched["p_nDoF_3st"], dtype=np.float64)
    chi2_3 = np.asarray(matched["p_chi2_3st"], dtype=np.float64)
    rmax_3 = _sanitize_extrap(matched["p_r_max_mm_3st"])
    xvn_3 = _sanitize_extrap(matched["p_x_vn_mm_3st"])
    yvn_3 = _sanitize_extrap(matched["p_y_vn_mm_3st"])
    xv1_3 = _sanitize_extrap(matched["p_x_v1_mm_3st"])
    yv1_3 = _sanitize_extrap(matched["p_y_v1_mm_3st"])
    xv2_3 = _sanitize_extrap(matched["p_x_v2_mm_3st"])
    yv2_3 = _sanitize_extrap(matched["p_y_v2_mm_3st"])
    rvn_3 = np.hypot(xvn_3, yvn_3)
    rift_3 = np.hypot(xv2_3, yv2_3)
    rtgt_3 = np.hypot(W_TGT_V1 * xv1_3 + W_TGT_VN * xvn_3, W_TGT_V1 * yv1_3 + W_TGT_VN * yvn_3)
    theta_3 = 1000.0 * np.arctan2(np.hypot(px0_3, py0_3), np.maximum(np.abs(pz0_3), 1e-6))

    # Pilot 4ST (`phys_4st_merge`) arrays — sanitize NtupleDumperAlg 999999.0 sentinel!
    v4 = np.asarray(matched["p_valid_4st"], dtype=np.int32) == 1
    p0_4 = np.asarray(matched["p_p0_gev_4st"], dtype=np.float64)
    px0_4 = np.asarray(matched["p_px0_gev_4st"], dtype=np.float64)
    py0_4 = np.asarray(matched["p_py0_gev_4st"], dtype=np.float64)
    pz0_4 = np.asarray(matched["p_pz0_gev_4st"], dtype=np.float64)
    q_4 = np.asarray(matched["p_charge_4st"], dtype=np.int32)
    x0_4 = _sanitize_extrap(matched["p_x0_mm_4st"])
    y0_4 = _sanitize_extrap(matched["p_y0_mm_4st"])
    z0_4 = _sanitize_extrap(matched["p_z0_mm_4st"])
    nl_4 = np.asarray(matched["p_nLayers_4st"], dtype=np.int32)
    ndof_4 = np.asarray(matched["p_nDoF_4st"], dtype=np.float64)
    chi2_4 = np.asarray(matched["p_chi2_4st"], dtype=np.float64)
    inst0_4 = np.asarray(matched["p_inSt0_4st"], dtype=np.int32)
    nhits_st0_4 = np.asarray(matched["p_nHitsSt0_4st"], dtype=np.int32)
    rmax_4 = _sanitize_extrap(matched["p_r_max_mm_4st"])
    xvn_4 = _sanitize_extrap(matched["p_x_vn_mm_4st"])
    yvn_4 = _sanitize_extrap(matched["p_y_vn_mm_4st"])
    xv1_4 = _sanitize_extrap(matched["p_x_v1_mm_4st"])
    yv1_4 = _sanitize_extrap(matched["p_y_v1_mm_4st"])
    xv2_4 = _sanitize_extrap(matched["p_x_v2_mm_4st"])
    yv2_4 = _sanitize_extrap(matched["p_y_v2_mm_4st"])
    rvn_4 = np.hypot(xvn_4, yvn_4)
    rift_4_v2 = np.hypot(xv2_4, yv2_4)
    rift_4_true = np.hypot(x0_4, y0_4)
    rtgt_4 = np.hypot(W_TGT_V1 * xv1_4 + W_TGT_VN * xvn_4, W_TGT_V1 * yv1_4 + W_TGT_VN * yvn_4)
    theta_4 = 1000.0 * np.arctan2(np.hypot(px0_4, py0_4), np.maximum(np.abs(pz0_4), 1e-6))

    # Exact Stage 16 unified Gluckstern curvature uncertainties & Gauss-Markov subset pull (§2.4.4)
    sig_v = gluckstern_sigma_qop_3st(p0_v)
    sig_3 = gluckstern_sigma_qop_3st(p0_3)
    sig_4 = gluckstern_sigma_qop_4st(p0_4)

    qop_v = np.where((np.abs(q_v_int) == 1) & np.isfinite(p0_v) & (p0_v > 0.0), q_v_int / p0_v, np.nan)
    qop_3 = np.where(v3 & (np.abs(q_3) == 1) & np.isfinite(p0_3) & (p0_3 > 0.0), q_3 / p0_3, np.nan)
    qop_4 = np.where(v4 & (np.abs(q_4) == 1) & np.isfinite(p0_4) & (p0_4 > 0.0), q_4 / p0_4, np.nan)

    denom_z = np.sqrt(np.maximum(sig_3 * sig_3 - sig_4 * sig_4, sig_4 * sig_4))
    z_ift = np.where(np.isfinite(qop_4) & np.isfinite(qop_3) & (denom_z > 0.0), (qop_4 - qop_3) / denom_z, np.nan)
    dchi2_ift = np.where(
        v4 & v3 & np.isfinite(chi2_4) & np.isfinite(chi2_3) & np.isfinite(ndof_4) & np.isfinite(ndof_3),
        (chi2_4 - chi2_3) / np.maximum(1.0, ndof_4 - ndof_3),
        np.nan,
    )
    dchi2_thr = np.where(nc0 > 15, 3.0, 4.0)

    # Quality masks
    q_ok_v = (
        np.isfinite(pz0_v)
        & np.isfinite(p0_v)
        & (p0_v > 0.0)
        & (np.abs(q_v_int) == 1)
        & (nl_v >= 7)
        & (ndof_v >= 9.0)
        & (chi2_ndf_v < 15.0)
    )
    q_ok_3 = (
        v3
        & np.isfinite(pz0_3)
        & np.isfinite(p0_3)
        & (p0_3 > 0.0)
        & (np.abs(q_3) == 1)
        & (nl_3 >= 7)
        & (ndof_3 >= 9.0)
        & ((chi2_3 / np.maximum(ndof_3, 1.0)) < 15.0)
    )
    q_ok_4_naive = (
        v4
        & np.isfinite(pz0_4)
        & np.isfinite(p0_4)
        & (p0_4 > 0.0)
        & (np.abs(q_4) == 1)
        & (nl_4 >= 7)
        & (ndof_4 >= 9.0)
        & ((chi2_4 / np.maximum(ndof_4, 1.0)) < 15.0)
    )

    # Exact `Hybrid-43ST` rule (Blueprint §2.4.4):
    #   Track_InStation0 is boolean {0,1} (NtupleDumperAlg.cxx:1780), so true IFT hit count {0..6}
    #   comes from Track_hitSet bits 23..18 (`nHitsSt0_4st >= 4`)!
    #   4ST-Clean iff nHitsSt0_4st >= 4 && z0_4st < -1500.0 && nLayers_4st >= 10 && nDoF_4st >= 15
    #                 && |Z_IFT| < 3.5 && (dchi2_ift < (3.0 if nClusters0 > 15 else 4.0))
    #   3ST-Fallback iff (~4ST-Clean) && q_ok_3 (DO NOT DROP -> seamless fallback + 0.19 GeV Pb dE/dx!)
    has_true_4st_topo = v4 & (nhits_st0_4 >= 4) & np.isfinite(z0_4) & (z0_4 < -1500.0)
    is_4st_clean = (
        q_ok_4_naive
        & has_true_4st_topo
        & (nl_4 >= 10)
        & (ndof_4 >= 15.0)
        & np.isfinite(z_ift)
        & (np.abs(z_ift) < 3.5)
        & np.isfinite(dchi2_ift)
        & (dchi2_ift < dchi2_thr)
    )
    is_3st_fallback = (~is_4st_clean) & q_ok_3

    # Seamless fallback kinematics (+0.19 GeV Pb dE/dx transport to z = -1920 mm for 3ST-Fallback)
    p0_3_pb = p0_3 + PB_DEDX_GEV
    pz0_3_pb = pz0_3 + PB_DEDX_GEV * (pz0_3 / np.maximum(p0_3, 1e-6))

    p0_h = np.where(is_4st_clean, p0_4, np.where(is_3st_fallback, p0_3_pb, np.nan))
    pz0_h = np.where(is_4st_clean, pz0_4, np.where(is_3st_fallback, pz0_3_pb, np.nan))
    q_h = np.where(is_4st_clean, q_4, np.where(is_3st_fallback, q_3, 0)).astype(np.int32)
    xvn_h = np.where(is_4st_clean, xvn_4, xvn_3)
    yvn_h = np.where(is_4st_clean, yvn_4, yvn_3)
    xv1_h = np.where(is_4st_clean, xv1_4, xv1_3)
    yv1_h = np.where(is_4st_clean, yv1_4, yv1_3)
    rvn_h = np.where(is_4st_clean, rvn_4, rvn_3)
    rtgt_h = np.where(is_4st_clean, rtgt_4, rtgt_3)
    theta_h = np.where(is_4st_clean, theta_4, theta_3)
    # Decoupled radial aperture: r_max_S123 from 3ST magnet bore, r_IFT_true from (x0_4st, y0_4st)
    rmax_s123_h = np.where(v3 & np.isfinite(rmax_3), rmax_3, rmax_4)
    rift_h = np.where(is_4st_clean & np.isfinite(rift_4_true), rift_4_true, rift_3)
    sig_h = np.where(is_4st_clean, sig_4, gluckstern_sigma_qop_3st(p0_3_pb))
    qop_h = np.where((np.abs(q_h) == 1) & np.isfinite(p0_h) & (p0_h > 0.0), q_h / p0_h, np.nan)

    # Curvature significance S_q = |q/p| / sigma_Gluck(q/p)
    sq_v = np.abs(qop_v) / np.maximum(sig_v, 1e-12)
    sq_3 = np.abs(qop_3) / np.maximum(sig_3, 1e-12)
    sq_4 = np.abs(qop_4) / np.maximum(sig_4, 1e-12)
    sq_h = np.abs(qop_h) / np.maximum(sig_h, 1e-12)

    # Standard E_max-aligned geometric acceptance cuts per tier (note T2 uses naive r_max_4st -> Stage 14 trap!)
    def _geom_pass(pz0, rmax, rift, rvn, th, rift_cap: float = 118.0) -> np.ndarray:
        return (
            np.isfinite(pz0)
            & (pz0 > 100.0)
            & np.isfinite(rmax)
            & (rmax < 125.0)
            & np.isfinite(rift)
            & (rift < rift_cap)
            & np.isfinite(rvn)
            & (rvn < 120.0)
            & np.isfinite(th)
            & (th < 45.0)
        )

    pass_t0 = q_ok_v & _geom_pass(pz0_v, rmax_v, rift_v, rvn_v, theta_v, rift_cap=118.0)
    pass_t1 = q_ok_3 & _geom_pass(pz0_3, rmax_3, rift_3, rvn_3, theta_3, rift_cap=118.0)
    pass_t2 = q_ok_4_naive & _geom_pass(pz0_4, rmax_4, rift_4_v2, rvn_4, theta_4, rift_cap=118.0)
    pass_t3 = (is_4st_clean | is_3st_fallback) & _geom_pass(pz0_h, rmax_s123_h, rift_h, rvn_h, theta_h, rift_cap=117.0)
    pass_t3_sq = pass_t3 & np.isfinite(sq_h) & (sq_h >= 2.0)

    # Tight nominal PRD-95 aperture check (quantifies Stage 14 -3.04 pp IFT radius trap!)
    pass_t2_nom95 = q_ok_4_naive & (pz0_4 > 100.0) & (rmax_4 < 95.0) & (rift_4_v2 < 95.0) & (rvn_4 < 120.0) & (theta_4 < 25.0)
    pass_t3_nom95_decoupled = (
        (is_4st_clean | is_3st_fallback)
        & (pz0_h > 100.0)
        & (rmax_s123_h < 95.0)
        & (rift_h < 117.0)
        & (rvn_h < 120.0)
        & (theta_h < 25.0)
    )

    tiers: dict[str, dict[str, np.ndarray]] = {}
    raw_specs = (
        ("T0_master_3st", pass_t0, q_ok_v, p0_v, pz0_v, q_v_int, qop_v, sig_v, sq_v, xvn_v, yvn_v, xv1_v, yv1_v, rtgt_v, rmax_v, rift_v),
        ("T1_s16_rot_3st", pass_t1, q_ok_3, p0_3, pz0_3, q_3, qop_3, sig_3, sq_3, xvn_3, yvn_3, xv1_3, yv1_3, rtgt_3, rmax_3, rift_3),
        ("T2_s16_rot_4st_naive", pass_t2, q_ok_4_naive, p0_4, pz0_4, q_4, qop_4, sig_4, sq_4, xvn_4, yvn_4, xv1_4, yv1_4, rtgt_4, rmax_4, rift_4_v2),
        ("T3_hybrid_43st", pass_t3, is_4st_clean | is_3st_fallback, p0_h, pz0_h, q_h, qop_h, sig_h, sq_h, xvn_h, yvn_h, xv1_h, yv1_h, rtgt_h, rmax_s123_h, rift_h),
    )
    for tname, p_acc, q_ok, p0, pz0, q_i, qop, sig, sq, xvn, yvn, xv1, yv1, rtgt, rmax, rift in raw_specs:
        ymu, qop_e, b30, b35, ie7 = _compute_rapidity_and_bins(xvn, yvn, xv1, yv1, p0, q_i, runs, ca_raw)
        tiers[tname] = {
            "pass_acc": p_acc,
            "pass_qual": q_ok,
            "p0_gev": p0,
            "pz0_gev": pz0,
            "charge": q_i,
            "qop": qop,
            "sig_qop": sig,
            "sq": sq,
            "is_unresolved_sign": q_ok & (~(np.isfinite(sq) & (sq >= 2.0))),
            "r_tgt_mm": rtgt,
            "r_max_mm": rmax,
            "r_ift_mm": rift,
            "y_mu": ymu,
            "qop_est": qop_e,
            "reco_b30": b30,
            "reco_b35": b35,
            "reco_ie7": ie7,
        }

    # Truth arrays (GENIE has exact truth; FLUKA uses Vault / truth if available)
    truth: dict[str, np.ndarray] = {}
    if is_genie:
        t_E = np.asarray(matched["v_truth_E_gev"], dtype=np.float64)
        t_pz_mu = np.asarray(matched["v_truth_pz_mu_gev"], dtype=np.float64)
        t_pdg = np.asarray(matched["v_truth_pdg"], dtype=np.int32)
        t_q = np.where(t_pdg == 14, -1, np.where(t_pdg == -14, +1, 0)).astype(np.int32)
        t_z = np.asarray(matched["v_truth_z_mm"], dtype=np.float64)
        t_r = np.asarray(matched["v_truth_r_mm"], dtype=np.float64)
        gcls = np.asarray(matched["v_genie_class"], dtype=np.int32)
        tb30 = np.asarray(matched["v_truth_bin30_m12"], dtype=np.int32)
        # Map 30-bin truth (5 y x 6 q/E) -> 35-bin truth (5 y x 7 q/E splitting ie6==3 by t_pdg!)
        iy_t = np.where(tb30 >= 0, tb30 // 6, -1)
        ie6_t = np.where(tb30 >= 0, tb30 % 6, -1)
        ie7_t = np.full(n, -1, dtype=np.int32)
        ie7_t = np.where(ie6_t == 0, 0, ie7_t)
        ie7_t = np.where(ie6_t == 1, 1, ie7_t)
        ie7_t = np.where(ie6_t == 2, 2, ie7_t)
        ie7_t = np.where((ie6_t == 3) & (t_pdg == 14), 3, ie7_t)
        ie7_t = np.where((ie6_t == 3) & (t_pdg == -14), 4, ie7_t)
        ie7_t = np.where(ie6_t == 4, 5, ie7_t)
        ie7_t = np.where(ie6_t == 5, 6, ie7_t)
        tb35 = np.where((iy_t >= 0) & (iy_t < 5) & (ie7_t >= 0), iy_t * 7 + ie7_t, -1).astype(np.int32)

        truth = {
            "E_nu_gev": t_E,
            "p_mu_gev": np.abs(t_pz_mu),
            "pdg": t_pdg,
            "q": t_q,
            "z_mm": t_z,
            "r_mm": t_r,
            "genie_class": gcls,
            "truth_b30": tb30,
            "truth_b35": tb35,
            "truth_ie7": ie7_t,
        }

    diag = {
        "nClusters0": nc0,
        "z_ift": z_ift,
        "dchi2_ift": dchi2_ift,
        "dchi2_thr": dchi2_thr,
        "has_true_4st_topo": has_true_4st_topo,
        "inSt0_4st": inst0_4,
        "nHitsSt0_4st": nhits_st0_4,
        "z0_4st": z0_4,
        "nLayers_4st": nl_4,
        "nDoF_4st": ndof_4,
        "is_4st_clean": is_4st_clean,
        "is_3st_fallback": is_3st_fallback,
        "pass_t3_sq": pass_t3_sq,
        "pass_t2_nom95": pass_t2_nom95,
        "pass_t3_nom95_decoupled": pass_t3_nom95_decoupled,
        "q_ok_3": q_ok_3,
        "q_ok_4_naive": q_ok_4_naive,
        "r_max_3": rmax_3,
        "r_max_4": rmax_4,
        "r_ift_4_true": rift_4_true,
        "rvn_4": rvn_4,
        "theta_4": theta_4,
    }
    return {"n": n, "tiers": tiers, "truth": truth, "diag": diag}


def compute_matched_metrics(
    ev_g: Mapping[str, Any],
    ev_f: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """
    Compute full nClusters0-stratified & energy-stratified matched metrics across
    T0 / T1 / T2 / T3 on GENIE Class 1 and FLUKA muons (`pilot_matched_metrics.tsv`).
    """
    rows: list[dict[str, Any]] = []

    if ev_g["n"] > 0:
        tr = ev_g["truth"]
        dg = ev_g["diag"]
        nc0 = dg["nClusters0"]
        is_c1 = (tr["genie_class"] == 1) & (np.abs(tr["q"]) == 1) & np.isfinite(tr["p_mu_gev"]) & (tr["p_mu_gev"] > 0.0)
        p_ref = tr["p_mu_gev"]
        e_ref = tr["E_nu_gev"]
        q_true = tr["q"]
        r_true = tr["r_mm"]

        for nc_name, nc_lo, nc_hi in NCLUSTERS0_STRATA:
            m_nc = is_c1 if nc_name == "all" else (is_c1 & (nc0 >= nc_lo) & (nc0 <= nc_hi))
            for e_name, e_lo, e_hi in ENERGY_SLICES:
                m_base = m_nc & np.isfinite(e_ref) & (e_ref >= e_lo) & (e_ref < e_hi)
                n_den = int(np.sum(m_base))
                n_t0 = int(np.sum(m_base & ev_g["tiers"]["T0_master_3st"]["pass_acc"]))

                for tname in TIER_NAMES:
                    td = ev_g["tiers"][tname]
                    m_sel = m_base & td["pass_acc"]
                    n_sel = int(np.sum(m_sel))
                    eff_abs = float(n_sel / n_den) if n_den > 0 else float("nan")
                    eff_vs_t0 = float(n_sel / n_t0) if n_t0 > 0 else float("nan")

                    if n_sel > 0:
                        qop_true = q_true[m_sel] / p_ref[m_sel]
                        dqop_rel = p_ref[m_sel] * (td["qop"][m_sel] - qop_true)
                        sig_iqr = iqr68(dqop_rel)
                        rel_p_err = np.abs(td["p0_gev"][m_sel] / p_ref[m_sel] - 1.0)
                        med_p_err = float(np.nanmedian(rel_p_err))
                        q95_p_err = float(np.nanpercentile(rel_p_err[np.isfinite(rel_p_err)], 95.0)) if np.any(np.isfinite(rel_p_err)) else float("nan")
                        n_mis = int(np.sum(td["charge"][m_sel] != q_true[m_sel]))
                        pmis, pmis_lo, pmis_hi = clopper_pearson_ci(n_mis, n_sel)
                        rtgt_res = td["r_tgt_mm"][m_sel] - r_true[m_sel]
                        rtgt_iqr = iqr68(rtgt_res)
                        unres_frac = float(np.mean(td["is_unresolved_sign"][m_sel]))
                        f_clean = float(np.mean(dg["is_4st_clean"][m_sel])) if tname == "T3_hybrid_43st" else (1.0 if tname == "T2_s16_rot_4st_naive" else 0.0)
                        f_fb = float(np.mean(dg["is_3st_fallback"][m_sel])) if tname == "T3_hybrid_43st" else 0.0
                        p_med = float(np.nanmedian(p_ref[m_sel]))
                        gluck_pred = float(gluckstern_rel_4st(p_med) if "4" in tname else gluckstern_rel_3st(p_med))
                    else:
                        sig_iqr = med_p_err = q95_p_err = pmis = pmis_lo = pmis_hi = rtgt_iqr = unres_frac = f_clean = f_fb = gluck_pred = float("nan")
                        n_mis = 0

                    rows.append(
                        {
                            "sample": "genie_class1",
                            "nClusters0_bin": nc_name,
                            "energy_bin": e_name,
                            "tier": tname,
                            "n_matched_denom": n_den,
                            "n_pass": n_sel,
                            "eff_matched": eff_abs,
                            "eff_rel_t0": eff_vs_t0,
                            "sigma_qop_iqr68": sig_iqr,
                            "gluckstern_pred": gluck_pred,
                            "n_misid": n_mis,
                            "p_misid": pmis,
                            "p_misid_lo68": pmis_lo,
                            "p_misid_hi68": pmis_hi,
                            "med_abs_rel_p_err": med_p_err,
                            "q95_abs_rel_p_err": q95_p_err,
                            "r_tgt_iqr68_mm": rtgt_iqr,
                            "unresolved_sign_frac": unres_frac,
                            "frac_4st_clean": f_clean,
                            "frac_3st_fallback": f_fb,
                        }
                    )

    # FLUKA muons (no truth_E_nu; use T0/T1 momentum slices and T1/T3 consistency + 4ST-Clean fraction)
    if ev_f["n"] > 0:
        dg_f = ev_f["diag"]
        nc0_f = dg_f["nClusters0"]
        p_flk = ev_f["tiers"]["T1_s16_rot_3st"]["p0_gev"]
        q_flk_ref = ev_f["tiers"]["T1_s16_rot_3st"]["charge"]
        flk_slices = (("100_300", 100.0, 300.0), ("300_1000", 300.0, 1000.0), ("ge_1000", 1000.0, 1.0e9), ("all_ge100", 100.0, 1.0e9))

        for nc_name, nc_lo, nc_hi in NCLUSTERS0_STRATA:
            m_nc = np.ones(ev_f["n"], dtype=bool) if nc_name == "all" else ((nc0_f >= nc_lo) & (nc0_f <= nc_hi))
            for e_name, e_lo, e_hi in flk_slices:
                m_base = m_nc & np.isfinite(p_flk) & (p_flk >= e_lo) & (p_flk < e_hi)
                n_den = int(np.sum(m_base))
                n_t0 = int(np.sum(m_base & ev_f["tiers"]["T0_master_3st"]["pass_acc"]))
                for tname in TIER_NAMES:
                    td = ev_f["tiers"][tname]
                    m_sel = m_base & td["pass_acc"]
                    n_sel = int(np.sum(m_sel))
                    eff_abs = float(n_sel / n_den) if n_den > 0 else float("nan")
                    eff_vs_t0 = float(n_sel / n_t0) if n_t0 > 0 else float("nan")
                    if n_sel > 0:
                        # Relative q/p shift vs T1 Rot 3ST reference on FLUKA muons
                        dqop_vs_t1 = p_flk[m_sel] * (td["qop"][m_sel] - ev_f["tiers"]["T1_s16_rot_3st"]["qop"][m_sel])
                        sig_iqr = iqr68(dqop_vs_t1)
                        n_flip = int(np.sum((td["charge"][m_sel] != q_flk_ref[m_sel]) & (np.abs(q_flk_ref[m_sel]) == 1)))
                        pmis, pmis_lo, pmis_hi = clopper_pearson_ci(n_flip, n_sel)
                        unres_frac = float(np.mean(td["is_unresolved_sign"][m_sel]))
                        f_clean = float(np.mean(dg_f["is_4st_clean"][m_sel])) if tname == "T3_hybrid_43st" else (1.0 if tname == "T2_s16_rot_4st_naive" else 0.0)
                        f_fb = float(np.mean(dg_f["is_3st_fallback"][m_sel])) if tname == "T3_hybrid_43st" else 0.0
                    else:
                        sig_iqr = pmis = pmis_lo = pmis_hi = unres_frac = f_clean = f_fb = float("nan")
                        n_flip = 0
                    rows.append(
                        {
                            "sample": "fluka_muon",
                            "nClusters0_bin": nc_name,
                            "energy_bin": e_name,
                            "tier": tname,
                            "n_matched_denom": n_den,
                            "n_pass": n_sel,
                            "eff_matched": eff_abs,
                            "eff_rel_t0": eff_vs_t0,
                            "sigma_qop_iqr68": sig_iqr,
                            "gluckstern_pred": float("nan"),
                            "n_misid": n_flip,
                            "p_misid": pmis,
                            "p_misid_lo68": pmis_lo,
                            "p_misid_hi68": pmis_hi,
                            "med_abs_rel_p_err": float("nan"),
                            "q95_abs_rel_p_err": float("nan"),
                            "r_tgt_iqr68_mm": float("nan"),
                            "unresolved_sign_frac": unres_frac,
                            "frac_4st_clean": f_clean,
                            "frac_3st_fallback": f_fb,
                        }
                    )
    return rows


def compute_hybrid_43st_ablation(ev_g: Mapping[str, Any]) -> list[dict[str, Any]]:
    """
    Incremental ablation of all 6 new 4ST cuts + Stage 14 IFT-radius trap + Hard-Drop vs
    Seamless 3ST-Fallback (+0.19 GeV) on GENIE Class 1 (`hybrid_43st_ablation.tsv`).
    """
    if ev_g["n"] == 0:
        return []
    tr = ev_g["truth"]
    dg = ev_g["diag"]
    t0 = ev_g["tiers"]["T0_master_3st"]
    t1 = ev_g["tiers"]["T1_s16_rot_3st"]
    t2 = ev_g["tiers"]["T2_s16_rot_4st_naive"]
    t3 = ev_g["tiers"]["T3_hybrid_43st"]

    c1 = (tr["genie_class"] == 1) & (np.abs(tr["q"]) == 1) & (tr["E_nu_gev"] >= 100.0)
    c1_tev = c1 & (tr["E_nu_gev"] >= 1000.0)
    n_t0_all = int(np.sum(c1 & t0["pass_acc"]))
    n_t0_tev = int(np.sum(c1_tev & t0["pass_acc"]))

    # Incremental cut masks for 4ST-only vs Hybrid-43ST (strictly inside E_max: r_vn < 120 & theta < 45!)
    geom_decoupled_4st = (
        dg["q_ok_4_naive"]
        & (t2["pz0_gev"] > 100.0)
        & np.isfinite(dg["r_max_3"])
        & (dg["r_max_3"] < 125.0)
        & np.isfinite(dg["r_ift_4_true"])
        & (dg["r_ift_4_true"] < 117.0)
        & np.isfinite(dg["rvn_4"])
        & (dg["rvn_4"] < 120.0)
        & np.isfinite(dg["theta_4"])
        & (dg["theta_4"] < 45.0)
    )
    m_step_topo = geom_decoupled_4st & dg["has_true_4st_topo"]
    m_step_qual = m_step_topo & (dg["nLayers_4st"] >= 10) & (dg["nDoF_4st"] >= 15.0)
    m_step_zift = m_step_qual & np.isfinite(dg["z_ift"]) & (np.abs(dg["z_ift"]) < 3.5)
    m_step_4clean_hard = m_step_zift & np.isfinite(dg["dchi2_ift"]) & (dg["dchi2_ift"] < dg["dchi2_thr"])

    arms = (
        ("01_T0_master_3st", c1 & t0["pass_acc"], t0["qop"], t0["charge"], t0["p0_gev"]),
        ("02_T1_s16_rot_3st", c1 & t1["pass_acc"], t1["qop"], t1["charge"], t1["p0_gev"]),
        ("03_T2_naive_4st_rmax4st", c1 & t2["pass_acc"], t2["qop"], t2["charge"], t2["p0_gev"]),
        ("04_T2_plus_decoupled_rmaxS123_rIFT117", c1 & geom_decoupled_4st, t2["qop"], t2["charge"], t2["p0_gev"]),
        ("05_plus_nHitsSt0_ge4_z0_lt_m1500", c1 & m_step_topo, t2["qop"], t2["charge"], t2["p0_gev"]),
        ("06_plus_nLayers_ge10_nDoF_ge15", c1 & m_step_qual, t2["qop"], t2["charge"], t2["p0_gev"]),
        ("07_plus_abs_Z_IFT_lt_3p5", c1 & m_step_zift, t2["qop"], t2["charge"], t2["p0_gev"]),
        ("08_4ST_Clean_HardDrop_noFallback", c1 & m_step_4clean_hard, t2["qop"], t2["charge"], t2["p0_gev"]),
        ("09_T3_Hybrid43ST_with_3ST_Fallback_0p19GeV", c1 & t3["pass_acc"], t3["qop"], t3["charge"], t3["p0_gev"]),
        ("10_T3_Hybrid43ST_plus_Sq_ge_2p0_SignGuard", c1 & dg["pass_t3_sq"], t3["qop"], t3["charge"], t3["p0_gev"]),
        ("11_Check_Nom95_Naive_rMax4st_Trap", c1 & dg["pass_t2_nom95"], t2["qop"], t2["charge"], t2["p0_gev"]),
        ("12_Check_Nom95_Decoupled_rMaxS123_rIFT117", c1 & dg["pass_t3_nom95_decoupled"], t3["qop"], t3["charge"], t3["p0_gev"]),
    )

    out: list[dict[str, Any]] = []
    p_ref = tr["p_mu_gev"]
    q_true = tr["q"]
    for name, mask, qop, q_rec, p0_rec in arms:
        n_all = int(np.sum(mask))
        m_tev = mask & c1_tev
        n_tev = int(np.sum(m_tev))

        def _stats(m: np.ndarray) -> tuple[float, float, int, float]:
            if int(np.sum(m)) == 0:
                return float("nan"), float("nan"), 0, float("nan")
            dq = p_ref[m] * (qop[m] - q_true[m] / p_ref[m])
            nmis = int(np.sum(q_rec[m] != q_true[m]))
            pmis = float(nmis / int(np.sum(m)))
            med_r = float(np.nanmedian(np.abs(p0_rec[m] / p_ref[m] - 1.0)))
            return iqr68(dq), pmis, nmis, med_r

        iqr_all, pmis_all, nmis_all, med_all = _stats(mask)
        iqr_tev, pmis_tev, nmis_tev, med_tev = _stats(m_tev)
        out.append(
            {
                "ablation_step": name,
                "n_pass_all": n_all,
                "eff_vs_t0_all": float(n_all / n_t0_all) if n_t0_all > 0 else float("nan"),
                "sigma_qop_iqr68_all": iqr_all,
                "p_misid_all": pmis_all,
                "n_misid_all": nmis_all,
                "med_rel_p_err_all": med_all,
                "n_pass_tev": n_tev,
                "eff_vs_t0_tev": float(n_tev / n_t0_tev) if n_t0_tev > 0 else float("nan"),
                "sigma_qop_iqr68_tev": iqr_tev,
                "p_misid_tev": pmis_tev,
                "n_misid_tev": nmis_tev,
                "med_rel_p_err_tev": med_tev,
            }
        )
    return out


def compute_b_nu_nf_z_veto(ev_g: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """
    Quantify `inSt0_4st >= 4 && z0_4st < -1500` separation of Class 1 (Fiducial W) vs
    B_nf_RadialW (z <= -1920, r >= 100) vs B_nf_DownstreamPbMag (z > -1920, Pb/Veto/Dipole0)
    vs B_nu_ot, including backscattered IFT hit leakage (`b_nu_nf_z_veto.tsv`).
    """
    if ev_g["n"] == 0:
        return [], {
            "b_nf_pbmag_suppression": 1.0,
            "b_nf_radialw_ratio": 1.0,
            "c1_4st_clean_frac": 0.0,
            "pbmag_backscatter_inst0_gt0_frac": 0.0,
            "pbmag_4st_topo_pass_frac": 0.0,
        }

    tr = ev_g["truth"]
    dg = ev_g["diag"]
    t0 = ev_g["tiers"]["T0_master_3st"]
    t3 = ev_g["tiers"]["T3_hybrid_43st"]

    gcls = tr["genie_class"]
    z = tr["z_mm"]
    r = tr["r_mm"]

    zones = (
        ("Class1_Fiducial_W", gcls == 1),
        ("B_nf_RadialW_z_le_m1920_r_ge_100", (gcls == 2) & (z <= -1920.0) & (r >= 100.0)),
        ("B_nf_AllUpstreamW_z_le_m1920", (gcls == 2) & (z <= -1920.0)),
        ("B_nf_DownstreamPbMag_z_gt_m1920", (gcls == 2) & (z > -1920.0)),
        ("B_nf_PbBlock_m1920_to_m1650", (gcls == 2) & (z > -1920.0) & (z <= -1650.0)),
        ("B_nf_VetoDipole0_m1650_to_m500", (gcls == 2) & (z > -1650.0) & (z <= -500.0)),
        ("B_nf_Downstream_gt_m500", (gcls == 2) & (z > -500.0)),
        ("B_nu_ot_NC_nue_nutau", gcls == 3),
    )

    rows: list[dict[str, Any]] = []
    by_name: dict[str, dict[str, Any]] = {}
    for zname, zmask in zones:
        m_t0 = zmask & t0["pass_acc"]
        m_t3 = zmask & t3["pass_acc"]
        n_matched = int(np.sum(zmask))
        n_t0 = int(np.sum(m_t0))
        n_t3 = int(np.sum(m_t3))

        # Evaluate 4ST topology flags on T3-accepted (and T0-accepted) events
        n_inst0_gt0 = int(np.sum(m_t3 & ((dg["inSt0_4st"] > 0) | (dg["nHitsSt0_4st"] > 0))))
        n_4st_topo = int(np.sum(m_t3 & dg["has_true_4st_topo"]))
        n_4st_clean = int(np.sum(m_t3 & dg["is_4st_clean"]))
        n_3st_fb = int(np.sum(m_t3 & dg["is_3st_fallback"]))

        f_inst0_gt0 = float(n_inst0_gt0 / n_t3) if n_t3 > 0 else float("nan")
        f_4st_topo = float(n_4st_topo / n_t3) if n_t3 > 0 else float("nan")
        f_4st_clean = float(n_4st_clean / n_t3) if n_t3 > 0 else float("nan")
        f_3st_fb = float(n_3st_fb / n_t3) if n_t3 > 0 else float("nan")
        ratio_t3_over_t0 = float(n_t3 / n_t0) if n_t0 > 0 else float("nan")
        ratio_4stclean_over_t0 = float(n_4st_clean / n_t0) if n_t0 > 0 else float("nan")

        row = {
            "vertex_zone": zname,
            "n_matched": n_matched,
            "n_pass_t0": n_t0,
            "n_pass_t3_total": n_t3,
            "n_t3_inst0_gt0_backscatter_check": n_inst0_gt0,
            "n_t3_4st_topo_pass": n_4st_topo,
            "n_t3_4st_clean": n_4st_clean,
            "n_t3_3st_fallback": n_3st_fb,
            "frac_inst0_gt0": f_inst0_gt0,
            "frac_4st_topo_pass": f_4st_topo,
            "frac_4st_clean": f_4st_clean,
            "frac_3st_fallback": f_3st_fb,
            "ratio_t3_over_t0": ratio_t3_over_t0,
            "ratio_4stclean_over_t0": ratio_4stclean_over_t0,
        }
        rows.append(row)
        by_name[zname] = row

    c1_row = by_name["Class1_Fiducial_W"]
    pb_row = by_name["B_nf_DownstreamPbMag_z_gt_m1920"]
    rw_row = by_name["B_nf_RadialW_z_le_m1920_r_ge_100"]

    # Effective B_nf_DownstreamPbMag suppression in 4ST-Clean signal category (relative to T0 baseline)
    pb_supp = _safe_float(pb_row["ratio_4stclean_over_t0"], default=1.0)
    pb_supp = float(np.clip(pb_supp, 0.01, 1.50))
    rw_ratio = _safe_float(rw_row["ratio_t3_over_t0"], default=1.0)
    rw_ratio = float(np.clip(rw_ratio, 0.50, 1.50))

    summary_veto = {
        "b_nf_pbmag_suppression": pb_supp,
        "b_nf_radialw_ratio": rw_ratio,
        "c1_4st_clean_frac": _safe_float(c1_row["frac_4st_clean"], default=0.0),
        "c1_3st_fallback_frac": _safe_float(c1_row["frac_3st_fallback"], default=0.0),
        "pbmag_backscatter_inst0_gt0_frac": _safe_float(pb_row["frac_inst0_gt0"], default=0.0),
        "pbmag_4st_topo_pass_frac": _safe_float(pb_row["frac_4st_topo_pass"], default=0.0),
        "pbmag_4st_clean_frac": _safe_float(pb_row["frac_4st_clean"], default=0.0),
        "pbmag_3st_fallback_frac": _safe_float(pb_row["frac_3st_fallback"], default=0.0),
    }
    return rows, summary_veto


# ---------------------------------------------------------------------------
# 4. Contract-4 Transfer Tensors, `MultiCatXsecEngineV2` Projection & Go/No-Go
# ---------------------------------------------------------------------------

def _shrunk_eff_ratios(
    truth_bins: np.ndarray,
    ie_bins: np.ndarray,
    pass_tier: np.ndarray,
    pass_t0: np.ndarray,
    n_bins: int,
    n_ie: int,
    min_bin_count: int = 25,
    n_boot: int = 200,
    seed: int = 22604,
) -> tuple[list[float], list[float]]:
    """
    Compute per-truth-bin efficiency ratio eff(tier)/eff(T0) with empirical shrinkage toward
    the energy-slice ratio when pilot bin count < min_bin_count, plus deterministic bootstrap
    relative uncertainty per truth bin.
    """
    # Energy-slice fallback ratios
    ie_ratio = np.ones(n_ie, dtype=np.float64)
    for ie in range(n_ie):
        m_ie = ie_bins == ie
        n0 = int(np.sum(m_ie & pass_t0))
        nt = int(np.sum(m_ie & pass_tier))
        if n0 > 0:
            ie_ratio[ie] = float(np.clip(nt / n0, 0.25, 1.75))

    def _calc_vec(tb: np.ndarray, ie_b: np.ndarray, pt: np.ndarray, p0: np.ndarray) -> np.ndarray:
        ratios = np.ones(n_bins, dtype=np.float64)
        for b in range(n_bins):
            mb = tb == b
            n0 = int(np.sum(mb & p0))
            nt = int(np.sum(mb & pt))
            ie_idx = b % n_ie
            prior = ie_ratio[ie_idx]
            if n0 <= 0:
                ratios[b] = prior
            else:
                raw = nt / n0
                w = float(n0) / float(n0 + min_bin_count)
                ratios[b] = float(np.clip(w * raw + (1.0 - w) * prior, 0.25, 1.75))
        return ratios

    central = _calc_vec(truth_bins, ie_bins, pass_tier, pass_t0)

    # Deterministic bootstrap over matched Class 1 events for pilot MC stat uncertainty
    valid_ev = (truth_bins >= 0) & (truth_bins < n_bins) & (pass_t0 | pass_tier)
    idx_valid = np.flatnonzero(valid_ev)
    n_ev = int(idx_valid.size)
    if n_ev < 20 or n_boot <= 0:
        rel_unc = np.full(n_bins, 0.05, dtype=np.float64)
        return [round(float(x), 6) for x in central], [round(float(x), 6) for x in rel_unc]

    tb_v = truth_bins[idx_valid]
    ie_v = ie_bins[idx_valid]
    pt_v = pass_tier[idx_valid]
    p0_v = pass_t0[idx_valid]

    rng = np.random.default_rng(seed)
    boot_mat = np.empty((n_boot, n_bins), dtype=np.float64)
    for ib in range(n_boot):
        draw = rng.integers(0, n_ev, size=n_ev)
        # Fast bincount accumulation
        c0 = np.bincount(tb_v[draw], weights=p0_v[draw].astype(np.float64), minlength=n_bins)
        ct = np.bincount(tb_v[draw], weights=pt_v[draw].astype(np.float64), minlength=n_bins)
        for b in range(n_bins):
            ie_idx = b % n_ie
            prior = ie_ratio[ie_idx]
            n0 = c0[b]
            if n0 <= 0.0:
                boot_mat[ib, b] = prior
            else:
                w = n0 / (n0 + float(min_bin_count))
                boot_mat[ib, b] = float(np.clip(w * (ct[b] / n0) + (1.0 - w) * prior, 0.25, 1.75))

    std_boot = np.std(boot_mat, axis=0, ddof=1)
    rel_unc = np.where(central > 1e-6, std_boot / central, 0.05)
    rel_unc = np.clip(rel_unc, 0.001, 0.50)
    return [round(float(x), 6) for x in central], [round(float(x), 6) for x in rel_unc]


def _build_qop_migration_7x7(
    truth_ie7: np.ndarray,
    reco_ie7: np.ndarray,
    mask: np.ndarray,
) -> list[list[float]]:
    """Build row-normalized 7x7 migration matrix P(reco ie7 | truth ie7) for q/E bins [0..6]."""
    mat = np.zeros((7, 7), dtype=np.float64)
    m = mask & (truth_ie7 >= 0) & (truth_ie7 < 7) & (reco_ie7 >= 0) & (reco_ie7 < 7)
    t_idx = truth_ie7[m]
    r_idx = reco_ie7[m]
    if t_idx.size > 0:
        np.add.at(mat, (t_idx, r_idx), 1.0)
    out: list[list[float]] = []
    for j in range(7):
        s = float(np.sum(mat[j]))
        if s > 0.0:
            row = mat[j] / s
        else:
            row = np.zeros(7, dtype=np.float64)
            row[j] = 1.0
        out.append([round(float(x), 6) for x in row])
    return out


def build_contract4_transfer_tensors(
    ev_g: Mapping[str, Any],
    veto_summary: Mapping[str, float],
    join_summary: Mapping[str, Any],
    *,
    n_boot: int = 200,
) -> dict[str, Any]:
    """
    Build exact Contract-4 `transfer_tensors_4st.json` payload consumable directly as
    `external_response_override` by WP2's `MultiCatXsecEngineV2.evaluate_multicat_wp`.
    """
    if ev_g["n"] == 0:
        raise RuntimeError("Cannot build Contract-4 transfer tensors with 0 matched GENIE events")

    tr = ev_g["truth"]
    dg = ev_g["diag"]
    c1 = (tr["genie_class"] == 1) & (np.abs(tr["q"]) == 1) & (tr["E_nu_gev"] >= 100.0)
    t0_pass = c1 & ev_g["tiers"]["T0_master_3st"]["pass_acc"]

    # Baseline T0 r_tgt resolution for r_tgt_syst_scale normalization
    t0_rtgt_iqr = iqr68(ev_g["tiers"]["T0_master_3st"]["r_tgt_mm"][t0_pass] - tr["r_mm"][t0_pass])
    if not math.isfinite(t0_rtgt_iqr) or t0_rtgt_iqr <= 0.0:
        t0_rtgt_iqr = 1.0

    # Downstream Pb/Mag B_nf suppression per tier
    pb_zone = (tr["genie_class"] == 2) & (tr["z_mm"] > -1920.0)
    rw_zone = (tr["genie_class"] == 2) & (tr["z_mm"] <= -1920.0) & (tr["r_mm"] >= 100.0)
    n_pb_t0 = int(np.sum(pb_zone & ev_g["tiers"]["T0_master_3st"]["pass_acc"]))
    n_rw_t0 = int(np.sum(rw_zone & ev_g["tiers"]["T0_master_3st"]["pass_acc"]))

    tb30 = tr["truth_b30"]
    tb35 = tr["truth_b35"]
    ie6_t = np.where(tb30 >= 0, tb30 % 6, -1)
    ie7_t = tr["truth_ie7"]

    # Baseline T0 row-stochastic M[truth_qop, reco_qop] so WP2 replaces 3ST migration cleanly
    mig7_t0 = _build_qop_migration_7x7(ie7_t, ev_g["tiers"]["T0_master_3st"]["reco_ie7"], t0_pass)

    override_by_tier: dict[str, Any] = {}
    for idx_t, tname in enumerate(TIER_NAMES):
        td = ev_g["tiers"][tname]
        t_pass = c1 & td["pass_acc"]

        if tname == "T0_master_3st":
            eff30 = [1.0] * 30
            unc30 = [0.0] * 30
            eff35 = [1.0] * 35
            unc35 = [0.0] * 35
            pb_supp = 1.0
            rw_ratio = 1.0
            rtgt_scale = 1.0
        else:
            eff30, unc30 = _shrunk_eff_ratios(
                tb30, ie6_t, t_pass, t0_pass, n_bins=30, n_ie=6, n_boot=n_boot, seed=22604 + idx_t * 17
            )
            eff35, unc35 = _shrunk_eff_ratios(
                tb35, ie7_t, t_pass, t0_pass, n_bins=35, n_ie=7, n_boot=n_boot, seed=22704 + idx_t * 17
            )
            if tname == "T3_hybrid_43st":
                pb_supp = float(veto_summary["b_nf_pbmag_suppression"])
                rw_ratio = float(veto_summary["b_nf_radialw_ratio"])
            elif tname == "T2_s16_rot_4st_naive":
                # Naive 4ST with inSt0 > 0 vs T0
                n_pb_t2 = int(np.sum(pb_zone & td["pass_acc"] & (dg["inSt0_4st"] > 0)))
                n_rw_t2 = int(np.sum(rw_zone & td["pass_acc"]))
                pb_supp = float(np.clip(n_pb_t2 / n_pb_t0, 0.05, 1.50)) if n_pb_t0 > 0 else 1.0
                rw_ratio = float(np.clip(n_rw_t2 / n_rw_t0, 0.50, 1.50)) if n_rw_t0 > 0 else 1.0
            else:
                n_pb_t1 = int(np.sum(pb_zone & td["pass_acc"]))
                n_rw_t1 = int(np.sum(rw_zone & td["pass_acc"]))
                pb_supp = float(np.clip(n_pb_t1 / n_pb_t0, 0.50, 1.50)) if n_pb_t0 > 0 else 1.0
                rw_ratio = float(np.clip(n_rw_t1 / n_rw_t0, 0.50, 1.50)) if n_rw_t0 > 0 else 1.0

            t_rtgt_iqr = iqr68(td["r_tgt_mm"][t_pass] - tr["r_mm"][t_pass])
            rtgt_scale = (
                float(np.clip(t_rtgt_iqr / t0_rtgt_iqr, 0.30, 1.50))
                if (math.isfinite(t_rtgt_iqr) and t_rtgt_iqr > 0.0)
                else 1.0
            )

        mig7 = mig7_t0 if tname == "T0_master_3st" else _build_qop_migration_7x7(ie7_t, td["reco_ie7"], t_pass)

        # >= 1 TeV charge mis-ID separately for numu (q_true=-1, pdg=14) and numubar (q_true=+1, pdg=-14)
        m_tev_mumi = t_pass & (tr["E_nu_gev"] >= 1000.0) & (tr["q"] == -1)
        m_tev_mupl = t_pass & (tr["E_nu_gev"] >= 1000.0) & (tr["q"] == +1)
        mis_mumi = (
            float(np.mean(td["charge"][m_tev_mumi] != -1)) if int(np.sum(m_tev_mumi)) > 0 else float("nan")
        )
        mis_mupl = (
            float(np.mean(td["charge"][m_tev_mupl] != +1)) if int(np.sum(m_tev_mupl)) > 0 else float("nan")
        )

        override_by_tier[tname] = {
            "n_truth_bins_30": {
                "eff_ratio_30": eff30,
                "qop_migration_7x7": mig7,
                "qop_migration_7x7_T0": mig7_t0,
                "qop_migration_orientation": "row_stochastic_M_truth_reco",
                "b_nf_pbmag_suppression": round(pb_supp, 6),
                "b_nf_radialw_ratio": round(rw_ratio, 6),
                "r_tgt_syst_scale": round(rtgt_scale, 6),
                "pilot_mc_rel_unc_30": unc30,
            },
            "n_truth_bins_35": {
                "eff_ratio_35": eff35,
                "qop_migration_7x7": mig7,
                "qop_migration_7x7_T0": mig7_t0,
                "qop_migration_orientation": "row_stochastic_M_truth_reco",
                "charge_misid_tev_mumi": round(mis_mumi, 6) if math.isfinite(mis_mumi) else 0.0,
                "charge_misid_tev_mupl": round(mis_mupl, 6) if math.isfinite(mis_mupl) else 0.0,
                "b_nf_pbmag_suppression": round(pb_supp, 6),
                "b_nf_radialw_ratio": round(rw_ratio, 6),
                "r_tgt_syst_scale": round(rtgt_scale, 6),
                "pilot_mc_rel_unc_35": unc35,
            },
        }

    return {
        "schema_version": SCHEMA_VERSION_S226,
        "tiers": list(TIER_NAMES),
        "qop7_bin_labels": list(QOP7_NAMES),
        "qop_migration_orientation": "row_stochastic_M_truth_reco",
        "matched_counts": {
            "genie_pilot_total": int(join_summary["genie_pilot_total"]),
            "genie_vault_matched": int(join_summary["genie_vault_matched"]),
            "match_fraction": round(float(join_summary["match_fraction"]), 6),
            "fluka_pilot_total": int(join_summary["fluka_pilot_total"]),
            "fluka_vault_matched": int(join_summary["fluka_vault_matched"]),
        },
        "override_by_tier": override_by_tier,
    }


def _extract_engine_metrics(res: Mapping[str, Any], n_truth_bins: int) -> dict[str, float]:
    """
    Extract exact inclusive, per-bin, and >1 TeV EW ratio metrics from live WP2
    `MultiCatXsecEngineV2.evaluate_multicat_wp` (`s226_xsec_engine.py:3394-3422`, `L1751-1808`),
    using exact yield-space gradient `1 / n_group` on `cov_res["V_xsec_tot"]` & `identifiable_mask`!
    """
    def _pick(d: Mapping[str, Any], keys: Sequence[str], default: float = float("nan")) -> float:
        for k in keys:
            if k in d and d[k] is not None:
                v = _safe_float(d[k], default=float("nan"))
                if math.isfinite(v):
                    return v
        return default

    cov_res = res.get("cov_res", {}) if isinstance(res.get("cov_res"), Mapping) else {}
    u_tot = cov_res.get("u_tot", res.get("u_tot", {}))
    u_stat = cov_res.get("u_stat", res.get("u_stat", {}))
    if not isinstance(u_tot, Mapping):
        u_tot = {}
    if not isinstance(u_stat, Mapping):
        u_stat = {}
    tikh = res.get("tikhonov", {}) if isinstance(res.get("tikhonov"), Mapping) else {}
    ew = res.get("ew_ratio", res.get("ew_ratios", {}))
    if not isinstance(ew, Mapping):
        ew = {}

    inc_tot = _pick(res, ("rel_xsec_tot_pct", "inc_xsec_rel_pct", "sigma_inc_pct"))
    if not math.isfinite(inc_tot):
        inc_tot = _pick(u_tot, ("rel_xsec_tot_pct", "inc_xsec_rel_pct"))

    inc_stat = _pick(res, ("rel_yield_stat_pct", "inc_stat_rel_pct"))
    if not math.isfinite(inc_stat):
        inc_stat = _pick(u_stat, ("rel_yield_tot_pct", "rel_yield_stat_pct"))

    mean_unreg = _pick(res, ("mean_bin_tot_pct", "mean30_tot", "mean35_tot"))
    if not math.isfinite(mean_unreg):
        mean_unreg = _pick(u_tot, ("mean_bin_xsec_rel_pct", "mean_bin_rel_pct"))

    mean_tikh = _pick(tikh, ("mean_rmse_tot_pct", "opt_mean_rmse_pct"))

    # >1 TeV EW ratio directly from live `ew_ratio["gt1000_GeV"]["tot_rel_pct"]`
    gt1000 = ew.get("gt1000_GeV", ew.get("gt1000", {}))
    if not isinstance(gt1000, Mapping):
        gt1000 = {}
    tev_ew = _pick(gt1000, ("tot_rel_pct", "rel_unc_pct", "ratio_rel_pct"))
    tev_mumi = _pick(gt1000, ("numu_rel_pct",))
    tev_mupl = _pick(gt1000, ("numubar_rel_pct",))

    # Exact yield-space delta-method extraction on `cov_res` (`V_xsec_tot`, `den_tot`, `identifiable_mask`)
    # Bit-identical to `s226_xsec_engine.py:1751-1808` (yield-space gradient g = 1 / N_group)!
    if n_truth_bins == 35 and "V_xsec_tot" in cov_res and "den_tot" in cov_res:
        V_xsec = np.nan_to_num(np.asarray(cov_res["V_xsec_tot"], dtype=np.float64), nan=0.0)
        den = np.asarray(cov_res["den_tot"], dtype=np.float64)
        ident = (
            np.asarray(cov_res["identifiable_mask"], dtype=bool)
            if "identifiable_mask" in cov_res
            else np.ones(35, dtype=bool)
        )
        if V_xsec.shape == (35, 35) and den.shape == (35,):
            idx_nu = [iy * 7 + 3 for iy in range(5) if ident[iy * 7 + 3]]
            idx_nb = [iy * 7 + 4 for iy in range(5) if ident[iy * 7 + 4]]
            n_nu = float(np.sum(den[idx_nu])) if idx_nu else 0.0
            n_nb = float(np.sum(den[idx_nb])) if idx_nb else 0.0
            if n_nu > 0.0 and not math.isfinite(tev_mumi):
                g_m = np.zeros(35, dtype=np.float64)
                g_m[idx_nu] = 1.0 / n_nu
                var_m = max(0.0, float(g_m @ V_xsec @ g_m))
                tev_mumi = 100.0 * math.sqrt(var_m)
            if n_nb > 0.0 and not math.isfinite(tev_mupl):
                g_p = np.zeros(35, dtype=np.float64)
                g_p[idx_nb] = 1.0 / n_nb
                var_p = max(0.0, float(g_p @ V_xsec @ g_p))
                tev_mupl = 100.0 * math.sqrt(var_p)
            if n_nu > 0.0 and n_nb > 0.0 and not math.isfinite(tev_ew):
                g_r = np.zeros(35, dtype=np.float64)
                g_r[idx_nb] = +1.0 / n_nb
                g_r[idx_nu] = -1.0 / n_nu
                var_r = max(0.0, float(g_r @ V_xsec @ g_r))
                tev_ew = 100.0 * math.sqrt(var_r)

    return {
        "inc_tot_pct": inc_tot,
        "inc_stat_pct": inc_stat,
        "mean_unreg_pct": mean_unreg,
        "mean_tikh_pct": mean_tikh,
        "tev_numu_pct": tev_mumi,
        "tev_numubar_pct": tev_mupl,
        "tev_ew_ratio_pct": tev_ew,
    }


def _build_wp4_multicat_wp_spec(
    s226_xe: Any,
    s226_bkg: Any,
    soa_data: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """
    Build a complete live-compatible WP2 `m_eff = 336` MultiCat WP spec strictly inside E_max,
    calling WP2's canonical `build_default_multicat_wp_spec` and attaching the exact
    `E_max`-contained `geom_mask_data` for `HardenedMultiCRBkgEngine.evaluate_wp_background`.
    """
    def _compute_data_geom_mask(ev: Mapping[str, np.ndarray]) -> np.ndarray:
        n = int(len(ev["r_max"]))
        pz0 = np.asarray(ev.get("lead_pz0_gev", ev.get("pz0_gev", np.full(n, np.nan))), dtype=np.float64)
        p0 = np.maximum(np.asarray(ev.get("lead_p0_gev", ev.get("p0_gev", pz0)), dtype=np.float64), 100.0)
        rm = np.asarray(ev["r_max"], dtype=np.float64)
        ri = np.asarray(ev["r_ift"], dtype=np.float64)
        rv = np.asarray(ev["r_vn"], dtype=np.float64)
        th = np.asarray(ev["theta_mrad"], dtype=np.float64)
        xvn = _req_col(ev, ("trk_x_vn", "x_vn", "x_vn_mm"), sanitize_extrap=True)
        yvn = _req_col(ev, ("trk_y_vn", "y_vn", "y_vn_mm"), sanitize_extrap=True)
        xv1 = _req_col(ev, ("x_v1", "x_v1_mm", "trk_x_v1"), sanitize_extrap=True)
        yv1 = _req_col(ev, ("y_v1", "y_v1_mm", "trk_y_v1"), sanitize_extrap=True)
        rt = np.hypot(W_TGT_VN * xvn + W_TGT_V1 * xv1, W_TGT_VN * yvn + W_TGT_V1 * yv1)
        rm_lim = np.minimum(124.9, 102.0 + 2600.0 / p0)
        ok = (
            np.isfinite(pz0) & (pz0 > 100.0)
            & np.isfinite(rm) & (rm < rm_lim)
            & np.isfinite(ri) & (ri < 114.0)
            & np.isfinite(rv) & (rv < 120.0)
            & np.isfinite(th) & (th < 42.0)
            & np.isfinite(rt) & (rt < 114.0)
        )
        if hasattr(s226_bkg, "_pass_down_scint_and_trk_nom"):
            ok = ok & s226_bkg._pass_down_scint_and_trk_nom(ev)
        return ok

    if hasattr(s226_xe, "build_default_multicat_wp_spec"):
        wp_spec = dict(
            s226_xe.build_default_multicat_wp_spec(
                label="WP_S226_MultiCat_4STProj",
                use_336_layout=True,
                enable_safeguards=True,
            )
        )
        wp_spec["geom_mask_data"] = _compute_data_geom_mask(soa_data)
        return wp_spec

    timing_wp = {
        "name": "WP_S226_MultiCat_4STProj",
        "strategy": "GlobalNoRedQ",
        "uses_redq": False,
        "q_hit_mip": 0.35,
        "t2_lo": 3.5,
        "t2_hi": 4.5,
        "t1_lo": 4.0,
        "t1_hi": 4.8,
        "tmax_2h": 19.5,
        "tmax_2h_late": 140.0,
        "tmax_1h": 140.0,
        "rf_notch_2h": 2.5,
        "rf_notch_1h": 1.5,
        "use_cond_tof": True,
        "allow_highq_overflow": True,
        "allow_late_2hit": True,
        "allow_2hit": True,
        "allow_1hit": True,
        "use_bdt_score": False,
    }

    def _geom_ok(ev: Mapping[str, np.ndarray]) -> np.ndarray:
        n = int(len(ev["r_max"]))
        pz0 = np.asarray(ev.get("lead_pz0_gev", ev.get("pz0_gev", np.full(n, np.nan))), dtype=np.float64)
        rmax = np.asarray(ev["r_max"], dtype=np.float64)
        rift = np.asarray(ev["r_ift"], dtype=np.float64)
        rvn = np.asarray(ev["r_vn"], dtype=np.float64)
        th = np.asarray(ev["theta_mrad"], dtype=np.float64)
        ok = (
            np.isfinite(pz0) & (pz0 > 100.0)
            & np.isfinite(rmax) & (rmax < 125.0)
            & np.isfinite(rift) & (rift < 117.0)
            & np.isfinite(rvn) & (rvn < 120.0)
            & np.isfinite(th) & (th < 45.0)
        )
        if "lead_n_layers" in ev:
            ok = ok & (np.asarray(ev["lead_n_layers"], dtype=np.int32) >= 7)
        if "lead_ndof" in ev:
            ok = ok & (np.asarray(ev["lead_ndof"], dtype=np.float64) >= 9.0)
        if "lead_chi2_ndf" in ev:
            ok = ok & (np.asarray(ev["lead_chi2_ndf"], dtype=np.float64) < 15.0)
        if "long_tracks" in ev:
            ok = ok & (np.asarray(ev["long_tracks"], dtype=np.int32) > 0)
        return ok

    def _cat_fn(ev_v: Mapping[str, np.ndarray], **t_kw: Any) -> dict[str, np.ndarray]:
        g_ok = _geom_ok(ev_v)
        # Downstream scintillator + physics trigger requirement matching Vault / WP2
        if hasattr(s226_bkg, "_pass_down_scint_and_trk_nom"):
            d_ok = s226_bkg._pass_down_scint_and_trk_nom(ev_v)
            g_ok = g_ok & d_ok
        tm = s226_bkg.eval_s226_timing_mask(ev_v, timing_wp, **t_kw)
        p_t = np.asarray(tm["pass"], dtype=bool)
        zb_t = np.asarray(tm.get("zb", np.zeros_like(p_t)), dtype=bool)
        t0_t = np.asarray(tm.get("s0", tm.get("t0_quiet", p_t & (~zb_t))), dtype=bool)

        passed = g_ok & p_t
        zb = g_ok & zb_t
        t0q = g_ok & t0_t

        rmax = np.asarray(ev_v["r_max"], dtype=np.float64)
        rift = np.asarray(ev_v["r_ift"], dtype=np.float64)
        rvn = np.asarray(ev_v["r_vn"], dtype=np.float64)
        th = np.asarray(ev_v["theta_mrad"], dtype=np.float64)
        v10 = np.asarray(ev_v.get("v10_q_raw", np.zeros_like(rmax)), dtype=np.float64)
        v11 = np.asarray(ev_v.get("v11_q_raw", np.zeros_like(rmax)), dtype=np.float64)
        v1_sum = np.nan_to_num(v10, nan=0.0) + np.nan_to_num(v11, nan=0.0)

        # 5-Category MultiCat partition strictly inside E_max:
        #   0: Cat 1 Core (r_max<95 & r_ift<95 & r_vn<100 & theta<25)
        #   1: Cat 2a St3Flare (r_max>=95 & r_ift<95 & r_vn<105)
        #   2: Cat 2b InnerShell (r_max<110 & r_ift<110 & r_vn<110, excluding Core/2a)
        #   3: Cat 3a W-Outer Signal (remaining with V1 active)
        #   4: Cat 3b Pb-Wall / Radial B_nf Control (outer with V1 quiet)
        is_core = (rmax < 95.0) & (rift < 95.0) & (rvn < 100.0) & (th < 25.0)
        is_flare = (~is_core) & (rmax >= 95.0) & (rift < 95.0) & (rvn < 105.0)
        is_shell = (~is_core) & (~is_flare) & (rmax < 110.0) & (rift < 110.0) & (rvn < 110.0)
        is_outer = (~is_core) & (~is_flare) & (~is_shell)
        is_c3b = is_outer & (v1_sum < 40.0)

        cid = np.full(len(rmax), -1, dtype=np.int32)
        cid = np.where(passed & is_core, 0, cid)
        cid = np.where(passed & is_flare, 1, cid)
        cid = np.where(passed & is_shell, 2, cid)
        cid = np.where(passed & is_outer & (~is_c3b), 3, cid)
        cid = np.where(passed & is_c3b, 4, cid)
        return {
            "pass": passed,
            "zb": zb,
            "t0_quiet": t0q,
            "cat_id": cid,
            "is_st3_flare": passed & is_flare,
        }

    wp_geom_data = _geom_ok(soa_data)
    m336 = s226_xe.get_s226_336bin_metadata()
    n_base = int(m336["n_base_bins"])

    return {
        "name": "WP_S226_MultiCat_4STProj",
        "label": "WP_S226_MultiCat_4STProj",
        "timing_wp": timing_wp,
        "cat_fn": _cat_fn,
        "use_336_layout": True,
        "reco_bin_fn": s226_xe.build_s226_336bin_base_indices,
        "n_reco_bins": n_base,
        "geom_mask_data": wp_geom_data,
    }


def _call_evaluate_multicat_wp(
    engine: Any,
    wp_spec: Any,
    bkg_result: Any,
    *,
    model: str,
    n_truth_bins: int,
    external_response_override: dict[str, Any] | None,
    run_tikhonov: bool = True,
) -> dict[str, Any]:
    """Invoke WP2 `MultiCatXsecEngineV2.evaluate_multicat_wp` cleanly per Contract 3."""
    fn = engine.evaluate_multicat_wp
    sig = inspect.signature(fn)
    params = sig.parameters
    kwargs: dict[str, Any] = {}
    if "model" in params:
        kwargs["model"] = model
    elif "model_mode" in params:
        kwargs["model_mode"] = model
    if "n_truth_bins" in params:
        kwargs["n_truth_bins"] = int(n_truth_bins)
    if "external_response_override" in params:
        kwargs["external_response_override"] = external_response_override
    if "run_tikhonov" in params:
        kwargs["run_tikhonov"] = bool(run_tikhonov)
    elif "compute_tikhonov" in params:
        kwargs["compute_tikhonov"] = bool(run_tikhonov)
    return fn(wp_spec, bkg_result, **kwargs)


def run_run3_engine_projection(
    soa_data: Mapping[str, np.ndarray],
    soa_fluka: Mapping[str, np.ndarray],
    soa_genie: Mapping[str, np.ndarray],
    meta: Mapping[str, Any],
    hardware_tomo: Mapping[str, Any],
    transfer_payload: Mapping[str, Any],
    *,
    halbach_mode: str = "5d_matched",
    backend: str = "native",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Inject Contract-4 transfer tensors into WP2 `MultiCatXsecEngineV2` for BOTH
    n_truth_bins=30 and n_truth_bins=35 across all 4 tiers (T0/T1/T2/T3) and BOTH
    Model I & Model II, returning table rows (`run3_4st_projection_30_35bin.tsv`) and summary.
    """
    import s226_hardened_bkg_engine as s226_bkg
    import s226_xsec_engine as s226_xe

    # Enforce Contract-3 4-layer blinding guard on Data before touching any WP background
    guard_res = s226_xe.Stage226EnvelopeBlindingGuard.evaluate(soa_data, label="s226_wp4_data")
    if int(guard_res.get("blinding_leaked_data", 1)) != 0:
        raise RuntimeError("BLINDING VIOLATION detected by Stage226EnvelopeBlindingGuard in WP4!")

    bkg_engine = s226_bkg.HardenedMultiCRBkgEngine(
        soa_data, soa_fluka, soa_genie, meta, hardware_tomo
    )
    xsec_engine = s226_xe.MultiCatXsecEngineV2(
        soa_genie,
        meta,
        hardware_tomo,
        halbach_mode=halbach_mode,
        apply_p0013_scale=True,
        backend=backend,
    )

    wp_spec = _build_wp4_multicat_wp_spec(s226_xe, s226_bkg, soa_data)
    bkg_result = bkg_engine.evaluate_wp_background(
        wp_spec,
        wp_geom_mask_data=wp_spec.get("geom_mask_data"),
        wp_cat_fn=wp_spec.get("cat_fn"),
        reco_bin_fn=wp_spec.get("reco_bin_fn"),
        n_reco_bins=wp_spec.get("n_reco_bins"),
    )

    rows: list[dict[str, Any]] = []
    nested: dict[str, dict[str, dict[str, Any]]] = {}
    t0_identity_override_max_diff = float("nan")

    for model in ("model1", "model2"):
        nested[model] = {}
        for tname in TIER_NAMES:
            ov_tier = transfer_payload["override_by_tier"][tname]
            ov30 = None if tname == "T0_master_3st" else ov_tier["n_truth_bins_30"]
            ov35 = None if tname == "T0_master_3st" else ov_tier["n_truth_bins_35"]

            res30 = _call_evaluate_multicat_wp(
                xsec_engine,
                wp_spec,
                bkg_result,
                model=model,
                n_truth_bins=30,
                external_response_override=ov30,
                run_tikhonov=True,
            )
            res35 = _call_evaluate_multicat_wp(
                xsec_engine,
                wp_spec,
                bkg_result,
                model=model,
                n_truth_bins=35,
                external_response_override=ov35,
                run_tikhonov=True,
            )
            m30 = _extract_engine_metrics(res30, 30)
            m35 = _extract_engine_metrics(res35, 35)

            # Fail-closed T0 identity-override parity assertion (< 1e-12 vs ov=None, audit #837/#839!)
            if model == "model1" and tname == "T0_master_3st":
                res35_id = _call_evaluate_multicat_wp(
                    xsec_engine,
                    wp_spec,
                    bkg_result,
                    model=model,
                    n_truth_bins=35,
                    external_response_override=ov_tier["n_truth_bins_35"],
                    run_tikhonov=False,
                )
                m35_id = _extract_engine_metrics(res35_id, 35)
                diffs = [
                    abs(m35_id["inc_tot_pct"] - m35["inc_tot_pct"]),
                    abs(m35_id["mean_unreg_pct"] - m35["mean_unreg_pct"]),
                    abs(m35_id["tev_ew_ratio_pct"] - m35["tev_ew_ratio_pct"]),
                ]
                t0_identity_override_max_diff = float(max(diffs))
                if (not all(math.isfinite(d) for d in diffs)) or t0_identity_override_max_diff >= 1e-12:
                    raise RuntimeError(
                        f"T0 IDENTITY-OVERRIDE PARITY FAILURE (ghost-bin check): "
                        f"diffs={diffs} (max={t0_identity_override_max_diff:.3e} >= 1e-12)"
                    )

            row = {
                "model": model,
                "halbach_mode": halbach_mode,
                "tier": tname,
                "inc_30bin_tot_pct": m30["inc_tot_pct"],
                "inc_30bin_stat_pct": m30["inc_stat_pct"],
                "mean30_unreg_pct": m30["mean_unreg_pct"],
                "mean30_tikh_pct": m30["mean_tikh_pct"],
                "inc_35bin_tot_pct": m35["inc_tot_pct"],
                "mean35_unreg_pct": m35["mean_unreg_pct"],
                "mean35_tikh_pct": m35["mean_tikh_pct"],
                "tev_numu_3m_pct": m35["tev_numu_pct"],
                "tev_numubar_3p_pct": m35["tev_numubar_pct"],
                "tev_ew_ratio_pct": m35["tev_ew_ratio_pct"],
            }
            rows.append(row)
            nested[model][tname] = row

    return rows, {
        "by_model": nested,
        "halbach_mode": halbach_mode,
        "backend": backend,
        "t0_identity_override_max_diff": t0_identity_override_max_diff,
    }


def build_go_nogo_recommendation(
    matched_rows: Sequence[Mapping[str, Any]],
    veto_summary: Mapping[str, float],
    proj_summary: Mapping[str, Any],
    merge_audit: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """
    Issue quantitative Go / Conditional-Go / No-Go recommendation for full Run-3 Data+MC
    4-Station GeoRotation production, including MR3/MR4c prerequisites and Condor CPU-h/EOS budget.
    """
    def _find_metric(tier: str, energy_bin: str = "ge_1000") -> Mapping[str, Any]:
        for r in matched_rows:
            if (
                r["sample"] == "genie_class1"
                and r["nClusters0_bin"] == "all"
                and r["energy_bin"] == energy_bin
                and r["tier"] == tier
            ):
                return r
        return {}

    r_t0_tev = _find_metric("T0_master_3st", "ge_1000")
    r_t1_tev = _find_metric("T1_s16_rot_3st", "ge_1000")
    r_t3_tev = _find_metric("T3_hybrid_43st", "ge_1000")
    r_t3_all = _find_metric("T3_hybrid_43st", "all_ge100")

    sig_t0 = _safe_float(r_t0_tev.get("sigma_qop_iqr68"))
    sig_t1 = _safe_float(r_t1_tev.get("sigma_qop_iqr68"))
    sig_t3 = _safe_float(r_t3_tev.get("sigma_qop_iqr68"))
    gain_vs_t0 = (sig_t0 / sig_t3) if (math.isfinite(sig_t0) and math.isfinite(sig_t3) and sig_t3 > 0.0) else float("nan")
    gain_vs_t1 = (sig_t1 / sig_t3) if (math.isfinite(sig_t1) and math.isfinite(sig_t3) and sig_t3 > 0.0) else float("nan")
    pmis_t3_tev = _safe_float(r_t3_tev.get("p_misid"))
    eff_t3_rel = _safe_float(r_t3_all.get("eff_rel_t0"))

    m1 = proj_summary.get("by_model", {}).get("model1", {})
    ew_t0 = _safe_float(m1.get("T0_master_3st", {}).get("tev_ew_ratio_pct"))
    ew_t1 = _safe_float(m1.get("T1_s16_rot_3st", {}).get("tev_ew_ratio_pct"))
    ew_t3 = _safe_float(m1.get("T3_hybrid_43st", {}).get("tev_ew_ratio_pct"))
    m35_t0 = _safe_float(m1.get("T0_master_3st", {}).get("mean35_tikh_pct"))
    m35_t3 = _safe_float(m1.get("T3_hybrid_43st", {}).get("mean35_tikh_pct"))

    ew_rel_improve_vs_t0 = (
        (ew_t0 - ew_t3) / ew_t0 if (math.isfinite(ew_t0) and math.isfinite(ew_t3) and ew_t0 > 0.0) else 0.0
    )
    m35_rel_improve_vs_t0 = (
        (m35_t0 - m35_t3) / m35_t0 if (math.isfinite(m35_t0) and math.isfinite(m35_t3) and m35_t0 > 0.0) else 0.0
    )
    pb_supp = float(veto_summary.get("b_nf_pbmag_suppression", 1.0))

    # Resource scaling from measured pilot merge audit (default conservative fallback if audit absent)
    if merge_audit and "totals" in merge_audit:
        tot = merge_audit["totals"]
        n_jobs = max(1, int(merge_audit.get("n_shards_merged", 44)))
        wall_per_job_s = float(tot.get("total_wall_s", 0.0)) / float(n_jobs)
        mb_per_job = float(tot.get("shard_size_mb", 0.0)) / float(n_jobs)
    else:
        wall_per_job_s = 720.0
        mb_per_job = 3.0

    # Full Run-3 scaling: 342 GENIE RDOs + 408 FLUKA RDOs (4x50k chunks) + 10,611 Data files
    est_total_jobs = 342 + 408 * 4 + 10611
    est_condor_cpu_h = round((est_total_jobs * wall_per_job_s) / 3600.0, 1)
    est_eos_gb = round((est_total_jobs * mb_per_job) / 1024.0, 2)

    # Quantitative Go / Conditional-Go / No-Go criteria
    strong_physics = (
        (math.isfinite(gain_vs_t0) and gain_vs_t0 >= 1.8)
        and (math.isfinite(gain_vs_t1) and gain_vs_t1 >= 1.3)
        and (math.isfinite(pmis_t3_tev) and pmis_t3_tev < 0.005)
        and (math.isfinite(eff_t3_rel) and eff_t3_rel >= 0.95)
        and (ew_rel_improve_vs_t0 >= 0.20 or m35_rel_improve_vs_t0 >= 0.10)
    )
    moderate_physics = (
        (math.isfinite(gain_vs_t0) and gain_vs_t0 >= 1.3)
        or (ew_rel_improve_vs_t0 >= 0.10)
        or (pb_supp <= 0.60)
    )

    # Note: Because MR3 (0051 reduced_charge) + MR4c (CaloNu blinding) are mandatory before
    # touching real Run-3 Data RDOs, a strong physics pass issues CONDITIONAL_GO on Data
    # (and GO on MC24), or GO once prerequisites are merged!
    if strong_physics:
        verdict = "CONDITIONAL_GO"
        rationale = (
            f"Hybrid-43ST achieves {gain_vs_t0:.2f}x (>=1 TeV sigma_qop gain vs Master 3ST) "
            f"and {gain_vs_t1:.2f}x vs Rot 3ST with eff_rel_T0={eff_t3_rel:.4f}, "
            f"P_misID(>1 TeV)={100.0 * pmis_t3_tev:.3f}%, B_nf_PbMag factor={pb_supp:.3f}, "
            f"and >1 TeV EW ratio gain={100.0 * ew_rel_improve_vs_t0:.1f}%. "
            f"Full Run-3 Data+MC production is recommended immediately after integrating "
            f"MR3 (0051 reduced_charge) and MR4c (CaloNu blinding) into exp_stage16_kf_merge_fix."
        )
    elif moderate_physics:
        verdict = "CONDITIONAL_GO"
        rationale = (
            f"Hybrid-43ST provides measurable gain (TeV sigma_qop {gain_vs_t0:.2f}x vs T0, "
            f"B_nf_PbMag factor={pb_supp:.3f}, >1 TeV EW gain={100.0 * ew_rel_improve_vs_t0:.1f}%). "
            f"Recommend targeted high-energy / MC24 deployment pending MR3 + MR4c integration."
        )
    else:
        verdict = "NO_GO"
        rationale = (
            f"Hybrid-43ST gain over Rot 3ST does not justify full Run-3 reprocessing "
            f"(gain_vs_t0={gain_vs_t0:.2f}x, gain_vs_t1={gain_vs_t1:.2f}x, "
            f"eff_rel_t0={eff_t3_rel:.4f}); keep Rot 3ST as primary production target."
        )

    return {
        "verdict": verdict,
        "rationale": rationale,
        "prerequisites": ["MR3_0051_redq", "MR4c_calonu_blinding"],
        "metrics": {
            "tev_qop_gain_t3_vs_t0": round(gain_vs_t0, 4) if math.isfinite(gain_vs_t0) else None,
            "tev_qop_gain_t3_vs_t1": round(gain_vs_t1, 4) if math.isfinite(gain_vs_t1) else None,
            "tev_pmisid_t3_pct": round(100.0 * pmis_t3_tev, 4) if math.isfinite(pmis_t3_tev) else None,
            "eff_t3_rel_t0_all": round(eff_t3_rel, 4) if math.isfinite(eff_t3_rel) else None,
            "b_nf_pbmag_suppression": round(pb_supp, 4),
            "tev_ew_ratio_t0_m1_pct": round(ew_t0, 3) if math.isfinite(ew_t0) else None,
            "tev_ew_ratio_t1_m1_pct": round(ew_t1, 3) if math.isfinite(ew_t1) else None,
            "tev_ew_ratio_t3_m1_pct": round(ew_t3, 3) if math.isfinite(ew_t3) else None,
            "tev_ew_rel_improvement_pct": round(100.0 * ew_rel_improve_vs_t0, 2),
            "mean35_tikh_rel_improvement_pct": round(100.0 * m35_rel_improve_vs_t0, 2),
        },
        "measured_pilot_wall_per_job_s": round(wall_per_job_s, 1),
        "measured_pilot_mb_per_job": round(mb_per_job, 3),
        "est_condor_cpu_h": est_condor_cpu_h,
        "est_eos_gb": est_eos_gb,
    }


# ---------------------------------------------------------------------------
# 5. Publication-Grade 300-dpi Plots (mathtext \mathrm{} only, no LaTeX text macro)
# ---------------------------------------------------------------------------

TIER_COLORS: dict[str, str] = {
    "T0_master_3st": "#4d4d4d",
    "T1_s16_rot_3st": "#1f77b4",
    "T2_s16_rot_4st_naive": "#ff7f0e",
    "T3_hybrid_43st": "#2ca02c",
}
TIER_MARKERS: dict[str, str] = {
    "T0_master_3st": "s",
    "T1_s16_rot_3st": "^",
    "T2_s16_rot_4st_naive": "D",
    "T3_hybrid_43st": "o",
}


def _configure_mpl_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.labelsize": 11.0,
            "legend.fontsize": 9.0,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def plot_fig1_qop_and_misid(
    matched_rows: Sequence[Mapping[str, Any]],
    out_path: Path,
) -> None:
    """Fig 1: 4ST vs 3ST q/p resolution (with Stage 16 Gluckstern curves) & Charge Mis-ID."""
    _configure_mpl_style()
    e_bins = ("100_300", "300_600", "600_1000", "1000_2000", "ge_2000")
    e_centers = np.array([180.0, 425.0, 775.0, 1400.0, 2600.0], dtype=np.float64)

    lookup = {
        (r["tier"], r["energy_bin"]): r
        for r in matched_rows
        if r["sample"] == "genie_class1" and r["nClusters0_bin"] == "all"
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), constrained_layout=True)

    # Analytic Gluckstern curves (exact Stage 16 unified equations)
    p_grid = np.geomspace(100.0, 3500.0, 200)
    ax1.plot(
        p_grid,
        100.0 * gluckstern_rel_3st(p_grid),
        "--",
        color="#1f77b4",
        alpha=0.55,
        lw=1.4,
        label=r"Stage 16 Gluckstern $\delta_{\mathrm{3ST}}(p)$",
    )
    ax1.plot(
        p_grid,
        100.0 * gluckstern_rel_4st(p_grid),
        ":",
        color="#2ca02c",
        alpha=0.75,
        lw=1.6,
        label=r"Stage 16 Gluckstern $\delta_{\mathrm{4ST}}(p)$",
    )

    for tname in TIER_NAMES:
        ys_qop = []
        ys_mis = []
        yerr_lo = []
        yerr_hi = []
        for eb in e_bins:
            r = lookup.get((tname, eb), {})
            ys_qop.append(100.0 * _safe_float(r.get("sigma_qop_iqr68")))
            pm = 100.0 * _safe_float(r.get("p_misid"))
            plo = 100.0 * _safe_float(r.get("p_misid_lo68"))
            phi = 100.0 * _safe_float(r.get("p_misid_hi68"))
            ys_mis.append(pm)
            yerr_lo.append(max(0.0, pm - plo) if math.isfinite(pm) and math.isfinite(plo) else 0.0)
            yerr_hi.append(max(0.0, phi - pm) if math.isfinite(pm) and math.isfinite(phi) else 0.0)

        ax1.plot(
            e_centers,
            ys_qop,
            marker=TIER_MARKERS[tname],
            color=TIER_COLORS[tname],
            lw=2.0,
            ms=6.0,
            label=TIER_LABELS[tname],
        )
        ax2.errorbar(
            e_centers,
            np.maximum(np.asarray(ys_mis, dtype=np.float64), 1e-3),
            yerr=[yerr_lo, yerr_hi],
            marker=TIER_MARKERS[tname],
            color=TIER_COLORS[tname],
            lw=1.9,
            ms=5.5,
            capsize=3.0,
            label=TIER_LABELS[tname],
        )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"Truth $E_{\nu}$ slice center [GeV]")
    ax1.set_ylabel(r"$\mathrm{IQR}_{68}[p_{\mu,\mathrm{true}}\,\Delta(q/p)]$ [%]")
    ax1.set_title("Matched GENIE Class 1 Curvature Resolution")
    ax1.legend(loc="upper left", frameon=True)

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel(r"Truth $E_{\nu}$ slice center [GeV]")
    ax2.set_ylabel(r"Charge Mis-ID $P_{\mathrm{misID}}$ [%]")
    ax2.set_title("Matched GENIE Class 1 Charge Mis-ID (68% CP)")
    ax2.legend(loc="upper left", frameon=True)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig2_hybrid_nclusters0_guard(
    matched_rows: Sequence[Mapping[str, Any]],
    ablation_rows: Sequence[Mapping[str, Any]],
    out_path: Path,
) -> None:
    """Fig 2: nClusters0 shower-splash stratification & Hybrid-43ST vs Hard-Drop ablation."""
    _configure_mpl_style()
    nc_keys = ("le_12", "13_30", "gt_30")
    nc_labels = (r"$N_{\mathrm{cl},0} \leq 12$", r"$13 \leq N_{\mathrm{cl},0} \leq 30$", r"$N_{\mathrm{cl},0} > 30$")

    lookup = {
        (r["tier"], r["nClusters0_bin"]): r
        for r in matched_rows
        if r["sample"] == "genie_class1" and r["energy_bin"] == "ge_1000"
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.1), constrained_layout=True)

    x = np.arange(len(nc_keys), dtype=np.float64)
    width = 0.20
    for idx_t, tname in enumerate(TIER_NAMES):
        vals = [100.0 * _safe_float(lookup.get((tname, nk), {}).get("p_misid"), default=0.0) for nk in nc_keys]
        ax1.bar(
            x + (idx_t - 1.5) * width,
            vals,
            width=width,
            color=TIER_COLORS[tname],
            label=TIER_LABELS[tname],
            alpha=0.88,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(nc_labels)
    ax1.set_ylabel(r"$P_{\mathrm{misID}}$ ($E_{\nu} \geq 1$ TeV) [%]")
    ax1.set_title(r"IFT Shower-Splash Guard by $N_{\mathrm{cl},0}$ Stratum")
    ax1.legend(loc="upper left", frameon=True)

    # Panel 2: Key ablation steps (efficiency vs T0 and >=1 TeV sigma_qop)
    keep_steps = (
        ("01_T0_master_3st", "T0 Master 3ST"),
        ("02_T1_s16_rot_3st", "T1 Rot 3ST"),
        ("03_T2_naive_4st_rmax4st", "T2 Naive 4ST"),
        ("08_4ST_Clean_HardDrop_noFallback", "4ST-Clean Only\n(Hard Drop)"),
        ("09_T3_Hybrid43ST_with_3ST_Fallback_0p19GeV", "T3 Hybrid-43ST\n(+3ST Fallback)"),
        ("10_T3_Hybrid43ST_plus_Sq_ge_2p0_SignGuard", "T3 + S_q >= 2"),
    )
    ab_map = {r["ablation_step"]: r for r in ablation_rows}
    labels_ab = [lbl for _, lbl in keep_steps]
    effs = [100.0 * _safe_float(ab_map.get(k, {}).get("eff_vs_t0_all"), default=0.0) for k, _ in keep_steps]
    iqrs = [100.0 * _safe_float(ab_map.get(k, {}).get("sigma_qop_iqr68_tev"), default=0.0) for k, _ in keep_steps]

    y_pos = np.arange(len(keep_steps), dtype=np.float64)
    ax2.barh(y_pos - 0.18, effs, height=0.34, color="#1f77b4", alpha=0.82, label="Eff. rel. to T0 (All) [%]")
    ax2.barh(y_pos + 0.18, iqrs, height=0.34, color="#2ca02c", alpha=0.82, label=r"$\sigma(q/p)$ $\mathrm{IQR}_{68}$ ($\geq 1$ TeV) [%]")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels_ab)
    ax2.invert_yaxis()
    ax2.set_xlabel("Percentage [%]")
    ax2.set_title("Hybrid-43ST Cut Ablation & Seamless Fallback")
    ax2.legend(loc="lower right", frameon=True)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig3_b_nu_nf_instation0_veto(
    ev_g: Mapping[str, Any],
    veto_rows: Sequence[Mapping[str, Any]],
    out_path: Path,
) -> None:
    """Fig 3: B_nu_nf longitudinal z_mm vertex veto via inSt0_4st >= 4 && z0_4st < -1500."""
    _configure_mpl_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), constrained_layout=True)

    if ev_g["n"] > 0:
        tr = ev_g["truth"]
        dg = ev_g["diag"]
        t3_acc = ev_g["tiers"]["T3_hybrid_43st"]["pass_acc"]
        z = tr["z_mm"]
        gcls = tr["genie_class"]
        m_c1 = t3_acc & (gcls == 1) & np.isfinite(z)
        m_nf = t3_acc & (gcls == 2) & np.isfinite(z)
        bins_z = np.linspace(-3100.0, 500.0, 73)

        ax1.hist(
            z[m_c1 & dg["is_4st_clean"]],
            bins=bins_z,
            histtype="step",
            lw=2.0,
            color="#2ca02c",
            label="Class 1 Fiducial W (4ST-Clean)",
        )
        ax1.hist(
            z[m_nf & dg["is_4st_clean"]],
            bins=bins_z,
            histtype="step",
            lw=2.0,
            color="#d62728",
            label=r"$B_{\nu,\mathrm{nf}}$ (4ST-Clean)",
        )
        ax1.hist(
            z[m_nf & dg["is_3st_fallback"]],
            bins=bins_z,
            histtype="step",
            lw=1.8,
            ls="--",
            color="#ff7f0e",
            label=r"$B_{\nu,\mathrm{nf}}$ (3ST-Fallback)",
        )
        ax1.axvline(-1920.0, color="black", ls=":", lw=1.4, label=r"W exit ($z = -1920$ mm)")
        ax1.axvline(-1695.0, color="#7f7f7f", ls="-.", lw=1.2, label=r"Pb block ($z = -1695$ mm)")
        ax1.set_yscale("log")
        ax1.set_xlabel(r"Truth vertex $z_{\mathrm{truth}}$ [mm]")
        ax1.set_ylabel("Matched Pilot Events / 50 mm")
        ax1.set_title(r"Longitudinal Vertex Separation ($4\mathrm{ST}$-Clean vs $3\mathrm{ST}$-Fallback)")
        ax1.legend(loc="upper right", frameon=True)

    zone_order = (
        ("Class1_Fiducial_W", "Class 1\nFiducial W"),
        ("B_nf_RadialW_z_le_m1920_r_ge_100", "B_nf\nRadial W"),
        ("B_nf_PbBlock_m1920_to_m1650", "B_nf\nPb Block"),
        ("B_nf_VetoDipole0_m1650_to_m500", "B_nf\nVeto/Dipole0"),
        ("B_nf_Downstream_gt_m500", "B_nf\nz > -500"),
    )
    vmap = {r["vertex_zone"]: r for r in veto_rows}
    xz = np.arange(len(zone_order), dtype=np.float64)
    w = 0.25
    f_bs = [100.0 * _safe_float(vmap.get(k, {}).get("frac_inst0_gt0"), default=0.0) for k, _ in zone_order]
    f_tp = [100.0 * _safe_float(vmap.get(k, {}).get("frac_4st_topo_pass"), default=0.0) for k, _ in zone_order]
    f_cl = [100.0 * _safe_float(vmap.get(k, {}).get("frac_4st_clean"), default=0.0) for k, _ in zone_order]

    ax2.bar(xz - w, f_bs, width=w, color="#9467bd", alpha=0.82, label=r"$\mathrm{inSt0} > 0$ (incl. backscatter)")
    ax2.bar(xz, f_tp, width=w, color="#1f77b4", alpha=0.82, label=r"$N_{\mathrm{hits,St0}} \geq 4 \wedge z_0 < -1500$")
    ax2.bar(xz + w, f_cl, width=w, color="#2ca02c", alpha=0.88, label="4ST-Clean (Hybrid-43ST)")
    ax2.set_xticks(xz)
    ax2.set_xticklabels([lbl for _, lbl in zone_order])
    ax2.set_ylim(0.0, 108.0)
    ax2.set_ylabel("Fraction of T3-Accepted Events [%]")
    ax2.set_title(r"4ST Vertex Veto & Backscatter Leakage by $z$ Zone")
    ax2.legend(loc="upper right", frameon=True)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig4_run3_30_35bin_projection(
    proj_rows: Sequence[Mapping[str, Any]],
    out_path: Path,
) -> None:
    """Fig 4: Full Run-3 MultiCatXsecEngineV2 30-bin, 35-bin, and >1 TeV EW Ratio Projection."""
    _configure_mpl_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), constrained_layout=True)

    m1 = {r["tier"]: r for r in proj_rows if r["model"] == "model1"}
    m2 = {r["tier"]: r for r in proj_rows if r["model"] == "model2"}
    short_lbls = ["T0\nMaster 3ST", "T1\nRot 3ST", "T2\nNaive 4ST", "T3\nHybrid-43ST"]
    x = np.arange(len(TIER_NAMES), dtype=np.float64)
    w = 0.24

    inc_m1 = [_safe_float(m1.get(t, {}).get("inc_30bin_tot_pct"), default=0.0) for t in TIER_NAMES]
    m30_m1 = [_safe_float(m1.get(t, {}).get("mean30_tikh_pct"), default=0.0) for t in TIER_NAMES]
    m35_m1 = [_safe_float(m1.get(t, {}).get("mean35_tikh_pct"), default=0.0) for t in TIER_NAMES]

    ax1.bar(x - w, inc_m1, width=w, color="#4d4d4d", alpha=0.85, label=r"Inclusive $\sigma_{\mathrm{inc}}$ (Model I)")
    ax1.bar(x, m30_m1, width=w, color="#1f77b4", alpha=0.85, label=r"Mean 30-bin Tikhonov $\overline{\sigma_{30}}$")
    ax1.bar(x + w, m35_m1, width=w, color="#2ca02c", alpha=0.88, label=r"Mean 35-bin Tikhonov $\overline{\sigma_{35}}$")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_lbls)
    ax1.set_ylabel("Relative Cross-Section Uncertainty [%]")
    ax1.set_title("Run-3 Projected Inclusive, 30-Bin & 35-Bin Precision")
    ax1.legend(loc="upper right", frameon=True)

    tev_mumi = [_safe_float(m1.get(t, {}).get("tev_numu_3m_pct"), default=0.0) for t in TIER_NAMES]
    tev_mupl = [_safe_float(m1.get(t, {}).get("tev_numubar_3p_pct"), default=0.0) for t in TIER_NAMES]
    tev_ew_m1 = [_safe_float(m1.get(t, {}).get("tev_ew_ratio_pct"), default=0.0) for t in TIER_NAMES]
    tev_ew_m2 = [_safe_float(m2.get(t, {}).get("tev_ew_ratio_pct"), default=0.0) for t in TIER_NAMES]

    w2 = 0.20
    ax2.bar(x - 1.5 * w2, tev_mumi, width=w2, color="#1f77b4", alpha=0.82, label=r"$>1$ TeV $\nu_{\mu}$ (3-)")
    ax2.bar(x - 0.5 * w2, tev_mupl, width=w2, color="#ff7f0e", alpha=0.82, label=r"$>1$ TeV $\bar{\nu}_{\mu}$ (3+)")
    ax2.bar(x + 0.5 * w2, tev_ew_m1, width=w2, color="#2ca02c", alpha=0.88, label=r"$>1$ TeV EW Ratio (Model I)")
    ax2.bar(x + 1.5 * w2, tev_ew_m2, width=w2, color="#9467bd", alpha=0.82, label=r"$>1$ TeV EW Ratio (Model II)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_lbls)
    ax2.set_ylabel("Relative Uncertainty [%]")
    ax2.set_title(r"Run-3 Projected $>1$ TeV $\sigma(\bar{\nu}_{\mu})/\sigma(\nu_{\mu})$ EW Ratio")
    ax2.legend(loc="upper right", frameon=True)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Atomic Output Writers & CLI Entry Point
# ---------------------------------------------------------------------------

def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp_{path.name}")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_tsv_atomic(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp_{path.name}")
    if not rows:
        tmp.write_text("", encoding="utf-8")
        os.replace(tmp, path)
        return
    cols = list(rows[0].keys())
    lines = ["\t".join(cols)]
    for r in rows:
        vals = []
        for c in cols:
            v = r.get(c, "")
            if isinstance(v, float):
                vals.append("nan" if not math.isfinite(v) else f"{v:.6g}")
            else:
                vals.append(str(v))
        lines.append("\t".join(vals))
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Stage 226 WP4 Matched-Event 4ST vs 3ST GeoRotation Pilot Analyzer, "
            "Hybrid-43ST Suite, Contract-4 Transfer Tensor Exporter & Run-3 30/35-Bin Projector"
        )
    )
    ap.add_argument("--pilot-root", type=Path, default=DEFAULT_PILOT_ROOT)
    ap.add_argument("--pilot-audit-json", type=Path, default=DEFAULT_PILOT_AUDIT)
    ap.add_argument("--soa-dir", type=Path, default=DEFAULT_SOA_DIR)
    ap.add_argument("--hardware-tomo-json", type=Path, default=DEFAULT_HARDWARE_TOMO_JSON)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--halbach-mode", choices=["conservative", "5d_matched"], default="5d_matched")
    ap.add_argument("--backend", choices=["native", "cupy"], default="native")
    ap.add_argument("--n-boot", type=int, default=200)
    return ap.parse_args()


def main() -> int:
    t_start = time.monotonic()
    args = parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Load merged WP4 pilot ROOT (MC-only hard-asserted!) & Contract-1 SoA cache (schema 22601!)
    pilot = load_pilot_merged_root(args.pilot_root)
    soa_data, soa_fluka, soa_genie, meta = load_s226_soa_cache(args.soa_dir)

    if not args.hardware_tomo_json.is_file():
        raise FileNotFoundError(f"Missing Contract-2 hardware tomography JSON: {args.hardware_tomo_json}")
    hardware_tomo = json.loads(args.hardware_tomo_json.read_text(encoding="utf-8"))
    if int(hardware_tomo.get("blinding_leaked_data", 1)) != 0:
        raise RuntimeError("BLINDING VIOLATION: hardware_tomo.blinding_leaked_data != 0")

    merge_audit = (
        json.loads(args.pilot_audit_json.read_text(encoding="utf-8"))
        if args.pilot_audit_json.is_file()
        else None
    )

    # 2) Exact (run, eventID) matched join + MeV->GeV unit verification (< 10% median error)
    matched_g, matched_f, join_summary = join_pilot_with_soa(pilot, soa_genie, soa_fluka)

    # 3) Evaluate T0 / T1 / T2 / T3 (Hybrid-43ST + 6 new cuts) on matched GENIE & FLUKA
    ev_g = evaluate_tiers_on_matched(matched_g, is_genie=True)
    ev_f = evaluate_tiers_on_matched(matched_f, is_genie=False)

    matched_rows = compute_matched_metrics(ev_g, ev_f)
    ablation_rows = compute_hybrid_43st_ablation(ev_g)
    veto_rows, veto_summary = compute_b_nu_nf_z_veto(ev_g)

    # 4) Build Contract-4 transfer tensors (`transfer_tensors_4st.json`)
    transfer_payload = build_contract4_transfer_tensors(
        ev_g, veto_summary, join_summary, n_boot=args.n_boot
    )

    # 5) Inject into WP2 `MultiCatXsecEngineV2` for 30-bin & 35-bin Run-3 projection
    proj_rows, proj_summary = run_run3_engine_projection(
        soa_data,
        soa_fluka,
        soa_genie,
        meta,
        hardware_tomo,
        transfer_payload,
        halbach_mode=args.halbach_mode,
        backend=args.backend,
    )

    # 6) Quantitative Go/No-Go Recommendation (with MR3/MR4c prerequisites & CPU-h/EOS budget)
    go_nogo = build_go_nogo_recommendation(matched_rows, veto_summary, proj_summary, merge_audit)
    transfer_payload["go_nogo_recommendation"] = go_nogo

    # 7) Export ALL 10 deliverables atomically
    _write_json_atomic(out_dir / "transfer_tensors_4st.json", transfer_payload)
    _write_tsv_atomic(out_dir / "pilot_matched_metrics.tsv", matched_rows)
    _write_tsv_atomic(out_dir / "hybrid_43st_ablation.tsv", ablation_rows)
    _write_tsv_atomic(out_dir / "b_nu_nf_z_veto.tsv", veto_rows)
    _write_tsv_atomic(out_dir / "run3_4st_projection_30_35bin.tsv", proj_rows)

    plot_fig1_qop_and_misid(matched_rows, out_dir / "fig1_4st_vs_3st_qop_and_misid.png")
    plot_fig2_hybrid_nclusters0_guard(matched_rows, ablation_rows, out_dir / "fig2_hybrid_43st_nclusters0_guard.png")
    plot_fig3_b_nu_nf_instation0_veto(ev_g, veto_rows, out_dir / "fig3_b_nu_nf_instation0_veto.png")
    plot_fig4_run3_30_35bin_projection(proj_rows, out_dir / "fig4_run3_30_35bin_and_tev_ew_projection.png")

    wall_s = round(time.monotonic() - t_start, 3)
    summary = {
        "tool": "s226_4st_pilot_analyzer",
        "schema_version": SCHEMA_VERSION_S226,
        "is_mc_only_pilot": True,
        "blinding_leaked_data": 0,
        "pilot_root": str(args.pilot_root),
        "soa_dir": str(args.soa_dir),
        "hardware_tomo_json": str(args.hardware_tomo_json),
        "halbach_mode": args.halbach_mode,
        "backend": args.backend,
        "wall_s": wall_s,
        "join_summary": join_summary,
        "b_nu_nf_z_veto_summary": veto_summary,
        "run3_projection": proj_summary,
        "go_nogo_recommendation": go_nogo,
        "deliverables": [
            "summary.json",
            "transfer_tensors_4st.json",
            "pilot_matched_metrics.tsv",
            "hybrid_43st_ablation.tsv",
            "b_nu_nf_z_veto.tsv",
            "run3_4st_projection_30_35bin.tsv",
            "fig1_4st_vs_3st_qop_and_misid.png",
            "fig2_hybrid_43st_nclusters0_guard.png",
            "fig3_b_nu_nf_instation0_veto.png",
            "fig4_run3_30_35bin_and_tev_ew_projection.png",
        ],
    }
    _write_json_atomic(out_dir / "summary.json", summary)

    print(
        f"[s226_4st_pilot_analyzer] DONE in {wall_s:.2f}s | verdict={go_nogo['verdict']} | "
        f"out_dir={out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
