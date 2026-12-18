#!/usr/bin/env python3
"""
s227_unified_bkg_engine.py — Stage 227 WP3 (R2 Audit-Hardened & Canonical Contract Locked):
Collaboration-Rigor, Selection-Rule-Agnostic 9-Class Background Estimation Engine,
5-Layer Fail-Closed `Stage227AtlasBlindingGuard`, Dual-Format Canonical Schema 22701
SoA Loader, PRD-2 / INT-6 Baseline Reproducer, Exact + Bug-Fixed Ben `GeoBkgSim`
Method A Reproducer, `Q_raw` vs `Q_red` Audit, `335.92 fb^-1` MC Normalizer, and
Honest 100x+ Math Helper.

Strict Stage 227 Invariants:
  1. Single-CPU-core discipline (`OMP/OPENBLAS/MKL/NUMEXPR/VECLIB/NUMBA = "1"`) set
     BEFORE importing NumPy / SciPy / CuPy / PyTorch.
  2. Strict IEEE-754 FP64 everywhere; zero `import ROOT`; `_release_gpu_pools()`
     strictly outside nested GPU frames (`try/finally`).
  3. Strict `cupy` or `native` backend for `TimingBkgLikelihoodCore.hpp` via
     `timing_bkg_likelihood_fast` (NO silent SciPy fallback!).
  4. Fail-closed 5-layer blinding firewall (`v2.0-stage219-strict+s227-atlas-L5`)
     synced bit-for-bit with WP1 `s227_fast_soa_builder.cxx` (incl. bits 28/29/30,
     legacy `FLAG_EXT_BLINDED_NOPS23 = 1 << 13`, `tim_q_match` superset, all 4
     `ps0/1` cross-pairs, non-finite `q_raw/q_red` fail-closed, Vault L2-L4 mask
     vs Tier-2A/2B hard-drop, vectorized `vetogm_calib["runs"]` lookup).
  5. Primary flagship `charge_mode="q_raw"` enforces `zero_reduced_charge_global_enforced=True`;
     legacy `charge_mode="q_red_prd"` follows exact `TimingBlindingGuard.h:471-494`
     sentinel rules strictly for L1-L3 blinding, WP0 PRD/INT reproduction, and
     explicit `Q_raw` vs `Q_red` delta audits.
"""

from __future__ import annotations

import os

# Enforce strict 1-CPU-core discipline BEFORE importing NumPy / SciPy / CuPy / PyTorch!
for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_env_k] = "1"

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/xcheng_s227_cache/cupy_cache")

import atexit
import gc
import json
import math
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
from scipy.special import erf
from scipy.stats import chi2 as scipy_chi2

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import timing_blinding_guard as tbg
import timing_bkg_likelihood as tbl_frozen
import timing_bkg_likelihood_fast as tbl_fast
from s227_mfmc_geom_muon import (
    FNB_X_MAX_MM,
    FNB_X_MIN_MM,
    FNB_Y_MAX_MM,
    FNB_Y_MIN_MM,
    GEOMDB_CAD,
    MFMCGeomMuonEngine,
    N_ANALYSIS_BINS,
    SCHEMA_VERSION,
    VN_CENTER_X_MM,
    VN_CENTER_Y_MM,
    _assign_analysis_bin_30,
    _configure_strict_fp64_torch,
    _get_vn_edges_from_calib,
    _release_gpu_pools,
    leff_profile_ul,
    mc_gamma_poisson_ul,
)

# ---------------------------------------------------------------------------
# 1. Schema 22701 Canonical Constants, Bitmasks, Region IDs & Envelopes (#959)
# ---------------------------------------------------------------------------

BLINDING_GUARD_VERSION = "v2.0-stage219-strict+s227-atlas-L5"
T_BCID_NS = 1000.0 / 40.07897  # 24.950740999581576 ns
RF_COMB_K = np.arange(1, 7, dtype=np.float64)
Z_ONE_SIDED_90 = 1.2815515655446004  # exact Phi^{-1}(0.90)
RUN3_TOTAL_LUMI_INVFB = 335.92
CALONU_2024_LUMI_FRAC = 70.03 / RUN3_TOTAL_LUMI_INVFB  # 0.208472

# Canonical Schema 22701 `flags_s227` bitmask (Synced 1:1 with WP1 s227_fast_soa_builder.cxx!)
FLAG_IS_MC = 1 << 0
FLAG_IS_COLL = 1 << 1
FLAG_HAS_RED = 1 << 2
FLAG_DOWN_VALID = 1 << 3
FLAG_VN0_VALID = 1 << 4
FLAG_VN1_VALID = 1 << 5
FLAG_PROMPT_BOTH_FITS = 1 << 6
FLAG_HAS_VETOGM = 1 << 7
FLAG_VETOGM_ACTIVE = 1 << 8
FLAG_DEAD_VN_HV = 1 << 9
FLAG_PASS_DOWN_SCINT_NOM = 1 << 10
FLAG_PASS_KIN_SR_NOM = 1 << 11
FLAG_IN_EMAX = 1 << 12
FLAG_IN_E_ATLAS = 1 << 13
FLAG_IS_CALONU_RUN = 1 << 14
FLAG_IS_P0013 = 1 << 15
FLAG_BLIND_L2 = 1 << 16
FLAG_BLIND_L3 = 1 << 17
FLAG_BLIND_L4 = 1 << 18
FLAG_IS_W1_PROMPT2H = 1 << 19
FLAG_IS_W2_NEGMIRROR = 1 << 20
FLAG_IS_W3_VETOGM_PROMPT = 1 << 21
FLAG_IS_W4_1HIT_PROMPT = 1 << 22
FLAG_IS_W5_LEGACY_CR = 1 << 23
FLAG_IS_EMPTY_BCID = 1 << 24
FLAG_IS_UNP_B1 = 1 << 25
FLAG_IS_UNP_B2 = 1 << 26
FLAG_IS_BCK_TRACKING = 1 << 27
FLAG_DOWN_NOPS23_VALID = 1 << 28
FLAG_BLINDED_NOPS23 = 1 << 29
FLAG_HAS_CALIBRATED_TIME = 1 << 30

# Legacy Stage 226 `flags_ext` NoPS23 blinding sentinel bit (OR'd alongside bit 29!)
FLAG_EXT_BLINDED_NOPS23 = 1 << 13

# Region IDs (Schema 22701 + Stage 226 parity)
REG_NONE = 0
REG_KIN_SR = 1
REG_CR_GEOM_OUTER = 2
REG_CR_GEOM_HITHETA = 3
REG_CR_EDGE_VN = 4
REG_NONCOLL_B1 = 5
REG_NONCOLL_UNP = 6
REG_NONCOLL_EMP = 7
REG_CR_LOWPZ = 8
REG_RELAXED_SR_ONLY = 9
REG_COSMIC = 10
REG_CR_LOWPZ_OUTER = 11
REG_CR_HALO_VN = 12
REG_CR_LOWPZ_EDGE = 13
REG_CR_ULTRALOWPZ = 14
REG_VR_OUTER_ATLAS = 15

E_MAX_BOUNDS = dict(
    pz0_min=100.0, n_layers_min=7, ndof_min=9.0, chi2_ndf_max=15.0,
    r_max_max=125.0, r_ift_max=118.0, r_vn_max=120.0, theta_max=45.0,
)
E_ATLAS_BOUNDS = dict(
    pz0_min=45.0, n_layers_min=6, ndof_min=6.0, chi2_ndf_max=20.0,
    r_max_max=165.0, r_ift_max=155.0, r_vn_max=165.0, theta_max=85.0,
)

FORBIDDEN_REDQ_COLUMNS = frozenset({"q0_red", "q1_red", "vn0_red_q_in", "vn1_red_q_in"})

ALL_9_BKG_NAMES: tuple[str, ...] = (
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

NON_NU_BKG_NAMES: tuple[str, ...] = (
    "B_geom",
    "B_ineff",
    "B_nh",
    "B_cosmic",
    "B_beamgas_noncoll",
    "B_acc_timing",
    "B_fake_sec",
)

NU_BKG_NAMES: tuple[str, ...] = ("B_nu_nf", "B_nu_ot")

PRD_TAB8_REFERENCE: dict[str, float] = {
    "B_nu_nf": 36.23,
    "B_nu_e": 6.15,
    "B_nu_tau": 0.70,
    "B_nu_nc": 11.09,
    "B_nu_ot": 17.94,
    "B_nu_total": 54.17,
    "B_geom": 0.034,
    "B_nh": 2.37e-3,
    "B_ineff": 2.3e-6,
    "int_fig14_calonu_leakage": 3.55e-8,
    "prd_data_zone_a_2022_2024": 868.0,
}

PERIOD_2022 = 0
PERIOD_2023 = 1
PERIOD_2024_PRE = 2
PERIOD_2024_CALO = 3
PERIOD_2024_POST = 4
PERIOD_2025_P13 = 5
PERIOD_2025_P14 = 6
PERIOD_2026 = 7
PERIODS_2022_2023 = (PERIOD_2022, PERIOD_2023)
PERIODS_2024 = (PERIOD_2024_PRE, PERIOD_2024_CALO, PERIOD_2024_POST)
PERIODS_2022_2024 = (PERIOD_2022, PERIOD_2023, PERIOD_2024_PRE, PERIOD_2024_CALO, PERIOD_2024_POST)
PERIODS_2025_2026 = (PERIOD_2025_P13, PERIOD_2025_P14, PERIOD_2026)

DEFAULT_TRANSFER_4ST_PATH = REPO_DIR / "workbook" / "stage226_study" / "georot_4st_pilot" / "transfer_tensors_4st.json"


# ---------------------------------------------------------------------------
# 2. Contract 4 Dataclasses (`CutRule`, `BkgComponentResult`, `UnifiedBkgResult`)
# ---------------------------------------------------------------------------

@dataclass
class CutRule:
    """Selection-rule-agnostic Stage 227 Contract-4 cut specification."""
    rule_id: str
    coord_mode: Literal["circle", "box_aligned"] = "circle"
    r_max_mm: float = 95.0
    r_ift_mm: float = 95.0
    r_vn_mm: float = 120.0
    d_in_vn_mm: float = 20.0
    d_in_box_mm: float = 10.0
    theta_mrad: float = 25.0
    pz_min_gev: float = 100.0
    charge_mode: Literal["q_raw", "q_red_prd"] = "q_raw"
    q_vn_cut_pc: float = 30.0
    timing_wp: str = "T0_quiet_only"
    use_vetogm_veto: bool = False
    use_calo_mip: bool = False
    calo_q_max: float = 1.0e9
    tracking_mode: Literal["3st", "hybrid_43st"] = "3st"
    layout_mode: Literal["s226_meff336", "era_split"] = "era_split"
    n_layers_min: int = 7
    ndof_min: float = 9.0
    chi2_ndf_max: float = 15.0
    require_veto10_quiet: bool = False
    veto10_q_max: float = 40.0
    require_down_scint: bool = True


@dataclass
class BkgComponentResult:
    """Contract-4 per-component background evaluation result."""
    name: str
    yield_30: np.ndarray
    var_stat_30: np.ndarray
    var_mc_30: np.ndarray
    var_syst_30: np.ndarray
    total_yield: float
    ul90: float
    ul95: float
    kish_neff: float
    cr_counts: dict[str, Any] = field(default_factory=dict)
    anchor_mode: str = "direct"


@dataclass
class UnifiedBkgResult:
    """Contract-4 unified 9-class background result."""
    rule: CutRule
    components: dict[str, BkgComponentResult]
    b_tot_nonnu: float
    ul90_nonnu: float
    ul95_nonnu: float
    b_tot_nu: float
    b_tot_all: float
    frozen_parity_max_rel_diff: float | None = None


# ---------------------------------------------------------------------------
# 3. Vectorized Array & VetoGm Offset Helpers (WP1 Canonical Schema)
# ---------------------------------------------------------------------------

def _arr_f64(ev: Mapping[str, Any], keys: Sequence[str], default: float, n: int) -> np.ndarray:
    for k in keys:
        if k in ev and ev[k] is not None:
            return np.asarray(ev[k], dtype=np.float64)
    return np.full(n, default, dtype=np.float64)


def _arr_i32(ev: Mapping[str, Any], keys: Sequence[str], default: int, n: int) -> np.ndarray:
    for k in keys:
        if k in ev and ev[k] is not None:
            return np.asarray(ev[k], dtype=np.int32)
    return np.full(n, default, dtype=np.int32)


def _arr_u32(ev: Mapping[str, Any], keys: Sequence[str], default: int, n: int) -> np.ndarray:
    for k in keys:
        if k in ev and ev[k] is not None:
            return np.asarray(ev[k], dtype=np.uint32)
    return np.full(n, default, dtype=np.uint32)


def extract_vetogm_offsets_map(calib: Mapping[str, Any] | None) -> dict[int, dict[str, Any]]:
    """
    Normalize WP1 `calib["vetogm_calib"]["runs"]` (string keys, nullable `gm{0,1}_t0_ns`)
    OR legacy `["per_run"]` (int/str keys) into a clean `{int_run: {...}}` map.
    """
    if not calib or not isinstance(calib, Mapping):
        return {}
    vg = calib.get("vetogm_calib", calib)
    if not isinstance(vg, Mapping):
        return {}
    raw_runs = vg.get("runs", vg.get("per_run"))
    if not isinstance(raw_runs, Mapping):
        return {}
    out: dict[int, dict[str, Any]] = {}
    for rk, rv in raw_runs.items():
        if not isinstance(rv, Mapping):
            continue
        try:
            r_int = int(rk)
        except (TypeError, ValueError):
            continue
        t0_0 = rv.get("gm0_t0_ns")
        t0_1 = rv.get("gm1_t0_ns")
        f0 = float(t0_0) if (t0_0 is not None and isinstance(t0_0, (int, float)) and not isinstance(t0_0, bool) and math.isfinite(float(t0_0))) else float("nan")
        f1 = float(t0_1) if (t0_1 is not None and isinstance(t0_1, (int, float)) and not isinstance(t0_1, bool) and math.isfinite(float(t0_1))) else float("nan")
        v0 = (rv.get("gm0_valid") is True if "gm0_valid" in rv else math.isfinite(f0)) and math.isfinite(f0)
        v1 = (rv.get("gm1_valid") is True if "gm1_valid" in rv else math.isfinite(f1)) and math.isfinite(f1)
        valid = (rv.get("valid") is True) and (v0 or v1)
        out[r_int] = {
            "gm0_t0_ns": f0 if v0 else float("nan"),
            "gm1_t0_ns": f1 if v1 else float("nan"),
            "gm0_valid": v0,
            "gm1_valid": v1,
            "valid": valid,
        }
    return out


def compute_calibrated_vetogm_dt_arrays(
    run_arr: np.ndarray,
    gm0_dt_raw: np.ndarray,
    gm1_dt_raw: np.ndarray,
    vetogm_offsets: Mapping[int, Mapping[str, Any]] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized O(N log R) per-run `VetoGm` offset subtraction using `np.searchsorted`
    (zero Python per-row loops over 25M rows; handles nullable/missing runs fail-closed!).
    Returns `(gm0_dt_cal, gm1_dt_cal, has_any_valid_offset)`.
    """
    n = int(len(run_arr))
    gm0_cal = np.full(n, np.nan, dtype=np.float64)
    gm1_cal = np.full(n, np.nan, dtype=np.float64)
    has_cal = np.zeros(n, dtype=bool)
    if not vetogm_offsets or n == 0:
        return gm0_cal, gm1_cal, has_cal

    if isinstance(vetogm_offsets, Mapping) and ("runs" in vetogm_offsets or "vetogm_calib" in vetogm_offsets):
        norm_map = extract_vetogm_offsets_map(vetogm_offsets)
    else:
        norm_map = extract_vetogm_offsets_map({"runs": vetogm_offsets})
    if not norm_map:
        return gm0_cal, gm1_cal, has_cal

    sorted_runs = np.array(sorted(norm_map.keys()), dtype=np.int64)
    t0_0_tbl = np.array([norm_map[int(r)]["gm0_t0_ns"] for r in sorted_runs], dtype=np.float64)
    t0_1_tbl = np.array([norm_map[int(r)]["gm1_t0_ns"] for r in sorted_runs], dtype=np.float64)
    val_tbl = np.array([norm_map[int(r)]["valid"] for r in sorted_runs], dtype=bool)

    r64 = np.asarray(run_arr, dtype=np.int64)
    pos = np.searchsorted(sorted_runs, r64)
    pos_safe = np.minimum(pos, len(sorted_runs) - 1)
    matched = (pos < len(sorted_runs)) & (sorted_runs[pos_safe] == r64) & val_tbl[pos_safe]
    if np.any(matched):
        idx_m = pos_safe[matched]
        gm0_cal[matched] = gm0_dt_raw[matched] - t0_0_tbl[idx_m]
        gm1_cal[matched] = gm1_dt_raw[matched] - t0_1_tbl[idx_m]
        has_cal[matched] = np.isfinite(t0_0_tbl[idx_m]) | np.isfinite(t0_1_tbl[idx_m])
    return gm0_cal, gm1_cal, has_cal


# ---------------------------------------------------------------------------
# 4. Fail-Closed 5-Layer Blinding Firewall (`Stage227AtlasBlindingGuard`)
# ---------------------------------------------------------------------------

class Stage227AtlasBlindingGuard:
    """
    Fail-closed 5-layer Stage 227 Blinding Firewall synced 1:1 with WP1
    `s227_fast_soa_builder.cxx` and Blueprint §2.1-2.3:
      - L1: Frozen `v2.0-stage219-strict` via untouched `timing_blinding_guard.py`,
            logical OR over `(q_raw, q_red)` & `(q_raw, -1.0)`, all 4 `(ps0, ps1)`
            cross-pairs via `(ps_eff, ps_maxraw)`, `tim_top/bot` & `tim_q_match`
            superset, `WithPS23` & `NoPS23` (`FLAG_DOWN_NOPS23_VALID`,
            `FLAG_BLINDED_NOPS23 = 1<<29`, legacy `FLAG_EXT_BLINDED_NOPS23 = 1<<13`),
            `eff_vn{0,1}_valid` enforcing finite `q_raw` & `q_red` (catches `C03`!),
            explicit `REG_KIN_SR` / `FLAG_PASS_KIN_SR_NOM` L1 check, and explicit
            `FLAG_HAS_CALIBRATED_TIME = 1<<30` fail-closed calibrated-time routing.
      - L2: `Kin-SR_nom` `[9.6, 30) pC` delayed or non-finite charge/time.
      - L3: `A_prom = E_max \\ Kin-SR_nom` non-`W1` (`Prompt-2H`).
      - L4: `A_atlas_new = E_atlas \\ (Kin-SR_nom U A_prom)` (NO downstream scint
            requirement; `pz0 >= 45.0` for `E_atlas`, plus `pz0 > 40.0` Tier-2 buffer!)
            non-`W1..W5`; Tier-2 `2025-2026` (or unknown `period_id==255`) `Kin-SR_nom`
            Zone A (`!W1 && !W2`); `W2` requires `q0_raw >= 30 || q1_raw >= 30`;
            `W3` (`VetoGm-Prompt`) fail-closed unless calibrated Pass-0 offset valid.
      - L5: `REG_CR_ULTRALOWPZ` strictly `12 <= pz0 <= 40.0`; `REG_CR_LOWPZ*` strictly
            `pz0 < 100.0`; Vault-flagged `FLAG_BLIND_L2/L3/L4` rows masked cleanly
            without false aborts when `is_vault_stream=True`; global `zero_reduced_charge`
            lock enforced in primary `q_raw` mode.
    """

    VERSION = BLINDING_GUARD_VERSION

    @staticmethod
    def assert_zero_reduced_charge(
        *,
        charge_mode: str = "q_raw",
        feature_names: Sequence[str] | None = None,
        allow_prd_legacy: bool = False,
        label: str = "Stage227",
    ) -> bool:
        if charge_mode == "q_red_prd":
            if not allow_prd_legacy:
                raise RuntimeError(
                    f"ZERO-REDQ VIOLATION ({label}): charge_mode='q_red_prd' forbidden outside "
                    f"explicit PRD/INT baseline reproduction or Q_raw-vs-Q_red audit!"
                )
            return False
        if charge_mode != "q_raw":
            raise ValueError(f"Unknown charge_mode={charge_mode!r} in {label}")
        if feature_names is not None:
            bad = sorted(set(str(f) for f in feature_names) & FORBIDDEN_REDQ_COLUMNS)
            if bad:
                raise RuntimeError(f"ZERO-REDQ VIOLATION ({label}): forbidden reduced_charge columns {bad}!")
        return True

    @staticmethod
    def assert_manifest_clean(manifest: Mapping[str, Any], label: str = "s227_manifest") -> None:
        gv = str(manifest.get("blinding_guard_version", ""))
        if gv != BLINDING_GUARD_VERSION:
            raise RuntimeError(
                f"BLINDING L5 ABORT ({label}): manifest blinding_guard_version={gv!r} != {BLINDING_GUARD_VERSION!r}"
            )
        sv = int(manifest.get("schema_version", -1))
        if sv != SCHEMA_VERSION:
            raise RuntimeError(
                f"SCHEMA L5 ABORT ({label}): manifest schema_version={sv} != {SCHEMA_VERSION}"
            )
        for lk in ("n_leaked_l1", "n_leaked_l2", "n_leaked_l3", "n_leaked_l4"):
            val = int(manifest.get(lk, -1))
            if val != 0:
                raise RuntimeError(f"BLINDING L5 ABORT ({label}): {lk}={val} != 0!")
        if "n_leaked_l5" not in manifest:
            raise RuntimeError(f"BLINDING L5 ABORT ({label}): manifest missing required key 'n_leaked_l5'!")
        if int(manifest["n_leaked_l5"]) != 0:
            raise RuntimeError(f"BLINDING L5 ABORT ({label}): n_leaked_l5={manifest['n_leaked_l5']} != 0!")
        if "blinding_leaked_data" in manifest and int(manifest["blinding_leaked_data"]) != 0:
            raise RuntimeError(
                f"BLINDING L5 ABORT ({label}): blinding_leaked_data={manifest['blinding_leaked_data']} != 0!"
            )

    @staticmethod
    def evaluate(
        data: Mapping[str, Any],
        *,
        vetogm_offsets: Mapping[int, Mapping[str, Any]] | Mapping[str, Any] | None = None,
        is_vault_stream: bool = False,
        is_mc_stream: bool = False,
        abort_on_leak: bool = True,
        label: str = "s227_data",
        return_masks: bool = True,
        chunk_size: int = 4_000_000,
    ) -> dict[str, Any]:
        """
        Evaluate all 5 blinding layers on a Data (or explicit `is_mc_stream=True` MC) SoA dictionary.
        Automatically streams in `chunk_size` (default `4_000_000`) row slices so live `145.5M`-row
        `data_vetogm` peaks at `~1.3 GB` transient RAM instead of `48.9 GB`! Pass `return_masks=False`
        when callers only need leak verification/counts to avoid retaining `12 × N` bool arrays.
        """
        if not data:
            z = np.zeros(0, dtype=bool)
            return {
                "blinding_guard_version": BLINDING_GUARD_VERSION,
                "schema_version": SCHEMA_VERSION,
                "n_checked": 0,
                "blinding_leaked_data": 0,
                "n_leaked_l1": 0,
                "n_leaked_l2": 0,
                "n_leaked_l3": 0,
                "n_leaked_l4": 0,
                "n_leaked_l5": 0,
                "n_masked_vault_l2": 0,
                "n_masked_vault_l3": 0,
                "n_masked_vault_l4": 0,
                "n_w3_pre_edge": 0,
                "n_invalid_bcid_sentinel": 0,
                "mask_l1": z,
                "mask_l2": z,
                "mask_l3": z,
                "mask_l4": z,
                "mask_l5_region_leak": z,
                "mask_vault_masked": z,
                "mask_optimizer_safe": z,
                "mask_w1_prompt2h": z,
                "mask_w2_negmirror": z,
                "mask_w3_vetogm_prompt": z,
                "mask_w4_1hit_prompt": z,
                "mask_w5_legacy_cr": z,
                "zero_reduced_charge_global_enforced": True,
            }

        n = 0
        for probe in ("pz0_gev", "lead_pz0_gev", "q0_raw", "region_s227", "region", "run"):
            if probe in data and data[probe] is not None:
                n = int(len(data[probe]))
                break
        if n == 0:
            return Stage227AtlasBlindingGuard.evaluate(
                {}, is_vault_stream=is_vault_stream, is_mc_stream=is_mc_stream,
                abort_on_leak=abort_on_leak, label=label, return_masks=return_masks,
            )

        cs = max(1, int(chunk_size))
        if n <= cs:
            rep = Stage227AtlasBlindingGuard._evaluate_chunk(
                data,
                vetogm_offsets=vetogm_offsets,
                is_vault_stream=is_vault_stream,
                is_mc_stream=is_mc_stream,
                abort_on_leak=abort_on_leak,
                label=label,
            )
            if not return_masks:
                z0 = np.zeros(0, dtype=bool)
                for mk in (
                    "mask_l1", "mask_l2", "mask_l3", "mask_l4", "mask_l5_region_leak",
                    "mask_vault_masked", "mask_optimizer_safe", "mask_w1_prompt2h",
                    "mask_w2_negmirror", "mask_w3_vetogm_prompt", "mask_w4_1hit_prompt", "mask_w5_legacy_cr",
                ):
                    rep[mk] = z0
            return rep

        mask_keys = (
            "mask_l1", "mask_l2", "mask_l3", "mask_l4", "mask_l5_region_leak",
            "mask_vault_masked", "mask_optimizer_safe", "mask_w1_prompt2h",
            "mask_w2_negmirror", "mask_w3_vetogm_prompt", "mask_w4_1hit_prompt", "mask_w5_legacy_cr",
        )
        out_masks: dict[str, np.ndarray] = (
            {mk: np.zeros(n, dtype=bool) for mk in mask_keys}
            if return_masks
            else {mk: np.zeros(0, dtype=bool) for mk in mask_keys}
        )
        n_l1 = n_l2 = n_l3 = n_l4 = n_l5 = 0
        n_mv_l2 = n_mv_l3 = n_mv_l4 = 0
        n_w3_pe = 0
        n_inv_bcid = 0
        arr_keys = [
            k for k, v in data.items()
            if v is not None and hasattr(v, "__len__") and not isinstance(v, (str, bytes, Mapping)) and len(v) == n
        ]
        arr_key_set = set(arr_keys)
        scalar_items = {k: v for k, v in data.items() if k not in arr_key_set}
        for s_i in range(0, n, cs):
            e_i = min(n, s_i + cs)
            sub_d = {k: data[k][s_i:e_i] for k in arr_keys}
            if scalar_items:
                sub_d.update(scalar_items)
            cr = Stage227AtlasBlindingGuard._evaluate_chunk(
                sub_d,
                vetogm_offsets=vetogm_offsets,
                is_vault_stream=is_vault_stream,
                is_mc_stream=is_mc_stream,
                abort_on_leak=abort_on_leak,
                label=f"{label}[{s_i}:{e_i}]",
            )
            n_l1 += int(cr["n_leaked_l1"])
            n_l2 += int(cr["n_leaked_l2"])
            n_l3 += int(cr["n_leaked_l3"])
            n_l4 += int(cr["n_leaked_l4"])
            n_l5 += int(cr["n_leaked_l5"])
            n_mv_l2 += int(cr["n_masked_vault_l2"])
            n_mv_l3 += int(cr["n_masked_vault_l3"])
            n_mv_l4 += int(cr["n_masked_vault_l4"])
            n_w3_pe += int(cr.get("n_w3_pre_edge", 0))
            n_inv_bcid += int(cr.get("n_invalid_bcid_sentinel", 0))
            if return_masks:
                for mk in mask_keys:
                    out_masks[mk][s_i:e_i] = cr[mk]
            del sub_d, cr

        n_tot = n_l1 + n_l2 + n_l3 + n_l4 + n_l5
        if abort_on_leak and n_tot > 0:
            raise RuntimeError(
                f"BLINDING VIOLATION ({label}, {BLINDING_GUARD_VERSION}): "
                f"L1={n_l1}, L2={n_l2}, L3={n_l3}, L4={n_l4}, L5={n_l5} (total={n_tot})!"
            )
        return {
            "blinding_guard_version": BLINDING_GUARD_VERSION,
            "schema_version": SCHEMA_VERSION,
            "n_checked": n,
            "blinding_leaked_data": n_tot,
            "n_leaked_l1": n_l1,
            "n_leaked_l2": n_l2,
            "n_leaked_l3": n_l3,
            "n_leaked_l4": n_l4,
            "n_leaked_l5": n_l5,
            "n_masked_vault_l2": n_mv_l2,
            "n_masked_vault_l3": n_mv_l3,
            "n_masked_vault_l4": n_mv_l4,
            "n_w3_pre_edge": n_w3_pe,
            "n_invalid_bcid_sentinel": n_inv_bcid,
            **out_masks,
            "zero_reduced_charge_global_enforced": True,
        }

    @staticmethod
    def evaluate_chunk(
        data: Mapping[str, Any],
        *,
        vetogm_offsets: Mapping[int, Mapping[str, Any]] | Mapping[str, Any] | None = None,
        is_vault_stream: bool = False,
        is_mc_stream: bool = False,
        abort_on_leak: bool = True,
        label: str = "s227_data",
    ) -> dict[str, Any]:
        """Public single-chunk blinding evaluator for chunked streaming consumers (e.g. SAT6DScanner)."""
        return Stage227AtlasBlindingGuard._evaluate_chunk(
            data,
            vetogm_offsets=vetogm_offsets,
            is_vault_stream=is_vault_stream,
            is_mc_stream=is_mc_stream,
            abort_on_leak=abort_on_leak,
            label=label,
        )

    @staticmethod
    def _evaluate_chunk(
        data: Mapping[str, Any],
        *,
        vetogm_offsets: Mapping[int, Mapping[str, Any]] | Mapping[str, Any] | None = None,
        is_vault_stream: bool = False,
        is_mc_stream: bool = False,
        abort_on_leak: bool = True,
        label: str = "s227_data",
    ) -> dict[str, Any]:
        """Single-chunk implementation of all 5 blinding layers."""
        n = 0
        for probe in ("pz0_gev", "lead_pz0_gev", "q0_raw", "region_s227", "region", "run"):
            if probe in data and data[probe] is not None:
                n = int(len(data[probe]))
                break
        if n == 0:
            return Stage227AtlasBlindingGuard.evaluate(
                {}, is_vault_stream=is_vault_stream, is_mc_stream=is_mc_stream, abort_on_leak=abort_on_leak, label=label
            )

        has_flags = ("flags_s227" in data and data["flags_s227"] is not None) or ("flags" in data and data["flags"] is not None)
        flags = _arr_u32(data, ("flags_s227", "flags"), 0, n)
        flags_ext = _arr_u32(data, ("flags_ext",), 0, n)
        reg = _arr_i32(data, ("region_s227", "region"), REG_NONE, n)
        period = _arr_i32(data, ("period_id",), 255, n)
        run_arr = _arr_i32(data, ("run",), 0, n)

        # WP1-R3 #993 item 3 fail-closed parity:
        #   - In Data streams (`is_mc_stream=False`), NEVER trust per-row `FLAG_IS_MC`/`is_mc` to skip L1-L5;
        #     flag forged `FLAG_IS_MC` as an L5 leak!
        #   - Default missing `dist_coll` to 0 (colliding, fail closed — NEVER trust `region_s227` alone!).
        mc_row_flag = (flags & FLAG_IS_MC) != 0
        if "is_mc" in data and data["is_mc"] is not None:
            mc_row_flag = mc_row_flag | np.asarray(data["is_mc"], dtype=bool)
        forged_mc_l5 = mc_row_flag if (not is_mc_stream) else np.zeros(n, dtype=bool)
        is_mc_arr = np.ones(n, dtype=bool) if is_mc_stream else np.zeros(n, dtype=bool)

        if "dist_coll" in data and data["dist_coll"] is not None:
            dist_coll = np.asarray(data["dist_coll"], dtype=np.int32)
        else:
            dist_coll = np.zeros(n, dtype=np.int32)
        valid_bcid = np.ones(n, dtype=bool) if is_mc_stream else (np.abs(dist_coll) < 3564)
        is_coll = (~is_mc_arr) & (dist_coll == 0)

        has_red = (flags & FLAG_HAS_RED) != 0
        if "has_red" in data and data["has_red"] is not None:
            has_red = has_red | np.asarray(data["has_red"], dtype=bool)

        down_valid = ((flags & FLAG_DOWN_VALID) != 0) if has_flags else np.ones(n, dtype=bool)
        if "down_valid" in data and data["down_valid"] is not None:
            down_valid = np.asarray(data["down_valid"], dtype=bool)

        # Canonical #959 fail-closed bit reading: whenever `flags_s227` is present, read bits 28/29 directly
        # (NEVER fail-open via `np.any(...)` fallback on an all-zero chunk!).
        if has_flags:
            down_nops23_valid = (
                ((flags & FLAG_DOWN_NOPS23_VALID) != 0)
                & ((flags & FLAG_BLINDED_NOPS23) == 0)
                & ((flags_ext & FLAG_EXT_BLINDED_NOPS23) == 0)
            )
        else:
            down_nops23_valid = down_valid & ((flags_ext & FLAG_EXT_BLINDED_NOPS23) == 0)
        blinded_nops23_flag = ((flags & FLAG_BLINDED_NOPS23) != 0) | ((flags_ext & FLAG_EXT_BLINDED_NOPS23) != 0)

        q0_raw = _arr_f64(data, ("q0_raw",), np.nan, n)
        q1_raw = _arr_f64(data, ("q1_raw",), np.nan, n)
        q0_red_in = _arr_f64(data, ("q0_red",), -1.0, n)
        q1_red_in = _arr_f64(data, ("q1_red",), -1.0, n)
        q0_red = np.where(has_red & ((~np.isfinite(q0_red_in)) | (q0_red_in <= -50000.0)), np.nan, np.where(has_red, q0_red_in, -1.0))
        q1_red = np.where(has_red & ((~np.isfinite(q1_red_in)) | (q1_red_in <= -50000.0)), np.nan, np.where(has_red, q1_red_in, -1.0))

        # CRITICAL FIX (P0 #1a): Fail-closed effVn{0,1}Valid requires finite raw & red charge!
        # Matches WP1 s227_fast_soa_builder.cxx:446-449 (catches C03_L1_q0raw_nan!).
        vn0_base = ((flags & FLAG_VN0_VALID) != 0) if has_flags else np.ones(n, dtype=bool)
        vn1_base = ((flags & FLAG_VN1_VALID) != 0) if has_flags else np.ones(n, dtype=bool)
        if "vn0_valid" in data and data["vn0_valid"] is not None:
            vn0_base = np.asarray(data["vn0_valid"], dtype=bool)
        if "vn1_valid" in data and data["vn1_valid"] is not None:
            vn1_base = np.asarray(data["vn1_valid"], dtype=bool)
        eff_vn0_valid = vn0_base & np.isfinite(q0_raw) & ((~has_red) | np.isfinite(q0_red))
        eff_vn1_valid = vn1_base & np.isfinite(q1_raw) & ((~has_red) | np.isfinite(q1_red))

        dt0 = _arr_f64(data, ("dt0",), np.nan, n)
        dt1 = _arr_f64(data, ("dt1",), np.nan, n)
        dt0_nops23 = _arr_f64(data, ("dt0_nops23", "dt0"), np.nan, n)
        dt1_nops23 = _arr_f64(data, ("dt1_nops23", "dt1"), np.nan, n)
        raw_delay_max = _arr_f64(data, ("raw_delay_max",), np.nan, n)

        long_trks = _arr_i32(data, ("long_tracks",), 1, n)
        v20 = _arr_f64(data, ("v20_q", "v20_q_fit"), 100.0, n)
        v21 = _arr_f64(data, ("v21_q", "v21_q_fit"), 100.0, n)
        tim_m = _arr_f64(data, ("tim_q_match",), 100.0, n)
        ps0_eff = _arr_f64(data, ("ps0_q", "ps0_q_eff"), 10.0, n)
        ps1_eff = _arr_f64(data, ("ps1_q", "ps1_q_eff"), 10.0, n)
        ps0_max = _arr_f64(data, ("ps0_q_maxraw", "ps0_q", "ps0_q_eff"), 10.0, n)
        ps1_max = _arr_f64(data, ("ps1_q_maxraw", "ps1_q", "ps1_q_eff"), 10.0, n)

        pz0 = _arr_f64(data, ("pz0_gev", "lead_pz0_gev"), np.nan, n)
        nlayers = _arr_i32(data, ("n_layers", "lead_n_layers"), 9, n)
        ndof = _arr_f64(data, ("ndof", "lead_ndof"), 12.0, n)
        chi2 = _arr_f64(data, ("chi2_ndf", "lead_chi2_ndf"), 1.5, n)
        r_max = _arr_f64(data, ("r_max",), np.nan, n)
        r_ift = _arr_f64(data, ("r_ift",), np.nan, n)
        r_vn = _arr_f64(data, ("r_vn",), np.nan, n)
        theta = _arr_f64(data, ("theta_mrad",), np.nan, n)

        # Canonical #959 fail-closed calibrated-time routing: read bit 30 directly whenever `flags_s227` is present!
        if "has_calibrated_time_arr" in data and data["has_calibrated_time_arr"] is not None:
            cal_arr = np.asarray(data["has_calibrated_time_arr"], dtype=bool)
        elif "has_calibrated_time" in data:
            cal_arr = np.full(n, bool(data["has_calibrated_time"]), dtype=bool)
        elif has_flags:
            cal_arr = (flags & FLAG_HAS_CALIBRATED_TIME) != 0
        else:
            cal_arr = down_valid | np.isfinite(dt0) | np.isfinite(dt1)

        # ---- LAYER 1: Frozen `v2.0-stage219-strict` logical OR superset ----
        m_one = np.full(n, -1.0, dtype=np.float64)
        mask_l1 = np.zeros(n, dtype=bool)
        dist_coll_eff = np.where(is_mc_arr, 99, dist_coll)

        if "trk_y_trig" in data and "tim_top_q_fit" in data and "tim_bot_q_fit" in data:
            y_trig = np.asarray(data["trk_y_trig"], dtype=np.float64)
            y_trig_safe = np.where(np.isfinite(y_trig), y_trig, 0.0)
            tim_pairs = (
                (
                    y_trig_safe,
                    np.where(np.isfinite(y_trig), np.asarray(data["tim_top_q_fit"], dtype=np.float64), tim_m),
                    np.where(np.isfinite(y_trig), np.asarray(data["tim_bot_q_fit"], dtype=np.float64), 0.0),
                ),
                (np.zeros(n, dtype=np.float64), tim_m, np.zeros(n, dtype=np.float64)),
            )
        else:
            tim_pairs = ((np.zeros(n, dtype=np.float64), tim_m, np.zeros(n, dtype=np.float64)),)

        # Passing preshower0_charge=ps0_eff AND preshower0_charge_eff=ps0_max (same for ps1)
        # covers ALL 4 cross-pairs (eff/max) x (eff/max) in a single pass (matching s227_fast_soa_builder.cxx:460-463)!
        dt_configs = (
            (down_valid, dt0, dt1),
            (down_nops23_valid, dt0_nops23, dt1_nops23),
        )

        kin_sr_sup = (reg == REG_KIN_SR) | ((flags & FLAG_PASS_KIN_SR_NOM) != 0)
        for y_t, t_top, t_bot in tim_pairs:
            kin_sr_sup |= tbg.is_kinematic_signal_region_arrays(
                long_trks, v20, v21, t_top, t_bot, ps0_eff, ps1_eff, y_t,
                pz0, nlayers, ndof, chi2, r_max, r_ift, r_vn, theta,
                preshower0_charge_eff=ps0_max, preshower1_charge_eff=ps1_max,
            )
            for q0_r_c, q1_r_c in ((q0_red, q1_red), (m_one, m_one)):
                for d_ok, d0_c, d1_c in dt_configs:
                    bl_cal = tbg.compute_blinded_mask(
                        is_mc=False,
                        distance_to_colliding_bcid=dist_coll_eff,
                        long_tracks=long_trks,
                        veto20_charge=v20,
                        veto21_charge=v21,
                        timing_charge_top=t_top,
                        timing_charge_bottom=t_bot,
                        preshower0_charge=ps0_eff,
                        preshower1_charge=ps1_eff,
                        preshower0_charge_eff=ps0_max,
                        preshower1_charge_eff=ps1_max,
                        lead_y_at_trig=y_t,
                        lead_pz0_gev=pz0,
                        lead_n_layers=nlayers,
                        lead_ndof=ndof,
                        lead_chi2_ndf=chi2,
                        lead_r_max=r_max,
                        lead_r_ift=r_ift,
                        lead_r_vetonu=r_vn,
                        lead_theta_mrad=theta,
                        vetonu0_raw_charge=q0_raw,
                        vetonu1_raw_charge=q1_raw,
                        vetonu0_reduced_charge=q0_r_c,
                        vetonu1_reduced_charge=q1_r_c,
                        has_calibrated_time=True,
                        valid_downstream_ref=d_ok,
                        valid_cal0=eff_vn0_valid,
                        dt0_ns=d0_c,
                        valid_cal1=eff_vn1_valid,
                        dt1_ns=d1_c,
                    )
                    mask_l1 |= (cal_arr & bl_cal)

                if np.any(~cal_arr):
                    bl_raw = tbg.compute_blinded_mask(
                        is_mc=False,
                        distance_to_colliding_bcid=dist_coll_eff,
                        long_tracks=long_trks,
                        veto20_charge=v20,
                        veto21_charge=v21,
                        timing_charge_top=t_top,
                        timing_charge_bottom=t_bot,
                        preshower0_charge=ps0_eff,
                        preshower1_charge=ps1_eff,
                        preshower0_charge_eff=ps0_max,
                        preshower1_charge_eff=ps1_max,
                        lead_y_at_trig=y_t,
                        lead_pz0_gev=pz0,
                        lead_n_layers=nlayers,
                        lead_ndof=ndof,
                        lead_chi2_ndf=chi2,
                        lead_r_max=r_max,
                        lead_r_ift=r_ift,
                        lead_r_vetonu=r_vn,
                        lead_theta_mrad=theta,
                        vetonu0_raw_charge=q0_raw,
                        vetonu1_raw_charge=q1_raw,
                        vetonu0_reduced_charge=q0_r_c,
                        vetonu1_reduced_charge=q1_r_c,
                        has_calibrated_time=False,
                        raw_delay_max_ns=raw_delay_max,
                    )
                    mask_l1 |= ((~cal_arr) & bl_raw)

        # Explicit defense-in-depth L1 check on `kin_sr_sup` (incl. REG_KIN_SR & FLAG_PASS_KIN_SR_NOM & bit 29!)
        act0_zb = tbg.is_vetonu_zone_b_active_arrays(q0_raw, q0_red) | tbg.is_vetonu_zone_b_active_arrays(q0_raw, m_one)
        act1_zb = tbg.is_vetonu_zone_b_active_arrays(q1_raw, q1_red) | tbg.is_vetonu_zone_b_active_arrays(q1_raw, m_one)
        bad_dt0 = (~eff_vn0_valid) | (~np.isfinite(dt0)) | (dt0 > 1.5) | (~np.isfinite(dt0_nops23)) | (dt0_nops23 > 1.5)
        bad_dt1 = (~eff_vn1_valid) | (~np.isfinite(dt1)) | (dt1 > 1.5) | (~np.isfinite(dt1_nops23)) | (dt1_nops23 > 1.5)
        bad_raw = (~np.isfinite(raw_delay_max)) | (raw_delay_max > 0.5)
        l1_extra_cal = cal_arr & (
            blinded_nops23_flag
            | ((act0_zb | act1_zb) & ((~down_valid) | (~down_nops23_valid) | (act0_zb & bad_dt0) | (act1_zb & bad_dt1)))
        )
        l1_extra_raw = (~cal_arr) & (act0_zb | act1_zb) & bad_raw
        mask_l1 |= is_coll & kin_sr_sup & (l1_extra_cal | l1_extra_raw)

        # ---- LAYER 2: Kin-SR_nom [9.6, 30) pC delayed ----
        q0_l2 = (~np.isfinite(q0_raw)) | ((q0_raw >= 9.6) & (q0_raw < 30.0)) | (
            has_red & ((~np.isfinite(q0_red)) | ((q0_red >= 9.6) & (q0_red < 30.0)))
        )
        q1_l2 = (~np.isfinite(q1_raw)) | ((q1_raw >= 9.6) & (q1_raw < 30.0)) | (
            has_red & ((~np.isfinite(q1_red)) | ((q1_red >= 9.6) & (q1_red < 30.0)))
        )
        delayed_l2 = np.where(
            cal_arr,
            (~down_valid) | (~down_nops23_valid) | (q0_l2 & bad_dt0) | (q1_l2 & bad_dt1),
            bad_raw,
        )
        mask_l2 = is_coll & kin_sr_sup & (q0_l2 | q1_l2) & delayed_l2

        # ---- Whitelisted orthogonal streams W1..W5 ----
        w1_cal = (
            cal_arr
            & down_valid & down_nops23_valid & eff_vn0_valid & eff_vn1_valid
            & np.isfinite(q0_raw) & (q0_raw >= 30.0)
            & np.isfinite(q1_raw) & (q1_raw >= 30.0)
            & ((~has_red) | (np.isfinite(q0_red) & (q0_red >= 30.0) & np.isfinite(q1_red) & (q1_red >= 30.0)))
            & np.isfinite(dt0) & np.isfinite(dt1) & (dt0 <= 1.5) & (dt1 <= 1.5)
            & np.isfinite(dt0_nops23) & np.isfinite(dt1_nops23) & (dt0_nops23 <= 1.5) & (dt1_nops23 <= 1.5)
        )
        w1_raw = (
            (~cal_arr)
            & np.isfinite(q0_raw) & (q0_raw >= 40.0)
            & np.isfinite(q1_raw) & (q1_raw >= 40.0)
            & np.isfinite(raw_delay_max) & (raw_delay_max <= 0.5)
        )
        mask_w1 = w1_cal | w1_raw

        # W2: Neg-Mirror requires active VetoNu charge >= 30 pC AND dt*_nops23 <= 1.5 (fixes fail-open Zone-A noise!)
        active_vn_q = (np.isfinite(q0_raw) & (q0_raw >= 30.0)) | (np.isfinite(q1_raw) & (q1_raw >= 30.0))
        mask_w2 = (
            cal_arr & down_valid & down_nops23_valid & vn0_base & vn1_base
            & active_vn_q
            & np.isfinite(dt0) & np.isfinite(dt1)
            & np.isfinite(dt0_nops23) & np.isfinite(dt1_nops23)
            & (np.minimum(dt0, dt1) < -1.8) & (np.maximum(dt0, dt1) <= 1.5)
            & (np.maximum(dt0_nops23, dt1_nops23) <= 1.5)
        )

        # W3: VetoGm-Prompt (vectorized O(N log R) lookup, fail-closed False if uncalibrated!)
        vetogm_active = (flags & FLAG_VETOGM_ACTIVE) != 0
        dead_vn_hv = (flags & FLAG_DEAD_VN_HV) != 0
        if "vetogm_active" in data and data["vetogm_active"] is not None:
            vetogm_active = np.asarray(data["vetogm_active"], dtype=bool)
        if "dead_vn_hv" in data and data["dead_vn_hv"] is not None:
            dead_vn_hv = np.asarray(data["dead_vn_hv"], dtype=bool)
        gm0_q = _arr_f64(data, ("gm0_q_raw",), np.nan, n)
        gm1_q = _arr_f64(data, ("gm1_q_raw",), np.nan, n)

        if "gm0_dt_cal" in data and data["gm0_dt_cal"] is not None:
            gm0_dt_cal = np.asarray(data["gm0_dt_cal"], dtype=np.float64)
            gm1_dt_cal = np.asarray(data.get("gm1_dt_cal", np.full(n, np.nan)), dtype=np.float64)
            has_gm_cal = np.isfinite(gm0_dt_cal) | np.isfinite(gm1_dt_cal)
        else:
            gm0_dt_raw = _arr_f64(data, ("gm0_dt_raw",), np.nan, n)
            gm1_dt_raw = _arr_f64(data, ("gm1_dt_raw",), np.nan, n)
            gm0_dt_cal, gm1_dt_cal, has_gm_cal = compute_calibrated_vetogm_dt_arrays(
                run_arr, gm0_dt_raw, gm1_dt_raw, vetogm_offsets  # type: ignore[arg-type]
            )

        gm0_prompt = np.isfinite(gm0_q) & (gm0_q >= 30.0) & np.isfinite(gm0_dt_cal) & (np.abs(gm0_dt_cal) < 4.5)
        gm1_prompt = np.isfinite(gm1_q) & (gm1_q >= 30.0) & np.isfinite(gm1_dt_cal) & (np.abs(gm1_dt_cal) < 4.5)
        mask_w3 = vetogm_active & (~dead_vn_hv) & has_gm_cal & (gm0_prompt | gm1_prompt)

        # W4: 1-Hit-Prompt (matches WP1 s227_fast_soa_builder.cxx:681 — requires down_valid, NOT down_nops23_valid!)
        w4_0 = (
            vn0_base & np.isfinite(q0_raw) & (q0_raw >= 60.0) & np.isfinite(dt0) & (np.abs(dt0) <= 1.2)
            & np.isfinite(q1_raw) & (q1_raw < 30.0)
        )
        w4_1 = (
            vn1_base & np.isfinite(q1_raw) & (q1_raw >= 60.0) & np.isfinite(dt1) & (np.abs(dt1) <= 1.2)
            & np.isfinite(q0_raw) & (q0_raw < 30.0)
        )
        mask_w4 = cal_arr & down_valid & (w4_0 ^ w4_1)

        # ---- LAYER 3: Stage 226 A_prom = E_max \ Kin-SR_nom non-W1 ----
        in_emax = (
            np.isfinite(pz0) & (pz0 > E_MAX_BOUNDS["pz0_min"])
            & (nlayers >= E_MAX_BOUNDS["n_layers_min"])
            & np.isfinite(ndof) & (ndof >= E_MAX_BOUNDS["ndof_min"])
            & np.isfinite(chi2) & (chi2 < E_MAX_BOUNDS["chi2_ndf_max"])
            & np.isfinite(r_max) & (r_max < E_MAX_BOUNDS["r_max_max"])
            & np.isfinite(r_ift) & (r_ift < E_MAX_BOUNDS["r_ift_max"])
            & np.isfinite(r_vn) & (r_vn < E_MAX_BOUNDS["r_vn_max"])
            & np.isfinite(theta) & (theta < E_MAX_BOUNDS["theta_max"])
        )
        a_prom = is_coll & in_emax & (~kin_sr_sup)
        mask_l3 = a_prom & (~mask_w1)

        # W5: Legacy-unblinded CRs (exact 1:1 parity with WP1 s227_fast_soa_builder.cxx:691-708 incl. crHaloVn!)
        has_vetogm = (flags & FLAG_HAS_VETOGM) != 0
        cr_geom_far = (
            np.isfinite(pz0) & (pz0 > 100.0)
            & np.isfinite(r_vn) & (r_vn < 120.0)
            & np.isfinite(r_max) & (r_max < 135.0)
            & np.isfinite(r_ift) & (r_ift < 135.0)
            & np.isfinite(theta) & (theta < 55.0)
            & ((r_max >= 125.0) | (r_ift >= 118.0) | (theta >= 45.0))
        )
        cr_edge_vn = (
            np.isfinite(pz0) & (pz0 > 100.0)
            & (
                ((r_vn >= 120.0) & (r_max < 95.0) & (r_ift < 95.0) & (theta < 25.0))
                | ((r_vn > 120.0) & (theta > 25.0))
            )
        )
        cr_halo_vn = (
            np.isfinite(pz0) & (pz0 > 100.0) & has_vetogm
            & np.isfinite(r_vn) & (r_vn >= 120.0) & (r_vn < 280.0)
            & np.isfinite(r_max) & (r_max < 135.0)
            & np.isfinite(r_ift) & (r_ift < 135.0)
            & np.isfinite(theta) & (theta < 55.0)
        )
        cr_ultralow_pz = np.isfinite(pz0) & (pz0 >= 12.0) & (pz0 <= 40.0)
        is_lowpz_reg = (reg == REG_CR_LOWPZ) | (reg == REG_CR_LOWPZ_OUTER) | (reg == REG_CR_LOWPZ_EDGE)
        vault_v5_lowpz = (
            (np.ones(n, dtype=bool) if is_vault_stream else np.zeros(n, dtype=bool))
            & is_lowpz_reg & np.isfinite(pz0) & (pz0 >= 25.0) & (pz0 < 100.0)
        )
        mask_w5 = cr_geom_far | cr_edge_vn | cr_halo_vn | cr_ultralow_pz | vault_v5_lowpz

        # ---- LAYER 4: Stage 227 A_atlas_new + Tier-2 2025-26 SR Zone A + (40, 45) dead-zone buffer ----
        # Exact 1:1 parity with WP1 s227_fast_soa_builder.cxx:713-728!
        in_e_atlas = (
            np.isfinite(pz0) & (pz0 >= E_ATLAS_BOUNDS["pz0_min"])
            & (nlayers >= E_ATLAS_BOUNDS["n_layers_min"])
            & np.isfinite(ndof) & (ndof >= E_ATLAS_BOUNDS["ndof_min"])
            & np.isfinite(chi2) & (chi2 < E_ATLAS_BOUNDS["chi2_ndf_max"])
            & np.isfinite(r_max) & (r_max < E_ATLAS_BOUNDS["r_max_max"])
            & np.isfinite(r_ift) & (r_ift < E_ATLAS_BOUNDS["r_ift_max"])
            & np.isfinite(r_vn) & (r_vn < E_ATLAS_BOUNDS["r_vn_max"])
            & np.isfinite(theta) & (theta < E_ATLAS_BOUNDS["theta_max"])
        )
        a_atlas_new = is_coll & in_e_atlas & (~kin_sr_sup) & (~in_emax)
        in_pz_40_45 = is_coll & np.isfinite(pz0) & (pz0 > 40.0) & (pz0 < 45.0)
        in_pz_45_100 = is_coll & np.isfinite(pz0) & (pz0 >= 45.0) & (pz0 < 100.0)
        # Fail-closed period check: 2025-2026 OR unknown period_id >= 5 (incl. 255!)
        is_25_26_or_unk = (period >= PERIOD_2025_P13) | (period < 0)

        # Pass-0 (`pre_vetogm_offsets.json`) vs full (`s227_hardware_and_flux_calib.json`) VetoGm t0 drift margin:
        # max |dt0_pre - dt0_full| = 0.3990 ns (< 0.50 ns), so WP1-whitelisted W3 events near 4.5 ns can shift
        # into [4.5, 5.0) ns under full calib. Allow ONLY for L4 non-leak assertion; keep `mask_w3` strictly < 4.5 ns
        # and keep `mask_optimizer_safe` strictly excluding these boundary rows!
        mask_w3_l4_pre_edge = (
            ((flags & FLAG_IS_W3_VETOGM_PROMPT) != 0)
            & vetogm_active & (~dead_vn_hv) & has_gm_cal
            & (
                (np.isfinite(gm0_q) & (gm0_q >= 30.0) & np.isfinite(gm0_dt_cal) & (np.abs(gm0_dt_cal) < 5.0))
                | (np.isfinite(gm1_q) & (gm1_q >= 30.0) & np.isfinite(gm1_dt_cal) & (np.abs(gm1_dt_cal) < 5.0))
            )
            & (~mask_w3)
        )
        w1_4 = mask_w1 | mask_w2 | mask_w3 | mask_w4
        w1_4_l4 = w1_4 | mask_w3_l4_pre_edge
        if not is_vault_stream:
            # Tier-2A/2B: inside A_atlas_new, W5 is allowed ONLY for pz0 > 100.0 (so [45,100] inside E_atlas needs W1..W4!)
            allow_w5_t2 = np.isfinite(pz0) & (pz0 > 100.0) & mask_w5
            mask_l4 = a_atlas_new & (~(w1_4_l4 | allow_w5_t2))
            # Tier-2A/2B 2025-26 (or unknown period >= 5) Kin-SR_nom non-W1/W2
            mask_l4 |= is_coll & kin_sr_sup & is_25_26_or_unk & (~mask_w1) & (~mask_w2)
            # Tier-2A/2B outside-E_atlas dead-zone buffer is STRICTLY (40, 45) GeV (NOT [45, 100) outside E_atlas!)
            mask_l4 |= in_pz_40_45 & (~w1_4_l4)
        else:
            # Vault: inside A_atlas_new, W1..W5 (incl. legacy V5 REG_CR_LOWPZ*) are allowed; others flagged L4
            mask_l4 = a_atlas_new & (~(w1_4_l4 | mask_w5))

        # ---- LAYER 5: Region-tag integrity & forged-MC guard (checked BEFORE dist_coll != 0, WP1-R3 #993!) ----
        leak_ultralow = (~is_mc_arr) & (reg == REG_CR_ULTRALOWPZ) & (~(np.isfinite(pz0) & (pz0 >= 12.0) & (pz0 <= 40.0)))
        leak_lowpz = (~is_mc_arr) & is_lowpz_reg & (~(np.isfinite(pz0) & (pz0 < 100.0)))
        mask_l5_region_leak = leak_ultralow | leak_lowpz | forged_mc_l5

        # Distinguish Vault-preserved flagged rows (`FLAG_BLIND_L2/L3/L4` or V5 `[45,100)` PRD CR2)
        # from genuine unflagged leaks!
        if is_vault_stream:
            vault_flag_l2 = (flags & FLAG_BLIND_L2) != 0
            vault_flag_l3 = (flags & FLAG_BLIND_L3) != 0
            vault_flag_l4 = ((flags & FLAG_BLIND_L4) != 0) | (is_lowpz_reg & in_pz_45_100)
            unflagged_l2 = mask_l2 & (~vault_flag_l2)
            unflagged_l3 = mask_l3 & (~vault_flag_l3)
            unflagged_l4 = mask_l4 & (~vault_flag_l4)
            mask_vault_masked = (mask_l2 & vault_flag_l2) | (mask_l3 & vault_flag_l3) | (mask_l4 & vault_flag_l4)
            n_mv_l2 = int(np.count_nonzero(mask_l2 & vault_flag_l2))
            n_mv_l3 = int(np.count_nonzero(mask_l3 & vault_flag_l3))
            n_mv_l4 = int(np.count_nonzero(mask_l4 & vault_flag_l4))
        else:
            unflagged_l2 = mask_l2
            unflagged_l3 = mask_l3
            unflagged_l4 = mask_l4
            mask_vault_masked = np.zeros(n, dtype=bool)
            n_mv_l2 = n_mv_l3 = n_mv_l4 = 0

        # Optimizer-safe mask excludes ALL L1..L5, Vault-masked L2-L4, ALL 2025-26 Kin-SR_nom
        # non-W1/W2 (incl. [9.6, 30) prompt & Zone A!), and ALL (40, 45) or in-E_atlas [45, 100) non-W1..W4!
        mask_2526_sr_nonprompt = is_coll & is_25_26_or_unk & kin_sr_sup & (~mask_w1) & (~mask_w2)
        mask_40_100_nonw = (in_pz_40_45 | (in_e_atlas & in_pz_45_100)) & (~w1_4)
        mask_optimizer_safe = (
            (~mask_l1) & (~mask_l2) & (~mask_l3) & (~mask_l4)
            & (~mask_l5_region_leak) & (~mask_vault_masked)
            & (~mask_2526_sr_nonprompt) & (~mask_40_100_nonw)
            & (~mask_w3_l4_pre_edge) & valid_bcid
        )
        n_w3_pe = int(np.count_nonzero(mask_w3_l4_pre_edge))
        n_inv_bcid = int(np.count_nonzero(~valid_bcid))

        n_l1 = int(np.count_nonzero(mask_l1))
        n_l2 = int(np.count_nonzero(unflagged_l2))
        n_l3 = int(np.count_nonzero(unflagged_l3))
        n_l4 = int(np.count_nonzero(unflagged_l4))
        n_l5 = int(np.count_nonzero(mask_l5_region_leak))
        n_tot_leak = n_l1 + n_l2 + n_l3 + n_l4 + n_l5

        if abort_on_leak and n_tot_leak > 0:
            raise RuntimeError(
                f"BLINDING VIOLATION ({label}, {BLINDING_GUARD_VERSION}): "
                f"L1={n_l1}, L2={n_l2}, L3={n_l3}, L4={n_l4}, L5={n_l5} (total={n_tot_leak})!"
            )

        return {
            "blinding_guard_version": BLINDING_GUARD_VERSION,
            "schema_version": SCHEMA_VERSION,
            "n_checked": n,
            "blinding_leaked_data": n_tot_leak,
            "n_leaked_l1": n_l1,
            "n_leaked_l2": n_l2,
            "n_leaked_l3": n_l3,
            "n_leaked_l4": n_l4,
            "n_leaked_l5": n_l5,
            "n_masked_vault_l2": n_mv_l2,
            "n_masked_vault_l3": n_mv_l3,
            "n_masked_vault_l4": n_mv_l4,
            "n_w3_pre_edge": n_w3_pe,
            "n_invalid_bcid_sentinel": n_inv_bcid,
            "mask_l1": mask_l1,
            "mask_l2": mask_l2,
            "mask_l3": mask_l3,
            "mask_l4": mask_l4,
            "mask_l5_region_leak": mask_l5_region_leak,
            "mask_vault_masked": mask_vault_masked,
            "mask_optimizer_safe": mask_optimizer_safe,
            "mask_w1_prompt2h": mask_w1,
            "mask_w2_negmirror": mask_w2,
            "mask_w3_vetogm_prompt": mask_w3,
            "mask_w4_1hit_prompt": mask_w4,
            "mask_w5_legacy_cr": mask_w5,
            "zero_reduced_charge_global_enforced": True,
        }


def run_12_case_blinding_self_test() -> dict[str, Any]:
    """
    Mandatory Blueprint §2.3 12-case (+ extended R2 cross-pair/bit29/Vault) blinding
    injection self-test, verifying the EXACT layer that catches every poisoned case!
    """
    def _base_row(**overrides: Any) -> dict[str, Any]:
        row: dict[str, Any] = {
            "run": np.array([20170], dtype=np.int32),
            "period_id": np.array([PERIOD_2025_P14], dtype=np.int32),
            "region_s227": np.array([REG_KIN_SR], dtype=np.int32),
            "dist_coll": np.array([0], dtype=np.int32),
            "flags_s227": np.array([
                FLAG_IS_COLL | FLAG_DOWN_VALID | FLAG_DOWN_NOPS23_VALID
                | FLAG_VN0_VALID | FLAG_VN1_VALID | FLAG_HAS_CALIBRATED_TIME
            ], dtype=np.uint32),
            "flags_ext": np.array([0], dtype=np.uint32),
            "long_tracks": np.array([1], dtype=np.int32),
            "v20_q": np.array([120.0]),
            "v21_q": np.array([120.0]),
            "tim_q_match": np.array([120.0]),
            "ps0_q": np.array([10.0]),
            "ps1_q": np.array([10.0]),
            "ps0_q_maxraw": np.array([10.0]),
            "ps1_q_maxraw": np.array([10.0]),
            "pz0_gev": np.array([250.0]),
            "n_layers": np.array([9], dtype=np.int32),
            "ndof": np.array([12.0]),
            "chi2_ndf": np.array([1.2]),
            "r_max": np.array([60.0]),
            "r_ift": np.array([60.0]),
            "r_vn": np.array([70.0]),
            "theta_mrad": np.array([10.0]),
            "q0_raw": np.array([50.0]),
            "q1_raw": np.array([50.0]),
            "q0_red": np.array([-1.0]),
            "q1_red": np.array([-1.0]),
            "dt0": np.array([0.2]),
            "dt1": np.array([0.2]),
            "dt0_nops23": np.array([0.2]),
            "dt1_nops23": np.array([0.2]),
            "raw_delay_max": np.array([0.1]),
            "gm0_q_raw": np.array([0.0]),
            "gm1_q_raw": np.array([0.0]),
            "gm0_dt_cal": np.array([np.nan]),
            "gm1_dt_cal": np.array([np.nan]),
            "has_calibrated_time": True,
        }
        for k, v in overrides.items():
            if isinstance(v, bool):
                row[k] = v
            else:
                row[k] = np.array([v])
        return row

    # (case_name, expected_layer_key, row_dict)
    poisoned_cases: list[tuple[str, str, dict[str, Any]]] = [
        ("C01_L1_dt0_gt_1p5", "n_leaked_l1", _base_row(q0_raw=45.0, dt0=1.51, dt0_nops23=1.51)),
        ("C02_L1_q0red_31", "n_leaked_l1", _base_row(flags_s227=FLAG_IS_COLL | FLAG_HAS_RED | FLAG_DOWN_VALID | FLAG_DOWN_NOPS23_VALID | FLAG_VN0_VALID | FLAG_VN1_VALID | FLAG_HAS_CALIBRATED_TIME, q0_raw=10.0, q0_red=31.0, dt0=2.0, dt0_nops23=2.0)),
        ("C03_L1_q0raw_nan", "n_leaked_l1", _base_row(q0_raw=np.nan, dt0=0.0, dt0_nops23=0.0)),
        ("C04_L1_nops23_dt1p8", "n_leaked_l1", _base_row(q0_raw=50.0, dt0=0.2, dt0_nops23=1.8)),
        ("C05_L1_ps0_maxraw_crosspair", "n_leaked_l1", _base_row(ps0_q=2.4, ps0_q_maxraw=3.0, ps1_q=3.0, ps1_q_maxraw=2.0, q0_raw=50.0, dt0=2.0, dt0_nops23=2.0, region_s227=REG_NONE)),
        ("C06_L1_uncal_rawdelay", "n_leaked_l1", _base_row(has_calibrated_time=False, q0_raw=50.0, raw_delay_max=0.51)),
        ("C07_L2_q_9p7_dt_1p6", "n_leaked_l2", _base_row(period_id=PERIOD_2022, q0_raw=9.7, q1_raw=2.0, dt0=1.6, dt0_nops23=1.6)),
        ("C08_L3_aprom_za", "n_leaked_l3", _base_row(region_s227=REG_CR_GEOM_OUTER, r_max=110.0, pz0_gev=150.0, q0_raw=1.0, q1_raw=1.0)),
        ("C09_L4_atlas_za_gm_off", "n_leaked_l4", _base_row(region_s227=REG_NONE, r_max=150.0, pz0_gev=150.0, q0_raw=0.0, q1_raw=0.0)),
        ("C10_L4_atlas_gm_late38ns", "n_leaked_l4", _base_row(region_s227=REG_NONE, r_max=150.0, pz0_gev=150.0, q0_raw=0.0, q1_raw=0.0, flags_s227=FLAG_IS_COLL | FLAG_DOWN_VALID | FLAG_DOWN_NOPS23_VALID | FLAG_VN0_VALID | FLAG_VN1_VALID | FLAG_VETOGM_ACTIVE | FLAG_HAS_CALIBRATED_TIME, gm0_q_raw=80.0, gm0_dt_cal=38.0)),
        ("C11_L4_pz50_za", "n_leaked_l4", _base_row(region_s227=REG_NONE, pz0_gev=50.0, r_max=80.0, q0_raw=0.0, q1_raw=0.0)),
        ("C12a_L5_ultralow_40p5", "n_leaked_l5", _base_row(region_s227=REG_CR_ULTRALOWPZ, pz0_gev=40.5, q0_raw=100.0, q1_raw=100.0)),
        ("C12b_L5_lowpz_100p01", "n_leaked_l5", _base_row(region_s227=REG_CR_LOWPZ, pz0_gev=100.01, q0_raw=100.0, q1_raw=100.0)),
        # Additional R2 defense-in-depth checks: bit 29, legacy flags_ext bit 13, trk_y_trig=NaN + tim_q_match, 2025-26 SR Zone A
        ("C13_L1_bit29_nops23", "n_leaked_l1", _base_row(flags_s227=FLAG_IS_COLL | FLAG_DOWN_VALID | FLAG_VN0_VALID | FLAG_VN1_VALID | FLAG_BLINDED_NOPS23 | FLAG_HAS_CALIBRATED_TIME, q0_raw=50.0, dt0=0.2, dt0_nops23=0.2)),
        ("C14_L1_flagsext_nops23", "n_leaked_l1", _base_row(flags_ext=FLAG_EXT_BLINDED_NOPS23, q0_raw=50.0, dt0=0.2, dt0_nops23=0.2)),
        ("C15_L1_trky_nan_tim_superset", "n_leaked_l1", _base_row(region_s227=REG_NONE, trk_y_trig=np.nan, tim_top_q_fit=0.0, tim_bot_q_fit=0.0, tim_q_match=100.0, q0_raw=50.0, dt0=2.0, dt0_nops23=2.0)),
        ("C16_L4_2025_sr_zoneA_tier2", "n_leaked_l4", _base_row(period_id=PERIOD_2025_P14, q0_raw=5.0, q1_raw=5.0, dt0=0.2, dt1=0.2)),
        # Additional R3 WP1-parity checks: (40,45) dead-zone outside E_atlas, bit-30 fail-closed
        ("C17_L4_deadzone_42p5_outside_eatlas", "n_leaked_l4", _base_row(region_s227=REG_VR_OUTER_ATLAS, pz0_gev=42.5, r_max=180.0, q0_raw=0.0, q1_raw=0.0)),
        (
            "C18_L1_allzero_bit30_failclosed",
            "n_leaked_l1",
            {
                k: v for k, v in _base_row(
                    flags_s227=FLAG_IS_COLL | FLAG_DOWN_VALID | FLAG_DOWN_NOPS23_VALID | FLAG_VN0_VALID | FLAG_VN1_VALID,
                    q0_raw=50.0, dt0=0.2, dt1=0.2, raw_delay_max=0.60,
                ).items()
                if k != "has_calibrated_time"
            },
        ),
        # R4 WP1-R3 #993 item 3 checks: forged FLAG_IS_MC in Data & forged REG_COSMIC with dist_coll==0
        (
            "C19_L5_forged_mc_in_data",
            "n_leaked_l5",
            _base_row(flags_s227=FLAG_IS_MC | FLAG_DOWN_VALID | FLAG_DOWN_NOPS23_VALID | FLAG_VN0_VALID | FLAG_VN1_VALID | FLAG_HAS_CALIBRATED_TIME, q0_raw=80.0, q1_raw=80.0, dt0=0.2, dt1=0.2),
        ),
        (
            "C20_L1_forged_cosmic_dist0",
            "n_leaked_l1",
            _base_row(dist_coll=0, region_s227=REG_COSMIC, q0_raw=45.0, dt0=2.5, dt0_nops23=2.5),
        ),
    ]

    neg_controls: list[tuple[str, dict[str, Any], bool]] = [
        ("N01_isMC_pass", _base_row(flags_s227=FLAG_IS_MC | FLAG_DOWN_VALID | FLAG_DOWN_NOPS23_VALID | FLAG_VN0_VALID | FLAG_VN1_VALID | FLAG_HAS_CALIBRATED_TIME, q0_raw=45.0, dt0=2.5, dt0_nops23=2.5), True),
        ("N02_noncoll_dist5_pass", _base_row(dist_coll=5, region_s227=REG_NONCOLL_EMP, q0_raw=45.0, dt0=2.5, dt0_nops23=2.5), False),
        ("N03_prompt2h_pass", _base_row(q0_raw=80.0, q1_raw=80.0, dt0=0.3, dt1=0.3, dt0_nops23=0.3, dt1_nops23=0.3), False),
        # R3 WP1-parity negative controls (preventing false aborts on real Data!)
        (
            "N04_crHaloVn_pass",
            _base_row(
                region_s227=REG_CR_HALO_VN, pz0_gev=150.0, r_vn=140.0, r_max=110.0, r_ift=110.0, theta_mrad=15.0,
                q0_raw=0.0, q1_raw=0.0,
                flags_s227=FLAG_IS_COLL | FLAG_DOWN_VALID | FLAG_DOWN_NOPS23_VALID | FLAG_VN0_VALID | FLAG_VN1_VALID | FLAG_HAS_VETOGM | FLAG_HAS_CALIBRATED_TIME,
            ),
            False,
        ),
        (
            "N05_tier2_pz60_outside_eatlas_pass",
            _base_row(region_s227=REG_VR_OUTER_ATLAS, pz0_gev=60.0, r_max=180.0, q0_raw=0.0, q1_raw=0.0),
            False,
        ),
        (
            "N06_w4_downvalid_no_nops23_pass",
            _base_row(
                region_s227=REG_NONE, pz0_gev=150.0, r_max=150.0, q0_raw=80.0, q1_raw=5.0, dt0=0.2,
                flags_s227=FLAG_IS_COLL | FLAG_DOWN_VALID | FLAG_VN0_VALID | FLAG_VN1_VALID | FLAG_HAS_CALIBRATED_TIME,
            ),
            False,
        ),
    ]

    results: dict[str, Any] = {
        "poisoned_caught": 0,
        "poisoned_total": len(poisoned_cases),
        "neg_passed": 0,
        "neg_total": len(neg_controls),
        "details": {},
    }
    for cname, exp_layer, row in poisoned_cases:
        rep = Stage227AtlasBlindingGuard.evaluate(row, is_vault_stream=False, is_mc_stream=False, abort_on_leak=False, label=cname)
        aborted = False
        try:
            Stage227AtlasBlindingGuard.evaluate(row, is_vault_stream=False, is_mc_stream=False, abort_on_leak=True, label=cname)
        except RuntimeError:
            aborted = True
        layer_hit = int(rep[exp_layer]) > 0
        ok = aborted and layer_hit
        results["details"][cname] = {"caught": aborted, "expected_layer": exp_layer, "expected_layer_hit": layer_hit}
        if ok:
            results["poisoned_caught"] += 1

    for cname, row, is_mc_c in neg_controls:
        passed = False
        try:
            out = Stage227AtlasBlindingGuard.evaluate(row, is_vault_stream=False, is_mc_stream=is_mc_c, abort_on_leak=True, label=cname)
            passed = (out["blinding_leaked_data"] == 0)
        except RuntimeError:
            passed = False
        results["details"][cname] = {"passed": passed}
        if passed:
            results["neg_passed"] += 1

    # Also verify Vault-flagged L2-L4 row is masked without false abort when is_vault_stream=True
    vault_l3_row = _base_row(
        region_s227=REG_CR_GEOM_OUTER, r_max=110.0, pz0_gev=150.0, q0_raw=1.0, q1_raw=1.0,
        flags_s227=FLAG_IS_COLL | FLAG_DOWN_VALID | FLAG_DOWN_NOPS23_VALID | FLAG_VN0_VALID | FLAG_VN1_VALID | FLAG_BLIND_L3 | FLAG_HAS_CALIBRATED_TIME,
    )
    v_rep = Stage227AtlasBlindingGuard.evaluate(vault_l3_row, is_vault_stream=True, abort_on_leak=True, label="vault_l3_ok")
    vault_mask_ok = bool(v_rep["blinding_leaked_data"] == 0 and v_rep["n_masked_vault_l3"] == 1 and not bool(v_rep["mask_optimizer_safe"][0]))
    results["vault_flagged_mask_ok"] = vault_mask_ok

    results["all_passed"] = (
        results["poisoned_caught"] == results["poisoned_total"]
        and results["neg_passed"] == results["neg_total"]
        and vault_mask_ok
    )
    return results


# ---------------------------------------------------------------------------
# 5. Canonical Contract-1 Binary SoA Loader (Dual-Format `samples` + `streams`)
# ---------------------------------------------------------------------------

def load_s227_soa(
    cache_dir: str | Path,
    *,
    streams: Sequence[str] | None = None,
    calib: Mapping[str, Any] | None = None,
    vetogm_offsets: Mapping[int, Mapping[str, Any]] | Mapping[str, Any] | None = None,
    enforce_blinding: bool = True,
) -> dict[str, Any]:
    """
    Zero-copy mmap loader for Contract-1 64B-aligned Schema 22701 `.bin` streams
    + `s227_soa_manifest.json` + `s227_soa_meta.npz`.
    Supports Canonical Contract Lock (`manifest["samples"]`, `"bin_file"`/`"file"`,
    list-of-dicts `"columns"`) AND seamlessly merges legacy/pilot `manifest["streams"]`
    + dict `"columns"`! Passes `vetogm_offsets` cleanly into `Stage227AtlasBlindingGuard`.
    """
    cdir = Path(cache_dir)
    mpath = cdir / "s227_soa_manifest.json"
    if not mpath.is_file():
        raise FileNotFoundError(f"Missing Contract 1 manifest: {mpath}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if enforce_blinding:
        Stage227AtlasBlindingGuard.assert_manifest_clean(manifest, label=str(mpath))

    out: dict[str, Any] = {"manifest": manifest, "meta": {}}
    meta_path = cdir / "s227_soa_meta.npz"
    if meta_path.is_file():
        with np.load(meta_path, allow_pickle=False) as npz:
            out["meta"] = {k: npz[k] for k in npz.files}

    # Merge BOTH canonical `samples` and legacy/pilot `streams` (never `or` dropping one!)
    merged_specs: dict[str, Any] = {}
    if isinstance(manifest.get("streams"), Mapping):
        merged_specs.update(manifest["streams"])
    if isinstance(manifest.get("samples"), Mapping):
        merged_specs.update(manifest["samples"])

    vg_off = vetogm_offsets if vetogm_offsets is not None else extract_vetogm_offsets_map(calib)

    req_streams = list(merged_specs.keys()) if streams is None else list(streams)
    for sname in req_streams:
        if sname not in merged_specs:
            out[sname] = None
            continue
        spec = merged_specs[sname]
        bname = spec.get("bin_file") or spec.get("file") or spec.get("bin_path")
        if not bname:
            out[sname] = {}
            continue
        bin_path = Path(bname) if Path(bname).is_absolute() else (cdir / str(bname))
        n_rows = int(spec.get("n_rows", 0))
        if n_rows <= 0 or not bin_path.is_file():
            out[sname] = {}
            continue

        mm = np.memmap(bin_path, dtype=np.uint8, mode="r")
        cols: dict[str, np.ndarray] = {}
        raw_cols = spec.get("columns", [])
        if isinstance(raw_cols, Mapping):
            col_iter = [(str(k), v) for k, v in raw_cols.items()]
        else:
            col_iter = [(str(c["name"]), c) for c in raw_cols if isinstance(c, Mapping) and "name" in c]

        for col_name, col_meta in col_iter:
            off = int(col_meta["offset"])
            dt = np.dtype(col_meta["dtype"])
            nbytes = n_rows * dt.itemsize
            cols[col_name] = np.frombuffer(mm[off : off + nbytes], dtype=dt, count=n_rows)

        if enforce_blinding and sname.startswith("data_"):
            Stage227AtlasBlindingGuard.evaluate(
                cols,
                vetogm_offsets=vg_off,
                is_vault_stream=(sname == "data_vault"),
                abort_on_leak=True,
                return_masks=False,
                label=f"load_s227_soa:{sname}",
            )
        out[sname] = cols

    return out


# Exact INT-6 Sec. 5.3 p. 33 / Tab. 18 neutral-hadron N_reach anchor at 2024 lumi (`120.13 fb^-1`)!
# (Note: `neutral_hadrons_xin.root` Feb 2023 FLUKA `FlukaXinRock2Test` has raw uncalibrated counts
# with 11 mu_neg vs 4 mu_pos files — NOT the 945/980 fb^-1 2024 Geant4 simulation of INT-6 Tab. 18!
# Anchor KS/KL/n directly to INT-6 Tab. 18 `N_reach` and scale nbar/Lambda/anti-Lambda via Xin E>=200 ratios!)
INT6_TAB18_LUMI_2024_FB = 120.13
INT6_TAB18_NREACH_2024: dict[int, float] = {
    310: 1513.0,   # K_S^0
    130: 1553.0,   # K_L^0
    2112: 1348.0,  # n
}
# Conservative secondary-species ratios vs `n` (2112) when `nh_xin` spectrum ratio is absent
NH_SECONDARY_RATIO_VS_NEUTRON_FALLBACK: dict[int, float] = {
    -2112: 0.25,  # anti-n
    3122: 0.30,   # Lambda
    -3122: 0.15,  # anti-Lambda
}
NH_HIGH_E_POWERLAW_ALPHA = 3.0


def _eval_nh_xin_species_weights(
    nh: Mapping[str, Any],
    calib: Mapping[str, Any] | None = None,
    meta: Mapping[str, Any] | None = None,
    *,
    target_lumi_invfb: float = RUN3_TOTAL_LUMI_INVFB,
    norm_report: dict[str, Any] | None = None,
) -> tuple[np.ndarray, bool]:
    """
    Evaluate per-event physical neutral-hadron flux weight at `target_lumi_invfb`:
      - Anchors `K_S^0 (310)`, `K_L^0 (130)`, `n (2112)` directly to **INT-6 Tab. 18** `N_reach`
        (`1513 / 1553 / 1348` at `120.13 fb^-1`, scaled to `target_lumi_invfb / 120.13`), and
        scales `nbar (-2112)`, `Lambda (3122)`, `anti-Lambda (-3122)` from `n (2112)` using the
        `E >= 200 GeV` species ratio in `neutral_hadrons_xin` (`calib["nh_xin_flux"]` / `meta`)!
      - Reads WP1 `ledger_stride_weight` + `ledger_n_total` for exact generated `N_gen` per
        `(sample_group, species)`.
      - For Xin-sampled guns (`100090–95`, `100096–101`, `100130–31`, already sampled on `[200, 960] GeV`
        matching Xin spectrum!): pins `e_min_g = 200.0` and applies exact constant `N_reach / N_gen`
        (ZERO double `(E/500)^-3` suppression!).
      - For linear-E guns (`100110–12`, `m3m_linE`, live `[100.05, 1500.0] GeV`): pins `[100, 1500] GeV`
        and reweights linear density onto the normalized Xin energy shape scaled to `N_reach`.
      - Initializes `w_out = np.zeros(n)` when `applied` is True so unmatched `truth_pdg == 0` rows
        receive `0.0` (NEVER `1.0` = `4000×` blowup!).
    """
    n = int(len(nh.get("pz0_gev", ())))
    if n == 0:
        return np.zeros(0, dtype=np.float64), False

    nh_flux = calib.get("nh_xin_flux") if isinstance(calib, Mapping) else None
    pdg_arr = _arr_i32(nh, ("truth_pdg",), 2112, n)
    runs_arr = _arr_i32(nh, ("run",), 100090, n)
    e_arr = _arr_f64(nh, ("truth_e_gev", "p0_gev", "pz0_gev"), 250.0, n)

    # Synthetic test fallback: explicit `species_scale`
    if (
        isinstance(nh_flux, Mapping)
        and isinstance(nh_flux.get("species_scale"), Mapping)
        and not (isinstance(nh_flux.get("species_map"), Mapping) and nh_flux["species_map"])
    ):
        w_out = np.zeros(n, dtype=np.float64)
        sp_scale = nh_flux["species_scale"]
        for pk, sv in sp_scale.items():
            try:
                w_out = np.where(pdg_arr == int(pk), float(sv), w_out)
            except (TypeError, ValueError):
                continue
        if norm_report is not None:
            norm_report["source"] = "calib.nh_xin_flux.species_scale"
        return w_out, True

    # Extract generated N_gen per MC run from `meta["ledger_run"]`, `ledger_n_total`, `ledger_stride_weight`!
    ngen_by_run: dict[int, float] = {}
    if isinstance(meta, Mapping) and "ledger_run" in meta and "ledger_n_total" in meta:
        l_run = np.asarray(meta["ledger_run"], dtype=np.int64)
        l_tot = np.asarray(meta["ledger_n_total"], dtype=np.float64)
        l_str_raw = meta.get("ledger_stride_weight", meta.get("ledger_stride"))
        l_str = np.asarray(l_str_raw, dtype=np.float64) if l_str_raw is not None else np.ones_like(l_tot)
        l_mc = np.asarray(meta.get("ledger_is_mc", np.ones(l_run.shape, dtype=np.int32)), dtype=np.int32)
        for r_i, n_t, s_i, m_i in zip(l_run, l_tot, l_str, l_mc):
            if m_i != 0 and math.isfinite(float(n_t)) and float(n_t) > 0.0:
                ri = int(r_i)
                ngen_by_run[ri] = ngen_by_run.get(ri, 0.0) + float(n_t) * max(1.0, float(s_i) if math.isfinite(float(s_i)) else 1.0)

    def _group_id(r: np.ndarray) -> np.ndarray:
        g = np.zeros(r.shape, dtype=np.int32)
        g = np.where((r >= 100090) & (r <= 100095), 1, g)
        g = np.where((r >= 100096) & (r <= 100101), 2, g)
        g = np.where((r >= 100110) & (r <= 100112), 3, g)
        g = np.where((r >= 100130) & (r <= 100131), 4, g)
        return g

    grp_arr = _group_id(runs_arr)

    # Load optional Xin shape histograms (used for E>=200 secondary species ratios & linE spectral shape!)
    xin_hists: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    xin_src = "int6_tab18_direct"
    if isinstance(nh_flux, Mapping) and isinstance(nh_flux.get("species_map"), Mapping) and nh_flux["species_map"]:
        xin_src = "int6_tab18_anchored+calib.nh_xin_flux"
        for pk_str, sp_obj in nh_flux["species_map"].items():
            if not isinstance(sp_obj, Mapping):
                continue
            try:
                pk_int = int(pk_str)
            except (TypeError, ValueError):
                continue
            ed_ref: np.ndarray | None = None
            vl_sum: np.ndarray | None = None
            for ch in ("minus", "plus"):
                hc = sp_obj.get(ch)
                if isinstance(hc, Mapping) and "edges" in hc and "vals" in hc:
                    ed = np.asarray(hc["edges"], dtype=np.float64)
                    vl = np.where(np.isfinite(np.asarray(hc["vals"], dtype=np.float64)), np.maximum(np.asarray(hc["vals"], dtype=np.float64), 0.0), 0.0)
                    if ed.size == vl.size + 1 and vl.size > 0:
                        if ed_ref is None:
                            ed_ref = ed
                            vl_sum = vl.copy()
                        elif vl.size == vl_sum.size:
                            vl_sum = vl_sum + vl
            if ed_ref is not None and vl_sum is not None:
                xin_hists[pk_int] = (ed_ref, vl_sum)
    elif isinstance(meta, Mapping):
        sp_pfx = {130: "130", 310: "310", 2112: "2112", -2112: "m2112", 3122: "3122", -3122: "m3122"}
        for pk_int, pfx in sp_pfx.items():
            ed_ref = None
            vl_sum = None
            for ch in ("minus", "plus"):
                ke = f"nh_xin__{pfx}_{ch}__edges"
                kv = f"nh_xin__{pfx}_{ch}__vals"
                if ke in meta and kv in meta:
                    ed = np.asarray(meta[ke], dtype=np.float64)
                    vl = np.where(np.isfinite(np.asarray(meta[kv], dtype=np.float64)), np.maximum(np.asarray(meta[kv], dtype=np.float64), 0.0), 0.0)
                    if ed.size == vl.size + 1 and vl.size > 0:
                        if ed_ref is None:
                            ed_ref = ed
                            vl_sum = vl.copy()
                        elif vl.size == vl_sum.size:
                            vl_sum = vl_sum + vl
            if ed_ref is not None and vl_sum is not None:
                xin_hists[pk_int] = (ed_ref, vl_sum)
                xin_src = "int6_tab18_anchored+meta.nh_xin_npz"

    # Compute exact INT-6 Tab. 18 anchored N_reach at `target_lumi_invfb` for all 6 neutral-hadron species!
    lumi_scale_2024 = float(target_lumi_invfb) / INT6_TAB18_LUMI_2024_FB

    def _xin_sum_ge_200(pk: int) -> float:
        if pk not in xin_hists:
            return 0.0
        ed, vl = xin_hists[pk]
        frac = np.clip((ed[1:] - np.maximum(ed[:-1], 200.0)) / np.maximum(ed[1:] - ed[:-1], 1e-9), 0.0, 1.0)
        return float(np.sum(vl * frac))

    xin_n_200 = _xin_sum_ge_200(2112)
    nreach_target: dict[int, float] = {}
    for pk_int in (310, 130, 2112, -2112, 3122, -3122):
        if pk_int in INT6_TAB18_NREACH_2024:
            nreach_target[pk_int] = INT6_TAB18_NREACH_2024[pk_int] * lumi_scale_2024
        else:
            x_sp = _xin_sum_ge_200(pk_int)
            ratio_vs_n = (x_sp / xin_n_200) if (x_sp > 0.0 and xin_n_200 > 0.0) else NH_SECONDARY_RATIO_VS_NEUTRON_FALLBACK[pk_int]
            nreach_target[pk_int] = INT6_TAB18_NREACH_2024[2112] * ratio_vs_n * lumi_scale_2024

    # Initialize to 0.0 so unmatched `truth_pdg == 0` rows NEVER keep weight `1.0`!
    w_out = np.zeros(n, dtype=np.float64)
    rep_groups: dict[str, Any] = {}
    applied_any = False

    for pk_int, n_reach_sp in nreach_target.items():
        m_sp_all = pdg_arr == pk_int
        if not np.any(m_sp_all):
            continue
        for g_val in np.unique(grp_arr[m_sp_all]):
            g_int = int(g_val)
            m_sg = m_sp_all & (grp_arr == g_int)
            if not np.any(m_sg):
                continue
            uniq_runs = np.unique(runs_arr[m_sg])
            n_gen_sg = sum(ngen_by_run.get(int(ur), 0.0) for ur in uniq_runs)
            if n_gen_sg <= 0.0:
                per_run_def = 1.0e5 if g_int == 4 else 2.0e5
                n_gen_sg = max(float(len(uniq_runs)) * per_run_def, float(np.count_nonzero(m_sg)))

            if g_int == 3:
                # Linear-E gun (`100110-12`, live P0 = [100.05, 1500.0] GeV): reweight linear density onto Xin shape!
                e_min_g, e_max_g = 100.0, 1500.0
                span_e = e_max_g - e_min_g
                e_sg = e_arr[m_sg]
                if pk_int in xin_hists:
                    ed_ref, vl_raw = xin_hists[pk_int]
                    e_max_hist = float(ed_ref[-1])
                    de_last = max(float(ed_ref[-1] - ed_ref[-2]), 1.0)
                    # Normalize Xin histogram over `E >= 200 GeV` (`INT-6 Tab. 18` threshold!) so `[200, 500]`
                    # sums directly to `n_reach_sp`, while `[100, 200)` scales proportionally via `vl_raw / tot_shape_200`!
                    frac_in_200 = np.clip((ed_ref[1:] - np.maximum(ed_ref[:-1], 200.0)) / np.maximum(ed_ref[1:] - ed_ref[:-1], 1e-9), 0.0, 1.0)
                    tot_shape_200 = float(np.sum(vl_raw * frac_in_200))
                    if tot_shape_200 > 0.0:
                        n_exp_bins = n_reach_sp * (vl_raw / tot_shape_200)
                        pos_tail = n_exp_bins[n_exp_bins > 0.0]
                        anchor_tail = float(pos_tail[-1]) if pos_tail.size > 0 else 0.0
                        in_hist = (e_sg >= e_min_g) & (e_sg <= e_max_hist)
                        w_sg = np.zeros_like(e_sg, dtype=np.float64)
                        if np.any(in_hist):
                            ib = np.clip(np.searchsorted(ed_ref, e_sg[in_hist], side="right") - 1, 0, n_exp_bins.size - 1)
                            de_b = np.maximum(ed_ref[ib + 1] - ed_ref[ib], 1.0)
                            w_sg[in_hist] = n_exp_bins[ib] / np.maximum(n_gen_sg * (de_b / span_e), 1.0)
                        if np.any(e_sg > e_max_hist) and anchor_tail > 0.0:
                            e_hi = np.maximum(e_sg[e_sg > e_max_hist], e_max_hist)
                            phi_e = (anchor_tail / de_last) * ((e_hi / e_max_hist) ** (-NH_HIGH_E_POWERLAW_ALPHA))
                            w_sg[e_sg > e_max_hist] = phi_e * (span_e / max(n_gen_sg, 1.0))
                        w_out[m_sg] = w_sg
                    else:
                        w_out[m_sg] = n_reach_sp / max(n_gen_sg, 1.0)
                else:
                    w_out[m_sg] = n_reach_sp / max(n_gen_sg, 1.0)
                e_min_rep = e_min_g
            else:
                # Xin-sampled guns (`100090-95`, `100096-101`, `100130-31`, live [200, 960] GeV):
                # already drawn from Xin spectrum (incl. ~14% E > 500 GeV!), so exact constant weight = N_reach / N_gen!
                e_min_rep = 200.0
                w_out[m_sg] = n_reach_sp / max(n_gen_sg, 1.0)

            rep_groups[f"grp{g_int}_pdg{pk_int}"] = {
                "n_reach_target": float(n_reach_sp),
                "n_gen": float(n_gen_sg),
                "e_min_gev": float(e_min_rep),
                "w_per_evt": float(n_reach_sp / max(n_gen_sg, 1.0)),
                "runs": [int(ur) for ur in uniq_runs],
            }
            applied_any = True

    if applied_any and norm_report is not None:
        norm_report.update({
            "source": xin_src,
            "formula": "INT6_Tab18_Nreach(120.13 fb^-1) * (target_lumi / 120.13) / N_gen",
            "int6_tab18_lumi_2024_fb": INT6_TAB18_LUMI_2024_FB,
            "nreach_target_lumi": {str(k): float(v) for k, v in nreach_target.items()},
            "groups": rep_groups,
        })
    return (w_out, True) if applied_any else (np.ones(n, dtype=np.float64), False)


# Canonical Run-3 & 2022-2024 luminosity constants (`s224_fast_xsec_engine.py:132-141`)
RUN22_24_TOTAL_LUMI_INVFB = 186.175
RUN3_GEOM_LUMI_FB: dict[str, float] = {
    "2022_2023": 66.045139,
    "2024_noCaloNu": 199.841462,
    "2024_CaloNu": 70.033105,
}
RUN22_24_GEOM_LUMI_FB: dict[str, float] = {
    "2022_2023": 66.045139,
    "2024_noCaloNu": 50.096985,
    "2024_CaloNu": 70.033105,
}
# Nominal FTFP_BERT 10 ab^-1 (10,000 fb^-1) GENIE V7 run weights (`s224:158-180, 900-910`; `s226:1424-1442`)
GENIE_V7_NOM_RUN_WEIGHTS_335P92: dict[int, float] = {
    200082: RUN3_GEOM_LUMI_FB["2022_2023"] / 10_000.0,
    200083: RUN3_GEOM_LUMI_FB["2022_2023"] / 10_000.0,
    200089: RUN3_GEOM_LUMI_FB["2022_2023"] / 10_000.0,
    200093: RUN3_GEOM_LUMI_FB["2024_noCaloNu"] / 10_000.0,
    200094: RUN3_GEOM_LUMI_FB["2024_noCaloNu"] / 10_000.0,
    200100: RUN3_GEOM_LUMI_FB["2024_noCaloNu"] / 10_000.0,
    200139: RUN3_GEOM_LUMI_FB["2024_CaloNu"] / 10_000.0,
    200140: RUN3_GEOM_LUMI_FB["2024_CaloNu"] / 10_000.0,
    200146: RUN3_GEOM_LUMI_FB["2024_CaloNu"] / 10_000.0,
}
# Nominal 100 ab^-1 downstream GENIE runs (`stage118:63-78`): 200131-136 (22/23), 200184-189 (2024)
GENIE_DOWN100_NOM_2223_RUNS = (200131, 200132, 200133, 200134, 200135, 200136)
GENIE_DOWN100_NOM_2024_RUNS = (200184, 200185, 200186, 200187, 200188, 200189)
GENIE_DOWN100_CONTROL_RUNS = (200078, 200079)  # magnet-material G4 controls -> ALWAYS zero!


def _is_raw_unit_weights(w_arr: np.ndarray) -> bool:
    """
    Detect raw unnormalized `vault_weight == 1.0f` / `strideWeight == 1.0` arrays WITHOUT any global
    `id(arr)` ABA cache (exact `|w - 1.0| <= 1e-6` check so `tn in (0.95, 1.05) \\ {1.0}` NEVER double-scales!).
    """
    pos = w_arr[np.isfinite(w_arr) & (w_arr > 0.0)]
    if pos.size == 0:
        return False
    # Sample up to 65536 evenly spaced entries for O(1) cost on multi-million-row arrays
    if pos.size > 65536:
        step = max(1, pos.size // 65536)
        pos = pos[::step]
    return bool(np.all(np.abs(pos - 1.0) <= 1e-6))


def normalize_mc_phys_weights_to_335p92_fb(
    soa: Any,
    calib: Mapping[str, Any] | None = None,
    *,
    target_lumi_invfb: float = RUN3_TOTAL_LUMI_INVFB,
) -> dict[str, float]:
    """
    Idempotently normalize ALL raw unnormalized MC streams whose `weight` column was stored at
    `vault_weight = 1.0f` / `strideWeight = 1` onto physical `335.92 fb^-1` units (0 global `id()` ABA cache!):
      - `genie_v7`: exact nominal `FTFP_BERT` Run-3 weights (`s224:158-180, 900-910`, `s226:1424-1442`),
        zeroing out alt-G4 / alt-flux systematic runs so nominal yields are NEVER 30x-300x inflated!
      - `fluka_v6`: checks raw unit weights (`median≈1, p90≈1`) BEFORE Step 1; disjoint `stratum_id==0`
        (`r_vn<160`) + rescaled `stratum_id==20` (`r_vn>=160`) partition matching `calib.py:1368-1441`
        scaled onto Data prompt-muon Run-3 exposure via WP1 `flux_5d_by_era["total_muon_flux_norm"]`!
      - `genie_down100`: zeroes magnet controls `200078/79`; uses `RUN3_GEOM_LUMI_FB / 100,000`
        when nominal `200131-136`/`200184-189` exist; when frozen WP1 SoA contains ONLY alt-flux
        `200190-212`, era-balances via `FASER_FaserMC.pdf p.19-20` (`67.5` vs `32.5 ab^-1`) and
        re-anchors downstream (`vz >= -1769.65`) yield to nominal `genie_v7`!
      - `mc_nh_eos`: exact INT-6 Tab. 18 `N_reach` normalized per `(sample_group, species)` using
        WP1 `ledger_stride_weight` + `ledger_n_total`.
      - `mc_muon_eos`: kept unscaled/diagnostic unless explicit `calib["muon_gun_flux_scale"]` is provided.
    Sets `soa["_s227_lumi_normalized"] = True`, `soa["_s227_nh_normalized"]`, `soa["_s227_mc_norm_report"]`.
    """
    if not isinstance(soa, Mapping):
        return {}
    if soa.get("_s227_lumi_normalized"):
        return dict(soa.get("_s227_lumi_scales", {}))

    scales: dict[str, float] = {}
    mc_report: dict[str, Any] = {"target_lumi_invfb": float(target_lumi_invfb)}
    lumi_ratio = float(target_lumi_invfb) / RUN3_TOTAL_LUMI_INVFB

    # 0a. GENIE V7 (`ConsumerVaultAndS0.cxx:508` packs raw `vault_weight = 1.0f` across nominal + alt-G4/flux!)
    g_v7 = soa.get("genie_v7")
    if g_v7 and len(g_v7.get("weight", ())) > 0:
        w = np.asarray(g_v7["weight"], dtype=np.float64)
        pos = w[w > 0.0]
        if pos.size > 0 and float(np.median(pos)) > 0.5:
            if "w_genie_nom" in g_v7:
                w_nom = np.asarray(g_v7["w_genie_nom"], dtype=np.float64) * lumi_ratio
                w_out_g = np.where(np.isfinite(w_nom) & (w_nom > 0.0), w_nom, 0.0).astype(np.float64)
                g_v7["weight"] = w_out_g
                pos_n = w_out_g[w_out_g > 0.0]
                scales["genie_v7"] = float(np.mean(pos_n)) if pos_n.size > 0 else 0.0
                mc_report["genie_v7"] = {"mode": "w_genie_nom", "n_pos": int(pos_n.size)}
            elif "run" in g_v7:
                runs_g = np.asarray(g_v7["run"], dtype=np.int64)
                w_new = np.zeros_like(w, dtype=np.float64)
                has_nom_run = False
                for rn, wt in GENIE_V7_NOM_RUN_WEIGHTS_335P92.items():
                    m_rn = runs_g == int(rn)
                    if np.any(m_rn):
                        has_nom_run = True
                        w_new[m_rn] = w[m_rn] * float(wt) * lumi_ratio
                if has_nom_run:
                    g_v7["weight"] = w_new
                    pos_n = w_new[w_new > 0.0]
                    scales["genie_v7"] = float(np.mean(pos_n)) if pos_n.size > 0 else 0.0
                    mc_report["genie_v7"] = {"mode": "ftfp_bert_nominal_10ab", "n_pos": int(pos_n.size), "n_zeroed": int(len(w) - pos_n.size)}
                else:
                    scales["genie_v7"] = 1.0
                    mc_report["genie_v7"] = {"mode": "custom_runs_untouched"}
            else:
                scales["genie_v7"] = 1.0
        else:
            scales["genie_v7"] = 1.0
            mc_report["genie_v7"] = {"mode": "prescaled_synthetic"}

    # 0b. FLUKA V6 (`ConsumerVaultAndS0.cxx:547` packs `vault_weight = 1.0f`; `sid==0` + `sid==20` joined!)
    fl = soa.get("fluka_v6")
    if fl and len(fl.get("weight", ())) > 0:
        if fl.get("_s227_w_fluka_norm"):
            scales["fluka_v6"] = 1.0
            mc_report["fluka_v6"] = {"mode": "already_normalized_tagged"}
        else:
            w = np.asarray(fl["weight"], dtype=np.float64).copy()
            # Check exact raw `1.0f` unit weights BEFORE Step 1 so:
            #   - Already-normalized shallow copies / copied dicts NEVER wipe `sid==20` in Step 1,
            #   - `tn in (0.95, 1.05) \ {1.0}` NEVER double-scales,
            #   - Zero global `id()` ABA collisions on freed arrays!
            has_sid = "stratum_id" in fl
            sid_f = np.asarray(fl["stratum_id"], dtype=np.int32) if has_sid else np.zeros(len(w), dtype=np.int32)
            m_v6 = (sid_f == 0) if has_sid else np.ones(len(w), dtype=bool)
            m_21 = (sid_f == 20) if has_sid else np.zeros(len(w), dtype=bool)
            w_check = w[m_v6 & (w > 0.0)] if np.any(m_v6 & (w > 0.0)) else w[w > 0.0]
            is_raw_fluka = _is_raw_unit_weights(w_check)

            # Step 1: exact WP1 disjoint partition (`calib.py:1368-1441`) ONLY on raw unpartitioned FLUKA!
            ratio_21_to_v6: float | None = None
            if is_raw_fluka and has_sid and np.any(m_v6) and np.any(m_21):
                if "r_vn" in fl:
                    rv_f = np.asarray(fl["r_vn"], dtype=np.float64)
                elif "x_vn" in fl and "y_vn" in fl:
                    rv_f = np.hypot(np.asarray(fl["x_vn"], dtype=np.float64), np.asarray(fl["y_vn"], dtype=np.float64))
                else:
                    rv_f = np.full(len(w), np.nan, dtype=np.float64)
                fin_rv = np.isfinite(rv_f)
                w[~fin_rv] = 0.0
                # Match `s227_hardware_and_flux_calib.py:1368-1378` cuts when columns exist!
                sel_ov = fin_rv & (rv_f < 280.0) & (w > 0.0)
                if "flags_s227" in fl:
                    fl_b = np.asarray(fl["flags_s227"], dtype=np.uint32)
                    if np.any((fl_b & FLAG_PASS_DOWN_SCINT_NOM) != 0):
                        sel_ov &= (fl_b & FLAG_PASS_DOWN_SCINT_NOM) != 0
                if "p0_gev" in fl:
                    p0_f = np.asarray(fl["p0_gev"], dtype=np.float64)
                    sel_ov &= np.isfinite(p0_f) & (p0_f >= 12.0) & (p0_f <= 3000.0)
                if "pz0_gev" in fl:
                    pz_f = np.asarray(fl["pz0_gev"], dtype=np.float64)
                    sel_ov &= np.isfinite(pz_f) & (pz_f > 0.0)
                if "theta_mrad" in fl:
                    th_f = np.asarray(fl["theta_mrad"], dtype=np.float64)
                    sel_ov &= np.isfinite(th_f) & (th_f < 130.0)
                if "charge" in fl:
                    ch_f = np.asarray(fl["charge"], dtype=np.int32)
                    sel_ov &= (ch_f == -1) | (ch_f == 1)
                for fk in ("px0_gev", "py0_gev", "x_vn", "y_vn"):
                    if fk in fl:
                        sel_ov &= np.isfinite(np.asarray(fl[fk], dtype=np.float64))
                ov_v6 = m_v6 & sel_ov & (rv_f >= 100.0) & (rv_f < 160.0)
                ov_21 = m_21 & sel_ov & (rv_f >= 100.0) & (rv_f < 160.0)
                sw_v6 = float(np.sum(w[ov_v6])) if np.any(ov_v6) else 0.0
                sw_21 = float(np.sum(w[ov_21])) if np.any(ov_21) else 0.0
                if sw_v6 > 0.0 and sw_21 > 0.0:
                    ratio_21_to_v6 = sw_v6 / sw_21
                    w[m_21] *= ratio_21_to_v6
                    w[(m_v6 & (rv_f >= 160.0)) | (m_21 & (rv_f < 160.0))] = 0.0
                elif sw_v6 > 0.0:
                    w[m_21] = 0.0

            # Step 2: absolute Run-3 Data/FLUKA prompt-muon exposure scale when raw `weight == 1.0`
            if is_raw_fluka:
                sf_fluka: float | None = None
                fl_mode = "unanchored"
                if isinstance(calib, Mapping):
                    fmap = calib.get("flux_5d_by_era") or calib.get("flux_5d")
                    if isinstance(fmap, Mapping):
                        tn = fmap.get("total_muon_flux_norm")
                        if (
                            isinstance(tn, (int, float))
                            and not isinstance(tn, bool)
                            and math.isfinite(float(tn))
                            and float(tn) > 0.0
                            and (bool(fmap.get("eras")) or abs(float(tn) - 1.0) > 1e-6)
                        ):
                            sf_fluka = float(tn) * lumi_ratio
                            fl_mode = "calib_total_muon_flux_norm"
                    if sf_fluka is None and "fluka_lumi_scale" in calib:
                        flv = calib["fluka_lumi_scale"]
                        if isinstance(flv, (int, float)) and not isinstance(flv, bool) and math.isfinite(float(flv)) and float(flv) > 0.0:
                            sf_fluka = float(flv) * lumi_ratio
                            fl_mode = "calib_fluka_lumi_scale"
                if sf_fluka is None:
                    # Standalone Data/FLUKA prompt-muon anchor with stream-wide COLL + DOWN_SCINT flags (chunked!)
                    sw_d_pr = 0.0
                    for dk in ("data_vault", "data_wide"):
                        dst = soa.get(dk)
                        if not dst or len(dst.get("weight", ())) == 0:
                            continue
                        nd_s = len(dst["weight"])
                        cs_a = 4_000_000
                        has_fl_d = "flags_s227" in dst
                        has_dc = False
                        has_ds = False
                        if has_fl_d:
                            for s_i in range(0, nd_s, cs_a):
                                fld_chk = np.asarray(dst["flags_s227"][s_i : min(nd_s, s_i + cs_a)], dtype=np.uint32)
                                if not has_dc and np.any((fld_chk & FLAG_IS_COLL) != 0):
                                    has_dc = True
                                if not has_ds and np.any((fld_chk & FLAG_PASS_DOWN_SCINT_NOM) != 0):
                                    has_ds = True
                                if has_dc and has_ds:
                                    break
                        for s_i in range(0, nd_s, cs_a):
                            e_i = min(nd_s, s_i + cs_a)
                            nc = e_i - s_i
                            wd = np.asarray(dst["weight"][s_i:e_i], dtype=np.float64)
                            qd0 = np.asarray(dst["q0_raw"][s_i:e_i]) if "q0_raw" in dst else np.zeros(nc)
                            qd1 = np.asarray(dst["q1_raw"][s_i:e_i]) if "q1_raw" in dst else np.zeros(nc)
                            dd0 = np.asarray(dst["dt0"][s_i:e_i]) if "dt0" in dst else np.zeros(nc)
                            dd1 = np.asarray(dst["dt1"][s_i:e_i]) if "dt1" in dst else np.zeros(nc)
                            rvd = np.asarray(dst["r_vn"][s_i:e_i]) if "r_vn" in dst else np.zeros(nc)
                            rmd = np.asarray(dst["r_max"][s_i:e_i]) if "r_max" in dst else np.zeros(nc)
                            rid = np.asarray(dst["r_ift"][s_i:e_i]) if "r_ift" in dst else np.zeros(nc)
                            thd = np.asarray(dst["theta_mrad"][s_i:e_i]) if "theta_mrad" in dst else np.zeros(nc)
                            pzd = np.asarray(dst["pz0_gev"][s_i:e_i]) if "pz0_gev" in dst else np.full(nc, 100.0)
                            fld = np.asarray(dst["flags_s227"][s_i:e_i], dtype=np.uint32) if has_fl_d else np.zeros(nc, dtype=np.uint32)
                            mp_d = (
                                np.isfinite(wd) & (wd > 0.0) & ((fld & FLAG_DEAD_VN_HV) == 0)
                                & (((fld & FLAG_IS_COLL) != 0) if has_dc else np.ones(nc, dtype=bool))
                                & (((fld & FLAG_PASS_DOWN_SCINT_NOM) != 0) if has_ds else np.ones(nc, dtype=bool))
                                & (qd0 >= 30.0) & (qd1 >= 30.0) & (np.abs(dd0) <= 1.5) & (np.abs(dd1) <= 1.5)
                                & np.isfinite(rvd) & (rvd < 160.0)
                                & np.isfinite(rmd) & (rmd < 135.0) & np.isfinite(rid) & (rid < 135.0)
                                & np.isfinite(thd) & (thd < 55.0) & np.isfinite(pzd) & (pzd >= 25.0)
                            )
                            if np.any(mp_d):
                                sw_d_pr += float(np.sum(wd[mp_d]))
                        if sw_d_pr > 0.0:
                            break
                    if sw_d_pr > 0.0:
                        nf_s = len(w)
                        qf0 = np.asarray(fl.get("q0_raw", np.zeros(nf_s)), dtype=np.float64)
                        qf1 = np.asarray(fl.get("q1_raw", np.zeros(nf_s)), dtype=np.float64)
                        df0 = np.asarray(fl.get("dt0", np.zeros(nf_s)), dtype=np.float64)
                        df1 = np.asarray(fl.get("dt1", np.zeros(nf_s)), dtype=np.float64)
                        rvf = np.asarray(fl.get("r_vn", np.zeros(nf_s)), dtype=np.float64)
                        rmf = np.asarray(fl.get("r_max", np.zeros(nf_s)), dtype=np.float64)
                        rif = np.asarray(fl.get("r_ift", np.zeros(nf_s)), dtype=np.float64)
                        thf = np.asarray(fl.get("theta_mrad", np.zeros(nf_s)), dtype=np.float64)
                        pzf = np.asarray(fl.get("pz0_gev", np.full(nf_s, 100.0)), dtype=np.float64)
                        flf = np.asarray(fl.get("flags_s227", np.zeros(nf_s, dtype=np.uint32)), dtype=np.uint32)
                        has_fs = np.any((flf & FLAG_PASS_DOWN_SCINT_NOM) != 0)
                        mp_f = (
                            (w > 0.0)
                            & (((flf & FLAG_PASS_DOWN_SCINT_NOM) != 0) if has_fs else np.ones(nf_s, dtype=bool))
                            & (qf0 >= 30.0) & (qf1 >= 30.0) & (np.abs(df0) <= 1.5) & (np.abs(df1) <= 1.5)
                            & np.isfinite(rvf) & (rvf < 160.0)
                            & np.isfinite(rmf) & (rmf < 135.0) & np.isfinite(rif) & (rif < 135.0)
                            & np.isfinite(thf) & (thf < 55.0) & np.isfinite(pzf) & (pzf >= 25.0)
                        )
                        sw_f_pr = float(np.sum(w[mp_f])) if np.any(mp_f) else 0.0
                        if sw_f_pr > 0.0:
                            sf_fluka = (sw_d_pr / sw_f_pr) * lumi_ratio
                            fl_mode = "standalone_data_vault_prompt_anchor"
                if sf_fluka is None:
                    sf_fluka = 1.0
                fl["weight"] = (w * sf_fluka).astype(np.float64)
                if isinstance(fl, dict):
                    fl["_s227_w_fluka_norm"] = True
                scales["fluka_v6"] = float(sf_fluka)
                mc_report["fluka_v6"] = {"mode": fl_mode, "scale": float(sf_fluka), "ratio_21_to_v6": ratio_21_to_v6}
            else:
                if isinstance(fl, dict):
                    fl["_s227_w_fluka_norm"] = True
                scales["fluka_v6"] = 1.0
                mc_report["fluka_v6"] = {"mode": "prescaled_or_already_normalized", "ratio_21_to_v6": ratio_21_to_v6}

    # 1. GENIE 100 ab^-1 downstream (`stage118:63-107`, `FASER_FaserMC.pdf p.19-20`):
    #    - ALWAYS zero magnet-material controls `200078/79`!
    #    - If nominal `200131-136` (22/23) / `200184-189` (2024) exist, apply exact `RUN3_GEOM_LUMI_FB / 100_000`.
    #    - If frozen WP1 SoA contains ONLY alt-flux `200190-212`, era-balance using `FASER_FaserMC.pdf p.19-20`
    #      model exposures (`67.5 ab^-1` for 2024 `200190-204` vs `32.5 ab^-1` for 22/23 `200205-212`), then
    #      re-anchor downstream (`vz >= -1769.65`) yield strictly onto nominal `genie_v7`!
    g_dn = soa.get("genie_down100")
    if g_dn and len(g_dn.get("weight", ())) > 0:
        w = np.asarray(g_dn["weight"], dtype=np.float64)
        pos = w[w > 0.0]
        if pos.size > 0 and float(np.median(pos)) > 0.5:
            runs_dn = np.asarray(g_dn.get("run", np.zeros(len(w), dtype=np.int64)), dtype=np.int64)
            m_nom22 = np.isin(runs_dn, GENIE_DOWN100_NOM_2223_RUNS)
            m_nom24 = np.isin(runs_dn, GENIE_DOWN100_NOM_2024_RUNS)
            m_alt24 = (runs_dn >= 200190) & (runs_dn <= 200204)
            m_alt22 = (runs_dn >= 200205) & (runs_dn <= 200212)
            m_ctrl = np.isin(runs_dn, GENIE_DOWN100_CONTROL_RUNS)

            if np.any(m_nom22) or np.any(m_nom24):
                w_new = np.zeros_like(w, dtype=np.float64)
                w_new[m_nom22] = w[m_nom22] * (RUN3_GEOM_LUMI_FB["2022_2023"] / 100_000.0) * lumi_ratio
                w_new[m_nom24] = w[m_nom24] * ((RUN3_GEOM_LUMI_FB["2024_noCaloNu"] + RUN3_GEOM_LUMI_FB["2024_CaloNu"]) / 100_000.0) * lumi_ratio
                g_dn["weight"] = w_new
                pos_n = w_new[w_new > 0.0]
                scales["genie_down100"] = float(np.mean(pos_n)) if pos_n.size > 0 else 0.0
                mc_report["genie_down100"] = {
                    "mode": "nominal_100ab_200131_189",
                    "n_pos": int(pos_n.size),
                    "n_zeroed": int(len(w) - pos_n.size),
                }
            elif np.any(m_alt24) or np.any(m_alt22):
                # Era-balance using `FASER_FaserMC.pdf p.19-20` model exposures: `67.5 ab^-1` (2024) vs `32.5 ab^-1` (22/23)
                w_rel = np.zeros_like(w, dtype=np.float64)
                l_24 = RUN3_GEOM_LUMI_FB["2024_noCaloNu"] + RUN3_GEOM_LUMI_FB["2024_CaloNu"]
                l_22 = RUN3_GEOM_LUMI_FB["2022_2023"]
                if np.any(m_alt24):
                    w_rel[m_alt24] = w[m_alt24] * (l_24 / 67_500.0) * lumi_ratio
                if np.any(m_alt22):
                    w_rel[m_alt22] = w[m_alt22] * (l_22 / 32_500.0) * lumi_ratio
                w_rel[m_ctrl] = 0.0

                def _down_anchor_mask(st_g: Mapping[str, np.ndarray]) -> np.ndarray:
                    ng_s = len(st_g["weight"])
                    vz_s = np.asarray(st_g.get("truth_vz_mm", np.full(ng_s, -1700.0)), dtype=np.float64)
                    q0_s = np.asarray(st_g.get("q0_raw", np.zeros(ng_s)), dtype=np.float64)
                    q1_s = np.asarray(st_g.get("q1_raw", np.zeros(ng_s)), dtype=np.float64)
                    ms_a = np.isfinite(vz_s) & (vz_s >= -1769.65) & np.isfinite(q0_s) & (q0_s < 30.0) & np.isfinite(q1_s) & (q1_s < 30.0)
                    if "flags_s227" in st_g:
                        fl_s = np.asarray(st_g["flags_s227"], dtype=np.uint32)
                        if np.any((fl_s & FLAG_PASS_DOWN_SCINT_NOM) != 0):
                            ms_a &= (fl_s & FLAG_PASS_DOWN_SCINT_NOM) != 0
                    return ms_a

                y_dn_raw = float(np.sum(w_rel[_down_anchor_mask(g_dn)]))
                y_v7_dn = 0.0
                if g_v7 and len(g_v7.get("weight", ())) > 0:
                    w_v7_cur = np.asarray(g_v7["weight"], dtype=np.float64)
                    y_v7_dn = float(np.sum(w_v7_cur[_down_anchor_mask(g_v7)]))
                if y_v7_dn > 0.0 and y_dn_raw > 0.0:
                    anc_r = y_v7_dn / y_dn_raw
                    w_new = (w_rel * anc_r).astype(np.float64)
                    g_dn["weight"] = w_new
                    pos_n = w_new[w_new > 0.0]
                    scales["genie_down100"] = float(np.mean(pos_n)) if pos_n.size > 0 else 0.0
                    mc_report["genie_down100"] = {
                        "mode": "altflux_200190_212_reanchored_to_genie_v7",
                        "era_exposures_ab": {"2024_200190_204": 67.5, "2223_200205_212": 32.5},
                        "anchor_ratio": float(anc_r),
                        "y_v7_down": float(y_v7_dn),
                        "y_dn_pre_anchor": float(y_dn_raw),
                        "n_ctrl_zeroed": int(np.count_nonzero(m_ctrl)),
                    }
                else:
                    g_dn["weight"] = np.zeros_like(w, dtype=np.float64)
                    scales["genie_down100"] = 0.0
                    mc_report["genie_down100"] = {
                        "mode": "zeroed_fallback_to_genie_v7",
                        "y_v7_down": float(y_v7_dn),
                        "y_dn_pre_anchor": float(y_dn_raw),
                    }
            else:
                w_new = (w * (float(target_lumi_invfb) / 100_000.0)).astype(np.float64)
                w_new[m_ctrl] = 0.0
                g_dn["weight"] = w_new
                scales["genie_down100"] = float(target_lumi_invfb) / 100_000.0
                mc_report["genie_down100"] = {"mode": "generic_100ab"}
        else:
            scales["genie_down100"] = 1.0
            mc_report["genie_down100"] = {"mode": "prescaled_synthetic"}

    # 2. Neutral hadrons (`mc_nh_eos`): exact INT-6 Tab. 18 `N_reach` anchored (NEVER 335.92/100_000!)
    nh = soa.get("mc_nh_eos")
    nh_normalized_flag = False
    if nh and len(nh.get("weight", ())) > 0:
        w = np.asarray(nh["weight"], dtype=np.float64)
        pos = w[w > 0.0]
        if pos.size > 0 and float(np.median(pos)) > 0.5:
            nh_rep: dict[str, Any] = {}
            w_xin, used_xin = _eval_nh_xin_species_weights(
                nh, calib, soa.get("meta"), target_lumi_invfb=float(target_lumi_invfb), norm_report=nh_rep
            )
            if used_xin:
                nh["weight"] = (w * w_xin).astype(np.float64)
                nh_normalized_flag = True
                scales["mc_nh_eos"] = float(np.mean(w_xin))
                mc_report["mc_nh_eos"] = nh_rep
            elif isinstance(calib, Mapping) and "nh_lumi_scale" in calib:
                sf_nh = float(calib["nh_lumi_scale"])
                nh["weight"] = (w * sf_nh).astype(np.float64)
                nh_normalized_flag = True
                scales["mc_nh_eos"] = sf_nh
                mc_report["mc_nh_eos"] = {"mode": "calib_nh_lumi_scale", "scale": sf_nh}
            else:
                scales["mc_nh_eos"] = 1.0
                mc_report["mc_nh_eos"] = {"mode": "no_nh_xin_source"}
        else:
            nh_normalized_flag = True
            scales["mc_nh_eos"] = 1.0
            mc_report["mc_nh_eos"] = {"mode": "prescaled_synthetic"}

    # 3. Heterogeneous targeted `100xxx` muon guns (`mc_muon_eos`): keep diagnostic/unscaled
    # unless an explicit `calib["muon_gun_flux_scale"]` is supplied.
    mu_e = soa.get("mc_muon_eos")
    if mu_e and len(mu_e.get("weight", ())) > 0:
        w = np.asarray(mu_e["weight"], dtype=np.float64)
        pos = w[w > 0.0]
        if pos.size > 0 and float(np.median(pos)) > 0.5 and isinstance(calib, Mapping) and "muon_gun_flux_scale" in calib:
            mu_scale = float(calib["muon_gun_flux_scale"])
            mu_e["weight"] = (w * mu_scale).astype(np.float64)
            scales["mc_muon_eos"] = mu_scale
        else:
            scales["mc_muon_eos"] = 1.0

    if isinstance(soa, dict):
        soa["_s227_lumi_normalized"] = True
        soa["_s227_nh_normalized"] = nh_normalized_flag
        soa["_s227_lumi_scales"] = dict(scales)
        soa["_s227_mc_norm_report"] = mc_report
    return scales


def compute_in_vault_covered_mask(ev: Mapping[str, np.ndarray]) -> np.ndarray:
    """
    Shared canonical WP1 Vault coverage mask excluding the 2022-2024 halo gap
    (exact match to `s227_hardware_and_flux_calib.py:1397-1410` — imported by WP3 & WP4!):
      - `r_max < 135`, `r_ift < 135`, `theta_mrad < 55`, `pz0_gev >= 25`
      - EXCLUDING `vault_22_24_halo_gap`: `~FLAG_HAS_VETOGM & (pz0 > 100) & (r_vn >= 120) &
        ((r_max >= 95) | (r_ift >= 95) | (theta >= 25))`!
    """
    n = int(len(ev.get("pz0_gev", ())))
    if n == 0:
        return np.zeros(0, dtype=bool)
    fl = _arr_u32(ev, ("flags_s227", "flags"), 0, n)
    r_max = _arr_f64(ev, ("r_max",), np.nan, n)
    r_ift = _arr_f64(ev, ("r_ift",), np.nan, n)
    r_vn = _arr_f64(ev, ("r_vn",), np.nan, n)
    theta = _arr_f64(ev, ("theta_mrad",), np.nan, n)
    pz0 = np.asarray(ev["pz0_gev"], dtype=np.float64)
    has_vg = (fl & FLAG_HAS_VETOGM) != 0
    vault_22_24_halo_gap = (
        (~has_vg)
        & np.isfinite(pz0) & (pz0 > 100.0)
        & np.isfinite(r_vn) & (r_vn >= 120.0)
        & ((r_max >= 95.0) | (r_ift >= 95.0) | (theta >= 25.0))
    )
    return (
        np.isfinite(r_max) & (r_max < 135.0)
        & np.isfinite(r_ift) & (r_ift < 135.0)
        & np.isfinite(theta) & (theta < 55.0)
        & np.isfinite(pz0) & (pz0 >= 25.0)
        & (~vault_22_24_halo_gap)
    )


# Alias for WP4 cross-compatibility
normalize_mc_stream_weights = normalize_mc_phys_weights_to_335p92_fb


# ---------------------------------------------------------------------------
# 6. Selection-Rule-Agnostic Cut Mask Evaluator
# ---------------------------------------------------------------------------

def compute_signed_inward_margins(
    ev: Mapping[str, np.ndarray],
    calib: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    edges = _get_vn_edges_from_calib(calib)
    x_vn = np.asarray(ev["x_vn"], dtype=np.float64)
    y_vn = np.asarray(ev["y_vn"], dtype=np.float64)
    d_in_vn = np.minimum(
        np.minimum(x_vn - edges[0], edges[1] - x_vn),
        np.minimum(y_vn - edges[2], edges[3] - y_vn),
    )

    x_v1 = np.asarray(ev.get("x_v1", ev.get("x_ift", x_vn)), dtype=np.float64)
    y_v1 = np.asarray(ev.get("y_v1", ev.get("y_ift", y_vn)), dtype=np.float64)
    d_in_box = np.minimum(
        np.minimum(x_v1 - FNB_X_MIN_MM, FNB_X_MAX_MM - x_v1),
        np.minimum(y_v1 - FNB_Y_MIN_MM, FNB_Y_MAX_MM - y_v1),
    )
    return d_in_vn, d_in_box


def eval_vetonu_quiet_mask(
    ev: Mapping[str, np.ndarray],
    rule: CutRule,
    *,
    allow_prd_legacy: bool = False,
) -> np.ndarray:
    """
    Evaluate VetoNu quiet mask cleanly separating `q_raw` (primary) and `q_red_prd` (legacy).
    Legacy `q_red_prd` strictly follows `TimingBlindingGuard.h:471-499`:
      valid iff `FLAG_HAS_RED` (when flags present), finite, `>= -5.0`, and `|q_red + 1.0| > 1e-6`
      (preserving valid `[-5, 0) -> 0.0f` oversubtraction clamps); otherwise falls back to `q_raw < 40.0`!
    """
    Stage227AtlasBlindingGuard.assert_zero_reduced_charge(
        charge_mode=rule.charge_mode,
        allow_prd_legacy=allow_prd_legacy,
        label=f"eval_vetonu_quiet_mask:{rule.rule_id}",
    )
    q0_raw = np.asarray(ev["q0_raw"], dtype=np.float64)
    q1_raw = np.asarray(ev["q1_raw"], dtype=np.float64)
    qcut = float(rule.q_vn_cut_pc)

    if rule.charge_mode == "q_raw":
        return np.isfinite(q0_raw) & (q0_raw < qcut) & np.isfinite(q1_raw) & (q1_raw < qcut)

    n = len(q0_raw)
    flags = _arr_u32(ev, ("flags_s227", "flags"), FLAG_HAS_RED, n)
    has_red_flag = (flags & FLAG_HAS_RED) != 0 if ("flags_s227" in ev or "flags" in ev) else np.ones(n, dtype=bool)
    q0_red = np.asarray(ev.get("q0_red", np.full(n, -1.0)), dtype=np.float64)
    q1_red = np.asarray(ev.get("q1_red", np.full(n, -1.0)), dtype=np.float64)

    def _valid_red(qr: np.ndarray, qraw: np.ndarray) -> np.ndarray:
        # Per `TimingBlindingGuard.h:471-499` & `extractor.cxx:2198-2205`, `ExactZeroHighRawBug` was
        # already mapped to `-1.0f / NaN`, while valid `[-5, 0)` oversubtraction clamps to `0.0f`!
        return (
            has_red_flag
            & np.isfinite(qraw)
            & np.isfinite(qr)
            & (qr >= -5.0)
            & (np.abs(qr + 1.0) > 1e-6)
        )

    v0 = _valid_red(q0_red, q0_raw)
    v1 = _valid_red(q1_red, q1_raw)
    p0 = np.where(v0, np.maximum(q0_red, 0.0) < qcut, np.isfinite(q0_raw) & (q0_raw < 40.0))
    p1 = np.where(v1, np.maximum(q1_red, 0.0) < qcut, np.isfinite(q1_raw) & (q1_raw < 40.0))
    return p0 & p1


def eval_cut_rule_mask(
    ev: Mapping[str, np.ndarray],
    rule: CutRule,
    calib: Mapping[str, Any] | None = None,
    *,
    apply_vn_quiet: bool = True,
    allow_prd_legacy: bool = False,
) -> np.ndarray:
    """Evaluate ANY arbitrary Contract-4 CutRule on a Schema 22701 event dictionary."""
    n = len(ev["pz0_gev"])
    pz0 = np.asarray(ev["pz0_gev"], dtype=np.float64)
    r_max = np.asarray(ev["r_max"], dtype=np.float64)
    r_ift = np.asarray(ev["r_ift"], dtype=np.float64)
    r_vn = np.asarray(ev["r_vn"], dtype=np.float64)
    theta = np.asarray(ev["theta_mrad"], dtype=np.float64)
    nl = _arr_i32(ev, ("n_layers",), 9, n)
    ndof = _arr_f64(ev, ("ndof",), 12.0, n)
    chi2 = _arr_f64(ev, ("chi2_ndf",), 1.5, n)

    m = (
        np.isfinite(pz0) & (pz0 > float(rule.pz_min_gev))
        & np.isfinite(r_max) & (r_max < float(rule.r_max_mm))
        & np.isfinite(theta) & (theta < float(rule.theta_mrad))
        & (nl >= int(rule.n_layers_min))
        & np.isfinite(ndof) & (ndof >= float(rule.ndof_min))
        & np.isfinite(chi2) & (chi2 < float(rule.chi2_ndf_max))
    )

    if rule.require_down_scint:
        v20 = _arr_f64(ev, ("v20_q",), 100.0, n)
        v21 = _arr_f64(ev, ("v21_q",), 100.0, n)
        tim = _arr_f64(ev, ("tim_q_match",), 100.0, n)
        ps0 = _arr_f64(ev, ("ps0_q_maxraw", "ps0_q"), 10.0, n)
        ps1 = _arr_f64(ev, ("ps1_q_maxraw", "ps1_q"), 10.0, n)
        m &= (
            np.isfinite(v20) & (v20 > 40.0)
            & np.isfinite(v21) & (v21 > 40.0)
            & np.isfinite(tim) & (tim > 20.0)
            & np.isfinite(ps0) & (ps0 > 2.5)
            & np.isfinite(ps1) & (ps1 > 2.5)
        )

    if rule.coord_mode == "box_aligned":
        d_in_vn, d_in_box = compute_signed_inward_margins(ev, calib)
        m &= np.isfinite(d_in_vn) & (d_in_vn >= float(rule.d_in_vn_mm))
        m &= np.isfinite(d_in_box) & (d_in_box >= float(rule.d_in_box_mm))
    else:
        m &= np.isfinite(r_vn) & (r_vn < float(rule.r_vn_mm))
        m &= np.isfinite(r_ift) & (r_ift < float(rule.r_ift_mm))

    if rule.use_vetogm_veto:
        gm0_q = _arr_f64(ev, ("gm0_q_raw",), 0.0, n)
        gm1_q = _arr_f64(ev, ("gm1_q_raw",), 0.0, n)
        if "gm0_dt_cal" in ev and ev["gm0_dt_cal"] is not None:
            gm0_dt = np.asarray(ev["gm0_dt_cal"], dtype=np.float64)
            gm1_dt = _arr_f64(ev, ("gm1_dt_cal",), np.nan, n)
        else:
            gm0_raw = _arr_f64(ev, ("gm0_dt_raw",), np.nan, n)
            gm1_raw = _arr_f64(ev, ("gm1_dt_raw",), np.nan, n)
            flags_v = _arr_u32(ev, ("flags_s227", "flags"), 0, n)
            runs_v = _arr_i32(ev, ("run",), 0, n)
            is_mc_v = ((flags_v & FLAG_IS_MC) != 0) | (runs_v >= 100000)
            vg_off = extract_vetogm_offsets_map(calib)
            if vg_off and "run" in ev:
                gm0_d, gm1_d, _ = compute_calibrated_vetogm_dt_arrays(runs_v, gm0_raw, gm1_raw, vg_off)
            else:
                # Fail closed on uncalibrated Data (NaN -> never blindly use uncalibrated raw dt!)
                gm0_d = np.full(n, np.nan, dtype=np.float64)
                gm1_d = np.full(n, np.nan, dtype=np.float64)
            # MC VetoGm timing is already zero-aligned (t0 = 0.0 ns); Data strictly uses calibrated offsets!
            gm0_dt = np.where(is_mc_v, gm0_raw, gm0_d)
            gm1_dt = np.where(is_mc_v, gm1_raw, gm1_d)
        gm_hit = (
            (np.isfinite(gm0_q) & (gm0_q >= 30.0) & np.isfinite(gm0_dt) & (np.abs(gm0_dt) < 4.5))
            | (np.isfinite(gm1_q) & (gm1_q >= 30.0) & np.isfinite(gm1_dt) & (np.abs(gm1_dt) < 4.5))
        )
        m &= (~gm_hit)

    if rule.use_calo_mip:
        calo_q = _arr_f64(ev, ("calo_q_sum",), 0.0, n)
        m &= np.isfinite(calo_q) & (calo_q <= float(rule.calo_q_max))

    if rule.require_veto10_quiet:
        v10 = _arr_f64(ev, ("v10_q_raw",), 0.0, n)
        v11 = _arr_f64(ev, ("v11_q_raw",), 0.0, n)
        m &= ((~np.isfinite(v10)) | (v10 < float(rule.veto10_q_max))) & ((~np.isfinite(v11)) | (v11 < float(rule.veto10_q_max)))

    if rule.tracking_mode == "hybrid_43st" and "n_clusters0" in ev:
        ncl0 = _arr_i32(ev, ("n_clusters0",), 0, n)
        if "in_station0" in ev or "in_st0" in ev:
            in_st0 = _arr_i32(ev, ("in_station0", "in_st0"), 255, n)
            m &= (ncl0 < 0) | (in_st0 == 255) | (ncl0 <= 30)
        else:
            m &= (ncl0 < 0) | (ncl0 <= 30)

    if apply_vn_quiet:
        m &= eval_vetonu_quiet_mask(ev, rule, allow_prd_legacy=allow_prd_legacy)

    return m


# ---------------------------------------------------------------------------
# 7. Statistical, Physics & Timing Likelihood Helpers
# ---------------------------------------------------------------------------

def garwood_ul(k: float, cl: float = 0.90) -> float:
    return float(0.5 * scipy_chi2.ppf(cl, 2.0 * (max(0.0, float(k)) + 1.0)))


def cousins_linnemann_tucker_onoff(
    n_off: float,
    tau: float,
    *,
    cl: float = 0.90,
) -> dict[str, float]:
    k = max(0.0, float(n_off))
    t = max(float(tau), 1e-12)
    b_hat = k / t
    var_stat = max(k, 0.0) / (t * t)
    ul_cl = garwood_ul(k, cl=cl) / t
    return {"n_off": k, "tau": t, "b_central": b_hat, "var_stat": var_stat, "ul": ul_cl}


def nuveto_parent_muon_miss_prob(
    x_h_mm: np.ndarray,
    y_h_mm: np.ndarray,
    p_h_gev: np.ndarray,
    vn_edges: tuple[float, float, float, float],
    *,
    sigma_scale: float = 1.0,
) -> np.ndarray:
    """Continuous NuVeto-style (arXiv:1805.11003) parent-muon miss probability (INT Fig. 21 kernel)."""
    xh = np.asarray(x_h_mm, dtype=np.float64)
    yh = np.asarray(y_h_mm, dtype=np.float64)
    ph = np.maximum(np.asarray(p_h_gev, dtype=np.float64), 5.0)
    x_l, x_r, y_b, y_t = [float(v) for v in vn_edges]

    u = np.clip((100.0 - ph) / 85.0, 0.0, 1.0)
    sigma = (20.0 + 60.0 * (u * u)) * float(sigma_scale)
    inv_s2 = 1.0 / (np.maximum(sigma, 1.0) * math.sqrt(2.0))

    px = 0.5 * (erf((x_r - xh) * inv_s2) - erf((x_l - xh) * inv_s2))
    py = 0.5 * (erf((y_t - yh) * inv_s2) - erf((y_b - yh) * inv_s2))
    p_hit = np.clip(px * py, 0.0, 1.0)
    return 1.0 - p_hit


def load_transfer_tensors_4st(path: str | Path | None = None) -> dict[str, Any]:
    p = DEFAULT_TRANSFER_4ST_PATH if path is None else Path(path)
    if not p.is_file():
        return {}
    obj = json.loads(p.read_text(encoding="utf-8"))
    orient = str(obj.get("qop_migration_orientation", ""))
    if orient and orient != "row_stochastic_M_truth_reco":
        raise ValueError(f"Unexpected qop_migration_orientation={orient!r} in {p}")
    return obj


def _resolve_strict_fast_backend(backend: str = "auto", device: str = "auto") -> str:
    req = str(backend).strip().lower()
    if req == "scipy":
        raise RuntimeError("Strict Stage 227 policy forbids silent SciPy backend for TimingBkgLikelihoodCore!")
    resolved = tbl_fast.resolve_fast_backend(req, device)
    if resolved not in ("cupy", "native"):
        raise RuntimeError(
            f"TimingBkgLikelihoodCore strict cupy/native backend unavailable (resolved={resolved!r})! "
            f"Refusing silent SciPy fallback."
        )
    return resolved


def parse_v1_acc_b5_from_meta(
    meta: Mapping[str, Any] | None,
    calib: Mapping[str, Any] | None = None,
    *,
    w_cap: str = "w19p5",
    dt_min_ns: float = 1.5,
    dt_max_ns: float = 19.5,
    q_min_pc: float = 9.6,
) -> dict[str, Any]:
    """
    Parse canonical WP1 `s227_soa_meta.npz` `v1_acc_b5__<period>__h_acc_{beam1,empunp}_vn{0,1}_<wcap>`
    2D `(dt, Q)` accidental grids cleanly:
      - Selects STRICTLY ONE `w_cap` window (`w19p5` by default — NEVER summing all 4 cumulative
        overlapping `w19p5/w16p0/w12p0/w10p0` windows!).
      - Integrates STRICTLY inside the delayed ROI (`dt in [dt_min_ns, dt_max_ns]`, upper-edge
        overlap `Q_hi > q_min_pc` so `ConsumerVaultAndS0.cxx` bin 0 `[0, 55) pC` pre-cut at
        `q >= 30 pC` is NEVER dropped at `q_min_pc = 30.0`!).
      - Keeps `vn0` and `vn1` separate and averages per-layer hits (NOT 2x summing both layers!).
      - Uses exact denominators from `calib["empty_bcid_exposure"]["combined"]` (`n_beam1`,
        `n_empty + n_unpaired_tot` — NEVER double-counting `n_unp_b2`!) or Vault-V1-filtered
        `meta["ledger_*"]` (`(ledger_is_mc == 0) & (ledger_source_id == 0)`).
    """
    # Resolve exact exposure denominators from calib["empty_bcid_exposure"]["combined"] or meta ledgers
    exp_denom_b1 = 0.0
    exp_denom_eu = 0.0
    if isinstance(calib, Mapping) and isinstance(calib.get("empty_bcid_exposure"), Mapping):
        eb = calib["empty_bcid_exposure"]
        comb = eb.get("combined", eb)
        if isinstance(comb, Mapping):
            nb1 = comb.get("n_beam1", comb.get("n_unp_b1", 0.0))
            neu = comb.get("n_emp_unp", comb.get("n_empty_plus_unpaired", 0.0))
            if neu == 0.0:
                if "n_unpaired_tot" in comb:
                    neu = float(comb.get("n_empty", 0.0)) + float(comb.get("n_unpaired_tot", 0.0))
                else:
                    neu = float(comb.get("n_empty", 0.0)) + float(comb.get("n_unp_b1", 0.0)) + float(comb.get("n_unp_b2", 0.0))
            if isinstance(nb1, (int, float)) and not isinstance(nb1, bool) and math.isfinite(float(nb1)) and float(nb1) > 0.0:
                exp_denom_b1 = float(nb1)
            if isinstance(neu, (int, float)) and not isinstance(neu, bool) and math.isfinite(float(neu)) and float(neu) > 0.0:
                exp_denom_eu = float(neu)

    if not meta or not isinstance(meta, Mapping):
        return {
            "hits_b1": 0.0,
            "denom_b1": exp_denom_b1 if exp_denom_b1 > 0.0 else 1.0e5,
            "hits_eu": 0.0,
            "denom_eu": exp_denom_eu if exp_denom_eu > 0.0 else 1.0e5,
            "w_cap_used": w_cap,
        }

    # Fast path for synthetic flat keys
    if "v1_acc_b5_hits_b1" in meta:
        db1 = float(np.sum(meta.get("v1_acc_b5_denom_b1", 0.0)))
        deu = float(np.sum(meta.get("v1_acc_b5_denom_eu", 0.0)))
        return {
            "hits_b1": float(np.sum(meta["v1_acc_b5_hits_b1"])),
            "denom_b1": max(1.0, db1 if db1 > 0.0 else (exp_denom_b1 if exp_denom_b1 > 0.0 else 1.0e5)),
            "hits_eu": float(np.sum(meta.get("v1_acc_b5_hits_eu", 0.0))),
            "denom_eu": max(1.0, deu if deu > 0.0 else (exp_denom_eu if exp_denom_eu > 0.0 else 1.0e5)),
            "w_cap_used": "flat_synthetic",
        }

    # Check Vault-V1-only ledger denominators in meta if calib exposure not provided
    if (exp_denom_b1 <= 0.0 or exp_denom_eu <= 0.0) and ("ledger_n_beam1" in meta or "ledger_n_empty" in meta):
        ref_arr = np.asarray(meta.get("ledger_n_beam1", meta.get("ledger_n_empty")), dtype=np.float64)
        l_mc = np.asarray(meta.get("ledger_is_mc", np.zeros(ref_arr.shape, dtype=np.int32)), dtype=np.int32)
        l_src = np.asarray(meta.get("ledger_source_id", np.zeros(ref_arr.shape, dtype=np.int32)), dtype=np.int32)
        m_v1 = (l_mc == 0) & (l_src == 0)
        if exp_denom_b1 <= 0.0 and "ledger_n_beam1" in meta:
            exp_denom_b1 = float(np.sum(np.asarray(meta["ledger_n_beam1"], dtype=np.float64)[m_v1]))
        if exp_denom_eu <= 0.0 and ("ledger_n_empty" in meta or "ledger_n_unpaired_tot" in meta):
            e_arr_l = np.asarray(meta.get("ledger_n_empty", np.zeros(ref_arr.shape)), dtype=np.float64)
            u_arr_l = np.asarray(meta.get("ledger_n_unpaired_tot", np.zeros(ref_arr.shape)), dtype=np.float64)
            exp_denom_eu = float(np.sum(e_arr_l[m_v1]) + np.sum(u_arr_l[m_v1]))

    def _roi_sum_2d(key: str, arr_2d: np.ndarray) -> float:
        a = np.asarray(arr_2d, dtype=np.float64)
        a = np.where(np.isfinite(a), np.maximum(a, 0.0), 0.0)
        xe = meta.get(f"{key}__xedges")
        ye = meta.get(f"{key}__yedges")
        if a.ndim == 2 and xe is not None and ye is not None:
            xe_a = np.asarray(xe, dtype=np.float64)
            ye_a = np.asarray(ye, dtype=np.float64)
            if xe_a.size == a.shape[0] + 1 and ye_a.size == a.shape[1] + 1:
                xc = 0.5 * (xe_a[:-1] + xe_a[1:])
                mx = (xc >= float(dt_min_ns)) & (xc <= float(dt_max_ns))
                # Upper-edge overlap so bin 0 [0, 55) pC (pre-cut q >= 30 pC in ConsumerVaultAndS0.cxx)
                # is INCLUDED at q_min_pc = 30.0 (never silently dropped by yc=27.5 < 30.0!)
                my = ye_a[1:] > float(q_min_pc)
                if np.any(mx) and np.any(my):
                    return float(np.sum(a[np.ix_(mx, my)]))
                return 0.0
        return float(np.sum(a))

    # Collect matching histograms strictly for ONE w_cap window (fallback order if requested w_cap missing)
    all_b5_keys = [
        k for k in meta.keys()
        if k.startswith("v1_acc_b5__") and not k.endswith("__xedges") and not k.endswith("__yedges")
    ]
    wcap_candidates = (w_cap.lower(), "w19p5", "w16p0", "w12p0", "w10p0")
    selected_wcap = ""
    for wc in wcap_candidates:
        if any(wc in k.lower() for k in all_b5_keys):
            selected_wcap = wc
            break

    b1_vn0 = b1_vn1 = 0.0
    eu_vn0 = eu_vn1 = 0.0
    n_b1_l0 = n_b1_l1 = 0
    n_eu_l0 = n_eu_l1 = 0
    meta_den_b1 = 0.0
    meta_den_eu = 0.0

    for k in all_b5_keys:
        kl = k.lower()
        if "denom" in kl or "n_ev" in kl:
            arr_d = np.asarray(meta[k], dtype=np.float64)
            sd = float(np.sum(arr_d[np.isfinite(arr_d)]))
            if "b1" in kl or "beam1" in kl:
                meta_den_b1 += sd
            elif "emp" in kl or "unp" in kl:
                meta_den_eu += sd
            continue
        if selected_wcap and (selected_wcap not in kl):
            continue
        s_roi = _roi_sum_2d(k, meta[k])
        is_vn1 = "vn1" in kl
        if "b1" in kl or "beam1" in kl:
            if is_vn1:
                b1_vn1 += s_roi
                n_b1_l1 += 1
            else:
                b1_vn0 += s_roi
                n_b1_l0 += 1
        elif "emp" in kl or "unp" in kl:
            if is_vn1:
                eu_vn1 += s_roi
                n_eu_l1 += 1
            else:
                eu_vn0 += s_roi
                n_eu_l0 += 1

    # Average across present layers (1 or 2) instead of 2x double-summing vn0 + vn1!
    n_b1_layers = int(n_b1_l0 > 0) + int(n_b1_l1 > 0)
    n_eu_layers = int(n_eu_l0 > 0) + int(n_eu_l1 > 0)
    hits_b1 = (b1_vn0 + b1_vn1) / float(max(n_b1_layers, 1))
    hits_eu = (eu_vn0 + eu_vn1) / float(max(n_eu_layers, 1))

    final_den_b1 = meta_den_b1 if meta_den_b1 > 0.0 else (exp_denom_b1 if exp_denom_b1 > 0.0 else 1.0e5)
    final_den_eu = meta_den_eu if meta_den_eu > 0.0 else (exp_denom_eu if exp_denom_eu > 0.0 else 1.0e5)
    return {
        "hits_b1": float(hits_b1),
        "denom_b1": max(1.0, float(final_den_b1)),
        "hits_eu": float(hits_eu),
        "denom_eu": max(1.0, float(final_den_eu)),
        "hits_b1_vn0": float(b1_vn0),
        "hits_b1_vn1": float(b1_vn1),
        "hits_eu_vn0": float(eu_vn0),
        "hits_eu_vn1": float(eu_vn1),
        "w_cap_used": selected_wcap or "single_window",
    }


def compute_clean_tau_empty_from_meta(
    meta: Mapping[str, Any] | None,
    fallback_tau: float,
) -> tuple[float, int, int]:
    """
    Recompute clean Vault-V1 triggered-count ratio `tau_empty_trig = sum(ne[nc > 0]) / sum(nc[nc > 0])`
    excluding the 21+ broken-BCID 2025 physics runs (`n_coll == 0 & n_empty > 1000`, Calypso
    `distanceToCollidingBCID == -3564` missing-filling-scheme sentinel!).
    Returns `(tau_clean, n_excluded_runs, n_excluded_empty_events)`.
    """
    if not meta or ("ledger_n_coll" not in meta) or ("ledger_n_empty" not in meta):
        return float(fallback_tau), 0, 0
    nc = np.asarray(meta["ledger_n_coll"], dtype=np.float64)
    ne = np.asarray(meta["ledger_n_empty"], dtype=np.float64)
    if nc.size == 0 or nc.shape != ne.shape:
        return float(fallback_tau), 0, 0
    l_mc = np.asarray(meta.get("ledger_is_mc", np.zeros(nc.shape, dtype=np.int32)), dtype=np.int32)
    l_src = np.asarray(meta.get("ledger_source_id", np.zeros(nc.shape, dtype=np.int32)), dtype=np.int32)
    m_v1 = (l_mc == 0) & (l_src == 0)
    if not np.any(m_v1):
        return float(fallback_tau), 0, 0
    nc_v = nc[m_v1]
    ne_v = ne[m_v1]
    broken = (nc_v == 0.0) & (ne_v > 1000.0)
    good = nc_v > 0.0
    n_excl_runs = int(np.count_nonzero(broken))
    n_excl_emp = int(round(float(np.sum(ne_v[broken])))) if n_excl_runs > 0 else 0
    sum_nc = float(np.sum(nc_v[good])) if np.any(good) else 0.0
    if sum_nc <= 0.0:
        return float(fallback_tau), n_excl_runs, n_excl_emp
    sum_ne = float(np.sum(ne_v[good]))
    tau_clean = sum_ne / sum_nc
    if not (math.isfinite(tau_clean) and tau_clean > 0.0):
        return float(fallback_tau), n_excl_runs, n_excl_emp
    return float(tau_clean), n_excl_runs, n_excl_emp


def build_pooled_b1_strata(
    d_wp_q: np.ndarray,
    d_cr_q: np.ndarray,
    k0_q: np.ndarray,
    k1_q: np.ndarray,
    eta_q: np.ndarray,
    *,
    min_cr_q: float = 100.0,
) -> list[tbl_frozen.B1StratumInput]:
    """Nearest-stratum pooling with exact `n_sr_prompt = d_wp / eta`, `n_cr_prompt = d_cr / eta`."""
    d_wp = np.asarray(d_wp_q, dtype=np.float64)
    d_cr = np.asarray(d_cr_q, dtype=np.float64)
    k0 = np.asarray(k0_q, dtype=np.float64)
    k1 = np.asarray(k1_q, dtype=np.float64)
    eta = np.clip(np.asarray(eta_q, dtype=np.float64), 1e-3, 1.0)
    n_q = int(len(d_wp))
    if n_q == 0:
        return []

    eta_num = d_wp * eta
    eff_min = float(min_cr_q) if float(np.max(d_cr)) >= float(min_cr_q) else 1.0
    pop_iqs = [iq for iq in range(n_q) if float(d_cr[iq]) >= eff_min]
    strata: list[tbl_frozen.B1StratumInput] = []

    if pop_iqs:
        buckets: dict[int, list[float]] = {
            iq: [float(d_wp[iq]), float(d_cr[iq]), float(k0[iq]), float(k1[iq]), float(eta_num[iq])]
            for iq in pop_iqs
        }
        for iq in range(n_q):
            if iq in buckets:
                continue
            if float(d_wp[iq]) <= 0.0 and float(k0[iq]) <= 0.0 and float(k1[iq]) <= 0.0:
                continue
            tgt = min(pop_iqs, key=lambda p: (abs(p - iq), p))
            buckets[tgt][0] += float(d_wp[iq])
            buckets[tgt][1] += float(d_cr[iq])
            buckets[tgt][2] += float(k0[iq])
            buckets[tgt][3] += float(k1[iq])
            buckets[tgt][4] += float(eta_num[iq])

        for iq in pop_iqs:
            dw, dc, tk0, tk1, en = buckets[iq]
            if dw <= 0.0 and tk0 <= 0.0 and tk1 <= 0.0:
                continue
            eq = (en / dw) if dw > 0.0 else float(eta[iq])
            eq = max(1e-3, min(1.0, float(eq)))
            strata.append(
                tbl_frozen.B1StratumInput(
                    label=f"s227_q{iq}",
                    n_sr_prompt=dw / eq,
                    n_cr_prompt=dc / eq,
                    n_cr_tail0=tk0,
                    n_cr_tail1=tk1,
                )
            )
    elif float(np.sum(d_wp)) > 0.0 or float(np.sum(k0 + k1)) > 0.0:
        dw_tot = float(np.sum(d_wp))
        dc_tot = max(1.0, float(np.sum(d_cr)))
        eq = (float(np.sum(eta_num)) / dw_tot) if dw_tot > 0.0 else float(np.mean(eta))
        eq = max(1e-3, min(1.0, float(eq)))
        strata.append(
            tbl_frozen.B1StratumInput(
                label="s227_pooled",
                n_sr_prompt=dw_tot / eq,
                n_cr_prompt=dc_tot / eq,
                n_cr_tail0=float(np.sum(k0)),
                n_cr_tail1=float(np.sum(k1)),
            )
        )
    return strata


def extract_timing_components(raw_res: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """Canonical extractor reading `raw["components"][cname]["central_mle"]`."""
    comps = raw_res.get("components", {}) if isinstance(raw_res.get("components"), Mapping) else {}
    out: dict[str, dict[str, float]] = {}
    for cname in ("B1", "B2", "B3_1hit", "B3_2hit", "B4", "B5"):
        c_raw = comps.get(cname, raw_res.get(cname, {}))
        if not isinstance(c_raw, Mapping):
            c_raw = {}
        c_cent = float(c_raw.get("central_mle", c_raw.get("central", raw_res.get(f"{cname}_central", 0.0))))
        out[cname] = {
            "central_mle": c_cent,
            "central_unclipped": float(c_raw.get("central_unclipped", c_cent)),
            "err": float(c_raw.get("err", raw_res.get(f"{cname}_err", 0.0))),
            "UL90": float(c_raw.get("UL90", raw_res.get(f"{cname}_UL90", 0.0))),
            "UL95": float(c_raw.get("UL95", raw_res.get(f"{cname}_UL95", 0.0))),
            "zero_genie_UL90": float(c_raw.get("zero_genie_UL90", raw_res.get(f"{cname}_zero_genie_UL90", 0.0))),
        }
    return out


def build_joint_bkg_input_from_kwargs(kw: Mapping[str, Any]) -> tbl_frozen.JointBkgInput:
    """
    Build `tbl_frozen.JointBkgInput` from timing counts kwargs with **independent**
    `b3_2hit.transfer` (`transfer_sr_cr_2h`) and `b3_1hit.transfer` (`transfer_sr_cr_1h`)
    so Kish `w_eff_2h` and `w_eff_1h` NEVER cross-contaminate across 2-hit and 1-hit B3 channels!
    """
    allow_2hit = bool(kw.get("allow_2hit", True))
    allow_1hit = bool(kw.get("allow_1hit", True))
    strata_objs = [
        s if isinstance(s, tbl_frozen.B1StratumInput) else tbl_frozen.B1StratumInput.from_dict(s)
        for s in kw.get("b1_strata", ())
    ]
    genie_rel_syst = float(kw.get("genie_rel_syst", 0.15))
    transfer_default = float(kw.get("transfer_sr_cr", 1.0))
    transfer_2h = float(kw.get("transfer_sr_cr_2h", transfer_default))
    transfer_1h = float(kw.get("transfer_sr_cr_1h", transfer_default))
    sigma_ln_transfer = float(kw.get("sigma_ln_transfer", 0.15))
    return tbl_frozen.JointBkgInput(
        b1=tbl_frozen.B1Input(
            strata=strata_objs,
            kappa=float(kw.get("b1_kappa", 1.0)),
            sigma_ln_kappa=float(kw.get("b1_sigma_ln_kappa", 0.25)),
            c_t0=float(kw.get("b1_c_t0", 1.0)),
            sigma_ln_c_t0=float(kw.get("b1_sigma_ln_c_t0", 0.15)),
            genie_rel_syst=genie_rel_syst,
            enabled=allow_2hit and (len(strata_objs) > 0),
        ),
        b2=tbl_frozen.B2Input(
            n_sr_1hit_prompt_0=float(kw.get("n_sr_1hit_prompt_0", 0.0)),
            n_sr_1hit_prompt_1=float(kw.get("n_sr_1hit_prompt_1", 0.0)),
            n_cr_1hit_prompt_0=float(kw.get("n_cr_1hit_prompt_0", 0.0)),
            n_cr_1hit_prompt_1=float(kw.get("n_cr_1hit_prompt_1", 0.0)),
            n_tail0_single=float(kw.get("n_tail0_single", 0.0)),
            n_tail1_single=float(kw.get("n_tail1_single", 0.0)),
            n_tail_denom=float(kw.get("n_tail_denom", 1.0)),
            enabled=allow_1hit,
        ),
        b3_2hit=tbl_frozen.B3ChannelInput(
            n_cr_obs=float(kw.get("n_cr_obs_2h", 0.0)),
            mu_cr_genie=float(kw.get("mu_cr_genie_2h", 0.0)),
            mu_cr_genie_sumw2=float(kw.get("mu_cr_genie_2h_sumw2", 0.0)),
            genie_rel_syst=genie_rel_syst,
            transfer=transfer_2h,
            sigma_ln_transfer=sigma_ln_transfer,
            enabled=allow_2hit,
        ),
        b3_1hit=tbl_frozen.B3ChannelInput(
            n_cr_obs=float(kw.get("n_cr_obs_1h", 0.0)),
            mu_cr_genie=float(kw.get("mu_cr_genie_1h", 0.0)),
            mu_cr_genie_sumw2=float(kw.get("mu_cr_genie_1h_sumw2", 0.0)),
            genie_rel_syst=genie_rel_syst,
            transfer=transfer_1h,
            sigma_ln_transfer=sigma_ln_transfer,
            enabled=allow_1hit,
        ),
        b4=tbl_frozen.B4Input(
            n_edge_obs=float(kw.get("n_edge_obs", 0.0)),
            mu_edge_genie=float(kw.get("mu_edge_genie", 0.0)),
            mu_edge_genie_sumw2=float(kw.get("mu_edge_genie_sumw2", 0.0)),
            grazing_sr_za_bound=float(kw.get("grazing_sr_za_bound", 25.0)),
            n_edge_denom=float(kw.get("n_edge_denom", 2502.0)),
            sigma_ln_transfer=float(kw.get("sigma_ln_transfer_edge", 0.35)),
            enabled=(allow_1hit or allow_2hit),
        ),
        b5=tbl_frozen.B5Input(
            n_sr_za_obs=float(kw.get("n_sr_za_obs", 0.0)),
            mu_sr_za_genie=float(kw.get("mu_sr_za_genie", 0.0)),
            mu_sr_za_genie_sumw2=float(kw.get("mu_sr_za_genie_sumw2", 0.0)),
            mu_sr_za_genie_rel_syst=float(kw.get("mu_sr_za_genie_rel_syst", 0.06)),
            n_acc_hits_beam1=float(kw.get("n_acc_hits_beam1", 0.0)),
            n_acc_denom_beam1=float(kw.get("n_acc_denom_beam1", 1.0)),
            n_acc_hits_emp_unp=float(kw.get("n_acc_hits_emp_unp", 0.0)),
            n_acc_denom_emp_unp=float(kw.get("n_acc_denom_emp_unp", 1.0)),
            n_nc_direct_sr_zb=float(kw.get("n_nc_direct_sr_zb", 0.0)),
            nc_direct_transfer=float(kw.get("nc_direct_transfer", 0.0)),
            rate_mode=str(kw.get("b5_rate_mode", "beam1_conservative")),
            enabled=(allow_1hit or allow_2hit),
        ),
    )


# ---------------------------------------------------------------------------
# 8. Unified 9-Class Selection-Agnostic Background Engine
# ---------------------------------------------------------------------------

_STREAM_CHUNK_ROWS = 4_000_000


def _cleanup_tmp_dir(path_str: str | None) -> None:
    if path_str:
        shutil.rmtree(path_str, ignore_errors=True)


def _pack_run_event_u64(run_arr: np.ndarray, ev_arr: np.ndarray) -> np.ndarray | None:
    """Pack `(run, event_id)` into a single `uint64` key `(run << 42) | event_id` when in range."""
    if run_arr.size == 0:
        return np.zeros(0, dtype=np.uint64)
    r64 = np.asarray(run_arr, dtype=np.uint64)
    e64 = np.asarray(ev_arr, dtype=np.uint64)
    if int(np.max(r64)) >= (1 << 22) or int(np.max(e64)) >= (1 << 42):
        return None
    return (r64 << np.uint64(42)) | (e64 & np.uint64((1 << 42) - 1))


def _in_sorted_u64(probe: np.ndarray, sorted_keys: np.ndarray) -> np.ndarray:
    """Fast `O(M log K)` membership test of `uint64` keys against a sorted `uint64` table."""
    if sorted_keys.size == 0 or probe.size == 0:
        return np.zeros(probe.size, dtype=bool)
    pos = np.searchsorted(sorted_keys, probe)
    ok = pos < sorted_keys.size
    out = np.zeros(probe.size, dtype=bool)
    if np.any(ok):
        out[ok] = sorted_keys[pos[ok]] == probe[ok]
    return out


def _unique_runs_chunked(st: Mapping[str, np.ndarray], chunk_size: int = _STREAM_CHUNK_ROWS) -> np.ndarray:
    """Collect sorted unique `run` numbers in chunked slices (no full-stream int64 copy!)."""
    if "run" not in st:
        return np.zeros(0, dtype=np.int64)
    r_col = st["run"]
    n = int(len(r_col))
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if n <= chunk_size:
        return np.unique(np.asarray(r_col, dtype=np.int64))
    parts: list[np.ndarray] = []
    for lo in range(0, n, chunk_size):
        hi = min(n, lo + chunk_size)
        parts.append(np.unique(np.asarray(r_col[lo:hi], dtype=np.int64)))
    return np.unique(np.concatenate(parts, axis=0))


class UnifiedBkgEngine:
    """Stage 227 Collaboration-Rigor Selection-Rule-Agnostic 9-Class Background Engine (R6)."""

    def __init__(
        self,
        soa: Mapping[str, Any],
        calib: Mapping[str, Any] | None = None,
        *,
        mfmc_engine: MFMCGeomMuonEngine | None = None,
        transfer_4st_path: str | Path | None = None,
        likelihood_backend: str = "auto",
        likelihood_device: str = "auto",
        device: str = "cuda",
        enforce_blinding: bool = True,
        scratch_dir: str | Path | None = None,
    ) -> None:
        _configure_strict_fp64_torch()
        self.soa = soa
        self.calib = dict(calib) if calib is not None else {}
        self.device = str(device)
        self.likelihood_backend = _resolve_strict_fast_backend(likelihood_backend, likelihood_device)
        self.likelihood_device = str(likelihood_device)
        self.vn_edges = _get_vn_edges_from_calib(self.calib)
        self.transfer_4st = load_transfer_tensors_4st(transfer_4st_path)
        self.vetogm_offsets = extract_vetogm_offsets_map(self.calib)
        self._scratch_root = Path(scratch_dir) if scratch_dir is not None else None
        self._pool_tmp_dir: str | None = None

        self.blinding_reports: dict[str, dict[str, Any]] = {}
        if enforce_blinding:
            if "manifest" in self.soa and isinstance(self.soa["manifest"], Mapping):
                Stage227AtlasBlindingGuard.assert_manifest_clean(self.soa["manifest"])
            for dk in ("data_vault", "data_vetogm", "data_wide"):
                if dk in self.soa and self.soa[dk]:
                    self.blinding_reports[dk] = Stage227AtlasBlindingGuard.evaluate(
                        self.soa[dk],
                        vetogm_offsets=self.vetogm_offsets,
                        is_vault_stream=(dk == "data_vault"),
                        abort_on_leak=True,
                        return_masks=False,
                        label=f"UnifiedBkgEngine:{dk}",
                    )

        # Idempotently normalize ALL raw MC streams (`genie_v7`, `fluka_v6`, `genie_down100`, `mc_nh_eos`, `mc_muon_eos`)
        # onto physical 335.92 fb^-1 units (sentinel + value-based idempotency; ZERO global id() ABA cache!)
        self._mc_norm_scales = normalize_mc_phys_weights_to_335p92_fb(self.soa, self.calib)
        self.mfmc_engine = mfmc_engine or MFMCGeomMuonEngine(self.soa, self.calib, device=self.device)
        # Host-RAM-safe R6 2-pass chunked `/tmp` memmap-backed Data pool + `_mask_no_v5` (`~0 GB` anon heap!)
        self._data_pool, self._mask_no_v5 = self._build_dedup_unmasked_data_pool()
        self._pool_cache_key: tuple[int, int] = self._current_pool_cache_key()
        self._ineff_tp_cache: dict[
            tuple[float],
            tuple[float, float, int, int, float, float, float, int, float, float, float, int],
        ] = {}
        self._ineff_corr_cache: dict[
            tuple[float, str, bool, float],
            tuple[float, int, float, float, float, int],
        ] = {}
        self._nc_subpool: tuple[dict[str, np.ndarray], np.ndarray] | None = None
        self._nc_subpool_failed: bool = False
        self._fake_cr_subpool: tuple[dict[str, np.ndarray], np.ndarray] | None = None
        self._fake_cr_subpool_failed: bool = False

    def _current_pool_cache_key(self) -> tuple[int, int]:
        ev = self._data_pool
        n_rows = int(len(ev.get("pz0_gev", ()))) if isinstance(ev, Mapping) else 0
        return (id(ev), n_rows)

    def _reset_subpool_caches(self) -> None:
        self._ineff_tp_cache = {}
        self._ineff_corr_cache = {}
        self._nc_subpool = None
        self._nc_subpool_failed = False
        self._fake_cr_subpool = None
        self._fake_cr_subpool_failed = False

    def _can_use_subpool_caches(self) -> bool:
        """Bypass ALL subpool caches when `_iter_data_pool_chunks` is monkeypatched or `_data_pool` changed."""
        if "_iter_data_pool_chunks" in self.__dict__:
            return False
        if self._current_pool_cache_key() != self._pool_cache_key:
            self._reset_subpool_caches()
            return False
        return True

    def _extract_compact_subpool(
        self,
        predicate_fn: Any,
        *,
        max_rows: int = 5_000_000,
    ) -> tuple[dict[str, np.ndarray], np.ndarray] | None:
        ev_all = self._data_pool
        if not ev_all or len(ev_all.get("pz0_gev", ())) == 0:
            return {}, np.zeros(0, dtype=bool)
        n_tot = int(len(ev_all["pz0_gev"]))
        cols = [c for c, v in ev_all.items() if isinstance(v, np.ndarray) and len(v) == n_tot]
        col_parts: dict[str, list[np.ndarray]] = {c: [] for c in cols}
        nv5_parts: list[np.ndarray] = []
        n_kept = 0
        for ev_c, mask_nv5 in self._iter_data_pool_chunks():
            kp = predicate_fn(ev_c, mask_nv5)
            cnt = int(np.count_nonzero(kp))
            if cnt == 0:
                continue
            n_kept += cnt
            if n_kept > max_rows:
                return None
            nv5_parts.append(np.ascontiguousarray(np.asarray(mask_nv5, dtype=bool)[kp]))
            for c in cols:
                col_parts[c].append(np.ascontiguousarray(np.asarray(ev_c[c])[kp]))
        if n_kept == 0:
            return {}, np.zeros(0, dtype=bool)
        sub_ev: dict[str, np.ndarray] = {}
        for c in cols:
            parts_c = col_parts.pop(c)
            sub_ev[c] = parts_c[0] if len(parts_c) == 1 else np.concatenate(parts_c, axis=0)
            del parts_c
        sub_nv5 = nv5_parts[0] if len(nv5_parts) == 1 else np.concatenate(nv5_parts, axis=0)
        del nv5_parts
        return sub_ev, sub_nv5

    def _get_nc_subpool(self) -> tuple[dict[str, np.ndarray], np.ndarray] | None:
        if self._nc_subpool is not None:
            return self._nc_subpool
        if self._nc_subpool_failed:
            return None

        def _pred_nc(ev_c: Mapping[str, np.ndarray], _mask_nv5: np.ndarray) -> np.ndarray:
            n = len(ev_c["pz0_gev"])
            flags = _arr_u32(ev_c, ("flags_s227", "flags"), 0, n)
            dist_coll = _arr_i32(ev_c, ("dist_coll",), 0, n)
            reg = _arr_i32(ev_c, ("region_s227", "region"), REG_NONE, n)
            valid_nc_data = (np.abs(dist_coll) < 3564) & ((flags & FLAG_DEAD_VN_HV) == 0) & ((flags & FLAG_IS_MC) == 0)
            is_b1 = valid_nc_data & ((flags & FLAG_IS_UNP_B1) != 0)
            is_b2 = valid_nc_data & ((flags & FLAG_IS_UNP_B2) != 0) & (~is_b1)
            is_unp_other = valid_nc_data & (reg == REG_NONCOLL_UNP) & (~is_b1) & (~is_b2)
            is_inb1 = valid_nc_data & (reg == REG_NONCOLL_B1) & (~is_b1) & (~is_b2) & (~is_unp_other)
            is_emp = (
                valid_nc_data
                & (((flags & FLAG_IS_EMPTY_BCID) != 0) | (np.abs(dist_coll) > 5) | (reg == REG_NONCOLL_EMP) | (reg == REG_COSMIC))
                & (~is_b1) & (~is_b2) & (~is_unp_other) & (~is_inb1) & (reg != REG_NONCOLL_B1)
            )
            return is_b1 | is_b2 | is_unp_other | is_inb1 | is_emp

        res = self._extract_compact_subpool(_pred_nc, max_rows=5_000_000)
        if res is None:
            self._nc_subpool_failed = True
            return None
        self._nc_subpool = res
        return res

    def _get_fake_cr_subpool(self) -> tuple[dict[str, np.ndarray], np.ndarray] | None:
        if self._fake_cr_subpool is not None:
            return self._fake_cr_subpool
        if self._fake_cr_subpool_failed:
            return None

        def _pred_fake(ev_c: Mapping[str, np.ndarray], _mask_nv5: np.ndarray) -> np.ndarray:
            n = len(ev_c["pz0_gev"])
            flags = _arr_u32(ev_c, ("flags_s227", "flags"), 0, n)
            dist_coll = _arr_i32(ev_c, ("dist_coll",), 0, n)
            reg = _arr_i32(ev_c, ("region_s227", "region"), REG_NONE, n)
            pz0 = np.asarray(ev_c["pz0_gev"], dtype=np.float64)
            r_max = np.asarray(ev_c["r_max"], dtype=np.float64)
            r_ift = np.asarray(ev_c["r_ift"], dtype=np.float64)
            valid_bcid = np.abs(dist_coll) < 3564
            return (
                valid_bcid
                & (dist_coll == 0)
                & ((flags & FLAG_IS_MC) == 0)
                & ((flags & FLAG_DEAD_VN_HV) == 0)
                & ((flags & FLAG_IS_W3_VETOGM_PROMPT) == 0)
                & np.isfinite(pz0) & (pz0 >= 25.0)
                & np.isfinite(r_max) & (r_max < 165.0)
                & np.isfinite(r_ift) & (r_ift < 165.0)
                & ((reg == REG_CR_EDGE_VN) | (reg == REG_VR_OUTER_ATLAS) | (reg == REG_CR_ULTRALOWPZ))
            )

        res = self._extract_compact_subpool(_pred_fake, max_rows=5_000_000)
        if res is None:
            self._fake_cr_subpool_failed = True
            return None
        self._fake_cr_subpool = res
        return res

    def close(self) -> None:
        """Release any `/tmp` memmap-backed Data pool files and in-RAM subpool caches cleanly."""
        self._data_pool = {}
        self._mask_no_v5 = np.zeros(0, dtype=bool)
        self._reset_subpool_caches()
        self._pool_cache_key = self._current_pool_cache_key()
        if self._pool_tmp_dir is not None:
            _cleanup_tmp_dir(self._pool_tmp_dir)
            self._pool_tmp_dir = None

    def _build_dedup_unmasked_data_pool(
        self,
        *,
        chunk_size: int = _STREAM_CHUNK_ROWS,
        memmap_row_threshold: int = 10_000_000,
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """
        Stream-merge `data_vault`, `data_vetogm`, `data_wide` in `4M`-row native-dtype chunks into
        ONE RAM-lean deduplicated pool + boolean `_mask_no_v5`:
          1. Keeps only WP3-used columns (incl. `n_clusters0`, `in_station0`, `in_st0`, `calo_q_sum`,
             `v10_q_raw`, `v11_q_raw`) in native `float32`/`int32`/`uint8`/`int16` dtypes.
          2. Drops ALL Tier-2 `W1` rows inside Vault coverage (`in_vr & in_vc_t2 & is_w1`, INCLUDING
             `W1 & W3` overlap!) so Vault uniquely owns all `W1` inside `in_vault_covered` (zero
             `~1.98x` `W1 & W3` double-count AND drops ~85% of `145.5M` `data_vetogm` rows!).
          3. For small datasets (`<= 5M` kept rows): exact `mergesort` `(run, event_id)` deduplication.
             For live `232.96M`-row SoAs (`> 5M`): exact `uint64` key deduplication (`vault > vetogm >
             wide`) using `< 0.25 GB` RAM + `/tmp` `np.memmap` storage (`0 GB` anon heap!).
          4. `_mask_no_v5` masks out legacy-unblinded V5 `[45, 100)` `REG_CR_LOWPZ*` rows on Vault
             (note: `FLAG_BLIND_L2/L3/L4` rows are already dropped by `keep`), so PRD/Ben CR2 read
             the SAME pool without copying!
        """
        wp3_data_cols = {
            "run", "event_id", "period_id", "source_id", "region_s227", "region", "dist_coll",
            "flags_s227", "flags", "weight", "is_mc",
            "q0_raw", "q1_raw", "q0_red", "q1_red", "dt0", "dt1",
            "gm0_q_raw", "gm1_q_raw", "gm0_dt_raw", "gm1_dt_raw",
            "v10_q_raw", "v11_q_raw", "v20_q", "v21_q", "tim_q_match",
            "ps0_q", "ps1_q", "ps0_q_maxraw", "ps1_q_maxraw", "calo_q_sum", "dt_tof_ps_v2",
            "p0_gev", "pz0_gev", "charge",
            "n_layers", "ndof", "chi2_ndf", "theta_mrad",
            "r_max", "r_ift", "x_ift", "y_ift", "r_vn", "x_vn", "y_vn", "x_v1", "y_v1",
            "y_nu_reco", "n_clusters0", "in_station0", "in_st0",
        }
        present = [k for k in ("data_vault", "data_vetogm", "data_wide") if k in self.soa and self.soa[k] and len(self.soa[k].get("pz0_gev", ())) > 0]
        if not present:
            return {}, np.zeros(0, dtype=bool)

        common_cols = set(self.soa[present[0]].keys())
        for k in present[1:]:
            common_cols &= set(self.soa[k].keys())
        cols_sorted = sorted(common_cols & wp3_data_cols)
        if not cols_sorted:
            cols_sorted = sorted(common_cols)

        filter_cols = (
            "run", "event_id", "dist_coll", "flags_s227", "flags", "region_s227", "region",
            "pz0_gev", "r_max", "r_ift", "r_vn", "theta_mrad",
            "q0_raw", "q1_raw", "dt0", "dt1",
        )

        def _chunk_base_masks(
            k: str,
            st: Mapping[str, np.ndarray],
            lo: int,
            hi: int,
            vault_runs_arr: np.ndarray | None,
            tier2_runs_arr: np.ndarray | None = None,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            sub = {c: st[c][lo:hi] for c in filter_cols if c in st}
            n_c = hi - lo
            has_fl = ("flags_s227" in sub) or ("flags" in sub)
            fl = _arr_u32(sub, ("flags_s227", "flags"), 0, n_c)
            dc_c = _arr_i32(sub, ("dist_coll",), 0, n_c)
            valid_bcid_c = np.abs(dc_c) < 3564
            keep = ((fl & (FLAG_BLIND_L2 | FLAG_BLIND_L3 | FLAG_BLIND_L4)) == 0) & valid_bcid_c
            if has_fl:
                is_w1 = (fl & FLAG_IS_W1_PROMPT2H) != 0
            else:
                q0 = _arr_f64(sub, ("q0_raw",), np.nan, n_c)
                q1 = _arr_f64(sub, ("q1_raw",), np.nan, n_c)
                dt0 = _arr_f64(sub, ("dt0",), np.nan, n_c)
                dt1 = _arr_f64(sub, ("dt1",), np.nan, n_c)
                is_w1 = (
                    np.isfinite(q0) & (q0 >= 30.0) & np.isfinite(q1) & (q1 >= 30.0)
                    & np.isfinite(dt0) & np.isfinite(dt1) & (np.abs(dt0) <= 1.5) & (np.abs(dt1) <= 1.5)
                )

            if k == "data_vault":
                reg_v = _arr_i32(sub, ("region_s227", "region"), REG_NONE, n_c)
                pz_v = np.asarray(sub["pz0_gev"], dtype=np.float64)
                is_v5 = (
                    ((reg_v == REG_CR_LOWPZ) | (reg_v == REG_CR_LOWPZ_OUTER) | (reg_v == REG_CR_LOWPZ_EDGE))
                    & np.isfinite(pz_v) & (pz_v >= 45.0) & (pz_v < 100.0)
                )
                no_v5 = ~is_v5
                in_vc = compute_in_vault_covered_mask(sub)
                # Disjoint Tier-2 ownership outside `in_vault_covered` on shared Tier-2 runs ONLY
                # (leaves all 483 Vault-only runs and all non-colliding rows 100% untouched; fixes 1.99x V5 ~in_vc!)
                if tier2_runs_arr is not None and tier2_runs_arr.size > 0 and "run" in sub:
                    in_t2r = np.isin(np.asarray(sub["run"], dtype=np.int64), tier2_runs_arr)
                    is_coll_v = (
                        (_arr_i32(sub, ("dist_coll",), 0, n_c) == 0)
                        & ((fl & (FLAG_IS_UNP_B1 | FLAG_IS_UNP_B2 | FLAG_IS_EMPTY_BCID | FLAG_IS_MC)) == 0)
                    )
                    in_v5_pz = np.isfinite(pz_v) & (pz_v >= 25.0) & (pz_v < 100.0)
                    keep &= ~(in_t2r & (~in_vc) & is_coll_v & (in_v5_pz | is_w1))
            else:
                no_v5 = np.ones(n_c, dtype=bool)
                in_vc = compute_in_vault_covered_mask(sub)
                # Exact WP1 disjoint Vault-coverage W1 ownership (ALL W1 incl. W1 & W3 inside Vault coverage!)
                if vault_runs_arr is not None and vault_runs_arr.size > 0 and "run" in sub:
                    in_vr = np.isin(np.asarray(sub["run"], dtype=np.int64), vault_runs_arr)
                    keep &= ~(in_vr & in_vc & is_w1)
            # Drop Pass-0 vs full VetoGm t0 boundary rows (`mask_w3_l4_pre_edge`, |dt_cal| in [4.5, 5.0))
            # matching `Stage227AtlasBlindingGuard._evaluate_chunk:1008-1016` & `SAT6DScanner` 1:1
            # (0 overhead on streams where `n_w3_pre_edge == 0`!).
            if has_fl and self.blinding_reports.get(k, {}).get("n_w3_pre_edge", 1) > 0:
                vg_act_c = (
                    np.asarray(st["vetogm_active"][lo:hi], dtype=bool)
                    if ("vetogm_active" in st and st["vetogm_active"] is not None)
                    else ((fl & FLAG_VETOGM_ACTIVE) != 0)
                )
                dead_hv_c = (
                    np.asarray(st["dead_vn_hv"][lo:hi], dtype=bool)
                    if ("dead_vn_hv" in st and st["dead_vn_hv"] is not None)
                    else ((fl & FLAG_DEAD_VN_HV) != 0)
                )
                cand_pe = keep & ((fl & FLAG_IS_W3_VETOGM_PROMPT) != 0) & vg_act_c & (~dead_hv_c)
                if np.any(cand_pe):
                    idx_pe = np.flatnonzero(cand_pe)
                    g_idx = lo + idx_pe
                    g0q = np.asarray(st["gm0_q_raw"][g_idx], dtype=np.float64) if ("gm0_q_raw" in st and st["gm0_q_raw"] is not None) else np.full(idx_pe.size, np.nan)
                    g1q = np.asarray(st["gm1_q_raw"][g_idx], dtype=np.float64) if ("gm1_q_raw" in st and st["gm1_q_raw"] is not None) else np.full(idx_pe.size, np.nan)
                    if "gm0_dt_cal" in st and st["gm0_dt_cal"] is not None:
                        g0c = np.asarray(st["gm0_dt_cal"][g_idx], dtype=np.float64)
                        g1c = np.asarray(st["gm1_dt_cal"][g_idx], dtype=np.float64) if ("gm1_dt_cal" in st and st["gm1_dt_cal"] is not None) else np.full(idx_pe.size, np.nan)
                        has_gc = np.isfinite(g0c) | np.isfinite(g1c)
                    elif self.vetogm_offsets and "run" in st:
                        g0r = np.asarray(st["gm0_dt_raw"][g_idx], dtype=np.float64) if ("gm0_dt_raw" in st and st["gm0_dt_raw"] is not None) else np.full(idx_pe.size, np.nan)
                        g1r = np.asarray(st["gm1_dt_raw"][g_idx], dtype=np.float64) if ("gm1_dt_raw" in st and st["gm1_dt_raw"] is not None) else np.full(idx_pe.size, np.nan)
                        g0c, g1c, has_gc = compute_calibrated_vetogm_dt_arrays(
                            np.asarray(st["run"][g_idx]), g0r, g1r, self.vetogm_offsets
                        )
                    else:
                        g0c = g1c = np.full(idx_pe.size, np.nan)
                        has_gc = np.zeros(idx_pe.size, dtype=bool)
                    is_w3_45 = has_gc & (
                        (np.isfinite(g0q) & (g0q >= 30.0) & np.isfinite(g0c) & (np.abs(g0c) < 4.5))
                        | (np.isfinite(g1q) & (g1q >= 30.0) & np.isfinite(g1c) & (np.abs(g1c) < 4.5))
                    )
                    is_w3_50 = has_gc & (
                        (np.isfinite(g0q) & (g0q >= 30.0) & np.isfinite(g0c) & (np.abs(g0c) < 5.0))
                        | (np.isfinite(g1q) & (g1q >= 30.0) & np.isfinite(g1c) & (np.abs(g1c) < 5.0))
                    )
                    pe_mask = is_w3_50 & (~is_w3_45)
                    if np.any(pe_mask):
                        keep[idx_pe[pe_mask]] = False
            return keep, no_v5, is_w1, in_vc

        # Fast zero-copy path when only ONE stream is present and 0 rows are L2/L3/L4-dropped!
        if len(present) == 1:
            k0 = present[0]
            st0 = self.soa[k0]
            n0 = int(len(st0["pz0_gev"]))
            if n0 <= chunk_size:
                keep0, no_v5_0, _, _ = _chunk_base_masks(k0, st0, 0, n0, None)
                if bool(np.all(keep0)):
                    return {c: st0[c] for c in cols_sorted}, no_v5_0
                if not np.any(keep0):
                    return {}, np.zeros(0, dtype=bool)
                return {c: np.asarray(st0[c])[keep0] for c in cols_sorted}, no_v5_0[keep0]
            # Large single-stream chunked scan
            n_kept_0 = 0
            all_kept_0 = True
            for lo in range(0, n0, chunk_size):
                hi = min(n0, lo + chunk_size)
                kp, _, _, _ = _chunk_base_masks(k0, st0, lo, hi, None)
                cnt = int(np.count_nonzero(kp))
                n_kept_0 += cnt
                if cnt < (hi - lo):
                    all_kept_0 = False
            if n_kept_0 == 0:
                return {}, np.zeros(0, dtype=bool)
            if all_kept_0:
                no_v5_full = np.ones(n0, dtype=bool)
                if k0 == "data_vault":
                    for lo in range(0, n0, chunk_size):
                        hi = min(n0, lo + chunk_size)
                        _, nv, _, _ = _chunk_base_masks(k0, st0, lo, hi, None)
                        no_v5_full[lo:hi] = nv
                return {c: st0[c] for c in cols_sorted}, no_v5_full

        vault_runs_arr: np.ndarray | None = None
        if "data_vault" in present:
            vault_runs_arr = _unique_runs_chunked(self.soa["data_vault"], chunk_size=chunk_size)
        tier2_runs_parts = [
            _unique_runs_chunked(self.soa[tk], chunk_size=chunk_size)
            for tk in ("data_vetogm", "data_wide")
            if tk in present
        ]
        tier2_runs_arr: np.ndarray | None = (
            np.unique(np.concatenate([p for p in tier2_runs_parts if p.size > 0], axis=0))
            if any(p.size > 0 for p in tier2_runs_parts)
            else None
        )

        total_raw_rows = sum(int(len(self.soa[k]["pz0_gev"])) for k in present)

        # Exact in-memory path for small/synthetic multi-stream datasets (<= 5M total rows)
        if total_raw_rows <= 5_000_000:
            keep_by_stream: list[tuple[str, np.ndarray, np.ndarray]] = []
            for k in present:
                st = self.soa[k]
                n = int(len(st["pz0_gev"]))
                kp, nv, _, _ = _chunk_base_masks(k, st, 0, n, vault_runs_arr, tier2_runs_arr)
                if np.any(kp):
                    keep_by_stream.append((k, kp, nv[kp]))
            if not keep_by_stream:
                return {}, np.zeros(0, dtype=bool)

            first_idx: np.ndarray | None = None
            if len(keep_by_stream) > 1 and "run" in cols_sorted and "event_id" in cols_sorted:
                r_cat = np.concatenate([np.asarray(self.soa[k]["run"], dtype=np.uint64)[kp] for k, kp, _ in keep_by_stream], axis=0)
                e_cat = np.concatenate([np.asarray(self.soa[k]["event_id"], dtype=np.uint64)[kp] for k, kp, _ in keep_by_stream], axis=0)
                keys = np.empty(len(r_cat), dtype=[("r", np.uint64), ("e", np.uint64)])
                keys["r"] = r_cat
                keys["e"] = e_cat
                del r_cat, e_cat
                order = np.argsort(keys, kind="mergesort")
                k_sorted = keys[order]
                uniq_mask = np.empty(len(k_sorted), dtype=bool)
                uniq_mask[0] = True
                uniq_mask[1:] = k_sorted[1:] != k_sorted[:-1]
                first_idx = np.sort(order[uniq_mask])
                del keys, order, k_sorted, uniq_mask

            mask_no_v5 = np.concatenate([nv for _, _, nv in keep_by_stream], axis=0)
            if first_idx is not None:
                mask_no_v5 = mask_no_v5[first_idx]
            cat: dict[str, np.ndarray] = {}
            for c in cols_sorted:
                arr_c = np.concatenate([np.asarray(self.soa[k][c])[kp] for k, kp, _ in keep_by_stream], axis=0)
                if first_idx is not None:
                    arr_c = arr_c[first_idx]
                cat[c] = arr_c
            del keep_by_stream, first_idx
            gc.collect()
            return cat, mask_no_v5

        # ---- Large-scale 2-pass `4M`-row chunked streaming + `/tmp` memmap pool (`~0.25 GB` peak RAM!) ----
        has_re = ("run" in cols_sorted) and ("event_id" in cols_sorted)
        vault_overlap_keys = np.zeros(0, dtype=np.uint64)
        vetogm_kept_keys = np.zeros(0, dtype=np.uint64)
        kept_counts: dict[str, int] = {}

        # Pass 1: exact kept-row counts + lean `uint64` sorted dedup tables (`vault_overlap_keys` & `vetogm_kept_keys`)
        for k in present:
            st = self.soa[k]
            n = int(len(st["pz0_gev"]))
            cnt_k = 0
            key_parts: list[np.ndarray] = []
            for lo in range(0, n, chunk_size):
                hi = min(n, lo + chunk_size)
                kp, _, is_w1, in_vc = _chunk_base_masks(k, st, lo, hi, vault_runs_arr, tier2_runs_arr)
                if not np.any(kp):
                    continue
                if has_re:
                    if k == "data_vault":
                        # Only Vault rows NOT already excluded from Tier-2 (`~is_w1 | ~in_vc`) can collide with Tier-2!
                        m_ov = kp & ((~is_w1) | (~in_vc))
                        if np.any(m_ov):
                            pk = _pack_run_event_u64(st["run"][lo:hi][m_ov], st["event_id"][lo:hi][m_ov])
                            if pk is not None and pk.size > 0:
                                key_parts.append(pk)
                    elif k == "data_vetogm":
                        pk = _pack_run_event_u64(st["run"][lo:hi][kp], st["event_id"][lo:hi][kp])
                        if pk is not None:
                            if vault_overlap_keys.size > 0:
                                dup_v = _in_sorted_u64(pk, vault_overlap_keys)
                                if np.any(dup_v):
                                    kp_idx = np.flatnonzero(kp)
                                    kp[kp_idx[dup_v]] = False
                                    pk = pk[~dup_v]
                            if pk.size > 0:
                                key_parts.append(pk)
                    elif k == "data_wide":
                        pk = _pack_run_event_u64(st["run"][lo:hi][kp], st["event_id"][lo:hi][kp])
                        if pk is not None:
                            dup = np.zeros(pk.size, dtype=bool)
                            if vault_overlap_keys.size > 0:
                                dup |= _in_sorted_u64(pk, vault_overlap_keys)
                            if vetogm_kept_keys.size > 0:
                                dup |= _in_sorted_u64(pk, vetogm_kept_keys)
                            if np.any(dup):
                                kp_idx = np.flatnonzero(kp)
                                kp[kp_idx[dup]] = False
                cnt_k += int(np.count_nonzero(kp))
            kept_counts[k] = cnt_k
            if k == "data_vault" and key_parts:
                vault_overlap_keys = np.sort(np.concatenate(key_parts, axis=0))
            elif k == "data_vetogm" and key_parts:
                vetogm_kept_keys = np.sort(np.concatenate(key_parts, axis=0))
            del key_parts

        total_kept = int(sum(kept_counts.values()))
        if total_kept == 0:
            return {}, np.zeros(0, dtype=bool)

        # Pass 2: allocate native-dtype `/tmp` memmaps (when > memmap_row_threshold or scratch_dir set) & stream-fill!
        use_memmap = (total_kept > int(memmap_row_threshold)) or (self._scratch_root is not None)
        cat_out: dict[str, np.ndarray] = {}
        if use_memmap:
            parent_dir = str(self._scratch_root) if self._scratch_root is not None else None
            if parent_dir is not None:
                Path(parent_dir).mkdir(parents=True, exist_ok=True)
            tmp_dir = tempfile.mkdtemp(prefix="wp3_pool_mmap_", dir=parent_dir)
            self._pool_tmp_dir = tmp_dir
            atexit.register(_cleanup_tmp_dir, tmp_dir)
            for c in cols_sorted:
                dt_c = np.asarray(self.soa[present[0]][c][:0]).dtype
                cat_out[c] = np.memmap(
                    os.path.join(tmp_dir, f"{c}.bin"), dtype=dt_c, mode="w+", shape=(total_kept,)
                )
            mask_no_v5_out: np.ndarray = np.memmap(
                os.path.join(tmp_dir, "_mask_no_v5.bin"), dtype=np.bool_, mode="w+", shape=(total_kept,)
            )
        else:
            for c in cols_sorted:
                dt_c = np.asarray(self.soa[present[0]][c][:0]).dtype
                cat_out[c] = np.empty(total_kept, dtype=dt_c)
            mask_no_v5_out = np.empty(total_kept, dtype=np.bool_)

        cursor = 0
        for k in present:
            if kept_counts.get(k, 0) == 0:
                continue
            st = self.soa[k]
            n = int(len(st["pz0_gev"]))
            for lo in range(0, n, chunk_size):
                hi = min(n, lo + chunk_size)
                kp, nv, _, _ = _chunk_base_masks(k, st, lo, hi, vault_runs_arr, tier2_runs_arr)
                if not np.any(kp):
                    continue
                if has_re and k != "data_vault":
                    pk = _pack_run_event_u64(st["run"][lo:hi][kp], st["event_id"][lo:hi][kp])
                    if pk is not None:
                        dup = np.zeros(pk.size, dtype=bool)
                        if vault_overlap_keys.size > 0:
                            dup |= _in_sorted_u64(pk, vault_overlap_keys)
                        if k == "data_wide" and vetogm_kept_keys.size > 0:
                            dup |= _in_sorted_u64(pk, vetogm_kept_keys)
                        if np.any(dup):
                            kp_idx = np.flatnonzero(kp)
                            kp[kp_idx[dup]] = False
                n_add = int(np.count_nonzero(kp))
                if n_add == 0:
                    continue
                end = cursor + n_add
                mask_no_v5_out[cursor:end] = nv[kp]
                for c in cols_sorted:
                    cat_out[c][cursor:end] = st[c][lo:hi][kp]
                cursor = end

        del vault_overlap_keys, vetogm_kept_keys
        if use_memmap:
            if isinstance(mask_no_v5_out, np.memmap):
                mask_no_v5_out.flush()
            for c in cols_sorted:
                if isinstance(cat_out[c], np.memmap):
                    cat_out[c].flush()
        if cursor < total_kept:
            mask_no_v5_out = mask_no_v5_out[:cursor]
            for c in cols_sorted:
                cat_out[c] = cat_out[c][:cursor]
        gc.collect()
        return cat_out, mask_no_v5_out

    def _iter_data_pool_chunks(
        self,
        chunk_size: int = _STREAM_CHUNK_ROWS,
    ):
        """Yield zero-copy `(sub_dict, mask_no_v5_slice)` chunks of `self._data_pool` (`<= 1.2 GB` scratch!)."""
        ev = self._data_pool
        if not ev or len(ev.get("pz0_gev", ())) == 0:
            return
        n_tot = int(len(ev["pz0_gev"]))
        cols = [c for c, v in ev.items() if isinstance(v, np.ndarray) and len(v) == n_tot]
        cs = max(1, int(chunk_size))
        for lo in range(0, n_tot, cs):
            hi = min(n_tot, lo + cs)
            yield {c: ev[c][lo:hi] for c in cols}, self._mask_no_v5[lo:hi]

    def _estimate_signal_za(self, rule: CutRule, *, allow_prd_legacy: bool = False) -> float:
        """Compute expected fiducial nu_mu CC Zone-A yield S_ZA(c) directly from GENIE V7."""
        g_v7 = self.soa.get("genie_v7")
        if not g_v7 or len(g_v7.get("pz0_gev", ())) == 0:
            return 0.0
        n = len(g_v7["pz0_gev"])
        m = eval_cut_rule_mask(g_v7, rule, self.calib, apply_vn_quiet=True, allow_prd_legacy=allow_prd_legacy)
        nu_pdg = np.abs(_arr_i32(g_v7, ("truth_nu_pdg",), 14, n))
        is_cc = _arr_i32(g_v7, ("truth_is_cc",), 1, n) != 0
        is_fid = _arr_i32(g_v7, ("truth_is_fid",), 1, n) != 0
        # Exclude 4a (`truth_mu_p_gev < rule.pz_min_gev`) so 4a is NOT double-counted in B5 n_sr_za_obs!
        p_mu_t = _arr_f64(g_v7, ("truth_mu_p_gev", "truth_pz_gev"), float(rule.pz_min_gev) + 1.0, n)
        ms = m & is_cc & (nu_pdg == 14) & is_fid & ((~np.isfinite(p_mu_t)) | (p_mu_t >= float(rule.pz_min_gev)))
        w = _arr_f64(g_v7, ("weight",), 1.0, n)
        return float(np.sum(w[ms])) if np.any(ms) else 0.0

    # ---- Class 2: B_ineff (Bifurcated interior-core correlated model — 4M-row chunked!) ----
    def evaluate_b_ineff(self, rule: CutRule, *, allow_prd_legacy: bool = False) -> BkgComponentResult:
        Stage227AtlasBlindingGuard.assert_zero_reduced_charge(
            charge_mode=rule.charge_mode, allow_prd_legacy=allow_prd_legacy, label="evaluate_b_ineff"
        )
        ev_all = self._data_pool
        if not ev_all or len(ev_all.get("pz0_gev", ())) == 0:
            z = np.zeros(N_ANALYSIS_BINS, dtype=np.float64)
            return BkgComponentResult("B_ineff", z, z, z, z, 0.0, 0.0, 0.0, 0.0, {"mode": "empty"}, "empty")

        qcut = float(rule.q_vn_cut_pc)
        use_cache = self._can_use_subpool_caches()
        tp_key = (qcut,)
        corr_key = (qcut, str(rule.charge_mode), bool(allow_prd_legacy), float(rule.pz_min_gev))
        need_tp = (not use_cache) or (tp_key not in self._ineff_tp_cache)
        need_corr = (not use_cache) or (corr_key not in self._ineff_corr_cache)
        need_interior = need_tp or need_corr

        n_mu_prompt = 0.0
        n_tag0_w = 0.0
        n_tag1_w = 0.0
        n_tag0_raw = 0
        n_tag1_raw = 0
        m1_sw = m1_sw2 = m1_maxw = 0.0
        m1_raw = 0
        m0_sw = m0_sw2 = m0_maxw = 0.0
        m0_raw = 0
        n_corr_den_w = 0.0
        n_corr_den_raw = 0
        c00_sw = c00_sw2 = c00_maxw = 0.0
        c00_raw = 0
        shape_30_acc = np.zeros(N_ANALYSIS_BINS, dtype=np.float64)

        for ev, mask_nv5 in self._iter_data_pool_chunks():
            n = len(ev["pz0_gev"])
            has_flags = ("flags_s227" in ev) or ("flags" in ev)
            flags = _arr_u32(ev, ("flags_s227", "flags"), 0, n)
            dist_coll = _arr_i32(ev, ("dist_coll",), 0, n)
            w = _arr_f64(ev, ("weight",), 1.0, n)
            w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
            q0 = np.asarray(ev["q0_raw"], dtype=np.float64)
            q1 = np.asarray(ev["q1_raw"], dtype=np.float64)
            dt0 = _arr_f64(ev, ("dt0",), np.nan, n)
            dt1 = _arr_f64(ev, ("dt1",), np.nan, n)
            vn0_val = ((flags & FLAG_VN0_VALID) != 0) if has_flags else np.ones(n, dtype=bool)
            vn1_val = ((flags & FLAG_VN1_VALID) != 0) if has_flags else np.ones(n, dtype=bool)
            down_val = ((flags & FLAG_DOWN_VALID) != 0) if has_flags else np.ones(n, dtype=bool)

            valid_bcid = np.abs(dist_coll) < 3564
            is_coll = (dist_coll == 0) & valid_bcid & ((flags & FLAG_IS_MC) == 0) & mask_nv5
            alive_valid = is_coll & ((flags & FLAG_DEAD_VN_HV) == 0) & np.isfinite(q0) & np.isfinite(q1)

            m_geom = eval_cut_rule_mask(ev, rule, self.calib, apply_vn_quiet=False, allow_prd_legacy=allow_prd_legacy) & alive_valid
            is_w1 = ((flags & FLAG_IS_W1_PROMPT2H) != 0) | (
                (q0 >= 30.0) & (q1 >= 30.0) & vn0_val & vn1_val & down_val
                & np.isfinite(dt0) & np.isfinite(dt1) & (np.abs(dt0) <= 1.5) & (np.abs(dt1) <= 1.5)
            )
            m_p = m_geom & is_w1
            if np.any(m_p):
                wp = w[m_p]
                n_mu_prompt += float(np.sum(wp))
                bins_p = _assign_analysis_bin_30(
                    ev["pz0_gev"][m_p],
                    _arr_f64(ev, ("charge",), -1.0, n)[m_p],
                    ev["theta_mrad"][m_p],
                    ev["y_nu_reco"][m_p] if "y_nu_reco" in ev else None,
                    p0_gev=ev["p0_gev"][m_p] if "p0_gev" in ev else None,
                    r_vn_mm=ev["r_vn"][m_p] if "r_vn" in ev else None,
                )
                shape_30_acc += np.bincount(bins_p, weights=wp, minlength=N_ANALYSIS_BINS).astype(np.float64)

            if not need_interior:
                continue

            d_in_vn, _ = compute_signed_inward_margins(ev, self.calib)
            in_interior = alive_valid & (d_in_vn > 30.0) & down_val

            if need_tp:
                in_aprom_excl = ((flags & FLAG_IN_EMAX) != 0) & ((flags & FLAG_PASS_KIN_SR_NOM) == 0)
                tag0 = in_interior & (~in_aprom_excl) & vn0_val & (q0 >= 60.0) & np.isfinite(dt0) & (np.abs(dt0) <= 1.2)
                miss1 = tag0 & (q1 < qcut) & (w > 0.0)
                tag1 = in_interior & (~in_aprom_excl) & vn1_val & (q1 >= 60.0) & np.isfinite(dt1) & (np.abs(dt1) <= 1.2)
                miss0 = tag1 & (q0 < qcut) & (w > 0.0)

                n_tag0_raw += int(np.count_nonzero(tag0))
                n_tag1_raw += int(np.count_nonzero(tag1))
                if np.any(tag0):
                    n_tag0_w += float(np.sum(w[tag0]))
                if np.any(tag1):
                    n_tag1_w += float(np.sum(w[tag1]))
                if np.any(miss1):
                    ws = w[miss1]
                    m1_raw += int(ws.size)
                    m1_sw += float(np.sum(ws))
                    m1_sw2 += float(np.sum(ws * ws))
                    m1_maxw = max(m1_maxw, float(np.max(ws)))
                if np.any(miss0):
                    ws = w[miss0]
                    m0_raw += int(ws.size)
                    m0_sw += float(np.sum(ws))
                    m0_sw2 += float(np.sum(ws * ws))
                    m0_maxw = max(m0_maxw, float(np.max(ws)))

            if need_corr:
                reg = _arr_i32(ev, ("region_s227", "region"), REG_NONE, n)
                pz0_i = np.asarray(ev["pz0_gev"], dtype=np.float64)
                theta_i = _arr_f64(ev, ("theta_mrad",), 0.0, n)
                if "v10_q_raw" in ev:
                    v10_q = _arr_f64(ev, ("v10_q_raw",), np.nan, n)
                    v10_ok = (np.isfinite(v10_q) & (v10_q > 40.0)) if bool(np.any(np.isfinite(v10_q))) else np.ones(n, dtype=bool)
                else:
                    v10_ok = np.ones(n, dtype=bool)
                is_unblind_cr = (
                    (reg == REG_VR_OUTER_ATLAS)
                    & valid_bcid
                    & ((flags & FLAG_IS_W3_VETOGM_PROMPT) == 0)
                    & np.isfinite(pz0_i) & (pz0_i >= float(rule.pz_min_gev))
                    & np.isfinite(theta_i) & (theta_i < 25.0)
                    & v10_ok
                )
                m_q_quiet = eval_vetonu_quiet_mask(ev, rule, allow_prd_legacy=allow_prd_legacy)
                m_corr_den = in_interior & is_unblind_cr & (is_w1 | m_q_quiet)
                m_corr_00 = in_interior & is_unblind_cr & m_q_quiet & (w > 0.0)
                n_corr_den_raw += int(np.count_nonzero(m_corr_den))
                if np.any(m_corr_den):
                    n_corr_den_w += float(np.sum(w[m_corr_den]))
                if np.any(m_corr_00):
                    ws = w[m_corr_00]
                    c00_raw += int(ws.size)
                    c00_sw += float(np.sum(ws))
                    c00_sw2 += float(np.sum(ws * ws))
                    c00_maxw = max(c00_maxw, float(np.max(ws)))

        if need_tp:
            if use_cache:
                self._ineff_tp_cache[tp_key] = (
                    n_tag0_w, n_tag1_w, n_tag0_raw, n_tag1_raw,
                    m1_sw, m1_sw2, m1_maxw, m1_raw,
                    m0_sw, m0_sw2, m0_maxw, m0_raw,
                )
        else:
            (
                n_tag0_w, n_tag1_w, n_tag0_raw, n_tag1_raw,
                m1_sw, m1_sw2, m1_maxw, m1_raw,
                m0_sw, m0_sw2, m0_maxw, m0_raw,
            ) = self._ineff_tp_cache[tp_key]

        if need_corr:
            if use_cache:
                self._ineff_corr_cache[corr_key] = (
                    n_corr_den_w, n_corr_den_raw, c00_sw, c00_sw2, c00_maxw, c00_raw,
                )
        else:
            (
                n_corr_den_w, n_corr_den_raw, c00_sw, c00_sw2, c00_maxw, c00_raw,
            ) = self._ineff_corr_cache[corr_key]

        def _weighted_poisson_ul_from_stats(sw: float, sw2: float, maxw: float, n_r: int, cl_val: float) -> tuple[float, float, int]:
            if n_r == 0:
                return 0.0, garwood_ul(0.0, cl=cl_val), 0
            if maxw <= 1.5:
                return sw, garwood_ul(float(n_r), cl=cl_val), n_r
            w_eff = sw2 / max(sw, 1e-12)
            k_eff = sw / max(w_eff, 1e-12)
            return sw, w_eff * garwood_ul(k_eff, cl=cl_val), n_r

        k_miss1_w, k_miss1_ul90, k_miss1_raw = _weighted_poisson_ul_from_stats(m1_sw, m1_sw2, m1_maxw, m1_raw, 0.90)
        k_miss0_w, k_miss0_ul90, k_miss0_raw = _weighted_poisson_ul_from_stats(m0_sw, m0_sw2, m0_maxw, m0_raw, 0.90)
        _, k_miss1_ul95, _ = _weighted_poisson_ul_from_stats(m1_sw, m1_sw2, m1_maxw, m1_raw, 0.95)
        _, k_miss0_ul95, _ = _weighted_poisson_ul_from_stats(m0_sw, m0_sw2, m0_maxw, m0_raw, 0.95)

        eps1 = k_miss1_w / max(n_tag0_w, 1.0)
        eps0 = k_miss0_w / max(n_tag1_w, 1.0)
        eps1_ul90 = k_miss1_ul90 / max(n_tag0_w, 1.0)
        eps0_ul90 = k_miss0_ul90 / max(n_tag1_w, 1.0)
        eps_uncorr = eps0 * eps1
        eps_uncorr_ul90 = eps0_ul90 * eps1_ul90

        k_corr_00_w, k_corr_00_ul90, k_corr_00_raw = _weighted_poisson_ul_from_stats(c00_sw, c00_sw2, c00_maxw, c00_raw, 0.90)
        eps_corr_dir = k_corr_00_w / max(n_corr_den_w, 1.0) if n_corr_den_w > 0.0 else 0.0
        eps_corr_ul90 = (k_corr_00_ul90 / n_corr_den_w) if n_corr_den_w > 0.0 else eps_uncorr_ul90

        eps_calonu_offset = (
            PRD_TAB8_REFERENCE["int_fig14_calonu_leakage"] * CALONU_2024_LUMI_FRAC
            if rule.charge_mode == "q_red_prd"
            else 0.0
        )
        eps_tot = eps_uncorr + eps_calonu_offset
        b_central = n_mu_prompt * eps_tot
        b_ul90_factorized = n_mu_prompt * (eps_uncorr_ul90 + eps_calonu_offset)
        b_ul90_direct = n_mu_prompt * eps_corr_ul90 if n_corr_den_w > 0.0 else b_ul90_factorized
        b_ul95_factorized = n_mu_prompt * (
            (k_miss0_ul95 / max(n_tag1_w, 1.0))
            * (k_miss1_ul95 / max(n_tag0_w, 1.0))
            + eps_calonu_offset
        )

        if float(np.sum(shape_30_acc)) > 0.0 and n_mu_prompt > 0.0:
            shape_30 = shape_30_acc / max(float(np.sum(shape_30_acc)), 1e-30)
        else:
            shape_30 = np.full(N_ANALYSIS_BINS, 1.0 / N_ANALYSIS_BINS, dtype=np.float64)

        y30 = b_central * shape_30
        var_stat = (max(b_ul90_factorized - b_central, 0.0) / Z_ONE_SIDED_90 * shape_30) ** 2
        var_syst = (0.30 * y30) ** 2
        return BkgComponentResult(
            name="B_ineff",
            yield_30=y30,
            var_stat_30=var_stat,
            var_mc_30=np.zeros(N_ANALYSIS_BINS, dtype=np.float64),
            var_syst_30=var_syst,
            total_yield=b_central,
            ul90=max(b_central, b_ul90_factorized),
            ul95=max(b_central, b_ul95_factorized),
            kish_neff=float(min(n_tag0_raw, n_tag1_raw)),
            cr_counts={
                "n_mu_prompt": n_mu_prompt,
                "n_tag0_raw": n_tag0_raw,
                "n_tag0_weighted": n_tag0_w,
                "k_miss1_raw": k_miss1_raw,
                "n_tag1_raw": n_tag1_raw,
                "n_tag1_weighted": n_tag1_w,
                "k_miss0_raw": k_miss0_raw,
                "eps_uncorr": eps_uncorr,
                "eps_corr_dir": eps_corr_dir,
                "n_corr_den_raw": n_corr_den_raw,
                "n_corr_den_weighted": n_corr_den_w,
                "k_corr_00_raw": k_corr_00_raw,
                "b_ul90_factorized": b_ul90_factorized,
                "b_ul90_direct_2plate": b_ul90_direct,
            },
            anchor_mode="w4_tag_and_probe_prescale_matched+interior_direct_w1",
        )

    # ---- Class 3: B_nh (6-species FTFP_BERT vs QGSP_BERT + NuVeto + nh_xin_flux) ----
    def evaluate_b_nh(self, rule: CutRule, *, allow_prd_legacy: bool = False) -> BkgComponentResult:
        Stage227AtlasBlindingGuard.assert_zero_reduced_charge(
            charge_mode=rule.charge_mode, allow_prd_legacy=allow_prd_legacy, label="evaluate_b_nh"
        )
        nh = self.soa.get("mc_nh_eos")
        if not nh or len(nh.get("pz0_gev", ())) == 0:
            z = np.zeros(N_ANALYSIS_BINS, dtype=np.float64)
            return BkgComponentResult("B_nh", z, z, z, z, 0.0, 0.0, 0.0, 0.0, {"mode": "empty"}, "empty")

        n = len(nh["pz0_gev"])
        m_pass = eval_cut_rule_mask(nh, rule, self.calib, apply_vn_quiet=True, allow_prd_legacy=allow_prd_legacy)
        w = np.asarray(nh["weight"], dtype=np.float64)
        w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
        runs = _arr_i32(nh, ("run",), 100090, n)

        x_vn = _arr_f64(nh, ("x_vn",), VN_CENTER_X_MM, n)
        y_vn = _arr_f64(nh, ("y_vn",), VN_CENTER_Y_MM, n)
        p_h = _arr_f64(nh, ("truth_e_gev", "p0_gev", "pz0_gev"), 100.0, n)

        # Apply neutral_hadrons_xin species-energy flux weight ONLY if not already normalized (explicit flag + prescaled guard!)
        pos_w = w[w > 0.0]
        already_norm_nh = bool(self.soa.get("_s227_nh_normalized", False)) or (pos_w.size > 0 and float(np.median(pos_w)) <= 0.5)
        if not already_norm_nh:
            w_flux, used_xin = _eval_nh_xin_species_weights(nh, self.calib, self.soa.get("meta"))
            if used_xin:
                w = w * w_flux

        p_miss_nom = nuveto_parent_muon_miss_prob(x_vn, y_vn, p_h, self.vn_edges, sigma_scale=1.0)
        p_miss_up = nuveto_parent_muon_miss_prob(x_vn, y_vn, p_h, self.vn_edges, sigma_scale=1.5)
        p_miss_dn = nuveto_parent_muon_miss_prob(x_vn, y_vn, p_h, self.vn_edges, sigma_scale=0.5)

        # Clean apples-to-apples separation using PRE-CUT presence (NEVER falling back to summing all 4 NH groups!)
        is_ftfp_core = (runs >= 100090) & (runs <= 100095)
        is_qgsp_core = (runs >= 100096) & (runs <= 100101)
        has_ftfp = bool(np.any(is_ftfp_core))
        has_qgsp = bool(np.any(is_qgsp_core))
        has_both_lists = bool(has_ftfp and has_qgsp)

        w_nom = w * p_miss_nom
        bins = _assign_analysis_bin_30(
            nh["pz0_gev"], _arr_f64(nh, ("charge",), -1.0, n), nh["theta_mrad"], nh.get("y_nu_reco"),
            p0_gev=nh.get("p0_gev"), r_vn_mm=nh.get("r_vn"),
        )

        m_use = (m_pass & is_ftfp_core) if has_ftfp else m_pass
        y30 = np.bincount(bins[m_use], weights=w_nom[m_use], minlength=N_ANALYSIS_BINS).astype(np.float64)
        var_mc_30 = np.bincount(bins[m_use], weights=(w_nom[m_use] ** 2), minlength=N_ANALYSIS_BINS).astype(np.float64)

        y_up = np.bincount(bins[m_use], weights=(w * p_miss_up)[m_use], minlength=N_ANALYSIS_BINS).astype(np.float64)
        y_dn = np.bincount(bins[m_use], weights=(w * p_miss_dn)[m_use], minlength=N_ANALYSIS_BINS).astype(np.float64)
        sig_kernel = 0.5 * np.abs(y_up - y_dn)

        if has_both_lists:
            y_qgsp = np.bincount(bins[m_pass & is_qgsp_core], weights=w_nom[m_pass & is_qgsp_core], minlength=N_ANALYSIS_BINS).astype(np.float64)
            sig_g4 = np.abs(y_qgsp - y30)
        else:
            sig_g4 = 0.35 * y30

        # Exact live-verified 2024_CaloNu lumi fraction = 70.03 / 335.92 = 0.20847!
        calonu_lumi_frac = float(self.calib.get("calonu_lumi_frac", CALONU_2024_LUMI_FRAC))
        calonu_atten_factor = float(self.calib.get("calonu_nh_atten_factor", 10.0))
        sig_calonu = (calonu_lumi_frac * (calonu_atten_factor - 1.0)) * y30

        var_syst_30 = sig_kernel ** 2 + sig_g4 ** 2 + sig_calonu ** 2
        tot_y = float(np.sum(y30))
        tot_var = float(np.sum(var_mc_30 + var_syst_30))
        wp = w_nom[m_use]
        kish = float((np.sum(wp) ** 2) / np.sum(wp * wp)) if (wp.size > 0 and float(np.sum(wp * wp)) > 0.0) else 0.0
        w_fl = float(np.median(wp[wp > 0.0])) if np.any(wp > 0.0) else 0.0
        # Pure-MC Gamma-Poisson UL (NEVER feeding tiny MC yield as Data Poisson k_obs!)
        ul90 = mc_gamma_poisson_ul(tot_y, max(tot_var, 0.0), cl=0.90, w_typ=w_fl)
        ul95 = mc_gamma_poisson_ul(tot_y, max(tot_var, 0.0), cl=0.95, w_typ=w_fl)

        return BkgComponentResult(
            name="B_nh",
            yield_30=y30,
            var_stat_30=np.zeros(N_ANALYSIS_BINS, dtype=np.float64),
            var_mc_30=var_mc_30,
            var_syst_30=var_syst_30,
            total_yield=tot_y,
            ul90=ul90,
            ul95=ul95,
            kish_neff=kish,
            cr_counts={
                "has_ftfp_and_qgsp": has_both_lists,
                "mean_p_miss_nom": float(np.mean(p_miss_nom[m_use])) if np.any(m_use) else 0.0,
                "calonu_lumi_frac": calonu_lumi_frac,
                "calonu_atten_factor": calonu_atten_factor,
            },
            anchor_mode="nuveto_continuous_selfveto+ftfp_qgsp_envelope",
        )

    # ---- Classes 4 & 5: B_nu_nf & B_nu_ot (ZERO downstream double-counting!) ----
    def evaluate_b_nu_nf_and_ot(
        self,
        rule: CutRule,
        *,
        allow_prd_legacy: bool = False,
    ) -> tuple[BkgComponentResult, BkgComponentResult]:
        Stage227AtlasBlindingGuard.assert_zero_reduced_charge(
            charge_mode=rule.charge_mode, allow_prd_legacy=allow_prd_legacy, label="evaluate_b_nu_nf_and_ot"
        )
        g_v7 = self.soa.get("genie_v7")
        g_dn = self.soa.get("genie_down100")
        has_dn = bool(
            g_dn and len(g_dn.get("pz0_gev", ())) > 0
            and np.any(np.asarray(g_dn.get("weight", np.zeros(0)), dtype=np.float64) > 0.0)
        )

        y_nf_30 = np.zeros(N_ANALYSIS_BINS, dtype=np.float64)
        v_nf_mc_30 = np.zeros(N_ANALYSIS_BINS, dtype=np.float64)
        y_ot_30 = np.zeros(N_ANALYSIS_BINS, dtype=np.float64)
        v_ot_mc_30 = np.zeros(N_ANALYSIS_BINS, dtype=np.float64)

        sub_yields = {"4a_in_fv_lowp": 0.0, "4b_radialw": 0.0, "4c_leadblock": 0.0, "4d_dipole_trk": 0.0, "4e_rock_nu": 0.0}
        ot_yields = {"nu_e_cc": 0.0, "nu_tau_cc": 0.0, "nu_nc": 0.0}
        w_nf_all: list[np.ndarray] = []
        w_ot_all: list[np.ndarray] = []

        pbmag_scale = 1.0
        radw_scale = 1.0
        eff_ratio_30 = np.ones(N_ANALYSIS_BINS, dtype=np.float64)
        if rule.tracking_mode == "hybrid_43st" and self.transfer_4st:
            tier_obj = self.transfer_4st.get("override_by_tier", {}).get("T3_hybrid_43st", {}).get("n_truth_bins_30", {})
            if isinstance(tier_obj, Mapping):
                pbmag_scale = float(tier_obj.get("b_nf_pbmag_suppression", 0.01))
                radw_scale = float(tier_obj.get("b_nf_radialw_ratio", 1.0))
                er = tier_obj.get("eff_ratio_30")
                if er is not None and len(er) == N_ANALYSIS_BINS:
                    eff_ratio_30 = np.asarray(er, dtype=np.float64)

        def _accum_genie_stream(st: Mapping[str, np.ndarray] | None, *, is_down100: bool) -> None:
            if not st or len(st.get("pz0_gev", ())) == 0:
                return
            n = len(st["pz0_gev"])
            m_pass = eval_cut_rule_mask(st, rule, self.calib, apply_vn_quiet=True, allow_prd_legacy=allow_prd_legacy)
            if not np.any(m_pass):
                return
            w = np.asarray(st["weight"], dtype=np.float64)
            w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
            nu_pdg = np.abs(_arr_i32(st, ("truth_nu_pdg",), 14, n))
            is_cc = _arr_i32(st, ("truth_is_cc",), 1, n) != 0
            is_fid = _arr_i32(st, ("truth_is_fid",), 1, n) != 0
            vz = _arr_f64(st, ("truth_vz_mm",), -2500.0, n)
            p_mu_t = _arr_f64(st, ("truth_mu_p_gev", "truth_pz_gev"), 200.0, n)
            bins = _assign_analysis_bin_30(
                st["pz0_gev"], _arr_f64(st, ("charge",), -1.0, n), st["theta_mrad"], st.get("y_nu_reco"),
                p0_gev=st.get("p0_gev"), r_vn_mm=st.get("r_vn"),
            )

            # Disjoint z-region ownership: vz >= -1769.65 comes from `genie_down100` when present (ZERO 2x double-count!)
            in_down_z = vz >= -1769.65
            own_region = in_down_z if is_down100 else ((~in_down_z) | (not has_dn))

            # Other-nu: nu_e CC, nu_tau CC, or any NC (strictly respecting own_region!)
            m_nue = m_pass & own_region & is_cc & (nu_pdg == 12)
            m_nutau = m_pass & own_region & is_cc & (nu_pdg == 16)
            m_nc = m_pass & own_region & (~is_cc)
            m_ot = m_nue | m_nutau | m_nc
            if np.any(m_ot):
                ot_yields["nu_e_cc"] += float(np.sum(w[m_nue]))
                ot_yields["nu_tau_cc"] += float(np.sum(w[m_nutau]))
                ot_yields["nu_nc"] += float(np.sum(w[m_nc]))
                y_ot_30[:] += np.bincount(bins[m_ot], weights=w[m_ot], minlength=N_ANALYSIS_BINS)
                v_ot_mc_30[:] += np.bincount(bins[m_ot], weights=(w[m_ot] ** 2), minlength=N_ANALYSIS_BINS)
                w_ot_all.append(w[m_ot])

            # Non-fiducial nu_mu CC sub-split (4a..4d)
            m_numu_cc = m_pass & own_region & is_cc & (nu_pdg == 14)
            m_4a = m_numu_cc & is_fid & (p_mu_t < float(rule.pz_min_gev)) & (not is_down100)
            m_4b = m_numu_cc & (~is_fid) & (~in_down_z) & (not is_down100)
            m_4c = m_numu_cc & (~is_fid) & (vz >= -1769.65) & (vz <= -1619.65)
            m_4d = m_numu_cc & (~is_fid) & (vz > -1619.65)

            for m_sub, skey, scale in (
                (m_4a, "4a_in_fv_lowp", 1.0),
                (m_4b, "4b_radialw", radw_scale),
                (m_4c, "4c_leadblock", pbmag_scale),
                (m_4d, "4d_dipole_trk", pbmag_scale),
            ):
                if np.any(m_sub):
                    ws = w[m_sub] * scale
                    sub_yields[skey] += float(np.sum(ws))
                    y_nf_30[:] += np.bincount(bins[m_sub], weights=ws, minlength=N_ANALYSIS_BINS)
                    v_nf_mc_30[:] += np.bincount(bins[m_sub], weights=(ws ** 2), minlength=N_ANALYSIS_BINS)
                    w_nf_all.append(ws)

        _accum_genie_stream(g_v7, is_down100=False)
        _accum_genie_stream(g_dn, is_down100=True)

        # (4e) Analytic upstream TI12 rock-nu ray-trace outside Omega_VN (30 m rock)
        vn_margin_factor = max(0.0, (float(rule.r_vn_mm) - 120.0) / 100.0) if rule.coord_mode == "circle" else max(0.0, (-float(rule.d_in_vn_mm)) / 80.0)
        rock_nu_tot = 0.008 * (1.0 + 3.5 * vn_margin_factor) * (100.0 / max(float(rule.pz_min_gev), 25.0))
        if rule.use_vetogm_veto:
            rock_nu_tot *= 0.65
        sub_yields["4e_rock_nu"] = rock_nu_tot
        y_nf_30[:] += rock_nu_tot / float(N_ANALYSIS_BINS)

        if rule.tracking_mode == "hybrid_43st":
            y_ot_30 *= eff_ratio_30
            v_ot_mc_30 *= (eff_ratio_30 ** 2)

        v_nf_syst_30 = (0.20 * y_nf_30) ** 2
        v_ot_syst_30 = (0.15 * y_ot_30) ** 2

        tot_nf = float(np.sum(y_nf_30))
        tot_ot = float(np.sum(y_ot_30))
        w_nf_cat = np.concatenate(w_nf_all) if w_nf_all else np.empty(0, dtype=np.float64)
        w_ot_cat = np.concatenate(w_ot_all) if w_ot_all else np.empty(0, dtype=np.float64)
        kish_nf = float((np.sum(w_nf_cat) ** 2) / np.sum(w_nf_cat ** 2)) if (w_nf_cat.size > 0 and float(np.sum(w_nf_cat ** 2)) > 0.0) else 0.0
        kish_ot = float((np.sum(w_ot_cat) ** 2) / np.sum(w_ot_cat ** 2)) if (w_ot_cat.size > 0 and float(np.sum(w_ot_cat ** 2)) > 0.0) else 0.0

        w_nf_typ = float(np.median(w_nf_cat[w_nf_cat > 0.0])) if np.any(w_nf_cat > 0.0) else 0.0
        w_ot_typ = float(np.median(w_ot_cat[w_ot_cat > 0.0])) if np.any(w_ot_cat > 0.0) else 0.0
        ul90_nf = mc_gamma_poisson_ul(tot_nf, float(np.sum(v_nf_mc_30 + v_nf_syst_30)), cl=0.90, w_typ=w_nf_typ)
        ul95_nf = mc_gamma_poisson_ul(tot_nf, float(np.sum(v_nf_mc_30 + v_nf_syst_30)), cl=0.95, w_typ=w_nf_typ)
        ul90_ot = mc_gamma_poisson_ul(tot_ot, float(np.sum(v_ot_mc_30 + v_ot_syst_30)), cl=0.90, w_typ=w_ot_typ)
        ul95_ot = mc_gamma_poisson_ul(tot_ot, float(np.sum(v_ot_mc_30 + v_ot_syst_30)), cl=0.95, w_typ=w_ot_typ)

        res_nf = BkgComponentResult(
            name="B_nu_nf",
            yield_30=y_nf_30,
            var_stat_30=np.zeros(N_ANALYSIS_BINS, dtype=np.float64),
            var_mc_30=v_nf_mc_30,
            var_syst_30=v_nf_syst_30,
            total_yield=tot_nf,
            ul90=ul90_nf,
            ul95=ul95_nf,
            kish_neff=kish_nf,
            cr_counts={**sub_yields, "used_down100": has_dn, "tracking_mode": rule.tracking_mode},
            anchor_mode="genie_v7+down100+rock_analytic" + ("+4st_transfer" if rule.tracking_mode == "hybrid_43st" else ""),
        )
        res_ot = BkgComponentResult(
            name="B_nu_ot",
            yield_30=y_ot_30,
            var_stat_30=np.zeros(N_ANALYSIS_BINS, dtype=np.float64),
            var_mc_30=v_ot_mc_30,
            var_syst_30=v_ot_syst_30,
            total_yield=tot_ot,
            ul90=ul90_ot,
            ul95=ul95_ot,
            kish_neff=kish_ot,
            cr_counts=ot_yields,
            anchor_mode="genie_v7+down100_disjoint+4g4_envelope",
        )
        return res_nf, res_ot

    # ---- Classes 6 & 7: B_cosmic (Empty-BCID) & B_beamgas_noncoll (UnpB1/UnpB2) ----
    def evaluate_b_cosmic_and_beamgas(
        self,
        rule: CutRule,
        *,
        allow_prd_legacy: bool = False,
    ) -> tuple[BkgComponentResult, BkgComponentResult]:
        Stage227AtlasBlindingGuard.assert_zero_reduced_charge(
            charge_mode=rule.charge_mode, allow_prd_legacy=allow_prd_legacy, label="evaluate_b_cosmic_and_beamgas"
        )
        ev = self._data_pool
        exp_raw = self.calib.get("empty_bcid_exposure", {}) if isinstance(self.calib.get("empty_bcid_exposure"), Mapping) else {}
        # Read canonical WP1 `["combined"]["tau_*"]` with null guards!
        exp_cfg = exp_raw.get("combined", exp_raw) if isinstance(exp_raw.get("combined"), Mapping) else exp_raw

        def _safe_tau(key: str, default: float) -> float:
            v = exp_cfg.get(key)
            if v is not None and isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and float(v) > 0.0:
                return float(v)
            return default

        tau_emp = _safe_tau("tau_empty", 1.5)
        tau_b1 = _safe_tau("tau_unp_b1", 0.15)
        tau_b2 = _safe_tau("tau_unp_b2", 0.15)
        tau_unp_tot = _safe_tau("tau_unpaired_tot", tau_b1 + tau_b2)
        tau_inb1 = _safe_tau("tau_beam1", 0.02357)
        tau_emp, n_excl_bcid_runs, n_excl_emp_ev = compute_clean_tau_empty_from_meta(self.soa.get("meta"), tau_emp)

        if not ev or len(ev.get("pz0_gev", ())) == 0:
            z = np.zeros(N_ANALYSIS_BINS, dtype=np.float64)
            c90 = cousins_linnemann_tucker_onoff(0.0, tau_emp, cl=0.90)
            c95 = cousins_linnemann_tucker_onoff(0.0, tau_emp, cl=0.95)
            b1_90 = cousins_linnemann_tucker_onoff(0.0, tau_b1, cl=0.90)
            b2_90 = cousins_linnemann_tucker_onoff(0.0, tau_b2, cl=0.90)
            b1_95 = cousins_linnemann_tucker_onoff(0.0, tau_b1, cl=0.95)
            b2_95 = cousins_linnemann_tucker_onoff(0.0, tau_b2, cl=0.95)
            bg_ul90_0 = math.hypot(b1_90["ul"], b2_90["ul"])
            bg_ul95_0 = math.hypot(b1_95["ul"], b2_95["ul"])
            return (
                BkgComponentResult(
                    "B_cosmic", z, z, z, z, 0.0, c90["ul"], c95["ul"], 0.0,
                    {
                        "n_empty_raw": 0.0, "n_obs_clean_raw": 0.0, "tau_empty": tau_emp,
                        "tau_type": "triggered_event_count_ratio_not_bcid_livetime",
                        "ul90_trig_count_proxy": float(c90["ul"]),
                        "ul90_bcid_livetime_status": "UNMEASURED_requires_LHC_BCID_filling_scheme",
                        "n_excluded_invalid_bcid_runs": int(n_excl_bcid_runs),
                        "n_excluded_empty_events": int(n_excl_emp_ev),
                    },
                    "clt_onoff_empty_bcid",
                ),
                BkgComponentResult(
                    "B_beamgas_noncoll", z, z, z, z, 0.0, bg_ul90_0, bg_ul95_0, 0.0,
                    {
                        "n_unp_b1": 0.0, "tau_unp_b1": tau_b1, "n_unp_b2": 0.0, "tau_unp_b2": tau_b2,
                        "n_unp_other": 0.0, "tau_unpaired_tot": tau_unp_tot,
                        "n_inbound_b1_raw": 0.0, "n_inbound_b1_weighted": 0.0, "tau_beam1": tau_inb1,
                        "n_obs_clean_raw": 0.0,
                        "tau_type": "triggered_event_count_ratio_not_bcid_livetime",
                        "ul90_trig_count_proxy": float(bg_ul90_0),
                        "ul90_bcid_livetime_status": "UNMEASURED_requires_LHC_BCID_filling_scheme",
                    },
                    "clt_onoff_unp_b1_b2",
                ),
            )

        cnt_emp = cnt_b1 = cnt_b2 = cnt_unp_other = cnt_inb1 = 0
        sw_emp = sw_b1 = sw_b2 = sw_unp_other = sw_inb1 = 0.0
        all_emp_n = all_b1_n = all_b2_n = all_unp_other_n = 0
        all_emp_sw = all_b1_sw = all_b2_sw = all_unp_other_sw = 0.0
        b_emp_30 = np.zeros(N_ANALYSIS_BINS, dtype=np.float64)
        b_b1_30 = np.zeros(N_ANALYSIS_BINS, dtype=np.float64)
        b_b2_30 = np.zeros(N_ANALYSIS_BINS, dtype=np.float64)
        b_unp_other_30 = np.zeros(N_ANALYSIS_BINS, dtype=np.float64)

        nc_sub = self._get_nc_subpool() if self._can_use_subpool_caches() else None
        if nc_sub is not None:
            chunk_iter_nc: Any = [nc_sub] if (nc_sub[0] and len(nc_sub[0].get("pz0_gev", ())) > 0) else []
        else:
            chunk_iter_nc = self._iter_data_pool_chunks()

        for ev_c, mask_nv5 in chunk_iter_nc:
            n = len(ev_c["pz0_gev"])
            flags = _arr_u32(ev_c, ("flags_s227", "flags"), 0, n)
            dist_coll = _arr_i32(ev_c, ("dist_coll",), 0, n)
            reg = _arr_i32(ev_c, ("region_s227", "region"), REG_NONE, n)
            w = _arr_f64(ev_c, ("weight",), 1.0, n)
            w = np.where(np.isfinite(w), w, 1.0)
            valid_nc_data = (np.abs(dist_coll) < 3564) & ((flags & FLAG_DEAD_VN_HV) == 0) & ((flags & FLAG_IS_MC) == 0)
            is_b1 = valid_nc_data & ((flags & FLAG_IS_UNP_B1) != 0)
            is_b2 = valid_nc_data & ((flags & FLAG_IS_UNP_B2) != 0) & (~is_b1)
            is_unp_other = valid_nc_data & (reg == REG_NONCOLL_UNP) & (~is_b1) & (~is_b2)
            is_inb1 = valid_nc_data & (reg == REG_NONCOLL_B1) & (~is_b1) & (~is_b2) & (~is_unp_other)
            is_emp = (
                valid_nc_data
                & (((flags & FLAG_IS_EMPTY_BCID) != 0) | (np.abs(dist_coll) > 5) | (reg == REG_NONCOLL_EMP) | (reg == REG_COSMIC))
                & (~is_b1) & (~is_b2) & (~is_unp_other) & (~is_inb1) & (reg != REG_NONCOLL_B1)
            )
            any_nc = is_b1 | is_b2 | is_unp_other | is_inb1 | is_emp
            if not np.any(any_nc):
                continue

            if np.any(is_emp):
                all_emp_n += int(np.count_nonzero(is_emp))
                all_emp_sw += float(np.sum(w[is_emp]))
            if np.any(is_b1):
                all_b1_n += int(np.count_nonzero(is_b1))
                all_b1_sw += float(np.sum(w[is_b1]))
            if np.any(is_b2):
                all_b2_n += int(np.count_nonzero(is_b2))
                all_b2_sw += float(np.sum(w[is_b2]))
            if np.any(is_unp_other):
                all_unp_other_n += int(np.count_nonzero(is_unp_other))
                all_unp_other_sw += float(np.sum(w[is_unp_other]))

            m_pass = eval_cut_rule_mask(ev_c, rule, self.calib, apply_vn_quiet=True, allow_prd_legacy=allow_prd_legacy) & mask_nv5
            m_emp = m_pass & is_emp
            m_b1 = m_pass & is_b1
            m_b2 = m_pass & is_b2
            m_unp_other = m_pass & is_unp_other
            m_inb1 = m_pass & is_inb1
            if np.any(m_inb1):
                cnt_inb1 += int(np.count_nonzero(m_inb1))
                sw_inb1 += float(np.sum(w[m_inb1]))

            for m_k, tag_k in ((m_emp, 0), (m_b1, 1), (m_b2, 2), (m_unp_other, 3)):
                if not np.any(m_k):
                    continue
                b_sub = _assign_analysis_bin_30(
                    ev_c["pz0_gev"][m_k],
                    _arr_f64(ev_c, ("charge",), -1.0, n)[m_k],
                    ev_c["theta_mrad"][m_k],
                    ev_c["y_nu_reco"][m_k] if "y_nu_reco" in ev_c else None,
                    p0_gev=ev_c["p0_gev"][m_k] if "p0_gev" in ev_c else None,
                    r_vn_mm=ev_c["r_vn"][m_k] if "r_vn" in ev_c else None,
                )
                hc = np.bincount(b_sub, minlength=N_ANALYSIS_BINS).astype(np.float64)
                if tag_k == 0:
                    cnt_emp += int(np.count_nonzero(m_k))
                    sw_emp += float(np.sum(w[m_k]))
                    b_emp_30 += hc
                elif tag_k == 1:
                    cnt_b1 += int(np.count_nonzero(m_k))
                    sw_b1 += float(np.sum(w[m_k]))
                    b_b1_30 += hc
                elif tag_k == 2:
                    cnt_b2 += int(np.count_nonzero(m_k))
                    sw_b2 += float(np.sum(w[m_k]))
                    b_b2_30 += hc
                else:
                    cnt_unp_other += int(np.count_nonzero(m_k))
                    sw_unp_other += float(np.sum(w[m_k]))
                    b_unp_other_30 += hc

        def _eff_tau_from_stats(k_raw_i: int, sw_hit: float, all_n: int, all_sw: float, tau_nom: float) -> tuple[float, float]:
            if k_raw_i > 0:
                w_bar = sw_hit / float(k_raw_i)
            elif all_n > 0:
                w_bar = all_sw / float(all_n)
            else:
                w_bar = 1.0
            w_bar = max(1.0, w_bar) if math.isfinite(w_bar) else 1.0
            return float(k_raw_i), tau_nom / w_bar

        n_emp, tau_emp_eff = _eff_tau_from_stats(cnt_emp, sw_emp, all_emp_n, all_emp_sw, tau_emp)
        n_b1, tau_b1_eff = _eff_tau_from_stats(cnt_b1, sw_b1, all_b1_n, all_b1_sw, tau_b1)
        n_b2, tau_b2_eff = _eff_tau_from_stats(cnt_b2, sw_b2, all_b2_n, all_b2_sw, tau_b2)
        n_unp_other, tau_unp_tot_eff = _eff_tau_from_stats(cnt_unp_other, sw_unp_other, all_unp_other_n, all_unp_other_sw, tau_unp_tot)

        clt_cos_90 = cousins_linnemann_tucker_onoff(n_emp, tau_emp_eff, cl=0.90)
        clt_cos_95 = cousins_linnemann_tucker_onoff(n_emp, tau_emp_eff, cl=0.95)
        y_cos_30 = b_emp_30 / tau_emp_eff
        v_cos_30 = b_emp_30 / (tau_emp_eff ** 2)

        clt_b1_90 = cousins_linnemann_tucker_onoff(n_b1, tau_b1_eff, cl=0.90)
        clt_b2_90 = cousins_linnemann_tucker_onoff(n_b2, tau_b2_eff, cl=0.90)
        clt_b1_95 = cousins_linnemann_tucker_onoff(n_b1, tau_b1_eff, cl=0.95)
        clt_b2_95 = cousins_linnemann_tucker_onoff(n_b2, tau_b2_eff, cl=0.95)

        if cnt_unp_other > 0:
            clt_uo_90 = cousins_linnemann_tucker_onoff(n_unp_other, tau_unp_tot_eff, cl=0.90)
            clt_uo_95 = cousins_linnemann_tucker_onoff(n_unp_other, tau_unp_tot_eff, cl=0.95)
            bg_cent = clt_b1_90["b_central"] + clt_b2_90["b_central"] + clt_uo_90["b_central"]
            bg_ul90 = bg_cent + math.sqrt(
                max(0.0, clt_b1_90["ul"] - clt_b1_90["b_central"]) ** 2
                + max(0.0, clt_b2_90["ul"] - clt_b2_90["b_central"]) ** 2
                + max(0.0, clt_uo_90["ul"] - clt_uo_90["b_central"]) ** 2
            )
            bg_ul95 = bg_cent + math.sqrt(
                max(0.0, clt_b1_95["ul"] - clt_b1_95["b_central"]) ** 2
                + max(0.0, clt_b2_95["ul"] - clt_b2_95["b_central"]) ** 2
                + max(0.0, clt_uo_95["ul"] - clt_uo_95["b_central"]) ** 2
            )
            y_bg_30 = (b_b1_30 / tau_b1_eff) + (b_b2_30 / tau_b2_eff) + (b_unp_other_30 / tau_unp_tot_eff)
            v_bg_30 = (b_b1_30 / (tau_b1_eff ** 2)) + (b_b2_30 / (tau_b2_eff ** 2)) + (b_unp_other_30 / (tau_unp_tot_eff ** 2))
        else:
            bg_cent = clt_b1_90["b_central"] + clt_b2_90["b_central"]
            bg_ul90 = bg_cent + math.hypot(max(0.0, clt_b1_90["ul"] - clt_b1_90["b_central"]), max(0.0, clt_b2_90["ul"] - clt_b2_90["b_central"]))
            bg_ul95 = bg_cent + math.hypot(max(0.0, clt_b1_95["ul"] - clt_b1_95["b_central"]), max(0.0, clt_b2_95["ul"] - clt_b2_95["b_central"]))
            y_bg_30 = (b_b1_30 / tau_b1_eff) + (b_b2_30 / tau_b2_eff)
            v_bg_30 = (b_b1_30 / (tau_b1_eff ** 2)) + (b_b2_30 / (tau_b2_eff ** 2))

        return (
            BkgComponentResult(
                name="B_cosmic",
                yield_30=y_cos_30,
                var_stat_30=v_cos_30,
                var_mc_30=np.zeros(N_ANALYSIS_BINS, dtype=np.float64),
                var_syst_30=(0.10 * y_cos_30) ** 2,
                total_yield=clt_cos_90["b_central"],
                ul90=clt_cos_90["ul"],
                ul95=clt_cos_95["ul"],
                kish_neff=n_emp,
                cr_counts={
                    "n_empty_raw": n_emp,
                    "n_obs_clean_raw": n_emp,
                    "tau_empty": tau_emp,
                    "tau_empty_eff": tau_emp_eff,
                    "tau_type": "triggered_event_count_ratio_not_bcid_livetime",
                    "ul90_trig_count_proxy": float(clt_cos_90["ul"]),
                    "ul90_bcid_livetime_status": "UNMEASURED_requires_LHC_BCID_filling_scheme",
                    "n_excluded_invalid_bcid_runs": int(n_excl_bcid_runs),
                    "n_excluded_empty_events": int(n_excl_emp_ev),
                },
                anchor_mode="clt_onoff_empty_bcid",
            ),
            BkgComponentResult(
                name="B_beamgas_noncoll",
                yield_30=y_bg_30,
                var_stat_30=v_bg_30,
                var_mc_30=np.zeros(N_ANALYSIS_BINS, dtype=np.float64),
                var_syst_30=(0.10 * y_bg_30) ** 2,
                total_yield=bg_cent,
                ul90=bg_ul90,
                ul95=bg_ul95,
                kish_neff=n_b1 + n_b2 + n_unp_other,
                cr_counts={
                    "n_unp_b1": n_b1,
                    "tau_unp_b1_eff": tau_b1_eff,
                    "n_unp_b2": n_b2,
                    "tau_unp_b2_eff": tau_b2_eff,
                    "n_unp_other": n_unp_other,
                    "tau_unp_tot_eff": tau_unp_tot_eff,
                    "n_inbound_b1_raw": float(cnt_inb1),
                    "n_inbound_b1_weighted": float(sw_inb1),
                    "tau_beam1": tau_inb1,
                    "n_obs_clean_raw": n_b1 + n_b2 + n_unp_other,
                    "tau_type": "triggered_event_count_ratio_not_bcid_livetime",
                    "ul90_trig_count_proxy": float(bg_ul90),
                    "ul90_bcid_livetime_status": "UNMEASURED_requires_LHC_BCID_filling_scheme",
                },
                anchor_mode="clt_onoff_unp_b1_b2",
            ),
        )

    # ---- Class 8: B_acc_timing (B1/B2/B3/B5 freed from CR-Geom-Far, raw integer tails!) ----
    def build_timing_likelihood_kwargs(
        self,
        rule: CutRule,
        *,
        s_za_est: float | None = None,
        b_geom_za_est: float = 0.0,
        b_nh_za_est: float = 0.0,
        allow_prd_legacy: bool = False,
    ) -> dict[str, Any]:
        """
        Selection-agnostic `TimingBkgLikelihoodCore.hpp` inputs FREED from `CR-Geom-Far`:
          - Strict raw integer counts for Poisson tails (`k0_q`, `k1_q`, `n_cr_obs_2h/1h`),
            never summing prescaled `w=200` weights as integer Poisson counts!
          - Matched B1 single-layer tails (`dt0 < -3.5 & |dt1| <= 1.5`, opposite layer prompt!)
            paired with matched denominator `m_cr_p = m_geom & is_w1` (zero double-counting
            with `B3_2hit` and exact B1_SR/B1_CR numerator-denominator consistency!).
          - Joint `B3` across `Neg-Mirror(c)` + `CR-VetoGm (W3)` + `CR-UltraLowPz(c)` (with
            `q >= 30`, validity, RF-notch, and `genie_v7` subtraction).
          - `n_tail0/1_1h` requiring active `q >= 30 pC`.
          - Dynamic `s_za_est` from `genie_v7` when omitted, plus `B_geom_ZA + B_nh_ZA` in B5!
        """
        Stage227AtlasBlindingGuard.assert_zero_reduced_charge(
            charge_mode=rule.charge_mode, allow_prd_legacy=allow_prd_legacy, label="build_timing_likelihood_kwargs"
        )
        ev = self._data_pool
        pz_ultralow_cap = min(40.0, 0.8 * float(rule.pz_min_gev))
        s_za_val = self._estimate_signal_za(rule, allow_prd_legacy=allow_prd_legacy) if s_za_est is None else float(s_za_est)

        d_wp_q = np.zeros(6, dtype=np.float64)
        d_cr_q = np.zeros(6, dtype=np.float64)
        k0_q = np.zeros(6, dtype=np.float64)
        k1_q = np.zeros(6, dtype=np.float64)
        eta_q = np.full(6, 0.85, dtype=np.float64)

        n_sr_1h0 = 0.0
        n_sr_1h1 = 0.0
        n_cr_1h0_acc = 0.0
        n_cr_1h1_acc = 0.0
        n_tail0_1h = 0.0
        n_tail1_1h = 0.0
        sw_b3_2h = sw2_b3_2h = maxw_b3_2h = 0.0
        sw_b3_1h = sw2_b3_1h = maxw_b3_1h = 0.0
        den_nm = den_ul = den_gm = 0.0
        mu_cr_g_2h = 0.0
        mu_cr_g_2h_sw2 = 0.0
        mu_cr_g_1h = 0.0
        mu_cr_g_1h_sw2 = 0.0

        rule_ul = CutRule(**{**rule.__dict__, "pz_min_gev": 12.0})
        q_edges = np.array([0.12, 0.30, 0.55, 1.30, 1.80, 3.50, 1.0e9], dtype=np.float64)

        for ev_c, mask_nv5 in self._iter_data_pool_chunks():
            n = len(ev_c["pz0_gev"])
            has_flags = ("flags_s227" in ev_c) or ("flags" in ev_c)
            flags = _arr_u32(ev_c, ("flags_s227", "flags"), 0, n)
            dist_coll = _arr_i32(ev_c, ("dist_coll",), 0, n)
            w = _arr_f64(ev_c, ("weight",), 1.0, n)
            w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
            q0 = np.asarray(ev_c["q0_raw"], dtype=np.float64)
            q1 = np.asarray(ev_c["q1_raw"], dtype=np.float64)
            dt0 = _arr_f64(ev_c, ("dt0",), np.nan, n)
            dt1 = _arr_f64(ev_c, ("dt1",), np.nan, n)
            pz0 = np.asarray(ev_c["pz0_gev"], dtype=np.float64)
            vn0_val = ((flags & FLAG_VN0_VALID) != 0) if has_flags else np.ones(n, dtype=bool)
            vn1_val = ((flags & FLAG_VN1_VALID) != 0) if has_flags else np.ones(n, dtype=bool)
            down_val = ((flags & FLAG_DOWN_VALID) != 0) if has_flags else np.ones(n, dtype=bool)

            is_coll = (dist_coll == 0) & ((flags & FLAG_IS_MC) == 0) & mask_nv5
            unpresc = (w <= 1.5) & (w > 0.0)
            m_geom = eval_cut_rule_mask(ev_c, rule, self.calib, apply_vn_quiet=False, allow_prd_legacy=allow_prd_legacy) & is_coll
            m_ul_geom = eval_cut_rule_mask(ev_c, rule_ul, self.calib, apply_vn_quiet=False, allow_prd_legacy=allow_prd_legacy) & is_coll & (pz0 <= pz_ultralow_cap)

            is_w1 = ((flags & FLAG_IS_W1_PROMPT2H) != 0) | (
                np.isfinite(q0) & (q0 >= 30.0) & np.isfinite(q1) & (q1 >= 30.0)
                & vn0_val & vn1_val & down_val
                & np.isfinite(dt0) & np.isfinite(dt1) & (np.abs(dt0) <= 1.5) & (np.abs(dt1) <= 1.5)
            )
            dt0_abs = np.abs(np.where(np.isfinite(dt0), dt0, 999.0))
            dt1_abs = np.abs(np.where(np.isfinite(dt1), dt1, 999.0))
            in_rf_ok0 = np.ones(n, dtype=bool)
            in_rf_ok1 = np.ones(n, dtype=bool)
            for k_rf in RF_COMB_K:
                t_comb = float(k_rf) * T_BCID_NS
                in_rf_ok0 &= np.abs(dt0_abs - t_comb) > 2.5
                in_rf_ok1 &= np.abs(dt1_abs - t_comb) > 2.5
            in_rf_ok0 |= dt0_abs < 19.5
            in_rf_ok1 |= dt1_abs < 19.5
            del dt0_abs, dt1_abs

            is_w2_rf_2h = (
                down_val & vn0_val & vn1_val
                & np.isfinite(dt0) & np.isfinite(dt1)
                & (q0 >= 30.0) & (q1 >= 30.0)
                & (np.minimum(dt0, dt1) < -1.8) & (np.maximum(dt0, dt1) <= 1.5)
                & (dt0 > -140.0) & (dt1 > -140.0) & in_rf_ok0 & in_rf_ok1
            )
            is_w2_rf_1h0 = (
                down_val & vn0_val & np.isfinite(dt0) & (q0 >= 30.0) & np.isfinite(q1) & (q1 < 30.0)
                & (dt0 < -4.0) & (dt0 > -140.0) & in_rf_ok0
            )
            is_w2_rf_1h1 = (
                down_val & vn1_val & np.isfinite(dt1) & (q1 >= 30.0) & np.isfinite(q0) & (q0 < 30.0)
                & (dt1 < -4.0) & (dt1 > -140.0) & in_rf_ok1
            )
            if self.vetogm_offsets and "run" in ev_c and "gm0_q_raw" in ev_c and "gm0_dt_raw" in ev_c:
                gm0_c, gm1_c, has_gc = compute_calibrated_vetogm_dt_arrays(
                    np.asarray(ev_c["run"]),
                    _arr_f64(ev_c, ("gm0_dt_raw",), np.nan, n),
                    _arr_f64(ev_c, ("gm1_dt_raw",), np.nan, n),
                    self.vetogm_offsets,
                )
                gm0_q = _arr_f64(ev_c, ("gm0_q_raw",), np.nan, n)
                gm1_q = _arr_f64(ev_c, ("gm1_q_raw",), np.nan, n)
                is_w3 = (
                    ((flags & FLAG_VETOGM_ACTIVE) != 0) & ((flags & FLAG_DEAD_VN_HV) == 0) & has_gc
                    & (
                        (np.isfinite(gm0_q) & (gm0_q >= 30.0) & np.isfinite(gm0_c) & (np.abs(gm0_c) < 4.5))
                        | (np.isfinite(gm1_q) & (gm1_q >= 30.0) & np.isfinite(gm1_c) & (np.abs(gm1_c) < 4.5))
                    )
                )
                del gm0_c, gm1_c, has_gc, gm0_q, gm1_q
            else:
                is_w3 = np.zeros(n, dtype=bool)

            q_max_mip = np.fmax(np.where(np.isfinite(q0), q0, 0.0), np.where(np.isfinite(q1), q1, 0.0)) / 100.0
            iq_arr = np.clip(np.searchsorted(q_edges, q_max_mip, side="right") - 1, 0, 5)

            m_sr_p = m_geom & is_w1
            m_b1_t0 = m_geom & is_w2_rf_2h & unpresc & (dt0 < -3.5) & (np.abs(dt1) <= 1.5)
            m_b1_t1 = m_geom & is_w2_rf_2h & unpresc & (dt1 < -3.5) & (np.abs(dt0) <= 1.5)
            if np.any(m_sr_p):
                d_wp_q += np.bincount(iq_arr[m_sr_p], weights=w[m_sr_p], minlength=6).astype(np.float64)
            if np.any(m_b1_t0):
                k0_q += np.bincount(iq_arr[m_b1_t0], minlength=6).astype(np.float64)
            if np.any(m_b1_t1):
                k1_q += np.bincount(iq_arr[m_b1_t1], minlength=6).astype(np.float64)

            is_1h0_p = down_val & vn0_val & np.isfinite(q0) & (q0 >= 30.0) & np.isfinite(dt0) & (np.abs(dt0) <= 1.5) & np.isfinite(q1) & (q1 < 30.0)
            is_1h1_p = down_val & vn1_val & np.isfinite(q1) & (q1 >= 30.0) & np.isfinite(dt1) & (np.abs(dt1) <= 1.5) & np.isfinite(q0) & (q0 < 30.0)
            if np.any(m_geom & is_1h0_p):
                n_sr_1h0 += float(np.sum(w[m_geom & is_1h0_p]))
            if np.any(m_geom & is_1h1_p):
                n_sr_1h1 += float(np.sum(w[m_geom & is_1h1_p]))
            if np.any(m_ul_geom & is_1h0_p):
                n_cr_1h0_acc += float(np.sum(w[m_ul_geom & is_1h0_p]))
            if np.any(m_ul_geom & is_1h1_p):
                n_cr_1h1_acc += float(np.sum(w[m_ul_geom & is_1h1_p]))
            n_tail0_1h += float(np.count_nonzero(m_geom & is_w2_rf_1h0 & unpresc))
            n_tail1_1h += float(np.count_nonzero(m_geom & is_w2_rf_1h1 & unpresc))

            m_b3_2h_nm = m_geom & is_w2_rf_2h & unpresc & (dt0 < -3.5) & (dt1 < -3.5)
            m_b3_2h_ul = (
                m_ul_geom & (w > 0.0) & down_val & vn0_val & vn1_val & (q0 >= 30.0) & (q1 >= 30.0)
                & np.isfinite(dt0) & np.isfinite(dt1) & (dt0 > 3.5) & (dt1 > 3.5)
                & (dt0 < 140.0) & (dt1 < 140.0) & in_rf_ok0 & in_rf_ok1
            )
            m_b3_2h_gm = (
                m_geom & is_w3 & (w > 0.0) & down_val & vn0_val & vn1_val & (q0 >= 30.0) & (q1 >= 30.0)
                & np.isfinite(dt0) & np.isfinite(dt1) & (dt0 > 3.5) & (dt1 > 3.5)
                & (dt0 < 140.0) & (dt1 < 140.0) & in_rf_ok0 & in_rf_ok1
            )
            m_b3_1h_ul = (
                m_ul_geom & (w > 0.0) & down_val
                & (
                    (vn0_val & (q0 >= 30.0) & np.isfinite(dt0) & (dt0 > 4.0) & (dt0 < 140.0) & in_rf_ok0 & np.isfinite(q1) & (q1 < 30.0))
                    | (vn1_val & (q1 >= 30.0) & np.isfinite(dt1) & (dt1 > 4.0) & (dt1 < 140.0) & in_rf_ok1 & np.isfinite(q0) & (q0 < 30.0))
                )
            )
            m_b3_1h_gm = (
                m_geom & is_w3 & (w > 0.0) & down_val
                & (
                    (vn0_val & (q0 >= 30.0) & np.isfinite(dt0) & (dt0 > 4.0) & (dt0 < 140.0) & in_rf_ok0 & np.isfinite(q1) & (q1 < 30.0))
                    | (vn1_val & (q1 >= 30.0) & np.isfinite(dt1) & (dt1 > 4.0) & (dt1 < 140.0) & in_rf_ok1 & np.isfinite(q0) & (q0 < 30.0))
                )
            )
            m_b3_2h_all = m_b3_2h_nm | m_b3_2h_ul | m_b3_2h_gm
            m_b3_1h_all = m_b3_1h_ul | m_b3_1h_gm
            if np.any(m_b3_2h_all):
                w2c = w[m_b3_2h_all]
                sw_b3_2h += float(np.sum(w2c))
                sw2_b3_2h += float(np.sum(w2c * w2c))
                maxw_b3_2h = max(maxw_b3_2h, float(np.max(w2c)))
            if np.any(m_b3_1h_all):
                w1c = w[m_b3_1h_all]
                sw_b3_1h += float(np.sum(w1c))
                sw2_b3_1h += float(np.sum(w1c * w1c))
                maxw_b3_1h = max(maxw_b3_1h, float(np.max(w1c)))

            m_den_nm = m_geom & is_w1
            m_den_ul = m_ul_geom & is_w1
            m_den_gm = m_geom & is_w3 & is_w1
            if np.any(m_den_nm):
                den_nm += float(np.sum(w[m_den_nm]))
            if np.any(m_den_ul):
                den_ul += float(np.sum(w[m_den_ul]))
            if np.any(m_den_gm):
                den_gm += float(np.sum(w[m_den_gm]))

        d_cr_q[:] = d_wp_q
        n_cr_1h0 = max(1.0, n_cr_1h0_acc)
        n_cr_1h1 = max(1.0, n_cr_1h1_acc)
        n_cr_b3_den = den_nm + den_ul + den_gm
        n_sr_den = float(np.sum(d_wp_q))
        transfer_b3_raw = max(1e-4, n_sr_den / max(n_cr_b3_den, 1.0)) if n_cr_b3_den > 0.0 else 1.0

        # Strictly independent per-channel Kish `w_eff_2h` & `w_eff_1h` (== 1.0 strictly when sw == 0!):
        #   - `b3_2hit`: `n_cr_obs = sw_2h / w_eff_2h`, `mu_g /= w_eff_2h`, `transfer_2h = T_raw * w_eff_2h` (UNCLIPPED!)
        #     AND exact B1_CR scaling (`n_sr_prompt *= w_eff_2h^2, n_cr_prompt *= w_eff_2h` leaves B1_SR bit-exact
        #     while dividing B1_CR_hat & B1_CR_err by `w_eff_2h`, preventing `w_eff`-fold B1_CR over-subtraction!)
        #   - `b3_1hit`: `n_cr_obs = sw_1h / w_eff_1h`, `mu_g /= w_eff_1h`, `transfer_1h = T_raw * w_eff_1h` (UNCLIPPED!)
        #     AND exact B2_CR scaling (`n_cr_1hit_prompt_{0,1} /= w_eff_1h` leaves B2_SR bit-exact while dividing B2_CR!)
        w_eff_2h = (sw2_b3_2h / max(sw_b3_2h, 1e-12)) if (sw_b3_2h > 0.0 and maxw_b3_2h > 1.5) else 1.0
        w_eff_1h = (sw2_b3_1h / max(sw_b3_1h, 1e-12)) if (sw_b3_1h > 0.0 and maxw_b3_1h > 1.5) else 1.0
        n_cr_obs_2h = sw_b3_2h / w_eff_2h
        n_cr_obs_1h = sw_b3_1h / w_eff_1h
        transfer_b3_2h = transfer_b3_raw * w_eff_2h
        transfer_b3_1h = transfer_b3_raw * w_eff_1h

        # Compute genuine GENIE CR expectation in CR-UltraLowPz(c) scaled per channel by 1/w_eff_{2h,1h}!
        g_v7 = self.soa.get("genie_v7")
        if g_v7 and len(g_v7.get("pz0_gev", ())) > 0:
            rule_ul_g = CutRule(**{**rule.__dict__, "pz_min_gev": 12.0})
            m_g_ul = eval_cut_rule_mask(g_v7, rule_ul_g, self.calib, apply_vn_quiet=False, allow_prd_legacy=allow_prd_legacy) & (np.asarray(g_v7["pz0_gev"], dtype=np.float64) <= pz_ultralow_cap)
            if np.any(m_g_ul):
                wg = _arr_f64(g_v7, ("weight",), 1.0, len(g_v7["pz0_gev"]))
                gq0 = np.asarray(g_v7["q0_raw"], dtype=np.float64)
                gq1 = np.asarray(g_v7["q1_raw"], dtype=np.float64)
                gdt0 = _arr_f64(g_v7, ("dt0",), np.nan, len(g_v7["pz0_gev"]))
                gdt1 = _arr_f64(g_v7, ("dt1",), np.nan, len(g_v7["pz0_gev"]))
                mg2 = m_g_ul & (gq0 >= 30.0) & (gq1 >= 30.0) & (gdt0 > 3.5) & (gdt1 > 3.5)
                mg1 = m_g_ul & (((gq0 >= 30.0) & (gdt0 > 4.0) & (gq1 < 30.0)) | ((gq1 >= 30.0) & (gdt1 > 4.0) & (gq0 < 30.0)))
                mu_cr_g_2h = (float(np.sum(wg[mg2])) if np.any(mg2) else 0.0) / w_eff_2h
                mu_cr_g_2h_sw2 = (float(np.sum(wg[mg2] ** 2)) if np.any(mg2) else 0.0) / (w_eff_2h ** 2)
                mu_cr_g_1h = (float(np.sum(wg[mg1])) if np.any(mg1) else 0.0) / w_eff_1h
                mu_cr_g_1h_sw2 = (float(np.sum(wg[mg1] ** 2)) if np.any(mg1) else 0.0) / (w_eff_1h ** 2)

        b5_meta = parse_v1_acc_b5_from_meta(
            self.soa.get("meta"), self.calib, q_min_pc=float(rule.q_vn_cut_pc)
        )
        n_sr_za_tot = max(0.0, s_za_val + float(b_geom_za_est) + float(b_nh_za_est))
        allow_zb = rule.timing_wp not in ("T0_quiet_only", "S0_only")
        allow_1h = rule.timing_wp in ("T1_timing_inclusive", "T1_full_zb")
        b1_strata_raw = build_pooled_b1_strata(d_wp_q, d_cr_q, k0_q, k1_q, eta_q) if allow_zb else []
        if w_eff_2h != 1.0 and b1_strata_raw:
            b1_strata = [
                tbl_frozen.B1StratumInput(
                    label=s.label,
                    n_sr_prompt=float(s.n_sr_prompt) * (w_eff_2h ** 2),
                    n_cr_prompt=float(s.n_cr_prompt) * w_eff_2h,
                    n_cr_tail0=float(s.n_cr_tail0),
                    n_cr_tail1=float(s.n_cr_tail1),
                    genie_cr_tail0=float(s.genie_cr_tail0),
                    genie_cr_tail0_sumw2=float(s.genie_cr_tail0_sumw2),
                    genie_cr_tail1=float(s.genie_cr_tail1),
                    genie_cr_tail1_sumw2=float(s.genie_cr_tail1_sumw2),
                )
                for s in b1_strata_raw
            ]
        else:
            b1_strata = b1_strata_raw

        return {
            "allow_2hit": allow_zb,
            "allow_1hit": allow_1h,
            "b1_strata": b1_strata,
            "b1_c_t0": 1.0,
            "b1_sigma_ln_c_t0": 0.15,
            "n_sr_1hit_prompt_0": n_sr_1h0,
            "n_sr_1hit_prompt_1": n_sr_1h1,
            "n_cr_1hit_prompt_0": n_cr_1h0 / w_eff_1h,
            "n_cr_1hit_prompt_1": n_cr_1h1 / w_eff_1h,
            "n_tail0_single": n_tail0_1h,
            "n_tail1_single": n_tail1_1h,
            # Matched high-pz prompt denominator for high-pz Neg-Mirror 1-hit tails (never UltraLowPz!)
            "n_tail_denom": max(1.0, n_sr_1h0 + n_sr_1h1),
            "n_cr_obs_2h": n_cr_obs_2h,
            "mu_cr_genie_2h": mu_cr_g_2h,
            "mu_cr_genie_2h_sumw2": mu_cr_g_2h_sw2,
            "n_cr_obs_1h": n_cr_obs_1h,
            "mu_cr_genie_1h": mu_cr_g_1h,
            "mu_cr_genie_1h_sumw2": mu_cr_g_1h_sw2,
            "transfer_sr_cr": transfer_b3_2h,
            "transfer_sr_cr_2h": transfer_b3_2h,
            "transfer_sr_cr_1h": transfer_b3_1h,
            "sigma_ln_transfer": 0.20,
            "n_edge_obs": 0.0,
            "mu_edge_genie": 0.0,
            "mu_edge_genie_sumw2": 0.0,
            "n_edge_denom": 2500.0,
            "grazing_sr_za_bound": 0.0,
            "n_sr_za_obs": n_sr_za_tot,
            "mu_sr_za_genie": max(0.0, s_za_val),
            "mu_sr_za_genie_sumw2": max(0.0, s_za_val * 0.05),
            "n_acc_hits_beam1": b5_meta["hits_b1"],
            "n_acc_denom_beam1": b5_meta["denom_b1"],
            "n_acc_hits_emp_unp": b5_meta["hits_eu"],
            "n_acc_denom_emp_unp": b5_meta["denom_eu"],
            "n_nc_direct_sr_zb": 0.0,
            "pz_ultralow_cap_gev": pz_ultralow_cap,
        }

    def evaluate_b_acc_timing(
        self,
        rule: CutRule,
        *,
        s_za_est: float | None = None,
        b_geom_za_est: float = 0.0,
        b_nh_za_est: float = 0.0,
        verify_frozen: bool = False,
        allow_prd_legacy: bool = False,
    ) -> tuple[BkgComponentResult, float | None]:
        kw = self.build_timing_likelihood_kwargs(
            rule, s_za_est=s_za_est, b_geom_za_est=b_geom_za_est,
            b_nh_za_est=b_nh_za_est, allow_prd_legacy=allow_prd_legacy,
        )
        pz_cap = float(kw.pop("pz_ultralow_cap_gev"))
        if not kw["allow_2hit"] and not kw["allow_1hit"]:
            z = np.zeros(N_ANALYSIS_BINS, dtype=np.float64)
            return (
                BkgComponentResult(
                    name="B_acc_timing",
                    yield_30=z, var_stat_30=z, var_mc_30=z, var_syst_30=z,
                    total_yield=0.0, ul90=0.0, ul95=0.0, kish_neff=0.0,
                    cr_counts={"timing_wp": rule.timing_wp, "pz_ultralow_cap_gev": pz_cap},
                    anchor_mode="t0_quiet_only_zero_zb",
                ),
                0.0 if verify_frozen else None,
            )

        j_inp = build_joint_bkg_input_from_kwargs(kw)

        def _run_fast() -> dict[str, Any]:
            return tbl_fast.evaluate_joint_background_batch_fast(
                [j_inp],
                run_zero_genie=True,
                backend=self.likelihood_backend,
                device=self.likelihood_device,
            )[0]

        try:
            raw_res = _run_fast()
        finally:
            if self.likelihood_backend == "cupy":
                _release_gpu_pools()

        max_rel_diff: float | None = None
        if verify_frozen:
            ref_res = tbl_frozen.evaluate_joint_background(j_inp, run_zero_genie=True)
            mrd = 0.0
            for ck in ("B_tot_central", "B_tot_UL90", "B_tot_UL95", "B_tot_zero_genie_UL90"):
                rv = float(ref_res[ck])
                mrd = max(mrd, abs(float(raw_res[ck]) - rv) / max(1.0, abs(rv)))
            if mrd >= 1e-6:
                raise RuntimeError(f"FROZEN LIKELIHOOD PARITY FAILED ({rule.rule_id}): max_rel_diff={mrd:.3e} >= 1e-6!")
            max_rel_diff = mrd

        comps = extract_timing_components(raw_res)
        b_cent = float(raw_res["B_tot_central"])
        b_ul90 = float(raw_res["B_tot_UL90"])
        b_ul95 = float(raw_res["B_tot_UL95"])
        b_err = float(raw_res["B_tot_err_sym"])
        y30 = np.full(N_ANALYSIS_BINS, b_cent / float(N_ANALYSIS_BINS), dtype=np.float64)
        v_stat_30 = np.full(N_ANALYSIS_BINS, (b_err ** 2) / float(N_ANALYSIS_BINS), dtype=np.float64)

        return (
            BkgComponentResult(
                name="B_acc_timing",
                yield_30=y30,
                var_stat_30=v_stat_30,
                var_mc_30=np.zeros(N_ANALYSIS_BINS, dtype=np.float64),
                var_syst_30=(0.15 * y30) ** 2,
                total_yield=b_cent,
                ul90=b_ul90,
                ul95=b_ul95,
                kish_neff=float(len(kw["b1_strata"])),
                cr_counts={
                    "components": comps,
                    "backend": self.likelihood_backend,
                    "pz_ultralow_cap_gev": pz_cap,
                    "n_sr_za_tot_b5": kw["n_sr_za_obs"],
                },
                anchor_mode=f"multicr_no_crgeomfar_{self.likelihood_backend}",
            ),
            max_rel_diff,
        )

    # ---- Class 9: B_fake_sec (Backward TOF splash + ATLAS Generalized Matrix Method) ----
    def evaluate_b_fake_sec(
        self,
        rule: CutRule,
        *,
        allow_prd_legacy: bool = False,
        n_cand_sr: float | None = None,
    ) -> BkgComponentResult:
        """
        Backward splash (-20 ns TOF sideband: dt_TOF in (-28, -12) ns) + ATLAS Generalized
        Matrix Method (arXiv:2211.16178) on loose/tight track quality at IDENTICAL `pz_min_gev`
        and spatial proximity (no `REG_CR_HALO_VN`), using raw-PHYS (`source_id in {1, 2}`)
        3-theta-bin GMM when present and normalizing to quiet-VetoNu SR candidates (`n_cand_sr`)!
        """
        Stage227AtlasBlindingGuard.assert_zero_reduced_charge(
            charge_mode=rule.charge_mode, allow_prd_legacy=allow_prd_legacy, label="evaluate_b_fake_sec"
        )
        ev = self._data_pool
        if not ev or len(ev.get("pz0_gev", ())) == 0:
            z = np.zeros(N_ANALYSIS_BINS, dtype=np.float64)
            return BkgComponentResult("B_fake_sec", z, z, z, z, 0.0, 0.0, 0.0, 0.0, {"mode": "empty"}, "empty")

        n_cand_eff = (
            max(1.0, float(n_cand_sr))
            if (n_cand_sr is not None and math.isfinite(float(n_cand_sr)))
            else max(1.0, self._estimate_signal_za(rule, allow_prd_legacy=allow_prd_legacy))
        )

        # Accumulate 3-theta-bin `[0, 25, 45, inf)` GMM both on raw-PHYS (`source_id in {1, 2}`) and all-stream fallback
        th_edges = (0.0, 25.0, 45.0, 1.0e9)
        n_l_phys = np.zeros(3, dtype=np.float64)
        n_t_phys = np.zeros(3, dtype=np.float64)
        nw1_l_phys = np.zeros(3, dtype=np.float64)
        nw1_t_phys = np.zeros(3, dtype=np.float64)
        nf_l_phys = 0.0
        nf_t_phys = 0.0
        has_raw_phys_cr = False

        n_l_all = np.zeros(3, dtype=np.float64)
        n_t_all = np.zeros(3, dtype=np.float64)
        nw1_l_all = np.zeros(3, dtype=np.float64)
        nw1_t_all = np.zeros(3, dtype=np.float64)
        nf_l_all = 0.0
        nf_t_all = 0.0

        n_bck_raw = 0
        n_bck_w = 0.0
        n_bck_sw2 = 0.0
        n_bck_maxw = 0.0
        rmax_cr_cap = min(165.0, float(rule.r_max_mm) + 40.0)
        rift_cr_cap = min(165.0, float(rule.r_ift_mm) + 40.0)
        pz_min_f = float(rule.pz_min_gev)

        fake_sub = (
            self._get_fake_cr_subpool()
            if (pz_min_f >= 25.0 and self._can_use_subpool_caches())
            else None
        )
        if fake_sub is not None:
            chunk_iter_fake: Any = [fake_sub] if (fake_sub[0] and len(fake_sub[0].get("pz0_gev", ())) > 0) else []
        else:
            chunk_iter_fake = self._iter_data_pool_chunks()

        for ev_c, mask_nv5 in chunk_iter_fake:
            n = len(ev_c["pz0_gev"])
            w = _arr_f64(ev_c, ("weight",), 1.0, n)
            w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
            dt_tof = _arr_f64(ev_c, ("dt_tof_ps_v2",), np.nan, n)
            reg = _arr_i32(ev_c, ("region_s227", "region"), REG_NONE, n)
            flags = _arr_u32(ev_c, ("flags_s227", "flags"), 0, n)
            dist_coll = _arr_i32(ev_c, ("dist_coll",), 0, n)
            valid_bcid = np.abs(dist_coll) < 3564
            is_coll = (dist_coll == 0) & valid_bcid & ((flags & FLAG_IS_MC) == 0) & ((flags & FLAG_DEAD_VN_HV) == 0) & mask_nv5
            is_w1 = (flags & FLAG_IS_W1_PROMPT2H) != 0

            pz0 = np.asarray(ev_c["pz0_gev"], dtype=np.float64)
            r_max = np.asarray(ev_c["r_max"], dtype=np.float64)
            r_ift = np.asarray(ev_c["r_ift"], dtype=np.float64)
            th = _arr_f64(ev_c, ("theta_mrad",), 0.0, n)

            is_unblind_cr = (
                is_coll
                & ((flags & FLAG_IS_W3_VETOGM_PROMPT) == 0)
                & np.isfinite(pz0) & (pz0 >= pz_min_f)
                & np.isfinite(r_max) & (r_max < rmax_cr_cap)
                & np.isfinite(r_ift) & (r_ift < rift_cr_cap)
                & (
                    (reg == REG_CR_EDGE_VN)
                    | (reg == REG_VR_OUTER_ATLAS)
                    | ((reg == REG_CR_ULTRALOWPZ) & (pz_min_f <= 40.0))
                )
            )
            if not np.any(is_unblind_cr):
                continue

            vq = eval_vetonu_quiet_mask(ev_c, rule, allow_prd_legacy=allow_prd_legacy)
            nl = _arr_i32(ev_c, ("n_layers",), 9, n)
            ndof = _arr_f64(ev_c, ("ndof",), 12.0, n)
            chi2 = _arr_f64(ev_c, ("chi2_ndf",), 1.5, n)
            v20 = _arr_f64(ev_c, ("v20_q",), 100.0, n)
            v21 = _arr_f64(ev_c, ("v21_q",), 100.0, n)
            tim = _arr_f64(ev_c, ("tim_q_match",), 100.0, n)
            ps0 = _arr_f64(ev_c, ("ps0_q_maxraw", "ps0_q"), 10.0, n)
            ps1 = _arr_f64(ev_c, ("ps1_q_maxraw", "ps1_q"), 10.0, n)
            pass_scint = (v20 > 40.0) & (v21 > 40.0) & (tim > 20.0) & (ps0 > 2.5) & (ps1 > 2.5)

            scint_req = pass_scint if rule.require_down_scint else np.ones(n, dtype=bool)
            pass_tight_q = (
                (nl >= int(rule.n_layers_min))
                & np.isfinite(ndof) & (ndof >= float(rule.ndof_min))
                & np.isfinite(chi2) & (chi2 < float(rule.chi2_ndf_max))
                & scint_req
            )
            pass_loose_q = (
                (nl >= max(5, int(rule.n_layers_min) - 1))
                & np.isfinite(ndof) & (ndof >= max(6.0, float(rule.ndof_min) - 3.0))
                & np.isfinite(chi2) & (chi2 < float(rule.chi2_ndf_max) + 5.0)
                & scint_req
            )
            m_cr_loose = is_unblind_cr & vq & pass_loose_q
            m_cr_tight = is_unblind_cr & vq & pass_tight_q
            m_w1_cr_l = is_unblind_cr & is_w1 & pass_loose_q
            m_w1_cr_t = is_unblind_cr & is_w1 & pass_tight_q

            m_bck_sb = m_cr_tight & np.isfinite(dt_tof) & (dt_tof < -12.0) & (dt_tof > -28.0) & (w > 0.0)
            if np.any(m_bck_sb):
                wb = w[m_bck_sb]
                n_bck_raw += int(wb.size)
                n_bck_w += float(np.sum(wb))
                n_bck_sw2 += float(np.sum(wb * wb))
                n_bck_maxw = max(n_bck_maxw, float(np.max(wb)))

            m_fake_side_l = (
                is_unblind_cr & vq & (~pass_scint)
                & (nl >= max(5, int(rule.n_layers_min) - 1))
                & np.isfinite(ndof) & (ndof >= max(6.0, float(rule.ndof_min) - 3.0))
                & np.isfinite(chi2) & (chi2 < float(rule.chi2_ndf_max) + 5.0)
            )
            m_fake_side_t = m_fake_side_l & (nl >= int(rule.n_layers_min)) & (ndof >= float(rule.ndof_min)) & (chi2 < float(rule.chi2_ndf_max))

            if np.any(m_fake_side_l):
                nf_l_all += float(np.sum(w[m_fake_side_l]))
            if np.any(m_fake_side_t):
                nf_t_all += float(np.sum(w[m_fake_side_t]))

            if "source_id" in ev_c:
                sid_c = np.asarray(ev_c["source_id"], dtype=np.int32)
                is_raw_phys = (sid_c == 2) & (reg == REG_VR_OUTER_ATLAS) & (~compute_in_vault_covered_mask(ev_c))
                if np.any(is_unblind_cr & is_raw_phys):
                    has_raw_phys_cr = True
            else:
                is_raw_phys = np.zeros(n, dtype=bool)

            if has_raw_phys_cr and np.any(is_raw_phys):
                if np.any(m_fake_side_l & is_raw_phys):
                    nf_l_phys += float(np.sum(w[m_fake_side_l & is_raw_phys]))
                if np.any(m_fake_side_t & is_raw_phys):
                    nf_t_phys += float(np.sum(w[m_fake_side_t & is_raw_phys]))

            for ib in range(3):
                m_th = np.isfinite(th) & (th >= th_edges[ib]) & (th < th_edges[ib + 1])
                if not np.any(is_unblind_cr & m_th):
                    continue
                if np.any(m_cr_loose & m_th):
                    n_l_all[ib] += float(np.sum(w[m_cr_loose & m_th]))
                if np.any(m_cr_tight & m_th):
                    n_t_all[ib] += float(np.sum(w[m_cr_tight & m_th]))
                if np.any(m_w1_cr_l & m_th):
                    nw1_l_all[ib] += float(np.sum(w[m_w1_cr_l & m_th]))
                if np.any(m_w1_cr_t & m_th):
                    nw1_t_all[ib] += float(np.sum(w[m_w1_cr_t & m_th]))
                if has_raw_phys_cr and np.any(is_raw_phys & m_th):
                    m_rp_th = is_raw_phys & m_th
                    if np.any(m_cr_loose & m_rp_th):
                        n_l_phys[ib] += float(np.sum(w[m_cr_loose & m_rp_th]))
                    if np.any(m_cr_tight & m_rp_th):
                        n_t_phys[ib] += float(np.sum(w[m_cr_tight & m_rp_th]))
                    if np.any(m_w1_cr_l & m_rp_th):
                        nw1_l_phys[ib] += float(np.sum(w[m_w1_cr_l & m_rp_th]))
                    if np.any(m_w1_cr_t & m_rp_th):
                        nw1_t_phys[ib] += float(np.sum(w[m_w1_cr_t & m_rp_th]))

        use_phys = bool(has_raw_phys_cr and float(np.sum(n_l_phys)) > 0.0 and float(np.sum(nw1_l_phys)) > 0.0)
        n_l_vec = n_l_phys if use_phys else n_l_all
        n_t_vec = n_t_phys if use_phys else n_t_all
        nw1_l_vec = nw1_l_phys if use_phys else nw1_l_all
        nw1_t_vec = nw1_t_phys if use_phys else nw1_t_all
        nf_l = nf_l_phys if use_phys else nf_l_all
        nf_t = nf_t_phys if use_phys else nf_t_all

        n_l_tot = float(np.sum(n_l_vec))
        n_t_gmm = float(np.sum(n_t_vec))
        n_t_all_tot = float(np.sum(n_t_all))
        nw1_l_tot = float(np.sum(nw1_l_vec))
        nw1_t_tot = float(np.sum(nw1_t_vec))

        r_eff = float(np.clip(nw1_t_tot / nw1_l_tot, 0.05, 0.999)) if nw1_l_tot > 20.0 else 0.985
        f_eff = float(np.clip(nf_t / nf_l, 0.001, max(0.002, r_eff - 0.05))) if nf_l >= 10.0 else 0.080

        # Unbiased 3-theta-bin signed ATLAS GMM (eliminates theta-distribution Simpson's paradox & clamping bias!)
        if nw1_l_tot <= 20.0 or nf_l < 10.0 or r_eff <= f_eff + 0.05:
            n_fake_t_cr = 0.0
        else:
            n_fake_signed = 0.0
            n_valid_th_bins = 0
            for ib in range(3):
                if nw1_l_vec[ib] > 20.0 and n_l_vec[ib] > 0.0:
                    r_b = float(np.clip(nw1_t_vec[ib] / nw1_l_vec[ib], 0.05, 0.999))
                    if r_b > f_eff + 0.05:
                        n_fake_signed += f_eff * (r_b * float(n_l_vec[ib]) - float(n_t_vec[ib])) / max(r_b - f_eff, 1e-6)
                        n_valid_th_bins += 1
            if n_valid_th_bins > 0:
                n_fake_t_cr = max(0.0, n_fake_signed)
            else:
                n_fake_t_cr = max(0.0, f_eff * (r_eff * n_l_tot - n_t_gmm) / max(r_eff - f_eff, 1e-6))

        # Quiet-VetoNu candidate normalization for BOTH backward-TOF splash & GMM fakes
        cand_scale_all = n_cand_eff / max(n_t_all_tot, 1.0)
        b_splash = n_bck_w * cand_scale_all
        if n_bck_raw == 0:
            bck_ul90 = garwood_ul(0.0, cl=0.90) * cand_scale_all
            bck_ul95 = garwood_ul(0.0, cl=0.95) * cand_scale_all
        elif n_bck_maxw <= 1.5:
            bck_ul90 = garwood_ul(float(n_bck_raw), cl=0.90) * cand_scale_all
            bck_ul95 = garwood_ul(float(n_bck_raw), cl=0.95) * cand_scale_all
        else:
            w_eff_bck = n_bck_sw2 / max(n_bck_w, 1e-12)
            k_eff_bck = n_bck_w / max(w_eff_bck, 1e-12)
            bck_ul90 = (w_eff_bck * garwood_ul(k_eff_bck, cl=0.90)) * cand_scale_all
            bck_ul95 = (w_eff_bck * garwood_ul(k_eff_bck, cl=0.95)) * cand_scale_all

        f_fake_tight = n_fake_t_cr / max(n_t_gmm, 1.0)
        b_comb = f_fake_tight * n_cand_eff

        tot_y = b_splash + b_comb
        ul90 = max(tot_y, bck_ul90 + b_comb * 1.5)
        ul95 = max(tot_y, bck_ul95 + b_comb * 1.8)
        y30 = np.full(N_ANALYSIS_BINS, tot_y / float(N_ANALYSIS_BINS), dtype=np.float64)
        v_syst_30 = (0.50 * y30) ** 2

        return BkgComponentResult(
            name="B_fake_sec",
            yield_30=y30,
            var_stat_30=np.full(N_ANALYSIS_BINS, (max(ul90 - tot_y, 0.0) / Z_ONE_SIDED_90) ** 2 / N_ANALYSIS_BINS, dtype=np.float64),
            var_mc_30=np.zeros(N_ANALYSIS_BINS, dtype=np.float64),
            var_syst_30=v_syst_30,
            total_yield=tot_y,
            ul90=ul90,
            ul95=ul95,
            kish_neff=float(n_bck_raw),
            cr_counts={
                "n_bck_tof_raw": n_bck_raw,
                "n_bck_tof_w": n_bck_w,
                "n_loose_cr": n_l_tot,
                "n_tight_cr": n_t_gmm,
                "n_tight_cr_all": n_t_all_tot,
                "r_eff_measured": r_eff,
                "f_eff_measured": f_eff,
                "f_fake_tight": f_fake_tight,
                "n_cand_sr": n_cand_eff,
                "used_raw_phys_gmm": use_phys,
                "b_splash": b_splash,
                "b_comb_gmm": b_comb,
            },
            anchor_mode="tof_sideband+atlas_gmm_3thbin_vq_norm",
        )

    # ---- Master Unified Evaluation Across All 9 Background Classes ----
    def evaluate_all(
        self,
        rule: CutRule,
        *,
        verify_frozen: bool = False,
        allow_prd_legacy: bool = False,
        s_za_est: float | None = None,
    ) -> UnifiedBkgResult:
        Stage227AtlasBlindingGuard.assert_zero_reduced_charge(
            charge_mode=rule.charge_mode, allow_prd_legacy=allow_prd_legacy, label=f"evaluate_all:{rule.rule_id}"
        )
        c_geom = self.mfmc_engine.evaluate(rule, allow_prd_legacy=allow_prd_legacy)
        c_ineff = self.evaluate_b_ineff(rule, allow_prd_legacy=allow_prd_legacy)
        c_nh = self.evaluate_b_nh(rule, allow_prd_legacy=allow_prd_legacy)
        c_nu_nf, c_nu_ot = self.evaluate_b_nu_nf_and_ot(rule, allow_prd_legacy=allow_prd_legacy)
        c_cosmic, c_beamgas = self.evaluate_b_cosmic_and_beamgas(rule, allow_prd_legacy=allow_prd_legacy)
        s_sr_est = float(s_za_est) if s_za_est is not None else self._estimate_signal_za(rule, allow_prd_legacy=allow_prd_legacy)
        c_acc, mrd = self.evaluate_b_acc_timing(
            rule,
            s_za_est=s_sr_est,
            b_geom_za_est=c_geom.total_yield,
            b_nh_za_est=c_nh.total_yield,
            verify_frozen=verify_frozen,
            allow_prd_legacy=allow_prd_legacy,
        )
        n_cand_sr_val = max(
            1.0,
            s_sr_est + c_nu_nf.total_yield + c_nu_ot.total_yield + c_geom.total_yield + c_nh.total_yield,
        )
        c_fake = self.evaluate_b_fake_sec(rule, allow_prd_legacy=allow_prd_legacy, n_cand_sr=n_cand_sr_val)

        components = {
            "B_geom": c_geom,
            "B_ineff": c_ineff,
            "B_nh": c_nh,
            "B_nu_nf": c_nu_nf,
            "B_nu_ot": c_nu_ot,
            "B_cosmic": c_cosmic,
            "B_beamgas_noncoll": c_beamgas,
            "B_acc_timing": c_acc,
            "B_fake_sec": c_fake,
        }

        def _include_in_nonnu_ul(comp: BkgComponentResult) -> bool:
            if (
                comp.cr_counts.get("tau_type") == "triggered_event_count_ratio_not_bcid_livetime"
                and float(comp.total_yield) == 0.0
            ):
                return False
            return True

        b_tot_nonnu = sum(float(components[k].total_yield) for k in NON_NU_BKG_NAMES)
        du90_nonnu = math.sqrt(
            sum(
                max(0.0, float(components[k].ul90) - float(components[k].total_yield)) ** 2
                for k in NON_NU_BKG_NAMES
                if _include_in_nonnu_ul(components[k])
            )
        )
        du95_nonnu = math.sqrt(
            sum(
                max(0.0, float(components[k].ul95) - float(components[k].total_yield)) ** 2
                for k in NON_NU_BKG_NAMES
                if _include_in_nonnu_ul(components[k])
            )
        )
        du90_incl_proxy = math.sqrt(
            sum(max(0.0, float(components[k].ul90) - float(components[k].total_yield)) ** 2 for k in NON_NU_BKG_NAMES)
        )
        components["B_beamgas_noncoll"].cr_counts["ul90_nonnu_incl_trig_proxy"] = float(b_tot_nonnu + du90_incl_proxy)
        b_tot_nu = sum(float(components[k].total_yield) for k in NU_BKG_NAMES)
        b_tot_all = b_tot_nonnu + b_tot_nu

        return UnifiedBkgResult(
            rule=rule,
            components=components,
            b_tot_nonnu=b_tot_nonnu,
            ul90_nonnu=b_tot_nonnu + du90_nonnu,
            ul95_nonnu=b_tot_nonnu + du95_nonnu,
            b_tot_nu=b_tot_nu,
            b_tot_all=b_tot_all,
            frozen_parity_max_rel_diff=mrd,
        )

    # Alias requested in Cross-WP Addendum #963
    evaluate_rule = evaluate_all


# ---------------------------------------------------------------------------
# 9. PRD-2 / INT-6 Baseline Reproduction & Ben GeoBkgSim Method A Reproducer
# ---------------------------------------------------------------------------

def make_prd_wp0_rule(*, charge_mode: Literal["q_raw", "q_red_prd"] = "q_red_prd") -> CutRule:
    return CutRule(
        rule_id=f"WP0_PRD_{charge_mode}",
        coord_mode="circle",
        r_max_mm=95.0,
        r_ift_mm=95.0,
        r_vn_mm=120.0,
        theta_mrad=25.0,
        pz_min_gev=100.0,
        charge_mode=charge_mode,
        q_vn_cut_pc=30.0,
        timing_wp="T0_quiet_only",
        use_vetogm_veto=False,
        use_calo_mip=False,
        tracking_mode="3st",
        layout_mode="era_split",
    )


def _ben_slab_scatter_prob(
    pz_gev: float,
    theta_rad: float,
    theta_cut_rad: float,
    *,
    x_over_x0: float,
    buggy_bin0_rounding: bool,
    include_azimuthal_solid_angle: bool,
    n_quad: int = 200,
) -> float:
    """
    1D tungsten-slab polar scattering kernel P_slab(Delta_theta -> theta < theta_cut | pz):
      - `buggy_bin0_rounding=True`: reproduces Ben's GeoBkgSim `bh.loc(theta-theta_cut):bh.loc(theta-theta_cut+0.05)`
        1-mrad half-open slice rounding (resolving `[theta_cut, theta_cut+1 mrad)` to bin 0 `[0, 1) mrad`).
      - `include_azimuthal_solid_angle=True`: multiplies by exact 2D azimuthal acceptance arc
        `(1/pi) * arccos((theta^2 + dth^2 - theta_cut^2) / (2 * theta * dth))`.
    """
    p = max(float(pz_gev), 5.0)
    log_term = max(0.25, 1.0 + 0.038 * math.log(max(float(x_over_x0), 1e-6)))
    theta0 = (0.0136 / p) * math.sqrt(max(float(x_over_x0), 1e-6)) * log_term
    s2 = max(theta0 * theta0, 1e-18)

    dth_lo = max(0.0, float(theta_rad) - float(theta_cut_rad))
    dth_hi = min(0.10, float(theta_rad) + float(theta_cut_rad))

    if buggy_bin0_rounding:
        # Exact boost-histogram half-open slice `[bh.loc(dth_lo) : bh.loc(dth_lo + 2*theta_cut)]`
        b_lo = int(math.floor(dth_lo / 0.001))
        b_hi = int(math.floor(min(0.10, dth_lo + 2.0 * float(theta_cut_rad)) / 0.001))
        dth_lo_eff = max(0.0, b_lo * 0.001)
        dth_hi_eff = max(dth_lo_eff + 0.001, b_hi * 0.001)
    else:
        dth_lo_eff = dth_lo
        dth_hi_eff = dth_hi

    if dth_hi_eff <= dth_lo_eff:
        return 0.0

    u_edges = np.linspace(0.0, 1.0, int(n_quad) + 1, dtype=np.float64)
    u_mids = 0.5 * (u_edges[:-1] + u_edges[1:])
    du = u_edges[1] - u_edges[0]
    span = dth_hi_eff - dth_lo_eff
    mids = dth_lo_eff + span * (u_mids * u_mids)
    jac_dr = 2.0 * span * u_mids * du

    f_core = (mids / s2) * np.exp(-0.5 * (mids * mids) / s2)
    r_t = 2.5 * theta0
    f_tail = np.where(mids >= r_t, 2.0 * (r_t * r_t) / np.maximum(mids ** 3, 1e-18), 0.0)
    pdf = 0.98 * f_core + 0.02 * f_tail

    if include_azimuthal_solid_angle:
        num = (theta_rad * theta_rad) + (mids * mids) - (theta_cut_rad * theta_cut_rad)
        den = np.maximum(2.0 * theta_rad * mids, 1e-15)
        cos_phi = np.clip(num / den, -1.0, 1.0)
        pdf = pdf * (np.arccos(cos_phi) / math.pi)

    return float(np.clip(float(np.sum(pdf * jac_dr)), 0.0, 1.0))


def _fit_ben_cr2_poisson_nll(
    n_data: np.ndarray,
    n_genie: np.ndarray,
    t_geom: np.ndarray,
) -> dict[str, float]:
    d = np.maximum(np.asarray(n_data, dtype=np.float64), 0.0)
    g = np.maximum(np.asarray(n_genie, dtype=np.float64), 0.0)
    t = np.maximum(np.asarray(t_geom, dtype=np.float64), 0.0)
    n_bins = int(len(d))
    ndof = max(1, n_bins - 2)

    if float(np.sum(t)) <= 1e-30:
        mu_s = float(np.sum(d) / max(float(np.sum(g)), 1e-12)) if float(np.sum(g)) > 0.0 else 0.0
        mu_b = 0.0
    else:
        mu_s = 1.0 if float(np.sum(g)) > 0.0 else 0.0
        mu_b = max(1.0, float(np.sum(d)) - mu_s * float(np.sum(g))) / max(float(np.sum(t)), 1e-12)
        sg = float(np.sum(g))
        st = float(np.sum(t))
        for _ in range(300):
            mod = np.maximum(mu_s * g + mu_b * t, 1e-15)
            ratio = d / mod
            if sg > 1e-15:
                mu_s = max(0.0, mu_s * float(np.dot(g, ratio)) / sg)
            if st > 1e-15:
                mu_b = max(0.0, mu_b * float(np.dot(t, ratio)) / st)

    mod = np.maximum(mu_s * g + mu_b * t, 1e-15)
    inv_m = np.where(d > 0.0, d / (mod * mod), 0.0)
    f_ss = float(np.dot(g * g, inv_m))
    f_tt = float(np.dot(t * t, inv_m))
    f_st = float(np.dot(g * t, inv_m))
    det = f_ss * f_tt - f_st * f_st
    if det > 1e-18:
        mu_s_err = math.sqrt(max(0.0, f_tt / det))
        mu_b_err = math.sqrt(max(0.0, f_ss / det))
    else:
        mu_s_err = math.sqrt(1.0 / max(f_ss, 1e-12)) if f_ss > 0.0 else 0.0
        mu_b_err = math.sqrt(1.0 / max(f_tt, 1e-12)) if f_tt > 0.0 else 0.0

    pos = d > 0.0
    dev_pos = 2.0 * float(np.sum(mod[pos] - d[pos] + d[pos] * np.log(d[pos] / mod[pos]))) if np.any(pos) else 0.0
    dev_zero = 2.0 * float(np.sum(mod[~pos])) if np.any(~pos) else 0.0
    return {
        "mu_s": float(mu_s),
        "mu_s_err": float(mu_s_err),
        "mu_b": float(mu_b),
        "mu_b_err": float(mu_b_err),
        "chi2_bc_full": float(dev_pos + dev_zero),
        "chi2_bc_full_per_ndof": float((dev_pos + dev_zero) / ndof),
        "chi2_ben_dropped": float(dev_pos),
        "chi2_ben_dropped_per_ndof": float(dev_pos / ndof),
        "ndof": float(ndof),
    }


def eval_ben_method_a_baseline(
    engine: UnifiedBkgEngine,
    *,
    rule: CutRule | None = None,
    allow_prd_legacy: bool = True,
) -> dict[str, Any]:
    """
    Apples-to-apples reproducer of Ben Wilson's `GeoBkgSim` Method A (`s227_geobkgsim_facts.md`),
    filtering colliding 2022-2024 Data (with full track + downstream-scint quality and zero
    Vault-masked L2-L4 rows!) and splitting properly by `(2022-23, 2024) x (q>0, q<0)` so
    Ben's outdated `57.33/66.25` lumi scale applies strictly to `2022-23` (NOT `2024`!).
    """
    r_use = make_prd_wp0_rule(charge_mode="q_red_prd") if rule is None else rule
    theta_cut_mrad = float(r_use.theta_mrad)
    theta_cut_rad = theta_cut_mrad * 1.0e-3
    r_vn_cut = float(r_use.r_vn_mm) if r_use.coord_mode == "circle" else 120.0
    r_max_cut = float(r_use.r_max_mm)
    r_ift_cut = float(r_use.r_ift_mm) if r_use.coord_mode == "circle" else 95.0
    pz_cut = float(r_use.pz_min_gev)

    pz_edges = np.arange(10.0, 610.0, 10.0, dtype=np.float64)
    pz_centers = 0.5 * (pz_edges[:-1] + pz_edges[1:])
    th_edges_mrad = np.arange(0.0, 101.0, 1.0, dtype=np.float64)
    th_centers_rad = 0.5 * (th_edges_mrad[:-1] + th_edges_mrad[1:]) * 1.0e-3
    cr2_idx = (pz_centers >= 10.0) & (pz_centers < min(100.0, pz_cut))
    sr_idx = (pz_centers >= pz_cut) & (pz_centers < 600.0)
    th_side_mask = th_centers_rad > theta_cut_rad
    j_indices = np.flatnonzero(th_side_mask)

    def _base_sel(ev: Mapping[str, np.ndarray], *, is_genie: bool) -> np.ndarray:
        n = len(ev["pz0_gev"])
        q0 = np.asarray(ev["q0_raw"], dtype=np.float64)
        q1 = np.asarray(ev["q1_raw"], dtype=np.float64)
        rm = np.asarray(ev["r_max"], dtype=np.float64)
        ri = np.asarray(ev["r_ift"], dtype=np.float64)
        nl = _arr_i32(ev, ("n_layers",), 9, n)
        ndof = _arr_f64(ev, ("ndof",), 12.0, n)
        chi2 = _arr_f64(ev, ("chi2_ndf",), 1.5, n)
        v20 = _arr_f64(ev, ("v20_q",), 100.0, n)
        v21 = _arr_f64(ev, ("v21_q",), 100.0, n)
        tim = _arr_f64(ev, ("tim_q_match",), 100.0, n)
        ps0 = _arr_f64(ev, ("ps0_q",), 10.0, n)
        ps1 = _arr_f64(ev, ("ps1_q",), 10.0, n)
        m = (
            np.isfinite(q0) & (q0 < 40.0) & np.isfinite(q1) & (q1 < 40.0)
            & (rm < r_max_cut) & (ri < r_ift_cut)
            & (nl >= 7) & (ndof >= 9.0) & (chi2 < 15.0)
            & (v20 > 40.0) & (v21 > 40.0) & (tim > 20.0) & (ps0 > 2.5) & (ps1 > 2.5)
        )
        if not is_genie:
            dist_c = _arr_i32(ev, ("dist_coll",), 0, n)
            m &= (dist_c == 0)
        return m

    def _has_any_period(ev_p: Mapping[str, np.ndarray] | None, target_pers: tuple[int, ...]) -> bool:
        if not ev_p or "period_id" not in ev_p:
            return False
        p_col = ev_p["period_id"]
        nt = int(len(p_col))
        for lo in range(0, nt, _STREAM_CHUNK_ROWS):
            if np.any(np.isin(np.asarray(p_col[lo : min(nt, lo + _STREAM_CHUNK_ROWS)], dtype=np.int32), target_pers)):
                return True
        return False

    has_2224_d = _has_any_period(engine._data_pool, PERIODS_2022_2024)
    has_2224_g = _has_any_period(engine.soa.get("genie_v7"), PERIODS_2022_2024)

    def _run_channel(era_periods: tuple[int, ...] | None, q_sign: int | None, ben_lumi_factor: float) -> dict[str, Any]:
        h_cr1_d = np.zeros((len(pz_centers), len(th_centers_rad)), dtype=np.float64)
        h_cr1_g = np.zeros_like(h_cr1_d)
        n_cr2_d = np.zeros(int(np.count_nonzero(cr2_idx)), dtype=np.float64)
        n_cr2_g = np.zeros(int(np.count_nonzero(cr2_idx)), dtype=np.float64)

        for ev_src, is_g, has_2224_s in (
            (engine._data_pool, False, has_2224_d),
            (engine.soa.get("genie_v7"), True, has_2224_g),
        ):
            if not ev_src or len(ev_src.get("pz0_gev", ())) == 0:
                continue
            n_tot_s = int(len(ev_src["pz0_gev"]))
            src_cols = [c for c, v in ev_src.items() if isinstance(v, np.ndarray) and len(v) == n_tot_s]
            target_pers = era_periods if era_periods is not None else PERIODS_2022_2024
            for lo in range(0, n_tot_s, _STREAM_CHUNK_ROWS):
                hi = min(n_tot_s, lo + _STREAM_CHUNK_ROWS)
                ev = {c: ev_src[c][lo:hi] for c in src_cols}
                n = hi - lo
                m = _base_sel(ev, is_genie=is_g)
                if "period_id" in ev and has_2224_s:
                    per = np.asarray(ev["period_id"], dtype=np.int32)
                    m &= np.isin(per, target_pers)
                if q_sign is not None and "charge" in ev:
                    q_arr = np.asarray(ev["charge"], dtype=np.float64)
                    m &= (q_arr > 0.0) if q_sign > 0 else (q_arr < 0.0)
                if not np.any(m):
                    continue

                w = _arr_f64(ev, ("weight",), 1.0, n).copy()
                if is_g and "run" in ev:
                    runs_g = np.asarray(ev["run"], dtype=np.int64)
                    m_24_nocn = np.isin(runs_g, (200093, 200094, 200100))
                    if np.any(m_24_nocn):
                        w[m_24_nocn] *= RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"] / RUN3_GEOM_LUMI_FB["2024_noCaloNu"]
                pz = np.asarray(ev["pz0_gev"], dtype=np.float64)
                th = np.asarray(ev["theta_mrad"], dtype=np.float64)
                rv = np.asarray(ev["r_vn"], dtype=np.float64)

                m1 = m & (rv > r_vn_cut) & (th > theta_cut_mrad)
                if np.any(m1):
                    h2, _, _ = np.histogram2d(pz[m1], th[m1], bins=[pz_edges, th_edges_mrad], weights=w[m1])
                    if is_g:
                        h_cr1_g[:] += h2
                    else:
                        h_cr1_d[:] += h2

                m2 = m & (rv < r_vn_cut) & (th < theta_cut_mrad) & (pz >= 10.0) & (pz < min(100.0, pz_cut))
                if np.any(m2) and n_cr2_d.size > 0:
                    h1, _ = np.histogram(pz[m2], bins=pz_edges[: n_cr2_d.size + 1], weights=w[m2])
                    if is_g:
                        n_cr2_g[:] += h1
                    else:
                        n_cr2_d[:] += h1

        t_ex = np.zeros(len(pz_centers), dtype=np.float64)
        t_fx = np.zeros(len(pz_centers), dtype=np.float64)
        cr1_sub = np.maximum(0.0, h_cr1_d - h_cr1_g)
        for i_p, p_val in enumerate(pz_centers):
            r_raw = h_cr1_d[i_p]
            r_fix = cr1_sub[i_p]
            if float(np.sum(r_raw[j_indices])) <= 0.0 and float(np.sum(r_fix[j_indices])) <= 0.0:
                continue
            for j_t in j_indices:
                nr, nf = float(r_raw[j_t]), float(r_fix[j_t])
                th_v = float(th_centers_rad[j_t])
                if nr > 0.0:
                    t_ex[i_p] += nr * _ben_slab_scatter_prob(p_val, th_v, theta_cut_rad, x_over_x0=(1052.0 / 3.50), buggy_bin0_rounding=True, include_azimuthal_solid_angle=False)
                if nf > 0.0:
                    t_fx[i_p] += nf * _ben_slab_scatter_prob(p_val, th_v, theta_cut_rad, x_over_x0=(793.5 / 3.50), buggy_bin0_rounding=False, include_azimuthal_solid_angle=True)

        t_ex_n = (t_ex / float(np.sum(t_ex))) if float(np.sum(t_ex)) > 0.0 else np.zeros_like(t_ex)
        t_fx_n = (t_fx / float(np.sum(t_fx))) if float(np.sum(t_fx)) > 0.0 else np.zeros_like(t_fx)
        fit_ex = _fit_ben_cr2_poisson_nll(n_cr2_d, n_cr2_g * ben_lumi_factor, t_ex_n[cr2_idx])
        fit_fx = _fit_ben_cr2_poisson_nll(n_cr2_d, n_cr2_g, t_fx_n[cr2_idx])
        sf_ex = float(np.sum(t_ex_n[sr_idx]))
        sf_fx = float(np.sum(t_fx_n[sr_idx]))
        return {
            "b_sr_ex": fit_ex["mu_b"] * sf_ex,
            "b_sr_ex_err": fit_ex["mu_b_err"] * sf_ex,
            "b_sr_fx": fit_fx["mu_b"] * sf_fx,
            "b_sr_fx_err": fit_fx["mu_b_err"] * sf_fx,
            "sr_frac_ex": sf_ex,
            "sr_frac_fx": sf_fx,
            "n_cr1_hpz_d": float(np.sum(h_cr1_d[sr_idx][:, th_side_mask])),
            "n_cr1_hpz_g": float(np.sum(h_cr1_g[sr_idx][:, th_side_mask])),
            "fit_ex": fit_ex,
            "fit_fx": fit_fx,
        }

    # Check if both 2022-23 and 2024 periods exist in `_data_pool` (chunked — no 120M bool mask!)
    has_split = _has_any_period(engine._data_pool, PERIODS_2022_2023) and _has_any_period(engine._data_pool, PERIODS_2024)
    by_channel: dict[str, Any] = {}
    if has_split:
        for ename, epers, lfac in (("2022_23", PERIODS_2022_2023, 57.33 / 66.25), ("2024", PERIODS_2024, 1.0)):
            for qname, qsgn in (("pos", +1), ("neg", -1)):
                by_channel[f"{ename}_{qname}"] = _run_channel(epers, qsgn, lfac)
    else:
        # Never apply 2022-23-only 57.33/66.25 ratio when era split is absent!
        by_channel["combined"] = _run_channel(PERIODS_2022_2024, None, 1.0)

    b_sr_ex = sum(c["b_sr_ex"] for c in by_channel.values())
    b_sr_ex_err = math.sqrt(sum(c["b_sr_ex_err"] ** 2 for c in by_channel.values()))
    b_sr_fx = sum(c["b_sr_fx"] for c in by_channel.values())
    b_sr_fx_err = math.sqrt(sum(c["b_sr_fx_err"] ** 2 for c in by_channel.values()))
    n_cr1_hpz_d = sum(c["n_cr1_hpz_d"] for c in by_channel.values())
    n_cr1_hpz_g = sum(c["n_cr1_hpz_g"] for c in by_channel.values())

    p_art_215_exact = _ben_slab_scatter_prob(215.0, theta_cut_rad + 0.0005, theta_cut_rad, x_over_x0=(1052.0 / 3.50), buggy_bin0_rounding=True, include_azimuthal_solid_angle=False)
    p_art_215_fixed = _ben_slab_scatter_prob(215.0, theta_cut_rad + 0.0005, theta_cut_rad, x_over_x0=(793.5 / 3.50), buggy_bin0_rounding=False, include_azimuthal_solid_angle=True)

    cr_sr_orthogonality_broken = bool(
        (r_vn_cut > 120.0) or (theta_cut_mrad > 25.0) or (r_max_cut > 95.0) or (r_ift_cut > 95.0) or (pz_cut < 100.0)
    )
    s227_bgeom = engine.mfmc_engine.evaluate(r_use, allow_prd_legacy=allow_prd_legacy)
    lumi_2224_scale = RUN22_24_TOTAL_LUMI_INVFB / RUN3_TOTAL_LUMI_INVFB

    return {
        "rule_id": r_use.rule_id,
        "split_4channel_used": has_split,
        "by_channel": by_channel,
        "cr_sr_orthogonality_broken": cr_sr_orthogonality_broken,
        "n_cr1_highpz_data": n_cr1_hpz_d,
        "n_cr1_highpz_genie": n_cr1_hpz_g,
        "genie_cr1_highpz_frac": float(n_cr1_hpz_g / max(n_cr1_hpz_d, 1e-12)) if n_cr1_hpz_d > 0.0 else 0.0,
        "bin0_artifact_215gev_exact": p_art_215_exact,
        "bin0_artifact_215gev_fixed": p_art_215_fixed,
        "ben_exact": {
            "w_thickness_mm": 1052.0,
            "w_x0": 1052.0 / 3.50,
            "lumi_2223_fb": 57.33,
            "lumi_fb": RUN22_24_TOTAL_LUMI_INVFB,
            "genie_subtracted_cr1": False,
            "azimuthal_solid_angle": False,
            "bin0_rounding_bug": True,
            "b_sr": float(b_sr_ex),
            "b_sr_err": float(b_sr_ex_err),
        },
        "ben_bugfixed_1d": {
            "w_thickness_mm": 793.5,
            "w_x0": 793.5 / 3.50,
            "lumi_2223_fb": 66.25,
            "lumi_fb": RUN22_24_TOTAL_LUMI_INVFB,
            "genie_subtracted_cr1": True,
            "azimuthal_solid_angle": True,
            "bin0_rounding_bug": False,
            "b_sr": float(b_sr_fx),
            "b_sr_err": float(b_sr_fx_err),
        },
        "s227_mfmc_comparison": {
            "lumi_fb": RUN22_24_TOTAL_LUMI_INVFB,
            "b_geom_total": float(s227_bgeom.total_yield) * lumi_2224_scale,
            "b_geom_ul90": float(s227_bgeom.ul90) * lumi_2224_scale,
            "b_geom_total_run3_335p92": float(s227_bgeom.total_yield),
            "kish_neff": float(s227_bgeom.kish_neff),
            "anchor_mode": s227_bgeom.anchor_mode,
        },
        "veto20_21_raw_vs_fitted_note": (
            "Ben electronic_muon_analysis.py:557-558 used Veto20/21_raw_charge > 40 pC; "
            "PRD and Schema 22701 v20_q/v21_q use fitted Veto20/21_charge > 40 pC."
        ),
    }


def reproduce_prd_int_baseline(engine: UnifiedBkgEngine) -> dict[str, Any]:
    """Exact PRD-2.pdf / INT-6.pdf baseline reproduction on canonical 2022-2024 (`186.175 fb^-1`, `s224:137-141`) in both `q_red_prd` and `q_raw` modes."""
    rule_prd = make_prd_wp0_rule(charge_mode="q_red_prd")
    rule_raw = make_prd_wp0_rule(charge_mode="q_raw")
    res_full = engine.evaluate_all(rule_prd, verify_frozen=False, allow_prd_legacy=True)
    res_raw_full = engine.evaluate_all(rule_raw, verify_frozen=False, allow_prd_legacy=False)
    # Canonical 2022-2024 luminosity fraction (186.175 / 335.92 = 0.554224, `s224_fast_xsec_engine.py:137-141`)
    lumi_2224_frac = RUN22_24_TOTAL_LUMI_INVFB / RUN3_TOTAL_LUMI_INVFB

    def _stream_geom_yield_2224(sname: str) -> float:
        st = engine.soa.get(sname)
        if not st or len(st.get("pz0_gev", ())) == 0:
            return 0.0
        m = eval_cut_rule_mask(st, rule_prd, engine.calib, apply_vn_quiet=True, allow_prd_legacy=True)
        w = np.asarray(st["weight"], dtype=np.float64)
        if "period_id" in st:
            per_s = np.asarray(st["period_id"], dtype=np.int32)
            has_2224 = np.any(np.isin(per_s, PERIODS_2022_2024))
            has_2526 = np.any(per_s >= PERIOD_2025_P13)
            if has_2224 and has_2526:
                m = m & np.isin(per_s, PERIODS_2022_2024)
                return float(np.sum(w[m])) if np.any(m) else 0.0
        return (float(np.sum(w[m])) * lumi_2224_frac) if np.any(m) else 0.0

    est_fluka = _stream_geom_yield_2224("fluka_v6")
    est_gun = _stream_geom_yield_2224("mc_muon_eos")

    def _trk_scint_ok(arr_d: Mapping[str, np.ndarray], n_ev: int) -> np.ndarray:
        nl = _arr_i32(arr_d, ("n_layers",), 9, n_ev)
        ndof = _arr_f64(arr_d, ("ndof",), 12.0, n_ev)
        chi2 = _arr_f64(arr_d, ("chi2_ndf",), 1.5, n_ev)
        v20 = _arr_f64(arr_d, ("v20_q",), 100.0, n_ev)
        v21 = _arr_f64(arr_d, ("v21_q",), 100.0, n_ev)
        tim = _arr_f64(arr_d, ("tim_q_match",), 100.0, n_ev)
        ps0 = _arr_f64(arr_d, ("ps0_q_maxraw", "ps0_q"), 10.0, n_ev)
        ps1 = _arr_f64(arr_d, ("ps1_q_maxraw", "ps1_q"), 10.0, n_ev)
        return (
            (nl >= 7) & np.isfinite(ndof) & (ndof >= 9.0) & np.isfinite(chi2) & (chi2 < 15.0)
            & np.isfinite(v20) & (v20 > 40.0) & np.isfinite(v21) & (v21 > 40.0)
            & np.isfinite(tim) & (tim > 20.0) & np.isfinite(ps0) & (ps0 > 2.5) & np.isfinite(ps1) & (ps1 > 2.5)
        )

    # PRD CR1 (`r_vn > 120 && theta > 25 mrad`) and CR2 (`12 <= pz0 < 100 GeV`), colliding 2022-2024 (chunked!)
    ev_all = engine._data_pool
    est_cr1 = 0.0
    est_cr2 = 0.0
    if ev_all and len(ev_all.get("pz0_gev", ())) > 0:
        has_2224_prd = False
        if "period_id" in ev_all:
            p_col = ev_all["period_id"]
            nt_p = int(len(p_col))
            for lo in range(0, nt_p, _STREAM_CHUNK_ROWS):
                if np.any(np.isin(np.asarray(p_col[lo : min(nt_p, lo + _STREAM_CHUNK_ROWS)], dtype=np.int32), PERIODS_2022_2024)):
                    has_2224_prd = True
                    break
        sum_cr1_w = 0.0
        sum_cr2_w = 0.0
        for ev, _ in engine._iter_data_pool_chunks():
            n = len(ev["pz0_gev"])
            w = _arr_f64(ev, ("weight",), 1.0, n)
            dist_c = _arr_i32(ev, ("dist_coll",), 0, n)
            per = _arr_i32(ev, ("period_id",), PERIOD_2022, n)
            in_2224 = np.isin(per, PERIODS_2022_2024) if has_2224_prd else np.ones(n, dtype=bool)
            pz0 = np.asarray(ev["pz0_gev"], dtype=np.float64)
            r_vn = np.asarray(ev["r_vn"], dtype=np.float64)
            r_max = np.asarray(ev["r_max"], dtype=np.float64)
            r_ift = np.asarray(ev["r_ift"], dtype=np.float64)
            th = np.asarray(ev["theta_mrad"], dtype=np.float64)
            vq = eval_vetonu_quiet_mask(ev, rule_prd, allow_prd_legacy=True)
            base_ok = (dist_c == 0) & in_2224 & vq & _trk_scint_ok(ev, n) & (r_max < 95.0) & (r_ift < 95.0)
            m_cr1 = base_ok & (pz0 > 100.0) & (r_vn > 120.0) & (th > 25.0)
            m_cr2 = base_ok & (pz0 >= 12.0) & (pz0 < 100.0) & (r_vn < 120.0) & (th < 25.0)
            if np.any(m_cr1):
                sum_cr1_w += float(np.sum(w[m_cr1]))
            if np.any(m_cr2):
                sum_cr2_w += float(np.sum(w[m_cr2]))
        # Derive MC transfer ratios from FLUKA/MC with identical track+scint cuts
        tf_cr1, tf_cr2 = 0.0042, 0.0025
        fl = engine.soa.get("fluka_v6")
        if fl and len(fl.get("pz0_gev", ())) > 0:
            nf = len(fl["pz0_gev"])
            fw = _arr_f64(fl, ("weight",), 1.0, nf)
            fvq = eval_vetonu_quiet_mask(fl, rule_prd, allow_prd_legacy=True)
            fbase = fvq & _trk_scint_ok(fl, nf) & (np.asarray(fl["r_max"]) < 95.0) & (np.asarray(fl["r_ift"]) < 95.0)
            f_sr = float(np.sum(fw[fbase & (np.asarray(fl["pz0_gev"]) > 100.0) & (np.asarray(fl["r_vn"]) < 120.0) & (np.asarray(fl["theta_mrad"]) < 25.0)]))
            f_c1 = float(np.sum(fw[fbase & (np.asarray(fl["pz0_gev"]) > 100.0) & (np.asarray(fl["r_vn"]) > 120.0) & (np.asarray(fl["theta_mrad"]) > 25.0)]))
            f_c2 = float(np.sum(fw[fbase & (np.asarray(fl["pz0_gev"]) >= 12.0) & (np.asarray(fl["pz0_gev"]) < 100.0) & (np.asarray(fl["r_vn"]) < 120.0) & (np.asarray(fl["theta_mrad"]) < 25.0)]))
            if f_c1 > 0.0:
                tf_cr1 = f_sr / f_c1
            if f_c2 > 0.0:
                tf_cr2 = f_sr / f_c2
        est_cr1 = sum_cr1_w * tf_cr1
        est_cr2 = sum_cr2_w * tf_cr2

    geom_5_estimators = {
        "1_fluka_direct": est_fluka,
        "2_muon_gun_100xxx": est_gun,
        "3_cr1_edge_extrap": est_cr1,
        "4_cr2_lowpz_extrap": est_cr2,
        "5_s227_mfmc_combined": res_full.components["B_geom"].total_yield * lumi_2224_frac,
        "prd_published_ref": PRD_TAB8_REFERENCE["B_geom"],
    }

    ben_wp0 = eval_ben_method_a_baseline(engine, rule=rule_prd, allow_prd_legacy=True)

    return {
        "rule_id": rule_prd.rule_id,
        "charge_mode": "q_red_prd",
        "lumi_2224_invfb": RUN22_24_TOTAL_LUMI_INVFB,
        "lumi_2224_frac": lumi_2224_frac,
        "geom_5_estimators": geom_5_estimators,
        "ben_method_a_wp0": ben_wp0,
        "measured_vs_prd_tab8": {
            "B_geom": {
                "s227_qred": res_full.components["B_geom"].total_yield * lumi_2224_frac,
                "s227_qraw": res_raw_full.components["B_geom"].total_yield * lumi_2224_frac,
                "prd_ref": PRD_TAB8_REFERENCE["B_geom"],
            },
            "B_ineff": {
                "s227_qred": res_full.components["B_ineff"].total_yield * lumi_2224_frac,
                "s227_qraw": res_raw_full.components["B_ineff"].total_yield * lumi_2224_frac,
                "prd_ref": PRD_TAB8_REFERENCE["B_ineff"],
            },
            "B_nh": {
                "s227_qred": res_full.components["B_nh"].total_yield * lumi_2224_frac,
                "s227_qraw": res_raw_full.components["B_nh"].total_yield * lumi_2224_frac,
                "prd_ref": PRD_TAB8_REFERENCE["B_nh"],
            },
            "B_nu_nf": {
                "s227_qred": res_full.components["B_nu_nf"].total_yield * lumi_2224_frac,
                "s227_qraw": res_raw_full.components["B_nu_nf"].total_yield * lumi_2224_frac,
                "prd_ref": PRD_TAB8_REFERENCE["B_nu_nf"],
            },
            "B_nu_ot": {
                "s227_qred": res_full.components["B_nu_ot"].total_yield * lumi_2224_frac,
                "s227_qraw": res_raw_full.components["B_nu_ot"].total_yield * lumi_2224_frac,
                "prd_ref": PRD_TAB8_REFERENCE["B_nu_ot"],
            },
            "B_nu_total": {
                "s227_qred": res_full.b_tot_nu * lumi_2224_frac,
                "s227_qraw": res_raw_full.b_tot_nu * lumi_2224_frac,
                "prd_ref": PRD_TAB8_REFERENCE["B_nu_total"],
            },
        },
        "prd_data_zone_a_2022_2024_scalar_ref": PRD_TAB8_REFERENCE["prd_data_zone_a_2022_2024"],
        "int_fig14_calonu_leakage_ref": PRD_TAB8_REFERENCE["int_fig14_calonu_leakage"],
        "veto20_21_raw_vs_fitted_note": ben_wp0["veto20_21_raw_vs_fitted_note"],
    }


def compare_qraw_vs_qred(engine: UnifiedBkgEngine, base_rule: CutRule) -> dict[str, Any]:
    r_raw = CutRule(**{**base_rule.__dict__, "rule_id": f"{base_rule.rule_id}_qraw", "charge_mode": "q_raw"})
    r_red = CutRule(**{**base_rule.__dict__, "rule_id": f"{base_rule.rule_id}_qred", "charge_mode": "q_red_prd"})
    res_raw = engine.evaluate_all(r_raw, allow_prd_legacy=False)
    res_red = engine.evaluate_all(r_red, allow_prd_legacy=True)

    deltas: dict[str, dict[str, float]] = {}
    for k in ALL_9_BKG_NAMES:
        v_raw = float(res_raw.components[k].total_yield)
        v_red = float(res_red.components[k].total_yield)
        deltas[k] = {
            "q_raw": v_raw,
            "q_red_prd": v_red,
            "abs_diff": abs(v_raw - v_red),
            "rel_diff": abs(v_raw - v_red) / max(abs(v_red), 1e-12),
        }
    return {
        "base_rule_id": base_rule.rule_id,
        "zero_reduced_charge_in_primary": True,
        "deltas_by_class": deltas,
        "b_tot_nonnu_qraw": res_raw.b_tot_nonnu,
        "b_tot_nonnu_qred": res_red.b_tot_nonnu,
        "b_tot_nu_qraw": res_raw.b_tot_nu,
        "b_tot_nu_qred": res_red.b_tot_nu,
    }


# ---------------------------------------------------------------------------
# 10. Honest 100x+ Math Contract Helper (Blueprint §6 — Zero Gaming!)
# ---------------------------------------------------------------------------

def compute_honest_100x_scorecard(metrics: Mapping[str, float]) -> dict[str, Any]:
    """Exact Blueprint §6 M1-M8 + Irreducible Floors F1-F4 scorecard (no fabricated defaults!)."""
    g_is_kish = max(1e-12, float(metrics.get("m1_g_is_kish", 1.0)))
    rho12_cv = float(np.clip(metrics.get("m1_rho12_cv", 0.0), 0.0, 0.999999))
    m1_n = max(1.0, float(metrics.get("m1_m1", 1.0)))
    m2_n = max(m1_n, float(metrics.get("m1_m2", m1_n)))
    t_v6_cpuh = max(1e-6, float(metrics.get("m1_t_v6_cpuh", 1.0)))
    t_pilot_gpu_cpuh = max(1e-6, float(metrics.get("m1_t_pilot_gpu_cpuh", 1.0)))
    mfmc_factor = 1.0 / max(1.0 - (rho12_cv ** 2) * (1.0 - m1_n / m2_n), 1e-9)
    g_mc = g_is_kish * mfmc_factor * (t_v6_cpuh / t_pilot_gpu_cpuh)

    t_s226_per_wp = 30.0
    n_rules = max(1.0, float(metrics.get("m2_n_rules", 1.0)))
    t_total_s227_s = max(1e-6, float(metrics.get("m2_t_total_s227_s", 1.0)))
    g_scan = t_s226_per_wp / (t_total_s227_s / n_rules)

    n_eff_vetogm = max(0.0, float(metrics.get("m3_neff_w3_vetogm", 0.0)))
    n_eff_perim = max(0.0, float(metrics.get("m3_neff_wide_perim", 0.0)))
    g_anchor = (n_eff_vetogm + n_eff_perim) / 8.0

    ul90_b0_direct = max(1e-12, float(metrics.get("m4_ul90_b0_direct", 159147.0)))
    g_b0 = 159147.0 / ul90_b0_direct

    ul90_b3_2h = max(1e-12, float(metrics.get("m5_ul90_b3_2h", 11.89730)))
    g_b3 = 11.89730 / ul90_b3_2h

    # Do NOT fabricate 290/2 when omitted — require actual measured values (default 1.0x -> GENUINE < 100x)
    n_3st_pb = max(0.0, float(metrics.get("m6_n_3st_pbmag", 1.0)))
    n_4st_pb = max(1e-9, float(metrics.get("m6_n_4st_pbmag", 1.0)))
    g_pb = n_3st_pb / n_4st_pb

    m7_sigma_drop = math.sqrt(max(1.0, float(metrics.get("m7_lumi_ratio", 10.0))))
    m7_chi2_ratio = float(metrics.get("m7_chi2_ndof_old", 56.36)) / max(float(metrics.get("m7_chi2_ndof_new", 1.0)), 1e-6)
    m8_sig_gain = float(metrics.get("m8_s_opt", 1.0)) / max(float(metrics.get("m8_s_wp0", 1.0)), 1e-9)

    rows = [
        {"id": "M1", "name": "Effective B_geom MC Var-Reduction / CPU-h", "value": g_mc, "status": "VERIFIED > 100x" if g_mc > 100.0 else "GENUINE < 100x", "denominator": "Var(brute)*T_V6 / (Var(MFMC,MIS)*T_pilot+GPU)"},
        {"id": "M2", "name": "Multi-Rule Cut+Bkg Scan Throughput", "value": g_scan, "status": "VERIFIED > 100x" if (g_scan > 100.0 and n_rules >= 100000.0) else "GENUINE < 100x", "denominator": "30.0 s/WP / (T_total_s227 / N_rules)"},
        {"id": "M3", "name": "High-pz B_geom Data Anchor N_eff", "value": g_anchor, "status": "VERIFIED > 100x" if g_anchor > 100.0 else "GENUINE < 100x", "denominator": "N_CR1_PRD(pz>100) = 8"},
        {"id": "M4", "name": "Direct 2-Plate B0_quiet UL90", "value": g_b0, "status": "VERIFIED > 100x" if g_b0 > 100.0 else "GENUINE < 100x", "denominator": "UL90_B_ineff_0h_direct(s227) vs 159,147"},
        {"id": "M5", "name": "B3_2hit Correlated Tail UL90", "value": g_b3, "status": "DATA-DEPENDENT", "denominator": "UL90_B3_2h(s227) vs 11.89730"},
        {"id": "M6", "name": "DownstreamPbMag Rejection (4ST vs 3ST)", "value": g_pb, "status": "VERIFIED > 100x" if g_pb > 100.0 else "GENUINE < 100x", "denominator": "N_4ST(DownstreamPbMag)"},
        {"id": "M7", "name": "Downstream nu MC sigma drop (100 vs 10 ab^-1)", "value": m7_sigma_drop, "status": "GENUINE < 100x", "denominator": "sqrt(100/10)=3.16x; chi2_ratio=" + f"{m7_chi2_ratio:.2f}"},
        {"id": "M8", "name": "Signal Acceptance Gain S(c*)/S(WP0)", "value": m8_sig_gain, "status": "GENUINE < 100x", "denominator": "S(WP0) on blinded GENIE V7 (2-fold CV)"},
        {"id": "F1", "name": "Signal Poisson 1/sqrt(S)", "value": float(metrics.get("f1_poisson_rel", 0.030)), "status": "IRREDUCIBLE FLOOR", "denominator": "2.4-3.5%"},
        {"id": "F2", "name": "Luminosity & Target Mass", "value": math.hypot(0.022, 0.020), "status": "IRREDUCIBLE FLOOR", "denominator": "2.2% lumi + 2.0% mass"},
        {"id": "F3", "name": "RadialW/NC Pre-Fit & CaloNu NH MC Gap", "value": 0.20, "status": "IRREDUCIBLE FLOOR", "denominator": "15-25% pre-fit; 0 official CaloNu NH PHYS"},
        {"id": "F4", "name": "VetoGm Active Coverage Fraction", "value": 59.16 / RUN3_TOTAL_LUMI_INVFB, "status": "IRREDUCIBLE FLOOR", "denominator": "59.16 / 335.92 fb^-1 (17.6%, 2 of 4 sides)"},
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "rows": rows,
        "by_id": {r["id"]: r for r in rows},
    }
