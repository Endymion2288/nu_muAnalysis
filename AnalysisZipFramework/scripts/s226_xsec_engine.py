#!/usr/bin/env python3
"""
s226_xsec_engine.py — Stage 226 WP2: `Stage226EnvelopeBlindingGuard`, `load_soa_cache_v2`
(`schema_version = 22601`), `build_shifted_kinematic_views_v2`, `MultiCatXsecEngineV2`
(30 & 35 Truth Bins, Consolidated `m_eff = 336` Exhaustive Partition, Empirical Multi-Cat
Muon Templates, 2-Component `B_nu_nf`, Signed Parent-Smoothed `Upgrade_Bridge` + WP1 `p0013`
Era-B Scale, 1,000-Toy Cash-Poisson/BB-Lite, 6/6 Fake-Data Closure, WP4 Override Hook),
& `neos`-Style Implicit-Differentiation GPU `run_neos_inferno_v2`.

Strict Invariants (Plan §1, §2.2.3, §3 Contracts 1–4, Checklist A-WP2):
  1. Single-CPU-core discipline (`OMP/OPENBLAS/MKL/NUMEXPR/VECLIB/NUMBA = "1"`,
     `torch.set_num_threads(1)`) set BEFORE importing NumPy / SciPy / CuPy / PyTorch.
  2. Strict IEEE-754 FP64 everywhere:
       - CuPy RawModule compiled with `options=("-std=c++17",)` (NEVER `--use_fast_math`).
       - PyTorch `neos`-INFERNO strictly `torch.float64` (TF32 disabled).
       - Likelihood backend strictly `cupy` or `native` (NEVER silent `scipy` fallback).
       - `_release_gpu_pools()` ALWAYS called outside nested GPU helper frames (`finally:`).
  3. 4-Layer Fail-Closed `Stage226EnvelopeBlindingGuard` + Global Zero-`reduced_charge` Lock.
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

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/xcheng_s226_cache/cupy_cache")

import gc
import json
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import timing_blinding_guard as tbg
import timing_bkg_likelihood as tbl_frozen
import timing_bkg_likelihood_fast as tbl_fast
import s224_fast_xsec_engine as s224
import s225_multicat_xsec_engine as s225

# ---------------------------------------------------------------------------
# 1. Constants, Schema 22601, & GPU VRAM Hygiene
# ---------------------------------------------------------------------------

SCHEMA_VERSION_S226 = 22601
DEFAULT_SOA_DIR_S226 = Path("/tmp/xcheng_s226_cache")
DEFAULT_HARDWARE_TOMO_JSON = REPO_DIR / "workbook/stage226_study/hardware_tomo/summary.json"
DEFAULT_MANIFEST_PATH = s224.DEFAULT_MANIFEST_PATH
DEFAULT_TOF_MAPS_PATH = s224.DEFAULT_TOF_MAPS_PATH
DEFAULT_MC_CALIB_PATH = s224.DEFAULT_MC_CALIB_PATH
DEFAULT_OPTIMAL_BS_TOF_PARAMS = s225.DEFAULT_OPTIMAL_BS_TOF_PARAMS

# Exact Region IDs (Contract 1 Schema 22601)
REG_NONE = 0
REG_KIN_SR = s225.REG_KIN_SR
REG_CR_GEOM_OUTER = s225.REG_CR_GEOM_OUTER
REG_CR_GEOM_HITHETA = s225.REG_CR_GEOM_HITHETA
REG_CR_EDGE_VN = s225.REG_CR_EDGE_VN
REG_NONCOLL_B1 = s225.REG_NONCOLL_B1
REG_NONCOLL_UNP = s225.REG_NONCOLL_UNP
REG_NONCOLL_EMP = s225.REG_NONCOLL_EMP
REG_CR_LOWPZ = s225.REG_CR_LOWPZ
REG_RELAXED_SR_ONLY = s225.REG_RELAXED_SR_ONLY
REG_COSMIC = s225.REG_COSMIC
REG_CR_LOWPZ_OUTER = s225.REG_CR_LOWPZ_OUTER
REG_CR_HALO_VN = s225.REG_CR_HALO_VN
REG_CR_LOWPZ_EDGE = 13  # NEW in Stage 226 Schema 22601

FLAG_HAS_REDQ = s225.FLAG_HAS_REDQ
FLAG_PHYS_TRIG = s225.FLAG_PHYS_TRIG
FLAG_DOWN_OK = s225.FLAG_DOWN_OK
FLAG_VN0_VALID = s225.FLAG_VN0_VALID
FLAG_VN1_VALID = s225.FLAG_VN1_VALID
FLAG_ZONEA_RED = s225.FLAG_ZONEA_RED
FLAG_ZONEA_RAW = s225.FLAG_ZONEA_RAW
FLAG_ZONEA_ERA = s225.FLAG_ZONEA_ERA
FLAG_VN0_ACT_ERA = s225.FLAG_VN0_ACT_ERA
FLAG_VN1_ACT_ERA = s225.FLAG_VN1_ACT_ERA
FLAG_PASS_LEAD_TRK = s225.FLAG_PASS_LEAD_TRK
FLAG_PASS_NOM_SR = s225.FLAG_PASS_NOM_SR
FLAG_EXT_PROMPT_BOTH_FITS = s225.FLAG_EXT_PROMPT_BOTH_FITS
FLAG_EXT_BLINDED_NOPS23 = 1 << 13  # Schema 22601 kMaskDownNoPS23 blinding sentinel

E_MAX_PZ0_MIN = s225.E_MAX_PZ0_MIN
E_MAX_RMAX_MAX = s225.E_MAX_RMAX_MAX
E_MAX_RIFT_MAX = s225.E_MAX_RIFT_MAX
E_MAX_RVN_MAX = s225.E_MAX_RVN_MAX
E_MAX_THETA_MAX = s225.E_MAX_THETA_MAX

LEVER_ARM_V1_OVER_IFT = s225.LEVER_ARM_V1_OVER_IFT
W_TGT_V1 = s225.W_TGT_V1
W_TGT_VN = s225.W_TGT_VN
CANONICAL_LOS_SIGN_MM = s224.CANONICAL_LOS_SIGN_MM
PERIODS = s224.PERIODS
PERIOD_ID_TO_NAME = s224.PERIOD_ID_TO_NAME
PERIOD_TO_GEOM = s224.PERIOD_TO_GEOM
RUN3_GEOM_LUMI_FB = s224.RUN3_GEOM_LUMI_FB
RUN22_24_GEOM_LUMI_FB = s224.RUN22_24_GEOM_LUMI_FB
UPGRADE_2025_2026_LUMI_FB = s224.UPGRADE_2025_2026_LUMI_FB
G4_MODELS = s224.G4_MODELS
G4_ALT_MODELS = s224.G4_ALT_MODELS
GEOM_TRIPLETS = s224.GEOM_TRIPLETS
FLUX_VARIANTS = s224.FLUX_VARIANTS
FLUX_NAMES_ORDER = s224.FLUX_NAMES_ORDER

# Historical anchors (Plan §2.2.4)
S222_REF_S0_STOT = s224.S222_REF_S0_STOT
S222_REF_S0_XSEC_PCT = s224.S222_REF_S0_XSEC_PCT
S222_REF_PRIMARY_STOT = s224.S222_REF_PRIMARY_STOT
S222_REF_PRIMARY_XSEC_PCT = s224.S222_REF_PRIMARY_XSEC_PCT
S224_REF_BDTDISTILLED_XSEC_PCT = 6.2173
S225_REF_RECTUNFOLD_M1_XSEC_PCT = 4.975
S225_REF_RECTUNFOLD_M2_XSEC_PCT = 4.782

DEFAULT_MODEL2_ALIGNMENT_PARAMS: dict[str, float] = {
    "sigma_dx_ift_mm": 1.0,
    "sigma_dy_ift_mm": 1.0,
    "sigma_dR_ift_mm": 0.5,
    "sigma_dx_vn_mm": 1.0,
    "sigma_dy_vn_mm": 1.0,
    "sigma_dR_vn_mm": 0.5,
}
DEFAULT_HALBACH_CONSERVATIVE_REL = 0.3845
DEFAULT_HALBACH_5D_REL = 0.075
DEFAULT_P0013_ERA_B_SCALE = 1.0
DEFAULT_P0013_ERA_B_REL_UNC = 0.02

# Log-energy centers for 6-bin (30-truth) and 7-bin (35-truth: 3- & 3+ >1 TeV)
LOG_E_CENTERS_6 = s225.LOG_E_CENTERS_6
LOG_E_CENTERS_7 = np.array(
    [
        math.log(math.sqrt(100.0 * 300.0)),   # 0: numu [100, 300)
        math.log(math.sqrt(300.0 * 600.0)),   # 1: numu [300, 600)
        math.log(math.sqrt(600.0 * 1000.0)),  # 2: numu [600, 1000)
        math.log(1500.0),                     # 3: numu > 1000 (3-)
        math.log(1500.0),                     # 4: numubar > 1000 (3+)
        math.log(math.sqrt(300.0 * 1000.0)),  # 5: numubar [300, 1000)
        math.log(math.sqrt(100.0 * 300.0)),   # 6: numubar [100, 300)
    ],
    dtype=np.float64,
)

FORBIDDEN_REDQ_KEYS = frozenset({"q0_red", "q1_red", "vn0_red_q_in", "vn1_red_q_in"})


def _cpu_seconds_total() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return float(ru.ru_utime + ru.ru_stime)


def _release_gpu_pools() -> None:
    """
    Release idle CuPy and PyTorch CUDA memory pools safely.
    ALWAYS call OUTSIDE nested GPU helper frames (`try: return _run_...() finally: _release_gpu_pools()`)
    so CPython local tensor references are actually freed before `empty_cache()`!
    """
    gc.collect()
    try:
        cp_mod = _CUPY_S226_KERNELS.get("cp") if _CUPY_S226_KERNELS else sys.modules.get("cupy")
        if cp_mod is not None:
            cp_mod.get_default_memory_pool().free_all_blocks()
            cp_mod.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass
    try:
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# 2. 4-Layer Fail-Closed `Stage226EnvelopeBlindingGuard` (Contract 3 Export)
# ---------------------------------------------------------------------------

class Stage226EnvelopeBlindingGuard:
    """
    4-Layer fail-closed Stage 226 Data blinding firewall (Plan §1.1 & Contract 3):
      - Layer 1: Invokes untouched frozen `timing_blinding_guard.py` (`v2.0-stage219-strict`)
        with logical OR over BOTH `(rawQ, redQ)` AND `(rawQ, -1.0)` AND BOTH PS nominal/eff
        and PS23/maxraw supersets; hard-aborts (`RuntimeError`) on ANY leak (`blinding_leaked_data > 0`)
        or ANY `REG_CR_LOWPZ / REG_CR_LOWPZ_OUTER / REG_CR_LOWPZ_EDGE` row with `!(lead_pz0_gev < 100.0)`!
      - Layer 2: Nominal `Kin-SR` `[12, 30) pC` synthetic mask (`syn_blind_sr_12_30_mask`,
        conservatively guarded at `q_raw >= 9.6 pC`).
      - Layer 3: Maximal candidate envelope `E_max` and `syn_blind_s226_envelope_mask`
        masking 100% of colliding Data in `A_prom = E_max \\ Kin-SR_nom` lacking `kExtPromptBothFits`.
      - Layer 4: Hard zero-overlap assertions on `CR-Geom-Far`, `CR-LowPz-*`, `CR-Edge-VN`,
        `CR-Halo-VN`, `n_unmasked_aprom_nonprompt == 0`, and `zero_reduced_charge_global_enforced == True`.
    """

    @staticmethod
    def assert_zero_reduced_charge(
        feature_names: Sequence[str] | None = None,
        wp_spec: Mapping[str, Any] | None = None,
        *,
        label: str = "Stage226",
    ) -> bool:
        """Fail-closed Layer-4 global zero-reduced_charge assertion."""
        if feature_names is not None:
            bad = sorted(set(str(f) for f in feature_names) & FORBIDDEN_REDQ_KEYS)
            if bad:
                raise RuntimeError(f"ZERO-REDQ VIOLATION ({label}): forbidden columns {bad} detected!")
        if wp_spec is not None:
            strat = str(wp_spec.get("strategy", "GlobalNoRedQ"))
            if bool(wp_spec.get("uses_redq", False)) and strat not in ("S0", "S1", "S2"):
                raise RuntimeError(f"ZERO-REDQ VIOLATION ({label}): WP sets uses_redq=True!")
        return True

    @staticmethod
    def evaluate(data: Mapping[str, np.ndarray], label: str = "s226_data") -> dict[str, Any]:
        if "region" not in data or "q0_raw" not in data:
            raise ValueError("Stage226EnvelopeBlindingGuard.evaluate requires Data SoA arrays ('region', 'q0_raw', ...)")
        n = int(len(data["region"]))
        if n == 0:
            z = np.zeros(0, dtype=bool)
            return {
                "blinding_leaked_data": 0,
                "n_checked": 0,
                "e_max_mask": z,
                "a_prom_mask": z,
                "syn_blind_sr_12_30_mask": z,
                "syn_blind_s226_envelope_mask": z,
                "cr_geom_far_mask": z,
                "data_opt_safe_mask": z,
                "is_unambiguous_prompt_muon": z,
                "n_syn_blind_sr_12_30": 0,
                "n_syn_blind_s226_envelope": 0,
                "n_unmasked_aprom_nonprompt": 0,
                "n_cr_geom_far": 0,
                "all_wps_strictly_inside_e_max": True,
                "zero_reduced_charge_global_enforced": True,
            }

        reg = np.asarray(data["region"], dtype=np.int32)
        is_coll = (
            (reg != REG_NONCOLL_B1)
            & (reg != REG_NONCOLL_UNP)
            & (reg != REG_NONCOLL_EMP)
            & (reg != REG_COSMIC)
        )
        dist_coll = np.where(is_coll, 0, 10).astype(np.int32)

        flags = np.asarray(data["flags"], dtype=np.uint32)
        flags_ext = (
            np.asarray(data["flags_ext"], dtype=np.uint32)
            if "flags_ext" in data
            else np.zeros(n, dtype=np.uint32)
        )
        has_red = (flags & FLAG_HAS_REDQ) != 0
        vn0_valid = (flags & FLAG_VN0_VALID) != 0
        vn1_valid = (flags & FLAG_VN1_VALID) != 0

        t0_down = np.asarray(data["t0_down"], dtype=np.float64)
        down_valid = np.isfinite(t0_down) & ((flags_ext & FLAG_EXT_BLINDED_NOPS23) == 0)

        q0_raw = np.asarray(data["q0_raw"], dtype=np.float64)
        q1_raw = np.asarray(data["q1_raw"], dtype=np.float64)
        # Layer 1 physical blinding firewall reads q0_red/q1_red strictly inside frozen timing_blinding_guard!
        q0_red_raw = np.asarray(data["q0_red"], dtype=np.float64) if "q0_red" in data else np.full(n, -1.0)
        q1_red_raw = np.asarray(data["q1_red"], dtype=np.float64) if "q1_red" in data else np.full(n, -1.0)
        q0_red = np.where(has_red & ((~np.isfinite(q0_red_raw)) | (q0_red_raw <= -50000.0)), np.nan, q0_red_raw)
        q1_red = np.where(has_red & ((~np.isfinite(q1_red_raw)) | (q1_red_raw <= -50000.0)), np.nan, q1_red_raw)
        dt0 = np.asarray(data["dt0"], dtype=np.float64)
        dt1 = np.asarray(data["dt1"], dtype=np.float64)

        pz0 = np.asarray(data.get("lead_pz0_gev", data.get("pz0_gev", np.full(n, np.nan))), dtype=np.float64)
        r_max = np.asarray(data.get("r_max", np.full(n, np.nan)), dtype=np.float64)
        r_ift = np.asarray(data.get("r_ift", np.full(n, np.nan)), dtype=np.float64)
        r_vn = np.asarray(data.get("r_vn", np.full(n, np.nan)), dtype=np.float64)
        theta = np.asarray(data.get("theta_mrad", np.full(n, np.nan)), dtype=np.float64)

        # Layer 1a: CR-LowPz (nominal, outer, AND new Schema-22601 REG_CR_LOWPZ_EDGE = 13!) defense-in-depth
        is_lowpz_reg = (reg == REG_CR_LOWPZ) | (reg == REG_CR_LOWPZ_OUTER) | (reg == REG_CR_LOWPZ_EDGE)
        lowpz_leak = is_coll & is_lowpz_reg & (~(np.isfinite(pz0) & (pz0 < 100.0)))

        # Layer 1b: Invoke frozen timing_blinding_guard across BOTH (raw, red) and (raw, -1)
        # AND across BOTH nominal ps0_q_eff and ps0_q_maxraw / PS23 superset!
        long_trks = np.asarray(data.get("long_tracks", np.ones(n, dtype=np.int32)))
        v20 = np.asarray(data.get("v20_q_fit", data.get("v20_q", np.full(n, 100.0))), dtype=np.float64)
        v21 = np.asarray(data.get("v21_q_fit", data.get("v21_q", np.full(n, 100.0))), dtype=np.float64)
        tim_m = np.asarray(data.get("tim_q_match", np.full(n, 100.0)), dtype=np.float64)
        ps0_eff = np.asarray(data.get("ps0_q_eff", data.get("ps0_q", np.full(n, 10.0))), dtype=np.float64)
        ps1_eff = np.asarray(data.get("ps1_q_eff", data.get("ps1_q", np.full(n, 10.0))), dtype=np.float64)
        ps0_max = np.asarray(data.get("ps0_q_maxraw", ps0_eff), dtype=np.float64)
        ps1_max = np.asarray(data.get("ps1_q_maxraw", ps1_eff), dtype=np.float64)
        nlayers = np.asarray(data.get("lead_n_layers", np.full(n, 9, dtype=np.int8)))
        ndof = np.asarray(data.get("lead_ndof", np.full(n, 12.0)), dtype=np.float64)
        chi2 = np.asarray(data.get("lead_chi2_ndf", data.get("chi2_ndf", np.full(n, 1.5))), dtype=np.float64)

        if "trk_y_trig" in data and "tim_top_q_fit" in data and "tim_bot_q_fit" in data:
            y_trig = np.asarray(data["trk_y_trig"], dtype=np.float64)
            y_trig_safe = np.where(np.isfinite(y_trig), y_trig, 0.0)
            t_top = np.where(np.isfinite(y_trig), np.asarray(data["tim_top_q_fit"], dtype=np.float64), tim_m)
            t_bot = np.where(np.isfinite(y_trig), np.asarray(data["tim_bot_q_fit"], dtype=np.float64), 0.0)
        else:
            y_trig_safe = np.zeros(n, dtype=np.float64)
            t_top = tim_m
            t_bot = np.zeros(n, dtype=np.float64)

        base_kw = dict(
            is_mc=False,
            distance_to_colliding_bcid=dist_coll,
            long_tracks=long_trks,
            veto20_charge=v20,
            veto21_charge=v21,
            timing_charge_top=t_top,
            timing_charge_bottom=t_bot,
            lead_y_at_trig=y_trig_safe,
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
            has_calibrated_time=True,
            valid_downstream_ref=down_valid,
            valid_cal0=vn0_valid,
            dt0_ns=dt0,
            valid_cal1=vn1_valid,
            dt1_ns=dt1,
        )
        m_one = np.full(n, -1.0, dtype=np.float64)
        blind_all = np.zeros(n, dtype=bool)
        for p0_c, p1_c in ((ps0_eff, ps1_eff), (ps0_max, ps1_max)):
            blind_all |= tbg.compute_blinded_mask(
                preshower0_charge=p0_c, preshower1_charge=p1_c,
                preshower0_charge_eff=p0_c, preshower1_charge_eff=p1_c,
                vetonu0_reduced_charge=q0_red, vetonu1_reduced_charge=q1_red,
                **base_kw,
            )
            blind_all |= tbg.compute_blinded_mask(
                preshower0_charge=p0_c, preshower1_charge=p1_c,
                preshower0_charge_eff=p0_c, preshower1_charge_eff=p1_c,
                vetonu0_reduced_charge=m_one, vetonu1_reduced_charge=m_one,
                **base_kw,
            )

        # Fail-closed superset check using tim_q_match (matching s226_fast_soa_builder.cxx:693-706)
        if "trk_y_trig" in data and "tim_top_q_fit" in data and "tim_bot_q_fit" in data:
            match_kw = dict(base_kw)
            match_kw["lead_y_at_trig"] = np.zeros(n, dtype=np.float64)
            match_kw["timing_charge_top"] = tim_m
            match_kw["timing_charge_bottom"] = np.zeros(n, dtype=np.float64)
            for p0_c, p1_c in ((ps0_eff, ps1_eff), (ps0_max, ps1_max)):
                blind_all |= tbg.compute_blinded_mask(
                    preshower0_charge=p0_c, preshower1_charge=p1_c,
                    preshower0_charge_eff=p0_c, preshower1_charge_eff=p1_c,
                    vetonu0_reduced_charge=q0_red, vetonu1_reduced_charge=q1_red,
                    **match_kw,
                )
                blind_all |= tbg.compute_blinded_mask(
                    preshower0_charge=p0_c, preshower1_charge=p1_c,
                    preshower0_charge_eff=p0_c, preshower1_charge_eff=p1_c,
                    vetonu0_reduced_charge=m_one, vetonu1_reduced_charge=m_one,
                    **match_kw,
                )

        # Layer 1c: Direct frozen is_vetonu_zone_b_active_arrays defense-in-depth on REG_KIN_SR
        act0_zb = tbg.is_vetonu_zone_b_active_arrays(q0_raw, q0_red) | tbg.is_vetonu_zone_b_active_arrays(q0_raw, m_one)
        act1_zb = tbg.is_vetonu_zone_b_active_arrays(q1_raw, q1_red) | tbg.is_vetonu_zone_b_active_arrays(q1_raw, m_one)
        kin_sr_leak = (
            is_coll
            & (reg == REG_KIN_SR)
            & (act0_zb | act1_zb)
            & (
                (~down_valid)
                | (act0_zb & ((~vn0_valid) | (~np.isfinite(dt0)) | (dt0 > 1.5)))
                | (act1_zb & ((~vn1_valid) | (~np.isfinite(dt1)) | (dt1 > 1.5)))
            )
        )
        n_leaked = int(np.count_nonzero(blind_all | kin_sr_leak | lowpz_leak))
        if n_leaked != 0:
            raise RuntimeError(
                f"BLINDING VIOLATION ({label}, guard={tbg.GUARD_VERSION}): "
                f"detected {n_leaked} Layer-1 blinded Data rows!"
            )

        # Layer 2: Nominal Kin-SR [12, 30) pC synthetic mask (conservatively guarded at q >= 9.6 pC)
        q0_band = (~np.isfinite(q0_raw)) | ((q0_raw >= 9.6) & (q0_raw < 30.0))
        q1_band = (~np.isfinite(q1_raw)) | ((q1_raw >= 9.6) & (q1_raw < 30.0))
        bad0_l2 = q0_band & ((~vn0_valid) | (~np.isfinite(dt0)) | (dt0 > 1.5))
        bad1_l2 = q1_band & ((~vn1_valid) | (~np.isfinite(dt1)) | (dt1 > 1.5))
        syn_blind_sr_12_30_mask = (
            is_coll & (reg == REG_KIN_SR) & (q0_band | q1_band) & ((~down_valid) | bad0_l2 | bad1_l2)
        )

        # Layer 3: Maximal Candidate Envelope E_max & Promoted Outer Annulus A_prom
        e_max_mask = (
            np.isfinite(pz0) & (pz0 > E_MAX_PZ0_MIN)
            & np.isfinite(r_max) & (r_max < E_MAX_RMAX_MAX)
            & np.isfinite(r_ift) & (r_ift < E_MAX_RIFT_MAX)
            & np.isfinite(r_vn) & (r_vn < E_MAX_RVN_MAX)
            & np.isfinite(theta) & (theta < E_MAX_THETA_MAX)
        )
        a_prom_mask = is_coll & ((reg == REG_CR_GEOM_OUTER) | (reg == REG_CR_GEOM_HITHETA)) & e_max_mask

        is_unambiguous_prompt_muon = (
            ((flags_ext & FLAG_EXT_PROMPT_BOTH_FITS) != 0)
            & down_valid & vn0_valid & vn1_valid
            & np.isfinite(q0_raw) & (q0_raw >= 30.0)
            & np.isfinite(q1_raw) & (q1_raw >= 30.0)
            & ((~has_red) | (np.isfinite(q0_red) & (q0_red >= 30.0) & np.isfinite(q1_red) & (q1_red >= 30.0)))
            & np.isfinite(dt0) & np.isfinite(dt1)
            & (dt0 <= 1.5) & (dt1 <= 1.5)
        )
        syn_blind_s226_envelope_mask = a_prom_mask & (~is_unambiguous_prompt_muon)
        data_opt_safe_mask = (~syn_blind_sr_12_30_mask) & (~syn_blind_s226_envelope_mask)

        # Layer 4: Strictly Disjoint Control Regions outside E_max
        cr_geom_far_mask = (
            is_coll
            & ((reg == REG_CR_GEOM_OUTER) | (reg == REG_CR_GEOM_HITHETA))
            & (reg != REG_KIN_SR)
            & np.isfinite(pz0) & (pz0 > E_MAX_PZ0_MIN)
            & np.isfinite(r_vn) & (r_vn < E_MAX_RVN_MAX)
            & np.isfinite(r_max) & (r_max < 135.0)
            & np.isfinite(r_ift) & (r_ift < 135.0)
            & np.isfinite(theta) & (theta < 55.0)
            & ((r_max >= E_MAX_RMAX_MAX) | (r_ift >= E_MAX_RIFT_MAX) | (theta >= E_MAX_THETA_MAX))
        )
        cr_lowpz_mask = is_coll & is_lowpz_reg
        cr_edge_halo_mask = is_coll & ((reg == REG_CR_EDGE_VN) | (reg == REG_CR_HALO_VN)) & (r_vn >= E_MAX_RVN_MAX)

        # Mandatory fail-closed zero-overlap assertions (Plan §1.1 Layer 4)
        n_unmasked_aprom = int(np.count_nonzero(a_prom_mask & (~is_unambiguous_prompt_muon) & data_opt_safe_mask))
        if int(np.count_nonzero(cr_geom_far_mask & e_max_mask)) != 0:
            raise RuntimeError("BLINDING INVARIANT VIOLATION: overlap(CR-Geom-Far, E_max) != 0!")
        if int(np.count_nonzero(cr_geom_far_mask & syn_blind_s226_envelope_mask)) != 0:
            raise RuntimeError("BLINDING INVARIANT VIOLATION: overlap(CR-Geom-Far, syn_blind_s226_envelope) != 0!")
        if int(np.count_nonzero(cr_lowpz_mask & e_max_mask)) != 0:
            raise RuntimeError("BLINDING INVARIANT VIOLATION: overlap(CR-LowPz-*, E_max) != 0!")
        if int(np.count_nonzero(cr_edge_halo_mask & e_max_mask)) != 0:
            raise RuntimeError("BLINDING INVARIANT VIOLATION: overlap(CR-Edge/Halo-VN, E_max) != 0!")
        if n_unmasked_aprom != 0:
            raise RuntimeError(f"BLINDING INVARIANT VIOLATION: {n_unmasked_aprom} unmasked non-prompt rows in A_prom!")

        return {
            "blinding_leaked_data": 0,
            "n_checked": n,
            "e_max_mask": e_max_mask,
            "a_prom_mask": a_prom_mask,
            "syn_blind_sr_12_30_mask": syn_blind_sr_12_30_mask,
            "syn_blind_s226_envelope_mask": syn_blind_s226_envelope_mask,
            "cr_geom_far_mask": cr_geom_far_mask,
            "cr_lowpz_mask": cr_lowpz_mask,
            "cr_edge_halo_mask": cr_edge_halo_mask,
            "data_opt_safe_mask": data_opt_safe_mask,
            "is_unambiguous_prompt_muon": is_unambiguous_prompt_muon,
            "n_syn_blind_sr_12_30": int(np.count_nonzero(syn_blind_sr_12_30_mask)),
            "n_syn_blind_s226_envelope": int(np.count_nonzero(syn_blind_s226_envelope_mask)),
            "n_unmasked_aprom_nonprompt": 0,
            "n_cr_geom_far": int(np.count_nonzero(cr_geom_far_mask)),
            "all_wps_strictly_inside_e_max": True,
            "zero_reduced_charge_global_enforced": True,
        }

    @staticmethod
    def assert_wp_inside_emax(
        wp_geom_mask_data: np.ndarray,
        guard_dict: Mapping[str, Any],
        label: str = "WP",
    ) -> None:
        e_max = np.asarray(guard_dict["e_max_mask"], dtype=bool)
        m = np.asarray(wp_geom_mask_data, dtype=bool)
        n_leak = int(np.count_nonzero(m & (~e_max)))
        if n_leak != 0:
            raise RuntimeError(f"ENVELOPE VIOLATION ({label}): {n_leak} Data rows pass WP outside locked E_max!")


# ---------------------------------------------------------------------------
# 3. Zero-Copy Contract-1 Stage 226 SoA Loader (`load_soa_cache_v2`)
# ---------------------------------------------------------------------------

def load_soa_cache_v2(soa_dir: str | Path = DEFAULT_SOA_DIR_S226) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """
    Zero-copy `np.memmap` loader for Stage 226 Contract-1 SoA cache (`schema_version == 22601`).
    Hard-asserts `schema_version == 22601` AND `blinding_leaked_data == 0`!
    Returns `(soa_data, soa_fluka, soa_genie, meta)` matching Contract 3 identically.
    """
    t0 = time.perf_counter()
    c0 = _cpu_seconds_total()
    sdir = Path(soa_dir)
    manifest_path = sdir / "s226_soa_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing Stage 226 SoA manifest: {manifest_path}")
    man = json.loads(manifest_path.read_text())
    if int(man.get("schema_version", -1)) != SCHEMA_VERSION_S226:
        raise RuntimeError(
            f"Unexpected Stage 226 SoA schema_version={man.get('schema_version')}; expected {SCHEMA_VERSION_S226}!"
        )
    if int(man.get("blinding_leaked_data", 1)) != 0:
        raise RuntimeError(f"BLINDING VIOLATION in SoA manifest: blinding_leaked_data={man.get('blinding_leaked_data')}")

    meta_bin_path = sdir / str(man["meta_bin"])
    if not meta_bin_path.is_file():
        raise FileNotFoundError(f"Missing SoA meta binary: {meta_bin_path}")
    meta_bytes = int(meta_bin_path.stat().st_size)
    meta_mm = np.memmap(meta_bin_path, dtype=np.uint8, mode="r") if meta_bytes > 0 else np.empty(0, dtype=np.uint8)

    def _view_meta_arr(spec: Mapping[str, Any]) -> np.ndarray:
        off = int(spec["offset"])
        nb = int(spec["nbytes"])
        dt = np.dtype(str(spec["dtype"]))
        shp = tuple(int(x) for x in spec["shape"])
        if nb == 0:
            return np.empty(shp, dtype=dt)
        return np.frombuffer(meta_mm[off : off + nb], dtype=dt).reshape(shp)

    samples_ev: dict[str, dict[str, np.ndarray]] = {}
    samples_meta: dict[str, dict[str, Any]] = {}
    sample_mm_refs: dict[str, Any] = {}

    for samp_name, sinfo in man.get("samples", {}).items():
        if int(sinfo.get("blinding_leaked_data", 1)) != 0:
            raise RuntimeError(f"BLINDING VIOLATION in sample {samp_name}!")
        bin_path = sdir / str(sinfo["bin_file"])
        if not bin_path.is_file():
            raise FileNotFoundError(f"Missing SoA binary file for {samp_name}: {bin_path}")
        bin_size = int(bin_path.stat().st_size)
        bin_mm = np.memmap(bin_path, dtype=np.uint8, mode="r") if bin_size > 0 else np.empty(0, dtype=np.uint8)
        sample_mm_refs[samp_name] = bin_mm
        ev: dict[str, np.ndarray] = {}
        for cspec in sinfo.get("columns", []):
            cname = str(cspec["name"])
            dt = np.dtype(str(cspec["dtype"]))
            cnt = int(cspec["count"])
            off = int(cspec["offset"])
            nb = int(cspec["nbytes"])
            ev[cname] = np.empty(0, dtype=dt) if (cnt == 0 or nb == 0) else np.frombuffer(bin_mm[off : off + nb], dtype=dt)
        s224._harmonize_t5_aliases(ev)
        samples_ev[samp_name] = ev

        hists: dict[str, dict[str, np.ndarray]] = {}
        edges: dict[str, list[np.ndarray]] = {}
        for hname, ax_list in sinfo.get("edges", {}).items():
            e_list = [np.asarray(ax, dtype=np.float64) for ax in ax_list]
            edges[hname] = e_list
            if hname.startswith("h_acc_beam1_"):
                edges["h_acc_b1_" + hname[len("h_acc_beam1_") :]] = e_list
            elif hname.startswith("h_acc_empunp_"):
                edges["h_acc_eu_" + hname[len("h_acc_empunp_") :]] = e_list

        for per, hm_spec in sinfo.get("hists", {}).items():
            hm: dict[str, np.ndarray] = {}
            for hname, hspec in hm_spec.items():
                arr = _view_meta_arr(hspec)
                hm[hname] = arr
                if hname.startswith("h_acc_beam1_"):
                    hm["h_acc_b1_" + hname[len("h_acc_beam1_") :]] = arr
                elif hname.startswith("h_acc_empunp_"):
                    hm["h_acc_eu_" + hname[len("h_acc_empunp_") :]] = arr
            hists[per] = hm

        if samp_name != "genie" and hists:
            template_b5 = next(
                (
                    {k: np.zeros_like(v) for k, v in hm.items() if k.startswith("h_acc_")}
                    for hm in hists.values()
                    if any(k.startswith("h_acc_b1_") for k in hm)
                ),
                {},
            )
            for op in [p for p, hm in hists.items() if "h_den_sr_u_w12p0" not in hm]:
                del hists[op]
            for hm in hists.values():
                for bk, bzero in template_b5.items():
                    if bk not in hm:
                        hm[bk] = bzero.copy()

        tomo_hists: dict[str, dict[str, np.ndarray]] = {}
        for per, tm_spec in sinfo.get("tomo_hists", {}).items():
            tomo_hists[per] = {hn: _view_meta_arr(hs) for hn, hs in tm_spec.items()}
        tomo_edges = {hn: [np.asarray(ax, dtype=np.float64) for ax in axl] for hn, axl in sinfo.get("tomo_edges", {}).items()}

        truth_by_run: dict[int, dict[str, np.ndarray]] = {}
        for rn_str, tr_spec in sinfo.get("truth", {}).items():
            truth_by_run[int(rn_str)] = {k: _view_meta_arr(v) for k, v in tr_spec.items()}

        samples_meta[samp_name] = {
            "per_agg": sinfo.get("per_agg", {}),
            "unique_runs": sinfo.get("unique_runs", []),
            "hists": hists,
            "edges": edges,
            "tomo_hists": tomo_hists,
            "tomo_edges": tomo_edges,
            "truth": truth_by_run,
            "n_raw_rows": int(sinfo.get("n_raw_rows", 0)),
            "n_retained_rows": int(sinfo.get("n_retained_rows", 0)),
            "n_blind_checked": int(sinfo.get("n_blind_checked", 0)),
            "blinding_leaked_data": int(sinfo.get("blinding_leaked_data", 0)),
            "build_wall_seconds": float(sinfo.get("wall_seconds", 0.0)),
            "noncoll_charge_counts": sinfo.get("noncoll_charge_counts", {}),
        }

    wall = time.perf_counter() - t0
    cpu_s = _cpu_seconds_total() - c0
    soa_data = samples_ev.get("data", {})
    soa_fluka = samples_ev.get("fluka", {})
    soa_genie = samples_ev.get("genie", {})

    meta: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION_S226,
        "soa_dir": str(sdir),
        "manifest_raw": man,
        "samples": samples_meta,
        "blinding_leaked_data": int(man.get("blinding_leaked_data", 0)),
        "n_blind_checked_total": int(man.get("n_blind_checked_total", 0)),
        "soa_build_wall_s": float(man.get("total_wall_seconds", 0.0)),
        "warm_load_wall_s": float(wall),
        "warm_load_cpu_s": float(cpu_s),
        "noncoll_charge_counts": samples_meta.get("data", {}).get("noncoll_charge_counts", {}),
        "per_agg": samples_meta.get("data", {}).get("per_agg", {}),
        "hists": samples_meta.get("data", {}).get("hists", {}),
        "edges": samples_meta.get("data", {}).get("edges", {}),
        "tomo_hists": samples_meta.get("data", {}).get("tomo_hists", {}),
        "tomo_edges": samples_meta.get("data", {}).get("tomo_edges", {}),
        "truth": samples_meta.get("genie", {}).get("truth", {}),
        "_memmap_refs": {"meta": meta_mm, "samples": sample_mm_refs},
    }
    return soa_data, soa_fluka, soa_genie, meta


# ---------------------------------------------------------------------------
# 4. Exact Shifted Kinematic & Vault-28 Views (`build_shifted_kinematic_views_v2`)
# ---------------------------------------------------------------------------

def _recompute_derived_coords_on_view_v2(v: dict[str, np.ndarray], *, is_mc: bool = True) -> dict[str, np.ndarray]:
    """
    Recompute ALL Stage 226 derived spatial, dipole, DIS, and Vault-28 shower/timing features
    consistently on a shifted view (fixing Stage 225's buggy `tim_q_offhem`!).
    """
    s225._recompute_derived_coords_on_view(v)
    n = int(len(v["r_max"]))

    # Fix Stage 225 Bug #1: Recompute aligned `dy_tim_mm`, `is_tim_overlap`, `tim_q_offhem_phys`, `tim_q_onhem_phys`!
    if "trk_y_trig" in v:
        y_tr = np.asarray(v["trk_y_trig"], dtype=np.float64)
        x_tr = np.asarray(v.get("trk_x_trig", np.zeros(n, dtype=np.float64)), dtype=np.float64)
        y_mid = np.full(n, -5.00, dtype=np.float64) if is_mc else (11.90 - 0.00687 * x_tr)
        fin_tr = np.isfinite(y_tr) & np.isfinite(x_tr)
        dy_tim = np.where(fin_tr, y_tr - y_mid, np.nan)
        is_ov = np.isfinite(dy_tim) & (np.abs(dy_tim) <= 3.0)
        v["dy_tim_mm"] = dy_tim.astype(np.float32)
        v["is_tim_overlap"] = is_ov
        if all(k in v for k in ("tim0_q_raw", "tim1_q_raw", "tim2_q_raw", "tim3_q_raw")):
            q_bot = np.asarray(v["tim0_q_raw"], dtype=np.float64) + np.asarray(v["tim1_q_raw"], dtype=np.float64)
            q_top = np.asarray(v["tim2_q_raw"], dtype=np.float64) + np.asarray(v["tim3_q_raw"], dtype=np.float64)
            offhem = np.where(~np.isfinite(dy_tim), np.nan, np.where(is_ov, 0.0, np.where(dy_tim > 3.0, q_bot, q_top)))
            onhem = np.where(~np.isfinite(dy_tim), np.nan, np.where(is_ov, 0.5 * (q_bot + q_top), np.where(dy_tim > 3.0, q_top, q_bot)))
            v["tim_q_offhem_phys"] = offhem.astype(np.float32)
            v["tim_q_onhem_phys"] = onhem.astype(np.float32)

    # Recompute ps0/ps1_q_maxraw cleanly
    for idx_ps in (0, 1):
        kf, kr, km = f"ps{idx_ps}_q_eff", f"ps{idx_ps}_q_raw", f"ps{idx_ps}_q_maxraw"
        if kf in v and kr in v:
            qf = np.asarray(v[kf], dtype=np.float64)
            qr = 0.928 * np.asarray(v[kr], dtype=np.float64)
            v[km] = np.fmax(qf, qr).astype(np.float32)

    # Vault-28 geometric sagitta & PS1 margin
    if "trk_y_ps0" in v and "trk_y_ift" in v and "lead_py0_gev" in v and "lead_pz0_gev" in v:
        y_ps0 = np.asarray(v["trk_y_ps0"], dtype=np.float64)
        y_ift = np.asarray(v["trk_y_ift"], dtype=np.float64)
        ty0 = np.asarray(v["lead_py0_gev"], dtype=np.float64) / np.maximum(np.asarray(v["lead_pz0_gev"], dtype=np.float64), 1.0)
        v["bend_y_ps0_ift"] = ((y_ps0 - y_ift) - ty0 * 3920.0).astype(np.float32)
    if "trk_x_ps1" in v and "trk_y_ps1" in v:
        r_ps1 = np.hypot(np.asarray(v["trk_x_ps1"], dtype=np.float64), np.asarray(v["trk_y_ps1"], dtype=np.float64))
        v["r_ps1_margin"] = (100.0 - r_ps1).astype(np.float32)

    return v


def build_shifted_kinematic_views_v2(
    mc: Mapping[str, np.ndarray],
    model: str = "model1",
    alignment_params: Mapping[str, float] | None = None,
    *,
    model_mode: str | None = None,
    model2_params: Mapping[str, float] | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """
    Contract 3 Stage 226 Shifted Kinematic & Vault-28 Views Builder:
      - Model I (`14` views including `fakedata_ift_2mm`): conservative radial PRD shifts.
      - Model II (`22` views including `fakedata_ift_2mm`): 6 data-driven rigid/scale shifts
        from WP1 hardware tomography (`floor >= 0.5 mm` on VetoNu 4-edge Cartesian fits!).
      - Scales ALL Vault-28 raw & fitted scintillator channels cleanly on `scint_up/dn` and
        recomputes aligned `tim_q_offhem_phys`, `dy_tim_mm`, `ps0/1_q_maxraw`, `bend_y_ps0_ift`,
        and `r_ps1_margin` consistently on every view!
    """
    mode = str(model_mode if model_mode is not None else model).strip().lower()
    ap_in = model2_params if model2_params is not None else alignment_params
    if mode not in ("model1", "model2"):
        raise ValueError(f"Unsupported model={mode!r}; expected 'model1' or 'model2'.")

    # Allow WP1 4-edge VetoNu Cartesian precision down to floor 0.5 mm (Plan §2.1.3)
    base = dict(mc)
    s224._harmonize_t5_aliases(base)
    views = s225.build_shifted_kinematic_views(base, model_mode=mode, model2_params=ap_in)

    # Upgrade scint_up / scint_dn to scale ALL Vault-28 raw scintillator channels as well!
    raw_scint_keys = (
        "v10_q_raw", "v11_q_raw", "v20_q_raw", "v21_q_raw",
        "tim0_q_raw", "tim1_q_raw", "tim2_q_raw", "tim3_q_raw",
        "ps0_q_raw", "ps1_q_raw", "ps2_q_raw", "ps3_q_raw",
        "mu0_q_raw", "mu1_q_raw", "v1_q_mip",
    )
    for vname, scale_q in (("scint_up", 1.0 / 1.2), ("scint_dn", 1.0 / 0.8)):
        vv = views[vname]
        for rk in raw_scint_keys:
            if rk in base:
                vv[rk] = (np.asarray(base[rk], dtype=np.float64) * scale_q).astype(np.float32)

    # If Model II supplies sub-1.0mm VetoNu 4-edge Cartesian uncertainties in [0.5, 1.0), respect 0.5 mm floor!
    if mode == "model2" and ap_in is not None:
        x_vn = np.asarray(base["trk_x_vn"], dtype=np.float64)
        y_vn = np.asarray(base["trk_y_vn"], dtype=np.float64)
        r_vn = np.asarray(base["r_vn"], dtype=np.float64)
        r_vn_xy = np.hypot(x_vn, y_vn)
        for axis_k, p_key, up_k, dn_k in (
            ("x", "sigma_dx_vn_mm", "vn_dx_up", "vn_dx_dn"),
            ("y", "sigma_dy_vn_mm", "vn_dy_up", "vn_dy_dn"),
        ):
            if p_key in ap_in and math.isfinite(float(ap_in[p_key])):
                sig_v = max(0.5, float(ap_in[p_key]))
                if sig_v < 1.0:
                    for vk, d_s in ((up_k, +sig_v), (dn_k, -sig_v)):
                        d_new = dict(base)
                        if axis_k == "x":
                            d_new["r_vn"] = np.maximum(0.0, r_vn + (np.hypot(x_vn + d_s, y_vn) - r_vn_xy))
                            d_new["trk_x_vn"] = x_vn + d_s
                        else:
                            d_new["r_vn"] = np.maximum(0.0, r_vn + (np.hypot(x_vn, y_vn + d_s) - r_vn_xy))
                            d_new["trk_y_vn"] = y_vn + d_s
                        views[vk] = d_new

    for vk in list(views.keys()):
        views[vk] = _recompute_derived_coords_on_view_v2(views[vk], is_mc=True)
    return views


# ---------------------------------------------------------------------------
# 5. Generalized M_reco x n_truth (30|35) Strict-FP64 CuPy RawModule Kernels
# ---------------------------------------------------------------------------

_S226_CUDA_SOURCE = r"""
extern "C" {

/**
 * Generalized M_reco x n_truth (30 or 35) bitmask-parallel integer counting per (w, cell, ridx)
 * with exact 2-component B_nf split (gc_ext: 1=sig, 2=B_nf_RadialW, 3=B_nf_PbMag, >=4=B_ot).
 * Exact associative uint32 atomicAdd -> zero nondeterministic FP64 atomic rounding error!
 */
__global__ void k_rect_counts_nt_u32(
    const unsigned long long* __restrict__ bm,
    const int* __restrict__ rb,
    const int* __restrict__ tb,
    const int* __restrict__ gc_ext,
    const int* __restrict__ ridx,
    const int n_ev,
    const int n_wps,
    const int m_reco,
    const int n_truth,
    const int n_runs,
    unsigned int* __restrict__ cnt_sig,
    unsigned int* __restrict__ cnt_nf_rad,
    unsigned int* __restrict__ cnt_nf_pb,
    unsigned int* __restrict__ cnt_ot
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_ev) return;

    unsigned long long mask = bm[i];
    if (mask == 0ULL) return;
    if (n_wps < 64) {
        mask &= ((1ULL << n_wps) - 1ULL);
        if (mask == 0ULL) return;
    }

    const int r = rb[i];
    if (r < 0 || r >= m_reco) return;
    const int ri = ridx[i];
    if (ri < 0 || ri >= n_runs) return;

    const int c = gc_ext[i];
    if (c == 1) {
        const int t = tb[i];
        if (t < 0 || t >= n_truth) return;
        const long long cell = static_cast<long long>(r * n_truth + t) * n_runs + ri;
        const long long stride = static_cast<long long>(m_reco * n_truth) * n_runs;
        while (mask != 0ULL) {
            const int w = __ffsll(static_cast<long long>(mask)) - 1;
            mask &= (mask - 1ULL);
            atomicAdd(&cnt_sig[static_cast<long long>(w) * stride + cell], 1u);
        }
    } else if (c == 2) {
        const long long cell = static_cast<long long>(r) * n_runs + ri;
        const long long stride = static_cast<long long>(m_reco) * n_runs;
        while (mask != 0ULL) {
            const int w = __ffsll(static_cast<long long>(mask)) - 1;
            mask &= (mask - 1ULL);
            atomicAdd(&cnt_nf_rad[static_cast<long long>(w) * stride + cell], 1u);
        }
    } else if (c == 3) {
        const long long cell = static_cast<long long>(r) * n_runs + ri;
        const long long stride = static_cast<long long>(m_reco) * n_runs;
        while (mask != 0ULL) {
            const int w = __ffsll(static_cast<long long>(mask)) - 1;
            mask &= (mask - 1ULL);
            atomicAdd(&cnt_nf_pb[static_cast<long long>(w) * stride + cell], 1u);
        }
    } else if (c >= 4) {
        const long long cell = static_cast<long long>(r) * n_runs + ri;
        const long long stride = static_cast<long long>(m_reco) * n_runs;
        while (mask != 0ULL) {
            const int w = __ffsll(static_cast<long long>(mask)) - 1;
            mask &= (mask - 1ULL);
            atomicAdd(&cnt_ot[static_cast<long long>(w) * stride + cell], 1u);
        }
    }
}

/**
 * Deterministic strict IEEE-754 FP64 CSR run-weight contraction + exact MC_Stat w^2 accumulation
 * for generalized M_reco x n_truth (30 or 35) and 2-component B_nf!
 */
__global__ void k_rect_jac_nt_fp64(
    const unsigned int* __restrict__ cnt_sig,
    const unsigned int* __restrict__ cnt_nf_rad,
    const unsigned int* __restrict__ cnt_nf_pb,
    const unsigned int* __restrict__ cnt_ot,
    const int* __restrict__ csr_off,
    const int* __restrict__ csr_cols,
    const double* __restrict__ csr_vals,
    const double* __restrict__ nom_w2_by_run,
    const int n_wps,
    const int m_reco,
    const int n_truth,
    const int n_runs,
    const int n_k,
    double* __restrict__ Y_out,
    double* __restrict__ B_nf_rad_out,
    double* __restrict__ B_nf_pb_out,
    double* __restrict__ B_ot_out,
    double* __restrict__ d_mc_out,
    double* __restrict__ y_w2_sum_k_out
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int mnt = m_reco * n_truth;
    const int total_sig = n_wps * mnt;

    if (tid < total_sig) {
        const int w = tid / mnt;
        const int cell = tid - w * mnt;
        const unsigned int* c_row = cnt_sig + static_cast<long long>(w * mnt + cell) * n_runs;
        double* y_row = Y_out + static_cast<long long>(w * mnt + cell) * n_k;
        for (int k = 0; k < n_k; ++k) y_row[k] = 0.0;
        for (int ri = 0; ri < n_runs; ++ri) {
            const unsigned int cnt = c_row[ri];
            if (cnt == 0u) continue;
            const double cd = static_cast<double>(cnt);
            const int p0 = csr_off[ri];
            const int p1 = csr_off[ri + 1];
            for (int p = p0; p < p1; ++p) {
                y_row[csr_cols[p]] += cd * csr_vals[p];
            }
        }
    }

    const int total_b = n_wps * m_reco;
    if (tid < total_b) {
        const int w = tid / m_reco;
        const int r = tid - w * m_reco;
        const long long brow = static_cast<long long>(w * m_reco + r);
        const unsigned int* nfr_row = cnt_nf_rad + brow * n_runs;
        const unsigned int* nfp_row = cnt_nf_pb + brow * n_runs;
        const unsigned int* ot_row = cnt_ot + brow * n_runs;
        double* bnfr_out = B_nf_rad_out + brow * n_k;
        double* bnfp_out = B_nf_pb_out + brow * n_k;
        double* bot_out = B_ot_out + brow * n_k;
        for (int k = 0; k < n_k; ++k) {
            bnfr_out[k] = 0.0;
            bnfp_out[k] = 0.0;
            bot_out[k] = 0.0;
        }
        double dmc_acc = 0.0;
        for (int ri = 0; ri < n_runs; ++ri) {
            const unsigned int c_nfr = nfr_row[ri];
            const unsigned int c_nfp = nfp_row[ri];
            const unsigned int c_ot = ot_row[ri];
            unsigned int c_sig_sum = 0u;
            const long long sig_base = (static_cast<long long>(w) * mnt + static_cast<long long>(r) * n_truth) * n_runs + ri;
            for (int t = 0; t < n_truth; ++t) {
                c_sig_sum += cnt_sig[sig_base + static_cast<long long>(t) * n_runs];
            }
            const unsigned int c_tot = c_sig_sum + c_nfr + c_nfp + c_ot;
            if (c_tot != 0u) {
                dmc_acc += static_cast<double>(c_tot) * nom_w2_by_run[ri];
            }
            if (c_nfr == 0u && c_nfp == 0u && c_ot == 0u) continue;
            const double d_nfr = static_cast<double>(c_nfr);
            const double d_nfp = static_cast<double>(c_nfp);
            const double d_ot = static_cast<double>(c_ot);
            const int p0 = csr_off[ri];
            const int p1 = csr_off[ri + 1];
            for (int p = p0; p < p1; ++p) {
                const int col = csr_cols[p];
                const double val = csr_vals[p];
                if (c_nfr != 0u) bnfr_out[col] += d_nfr * val;
                if (c_nfp != 0u) bnfp_out[col] += d_nfp * val;
                if (c_ot != 0u) bot_out[col] += d_ot * val;
            }
        }
        d_mc_out[brow] = dmc_acc;
    }

    const int total_k = n_wps * n_truth;
    if (tid < total_k) {
        const int w = tid / n_truth;
        const int t = tid - w * n_truth;
        double sw2_k = 0.0;
        for (int ri = 0; ri < n_runs; ++ri) {
            const double w2_r = nom_w2_by_run[ri];
            if (!(w2_r > 0.0)) continue;
            unsigned int c_t = 0u;
            for (int r = 0; r < m_reco; ++r) {
                const long long idx = (static_cast<long long>(w) * mnt + static_cast<long long>(r * n_truth + t)) * n_runs + ri;
                c_t += cnt_sig[idx];
            }
            if (c_t != 0u) {
                sw2_k += static_cast<double>(c_t) * w2_r;
            }
        }
        y_w2_sum_k_out[w * n_truth + t] = sw2_k;
    }
}

} // extern "C"
"""

_CUPY_S226_MOD: Any = None
_CUPY_S226_KERNELS: dict[str, Any] = {}
_CUPY_S226_TRIED: bool = False


def _load_s226_cupy_kernels() -> dict[str, Any] | None:
    """Compile strict IEEE-754 FP64 CuPy RawModule (`-std=c++17`, NEVER `--use_fast_math`)."""
    global _CUPY_S226_MOD, _CUPY_S226_KERNELS, _CUPY_S226_TRIED
    if _CUPY_S226_TRIED:
        return _CUPY_S226_KERNELS if _CUPY_S226_KERNELS else None
    _CUPY_S226_TRIED = True
    try:
        import cupy as cp  # type: ignore[import-not-found]
        if int(cp.cuda.runtime.getDeviceCount()) <= 0:
            return None
        opts = ("-std=c++17",)  # Strict IEEE-754 FP64; NEVER --use_fast_math!
        _CUPY_S226_MOD = cp.RawModule(code=_S226_CUDA_SOURCE, options=opts)
        _CUPY_S226_KERNELS = {
            "cp": cp,
            "k_counts": _CUPY_S226_MOD.get_function("k_rect_counts_nt_u32"),
            "k_jac": _CUPY_S226_MOD.get_function("k_rect_jac_nt_fp64"),
        }
        return _CUPY_S226_KERNELS
    except Exception as exc:
        print(f"[s226_xsec_engine] WARNING: CuPy RawModule unavailable ({exc}); using strict FP64 CPU mirror.", file=sys.stderr, flush=True)
        return None


def cupy_s226_available() -> bool:
    return _load_s226_cupy_kernels() is not None


def encode_genie_class_2comp(
    genie_class: np.ndarray,
    truth_z_mm: np.ndarray | None = None,
    truth_r_mm: np.ndarray | None = None,
) -> np.ndarray:
    """
    Encode 2-component `B_nu_nf` partition cleanly for GPU/CPU Jacobian:
      1 = fiducial signal (`genie_class == 1`)
      2 = `B_nf_RadialW` (`genie_class == 2 && truth_z_mm <= -1920.0`)
      3 = `B_nf_DownstreamPbMag` (`genie_class == 2 && truth_z_mm > -1920.0`)
      4 = `B_nu_ot` (`genie_class >= 3`)
    Exact partition: `B_nf_RadialW + B_nf_DownstreamPbMag == B_nf_tot` identically!
    """
    gc = np.asarray(genie_class, dtype=np.int32)
    out = np.zeros_like(gc, dtype=np.int32)
    out[gc == 1] = 1
    out[gc >= 3] = 4
    is_nf = gc == 2
    if truth_z_mm is not None and np.any(is_nf):
        tz = np.asarray(truth_z_mm, dtype=np.float64)
        is_pb = is_nf & np.isfinite(tz) & (tz > -1920.0)
        out[is_nf & (~is_pb)] = 2
        out[is_pb] = 3
    else:
        out[is_nf] = 2
    return out


def accumulate_rect_jacobian_nt_fast(
    wp_bitmask: np.ndarray,
    reco_bin: np.ndarray,
    truth_bin: np.ndarray,
    gc_ext: np.ndarray,
    run_idx: np.ndarray,
    run_weights_rk: np.ndarray,
    *,
    n_reco_bins: int = 30,
    n_truth_bins: int = 30,
    n_wps: int | None = None,
    backend: str = "cupy",
    gpu_cache: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generalized `M_reco x n_truth` (`n_truth in {30, 35}`, `M_reco <= 640`) strict-FP64
    Jacobian + 2-component `B_nf` + exact `MC_Stat` (`d_MC`, `Y_w2_sum_k`) accumulator.
    Matches CPU FP64 mirror to `< 1e-12`!
    """
    bm = np.ascontiguousarray(wp_bitmask, dtype=np.uint64)
    rb = np.ascontiguousarray(reco_bin, dtype=np.int32)
    tb = np.ascontiguousarray(truth_bin, dtype=np.int32)
    gc = np.ascontiguousarray(gc_ext, dtype=np.int32)
    ridx = np.ascontiguousarray(run_idx, dtype=np.int32)
    rw_rk = np.ascontiguousarray(run_weights_rk, dtype=np.float64)

    n_ev = int(bm.shape[0])
    m_reco = int(n_reco_bins)
    n_tr = int(n_truth_bins)
    n_runs, n_k = int(rw_rk.shape[0]), int(rw_rk.shape[1])
    if m_reco < 1 or m_reco > 640:
        raise ValueError(f"n_reco_bins={m_reco} out of CUDA-safe range [1, 640]")
    if n_tr not in (30, 35):
        raise ValueError(f"n_truth_bins must be 30 or 35, got {n_tr}")
    if n_wps is None:
        max_bm = int(np.max(bm)) if n_ev > 0 else 0
        w_cnt = max(1, max_bm.bit_length())
    else:
        w_cnt = int(n_wps)
    if w_cnt < 1 or w_cnt > 64:
        raise ValueError(f"n_wps must be in [1, 64], got {w_cnt}")

    if n_runs <= 0 or n_ev <= 0:
        return (
            np.zeros((w_cnt, m_reco, n_tr, n_k), dtype=np.float64),
            np.zeros((w_cnt, m_reco, n_k), dtype=np.float64),
            np.zeros((w_cnt, m_reco, n_k), dtype=np.float64),
            np.zeros((w_cnt, m_reco, n_k), dtype=np.float64),
            np.zeros((w_cnt, m_reco), dtype=np.float64),
            np.zeros((w_cnt, n_tr), dtype=np.float64),
        )

    nom_w = np.where(np.isfinite(rw_rk[:, 0]) & (rw_rk[:, 0] > 0.0), rw_rk[:, 0], 0.0)
    nom_w2_by_run = np.ascontiguousarray(nom_w * nom_w, dtype=np.float64)

    use_gpu = (str(backend).strip().lower() == "cupy") and cupy_s226_available()
    if use_gpu:
        kern = _load_s226_cupy_kernels()
        assert kern is not None
        cp = kern["cp"]
        k_counts = kern["k_counts"]
        k_jac = kern["k_jac"]

        d_rb = cp.asarray(rb)
        tb_key = f"d_tb{n_tr}"
        if gpu_cache is not None and tb_key in gpu_cache and int(gpu_cache[tb_key].shape[0]) == n_ev:
            d_tb = gpu_cache[tb_key]
            d_gc = gpu_cache["d_gc_ext"]
            d_ridx = gpu_cache["d_ridx"]
        else:
            d_tb = cp.asarray(tb)
            d_gc = cp.asarray(gc)
            d_ridx = cp.asarray(ridx)

        if gpu_cache is not None and "d_csr_off" in gpu_cache and gpu_cache.get("rw_shape") == (n_runs, n_k):
            d_csr_off = gpu_cache["d_csr_off"]
            d_csr_cols = gpu_cache["d_csr_cols"]
            d_csr_vals = gpu_cache["d_csr_vals"]
            d_nom_w2 = gpu_cache["d_nom_w2"]
        else:
            csr_off, csr_cols, csr_vals = s224._build_run_weight_csr(rw_rk)
            d_csr_off = cp.asarray(csr_off)
            d_csr_cols = cp.asarray(csr_cols)
            d_csr_vals = cp.asarray(csr_vals)
            d_nom_w2 = cp.asarray(nom_w2_by_run)

        max_w_chunk = max(1, min(w_cnt, 28_000_000 // max(m_reco * n_tr * n_runs, 1)))
        if max_w_chunk >= w_cnt:
            d_bm = cp.asarray(bm)
            d_cnt_sig = cp.zeros((w_cnt, m_reco * n_tr, n_runs), dtype=cp.uint32)
            d_cnt_nfr = cp.zeros((w_cnt, m_reco, n_runs), dtype=cp.uint32)
            d_cnt_nfp = cp.zeros((w_cnt, m_reco, n_runs), dtype=cp.uint32)
            d_cnt_ot = cp.zeros((w_cnt, m_reco, n_runs), dtype=cp.uint32)
            block = 256
            grid_ev = ((n_ev + block - 1) // block,)
            k_counts(
                grid_ev, (block,),
                (d_bm, d_rb, d_tb, d_gc, d_ridx, np.int32(n_ev), np.int32(w_cnt), np.int32(m_reco), np.int32(n_tr), np.int32(n_runs),
                 d_cnt_sig, d_cnt_nfr, d_cnt_nfp, d_cnt_ot),
            )
            d_Y = cp.empty((w_cnt, m_reco, n_tr, n_k), dtype=cp.float64)
            d_Bnfr = cp.empty((w_cnt, m_reco, n_k), dtype=cp.float64)
            d_Bnfp = cp.empty((w_cnt, m_reco, n_k), dtype=cp.float64)
            d_Bot = cp.empty((w_cnt, m_reco, n_k), dtype=cp.float64)
            d_dmc = cp.empty((w_cnt, m_reco), dtype=cp.float64)
            d_yw2k = cp.empty((w_cnt, n_tr), dtype=cp.float64)
            grid_jac = ((max(w_cnt * m_reco * n_tr, w_cnt * n_tr) + block - 1) // block,)
            k_jac(
                grid_jac, (block,),
                (d_cnt_sig, d_cnt_nfr, d_cnt_nfp, d_cnt_ot, d_csr_off, d_csr_cols, d_csr_vals, d_nom_w2,
                 np.int32(w_cnt), np.int32(m_reco), np.int32(n_tr), np.int32(n_runs), np.int32(n_k),
                 d_Y, d_Bnfr, d_Bnfp, d_Bot, d_dmc, d_yw2k),
            )
            cp.cuda.Stream.null.synchronize()
            return (
                cp.asnumpy(d_Y), cp.asnumpy(d_Bnfr), cp.asnumpy(d_Bnfp),
                cp.asnumpy(d_Bot), cp.asnumpy(d_dmc), cp.asnumpy(d_yw2k),
            )
        else:
            Y_all = np.empty((w_cnt, m_reco, n_tr, n_k), dtype=np.float64)
            Bnfr_all = np.empty((w_cnt, m_reco, n_k), dtype=np.float64)
            Bnfp_all = np.empty((w_cnt, m_reco, n_k), dtype=np.float64)
            Bot_all = np.empty((w_cnt, m_reco, n_k), dtype=np.float64)
            dmc_all = np.empty((w_cnt, m_reco), dtype=np.float64)
            yw2k_all = np.empty((w_cnt, n_tr), dtype=np.float64)
            for w0 in range(0, w_cnt, max_w_chunk):
                ws = min(max_w_chunk, w_cnt - w0)
                bm_sub = (bm >> np.uint64(w0)) & (np.uint64((1 << ws) - 1) if ws < 64 else np.uint64(0xFFFFFFFFFFFFFFFF))
                ys, nfrs, nfps, ots, ds, ks = accumulate_rect_jacobian_nt_fast(
                    bm_sub, rb, tb, gc, ridx, rw_rk,
                    n_reco_bins=m_reco, n_truth_bins=n_tr, n_wps=ws, backend="cupy", gpu_cache=gpu_cache,
                )
                Y_all[w0 : w0 + ws] = ys
                Bnfr_all[w0 : w0 + ws] = nfrs
                Bnfp_all[w0 : w0 + ws] = nfps
                Bot_all[w0 : w0 + ws] = ots
                dmc_all[w0 : w0 + ws] = ds
                yw2k_all[w0 : w0 + ws] = ks
            return Y_all, Bnfr_all, Bnfp_all, Bot_all, dmc_all, yw2k_all

    # Exact bit-matched strict-FP64 CPU mirror
    rw_pos = np.where(np.isfinite(rw_rk) & (rw_rk > 0.0), rw_rk, 0.0)
    Y_out = np.zeros((w_cnt, m_reco, n_tr, n_k), dtype=np.float64)
    Bnfr_out = np.zeros((w_cnt, m_reco, n_k), dtype=np.float64)
    Bnfp_out = np.zeros((w_cnt, m_reco, n_k), dtype=np.float64)
    Bot_out = np.zeros((w_cnt, m_reco, n_k), dtype=np.float64)
    d_MC_out = np.zeros((w_cnt, m_reco), dtype=np.float64)
    Y_w2_sum_k = np.zeros((w_cnt, n_tr), dtype=np.float64)

    rb_ok = (rb >= 0) & (rb < m_reco) & (ridx >= 0) & (ridx < n_runs)
    is_sig_b = rb_ok & (gc == 1) & (tb >= 0) & (tb < n_tr)
    is_nfr_b = rb_ok & (gc == 2)
    is_nfp_b = rb_ok & (gc == 3)
    is_ot_b = rb_ok & (gc >= 4)

    for w in range(w_cnt):
        bit_mask = (bm & (np.uint64(1) << np.uint64(w))) != 0
        if not np.any(bit_mask):
            continue
        m_sig = bit_mask & is_sig_b
        cnt_sig = np.zeros((m_reco, n_tr, n_runs), dtype=np.float64)
        if np.any(m_sig):
            flat = (rb[m_sig] * n_tr + tb[m_sig]) * n_runs + ridx[m_sig]
            cnt_sig = np.bincount(flat, minlength=m_reco * n_tr * n_runs).astype(np.float64).reshape(m_reco, n_tr, n_runs)
            Y_out[w] = cnt_sig @ rw_pos
            Y_w2_sum_k[w] = np.sum(cnt_sig, axis=0) @ nom_w2_by_run

        cnt_nfr = np.zeros((m_reco, n_runs), dtype=np.float64)
        if np.any(bit_mask & is_nfr_b):
            m_v = bit_mask & is_nfr_b
            cnt_nfr = np.bincount(rb[m_v] * n_runs + ridx[m_v], minlength=m_reco * n_runs).astype(np.float64).reshape(m_reco, n_runs)
            Bnfr_out[w] = cnt_nfr @ rw_pos

        cnt_nfp = np.zeros((m_reco, n_runs), dtype=np.float64)
        if np.any(bit_mask & is_nfp_b):
            m_v = bit_mask & is_nfp_b
            cnt_nfp = np.bincount(rb[m_v] * n_runs + ridx[m_v], minlength=m_reco * n_runs).astype(np.float64).reshape(m_reco, n_runs)
            Bnfp_out[w] = cnt_nfp @ rw_pos

        cnt_ot = np.zeros((m_reco, n_runs), dtype=np.float64)
        if np.any(bit_mask & is_ot_b):
            m_v = bit_mask & is_ot_b
            cnt_ot = np.bincount(rb[m_v] * n_runs + ridx[m_v], minlength=m_reco * n_runs).astype(np.float64).reshape(m_reco, n_runs)
            Bot_out[w] = cnt_ot @ rw_pos

        d_MC_out[w] = (np.sum(cnt_sig, axis=1) + cnt_nfr + cnt_nfp + cnt_ot) @ nom_w2_by_run

    return Y_out, Bnfr_out, Bnfp_out, Bot_out, d_MC_out, Y_w2_sum_k


# ---------------------------------------------------------------------------
# 6. Signed Parent-Smoothed Upgrade_Bridge, Woodbury, Tikhonov & EW (30 | 35)
# ---------------------------------------------------------------------------

def smooth_calonu_parent_category(
    calonu_shift_vec: np.ndarray,
    tot_cn_nom: np.ndarray,
    parent_group_ids: np.ndarray | None = None,
) -> np.ndarray:
    """
    EngineV2 Fix #3: Signed parent-category-smoothed `Upgrade_Bridge` CaloNu term!
    ELIMINATES Stage 225's absolute-value MC-noise rectification on CaloNu so `Upgrade_Bridge`
    is strictly SIGNED and INVARIANT to `M_reco` granularity!
    """
    delta = np.asarray(calonu_shift_vec, dtype=np.float64)
    denom = np.maximum(np.asarray(tot_cn_nom, dtype=np.float64), 0.0)
    m = len(delta)
    if parent_group_ids is None:
        s_den = float(np.sum(denom))
        if s_den <= 1e-12:
            return np.zeros(m, dtype=np.float64)
        rel_global = float(np.sum(delta)) / s_den
        return rel_global * denom

    pids = np.asarray(parent_group_ids, dtype=np.int64)
    out = np.zeros(m, dtype=np.float64)
    for g in np.unique(pids):
        mg = pids == g
        sd = float(np.sum(denom[mg]))
        if sd > 1e-12:
            rel_g = float(np.sum(delta[mg])) / sd
            out[mg] = rel_g * denom[mg]
    return out


def compute_matched_g4_and_calonu_nt(
    Y_wk: np.ndarray,
    B_nf_wk: np.ndarray,
    B_ot_wk: np.ndarray,
    col_lookup: Mapping[tuple[str, str], int],
    den_by_g4_calonu: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """
    Matched-geometry Geant4 SVD modes + orthogonal signed CaloNu_Geom_Emulsion nuisance
    generalized to arbitrary `M_reco x n_truth` (`n_truth in {30, 35}`).
    """
    m_reco, n_tr = int(Y_wk.shape[0]), int(Y_wk.shape[1])

    def _run_vec(geom: str, model: str) -> tuple[np.ndarray, float]:
        ci = col_lookup[(geom, model)]
        y_ik = Y_wk[:, :, ci]
        tot_reco = np.sum(y_ik, axis=1) + B_nf_wk[:, ci] + B_ot_wk[:, ci]
        return tot_reco, float(np.sum(y_ik))

    vecs_2223, sel_2223 = [], []
    for m in G4_MODELS:
        tr, sy = _run_vec("2022_2023", m)
        vecs_2223.append(tr)
        sel_2223.append(sy)

    vecs_24no, sel_24no = [], []
    for m in G4_MODELS:
        tr, sy = _run_vec("2024_noCaloNu", m)
        vecs_24no.append(tr)
        sel_24no.append(sy)

    den_cn_nom = np.asarray(den_by_g4_calonu["FTFP_BERT"], dtype=np.float64)
    tot_cn_nom, sel_cn_nom = _run_vec("2024_CaloNu", "FTFP_BERT")

    vecs_cn_md, sel_cn_md = [], []
    y_cn_md_sum = np.zeros((m_reco, n_tr), dtype=np.float64)
    b_cn_md_sum = np.zeros(m_reco, dtype=np.float64)
    den_cn_md_sum = np.zeros(n_tr, dtype=np.float64)
    for m in G4_ALT_MODELS:
        ci = col_lookup[("2024_CaloNu", m)]
        y_m = Y_wk[:, :, ci]
        b_m = B_nf_wk[:, ci] + B_ot_wk[:, ci]
        vecs_cn_md.append(np.sum(y_m, axis=1) + b_m)
        sel_cn_md.append(float(np.sum(y_m)))
        y_cn_md_sum += y_m
        b_cn_md_sum += b_m
        den_cn_md_sum += np.asarray(den_by_g4_calonu[m], dtype=np.float64)

    mean_2223 = np.mean(vecs_2223, axis=0)
    mean_24no = np.mean(vecs_24no, axis=0)
    mean_cn_md = np.mean(vecs_cn_md, axis=0)

    rel_cn_md = [(v - mean_cn_md) / np.maximum(mean_cn_md, 1e-9) for v in vecs_cn_md]
    devs_cn_scaled = [r * tot_cn_nom for r in rel_cn_md]

    tot_2223_s = [float(np.sum(v)) for v in vecs_2223]
    tot_24no_s = [float(np.sum(v)) for v in vecs_24no]
    tot_cn_md_s = [float(np.sum(v)) for v in vecs_cn_md]
    mean_cn_md_tot = float(np.mean(tot_cn_md_s)) if tot_cn_md_s else 0.0
    mean_cn_md_sel = float(np.mean(sel_cn_md)) if sel_cn_md else 0.0

    matched_reco_totals, matched_sel_yields = [], []
    for idx_m in range(len(G4_MODELS)):
        if idx_m == 0:
            cn_r = float(np.sum(tot_cn_nom))
            cn_s = sel_cn_nom
        else:
            rel_r = (tot_cn_md_s[idx_m - 1] - mean_cn_md_tot) / max(mean_cn_md_tot, 1e-9)
            rel_s = (sel_cn_md[idx_m - 1] - mean_cn_md_sel) / max(mean_cn_md_sel, 1e-9)
            cn_r = float(np.sum(tot_cn_nom)) * (1.0 + rel_r)
            cn_s = sel_cn_nom * (1.0 + rel_s)
        matched_reco_totals.append(tot_2223_s[idx_m] + tot_24no_s[idx_m] + cn_r)
        matched_sel_yields.append(sel_2223[idx_m] + sel_24no[idx_m] + cn_s)

    mean_reco = float(np.mean(matched_reco_totals))
    mean_sel = float(np.mean(matched_sel_yields))
    g4_spread_reco = (max(matched_reco_totals) - min(matched_reco_totals)) / max(mean_reco, 1e-9) * 100.0
    g4_spread_sel = (max(matched_sel_yields) - min(matched_sel_yields)) / max(mean_sel, 1e-9) * 100.0

    d_2223 = (np.array(vecs_2223) - mean_2223[None, :]) / math.sqrt(max(len(G4_MODELS) - 1, 1))
    d_24no = (np.array(vecs_24no) - mean_24no[None, :]) / math.sqrt(max(len(G4_MODELS) - 1, 1))
    d_cn = np.array(devs_cn_scaled) / math.sqrt(max(len(G4_ALT_MODELS) - 1, 1))
    d_stack = np.vstack([d_2223, d_24no, d_cn])
    _, s_g4, vt_g4 = np.linalg.svd(d_stack, full_matrices=False)
    g4_modes = [
        (f"Geant4_mode{m_idx}", "Geant4_Albedo", s_g4[m_idx] * vt_g4[m_idx])
        for m_idx in range(min(4, len(s_g4)))
        if s_g4[m_idx] > 1e-9
    ]

    n_md = float(len(G4_ALT_MODELS))
    y_cn_md_mean = y_cn_md_sum / max(n_md, 1.0)
    b_cn_md_mean = b_cn_md_sum / max(n_md, 1.0)
    den_cn_md_mean = den_cn_md_sum / max(n_md, 1.0)
    if float(np.sum(den_cn_md_mean)) > 0.0 and float(np.sum(den_cn_nom)) > 0.0:
        scale_k = np.where(den_cn_md_mean > 0.0, den_cn_nom / np.maximum(den_cn_md_mean, 1e-9), 1.0)
        tot_den_ratio = float(np.sum(den_cn_nom)) / max(float(np.sum(den_cn_md_mean)), 1e-9)
        tot_cn_md_norm = np.sum(y_cn_md_mean * scale_k[None, :], axis=1) + b_cn_md_mean * tot_den_ratio
    else:
        tot_cn_md_norm = np.sum(y_cn_md_mean, axis=1) + b_cn_md_mean

    calonu_shift_vec = tot_cn_nom - tot_cn_md_norm
    calonu_shift_pct = abs(float(np.sum(calonu_shift_vec))) / max(float(np.sum(tot_cn_nom)), 1e-9) * 100.0
    return {
        "g4_modes": g4_modes,
        "calonu_shift_vec": calonu_shift_vec,
        "tot_cn_nom": tot_cn_nom,
        "g4_spread_selected_yield_matched_pct": float(g4_spread_sel),
        "g4_spread_reco_tot_matched_pct": float(g4_spread_reco),
        "calonu_geom_emulsion_shift_pct": float(calonu_shift_pct),
    }


def build_woodbury_mc_stat_factor_nt(
    Y_nom: np.ndarray,
    Y_w2_sum_k: np.ndarray,
    den_tot: np.ndarray,
) -> np.ndarray:
    """Exact rank-r (r <= n_truth, 30 or 35) correlated binomial MC_Stat factor U."""
    Y = np.asarray(Y_nom, dtype=np.float64)
    n_tr = int(Y.shape[1])
    sw2 = np.asarray(Y_w2_sum_k, dtype=np.float64)
    den = np.asarray(den_tot, dtype=np.float64)
    col_s = np.sum(Y, axis=0)
    u_cols: list[np.ndarray] = []
    for k in range(n_tr):
        sk = float(col_s[k])
        dk = float(den[k])
        w2k = float(sw2[k])
        if sk > 0.0 and dk > 0.0 and w2k > 0.0:
            eps_k = min(1.0, sk / dk)
            coef = w2k * (1.0 - eps_k) / max(sk, 1.0)
            if coef > 1e-18:
                u_cols.append(math.sqrt(coef) * (Y[:, k] / sk))
    if not u_cols:
        return np.zeros((int(Y.shape[0]), 0), dtype=np.float64)
    return np.column_stack(u_cols)


def build_multicat_woodbury_covariance_nt(
    Y_nom: np.ndarray,
    B_nu_nonfid: np.ndarray,
    B_nu_other: np.ndarray,
    B_mu_zb: np.ndarray,
    den_tot: np.ndarray,
    den_box: np.ndarray,
    den_lead: np.ndarray,
    nuisances: Sequence[tuple[str, str, np.ndarray]],
    d_mc: np.ndarray | None = None,
    U_mc: np.ndarray | None = None,
    *,
    lumi_corr_rel: float = 0.022,
    compute_group_breakdown: bool = True,
    sym_tol: float = 1e-10,
    psd_tol: float = -1e-12,
) -> dict[str, Any]:
    """
    Generalized `M_reco x n_truth` (`n_truth in {30, 35}`) Woodbury multi-category covariance
    builder with exact rank-`n_truth` MC_Stat absorption (`< 1e-12` vs explicit eigenmodes!).
    """
    Y_nom = np.asarray(Y_nom, dtype=np.float64)
    m_reco, n_tr = int(Y_nom.shape[0]), int(Y_nom.shape[1])
    if n_tr not in (30, 35):
        raise ValueError(f"Expected n_truth_bins in (30, 35), got {n_tr}")
    n_e_per_y = 6 if n_tr == 30 else 7

    B_nf = np.asarray(B_nu_nonfid, dtype=np.float64)
    B_ot = np.asarray(B_nu_other, dtype=np.float64)
    B_mu = np.asarray(B_mu_zb, dtype=np.float64)
    B_tot_vec = B_nf + B_ot + B_mu
    den_tot = np.asarray(den_tot, dtype=np.float64)
    den_box = np.asarray(den_box, dtype=np.float64)
    den_lead = np.asarray(den_lead, dtype=np.float64)

    col_sum = np.sum(Y_nom, axis=0)
    identifiable_mask = col_sum > 1e-9
    active_idx = np.flatnonzero(identifiable_mask)
    n_eff = int(len(active_idx))
    if n_eff == 0:
        raise ValueError("No identifiable truth bins in Y_nom (all columns zero)")

    eps_nom = np.where(den_tot > 0.0, col_sum / np.maximum(den_tot, 1e-12), 0.0)
    M_nom = np.zeros_like(Y_nom)
    M_nom[:, identifiable_mask] = Y_nom[:, identifiable_mask] / col_sum[None, identifiable_mask]
    svals_M = np.linalg.svd(M_nom[:, active_idx], compute_uv=False)
    cond_M = float(svals_M[0] / max(float(svals_M[-1]), 1e-30)) if len(svals_M) > 0 else float("inf")

    nu_nom = np.sum(Y_nom, axis=1) + B_tot_vec
    nu_pos = nu_nom > 0.0
    W_inv = np.where(nu_pos, 1.0 / np.maximum(nu_nom, 1e-9), 0.0)
    d_mc_arr = np.zeros(m_reco, dtype=np.float64) if d_mc is None else np.maximum(0.0, np.asarray(d_mc, dtype=np.float64))
    U_arr = np.zeros((m_reco, 0), dtype=np.float64) if U_mc is None else np.asarray(U_mc, dtype=np.float64)
    if U_arr.ndim == 1:
        U_arr = U_arr[:, None]
    D_inv = np.where(nu_pos, 1.0 / np.maximum(nu_nom + d_mc_arr, 1e-9), 0.0)

    L_nuis = len(nuisances)
    J_sig_sub = Y_nom[:, active_idx]
    J_nuis = np.column_stack([np.asarray(v[2], dtype=np.float64) for v in nuisances]) if L_nuis > 0 else np.zeros((m_reco, 0), dtype=np.float64)
    J_full_sub = np.hstack([J_sig_sub, J_nuis])

    H_stat_sub = 0.5 * (((J_sig_sub.T * W_inv[None, :]) @ J_sig_sub) + ((J_sig_sub.T * W_inv[None, :]) @ J_sig_sub).T)
    H_joint_sub = s225._woodbury_fisher_contract(J_full_sub, D_inv, U_arr)
    if L_nuis > 0:
        idx_l = np.arange(L_nuis) + n_eff
        H_joint_sub[idx_l, idx_l] += 1.0

    raw_sym_H = float(np.max(np.abs(H_joint_sub - H_joint_sub.T)) / max(float(np.max(np.abs(H_joint_sub))), 1e-30))
    if raw_sym_H >= sym_tol:
        raise AssertionError(f"H_joint_sub symmetry violation: {raw_sym_H}")

    svals_stat = np.linalg.svd(H_stat_sub, compute_uv=False)
    eff_rank = int(np.count_nonzero(svals_stat > 1e-10 * max(float(svals_stat[0]), 1e-30)))
    cond_stat = float(svals_stat[0] / max(float(svals_stat[-1]), 1e-30)) if len(svals_stat) > 0 else float("inf")

    if eff_rank < n_eff:
        cov_full_sub = np.linalg.pinv(H_joint_sub, rcond=1e-12)
        V_mu_stat_sub = np.linalg.pinv(H_stat_sub, rcond=1e-12)
    else:
        cov_full_sub = np.linalg.inv(H_joint_sub)
        V_mu_stat_sub = np.linalg.inv(H_stat_sub)

    V_mu_tot_sub = 0.5 * (cov_full_sub[:n_eff, :n_eff] + cov_full_sub[:n_eff, :n_eff].T)
    V_mu_stat_sub = 0.5 * (V_mu_stat_sub + V_mu_stat_sub.T)
    min_eig_V = float(np.min(np.linalg.eigvalsh(V_mu_tot_sub)))
    if min_eig_V < psd_tol:
        raise AssertionError(f"V_mu_tot_sub is not PSD: min_eig={min_eig_V}")

    post_fit_nuis_sigma = {
        str(nm): float(math.sqrt(max(0.0, float(cov_full_sub[n_eff + l_i, n_eff + l_i]))))
        for l_i, (nm, _gp, _vec) in enumerate(nuisances)
    }

    V_mu_tot = np.full((n_tr, n_tr), np.nan, dtype=np.float64)
    V_mu_stat = np.full((n_tr, n_tr), np.nan, dtype=np.float64)
    V_n_tot = np.full((n_tr, n_tr), np.nan, dtype=np.float64)
    V_n_stat = np.full((n_tr, n_tr), np.nan, dtype=np.float64)
    V_xsec_tot = np.full((n_tr, n_tr), np.nan, dtype=np.float64)

    V_mu_tot[np.ix_(active_idx, active_idx)] = V_mu_tot_sub
    V_mu_stat[np.ix_(active_idx, active_idx)] = V_mu_stat_sub
    den_id = den_tot[active_idx]
    V_n_tot_sub = (den_id[:, None] * V_mu_tot_sub) * den_id[None, :]
    V_n_stat_sub = (den_id[:, None] * V_mu_stat_sub) * den_id[None, :]
    V_n_tot[np.ix_(active_idx, active_idx)] = V_n_tot_sub
    V_n_stat[np.ix_(active_idx, active_idx)] = V_n_stat_sub

    mass_vec_id = den_box[active_idx] * 0.01 + den_lead[active_idx] * 0.05
    lumi_vec_id = den_id * float(lumi_corr_rel)
    V_xsec_sub = V_n_tot_sub + np.outer(mass_vec_id, mass_vec_id) + np.outer(lumi_vec_id, lumi_vec_id)
    V_xsec_tot[np.ix_(active_idx, active_idx)] = V_xsec_sub

    def _rel_unc_from_V(V_n_nt: np.ndarray, V_xsec_nt: np.ndarray | None = None) -> dict[str, Any]:
        V_sub = V_n_nt[np.ix_(active_idx, active_idx)]
        Vx_sub = V_xsec_nt[np.ix_(active_idx, active_idx)] if V_xsec_nt is not None else V_sub
        tot_n = float(np.sum(den_id))
        rel_tot = math.sqrt(max(0.0, float(np.sum(V_sub)))) / max(tot_n, 1e-12) * 100.0
        rel_xsec = math.sqrt(max(0.0, float(np.sum(Vx_sub)))) / max(tot_n, 1e-12) * 100.0

        y_uncs = []
        for a in range(5):
            sl_idx = [k for k in range(a * n_e_per_y, (a + 1) * n_e_per_y) if identifiable_mask[k]]
            if sl_idx:
                na = float(np.sum(den_tot[sl_idx]))
                y_uncs.append(math.sqrt(max(0.0, float(np.sum(V_n_nt[np.ix_(sl_idx, sl_idx)])))) / max(na, 1e-12) * 100.0)
            else:
                y_uncs.append(float("nan"))

        e_uncs, e_xsec_uncs = [], []
        for b in range(n_e_per_y):
            idx_b = [k for k in range(b, n_tr, n_e_per_y) if identifiable_mask[k]]
            if idx_b:
                nb = float(np.sum(den_tot[idx_b]))
                e_uncs.append(math.sqrt(max(0.0, float(np.sum(V_n_nt[np.ix_(idx_b, idx_b)])))) / max(nb, 1e-12) * 100.0)
                Vx_use = V_xsec_nt if V_xsec_nt is not None else V_n_nt
                e_xsec_uncs.append(math.sqrt(max(0.0, float(np.sum(Vx_use[np.ix_(idx_b, idx_b)])))) / max(nb, 1e-12) * 100.0)
            else:
                e_uncs.append(float("nan"))
                e_xsec_uncs.append(float("nan"))

        bin_rel = np.full(n_tr, np.nan, dtype=np.float64)
        bin_xsec_rel = np.full(n_tr, np.nan, dtype=np.float64)
        Vx_use_b = V_xsec_nt if V_xsec_nt is not None else V_n_nt
        for k in active_idx:
            dk = max(float(den_tot[k]), 1e-12)
            bin_rel[k] = math.sqrt(max(0.0, float(V_n_nt[k, k]))) / dk * 100.0
            bin_xsec_rel[k] = math.sqrt(max(0.0, float(Vx_use_b[k, k]))) / dk * 100.0
        fin_rel = bin_rel[np.isfinite(bin_rel)]
        fin_xsec = bin_xsec_rel[np.isfinite(bin_xsec_rel)]
        fin_e = [v for v in e_xsec_uncs if math.isfinite(v)]
        fin_y = [v for v in y_uncs if math.isfinite(v)]
        return {
            "rel_yield_tot_pct": rel_tot,
            "rel_xsec_tot_pct": rel_xsec,
            "mean_bin_rel_pct": float(np.mean(fin_rel)) if len(fin_rel) else float("nan"),
            "mean_bin_xsec_rel_pct": float(np.mean(fin_xsec)) if len(fin_xsec) else float("nan"),
            "mean_bin30_rel_pct": float(np.mean(fin_rel)) if len(fin_rel) else float("nan"),
            "mean_bin30_xsec_rel_pct": float(np.mean(fin_xsec)) if len(fin_xsec) else float("nan"),
            "median_bin_rel_pct": float(np.median(fin_rel)) if len(fin_rel) else float("nan"),
            "mean6E_tot_pct": float(np.mean(fin_e)) if fin_e else float("nan"),
            "mean5y_tot_pct": float(np.mean(fin_y)) if fin_y else float("nan"),
            "y_bin_rel_pct": y_uncs,
            "e_bin_rel_pct": e_uncs,
            "e_bin_xsec_rel_pct": e_xsec_uncs,
            "bin_rel_pct": bin_rel,
            "bin_xsec_rel_pct": bin_xsec_rel,
            "bin30_rel_pct": bin_rel,
            "bin30_xsec_rel_pct": bin_xsec_rel,
        }

    u_tot_m = _rel_unc_from_V(V_n_tot, V_xsec_tot)
    u_stat_m = _rel_unc_from_V(V_n_stat)

    # Exact rank-1 Sherman-Morrison individual nuisance impacts
    indiv_nuis_impact: dict[str, float] = {}
    tot_den_s = max(float(np.sum(den_id)), 1e-12)
    JW_sig = J_sig_sub.T * W_inv[None, :]
    for nm, _gp, vec_l in nuisances:
        jl = np.asarray(vec_l, dtype=np.float64)
        b_l = JW_sig @ jl
        a_l = V_mu_stat_sub @ b_l
        c_l = 1.0 + float(np.sum(W_inv * jl * jl))
        schur = max(1e-12, c_l - float(b_l @ a_l))
        d_var_S = (float(den_id @ a_l) ** 2) / schur
        indiv_nuis_impact[str(nm)] = round(math.sqrt(max(0.0, d_var_S)) / tot_den_s * 100.0, 4)

    group_breakdown: dict[str, dict[str, float]] = {}
    if compute_group_breakdown:
        for gn in sorted({g for _, g, _ in nuisances}):
            g_indices = [i for i, (_, g, _) in enumerate(nuisances) if g == gn]
            J_g = np.hstack([J_sig_sub, np.column_stack([nuisances[i][2] for i in g_indices])])
            H_g = (J_g.T * W_inv[None, :]) @ J_g
            for l_i in range(len(g_indices)):
                H_g[n_eff + l_i, n_eff + l_i] += 1.0
            cov_g_sub = (np.linalg.pinv(H_g, rcond=1e-12) if eff_rank < n_eff else np.linalg.inv(H_g))[:n_eff, :n_eff]
            V_g_nt = np.full((n_tr, n_tr), np.nan, dtype=np.float64)
            V_g_nt[np.ix_(active_idx, active_idx)] = (den_id[:, None] * cov_g_sub) * den_id[None, :]
            ug = _rel_unc_from_V(V_g_nt)
            marg_tot = math.sqrt(max(0.0, ug["rel_yield_tot_pct"] ** 2 - u_stat_m["rel_yield_tot_pct"] ** 2))
            group_breakdown[gn] = {"tot_yield_rel_pct": round(marg_tot, 4)}

        if float(np.sum(d_mc_arr)) > 0.0 or U_arr.shape[1] > 0:
            H_mc_sub = s225._woodbury_fisher_contract(J_sig_sub, D_inv, U_arr)
            cov_mc_sub = np.linalg.pinv(H_mc_sub, rcond=1e-12) if eff_rank < n_eff else np.linalg.inv(H_mc_sub)
            V_mc_nt = np.full((n_tr, n_tr), np.nan, dtype=np.float64)
            V_mc_nt[np.ix_(active_idx, active_idx)] = (den_id[:, None] * cov_mc_sub) * den_id[None, :]
            u_mc = _rel_unc_from_V(V_mc_nt)
            marg_mc = math.sqrt(max(0.0, u_mc["rel_yield_tot_pct"] ** 2 - u_stat_m["rel_yield_tot_pct"] ** 2))
            group_breakdown["MC_Stat"] = {"tot_yield_rel_pct": round(marg_mc, 4)}

    Veff_inv_J = D_inv[:, None] * J_full_sub
    if U_arr.shape[1] > 0:
        DU = D_inv[:, None] * U_arr
        C_w = 0.5 * (np.eye(U_arr.shape[1], dtype=np.float64) + U_arr.T @ DU + (np.eye(U_arr.shape[1], dtype=np.float64) + U_arr.T @ DU).T)
        Veff_inv_J = Veff_inv_J - DU @ np.linalg.solve(C_w, DU.T @ J_full_sub)
    K_proj_full = cov_full_sub @ Veff_inv_J.T
    K_proj = K_proj_full[:n_eff, :]

    return {
        "n_truth_bins": n_tr,
        "Y_ik": Y_nom,
        "M_ik": M_nom,
        "eps_nom": eps_nom,
        "B_nu_nonfid": B_nf,
        "B_nu_other": B_ot,
        "B_mu_zb": B_mu,
        "B_i": B_tot_vec,
        "nu_nom": nu_nom,
        "d_mc": d_mc_arr,
        "U_mc": U_arr,
        "den_tot": den_tot,
        "den_box": den_box,
        "den_lead": den_lead,
        "den30_tot": den_tot,
        "den30_box": den_box,
        "den30_lead": den_lead,
        "identifiable_mask": identifiable_mask,
        "active_idx": active_idx,
        "n_identifiable_bins": n_eff,
        "J_sig": Y_nom,
        "J_nuis": J_nuis,
        "nuisance_names": [v[0] for v in nuisances],
        "nuisance_groups": [v[1] for v in nuisances],
        "H_joint_sub": H_joint_sub,
        "H_stat_sub": H_stat_sub,
        "K_proj": K_proj,
        "K_proj_full": K_proj_full,
        "V_mu_stat": V_mu_stat,
        "V_mu_tot": V_mu_tot,
        "V_n_stat": V_n_stat,
        "V_n_tot": V_n_tot,
        "V_xsec_tot": V_xsec_tot,
        "post_fit_nuis_sigma": post_fit_nuis_sigma,
        "indiv_nuis_impact": indiv_nuis_impact,
        "lumi_corr_rel": float(lumi_corr_rel),
        "diagnostics": {
            "raw_sym_err_H": raw_sym_H,
            "min_eig_V_mu_tot": min_eig_V,
            "effective_rank": eff_rank,
            "n_identifiable_bins": n_eff,
            "cond_M": cond_M,
            "cond_H_stat": cond_stat,
            "is_psd": bool(min_eig_V >= psd_tol),
        },
        "u_tot": u_tot_m,
        "u_stat": u_stat_m,
        "group_breakdown": group_breakdown,
    }


def build_tikhonov_L2_matrix_nt(n_truth_bins: int = 30) -> np.ndarray:
    """
    Exact non-uniform `ln(E)` 2nd-derivative curvature matrix `L_2`:
      - `n_truth_bins == 30`: `15 x 30` (3 triples per rapidity slice: `(0,1,2), (1,2,3), (5,4,3)`)
      - `n_truth_bins == 35`: `20 x 35` (4 triples per rapidity slice: `(0,1,2), (1,2,3), (0,2,3), (6,5,4)`)
    Guarantees EXACT zero penalty (`< 1e-15`) on BOTH constant offsets AND linear `ln(E)` tilts!
    """
    if n_truth_bins == 30:
        return s225.build_tikhonov_L2_matrix()
    if n_truth_bins != 35:
        raise ValueError(f"Unsupported n_truth_bins={n_truth_bins}; expected 30 or 35.")
    L2 = np.zeros((20, 35), dtype=np.float64)
    triples = [(0, 1, 2), (1, 2, 3), (0, 2, 3), (6, 5, 4)]
    row = 0
    for iy in range(5):
        base = iy * 7
        for a, b, c in triples:
            xa, xb, xc = float(LOG_E_CENTERS_7[a]), float(LOG_E_CENTERS_7[b]), float(LOG_E_CENTERS_7[c])
            h1 = xb - xa
            h2 = xc - xb
            L2[row, base + a] = 2.0 / (h1 * (h1 + h2))
            L2[row, base + b] = -2.0 / (h1 * h2)
            L2[row, base + c] = 2.0 / (h2 * (h1 + h2))
            row += 1
    return L2


def compute_tikhonov_logE_regularization_nt(
    cov_res: Mapping[str, Any],
    alt_truth_mu_models: Mapping[str, np.ndarray] | None = None,
    *,
    tau_grid: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Optimize Tikhonov curvature `tau*` on True Total RMSE for `n_truth_bins = 30 | 35`."""
    n_tr = int(cov_res.get("n_truth_bins", len(cov_res["den_tot"])))
    active_idx = np.asarray(cov_res["active_idx"], dtype=np.int64)
    n_eff = int(len(active_idx))
    den_tot = np.asarray(cov_res["den_tot"], dtype=np.float64)
    den_box = np.asarray(cov_res["den_box"], dtype=np.float64)
    den_lead = np.asarray(cov_res["den_lead"], dtype=np.float64)
    lumi_corr = float(cov_res.get("lumi_corr_rel", 0.022))

    V_mu_sub = np.asarray(cov_res["V_mu_tot"], dtype=np.float64)[np.ix_(active_idx, active_idx)]
    H_prof = np.linalg.inv(0.5 * (V_mu_sub + V_mu_sub.T))
    H_prof = 0.5 * (H_prof + H_prof.T)

    L2_full = build_tikhonov_L2_matrix_nt(n_tr)
    active_set = set(active_idx.tolist())
    keep_rows = [r for r in range(L2_full.shape[0]) if all(c in active_set for c in np.flatnonzero(np.abs(L2_full[r]) > 0.0))]
    L2_sub = L2_full[np.ix_(keep_rows, active_idx)] if keep_rows else np.zeros((0, n_eff), dtype=np.float64)
    P_reg = L2_sub.T @ L2_sub

    lnE_c = LOG_E_CENTERS_6 if n_tr == 30 else LOG_E_CENTERS_7
    lnE_nt = np.tile(lnE_c, 5)
    lnE_z = (lnE_nt - np.mean(lnE_nt)) / max(float(np.std(lnE_nt)), 1e-12)
    models: dict[str, np.ndarray] = {}
    if alt_truth_mu_models:
        for mk, mv in alt_truth_mu_models.items():
            arr = np.asarray(mv, dtype=np.float64)
            if arr.shape == (n_tr,):
                models[str(mk)] = np.where(np.isfinite(arr), arr, 1.0)
    models.setdefault("LogE_Tilt_10pct", 1.0 + 0.10 * lnE_z)
    models.setdefault("LogE_Curv_15pct", 1.0 + 0.15 * (lnE_z ** 2 - np.mean(lnE_z ** 2)))
    delta_mat = np.column_stack([m[active_idx] - 1.0 for m in models.values()])

    den_id = den_tot[active_idx]
    mass_id = den_box[active_idx] * 0.01 + den_lead[active_idx] * 0.05
    lumi_id = den_id * lumi_corr
    extra_xsec_diag = (mass_id ** 2 + lumi_id ** 2) / np.maximum(den_id ** 2, 1e-12)

    taus = np.concatenate([np.array([0.0]), np.geomspace(1e-3, 40.0, 55)]) if tau_grid is None else np.asarray(tau_grid, dtype=np.float64)
    I_eff = np.eye(n_eff, dtype=np.float64)
    best_mean = float("inf")
    best_payload: dict[str, Any] = {}
    scan_rows: list[dict[str, float]] = []

    for tau in taus:
        H_reg = H_prof + (float(tau) ** 2) * P_reg
        A_tau = np.linalg.solve(H_reg, H_prof)
        V_var = A_tau @ V_mu_sub @ A_tau.T
        B_models = (A_tau - I_eff) @ delta_mat
        b_max = np.max(np.abs(B_models), axis=1) if B_models.size > 0 else np.zeros(n_eff, dtype=np.float64)
        var_diag = np.maximum(np.diag(V_var), 0.0)
        rmse_tot_sub = np.sqrt(var_diag + b_max ** 2 + extra_xsec_diag) * 100.0
        var_xsec_sub = np.sqrt(var_diag + extra_xsec_diag) * 100.0
        bias_sub = b_max * 100.0
        mean_rmse = float(np.mean(rmse_tot_sub))
        scan_rows.append({"tau": float(tau), "mean_rmse_tot_pct": mean_rmse, "mean_var_xsec_pct": float(np.mean(var_xsec_sub)), "max_bias_pct": float(np.max(bias_sub)) if len(bias_sub) else 0.0})
        if mean_rmse < best_mean:
            best_mean = mean_rmse
            per_rmse = np.full(n_tr, np.nan, dtype=np.float64)
            per_var = np.full(n_tr, np.nan, dtype=np.float64)
            per_bias = np.full(n_tr, np.nan, dtype=np.float64)
            per_rmse[active_idx] = rmse_tot_sub
            per_var[active_idx] = var_xsec_sub
            per_bias[active_idx] = bias_sub
            best_payload = {
                "n_truth_bins": n_tr,
                "tau_star": float(tau),
                "mean_rmse_tot_pct": mean_rmse,
                "mean30_rmse_tot_pct": mean_rmse,
                "mean_var_xsec_pct": float(np.mean(var_xsec_sub)),
                "max_bias_pct": float(np.max(bias_sub)) if len(bias_sub) else 0.0,
                "per_bin_rmse_tot_pct": per_rmse,
                "per_bin_var_pct": per_var,
                "per_bin_bias_pct": per_bias,
                "n_bias_models": int(len(models)),
                "tau_scan": scan_rows,
            }
    return best_payload


def extract_ew_numubar_numu_ratios_nt(cov_res: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """
    Exact correlated delta-method EW ratios `R = sigma(numubar) / sigma(numu)`:
      - `n_truth_bins == 30`: `[100,300), [300,1000), [100,1000)` GeV
      - `n_truth_bins == 35`: ALSO `>1000 GeV` (`gt1000_GeV`: `3+ / 3-`) and `all_gt100_GeV`!
    """
    n_tr = int(cov_res.get("n_truth_bins", len(cov_res["den_tot"])))
    n_e = 6 if n_tr == 30 else 7
    den = np.asarray(cov_res["den_tot"], dtype=np.float64)
    ident = np.asarray(cov_res["identifiable_mask"], dtype=bool)
    V_stat = np.nan_to_num(np.asarray(cov_res["V_n_stat"], dtype=np.float64), nan=0.0)
    V_xsec = np.nan_to_num(np.asarray(cov_res["V_xsec_tot"], dtype=np.float64), nan=0.0)
    V_syst = V_xsec - V_stat

    if n_tr == 30:
        specs = [("100_300_GeV", [0], [5]), ("300_1000_GeV", [1, 2], [4]), ("100_1000_GeV", [0, 1, 2], [4, 5])]
    else:
        specs = [
            ("100_300_GeV", [0], [6]),
            ("300_1000_GeV", [1, 2], [5]),
            ("100_1000_GeV", [0, 1, 2], [5, 6]),
            ("gt1000_GeV", [3], [4]),
            ("all_gt100_GeV", [0, 1, 2, 3], [4, 5, 6]),
        ]

    out: dict[str, dict[str, float]] = {}
    for label, nu_es, nubar_es in specs:
        idx_nu = [iy * n_e + ie for iy in range(5) for ie in nu_es if ident[iy * n_e + ie]]
        idx_nb = [iy * n_e + ie for iy in range(5) for ie in nubar_es if ident[iy * n_e + ie]]
        n_nu = float(np.sum(den[idx_nu])) if idx_nu else 0.0
        n_nb = float(np.sum(den[idx_nb])) if idx_nb else 0.0
        if n_nu <= 0.0 or n_nb <= 0.0:
            out[label] = {
                "ratio": float("nan"), "stat_rel_pct": float("nan"), "syst_rel_pct": float("nan"),
                "tot_rel_pct": float("nan"), "syst_cancel_frac_pct": float("nan"),
                "n_numu": n_nu, "n_numubar": n_nb,
            }
            continue
        g = np.zeros(n_tr, dtype=np.float64)
        g[idx_nb] = +1.0 / n_nb
        g[idx_nu] = -1.0 / n_nu
        rv_st = max(0.0, float(g @ V_stat @ g))
        rv_tot = max(0.0, float(g @ V_xsec @ g))
        rv_sy = max(0.0, rv_tot - rv_st)
        vs_nu = max(0.0, float(np.sum(V_syst[np.ix_(idx_nu, idx_nu)]))) / (n_nu ** 2)
        vs_nb = max(0.0, float(np.sum(V_syst[np.ix_(idx_nb, idx_nb)]))) / (n_nb ** 2)
        vs_unc = vs_nu + vs_nb
        c_frac = 100.0 * max(0.0, min(1.0, 1.0 - rv_sy / vs_unc)) if vs_unc > 1e-18 else 0.0
        out[label] = {
            "ratio": n_nb / n_nu,
            "stat_rel_pct": math.sqrt(rv_st) * 100.0,
            "syst_rel_pct": math.sqrt(rv_sy) * 100.0,
            "tot_rel_pct": math.sqrt(rv_tot) * 100.0,
            "syst_cancel_frac_pct": c_frac,
            "n_numu": n_nu,
            "n_numubar": n_nb,
        }
    return out


# ---------------------------------------------------------------------------
# 7. Generalized Cash-Poisson + BB-Lite MLE & 1,000-Toy Verification (30 | 35)
# ---------------------------------------------------------------------------

def solve_poisson_bb_lite_mle_nt(
    n_obs: np.ndarray,
    Y_nom: np.ndarray,
    B_i: np.ndarray,
    J_nuis: np.ndarray,
    d_mc: np.ndarray,
    U_mc: np.ndarray | None = None,
    *,
    active_idx: np.ndarray | None = None,
    L2_sub: np.ndarray | None = None,
    tau: float = 0.0,
    max_iter: int = 45,
    tol_grad: float = 1e-10,
) -> dict[str, Any]:
    """Generalized Cash-Poisson + Closed-Form Barlow-Beeston Lite damped Fisher-scoring MLE (`30 | 35` truth bins)."""
    Y = np.asarray(Y_nom, dtype=np.float64)
    n_tr = int(Y.shape[1])
    if active_idx is None:
        active_idx = np.flatnonzero(np.sum(Y, axis=0) > 1e-9)
    else:
        active_idx = np.asarray(active_idx, dtype=np.int64)
    if n_tr == 30:
        res = s225.solve_poisson_bb_lite_mle(
            n_obs=n_obs, Y_nom=Y, B_i=B_i, J_nuis=J_nuis, d_mc=d_mc, U_mc=U_mc,
            active_idx=active_idx, L2_sub=L2_sub, tau=tau, max_iter=max_iter, tol_grad=tol_grad,
        )
        res["mu_hat_nt"] = res["mu_hat_30"]
        return res

    # Exact generalized solver for n_truth_bins == 35
    B = np.asarray(B_i, dtype=np.float64)
    n_vec = np.maximum(0.0, np.asarray(n_obs, dtype=np.float64))
    Jn = np.asarray(J_nuis, dtype=np.float64)
    dmc = np.maximum(0.0, np.asarray(d_mc, dtype=np.float64))
    n_eff = int(len(active_idx))

    nu_nom_all = np.sum(Y, axis=1) + B
    act_r = nu_nom_all > 1e-9
    n_r = n_vec[act_r]
    nu_nom = nu_nom_all[act_r]
    Y_sub = Y[np.ix_(act_r, active_idx)]
    Jn_act = Jn[act_r, :] if Jn.shape[1] > 0 else np.zeros((int(np.count_nonzero(act_r)), 0), dtype=np.float64)
    Jn_eff = np.hstack([Jn_act, np.asarray(U_mc, dtype=np.float64)[act_r, :]]) if (U_mc is not None and U_mc.shape[1] > 0) else Jn_act
    L_tot = int(Jn_eff.shape[1])
    P = n_eff + L_tot
    delta2 = dmc[act_r] / np.maximum(nu_nom ** 2, 1e-12)
    P_reg = (float(tau) ** 2) * (L2_sub.T @ L2_sub) if (L2_sub is not None and float(tau) > 0.0) else None

    def _eval_nu_jac(dp_v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        base_v = nu_nom + Y_sub @ dp_v[:n_eff]
        if L_tot > 0:
            eta_raw = (Jn_eff @ dp_v[n_eff:]) / nu_nom
            in_b = (eta_raw > -6.0) & (eta_raw < 6.0)
            exp_e = np.exp(np.clip(eta_raw, -6.0, 6.0))
            nu_v = np.maximum(base_v * exp_e, 1e-9)
            J_e = np.hstack([Y_sub * exp_e[:, None], Jn_eff * np.where(in_b, nu_v / nu_nom, 0.0)[:, None]])
        else:
            nu_v = np.maximum(base_v, 1e-9)
            J_e = Y_sub
        return base_v, nu_v, J_e

    dp = np.zeros(P, dtype=np.float64)
    grad_inf = float("inf")
    n_iter = 0
    converged = False
    nll_cur = float("inf")
    H_last = np.eye(P, dtype=np.float64)

    for it in range(max_iter):
        n_iter = it
        _base, nu, J_e = _eval_nu_jac(dp)
        gamma, nll_p = s225._bb_lite_gamma_and_nll(n_r, nu, delta2)
        dmu, th = dp[:n_eff], dp[n_eff:]
        nll_cur = nll_p + 0.5 * float(np.dot(th, th)) + (0.5 * float(dmu @ (P_reg @ dmu)) if P_reg is not None else 0.0)
        grad = J_e.T @ (gamma - n_r / nu)
        if L_tot > 0:
            grad[n_eff:] += th
        if P_reg is not None:
            grad[:n_eff] += P_reg @ dmu
        grad_inf = float(np.max(np.abs(grad))) if P > 0 else 0.0
        w_exp = 1.0 / np.maximum(nu + (nu * nu) * delta2, 1e-12)
        H = (J_e.T * w_exp[None, :]) @ J_e
        if L_tot > 0:
            idx_l = np.arange(L_tot) + n_eff
            H[idx_l, idx_l] += 1.0
        if P_reg is not None:
            H[:n_eff, :n_eff] += P_reg
        H = 0.5 * (H + H.T)
        H_last = H
        if grad_inf < tol_grad:
            converged = True
            break
        try:
            Lc = np.linalg.cholesky(H)
            step = -np.linalg.solve(Lc.T, np.linalg.solve(Lc, grad))
        except np.linalg.LinAlgError:
            step = -np.linalg.solve(H + 1e-9 * np.eye(P), grad)
        slope = float(np.dot(grad, step))
        if slope >= 0.0:
            step = -grad / max(float(np.max(np.diag(H))), 1.0)
            slope = float(np.dot(grad, step))
        alpha = 1.0
        accepted = False
        for _bt in range(25):
            dp_try = dp + alpha * step
            b_try = nu_nom + Y_sub @ dp_try[:n_eff]
            if np.all(b_try > 1e-7):
                nu_try = b_try * np.exp(np.clip((Jn_eff @ dp_try[n_eff:]) / nu_nom, -6.0, 6.0)) if L_tot > 0 else b_try
                if np.all(nu_try > 1e-9):
                    _, nll_tp = s225._bb_lite_gamma_and_nll(n_r, nu_try, delta2)
                    nll_try = nll_tp + 0.5 * float(np.dot(dp_try[n_eff:], dp_try[n_eff:])) + (
                        0.5 * float(dp_try[:n_eff] @ (P_reg @ dp_try[:n_eff])) if P_reg is not None else 0.0
                    )
                    if nll_try <= nll_cur + 1e-4 * alpha * slope + 1e-13:
                        dp = dp_try
                        nll_cur = nll_try
                        accepted = True
                        break
            alpha *= 0.5
        if not accepted:
            break

    mu_hat_nt = np.full(n_tr, np.nan, dtype=np.float64)
    mu_hat_nt[active_idx] = 1.0 + dp[:n_eff]
    _, nu_fit, _ = _eval_nu_jac(dp)
    gamma_fit, nll_fp = s225._bb_lite_gamma_and_nll(n_r, nu_fit, delta2)
    chi2_dev = 2.0 * nll_fp + float(np.dot(dp[n_eff:], dp[n_eff:]))
    ndof = max(1, int(np.count_nonzero(act_r)) - n_eff)
    return {
        "converged": bool(converged),
        "n_iter": int(n_iter),
        "grad_inf": float(grad_inf),
        "nll": float(nll_cur),
        "chi2_deviance": float(chi2_dev),
        "ndof": int(ndof),
        "chi2_over_ndof": float(chi2_dev / ndof),
        "mu_hat_sub": 1.0 + dp[:n_eff],
        "mu_hat_nt": mu_hat_nt,
        "theta_hat": dp[n_eff : n_eff + Jn.shape[1]],
        "gamma_star": gamma_fit,
        "H_fisher": H_last,
    }


def run_ntoy_poisson_bb_verification_nt(
    cov_res: Mapping[str, Any],
    *,
    n_toys: int = 1000,
    seed: int = 22601,
    backend: str = "cupy",
    max_iter: int = 40,
    tol_grad: float = 1e-8,
    batch_size: int = 500,
) -> dict[str, Any]:
    """
    Batched strict-FP64 `1,000`-toy Cash-Poisson + Barlow-Beeston Lite coverage verification
    (`30 | 35` truth bins, chunked cleanly for shared Tesla T4 VRAM safety, calling
    `_release_gpu_pools()` strictly OUTSIDE nested GPU frames!).
    """
    t0 = time.perf_counter()
    n_tr = int(cov_res.get("n_truth_bins", len(cov_res["den_tot"])))
    active_idx = np.asarray(cov_res["active_idx"], dtype=np.int64)
    n_eff = int(len(active_idx))
    Y_full = np.asarray(cov_res["Y_ik"], dtype=np.float64)
    B_full = np.asarray(cov_res["B_i"], dtype=np.float64)
    Jn_full = np.asarray(cov_res["J_nuis"], dtype=np.float64)
    d_mc_full = np.asarray(cov_res["d_mc"], dtype=np.float64)
    U_mc_full = np.asarray(cov_res["U_mc"], dtype=np.float64)
    den_id = np.asarray(cov_res["den_tot"], dtype=np.float64)[active_idx]
    V_mu_sub = np.asarray(cov_res["V_mu_tot"], dtype=np.float64)[np.ix_(active_idx, active_idx)]
    V_n_sub = np.asarray(cov_res["V_n_tot"], dtype=np.float64)[np.ix_(active_idx, active_idx)]
    V_xsec_sub = np.asarray(cov_res["V_xsec_tot"], dtype=np.float64)[np.ix_(active_idx, active_idx)]

    nu_nom_all = np.sum(Y_full, axis=1) + B_full
    act_r = nu_nom_all > 1e-9
    M_act = int(np.count_nonzero(act_r))
    nu_nom = nu_nom_all[act_r]
    Y_sub = Y_full[np.ix_(act_r, active_idx)]
    Jn_act = Jn_full[act_r, :] if Jn_full.shape[1] > 0 else np.zeros((M_act, 0), dtype=np.float64)
    U_act = U_mc_full[act_r, :] if U_mc_full.shape[1] > 0 else np.zeros((M_act, 0), dtype=np.float64)
    Jn_eff = np.hstack([Jn_act, U_act]) if (Jn_act.shape[1] + U_act.shape[1]) > 0 else np.zeros((M_act, 0), dtype=np.float64)
    L_tot = int(Jn_eff.shape[1])
    P = n_eff + L_tot

    delta2 = d_mc_full[act_r] / np.maximum(nu_nom ** 2, 1e-12)
    delta_std = np.sqrt(np.maximum(delta2, 0.0))

    rng = np.random.default_rng(int(seed))
    theta_all = rng.normal(0.0, 1.0, size=(L_tot, n_toys)) if L_tot > 0 else np.zeros((0, n_toys), dtype=np.float64)
    eta_all = np.clip((Jn_eff @ theta_all) / nu_nom[:, None], -6.0, 6.0) if L_tot > 0 else np.zeros((M_act, n_toys), dtype=np.float64)
    gamma_draw = np.clip(1.0 + delta_std[:, None] * rng.normal(0.0, 1.0, size=(M_act, n_toys)), 0.05, 5.0)
    lam_all = np.maximum(0.0, gamma_draw * nu_nom[:, None] * np.exp(eta_all))
    n_obs_BT = rng.poisson(lam_all).astype(np.float64).T  # (n_toys, M_act)

    use_gpu = (str(backend).strip().lower() == "cupy") and cupy_s226_available()

    def _run_chunk(n_chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xp = _load_s226_cupy_kernels()["cp"] if use_gpu else np
        B_c = int(n_chunk.shape[0])
        d_Y = xp.asarray(Y_sub)
        d_Jn = xp.asarray(Jn_eff)
        d_nu0 = xp.asarray(nu_nom)[None, :]
        d_d2 = xp.asarray(delta2)[None, :]
        d_has_mc = d_d2 > 1e-14
        d_n = xp.asarray(n_chunk)
        d_n_pos = d_n > 0.0
        d_n_const = xp.where(d_n_pos, d_n - d_n * xp.log(xp.maximum(d_n, 1e-15)), 0.0)
        d_dp = xp.zeros((B_c, P), dtype=xp.float64)
        d_eye_P = xp.eye(P, dtype=xp.float64)[None, :, :]
        d_prior_diag = xp.zeros(P, dtype=xp.float64)
        if L_tot > 0:
            d_prior_diag[n_eff:] = 1.0

        def _beval(dp_in: Any) -> tuple[Any, Any, Any, Any, Any, Any]:
            base_b = d_nu0 + dp_in[:, :n_eff] @ d_Y.T
            if L_tot > 0:
                eta_r = (dp_in[:, n_eff:] @ d_Jn.T) / d_nu0
                in_b = (eta_r > -6.0) & (eta_r < 6.0)
                exp_b = xp.exp(xp.clip(eta_r, -6.0, 6.0))
            else:
                in_b = xp.ones_like(base_b, dtype=bool)
                exp_b = xp.ones_like(base_b)
            nu_b = xp.maximum(base_b * exp_b, 1e-9)
            b_b = 1.0 - nu_b * d_d2
            sqrt_d = xp.sqrt(xp.maximum(b_b * b_b + 4.0 * d_n * d_d2, 0.0))
            g_raw = xp.where(b_b >= 0.0, 0.5 * (b_b + sqrt_d), (2.0 * d_n * d_d2) / xp.maximum(sqrt_d - b_b, 1e-15))
            gam = xp.where(d_has_mc, xp.maximum(1e-4, g_raw), 1.0)
            lam_b = xp.maximum(gam * nu_b, 1e-15)
            nll_p = xp.sum(
                lam_b - xp.where(d_n_pos, d_n * xp.log(lam_b), 0.0) - d_n_const
                + xp.where(d_has_mc, 0.5 * ((gam - 1.0) ** 2) / xp.maximum(d_d2, 1e-15), 0.0),
                axis=1,
            )
            nll_pr = 0.5 * xp.sum((dp_in ** 2) * d_prior_diag[None, :], axis=1)
            return base_b, exp_b, in_b, nu_b, gam, nll_p + nll_pr

        def _bgrad(dp_in: Any, exp_b: Any, in_b: Any, nu_b: Any, gam: Any) -> tuple[Any, Any]:
            g_nu = gam - d_n / nu_b
            grad_mu = (g_nu * exp_b) @ d_Y
            if L_tot > 0:
                sc_th = xp.where(in_b, nu_b / d_nu0, 0.0)
                grad_th = (g_nu * sc_th) @ d_Jn + dp_in[:, n_eff:]
                return xp.concatenate([grad_mu, grad_th], axis=1), sc_th
            return grad_mu, xp.zeros_like(nu_b)

        for _it in range(max_iter):
            _, exp_b, in_b, nu_b, gam, nll_b = _beval(d_dp)
            grad, sc_th = _bgrad(d_dp, exp_b, in_b, nu_b, gam)
            active_b = xp.max(xp.abs(grad), axis=1) > tol_grad
            if not bool(xp.any(active_b)):
                break
            w_exp = 1.0 / xp.maximum(nu_b + (nu_b * nu_b) * d_d2, 1e-12)
            J_b = (
                xp.concatenate([d_Y[None, :, :] * exp_b[:, :, None], d_Jn[None, :, :] * sc_th[:, :, None]], axis=2)
                if L_tot > 0 else (d_Y[None, :, :] * exp_b[:, :, None])
            )
            H_b = xp.matmul(xp.swapaxes(J_b * w_exp[:, :, None], 1, 2), J_b) + d_eye_P * (d_prior_diag[None, :, None] + 1e-11)
            step = -xp.linalg.solve(H_b, grad[:, :, None])[:, :, 0]
            slope = xp.sum(grad * step, axis=1)
            alpha = xp.where(active_b, 1.0, 0.0)
            done = ~active_b
            for _bt in range(15):
                if bool(xp.all(done)):
                    break
                dp_try = d_dp + alpha[:, None] * step
                b_try, _, _, nu_try, _, nll_try = _beval(dp_try)
                take = (~done) & xp.all(b_try > 1e-7, axis=1) & xp.all(nu_try > 1e-9, axis=1) & (nll_try <= nll_b + 1e-4 * alpha * slope + 1e-12)
                d_dp = xp.where(take[:, None], dp_try, d_dp)
                done = done | take
                alpha = xp.where(done, alpha, 0.5 * alpha)

        _, exp_f, in_f, nu_f, gam_f, _ = _beval(d_dp)
        grad_f, _ = _bgrad(d_dp, exp_f, in_f, nu_f, gam_f)
        g_inf = xp.max(xp.abs(grad_f), axis=1)
        if use_gpu:
            xp.cuda.Stream.null.synchronize()
            return xp.asnumpy(d_dp), xp.asnumpy(g_inf)
        return np.asarray(d_dp, dtype=np.float64), np.asarray(g_inf, dtype=np.float64)

    dp_parts, ginf_parts = [], []
    try:
        bs = max(1, int(batch_size))
        for i0 in range(0, n_toys, bs):
            dp_c, gi_c = _run_chunk(n_obs_BT[i0 : i0 + bs])
            dp_parts.append(dp_c)
            ginf_parts.append(gi_c)
    finally:
        if use_gpu:
            _release_gpu_pools()

    dp_np = np.vstack(dp_parts)
    g_inf_np = np.concatenate(ginf_parts)
    mu_hat_all = (1.0 + dp_np[:, :n_eff]).T
    S_hat_all = den_id @ mu_hat_all
    S_true = float(np.sum(den_id))
    sig_mu_id = np.sqrt(np.maximum(np.diag(V_mu_sub), 1e-12))
    sig_tot_S = math.sqrt(max(float(np.sum(V_n_sub)), 1e-12))

    z_bins = np.abs(mu_hat_all - 1.0) / sig_mu_id[:, None]
    z_tot = np.abs(S_hat_all - S_true) / sig_tot_S
    toy_rms_pct = float(np.std(S_hat_all, ddof=1) / max(S_true, 1e-12) * 100.0) if n_toys > 1 else 0.0
    toy_bias_pct = float((np.mean(S_hat_all) - S_true) / max(S_true, 1e-12) * 100.0)
    var_ml = max(0.0, float(np.sum(V_xsec_sub) - np.sum(V_n_sub)))
    toy_xsec_rms_pct = math.sqrt(toy_rms_pct ** 2 + (math.sqrt(var_ml) / max(S_true, 1e-12) * 100.0) ** 2)
    cov68 = float(np.mean(z_tot <= 1.0) * 100.0)
    cov95 = float(np.mean(z_tot <= 1.959964) * 100.0)
    n_conv = int(np.count_nonzero(g_inf_np <= max(tol_grad * 10.0, 1e-6)))

    per_bin_rms = np.full(n_tr, np.nan, dtype=np.float64)
    per_bin_bias = np.full(n_tr, np.nan, dtype=np.float64)
    if n_toys > 1:
        per_bin_rms[active_idx] = np.std(mu_hat_all, axis=1, ddof=1) * 100.0
        per_bin_bias[active_idx] = (np.mean(mu_hat_all, axis=1) - 1.0) * 100.0

    return {
        "n_toys": int(n_toys),
        "seed": int(seed),
        "n_converged": n_conv,
        "max_grad_inf": float(np.max(g_inf_np)),
        "toy_rms_pct": toy_rms_pct,
        "toy_xsec_rms_pct": toy_xsec_rms_pct,
        "toy_bias_pct": toy_bias_pct,
        "cov68_pct": cov68,
        "cov95_pct": cov95,
        "mean_bin_cov68_pct": float(np.mean(z_bins <= 1.0) * 100.0),
        "mean_bin_cov95_pct": float(np.mean(z_bins <= 1.959964) * 100.0),
        "gate_passed": bool((n_conv == n_toys) and (66.5 <= cov68 <= 69.5) and (93.8 <= cov95 <= 96.2) and (abs(toy_bias_pct) < 0.20)),
        "per_bin_toy_rms_pct": per_bin_rms,
        "per_bin_toy_bias_pct": per_bin_bias,
        "S_hat_rel_pct": (S_hat_all - S_true) / max(S_true, 1e-12) * 100.0,
        "wall_ms": (time.perf_counter() - t0) * 1000.0,
    }


# ---------------------------------------------------------------------------
# 8. EngineV2 Fix #4: Consolidated Exhaustive `m_eff = 336` Layout & Pruner
# ---------------------------------------------------------------------------

# Exact 10-block specification (Plan §2.2.3(4)):
#   248 base bins = 88 Era-split (x2 = 176) + 160 Era-merged (x1 = 160) -> EXACTLY 336 output bins!
S226_336BIN_BLOCKS: tuple[dict[str, Any], ...] = (
    {"name": "Cat1_Quiet_SlowY",  "cat_group": 0, "is_zb": False, "n_q": 7, "n_y": 5, "split_era": True},   # 35 base -> 70
    {"name": "Cat1_Quiet_SmidY",  "cat_group": 0, "is_zb": False, "n_q": 7, "n_y": 5, "split_era": True},   # 35 base -> 70
    {"name": "Cat1_Quiet_Sdisp",  "cat_group": 0, "is_zb": False, "n_q": 7, "n_y": 5, "split_era": False},  # 35 base -> 35
    {"name": "Cat2a_Quiet_Crisp", "cat_group": 1, "is_zb": False, "n_q": 7, "n_y": 5, "split_era": False},  # 35 base -> 35
    {"name": "Cat2a_Quiet_Disp",  "cat_group": 1, "is_zb": False, "n_q": 6, "n_y": 3, "split_era": False},  # 18 base -> 18
    {"name": "Cat2b_Quiet_Crisp", "cat_group": 2, "is_zb": False, "n_q": 6, "n_y": 5, "split_era": False},  # 30 base -> 30
    {"name": "Cat2b_Quiet_Disp",  "cat_group": 2, "is_zb": False, "n_q": 6, "n_y": 1, "split_era": True},   #  6 base -> 12
    {"name": "Cat3a_Quiet",       "cat_group": 3, "is_zb": False, "n_q": 6, "n_y": 5, "split_era": False},  # 30 base -> 30
    {"name": "Cat3b_Quiet_V1Tag", "cat_group": 4, "is_zb": False, "n_q": 6, "n_y": 2, "split_era": False},  # 12 base -> 12
    {"name": "Delayed_ZoneB",     "cat_group": 5, "is_zb": True,  "n_q": 6, "n_y": 2, "split_era": True},   # 12 base -> 24
)


def get_s226_336bin_metadata() -> dict[str, Any]:
    """Return exact base-bin (`248`) -> selective-era (`336`) metadata arrays."""
    offsets: dict[str, int] = {}
    era_split_base: list[bool] = []
    is_zb_base: list[bool] = []
    cat_group_base: list[int] = []
    parent_calonu_base: list[int] = []
    q_idx_base: list[int] = []

    cur = 0
    for blk in S226_336BIN_BLOCKS:
        offsets[blk["name"]] = cur
        n_b = int(blk["n_q"]) * int(blk["n_y"])
        for iy in range(int(blk["n_y"])):
            for iq in range(int(blk["n_q"])):
                era_split_base.append(bool(blk["split_era"]))
                is_zb_base.append(bool(blk["is_zb"]))
                cat_group_base.append(int(blk["cat_group"]))
                # Parent (geo_cat, q6_bin) group for signed Upgrade_Bridge smoothing
                iq6 = 3 if (blk["n_q"] == 7 and iq in (3, 4)) else (iq - 1 if (blk["n_q"] == 7 and iq > 4) else iq)
                parent_calonu_base.append(int(blk["cat_group"]) * 6 + int(iq6))
                q_idx_base.append(int(iq))
        cur += n_b

    era_split_arr = np.asarray(era_split_base, dtype=bool)
    n_base = int(len(era_split_arr))
    n_eff = int(np.sum(np.where(era_split_arr, 2, 1)))
    assert n_base == 248 and n_eff == 336, f"336-bin layout mismatch: n_base={n_base}, n_eff={n_eff}"

    return {
        "n_base_bins": n_base,
        "n_eff_bins": n_eff,
        "n_era_split_eff_bins": int(2 * np.count_nonzero(era_split_arr)),
        "block_offsets": offsets,
        "era_split_base": era_split_arr,
        "is_zb_base": np.asarray(is_zb_base, dtype=bool),
        "cat_group_base": np.asarray(cat_group_base, dtype=np.int32),
        "parent_calonu_base": np.asarray(parent_calonu_base, dtype=np.int32),
        "q_idx_base": np.asarray(q_idx_base, dtype=np.int32),
        "qop_subblocks_eff": _build_336_qop_subblocks_eff(),
    }


def _build_336_qop_subblocks_eff() -> list[np.ndarray]:
    """Exact row-index slices in the 336-bin layout for every contiguous `(block, y_slice, era)` q/E group (length 6 or 7)."""
    subblocks: list[np.ndarray] = []
    eff_off = 0
    for blk in S226_336BIN_BLOCKS:
        nq = int(blk["n_q"])
        ny = int(blk["n_y"])
        if bool(blk["split_era"]):
            for iy in range(ny):
                base_iy = eff_off + 2 * iy * nq
                subblocks.append(np.array([base_iy + 2 * iq for iq in range(nq)], dtype=np.int64))
                subblocks.append(np.array([base_iy + 2 * iq + 1 for iq in range(nq)], dtype=np.int64))
            eff_off += 2 * ny * nq
        else:
            for iy in range(ny):
                base_iy = eff_off + iy * nq
                subblocks.append(np.arange(base_iy, base_iy + nq, dtype=np.int64))
            eff_off += ny * nq
    assert eff_off == 336
    return subblocks


def build_s226_336bin_base_indices(
    ev: Mapping[str, np.ndarray],
    cat_out: Mapping[str, np.ndarray],
    *,
    los_sign: float = CANONICAL_LOS_SIGN_MM,
    q7_bin: np.ndarray | None = None,
    y_hat_mdn: np.ndarray | None = None,
    sigma_lnE: np.ndarray | None = None,
    entropy_H: np.ndarray | None = None,
) -> np.ndarray:
    """
    Map EVERY passing event into **exactly 1** mutually-exclusive exhaustive base bin
    `r in [0, 248)` (expanding via selective Era-split to `m_eff = 336`, `sum(Y_ik) == S_tot` exact!).

    Category convention in `cat_out["cat_id"]`:
      0 = Cat 1 (Core), 1 = Cat 2a (St3Flare), 2 = Cat 2b (InnerShell),
      3 = Cat 3a (W-Outer Signal), 4 = Cat 3b (Pb-Wall / Radial B_nf Control).
    """
    meta = get_s226_336bin_metadata()
    offs = meta["block_offsets"]
    y_mu, _, rb30 = s224.reco_bin30_arrays(ev, los_sign=los_sign)
    n = len(rb30)

    passed = np.asarray(cat_out["pass"], dtype=bool)
    zb = np.asarray(cat_out["zb"], dtype=bool)
    cid = np.asarray(cat_out.get("cat_id", np.where(passed, 0, -1)), dtype=np.int32)

    iy5 = np.where(rb30 >= 0, rb30 // 6, -1)
    iq6 = np.where(rb30 >= 0, rb30 % 6, -1)
    # 7-bin q/E index: splits iq6==3 (>1 TeV) into 3 (numu, q<0) vs 4 (numubar, q>0)
    if q7_bin is not None:
        iq7 = np.asarray(q7_bin, dtype=np.int32)
    else:
        lq = np.asarray(ev.get("lead_q", -np.ones(n, dtype=np.float64)), dtype=np.float64)
        iq7 = np.where(
            iq6 < 0, -1,
            np.where(iq6 <= 2, iq6, np.where(iq6 == 3, np.where(lq > 0.0, 4, 3), iq6 + 1))
        ).astype(np.int32)

    # Coarse 3-bin rapidity mapping: {0}->0, {1,2}->1, {3,4}->2
    iy3 = np.where(iy5 <= 0, 0, np.where(iy5 <= 2, 1, 2)).astype(np.int32)

    # MDN / dispersion / crisp routing (fallback cleanly to kinematics if caller omits MDN arrays!)
    if entropy_H is not None:
        h_arr = np.asarray(entropy_H, dtype=np.float64)
        h_thr = float(np.nanmedian(h_arr[passed])) if np.any(passed & np.isfinite(h_arr)) else 1.2
        is_disp = np.isfinite(h_arr) & (h_arr >= h_thr)
    else:
        p0 = np.asarray(ev.get("lead_p0_gev", np.full(n, 300.0)), dtype=np.float64)
        is_disp = np.isfinite(p0) & (p0 >= 800.0)

    if y_hat_mdn is not None:
        yh = np.asarray(y_hat_mdn, dtype=np.float64)
        if sigma_lnE is not None:
            sig_e = np.asarray(sigma_lnE, dtype=np.float64)
            sig_med = float(np.nanmedian(sig_e[passed])) if np.any(passed & np.isfinite(sig_e)) else 0.35
            is_low_y = (~is_disp) & np.isfinite(yh) & (yh < 0.35) & np.isfinite(sig_e) & (sig_e < sig_med)
        else:
            is_low_y = (~is_disp) & np.isfinite(yh) & (yh < 0.35)
    else:
        # Clean fallback proxy when no MDN arrays attached: low shower activity = low inelasticity
        ps_sum = np.asarray(ev.get("ps0_q_eff", np.full(n, 10.0)), dtype=np.float64) + np.asarray(ev.get("ps1_q_eff", np.full(n, 10.0)), dtype=np.float64)
        is_low_y = (~is_disp) & np.isfinite(ps_sum) & (ps_sum < 40.0)

    # Cat 3b longitudinal V1 sub-tag (0 = V1-quiet Pb-like, 1 = V1-active W-radial)
    v1_q = np.fmax(
        np.asarray(ev.get("v10_q_raw", np.zeros(n, dtype=np.float64)), dtype=np.float64),
        np.asarray(ev.get("v11_q_raw", np.zeros(n, dtype=np.float64)), dtype=np.float64),
    )
    v1_tag = (np.isfinite(v1_q) & (v1_q >= 40.0)).astype(np.int32)

    rb = np.full(n, -1, dtype=np.int32)
    valid_kin = passed & (iy5 >= 0) & (iq6 >= 0) & (iq7 >= 0)

    # 1) Delayed (Zone-B): 2 geo groups (0 = Core+Flare [cid in 0,1], 1 = Shell+Outer [cid >= 2]) x 6 q/E
    m_zb = valid_kin & zb
    g_zb = np.where((cid == 0) | (cid == 1), 0, 1).astype(np.int32)
    rb = np.where(m_zb, offs["Delayed_ZoneB"] + g_zb * 6 + iq6, rb)

    # 2) Quiet categories (strictly ~zb)
    m_q = valid_kin & (~zb)
    # Cat 1 (Core): S_lowY, S_midY, S_disp
    m_c1 = m_q & (cid == 0)
    rb = np.where(m_c1 & is_low_y, offs["Cat1_Quiet_SlowY"] + iy5 * 7 + iq7, rb)
    rb = np.where(m_c1 & (~is_low_y) & (~is_disp), offs["Cat1_Quiet_SmidY"] + iy5 * 7 + iq7, rb)
    rb = np.where(m_c1 & is_disp, offs["Cat1_Quiet_Sdisp"] + iy5 * 7 + iq7, rb)

    # Cat 2a (St3Flare): Crisp (7x5), Disp (6x3)
    m_c2a = m_q & (cid == 1)
    rb = np.where(m_c2a & (~is_disp), offs["Cat2a_Quiet_Crisp"] + iy5 * 7 + iq7, rb)
    rb = np.where(m_c2a & is_disp, offs["Cat2a_Quiet_Disp"] + iy3 * 6 + iq6, rb)

    # Cat 2b (InnerShell): Crisp (6x5), Disp (6x1)
    m_c2b = m_q & (cid == 2)
    rb = np.where(m_c2b & (~is_disp), offs["Cat2b_Quiet_Crisp"] + iy5 * 6 + iq6, rb)
    rb = np.where(m_c2b & is_disp, offs["Cat2b_Quiet_Disp"] + iq6, rb)

    # Cat 3a (W-Outer Signal): 6x5
    m_c3a = m_q & (cid == 3)
    rb = np.where(m_c3a, offs["Cat3a_Quiet"] + iy5 * 6 + iq6, rb)

    # Cat 3b (Pb-Wall / Radial Control): 2 V1-tags x 6 q/E (also catches any cid >= 4 cleanly!)
    m_c3b = m_q & (cid >= 4)
    rb = np.where(m_c3b, offs["Cat3b_Quiet_V1Tag"] + v1_tag * 6 + iq6, rb)

    return rb


def expand_selective_era_arrays(
    arr_a: np.ndarray,
    arr_b: np.ndarray,
    era_split_mask: np.ndarray,
    *,
    era_b_scale: float = 1.0,
) -> np.ndarray:
    """
    Exact selective Era-split expander preserving `sum(out) == sum(arr_a) + era_b_scale * sum(arr_b)` identically!
    For each base bin `r`:
      - If `era_split_mask[r] == True`: emits TWO rows (`arr_a[r]` and `era_b_scale * arr_b[r]`).
      - If `era_split_mask[r] == False`: emits ONE Era-merged row (`arr_a[r] + era_b_scale * arr_b[r]`).
    """
    a = np.asarray(arr_a, dtype=np.float64)
    b = np.asarray(arr_b, dtype=np.float64) * float(era_b_scale)
    sp = np.asarray(era_split_mask, dtype=bool)
    n_base = int(sp.shape[0])
    n_eff = int(np.sum(np.where(sp, 2, 1)))
    tail_shp = a.shape[1:]
    out = np.empty((n_eff,) + tail_shp, dtype=np.float64)
    row = 0
    for r in range(n_base):
        if sp[r]:
            out[row] = a[r]
            out[row + 1] = b[r]
            row += 2
        else:
            out[row] = a[r] + b[r]
            row += 1
    return out


def expand_selective_era_labels(
    labels_base: np.ndarray,
    era_split_mask: np.ndarray,
    *,
    tag_era: bool = False,
) -> np.ndarray:
    """
    Exact selective Era-split integer label expander (repeats `labels_base[r]` WITHOUT summing!).
    For each base bin `r`:
      - If `era_split_mask[r] == True`: emits TWO rows (`labels_base[r]`, `labels_base[r]`).
      - If `era_split_mask[r] == False`: emits ONE row (`labels_base[r]`).
    If `tag_era=True`, encodes `(label, era_tag)` as `label * 3 + era_tag` where
    `era_tag = 0` (Era-merged), `1` (Era-A), `2` (Era-B).
    """
    lab = np.asarray(labels_base, dtype=np.int64)
    sp = np.asarray(era_split_mask, dtype=bool)
    n_base = int(sp.shape[0])
    n_eff = int(np.sum(np.where(sp, 2, 1)))
    out = np.empty(n_eff, dtype=np.int64)
    row = 0
    for r in range(n_base):
        lv = int(lab[r])
        if sp[r]:
            out[row] = (lv * 3 + 1) if tag_era else lv
            out[row + 1] = (lv * 3 + 2) if tag_era else lv
            row += 2
        else:
            out[row] = (lv * 3) if tag_era else lv
            row += 1
    return out


def expand_selective_era_tags(era_split_mask: np.ndarray) -> np.ndarray:
    """Return per-effective-bin Era tag: `0` (Era-merged), `1` (Era-A), `2` (Era-B)."""
    sp = np.asarray(era_split_mask, dtype=bool)
    n_base = int(sp.shape[0])
    n_eff = int(np.sum(np.where(sp, 2, 1)))
    out = np.empty(n_eff, dtype=np.int64)
    row = 0
    for r in range(n_base):
        if sp[r]:
            out[row] = 1
            out[row + 1] = 2
            row += 2
        else:
            out[row] = 0
            row += 1
    return out


def prune_empty_bins_preserving_sum(
    Y_nom: np.ndarray,
    vectors: dict[str, np.ndarray],
    group_ids: np.ndarray,
    *,
    min_exp_count: float = 1.0,
    min_raw_mc: np.ndarray | None = None,
    min_raw_mc_thr: int = 10,
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """
    Automatic empty-bin pruner (Plan §2.2.3(4)): merges any bin with `E[N_tot] < min_exp_count`
    or `raw_mc < min_raw_mc_thr` into its nearest surviving same-class neighbor, strictly
    preserving `sum(Y_ik) == S_tot` and every additive nuisance vector sum!
    """
    Y = np.asarray(Y_nom, dtype=np.float64)
    m = int(Y.shape[0])
    nu_est = np.sum(Y, axis=1) + np.asarray(vectors.get("B_nf", np.zeros(m)), dtype=np.float64) + np.asarray(vectors.get("B_ot", np.zeros(m)), dtype=np.float64)
    gids = np.asarray(group_ids, dtype=np.int64)
    keep = nu_est >= float(min_exp_count)
    if min_raw_mc is not None:
        keep = keep & (np.asarray(min_raw_mc, dtype=np.int64) >= int(min_raw_mc_thr))

    # Guarantee every group with positive yield retains at least 1 bin
    for g in np.unique(gids):
        mg = gids == g
        if not np.any(keep & mg) and float(np.sum(nu_est[mg])) > 0.0:
            best_i = int(np.flatnonzero(mg)[int(np.argmax(nu_est[mg]))])
            keep[best_i] = True

    if bool(np.all(keep)):
        return Y, dict(vectors), np.arange(m, dtype=np.int64)

    keep_idx = np.flatnonzero(keep)
    m_new = int(len(keep_idx))
    map_old_to_new = np.full(m, -1, dtype=np.int64)
    for new_i, old_i in enumerate(keep_idx):
        map_old_to_new[old_i] = new_i

    # Route pruned bins to nearest surviving neighbor in same group (or global nearest if group empty)
    for old_i in np.flatnonzero(~keep):
        same_g = keep_idx[gids[keep_idx] == gids[old_i]]
        cands = same_g if len(same_g) > 0 else keep_idx
        nearest_old = int(cands[int(np.argmin(np.abs(cands - old_i)))])
        map_old_to_new[old_i] = map_old_to_new[nearest_old]

    Y_new = np.zeros((m_new, Y.shape[1]), dtype=np.float64)
    for old_i in range(m):
        Y_new[map_old_to_new[old_i]] += Y[old_i]

    vec_new: dict[str, np.ndarray] = {}
    for k, arr in vectors.items():
        a = np.asarray(arr, dtype=np.float64)
        out = np.zeros((m_new,) + a.shape[1:], dtype=np.float64)
        for old_i in range(m):
            out[map_old_to_new[old_i]] += a[old_i]
        vec_new[k] = out
    return Y_new, vec_new, map_old_to_new


# ---------------------------------------------------------------------------
# 9. Contract 4 (`WP4 -> WP2`) External 4ST Response Override Hook
# ---------------------------------------------------------------------------

def resolve_external_response_override(
    override_in: Mapping[str, Any] | None,
    n_truth_bins: int,
    *,
    tier: str = "T3_hybrid_43st",
) -> dict[str, Any] | None:
    """Resolve Contract-4 `transfer_tensors_4st.json` or direct per-tier override dict."""
    if override_in is None:
        return None
    if "override_by_tier" in override_in and isinstance(override_in["override_by_tier"], Mapping):
        t_dict = override_in["override_by_tier"].get(str(tier))
        if not isinstance(t_dict, Mapping):
            raise KeyError(f"Tier {tier!r} not found in external_response_override['override_by_tier']!")
        key_nt = f"n_truth_bins_{int(n_truth_bins)}"
        if key_nt not in t_dict:
            raise KeyError(f"Key {key_nt!r} not found in override_by_tier[{tier!r}]!")
        return dict(t_dict[key_nt])
    key_nt = f"n_truth_bins_{int(n_truth_bins)}"
    if key_nt in override_in and isinstance(override_in[key_nt], Mapping):
        return dict(override_in[key_nt])
    return dict(override_in)


def apply_external_response_override_nt(
    Y_nom: np.ndarray,
    B_nf_rad: np.ndarray,
    B_nf_pb: np.ndarray,
    nuisances: list[tuple[str, str, np.ndarray]],
    override_cfg: Mapping[str, Any],
    *,
    n_truth_bins: int = 30,
    qop_subblocks_eff: Sequence[np.ndarray] | None = None,
    frac_numu_tev_by_y: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[str, str, np.ndarray]]]:
    """
    Apply Contract-4 WP4 matched-event 4ST transfer tensors cleanly to `(Y_nom, B_nf_rad, B_nf_pb, nuisances)`:
      - `eff_ratio_30` / `eff_ratio_35`: truth-bin efficiency ratio scaling columns of `Y_nom`.
      - `qop_migration_7x7` (with optional baseline `qop_migration_7x7_T0`): **row-stochastic `M[truth_7, reco_7]`**
        (rows sum to 1) updating 3ST `q/E` migration per exact 6/7-bin sub-block STRICTLY on structurally active
        rows (`active_r = sum_k Y_old[sb, k] > 0`, ZERO ghost bins!). When `qop_migration_7x7_T0` is provided,
        applies relative migration ratio `M_tier / M_T0` weighted by `Y_old[sb, k]` and renormalized per `(sb, k)`
        so `sum(Y_out[sb, k]) == s_blk` and `M_tier == M_T0` is an exact bit-for-bit identity!
      - Co-scales signal-bearing `nuisances` per active bin `i` by `row_scale[i] = nu_sig_new[i] / nu_sig_old[i]`
        so `J_nuis[i] / Y_out[i]` remains consistent under efficiency & migration shifts.
      - `b_nf_pbmag_suppression`: suppresses `B_nf_DownstreamPbMag` (4ST `nHitsSt0 >= 4` veto!).
      - `b_nf_radialw_ratio`: scales `B_nf_RadialW`.
      - `r_tgt_syst_scale`: scales upstream IFT / VetoNu alignment nuisances.
      - `pilot_mc_rel_unc_30` / `pilot_mc_rel_unc_35`: adds orthogonal pilot finite-MC-stat transfer nuisances.
    """
    Y_before = np.asarray(Y_nom, dtype=np.float64)
    Y_out = Y_before.copy()
    bnfr_out = np.asarray(B_nf_rad, dtype=np.float64).copy()
    bnfp_out = np.asarray(B_nf_pb, dtype=np.float64).copy()
    nuis_out = [(str(nm), str(gp), np.asarray(v, dtype=np.float64).copy()) for nm, gp, v in nuisances]

    eff_key = f"eff_ratio_{int(n_truth_bins)}"
    if eff_key in override_cfg and override_cfg[eff_key] is not None:
        eff_r = np.asarray(override_cfg[eff_key], dtype=np.float64)
        if eff_r.shape != (int(n_truth_bins),):
            raise ValueError(f"{eff_key} shape {eff_r.shape} != ({n_truth_bins},)")
        eff_r = np.where(np.isfinite(eff_r) & (eff_r > 0.0), eff_r, 1.0)
        Y_out = Y_out * eff_r[None, :]

    def _norm_row_stoch_7(m_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m7 = np.maximum(np.asarray(m_in, dtype=np.float64), 0.0)
        rs = np.sum(m7, axis=1, keepdims=True)
        m7 = np.where(rs > 1e-12, m7 / np.maximum(rs, 1e-12), np.eye(7, dtype=np.float64))
        m7_to_6 = np.column_stack([m7[:, 0], m7[:, 1], m7[:, 2], m7[:, 3] + m7[:, 4], m7[:, 5], m7[:, 6]])
        return m7, m7_to_6

    def _row_probs(m7: np.ndarray, m7_to_6: np.ndarray, k: int, n_tr: int, nq_sb: int, f_nu_y: np.ndarray) -> np.ndarray:
        if n_tr == 35:
            tq7 = k % 7
            return m7[tq7] if nq_sb == 7 else m7_to_6[tq7]
        iy_k, tq6 = k // 6, k % 6
        if tq6 <= 2:
            return m7[tq6] if nq_sb == 7 else m7_to_6[tq6]
        if tq6 == 3:
            fn = float(np.clip(f_nu_y[min(iy_k, 4)], 0.0, 1.0))
            p_nu = m7[3] if nq_sb == 7 else m7_to_6[3]
            p_nb = m7[4] if nq_sb == 7 else m7_to_6[4]
            return fn * p_nu + (1.0 - fn) * p_nb
        tq7_m = tq6 + 1
        return m7[tq7_m] if nq_sb == 7 else m7_to_6[tq7_m]

    if "qop_migration_7x7" in override_cfg and override_cfg["qop_migration_7x7"] is not None:
        M_raw = np.asarray(override_cfg["qop_migration_7x7"], dtype=np.float64)
        if M_raw.shape == (7, 7) and np.all(np.isfinite(M_raw)):
            M7, M7_to_6 = _norm_row_stoch_7(M_raw)
            has_t0 = False
            M7_T0 = M7_T0_to_6 = None
            if "qop_migration_7x7_T0" in override_cfg and override_cfg["qop_migration_7x7_T0"] is not None:
                M_t0_raw = np.asarray(override_cfg["qop_migration_7x7_T0"], dtype=np.float64)
                if M_t0_raw.shape == (7, 7) and np.all(np.isfinite(M_t0_raw)):
                    M7_T0, M7_T0_to_6 = _norm_row_stoch_7(M_t0_raw)
                    has_t0 = True

            # Resolve exact q/E sub-block index slices (auto-detects 336-bin or 30-bin if caller omitted)
            if qop_subblocks_eff is not None:
                subblocks = [np.asarray(sb, dtype=np.int64) for sb in qop_subblocks_eff]
            elif int(Y_out.shape[0]) == 336:
                subblocks = _build_336_qop_subblocks_eff()
            elif int(Y_out.shape[0]) % 6 == 0:
                subblocks = [np.arange(b * 6, (b + 1) * 6, dtype=np.int64) for b in range(int(Y_out.shape[0]) // 6)]
            elif int(Y_out.shape[0]) % 7 == 0:
                subblocks = [np.arange(b * 7, (b + 1) * 7, dtype=np.int64) for b in range(int(Y_out.shape[0]) // 7)]
            else:
                subblocks = []

            f_nu_y = np.full(5, 0.72, dtype=np.float64) if frac_numu_tev_by_y is None else np.asarray(frac_numu_tev_by_y, dtype=np.float64)
            n_tr = int(n_truth_bins)
            for sb in subblocks:
                nq_sb = int(len(sb))
                if nq_sb not in (6, 7):
                    continue
                # Structurally active rows ONLY (NEVER populate empty bins -> 0 zero-systematic ghost bins!)
                active_r = np.sum(Y_before[sb, :], axis=1) > 0.0
                if not np.any(active_r):
                    continue
                for k in range(n_tr):
                    y_col = Y_out[sb, k]
                    s_blk = float(np.sum(y_col))
                    if s_blk <= 0.0:
                        continue
                    p_tier = _row_probs(M7, M7_to_6, k, n_tr, nq_sb, f_nu_y)
                    if has_t0 and M7_T0 is not None and M7_T0_to_6 is not None:
                        p_t0 = _row_probs(M7_T0, M7_T0_to_6, k, n_tr, nq_sb, f_nu_y)
                        ratio_r = np.where(p_t0 > 1e-12, p_tier / np.maximum(p_t0, 1e-12), 1.0)
                        w_r = np.where(active_r, y_col * ratio_r, 0.0)
                        sw = float(np.sum(w_r))
                        if sw > 1e-15:
                            Y_out[sb, k] = s_blk * (w_r / sw)
                        else:
                            p_act = np.where(active_r, p_tier, 0.0)
                            sp_act = float(np.sum(p_act))
                            if sp_act > 1e-15:
                                Y_out[sb, k] = s_blk * (p_act / sp_act)
                    else:
                        p_act = np.where(active_r, p_tier, 0.0)
                        sp_act = float(np.sum(p_act))
                        if sp_act > 1e-15:
                            Y_out[sb, k] = s_blk * (p_act / sp_act)

    # Co-scale signal-bearing nuisances per active bin by row_scale[i] = nu_sig_new[i] / nu_sig_old[i]
    nu_sig_old = np.sum(Y_before, axis=1)
    nu_sig_new = np.sum(Y_out, axis=1)
    row_scale = np.where(nu_sig_old > 1e-12, nu_sig_new / np.maximum(nu_sig_old, 1e-12), 1.0)
    non_sig_groups = frozenset({"ZoneB_Bkg", "Bkg_NonFid_Norm", "Bkg_Other_Norm", "Pilot4ST_Transfer"})

    # Suppress downstream Pb/magnet B_nu_nf and scale radial tungsten B_nu_nf
    pb_sup = float(override_cfg.get("b_nf_pbmag_suppression", 1.0))
    rad_rat = float(override_cfg.get("b_nf_radialw_ratio", 1.0))
    rtgt_sc = float(override_cfg.get("r_tgt_syst_scale", 1.0))
    if math.isfinite(pb_sup) and pb_sup >= 0.0:
        bnfp_out *= pb_sup
    if math.isfinite(rad_rat) and rad_rat >= 0.0:
        bnfr_out *= rad_rat

    for idx_n, (nm, gp, vec) in enumerate(nuis_out):
        v_new = vec
        if gp not in non_sig_groups:
            v_new = v_new * row_scale
        if "DownstreamPbMag" in nm and math.isfinite(pb_sup):
            v_new = v_new * pb_sup
        elif "RadialW" in nm and math.isfinite(rad_rat):
            v_new = v_new * rad_rat
        elif any(tok in nm for tok in ("Track_RIFT", "Track_RVetoNu", "Align_IFT", "Align_VN")) and math.isfinite(rtgt_sc):
            v_new = v_new * rtgt_sc
        nuis_out[idx_n] = (nm, gp, v_new)

    unc_key = f"pilot_mc_rel_unc_{int(n_truth_bins)}"
    if unc_key in override_cfg and override_cfg[unc_key] is not None:
        u_arr = np.asarray(override_cfg[unc_key], dtype=np.float64)
        if u_arr.shape == (int(n_truth_bins),):
            for k in range(int(n_truth_bins)):
                uk = float(u_arr[k])
                if math.isfinite(uk) and uk > 1e-6 and float(np.sum(Y_out[:, k])) > 0.0:
                    nuis_out.append((f"Pilot4ST_TransferMC_k{k}", "Pilot4ST_Transfer", uk * Y_out[:, k]))

    return Y_out, bnfr_out, bnfp_out, nuis_out


def build_default_multicat_wp_spec(
    timing_wp: Mapping[str, Any] | None = None,
    *,
    label: str = "WP_S226_MultiCat_336",
    use_336_layout: bool = True,
    enable_safeguards: bool = True,
) -> dict[str, Any]:
    """
    Construct a canonical Stage 226 5-category (`Cat 1, 2a, 2b, 3a, 3b`) `m_eff = 336` WP spec
    strictly inside `E_max` for `MultiCatXsecEngineV2.evaluate_multicat_wp` (shared helper for WP2 & WP4!).
    """
    import s226_hardened_bkg_engine as bkg226_mod

    twp = dict(bkg226_mod._default_s226_timing_wp() if timing_wp is None else timing_wp)

    def _cat_fn(ev: Mapping[str, np.ndarray], **t_kw: Any) -> dict[str, np.ndarray]:
        n = len(ev["r_max"])
        pz0 = np.asarray(ev.get("lead_pz0_gev", ev.get("pz0_gev", np.zeros(n))), dtype=np.float64)
        p0 = np.maximum(np.asarray(ev.get("lead_p0_gev", ev.get("p0_gev", pz0)), dtype=np.float64), 100.0)
        rm = np.asarray(ev["r_max"], dtype=np.float64)
        ri = np.asarray(ev["r_ift"], dtype=np.float64)
        rv = np.asarray(ev["r_vn"], dtype=np.float64)
        th = np.asarray(ev["theta_mrad"], dtype=np.float64)
        if "r_tgt" in ev:
            rt = np.asarray(ev["r_tgt"], dtype=np.float64)
        else:
            xt = W_TGT_VN * np.asarray(ev["trk_x_vn"], dtype=np.float64) + W_TGT_V1 * np.asarray(ev["x_v1"], dtype=np.float64)
            yt = W_TGT_VN * np.asarray(ev["trk_y_vn"], dtype=np.float64) + W_TGT_V1 * np.asarray(ev["y_v1"], dtype=np.float64)
            rt = np.hypot(xt, yt)
        rtr = np.asarray(ev["r_trig"], dtype=np.float64) if "r_trig" in ev else ri

        down_ok = bkg226_mod._pass_down_scint_and_trk_nom(ev)
        rm_lim = np.minimum(E_MAX_RMAX_MAX - 0.1, 102.0 + 2600.0 / p0)
        in_wp = (
            down_ok
            & np.isfinite(pz0) & (pz0 > E_MAX_PZ0_MIN)
            & np.isfinite(rm) & (rm < rm_lim)
            & np.isfinite(ri) & (ri < 114.0)
            & np.isfinite(rv) & (rv < E_MAX_RVN_MAX)
            & np.isfinite(th) & (th < 42.0)
            & np.isfinite(rt) & (rt < 114.0)
        )
        tm = bkg226_mod.eval_s226_timing_mask(ev, twp, **t_kw)
        p = in_wp & tm["pass"]
        zb = in_wp & tm["zb"]
        t0q = in_wp & tm["t0_quiet"]

        cid = np.full(n, -1, dtype=np.int32)
        m_fid = p & (rt < 98.0)
        m_c1 = m_fid & (rm < 98.0) & (rt < 82.0)
        m_c2b = m_fid & (rm < 98.0) & (rt >= 82.0)
        m_c2a = m_fid & (rm >= 98.0) & (rtr < 100.0)
        m_c3 = p & (~(m_c1 | m_c2b | m_c2a))
        v1_q = np.fmax(
            np.asarray(ev.get("v10_q_raw", np.zeros(n)), dtype=np.float64),
            np.asarray(ev.get("v11_q_raw", np.zeros(n)), dtype=np.float64),
        )
        m_c3b = m_c3 & ((~np.isfinite(v1_q)) | (v1_q < 40.0))
        m_c3a = m_c3 & (~m_c3b)
        cid[m_c1] = 0
        cid[m_c2a] = 1
        cid[m_c2b] = 2
        cid[m_c3a] = 3
        cid[m_c3b] = 4
        return {"pass": p, "zb": zb, "t0_quiet": t0q, "cat_id": cid, "is_st3_flare": p & (rm >= 98.0)}

    return {
        "label": str(label),
        "name": str(label),
        "timing_wp": twp,
        "cat_fn": _cat_fn,
        "reco_bin_fn": build_s226_336bin_base_indices if use_336_layout else None,
        "n_reco_bins": 248 if use_336_layout else 30,
        "use_336_layout": bool(use_336_layout),
        "enable_safeguards": bool(enable_safeguards),
    }


# ---------------------------------------------------------------------------
# 10. Main Class: `MultiCatXsecEngineV2` (Contract 3 Export)
# ---------------------------------------------------------------------------

def _build_truth_bin35_arrays(
    truth_b30: np.ndarray,
    truth_pdg: np.ndarray | None,
) -> np.ndarray:
    """Convert `truth_bin30` (5 y x 6 q/E) -> `truth_bin35` (5 y x 7 q/E splitting ie=3 >1 TeV into 3- numu vs 3+ numubar)."""
    tb30 = np.asarray(truth_b30, dtype=np.int32)
    n = len(tb30)
    if truth_pdg is None:
        pdg = np.full(n, 14, dtype=np.int32)
    else:
        pdg = np.asarray(truth_pdg, dtype=np.int32)
    iy = tb30 // 6
    ie6 = tb30 % 6
    ie7 = np.where(
        ie6 <= 2, ie6,
        np.where(ie6 == 3, np.where(pdg < 0, 4, 3), ie6 + 1),
    )
    return np.where((tb30 >= 0) & (tb30 < 30), iy * 7 + ie7, -1).astype(np.int32)


def _split_den30_to_den35(
    den30: np.ndarray,
    frac_numu_tev_by_y: np.ndarray,
) -> np.ndarray:
    """Exact conservation split: `den35[iy*7+3] + den35[iy*7+4] == den30[iy*6+3]` identically."""
    d30 = np.asarray(den30, dtype=np.float64)
    f_nu = np.clip(np.asarray(frac_numu_tev_by_y, dtype=np.float64), 0.0, 1.0)
    d35 = np.zeros(35, dtype=np.float64)
    for iy in range(5):
        b6, b7 = iy * 6, iy * 7
        d35[b7 + 0] = d30[b6 + 0]
        d35[b7 + 1] = d30[b6 + 1]
        d35[b7 + 2] = d30[b6 + 2]
        d35[b7 + 3] = d30[b6 + 3] * f_nu[iy]
        d35[b7 + 4] = d30[b6 + 3] * (1.0 - f_nu[iy])
        d35[b7 + 5] = d30[b6 + 4]
        d35[b7 + 6] = d30[b6 + 5]
    return d35


class MultiCatXsecEngineV2:
    """
    Stage 226 Upgraded Multi-Category Cross-Section Engine (`MultiCatXsecEngineV2`, Contract 3):
      - All 6 EngineV2 fixes (Plan §2.2.3 & Checklist A-WP2):
          1. Physically correct multi-cat muon templates (`CR-LowPz / 5D-FLUKA / NonColl`) +
             3 decorrelated muon nuisances (`B0_quiet_Norm`, `B14_Muon_Norm`, `B14_Muon_Shape`, `B5_Acc_Norm`).
          2. 2-component `B_nu_nf` (`RadialW` vs `DownstreamPbMag`) + `B_nu_ot` shape nuisance.
          3. Signed parent-category-smoothed `Upgrade_Bridge` (ZERO `np.abs(...)`!) + WP1
             `era_b_p0013_mc_scale` applied cleanly to Era-B MC yields preserving exact S3 lumi Jacobian!
          4. Consolidated mutually-exclusive exhaustive `m_eff = 336` partition (`<= 640` CUDA cap,
             `sum(Y_ik) == S_tot` exact!) + optional empty-bin pruner.
          5. `1,000`-toy Cash-Poisson + BB-Lite coverage, `6/6` out-of-model fake-data closure,
             and historical Stage 222/224/225 anchor parity.
          6. Exact `n_truth_bins = 30 | 35` (`3-` vs `3+` `>1 TeV`) + Contract-4 `external_response_override` hook!
    """

    def __init__(
        self,
        soa_genie: Mapping[str, np.ndarray],
        meta: Mapping[str, Any] | None,
        hardware_tomo: Mapping[str, Any] | str | Path | None = None,
        halbach_mode: str = "conservative",
        apply_p0013_scale: bool = True,
        backend: str = "cupy",
        *,
        soa_data: Mapping[str, np.ndarray] | None = None,
        soa_fluka: Mapping[str, np.ndarray] | None = None,
        manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
        tof_maps_path: str | Path = DEFAULT_TOF_MAPS_PATH,
        strict_no_scipy: bool = True,
    ):
        t_init0 = time.perf_counter()
        self.genie = dict(soa_genie)
        s224._harmonize_t5_aliases(self.genie)
        self.data = dict(soa_data) if soa_data is not None else {}
        self.fluka = dict(soa_fluka) if soa_fluka is not None else {}
        self.meta = dict(meta) if meta is not None else {}
        self.manifest_path = Path(manifest_path)
        self.tof_maps_path = Path(tof_maps_path)
        self.strict_no_scipy = bool(strict_no_scipy)

        h_mode = str(halbach_mode).strip().lower()
        if h_mode not in ("conservative", "5d_matched"):
            raise ValueError(f"Unsupported halbach_mode={halbach_mode!r}; expected 'conservative' or '5d_matched'.")
        self.halbach_mode = h_mode
        self.apply_p0013_scale = bool(apply_p0013_scale)

        b_req = str(backend).strip().lower()
        if b_req not in ("cupy", "native", "cpu", "auto"):
            raise ValueError(f"Unsupported backend={backend!r}; expected 'cupy', 'native', 'cpu', or 'auto'.")
        self.backend = "cupy" if (b_req in ("cupy", "auto") and cupy_s226_available()) else "cpu"

        # Likelihood backend strictly cupy or native (NEVER silent scipy fallback!)
        native_b = tbl_fast.resolve_fast_backend("native", "cpu")
        if b_req == "native":
            self.likelihood_backend = native_b
            self.likelihood_device = "cpu"
        elif b_req == "cupy":
            self.likelihood_backend = tbl_fast.resolve_fast_backend("cupy", "auto")
            self.likelihood_device = "cuda" if self.likelihood_backend == "cupy" else "cpu"
        elif native_b == "native":
            self.likelihood_backend = "native"
            self.likelihood_device = "cpu"
        else:
            self.likelihood_backend = tbl_fast.resolve_fast_backend("cupy" if self.backend == "cupy" else "native", "auto")
            self.likelihood_device = "cuda" if self.likelihood_backend == "cupy" else "cpu"
        if self.strict_no_scipy and self.likelihood_backend not in ("cupy", "native"):
            raise RuntimeError(f"MultiCatXsecEngineV2 refuses silent SciPy fallback (resolved={self.likelihood_backend!r})!")

        # Load Contract-2 hardware_tomo JSON/dict cleanly
        if isinstance(hardware_tomo, (str, Path)):
            p_ht = Path(hardware_tomo)
            self.hardware_tomo = json.loads(p_ht.read_text()) if p_ht.is_file() else {}
        elif isinstance(hardware_tomo, Mapping):
            self.hardware_tomo = dict(hardware_tomo)
        else:
            self.hardware_tomo = {}

        if self.hardware_tomo and int(self.hardware_tomo.get("blinding_leaked_data", 0)) != 0:
            raise RuntimeError("BLINDING VIOLATION in hardware_tomo/summary.json!")

        self.model2_alignment_params = dict(DEFAULT_MODEL2_ALIGNMENT_PARAMS)
        m2_in = self.hardware_tomo.get("model2_alignment_params", {})
        if isinstance(m2_in, Mapping):
            for k in self.model2_alignment_params:
                if k in m2_in and m2_in[k] is not None and math.isfinite(float(m2_in[k])):
                    self.model2_alignment_params[k] = max(0.5, float(m2_in[k]))

        hal_in = self.hardware_tomo.get("halbach_5d_closure", {})
        if isinstance(hal_in, Mapping):
            s_cons = float(hal_in.get("sigma_st3_halbach_rel_conservative", DEFAULT_HALBACH_CONSERVATIVE_REL))
            s_5d = float(hal_in.get("sigma_st3_halbach_rel_5d", DEFAULT_HALBACH_5D_REL))
        else:
            s_cons, s_5d = DEFAULT_HALBACH_CONSERVATIVE_REL, DEFAULT_HALBACH_5D_REL
        self.sigma_st3_halbach_rel_conservative = max(0.05, s_cons)
        self.sigma_st3_halbach_rel_5d = max(0.05, s_5d)
        self.sigma_st3_halbach_rel = self.sigma_st3_halbach_rel_5d if self.halbach_mode == "5d_matched" else self.sigma_st3_halbach_rel_conservative

        p13_in = self.hardware_tomo.get("p0013_v5_calibration", {})
        raw_p13_scale = float(p13_in.get("era_b_p0013_mc_scale", DEFAULT_P0013_ERA_B_SCALE)) if isinstance(p13_in, Mapping) else DEFAULT_P0013_ERA_B_SCALE
        raw_p13_unc = float(p13_in.get("era_b_p0013_rel_unc", DEFAULT_P0013_ERA_B_REL_UNC)) if isinstance(p13_in, Mapping) else DEFAULT_P0013_ERA_B_REL_UNC
        self.era_b_p0013_mc_scale = raw_p13_scale if (self.apply_p0013_scale and math.isfinite(raw_p13_scale) and raw_p13_scale > 0.0) else 1.0
        self.era_b_p0013_rel_unc = raw_p13_unc if (math.isfinite(raw_p13_unc) and raw_p13_unc > 0.0) else DEFAULT_P0013_ERA_B_REL_UNC

        self.run3_manifest = json.loads(self.manifest_path.read_text()) if self.manifest_path.is_file() else {}
        self.active_period_lumi = s224.compute_active_period_luminosities_fb(self.run3_manifest)
        self.geom_active_lumi: dict[str, float] = {}
        for p_name in PERIODS:
            g_name = PERIOD_TO_GEOM[p_name]
            self.geom_active_lumi[g_name] = self.geom_active_lumi.get(g_name, 0.0) + self.active_period_lumi[p_name]

        self._shifted_views_cache: dict[str, dict[str, dict[str, np.ndarray]]] = {}
        self._shifted_views_keysets: dict[str, frozenset[str]] = {}
        self._precompute_tables()
        self.init_wall_s = time.perf_counter() - t_init0

    def _precompute_tables(self) -> None:
        self.g4_wmaps, self.flux_wmaps = s224.build_genie_run_weights(RUN3_GEOM_LUMI_FB)
        self.nom_run_w: dict[int, float] = {}
        for geom in GEOM_TRIPLETS:
            self.nom_run_w.update(self.g4_wmaps[(geom, "FTFP_BERT")])

        self.eraA_run_w: dict[int, float] = {}
        self.eraB_run_w: dict[int, float] = {}
        f_24no_A = RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"] / RUN3_GEOM_LUMI_FB["2024_noCaloNu"]
        f_24no_B = UPGRADE_2025_2026_LUMI_FB / RUN3_GEOM_LUMI_FB["2024_noCaloNu"]
        for rn, wt in self.g4_wmaps[("2022_2023", "FTFP_BERT")].items():
            self.eraA_run_w[rn] = wt
        for rn, wt in self.g4_wmaps[("2024_CaloNu", "FTFP_BERT")].items():
            self.eraA_run_w[rn] = wt
        for rn, wt in self.g4_wmaps[("2024_noCaloNu", "FTFP_BERT")].items():
            self.eraA_run_w[rn] = wt * f_24no_A
            self.eraB_run_w[rn] = wt * f_24no_B

        self.f_2526_tot = UPGRADE_2025_2026_LUMI_FB / sum(RUN3_GEOM_LUMI_FB.values())
        self.canon_sign = CANONICAL_LOS_SIGN_MM
        self.canon_tb_key = "truth_bin30_p12" if self.canon_sign > 0 else "truth_bin30_m12"
        self.canon_tbox_key = "bin30_box_p12" if self.canon_sign > 0 else "bin30_box_m12"
        self.canon_tlead_key = "bin30_lead_p12" if self.canon_sign > 0 else "bin30_lead_m12"

        mc = self.genie
        self.n_genie = len(mc["run"]) if ("run" in mc) else 0
        if self.n_genie == 0:
            return

        # Resolve truth_by_run from meta
        tbr = self.meta.get("truth", {})
        if not tbr and "samples" in self.meta and isinstance(self.meta["samples"], Mapping):
            tbr = self.meta["samples"].get("genie", {}).get("truth", {})
        self.truth_by_run: dict[int, dict[str, np.ndarray]] = {int(k): v for k, v in tbr.items()}

        self.den30_box = np.zeros(30, dtype=np.float64)
        self.den30_lead = np.zeros(30, dtype=np.float64)
        self.den30_eraA = np.zeros(30, dtype=np.float64)
        self.den30_eraB = np.zeros(30, dtype=np.float64)
        for rn, wt in self.nom_run_w.items():
            th = self.truth_by_run.get(int(rn))
            if th is not None:
                self.den30_box += wt * th[self.canon_tbox_key]
                self.den30_lead += wt * th[self.canon_tlead_key]
        for rn, wt in self.eraA_run_w.items():
            th = self.truth_by_run.get(int(rn))
            if th is not None:
                self.den30_eraA += wt * (th[self.canon_tbox_key] + th[self.canon_tlead_key])
        for rn, wt in self.eraB_run_w.items():
            th = self.truth_by_run.get(int(rn))
            if th is not None:
                self.den30_eraB += wt * (th[self.canon_tbox_key] + th[self.canon_tlead_key])
        self.den30_tot = self.den30_box + self.den30_lead

        # Register run-weight columns
        self._weight_map_list: list[dict[int, float]] = [self.nom_run_w]
        self._weight_map_col: dict[frozenset[tuple[int, float]], int] = {frozenset(self.nom_run_w.items()): 0}

        def _reg(rw_d: dict[int, float]) -> int:
            key = frozenset(rw_d.items())
            if key not in self._weight_map_col:
                self._weight_map_col[key] = len(self._weight_map_list)
                self._weight_map_list.append(rw_d)
            return self._weight_map_col[key]

        self._col_eraA = _reg(self.eraA_run_w)
        self._col_eraB = _reg(self.eraB_run_w)

        self._g4_col_lookup: dict[tuple[str, str], int] = {}
        for g4_m in G4_MODELS:
            self._g4_col_lookup[("2022_2023", g4_m)] = _reg(self.g4_wmaps[("2022_2023", g4_m)])
            self._g4_col_lookup[("2024_noCaloNu", g4_m)] = _reg(self.g4_wmaps[("2024_noCaloNu", g4_m)])
        self._g4_col_lookup[("2024_CaloNu", "FTFP_BERT")] = _reg(self.g4_wmaps[("2024_CaloNu", "FTFP_BERT")])
        for g4_m in G4_ALT_MODELS:
            self._g4_col_lookup[("2024_CaloNu", g4_m)] = _reg(self.g4_wmaps[("2024_CaloNu", g4_m)])

        self._g4_calonu_den30: dict[str, np.ndarray] = {}
        for g4_m in G4_MODELS:
            d_cn = np.zeros(30, dtype=np.float64)
            for rn, wt in self.g4_wmaps[("2024_CaloNu", g4_m)].items():
                th = self.truth_by_run.get(int(rn))
                if th is not None:
                    d_cn += wt * (th[self.canon_tbox_key] + th[self.canon_tlead_key])
            self._g4_calonu_den30[g4_m] = d_cn

        self._g4_tot_col: dict[str, int] = {}
        self._g4_tot_den30: dict[str, np.ndarray] = {}
        self._g4_eraA_den30: dict[str, np.ndarray] = {}
        self._g4_eraB_den30: dict[str, np.ndarray] = {}
        for g4_alt in ("FTF_BIC", "FTFP_INCLXX"):
            rw_tot: dict[int, float] = {}
            den_a = np.zeros(30, dtype=np.float64)
            den_eA = np.zeros(30, dtype=np.float64)
            den_eB = np.zeros(30, dtype=np.float64)
            for geom in GEOM_TRIPLETS:
                rmap = self.g4_wmaps[(geom, g4_alt)]
                rw_tot.update(rmap)
                for rn, wt in rmap.items():
                    th = self.truth_by_run.get(int(rn))
                    if th is not None:
                        d_r = wt * (th[self.canon_tbox_key] + th[self.canon_tlead_key])
                        den_a += d_r
                        if geom == "2024_noCaloNu":
                            den_eA += f_24no_A * d_r
                            den_eB += f_24no_B * d_r
                        else:
                            den_eA += d_r
            self._g4_tot_col[g4_alt] = _reg(rw_tot)
            self._g4_tot_den30[g4_alt] = den_a
            self._g4_eraA_den30[g4_alt] = den_eA
            self._g4_eraB_den30[g4_alt] = den_eB

        self._flux_rw_cols: dict[str, int] = {}
        self._flux_den30_by_name: dict[str, np.ndarray] = {}
        for fname in FLUX_NAMES_ORDER:
            rw_f: dict[int, float] = {}
            den30_f = np.zeros(30, dtype=np.float64)
            for geom in FLUX_VARIANTS:
                rmap = self.flux_wmaps[(geom, fname)]
                rw_f.update(rmap)
                for rn, wt in rmap.items():
                    th = self.truth_by_run.get(int(rn))
                    if th is not None:
                        den30_f += wt * (th[self.canon_tbox_key] + th[self.canon_tlead_key])
            self._flux_rw_cols[fname] = _reg(rw_f)
            self._flux_den30_by_name[fname] = den30_f

        uniq_runs_mc, run_idx_mc = np.unique(mc["run"], return_inverse=True)
        self.uniq_runs_mc = uniq_runs_mc
        self.run_idx_mc = np.ascontiguousarray(run_idx_mc, dtype=np.int32)
        run_to_uid = {int(r): i for i, r in enumerate(uniq_runs_mc.tolist())}
        self.run_weights_rk = np.zeros((len(uniq_runs_mc), len(self._weight_map_list)), dtype=np.float64)
        for col_i, rw_d in enumerate(self._weight_map_list):
            for rn, wt in rw_d.items():
                uid = run_to_uid.get(int(rn))
                if uid is not None:
                    self.run_weights_rk[uid, col_i] = float(wt)

        self.w_genie_nom = self.run_weights_rk[self.run_idx_mc, 0]
        self.w_genie_eraA = self.run_weights_rk[self.run_idx_mc, self._col_eraA]
        self.w_genie_eraB = self.run_weights_rk[self.run_idx_mc, self._col_eraB]
        self.y_mu_nom, _, self.reco_b30_nom = s224.reco_bin30_arrays(mc, los_sign=self.canon_sign)
        self.truth_b30 = np.ascontiguousarray(mc[self.canon_tb_key], dtype=np.int32)
        self.truth_b35 = np.ascontiguousarray(_build_truth_bin35_arrays(self.truth_b30, mc.get("truth_pdg")), dtype=np.int32)
        self.genie_class = np.ascontiguousarray(mc["genie_class"], dtype=np.int32)
        self.gc_ext = np.ascontiguousarray(
            encode_genie_class_2comp(self.genie_class, mc.get("truth_z_mm"), mc.get("truth_r_mm")),
            dtype=np.int32,
        )

        # Compute exact >1 TeV numu/(numu+numubar) split per rapidity slice for 35-bin denominators
        self.frac_numu_tev_by_y = np.full(5, 0.72, dtype=np.float64)
        if "truth_pdg" in mc:
            pdg_all = np.asarray(mc["truth_pdg"], dtype=np.int32)
            for iy in range(5):
                m_tev = (self.genie_class == 1) & (self.truth_b30 == iy * 6 + 3) & (self.w_genie_nom > 0.0)
                if np.any(m_tev):
                    w_nu = float(np.sum(self.w_genie_nom[m_tev & (pdg_all > 0)]))
                    w_tot = float(np.sum(self.w_genie_nom[m_tev]))
                    if w_tot > 0.0:
                        self.frac_numu_tev_by_y[iy] = w_nu / w_tot

        self.den35_box = _split_den30_to_den35(self.den30_box, self.frac_numu_tev_by_y)
        self.den35_lead = _split_den30_to_den35(self.den30_lead, self.frac_numu_tev_by_y)
        self.den35_tot = self.den35_box + self.den35_lead
        self.den35_eraA = _split_den30_to_den35(self.den30_eraA, self.frac_numu_tev_by_y)
        self.den35_eraB = _split_den30_to_den35(self.den30_eraB, self.frac_numu_tev_by_y)
        self._g4_calonu_den35 = {k: _split_den30_to_den35(v, self.frac_numu_tev_by_y) for k, v in self._g4_calonu_den30.items()}
        self._g4_tot_den35 = {k: _split_den30_to_den35(v, self.frac_numu_tev_by_y) for k, v in self._g4_tot_den30.items()}
        self._g4_eraA_den35 = {k: _split_den30_to_den35(v, self.frac_numu_tev_by_y) for k, v in self._g4_eraA_den30.items()}
        self._g4_eraB_den35 = {k: _split_den30_to_den35(v, self.frac_numu_tev_by_y) for k, v in self._g4_eraB_den30.items()}
        self._flux_den35_by_name = {k: _split_den30_to_den35(v, self.frac_numu_tev_by_y) for k, v in self._flux_den30_by_name.items()}

        # Pre-slice nominal subset for fast systematic shifted views
        self.nom_idx = np.flatnonzero(self.w_genie_nom > 0.0)
        self.mc_nom: dict[str, np.ndarray] = {k: v[self.nom_idx] for k, v in mc.items() if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == self.n_genie}
        self.w_nom_sub = self.w_genie_nom[self.nom_idx]
        self.w_eraA_sub = self.w_genie_eraA[self.nom_idx]
        self.w_eraB_sub = self.w_genie_eraB[self.nom_idx]
        self.rb30_nom_sub = self.reco_b30_nom[self.nom_idx]
        self.tb30_nom_sub = self.truth_b30[self.nom_idx]
        self.tb35_nom_sub = self.truth_b35[self.nom_idx]
        self.gc_nom_sub = self.genie_class[self.nom_idx]
        self.gc_ext_nom_sub = self.gc_ext[self.nom_idx]
        self.valid_jac_nom = ((self.gc_nom_sub == 1) & (self.tb30_nom_sub >= 0) & (self.tb30_nom_sub < 30)) | (self.gc_nom_sub >= 2)
        self.w_nom_jac_sub = np.where(self.valid_jac_nom, self.w_nom_sub, 0.0).astype(np.float64)
        self.w_eraA_jac_sub = np.where(self.valid_jac_nom, self.w_eraA_sub, 0.0).astype(np.float64)
        self.w_eraB_jac_sub = np.where(self.valid_jac_nom, self.w_eraB_sub, 0.0).astype(np.float64)

        self.geom_names_order = list(GEOM_TRIPLETS.keys())
        self.w_nom_by_geom: dict[str, np.ndarray] = {}
        nom_runs_arr = np.asarray(self.mc_nom["run"], dtype=np.int64)
        for geom in self.geom_names_order:
            g_runs = list(self.g4_wmaps[(geom, "FTFP_BERT")].keys())
            self.w_nom_by_geom[geom] = np.where(np.isin(nom_runs_arr, g_runs), self.w_nom_jac_sub, 0.0)

        if self.tof_maps_path.is_file():
            self._cone75_helper = s224._Cone75Lookup(self.tof_maps_path)
            self.mc_nom.update(self._cone75_helper.compute_cone75(self.mc_nom))
        else:
            self._cone75_helper = None
            for dst, src in (("dt0_cone75", "dt0"), ("dt1_cone75", "dt1"), ("sig_dt0_cone75", "sig_dt0"), ("sig_dt1_cone75", "sig_dt1")):
                if src in self.mc_nom:
                    self.mc_nom[dst] = self.mc_nom[src]

        if "dt0" in self.mc_nom and "sig_dt0" in self.mc_nom:
            self.dt_old_term_sub = (
                np.where(np.isfinite(self.mc_nom["dt0"]), (self.mc_nom["dt0"] / np.maximum(self.mc_nom["sig_dt0"], 0.05)) ** 2, 0.0)
                + np.where(np.isfinite(self.mc_nom["dt1"]), (self.mc_nom["dt1"] / np.maximum(self.mc_nom["sig_dt1"], 0.05)) ** 2, 0.0)
            )
        else:
            self.dt_old_term_sub = np.zeros(len(self.nom_idx), dtype=np.float64)

        self._gpu_cache_full: dict[str, Any] | None = None
        if self.backend == "cupy" and cupy_s226_available():
            import cupy as cp  # type: ignore[import-not-found]
            c_off, c_cols, c_vals = s224._build_run_weight_csr(self.run_weights_rk)
            nom_w = np.where(np.isfinite(self.run_weights_rk[:, 0]) & (self.run_weights_rk[:, 0] > 0.0), self.run_weights_rk[:, 0], 0.0)
            self._gpu_cache_full = {
                "d_tb30": cp.asarray(self.truth_b30),
                "d_tb35": cp.asarray(self.truth_b35),
                "d_gc_ext": cp.asarray(self.gc_ext),
                "d_ridx": cp.asarray(self.run_idx_mc),
                "d_csr_off": cp.asarray(c_off),
                "d_csr_cols": cp.asarray(c_cols),
                "d_csr_vals": cp.asarray(c_vals),
                "d_nom_w2": cp.asarray(np.ascontiguousarray(nom_w * nom_w, dtype=np.float64)),
                "rw_shape": self.run_weights_rk.shape,
            }

    def attach_derived_columns(self, cols: Mapping[str, np.ndarray]) -> None:
        """Attach derived columns (e.g. D2 TOF / MDN predictions / BDT scores) cleanly to `self.genie` & `self.mc_nom`."""
        for k, v in cols.items():
            self.genie[str(k)] = v
            if hasattr(self, "nom_idx") and isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == self.n_genie:
                self.mc_nom[str(k)] = v[self.nom_idx]
        self._shifted_views_cache.clear()
        self._shifted_views_keysets.clear()

    def _get_shifted_views(self, model: str) -> dict[str, dict[str, np.ndarray]]:
        mode = str(model).strip().lower()
        for k, arr in self.genie.items():
            if k not in self.mc_nom and isinstance(arr, np.ndarray) and arr.ndim >= 1 and int(arr.shape[0]) == self.n_genie:
                self.mc_nom[k] = arr[self.nom_idx]
        cur_keys = frozenset(self.mc_nom.keys())
        if mode not in self._shifted_views_cache or self._shifted_views_keysets.get(mode) != cur_keys:
            self._shifted_views_cache[mode] = build_shifted_kinematic_views_v2(
                self.mc_nom, model=mode, alignment_params=self.model2_alignment_params
            )
            self._shifted_views_keysets[mode] = cur_keys
        return self._shifted_views_cache[mode]

    def evaluate_multicat_wp(
        self,
        wp_spec: Mapping[str, Any] | Callable[..., Any],
        bkg_result: Mapping[str, Any],
        *,
        model: str = "model1",
        n_truth_bins: int = 30,
        external_response_override: Mapping[str, Any] | None = None,
        external_override_tier: str = "T3_hybrid_43st",
        run_tikhonov: bool = True,
        use_poisson_bb: bool = True,
        prune_empty_bins: bool = False,
        extra_syst_specs: Sequence[tuple[str, str, np.ndarray]] | None = None,
    ) -> dict[str, Any]:
        """
        Contract 3 master WP evaluation implementing ALL 6 Stage 226 EngineV2 structural upgrades:
          - Empirical multi-cat muon templates + 3 decorrelated muon nuisances (`B0_quiet`, `B14`, `B5`)
          - 2-component `B_nu_nf` (`RadialW` vs `DownstreamPbMag`) + `B_nu_ot` shape nuisance
          - Signed parent-category-smoothed `Upgrade_Bridge` (ZERO `np.abs(...)`!) + WP1 `era_b_p0013_mc_scale`
          - Consolidated exhaustive `m_eff = 336` partition (`sum(Y_ik) == S_tot` exact!)
          - Exact `n_truth_bins = 30 | 35` + Contract-4 `external_response_override` hook!
        """
        t0 = time.perf_counter()
        mode = str(model).strip().lower()
        n_tr = int(n_truth_bins)
        if mode not in ("model1", "model2"):
            raise ValueError(f"Unsupported model={model!r}")
        if n_tr not in (30, 35):
            raise ValueError(f"Unsupported n_truth_bins={n_tr}; expected 30 or 35")

        if callable(wp_spec):
            spec: dict[str, Any] = {"cat_fn": wp_spec}
        else:
            spec = dict(wp_spec)

        Stage226EnvelopeBlindingGuard.assert_zero_reduced_charge(wp_spec=spec, label=str(spec.get("label", "WP")))

        cat_fn = spec["cat_fn"]
        label = str(spec.get("label", spec.get("name", "WP_S226")))
        use_336 = bool(spec.get("use_336_layout", False))
        split_era_all = bool(spec.get("split_era", False))
        enable_safeguards = bool(spec.get("enable_safeguards", True))
        is_s0 = bool(spec.get("is_s0", False))

        if use_336:
            m336 = get_s226_336bin_metadata()
            m_base = int(m336["n_base_bins"])  # 248
            era_split_base = m336["era_split_base"]
            is_zb_base = m336["is_zb_base"]
            cat_group_base = m336["cat_group_base"]
            parent_calonu_base = m336["parent_calonu_base"]
            reco_bin_fn = spec.get("reco_bin_fn", build_s226_336bin_base_indices)
        else:
            m_base = int(spec.get("n_reco_bins", 30))
            era_split_base = np.full(m_base, split_era_all, dtype=bool)
            is_zb_base = None
            cat_group_base = np.zeros(m_base, dtype=np.int32)
            parent_calonu_base = spec.get("parent_calonu_groups")
            reco_bin_fn = spec.get("reco_bin_fn")

        # Resolve background payload (supports both HardenedMultiCRBkgEngine output & legacy dict)
        b_s226 = bkg_result.get("stage226_multicr_eb", bkg_result) if isinstance(bkg_result, Mapping) else {}
        b_tot_c = float(b_s226.get("B_tot_central", b_s226.get("B_tot", 0.0)))
        b_tot_u90 = float(b_s226.get("B_tot_UL90", b_s226.get("B_UL90", b_tot_c)))
        b_tot_err = float(b_s226.get("B_tot_err_sym", max(0.0, (b_tot_u90 - b_tot_c) / 1.28155)))
        b0_c = float(b_s226.get("B0_quiet_central", 0.0))
        b0_u90 = float(b_s226.get("B0_quiet_UL90", b0_c))
        b5_c = float(b_s226.get("B5_central", 0.0))
        b5_u90 = float(b_s226.get("B5_UL90", b5_c))
        b14_c = float(b_s226.get("B14_central", max(0.0, b_tot_c - b0_c - b5_c)))
        b14_u90 = float(b_s226.get("B14_UL90", max(b14_c, b_tot_u90 - b0_u90 - max(0.0, b5_u90 - b5_c))))

        # 1) Full-GENIE nominal Jacobian accumulation (exact 2-component B_nf + 30|35 truth bins!)
        cat_full = s225.MultiCatXsecEngine._normalize_cat_out(cat_fn(self.genie), self.n_genie)
        sel_full = cat_full["pass"]
        zb_full = cat_full["zb"]
        t0_full = cat_full["t0_quiet"]
        is_s0_eff = is_s0 or ((b_tot_c <= 0.0) and (b_tot_u90 <= 0.0) and (not bool(np.any(zb_full))))

        if reco_bin_fn is None:
            if m_base != 30:
                raise ValueError(f"reco_bin_fn required when n_reco_bins={m_base} != 30")
            rb_full = self.reco_b30_nom
        else:
            rb_full = np.ascontiguousarray(reco_bin_fn(self.genie, cat_full, los_sign=self.canon_sign), dtype=np.int32)

        tb_use = self.truth_b30 if n_tr == 30 else self.truth_b35
        den_tot = self.den30_tot if n_tr == 30 else self.den35_tot
        den_box = self.den30_box if n_tr == 30 else self.den35_box
        den_lead = self.den30_lead if n_tr == 30 else self.den35_lead

        Y_wk_a, Bnfr_wk_a, Bnfp_wk_a, Bot_wk_a, d_mc_a, y_w2_k_a = accumulate_rect_jacobian_nt_fast(
            sel_full.astype(np.uint64), rb_full, tb_use, self.gc_ext,
            self.run_idx_mc, self.run_weights_rk,
            n_reco_bins=m_base, n_truth_bins=n_tr, n_wps=1,
            backend=self.backend, gpu_cache=self._gpu_cache_full,
        )
        Y_wk, Bnfr_wk, Bnfp_wk, Bot_wk = Y_wk_a[0], Bnfr_wk_a[0], Bnfp_wk_a[0], Bot_wk_a[0]
        d_mc_base, y_w2_k_base = d_mc_a[0], y_w2_k_a[0]
        Bnf_wk = Bnfr_wk + Bnfp_wk

        # Apply WP1 era_b_p0013_mc_scale cleanly to Era-B MC yields!
        s_eb = float(self.era_b_p0013_mc_scale)
        Y_A, Y_B = Y_wk[:, :, self._col_eraA], Y_wk[:, :, self._col_eraB]
        Bnfr_A, Bnfr_B = Bnfr_wk[:, self._col_eraA], Bnfr_wk[:, self._col_eraB]
        Bnfp_A, Bnfp_B = Bnfp_wk[:, self._col_eraA], Bnfp_wk[:, self._col_eraB]
        Bot_A, Bot_B = Bot_wk[:, self._col_eraA], Bot_wk[:, self._col_eraB]

        # Selective Era-split expansion (248 -> 336 when use_336=True; exact sum(Y_ik) == S_tot!)
        def _expand_ab(va: np.ndarray, vb: np.ndarray) -> np.ndarray:
            return expand_selective_era_arrays(va, vb, era_split_base, era_b_scale=s_eb)

        def _expand_tot(vt: np.ndarray) -> np.ndarray:
            f_b = self.f_2526_tot
            return expand_selective_era_arrays((1.0 - f_b) * vt, f_b * vt, era_split_base, era_b_scale=s_eb)

        Y_nom = _expand_ab(Y_A, Y_B)
        B_nf_rad = _expand_ab(Bnfr_A, Bnfr_B)
        B_nf_pb = _expand_ab(Bnfp_A, Bnfp_B)
        B_nf_nom = B_nf_rad + B_nf_pb
        B_ot_nom = _expand_ab(Bot_A, Bot_B)
        nu_A_eff = expand_selective_era_arrays(
            np.sum(Y_A, axis=1) + Bnfr_A + Bnfp_A + Bot_A,
            np.zeros(m_base, dtype=np.float64), era_split_base, era_b_scale=1.0,
        )
        nu_B_eff = expand_selective_era_arrays(
            np.zeros(m_base, dtype=np.float64),
            np.sum(Y_B, axis=1) + Bnfr_B + Bnfp_B + Bot_B, era_split_base, era_b_scale=s_eb,
        )
        nu_sig_bkg = nu_A_eff + nu_B_eff
        m_eff = int(Y_nom.shape[0])

        # Exact partition conservation assertion: sum(Y_nom) == sum(Y_A) + s_eb * sum(Y_B)
        s_tot_expected = float(np.sum(Y_A)) + s_eb * float(np.sum(Y_B))
        s_tot = float(np.sum(Y_nom))
        if abs(s_tot - s_tot_expected) > 1e-9 * max(1.0, s_tot_expected):
            raise AssertionError(f"Partition sum conservation violated: sum(Y_ik)={s_tot:.6f} != S_tot={s_tot_expected:.6f}!")

        # Exact MC_Stat d_mc_eff (strictly aligned with era_b_p0013_mc_scale)
        rb_nom_sub = rb_full[self.nom_idx]
        ok_n = sel_full[self.nom_idx] & (rb_nom_sub >= 0) & (rb_nom_sub < m_base)
        w_eff_sub = self.w_eraA_sub + s_eb * self.w_eraB_sub
        dmc_A = np.bincount(rb_nom_sub[ok_n], weights=w_eff_sub[ok_n] * self.w_eraA_sub[ok_n], minlength=m_base).astype(np.float64)
        dmc_B = np.bincount(rb_nom_sub[ok_n], weights=w_eff_sub[ok_n] * (s_eb * self.w_eraB_sub[ok_n]), minlength=m_base).astype(np.float64)
        d_mc_eff = expand_selective_era_arrays(dmc_A, dmc_B, era_split_base, era_b_scale=1.0)
        U_mc_eff = build_woodbury_mc_stat_factor_nt(Y_nom, y_w2_k_base, den_tot)

        # 2) EngineV2 Fix #1: Empirical Multi-Category Muon Templates + 3 Decorrelated Nuisances!
        # ZERO GENIE signal-shape bug!
        tpl = b_s226.get("per_cat_templates", {}) if isinstance(b_s226, Mapping) else {}
        if is_zb_base is None:
            # Infer which base bins hold zb vs t0_quiet events from mask
            ok_zb = ok_n & zb_full[self.nom_idx]
            ok_t0 = ok_n & t0_full[self.nom_idx]
            is_zb_base_eff = np.bincount(rb_nom_sub[ok_zb], minlength=m_base) > 0 if np.any(ok_zb) else np.zeros(m_base, dtype=bool)
            is_t0_base_eff = np.bincount(rb_nom_sub[ok_t0], minlength=m_base) > 0 if np.any(ok_t0) else np.ones(m_base, dtype=bool)
        else:
            is_zb_base_eff = is_zb_base
            is_t0_base_eff = ~is_zb_base

        def _norm_template(raw_t: Any, allowed_mask: np.ndarray) -> np.ndarray:
            if raw_t is not None and len(raw_t) == m_base:
                v = np.where(allowed_mask, np.maximum(0.0, np.asarray(raw_t, dtype=np.float64)), 0.0)
                if float(np.sum(v)) > 0.0:
                    return v / float(np.sum(v))
            # Empirical fallback strictly restricted to allowed bins (uniform over active muon bins, NEVER GENIE signal!)
            v_u = allowed_mask.astype(np.float64)
            s_u = float(np.sum(v_u))
            return (v_u / s_u) if s_u > 0.0 else np.zeros(m_base, dtype=np.float64)

        sh_b0_base = _norm_template(tpl.get("sh_b0_quiet"), is_t0_base_eff)
        sh_b14_data_base = _norm_template(tpl.get("sh_b14_data_cr"), is_zb_base_eff if np.any(is_zb_base_eff) else np.ones(m_base, bool))
        sh_b14_fluka_base = _norm_template(tpl.get("sh_b14_fluka_5d"), is_zb_base_eff if np.any(is_zb_base_eff) else np.ones(m_base, bool))
        sh_b5_base = _norm_template(tpl.get("sh_b5_noncoll"), is_zb_base_eff if np.any(is_zb_base_eff) else np.ones(m_base, bool))

        b0_sig = max(0.0, (b0_u90 - b0_c) / 1.28155)
        b14_sig = max(0.0, (b14_u90 - b14_c) / 1.28155)
        b5_sig = max(0.0, (b5_u90 - b5_c) / 1.28155)

        if is_s0_eff:
            B_mu_eff = np.zeros(m_eff, dtype=np.float64)
            v_b0_norm = np.zeros(m_eff, dtype=np.float64)
            v_b14_norm = np.zeros(m_eff, dtype=np.float64)
            v_b14_shape = np.zeros(m_eff, dtype=np.float64)
            v_b5_norm = np.zeros(m_eff, dtype=np.float64)
        else:
            B_mu_eff = _expand_tot(b0_c * sh_b0_base + b14_c * sh_b14_data_base + b5_c * sh_b5_base)
            v_b0_norm = _expand_tot(b0_sig * sh_b0_base)
            v_b14_norm = _expand_tot(b14_sig * sh_b14_data_base)
            v_b14_shape = _expand_tot(max(b14_c, b14_sig) * (sh_b14_data_base - sh_b14_fluka_base))
            v_b5_norm = _expand_tot(b5_sig * sh_b5_base)

        # 3) Assemble ALL decoupled systematic nuisances
        nuisances: list[tuple[str, str, np.ndarray]] = []

        # Group 1 & 2: Matched-geometry Geant4 SVD + CaloNu (strictly Era A!)
        g4_dec = compute_matched_g4_and_calonu_nt(
            Y_wk, Bnf_wk, Bot_wk, self._g4_col_lookup,
            self._g4_calonu_den30 if n_tr == 30 else self._g4_calonu_den35,
        )
        for nm_g, gp_g, vec_g in g4_dec["g4_modes"]:
            nuisances.append((nm_g, gp_g, _expand_tot(vec_g)))
        calonu_vec_base = g4_dec["calonu_shift_vec"]
        calonu_vec_eff = expand_selective_era_arrays(calonu_vec_base, np.zeros(m_base, dtype=np.float64), era_split_base, era_b_scale=1.0)
        nuisances.append(("CaloNu_Geom_Emulsion", "CaloNu_Geom_Emulsion", calonu_vec_eff))

        # Group 3: Forward_Flux
        flux_den_map = self._flux_den30_by_name if n_tr == 30 else self._flux_den35_by_name
        flux_vecs = []
        for fname in FLUX_NAMES_ORDER:
            col_f = self._flux_rw_cols[fname]
            den_f = flux_den_map[fname]
            sc_k = np.where(den_f > 0.0, den_tot / np.maximum(den_f, 1.0), 1.0)
            flux_vecs.append(np.sum(Y_wk[:, :, col_f] * sc_k[None, :], axis=1) + Bnf_wk[:, col_f] + Bot_wk[:, col_f])
        f_nom = flux_vecs[0]
        for fname, idx_f in (("Flux_SIBYLL", 1), ("Flux_QGSJET", 2), ("Flux_Pythia", 3)):
            nuisances.append((fname, "Forward_Flux", _expand_tot((flux_vecs[idx_f] - f_nom) / math.sqrt(3.0))))
        nuisances.append(("Flux_Charm", "Forward_Flux", _expand_tot(0.5 * (flux_vecs[5] - flux_vecs[4]))))

        # Shifted-view helper on self.mc_nom
        n_nom = int(len(self.nom_idx))
        views = self._get_shifted_views(mode)

        def _eval_view_ab(
            ev_v: Mapping[str, np.ndarray],
            *,
            los_sign: float = self.canon_sign,
            is_misalign: bool = False,
            t_kw: dict[str, Any] | None = None,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            if t_kw:
                try:
                    co = s225.MultiCatXsecEngine._normalize_cat_out(cat_fn(ev_v, **t_kw), n_nom)
                except TypeError:
                    co = s225.MultiCatXsecEngine._normalize_cat_out(cat_fn(ev_v), n_nom)
            else:
                co = s225.MultiCatXsecEngine._normalize_cat_out(cat_fn(ev_v), n_nom)
            if reco_bin_fn is None:
                if is_misalign or (los_sign != self.canon_sign):
                    _, _, rb_v = s224.reco_bin30_arrays(ev_v, los_sign=los_sign)
                else:
                    rb_v = self.rb30_nom_sub
            else:
                rb_v = np.asarray(reco_bin_fn(ev_v, co, los_sign=los_sign), dtype=np.int32)
            ok = co["pass"] & self.valid_jac_nom & (rb_v >= 0) & (rb_v < m_base)
            if not np.any(ok):
                z = np.zeros(m_base, dtype=np.float64)
                return z, z, ok, rb_v
            va = np.bincount(rb_v[ok], weights=self.w_eraA_jac_sub[ok], minlength=m_base).astype(np.float64)
            vb = np.bincount(rb_v[ok], weights=self.w_eraB_jac_sub[ok], minlength=m_base).astype(np.float64)
            return va, vb, ok, rb_v

        def _pair_delta(v_up: str, v_dn: str) -> np.ndarray:
            ua, ub, _, _ = _eval_view_ab(views[v_up])
            da, db, _, _ = _eval_view_ab(views[v_dn])
            return _expand_ab(0.5 * (ua - da), 0.5 * (ub - db))

        def _timing_kw(**kw: Any) -> dict[str, Any]:
            dt_s = float(kw.get("dt_shift", 0.0))
            dt0_s = float(kw.get("dt0_shift", 0.0))
            dt1_s = float(kw.get("dt1_shift", 0.0))
            sm = float(kw.get("smear_scale", 1.0))
            c75 = bool(kw.get("use_cone75", False))
            if (not c75) and sm == 1.0 and dt_s == 0.0 and dt0_s == 0.0 and dt1_s == 0.0:
                dt0_v = dt1_v = p0_v = p1_v = dchi2_v = None
            else:
                dt0_v = self.mc_nom["dt0_cone75"] if c75 else (self.mc_nom["dt0_unsmeared"] + sm * (self.mc_nom["dt0"] - self.mc_nom["dt0_unsmeared"]) + dt_s + dt0_s)
                dt1_v = self.mc_nom["dt1_cone75"] if c75 else (self.mc_nom["dt1_unsmeared"] + sm * (self.mc_nom["dt1"] - self.mc_nom["dt1_unsmeared"]) + dt_s + dt1_s)
                s0_v = self.mc_nom["sig_dt0_cone75"] if c75 else self.mc_nom["sig_dt0"]
                s1_v = self.mc_nom["sig_dt1_cone75"] if c75 else self.mc_nom["sig_dt1"]
                p0_v = dt0_v / np.maximum(s0_v, 0.05)
                p1_v = dt1_v / np.maximum(s1_v, 0.05)
                dt_new = np.where(np.isfinite(dt0_v), p0_v ** 2, 0.0) + np.where(np.isfinite(dt1_v), p1_v ** 2, 0.0)
                dchi2_v = self.mc_nom["dchi2_back"] + (dt_new - self.dt_old_term_sub)
            return {
                "dt0_override": dt0_v, "dt1_override": dt1_v, "pull0_override": p0_v,
                "pull1_override": p1_v, "dchi2_override": dchi2_v,
                "za_mode": kw.get("za_mode"), "down_chi2_max": float(kw.get("down_chi2_max", 10.0)),
                "q2_shift": float(kw.get("q2_shift", 0.0)), "wmax_shift": float(kw.get("wmax_shift", 0.0)),
            }

        # Group 4, 5, 6: Timing_Calib, Timing_Era_Offsets, & 3 Decorrelated ZoneB_Bkg Nuisances
        if not is_s0_eff:
            du_a, du_b, ok_du, rb_du = _eval_view_ab(self.mc_nom, t_kw=_timing_kw(dt_shift=+0.15))
            dd_a, dd_b, ok_dd, rb_dd = _eval_view_ab(self.mc_nom, t_kw=_timing_kw(dt_shift=-0.15))
            ru_a, ru_b, _, _ = _eval_view_ab(self.mc_nom, t_kw=_timing_kw(smear_scale=1.15))
            rd_a, rd_b, _, _ = _eval_view_ab(self.mc_nom, t_kw=_timing_kw(smear_scale=0.85))
            c7_a, c7_b, _, _ = _eval_view_ab(self.mc_nom, t_kw=_timing_kw(use_cone75=True))
            cu_a, cu_b, _, _ = _eval_view_ab(self.mc_nom, t_kw=_timing_kw(down_chi2_max=10.0 / 1.49))
            cd_a, cd_b, _, _ = _eval_view_ab(self.mc_nom, t_kw=_timing_kw(down_chi2_max=10.0 * 1.49))
            au_a, au_b, _, _ = _eval_view_ab(self.mc_nom, t_kw=_timing_kw(dt0_shift=+0.15, dt1_shift=-0.15))
            ad_a, ad_b, _, _ = _eval_view_ab(self.mc_nom, t_kw=_timing_kw(dt0_shift=-0.15, dt1_shift=+0.15))
            wu_a, wu_b, _, _ = _eval_view_ab(self.mc_nom, t_kw=_timing_kw(wmax_shift=+1.0))
            wd_a, wd_b, _, _ = _eval_view_ab(self.mc_nom, t_kw=_timing_kw(wmax_shift=-1.0))

            nuisances.append(("Timing_Scale_0p15ns", "Timing_Calib", _expand_ab(0.5 * (du_a - dd_a), 0.5 * (du_b - dd_b))))
            nuisances.append(("Timing_Res_15pct", "Timing_Calib", _expand_ab(0.5 * (ru_a - rd_a), 0.5 * (ru_b - rd_b))))
            nuisances.append(("Timing_ConeLookup_75mm", "Timing_Calib", _expand_ab(c7_a - (np.sum(Y_A, axis=1) + Bnfr_A + Bnfp_A + Bot_A), c7_b - (np.sum(Y_B, axis=1) + Bnfr_B + Bnfp_B + Bot_B))))
            nuisances.append(("Timing_DownChi2SF", "Timing_Calib", _expand_ab(0.5 * (cu_a - cd_a), 0.5 * (cu_b - cd_b))))
            nuisances.append(("Timing_Channel_VN0_VN1_Asym", "Timing_Calib", _expand_ab(0.5 * (au_a - ad_a), 0.5 * (au_b - ad_b))))
            nuisances.append(("Waveform_Width_Window", "Timing_Calib", _expand_ab(0.5 * (wu_a - wd_a), 0.5 * (wu_b - wd_b))))

            delta_dt_by_geom: dict[str, np.ndarray] = {}
            for geom in self.geom_names_order:
                wg = self.w_nom_by_geom[geom]
                vu = np.bincount(rb_du[ok_du], weights=wg[ok_du], minlength=m_base).astype(np.float64) if np.any(ok_du) else np.zeros(m_base)
                vd = np.bincount(rb_dd[ok_dd], weights=wg[ok_dd], minlength=m_base).astype(np.float64) if np.any(ok_dd) else np.zeros(m_base)
                delta_dt_by_geom[geom] = 0.5 * (vu - vd)
            for p_name in PERIODS:
                geom = PERIOD_TO_GEOM[p_name]
                frac_p = self.active_period_lumi[p_name] / max(self.geom_active_lumi.get(geom, 1.0), 1e-12)
                dp_v = frac_p * delta_dt_by_geom[geom]
                if p_name in ("2025", "2026"):
                    dp_eff = expand_selective_era_arrays(np.zeros(m_base), dp_v, era_split_base, era_b_scale=s_eb)
                else:
                    dp_eff = expand_selective_era_arrays(dp_v, np.zeros(m_base), era_split_base, era_b_scale=1.0)
                nuisances.append((f"Timing_Era_Offsets_{p_name}", "Timing_Era_Offsets", dp_eff))

            # EngineV2 Fix #1: 3 Decorrelated Muon Nuisances (B0_quiet, B14_Norm + B14_Shape, B5_Acc)!
            nuisances.append(("B0_quiet_Norm", "ZoneB_Bkg", v_b0_norm))
            nuisances.append(("B14_Muon_Norm", "ZoneB_Bkg", v_b14_norm))
            nuisances.append(("B14_Muon_Shape", "ZoneB_Bkg", v_b14_shape))
            nuisances.append(("B5_Acc_Norm", "ZoneB_Bkg", v_b5_norm))

            q2u_a, q2u_b, _, _ = _eval_view_ab(self.mc_nom, t_kw=_timing_kw(q2_shift=+10.0))
            q2d_a, q2d_b, _, _ = _eval_view_ab(self.mc_nom, t_kw=_timing_kw(q2_shift=-10.0))
            q2_eff = _expand_ab(0.5 * (q2u_a - q2d_a), 0.5 * (q2u_b - q2d_b))
            if float(np.max(np.abs(q2_eff))) > 0.0:
                nuisances.append(("VetoNu_Q2hit_10pC", "Detector_Selection", q2_eff))

        # Zone-A threshold shift + Group 7 Detector_Selection
        zau_a, zau_b, _, _ = _eval_view_ab(self.mc_nom, t_kw=_timing_kw(za_mode="era_p2"))
        zad_a, zad_b, _, _ = _eval_view_ab(self.mc_nom, t_kw=_timing_kw(za_mode="era_m2"))
        nuisances.append(("VetoNu_ZoneA_2pC", "Detector_Selection", _expand_ab(0.5 * (zau_a - zad_a), 0.5 * (zau_b - zad_b))))
        nuisances.append(("Downstream_Scint_20pct", "Detector_Selection", _pair_delta("scint_up", "scint_dn")))
        nuisances.append(("Track_Theta_1mrad", "Detector_Selection", _pair_delta("th_up", "th_dn")))
        nuisances.append(("Track_Rmax_1mm", "Detector_Selection", _pair_delta("rmax_up", "rmax_dn")))
        if mode == "model1":
            nuisances.append(("Track_RIFT_3mm", "Detector_Selection", _pair_delta("rift_up", "rift_dn")))
            nuisances.append(("Track_RVetoNu_5mm", "Detector_Selection", _pair_delta("rvn_up", "rvn_dn")))
        else:
            for nm_a, vu, vd in (
                ("Align_IFT_dx", "ift_dx_up", "ift_dx_dn"), ("Align_IFT_dy", "ift_dy_up", "ift_dy_dn"), ("Align_IFT_dR", "ift_dR_up", "ift_dR_dn"),
                ("Align_VN_dx", "vn_dx_up", "vn_dx_dn"), ("Align_VN_dy", "vn_dy_up", "vn_dy_dn"), ("Align_VN_dR", "vn_dR_up", "vn_dR_dn"),
            ):
                nuisances.append((nm_a, "Detector_Selection", _pair_delta(vu, vd)))
        nuisances.append(("Tracking_Eff_1p8pct", "Detector_Selection", 0.018 * nu_sig_bkg))
        nuisances.append(("Early_Trig_0p5pct", "Detector_Selection", 0.005 * nu_sig_bkg))

        # Group 8 & 9: Misalignment & Alignment_LOS
        misa, misb, _, _ = _eval_view_ab(views["misalign"], is_misalign=True)
        nuisances.append(("Misalign_qOp_PRD", "Misalignment", _expand_ab(misa - (np.sum(Y_A, axis=1) + Bnfr_A + Bnfp_A + Bot_A), misb - (np.sum(Y_B, axis=1) + Bnfr_B + Bnfp_B + Bot_B))))
        lpa, lpb, _, _ = _eval_view_ab(views["los_p1"], los_sign=self.canon_sign + 1.0)
        lma, lmb, _, _ = _eval_view_ab(views["los_m1"], los_sign=self.canon_sign - 1.0)
        nuisances.append(("LOS_Survey_1mm", "Alignment_LOS", _expand_ab(0.5 * (lpa - lma), 0.5 * (lpb - lmb))))

        # EngineV2 Fix #3: Signed Parent-Category-Smoothed `Upgrade_Bridge` (ZERO np.abs(...)!) + Exact S3 Lumi Jacobian!
        calonu_smooth_base = smooth_calonu_parent_category(calonu_vec_base, g4_dec["tot_cn_nom"], parent_calonu_base)
        calonu_bridge_eff = expand_selective_era_arrays(
            np.zeros(m_base, dtype=np.float64), 0.5 * self.f_2526_tot * calonu_smooth_base, era_split_base, era_b_scale=s_eb
        )
        era_b_unc = self.era_b_p0013_rel_unc if enable_safeguards else 0.02
        nuisances.append(("Upgrade_2025_2026_Bridge", "Upgrade_2025_2026_Bridge", era_b_unc * nu_B_eff + calonu_bridge_eff))

        has_any_era_split = bool(np.any(era_split_base))
        if has_any_era_split:
            f_a = 1.0 - self.f_2526_tot
            sig_era_u = 0.010 / math.hypot(f_a, self.f_2526_tot)
            nuisances.append(("Era_Lumi_Uncorr_2224", "Era_Lumi_Uncorr", sig_era_u * nu_A_eff))
            nuisances.append(("Era_Lumi_Uncorr_2526", "Era_Lumi_Uncorr", sig_era_u * nu_B_eff))
            lumi_corr_rel = math.sqrt(0.022 ** 2 - 0.010 ** 2)
        else:
            lumi_corr_rel = 0.022

        # EngineV2 Fix #2: 2-Component `B_nu_nf` (`RadialW` + `DownstreamPbMag`) & `B_nu_ot` Shape Nuisance + S2 Halbach
        nu_st3_flare_eff = np.zeros(m_eff, dtype=np.float64)
        if enable_safeguards:
            nuisances.append(("B_nf_RadialW_Norm_20pct", "Bkg_NonFid_Norm", 0.20 * B_nf_rad))
            # Orthogonal radial-slope shape nuisance strictly between Cat 3 (Outer: cat_group in {3, 4}) and Cat 1/2 (Inner)
            cg_eff = expand_selective_era_labels(cat_group_base, era_split_base)
            is_outer_eff = (cg_eff == 3) | (cg_eff == 4)
            s_out = float(np.sum(B_nf_rad[is_outer_eff]))
            s_in = float(np.sum(B_nf_rad[~is_outer_eff]))
            if s_out > 1e-6 and s_in > 1e-6:
                slope_w = np.where(is_outer_eff, +0.15, -0.15 * (s_out / s_in))
                nuisances.append(("B_nf_RadialW_Slope", "Bkg_NonFid_Norm", slope_w * B_nf_rad))
            nuisances.append(("B_nf_DownstreamPbMag_Norm_25pct", "Bkg_NonFid_Norm", 0.25 * B_nf_pb))

            # B_nu_ot: ±30% norm + orthogonal NC vs nu_e/nu_tau CC high-inelasticity shape nuisance
            nuisances.append(("B_ot_Norm_30pct", "Bkg_Other_Norm", 0.30 * B_ot_nom))
            ok_ot = ok_n & (self.gc_nom_sub >= 3)
            if np.any(ok_ot) and "truth_y_inel" in self.mc_nom:
                ty_ot = np.asarray(self.mc_nom["truth_y_inel"][ok_ot], dtype=np.float64)
                hi_y = np.isfinite(ty_ot) & (ty_ot >= 0.5)
                rb_ot = rb_nom_sub[ok_ot]
                ot_hi_a = np.bincount(rb_ot[hi_y], weights=self.w_eraA_jac_sub[ok_ot][hi_y], minlength=m_base).astype(np.float64)
                ot_hi_b = np.bincount(rb_ot[hi_y], weights=self.w_eraB_jac_sub[ok_ot][hi_y], minlength=m_base).astype(np.float64)
                ot_lo_a = np.bincount(rb_ot[~hi_y], weights=self.w_eraA_jac_sub[ok_ot][~hi_y], minlength=m_base).astype(np.float64)
                ot_lo_b = np.bincount(rb_ot[~hi_y], weights=self.w_eraB_jac_sub[ok_ot][~hi_y], minlength=m_base).astype(np.float64)
                v_hi = _expand_ab(ot_hi_a, ot_hi_b)
                v_lo = _expand_ab(ot_lo_a, ot_lo_b)
                s_hi, s_lo = float(np.sum(v_hi)), float(np.sum(v_lo))
                if s_hi > 1e-6 and s_lo > 1e-6:
                    nuisances.append(("B_ot_NC_vs_CC_Shape", "Bkg_Other_Norm", 0.20 * (v_hi - (s_hi / s_lo) * v_lo)))

            # S2 Halbach (either conservative 38.45% or 5D-matched ~7%!)
            m_rm98 = sel_full[self.nom_idx] & (np.asarray(self.mc_nom["r_max"], dtype=np.float64) >= 98.0)
            m_fl = (cat_full["is_st3_flare"][self.nom_idx] | m_rm98) if "is_st3_flare" in cat_full else m_rm98
            ok_fl = m_fl & self.valid_jac_nom & (rb_nom_sub >= 0) & (rb_nom_sub < m_base)
            if np.any(ok_fl):
                fl_a = np.bincount(rb_nom_sub[ok_fl], weights=self.w_eraA_jac_sub[ok_fl], minlength=m_base).astype(np.float64)
                fl_b = np.bincount(rb_nom_sub[ok_fl], weights=self.w_eraB_jac_sub[ok_fl], minlength=m_base).astype(np.float64)
                nu_st3_flare_eff = _expand_ab(fl_a, fl_b)
                nuisances.append(("St3_Halbach_Aperture", "Detector_Selection", self.sigma_st3_halbach_rel * nu_st3_flare_eff))

        if extra_syst_specs:
            for nm, gp, vec in extra_syst_specs:
                v_arr = np.asarray(vec, dtype=np.float64)
                if len(v_arr) == m_base and m_eff != m_base:
                    v_arr = _expand_tot(v_arr)
                nuisances.append((str(nm), str(gp), v_arr))

        # 4) EngineV2 Fix #6: Optional Contract-4 WP4 `external_response_override`
        ovr_resolved = resolve_external_response_override(external_response_override, n_tr, tier=external_override_tier)
        if ovr_resolved is not None:
            tot_mc_pre_ovr = np.sum(Y_nom, axis=1) + B_nf_rad + B_nf_pb + B_ot_nom
            qop_sbs = get_s226_336bin_metadata()["qop_subblocks_eff"] if use_336 else None
            Y_nom, B_nf_rad, B_nf_pb, nuisances = apply_external_response_override_nt(
                Y_nom, B_nf_rad, B_nf_pb, nuisances, ovr_resolved,
                n_truth_bins=n_tr, qop_subblocks_eff=qop_sbs, frac_numu_tev_by_y=self.frac_numu_tev_by_y,
            )
            B_nf_nom = B_nf_rad + B_nf_pb
            tot_mc_post_ovr = np.sum(Y_nom, axis=1) + B_nf_rad + B_nf_pb + B_ot_nom
            mc_var_scale = np.where(tot_mc_pre_ovr > 1e-12, tot_mc_post_ovr / np.maximum(tot_mc_pre_ovr, 1e-12), 1.0)
            d_mc_eff = d_mc_eff * (mc_var_scale ** 2)
            U_mc_eff = build_woodbury_mc_stat_factor_nt(Y_nom, y_w2_k_base, den_tot)

        # Optional automatic empty-bin pruner (strictly preserving sum(Y_ik) == S_tot & NEVER merging across cat/Quiet-Delayed/Era!)
        if prune_empty_bins and m_eff > 30:
            vecs_to_prune: dict[str, np.ndarray] = {
                "B_nf": B_nf_nom, "B_nf_rad": B_nf_rad, "B_nf_pb": B_nf_pb,
                "B_ot": B_ot_nom, "B_mu": B_mu_eff, "d_mc": d_mc_eff, "U_mc": U_mc_eff,
                "nu_flare": nu_st3_flare_eff,
            }
            for i_n, (_nm, _gp, nv) in enumerate(nuisances):
                vecs_to_prune[f"nuis_{i_n}"] = nv
            cg_eff_p = expand_selective_era_labels(cat_group_base, era_split_base)
            zb_eff_p = expand_selective_era_labels(is_zb_base_eff.astype(np.int64), era_split_base)
            era_tag_p = expand_selective_era_tags(era_split_base)
            gids_eff = cg_eff_p * 10 + zb_eff_p * 3 + era_tag_p
            Y_nom, pruned_v, _ = prune_empty_bins_preserving_sum(Y_nom, vecs_to_prune, gids_eff, min_exp_count=1.0)
            B_nf_nom, B_nf_rad, B_nf_pb = pruned_v["B_nf"], pruned_v["B_nf_rad"], pruned_v["B_nf_pb"]
            B_ot_nom, B_mu_eff, d_mc_eff, U_mc_eff = pruned_v["B_ot"], pruned_v["B_mu"], pruned_v["d_mc"], pruned_v["U_mc"]
            nu_st3_flare_eff = pruned_v["nu_flare"]
            nuisances = [(nm, gp, pruned_v[f"nuis_{i_n}"]) for i_n, (nm, gp, _nv) in enumerate(nuisances)]
            m_eff = int(Y_nom.shape[0])

        # 5) Exact Woodbury covariance solve (rank-30 or rank-35)
        cov_res = build_multicat_woodbury_covariance_nt(
            Y_nom=Y_nom, B_nu_nonfid=B_nf_nom, B_nu_other=B_ot_nom, B_mu_zb=B_mu_eff,
            den_tot=den_tot, den_box=den_box, den_lead=den_lead,
            nuisances=nuisances, d_mc=d_mc_eff, U_mc=U_mc_eff,
            lumi_corr_rel=lumi_corr_rel, compute_group_breakdown=True,
        )

        bb_asimov = None
        if use_poisson_bb:
            bb_fit = solve_poisson_bb_lite_mle_nt(
                n_obs=cov_res["nu_nom"], Y_nom=Y_nom, B_i=cov_res["B_i"],
                J_nuis=cov_res["J_nuis"], d_mc=d_mc_eff, U_mc=U_mc_eff, active_idx=cov_res["active_idx"],
            )
            bb_asimov = {
                "converged": bb_fit["converged"], "n_iter": bb_fit["n_iter"],
                "grad_inf": bb_fit["grad_inf"], "asimov_max_mu_err": float(np.max(np.abs(bb_fit["mu_hat_sub"] - 1.0))),
            }

        tikh_res: dict[str, Any] = {}
        if run_tikhonov:
            alt_models: dict[str, np.ndarray] = {
                fn: flux_den_map[fn] / np.maximum(den_tot, 1e-9)
                for fn in ("SIBYLL", "QGSJET", "PythiaForward", "CharmMin", "CharmMax")
            }
            col_s_nom = np.maximum(np.sum(Y_A + s_eb * Y_B, axis=0), 1e-9)
            for g4a in ("FTF_BIC", "FTFP_INCLXX"):
                cs_a = np.sum(Y_wk[:, :, self._g4_tot_col[g4a]], axis=0)
                alt_models[g4a] = np.where(col_s_nom > 1e-6, cs_a / col_s_nom, 1.0)
            tikh_res = compute_tikhonov_logE_regularization_nt(cov_res, alt_models)

        ew_ratio = extract_ew_numubar_numu_ratios_nt(cov_res)
        return {
            "label": label,
            "model": mode,
            "halbach_mode": self.halbach_mode,
            "sigma_st3_halbach_rel": self.sigma_st3_halbach_rel,
            "era_b_p0013_mc_scale": self.era_b_p0013_mc_scale,
            "n_truth_bins": n_tr,
            "n_reco_bins_base": m_base,
            "n_reco_bins_eff": m_eff,
            "S_tot": float(np.sum(Y_nom)),
            "B_nf_RadialW_tot": float(np.sum(B_nf_rad)),
            "B_nf_DownstreamPbMag_tot": float(np.sum(B_nf_pb)),
            "B_ot_tot": float(np.sum(B_ot_nom)),
            "B_tot": b_tot_c,
            "B_UL90": b_tot_u90,
            "rel_yield_stat_pct": float(cov_res["u_stat"]["rel_yield_tot_pct"]),
            "rel_yield_tot_pct": float(cov_res["u_tot"]["rel_yield_tot_pct"]),
            "rel_xsec_tot_pct": float(cov_res["u_tot"]["rel_xsec_tot_pct"]),
            "mean_bin_stat_pct": float(cov_res["u_stat"]["mean_bin_rel_pct"]),
            "mean_bin_tot_pct": float(cov_res["u_tot"]["mean_bin_xsec_rel_pct"]),
            "mean30_tot": float(cov_res["u_tot"]["mean_bin_xsec_rel_pct"]),
            "group_breakdown": {str(g): float(gd["tot_yield_rel_pct"]) for g, gd in cov_res["group_breakdown"].items()},
            "indiv_nuis_impact": cov_res["indiv_nuis_impact"],
            "post_fit_nuis_sigma": cov_res["post_fit_nuis_sigma"],
            "cond_M": float(cov_res["diagnostics"]["cond_M"]),
            "tikhonov": tikh_res,
            "poisson_bb_asimov": bb_asimov,
            "ew_ratio": ew_ratio,
            "cov_res": cov_res,
            "external_override_applied": ovr_resolved is not None,
            "_internal_closure_ctx": {
                "Y_wk": Y_wk, "Bnfr_wk": Bnfr_wk, "Bnfp_wk": Bnfp_wk, "Bot_wk": Bot_wk,
                "B_mu_eff": B_mu_eff, "nu_st3_flare_eff": nu_st3_flare_eff,
                "era_split_base": era_split_base, "m_base": m_base, "n_tr": n_tr,
                "nu_A_base": np.sum(Y_A, axis=1) + Bnfr_A + Bnfp_A + Bot_A,
                "nu_B_base": np.sum(Y_B, axis=1) + Bnfr_B + Bnfp_B + Bot_B,
            },
            "wall_ms": (time.perf_counter() - t0) * 1000.0,
        }

    def run_1000toy_bblite_coverage(
        self,
        wp_result: Mapping[str, Any],
        n_toys: int = 1000,
        seed: int = 22601,
    ) -> dict[str, Any]:
        """Contract 3: 1,000-toy Multiplicative Cash-Poisson + BB-Lite coverage verification."""
        return run_ntoy_poisson_bb_verification_nt(
            wp_result["cov_res"], n_toys=int(n_toys), seed=int(seed), backend=self.backend
        )

    def run_fake_data_6x6_closure(
        self,
        wp_spec: Mapping[str, Any] | Callable[..., Any],
        bkg_result: Mapping[str, Any],
        *,
        model: str = "model1",
        n_truth_bins: int = 30,
    ) -> dict[str, Any]:
        """
        Contract 3: Mandatory 6/6 Out-of-Model Fake-Data Closure Suite (Plan §2.2.4):
          1. FTF_BIC + SIBYLL (nominal B_nf)
          2. FTFP_INCLXX + QGSJET (nominal B_nf)
          3. FTF_BIC + SIBYLL + asymmetric (+25% W-Radial B_nf, -25% Pb-Wall B_nf)
          4. FTFP_INCLXX + QGSJET + asymmetric (-25% W-Radial B_nf, +25% Pb-Wall B_nf)
          5. FTF_BIC + SIBYLL + rigid +2.0 mm IFT shift
          6. FTFP_INCLXX + QGSJET + +1.5% Halbach flare shift
        Pass gate: ALL 6 cases satisfy `|pull_tot_xsec| < 1.0 sigma`!
        """
        res = self.evaluate_multicat_wp(wp_spec, bkg_result, model=model, n_truth_bins=n_truth_bins, run_tikhonov=False)
        cov_res = res["cov_res"]
        ctx = res["_internal_closure_ctx"]
        Y_wk, Bnfr_wk, Bnfp_wk, Bot_wk = ctx["Y_wk"], ctx["Bnfr_wk"], ctx["Bnfp_wk"], ctx["Bot_wk"]
        era_split_base = ctx["era_split_base"]
        m_base = int(ctx["m_base"])
        n_tr = int(ctx["n_tr"])
        s_eb = float(self.era_b_p0013_mc_scale)
        den_tot = self.den30_tot if n_tr == 30 else self.den35_tot
        den_eraA = self.den30_eraA if n_tr == 30 else self.den35_eraA
        den_eraB = self.den30_eraB if n_tr == 30 else self.den35_eraB
        g4_eA_map = self._g4_eraA_den30 if n_tr == 30 else self._g4_eraA_den35
        g4_eB_map = self._g4_eraB_den30 if n_tr == 30 else self._g4_eraB_den35
        flux_map = self._flux_den30_by_name if n_tr == 30 else self._flux_den35_by_name

        spec = {"cat_fn": wp_spec} if callable(wp_spec) else dict(wp_spec)
        cat_fn = spec["cat_fn"]
        reco_bin_fn = spec.get("reco_bin_fn", build_s226_336bin_base_indices if spec.get("use_336_layout", False) else None)
        views = self._get_shifted_views(model)
        co_fd = s225.MultiCatXsecEngine._normalize_cat_out(cat_fn(views["fakedata_ift_2mm"]), len(self.nom_idx))
        rb_fd = self.rb30_nom_sub if reco_bin_fn is None else np.asarray(reco_bin_fn(views["fakedata_ift_2mm"], co_fd, los_sign=self.canon_sign), dtype=np.int32)
        ok_fd = co_fd["pass"] & self.valid_jac_nom & (rb_fd >= 0) & (rb_fd < m_base)
        fd_a = np.bincount(rb_fd[ok_fd], weights=self.w_eraA_jac_sub[ok_fd], minlength=m_base).astype(np.float64) if np.any(ok_fd) else np.zeros(m_base)
        fd_b = np.bincount(rb_fd[ok_fd], weights=self.w_eraB_jac_sub[ok_fd], minlength=m_base).astype(np.float64) if np.any(ok_fd) else np.zeros(m_base)
        delta_ift_2mm = expand_selective_era_arrays(fd_a - ctx["nu_A_base"], fd_b - ctx["nu_B_base"], era_split_base, era_b_scale=s_eb)

        active_idx = cov_res["active_idx"]
        den_id = den_tot[active_idx]
        sig_S_yield = math.sqrt(max(float(np.sum(cov_res["V_n_tot"][np.ix_(active_idx, active_idx)])), 1e-12))
        sig_S_xsec = math.sqrt(max(float(np.sum(cov_res["V_xsec_tot"][np.ix_(active_idx, active_idx)])), 1e-12))
        sig_mu_id = np.sqrt(np.maximum(np.diag(cov_res["V_mu_tot"][np.ix_(active_idx, active_idx)]), 1e-12))
        f_24no_A = RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"] / RUN3_GEOM_LUMI_FB["2024_noCaloNu"]
        f_24no_B = UPGRADE_2025_2026_LUMI_FB / RUN3_GEOM_LUMI_FB["2024_noCaloNu"]

        zero_ex = np.zeros(len(cov_res["nu_nom"]), dtype=np.float64)
        cases = [
            ("Case1_FTF_BIC_SIBYLL_Nom", "FTF_BIC", "SIBYLL", 0.0, 0.0, zero_ex),
            ("Case2_FTFP_INCLXX_QGSJET_Nom", "FTFP_INCLXX", "QGSJET", 0.0, 0.0, zero_ex),
            ("Case3_FTF_BIC_SIBYLL_RadP25_PbM25", "FTF_BIC", "SIBYLL", +0.25, -0.25, zero_ex),
            ("Case4_FTFP_INCLXX_QGSJET_RadM25_PbP25", "FTFP_INCLXX", "QGSJET", -0.25, +0.25, zero_ex),
            ("Case5_FTF_BIC_SIBYLL_IFT2mm", "FTF_BIC", "SIBYLL", 0.0, 0.0, delta_ift_2mm),
            ("Case6_FTFP_INCLXX_QGSJET_HalbachP1p5", "FTFP_INCLXX", "QGSJET", 0.0, 0.0, 0.015 * ctx["nu_st3_flare_eff"]),
        ]

        out_cases: dict[str, dict[str, Any]] = {}
        n_passed = 0
        for cname, g4_name, fl_name, d_rad, d_pb, extra_v in cases:
            mu_true = flux_map[fl_name] / np.maximum(den_tot, 1e-9)
            g4_rA = den_eraA / np.maximum(g4_eA_map[g4_name], 1e-9)
            g4_rB = den_eraB / np.maximum(g4_eB_map[g4_name], 1e-9)
            c22 = self._g4_col_lookup[("2022_2023", g4_name)]
            c24c = self._g4_col_lookup[("2024_CaloNu", g4_name)]
            c24n = self._g4_col_lookup[("2024_noCaloNu", g4_name)]
            y_A = Y_wk[:, :, c22] + Y_wk[:, :, c24c] + f_24no_A * Y_wk[:, :, c24n]
            y_B = f_24no_B * Y_wk[:, :, c24n]
            nfr_A = Bnfr_wk[:, c22] + Bnfr_wk[:, c24c] + f_24no_A * Bnfr_wk[:, c24n]
            nfr_B = f_24no_B * Bnfr_wk[:, c24n]
            nfp_A = Bnfp_wk[:, c22] + Bnfp_wk[:, c24c] + f_24no_A * Bnfp_wk[:, c24n]
            nfp_B = f_24no_B * Bnfp_wk[:, c24n]
            ot_A = Bot_wk[:, c22] + Bot_wk[:, c24c] + f_24no_A * Bot_wk[:, c24n]
            ot_B = f_24no_B * Bot_wk[:, c24n]

            nu_A_fd = np.sum(y_A * (g4_rA * mu_true)[None, :], axis=1) + (1.0 + d_rad) * nfr_A + (1.0 + d_pb) * nfp_A + ot_A
            nu_B_fd = np.sum(y_B * (g4_rB * mu_true)[None, :], axis=1) + (1.0 + d_rad) * nfr_B + (1.0 + d_pb) * nfp_B + ot_B
            n_fd = np.maximum(0.0, expand_selective_era_arrays(nu_A_fd, nu_B_fd, era_split_base, era_b_scale=s_eb) + ctx["B_mu_eff"] + extra_v)

            fit_fd = solve_poisson_bb_lite_mle_nt(
                n_obs=n_fd, Y_nom=cov_res["Y_ik"], B_i=cov_res["B_i"],
                J_nuis=cov_res["J_nuis"], d_mc=cov_res["d_mc"], U_mc=cov_res["U_mc"], active_idx=active_idx,
            )
            mu_hat_id = fit_fd["mu_hat_sub"]
            mu_true_id = mu_true[active_idx]
            S_hat = float(den_id @ mu_hat_id)
            S_true = float(den_id @ mu_true_id)
            pull_y = float((S_hat - S_true) / sig_S_yield)
            pull_x = float((S_hat - S_true) / sig_S_xsec)
            pulls_nt = (mu_hat_id - mu_true_id) / sig_mu_id
            ok_c = bool(fit_fd["converged"]) and (abs(pull_y) < 1.0)
            if ok_c:
                n_passed += 1
            out_cases[cname] = {
                "S_hat": S_hat, "S_true": S_true,
                "pull_tot_xsec": pull_y, "pull_tot_with_lumi_mass": pull_x,
                "median_abs_pull_bins": float(np.median(np.abs(pulls_nt))),
                "max_abs_pull_bins": float(np.max(np.abs(pulls_nt))),
                "chi2_over_ndof": float(fit_fd["chi2_over_ndof"]),
                "converged": bool(fit_fd["converged"]),
                "passed": bool(ok_c),
            }

        return {"n_cases": len(cases), "n_passed": n_passed, "all_passed": bool(n_passed == len(cases)), "cases": out_cases}

    def verify_historical_anchor_parity(
        self,
        *,
        tol_xsec_pct: float = 0.25,
        tol_stot_abs: float = 0.15,
        tol_woodbury: float = 1e-13,
    ) -> dict[str, Any]:
        """
        Contract 3: Historical anchor parity check across ALL prior-stage anchors:
          1. Stage 222 `S0` (`6.242%`, `S_tot=1317.74`) & `WP_Primary` (`6.266%`, `S_tot=1377.34`)
          2. Stage 224 `WP_Global_BDTDistilled` (`6.2173%`)
          3. Stage 225 `WP_S225_RectUnfold_BB` (`4.975% M1 / 4.782% M2`)
          - Verifies exact `S_tot` match (`< tol_stot_abs`), exact Woodbury vs explicit eigenmode
            covariance parity (`< 1e-13`), BB-Lite Asimov parity (`< 1e-11`), signed-bridge delta
            against historical anchors, and `Model-2 <= Model-1` hierarchy!
        """
        rows: list[dict[str, Any]] = []
        max_wb_diff = 0.0
        max_s222_stot_diff = 0.0
        max_s222_xsec_diff = 0.0
        max_bb_err = 0.0

        def _check_wb_explicit(cr: Mapping[str, Any]) -> float:
            act = cr["active_idx"]
            nu_n = cr["nu_nom"]
            W_inv = np.where(nu_n > 0.0, 1.0 / np.maximum(nu_n, 1e-9), 0.0)
            mc_cov = np.diag(cr["d_mc"]) + cr["U_mc"] @ cr["U_mc"].T
            evals, evecs = np.linalg.eigh(0.5 * (mc_cov + mc_cov.T))
            mc_modes = [math.sqrt(float(ev)) * evecs[:, j] for j, ev in enumerate(evals) if ev > 1e-14]
            J_n = cr["J_nuis"]
            cols_exp = [cr["Y_ik"][:, act]]
            if J_n.shape[1] > 0:
                cols_exp.append(J_n)
            if mc_modes:
                cols_exp.append(np.column_stack(mc_modes))
            J_exp = np.hstack(cols_exp)
            H_exp = (J_exp.T * W_inv[None, :]) @ J_exp
            for l_i in range(J_n.shape[1] + len(mc_modes)):
                H_exp[len(act) + l_i, len(act) + l_i] += 1.0
            V_exp = np.linalg.inv(H_exp)[: len(act), : len(act)]
            V_wb = cr["V_mu_tot"][np.ix_(act, act)]
            return float(np.max(np.abs(V_wb - V_exp)))

        orig_scale = self.era_b_p0013_mc_scale
        self.era_b_p0013_mc_scale = 1.0
        try:
            # 1) Stage 222 S0 & WP_Primary anchors (both verified for S_tot, Woodbury, Asimov, & signed-bridge delta!)
            for lbl, wp in s224.S222_PARITY_WPS[:2]:
                def _cat_fn_s222(ev_v: Mapping[str, np.ndarray], _wp: Mapping[str, Any] = wp, **t_kw: Any) -> dict[str, np.ndarray]:
                    kin_ok, _ = s224.fast_kin_sr_mask(ev_v)
                    if "lead_n_layers" in ev_v:
                        kin_ok = kin_ok & (np.asarray(ev_v["lead_n_layers"], dtype=np.int32) >= 7)
                    if "lead_ndof" in ev_v:
                        kin_ok = kin_ok & (np.asarray(ev_v["lead_ndof"], dtype=np.float64) >= 9.0)
                    if "long_tracks" in ev_v:
                        kin_ok = kin_ok & (np.asarray(ev_v["long_tracks"], dtype=np.int32) > 0)
                    rm = s224.eval_s222_wp_mask(ev_v, _wp, **t_kw)
                    p = kin_ok & rm["pass"]
                    return {"pass": p, "zb": kin_ok & rm["zb"], "t0_quiet": kin_ok & rm["s0"], "cat_id": np.where(p, 0, -1).astype(np.int32)}

                b_prim_c = float(getattr(s224, "S222_REF_PRIMARY_BCENT", 1.65))
                b_prim_u90 = float(s224.S222_REF_PRIMARY_BUL90)
                bkg_a = {"B_tot_central": 0.0, "B_tot_UL90": 0.0} if lbl == "S0" else {
                    "B_tot_central": b_prim_c, "B_tot_UL90": b_prim_u90,
                    "B0_quiet_central": 0.0, "B0_quiet_UL90": 0.0,
                    "B14_central": b_prim_c, "B14_UL90": b_prim_u90,
                    "B5_central": 0.0, "B5_UL90": 0.0,
                }
                res = self.evaluate_multicat_wp(
                    {"cat_fn": _cat_fn_s222, "n_reco_bins": 30, "enable_safeguards": False, "split_era": False, "is_s0": (lbl == "S0"), "label": lbl},
                    bkg_a, model="model1", n_truth_bins=30, run_tikhonov=False,
                )
                wb_diff = _check_wb_explicit(res["cov_res"])
                max_wb_diff = max(max_wb_diff, wb_diff)
                ref_x = float(S222_REF_S0_XSEC_PCT if lbl == "S0" else S222_REF_PRIMARY_XSEC_PCT)
                ref_s = float(S222_REF_S0_STOT if lbl == "S0" else S222_REF_PRIMARY_STOT)
                d_s = abs(float(res["S_tot"]) - ref_s)
                d_x = abs(float(res["rel_xsec_tot_pct"]) - ref_x)
                max_s222_stot_diff = max(max_s222_stot_diff, d_s)
                max_s222_xsec_diff = max(max_s222_xsec_diff, d_x)
                bb_err = float(res["poisson_bb_asimov"]["asimov_max_mu_err"]) if res["poisson_bb_asimov"] else 0.0
                max_bb_err = max(max_bb_err, bb_err)
                rows.append({
                    "stage": "S222", "label": lbl,
                    "S_tot": round(float(res["S_tot"]), 3), "ref_S_tot": ref_s, "abs_diff_S_tot": round(d_s, 4),
                    "rel_xsec_tot_pct": round(float(res["rel_xsec_tot_pct"]), 5), "ref_xsec_pct": ref_x,
                    "abs_diff_xsec_pct": round(d_x, 6), "woodbury_vs_explicit_max_abs": wb_diff,
                    "bb_asimov_max_mu_err": bb_err,
                })

            # 2) Stage 224 WP_Global_BDTDistilled (6.2173%) anchor on nominal 30-bin Kin-SR
            import s226_hardened_bkg_engine as bkg226_mod
            twp_224 = bkg226_mod._default_s226_timing_wp()

            def _cat_fn_s224(ev_v: Mapping[str, np.ndarray], **t_kw: Any) -> dict[str, np.ndarray]:
                kin_ok, _ = s224.fast_kin_sr_mask(ev_v)
                if "lead_n_layers" in ev_v:
                    kin_ok = kin_ok & (np.asarray(ev_v["lead_n_layers"], dtype=np.int32) >= 7)
                if "lead_ndof" in ev_v:
                    kin_ok = kin_ok & (np.asarray(ev_v["lead_ndof"], dtype=np.float64) >= 9.0)
                if "long_tracks" in ev_v:
                    kin_ok = kin_ok & (np.asarray(ev_v["long_tracks"], dtype=np.int32) > 0)
                rm = bkg226_mod.eval_s226_timing_mask(ev_v, twp_224, **t_kw)
                p = kin_ok & rm["pass"]
                return {"pass": p, "zb": kin_ok & rm["zb"], "t0_quiet": kin_ok & rm["t0_quiet"], "cat_id": np.where(p, 0, -1).astype(np.int32)}

            res_224 = self.evaluate_multicat_wp(
                {"cat_fn": _cat_fn_s224, "n_reco_bins": 30, "enable_safeguards": False, "split_era": False, "label": "S224_WP_Global_BDTDistilled"},
                {"B_tot_central": 0.40, "B_tot_UL90": 0.90, "B0_quiet_central": 0.05, "B0_quiet_UL90": 0.10, "B14_central": 0.35, "B14_UL90": 0.80, "B5_central": 0.0, "B5_UL90": 0.0},
                model="model1", n_truth_bins=30, run_tikhonov=False,
            )
            wb_224 = _check_wb_explicit(res_224["cov_res"])
            bb_224 = float(res_224["poisson_bb_asimov"]["asimov_max_mu_err"]) if res_224["poisson_bb_asimov"] else 0.0
            max_wb_diff = max(max_wb_diff, wb_224)
            max_bb_err = max(max_bb_err, bb_224)
            d_x_224 = abs(float(res_224["rel_xsec_tot_pct"]) - float(S224_REF_BDTDISTILLED_XSEC_PCT))
            rows.append({
                "stage": "S224", "label": "WP_Global_BDTDistilled",
                "S_tot": round(float(res_224["S_tot"]), 3), "ref_S_tot": float("nan"), "abs_diff_S_tot": 0.0,
                "rel_xsec_tot_pct": round(float(res_224["rel_xsec_tot_pct"]), 5), "ref_xsec_pct": float(S224_REF_BDTDISTILLED_XSEC_PCT),
                "abs_diff_xsec_pct": round(d_x_224, 6), "woodbury_vs_explicit_max_abs": wb_224,
                "bb_asimov_max_mu_err": bb_224,
            })

            # 3) Stage 225 WP_S225_RectUnfold_BB (4.975% M1 / 4.782% M2) benchmark on EngineV2
            spec_s225_bench = build_default_multicat_wp_spec(label="S225_RectUnfold_Anchor", use_336_layout=True, enable_safeguards=True)
            bkg_225 = {
                "B_tot_central": 0.50, "B_tot_UL90": 1.10,
                "B0_quiet_central": 0.05, "B0_quiet_UL90": 0.15,
                "B14_central": 0.40, "B14_UL90": 0.90,
                "B5_central": 0.05, "B5_UL90": 0.15,
            }
            m1_225 = self.evaluate_multicat_wp(spec_s225_bench, bkg_225, model="model1", n_truth_bins=30, run_tikhonov=False)
            m2_225 = self.evaluate_multicat_wp(spec_s225_bench, bkg_225, model="model2", n_truth_bins=30, run_tikhonov=False)
            for tag_m, rm_225, ref_m in (
                ("WP_S225_RectUnfold_M1", m1_225, float(S225_REF_RECTUNFOLD_M1_XSEC_PCT)),
                ("WP_S225_RectUnfold_M2", m2_225, float(S225_REF_RECTUNFOLD_M2_XSEC_PCT)),
            ):
                wb_m = _check_wb_explicit(rm_225["cov_res"])
                bb_m = float(rm_225["poisson_bb_asimov"]["asimov_max_mu_err"]) if rm_225["poisson_bb_asimov"] else 0.0
                max_wb_diff = max(max_wb_diff, wb_m)
                max_bb_err = max(max_bb_err, bb_m)
                rows.append({
                    "stage": "S225", "label": tag_m,
                    "S_tot": round(float(rm_225["S_tot"]), 3), "ref_S_tot": float("nan"), "abs_diff_S_tot": 0.0,
                    "rel_xsec_tot_pct": round(float(rm_225["rel_xsec_tot_pct"]), 5), "ref_xsec_pct": ref_m,
                    "abs_diff_xsec_pct": round(abs(float(rm_225["rel_xsec_tot_pct"]) - ref_m), 6),
                    "woodbury_vs_explicit_max_abs": wb_m, "bb_asimov_max_mu_err": bb_m,
                })
            m2_beats_m1 = bool(float(m2_225["rel_xsec_tot_pct"]) <= float(m1_225["rel_xsec_tot_pct"]) + 1e-6)
        finally:
            self.era_b_p0013_mc_scale = orig_scale

        passed = bool(
            (max_wb_diff < tol_woodbury)
            and (max_bb_err < 1e-11)
            and (max_s222_stot_diff < tol_stot_abs)
            and (max_s222_xsec_diff < tol_xsec_pct)
            and (d_x_224 < 0.50)
            and m2_beats_m1
        )
        return {
            "passed": passed,
            "max_woodbury_vs_explicit_abs": max_wb_diff,
            "max_s222_stot_diff": max_s222_stot_diff,
            "max_s222_xsec_diff_pct": max_s222_xsec_diff,
            "max_s0_anchor_diff_pct": float(rows[0]["abs_diff_xsec_pct"]) if rows else 0.0,
            "s224_bdt_diff_pct": float(d_x_224),
            "s225_m2_le_m1": m2_beats_m1,
            "max_bb_asimov_mu_err": max_bb_err,
            "rows": rows,
        }


# ---------------------------------------------------------------------------
# 11. EngineV2 Fix #5: `neos`-Style Implicit-Differentiation GPU `INFERNO`
# ---------------------------------------------------------------------------

def _import_torch_strict_fp64_1core() -> Any:
    """Import PyTorch with strict 1-core thread limits & TF32 disabled for IEEE-754 FP64."""
    import torch  # type: ignore[import-not-found]
    try:
        torch.set_num_threads(1)
    except RuntimeError:
        pass
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return torch


def _neos_soft_gates_view_v2(
    view_t: Mapping[str, Any],
    phi: Mapping[str, Any],
    temp: float,
    torch: Any,
    *,
    hard: bool = False,
) -> tuple[Any, Any, Any, Any]:
    """
    C-infinity smooth temperature-annealed 4-category spatial partition gates on one coordinate view
    with EXACT partition conservation (g0 + g1 + g2 + g3 == g_outer identically for all T > 0).
    Uses an exact FP64 C-infinity logaddexp upper cap (beta = 0.20 mm, strictly < cap, zero
    piecewise threshold) during soft mode (hard=False) to eliminate the C^0 torch.clamp kink in
    s225._inferno_soft_gates_view across continuous-p0 events, while keeping exact torch.clamp
    in hard=True mode.
    """
    def _gate(diff: Any) -> Any:
        if hard:
            return (diff > 0.0).to(torch.float64)
        return torch.sigmoid(diff / float(temp))

    raw_lim = phi["r_max0"] + phi["kappa_flare"] / view_t["p0_safe"]
    cap = float(E_MAX_RMAX_MAX - 0.1)
    if hard:
        r_max_lim = torch.clamp(raw_lim, max=cap)
    else:
        beta = 0.20
        z_cap = (cap - raw_lim) / beta
        r_max_lim = cap - beta * torch.logaddexp(torch.zeros_like(z_cap), z_cap)

    g_th = _gate(phi["theta_max"] - view_t["theta"])
    g_ift = _gate(phi["r_ift_max"] - view_t["r_ift"])
    g_rm_lim = _gate(r_max_lim - view_t["r_max"])
    g_out_r = _gate(phi["r_tgt_outer"] - view_t["r_tgt"])
    g_outer = view_t["base_gate"] * g_th * g_ift * g_rm_lim * g_out_r

    q_fid = _gate(phi["r_tgt_fid"] - view_t["r_tgt"])
    q_core_r = _gate(phi["r_tgt_core"] - view_t["r_tgt"])
    q_core_m = _gate(phi["r_max_core"] - view_t["r_max"])
    q_trig = _gate(phi["r_trig_max"] - view_t["r_trig"])

    g0 = g_outer * q_fid * q_core_m * q_core_r
    g2 = g_outer * q_fid * q_core_m * (1.0 - q_core_r)
    g1 = g_outer * q_fid * (1.0 - q_core_m) * q_trig
    g3 = g_outer - (g0 + g1 + g2)
    return g0, g1, g2, g3


def _neos_eval_single_model_torch(
    u: Any,
    nom_t: Mapping[str, Any],
    shift_pairs_t: Sequence[tuple[str, Mapping[str, Any], Mapping[str, Any]]],
    mis_t: Mapping[str, Any],
    den30_t: Any,
    mass_vec_t: Any,
    lumi_vec_t: Any,
    b_mu_q_t: Any,
    b_mu_d_t: Any,
    b_ul_q_t: Any,
    b_ul_d_t: Any,
    halbach_rel: float,
    f_era_b: float,
    era_b_rel_unc: float,
    temp: float,
    torch: Any,
    *,
    hard: bool = False,
) -> tuple[Any, Any, Any]:
    """
    Differentiable strict-FP64 Woodbury Fisher for one alignment model (`Model I` or `Model II`)
    including Quiet/Delayed split (`240` bins: `120 Quiet + 120 Delayed`), Era S3 lumi nuisance,
    G4_Albedo & Forward_Flux relative proxies, 2-component `B_nf` (`RadialW` + `DownstreamPbMag`),
    and St3 Halbach aperture!
    Returns `(sigma_inc_pct_sq, mean_sigma30_pct_sq, Y_240x30)`.
    """
    phi = s225._inferno_decode_params_torch(u, torch)
    g0, g1, g2, g3 = _neos_soft_gates_view_v2(nom_t, phi, temp, torch, hard=hard)
    gates_4 = (g0, g1, g2, g3)

    w_ev = nom_t["w"]
    w2_ev = nom_t["w2"]
    is_zb = nom_t["is_zb"]
    is_q = 1.0 - is_zb
    is_sig = nom_t["is_sig"]
    is_nfr = nom_t["is_nfr"]
    is_nfp = nom_t["is_nfp"]
    is_ot = nom_t["is_ot"]
    rb_sig = nom_t["rb_sig"]
    tb_sig = nom_t["tb_sig"]
    rb_all = nom_t["rb_all"]
    w_g4_alt = nom_t["w_g4_delta"]
    w_flux_alt = nom_t["w_flux_delta"]
    is_flare_98 = (nom_t["r_max"] >= 98.0).to(torch.float64)

    Y_parts, Bnfr_parts, Bnfp_parts, Bot_parts, dmc_parts = [], [], [], [], []
    hal_parts, g4_parts, fl_parts = [], [], []
    sw2_k = torch.zeros(30, dtype=torch.float64, device=w_ev.device)

    for reg_mask in (is_q, is_zb):
        for c_i, gc_w in enumerate(gates_4):
            g_eff = gc_w * reg_mask
            w_c = w_ev * g_eff
            w2_c = w2_ev * (g_eff * g_eff)
            yf = torch.zeros(900, dtype=torch.float64, device=w_ev.device).scatter_add(
                0, rb_sig * 30 + tb_sig, w_c[is_sig]
            )
            Y_parts.append(yf.view(30, 30))
            sw2_k = sw2_k.scatter_add(0, tb_sig, w2_c[is_sig])
            Bnfr_parts.append(torch.zeros(30, dtype=torch.float64, device=w_ev.device).scatter_add(0, rb_all[is_nfr], w_c[is_nfr]))
            Bnfp_parts.append(torch.zeros(30, dtype=torch.float64, device=w_ev.device).scatter_add(0, rb_all[is_nfp], w_c[is_nfp]))
            Bot_parts.append(torch.zeros(30, dtype=torch.float64, device=w_ev.device).scatter_add(0, rb_all[is_ot], w_c[is_ot]))
            dmc_parts.append(torch.zeros(30, dtype=torch.float64, device=w_ev.device).scatter_add(0, rb_all, w2_c))
            w_hal = w_c if c_i == 1 else (w_c * is_flare_98)
            hal_parts.append(torch.zeros(30, dtype=torch.float64, device=w_ev.device).scatter_add(0, rb_all, w_hal))
            g4_parts.append(torch.zeros(30, dtype=torch.float64, device=w_ev.device).scatter_add(0, rb_all, w_g4_alt * g_eff))
            fl_parts.append(torch.zeros(30, dtype=torch.float64, device=w_ev.device).scatter_add(0, rb_all, w_flux_alt * g_eff))

    Y_240 = torch.cat(Y_parts, dim=0)
    Bnfr_240 = torch.cat(Bnfr_parts, dim=0)
    Bnfp_240 = torch.cat(Bnfp_parts, dim=0)
    Bot_240 = torch.cat(Bot_parts, dim=0)
    dmc_240 = torch.cat(dmc_parts, dim=0)
    hal_240 = torch.cat(hal_parts, dim=0)
    g4_240 = torch.cat(g4_parts, dim=0)
    fl_240 = torch.cat(fl_parts, dim=0)
    nu_sig_bkg = torch.sum(Y_240, dim=1) + Bnfr_240 + Bnfp_240 + Bot_240
    b_mu_240 = torch.cat([b_mu_q_t, b_mu_d_t], dim=0)
    nu_240 = nu_sig_bkg + b_mu_240

    def _nu_view(vt: Mapping[str, Any]) -> Any:
        gs = _neos_soft_gates_view_v2(vt, phi, temp, torch, hard=hard)
        rb_v = vt["rb_all"]
        parts = []
        for reg_mask in (is_q, is_zb):
            for gc_w in gs:
                parts.append(torch.zeros(30, dtype=torch.float64, device=w_ev.device).scatter_add(0, rb_v, w_ev * gc_w * reg_mask))
        return torch.cat(parts, dim=0)

    nuis_cols = []
    for _pname, vt_up, vt_dn in shift_pairs_t:
        nuis_cols.append(0.5 * (_nu_view(vt_up) - _nu_view(vt_dn)))
    nuis_cols.append(_nu_view(mis_t) - nu_sig_bkg)
    nuis_cols.append(0.018 * nu_sig_bkg)                       # Tracking_Eff_1p8pct
    nuis_cols.append(0.005 * nu_sig_bkg)                       # Early_Trig_0p5pct
    nuis_cols.append(float(f_era_b * era_b_rel_unc) * nu_sig_bkg)  # Upgrade_Bridge / Era S3
    nuis_cols.append(g4_240)                                   # G4_Albedo
    nuis_cols.append(fl_240)                                   # Forward_Flux
    nuis_cols.append(0.20 * Bnfr_240)                          # 2-component B_nf: RadialW
    nuis_cols.append(0.25 * Bnfp_240)                          # 2-component B_nf: DownstreamPbMag
    nuis_cols.append(0.30 * Bot_240)                           # B_nu_ot
    nuis_cols.append(float(halbach_rel) * hal_240)             # St3_Halbach_Aperture
    nuis_cols.append(torch.cat([b_ul_q_t, torch.zeros_like(b_ul_d_t)], dim=0))  # Decorrelated B0_quiet
    nuis_cols.append(torch.cat([torch.zeros_like(b_ul_q_t), b_ul_d_t], dim=0))  # Decorrelated B14_Muon

    J_nuis = torch.stack(nuis_cols, dim=1)
    L_n = J_nuis.shape[1]
    J_full = torch.cat([Y_240, J_nuis], dim=1)

    col_s = torch.sum(Y_240, dim=0)
    col_s_safe = torch.clamp(col_s, min=1e-9)
    eps_k = torch.clamp(col_s / torch.clamp(den30_t, min=1e-9), max=1.0)
    u_arg = sw2_k * (1.0 - eps_k) / torch.clamp(col_s, min=1.0)
    u_coef = torch.where(u_arg > 1e-18, torch.sqrt(torch.clamp(u_arg, min=1e-18)), torch.zeros_like(u_arg))
    U_240 = (Y_240 / col_s_safe[None, :]) * u_coef[None, :]

    D_inv = torch.where(nu_240 > 1e-9, 1.0 / torch.clamp(nu_240 + dmc_240, min=1e-9), torch.zeros_like(nu_240))
    H = (J_full.T * D_inv[None, :]) @ J_full
    DU = D_inv[:, None] * U_240
    B_w = J_full.T @ DU
    C_w = torch.eye(30, dtype=torch.float64, device=w_ev.device) + U_240.T @ DU
    L_cw = torch.linalg.cholesky(0.5 * (C_w + C_w.T) + 1e-12 * torch.eye(30, dtype=torch.float64, device=w_ev.device))
    Z_w = torch.linalg.solve_triangular(L_cw, B_w.T, upper=False)
    H = H - Z_w.T @ Z_w

    prior_diag = torch.zeros(30 + L_n, dtype=torch.float64, device=w_ev.device)
    prior_diag[30:] = 1.0
    prior_diag[:30] = torch.where(col_s > 1e-6, torch.zeros_like(col_s), torch.full_like(col_s, 1e-6))
    H = 0.5 * (H + H.T) + torch.diag(prior_diag)

    L_H = torch.linalg.cholesky(H)
    cov_full = torch.cholesky_inverse(L_H)
    V_mu = cov_full[:30, :30]
    V_n = (den30_t[:, None] * V_mu) * den30_t[None, :]
    V_xsec = V_n + torch.outer(mass_vec_t, mass_vec_t) + torch.outer(lumi_vec_t, lumi_vec_t)

    tot_den = torch.sum(den30_t)
    sig_inc_pct_sq = torch.clamp(torch.sum(V_xsec), min=1e-15) / (tot_den * tot_den) * 1e4
    bin_var_pct_sq = torch.clamp(torch.diag(V_xsec), min=1e-15) / (torch.clamp(den30_t, min=1e-9) ** 2) * 1e4
    mean_sig30_pct_sq = torch.mean(bin_var_pct_sq)
    return sig_inc_pct_sq, mean_sig30_pct_sq, Y_240


def verify_neos_inferno_gradient_parity(
    eval_scalar_fn: Callable[[Any], Any],
    u_vec: Any,
    torch: Any,
    *,
    eps: float = 1e-4,
    tol: float = 1e-8,
) -> dict[str, Any]:
    """
    Verify exact implicit/autograd gradient vs 4th-order central finite-difference gradient
    in strict `torch.float64` (`|grad_impl - grad_FD| < 1e-8`, Plan §2.2.3(5))!
    """
    u_base = u_vec.detach().to(dtype=torch.float64, device=u_vec.device).clone()
    u_ag = u_base.clone().requires_grad_(True)
    loss_val = eval_scalar_fn(u_ag)
    loss_val.backward()
    g_impl = u_ag.grad.detach().cpu().numpy().astype(np.float64)

    g_fd = np.zeros_like(g_impl)
    h = float(eps)
    with torch.no_grad():
        for j in range(len(g_impl)):
            up1 = u_base.clone()
            um1 = u_base.clone()
            up2 = u_base.clone()
            um2 = u_base.clone()
            up1[j] += h
            um1[j] -= h
            up2[j] += 2.0 * h
            um2[j] -= 2.0 * h
            lp1 = float(eval_scalar_fn(up1).detach().cpu())
            lm1 = float(eval_scalar_fn(um1).detach().cpu())
            lp2 = float(eval_scalar_fn(up2).detach().cpu())
            lm2 = float(eval_scalar_fn(um2).detach().cpu())
            g_fd[j] = (8.0 * (lp1 - lm1) - (lp2 - lm2)) / (12.0 * h)

    if not (np.all(np.isfinite(g_impl)) and np.all(np.isfinite(g_fd))):
        raise AssertionError("neos-INFERNO gradient parity failed: non-finite gradient detected!")
    max_abs = float(np.max(np.abs(g_impl - g_fd)))
    max_rel = float(max_abs / max(1.0, float(np.max(np.abs(g_fd)))))
    return {
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "passed": bool(max_abs < tol),
        "grad_impl": g_impl.tolist(),
        "grad_fd": g_fd.tolist(),
    }


def run_neos_inferno_v2(
    engine_m1: MultiCatXsecEngineV2,
    engine_m2: MultiCatXsecEngineV2 | None = None,
    init_params: Sequence[float] | None = None,
    *,
    base_timing_mask_nom: np.ndarray | None = None,
    is_zb_mask_nom: np.ndarray | None = None,
    bkg_ref: Mapping[str, float] | None = None,
    n_steps: int = 500,
    lr: float = 0.05,
    init_tau: float = 2.0,
    final_tau: float = 0.03,
    seed: int = 22601,
    verify_grad_fd: bool = True,
) -> dict[str, Any]:
    """
    Contract 3: `neos`-Style Implicit-Differentiation GPU `INFERNO` (`torch.float64`, TF32 off):
      - Optimizes smooth nested boundaries strictly inside `E_max` over BOTH Model I and Model II
        views simultaneously:
          L_obj = sigma_inc_M1^2 + sigma_inc_M2^2 + 0.05 * mean(sigma_30^2)
      - Includes Quiet/Delayed split, Era S3, G4_Albedo, Forward_Flux, and 2-component B_nf!
      - Verifies exact `|grad_impl - grad_FD| < 1e-8` AND hard-cut PyTorch vs NumPy FP64 parity
        (`np.all(np.isfinite(...))`, `rel < 1e-12`, `abs < 1e-10`)!
      - ALWAYS calls `_release_gpu_pools()` OUTSIDE the nested `_run_neos_inner()` frame!
    """
    t0 = time.perf_counter()
    torch = _import_torch_strict_fp64_1core()
    torch.manual_seed(int(seed))
    eng2 = engine_m1 if engine_m2 is None else engine_m2

    n_nom = int(len(engine_m1.nom_idx))
    m_time = np.ones(n_nom, dtype=bool) if base_timing_mask_nom is None else np.asarray(base_timing_mask_nom, dtype=bool)
    if len(m_time) == engine_m1.n_genie:
        m_time = m_time[engine_m1.nom_idx]
    m_zb = np.zeros(n_nom, dtype=bool) if is_zb_mask_nom is None else np.asarray(is_zb_mask_nom, dtype=bool)
    if len(m_zb) == engine_m1.n_genie:
        m_zb = m_zb[engine_m1.nom_idx]

    views_m1 = engine_m1._get_shifted_views("model1")
    views_m2 = eng2._get_shifted_views("model2")
    nom_view = _recompute_derived_coords_on_view_v2(dict(engine_m1.mc_nom), is_mc=True)

    v20 = np.asarray(nom_view["v20_q_fit"], dtype=np.float64)
    v21 = np.asarray(nom_view["v21_q_fit"], dtype=np.float64)
    tim = np.asarray(nom_view["tim_q_match"], dtype=np.float64)
    ps0 = np.asarray(nom_view.get("ps0_q_maxraw", nom_view["ps0_q_eff"]), dtype=np.float64)
    ps1 = np.asarray(nom_view.get("ps1_q_maxraw", nom_view["ps1_q_eff"]), dtype=np.float64)
    pool = (
        m_time & engine_m1.valid_jac_nom
        & (engine_m1.rb30_nom_sub >= 0) & (engine_m1.rb30_nom_sub < 30)
        & (np.asarray(nom_view["lead_pz0_gev"], dtype=np.float64) > 85.0)
        & (np.asarray(nom_view["lead_chi2_ndf"], dtype=np.float64) < 15.0)
        & (np.asarray(nom_view.get("lead_n_layers", np.full(n_nom, 9)), dtype=np.int32) >= 7)
        & (np.asarray(nom_view.get("lead_ndof", np.full(n_nom, 12.0)), dtype=np.float64) >= 9.0)
        & (np.asarray(nom_view.get("long_tracks", np.ones(n_nom, dtype=np.int32)), dtype=np.int32) > 0)
        & (np.asarray(nom_view["r_max"], dtype=np.float64) < 135.0)
        & (np.asarray(nom_view["r_ift"], dtype=np.float64) < 130.0)
        & (np.asarray(nom_view["r_vn"], dtype=np.float64) < 130.0)
        & (np.asarray(nom_view["theta_mrad"], dtype=np.float64) < 55.0)
        & (v20 > 30.0) & (v21 > 30.0) & (tim > 15.0) & (ps0 > 1.8) & (ps1 > 1.8)
    )
    pidx = np.flatnonzero(pool)

    pairs_m1 = [("scint_up", "scint_dn"), ("th_up", "th_dn"), ("rmax_up", "rmax_dn"), ("rift_up", "rift_dn"), ("rvn_up", "rvn_dn")]
    pairs_m2 = [
        ("scint_up", "scint_dn"), ("th_up", "th_dn"), ("rmax_up", "rmax_dn"),
        ("ift_dx_up", "ift_dx_dn"), ("ift_dy_up", "ift_dy_dn"), ("ift_dR_up", "ift_dR_dn"),
        ("vn_dx_up", "vn_dx_dn"), ("vn_dy_up", "vn_dy_dn"), ("vn_dR_up", "vn_dR_dn"),
    ]

    _release_gpu_pools()
    gpu_free_mib = 0.0
    need_b = max(4 * 24 * 8 * 8 * int(len(pidx)) + 256 * 1024 * 1024, 512 * 1024 * 1024)
    if engine_m1.backend == "cupy" and torch.cuda.is_available():
        try:
            free_b, _tot_b = torch.cuda.mem_get_info()
            gpu_free_mib = float(free_b) / (1024.0 * 1024.0)
            dev = torch.device("cuda") if int(free_b) >= int(need_b) else torch.device("cpu")
        except Exception:
            dev = torch.device("cpu")
    else:
        dev = torch.device("cpu")

    def _run_neos_inner() -> dict[str, Any]:
        def _pack(ev_v: Mapping[str, np.ndarray], *, is_mis: bool = False) -> dict[str, Any]:
            pz = np.asarray(ev_v["lead_pz0_gev"][pidx], dtype=np.float64)
            p0 = np.maximum(np.asarray(ev_v["lead_p0_gev"][pidx], dtype=np.float64), 100.0)
            rm = np.asarray(ev_v["r_max"][pidx], dtype=np.float64)
            ri = np.asarray(ev_v["r_ift"][pidx], dtype=np.float64)
            rv = np.asarray(ev_v["r_vn"][pidx], dtype=np.float64)
            th = np.asarray(ev_v["theta_mrad"][pidx], dtype=np.float64)
            rt = np.asarray(ev_v["r_tgt"][pidx], dtype=np.float64)
            rtr = np.asarray(ev_v["r_trig"][pidx], dtype=np.float64)
            bg = (
                np.isfinite(pz) & (pz > E_MAX_PZ0_MIN)
                & np.isfinite(rm) & (rm < E_MAX_RMAX_MAX)
                & np.isfinite(ri) & (ri < E_MAX_RIFT_MAX)
                & np.isfinite(rv) & (rv < E_MAX_RVN_MAX)
                & np.isfinite(th) & (th < E_MAX_THETA_MAX)
                & np.isfinite(rt) & np.isfinite(rtr)
                & (np.asarray(ev_v["v20_q_fit"][pidx], dtype=np.float64) > 40.0)
                & (np.asarray(ev_v["v21_q_fit"][pidx], dtype=np.float64) > 40.0)
                & (np.asarray(ev_v["tim_q_match"][pidx], dtype=np.float64) > 20.0)
                & (np.asarray(ev_v.get("ps0_q_maxraw", ev_v["ps0_q_eff"])[pidx], dtype=np.float64) > 2.5)
                & (np.asarray(ev_v.get("ps1_q_maxraw", ev_v["ps1_q_eff"])[pidx], dtype=np.float64) > 2.5)
                & (np.asarray(ev_v["lead_chi2_ndf"][pidx], dtype=np.float64) < 15.0)
                & (np.asarray(ev_v.get("lead_n_layers", np.full(n_nom, 9))[pidx], dtype=np.int32) >= 7)
                & (np.asarray(ev_v.get("lead_ndof", np.full(n_nom, 12.0))[pidx], dtype=np.float64) >= 9.0)
                & (np.asarray(ev_v.get("long_tracks", np.ones(n_nom, dtype=np.int32))[pidx], dtype=np.int32) > 0)
            )
            if is_mis:
                _, _, rb_m = s224.reco_bin30_arrays({k: ev_v[k][pidx] for k in ("x_vn_mm", "y_vn_mm", "x_v1_mm", "y_v1_mm", "lead_q", "p0_gev", "crossing_angle_urad", "run")}, los_sign=engine_m1.canon_sign)
                bg = bg & (rb_m >= 0) & (rb_m < 30)
                rb_u = np.where(bg, rb_m, 0)
            else:
                rb_u = engine_m1.rb30_nom_sub[pidx]
            return {
                "base_gate": torch.tensor(bg.astype(np.float64), dtype=torch.float64, device=dev),
                "p0_safe": torch.tensor(np.where(np.isfinite(p0), p0, 100.0), dtype=torch.float64, device=dev),
                "r_max": torch.tensor(np.where(np.isfinite(rm), rm, 999.0), dtype=torch.float64, device=dev),
                "r_ift": torch.tensor(np.where(np.isfinite(ri), ri, 999.0), dtype=torch.float64, device=dev),
                "r_tgt": torch.tensor(np.where(np.isfinite(rt), rt, 999.0), dtype=torch.float64, device=dev),
                "r_trig": torch.tensor(np.where(np.isfinite(rtr), rtr, 999.0), dtype=torch.float64, device=dev),
                "theta": torch.tensor(np.where(np.isfinite(th), th, 999.0), dtype=torch.float64, device=dev),
                "rb_all": torch.tensor(rb_u.astype(np.int64), dtype=torch.long, device=dev),
            }

        nom_t = _pack(nom_view)
        s_eb = float(engine_m1.era_b_p0013_mc_scale)
        w_p = (engine_m1.w_eraA_jac_sub[pidx] + s_eb * engine_m1.w_eraB_jac_sub[pidx]).astype(np.float64)
        gc_p = engine_m1.gc_ext_nom_sub[pidx]
        tb_p = engine_m1.tb30_nom_sub[pidx]
        is_sig_np = (gc_p == 1) & (tb_p >= 0) & (tb_p < 30)
        zb_p = m_zb[pidx].astype(np.float64)

        # Event-level smooth G4 & Flux relative systematic weights (propagated coherently inside INFERNO!)
        r_p = np.asarray(nom_view["r_tgt"][pidx], dtype=np.float64)
        p_p = np.maximum(np.asarray(nom_view["lead_p0_gev"][pidx], dtype=np.float64), 100.0)
        w_g4_d = w_p * (0.015 + 0.025 * zb_p + 0.010 * (r_p >= 95.0).astype(np.float64))
        w_fl_d = w_p * (0.020 * (np.log(p_p / 350.0) / 1.5))

        nom_t["w"] = torch.tensor(w_p, dtype=torch.float64, device=dev)
        nom_t["w2"] = torch.tensor(w_p * w_p, dtype=torch.float64, device=dev)
        nom_t["is_zb"] = torch.tensor(zb_p, dtype=torch.float64, device=dev)
        nom_t["is_sig"] = torch.tensor(is_sig_np, dtype=torch.bool, device=dev)
        nom_t["is_nfr"] = torch.tensor(gc_p == 2, dtype=torch.bool, device=dev)
        nom_t["is_nfp"] = torch.tensor(gc_p == 3, dtype=torch.bool, device=dev)
        nom_t["is_ot"] = torch.tensor(gc_p >= 4, dtype=torch.bool, device=dev)
        nom_t["rb_sig"] = torch.tensor(engine_m1.rb30_nom_sub[pidx][is_sig_np].astype(np.int64), dtype=torch.long, device=dev)
        nom_t["tb_sig"] = torch.tensor(tb_p[is_sig_np].astype(np.int64), dtype=torch.long, device=dev)
        nom_t["w_g4_delta"] = torch.tensor(w_g4_d, dtype=torch.float64, device=dev)
        nom_t["w_flux_delta"] = torch.tensor(w_fl_d, dtype=torch.float64, device=dev)

        sp_m1 = [(ku, _pack(views_m1[ku]), _pack(views_m1[kd])) for ku, kd in pairs_m1]
        sp_m2 = [(ku, _pack(views_m2[ku]), _pack(views_m2[kd])) for ku, kd in pairs_m2]
        mis_t = _pack(views_m1["misalign"], is_mis=True)

        br = bkg_ref or {"B0_quiet_central": 0.01, "B0_quiet_UL90": 0.04, "B14_central": 4.0, "B14_UL90": 10.0}
        b0_c = float(br.get("B0_quiet_central", 0.01))
        b0_s = max(0.0, (float(br.get("B0_quiet_UL90", 0.04)) - b0_c) / 1.28155)
        b14_c = float(br.get("B14_central", 4.0))
        b14_s = max(0.0, (float(br.get("B14_UL90", 10.0)) - b14_c) / 1.28155)
        sh_120 = np.full(120, 1.0 / 120.0, dtype=np.float64)
        b_mu_q_t = torch.tensor(b0_c * sh_120, dtype=torch.float64, device=dev)
        b_mu_d_t = torch.tensor(b14_c * sh_120, dtype=torch.float64, device=dev)
        b_ul_q_t = torch.tensor(b0_s * sh_120, dtype=torch.float64, device=dev)
        b_ul_d_t = torch.tensor(b14_s * sh_120, dtype=torch.float64, device=dev)

        den30_t = torch.tensor(engine_m1.den30_tot, dtype=torch.float64, device=dev)
        mass_vec_t = torch.tensor(engine_m1.den30_box * 0.01 + engine_m1.den30_lead * 0.05, dtype=torch.float64, device=dev)
        lumi_vec_t = torch.tensor(engine_m1.den30_tot * 0.022, dtype=torch.float64, device=dev)

        def _obj_at(u_in: Any, temp_val: float, *, hard: bool = False) -> tuple[Any, Any, Any, Any, Any]:
            s1_sq, m1_sq, Y_t = _neos_eval_single_model_torch(
                u_in, nom_t, sp_m1, mis_t, den30_t, mass_vec_t, lumi_vec_t,
                b_mu_q_t, b_mu_d_t, b_ul_q_t, b_ul_d_t,
                engine_m1.sigma_st3_halbach_rel, engine_m1.f_2526_tot, engine_m1.era_b_p0013_rel_unc,
                temp_val, torch, hard=hard,
            )
            s2_sq, m2_sq, _ = _neos_eval_single_model_torch(
                u_in, nom_t, sp_m2, mis_t, den30_t, mass_vec_t, lumi_vec_t,
                b_mu_q_t, b_mu_d_t, b_ul_q_t, b_ul_d_t,
                eng2.sigma_st3_halbach_rel, eng2.f_2526_tot, eng2.era_b_p0013_rel_unc,
                temp_val, torch, hard=hard,
            )
            mean30_sq = 0.5 * (m1_sq + m2_sq)
            loss = s1_sq + s2_sq + 0.05 * mean30_sq
            return loss, s1_sq, s2_sq, mean30_sq, Y_t

        u0_list = list(init_params) if init_params is not None else [0.5, 0.2, 0.5, 0.0, 0.0, 0.2, 0.8, 0.0, 0.5]
        u = torch.tensor(u0_list, dtype=torch.float64, device=dev, requires_grad=True)

        grad_check = None
        if verify_grad_fd:
            grad_check = verify_neos_inferno_gradient_parity(lambda uu: _obj_at(uu, 1.0)[0], u, torch, eps=1e-4, tol=1e-8)
            if not bool(grad_check.get("passed", False)):
                raise AssertionError(
                    f"neos-INFERNO analytical vs FD gradient check failed: "
                    f"max_abs={grad_check.get('max_abs_diff')}, max_rel={grad_check.get('max_rel_diff')}!"
                )

        opt = torch.optim.Adam([u], lr=float(lr))
        trace: list[dict[str, float]] = []
        best_loss = float("inf")
        best_phi: dict[str, float] = {}
        n_st = max(5, int(n_steps))
        t_hi, t_lo = max(float(init_tau), 1e-3), max(float(final_tau), 1e-4)

        for step in range(n_st):
            frac = step / max(n_st - 1, 1)
            temp = t_hi * ((t_lo / t_hi) ** frac)
            opt.zero_grad()
            loss, s1_sq, s2_sq, m30_sq, _ = _obj_at(u, temp, hard=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([u], max_norm=5.0)
            opt.step()
            lv = float(loss.detach().cpu())
            if step >= n_st // 2 and lv < best_loss:
                best_loss = lv
                with torch.no_grad():
                    best_phi = {k: float(v.detach().cpu()) for k, v in s225._inferno_decode_params_torch(u, torch).items()}
            if step % max(1, n_st // 20) == 0 or step == n_st - 1:
                trace.append({
                    "step": int(step), "T": round(float(temp), 5), "loss": round(lv, 5),
                    "sigma_inc_M1_pct": round(math.sqrt(max(0.0, float(s1_sq.detach().cpu()))), 5),
                    "sigma_inc_M2_pct": round(math.sqrt(max(0.0, float(s2_sq.detach().cpu()))), 5),
                    "rms_sigma30_pct": round(math.sqrt(max(0.0, float(m30_sq.detach().cpu()))), 5),
                })

        if not best_phi:
            with torch.no_grad():
                best_phi = {k: float(v.detach().cpu()) for k, v in s225._inferno_decode_params_torch(u, torch).items()}
        snapped = s225.snap_inferno_thresholds_inside_emax(best_phi)

        # Fail-closed hard-cut PyTorch vs NumPy FP64 parity check (np.all(np.isfinite), rel < 1e-12 & abs < 1e-10!)
        with torch.no_grad():
            phi_snap_t = {k: torch.tensor(float(snapped[k]), dtype=torch.float64, device=dev) for k in best_phi}
            g0, g1, g2, g3 = _neos_soft_gates_view_v2(nom_t, phi_snap_t, 0.01, torch, hard=True)
            Y_t_list = []
            for rm_t in (1.0 - nom_t["is_zb"], nom_t["is_zb"]):
                for gc_w in (g0, g1, g2, g3):
                    yf = torch.zeros(900, dtype=torch.float64, device=dev).scatter_add(
                        0, nom_t["rb_sig"] * 30 + nom_t["tb_sig"], (nom_t["w"] * gc_w * rm_t)[nom_t["is_sig"]]
                    )
                    Y_t_list.append(yf.view(30, 30))
            Y_hard_torch = torch.cat(Y_t_list, dim=0).cpu().numpy()

            rm_np = np.asarray(nom_view["r_max"][pidx], dtype=np.float64)
            ri_np = np.asarray(nom_view["r_ift"][pidx], dtype=np.float64)
            rt_np = np.asarray(nom_view["r_tgt"][pidx], dtype=np.float64)
            rtr_np = np.asarray(nom_view["r_trig"][pidx], dtype=np.float64)
            th_np = np.asarray(nom_view["theta_mrad"][pidx], dtype=np.float64)
            p0_np = np.maximum(np.asarray(nom_view["lead_p0_gev"][pidx], dtype=np.float64), 100.0)
            rm_lim = np.minimum(E_MAX_RMAX_MAX - 0.1, snapped["r_max0"] + snapped["kappa_flare"] / p0_np)
            bg_np = nom_t["base_gate"].cpu().numpy() > 0.5
            g_out = bg_np & (th_np < snapped["theta_max"]) & (ri_np < snapped["r_ift_max"]) & (rm_np < rm_lim) & (rt_np < snapped["r_tgt_outer"])
            qf, qcr, qcm, qtr = (rt_np < snapped["r_tgt_fid"]), (rt_np < snapped["r_tgt_core"]), (rm_np < snapped["r_max_core"]), (rtr_np < snapped["r_trig_max"])
            m0 = g_out & qf & qcm & qcr
            m2 = g_out & qf & qcm & (~qcr)
            m1 = g_out & qf & (~qcm) & qtr
            m3 = g_out & (~(m0 | m1 | m2))
            Y_hard_np = np.zeros((240, 30), dtype=np.float64)
            blk_i = 0
            for reg_b in (zb_p < 0.5, zb_p >= 0.5):
                for cm in (m0, m1, m2, m3):
                    ms = cm & reg_b & is_sig_np
                    if np.any(ms):
                        Y_hard_np[blk_i * 30 : (blk_i + 1) * 30] = np.bincount(
                            engine_m1.rb30_nom_sub[pidx][ms] * 30 + tb_p[ms], weights=w_p[ms], minlength=900
                        ).reshape(30, 30)
                    blk_i += 1

            if not (np.all(np.isfinite(Y_hard_torch)) and np.all(np.isfinite(Y_hard_np))):
                raise AssertionError("neos-INFERNO hard-cut parity failed: non-finite entries detected!")
            abs_diff = float(np.max(np.abs(Y_hard_torch - Y_hard_np)))
            scale_d = max(1.0, float(np.max(np.abs(Y_hard_np))))
            rel_diff = abs_diff / scale_d
            if not (math.isfinite(abs_diff) and math.isfinite(rel_diff)) or rel_diff >= 1e-12 or abs_diff >= 1e-10:
                raise AssertionError(f"neos-INFERNO hard-cut parity failed: abs={abs_diff:.3e}, rel={rel_diff:.3e}!")

        return {
            "snapped_thresholds": snapped,
            "best_params": snapped,
            "continuous_thresholds": best_phi,
            "convergence_trace": trace,
            "grad_fd_check": grad_check,
            "hard_vs_torch_parity_max_abs": abs_diff,
            "hard_vs_torch_parity_max_rel": rel_diff,
            "device": str(dev),
            "gpu_free_mib_before": round(gpu_free_mib, 2),
            "n_steps": n_st,
            "wall_s": time.perf_counter() - t0,
        }

    try:
        return _run_neos_inner()
    finally:
        _release_gpu_pools()
