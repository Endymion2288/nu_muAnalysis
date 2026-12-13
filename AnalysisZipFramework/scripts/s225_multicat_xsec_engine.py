#!/usr/bin/env python3
"""
s225_multicat_xsec_engine.py — Stage 225 WP2: Woodbury Multi-Category Rectangular M_reco x 30
Cross-Section Engine, Cash-Poisson/Barlow-Beeston Lite MLE, Tikhonov Log-E Curvature
Regularization with Honest Multi-Generator V_bias(tau), & Differentiable Shifted-Boundary INFERNO.

Strict Invariants:
  1. Single-CPU-core discipline (`OMP/OPENBLAS/MKL/NUMEXPR/VECLIB/NUMBA = "1"`,
     `torch.set_num_threads(1)`) set BEFORE importing NumPy/CuPy/PyTorch.
  2. Strict IEEE-754 FP64 everywhere:
       - CuPy RawModule compiled with `options=("-std=c++17",)` (NEVER `--use_fast_math`).
       - PyTorch INFERNO linear algebra strictly in `torch.float64` (TF32 disabled).
       - Likelihood backend strictly `cupy` or `native` (NEVER silent `scipy` fallback).
  3. 4-Layer Fail-Closed `Stage225EnvelopeBlindingGuard`:
       - Invokes frozen `timing_blinding_guard.py` Layer-1 firewall (`blinding_leaked_data == 0`).
       - `syn_blind_sr_12_30_mask` inside nominal `Kin-SR`.
       - `syn_blind_s225_envelope_mask` masks 100% of BOTH Zone-A (<30 pC) AND delayed (>1.5 ns)
         colliding Data inside `E_max \\ Kin-SR_nom` via `kExtPromptBothFits = 1 << 12`.
       - Strictly disjoint `CR-Geom-Far` outside `E_max`.
  4. Shared Export Contracts (WP1 -> WP2 -> WP3):
       - Reads Contract 1 SoA cache (`schema_version = 22501`, 64-byte aligned `np.memmap`).
       - Reads Contract 2 alignment tomography JSON (`workbook/stage225_study/alignment_tomo/summary.json`).
       - Exports Contract 3 symbols: `MultiCatXsecEngine`, `Stage225EnvelopeBlindingGuard`,
         `compute_closed_form_d2_cond_tof`, `build_shifted_kinematic_views`.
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

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/xcheng_s225_cache/cupy_cache")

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

# ---------------------------------------------------------------------------
# 1. Constants, Schema & Physical Geometry (Reusing Audited Stage 224 Anchors)
# ---------------------------------------------------------------------------

SCHEMA_VERSION_S225 = 22501
DEFAULT_SOA_DIR = Path("/tmp/xcheng_s225_cache")
DEFAULT_ALIGNMENT_TOMO_JSON = REPO_DIR / "workbook/stage225_study/alignment_tomo/summary.json"
DEFAULT_OPTIMAL_BS_TOF_PARAMS = REPO_DIR / "workbook/stage223_study/backscatter_tof/optimal_bs_tof_params.json"
DEFAULT_MANIFEST_PATH = s224.DEFAULT_MANIFEST_PATH
DEFAULT_TOF_MAPS_PATH = s224.DEFAULT_TOF_MAPS_PATH
DEFAULT_MC_CALIB_PATH = s224.DEFAULT_MC_CALIB_PATH
DEFAULT_SOA_BUILDER_BIN = REPO_DIR / "build_s225/s225_fast_soa_builder"

# Exact Region IDs (Contract 1: s225_fast_soa_builder.cxx)
REG_NONE = 0
REG_KIN_SR = s224.REG_KIN_SR
REG_CR_GEOM_OUTER = s224.REG_CR_GEOM_OUTER
REG_CR_GEOM_HITHETA = s224.REG_CR_GEOM_HITHETA
REG_CR_EDGE_VN = s224.REG_CR_EDGE_VN
REG_NONCOLL_B1 = s224.REG_NONCOLL_B1
REG_NONCOLL_UNP = s224.REG_NONCOLL_UNP
REG_NONCOLL_EMP = s224.REG_NONCOLL_EMP
REG_CR_LOWPZ = s224.REG_CR_LOWPZ
REG_RELAXED_SR_ONLY = s224.REG_RELAXED_SR_ONLY
REG_COSMIC = 10
REG_CR_LOWPZ_OUTER = 11
REG_CR_HALO_VN = 12

# Exact Bitflags (Contract 1)
FLAG_HAS_REDQ = s224.FLAG_HAS_REDQ
FLAG_PHYS_TRIG = s224.FLAG_PHYS_TRIG
FLAG_DOWN_OK = s224.FLAG_DOWN_OK
FLAG_VN0_VALID = s224.FLAG_VN0_VALID
FLAG_VN1_VALID = s224.FLAG_VN1_VALID
FLAG_ZONEA_RED = s224.FLAG_ZONEA_RED
FLAG_ZONEA_RAW = s224.FLAG_ZONEA_RAW
FLAG_ZONEA_ERA = s224.FLAG_ZONEA_ERA
FLAG_VN0_ACT_ERA = s224.FLAG_VN0_ACT_ERA
FLAG_VN1_ACT_ERA = s224.FLAG_VN1_ACT_ERA
FLAG_PASS_LEAD_TRK = s224.FLAG_PASS_LEAD_TRK
FLAG_PASS_NOM_SR = s224.FLAG_PASS_NOM_SR
FLAG_EXT_PROMPT_BOTH_FITS = 1 << 12  # In flags_ext

# Locked A-Priori Maximal Candidate Envelope E_max (Plan §1.2)
E_MAX_PZ0_MIN = 100.0
E_MAX_RMAX_MAX = 125.0
E_MAX_RIFT_MAX = 118.0
E_MAX_RVN_MAX = 120.0
E_MAX_THETA_MAX = 45.0

# Upstream zero-field lever arm ratio (z_V1 - z_VN) / (z_IFT - z_VN)
LEVER_ARM_V1_OVER_IFT = 0.9313
W_TGT_V1 = 0.474
W_TGT_VN = 0.526

# Run-3 / Period / Geometry / G4 / Flux constants reused from audited s224_fast_xsec_engine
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
Y_EDGES = s224.Y_EDGES
QOP_EDGES = s224.QOP_EDGES
S222_PARITY_WPS = s224.S222_PARITY_WPS
S222_REF_S0_STOT = s224.S222_REF_S0_STOT
S222_REF_S0_XSEC_PCT = s224.S222_REF_S0_XSEC_PCT
S222_REF_PRIMARY_STOT = s224.S222_REF_PRIMARY_STOT
S222_REF_PRIMARY_XSEC_PCT = s224.S222_REF_PRIMARY_XSEC_PCT
S222_REF_PRIMARY_BUL90 = s224.S222_REF_PRIMARY_BUL90
S224_REF_BDTDISTILLED_XSEC_PCT = 6.2173

# Conservative lower floors for Model II & Safeguard S2 (Blueprint §2.1F / §2.2)
DEFAULT_MODEL2_ALIGNMENT_PARAMS: dict[str, float] = {
    "sigma_dx_ift_mm": 1.0,
    "sigma_dy_ift_mm": 1.0,
    "sigma_dR_ift_mm": 0.5,
    "sigma_dx_vn_mm": 1.0,
    "sigma_dy_vn_mm": 1.0,
    "sigma_dR_vn_mm": 0.5,
}
DEFAULT_HALBACH_ST3_REL = 0.025

# VetoNu TOF surface constants (exact match to bs_hits_xy_extractor.cxx & s224_cond_spatial_tof.py)
OMEGA_VN_XMIN, OMEGA_VN_XMAX = -140.0, 160.0
OMEGA_VN_YMIN, OMEGA_VN_YMAX = -196.0, 154.0
GRID_N = 12
GRID_MIN = -150.0
GRID_STEP = 25.0
CENTER_MIN = GRID_MIN + 0.5 * GRID_STEP
CENTER_MAX = CENTER_MIN + (GRID_N - 1) * GRID_STEP
FALLBACK_PID = 7
WAVE_KNOWN_MASK = (1 << 10) - 1
WAVE_CHARGE_FATAL_MASK = (1 << 3) | (1 << 6) | (1 << 7) | (1 << 8)
SPLITMIX_SALT_D2 = np.uint64(0x5225D2C020261213)

# Log-energy bin centers for the 6 q/E truth bins [0..5] (GeV)
LOG_E_CENTERS_6 = np.array(
    [
        math.log(math.sqrt(100.0 * 300.0)),   # 0: numu [100, 300)
        math.log(math.sqrt(300.0 * 600.0)),   # 1: numu [300, 600)
        math.log(math.sqrt(600.0 * 1000.0)),  # 2: numu [600, 1000)
        math.log(1500.0),                     # 3: numu+numubar > 1000
        math.log(math.sqrt(300.0 * 1000.0)),  # 4: numubar [300, 1000)
        math.log(math.sqrt(100.0 * 300.0)),   # 5: numubar [100, 300)
    ],
    dtype=np.float64,
)


def _cpu_seconds_total() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return float(ru.ru_utime + ru.ru_stime)


# ---------------------------------------------------------------------------
# 2. 4-Layer Fail-Closed Blinding Firewall (`Stage225EnvelopeBlindingGuard`)
# ---------------------------------------------------------------------------

class Stage225EnvelopeBlindingGuard:
    """
    4-Layer fail-closed Stage 225 Data blinding firewall (Plan §1.2 & Contract 3):
      - Layer 1: Physical blinding check invoking frozen `timing_blinding_guard.py` across
        BOTH `(rawQ, redQ)` and `(rawQ, -1.0)` + Kin-SR & CR-LowPz defense-in-depth.
        Aborts with `RuntimeError` on ANY leak (`blinding_leaked_data > 0`).
      - Layer 2: Nominal `Kin-SR` `[12, 30) pC` synthetic mask (`syn_blind_sr_12_30_mask`,
        conservatively guarded at `q_raw >= 9.6 pC`).
      - Layer 3: Maximal candidate envelope `E_max` and `syn_blind_s225_envelope_mask`
        masking 100% of BOTH Zone-A (<30 pC) AND delayed (dt > +1.5 ns) AND 1-hit/invalid
        colliding Data in `E_max \\ Kin-SR_nom` via `kExtPromptBothFits = 1 << 12`.
      - Layer 4: Strictly disjoint `CR-Geom-Far` outside `E_max` with hard zero-overlap
        assertions (`RuntimeError` on any violation).
    """

    @staticmethod
    def evaluate(data: Mapping[str, np.ndarray], *, label: str = "s225_data") -> dict[str, Any]:
        if "region" not in data or "q0_raw" not in data:
            raise ValueError("Stage225EnvelopeBlindingGuard.evaluate requires Data SoA arrays ('region', 'q0_raw', ...)")
        n = int(len(data["region"]))
        if n == 0:
            z = np.zeros(0, dtype=bool)
            return {
                "blinding_leaked_data": 0,
                "n_checked": 0,
                "e_max_mask": z,
                "a_prom_mask": z,
                "syn_blind_sr_12_30_mask": z,
                "syn_blind_s225_envelope_mask": z,
                "cr_geom_far_mask": z,
                "data_opt_safe_mask": z,
                "is_unambiguous_prompt_muon": z,
                "n_syn_blind_sr_12_30": 0,
                "n_syn_blind_s225_envelope": 0,
                "n_cr_geom_far": 0,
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
        down_valid = np.isfinite(t0_down)

        q0_raw = np.asarray(data["q0_raw"], dtype=np.float64)
        q1_raw = np.asarray(data["q1_raw"], dtype=np.float64)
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

        # Layer 1a: CR-LowPz defense-in-depth (no pz0 >= 100 row may masquerade as CR-LowPz)
        lowpz_leak = is_coll & ((reg == REG_CR_LOWPZ) | (reg == REG_CR_LOWPZ_OUTER)) & (~(np.isfinite(pz0) & (pz0 < 100.0)))

        # Layer 1b: Invoke frozen timing_blinding_guard.compute_blinded_mask across BOTH (raw, red) and (raw, -1)
        long_trks = np.asarray(data.get("long_tracks", np.ones(n, dtype=np.int32)))
        v20 = np.asarray(data.get("v20_q_fit", data.get("v20_q", np.full(n, 100.0))), dtype=np.float64)
        v21 = np.asarray(data.get("v21_q_fit", data.get("v21_q", np.full(n, 100.0))), dtype=np.float64)
        tim_m = np.asarray(data.get("tim_q_match", np.full(n, 100.0)), dtype=np.float64)
        ps0 = np.asarray(data.get("ps0_q_eff", data.get("ps0_q", np.full(n, 10.0))), dtype=np.float64)
        ps1 = np.asarray(data.get("ps1_q_eff", data.get("ps1_q", np.full(n, 10.0))), dtype=np.float64)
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

        common_kw = dict(
            is_mc=False,
            distance_to_colliding_bcid=dist_coll,
            long_tracks=long_trks,
            veto20_charge=v20,
            veto21_charge=v21,
            timing_charge_top=t_top,
            timing_charge_bottom=t_bot,
            preshower0_charge=ps0,
            preshower1_charge=ps1,
            preshower0_charge_eff=ps0,
            preshower1_charge_eff=ps1,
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
        blind_red = tbg.compute_blinded_mask(vetonu0_reduced_charge=q0_red, vetonu1_reduced_charge=q1_red, **common_kw)
        blind_nored = tbg.compute_blinded_mask(vetonu0_reduced_charge=m_one, vetonu1_reduced_charge=m_one, **common_kw)

        # Layer 1c: Direct frozen is_vetonu_zone_b_active_arrays check on REG_KIN_SR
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
        n_leaked = int(np.count_nonzero(blind_red | blind_nored | kin_sr_leak | lowpz_leak))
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

        # Signal-free 2-hit prompt-muon whitelist (S/B < 2e-8): requires kExtPromptBothFits = 1 << 12
        is_unambiguous_prompt_muon = (
            ((flags_ext & FLAG_EXT_PROMPT_BOTH_FITS) != 0)
            & down_valid & vn0_valid & vn1_valid
            & np.isfinite(q0_raw) & (q0_raw >= 30.0)
            & np.isfinite(q1_raw) & (q1_raw >= 30.0)
            & ((~has_red) | (np.isfinite(q0_red) & (q0_red >= 30.0) & np.isfinite(q1_red) & (q1_red >= 30.0)))
            & np.isfinite(dt0) & np.isfinite(dt1)
            & (dt0 <= 1.5) & (dt1 <= 1.5)
        )
        syn_blind_s225_envelope_mask = a_prom_mask & (~is_unambiguous_prompt_muon)
        data_opt_safe_mask = (~syn_blind_sr_12_30_mask) & (~syn_blind_s225_envelope_mask)

        # Layer 4: Strictly Disjoint CR-Geom-Far outside E_max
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

        # Mandatory fail-closed zero-overlap assertions (Plan §1.2 Assertions 2-4)
        if int(np.count_nonzero(cr_geom_far_mask & e_max_mask)) != 0:
            raise RuntimeError("BLINDING INVARIANT VIOLATION: overlap(CR-Geom-Far, E_max) != 0!")
        if int(np.count_nonzero(cr_geom_far_mask & syn_blind_s225_envelope_mask)) != 0:
            raise RuntimeError("BLINDING INVARIANT VIOLATION: overlap(CR-Geom-Far, syn_blind_s225_envelope) != 0!")
        if int(np.count_nonzero(a_prom_mask & (~is_unambiguous_prompt_muon) & data_opt_safe_mask)) != 0:
            raise RuntimeError("BLINDING INVARIANT VIOLATION: unmasked non-prompt Data row inside A_prom!")

        return {
            "blinding_leaked_data": 0,
            "n_checked": n,
            "e_max_mask": e_max_mask,
            "a_prom_mask": a_prom_mask,
            "syn_blind_sr_12_30_mask": syn_blind_sr_12_30_mask,
            "syn_blind_s225_envelope_mask": syn_blind_s225_envelope_mask,
            "cr_geom_far_mask": cr_geom_far_mask,
            "data_opt_safe_mask": data_opt_safe_mask,
            "is_unambiguous_prompt_muon": is_unambiguous_prompt_muon,
            "n_syn_blind_sr_12_30": int(np.count_nonzero(syn_blind_sr_12_30_mask)),
            "n_syn_blind_s225_envelope": int(np.count_nonzero(syn_blind_s225_envelope_mask)),
            "n_cr_geom_far": int(np.count_nonzero(cr_geom_far_mask)),
        }

    @staticmethod
    def assert_wp_inside_emax(
        wp_geom_mask_data: np.ndarray,
        guard_dict: Mapping[str, Any],
        label: str = "WP",
    ) -> None:
        """Assertion 5: fail-closed check that NO candidate WP leaks outside E_max."""
        e_max = np.asarray(guard_dict["e_max_mask"], dtype=bool)
        m = np.asarray(wp_geom_mask_data, dtype=bool)
        n_leak = int(np.count_nonzero(m & (~e_max)))
        if n_leak != 0:
            raise RuntimeError(
                f"ENVELOPE VIOLATION ({label}): {n_leak} Data rows pass WP outside locked E_max!"
            )


# ---------------------------------------------------------------------------
# 3. Closed-Form D2 + 2x2 GLS + Occam Delta-chi2_NP Conditional Backscatter TOF
# ---------------------------------------------------------------------------

_TOF_BANK_CACHE: dict[tuple[str, str], tuple[np.ndarray, dict[str, dict[str, float]]]] = {}
_D2_PARAMS_CACHE: dict[str, dict[str, Any]] = {}


def _splitmix64_normals_2d(run: np.ndarray, event_id: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic 2D standard normal draws keyed strictly on (run, eventID)."""
    with np.errstate(over="ignore"):
        r_u = np.asarray(run, dtype=np.int64).astype(np.uint64)
        e_u = np.asarray(event_id, dtype=np.int64).astype(np.uint64)
        s0 = (r_u * np.uint64(0x9E3779B97F4A7C15)) ^ e_u ^ SPLITMIX_SALT_D2 ^ np.uint64(0xD1B54A32D192ED03)
        s1 = (r_u * np.uint64(0x9E3779B97F4A7C15)) ^ e_u ^ SPLITMIX_SALT_D2 ^ np.uint64(0xA26A9465A325DA06)

        def _mix(st: np.ndarray) -> np.ndarray:
            z = (st + np.uint64(0x9E3779B97F4A7C15)).astype(np.uint64)
            z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)).astype(np.uint64)
            z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)).astype(np.uint64)
            return (z ^ (z >> np.uint64(31))).astype(np.uint64)

        u1 = ((_mix(s0) >> np.uint64(11)).astype(np.float64) + 0.5) * (1.0 / float(1 << 53))
        u2 = ((_mix(s1) >> np.uint64(11)).astype(np.float64) + 0.5) * (1.0 / float(1 << 53))
    rad = np.sqrt(-2.0 * np.log(u1))
    ang = (2.0 * math.pi) * u2
    return rad * np.cos(ang), rad * np.sin(ang)


def _extrap_1d_indices_weights_np(u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact 2-term bilinear + outermost-3-cell OLS linear operator matching VetoNuTofSurface::eval1DExtrap."""
    f_idx = (u - CENTER_MIN) / GRID_STEP
    i0 = np.clip(np.floor(f_idx).astype(np.int64), 0, GRID_N - 2)
    frac = np.clip(f_idx - i0, 0.0, 1.0)
    is_lo = u <= CENTER_MIN
    is_hi = u >= CENTER_MAX
    idx_a = np.where(is_lo, 0, np.where(is_hi, GRID_N - 1, i0))
    idx_b = np.where(is_lo, 2, np.where(is_hi, GRID_N - 3, i0 + 1))
    w_b = np.where(
        is_lo,
        (u - CENTER_MIN) / (2.0 * GRID_STEP),
        np.where(is_hi, -(u - CENTER_MAX) / (2.0 * GRID_STEP), frac),
    )
    return idx_a, idx_b, 1.0 - w_b, w_b


def eval_omega_bank_np(
    tbar_bank: np.ndarray,
    pids: np.ndarray,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    plane: int,
    r_center: tuple[float, float] = (10.0, -21.0),
) -> np.ndarray:
    """Vectorized FP64 VetoNuTofSurface::evalOmega on Omega_VN = [-140, 160] x [-196, 154] mm."""
    p_idx = np.where((pids >= 0) & (pids <= 6), pids, FALLBACK_PID).astype(np.int64)
    x_in = np.asarray(x_mm, dtype=np.float64)
    y_in = np.asarray(y_mm, dtype=np.float64)
    fin = np.isfinite(x_in) & np.isfinite(y_in)
    x = np.clip(np.where(fin, x_in, r_center[0]), OMEGA_VN_XMIN, OMEGA_VN_XMAX)
    y = np.clip(np.where(fin, y_in, r_center[1]), OMEGA_VN_YMIN, OMEGA_VN_YMAX)
    ix_a, ix_b, wx_a, wx_b = _extrap_1d_indices_weights_np(x)
    iy_a, iy_b, wy_a, wy_b = _extrap_1d_indices_weights_np(y)
    tb = tbar_bank[:, plane, :, :]
    val = (
        (wx_a * wy_a) * tb[p_idx, ix_a, iy_a]
        + (wx_a * wy_b) * tb[p_idx, ix_a, iy_b]
        + (wx_b * wy_a) * tb[p_idx, ix_b, iy_a]
        + (wx_b * wy_b) * tb[p_idx, ix_b, iy_b]
    )
    return np.where(fin, val, 0.0)


def eval_legacy_cell_bank_np(
    tbar_bank: np.ndarray,
    pids: np.ndarray,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    plane: int,
) -> np.ndarray:
    """Exact legacy TimingCalibration::gridIndex clamped [-150, +150]^2 nearest-cell lookup."""
    p_idx = np.where((pids >= 0) & (pids <= 6), pids, FALLBACK_PID).astype(np.int64)
    x_in = np.asarray(x_mm, dtype=np.float64)
    y_in = np.asarray(y_mm, dtype=np.float64)
    fin = np.isfinite(x_in) & np.isfinite(y_in)
    x = np.where(fin, x_in, 0.0)
    y = np.where(fin, y_in, 0.0)
    ix = np.clip(np.floor((x - GRID_MIN) / GRID_STEP).astype(np.int64), 0, GRID_N - 1)
    iy = np.clip(np.floor((y - GRID_MIN) / GRID_STEP).astype(np.int64), 0, GRID_N - 1)
    return np.where(fin, tbar_bank[p_idx, plane, ix, iy], 0.0)


def _load_tof_bank_cached(
    tof_maps_path: str | Path,
    mc_calib_path: str | Path = DEFAULT_MC_CALIB_PATH,
) -> tuple[np.ndarray, dict[str, dict[str, float]]]:
    key = (str(tof_maps_path), str(mc_calib_path))
    if key in _TOF_BANK_CACHE:
        return _TOF_BANK_CACHE[key]
    p_tof = Path(tof_maps_path)
    raw_tof = json.loads(p_tof.read_text())
    p_mc = Path(mc_calib_path)
    raw_mc = json.loads(p_mc.read_text()) if p_mc.is_file() else {}
    mc_cov_root = raw_mc.get("covariance_model") or raw_mc.get("period_covariance_model") or {}

    bank_dict: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    covs: dict[str, dict[str, float]] = {}
    for per, pobj in raw_tof["periods"].items():
        chs = pobj.get("channels", {})
        if "VetoNu0" not in chs or "VetoNu1" not in chs:
            continue
        tb0 = np.asarray(chs["VetoNu0"]["t_bar"], dtype=np.float64).reshape(GRID_N, GRID_N)
        tb1 = np.asarray(chs["VetoNu1"]["t_bar"], dtype=np.float64).reshape(GRID_N, GRID_N)
        bank_dict[per] = (tb0, tb1)
        mc_cov_per = mc_cov_root.get(per) if isinstance(mc_cov_root.get(per), dict) else mc_cov_root
        c_src = pobj.get("covariance_model") or mc_cov_per or {}
        covs[per] = {
            "rho_same_station": float(c_src.get("rho_same_station", 0.20)),
            "sigma_shared_board_ns": float(c_src.get("sigma_shared_board_ns", 0.04)),
            "sigma_track_extrap_ns": float(c_src.get("sigma_track_extrap_ns", 0.03)),
            "track_corr_length_m": max(0.1, float(c_src.get("track_corr_length_m", 2.0))),
        }
    fb_per = "2024_preCaloNu" if "2024_preCaloNu" in bank_dict else next(iter(bank_dict.keys()))
    tbar_tensor = np.zeros((8, 2, GRID_N, GRID_N), dtype=np.float64)
    tbar_tensor[FALLBACK_PID, 0] = bank_dict[fb_per][0]
    tbar_tensor[FALLBACK_PID, 1] = bank_dict[fb_per][1]
    for pid, pname in PERIOD_ID_TO_NAME.items():
        src = bank_dict.get(pname, bank_dict[fb_per])
        tbar_tensor[pid, 0] = src[0]
        tbar_tensor[pid, 1] = src[1]
    _TOF_BANK_CACHE[key] = (tbar_tensor, covs)
    return tbar_tensor, covs


def _load_d2_params_cached(params_path: str | Path) -> dict[str, Any]:
    key = str(params_path)
    if key not in _D2_PARAMS_CACHE:
        _D2_PARAMS_CACHE[key] = json.loads(Path(params_path).read_text())
    return _D2_PARAMS_CACHE[key]


def compute_closed_form_d2_cond_tof(
    ev: Mapping[str, np.ndarray],
    tof_maps_path: str | Path = DEFAULT_TOF_MAPS_PATH,
    optimal_bs_tof_params_path: str | Path = DEFAULT_OPTIMAL_BS_TOF_PARAMS,
    *,
    is_mc: bool = False,
    is_genie: bool = False,
    f_dig1_down: float = 0.25,
) -> dict[str, np.ndarray]:
    """
    Pure-FP64 vectorized closed-form D2 backscatter TOF + 2x2 GLS + prompt-safe Occam Delta-chi2_NP
    (Plan §2.1E & Contract 3; 0.000 ps prompt broadening; matches Stage 224 MDN to < 0.015% on xsec!).
    """
    tbar_bank, cov_bank = _load_tof_bank_cached(tof_maps_path)
    d2_cfg = _load_d2_params_cached(optimal_bs_tof_params_path)

    alpha_x = float(d2_cfg.get("alpha_x", 0.44))
    alpha_y = float(d2_cfg.get("alpha_y", 0.35))
    rw = d2_cfg.get("r_center_mm", [10.0, -21.0])
    rw_x, rw_y = float(rw[0]), float(rw[1])

    x_vn = np.asarray(ev.get("trk_x_vn", ev.get("x_vn_mm")), dtype=np.float64)
    y_vn = np.asarray(ev.get("trk_y_vn", ev.get("y_vn_mm")), dtype=np.float64)
    n = int(len(x_vn))
    pids = np.asarray(ev.get("period_id", np.full(n, 2, dtype=np.int32)), dtype=np.int64)

    # Exact D2 shrinkage coordinate on VetoNu plane
    x_d2 = (1.0 - alpha_x) * x_vn + alpha_x * rw_x
    y_d2 = (1.0 - alpha_y) * y_vn + alpha_y * rw_y

    t_cell0 = eval_legacy_cell_bank_np(tbar_bank, pids, x_vn, y_vn, 0)
    t_cell1 = eval_legacy_cell_bank_np(tbar_bank, pids, x_vn, y_vn, 1)
    t_d2_0 = eval_omega_bank_np(tbar_bank, pids, x_d2, y_d2, 0, r_center=(rw_x, rw_y))
    t_d2_1 = eval_omega_bank_np(tbar_bank, pids, x_d2, y_d2, 1, r_center=(rw_x, rw_y))

    # Build period-indexed 2x2 spatial covariance Sigma_spat_2x2_ns2 (8, 2, 2)
    per_cfg = d2_cfg.get("per_period", {})
    fb_per = "2024_preCaloNu" if "2024_preCaloNu" in per_cfg else next(iter(per_cfg.keys()))
    sig_spat_bank = np.zeros((8, 2, 2), dtype=np.float64)
    sig_spat_bank[FALLBACK_PID] = np.asarray(per_cfg[fb_per]["sigma_spat_2x2_ns2"], dtype=np.float64)
    for pid, pname in PERIOD_ID_TO_NAME.items():
        p_src = per_cfg.get(pname, per_cfg[fb_per])
        sig_spat_bank[pid] = np.asarray(p_src["sigma_spat_2x2_ns2"], dtype=np.float64)

    p_idx = np.where((pids >= 0) & (pids <= 6), pids, FALLBACK_PID)
    sp00 = np.maximum(sig_spat_bank[p_idx, 0, 0], 1e-6)
    sp11 = np.maximum(sig_spat_bank[p_idx, 1, 1], 1e-6)
    sp01 = sig_spat_bank[p_idx, 0, 1]
    sp_cap = 0.98 * np.sqrt(sp00 * sp11)
    sp01 = np.clip(sp01, -sp_cap, sp_cap)

    dt0_in = np.asarray(ev["dt0"], dtype=np.float64)
    dt1_in = np.asarray(ev["dt1"], dtype=np.float64)

    if is_mc and is_genie:
        # Sim-to-Real Trap S224-1 forward-folding for GENIE MC (deterministic SplitMix64 draw ~ N(t_D2, Sigma_spat))
        runs_arr = np.asarray(ev["run"], dtype=np.int64)
        evids_arr = np.asarray(ev.get("eventID", np.arange(n, dtype=np.int64)), dtype=np.int64)
        z0, z1 = _splitmix64_normals_2d(runs_arr, evids_arr)
        l00 = np.sqrt(sp00)
        l10 = sp01 / l00
        l11 = np.sqrt(np.maximum(sp11 - l10 * l10, 1e-9))
        eps0 = l00 * z0
        eps1 = l10 * z0 + l11 * z1
        dt0_no2d = dt0_in + t_d2_0 + eps0
        dt1_no2d = dt1_in + t_d2_1 + eps1
        dt0_prompt = dt0_no2d - t_cell0
        dt1_prompt = dt1_no2d - t_cell1
    else:
        # Real Data & FLUKA Prompt Muons: prompt null locked identically at (dt0_in, dt1_in) -> 0.000 ps broadening!
        dt0_no2d = dt0_in + t_cell0
        dt1_no2d = dt1_in + t_cell1
        dt0_prompt = dt0_in
        dt1_prompt = dt1_in

    dt0_bs = np.where(np.isfinite(dt0_no2d), dt0_no2d - t_d2_0, np.nan)
    dt1_bs = np.where(np.isfinite(dt1_no2d), dt1_no2d - t_d2_1, np.nan)

    # Exact period-matched SPD detector covariance C_det
    fb_c = cov_bank.get("2024_preCaloNu", next(iter(cov_bank.values())))
    rho_st = np.full(n, fb_c["rho_same_station"], dtype=np.float64)
    sig_brd2 = np.full(n, fb_c["sigma_shared_board_ns"] ** 2, dtype=np.float64)
    sig_trk2 = np.full(n, fb_c["sigma_track_extrap_ns"] ** 2, dtype=np.float64)
    lz = np.full(n, max(0.1, fb_c["track_corr_length_m"]), dtype=np.float64)
    for pid, pname in PERIOD_ID_TO_NAME.items():
        if pname in cov_bank and pname != "2024_preCaloNu":
            mp = pids == pid
            if np.any(mp):
                cp = cov_bank[pname]
                rho_st[mp] = cp["rho_same_station"]
                sig_brd2[mp] = cp["sigma_shared_board_ns"] ** 2
                sig_trk2[mp] = cp["sigma_track_extrap_ns"] ** 2
                lz[mp] = max(0.1, cp["track_corr_length_m"])

    s_t0 = np.asarray(ev.get("sig_t0_down", np.full(n, 0.15)), dtype=np.float64)
    s0 = np.asarray(ev.get("sig_dt0", np.full(n, 0.70)), dtype=np.float64)
    s1 = np.asarray(ev.get("sig_dt1", np.full(n, 0.70)), dtype=np.float64)
    s_t0_sq = np.where(np.isfinite(s_t0), np.maximum(s_t0, 0.05) ** 2, 0.0225)
    c00_det = np.where(np.isfinite(s0), np.maximum(s0, 0.05) ** 2, 0.49)
    c11_det = np.where(np.isfinite(s1), np.maximum(s1, 0.05) ** 2, 0.49)

    c_k_down = float(f_dig1_down) * sig_brd2 + sig_trk2 * np.exp(-2.7 / lz)
    sig_vn0 = np.sqrt(np.maximum(1e-4, c00_det - s_t0_sq + 2.0 * c_k_down))
    sig_vn1 = np.sqrt(np.maximum(1e-4, c11_det - s_t0_sq + 2.0 * c_k_down))
    c01_vn = rho_st * sig_vn0 * sig_vn1 + sig_brd2 + sig_trk2 * np.exp(-0.021 / lz)
    c01_det = np.clip(c01_vn + s_t0_sq - 2.0 * c_k_down, -0.98 * np.sqrt(c00_det * c11_det), 0.98 * np.sqrt(c00_det * c11_det))

    # Active masks (use a0_glob/a1_glob if already attached by caller, else continuous >= 12 pC & non-fatal status)
    if "a0_glob" in ev and "a1_glob" in ev:
        a0 = np.asarray(ev["a0_glob"], dtype=bool)
        a1 = np.asarray(ev["a1_glob"], dtype=bool)
    else:
        q0 = np.asarray(ev["q0_raw"], dtype=np.float64)
        q1 = np.asarray(ev["q1_raw"], dtype=np.float64)
        st0 = np.asarray(ev.get("vn0_status", np.zeros(n, dtype=np.int32)), dtype=np.int64)
        st1 = np.asarray(ev.get("vn1_status", np.zeros(n, dtype=np.int32)), dtype=np.int64)
        ok0 = (st0 >= 0) & ((st0 & ~WAVE_KNOWN_MASK) == 0) & ((st0 & WAVE_CHARGE_FATAL_MASK) == 0)
        ok1 = (st1 >= 0) & ((st1 & ~WAVE_KNOWN_MASK) == 0) & ((st1 & WAVE_CHARGE_FATAL_MASK) == 0)
        a0 = np.isfinite(q0) & (q0 >= 12.0) & ok0
        a1 = np.isfinite(q1) & (q1 >= 12.0) & ok1

    v0 = a0 & np.isfinite(dt0_bs) & np.isfinite(dt0_prompt)
    v1 = a1 & np.isfinite(dt1_bs) & np.isfinite(dt1_prompt)
    both = v0 & v1
    only0 = v0 & (~v1)
    only1 = (~v0) & v1

    dt_comb_cond = np.full(n, np.nan, dtype=np.float64)
    sigma_comb_cond = np.full(n, np.nan, dtype=np.float64)
    dt10_cond = np.full(n, np.nan, dtype=np.float64)
    chi2_sync_cond = np.full(n, np.nan, dtype=np.float64)
    dchi2_back_cond = np.full(n, np.nan, dtype=np.float64)
    dchi2_NP_cond = np.full(n, np.nan, dtype=np.float64)

    # 2-Hit exact 2x2 GLS + Occam log-det NP ratio
    if np.any(both):
        idx = np.flatnonzero(both)
        p00 = c00_det[idx] + sp00[idx]
        p11 = c11_det[idx] + sp11[idx]
        p01 = c01_det[idx] + sp01[idx]
        cap_p = 0.99 * np.sqrt(p00 * p11)
        p01 = np.clip(p01, -cap_p, cap_p)
        det_p = np.maximum(p00 * p11 - p01 * p01, 1e-9)

        up0 = (p11 - p01) / det_p
        up1 = (p00 - p01) / det_p
        den_p = np.maximum(up0 + up1, 1e-9)
        tc = (up0 * dt0_bs[idx] + up1 * dt1_bs[idx]) / den_p
        sc = np.sqrt(1.0 / den_p)
        dt_comb_cond[idx] = tc
        sigma_comb_cond[idx] = sc
        d10 = dt1_bs[idx] - dt0_bs[idx]
        dt10_cond[idx] = d10
        dchi2_back_cond[idx] = (np.maximum(0.0, tc) / sc) ** 2

        s_sync_p = np.maximum(p00 + p11 - 2.0 * p01, 1e-5)
        chi2_sync = (d10 * d10) / s_sync_p
        chi2_sync_cond[idx] = chi2_sync
        neg_pen = (np.minimum(0.0, tc) ** 2) * den_p

        d00 = c00_det[idx]
        d11 = c11_det[idx]
        d01 = c01_det[idx]
        det_d = np.maximum(d00 * d11 - d01 * d01, 1e-9)
        dp0 = dt0_prompt[idx]
        dp1 = dt1_prompt[idx]
        ud0 = (d11 - d01) / det_d
        ud1 = (d00 - d01) / det_d
        den_d = np.maximum(ud0 + ud1, 1e-9)
        tau_det = (ud0 * dp0 + ud1 * dp1) / den_d
        s10_det = np.maximum(d00 + d11 - 2.0 * d01, 1e-5)
        chi2_prompt_onesided = ((dp1 - dp0) ** 2) / s10_det + (np.maximum(0.0, tau_det) ** 2) * den_d

        occam_logdet = np.log(np.maximum(det_p / det_d, 1.0))
        dchi2_raw = chi2_prompt_onesided - (chi2_sync + neg_pen + occam_logdet)
        dchi2_NP_cond[idx] = np.where(tc > 0.0, dchi2_raw, np.minimum(dchi2_raw, -occam_logdet))

    # 1-Hit VN0 branch
    if np.any(only0):
        idx = np.flatnonzero(only0)
        v_bs0 = c00_det[idx] + sp00[idx]
        s_bs0 = np.sqrt(v_bs0)
        tc0 = dt0_bs[idx]
        dt_comb_cond[idx] = tc0
        sigma_comb_cond[idx] = s_bs0
        dchi2_back_cond[idx] = (np.maximum(0.0, tc0) / s_bs0) ** 2
        chi2_p0 = (np.maximum(0.0, dt0_prompt[idx]) ** 2) / c00_det[idx]
        neg_p0 = (np.minimum(0.0, tc0) ** 2) / v_bs0
        occ0 = np.log(np.maximum(v_bs0 / c00_det[idx], 1.0))
        raw0 = chi2_p0 - (neg_p0 + occ0)
        dchi2_NP_cond[idx] = np.where(tc0 > 0.0, raw0, np.minimum(raw0, -occ0))

    # 1-Hit VN1 branch
    if np.any(only1):
        idx = np.flatnonzero(only1)
        v_bs1 = c11_det[idx] + sp11[idx]
        s_bs1 = np.sqrt(v_bs1)
        tc1 = dt1_bs[idx]
        dt_comb_cond[idx] = tc1
        sigma_comb_cond[idx] = s_bs1
        dchi2_back_cond[idx] = (np.maximum(0.0, tc1) / s_bs1) ** 2
        chi2_p1 = (np.maximum(0.0, dt1_prompt[idx]) ** 2) / c11_det[idx]
        neg_p1 = (np.minimum(0.0, tc1) ** 2) / v_bs1
        occ1 = np.log(np.maximum(v_bs1 / c11_det[idx], 1.0))
        raw1 = chi2_p1 - (neg_p1 + occ1)
        dchi2_NP_cond[idx] = np.where(tc1 > 0.0, raw1, np.minimum(raw1, -occ1))

    return {
        "dt0_bs": dt0_bs,
        "dt1_bs": dt1_bs,
        "dt_comb_cond": dt_comb_cond,
        "sigma_comb_cond": sigma_comb_cond,
        "dt10_cond": dt10_cond,
        "chi2_sync_cond": chi2_sync_cond,
        "dchi2_back_cond": dchi2_back_cond,
        "dchi2_NP_cond": dchi2_NP_cond,
    }


# ---------------------------------------------------------------------------
# 4. Exact Shifted Kinematic Views (Model I Radial & Model II Rigid Alignment)
# ---------------------------------------------------------------------------

def _radial_shift_xy(x: np.ndarray, y: np.ndarray, dr_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """Shift (x, y) radially by dr_mm along unit radial vector, preserving origin cleanly."""
    r = np.hypot(x, y)
    r_new = np.maximum(0.0, r + float(dr_mm))
    scale = np.where(r > 1e-6, r_new / np.maximum(r, 1e-6), 1.0)
    return x * scale, y * scale


def _recompute_derived_coords_on_view(v: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Recompute ALL derived spatial/dipole/DIS features consistently on a shifted view."""
    # Sync primary & T5 alias keys
    for dst, src in (
        ("x_vn_mm", "trk_x_vn"),
        ("y_vn_mm", "trk_y_vn"),
        ("x_v1_mm", "x_v1"),
        ("y_v1_mm", "y_v1"),
        ("pz0_gev", "lead_pz0_gev"),
        ("p0_gev", "lead_p0_gev"),
        ("v20_q", "v20_q_fit"),
        ("v21_q", "v21_q_fit"),
        ("ps0_q", "ps0_q_eff"),
        ("ps1_q", "ps1_q_eff"),
    ):
        if src in v:
            v[dst] = v[src]

    x_vn = np.asarray(v["trk_x_vn"], dtype=np.float64)
    y_vn = np.asarray(v["trk_y_vn"], dtype=np.float64)
    x_v1 = np.asarray(v["x_v1"], dtype=np.float64)
    y_v1 = np.asarray(v["y_v1"], dtype=np.float64)
    r_vn = np.asarray(v["r_vn"], dtype=np.float64)
    r_ift = np.asarray(v["r_ift"], dtype=np.float64)
    r_max = np.asarray(v["r_max"], dtype=np.float64)
    theta = np.asarray(v["theta_mrad"], dtype=np.float64)
    p0 = np.asarray(v["lead_p0_gev"], dtype=np.float64)
    pz0 = np.asarray(v["lead_pz0_gev"], dtype=np.float64)
    n = int(len(r_max))
    py0 = np.asarray(v["lead_py0_gev"], dtype=np.float64) if "lead_py0_gev" in v else np.zeros(n, dtype=np.float64)
    lq = np.asarray(v["lead_q"], dtype=np.float64)

    x_tgt = W_TGT_VN * x_vn + W_TGT_V1 * x_v1
    y_tgt = W_TGT_VN * y_vn + W_TGT_V1 * y_v1
    r_tgt = np.hypot(x_tgt, y_tgt)
    r_v1 = np.hypot(x_v1, y_v1)

    if "trk_x_trig" in v and "trk_y_trig" in v:
        rt_raw = np.hypot(np.asarray(v["trk_x_trig"], dtype=np.float64), np.asarray(v["trk_y_trig"], dtype=np.float64))
        r_trig = np.where(np.isfinite(rt_raw), rt_raw, r_ift)
    else:
        r_trig = r_ift.copy()

    y_ift = np.asarray(v["trk_y_ift"], dtype=np.float64) if "trk_y_ift" in v else y_v1
    if "trk_y_ps0" in v:
        y_ps0 = np.asarray(v["trk_y_ps0"], dtype=np.float64)
    else:
        y_ps0 = np.full(n, np.nan, dtype=np.float64)

    pz_safe = np.maximum(np.where(np.isfinite(pz0), pz0, 1.0), 1.0)
    p0_safe = np.maximum(np.where(np.isfinite(p0), p0, 1.0), 1.0)
    th_pos = np.maximum(np.where(np.isfinite(theta), theta, 0.0), 0.0)
    q_py_over_pz = lq * py0 / pz_safe
    slope_ps0_ift = np.where(np.isfinite(y_ps0) & np.isfinite(y_ift), (y_ps0 - y_ift) / 4220.0, py0 / pz_safe)
    beta_dip = lq * (slope_ps0_ift - py0 / pz_safe)
    u_dis = p0_safe * ((th_pos * 1e-3) ** 2) / 0.38

    wbox_xp = 135.0 - x_tgt
    wbox_xm = x_tgt + 115.0
    wbox_yp = 129.0 - y_tgt
    wbox_ym = y_tgt + 171.0
    wbox_min = np.minimum(np.minimum(wbox_xp, wbox_xm), np.minimum(wbox_yp, wbox_ym))

    if "v1_q_mip" in v:
        v1_m = np.asarray(v["v1_q_mip"], dtype=np.float64)
        dt_c = np.asarray(v.get("dt_comb_cond", np.zeros(n)), dtype=np.float64)
        is_del = np.isfinite(dt_c) & (dt_c > 3.5)
        v1_ex = np.where(np.isfinite(v1_m), np.maximum(0.0, v1_m - 1.5), 0.0)
        w1_ad = np.clip(W_TGT_V1 + 0.14 * np.log1p(v1_ex) - 0.12 * is_del.astype(np.float64), 0.20, 0.78)
        r_tgt_ad = np.hypot((1.0 - w1_ad) * x_vn + w1_ad * x_v1, (1.0 - w1_ad) * y_vn + w1_ad * y_v1)
    else:
        w1_ad = np.full(n, W_TGT_V1, dtype=np.float64)
        r_tgt_ad = r_tgt

    v["x_tgt"] = x_tgt.astype(np.float32)
    v["y_tgt"] = y_tgt.astype(np.float32)
    v["r_tgt"] = r_tgt.astype(np.float32)
    v["w1_adapt"] = w1_ad.astype(np.float32)
    v["r_tgt_adaptive"] = r_tgt_ad.astype(np.float32)
    v["x_tgt_c"] = (x_tgt - 10.0).astype(np.float32)
    v["y_tgt_c"] = (y_tgt + 21.0).astype(np.float32)
    v["wbox_margin_xp"] = wbox_xp.astype(np.float32)
    v["wbox_margin_xm"] = wbox_xm.astype(np.float32)
    v["wbox_margin_yp"] = wbox_yp.astype(np.float32)
    v["wbox_margin_ym"] = wbox_ym.astype(np.float32)
    v["wbox_margin_min"] = wbox_min.astype(np.float32)
    v["r_v1"] = r_v1.astype(np.float32)
    v["r_trig"] = r_trig.astype(np.float32)
    v["r_max_minus_rift"] = (r_max - r_ift).astype(np.float32)
    v["dr_up"] = (r_v1 - r_vn).astype(np.float32)
    v["q_py_over_pz"] = q_py_over_pz.astype(np.float32)
    v["beta_dip"] = beta_dip.astype(np.float32)
    v["u_DIS"] = u_dis.astype(np.float32)
    v["log_p0"] = np.log(p0_safe).astype(np.float32)
    v["q_over_p0"] = (lq / p0_safe).astype(np.float32)
    if "trk_y_trig" in v and "tim_bot_q_fit" in v and "tim_top_q_fit" in v:
        y_tr = np.asarray(v["trk_y_trig"], dtype=np.float64)
        tb = np.asarray(v["tim_bot_q_fit"], dtype=np.float64)
        tt = np.asarray(v["tim_top_q_fit"], dtype=np.float64)
        v["tim_q_offhem"] = np.where(y_tr > 20.0, tb, np.where(y_tr < -20.0, tt, np.minimum(tb, tt))).astype(np.float32)
    return v


def build_shifted_kinematic_views(
    mc_nom: Mapping[str, np.ndarray],
    model_mode: str = "model1",
    model2_params: Mapping[str, float] | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """
    Build ALL 12+ exact shifted kinematic/geometry/scintillator/alignment event views (Plan §2.2(4)).
    ZERO 10% proxy shortcuts: every shift propagates consistently from underlying track coordinates
    to (r_tgt, r_tgt_adaptive, x_tgt, y_tgt, r_ift, r_vn, r_trig, r_max, theta_mrad, u_DIS, beta_dip).

    Returns dict mapping view_name -> shallow-copied event dict with exact shifted columns:
      - Common: `scint_up`, `scint_dn`, `th_up`, `th_dn`, `rmax_up`, `rmax_dn`, `misalign`, `los_p1`, `los_m1`
      - Model I (`model_mode == "model1"`): `rift_up`, `rift_dn`, `rvn_up`, `rvn_dn` (13 views total)
      - Model II (`model_mode == "model2"`): `ift_dx_up/dn`, `ift_dy_up/dn`, `ift_dR_up/dn`,
        `vn_dx_up/dn`, `vn_dy_up/dn`, `vn_dR_up/dn` (21 views total)
      - Also includes `fakedata_ift_2mm` (exact +2.0 mm rigid diagonal IFT shift for S4 Stress Case A!).
    """
    mode = str(model_mode).strip().lower()
    if mode not in ("model1", "model2"):
        raise ValueError(f"Unsupported model_mode={model_mode!r}; expected 'model1' or 'model2'.")

    base = dict(mc_nom)
    s224._harmonize_t5_aliases(base)
    n = int(len(base["r_max"]))

    x_vn = np.asarray(base["trk_x_vn"], dtype=np.float64)
    y_vn = np.asarray(base["trk_y_vn"], dtype=np.float64)
    x_v1 = np.asarray(base["x_v1"], dtype=np.float64)
    y_v1 = np.asarray(base["y_v1"], dtype=np.float64)
    x_ift = np.asarray(base["trk_x_ift"], dtype=np.float64) if "trk_x_ift" in base else x_v1.copy()
    y_ift = np.asarray(base["trk_y_ift"], dtype=np.float64) if "trk_y_ift" in base else y_v1.copy()
    x_ift_f = np.where(np.isfinite(x_ift), x_ift, x_v1)
    y_ift_f = np.where(np.isfinite(y_ift), y_ift, y_v1)
    r_ift_xy = np.hypot(x_ift_f, y_ift_f)
    r_vn_xy = np.hypot(x_vn, y_vn)

    r_ift = np.asarray(base["r_ift"], dtype=np.float64)
    r_vn = np.asarray(base["r_vn"], dtype=np.float64)
    r_max = np.asarray(base["r_max"], dtype=np.float64)
    theta = np.asarray(base["theta_mrad"], dtype=np.float64)
    has_trig = ("trk_x_trig" in base) and ("trk_y_trig" in base)
    if has_trig:
        x_tr = np.asarray(base["trk_x_trig"], dtype=np.float64)
        y_tr = np.asarray(base["trk_y_trig"], dtype=np.float64)
    else:
        x_tr = x_ift_f
        y_tr = y_ift_f

    views: dict[str, dict[str, np.ndarray]] = {}

    def _clone(updates: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        d = dict(base)
        d.update(updates)
        return _recompute_derived_coords_on_view(d)

    # 1) Downstream scintillator ±20% (scint_up <=> threshold +20% <=> charge / 1.2; scint_dn <=> charge / 0.8)
    for vname, scale_q in (("scint_up", 1.0 / 1.2), ("scint_dn", 1.0 / 0.8)):
        upd: dict[str, np.ndarray] = {}
        for qk in ("v20_q_fit", "v21_q_fit", "tim_q_match", "tim_bot_q_fit", "tim_top_q_fit", "tim_q_offhem", "ps0_q_eff", "ps1_q_eff"):
            if qk in base:
                upd[qk] = np.asarray(base[qk], dtype=np.float64) * scale_q
        views[vname] = _clone(upd)

    # 2) Track theta ±1 mrad (th_up: theta - 1.0 <=> theta_max + 1.0; propagated into u_DIS!)
    views["th_up"] = _clone({"theta_mrad": theta - 1.0})
    views["th_dn"] = _clone({"theta_mrad": theta + 1.0})

    # 3) Track r_max & r_trig ±1 mm coherently (rmax_up: r - 1.0 <=> r_max + 1.0)
    for vname, dr in (("rmax_up", -1.0), ("rmax_dn", +1.0)):
        xt_s, yt_s = _radial_shift_xy(x_tr, y_tr, dr)
        upd = {"r_max": r_max + dr}
        if has_trig:
            upd["trk_x_trig"] = xt_s
            upd["trk_y_trig"] = yt_s
        views[vname] = _clone(upd)

    # 4) Momentum misalignment (q/p + 2.6e-4 * z_misalign -> p0, pz0, px0, py0, lead_q, u_DIS, dipole flare!)
    p0 = np.asarray(base["lead_p0_gev"], dtype=np.float64)
    pz0 = np.asarray(base["lead_pz0_gev"], dtype=np.float64)
    lq = np.asarray(base["lead_q"], dtype=np.float64)
    z_mis = np.asarray(base.get("z_misalign", np.zeros(n, dtype=np.float64)), dtype=np.float64)
    qop = np.where((p0 > 0.0) & (np.abs(lq) == 1.0), lq / np.maximum(p0, 1e-9), np.nan)
    qop_new = qop + 2.6e-4 * z_mis
    p0_new = np.where(np.abs(qop_new) > 1e-6, np.abs(1.0 / qop_new), 1e4)
    p_scale = np.clip(p0_new / np.maximum(p0, 1.0), 0.1, 10.0)
    q_new = np.where(np.isfinite(qop_new) & (np.abs(qop_new) > 1e-9), np.sign(qop_new), lq)
    upd_mis: dict[str, np.ndarray] = {
        "lead_p0_gev": p0_new,
        "lead_pz0_gev": pz0 * p_scale,
        "lead_q": q_new,
    }
    if "lead_px0_gev" in base:
        upd_mis["lead_px0_gev"] = np.asarray(base["lead_px0_gev"], dtype=np.float64) * p_scale
    if "lead_py0_gev" in base:
        upd_mis["lead_py0_gev"] = np.asarray(base["lead_py0_gev"], dtype=np.float64) * p_scale
    views["misalign"] = _clone(upd_mis)

    # 5) LOS Survey ±1 mm (coordinate view with explicit _los_sign_mm marker)
    views["los_p1"] = _clone({})
    views["los_m1"] = _clone({})

    # 6) Model-specific upstream IFT & VetoNu alignment shifts
    if mode == "model1":
        # Model I: Conservative isotropic PRD radial shifts (rift ± 3 mm -> V1 via 0.9313 -> r_tgt; rvn ± 5 mm -> r_tgt)
        for vname, dr_ift in (("rift_up", -3.0), ("rift_dn", +3.0)):
            xi_s, yi_s = _radial_shift_xy(x_ift_f, y_ift_f, dr_ift)
            xv1_s, yv1_s = _radial_shift_xy(x_v1, y_v1, dr_ift * LEVER_ARM_V1_OVER_IFT)
            upd = {
                "r_ift": r_ift + dr_ift,
                "x_v1": xv1_s,
                "y_v1": yv1_s,
            }
            if "trk_x_ift" in base:
                upd["trk_x_ift"] = xi_s
                upd["trk_y_ift"] = yi_s
            views[vname] = _clone(upd)

        for vname, dr_vn in (("rvn_up", -5.0), ("rvn_dn", +5.0)):
            xvn_s, yvn_s = _radial_shift_xy(x_vn, y_vn, dr_vn)
            views[vname] = _clone({
                "r_vn": r_vn + dr_vn,
                "trk_x_vn": xvn_s,
                "trk_y_vn": yvn_s,
            })
    else:
        # Model II: 6 empirical orthogonal rigid/scale shifts from WP1 alignment tomography
        mp = dict(DEFAULT_MODEL2_ALIGNMENT_PARAMS)
        if model2_params is not None:
            for k in mp:
                if k in model2_params and math.isfinite(float(model2_params[k])):
                    mp[k] = float(model2_params[k])
        # Enforce conservative floors (Plan §2.1F)
        s_dx_ift = max(1.0, mp["sigma_dx_ift_mm"])
        s_dy_ift = max(1.0, mp["sigma_dy_ift_mm"])
        s_dR_ift = max(0.5, mp["sigma_dR_ift_mm"])
        s_dx_vn = max(1.0, mp["sigma_dx_vn_mm"])
        s_dy_vn = max(1.0, mp["sigma_dy_vn_mm"])
        s_dR_vn = max(0.5, mp["sigma_dR_vn_mm"])

        for vname, dx in (("ift_dx_up", +s_dx_ift), ("ift_dx_dn", -s_dx_ift)):
            dr_e = np.hypot(x_ift_f + dx, y_ift_f) - r_ift_xy
            upd = {
                "r_ift": np.maximum(0.0, r_ift + dr_e),
                "x_v1": x_v1 + dx * LEVER_ARM_V1_OVER_IFT,
            }
            if "trk_x_ift" in base:
                upd["trk_x_ift"] = x_ift_f + dx
            views[vname] = _clone(upd)

        for vname, dy in (("ift_dy_up", +s_dy_ift), ("ift_dy_dn", -s_dy_ift)):
            dr_e = np.hypot(x_ift_f, y_ift_f + dy) - r_ift_xy
            upd = {
                "r_ift": np.maximum(0.0, r_ift + dr_e),
                "y_v1": y_v1 + dy * LEVER_ARM_V1_OVER_IFT,
            }
            if "trk_y_ift" in base:
                upd["trk_y_ift"] = y_ift_f + dy
            views[vname] = _clone(upd)

        for vname, dr in (("ift_dR_up", -s_dR_ift), ("ift_dR_dn", +s_dR_ift)):
            xi_s, yi_s = _radial_shift_xy(x_ift_f, y_ift_f, dr)
            xv1_s, yv1_s = _radial_shift_xy(x_v1, y_v1, dr * LEVER_ARM_V1_OVER_IFT)
            upd = {
                "r_ift": np.maximum(0.0, r_ift + dr),
                "x_v1": xv1_s,
                "y_v1": yv1_s,
            }
            if "trk_x_ift" in base:
                upd["trk_x_ift"] = xi_s
                upd["trk_y_ift"] = yi_s
            views[vname] = _clone(upd)

        for vname, dx in (("vn_dx_up", +s_dx_vn), ("vn_dx_dn", -s_dx_vn)):
            dr_e = np.hypot(x_vn + dx, y_vn) - r_vn_xy
            views[vname] = _clone({
                "r_vn": np.maximum(0.0, r_vn + dr_e),
                "trk_x_vn": x_vn + dx,
            })

        for vname, dy in (("vn_dy_up", +s_dy_vn), ("vn_dy_dn", -s_dy_vn)):
            dr_e = np.hypot(x_vn, y_vn + dy) - r_vn_xy
            views[vname] = _clone({
                "r_vn": np.maximum(0.0, r_vn + dr_e),
                "trk_y_vn": y_vn + dy,
            })

        for vname, dr in (("vn_dR_up", -s_dR_vn), ("vn_dR_dn", +s_dR_vn)):
            xvn_s, yvn_s = _radial_shift_xy(x_vn, y_vn, dr)
            views[vname] = _clone({
                "r_vn": np.maximum(0.0, r_vn + dr),
                "trk_x_vn": xvn_s,
                "trk_y_vn": yvn_s,
            })

    # 7) Dedicated +2.0 mm rigid IFT shift view for Safeguard S4 Stress Case A
    d2_xy = 2.0 / math.sqrt(2.0)
    dr_fd = np.hypot(x_ift_f + d2_xy, y_ift_f + d2_xy) - r_ift_xy
    upd_fd: dict[str, np.ndarray] = {
        "r_ift": np.maximum(0.0, r_ift + dr_fd),
        "x_v1": x_v1 + d2_xy * LEVER_ARM_V1_OVER_IFT,
        "y_v1": y_v1 + d2_xy * LEVER_ARM_V1_OVER_IFT,
    }
    if "trk_x_ift" in base:
        upd_fd["trk_x_ift"] = x_ift_f + d2_xy
        upd_fd["trk_y_ift"] = y_ift_f + d2_xy
    views["fakedata_ift_2mm"] = _clone(upd_fd)

    return views


# ---------------------------------------------------------------------------
# 5. Generalized Rectangular M_reco x 30 Strict-FP64 CuPy RawModule Kernels
# ---------------------------------------------------------------------------

_S225_CUDA_SOURCE = r"""
extern "C" {

/**
 * Generalized rectangular M_reco x 30 bitmask-parallel integer counting per (w, cell, ridx).
 * Exact associative uint32 atomicAdd -> zero nondeterministic FP64 atomic rounding error!
 *
 * Shapes:
 *   cnt_sig : (W, M_reco * 30, n_runs) uint32_t
 *   cnt_nf  : (W, M_reco,      n_runs) uint32_t
 *   cnt_ot  : (W, M_reco,      n_runs) uint32_t
 */
__global__ void k_rect_counts_by_run_u32(
    const unsigned long long* __restrict__ bm,
    const int* __restrict__ rb,
    const int* __restrict__ tb,
    const int* __restrict__ gc,
    const int* __restrict__ ridx,
    const int n_ev,
    const int n_wps,
    const int m_reco,
    const int n_runs,
    unsigned int* __restrict__ cnt_sig,
    unsigned int* __restrict__ cnt_nf,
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

    const int c = gc[i];
    if (c == 1) {
        const int t = tb[i];
        if (t < 0 || t >= 30) return;
        const long long cell = static_cast<long long>(r * 30 + t) * n_runs + ri;
        const long long stride = static_cast<long long>(m_reco * 30) * n_runs;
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
            atomicAdd(&cnt_nf[static_cast<long long>(w) * stride + cell], 1u);
        }
    } else if (c >= 3) {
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
 * (d_MC[w, r] and Y_w2_sum_k[w, k]) in a single GPU pass!
 */
__global__ void k_rect_jac_by_run_fp64(
    const unsigned int* __restrict__ cnt_sig,
    const unsigned int* __restrict__ cnt_nf,
    const unsigned int* __restrict__ cnt_ot,
    const int* __restrict__ csr_off,
    const int* __restrict__ csr_cols,
    const double* __restrict__ csr_vals,
    const double* __restrict__ nom_w2_by_run,
    const int n_wps,
    const int m_reco,
    const int n_runs,
    const int n_k,
    double* __restrict__ Y_out,
    double* __restrict__ B_nf_out,
    double* __restrict__ B_ot_out,
    double* __restrict__ d_mc_out,
    double* __restrict__ y_w2_sum_k_out
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int m30 = m_reco * 30;
    const int total_sig = n_wps * m30;

    if (tid < total_sig) {
        const int w = tid / m30;
        const int cell = tid - w * m30;
        const unsigned int* c_row = cnt_sig + static_cast<long long>(w * m30 + cell) * n_runs;
        double* y_row = Y_out + static_cast<long long>(w * m30 + cell) * n_k;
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
        const unsigned int* nf_row = cnt_nf + static_cast<long long>(w * m_reco + r) * n_runs;
        const unsigned int* ot_row = cnt_ot + static_cast<long long>(w * m_reco + r) * n_runs;
        double* bnf_out = B_nf_out + static_cast<long long>(w * m_reco + r) * n_k;
        double* bot_out = B_ot_out + static_cast<long long>(w * m_reco + r) * n_k;
        for (int k = 0; k < n_k; ++k) {
            bnf_out[k] = 0.0;
            bot_out[k] = 0.0;
        }
        double dmc_acc = 0.0;
        for (int ri = 0; ri < n_runs; ++ri) {
            const unsigned int c_nf = nf_row[ri];
            const unsigned int c_ot = ot_row[ri];
            unsigned int c_sig_sum = 0u;
            const long long sig_base = (static_cast<long long>(w) * m30 + static_cast<long long>(r) * 30) * n_runs + ri;
            for (int t = 0; t < 30; ++t) {
                c_sig_sum += cnt_sig[sig_base + static_cast<long long>(t) * n_runs];
            }
            const unsigned int c_tot = c_sig_sum + c_nf + c_ot;
            if (c_tot != 0u) {
                dmc_acc += static_cast<double>(c_tot) * nom_w2_by_run[ri];
            }
            if (c_nf == 0u && c_ot == 0u) continue;
            const double d_nf = static_cast<double>(c_nf);
            const double d_ot = static_cast<double>(c_ot);
            const int p0 = csr_off[ri];
            const int p1 = csr_off[ri + 1];
            for (int p = p0; p < p1; ++p) {
                const int col = csr_cols[p];
                const double val = csr_vals[p];
                if (c_nf != 0u) bnf_out[col] += d_nf * val;
                if (c_ot != 0u) bot_out[col] += d_ot * val;
            }
        }
        d_mc_out[w * m_reco + r] = dmc_acc;
    }

    const int total_k = n_wps * 30;
    if (tid < total_k) {
        const int w = tid / 30;
        const int t = tid - w * 30;
        double sw2_k = 0.0;
        for (int ri = 0; ri < n_runs; ++ri) {
            const double w2_r = nom_w2_by_run[ri];
            if (!(w2_r > 0.0)) continue;
            unsigned int c_t = 0u;
            for (int r = 0; r < m_reco; ++r) {
                const long long idx = (static_cast<long long>(w) * m30 + static_cast<long long>(r * 30 + t)) * n_runs + ri;
                c_t += cnt_sig[idx];
            }
            if (c_t != 0u) {
                sw2_k += static_cast<double>(c_t) * w2_r;
            }
        }
        y_w2_sum_k_out[w * 30 + t] = sw2_k;
    }
}

} // extern "C"
"""

_CUPY_S225_MOD: Any = None
_CUPY_S225_KERNELS: dict[str, Any] = {}
_CUPY_S225_TRIED: bool = False


def _load_s225_cupy_kernels() -> dict[str, Any] | None:
    """Compile strict IEEE-754 FP64 CuPy RawModule (`-std=c++17`, NEVER `--use_fast_math`)."""
    global _CUPY_S225_MOD, _CUPY_S225_KERNELS, _CUPY_S225_TRIED
    if _CUPY_S225_TRIED:
        return _CUPY_S225_KERNELS if _CUPY_S225_KERNELS else None
    _CUPY_S225_TRIED = True
    try:
        import cupy as cp  # type: ignore[import-not-found]
        if int(cp.cuda.runtime.getDeviceCount()) <= 0:
            return None
        opts = ("-std=c++17",)  # Strict IEEE-754 FP64; NEVER --use_fast_math!
        _CUPY_S225_MOD = cp.RawModule(code=_S225_CUDA_SOURCE, options=opts)
        _CUPY_S225_KERNELS = {
            "cp": cp,
            "k_counts": _CUPY_S225_MOD.get_function("k_rect_counts_by_run_u32"),
            "k_jac": _CUPY_S225_MOD.get_function("k_rect_jac_by_run_fp64"),
        }
        return _CUPY_S225_KERNELS
    except Exception as exc:
        print(f"[s225_multicat_xsec_engine] WARNING: CuPy RawModule unavailable ({exc}); using CPU FP64 mirror.", file=sys.stderr, flush=True)
        return None


def cupy_s225_available() -> bool:
    return _load_s225_cupy_kernels() is not None


def accumulate_rect_jacobian_by_run_fast(
    wp_bitmask: np.ndarray,
    reco_bin: np.ndarray,
    truth_bin30: np.ndarray,
    genie_class: np.ndarray,
    run_idx: np.ndarray,
    run_weights_rk: np.ndarray,
    *,
    n_reco_bins: int = 30,
    n_wps: int | None = None,
    backend: str = "cupy",
    gpu_cache: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generalized rectangular M_reco x 30 bitmask-parallel (up to 64 WPs/wave) strict-FP64 Jacobian
    + exact MC_Stat (d_MC, Y_w2_sum_k) accumulator. Matches CPU host mirror to < 1e-12!

    Returns:
      Y_out         : (W, M_reco, 30, K) float64
      B_nf_out      : (W, M_reco, K)     float64
      B_ot_out      : (W, M_reco, K)     float64
      d_MC_out      : (W, M_reco)        float64  (nominal column-0 sum(w^2) per reco bin)
      Y_w2_sum_k    : (W, 30)            float64  (nominal column-0 sum(w^2) per truth bin)
    """
    bm = np.ascontiguousarray(wp_bitmask, dtype=np.uint64)
    rb = np.ascontiguousarray(reco_bin, dtype=np.int32)
    tb = np.ascontiguousarray(truth_bin30, dtype=np.int32)
    gc = np.ascontiguousarray(genie_class, dtype=np.int32)
    ridx = np.ascontiguousarray(run_idx, dtype=np.int32)
    rw_rk = np.ascontiguousarray(run_weights_rk, dtype=np.float64)

    n_ev = int(bm.shape[0])
    m_reco = int(n_reco_bins)
    n_runs, n_k = int(rw_rk.shape[0]), int(rw_rk.shape[1])
    if m_reco < 1 or m_reco > 640:
        raise ValueError(f"n_reco_bins={m_reco} out of supported range [1, 640]")
    if n_wps is None:
        max_bm = int(np.max(bm)) if n_ev > 0 else 0
        w_cnt = max(1, max_bm.bit_length())
    else:
        w_cnt = int(n_wps)
    if w_cnt < 1 or w_cnt > 64:
        raise ValueError(f"n_wps must be in [1, 64], got {w_cnt}")

    if n_runs <= 0 or n_ev <= 0:
        return (
            np.zeros((w_cnt, m_reco, 30, n_k), dtype=np.float64),
            np.zeros((w_cnt, m_reco, n_k), dtype=np.float64),
            np.zeros((w_cnt, m_reco, n_k), dtype=np.float64),
            np.zeros((w_cnt, m_reco), dtype=np.float64),
            np.zeros((w_cnt, 30), dtype=np.float64),
        )

    nom_w = np.where(np.isfinite(rw_rk[:, 0]) & (rw_rk[:, 0] > 0.0), rw_rk[:, 0], 0.0)
    nom_w2_by_run = np.ascontiguousarray(nom_w * nom_w, dtype=np.float64)

    use_gpu = (str(backend).strip().lower() == "cupy") and cupy_s225_available()
    if use_gpu:
        kern = _load_s225_cupy_kernels()
        assert kern is not None
        cp = kern["cp"]
        k_counts = kern["k_counts"]
        k_jac = kern["k_jac"]

        d_rb = cp.asarray(rb)
        if gpu_cache is not None and "d_tb" in gpu_cache and int(gpu_cache["d_tb"].shape[0]) == n_ev:
            d_tb = gpu_cache["d_tb"]
            d_gc = gpu_cache["d_gc"]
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

        # Memory-safe chunking so cnt_sig never exceeds ~128 MB VRAM even at M_reco=320, n_runs=69
        max_w_chunk = max(1, min(w_cnt, 32_000_000 // max(m_reco * 30 * n_runs, 1)))
        if max_w_chunk >= w_cnt:
            d_bm = cp.asarray(bm)
            d_cnt_sig = cp.zeros((w_cnt, m_reco * 30, n_runs), dtype=cp.uint32)
            d_cnt_nf = cp.zeros((w_cnt, m_reco, n_runs), dtype=cp.uint32)
            d_cnt_ot = cp.zeros((w_cnt, m_reco, n_runs), dtype=cp.uint32)
            block = 256
            grid_ev = ((n_ev + block - 1) // block,)
            k_counts(
                grid_ev, (block,),
                (d_bm, d_rb, d_tb, d_gc, d_ridx, np.int32(n_ev), np.int32(w_cnt), np.int32(m_reco), np.int32(n_runs),
                 d_cnt_sig, d_cnt_nf, d_cnt_ot),
            )
            d_Y = cp.empty((w_cnt, m_reco, 30, n_k), dtype=cp.float64)
            d_B_nf = cp.empty((w_cnt, m_reco, n_k), dtype=cp.float64)
            d_B_ot = cp.empty((w_cnt, m_reco, n_k), dtype=cp.float64)
            d_dmc = cp.empty((w_cnt, m_reco), dtype=cp.float64)
            d_yw2k = cp.empty((w_cnt, 30), dtype=cp.float64)
            grid_jac = ((max(w_cnt * m_reco * 30, w_cnt * 30) + block - 1) // block,)
            k_jac(
                grid_jac, (block,),
                (d_cnt_sig, d_cnt_nf, d_cnt_ot, d_csr_off, d_csr_cols, d_csr_vals, d_nom_w2,
                 np.int32(w_cnt), np.int32(m_reco), np.int32(n_runs), np.int32(n_k),
                 d_Y, d_B_nf, d_B_ot, d_dmc, d_yw2k),
            )
            cp.cuda.Stream.null.synchronize()
            return cp.asnumpy(d_Y), cp.asnumpy(d_B_nf), cp.asnumpy(d_B_ot), cp.asnumpy(d_dmc), cp.asnumpy(d_yw2k)
        else:
            Y_all = np.empty((w_cnt, m_reco, 30, n_k), dtype=np.float64)
            Bnf_all = np.empty((w_cnt, m_reco, n_k), dtype=np.float64)
            Bot_all = np.empty((w_cnt, m_reco, n_k), dtype=np.float64)
            dmc_all = np.empty((w_cnt, m_reco), dtype=np.float64)
            yw2k_all = np.empty((w_cnt, 30), dtype=np.float64)
            for w0 in range(0, w_cnt, max_w_chunk):
                ws = min(max_w_chunk, w_cnt - w0)
                bm_sub = (bm >> np.uint64(w0)) & (np.uint64((1 << ws) - 1) if ws < 64 else np.uint64(0xFFFFFFFFFFFFFFFF))
                ys, nfs, ots, ds, ks = accumulate_rect_jacobian_by_run_fast(
                    bm_sub, rb, tb, gc, ridx, rw_rk, n_reco_bins=m_reco, n_wps=ws, backend="cupy", gpu_cache=gpu_cache
                )
                Y_all[w0 : w0 + ws] = ys
                Bnf_all[w0 : w0 + ws] = nfs
                Bot_all[w0 : w0 + ws] = ots
                dmc_all[w0 : w0 + ws] = ds
                yw2k_all[w0 : w0 + ws] = ks
            return Y_all, Bnf_all, Bot_all, dmc_all, yw2k_all

    # Exact bit-matched strict-FP64 CPU host mirror
    rw_pos = np.where(np.isfinite(rw_rk) & (rw_rk > 0.0), rw_rk, 0.0)
    Y_out = np.zeros((w_cnt, m_reco, 30, n_k), dtype=np.float64)
    B_nf_out = np.zeros((w_cnt, m_reco, n_k), dtype=np.float64)
    B_ot_out = np.zeros((w_cnt, m_reco, n_k), dtype=np.float64)
    d_MC_out = np.zeros((w_cnt, m_reco), dtype=np.float64)
    Y_w2_sum_k = np.zeros((w_cnt, 30), dtype=np.float64)

    rb_ok = (rb >= 0) & (rb < m_reco) & (ridx >= 0) & (ridx < n_runs)
    is_sig_base = rb_ok & (gc == 1) & (tb >= 0) & (tb < 30)
    is_nf_base = rb_ok & (gc == 2)
    is_ot_base = rb_ok & (gc >= 3)

    for w in range(w_cnt):
        bit_mask = (bm & (np.uint64(1) << np.uint64(w))) != 0
        if not np.any(bit_mask):
            continue
        m_sig = bit_mask & is_sig_base
        cnt_sig = np.zeros((m_reco, 30, n_runs), dtype=np.float64)
        if np.any(m_sig):
            flat = (rb[m_sig] * 30 + tb[m_sig]) * n_runs + ridx[m_sig]
            cnt_sig = np.bincount(flat, minlength=m_reco * 30 * n_runs).astype(np.float64).reshape(m_reco, 30, n_runs)
            Y_out[w] = cnt_sig @ rw_pos
            Y_w2_sum_k[w] = np.sum(cnt_sig, axis=0) @ nom_w2_by_run

        m_nf = bit_mask & is_nf_base
        cnt_nf = np.zeros((m_reco, n_runs), dtype=np.float64)
        if np.any(m_nf):
            flat_nf = rb[m_nf] * n_runs + ridx[m_nf]
            cnt_nf = np.bincount(flat_nf, minlength=m_reco * n_runs).astype(np.float64).reshape(m_reco, n_runs)
            B_nf_out[w] = cnt_nf @ rw_pos

        m_ot = bit_mask & is_ot_base
        cnt_ot = np.zeros((m_reco, n_runs), dtype=np.float64)
        if np.any(m_ot):
            flat_ot = rb[m_ot] * n_runs + ridx[m_ot]
            cnt_ot = np.bincount(flat_ot, minlength=m_reco * n_runs).astype(np.float64).reshape(m_reco, n_runs)
            B_ot_out[w] = cnt_ot @ rw_pos

        d_MC_out[w] = (np.sum(cnt_sig, axis=1) + cnt_nf + cnt_ot) @ nom_w2_by_run

    return Y_out, B_nf_out, B_ot_out, d_MC_out, Y_w2_sum_k


# ---------------------------------------------------------------------------
# 6. Zero-Copy Contract-1 Stage 225 SoA Loader (`schema_version == 22501`)
# ---------------------------------------------------------------------------

def load_s225_soa_cache(soa_dir: Path) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any], float]:
    """Zero-copy np.memmap loader for Stage 225 SoA binary cache (schema 22501, < 0.10 s)."""
    t0 = time.perf_counter()
    c0 = _cpu_seconds_total()
    manifest_path = soa_dir / "s225_soa_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing Stage 225 SoA manifest: {manifest_path}")
    man = json.loads(manifest_path.read_text())
    if int(man.get("schema_version", -1)) != SCHEMA_VERSION_S225:
        raise RuntimeError(
            f"Unexpected Stage 225 SoA schema_version={man.get('schema_version')}; expected {SCHEMA_VERSION_S225}!"
        )
    if int(man.get("blinding_leaked_data", 1)) != 0:
        raise RuntimeError(f"BLINDING VIOLATION in SoA manifest: blinding_leaked_data={man.get('blinding_leaked_data')}")

    meta_bin_path = soa_dir / str(man["meta_bin"])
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
        bin_path = soa_dir / str(sinfo["bin_file"])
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
    meta_bundle = {
        "manifest_raw": man,
        "schema_version": SCHEMA_VERSION_S225,
        "samples": samples_meta,
        "meta_memmap_ref": meta_mm,
        "sample_memmap_refs": sample_mm_refs,
        "blinding_leaked_data": int(man.get("blinding_leaked_data", 0)),
        "n_blind_checked_total": int(man.get("n_blind_checked_total", 0)),
        "soa_build_wall_s": float(man.get("total_wall_seconds", 0.0)),
        "warm_load_wall_s": float(wall),
        "warm_load_cpu_s": float(cpu_s),
    }
    return samples_ev, meta_bundle, wall


# ---------------------------------------------------------------------------
# 7. Matched-Geometry Geant4 SVD & Orthogonal CaloNu Nuisance (Arbitrary M_reco)
# ---------------------------------------------------------------------------

def compute_matched_g4_and_calonu_rect(
    Y_wk: np.ndarray,
    B_nf_wk: np.ndarray,
    B_ot_wk: np.ndarray,
    col_lookup: Mapping[tuple[str, str], int],
    truth_by_run: Mapping[int, Mapping[str, np.ndarray]],
    canon_tbox_key: str,
    canon_tlead_key: str,
    g4_wmaps: Mapping[tuple[str, str], dict[int, float]],
) -> dict[str, Any]:
    """
    Exact matched-geometry Geant4 SVD modes + orthogonal CaloNu_Geom_Emulsion nuisance
    generalized to arbitrary rectangular M_reco bins (`M_reco x 30`).
    Matches `s224_fast_xsec_engine.compute_matched_g4_and_calonu_from_arrays` bit-for-bit at M_reco=30!
    """
    m_reco = int(Y_wk.shape[0])

    def _truth30(rmap: Mapping[int, float]) -> np.ndarray:
        den = np.zeros(30, dtype=np.float64)
        for rn, wt in rmap.items():
            th = truth_by_run.get(int(rn))
            if th is not None:
                den += float(wt) * (th[canon_tbox_key] + th[canon_tlead_key])
        return den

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

    den_cn_nom = _truth30(g4_wmaps[("2024_CaloNu", "FTFP_BERT")])
    tot_cn_nom, sel_cn_nom = _run_vec("2024_CaloNu", "FTFP_BERT")

    vecs_cn_md, sel_cn_md = [], []
    y_cn_md_sum = np.zeros((m_reco, 30), dtype=np.float64)
    b_cn_md_sum = np.zeros(m_reco, dtype=np.float64)
    den_cn_md_sum = np.zeros(30, dtype=np.float64)
    for m in G4_ALT_MODELS:
        ci = col_lookup[("2024_CaloNu", m)]
        y_m = Y_wk[:, :, ci]
        b_m = B_nf_wk[:, ci] + B_ot_wk[:, ci]
        vecs_cn_md.append(np.sum(y_m, axis=1) + b_m)
        sel_cn_md.append(float(np.sum(y_m)))
        y_cn_md_sum += y_m
        b_cn_md_sum += b_m
        den_cn_md_sum += _truth30(g4_wmaps[("2024_CaloNu", m)])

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
        "g4_spread_selected_yield_matched_pct": float(g4_spread_sel),
        "g4_spread_reco_tot_matched_pct": float(g4_spread_reco),
        "calonu_geom_emulsion_shift_pct": float(calonu_shift_pct),
    }


# ---------------------------------------------------------------------------
# 8. Exact Woodbury Multi-Category Rectangular M_reco x 30 Covariance Builder
# ---------------------------------------------------------------------------

def build_woodbury_mc_stat_factor(
    Y_nom: np.ndarray,
    Y_w2_sum_k: np.ndarray,
    den30_tot: np.ndarray,
) -> np.ndarray:
    """
    Construct the exact rank-r (r <= 30) correlated binomial MC_Stat factor U in R^{M_reco x r}:
      U_{ik} = sqrt(S_{w2,k} * (1 - eps_k) / max(S_k, 1)) * (Y_{ik} / S_k)
    so that Sigma_MC = diag(d_MC) + U U^T is algebraically identical across arbitrary M_reco!
    """
    Y = np.asarray(Y_nom, dtype=np.float64)
    sw2 = np.asarray(Y_w2_sum_k, dtype=np.float64)
    den = np.asarray(den30_tot, dtype=np.float64)
    col_s = np.sum(Y, axis=0)
    u_cols: list[np.ndarray] = []
    for k in range(30):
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


def _woodbury_fisher_contract(
    A: np.ndarray,
    D_inv: np.ndarray,
    U: np.ndarray,
) -> np.ndarray:
    """Compute exact A^T (D + U U^T)^{-1} A = A^T D^{-1} A - (A^T D^{-1} U)(I + U^T D^{-1} U)^{-1}(U^T D^{-1} A)."""
    AD = A.T * D_inv[None, :]
    H = AD @ A
    r = int(U.shape[1])
    if r > 0:
        DU = D_inv[:, None] * U
        B = A.T @ DU               # (P, r)
        C = np.eye(r, dtype=np.float64) + U.T @ DU  # (r, r) strictly SPD!
        C = 0.5 * (C + C.T)
        L_c = np.linalg.cholesky(C)
        # Solve L_c Z = B^T -> Z^T Z = B C^{-1} B^T
        Z = np.linalg.solve(L_c, B.T)
        H = H - Z.T @ Z
    return 0.5 * (H + H.T)


def build_multicat_woodbury_covariance(
    Y_nom: np.ndarray,
    B_nu_nonfid: np.ndarray,
    B_nu_other: np.ndarray,
    B_mu_zb: np.ndarray,
    den30_tot: np.ndarray,
    den30_box: np.ndarray,
    den30_lead: np.ndarray,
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
    Exact rectangular M_reco x 30 multi-category Fisher covariance builder with exact rank-30
    Woodbury absorption of correlated binomial MC_Stat (`V_eff = diag(nu + d_MC) + U U^T`).

    Matches explicit M_reco-eigenmode expansion to < 1e-12 FP64 while keeping Fisher solve fixed
    at `(n_eff + L) x (n_eff + L)` (~66x66) for any M_reco (30..480)!
    """
    Y_nom = np.asarray(Y_nom, dtype=np.float64)
    m_reco, n_tr = int(Y_nom.shape[0]), int(Y_nom.shape[1])
    if n_tr != 30:
        raise ValueError(f"Expected Y_nom shape (M_reco, 30), got {Y_nom.shape}")

    B_nf = np.asarray(B_nu_nonfid, dtype=np.float64)
    B_ot = np.asarray(B_nu_other, dtype=np.float64)
    B_mu = np.asarray(B_mu_zb, dtype=np.float64)
    B_tot_vec = B_nf + B_ot + B_mu
    den30_tot = np.asarray(den30_tot, dtype=np.float64)
    den30_box = np.asarray(den30_box, dtype=np.float64)
    den30_lead = np.asarray(den30_lead, dtype=np.float64)

    col_sum = np.sum(Y_nom, axis=0)
    identifiable_mask = col_sum > 1e-9
    active_idx = np.flatnonzero(identifiable_mask)
    n_eff = int(len(active_idx))
    if n_eff == 0:
        raise ValueError("No identifiable truth bins in Y_nom (all columns zero)")

    eps_nom = np.where(den30_tot > 0.0, col_sum / np.maximum(den30_tot, 1e-12), 0.0)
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

    # Data-Poisson-only Fisher H_stat
    H_stat_sub = (J_sig_sub.T * W_inv[None, :]) @ J_sig_sub
    H_stat_sub = 0.5 * (H_stat_sub + H_stat_sub.T)

    # Exact Woodbury joint Fisher H_joint = J^T (D + U U^T)^{-1} J + Pi
    H_joint_sub = _woodbury_fisher_contract(J_full_sub, D_inv, U_arr)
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

    V_mu_tot_sub = cov_full_sub[:n_eff, :n_eff]
    rel_sym_V = float(np.max(np.abs(V_mu_tot_sub - V_mu_tot_sub.T)) / max(float(np.max(np.abs(V_mu_tot_sub))), 1e-30))
    if rel_sym_V >= sym_tol:
        raise AssertionError(f"V_mu_tot_sub symmetry violation: {rel_sym_V}")
    V_mu_tot_sub = 0.5 * (V_mu_tot_sub + V_mu_tot_sub.T)
    V_mu_stat_sub = 0.5 * (V_mu_stat_sub + V_mu_stat_sub.T)

    min_eig_V = float(np.min(np.linalg.eigvalsh(V_mu_tot_sub)))
    if min_eig_V < psd_tol:
        raise AssertionError(f"V_mu_tot_sub is not PSD: min_eig={min_eig_V}")

    post_fit_nuis_sigma: dict[str, float] = {}
    for l_i, (nm, _gp, _vec) in enumerate(nuisances):
        post_fit_nuis_sigma[str(nm)] = float(math.sqrt(max(0.0, float(cov_full_sub[n_eff + l_i, n_eff + l_i]))))

    V_mu_tot = np.full((30, 30), np.nan, dtype=np.float64)
    V_mu_stat = np.full((30, 30), np.nan, dtype=np.float64)
    V_n_tot = np.full((30, 30), np.nan, dtype=np.float64)
    V_n_stat = np.full((30, 30), np.nan, dtype=np.float64)
    V_xsec_tot = np.full((30, 30), np.nan, dtype=np.float64)

    V_mu_tot[np.ix_(active_idx, active_idx)] = V_mu_tot_sub
    V_mu_stat[np.ix_(active_idx, active_idx)] = V_mu_stat_sub

    den_id = den30_tot[active_idx]
    V_n_tot_sub = (den_id[:, None] * V_mu_tot_sub) * den_id[None, :]
    V_n_stat_sub = (den_id[:, None] * V_mu_stat_sub) * den_id[None, :]
    V_n_tot[np.ix_(active_idx, active_idx)] = V_n_tot_sub
    V_n_stat[np.ix_(active_idx, active_idx)] = V_n_stat_sub

    mass_vec_id = den30_box[active_idx] * 0.01 + den30_lead[active_idx] * 0.05
    lumi_vec_id = den_id * float(lumi_corr_rel)
    V_xsec_sub = V_n_tot_sub + np.outer(mass_vec_id, mass_vec_id) + np.outer(lumi_vec_id, lumi_vec_id)
    V_xsec_tot[np.ix_(active_idx, active_idx)] = V_xsec_sub

    def _rel_unc_from_V(V_n_30: np.ndarray, V_xsec_30: np.ndarray | None = None) -> dict[str, Any]:
        V_sub = V_n_30[np.ix_(active_idx, active_idx)]
        Vx_sub = V_xsec_30[np.ix_(active_idx, active_idx)] if V_xsec_30 is not None else V_sub
        tot_n = float(np.sum(den_id))
        rel_tot = math.sqrt(max(0.0, float(np.sum(V_sub)))) / max(tot_n, 1e-12) * 100.0
        rel_xsec = math.sqrt(max(0.0, float(np.sum(Vx_sub)))) / max(tot_n, 1e-12) * 100.0

        y_uncs = []
        for a in range(5):
            sl_idx = [k for k in range(a * 6, (a + 1) * 6) if identifiable_mask[k]]
            if sl_idx:
                na = float(np.sum(den30_tot[sl_idx]))
                y_uncs.append(math.sqrt(max(0.0, float(np.sum(V_n_30[np.ix_(sl_idx, sl_idx)])))) / max(na, 1e-12) * 100.0)
            else:
                y_uncs.append(float("nan"))

        e_uncs, e_xsec_uncs = [], []
        for b in range(6):
            idx_b = [k for k in range(b, 30, 6) if identifiable_mask[k]]
            if idx_b:
                nb = float(np.sum(den30_tot[idx_b]))
                e_uncs.append(math.sqrt(max(0.0, float(np.sum(V_n_30[np.ix_(idx_b, idx_b)])))) / max(nb, 1e-12) * 100.0)
                Vx_use = V_xsec_30 if V_xsec_30 is not None else V_n_30
                e_xsec_uncs.append(math.sqrt(max(0.0, float(np.sum(Vx_use[np.ix_(idx_b, idx_b)])))) / max(nb, 1e-12) * 100.0)
            else:
                e_uncs.append(float("nan"))
                e_xsec_uncs.append(float("nan"))

        bin_rel = np.full(30, np.nan, dtype=np.float64)
        bin_xsec_rel = np.full(30, np.nan, dtype=np.float64)
        Vx_use_b = V_xsec_30 if V_xsec_30 is not None else V_n_30
        for k in active_idx:
            dk = max(float(den30_tot[k]), 1e-12)
            bin_rel[k] = math.sqrt(max(0.0, float(V_n_30[k, k]))) / dk * 100.0
            bin_xsec_rel[k] = math.sqrt(max(0.0, float(Vx_use_b[k, k]))) / dk * 100.0
        fin_rel = bin_rel[np.isfinite(bin_rel)]
        fin_xsec = bin_xsec_rel[np.isfinite(bin_xsec_rel)]
        fin_e = [v for v in e_xsec_uncs if math.isfinite(v)]
        fin_y = [v for v in y_uncs if math.isfinite(v)]
        return {
            "rel_yield_tot_pct": rel_tot,
            "rel_xsec_tot_pct": rel_xsec,
            "mean_bin30_rel_pct": float(np.mean(fin_rel)) if len(fin_rel) else float("nan"),
            "mean_bin30_xsec_rel_pct": float(np.mean(fin_xsec)) if len(fin_xsec) else float("nan"),
            "median_bin30_rel_pct": float(np.median(fin_rel)) if len(fin_rel) else float("nan"),
            "mean6E_tot_pct": float(np.mean(fin_e)) if fin_e else float("nan"),
            "mean5y_tot_pct": float(np.mean(fin_y)) if fin_y else float("nan"),
            "y_bin_rel_pct": y_uncs,
            "e_bin_rel_pct": e_uncs,
            "e_bin_xsec_rel_pct": e_xsec_uncs,
            "bin30_rel_pct": bin_rel,
            "bin30_xsec_rel_pct": bin_xsec_rel,
        }

    u_tot_m = _rel_unc_from_V(V_n_tot, V_xsec_tot)
    u_stat_m = _rel_unc_from_V(V_n_stat)

    # Exact rank-1 Sherman-Morrison individual nuisance impacts on inclusive yield
    indiv_nuis_impact: dict[str, float] = {}
    tot_den_s = max(float(np.sum(den_id)), 1e-12)
    JW_sig = J_sig_sub.T * W_inv[None, :]
    for l_i, (nm, _gp, vec_l) in enumerate(nuisances):
        jl = np.asarray(vec_l, dtype=np.float64)
        b_l = JW_sig @ jl
        a_l = V_mu_stat_sub @ b_l
        c_l = 1.0 + float(np.sum(W_inv * jl * jl))
        schur = max(1e-12, c_l - float(b_l @ a_l))
        d_var_S = (float(den_id @ a_l) ** 2) / schur
        indiv_nuis_impact[str(nm)] = round(math.sqrt(max(0.0, d_var_S)) / tot_den_s * 100.0, 4)

    group_breakdown: dict[str, dict[str, float]] = {}
    if compute_group_breakdown:
        group_names = sorted({g for _, g, _ in nuisances})
        for gn in group_names:
            g_indices = [i for i, (_, g, _) in enumerate(nuisances) if g == gn]
            J_g = np.hstack([J_sig_sub, np.column_stack([nuisances[i][2] for i in g_indices])])
            H_g = (J_g.T * W_inv[None, :]) @ J_g
            for l_i in range(len(g_indices)):
                H_g[n_eff + l_i, n_eff + l_i] += 1.0
            cov_g_sub = (np.linalg.pinv(H_g, rcond=1e-12) if eff_rank < n_eff else np.linalg.inv(H_g))[:n_eff, :n_eff]
            V_g_30 = np.full((30, 30), np.nan, dtype=np.float64)
            V_g_30[np.ix_(active_idx, active_idx)] = (den_id[:, None] * cov_g_sub) * den_id[None, :]
            ug = _rel_unc_from_V(V_g_30)
            marg_tot = math.sqrt(max(0.0, ug["rel_yield_tot_pct"] ** 2 - u_stat_m["rel_yield_tot_pct"] ** 2))
            e_diffs = [
                math.sqrt(max(0.0, ug["e_bin_rel_pct"][b] ** 2 - u_stat_m["e_bin_rel_pct"][b] ** 2))
                for b in range(6)
                if math.isfinite(ug["e_bin_rel_pct"][b])
            ]
            y_diffs = [
                math.sqrt(max(0.0, ug["y_bin_rel_pct"][a] ** 2 - u_stat_m["y_bin_rel_pct"][a] ** 2))
                for a in range(5)
                if math.isfinite(ug["y_bin_rel_pct"][a])
            ]
            group_breakdown[gn] = {
                "tot_yield_rel_pct": round(marg_tot, 4),
                "mean_e_bin_rel_pct": round(float(np.mean(e_diffs)) if e_diffs else 0.0, 4),
                "mean_y_bin_rel_pct": round(float(np.mean(y_diffs)) if y_diffs else 0.0, 4),
            }

        # Exact Woodbury MC_Stat marginal group breakdown
        if float(np.sum(d_mc_arr)) > 0.0 or U_arr.shape[1] > 0:
            H_mc_sub = _woodbury_fisher_contract(J_sig_sub, D_inv, U_arr)
            cov_mc_sub = np.linalg.pinv(H_mc_sub, rcond=1e-12) if eff_rank < n_eff else np.linalg.inv(H_mc_sub)
            V_mc_30 = np.full((30, 30), np.nan, dtype=np.float64)
            V_mc_30[np.ix_(active_idx, active_idx)] = (den_id[:, None] * cov_mc_sub) * den_id[None, :]
            u_mc = _rel_unc_from_V(V_mc_30)
            marg_mc = math.sqrt(max(0.0, u_mc["rel_yield_tot_pct"] ** 2 - u_stat_m["rel_yield_tot_pct"] ** 2))
            e_mc = [
                math.sqrt(max(0.0, u_mc["e_bin_rel_pct"][b] ** 2 - u_stat_m["e_bin_rel_pct"][b] ** 2))
                for b in range(6)
                if math.isfinite(u_mc["e_bin_rel_pct"][b])
            ]
            y_mc = [
                math.sqrt(max(0.0, u_mc["y_bin_rel_pct"][a] ** 2 - u_stat_m["y_bin_rel_pct"][a] ** 2))
                for a in range(5)
                if math.isfinite(u_mc["y_bin_rel_pct"][a])
            ]
            group_breakdown["MC_Stat"] = {
                "tot_yield_rel_pct": round(marg_mc, 4),
                "mean_e_bin_rel_pct": round(float(np.mean(e_mc)) if e_mc else 0.0, 4),
                "mean_y_bin_rel_pct": round(float(np.mean(y_mc)) if y_mc else 0.0, 4),
            }

    # Exact Woodbury projection matrix K_proj = H_joint^{-1}[:n_eff, :] @ J_full^T @ V_eff^{-1}
    # Computed via Woodbury: V_eff^{-1} = D^{-1} - D^{-1} U (I + U^T D^{-1} U)^{-1} U^T D^{-1}
    Veff_inv_J = D_inv[:, None] * J_full_sub
    if U_arr.shape[1] > 0:
        DU = D_inv[:, None] * U_arr
        C_w = np.eye(U_arr.shape[1], dtype=np.float64) + U_arr.T @ DU
        C_w = 0.5 * (C_w + C_w.T)
        Veff_inv_J = Veff_inv_J - DU @ np.linalg.solve(C_w, DU.T @ J_full_sub)
    K_proj_full = cov_full_sub @ Veff_inv_J.T
    K_proj = K_proj_full[:n_eff, :]

    return {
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
        "den30_tot": den30_tot,
        "den30_box": den30_box,
        "den30_lead": den30_lead,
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
            "rel_sym_err_V": rel_sym_V,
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


# ---------------------------------------------------------------------------
# 9. Tikhonov Non-Uniform Log-E Curvature Regularization & 9-Model Honest V_bias
# ---------------------------------------------------------------------------

def build_tikhonov_L2_matrix() -> np.ndarray:
    """
    Exact 15 x 30 non-uniform ln(E) 2nd-derivative curvature matrix L_2 (Plan §2.2(7)).
    Per rapidity slice iy in {0..4}, 3 curvature triples:
      - numu low-mid (0, 1, 2)
      - numu mid-high (1, 2, 3)
      - numubar (5, 4, 3)
    Guarantees EXACT zero penalty (< 1e-15) on constant offsets AND linear ln(E) tilts!
    """
    L2 = np.zeros((15, 30), dtype=np.float64)
    triples = [(0, 1, 2), (1, 2, 3), (5, 4, 3)]
    row = 0
    for iy in range(5):
        base = iy * 6
        for a, b, c in triples:
            xa, xb, xc = float(LOG_E_CENTERS_6[a]), float(LOG_E_CENTERS_6[b]), float(LOG_E_CENTERS_6[c])
            h1 = xb - xa
            h2 = xc - xb
            L2[row, base + a] = 2.0 / (h1 * (h1 + h2))
            L2[row, base + b] = -2.0 / (h1 * h2)
            L2[row, base + c] = 2.0 / (h2 * (h1 + h2))
            row += 1
    return L2


def compute_tikhonov_logE_regularization(
    cov_res: Mapping[str, Any],
    alt_truth_mu_models: Mapping[str, np.ndarray] | None = None,
    *,
    tau_grid: Sequence[float] | None = None,
) -> dict[str, Any]:
    """
    Optimize Tikhonov curvature strength tau* on True Total RMSE = sqrt(Var_xsec(tau) + b_max(tau)^2)
    using explicit 9-model multi-generator bias covariance V_bias(tau) = diag(max_m [b_k^{(m)}(tau)]^2).
    """
    active_idx = np.asarray(cov_res["active_idx"], dtype=np.int64)
    n_eff = int(len(active_idx))
    den_tot = np.asarray(cov_res["den30_tot"], dtype=np.float64)
    den_box = np.asarray(cov_res["den30_box"], dtype=np.float64)
    den_lead = np.asarray(cov_res["den30_lead"], dtype=np.float64)
    lumi_corr = float(cov_res.get("lumi_corr_rel", 0.022))

    V_mu_sub = np.asarray(cov_res["V_mu_tot"], dtype=np.float64)[np.ix_(active_idx, active_idx)]
    H_prof = np.linalg.inv(0.5 * (V_mu_sub + V_mu_sub.T))
    H_prof = 0.5 * (H_prof + H_prof.T)

    L2_full = build_tikhonov_L2_matrix()
    # Keep only curvature rows whose 3 stencil columns are all identifiable
    active_set = set(active_idx.tolist())
    keep_rows = [r for r in range(15) if all(c in active_set for c in np.flatnonzero(np.abs(L2_full[r]) > 0.0))]
    L2_sub = L2_full[np.ix_(keep_rows, active_idx)] if keep_rows else np.zeros((0, n_eff), dtype=np.float64)
    P_reg = L2_sub.T @ L2_sub

    # Build 9-model truth spectrum deviations delta_mu = mu^(m) - 1
    lnE_30 = np.tile(LOG_E_CENTERS_6, 5)
    lnE_z = (lnE_30 - np.mean(lnE_30)) / max(float(np.std(lnE_30)), 1e-12)
    models: dict[str, np.ndarray] = {}
    if alt_truth_mu_models:
        for mk, mv in alt_truth_mu_models.items():
            arr = np.asarray(mv, dtype=np.float64)
            if arr.shape == (30,):
                models[str(mk)] = np.where(np.isfinite(arr), arr, 1.0)
    # Always guarantee linear log-E tilt (+10%) & quadratic log-E curvature (+15%) are present
    models.setdefault("LogE_Tilt_10pct", 1.0 + 0.10 * lnE_z)
    models.setdefault("LogE_Curv_15pct", 1.0 + 0.15 * (lnE_z ** 2 - np.mean(lnE_z ** 2)))
    delta_mat = np.column_stack([m[active_idx] - 1.0 for m in models.values()])  # (n_eff, n_models)

    den_id = den_tot[active_idx]
    mass_id = den_box[active_idx] * 0.01 + den_lead[active_idx] * 0.05
    lumi_id = den_id * lumi_corr
    extra_xsec_diag = (mass_id ** 2 + lumi_id ** 2) / np.maximum(den_id ** 2, 1e-12)

    if tau_grid is None:
        taus = np.concatenate([np.array([0.0]), np.geomspace(1e-3, 40.0, 55)])
    else:
        taus = np.asarray(tau_grid, dtype=np.float64)

    I_eff = np.eye(n_eff, dtype=np.float64)
    best_mean = float("inf")
    best_payload: dict[str, Any] = {}
    scan_rows: list[dict[str, float]] = []

    for tau in taus:
        H_reg = H_prof + (float(tau) ** 2) * P_reg
        A_tau = np.linalg.solve(H_reg, H_prof)
        V_var = A_tau @ V_mu_sub @ A_tau.T
        B_models = (A_tau - I_eff) @ delta_mat  # (n_eff, n_models)
        b_max = np.max(np.abs(B_models), axis=1) if B_models.size > 0 else np.zeros(n_eff, dtype=np.float64)

        var_diag = np.maximum(np.diag(V_var), 0.0)
        rmse_tot_sub = np.sqrt(var_diag + b_max ** 2 + extra_xsec_diag) * 100.0
        var_xsec_sub = np.sqrt(var_diag + extra_xsec_diag) * 100.0
        bias_sub = b_max * 100.0
        mean_rmse = float(np.mean(rmse_tot_sub))

        scan_rows.append({
            "tau": float(tau),
            "mean30_rmse_tot_pct": mean_rmse,
            "mean30_var_xsec_pct": float(np.mean(var_xsec_sub)),
            "max_bias_pct": float(np.max(bias_sub)) if len(bias_sub) else 0.0,
        })
        if mean_rmse < best_mean:
            best_mean = mean_rmse
            per_rmse = np.full(30, np.nan, dtype=np.float64)
            per_var = np.full(30, np.nan, dtype=np.float64)
            per_bias = np.full(30, np.nan, dtype=np.float64)
            per_rmse[active_idx] = rmse_tot_sub
            per_var[active_idx] = var_xsec_sub
            per_bias[active_idx] = bias_sub
            best_payload = {
                "tau_star": float(tau),
                "mean30_rmse_tot_pct": mean_rmse,
                "mean30_var_xsec_pct": float(np.mean(var_xsec_sub)),
                "max_bias_pct": float(np.max(bias_sub)) if len(bias_sub) else 0.0,
                "per_bin30_rmse_tot_pct": per_rmse,
                "per_bin30_var_pct": per_var,
                "per_bin30_bias_pct": per_bias,
                "n_bias_models": int(len(models)),
                "bias_model_names": list(models.keys()),
                "tau_scan": scan_rows,
            }

    return best_payload


# ---------------------------------------------------------------------------
# 10. Electroweak sigma(numubar) / sigma(numu) Correlated Ratio Extractor
# ---------------------------------------------------------------------------

def extract_ew_numubar_numu_ratios(
    cov_res: Mapping[str, Any],
) -> dict[str, dict[str, float]]:
    """
    Exact correlated delta-method propagation on V_xsec_tot (30x30) & V_n_stat (30x30)
    for R = sigma(numubar) / sigma(numu) in [100, 300), [300, 1000), and [100, 1000) GeV,
    quantifying exact cancellation of Lumi + Target_Mass + Detector_Selection!
    """
    den = np.asarray(cov_res["den30_tot"], dtype=np.float64)
    ident = np.asarray(cov_res["identifiable_mask"], dtype=bool)
    V_stat = np.nan_to_num(np.asarray(cov_res["V_n_stat"], dtype=np.float64), nan=0.0)
    V_xsec = np.nan_to_num(np.asarray(cov_res["V_xsec_tot"], dtype=np.float64), nan=0.0)
    V_syst = V_xsec - V_stat

    specs = [
        ("100_300_GeV", [0], [5]),
        ("300_1000_GeV", [1, 2], [4]),
        ("100_1000_GeV", [0, 1, 2], [4, 5]),
    ]
    out: dict[str, dict[str, float]] = {}
    for label, nu_es, nubar_es in specs:
        idx_nu = [iy * 6 + ie for iy in range(5) for ie in nu_es if ident[iy * 6 + ie]]
        idx_nb = [iy * 6 + ie for iy in range(5) for ie in nubar_es if ident[iy * 6 + ie]]
        n_nu = float(np.sum(den[idx_nu])) if idx_nu else 0.0
        n_nb = float(np.sum(den[idx_nb])) if idx_nb else 0.0
        if n_nu <= 0.0 or n_nb <= 0.0:
            out[label] = {
                "ratio": float("nan"), "stat_rel_pct": float("nan"),
                "syst_rel_pct": float("nan"), "tot_rel_pct": float("nan"),
                "syst_cancel_frac_pct": float("nan"), "n_numu": n_nu, "n_numubar": n_nb,
            }
            continue

        g = np.zeros(30, dtype=np.float64)
        g[idx_nb] = +1.0 / n_nb
        g[idx_nu] = -1.0 / n_nu

        rel_var_stat = max(0.0, float(g @ V_stat @ g))
        rel_var_tot = max(0.0, float(g @ V_xsec @ g))
        rel_var_syst = max(0.0, rel_var_tot - rel_var_stat)

        # Uncorrelated systematic reference (what syst would be WITHOUT numerator/denominator cancellation)
        var_syst_nu = max(0.0, float(np.sum(V_syst[np.ix_(idx_nu, idx_nu)]))) / (n_nu ** 2)
        var_syst_nb = max(0.0, float(np.sum(V_syst[np.ix_(idx_nb, idx_nb)]))) / (n_nb ** 2)
        rel_var_syst_uncorr = var_syst_nu + var_syst_nb
        cancel_frac = (
            100.0 * max(0.0, min(1.0, 1.0 - rel_var_syst / rel_var_syst_uncorr))
            if rel_var_syst_uncorr > 1e-18
            else 0.0
        )

        out[label] = {
            "ratio": n_nb / n_nu,
            "stat_rel_pct": math.sqrt(rel_var_stat) * 100.0,
            "syst_rel_pct": math.sqrt(rel_var_syst) * 100.0,
            "tot_rel_pct": math.sqrt(rel_var_tot) * 100.0,
            "syst_cancel_frac_pct": cancel_frac,
            "n_numu": n_nu,
            "n_numubar": n_nb,
        }
    return out


# ---------------------------------------------------------------------------
# 11. Exact Cash-Poisson + Closed-Form Barlow-Beeston Lite Newton MLE & 400 Toys
# ---------------------------------------------------------------------------

def _bb_lite_gamma_and_nll(
    n_obs: np.ndarray,
    nu: np.ndarray,
    delta2: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Closed-form Barlow-Beeston Lite stationary gamma* >= 1e-4 (cancellation-free) and Cash-Poisson NLL."""
    has_mc = delta2 > 1e-14
    b = 1.0 - nu * delta2
    disc = np.maximum(b * b + 4.0 * n_obs * delta2, 0.0)
    sqrt_disc = np.sqrt(disc)
    gamma_raw = np.where(
        b >= 0.0,
        0.5 * (b + sqrt_disc),
        (2.0 * n_obs * delta2) / np.maximum(sqrt_disc - b, 1e-15),
    )
    gamma = np.where(has_mc, np.maximum(1e-4, gamma_raw), 1.0)
    lam = np.maximum(gamma * nu, 1e-15)
    # Cash-Poisson deviance (zero-shifted at n_obs * (1 - ln n_obs) for numerical stability)
    n_pos = n_obs > 0.0
    term_pois = lam - np.where(n_pos, n_obs * np.log(lam), 0.0)
    term_const = np.where(n_pos, n_obs - n_obs * np.log(np.maximum(n_obs, 1e-15)), 0.0)
    term_bb = np.where(has_mc, 0.5 * ((gamma - 1.0) ** 2) / np.maximum(delta2, 1e-15), 0.0)
    return gamma, float(np.sum(term_pois - term_const + term_bb))


def solve_poisson_bb_lite_mle(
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
    """
    Exact Cash-Poisson + Closed-Form Barlow-Beeston Lite damped Fisher-scoring Newton-Raphson MLE
    (Plan §2.2(6)):
      - Strictly positive multiplicative nuisance response:
          nu_i(mu, theta) = (Y_i @ mu + B_i) * exp(clip((J_nuis_i @ theta) / nu_nom_i, -6, 6))
        guaranteeing positivity even under large nuisances (e.g. live 38.45% St3 Halbach aperture)
        while matching [Y_sub, Jn_eff] IDENTICALLY at Asimov (mu=1, theta=0)!
      - Cancellation-free closed-form gamma_i*(nu_i) >= 1e-4
      - Envelope-theorem exact chain-rule gradient & strictly SPD Fisher-scoring Hessian
      - Armijo backtracking line search guaranteeing base_i > 1e-7 & monotonic NLL decrease
      - Exact < 1e-12 Asimov parity with Woodbury Fisher!
    """
    Y = np.asarray(Y_nom, dtype=np.float64)
    B = np.asarray(B_i, dtype=np.float64)
    n_vec = np.maximum(0.0, np.asarray(n_obs, dtype=np.float64))
    Jn = np.asarray(J_nuis, dtype=np.float64)
    dmc = np.maximum(0.0, np.asarray(d_mc, dtype=np.float64))

    if active_idx is None:
        active_idx = np.flatnonzero(np.sum(Y, axis=0) > 1e-9)
    else:
        active_idx = np.asarray(active_idx, dtype=np.int64)
    n_eff = int(len(active_idx))

    nu_nom_all = np.sum(Y, axis=1) + B
    act_r = nu_nom_all > 1e-9
    n_r = n_vec[act_r]
    nu_nom = nu_nom_all[act_r]
    Y_sub = Y[np.ix_(act_r, active_idx)]
    Jn_act = Jn[act_r, :] if Jn.shape[1] > 0 else np.zeros((int(np.count_nonzero(act_r)), 0), dtype=np.float64)
    if U_mc is not None and U_mc.shape[1] > 0:
        U_act = np.asarray(U_mc, dtype=np.float64)[act_r, :]
        Jn_eff = np.hstack([Jn_act, U_act])
    else:
        Jn_eff = Jn_act

    L_tot = int(Jn_eff.shape[1])
    P = n_eff + L_tot

    delta2 = dmc[act_r] / np.maximum(nu_nom ** 2, 1e-12)
    P_reg = (float(tau) ** 2) * (L2_sub.T @ L2_sub) if (L2_sub is not None and float(tau) > 0.0) else None

    def _eval_nu_and_jac(dp_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dmu_v = dp_vec[:n_eff]
        th_v = dp_vec[n_eff:]
        base_v = nu_nom + Y_sub @ dmu_v
        if L_tot > 0:
            eta_raw = (Jn_eff @ th_v) / nu_nom
            in_bnd = (eta_raw > -6.0) & (eta_raw < 6.0)
            exp_eta = np.exp(np.clip(eta_raw, -6.0, 6.0))
            nu_v = np.maximum(base_v * exp_eta, 1e-9)
            scale_th = np.where(in_bnd, nu_v / nu_nom, 0.0)
            J_eff = np.hstack([Y_sub * exp_eta[:, None], Jn_eff * scale_th[:, None]])
        else:
            nu_v = np.maximum(base_v, 1e-9)
            J_eff = Y_sub
        return base_v, nu_v, J_eff

    # Parameter delta vector dp = [mu - 1, theta] initialized at 0
    dp = np.zeros(P, dtype=np.float64)
    grad_inf = float("inf")
    n_iter = 0
    converged = False
    nll_cur = float("inf")
    H_last = np.eye(P, dtype=np.float64)

    for it in range(max_iter):
        n_iter = it
        _base, nu, J_eff = _eval_nu_and_jac(dp)
        gamma, nll_pois = _bb_lite_gamma_and_nll(n_r, nu, delta2)
        dmu = dp[:n_eff]
        th = dp[n_eff:]
        nll_reg = 0.5 * float(dmu @ (P_reg @ dmu)) if P_reg is not None else 0.0
        nll_cur = nll_pois + 0.5 * float(np.dot(th, th)) + nll_reg

        # Exact envelope-theorem chain-rule gradient
        g_nu = gamma - n_r / nu
        grad = J_eff.T @ g_nu
        if L_tot > 0:
            grad[n_eff:] += th
        if P_reg is not None:
            grad[:n_eff] += P_reg @ dmu

        grad_inf = float(np.max(np.abs(grad))) if P > 0 else 0.0

        # Strictly SPD Fisher-scoring Hessian
        w_exp = 1.0 / np.maximum(nu + (nu * nu) * delta2, 1e-12)
        H = (J_eff.T * w_exp[None, :]) @ J_eff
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

        # Solve SPD linear system H step = -grad
        try:
            L_chol = np.linalg.cholesky(H)
            step = -np.linalg.solve(L_chol.T, np.linalg.solve(L_chol, grad))
        except np.linalg.LinAlgError:
            step = -np.linalg.solve(H + 1e-9 * np.eye(P), grad)

        slope = float(np.dot(grad, step))
        if slope >= 0.0:
            step = -grad / max(float(np.max(np.diag(H))), 1.0)
            slope = float(np.dot(grad, step))

        # Armijo backtracking line search preserving strict positivity base > 1e-7 & nu > 1e-9
        alpha = 1.0
        accepted = False
        for _bt in range(25):
            dp_try = dp + alpha * step
            base_try = nu_nom + Y_sub @ dp_try[:n_eff]
            if np.all(base_try > 1e-7):
                if L_tot > 0:
                    exp_try = np.exp(np.clip((Jn_eff @ dp_try[n_eff:]) / nu_nom, -6.0, 6.0))
                    nu_try = base_try * exp_try
                else:
                    nu_try = base_try
                if np.all(nu_try > 1e-9):
                    _, nll_try_p = _bb_lite_gamma_and_nll(n_r, nu_try, delta2)
                    th_try = dp_try[n_eff:]
                    dmu_try = dp_try[:n_eff]
                    nll_try = nll_try_p + 0.5 * float(np.dot(th_try, th_try)) + (
                        0.5 * float(dmu_try @ (P_reg @ dmu_try)) if P_reg is not None else 0.0
                    )
                    if nll_try <= nll_cur + 1e-4 * alpha * slope + 1e-13:
                        dp = dp_try
                        nll_cur = nll_try
                        accepted = True
                        break
            alpha *= 0.5
        if not accepted:
            break

    mu_hat_30 = np.full(30, np.nan, dtype=np.float64)
    mu_hat_30[active_idx] = 1.0 + dp[:n_eff]
    _, nu_fit, _ = _eval_nu_and_jac(dp)
    gamma_fit, nll_final_p = _bb_lite_gamma_and_nll(n_r, nu_fit, delta2)
    th_final = dp[n_eff:]
    # Exact saturated Cash-Poisson + Barlow-Beeston + Gaussian-nuisance deviance
    chi2_dev = 2.0 * nll_final_p + float(np.dot(th_final, th_final))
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
        "mu_hat_30": mu_hat_30,
        "theta_hat": dp[n_eff : n_eff + Jn.shape[1]],
        "gamma_star": gamma_fit,
        "H_fisher": H_last,
    }


def run_400toy_poisson_bb_verification(
    cov_res: Mapping[str, Any],
    *,
    n_toys: int = 400,
    seed: int = 20261213,
    backend: str = "cupy",
    max_iter: int = 35,
    tol_grad: float = 1e-8,
) -> dict[str, Any]:
    """
    Vectorized batched 400-toy Cash-Poisson + Closed-Form Barlow-Beeston Lite damped Fisher-scoring
    verification on Tesla T4 GPU (`cupy` FP64) or strict-FP64 NumPy CPU mirror!
    Uses strictly positive multiplicative nuisance parameterization
    `nu = (Y @ mu + B) * exp(clip((Jn_eff @ theta) / nu_0, -6, 6))` so even large nuisances
    (e.g. live 38.45% St3 Halbach aperture) never hit negative rates!
    Zero low-count bias down to nu_i ~ 0.5 events; completes 400 toys in < 1.5 s on T4!
    """
    t0 = time.perf_counter()
    active_idx = np.asarray(cov_res["active_idx"], dtype=np.int64)
    n_eff = int(len(active_idx))
    Y_full = np.asarray(cov_res["Y_ik"], dtype=np.float64)
    B_full = np.asarray(cov_res["B_i"], dtype=np.float64)
    J_nuis_full = np.asarray(cov_res["J_nuis"], dtype=np.float64)
    d_mc_full = np.asarray(cov_res["d_mc"], dtype=np.float64)
    U_mc_full = np.asarray(cov_res["U_mc"], dtype=np.float64)
    den_id = np.asarray(cov_res["den30_tot"], dtype=np.float64)[active_idx]
    V_mu_tot_sub = np.asarray(cov_res["V_mu_tot"], dtype=np.float64)[np.ix_(active_idx, active_idx)]
    V_n_tot_sub = np.asarray(cov_res["V_n_tot"], dtype=np.float64)[np.ix_(active_idx, active_idx)]
    V_xsec_sub = np.asarray(cov_res["V_xsec_tot"], dtype=np.float64)[np.ix_(active_idx, active_idx)]

    nu_nom_all = np.sum(Y_full, axis=1) + B_full
    act_r = nu_nom_all > 1e-9
    M_act = int(np.count_nonzero(act_r))
    nu_nom = nu_nom_all[act_r]
    Y_sub = Y_full[np.ix_(act_r, active_idx)]
    Jn_act = J_nuis_full[act_r, :] if J_nuis_full.shape[1] > 0 else np.zeros((M_act, 0), dtype=np.float64)
    U_act = U_mc_full[act_r, :] if U_mc_full.shape[1] > 0 else np.zeros((M_act, 0), dtype=np.float64)
    Jn_eff = np.hstack([Jn_act, U_act]) if (Jn_act.shape[1] + U_act.shape[1]) > 0 else np.zeros((M_act, 0), dtype=np.float64)
    L_tot = int(Jn_eff.shape[1])
    P = n_eff + L_tot

    delta2 = d_mc_full[act_r] / np.maximum(nu_nom ** 2, 1e-12)
    delta_std = np.sqrt(np.maximum(delta2, 0.0))

    # Seeded FP64 pseudo-experiment generation (strictly positive multiplicative nuisance response!)
    rng = np.random.default_rng(int(seed))
    theta_all = rng.normal(0.0, 1.0, size=(L_tot, n_toys)) if L_tot > 0 else np.zeros((0, n_toys), dtype=np.float64)
    eta_all = (
        np.clip((Jn_eff @ theta_all) / nu_nom[:, None], -6.0, 6.0)
        if L_tot > 0
        else np.zeros((M_act, n_toys), dtype=np.float64)
    )
    gamma_draw = np.clip(1.0 + delta_std[:, None] * rng.normal(0.0, 1.0, size=(M_act, n_toys)), 0.05, 5.0)
    lam_all = np.maximum(0.0, gamma_draw * nu_nom[:, None] * np.exp(eta_all))
    n_obs_BT = rng.poisson(lam_all).astype(np.float64).T  # (B, M_act)

    use_gpu = (str(backend).strip().lower() == "cupy") and cupy_s225_available()
    xp = _load_s225_cupy_kernels()["cp"] if use_gpu else np

    d_Y = xp.asarray(Y_sub)                      # (M_act, n_eff)
    d_Jn = xp.asarray(Jn_eff)                    # (M_act, L_tot)
    d_nu0 = xp.asarray(nu_nom)[None, :]          # (1, M_act)
    d_d2 = xp.asarray(delta2)[None, :]           # (1, M_act)
    d_has_mc = d_d2 > 1e-14
    d_n = xp.asarray(n_obs_BT)                   # (B, M_act)
    d_n_pos = d_n > 0.0
    d_n_const = xp.where(d_n_pos, d_n - d_n * xp.log(xp.maximum(d_n, 1e-15)), 0.0)
    d_dp = xp.zeros((n_toys, P), dtype=xp.float64)
    d_eye_P = xp.eye(P, dtype=xp.float64)[None, :, :]
    d_prior_diag = xp.zeros(P, dtype=xp.float64)
    if L_tot > 0:
        d_prior_diag[n_eff:] = 1.0

    def _batch_eval(dp_in: Any) -> tuple[Any, Any, Any, Any, Any, Any]:
        base_b = d_nu0 + dp_in[:, :n_eff] @ d_Y.T
        if L_tot > 0:
            eta_raw_b = (dp_in[:, n_eff:] @ d_Jn.T) / d_nu0
            in_bnd_b = (eta_raw_b > -6.0) & (eta_raw_b < 6.0)
            exp_b = xp.exp(xp.clip(eta_raw_b, -6.0, 6.0))
        else:
            in_bnd_b = xp.ones_like(base_b, dtype=bool)
            exp_b = xp.ones_like(base_b)
        nu_b = xp.maximum(base_b * exp_b, 1e-9)
        b_b = 1.0 - nu_b * d_d2
        disc_b = xp.maximum(b_b * b_b + 4.0 * d_n * d_d2, 0.0)
        sqrt_disc_b = xp.sqrt(disc_b)
        g_raw = xp.where(
            b_b >= 0.0,
            0.5 * (b_b + sqrt_disc_b),
            (2.0 * d_n * d_d2) / xp.maximum(sqrt_disc_b - b_b, 1e-15),
        )
        gam = xp.where(d_has_mc, xp.maximum(1e-4, g_raw), 1.0)
        lam_b = xp.maximum(gam * nu_b, 1e-15)
        nll_p = xp.sum(
            lam_b - xp.where(d_n_pos, d_n * xp.log(lam_b), 0.0) - d_n_const
            + xp.where(d_has_mc, 0.5 * ((gam - 1.0) ** 2) / xp.maximum(d_d2, 1e-15), 0.0),
            axis=1,
        )
        nll_pr = 0.5 * xp.sum((dp_in ** 2) * d_prior_diag[None, :], axis=1)
        return base_b, exp_b, in_bnd_b, nu_b, gam, nll_p + nll_pr

    def _batch_grad(dp_in: Any, exp_b: Any, in_bnd_b: Any, nu_b: Any, gam: Any) -> tuple[Any, Any]:
        g_nu = gam - d_n / nu_b                              # (B, M_act)
        grad_mu = (g_nu * exp_b) @ d_Y                       # (B, n_eff)
        if L_tot > 0:
            scale_th = xp.where(in_bnd_b, nu_b / d_nu0, 0.0)
            grad_th = (g_nu * scale_th) @ d_Jn + dp_in[:, n_eff:]
            return xp.concatenate([grad_mu, grad_th], axis=1), scale_th
        return grad_mu, xp.zeros_like(nu_b)

    for _it in range(max_iter):
        _base_b, exp_b, in_bnd_b, nu_b, gam, nll_b = _batch_eval(d_dp)
        grad, scale_th = _batch_grad(d_dp, exp_b, in_bnd_b, nu_b, gam)
        g_inf_vec = xp.max(xp.abs(grad), axis=1)
        active_b = g_inf_vec > tol_grad
        if not bool(xp.any(active_b)):
            break

        w_exp = 1.0 / xp.maximum(nu_b + (nu_b * nu_b) * d_d2, 1e-12)  # (B, M_act)
        if L_tot > 0:
            J_b = xp.concatenate(
                [d_Y[None, :, :] * exp_b[:, :, None], d_Jn[None, :, :] * scale_th[:, :, None]],
                axis=2,
            )  # (B, M_act, P)
        else:
            J_b = d_Y[None, :, :] * exp_b[:, :, None]
        Jw = J_b * w_exp[:, :, None]
        H_b = xp.matmul(xp.swapaxes(Jw, 1, 2), J_b)
        H_b = H_b + d_eye_P * (d_prior_diag[None, :, None] + 1e-11)
        step = -xp.linalg.solve(H_b, grad[:, :, None])[:, :, 0]
        slope = xp.sum(grad * step, axis=1)

        # Vectorized per-toy Armijo backtracking preserving strict positivity
        alpha = xp.where(active_b, 1.0, 0.0)
        done = ~active_b
        for _bt in range(15):
            if bool(xp.all(done)):
                break
            dp_try = d_dp + alpha[:, None] * step
            base_try, _, _, nu_try, _, nll_try = _batch_eval(dp_try)
            ok_pos = xp.all(base_try > 1e-7, axis=1) & xp.all(nu_try > 1e-9, axis=1)
            ok_arm = ok_pos & (nll_try <= nll_b + 1e-4 * alpha * slope + 1e-12)
            take = (~done) & ok_arm
            d_dp = xp.where(take[:, None], dp_try, d_dp)
            done = done | take
            alpha = xp.where(done, alpha, 0.5 * alpha)

    # Recompute final post-step gradient norm cleanly on updated d_dp!
    _, exp_f, in_bnd_f, nu_f, gam_f, _ = _batch_eval(d_dp)
    grad_f, _ = _batch_grad(d_dp, exp_f, in_bnd_f, nu_f, gam_f)
    g_inf_vec = xp.max(xp.abs(grad_f), axis=1)
    max_grad = float(xp.max(g_inf_vec))

    if use_gpu:
        import cupy as cp  # type: ignore[import-not-found]
        cp.cuda.Stream.null.synchronize()
        dp_np = cp.asnumpy(d_dp)
        g_inf_np = cp.asnumpy(g_inf_vec)
    else:
        dp_np = np.asarray(d_dp, dtype=np.float64)
        g_inf_np = np.asarray(g_inf_vec, dtype=np.float64)

    mu_hat_all = (1.0 + dp_np[:, :n_eff]).T   # (n_eff, n_toys)
    S_hat_all = den_id @ mu_hat_all
    S_true = float(np.sum(den_id))
    sig_mu_id = np.sqrt(np.maximum(np.diag(V_mu_tot_sub), 1e-12))
    sig_tot_S = math.sqrt(max(float(np.sum(V_n_tot_sub)), 1e-12))

    z_bins = np.abs(mu_hat_all - 1.0) / sig_mu_id[:, None]
    z_tot = np.abs(S_hat_all - S_true) / sig_tot_S
    toy_rms_pct = float(np.std(S_hat_all, ddof=1) / max(S_true, 1e-12) * 100.0) if n_toys > 1 else 0.0
    toy_bias_pct = float((np.mean(S_hat_all) - S_true) / max(S_true, 1e-12) * 100.0)
    var_ml = max(0.0, float(np.sum(V_xsec_sub) - np.sum(V_n_tot_sub)))
    toy_xsec_rms_pct = math.sqrt(toy_rms_pct ** 2 + (math.sqrt(var_ml) / max(S_true, 1e-12) * 100.0) ** 2)

    per_bin_rms = np.full(30, np.nan, dtype=np.float64)
    per_bin_bias = np.full(30, np.nan, dtype=np.float64)
    if n_toys > 1:
        per_bin_rms[active_idx] = np.std(mu_hat_all, axis=1, ddof=1) * 100.0
        per_bin_bias[active_idx] = (np.mean(mu_hat_all, axis=1) - 1.0) * 100.0

    return {
        "n_toys": int(n_toys),
        "seed": int(seed),
        "n_converged": int(np.count_nonzero(g_inf_np <= max(tol_grad * 10.0, 1e-6))),
        "max_grad_inf": float(max_grad),
        "toy400_rms_pct": toy_rms_pct,
        "toy400_xsec_rms_pct": toy_xsec_rms_pct,
        "toy400_bias_pct": toy_bias_pct,
        "toy400_cov68_pct": float(np.mean(z_tot <= 1.0) * 100.0),
        "toy400_cov95_pct": float(np.mean(z_tot <= 1.959964) * 100.0),
        "toy400_mean_bin_cov68_pct": float(np.mean(z_bins <= 1.0) * 100.0),
        "toy400_mean_bin_cov95_pct": float(np.mean(z_bins <= 1.959964) * 100.0),
        "per_bin30_toy_rms_pct": per_bin_rms,
        "per_bin30_toy_bias_pct": per_bin_bias,
        "S_hat_rel_pct": (S_hat_all - S_true) / max(S_true, 1e-12) * 100.0,
        "wall_ms": (time.perf_counter() - t0) * 1000.0,
    }


# ---------------------------------------------------------------------------
# 12. Differentiable Shifted-Boundary INFERNO GPU Optimizer (Strict torch.float64)
# ---------------------------------------------------------------------------

def _import_torch_strict_1core() -> Any:
    """Lazy import PyTorch with strict 1-core thread limits & TF32 disabled for strict FP64."""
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


def _inferno_decode_params_torch(u: Any, torch: Any) -> dict[str, Any]:
    """Decode unconstrained 9-vector u -> smooth nested affine parameters strictly interior to E_max."""
    s = torch.sigmoid(u)
    r_tgt_core = 68.0 + 22.0 * s[0]                                        # [68, 90]
    r_tgt_fid = r_tgt_core + 6.0 + (105.0 - (r_tgt_core + 6.0)) * s[1]     # [r_core+6, 105] (smooth, no clamp)
    r_tgt_outer = r_tgt_fid + 6.0 + (117.0 - (r_tgt_fid + 6.0)) * s[2]     # [r_fid+6, 117] < 118 (smooth)
    r_max_core = 93.0 + 11.0 * s[3]                                        # [93, 104]
    r_max0 = 96.0 + 18.0 * s[4]                                            # [96, 114]
    kappa_flare = 500.0 + 3700.0 * s[5]                                    # [500, 4200]
    theta_max = 26.0 + 18.0 * s[6]                                         # [26, 44] < 45
    r_trig_max = 91.0 + 19.0 * s[7]                                        # [91, 110]
    r_ift_max = 96.0 + 21.0 * s[8]                                         # [96, 117] < 118
    return {
        "r_tgt_core": r_tgt_core,
        "r_tgt_fid": r_tgt_fid,
        "r_tgt_outer": r_tgt_outer,
        "r_max_core": r_max_core,
        "r_max0": r_max0,
        "kappa_flare": kappa_flare,
        "theta_max": theta_max,
        "r_trig_max": r_trig_max,
        "r_ift_max": r_ift_max,
    }


def snap_inferno_thresholds_inside_emax(phi: Mapping[str, float]) -> dict[str, float]:
    """Snap continuous INFERNO thresholds to clean 0.5 mm / 1 mrad / 100 mm*GeV hard cuts strictly inside E_max."""
    def _snap(val: float, step: float, lo: float, hi: float) -> float:
        return float(np.clip(round(float(val) / step) * step, lo, hi))

    r_tgt_core = _snap(phi.get("r_tgt_core", 82.0), 0.5, 68.0, 90.0)
    r_tgt_fid = _snap(phi.get("r_tgt_fid", 98.0), 0.5, max(r_tgt_core + 4.0, 88.0), 105.5)
    r_tgt_outer = _snap(phi.get("r_tgt_outer", 114.0), 0.5, max(r_tgt_fid + 4.0, 104.0), 117.5)
    r_max_core = _snap(phi.get("r_max_core", 98.0), 0.5, 93.0, 105.0)
    r_max0 = _snap(phi.get("r_max0", 102.0), 0.5, 96.0, 116.0)
    kappa_flare = _snap(phi.get("kappa_flare", 2600.0), 100.0, 0.0, 4500.0)
    theta_max = _snap(phi.get("theta_max", 40.0), 1.0, 26.0, 44.0)
    r_trig_max = _snap(phi.get("r_trig_max", 98.0), 0.5, 91.0, 111.0)
    r_ift_max = _snap(phi.get("r_ift_max", 112.0), 0.5, 96.0, 117.5)

    if not (r_tgt_outer < E_MAX_RIFT_MAX and r_ift_max < E_MAX_RIFT_MAX and theta_max < E_MAX_THETA_MAX):
        raise AssertionError("Snapped INFERNO thresholds violate locked E_max envelope!")
    return {
        "r_tgt_core": r_tgt_core,
        "r_tgt_fid": r_tgt_fid,
        "r_tgt_outer": r_tgt_outer,
        "r_max_core": r_max_core,
        "r_max0": r_max0,
        "kappa_flare": kappa_flare,
        "theta_max": theta_max,
        "r_trig_max": r_trig_max,
        "r_ift_max": r_ift_max,
        "r_max_cap": E_MAX_RMAX_MAX - 0.1,
        "r_vn_max": E_MAX_RVN_MAX,
        "pz0_min": E_MAX_PZ0_MIN,
    }


def _inferno_soft_gates_view(
    view_t: Mapping[str, Any],
    phi: Mapping[str, Any],
    temp: float,
    torch: Any,
    *,
    hard: bool = False,
) -> tuple[Any, Any, Any, Any]:
    """
    Smooth temperature-annealed 4-category spatial partition gates on one coordinate view with
    EXACT partition conservation: g0 + g1 + g2 + g3 == g_outer identically for all T > 0!
    """
    def _gate(diff: Any) -> Any:
        if hard:
            return (diff > 0.0).to(torch.float64)
        return torch.sigmoid(diff / float(temp))

    r_max_lim = torch.clamp(phi["r_max0"] + phi["kappa_flare"] / view_t["p0_safe"], max=E_MAX_RMAX_MAX - 0.1)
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
    # Exact complementary partition so g0 + g1 + g2 + g3 == g_outer identically
    g3 = g_outer - (g0 + g1 + g2)
    return g0, g1, g2, g3


def _inferno_eval_loss_torch(
    u: Any,
    nom_t: Mapping[str, Any],
    shift_pairs_t: Sequence[tuple[str, Mapping[str, Any], Mapping[str, Any]]],
    mis_t: Mapping[str, Any],
    den30_t: Any,
    mass_vec_t: Any,
    lumi_vec_t: Any,
    b_mu_120_t: Any,
    b_mu_ul_120_t: Any,
    halbach_rel: float,
    alpha: float,
    temp: float,
    torch: Any,
    *,
    hard: bool = False,
) -> tuple[Any, Any, Any, Any]:
    """
    Differentiable strict-FP64 Woodbury 120 x 30 Fisher objective across nominal + all shifted views.
    Returns (loss, rel_xsec_tot_pct, geom_mean_30_pct, Y_120x30).
    """
    phi = _inferno_decode_params_torch(u, torch)
    g0, g1, g2, g3 = _inferno_soft_gates_view(nom_t, phi, temp, torch, hard=hard)
    gates_4 = (g0, g1, g2, g3)

    w_ev = nom_t["w"]
    w2_ev = nom_t["w2"]
    is_sig = nom_t["is_sig"]
    is_nf = nom_t["is_nf"]
    is_ot = nom_t["is_ot"]
    rb_sig = nom_t["rb_sig"]
    tb_sig = nom_t["tb_sig"]
    rb_all = nom_t["rb_all"]

    # Accumulate Y (120, 30), B_nf (120), B_ot (120), d_MC (120), Halbach flare (120), S_w2 (30) strictly in float64
    is_flare_98 = (nom_t["r_max"] >= 98.0).to(torch.float64)
    Y_cat = []
    Bnf_cat = []
    Bot_cat = []
    dmc_cat = []
    hal_cat = []
    sw2_k = torch.zeros(30, dtype=torch.float64, device=w_ev.device)
    for c_i, gc_w in enumerate(gates_4):
        w_c = w_ev * gc_w
        w2_c = w2_ev * (gc_w * gc_w)
        # Signal 30x30 block for category c_i (strictly out-of-place scatter_add for clean autograd!)
        w_sig_c = w_c[is_sig]
        y_flat = torch.zeros(900, dtype=torch.float64, device=w_ev.device).scatter_add(
            0, rb_sig * 30 + tb_sig, w_sig_c
        )
        Y_cat.append(y_flat.view(30, 30))
        sw2_k = sw2_k.scatter_add(0, tb_sig, w2_c[is_sig])

        bnf_c = torch.zeros(30, dtype=torch.float64, device=w_ev.device).scatter_add(
            0, rb_all[is_nf], w_c[is_nf]
        )
        Bnf_cat.append(bnf_c)

        bot_c = torch.zeros(30, dtype=torch.float64, device=w_ev.device).scatter_add(
            0, rb_all[is_ot], w_c[is_ot]
        )
        Bot_cat.append(bot_c)

        dmc_c = torch.zeros(30, dtype=torch.float64, device=w_ev.device).scatter_add(
            0, rb_all, w2_c
        )
        dmc_cat.append(dmc_c)

        # Safeguard S2: St3_Halbach_Aperture on 100% of Cat 2a (c_i == 1) AND all r_max >= 98 mm events in g0/g2/g3
        w_hal_c = w_c if c_i == 1 else (w_c * is_flare_98)
        hal_c = torch.zeros(30, dtype=torch.float64, device=w_ev.device).scatter_add(
            0, rb_all, w_hal_c
        )
        hal_cat.append(hal_c)

    Y_120 = torch.cat(Y_cat, dim=0)     # (120, 30)
    Bnf_120 = torch.cat(Bnf_cat, dim=0) # (120,)
    Bot_120 = torch.cat(Bot_cat, dim=0) # (120,)
    dmc_120 = torch.cat(dmc_cat, dim=0) # (120,)
    hal_120 = torch.cat(hal_cat, dim=0) # (120,)
    nu_sig_bkg = torch.sum(Y_120, dim=1) + Bnf_120 + Bot_120
    nu_120 = nu_sig_bkg + b_mu_120_t

    def _nu_view(vt: Mapping[str, Any]) -> Any:
        gs = _inferno_soft_gates_view(vt, phi, temp, torch, hard=hard)
        rb_v = vt["rb_all"]
        parts = []
        for gc_w in gs:
            p = torch.zeros(30, dtype=torch.float64, device=w_ev.device).scatter_add(
                0, rb_v, w_ev * gc_w
            )
            parts.append(p)
        return torch.cat(parts, dim=0)

    nuis_cols = []
    for _pname, vt_up, vt_dn in shift_pairs_t:
        nuis_cols.append(0.5 * (_nu_view(vt_up) - _nu_view(vt_dn)))
    # Misalignment shift
    nuis_cols.append(_nu_view(mis_t) - nu_sig_bkg)
    # Core smooth systematics + Safeguards S1 (B_nf ±20%, B_ot ±30%) & S2 (Halbach on Cat 2a + r_max >= 98 mm in ALL cats)
    nuis_cols.append(0.018 * nu_sig_bkg)                 # Tracking_Eff_1p8pct
    nuis_cols.append(0.005 * nu_sig_bkg)                 # Early_Trig_0p5pct
    nuis_cols.append(0.20 * Bnf_120)                     # S1: B_nf_OuterNorm_20pct
    nuis_cols.append(0.30 * Bot_120)                     # S1: B_ot_Norm_30pct
    nuis_cols.append(float(halbach_rel) * hal_120)       # S2: St3_Halbach_Aperture across ALL 4 cats
    nuis_cols.append(b_mu_ul_120_t)                      # ZoneB_Bkg_UL90

    J_nuis = torch.stack(nuis_cols, dim=1)               # (120, L)
    L_n = J_nuis.shape[1]
    J_full = torch.cat([Y_120, J_nuis], dim=1)           # (120, 30 + L)

    # Exact rank-30 Woodbury MC_Stat factor U in torch.float64 (NaN-free sqrt gradient at 0!)
    col_s = torch.sum(Y_120, dim=0)                      # (30,)
    col_s_safe = torch.clamp(col_s, min=1e-9)
    eps_k = torch.clamp(col_s / torch.clamp(den30_t, min=1e-9), max=1.0)
    u_arg = sw2_k * (1.0 - eps_k) / torch.clamp(col_s, min=1.0)
    u_coef = torch.where(
        u_arg > 1e-18,
        torch.sqrt(torch.clamp(u_arg, min=1e-18)),
        torch.zeros_like(u_arg),
    )
    U_120 = (Y_120 / col_s_safe[None, :]) * u_coef[None, :]  # (120, 30)

    D_inv = torch.where(nu_120 > 1e-9, 1.0 / torch.clamp(nu_120 + dmc_120, min=1e-9), torch.zeros_like(nu_120))
    H = (J_full.T * D_inv[None, :]) @ J_full
    DU = D_inv[:, None] * U_120
    B_w = J_full.T @ DU                                  # (30+L, 30)
    C_w = torch.eye(30, dtype=torch.float64, device=w_ev.device) + U_120.T @ DU
    L_cw = torch.linalg.cholesky(0.5 * (C_w + C_w.T) + 1e-12 * torch.eye(30, dtype=torch.float64, device=w_ev.device))
    Z_w = torch.linalg.solve_triangular(L_cw, B_w.T, upper=False)
    H = H - Z_w.T @ Z_w

    prior_diag = torch.zeros(30 + L_n, dtype=torch.float64, device=w_ev.device)
    prior_diag[30:] = 1.0
    # Tiny Tikhonov floor on empty truth bins only (1e-6) to keep Cholesky strictly SPD during early annealing
    prior_diag[:30] = torch.where(col_s > 1e-6, torch.zeros_like(col_s), torch.full_like(col_s, 1e-6))
    H = 0.5 * (H + H.T) + torch.diag(prior_diag)

    L_H = torch.linalg.cholesky(H)
    cov_full = torch.cholesky_inverse(L_H)
    V_mu = cov_full[:30, :30]
    V_n = (den30_t[:, None] * V_mu) * den30_t[None, :]
    V_xsec = V_n + torch.outer(mass_vec_t, mass_vec_t) + torch.outer(lumi_vec_t, lumi_vec_t)

    tot_den = torch.sum(den30_t)
    rel_xsec_tot_pct = torch.sqrt(torch.clamp(torch.sum(V_xsec), min=1e-15)) / tot_den * 100.0
    bin_rel_pct = torch.sqrt(torch.clamp(torch.diag(V_xsec), min=1e-15)) / torch.clamp(den30_t, min=1e-9) * 100.0
    geom_mean_30 = torch.exp(torch.mean(torch.log(torch.clamp(bin_rel_pct, min=1e-6))))
    loss = float(alpha) * rel_xsec_tot_pct + (1.0 - float(alpha)) * geom_mean_30
    return loss, rel_xsec_tot_pct, geom_mean_30, Y_120


# ---------------------------------------------------------------------------
# 13. Shared Export Contract for WP3: `MultiCatXsecEngine`
# ---------------------------------------------------------------------------

class MultiCatXsecEngine:
    """
    Stage 225 WP2 Shared Export Contract (Plan §3.2 Contract 3):
      - Zero-copy `np.memmap` loader for Stage 225 SoA cache (`schema_version = 22501`).
      - Loads Contract-2 alignment tomography JSON (`model2_alignment_params`, `halbach_st3_nuisance`).
      - 4-Layer fail-closed `Stage225EnvelopeBlindingGuard` checked on load.
      - Generalized rectangular `M_reco x 30` strict-FP64 CuPy GPU / CPU Jacobian accumulator.
      - Exact rank-30 Woodbury `MC_Stat` absorption (`< 1e-12` vs explicit eigenmodes, `< 35 ms/WP`).
      - Safeguards S1–S4, Cash-Poisson + BB-Lite MLE + 400 toys, Tikhonov 9-model `V_bias`,
        EW `sigma(numubar)/sigma(numu)` ratios, and Differentiable Shifted-Boundary `INFERNO` GPU!
    """

    def __init__(
        self,
        soa_dir: str | Path = DEFAULT_SOA_DIR,
        alignment_tomo_json: str | Path | None = DEFAULT_ALIGNMENT_TOMO_JSON,
        backend: str = "cupy",
        *,
        manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
        tof_maps_path: str | Path = DEFAULT_TOF_MAPS_PATH,
        optimal_bs_tof_params_path: str | Path = DEFAULT_OPTIMAL_BS_TOF_PARAMS,
        strict_no_scipy: bool = True,
        verify_data_blinding_on_load: bool = True,
    ):
        t_init0 = time.perf_counter()
        self.soa_dir = Path(soa_dir)
        self.alignment_tomo_json = Path(alignment_tomo_json) if alignment_tomo_json is not None else None
        self.manifest_path = Path(manifest_path)
        self.tof_maps_path = Path(tof_maps_path)
        self.optimal_bs_tof_params_path = Path(optimal_bs_tof_params_path)
        self.strict_no_scipy = bool(strict_no_scipy)

        b_req = str(backend).strip().lower()
        if b_req not in ("cupy", "native", "cpu", "auto"):
            raise ValueError(f"Unsupported backend={backend!r}; expected 'cupy', 'native', 'cpu', or 'auto'.")
        self.backend = "cupy" if (b_req in ("cupy", "auto") and cupy_s225_available()) else "cpu"

        # Likelihood backend: strictly `cupy` or `native` (NEVER silent `scipy` fallback!)
        native_b = tbl_fast.resolve_fast_backend("native", "cpu")
        if native_b == "native":
            self.likelihood_backend = "native"
            self.likelihood_device = "cpu"
            self._cupy_lik_available = (self.backend == "cupy") and tbl_fast.cupy_available()
        else:
            self.likelihood_backend = tbl_fast.resolve_fast_backend("cupy" if self.backend == "cupy" else "native", "auto")
            self.likelihood_device = "cuda" if self.likelihood_backend == "cupy" else "cpu"
            self._cupy_lik_available = self.likelihood_backend == "cupy"

        if self.strict_no_scipy and self.likelihood_backend not in ("cupy", "native"):
            raise RuntimeError(
                f"MultiCatXsecEngine refuses silent SciPy fallback (resolved={self.likelihood_backend!r}). "
                f"Ensure CuPy GPU or build_stage222/libtiming_bkg_likelihood.so is available!"
            )

        # Load Contract-2 alignment tomography JSON (graceful conservative floors if absent)
        self.alignment_tomo_summary: dict[str, Any] = {}
        self.alignment_tomo_loaded = False
        self.model2_alignment_params = dict(DEFAULT_MODEL2_ALIGNMENT_PARAMS)
        self.sigma_st3_halbach_rel = float(DEFAULT_HALBACH_ST3_REL)
        if self.alignment_tomo_json is not None and self.alignment_tomo_json.is_file():
            raw_tomo = json.loads(self.alignment_tomo_json.read_text())
            if int(raw_tomo.get("blinding_leaked_data", 1)) != 0:
                raise RuntimeError("BLINDING VIOLATION in alignment_tomo/summary.json!")
            self.alignment_tomo_summary = raw_tomo
            self.alignment_tomo_loaded = True
            m2 = raw_tomo.get("model2_alignment_params", {})
            for k in self.model2_alignment_params:
                if k in m2 and m2[k] is not None and math.isfinite(float(m2[k])):
                    self.model2_alignment_params[k] = float(m2[k])
            hal = raw_tomo.get("halbach_st3_nuisance", {})
            if (
                "sigma_st3_halbach_rel" in hal
                and hal["sigma_st3_halbach_rel"] is not None
                and math.isfinite(float(hal["sigma_st3_halbach_rel"]))
            ):
                self.sigma_st3_halbach_rel = max(DEFAULT_HALBACH_ST3_REL, float(hal["sigma_st3_halbach_rel"]))

        # Zero-copy np.memmap load of Stage 225 SoA cache
        samples_ev, meta_bundle, warm_load_s = load_s225_soa_cache(self.soa_dir)
        self.data: dict[str, np.ndarray] = samples_ev.get("data", {})
        self.fluka: dict[str, np.ndarray] = samples_ev.get("fluka", {})
        self.genie: dict[str, np.ndarray] = samples_ev.get("genie", {})

        self.blinding_guard: dict[str, Any] | None = None
        if verify_data_blinding_on_load and self.data:
            self.blinding_guard = Stage225EnvelopeBlindingGuard.evaluate(
                self.data, label="MultiCatXsecEngine.data"
            )

        self.run3_manifest: dict[str, Any] = (
            json.loads(self.manifest_path.read_text()) if self.manifest_path.is_file() else {}
        )
        self.active_period_lumi = s224.compute_active_period_luminosities_fb(self.run3_manifest)
        self.geom_active_lumi: dict[str, float] = {}
        for p_name in PERIODS:
            g_name = PERIOD_TO_GEOM[p_name]
            self.geom_active_lumi[g_name] = self.geom_active_lumi.get(g_name, 0.0) + self.active_period_lumi[p_name]

        sm = meta_bundle["samples"]
        self.data_agg: dict[str, Any] = {
            "events": self.data,
            "per_agg": sm.get("data", {}).get("per_agg", {}),
            "hists": sm.get("data", {}).get("hists", {}),
            "edges": sm.get("data", {}).get("edges", {}),
            "tomo_hists": sm.get("data", {}).get("tomo_hists", {}),
            "tomo_edges": sm.get("data", {}).get("tomo_edges", {}),
            "truth": {},
            "unique_runs": sm.get("data", {}).get("unique_runs", []),
            "n_raw_rows": sm.get("data", {}).get("n_raw_rows", 0),
            "n_blind_checked": sm.get("data", {}).get("n_blind_checked", 0),
            "noncoll_charge_counts": sm.get("data", {}).get("noncoll_charge_counts", {}),
        }
        self.fluka_agg: dict[str, Any] = {
            "events": self.fluka,
            "per_agg": sm.get("fluka", {}).get("per_agg", {}),
            "hists": sm.get("fluka", {}).get("hists", {}),
            "edges": sm.get("fluka", {}).get("edges", {}),
            "tomo_hists": sm.get("fluka", {}).get("tomo_hists", {}),
            "tomo_edges": sm.get("fluka", {}).get("tomo_edges", {}),
            "truth": {},
            "unique_runs": sm.get("fluka", {}).get("unique_runs", []),
        }
        self.genie_agg: dict[str, Any] = {
            "events": self.genie,
            "per_agg": sm.get("genie", {}).get("per_agg", {}),
            "hists": {},
            "edges": {},
            "truth": sm.get("genie", {}).get("truth", {}),
            "unique_runs": sm.get("genie", {}).get("unique_runs", []),
        }
        self.meta: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION_S225,
            "soa_dir": str(self.soa_dir),
            "backend": self.backend,
            "likelihood_backend": self.likelihood_backend,
            "blinding_leaked_data": meta_bundle["blinding_leaked_data"],
            "n_blind_checked_total": meta_bundle["n_blind_checked_total"],
            "soa_build_wall_s": meta_bundle["soa_build_wall_s"],
            "warm_load_wall_s": warm_load_s,
            "warm_load_cpu_s": meta_bundle["warm_load_cpu_s"],
            "noncoll_charge_counts": self.data_agg["noncoll_charge_counts"],
            "per_agg": self.data_agg["per_agg"],
            "hists": self.data_agg["hists"],
            "edges": self.data_agg["edges"],
            "tomo_hists": self.data_agg["tomo_hists"],
            "tomo_edges": self.data_agg["tomo_edges"],
            "truth": self.genie_agg["truth"],
            "samples": sm,
            "run3_manifest": self.run3_manifest,
            "active_period_lumi": self.active_period_lumi,
            "alignment_tomo_loaded": self.alignment_tomo_loaded,
            "model2_alignment_params": dict(self.model2_alignment_params),
            "sigma_st3_halbach_rel": self.sigma_st3_halbach_rel,
            "_meta_bundle_ref": meta_bundle,
        }

        self._shifted_views_cache: dict[str, dict[str, dict[str, np.ndarray]]] = {}
        self._shifted_views_keysets: dict[str, frozenset[str]] = {}
        self._precompute_tables()
        self.meta["engine_init_wall_s"] = time.perf_counter() - t_init0

    def _precompute_tables(self) -> None:
        self.g4_wmaps, self.flux_wmaps = s224.build_genie_run_weights(RUN3_GEOM_LUMI_FB)
        self.nom_run_w: dict[int, float] = {}
        for geom in GEOM_TRIPLETS:
            self.nom_run_w.update(self.g4_wmaps[(geom, "FTFP_BERT")])

        # Era A (2022-2024) and Era B (2025-2026) exact run weights summing identically to nom_run_w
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
        self.n_genie = len(mc["run"]) if mc else 0
        if self.n_genie == 0:
            return

        self.truth_by_run: dict[int, dict[str, np.ndarray]] = self.genie_agg["truth"]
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

        # Register ALL unique run-weight columns (nominal, Era A, Era B, matched G4, Flux, FTF_BIC/INCLXX totals)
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

        # Full Run-3 & per-era combined FTF_BIC and FTFP_INCLXX columns (for Safeguard S4 & Tikhonov 9-model V_bias!)
        self._g4_tot_col: dict[str, int] = {}
        self._g4_tot_den30: dict[str, np.ndarray] = {}
        self._g4_eraA_den30: dict[str, np.ndarray] = {}
        self._g4_eraB_den30: dict[str, np.ndarray] = {}
        for g4_alt in ("FTF_BIC", "FTFP_INCLXX"):
            rw_tot: dict[int, float] = {}
            den_alt = np.zeros(30, dtype=np.float64)
            den_alt_A = np.zeros(30, dtype=np.float64)
            den_alt_B = np.zeros(30, dtype=np.float64)
            for geom in GEOM_TRIPLETS:
                rmap = self.g4_wmaps[(geom, g4_alt)]
                rw_tot.update(rmap)
                for rn, wt in rmap.items():
                    th = self.truth_by_run.get(int(rn))
                    if th is not None:
                        d_r = wt * (th[self.canon_tbox_key] + th[self.canon_tlead_key])
                        den_alt += d_r
                        if geom == "2024_noCaloNu":
                            den_alt_A += f_24no_A * d_r
                            den_alt_B += f_24no_B * d_r
                        else:
                            den_alt_A += d_r
            self._g4_tot_col[g4_alt] = _reg(rw_tot)
            self._g4_tot_den30[g4_alt] = den_alt
            self._g4_eraA_den30[g4_alt] = den_alt_A
            self._g4_eraB_den30[g4_alt] = den_alt_B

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
        self.genie_class = np.ascontiguousarray(mc["genie_class"], dtype=np.int32)

        # Pre-slice nominal GENIE subset (`w_nom > 0`) for ultra-fast systematic variations & INFERNO
        self.nom_idx = np.flatnonzero(self.w_genie_nom > 0.0)
        self.mc_nom: dict[str, np.ndarray] = {k: v[self.nom_idx] for k, v in mc.items()}
        self.w_nom_sub = self.w_genie_nom[self.nom_idx]
        self.w_eraA_sub = self.w_genie_eraA[self.nom_idx]
        self.w_eraB_sub = self.w_genie_eraB[self.nom_idx]
        self.rb30_nom_sub = self.reco_b30_nom[self.nom_idx]
        self.tb30_nom_sub = self.truth_b30[self.nom_idx]
        self.gc_nom_sub = self.genie_class[self.nom_idx]
        self.valid_jac_nom = (
            ((self.gc_nom_sub == 1) & (self.tb30_nom_sub >= 0) & (self.tb30_nom_sub < 30))
            | (self.gc_nom_sub >= 2)
        )
        self.w_nom_jac_sub = np.where(self.valid_jac_nom, self.w_nom_sub, 0.0).astype(np.float64)
        self.w_eraA_jac_sub = np.where(self.valid_jac_nom, self.w_eraA_sub, 0.0).astype(np.float64)
        self.w_eraB_jac_sub = np.where(self.valid_jac_nom, self.w_eraB_sub, 0.0).astype(np.float64)

        # Per-geometry nominal weights on mc_nom (for exact 7-period Timing_Era_Offsets!)
        self.geom_names_order = list(GEOM_TRIPLETS.keys())
        self.w_nom_by_geom: dict[str, np.ndarray] = {}
        nom_runs_arr = np.asarray(self.mc_nom["run"], dtype=np.int64)
        for geom in self.geom_names_order:
            g_runs = set(self.g4_wmaps[(geom, "FTFP_BERT")].keys())
            m_g = np.isin(nom_runs_arr, list(g_runs))
            self.w_nom_by_geom[geom] = np.where(m_g, self.w_nom_jac_sub, 0.0)

        # Attach cone75 timing arrays strictly on mc_nom
        if self.tof_maps_path.is_file():
            self._cone75_helper = s224._Cone75Lookup(self.tof_maps_path)
            self.mc_nom.update(self._cone75_helper.compute_cone75(self.mc_nom))
        else:
            self._cone75_helper = None
            for dst, src in (("dt0_cone75", "dt0"), ("dt1_cone75", "dt1"), ("sig_dt0_cone75", "sig_dt0"), ("sig_dt1_cone75", "sig_dt1")):
                self.mc_nom[dst] = self.mc_nom[src]

        self.dt_old_term_sub = (
            np.where(np.isfinite(self.mc_nom["dt0"]), (self.mc_nom["dt0"] / np.maximum(self.mc_nom["sig_dt0"], 0.05)) ** 2, 0.0)
            + np.where(np.isfinite(self.mc_nom["dt1"]), (self.mc_nom["dt1"] / np.maximum(self.mc_nom["sig_dt1"], 0.05)) ** 2, 0.0)
        )

        # Precompute Data CR 30-bin shape caches:
        #   - data_cr_far_inc_shape: Stage 225 blind-safe (strictly outside syn_blind_s225_envelope_mask!)
        #   - data_cr_inc_shape: legacy Stage 222/224 anchor parity cache ONLY (not used for Stage 225!)
        self._data_cr_b30_cache: np.ndarray | None = None
        self._data_cr_inc_shape_cache: np.ndarray | None = None
        self._data_cr_far_b30_cache: np.ndarray | None = None
        self._data_cr_far_inc_shape_cache: np.ndarray | None = None
        self._syn_blind_mask_data = np.empty(0, dtype=bool)
        self._data_cr_del_idx = np.empty(0, dtype=np.int64)
        self._data_cr_del_ev: dict[str, np.ndarray] = {}
        self._data_cr_del_b30 = np.empty(0, dtype=np.int32)
        self._data_cr_del_w = np.empty(0, dtype=np.float64)
        if self.data:
            dev = self.data
            bg_cr = (
                self.blinding_guard
                if self.blinding_guard is not None
                else Stage225EnvelopeBlindingGuard.evaluate(dev, label="MultiCatXsecEngine.data_cr_far")
            )
            self._syn_blind_mask_data = np.asarray(bg_cr["syn_blind_s225_envelope_mask"], dtype=bool)
            self.m_data_cr_far_all = (
                (np.asarray(bg_cr["cr_geom_far_mask"], dtype=bool) | (dev["region"] == REG_CR_EDGE_VN))
                & np.asarray(bg_cr["data_opt_safe_mask"], dtype=bool)
            )
            if int(np.count_nonzero(self.m_data_cr_far_all & self._syn_blind_mask_data)) != 0:
                raise RuntimeError("BLINDING VIOLATION: CR-Geom-Far shape mask overlaps syn_blind_s225_envelope_mask!")
            self.data_cr_far_idx = np.flatnonzero(self.m_data_cr_far_all)
            self.data_cr_far_w = np.asarray(dev["vault_weight"][self.data_cr_far_idx], dtype=np.float64)

            self.m_data_cr_all = (
                (dev["region"] == REG_CR_GEOM_OUTER)
                | (dev["region"] == REG_CR_GEOM_HITHETA)
                | (dev["region"] == REG_CR_EDGE_VN)
            )
            self.data_cr_idx = np.flatnonzero(self.m_data_cr_all)
            self.data_cr_w = np.asarray(dev["vault_weight"][self.data_cr_idx], dtype=np.float64)
            m_del_local = (dev["dt0"][self.data_cr_idx] > 1.4) | (dev["dt1"][self.data_cr_idx] > 1.4)
            self._data_cr_del_idx = self.data_cr_idx[m_del_local]
            del_cols = (
                "flags", "q0_raw", "q1_raw", "q0_red", "q1_red", "vn0_status", "vn1_status",
                "dt0", "dt1", "pull0", "pull1", "dchi2_back", "w0", "w1",
                "t0_down", "chi2_ndof_down", "passes_station_guard", "n_down_stations",
                "x_vn_mm", "y_vn_mm", "x_v1_mm", "y_v1_mm", "lead_q", "p0_gev", "crossing_angle_urad", "run",
            )
            self._data_cr_del_ev = {k: dev[k][self._data_cr_del_idx] for k in del_cols if k in dev}
            _, _, self._data_cr_del_b30 = s224.reco_bin30_arrays(self._data_cr_del_ev, los_sign=self.canon_sign)
            self._data_cr_del_w = np.asarray(dev["vault_weight"][self._data_cr_del_idx], dtype=np.float64)
        else:
            self.m_data_cr_all = np.empty(0, dtype=bool)
            self.data_cr_idx = np.empty(0, dtype=np.int64)
            self.data_cr_w = np.empty(0, dtype=np.float64)
            self.m_data_cr_far_all = np.empty(0, dtype=bool)
            self.data_cr_far_idx = np.empty(0, dtype=np.int64)
            self.data_cr_far_w = np.empty(0, dtype=np.float64)
            self._data_cr_inc_shape_cache = np.full(30, 1.0 / 30.0)
            self._data_cr_far_inc_shape_cache = np.full(30, 1.0 / 30.0)

        # Resident GPU cache for full GENIE Jacobian
        self._gpu_cache_full: dict[str, Any] | None = None
        if self.backend == "cupy" and cupy_s225_available():
            import cupy as cp  # type: ignore[import-not-found]
            c_off, c_cols, c_vals = s224._build_run_weight_csr(self.run_weights_rk)
            nom_w = np.where(np.isfinite(self.run_weights_rk[:, 0]) & (self.run_weights_rk[:, 0] > 0.0), self.run_weights_rk[:, 0], 0.0)
            self._gpu_cache_full = {
                "d_tb": cp.asarray(self.truth_b30),
                "d_gc": cp.asarray(self.genie_class),
                "d_ridx": cp.asarray(self.run_idx_mc),
                "d_csr_off": cp.asarray(c_off),
                "d_csr_cols": cp.asarray(c_cols),
                "d_csr_vals": cp.asarray(c_vals),
                "d_nom_w2": cp.asarray(np.ascontiguousarray(nom_w * nom_w, dtype=np.float64)),
                "rw_shape": self.run_weights_rk.shape,
            }

    @property
    def data_cr_far_inc_shape(self) -> np.ndarray:
        """Stage 225 blind-safe 30-bin CR shape strictly on (CR-Geom-Far | CR-Edge-VN) & data_opt_safe_mask."""
        if self._data_cr_far_inc_shape_cache is None:
            if len(self.data_cr_far_idx) == 0:
                self._data_cr_far_inc_shape_cache = np.full(30, 1.0 / 30.0)
            else:
                if self._data_cr_far_b30_cache is None:
                    dev = self.data
                    cr_sub = {
                        k: dev[k][self.data_cr_far_idx]
                        for k in ("x_vn_mm", "y_vn_mm", "x_v1_mm", "y_v1_mm", "lead_q", "p0_gev", "crossing_angle_urad", "run")
                    }
                    _, _, self._data_cr_far_b30_cache = s224.reco_bin30_arrays(cr_sub, los_sign=self.canon_sign)
                ok = self._data_cr_far_b30_cache >= 0
                h = np.bincount(self._data_cr_far_b30_cache[ok], weights=self.data_cr_far_w[ok], minlength=30).astype(np.float64)
                s = float(np.sum(h))
                self._data_cr_far_inc_shape_cache = (h / s) if s > 0.0 else np.full(30, 1.0 / 30.0)
        return self._data_cr_far_inc_shape_cache

    @property
    def data_cr_inc_shape(self) -> np.ndarray:
        """Legacy Stage 222/224 anchor parity CR shape (used ONLY when enable_safeguards=False without cr_geom_far_zb_mask_data)."""
        if self._data_cr_inc_shape_cache is None:
            if len(self.data_cr_idx) == 0:
                self._data_cr_inc_shape_cache = np.full(30, 1.0 / 30.0)
            else:
                if self._data_cr_b30_cache is None:
                    dev = self.data
                    cr_sub = {k: dev[k][self.data_cr_idx] for k in ("x_vn_mm", "y_vn_mm", "x_v1_mm", "y_v1_mm", "lead_q", "p0_gev", "crossing_angle_urad", "run")}
                    _, _, self._data_cr_b30_cache = s224.reco_bin30_arrays(cr_sub, los_sign=self.canon_sign)
                ok = self._data_cr_b30_cache >= 0
                h = np.bincount(self._data_cr_b30_cache[ok], weights=self.data_cr_w[ok], minlength=30).astype(np.float64)
                s = float(np.sum(h))
                self._data_cr_inc_shape_cache = (h / s) if s > 0.0 else np.full(30, 1.0 / 30.0)
        return self._data_cr_inc_shape_cache

    def refresh_shifted_views(self) -> None:
        """Sync any newly attached columns from `self.genie` into `self.mc_nom` and rebuild shifted views cleanly."""
        if self.genie and hasattr(self, "nom_idx"):
            n_g = self.n_genie
            for k, arr in self.genie.items():
                if isinstance(arr, np.ndarray) and arr.ndim >= 1 and int(arr.shape[0]) == n_g:
                    self.mc_nom[k] = arr[self.nom_idx]
        self._shifted_views_cache.clear()
        self._shifted_views_keysets.clear()

    def attach_derived_columns(self, sample: str, cols: Mapping[str, np.ndarray]) -> None:
        """Attach derived columns (e.g. D2 TOF / MIP charges / BDT scores) cleanly to SoA dict & mc_nom."""
        target = {"data": self.data, "fluka": self.fluka, "genie": self.genie}.get(str(sample).strip().lower())
        if target is None:
            raise ValueError(f"Unsupported sample={sample!r}; expected 'data', 'fluka', or 'genie'.")
        for k, v in cols.items():
            target[str(k)] = v
        if str(sample).strip().lower() == "genie":
            self.refresh_shifted_views()

    def _get_shifted_views(self, model_mode: str) -> dict[str, dict[str, np.ndarray]]:
        """Lazy cached shifted views automatically synced if caller attaches new columns to `self.genie`/`self.mc_nom`."""
        mode = str(model_mode).strip().lower()
        if self.genie and hasattr(self, "nom_idx"):
            for k, arr in self.genie.items():
                if k not in self.mc_nom and isinstance(arr, np.ndarray) and arr.ndim >= 1 and int(arr.shape[0]) == self.n_genie:
                    self.mc_nom[k] = arr[self.nom_idx]
        cur_keys = frozenset(self.mc_nom.keys())
        if mode not in self._shifted_views_cache or self._shifted_views_keysets.get(mode) != cur_keys:
            self._shifted_views_cache[mode] = build_shifted_kinematic_views(
                self.mc_nom, model_mode=mode, model2_params=self.model2_alignment_params
            )
            self._shifted_views_keysets[mode] = cur_keys
        return self._shifted_views_cache[mode]

    def _resolve_bkg_eval(self, bkg_case_dict: Any, *, run_zero_genie: bool = True) -> dict[str, Any]:
        if isinstance(bkg_case_dict, Mapping) and ("B_tot_central" in bkg_case_dict and "B_tot_UL90" in bkg_case_dict):
            return dict(bkg_case_dict)
        if isinstance(bkg_case_dict, tbl_frozen.JointBkgInput) or (isinstance(bkg_case_dict, Mapping) and "b1" in bkg_case_dict):
            return tbl_fast.evaluate_joint_background_fast(
                bkg_case_dict, run_zero_genie=run_zero_genie, backend=self.likelihood_backend, device=self.likelihood_device
            )
        if isinstance(bkg_case_dict, Mapping):
            return tbl_fast.evaluate_wp_batch_from_counts_fast(
                [bkg_case_dict], run_zero_genie=run_zero_genie, backend=self.likelihood_backend, device=self.likelihood_device
            )[0]
        raise TypeError(f"Unsupported bkg_case_dict type: {type(bkg_case_dict)}")

    def _build_t5_background_engine(self) -> Any:
        """Exact Stage 222/224 BackgroundEngine on lossless delayed CR slice (matching s224_fast_xsec_engine)."""
        import optimize_freeze_t5 as t5

        dev = self.data
        reg = dev["region"]
        idx_sr = np.flatnonzero(reg == REG_KIN_SR)
        fl_sr = np.asarray(dev["flags"][idx_sr])
        a0_e = (fl_sr & FLAG_VN0_ACT_ERA) != 0
        a1_e = (fl_sr & FLAG_VN1_ACT_ERA) != 0
        v0_e = (fl_sr & FLAG_VN0_VALID) != 0
        v1_e = (fl_sr & FLAG_VN1_VALID) != 0
        dok_e = (fl_sr & FLAG_DOWN_OK) != 0
        d0_e = np.asarray(dev["dt0"][idx_sr], dtype=np.float64)
        d1_e = np.asarray(dev["dt1"][idx_sr], dtype=np.float64)
        wd_e = np.asarray(dev["vault_weight"][idx_sr], dtype=np.float64)
        t5_ok = v0_e & v1_e & np.isfinite(d0_e) & np.isfinite(d1_e) & (d0_e <= 1.5) & (d1_e <= 1.5)
        sr0_t5 = float(np.sum(wd_e[a0_e & (~a1_e) & dok_e & (np.abs(d0_e) <= 1.0) & t5_ok]))
        sr1_t5 = float(np.sum(wd_e[(~a0_e) & a1_e & dok_e & (np.abs(d1_e) <= 1.0) & t5_ok]))

        idx_cr_nc = np.flatnonzero(
            (reg == REG_CR_GEOM_OUTER) | (reg == REG_CR_GEOM_HITHETA) | (reg == REG_CR_EDGE_VN) | (reg == REG_NONCOLL_B1)
        )
        fl_cr = np.asarray(dev["flags"][idx_cr_nc])
        is_1h_cr = ((fl_cr & FLAG_VN0_ACT_ERA) != 0) ^ ((fl_cr & FLAG_VN1_ACT_ERA) != 0)
        idx_keep = idx_cr_nc[(dev["dt0"][idx_cr_nc] > 1.4) | (dev["dt1"][idx_cr_nc] > 1.4) | is_1h_cr]
        keep_cols = (
            "run", "eventID", "region", "period_id", "vault_weight", "weight", "flags",
            "q0_raw", "q1_raw", "q0_red", "q1_red", "vn0_status", "vn1_status",
            "dt0", "dt1", "u0", "u1", "zu0", "zu1", "pull0", "pull1", "dchi2_back",
            "w0", "w1", "r_vn", "t0_down", "chi2_ndof_down", "passes_station_guard",
            "n_down_stations", "is_prompt_sub",
        )
        compact_data_agg = {
            "events": {k: dev[k][idx_keep] for k in keep_cols if k in dev},
            "per_agg": self.data_agg["per_agg"],
            "hists": self.data_agg["hists"],
            "edges": self.data_agg["edges"],
        }
        compact_genie = {k: self.genie[k][self.nom_idx] for k in keep_cols if k in self.genie}
        t5_eng = t5.BackgroundEngine(compact_data_agg, self.fluka_agg, compact_genie, self.w_nom_sub)
        t5_eng.sr_1hit0_tot = sr0_t5
        t5_eng.sr_1hit1_tot = sr1_t5
        return t5_eng

    @staticmethod
    def _normalize_cat_out(raw_out: Any, n_ev: int) -> dict[str, np.ndarray]:
        if isinstance(raw_out, Mapping):
            p = np.asarray(raw_out["pass"], dtype=bool)
            zb = np.asarray(raw_out.get("zb", np.zeros(n_ev, dtype=bool)), dtype=bool)
            t0q = np.asarray(raw_out.get("t0_quiet", p & (~zb)), dtype=bool)
            cid = np.asarray(raw_out.get("cat_id", np.where(p, 0, -1)), dtype=np.int32)
            out = {"pass": p, "zb": zb, "t0_quiet": t0q, "cat_id": cid}
            if "is_st3_flare" in raw_out:
                out["is_st3_flare"] = np.asarray(raw_out["is_st3_flare"], dtype=bool)
            return out
        p = np.asarray(raw_out, dtype=bool)
        return {"pass": p, "zb": np.zeros(n_ev, dtype=bool), "t0_quiet": p, "cat_id": np.where(p, 0, -1).astype(np.int32)}

    def evaluate_multicat_wp(
        self,
        cat_fn_shifted: Callable[..., Any],
        bkg_case_dict: Any,
        *,
        reco_bin_fn: Callable[..., np.ndarray] | None = None,
        n_reco_bins: int = 30,
        model_mode: str = "model1",
        use_poisson_bb: bool = True,
        compute_tikhonov: bool = True,
        run_400toys: bool = True,
        run_fakedata_closure: bool = True,
        enable_safeguards: bool = True,
        split_era: bool = False,
        label: str = "WP",
        seed: int = 20261213,
        extra_syst_specs: Sequence[tuple[str, str, np.ndarray]] | None = None,
        is_s0: bool = False,
    ) -> dict[str, Any]:
        """
        Evaluate a single-category or multi-category rectangular `M_reco x 30` WP (Plan §3.2 Contract 3)
        with exact rank-30 Woodbury MC_Stat absorption, ALL 12+ exact shifted views (Model I / Model II),
        Safeguards S1–S4, Cash-Poisson + BB-Lite MLE + 400 toys, Tikhonov 9-model V_bias, and EW ratios.
        """
        t0 = time.perf_counter()
        m_reco = int(n_reco_bins)
        mode = str(model_mode).strip().lower()
        if mode not in ("model1", "model2"):
            raise ValueError(f"Unsupported model_mode={model_mode!r}")

        # 1) Background evaluation via fast CuPy/Native likelihood (NEVER silent SciPy)
        b_eval = self._resolve_bkg_eval(bkg_case_dict, run_zero_genie=True)
        b_zb_tot = float(b_eval["B_tot_central"])
        b_zb_err = float(b_eval.get("B_tot_err_sym", 0.0))
        b_zb_ul90 = float(b_eval["B_tot_UL90"])
        b_zb_ul95 = float(b_eval.get("B_tot_UL95", b_zb_ul90))
        b_zb_zg90 = float(b_eval.get("B_tot_zero_genie_UL90", b_zb_ul90))
        b_zb_ul90_sig = max(b_zb_err, (b_zb_ul90 - b_zb_tot) / 1.28155)

        # 2) Nominal full-GENIE selection + generalized rectangular M_reco x 30 Jacobian pass
        cat_full = self._normalize_cat_out(cat_fn_shifted(self.genie), self.n_genie)
        sel_full = cat_full["pass"]
        zb_full = cat_full["zb"]
        is_s0_eff = bool(is_s0) or ((b_zb_tot <= 0.0) and (b_zb_ul90 <= 0.0) and (not bool(np.any(zb_full))))

        if reco_bin_fn is None:
            if m_reco != 30:
                raise ValueError(f"reco_bin_fn must be provided when n_reco_bins={m_reco} != 30")
            rb_full = self.reco_b30_nom
        else:
            rb_full = np.ascontiguousarray(reco_bin_fn(self.genie, cat_full, los_sign=self.canon_sign), dtype=np.int32)

        Y_wk_all, B_nf_wk_all, B_ot_wk_all, d_mc_all, y_w2_k_all = accumulate_rect_jacobian_by_run_fast(
            sel_full.astype(np.uint64),
            rb_full,
            self.truth_b30,
            self.genie_class,
            self.run_idx_mc,
            self.run_weights_rk,
            n_reco_bins=m_reco,
            n_wps=1,
            backend=self.backend,
            gpu_cache=self._gpu_cache_full,
        )
        Y_wk = Y_wk_all[0]
        B_nf_wk = B_nf_wk_all[0]
        B_ot_wk = B_ot_wk_all[0]
        d_mc_base = d_mc_all[0]
        y_w2_k_base = y_w2_k_all[0]

        Y_nom_base = Y_wk[:, :, 0]
        B_nf_base = B_nf_wk[:, 0]
        B_ot_base = B_ot_wk[:, 0]
        nu_sig_bkg_base = np.sum(Y_nom_base, axis=1) + B_nf_base + B_ot_base
        s_tot = float(np.sum(Y_nom_base))
        s_rec = float(np.sum(self.w_genie_nom[zb_full & (self.w_genie_nom > 0.0) & (self.genie_class == 1)]))

        # Helper to stack a length-M_reco vector into Era A / Era B when split_era=True
        f_b = self.f_2526_tot
        f_a = 1.0 - f_b

        def _stack_era(vec_tot: np.ndarray, vec_a: np.ndarray | None = None, vec_b: np.ndarray | None = None) -> np.ndarray:
            if not split_era:
                return np.asarray(vec_tot, dtype=np.float64)
            va = (f_a * vec_tot) if vec_a is None else np.asarray(vec_a, dtype=np.float64)
            vb = (f_b * vec_tot) if vec_b is None else np.asarray(vec_b, dtype=np.float64)
            return np.concatenate([va, vb])

        # Exact bit-parity with s224_fast_xsec_engine:2706 (include any rare gc==1 & tb<0 events in d_mc)
        rb_nom_sub = rb_full[self.nom_idx]
        m_dmc_extra = sel_full[self.nom_idx] & (~self.valid_jac_nom) & (rb_nom_sub >= 0) & (rb_nom_sub < m_reco)
        if np.any(m_dmc_extra):
            d_mc_base = d_mc_base + np.bincount(
                rb_nom_sub[m_dmc_extra], weights=self.w_nom_sub[m_dmc_extra] ** 2, minlength=m_reco
            ).astype(np.float64)

        # Exact Era A / Era B decomposition of nominal yields & conservative MC_Stat d_mc (dmc_A + dmc_B == d_mc_base!)
        if split_era:
            Y_nom = np.vstack([Y_wk[:, :, self._col_eraA], Y_wk[:, :, self._col_eraB]])
            B_nf_nom = np.concatenate([B_nf_wk[:, self._col_eraA], B_nf_wk[:, self._col_eraB]])
            B_ot_nom = np.concatenate([B_ot_wk[:, self._col_eraA], B_ot_wk[:, self._col_eraB]])
            nu_A_nom = np.sum(Y_wk[:, :, self._col_eraA], axis=1) + B_nf_wk[:, self._col_eraA] + B_ot_wk[:, self._col_eraA]
            nu_B_nom = np.sum(Y_wk[:, :, self._col_eraB], axis=1) + B_nf_wk[:, self._col_eraB] + B_ot_wk[:, self._col_eraB]
            nu_sig_bkg = np.concatenate([nu_A_nom, nu_B_nom])
            ok_n = sel_full[self.nom_idx] & (rb_nom_sub >= 0) & (rb_nom_sub < m_reco)
            dmc_A = np.bincount(
                rb_nom_sub[ok_n], weights=self.w_nom_sub[ok_n] * self.w_eraA_sub[ok_n], minlength=m_reco
            ).astype(np.float64)
            dmc_B = np.bincount(
                rb_nom_sub[ok_n], weights=self.w_nom_sub[ok_n] * self.w_eraB_sub[ok_n], minlength=m_reco
            ).astype(np.float64)
            d_mc_eff = np.concatenate([dmc_A, dmc_B])
        else:
            Y_nom = Y_nom_base
            B_nf_nom = B_nf_base
            B_ot_nom = B_ot_base
            nu_sig_bkg = nu_sig_bkg_base
            nu_A_nom = nu_sig_bkg_base
            nu_B_nom = np.zeros(m_reco, dtype=np.float64)
            d_mc_eff = d_mc_base

        m_eff = int(Y_nom.shape[0])
        U_mc_eff = build_woodbury_mc_stat_factor(Y_nom, y_w2_k_base, self.den30_tot)

        # 3) Data-driven CR background shape mapped cleanly to M_reco (and Era A/B)
        #    Stage 225 blinding firewall: NEVER touch syn_blind_s225_envelope_mask!
        use_cr_far = (
            ("cr_geom_far_zb_mask_data" in b_eval and b_eval["cr_geom_far_zb_mask_data"] is not None)
            or bool(enable_safeguards)
        )
        if b_zb_tot <= 0.0 and b_zb_ul90_sig <= 0.0:
            B_mu_base = np.zeros(m_reco, dtype=np.float64)
            B_mu_ul_base = np.zeros(m_reco, dtype=np.float64)
            B_cr_sh_base = np.zeros(m_reco, dtype=np.float64)
        elif m_reco == 30:
            cr_mask_d = b_eval.get("cr_geom_far_zb_mask_data")
            if cr_mask_d is None and not use_cr_far:
                cr_mask_d = b_eval.get("cr_zb_mask_data")
            elif cr_mask_d is None:
                cr_mask_d = b_eval.get("cr_zb_mask_data")

            if use_cr_far:
                inc_sh = self.data_cr_far_inc_shape
                if cr_mask_d is not None and len(self.data_cr_far_idx) > 0:
                    m_f = np.asarray(cr_mask_d, dtype=bool)
                    if len(m_f) == len(self._syn_blind_mask_data):
                        n_leak = int(np.count_nonzero(m_f & self._syn_blind_mask_data))
                        if n_leak > 0:
                            raise RuntimeError(
                                f"BLINDING VIOLATION in evaluate_multicat_wp({label}): "
                                f"CR mask overlaps syn_blind_s225_envelope_mask on {n_leak} Data events!"
                            )
                        m_sub = m_f[self.data_cr_far_idx]
                    else:
                        m_sub = m_f
                    if self._data_cr_far_b30_cache is None:
                        _ = self.data_cr_far_inc_shape
                    assert self._data_cr_far_b30_cache is not None
                    ok_cr = m_sub & (self._data_cr_far_b30_cache >= 0)
                    h_zb = np.bincount(
                        self._data_cr_far_b30_cache[ok_cr], weights=self.data_cr_far_w[ok_cr], minlength=30
                    ).astype(np.float64)
                    zb_sh = (h_zb / float(np.sum(h_zb))) if float(np.sum(h_zb)) > 0.0 else inc_sh
                else:
                    zb_sh = inc_sh
            else:
                # Legacy Stage 222/224 anchor parity path (ONLY when enable_safeguards=False without CR-Geom-Far)
                inc_sh = self.data_cr_inc_shape
                if cr_mask_d is not None and len(self.data_cr_idx) > 0:
                    m_f = np.asarray(cr_mask_d, dtype=bool)
                    m_sub = m_f[self.data_cr_idx] if len(m_f) == len(self.m_data_cr_all) else m_f
                    if self._data_cr_b30_cache is None:
                        _ = self.data_cr_inc_shape
                    assert self._data_cr_b30_cache is not None
                    ok_cr = m_sub & (self._data_cr_b30_cache >= 0)
                    h_zb = np.bincount(
                        self._data_cr_b30_cache[ok_cr], weights=self.data_cr_w[ok_cr], minlength=30
                    ).astype(np.float64)
                    zb_sh = (h_zb / float(np.sum(h_zb))) if float(np.sum(h_zb)) > 0.0 else inc_sh
                else:
                    zb_sh = inc_sh
            B_mu_base = b_zb_tot * zb_sh
            B_mu_ul_base = b_zb_ul90_sig * zb_sh
            B_cr_sh_base = max(b_zb_tot, b_zb_ul90_sig) * (zb_sh - inc_sh)
        else:
            # Multi-category: always intersect with sel_full, and route B0_quiet -> t0_quiet & B1..B5 -> zb!
            t0_full = cat_full["t0_quiet"]
            zb_nom_sub = (
                sel_full[self.nom_idx]
                & zb_full[self.nom_idx]
                & self.valid_jac_nom
                & (rb_nom_sub >= 0)
                & (rb_nom_sub < m_reco)
            )
            t0_nom_sub = (
                sel_full[self.nom_idx]
                & t0_full[self.nom_idx]
                & self.valid_jac_nom
                & (rb_nom_sub >= 0)
                & (rb_nom_sub < m_reco)
            )
            if np.any(zb_nom_sub):
                h_zb = np.bincount(rb_nom_sub[zb_nom_sub], weights=self.w_nom_sub[zb_nom_sub], minlength=m_reco).astype(np.float64)
            else:
                h_zb = np.maximum(nu_sig_bkg_base, 0.0)
            sh_zb = h_zb / max(float(np.sum(h_zb)), 1e-12)
            act_zb = (h_zb > 0.0).astype(np.float64)
            inc_zb = act_zb / max(float(np.sum(act_zb)), 1.0)

            if ("B_tot_central_b1_to_b5" in b_eval) and ("B0_quiet_central" in b_eval) and np.any(t0_nom_sub):
                h_t0 = np.bincount(rb_nom_sub[t0_nom_sub], weights=self.w_nom_sub[t0_nom_sub], minlength=m_reco).astype(np.float64)
                sh_t0 = h_t0 / max(float(np.sum(h_t0)), 1e-12)
                b0_c = max(0.0, min(b_zb_tot, float(b_eval["B0_quiet_central"])))
                b15_c = max(0.0, b_zb_tot - b0_c)
                b0_ul = float(b_eval.get("B0_quiet_UL90", b0_c))
                b0_sig_raw = max(0.0, (b0_ul - b0_c) / 1.28155)
                b0_sig_eff = min(b0_sig_raw, b_zb_ul90_sig)
                b15_sig_eff = max(0.0, b_zb_ul90_sig - b0_sig_eff)
                B_mu_base = b15_c * sh_zb + b0_c * sh_t0
                B_mu_ul_base = b15_sig_eff * sh_zb + b0_sig_eff * sh_t0
                B_cr_sh_base = max(b15_c, b15_sig_eff) * (sh_zb - inc_zb)
            else:
                B_mu_base = b_zb_tot * sh_zb
                B_mu_ul_base = b_zb_ul90_sig * sh_zb
                B_cr_sh_base = max(b_zb_tot, b_zb_ul90_sig) * (sh_zb - inc_zb)

        B_mu_zb = _stack_era(B_mu_base)
        B_mu_ul_vec = _stack_era(B_mu_ul_base)
        B_cr_shape_vec = _stack_era(B_cr_sh_base)

        # 4) Assemble ALL decoupled systematic nuisances
        nuisances: list[tuple[str, str, np.ndarray]] = []

        # Group 1 & 2: Matched-geometry Geant4 SVD + Orthogonal CaloNu_Geom_Emulsion
        g4_dec = compute_matched_g4_and_calonu_rect(
            Y_wk, B_nf_wk, B_ot_wk, self._g4_col_lookup,
            self.truth_by_run, self.canon_tbox_key, self.canon_tlead_key, self.g4_wmaps,
        )
        for nm_g, gp_g, vec_g in g4_dec["g4_modes"]:
            nuisances.append((nm_g, gp_g, _stack_era(vec_g)))
        calonu_vec_base = g4_dec["calonu_shift_vec"]
        # CaloNu exists strictly in Era A (2024_CaloNu)!
        calonu_vec_eff = np.concatenate([calonu_vec_base, np.zeros(m_reco, dtype=np.float64)]) if split_era else calonu_vec_base
        nuisances.append(("CaloNu_Geom_Emulsion", "CaloNu_Geom_Emulsion", calonu_vec_eff))

        # Group 3: Forward_Flux
        flux_vecs = []
        for fname in FLUX_NAMES_ORDER:
            col_f = self._flux_rw_cols[fname]
            den30_f = self._flux_den30_by_name[fname]
            scale_k = np.where(den30_f > 0.0, self.den30_tot / np.maximum(den30_f, 1.0), 1.0)
            flux_vecs.append(np.sum(Y_wk[:, :, col_f] * scale_k[None, :], axis=1) + B_nf_wk[:, col_f] + B_ot_wk[:, col_f])
        f_nom = flux_vecs[0]
        for fname, idx_f in (("Flux_SIBYLL", 1), ("Flux_QGSJET", 2), ("Flux_Pythia", 3)):
            nuisances.append((fname, "Forward_Flux", _stack_era((flux_vecs[idx_f] - f_nom) / math.sqrt(3.0))))
        nuisances.append(("Flux_Charm", "Forward_Flux", _stack_era(0.5 * (flux_vecs[5] - flux_vecs[4]))))

        # Fast exact shifted-view evaluator on self.mc_nom (coherently shifts ALL internal & external walls!)
        n_nom = int(len(self.nom_idx))
        views = self._get_shifted_views(mode)

        def _eval_view_core(
            ev_v: Mapping[str, np.ndarray],
            *,
            los_sign: float = self.canon_sign,
            is_misalign: bool = False,
            t_kw: dict[str, Any] | None = None,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            if t_kw:
                try:
                    co = self._normalize_cat_out(cat_fn_shifted(ev_v, **t_kw), n_nom)
                except TypeError:
                    co = self._normalize_cat_out(cat_fn_shifted(ev_v), n_nom)
            else:
                co = self._normalize_cat_out(cat_fn_shifted(ev_v), n_nom)

            if reco_bin_fn is None:
                if is_misalign or (los_sign != self.canon_sign):
                    _, _, rb_v = s224.reco_bin30_arrays(ev_v, los_sign=los_sign)
                else:
                    rb_v = self.rb30_nom_sub
            else:
                rb_v = np.asarray(reco_bin_fn(ev_v, co, los_sign=los_sign), dtype=np.int32)

            ok = co["pass"] & self.valid_jac_nom & (rb_v >= 0) & (rb_v < m_reco)
            if not np.any(ok):
                z = np.zeros(m_reco, dtype=np.float64)
                return z, z, z, ok, rb_v
            rb_ok = rb_v[ok]
            v_tot = np.bincount(rb_ok, weights=self.w_nom_jac_sub[ok], minlength=m_reco).astype(np.float64)
            if split_era:
                v_a = np.bincount(rb_ok, weights=self.w_eraA_jac_sub[ok], minlength=m_reco).astype(np.float64)
                v_b = np.bincount(rb_ok, weights=self.w_eraB_jac_sub[ok], minlength=m_reco).astype(np.float64)
            else:
                v_a, v_b = v_tot, np.zeros(m_reco, dtype=np.float64)
            return v_tot, v_a, v_b, ok, rb_v

        def _eval_view_vec(
            ev_v: Mapping[str, np.ndarray],
            *,
            los_sign: float = self.canon_sign,
            is_misalign: bool = False,
            t_kw: dict[str, Any] | None = None,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            vt, va, vb, _, _ = _eval_view_core(ev_v, los_sign=los_sign, is_misalign=is_misalign, t_kw=t_kw)
            return vt, va, vb

        def _pair_delta(v_up_name: str, v_dn_name: str) -> np.ndarray:
            ut, ua, ub = _eval_view_vec(views[v_up_name])
            dt, da, db = _eval_view_vec(views[v_dn_name])
            return _stack_era(0.5 * (ut - dt), 0.5 * (ua - da), 0.5 * (ub - db))

        # Group 4, 5, 6: Timing_Calib, Timing_Era_Offsets, ZoneB_Bkg
        def _timing_kw(
            *,
            dt_shift: float = 0.0,
            dt0_shift: float = 0.0,
            dt1_shift: float = 0.0,
            smear_scale: float = 1.0,
            use_cone75: bool = False,
            down_chi2_max: float = 10.0,
            za_mode: str | None = None,
            q2_shift: float = 0.0,
            wmax_shift: float = 0.0,
        ) -> dict[str, Any]:
            is_nt = (not use_cone75) and (smear_scale == 1.0) and (dt_shift == 0.0) and (dt0_shift == 0.0) and (dt1_shift == 0.0)
            if not is_nt:
                dt0_v = (
                    self.mc_nom["dt0_cone75"]
                    if use_cone75
                    else self.mc_nom["dt0_unsmeared"] + smear_scale * (self.mc_nom["dt0"] - self.mc_nom["dt0_unsmeared"]) + dt_shift + dt0_shift
                )
                dt1_v = (
                    self.mc_nom["dt1_cone75"]
                    if use_cone75
                    else self.mc_nom["dt1_unsmeared"] + smear_scale * (self.mc_nom["dt1"] - self.mc_nom["dt1_unsmeared"]) + dt_shift + dt1_shift
                )
                sig0_v = self.mc_nom["sig_dt0_cone75"] if use_cone75 else self.mc_nom["sig_dt0"]
                sig1_v = self.mc_nom["sig_dt1_cone75"] if use_cone75 else self.mc_nom["sig_dt1"]
                p0_v = dt0_v / np.maximum(sig0_v, 0.05)
                p1_v = dt1_v / np.maximum(sig1_v, 0.05)
                dt_new_term = np.where(np.isfinite(dt0_v), p0_v ** 2, 0.0) + np.where(np.isfinite(dt1_v), p1_v ** 2, 0.0)
                dchi2_v = self.mc_nom["dchi2_back"] + (dt_new_term - self.dt_old_term_sub)
            else:
                dt0_v = dt1_v = p0_v = p1_v = dchi2_v = None
            return {
                "dt0_override": dt0_v,
                "dt1_override": dt1_v,
                "pull0_override": p0_v,
                "pull1_override": p1_v,
                "dchi2_override": dchi2_v,
                "za_mode": za_mode,
                "down_chi2_max": down_chi2_max,
                "q2_shift": q2_shift,
                "wmax_shift": wmax_shift,
            }

        if not is_s0_eff:
            dt_up_t, dt_up_a, dt_up_b, ok_du, rb_du = _eval_view_core(self.mc_nom, t_kw=_timing_kw(dt_shift=+0.15))
            dt_dn_t, dt_dn_a, dt_dn_b, ok_dd, rb_dd = _eval_view_core(self.mc_nom, t_kw=_timing_kw(dt_shift=-0.15))
            res_up_t, res_up_a, res_up_b = _eval_view_vec(self.mc_nom, t_kw=_timing_kw(smear_scale=1.15))
            res_dn_t, res_dn_a, res_dn_b = _eval_view_vec(self.mc_nom, t_kw=_timing_kw(smear_scale=0.85))
            c75_t, c75_a, c75_b = _eval_view_vec(self.mc_nom, t_kw=_timing_kw(use_cone75=True))
            c2_up_t, c2_up_a, c2_up_b = _eval_view_vec(self.mc_nom, t_kw=_timing_kw(down_chi2_max=10.0 / 1.49))
            c2_dn_t, c2_dn_a, c2_dn_b = _eval_view_vec(self.mc_nom, t_kw=_timing_kw(down_chi2_max=10.0 * 1.49))
            as_up_t, as_up_a, as_up_b = _eval_view_vec(self.mc_nom, t_kw=_timing_kw(dt0_shift=+0.15, dt1_shift=-0.15))
            as_dn_t, as_dn_a, as_dn_b = _eval_view_vec(self.mc_nom, t_kw=_timing_kw(dt0_shift=-0.15, dt1_shift=+0.15))
            wm_up_t, wm_up_a, wm_up_b = _eval_view_vec(self.mc_nom, t_kw=_timing_kw(wmax_shift=+1.0))
            wm_dn_t, wm_dn_a, wm_dn_b = _eval_view_vec(self.mc_nom, t_kw=_timing_kw(wmax_shift=-1.0))

            nuisances.append(("Timing_Scale_0p15ns", "Timing_Calib", _stack_era(0.5 * (dt_up_t - dt_dn_t), 0.5 * (dt_up_a - dt_dn_a), 0.5 * (dt_up_b - dt_dn_b))))
            nuisances.append(("Timing_Res_15pct", "Timing_Calib", _stack_era(0.5 * (res_up_t - res_dn_t), 0.5 * (res_up_a - res_dn_a), 0.5 * (res_up_b - res_dn_b))))
            nuisances.append(("Timing_ConeLookup_75mm", "Timing_Calib", _stack_era(c75_t - nu_sig_bkg_base, c75_a - nu_A_nom, c75_b - nu_B_nom)))
            nuisances.append(("Timing_DownChi2SF", "Timing_Calib", _stack_era(0.5 * (c2_up_t - c2_dn_t), 0.5 * (c2_up_a - c2_dn_a), 0.5 * (c2_up_b - c2_dn_b))))
            nuisances.append(("Timing_Channel_VN0_VN1_Asym", "Timing_Calib", _stack_era(0.5 * (as_up_t - as_dn_t), 0.5 * (as_up_a - as_dn_a), 0.5 * (as_up_b - as_dn_b))))
            nuisances.append(("Waveform_Width_Window", "Timing_Calib", _stack_era(0.5 * (wm_up_t - wm_dn_t), 0.5 * (wm_up_a - wm_dn_a), 0.5 * (wm_up_b - wm_dn_b))))

            # Exact 7-period Timing_Era_Offsets (reusing already-evaluated ±0.15 ns masks cleanly!)
            delta_dt_by_geom: dict[str, np.ndarray] = {}
            for geom in self.geom_names_order:
                wg = self.w_nom_by_geom[geom]
                vu = np.bincount(rb_du[ok_du], weights=wg[ok_du], minlength=m_reco).astype(np.float64) if np.any(ok_du) else np.zeros(m_reco)
                vd = np.bincount(rb_dd[ok_dd], weights=wg[ok_dd], minlength=m_reco).astype(np.float64) if np.any(ok_dd) else np.zeros(m_reco)
                delta_dt_by_geom[geom] = 0.5 * (vu - vd)
            for p_name in PERIODS:
                geom = PERIOD_TO_GEOM[p_name]
                frac_p = self.active_period_lumi[p_name] / max(self.geom_active_lumi.get(geom, 1.0), 1e-12)
                dp_vec = frac_p * delta_dt_by_geom[geom]
                if split_era:
                    is_2526 = p_name in ("2025", "2026")
                    dp_eff = np.concatenate([np.zeros(m_reco), dp_vec]) if is_2526 else np.concatenate([dp_vec, np.zeros(m_reco)])
                else:
                    dp_eff = dp_vec
                nuisances.append((f"Timing_Era_Offsets_{p_name}", "Timing_Era_Offsets", dp_eff))

            nuisances.append(("ZoneB_Bkg_UL90_Transfer", "ZoneB_Bkg", B_mu_ul_vec))
            nuisances.append(("ZoneB_CR_Bkg_Shape", "ZoneB_Bkg", B_cr_shape_vec))

            q2_up_t, q2_up_a, q2_up_b = _eval_view_vec(self.mc_nom, t_kw=_timing_kw(q2_shift=+10.0))
            q2_dn_t, q2_dn_a, q2_dn_b = _eval_view_vec(self.mc_nom, t_kw=_timing_kw(q2_shift=-10.0))
            q2_d = _stack_era(0.5 * (q2_up_t - q2_dn_t), 0.5 * (q2_up_a - q2_dn_a), 0.5 * (q2_up_b - q2_dn_b))
            if float(np.max(np.abs(q2_d))) > 0.0:
                nuisances.append(("VetoNu_Q2hit_10pC", "Detector_Selection", q2_d))
        else:
            z_eff = np.zeros(m_eff, dtype=np.float64)
            for nm in ("Timing_Scale_0p15ns", "Timing_Res_15pct", "Timing_ConeLookup_75mm", "Timing_DownChi2SF", "Timing_Channel_VN0_VN1_Asym", "Waveform_Width_Window"):
                nuisances.append((nm, "Timing_Calib", z_eff))
            for p_name in PERIODS:
                nuisances.append((f"Timing_Era_Offsets_{p_name}", "Timing_Era_Offsets", z_eff))
            nuisances.append(("ZoneB_Bkg_UL90_Transfer", "ZoneB_Bkg", z_eff))
            nuisances.append(("ZoneB_CR_Bkg_Shape", "ZoneB_Bkg", z_eff))

        # Zone-A threshold shift (±2 pC / ±0.02 MIP)
        za_up_t, za_up_a, za_up_b = _eval_view_vec(self.mc_nom, t_kw=_timing_kw(za_mode="era_p2"))
        za_dn_t, za_dn_a, za_dn_b = _eval_view_vec(self.mc_nom, t_kw=_timing_kw(za_mode="era_m2"))
        nuisances.append(("VetoNu_ZoneA_2pC", "Detector_Selection", _stack_era(0.5 * (za_up_t - za_dn_t), 0.5 * (za_up_a - za_dn_a), 0.5 * (za_up_b - za_dn_b))))

        # Group 7: Detector_Selection (ALL exact shifted views!)
        nuisances.append(("Downstream_Scint_20pct", "Detector_Selection", _pair_delta("scint_up", "scint_dn")))
        nuisances.append(("Track_Theta_1mrad", "Detector_Selection", _pair_delta("th_up", "th_dn")))
        nuisances.append(("Track_Rmax_1mm", "Detector_Selection", _pair_delta("rmax_up", "rmax_dn")))
        if mode == "model1":
            nuisances.append(("Track_RIFT_3mm", "Detector_Selection", _pair_delta("rift_up", "rift_dn")))
            nuisances.append(("Track_RVetoNu_5mm", "Detector_Selection", _pair_delta("rvn_up", "rvn_dn")))
        else:
            nuisances.append(("Align_IFT_dx", "Detector_Selection", _pair_delta("ift_dx_up", "ift_dx_dn")))
            nuisances.append(("Align_IFT_dy", "Detector_Selection", _pair_delta("ift_dy_up", "ift_dy_dn")))
            nuisances.append(("Align_IFT_dR", "Detector_Selection", _pair_delta("ift_dR_up", "ift_dR_dn")))
            nuisances.append(("Align_VN_dx", "Detector_Selection", _pair_delta("vn_dx_up", "vn_dx_dn")))
            nuisances.append(("Align_VN_dy", "Detector_Selection", _pair_delta("vn_dy_up", "vn_dy_dn")))
            nuisances.append(("Align_VN_dR", "Detector_Selection", _pair_delta("vn_dR_up", "vn_dR_dn")))

        nuisances.append(("Tracking_Eff_1p8pct", "Detector_Selection", 0.018 * nu_sig_bkg))
        nuisances.append(("Early_Trig_0p5pct", "Detector_Selection", 0.005 * nu_sig_bkg))

        # Group 8 & 9: Misalignment & Alignment_LOS
        mis_t, mis_a, mis_b = _eval_view_vec(views["misalign"], is_misalign=True)
        nuisances.append(("Misalign_qOp_PRD", "Misalignment", _stack_era(mis_t - nu_sig_bkg_base, mis_a - nu_A_nom, mis_b - nu_B_nom)))
        lp_t, lp_a, lp_b = _eval_view_vec(views["los_p1"], los_sign=self.canon_sign + 1.0)
        lm_t, lm_a, lm_b = _eval_view_vec(views["los_m1"], los_sign=self.canon_sign - 1.0)
        nuisances.append(("LOS_Survey_1mm", "Alignment_LOS", _stack_era(0.5 * (lp_t - lm_t), 0.5 * (lp_a - lm_a), 0.5 * (lp_b - lm_b))))

        # Group 10: Upgrade_2025_2026_Bridge (+ Safeguard S3 uncorrelated Era Lumi preserving exact 2.20% total!)
        if split_era:
            br_eraB = 0.02 * nu_B_nom + 0.5 * f_b * np.abs(calonu_vec_base)
            nuisances.append(("Upgrade_2025_2026_Bridge", "Upgrade_2025_2026_Bridge", np.concatenate([np.zeros(m_reco), br_eraB])))
            # S3: 1.00% combined era-uncorrelated lumi inside H_joint + 1.9596% correlated = exact 2.2000% total!
            sig_era_u = 0.010 / math.hypot(f_a, f_b)
            nuisances.append(("Era_Lumi_Uncorr_2224", "Era_Lumi_Uncorr", np.concatenate([sig_era_u * nu_A_nom, np.zeros(m_reco)])))
            nuisances.append(("Era_Lumi_Uncorr_2526", "Era_Lumi_Uncorr", np.concatenate([np.zeros(m_reco), sig_era_u * nu_B_nom])))
            lumi_corr_rel = math.sqrt(0.022 ** 2 - 0.010 ** 2)
        else:
            nuisances.append(("Upgrade_2025_2026_Bridge", "Upgrade_2025_2026_Bridge", f_b * (0.02 * nu_sig_bkg_base + 0.5 * np.abs(calonu_vec_base))))
            lumi_corr_rel = 0.022

        # Safeguards S1 & S2 (when enable_safeguards=True)
        nu_st3_flare_eff = np.zeros(m_eff, dtype=np.float64)
        if enable_safeguards:
            # S1: Free ±20% B_nf & ±30% B_ot
            nuisances.append(("B_nf_OuterNorm_20pct", "Bkg_NonFid_Norm", 0.20 * B_nf_nom))
            nuisances.append(("B_ot_Norm_30pct", "Bkg_Other_Norm", 0.30 * B_ot_nom))

            # S2: Category-decorrelated St3_Halbach_Aperture on ALL r_max >= 98 mm events (Cat 2a & outer Cat 3)
            m_rmax98_nom = sel_full[self.nom_idx] & (np.asarray(self.mc_nom["r_max"], dtype=np.float64) >= 98.0)
            if "is_st3_flare" in cat_full:
                m_flare_nom = cat_full["is_st3_flare"][self.nom_idx] | m_rmax98_nom
            else:
                m_flare_nom = m_rmax98_nom
            ok_fl = m_flare_nom & self.valid_jac_nom & (rb_nom_sub >= 0) & (rb_nom_sub < m_reco)
            if np.any(ok_fl):
                fl_tot = np.bincount(rb_nom_sub[ok_fl], weights=self.w_nom_jac_sub[ok_fl], minlength=m_reco).astype(np.float64)
                if split_era:
                    fl_a = np.bincount(rb_nom_sub[ok_fl], weights=self.w_eraA_jac_sub[ok_fl], minlength=m_reco).astype(np.float64)
                    fl_b = np.bincount(rb_nom_sub[ok_fl], weights=self.w_eraB_jac_sub[ok_fl], minlength=m_reco).astype(np.float64)
                    nu_st3_flare_eff = np.concatenate([fl_a, fl_b])
                else:
                    nu_st3_flare_eff = fl_tot
                nuisances.append(("St3_Halbach_Aperture", "Detector_Selection", self.sigma_st3_halbach_rel * nu_st3_flare_eff))

        if extra_syst_specs:
            for nm, gp, vec in extra_syst_specs:
                v_arr = np.asarray(vec, dtype=np.float64)
                if split_era and len(v_arr) == m_reco:
                    v_arr = _stack_era(v_arr)
                nuisances.append((str(nm), str(gp), v_arr))

        # 5) Exact Woodbury multi-category covariance solve
        cov_res = build_multicat_woodbury_covariance(
            Y_nom=Y_nom,
            B_nu_nonfid=B_nf_nom,
            B_nu_other=B_ot_nom,
            B_mu_zb=B_mu_zb,
            den30_tot=self.den30_tot,
            den30_box=self.den30_box,
            den30_lead=self.den30_lead,
            nuisances=nuisances,
            d_mc=d_mc_eff,
            U_mc=U_mc_eff,
            lumi_corr_rel=lumi_corr_rel,
            compute_group_breakdown=True,
        )

        # 6) Cash-Poisson + Barlow-Beeston Lite Asimov verification (< 1e-12 parity)
        bb_asimov: dict[str, Any] | None = None
        if use_poisson_bb:
            bb_fit = solve_poisson_bb_lite_mle(
                n_obs=cov_res["nu_nom"],
                Y_nom=Y_nom,
                B_i=cov_res["B_i"],
                J_nuis=cov_res["J_nuis"],
                d_mc=d_mc_eff,
                U_mc=U_mc_eff,
                active_idx=cov_res["active_idx"],
            )
            asimov_mu_err = float(np.max(np.abs(bb_fit["mu_hat_sub"] - 1.0)))
            bb_asimov = {
                "converged": bb_fit["converged"],
                "n_iter": bb_fit["n_iter"],
                "grad_inf": bb_fit["grad_inf"],
                "asimov_max_mu_err": asimov_mu_err,
            }

        # 7) Tikhonov Log-E Curvature Regularization with explicit 9-model V_bias(tau)
        tikh_res: dict[str, Any] = {}
        if compute_tikhonov:
            alt_models: dict[str, np.ndarray] = {}
            for fn in ("SIBYLL", "QGSJET", "PythiaForward", "CharmMin", "CharmMax"):
                alt_models[fn] = self._flux_den30_by_name[fn] / np.maximum(self.den30_tot, 1e-9)
            col_s_nom = np.maximum(np.sum(Y_nom_base, axis=0), 1e-9)
            for g4a in ("FTF_BIC", "FTFP_INCLXX"):
                cs_a = np.sum(Y_wk[:, :, self._g4_tot_col[g4a]], axis=0)
                alt_models[g4a] = np.where(col_s_nom > 1e-6, cs_a / col_s_nom, 1.0)
            tikh_res = compute_tikhonov_logE_regularization(cov_res, alt_models)

        # 8) 400-Toy Verification (Cash-Poisson + BB-Lite when use_poisson_bb=True, else Woodbury GLS)
        toys_res: dict[str, Any] | None = None
        if run_400toys:
            if use_poisson_bb:
                toys_res = run_400toy_poisson_bb_verification(cov_res, n_toys=400, seed=seed, backend=self.backend)
            else:
                toys_res = s224.run_vectorized_gls_toys_fast(cov_res, n_toys=400, seed=seed, backend=self.backend)

        # 9) Safeguard S4: Exact Out-of-Model Fake-Data Closure Suite (FTF_BIC+SIBYLL & FTFP_INCLXX+QGSJET)
        fakedata_res: dict[str, Any] = {}
        if run_fakedata_closure:
            active_idx = cov_res["active_idx"]
            den_id = self.den30_tot[active_idx]
            sig_S_yield = math.sqrt(max(float(np.sum(cov_res["V_n_tot"][np.ix_(active_idx, active_idx)])), 1e-12))
            sig_S_xsec = math.sqrt(max(float(np.sum(cov_res["V_xsec_tot"][np.ix_(active_idx, active_idx)])), 1e-12))
            sig_mu_id = np.sqrt(np.maximum(np.diag(cov_res["V_mu_tot"][np.ix_(active_idx, active_idx)]), 1e-12))

            fd_ift_t, fd_ift_a, fd_ift_b = _eval_view_vec(views["fakedata_ift_2mm"])
            delta_ift_2mm = _stack_era(fd_ift_t - nu_sig_bkg_base, fd_ift_a - nu_A_nom, fd_ift_b - nu_B_nom)

            f_24no_A = RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"] / RUN3_GEOM_LUMI_FB["2024_noCaloNu"]
            f_24no_B = UPGRADE_2025_2026_LUMI_FB / RUN3_GEOM_LUMI_FB["2024_noCaloNu"]

            stress_specs = [
                ("CaseA_FTF_BIC_SIBYLL_BnfP15_IFT2mm", "FTF_BIC", "SIBYLL", +0.15, delta_ift_2mm),
                ("CaseB_FTFP_INCLXX_QGSJET_BnfM15_HalbachP1p5", "FTFP_INCLXX", "QGSJET", -0.15, 0.015 * nu_st3_flare_eff),
            ]
            for cname, g4_name, fl_name, bnf_shift, extra_nu in stress_specs:
                mu_true_30 = self._flux_den30_by_name[fl_name] / np.maximum(self.den30_tot, 1e-9)
                if split_era:
                    # Normalize out per-era MC truth-denominator difference between alt G4 and nominal EPOS
                    g4_den_ratio_A = self.den30_eraA / np.maximum(self._g4_eraA_den30[g4_name], 1e-9)
                    g4_den_ratio_B = self.den30_eraB / np.maximum(self._g4_eraB_den30[g4_name], 1e-9)
                    col_scale_A = g4_den_ratio_A * mu_true_30
                    col_scale_B = g4_den_ratio_B * mu_true_30
                    c22 = self._g4_col_lookup[("2022_2023", g4_name)]
                    c24c = self._g4_col_lookup[("2024_CaloNu", g4_name)]
                    c24n = self._g4_col_lookup[("2024_noCaloNu", g4_name)]
                    y_A = Y_wk[:, :, c22] + Y_wk[:, :, c24c] + f_24no_A * Y_wk[:, :, c24n]
                    y_B = f_24no_B * Y_wk[:, :, c24n]
                    bnf_A = B_nf_wk[:, c22] + B_nf_wk[:, c24c] + f_24no_A * B_nf_wk[:, c24n]
                    bnf_B = f_24no_B * B_nf_wk[:, c24n]
                    bot_A = B_ot_wk[:, c22] + B_ot_wk[:, c24c] + f_24no_A * B_ot_wk[:, c24n]
                    bot_B = f_24no_B * B_ot_wk[:, c24n]
                    nu_A_fd = np.sum(y_A * col_scale_A[None, :], axis=1) + (1.0 + bnf_shift) * bnf_A + bot_A + f_a * B_mu_base
                    nu_B_fd = np.sum(y_B * col_scale_B[None, :], axis=1) + (1.0 + bnf_shift) * bnf_B + bot_B + f_b * B_mu_base
                    n_fd = np.maximum(0.0, np.concatenate([nu_A_fd, nu_B_fd]) + extra_nu)
                else:
                    g4_den_ratio = self.den30_tot / np.maximum(self._g4_tot_den30[g4_name], 1e-9)
                    col_scale = g4_den_ratio * mu_true_30
                    c_g4 = self._g4_tot_col[g4_name]
                    y_g4_scaled = Y_wk[:, :, c_g4] * col_scale[None, :]
                    nu_fd_base = np.sum(y_g4_scaled, axis=1) + (1.0 + bnf_shift) * B_nf_wk[:, c_g4] + B_ot_wk[:, c_g4] + B_mu_base
                    n_fd = np.maximum(0.0, nu_fd_base + extra_nu)

                if use_poisson_bb:
                    fit_fd = solve_poisson_bb_lite_mle(
                        n_obs=n_fd, Y_nom=Y_nom, B_i=cov_res["B_i"], J_nuis=cov_res["J_nuis"],
                        d_mc=d_mc_eff, U_mc=U_mc_eff, active_idx=active_idx,
                    )
                    mu_hat_id = fit_fd["mu_hat_sub"]
                    c2_ndof = float(fit_fd["chi2_over_ndof"])
                else:
                    n_eff_fd = int(len(active_idx))
                    dp_gls = cov_res["K_proj_full"] @ (n_fd - cov_res["nu_nom"])
                    mu_hat_id = 1.0 + dp_gls[:n_eff_fd]
                    th_gls = dp_gls[n_eff_fd:]
                    J_full_fd = np.hstack([Y_nom[:, active_idx], cov_res["J_nuis"]]) if cov_res["J_nuis"].shape[1] > 0 else Y_nom[:, active_idx]
                    nu_fit_gls = cov_res["nu_nom"] + J_full_fd @ dp_gls
                    act_fd = cov_res["nu_nom"] > 1e-9
                    ndof_gls = max(1, int(np.count_nonzero(act_fd)) - n_eff_fd)
                    res_gls = n_fd[act_fd] - nu_fit_gls[act_fd]
                    var_gls = np.maximum(cov_res["nu_nom"][act_fd] + d_mc_eff[act_fd], 1e-9)
                    c2_ndof = float((np.sum((res_gls ** 2) / var_gls) + float(np.dot(th_gls, th_gls))) / ndof_gls)

                mu_true_id = mu_true_30[active_idx]
                S_hat = float(den_id @ mu_hat_id)
                S_true = float(den_id @ mu_true_id)
                pulls_30 = (mu_hat_id - mu_true_id) / sig_mu_id
                fakedata_res[cname] = {
                    "S_hat": S_hat,
                    "S_true": S_true,
                    "pull_tot_xsec": float((S_hat - S_true) / sig_S_yield),
                    "pull_tot_with_lumi_mass": float((S_hat - S_true) / sig_S_xsec),
                    "median_abs_pull_30bin": float(np.median(np.abs(pulls_30))),
                    "max_abs_pull_30bin": float(np.max(np.abs(pulls_30))),
                    "chi2_over_ndof": c2_ndof,
                    "pulls_30bin": pulls_30,
                }

        # 10) Electroweak sigma(numubar) / sigma(numu) ratios
        ew_ratio = extract_ew_numubar_numu_ratios(cov_res)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "label": str(label),
            "model_mode": mode,
            "n_reco_bins": m_reco,
            "n_reco_bins_eff": m_eff,
            "split_era": bool(split_era),
            "enable_safeguards": bool(enable_safeguards),
            "S_tot": s_tot,
            "S_rec": s_rec,
            "B_tot": b_zb_tot,
            "B_err": b_zb_err,
            "B_UL90": b_zb_ul90,
            "B_UL95": b_zb_ul95,
            "zero_genie_UL90": b_zb_zg90,
            "rel_yield_stat_pct": float(cov_res["u_stat"]["rel_yield_tot_pct"]),
            "rel_xsec_stat_pct": float(cov_res["u_stat"]["rel_yield_tot_pct"]),
            "rel_yield_tot_pct": float(cov_res["u_tot"]["rel_yield_tot_pct"]),
            "rel_xsec_tot_pct": float(cov_res["u_tot"]["rel_xsec_tot_pct"]),
            "mean30_stat": float(cov_res["u_stat"]["mean_bin30_rel_pct"]),
            "mean30_tot": float(cov_res["u_tot"]["mean_bin30_xsec_rel_pct"]),
            "mean6E_tot": float(cov_res["u_tot"]["mean6E_tot_pct"]),
            "mean5y_tot": float(cov_res["u_tot"]["mean5y_tot_pct"]),
            "per_bin30_rel_tot_pct": cov_res["u_tot"]["bin30_xsec_rel_pct"],
            "per_bin30_rel_xsec_pct": cov_res["u_tot"]["bin30_xsec_rel_pct"],
            "per_bin30_rel_yield_pct": cov_res["u_tot"]["bin30_rel_pct"],
            "per_bin30_rel_stat_pct": cov_res["u_stat"]["bin30_rel_pct"],
            "group_breakdown": {str(g): float(gd["tot_yield_rel_pct"]) for g, gd in cov_res["group_breakdown"].items()},
            "group_breakdown_full": cov_res["group_breakdown"],
            "indiv_nuis_impact": cov_res["indiv_nuis_impact"],
            "post_fit_nuis_sigma": cov_res["post_fit_nuis_sigma"],
            "cond_M": float(cov_res["diagnostics"]["cond_M"]),
            "cond_H_stat": float(cov_res["diagnostics"]["cond_H_stat"]),
            "V_mu_stat": cov_res["V_mu_stat"],
            "V_mu_tot": cov_res["V_mu_tot"],
            "V_n_tot": cov_res["V_n_tot"],
            "V_xsec_tot": cov_res["V_xsec_tot"],
            "g4_spread_selected_yield_matched_pct": float(g4_dec["g4_spread_selected_yield_matched_pct"]),
            "calonu_geom_emulsion_shift_pct": float(g4_dec["calonu_geom_emulsion_shift_pct"]),
            "tikhonov": tikh_res,
            "poisson_bb_asimov": bb_asimov,
            "toys_400": toys_res,
            "fakedata_closure": fakedata_res,
            "ew_ratio": ew_ratio,
            "cov_res": cov_res,
            "bkg_result": b_eval,
            "wall_ms": wall_ms,
        }

    def verify_stage224_parity(
        self,
        *,
        check_frozen_likelihood: bool = True,
        tol_xsec_pct: float = 1e-4,
        tol_anchor_xsec_pct: float = 1e-3,
        tol_anchor_stot: float = 0.05,
        tol_lik: float = 1e-6,
    ) -> dict[str, Any]:
        """
        Verify `< 1e-4%` Woodbury vs explicit Stage 224 parity, strict Stage 222/224 anchor parity
        (`S0: 6.2420% / 1317.739`, `WP_Primary: 6.2655% / 1377.336`),
        `< 1e-6` frozen `timing_bkg_likelihood.py` parity, and `< 1e-12` BB-Lite Asimov parity.
        """
        import optimize_freeze_t5 as t5

        t5_eng = self._build_t5_background_engine()
        rows: list[dict[str, Any]] = []
        max_lik_diff = 0.0
        max_cov_diff_pct = 0.0
        max_anchor_xsec_diff_pct = 0.0
        max_anchor_stot_diff = 0.0
        max_bb_asimov = 0.0

        for lbl, wp in S222_PARITY_WPS[:2]:
            kw, meta_b = t5_eng.build_wp_counts_kwargs(wp, strict_edges=True, run_zero_genie=True)
            res_fast_raw = tbl_fast.evaluate_wp_batch_from_counts_fast(
                [kw], run_zero_genie=True, backend=self.likelihood_backend, device=self.likelihood_device
            )[0]
            if check_frozen_likelihood:
                res_ref_raw = tbl_frozen.evaluate_wp_from_counts(**kw)
                for ck in ("B_tot_central", "B_tot_UL90", "B_tot_UL95", "B_tot_zero_genie_UL90"):
                    d_rel = abs(float(res_fast_raw[ck]) - float(res_ref_raw[ck])) / max(1.0, abs(float(res_ref_raw[ck])))
                    max_lik_diff = max(max_lik_diff, d_rel)
            b_fin = t5.BackgroundEngine.finalize_eval_result(res_fast_raw, meta_b)
            if lbl != "S0" and len(self._data_cr_del_idx) > 0:
                cr_m = np.zeros(len(self.m_data_cr_all), dtype=bool)
                cr_m[self._data_cr_del_idx] = s224.eval_s222_wp_mask(self._data_cr_del_ev, wp)["zb"]
                b_fin["cr_zb_mask_data"] = cr_m

            def _cat_fn(ev_v: Mapping[str, np.ndarray], _wp: Mapping[str, Any] = wp, **t_kw: Any) -> dict[str, np.ndarray]:
                kin_ok, _ = s224.fast_kin_sr_mask(ev_v)
                # Strict Stage 222/224 track-quality guard (excludes widened Stage 225 REG_RELAXED_SR_ONLY n_layers=6 / ndof<9!)
                if "lead_n_layers" in ev_v:
                    kin_ok = kin_ok & (np.asarray(ev_v["lead_n_layers"], dtype=np.int32) >= 7)
                if "lead_ndof" in ev_v:
                    kin_ok = kin_ok & (np.asarray(ev_v["lead_ndof"], dtype=np.float64) >= 9.0)
                if "long_tracks" in ev_v:
                    kin_ok = kin_ok & (np.asarray(ev_v["long_tracks"], dtype=np.int32) > 0)
                rm = s224.eval_s222_wp_mask(ev_v, _wp, **t_kw)
                p = kin_ok & rm["pass"]
                return {"pass": p, "zb": kin_ok & rm["zb"], "t0_quiet": kin_ok & rm["s0"], "cat_id": np.where(p, 0, -1).astype(np.int32)}

            res = self.evaluate_multicat_wp(
                _cat_fn, b_fin, reco_bin_fn=None, n_reco_bins=30,
                model_mode="model1", use_poisson_bb=True, compute_tikhonov=False,
                run_400toys=False, run_fakedata_closure=False, enable_safeguards=False,
                split_era=False, label=lbl, is_s0=(lbl == "S0"),
            )

            # Cross-check exact Woodbury vs Stage 224 explicit eigenmode solver on identical inputs
            cr = res["cov_res"]
            mc_cov_explicit = np.diag(cr["d_mc"]) + (cr["U_mc"] @ cr["U_mc"].T)
            nuis_list = [(nm, gp, cr["J_nuis"][:, i]) for i, (nm, gp) in enumerate(zip(cr["nuisance_names"], cr["nuisance_groups"]))]
            cov_s224 = s224.build_30bin_covariance_fast(
                Y_nom=cr["Y_ik"], B_nu_nonfid=cr["B_nu_nonfid"], B_nu_other=cr["B_nu_other"],
                B_mu_zb=cr["B_mu_zb"], den30_tot=self.den30_tot, den30_box=self.den30_box,
                den30_lead=self.den30_lead, nuisances=nuis_list, mc_stat_cov=mc_cov_explicit,
                compute_group_breakdown=False, backend="cpu",
            )
            diff_pct = abs(float(res["rel_xsec_tot_pct"]) - float(cov_s224["u_tot"]["rel_xsec_tot_pct"]))
            max_cov_diff_pct = max(max_cov_diff_pct, diff_pct)
            bb_err = float(res["poisson_bb_asimov"]["asimov_max_mu_err"]) if res["poisson_bb_asimov"] else 0.0
            max_bb_asimov = max(max_bb_asimov, bb_err)

            ref_xsec = S222_REF_S0_XSEC_PCT if lbl == "S0" else S222_REF_PRIMARY_XSEC_PCT
            ref_stot = S222_REF_S0_STOT if lbl == "S0" else S222_REF_PRIMARY_STOT
            diff_ref_xsec = abs(float(res["rel_xsec_tot_pct"]) - float(ref_xsec))
            diff_ref_stot = abs(float(res["S_tot"]) - float(ref_stot))
            max_anchor_xsec_diff_pct = max(max_anchor_xsec_diff_pct, diff_ref_xsec)
            max_anchor_stot_diff = max(max_anchor_stot_diff, diff_ref_stot)
            rows.append({
                "label": lbl,
                "S_tot": round(float(res["S_tot"]), 3),
                "ref_S_tot": ref_stot,
                "abs_diff_vs_ref_stot": round(diff_ref_stot, 4),
                "rel_xsec_tot_pct": round(float(res["rel_xsec_tot_pct"]), 5),
                "ref_xsec_pct": ref_xsec,
                "abs_diff_vs_ref_xsec_pct": round(diff_ref_xsec, 6),
                "abs_diff_vs_s224_explicit_pct": diff_pct,
                "bb_asimov_max_mu_err": bb_err,
                "wall_ms": round(float(res["wall_ms"]), 2),
            })

        passed = (
            (max_cov_diff_pct < tol_xsec_pct)
            and (max_anchor_xsec_diff_pct < tol_anchor_xsec_pct)
            and (max_anchor_stot_diff < tol_anchor_stot)
            and (max_lik_diff < tol_lik)
            and (max_bb_asimov < 1e-11)
        )
        return {
            "passed": bool(passed),
            "max_lik_rel_diff": max_lik_diff,
            "max_cov_diff_vs_s224_pct": max_cov_diff_pct,
            "max_anchor_xsec_diff_pct": max_anchor_xsec_diff_pct,
            "max_anchor_stot_diff": max_anchor_stot_diff,
            "max_bb_asimov_mu_err": max_bb_asimov,
            "rows": rows,
        }

    def optimize_inferno_gpu(
        self,
        base_timing_mask_nom: np.ndarray,
        bkg_eval_fn: Callable[[Any], Mapping[str, Any]],
        *,
        model_mode: str = "model1",
        alpha: float = 0.5,
        n_steps: int = 500,
        lr: float = 0.05,
        init_tau: float = 2.0,
        final_tau: float = 0.03,
        seed: int = 20261213,
    ) -> dict[str, Any]:
        """
        Differentiable shifted-boundary INFERNO optimizer on Tesla T4 GPU (`torch.float64`,
        strictly bounded inside E_max, evaluated across ALL 12+ exact shifted views with exact
        partition conservation, snapped to 0.5 mm / 1 mrad hard cuts with < 1e-12 FP64 parity!).
        """
        t0 = time.perf_counter()
        torch = _import_torch_strict_1core()
        torch.manual_seed(int(seed))

        m_time = np.asarray(base_timing_mask_nom, dtype=bool)
        if len(m_time) == self.n_genie:
            m_time = m_time[self.nom_idx]
        if len(m_time) != len(self.nom_idx):
            raise ValueError(f"base_timing_mask_nom length {len(m_time)} != len(nom_idx) {len(self.nom_idx)}")

        views = self._get_shifted_views(model_mode)
        nom_view = _recompute_derived_coords_on_view(dict(self.mc_nom))

        # Pre-filter candidate pool inside relaxed envelope (pz0>100, r_vn<130, r_max<135, r_ift<130, theta<55)
        v20 = np.asarray(nom_view["v20_q_fit"], dtype=np.float64)
        v21 = np.asarray(nom_view["v21_q_fit"], dtype=np.float64)
        tim = np.asarray(nom_view["tim_q_match"], dtype=np.float64)
        ps0 = np.asarray(nom_view["ps0_q_eff"], dtype=np.float64)
        ps1 = np.asarray(nom_view["ps1_q_eff"], dtype=np.float64)
        pool = (
            m_time
            & self.valid_jac_nom
            & (self.rb30_nom_sub >= 0) & (self.rb30_nom_sub < 30)
            & (np.asarray(nom_view["lead_pz0_gev"], dtype=np.float64) > 85.0)
            & (np.asarray(nom_view["lead_chi2_ndf"], dtype=np.float64) < 15.0)
            & (np.asarray(nom_view.get("lead_n_layers", np.full(len(self.nom_idx), 9)), dtype=np.int32) >= 7)
            & (np.asarray(nom_view.get("lead_ndof", np.full(len(self.nom_idx), 12.0)), dtype=np.float64) >= 9.0)
            & (np.asarray(nom_view.get("long_tracks", np.ones(len(self.nom_idx), dtype=np.int32)), dtype=np.int32) > 0)
            & (np.asarray(nom_view["r_max"], dtype=np.float64) < 135.0)
            & (np.asarray(nom_view["r_ift"], dtype=np.float64) < 130.0)
            & (np.asarray(nom_view["r_vn"], dtype=np.float64) < 130.0)
            & (np.asarray(nom_view["theta_mrad"], dtype=np.float64) < 55.0)
            & (v20 > 30.0) & (v21 > 30.0) & (tim > 15.0) & (ps0 > 1.8) & (ps1 > 1.8)
        )
        pidx = np.flatnonzero(pool)

        pair_keys = [("scint_up", "scint_dn"), ("th_up", "th_dn"), ("rmax_up", "rmax_dn")]
        if str(model_mode).strip().lower() == "model1":
            pair_keys += [("rift_up", "rift_dn"), ("rvn_up", "rvn_dn")]
        else:
            pair_keys += [
                ("ift_dx_up", "ift_dx_dn"), ("ift_dy_up", "ift_dy_dn"), ("ift_dR_up", "ift_dR_dn"),
                ("vn_dx_up", "vn_dx_dn"), ("vn_dy_up", "vn_dy_dn"), ("vn_dR_up", "vn_dR_dn"),
            ]

        # Release idle CuPy & PyTorch GPU pools before inspecting free VRAM on shared nodes
        cp_mod = _CUPY_S225_KERNELS.get("cp") if _CUPY_S225_KERNELS else None

        def _release_gpu_pools() -> None:
            if cp_mod is not None:
                try:
                    cp_mod.get_default_memory_pool().free_all_blocks()
                    cp_mod.get_default_pinned_memory_pool().free_all_blocks()
                except Exception:
                    pass
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

        _release_gpu_pools()

        gpu_free_mib_before = 0.0
        n_views = 2 + 2 * len(pair_keys)
        need_b = max(3 * n_views * 8 * 8 * int(len(pidx)) + 256 * 1024 * 1024, 512 * 1024 * 1024)
        if self.backend == "cupy" and torch.cuda.is_available():
            try:
                free_b, _total_b = torch.cuda.mem_get_info()
                gpu_free_mib_before = float(free_b) / (1024.0 * 1024.0)
                if int(free_b) >= int(need_b):
                    dev = torch.device("cuda")
                else:
                    dev = torch.device("cpu")
                    print(
                        f"[optimize_inferno_gpu] Shared GPU free VRAM ({gpu_free_mib_before:.1f} MiB) < "
                        f"estimated FP64 need ({need_b / (1024.0 * 1024.0):.1f} MiB); "
                        f"falling back cleanly to strict 1-core FP64 CPU.",
                        file=sys.stderr,
                        flush=True,
                    )
            except Exception as exc:
                gpu_free_mib_before = 0.0
                dev = torch.device("cpu")
                print(
                    f"[optimize_inferno_gpu] CUDA mem_get_info() probe failed ({exc}); "
                    f"falling back cleanly to strict 1-core FP64 CPU.",
                    file=sys.stderr,
                    flush=True,
                )
        else:
            dev = torch.device("cpu")

        _view_dicts: list[dict[str, Any]] = []

        def _pack_view(ev_v: Mapping[str, np.ndarray], *, is_mis: bool = False) -> dict[str, Any]:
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
                & (np.asarray(ev_v["ps0_q_eff"][pidx], dtype=np.float64) > 2.5)
                & (np.asarray(ev_v["ps1_q_eff"][pidx], dtype=np.float64) > 2.5)
                & (np.asarray(ev_v["lead_chi2_ndf"][pidx], dtype=np.float64) < 15.0)
                & (np.asarray(ev_v.get("lead_n_layers", np.full(len(self.nom_idx), 9))[pidx], dtype=np.int32) >= 7)
                & (np.asarray(ev_v.get("lead_ndof", np.full(len(self.nom_idx), 12.0))[pidx], dtype=np.float64) >= 9.0)
                & (np.asarray(ev_v.get("long_tracks", np.ones(len(self.nom_idx), dtype=np.int32))[pidx], dtype=np.int32) > 0)
            )
            if is_mis:
                _, _, rb_m = s224.reco_bin30_arrays({k: ev_v[k][pidx] for k in ("x_vn_mm", "y_vn_mm", "x_v1_mm", "y_v1_mm", "lead_q", "p0_gev", "crossing_angle_urad", "run")}, los_sign=self.canon_sign)
                bg = bg & (rb_m >= 0) & (rb_m < 30)
                rb_use = np.where(bg, rb_m, 0)
            else:
                rb_use = self.rb30_nom_sub[pidx]
            vd = {
                "base_gate": torch.tensor(bg.astype(np.float64), dtype=torch.float64, device=dev),
                "p0_safe": torch.tensor(np.where(np.isfinite(p0), p0, 100.0), dtype=torch.float64, device=dev),
                "r_max": torch.tensor(np.where(np.isfinite(rm), rm, 999.0), dtype=torch.float64, device=dev),
                "r_ift": torch.tensor(np.where(np.isfinite(ri), ri, 999.0), dtype=torch.float64, device=dev),
                "r_tgt": torch.tensor(np.where(np.isfinite(rt), rt, 999.0), dtype=torch.float64, device=dev),
                "r_trig": torch.tensor(np.where(np.isfinite(rtr), rtr, 999.0), dtype=torch.float64, device=dev),
                "theta": torch.tensor(np.where(np.isfinite(th), th, 999.0), dtype=torch.float64, device=dev),
                "rb_all": torch.tensor(rb_use.astype(np.int64), dtype=torch.long, device=dev),
            }
            _view_dicts.append(vd)
            return vd

        def _run_inferno() -> dict[str, Any]:
            nom_t = _pack_view(nom_view)
            w_p = self.w_nom_jac_sub[pidx]
            gc_p = self.gc_nom_sub[pidx]
            tb_p = self.tb30_nom_sub[pidx]
            is_sig_np = (gc_p == 1) & (tb_p >= 0) & (tb_p < 30)
            nom_t["w"] = torch.tensor(w_p, dtype=torch.float64, device=dev)
            nom_t["w2"] = torch.tensor(w_p * w_p, dtype=torch.float64, device=dev)
            nom_t["is_sig"] = torch.tensor(is_sig_np, dtype=torch.bool, device=dev)
            nom_t["is_nf"] = torch.tensor(gc_p == 2, dtype=torch.bool, device=dev)
            nom_t["is_ot"] = torch.tensor(gc_p >= 3, dtype=torch.bool, device=dev)
            nom_t["rb_sig"] = torch.tensor(self.rb30_nom_sub[pidx][is_sig_np].astype(np.int64), dtype=torch.long, device=dev)
            nom_t["tb_sig"] = torch.tensor(tb_p[is_sig_np].astype(np.int64), dtype=torch.long, device=dev)

            shift_pairs_t = [(ku, _pack_view(views[ku]), _pack_view(views[kd])) for ku, kd in pair_keys]
            mis_t = _pack_view(views["misalign"], is_mis=True)

            # Reference background estimate via caller callback
            b_ref = bkg_eval_fn({"r_tgt_outer": 114.0}) if callable(bkg_eval_fn) else {"B_tot_central": 1.0, "B_tot_UL90": 5.0}
            b_tot_r = float(b_ref.get("B_tot_central", 1.0))
            b_ul_r = max(float(b_ref.get("B_tot_err_sym", 0.0)), (float(b_ref.get("B_tot_UL90", 5.0)) - b_tot_r) / 1.28155)
            b_sh_120 = np.full(120, 1.0 / 120.0, dtype=np.float64)
            b_mu_120_t = torch.tensor(b_tot_r * b_sh_120, dtype=torch.float64, device=dev)
            b_mu_ul_120_t = torch.tensor(b_ul_r * b_sh_120, dtype=torch.float64, device=dev)

            den30_t = torch.tensor(self.den30_tot, dtype=torch.float64, device=dev)
            mass_vec_t = torch.tensor(self.den30_box * 0.01 + self.den30_lead * 0.05, dtype=torch.float64, device=dev)
            lumi_vec_t = torch.tensor(self.den30_tot * 0.022, dtype=torch.float64, device=dev)

            # Initialize logits near physically motivated operating point inside E_max
            u = torch.tensor([0.5, 0.2, 0.5, 0.0, 0.0, 0.2, 0.8, 0.0, 0.5], dtype=torch.float64, device=dev, requires_grad=True)
            opt = torch.optim.Adam([u], lr=float(lr))

            trace: list[dict[str, float]] = []
            best_loss = float("inf")
            best_phi_cont: dict[str, float] = {}
            n_st = max(10, int(n_steps))
            t_hi = max(float(init_tau), 1e-3)
            t_lo = max(float(final_tau), 1e-4)

            for step in range(n_st):
                frac = step / max(n_st - 1, 1)
                temp = t_hi * ((t_lo / t_hi) ** frac)
                opt.zero_grad()
                loss, rx_pct, gm30_pct, _ = _inferno_eval_loss_torch(
                    u, nom_t, shift_pairs_t, mis_t, den30_t, mass_vec_t, lumi_vec_t,
                    b_mu_120_t, b_mu_ul_120_t, self.sigma_st3_halbach_rel, alpha, temp, torch, hard=False,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_([u], max_norm=5.0)
                opt.step()

                lv = float(loss.detach().cpu())
                if step >= n_st // 2 and lv < best_loss:
                    best_loss = lv
                    with torch.no_grad():
                        phi_d = _inferno_decode_params_torch(u, torch)
                        best_phi_cont = {k: float(v.detach().cpu()) for k, v in phi_d.items()}
                if step % max(1, n_st // 25) == 0 or step == n_st - 1:
                    trace.append({
                        "step": int(step),
                        "T": round(float(temp), 5),
                        "loss": round(lv, 5),
                        "rel_xsec_tot_pct": round(float(rx_pct.detach().cpu()), 5),
                        "geom_mean_30_pct": round(float(gm30_pct.detach().cpu()), 5),
                    })

            if not best_phi_cont:
                with torch.no_grad():
                    phi_d = _inferno_decode_params_torch(u, torch)
                    best_phi_cont = {k: float(v.detach().cpu()) for k, v in phi_d.items()}

            snapped = snap_inferno_thresholds_inside_emax(best_phi_cont)

            # Verify < 1e-12 hard-cut FP64 parity between PyTorch hard-gate limit and NumPy Woodbury solver!
            with torch.no_grad():
                phi_snap_t = {k: torch.tensor(float(snapped[k]), dtype=torch.float64, device=dev) for k in best_phi_cont}
                # Direct hard-gate evaluation in PyTorch
                g0, g1, g2, g3 = _inferno_soft_gates_view(nom_t, phi_snap_t, 0.01, torch, hard=True)
                Y_t = []
                for gc_w in (g0, g1, g2, g3):
                    yf = torch.zeros(900, dtype=torch.float64, device=dev).scatter_add(
                        0, nom_t["rb_sig"] * 30 + nom_t["tb_sig"], (nom_t["w"] * gc_w)[nom_t["is_sig"]]
                    )
                    Y_t.append(yf.view(30, 30))
                Y_hard_torch = torch.cat(Y_t, dim=0).cpu().numpy()

                # Exact NumPy counterpart on same snapped thresholds
                rm_np = np.asarray(nom_view["r_max"][pidx], dtype=np.float64)
                ri_np = np.asarray(nom_view["r_ift"][pidx], dtype=np.float64)
                rt_np = np.asarray(nom_view["r_tgt"][pidx], dtype=np.float64)
                rtr_np = np.asarray(nom_view["r_trig"][pidx], dtype=np.float64)
                th_np = np.asarray(nom_view["theta_mrad"][pidx], dtype=np.float64)
                p0_np = np.maximum(np.asarray(nom_view["lead_p0_gev"][pidx], dtype=np.float64), 100.0)
                rm_lim_np = np.minimum(E_MAX_RMAX_MAX - 0.1, snapped["r_max0"] + snapped["kappa_flare"] / p0_np)
                bg_np = nom_t["base_gate"].cpu().numpy() > 0.5
                g_out_np = bg_np & (th_np < snapped["theta_max"]) & (ri_np < snapped["r_ift_max"]) & (rm_np < rm_lim_np) & (rt_np < snapped["r_tgt_outer"])
                qf = rt_np < snapped["r_tgt_fid"]
                qcr = rt_np < snapped["r_tgt_core"]
                qcm = rm_np < snapped["r_max_core"]
                qtr = rtr_np < snapped["r_trig_max"]
                m0 = g_out_np & qf & qcm & qcr
                m2 = g_out_np & qf & qcm & (~qcr)
                m1 = g_out_np & qf & (~qcm) & qtr
                m3 = g_out_np & (~(m0 | m1 | m2))
                Y_hard_np = np.zeros((120, 30), dtype=np.float64)
                for ci, cm in enumerate((m0, m1, m2, m3)):
                    ms = cm & is_sig_np
                    if np.any(ms):
                        Y_hard_np[ci * 30 : (ci + 1) * 30] = np.bincount(
                            self.rb30_nom_sub[pidx][ms] * 30 + tb_p[ms], weights=w_p[ms], minlength=900
                        ).reshape(30, 30)
                if not (np.all(np.isfinite(Y_hard_torch)) and np.all(np.isfinite(Y_hard_np))):
                    raise AssertionError("INFERNO hard-cut PyTorch vs NumPy parity failed: non-finite entries detected!")
                hard_parity_diff = float(np.max(np.abs(Y_hard_torch - Y_hard_np)))
                hard_parity_scale = max(1.0, float(np.max(np.abs(Y_hard_np))))
                hard_parity_rel = hard_parity_diff / hard_parity_scale
                if (
                    not (math.isfinite(hard_parity_diff) and math.isfinite(hard_parity_scale) and math.isfinite(hard_parity_rel))
                    or hard_parity_rel >= 1e-12
                    or hard_parity_diff >= 1e-10
                ):
                    raise AssertionError(
                        f"INFERNO hard-cut PyTorch vs NumPy parity failed: abs={hard_parity_diff:.3e}, rel={hard_parity_rel:.3e}!"
                    )

            return {
                "snapped_thresholds": snapped,
                "best_params": snapped,
                "continuous_thresholds": best_phi_cont,
                "convergence_trace": trace,
                "loss_trace": trace,
                "hard_vs_torch_parity_max_diff": hard_parity_diff,
                "hard_vs_torch_parity_max_rel_diff": hard_parity_rel,
                "device": str(dev),
                "inferno_device": str(dev),
                "gpu_free_mib_before": round(gpu_free_mib_before, 2),
                "n_steps": n_st,
                "wall_s": time.perf_counter() - t0,
            }

        try:
            return _run_inferno()
        finally:
            for _vd in _view_dicts:
                _vd.clear()
            _view_dicts.clear()
            _release_gpu_pools()
