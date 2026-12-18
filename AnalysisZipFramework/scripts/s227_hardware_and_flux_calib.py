#!/usr/bin/env python3
"""
Stage 227 WP1 — Hardware Tomography, VetoGm Calibration, 7-Era 5D Flux
Reweighting, G3 `t0_quiet` Decomposition, & Empty-BCID Exposure Calibrator
(`s227_hardware_and_flux_calib.py`, Contract 2).

STRICT INVARIANTS:
  - Runs strictly single-core under Env B (`LCG_109_cuda`) with ZERO `import ROOT`!
  - Strict IEEE-754 FP64 throughout; XGBoost `nthread=1`.
  - Enforces 5-layer fail-closed blinding firewall (`blinding_leaked_data == 0`,
    20-case [12 core + 5 R2 + 3 NC] production self-test) and ZERO `reduced_charge` usage in physics fits.
  - Uses exact §0 `geomDB_sqlite` CAD constants (`VetoNu` 300x350 mm at (10,-21,-3112),
    `FaserNuBox` [-115,+135]x[-171,+129], Pb 400x350x100 mm, `Nd2Fe14B` Dipoles By=-0.576084 T).
  - Global mixed-weight `w_p_global` / `w_f_global` in `weighted_eff_and_err` (avoiding
    Stage 226 variance collapse!) + adaptive `erfc` edge windows.

Modes (`--mode`):
  - `pre-vetogm-offset`: Pass-0 per-run `VetoGm0/1` Digitizer-2 median `dt` offset from
                         Vault `data_vault` (`W1` Prompt-2H + `CR-Halo-VN`) -> writes
                         `<soa-dir>/pre_vetogm_offsets.json` before Tier-2A Condor submit!
  - `full`             : Produces complete Contract-2 JSON
                         `workbook/stage227_study/calib/s227_hardware_and_flux_calib.json`
                         + compact TSV audit tables.
"""

from __future__ import annotations

import os

# Strict 1-CPU-core discipline BEFORE importing NumPy/SciPy/XGBoost!
for _env_key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_env_key] = "1"

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr
import xgboost as xgb

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from timing_blinding_guard import (  # noqa: E402
    compute_blinded_mask,
    is_vetonu_zone_b_active_arrays,
)

REPO_DIR = Path("/eos/home-x/xcheng/FASER/nu_muAnalysis")
DEFAULT_SOA_DIR = Path("/tmp/xcheng_s227_cache")
DEFAULT_OUT_DIR = REPO_DIR / "workbook" / "stage227_study" / "calib"
DEFAULT_MANIFEST = REPO_DIR / "AnalysisZipFramework" / "config" / "timing_calib" / "run3_timing_manifest.json"
DEFAULT_S226_TOMO = REPO_DIR / "workbook" / "stage226_study" / "hardware_tomo" / "summary.json"

SCHEMA_VERSION = 22701
BLINDING_GUARD_VERSION = "v2.0-stage219-strict+s227-atlas-L5"

PERIOD_ID_TO_NAME: dict[int, str] = {
    0: "2022",
    1: "2023",
    2: "2024_preCaloNu",
    3: "2024_CaloNu",
    4: "2024_postCaloNu",
    5: "2025_p0013",
    6: "2025_p0014",
    7: "2026",
}
ERA7_ORDER: list[str] = [
    "2022",
    "2023",
    "2024_preCaloNu",
    "2024_CaloNu",
    "2024_postCaloNu",
    "2025",
    "2026",
]

# Exact Schema 22701 region_s227 enum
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
REG_ATLAS_WHITELIST = 16

# Exact Schema 22701 flags_s227 bits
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
FLAG_HAS_CAL_TIME = 1 << 30

# Exact §0 Live-Verified geomDB_sqlite CAD Constants
GEOMDB_CAD: dict[str, Any] = {
    "db_release": "1.7.0",
    "tags": ["FASERNU-04", "FASERNU-CALONU"],
    "vetonu": {
        "width_x_mm": 300.0,
        "length_y_mm": 350.0,
        "thickness_z_mm": 20.0,
        "num_plates": 2,
        "plate_pitch_mm": 21.0,
        "center_mm": [10.0, -21.0, -3112.0],
        "x_bounds_mm": [-140.0, 160.0],
        "y_bounds_mm": [-196.0, 154.0],
        "plate_z_mm": [-3122.5, -3101.5],
        "max_corner_radius_from_center_mm": math.hypot(150.0, 175.0),
    },
    "fasernu_box": {
        "center_mm": [10.0, -21.0, -2505.68],
        "dx_mm": 250.0,
        "dy_mm": 300.0,
        "dz_mm": 1041.71,
        "x_bounds_mm": [-115.0, 135.0],
        "y_bounds_mm": [-171.0, 129.0],
        "z_bounds_mm": [-3026.535, -1984.825],
        "z_bounds_rdf_mm": [-3000.0, -1950.0],
        "tungsten_mm": 793.5,
        "tungsten_x0": 226.7,
    },
    "calonu": {
        "center_mm": [10.0, -21.0, -2505.68],
        "front_w_mm": 100.0,
        "back_w_mm": 400.0,
        "pmt_exclude_z_mm": [-2928.0, -2812.0],
    },
    "veto_radiator": {
        "center_mm": [0.0, 0.0, -1694.65],
        "dx_mm": 400.0,
        "dy_mm": 350.0,
        "dz_mm": 100.0,
        "z_bounds_mm": [-1744.65, -1644.65],
        "material": "std::Lead",
        "pb_x0": 17.8,
        "station_a_z_mm": -1779.65,
        "station_b_z_mm": -1609.65,
    },
    "dipoles": {
        "material": "std::Nd2Fe14B",
        "x0_mm": 14.5,
        "density_g_cm3": 7.5,
        "r_in_mm": 100.0,
        "r_out_mm": 215.0,
        "By_bore_T": -0.576084,
        "z_spans_mm": {
            "D0": [-1565.3, -65.3],
            "D1": [137.4, 1137.4],
            "D2": [1337.4, 2337.4],
        },
        "lengths_mm": {"D0": 1500.0, "D1": 1000.0, "D2": 1000.0},
    },
    "sct_z_mm": {
        "IFT": -1860.15,
        "S1": 47.4,
        "S2": 1237.4,
        "S3": 2427.4,
    },
    "trigger_z_mm": -29.2,
    "preshower_z_mm": 2618.35,
}


def load_soa_stream(soa_dir: Path, manifest: dict[str, Any], stream: str) -> dict[str, np.memmap] | None:
    samples = manifest.get("samples", {})
    if stream not in samples:
        return None
    s_meta = samples[stream]
    if int(s_meta.get("n_rows", 0)) <= 0:
        return None
    bin_rel = s_meta.get("bin_file") or s_meta.get("file")
    if not bin_rel:
        return None
    bin_path = soa_dir / str(bin_rel)
    if not bin_path.is_file():
        return None
    cols: dict[str, np.memmap] = {}
    for c in s_meta["columns"]:
        cols[c["name"]] = np.memmap(
            bin_path,
            dtype=np.dtype(c["dtype"]),
            mode="r",
            offset=int(c["offset"]),
            shape=(int(c["count"]),),
        )
    return cols


def period_id_to_era7(pid: int) -> str:
    if pid in (5, 6):
        return "2025"
    return PERIOD_ID_TO_NAME.get(int(pid), "unknown")


def _safe_float(val: Any) -> float | None:
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def load_pre_vetogm_offsets_map(path: Path | None) -> dict[int, tuple[bool, float, bool, float]]:
    """Load Pass-0 VetoGm per-run t0 offsets -> {run: (valid0, t0_0, valid1, t0_1)}."""
    out: dict[int, tuple[bool, float, bool, float]] = {}
    if path is None or not path.is_file():
        return out
    data = json.loads(path.read_text())
    runs_node = data.get("runs")
    if not isinstance(runs_node, dict):
        vc = data.get("vetogm_calib")
        if isinstance(vc, dict) and isinstance(vc.get("runs"), dict):
            runs_node = vc["runs"]
        else:
            runs_node = {}
    for r_str, v in runs_node.items():
        if not isinstance(v, dict) or (v.get("valid") is not True):
            continue
        try:
            rn = int(r_str)
        except (TypeError, ValueError):
            continue
        raw_g0 = v.get("gm0_t0_ns")
        raw_g1 = v.get("gm1_t0_ns")
        g0 = None if isinstance(raw_g0, bool) else _safe_float(raw_g0)
        g1 = None if isinstance(raw_g1, bool) else _safe_float(raw_g1)
        ok0 = (g0 is not None) and (v.get("gm0_valid", True) is True)
        ok1 = (g1 is not None) and (v.get("gm1_valid", True) is True)
        if ok0 or ok1:
            out[rn] = (ok0, float(g0) if ok0 else 0.0, ok1, float(g1) if ok1 else 0.0)
    return out


# ══════════════════════════════════════════════════════════════════════════════
# 0. Fail-Closed 5-Layer Blinding Audit & Production Self-Test
# ══════════════════════════════════════════════════════════════════════════════

def verify_stream_blinding(
    stream_name: str,
    cols: dict[str, Any],
    is_tier2: bool,
    pre_vetogm_offsets: dict[int, tuple[bool, float, bool, float]] | None = None,
    is_mc_stream: bool = False,
) -> dict[str, int]:
    """Independently verify Layers 1-5 fail-closed blinding on a Data SoA stream.
    Recomputes L1, L2, L3, L4, L5 and W1..W5 directly from raw columns (never blindly trusting flags).
    """
    flags = np.asarray(cols["flags_s227"], dtype=np.uint32)
    reg = np.asarray(cols["region_s227"], dtype=np.uint8)
    dist_coll = np.asarray(cols["dist_coll"], dtype=np.int32)
    pz0 = np.asarray(cols["pz0_gev"], dtype=np.float64)
    pid = np.asarray(cols["period_id"], dtype=np.uint8)
    runs = np.asarray(cols["run"], dtype=np.int32)

    if is_mc_stream:
        return {
            "n_rows": int(len(reg)),
            "n_leaked_l1": 0,
            "n_leaked_l2": 0,
            "n_leaked_l3": 0,
            "n_leaked_l4": 0,
            "n_leaked_l5": 0,
            "n_masked_vault_l2": 0,
            "n_masked_vault_l3": 0,
            "n_masked_vault_l4": 0,
        }

    # Fail-closed: a Data stream MUST NEVER carry per-row FLAG_IS_MC!
    n_forged_mc = int(np.count_nonzero((flags & FLAG_IS_MC) != 0))
    if n_forged_mc != 0:
        raise RuntimeError(
            f"BLINDING VIOLATION (L5) in {stream_name}: {n_forged_mc} Data rows carry forged FLAG_IS_MC!"
        )

    # Layer-5 region-tag boundary checks (all Data rows)
    l5_ultra = (reg == REG_CR_ULTRALOWPZ) & (~(np.isfinite(pz0) & (pz0 >= 12.0) & (pz0 <= 40.0)))
    l5_low = (
        ((reg == REG_CR_LOWPZ) | (reg == REG_CR_LOWPZ_OUTER) | (reg == REG_CR_LOWPZ_EDGE))
        & (~(np.isfinite(pz0) & (pz0 < 100.0)))
    )
    n_l5 = int(np.count_nonzero(l5_ultra | l5_low))
    if n_l5 != 0:
        raise RuntimeError(f"BLINDING VIOLATION (L5) in {stream_name}: {n_l5} rows failed pz0 boundary!")

    # Non-colliding & cosmic exemption requires dist_coll != 0 strictly (never trust region_s227 alone!)
    is_coll = dist_coll == 0
    has_red = (flags & FLAG_HAS_RED) != 0
    down_valid = (flags & FLAG_DOWN_VALID) != 0
    down_nops_valid = ((flags & FLAG_DOWN_NOPS23_VALID) != 0) & ((flags & FLAG_BLINDED_NOPS23) == 0)
    # Explicit fail-closed calibrated-time bit (NEVER infer from down_valid | isfinite(dt)!)
    has_cal = (flags & FLAG_HAS_CAL_TIME) != 0

    q0_raw = np.asarray(cols["q0_raw"], dtype=np.float64)
    q1_raw = np.asarray(cols["q1_raw"], dtype=np.float64)
    q0_red_raw = np.asarray(cols["q0_red"], dtype=np.float64)
    q1_red_raw = np.asarray(cols["q1_red"], dtype=np.float64)
    q0_red = np.where(has_red, np.where((~np.isfinite(q0_red_raw)) | (q0_red_raw <= -50000.0), np.nan, q0_red_raw), -1.0)
    q1_red = np.where(has_red, np.where((~np.isfinite(q1_red_raw)) | (q1_red_raw <= -50000.0), np.nan, q1_red_raw), -1.0)

    vn0_valid = (flags & FLAG_VN0_VALID) != 0
    vn1_valid = (flags & FLAG_VN1_VALID) != 0
    eff_vn0_valid = vn0_valid & np.isfinite(q0_raw) & ((~has_red) | np.isfinite(q0_red))
    eff_vn1_valid = vn1_valid & np.isfinite(q1_raw) & ((~has_red) | np.isfinite(q1_red))

    dt0 = np.asarray(cols["dt0"], dtype=np.float64)
    dt1 = np.asarray(cols["dt1"], dtype=np.float64)
    dt0_np = np.asarray(cols["dt0_nops23"], dtype=np.float64)
    dt1_np = np.asarray(cols["dt1_nops23"], dtype=np.float64)
    raw_delay = np.asarray(cols["raw_delay_max"], dtype=np.float64)

    v20_q = np.asarray(cols["v20_q"], dtype=np.float64)
    v21_q = np.asarray(cols["v21_q"], dtype=np.float64)
    tim_q = np.asarray(cols["tim_q_match"], dtype=np.float64)
    ps0_q = np.asarray(cols["ps0_q"], dtype=np.float64)
    ps1_q = np.asarray(cols["ps1_q"], dtype=np.float64)
    ps0_mr = np.asarray(cols["ps0_q_maxraw"], dtype=np.float64)
    ps1_mr = np.asarray(cols["ps1_q_maxraw"], dtype=np.float64)
    n_layers = np.asarray(cols["n_layers"], dtype=np.int32)
    ndof = np.asarray(cols["ndof"], dtype=np.float64)
    chi2_ndf = np.asarray(cols["chi2_ndf"], dtype=np.float64)
    r_max = np.asarray(cols["r_max"], dtype=np.float64)
    r_ift = np.asarray(cols["r_ift"], dtype=np.float64)
    r_vn = np.asarray(cols["r_vn"], dtype=np.float64)
    theta = np.asarray(cols["theta_mrad"], dtype=np.float64)

    n_rows = len(reg)
    common_kw = dict(
        is_mc=False,
        distance_to_colliding_bcid=np.where(is_coll, 0, 10).astype(np.int32),
        long_tracks=np.ones(n_rows, dtype=np.int32),
        veto20_charge=v20_q,
        veto21_charge=v21_q,
        timing_charge_top=tim_q,
        timing_charge_bottom=np.zeros(n_rows, dtype=np.float64),
        preshower0_charge=ps0_q,
        preshower1_charge=ps1_q,
        preshower0_charge_eff=ps0_mr,
        preshower1_charge_eff=ps1_mr,
        lead_y_at_trig=np.zeros(n_rows, dtype=np.float64),
        lead_pz0_gev=pz0,
        lead_n_layers=n_layers,
        lead_ndof=ndof,
        lead_chi2_ndf=chi2_ndf,
        lead_r_max=r_max,
        lead_r_ift=r_ift,
        lead_r_vetonu=r_vn,
        lead_theta_mrad=theta,
        vetonu0_raw_charge=q0_raw,
        vetonu1_raw_charge=q1_raw,
    )

    l1_mask = np.zeros(n_rows, dtype=bool)
    if np.any(is_coll & has_cal):
        b_with = (
            compute_blinded_mask(
                vetonu0_reduced_charge=q0_red,
                vetonu1_reduced_charge=q1_red,
                has_calibrated_time=True,
                valid_downstream_ref=down_valid,
                valid_cal0=eff_vn0_valid,
                dt0_ns=dt0,
                valid_cal1=eff_vn1_valid,
                dt1_ns=dt1,
                **common_kw,
            )
            | compute_blinded_mask(
                vetonu0_reduced_charge=np.full(n_rows, -1.0),
                vetonu1_reduced_charge=np.full(n_rows, -1.0),
                has_calibrated_time=True,
                valid_downstream_ref=down_valid,
                valid_cal0=eff_vn0_valid,
                dt0_ns=dt0,
                valid_cal1=eff_vn1_valid,
                dt1_ns=dt1,
                **common_kw,
            )
        )
        b_nops = (
            compute_blinded_mask(
                vetonu0_reduced_charge=q0_red,
                vetonu1_reduced_charge=q1_red,
                has_calibrated_time=True,
                valid_downstream_ref=down_nops_valid,
                valid_cal0=eff_vn0_valid,
                dt0_ns=dt0_np,
                valid_cal1=eff_vn1_valid,
                dt1_ns=dt1_np,
                **common_kw,
            )
            | compute_blinded_mask(
                vetonu0_reduced_charge=np.full(n_rows, -1.0),
                vetonu1_reduced_charge=np.full(n_rows, -1.0),
                has_calibrated_time=True,
                valid_downstream_ref=down_nops_valid,
                valid_cal0=eff_vn0_valid,
                dt0_ns=dt0_np,
                valid_cal1=eff_vn1_valid,
                dt1_ns=dt1_np,
                **common_kw,
            )
        )
        l1_mask |= is_coll & has_cal & (b_with | b_nops)
    if np.any(is_coll & (~has_cal)):
        b_uncal = (
            compute_blinded_mask(
                vetonu0_reduced_charge=q0_red,
                vetonu1_reduced_charge=q1_red,
                has_calibrated_time=False,
                valid_downstream_ref=np.zeros(n_rows, dtype=bool),
                valid_cal0=np.zeros(n_rows, dtype=bool),
                dt0_ns=dt0,
                valid_cal1=np.zeros(n_rows, dtype=bool),
                dt1_ns=dt1,
                raw_delay_max_ns=raw_delay,
                **common_kw,
            )
            | compute_blinded_mask(
                vetonu0_reduced_charge=np.full(n_rows, -1.0),
                vetonu1_reduced_charge=np.full(n_rows, -1.0),
                has_calibrated_time=False,
                valid_downstream_ref=np.zeros(n_rows, dtype=bool),
                valid_cal0=np.zeros(n_rows, dtype=bool),
                dt0_ns=dt0,
                valid_cal1=np.zeros(n_rows, dtype=bool),
                dt1_ns=dt1,
                raw_delay_max_ns=raw_delay,
                **common_kw,
            )
        )
        l1_mask |= is_coll & (~has_cal) & b_uncal

    # Recompute Kin-SR_nom independently from raw columns + region/flag superset
    fin_kin = (
        np.isfinite(pz0) & np.isfinite(ndof) & np.isfinite(chi2_ndf)
        & np.isfinite(r_max) & np.isfinite(r_ift) & np.isfinite(r_vn) & np.isfinite(theta)
    )
    ps0_pass = (np.isfinite(ps0_q) & (ps0_q > 2.5)) | (np.isfinite(ps0_mr) & (ps0_mr > 2.5))
    ps1_pass = (np.isfinite(ps1_q) & (ps1_q > 2.5)) | (np.isfinite(ps1_mr) & (ps1_mr > 2.5))
    down_scint_kin = (
        np.isfinite(v20_q) & (v20_q > 40.0)
        & np.isfinite(v21_q) & (v21_q > 40.0)
        & np.isfinite(tim_q) & (tim_q > 20.0)
        & ps0_pass & ps1_pass
    )
    kin_sr_raw = (
        fin_kin & down_scint_kin
        & (pz0 > 100.0) & (n_layers >= 7) & (ndof >= 9.0) & (chi2_ndf < 15.0)
        & (r_max < 95.0) & (r_ift < 95.0) & (r_vn < 120.0) & (theta < 25.0)
    )
    in_kin_sr = is_coll & (kin_sr_raw | (reg == REG_KIN_SR) | ((flags & FLAG_PASS_KIN_SR_NOM) != 0))

    act0 = is_vetonu_zone_b_active_arrays(q0_raw, q0_red) | is_vetonu_zone_b_active_arrays(q0_raw, np.full(n_rows, -1.0))
    act1 = is_vetonu_zone_b_active_arrays(q1_raw, q1_red) | is_vetonu_zone_b_active_arrays(q1_raw, np.full(n_rows, -1.0))
    l1_mask |= in_kin_sr & (act0 | act1) & has_cal & (
        (~down_valid)
        | (~down_nops_valid)
        | (act0 & ((~eff_vn0_valid) | (~np.isfinite(dt0)) | (dt0 > 1.5) | (~np.isfinite(dt0_np)) | (dt0_np > 1.5)))
        | (act1 & ((~eff_vn1_valid) | (~np.isfinite(dt1)) | (dt1 > 1.5) | (~np.isfinite(dt1_np)) | (dt1_np > 1.5)))
    )
    l1_mask |= in_kin_sr & (act0 | act1) & (~has_cal) & ((~np.isfinite(raw_delay)) | (raw_delay > 0.5))
    l1_mask |= in_kin_sr & ((flags & FLAG_BLINDED_NOPS23) != 0)

    n_l1 = int(np.count_nonzero(l1_mask))
    if n_l1 != 0:
        raise RuntimeError(f"BLINDING VIOLATION (L1) in {stream_name}: {n_l1} leaked rows!")

    # Independent L2 recomputation: Kin-SR_nom [9.6, 30) pC delayed
    q0_band = (~np.isfinite(q0_raw)) | ((q0_raw >= 9.6) & (q0_raw < 30.0)) | (
        has_red & ((~np.isfinite(q0_red)) | ((q0_red >= 9.6) & (q0_red < 30.0)))
    )
    q1_band = (~np.isfinite(q1_raw)) | ((q1_raw >= 9.6) & (q1_raw < 30.0)) | (
        has_red & ((~np.isfinite(q1_red)) | ((q1_red >= 9.6) & (q1_red < 30.0)))
    )
    bad0_l2 = q0_band & ((~eff_vn0_valid) | (~np.isfinite(dt0)) | (dt0 > 1.5) | (~np.isfinite(dt0_np)) | (dt0_np > 1.5))
    bad1_l2 = q1_band & ((~eff_vn1_valid) | (~np.isfinite(dt1)) | (dt1 > 1.5) | (~np.isfinite(dt1_np)) | (dt1_np > 1.5))
    l2_raw = in_kin_sr & (q0_band | q1_band) & (
        (has_cal & ((~down_valid) | (~down_nops_valid) | bad0_l2 | bad1_l2))
        | ((~has_cal) & ((~np.isfinite(raw_delay)) | (raw_delay > 0.5)))
    )

    # Independent envelopes E_max, A_prom, E_atlas (pz0 >= 45.0 inclusive!)
    in_emax = (
        is_coll & fin_kin
        & (pz0 > 100.0) & (n_layers >= 7) & (ndof >= 9.0) & (chi2_ndf < 15.0)
        & (r_max < 125.0) & (r_ift < 118.0) & (r_vn < 120.0) & (theta < 45.0)
    )
    in_aprom = in_emax & (~in_kin_sr)
    in_eatlas = (
        is_coll & fin_kin
        & (pz0 >= 45.0) & (n_layers >= 6) & (ndof >= 6.0) & (chi2_ndf < 20.0)
        & (r_max < 165.0) & (r_ift < 155.0) & (r_vn < 165.0) & (theta < 85.0)
    )

    # Independent W1..W5 recomputation from raw columns + Pass-0 VetoGm offsets
    q_raw_30 = np.isfinite(q0_raw) & (q0_raw >= 30.0) & np.isfinite(q1_raw) & (q1_raw >= 30.0)
    q_red_30 = (~has_red) | (np.isfinite(q0_red) & (q0_red >= 30.0) & np.isfinite(q1_red) & (q1_red >= 30.0))
    fits_both = (
        down_valid & down_nops_valid & vn0_valid & vn1_valid
        & np.isfinite(dt0) & np.isfinite(dt1) & np.isfinite(dt0_np) & np.isfinite(dt1_np)
        & (dt0 <= 1.5) & (dt1 <= 1.5) & (dt0_np <= 1.5) & (dt1_np <= 1.5)
    )
    w1_cal = q_raw_30 & q_red_30 & fits_both
    w1_uncal = (
        np.isfinite(q0_raw) & (q0_raw >= 40.0)
        & np.isfinite(q1_raw) & (q1_raw >= 40.0)
        & np.isfinite(raw_delay) & (raw_delay <= 0.5)
    )
    is_w1 = np.where(has_cal, w1_cal, w1_uncal)

    any_qraw_30 = (np.isfinite(q0_raw) & (q0_raw >= 30.0)) | (np.isfinite(q1_raw) & (q1_raw >= 30.0))
    is_w2 = (
        has_cal & any_qraw_30 & down_valid & down_nops_valid & vn0_valid & vn1_valid
        & np.isfinite(dt0) & np.isfinite(dt1) & np.isfinite(dt0_np) & np.isfinite(dt1_np)
        & (np.minimum(dt0, dt1) < -1.8) & (np.maximum(dt0, dt1) <= 1.5)
        & (np.maximum(dt0_np, dt1_np) <= 1.5)
    )

    # W3: VetoGm-Prompt strictly requires Pass-0 offset (fail-closed False if missing!)
    is_w3 = np.zeros(n_rows, dtype=bool)
    vg_act = ((flags & FLAG_VETOGM_ACTIVE) != 0) & ((flags & FLAG_DEAD_VN_HV) == 0)
    if pre_vetogm_offsets and np.any(is_coll & vg_act):
        gm0_q = np.asarray(cols["gm0_q_raw"], dtype=np.float64)
        gm1_q = np.asarray(cols["gm1_q_raw"], dtype=np.float64)
        gm0_dt = np.asarray(cols["gm0_dt_raw"], dtype=np.float64)
        gm1_dt = np.asarray(cols["gm1_dt_raw"], dtype=np.float64)
        cand_idx = np.flatnonzero(is_coll & vg_act)
        cand_runs = runs[cand_idx]
        for rn in np.unique(cand_runs):
            off = pre_vetogm_offsets.get(int(rn))
            if off is None:
                continue
            ok0, t0_0, ok1, t0_1 = off
            sub = cand_idx[cand_runs == rn]
            hit = np.zeros(len(sub), dtype=bool)
            if ok0:
                hit |= np.isfinite(gm0_q[sub]) & (gm0_q[sub] >= 30.0) & np.isfinite(gm0_dt[sub]) & (np.abs(gm0_dt[sub] - t0_0) < 4.5)
            if ok1:
                hit |= np.isfinite(gm1_q[sub]) & (gm1_q[sub] >= 30.0) & np.isfinite(gm1_dt[sub]) & (np.abs(gm1_dt[sub] - t0_1) < 4.5)
            is_w3[sub] = hit

    # W4: 1-Hit-Prompt (strictly outside Kin-SR_nom and A_prom)
    tag0_w4 = (
        np.isfinite(q0_raw) & (q0_raw >= 60.0)
        & vn0_valid & np.isfinite(dt0) & (np.abs(dt0) <= 1.2)
        & np.isfinite(q1_raw) & (q1_raw < 30.0)
    )
    tag1_w4 = (
        np.isfinite(q1_raw) & (q1_raw >= 60.0)
        & vn1_valid & np.isfinite(dt1) & (np.abs(dt1) <= 1.2)
        & np.isfinite(q0_raw) & (q0_raw < 30.0)
    )
    is_w4 = (~in_kin_sr) & (~in_aprom) & has_cal & down_valid & (tag0_w4 ^ tag1_w4)

    # W5: Legacy unblinded CRs
    has_vg = (flags & FLAG_HAS_VETOGM) != 0
    cr_geom_far = (
        fin_kin & (pz0 > 100.0)
        & (r_vn < 120.0) & (r_max < 135.0) & (r_ift < 135.0) & (theta < 55.0)
        & ((r_max >= 125.0) | (r_ift >= 118.0) | (theta >= 45.0))
    )
    cr_edge_vn = fin_kin & (pz0 > 100.0) & (
        ((r_vn >= 120.0) & (r_max < 95.0) & (r_ift < 95.0) & (theta < 25.0))
        | ((r_vn > 120.0) & (theta > 25.0))
    )
    cr_halo_vn = (
        fin_kin & (pz0 > 100.0) & has_vg
        & (r_vn >= 120.0) & (r_vn < 280.0) & (r_max < 135.0) & (r_ift < 135.0) & (theta < 55.0)
    )
    cr_ultra = fin_kin & (pz0 >= 12.0) & (pz0 <= 40.0)
    is_vault_lowpz_reg = (reg == REG_CR_LOWPZ) | (reg == REG_CR_LOWPZ_OUTER) | (reg == REG_CR_LOWPZ_EDGE)
    vault_v5 = (not is_tier2) & fin_kin & is_vault_lowpz_reg & (pz0 >= 25.0) & (pz0 < 100.0)
    is_w5 = cr_geom_far | cr_edge_vn | cr_halo_vn | cr_ultra | vault_v5

    # Independent L3 & L4 recomputation
    l3_raw = in_aprom & (~is_w1)
    l4_raw = np.zeros(n_rows, dtype=bool)
    if is_tier2:
        l4_raw |= in_kin_sr & (pid >= 5) & (~is_w1) & (~is_w2)
        l4_raw |= is_coll & np.isfinite(pz0) & (pz0 > 40.0) & (pz0 < 45.0) & (~(is_w1 | is_w2 | is_w3 | is_w4))
        allow_w5 = np.isfinite(pz0) & (pz0 > 100.0) & is_w5
        l4_raw |= in_eatlas & (~in_kin_sr) & (~in_aprom) & (~(is_w1 | is_w2 | is_w3 | is_w4 | allow_w5))
    else:
        l4_raw |= in_eatlas & (~in_kin_sr) & (~in_aprom) & (~(is_w1 | is_w2 | is_w3 | is_w4 | is_w5))

    if is_tier2:
        n_l2 = int(np.count_nonzero(l2_raw | ((flags & FLAG_BLIND_L2) != 0)))
        n_l3 = int(np.count_nonzero(l3_raw | ((flags & FLAG_BLIND_L3) != 0)))
        n_l4 = int(np.count_nonzero(l4_raw | ((flags & FLAG_BLIND_L4) != 0)))
        n_m2, n_m3, n_m4 = 0, 0, 0
    else:
        n_l2 = int(np.count_nonzero(l2_raw & ((flags & FLAG_BLIND_L2) == 0)))
        n_l3 = int(np.count_nonzero(l3_raw & ((flags & FLAG_BLIND_L3) == 0)))
        n_l4 = int(np.count_nonzero(l4_raw & ((flags & FLAG_BLIND_L4) == 0)))
        n_m2 = int(np.count_nonzero((flags & FLAG_BLIND_L2) != 0))
        n_m3 = int(np.count_nonzero((flags & FLAG_BLIND_L3) != 0))
        n_m4 = int(np.count_nonzero((flags & FLAG_BLIND_L4) != 0))

    if (n_l2 + n_l3 + n_l4) != 0:
        raise RuntimeError(
            f"BLINDING VIOLATION (L2/L3/L4) in stream {stream_name} (is_tier2={is_tier2}): "
            f"L2={n_l2}, L3={n_l3}, L4={n_l4}!"
        )

    return {
        "n_rows": int(n_rows),
        "n_leaked_l1": n_l1,
        "n_leaked_l2": n_l2,
        "n_leaked_l3": n_l3,
        "n_leaked_l4": n_l4,
        "n_leaked_l5": n_l5,
        "n_masked_vault_l2": n_m2,
        "n_masked_vault_l3": n_m3,
        "n_masked_vault_l4": n_m4,
    }


def run_python_self_test_blinding() -> bool:
    """Invoke PRODUCTION verify_stream_blinding() on all 12 poisoned cases + 5 R2 regressions + 3 negative controls."""
    syn_offsets: dict[int, tuple[bool, float, bool, float]] = {20170: (True, 2.0, True, 2.0)}

    def make_cols(**overrides: Any) -> dict[str, np.ndarray]:
        base_flags = (
            FLAG_IS_COLL
            | FLAG_HAS_RED
            | FLAG_DOWN_VALID
            | FLAG_DOWN_NOPS23_VALID
            | FLAG_VN0_VALID
            | FLAG_VN1_VALID
            | FLAG_PROMPT_BOTH_FITS
            | FLAG_IS_W1_PROMPT2H
            | FLAG_PASS_DOWN_SCINT_NOM
            | FLAG_PASS_KIN_SR_NOM
            | FLAG_IN_EMAX
            | FLAG_IN_E_ATLAS
            | FLAG_HAS_CAL_TIME
        )
        row: dict[str, Any] = {
            "run": 20170,
            "period_id": 6,
            "region_s227": REG_KIN_SR,
            "flags_s227": base_flags,
            "dist_coll": 0,
            "v20_q": 80.0,
            "v21_q": 80.0,
            "tim_q_match": 80.0,
            "ps0_q": 10.0,
            "ps1_q": 10.0,
            "ps0_q_maxraw": 10.0,
            "ps1_q_maxraw": 10.0,
            "pz0_gev": 150.0,
            "n_layers": 8,
            "ndof": 12.0,
            "chi2_ndf": 2.0,
            "r_max": 50.0,
            "r_ift": 50.0,
            "r_vn": 50.0,
            "theta_mrad": 10.0,
            "q0_raw": 80.0,
            "q1_raw": 80.0,
            "q0_red": 80.0,
            "q1_red": 80.0,
            "dt0": 0.2,
            "dt1": 0.2,
            "dt0_nops23": 0.2,
            "dt1_nops23": 0.2,
            "raw_delay_max": 0.1,
            "gm0_q_raw": np.nan,
            "gm1_q_raw": np.nan,
            "gm0_dt_raw": np.nan,
            "gm1_dt_raw": np.nan,
        }
        flag_clear = int(overrides.pop("flag_clear", 0))
        flag_set = int(overrides.pop("flag_set", 0))
        row["flags_s227"] = (int(row["flags_s227"]) & ~flag_clear) | flag_set
        row.update(overrides)
        return {k: np.array([v]) for k, v in row.items()}

    # Tuple: (case_name, cols, expected_error_substring_or_None, is_mc_stream)
    tests: list[tuple[str, dict[str, np.ndarray], str | None, bool]] = [
        ("C1_L1_dt", make_cols(q0_raw=45.0, q0_red=45.0, dt0=1.51, dt0_nops23=1.51), "(L1)", False),
        ("C2_L1_qred", make_cols(q0_raw=10.0, q0_red=31.0, dt0=2.0, dt0_nops23=2.0), "(L1)", False),
        ("C3_L1_nan", make_cols(q0_raw=np.nan, dt0=0.0, dt0_nops23=0.0), "(L1)", False),
        ("C4_L1_nops23", make_cols(dt0=0.2, dt0_nops23=1.8), "(L1)", False),
        ("C5_L1_psmaxraw", make_cols(region_s227=REG_NONE, flag_clear=FLAG_PASS_KIN_SR_NOM, ps0_q=2.4, ps0_q_maxraw=3.0, q0_raw=50.0, q0_red=50.0, dt0=2.0, dt0_nops23=2.0), "(L1)", False),
        ("C6_L1_uncal", make_cols(flag_clear=FLAG_HAS_CAL_TIME | FLAG_DOWN_VALID | FLAG_DOWN_NOPS23_VALID | FLAG_VN0_VALID | FLAG_VN1_VALID, dt0=np.nan, dt1=np.nan, q0_raw=50.0, raw_delay_max=0.51), "(L1)", False),
        # C7 uses period_id=1 (2023) so L4 does NOT mask a broken L2 check!
        ("C7_L2_band", make_cols(period_id=1, flag_clear=FLAG_HAS_RED | FLAG_IS_W1_PROMPT2H, q0_raw=9.7, q1_raw=1.0, q0_red=-1.0, q1_red=-1.0, dt0=1.6, dt0_nops23=1.6), "L2=1", False),
        ("C8_L3_aprom", make_cols(region_s227=REG_CR_GEOM_OUTER, flag_clear=FLAG_PASS_KIN_SR_NOM | FLAG_IS_W1_PROMPT2H, r_max=110.0, q0_raw=1.0, q1_raw=1.0, q0_red=1.0, q1_red=1.0), "L3=1", False),
        ("C9_L4_atlas", make_cols(region_s227=REG_NONE, flag_clear=FLAG_PASS_KIN_SR_NOM | FLAG_IN_EMAX | FLAG_IS_W1_PROMPT2H, r_max=150.0, q0_raw=0.0, q1_raw=0.0, q0_red=0.0, q1_red=0.0), "L4=1", False),
        ("C10_L4_vg_late", make_cols(region_s227=REG_NONE, flag_clear=FLAG_PASS_KIN_SR_NOM | FLAG_IN_EMAX | FLAG_IS_W1_PROMPT2H, flag_set=FLAG_VETOGM_ACTIVE | FLAG_IS_W3_VETOGM_PROMPT, r_max=150.0, q0_raw=0.0, q1_raw=0.0, q0_red=0.0, q1_red=0.0, gm0_q_raw=80.0, gm0_dt_raw=40.0), "L4=1", False),
        ("C11_L4_pz50", make_cols(region_s227=REG_NONE, flag_clear=FLAG_PASS_KIN_SR_NOM | FLAG_IN_EMAX | FLAG_IS_W1_PROMPT2H, pz0_gev=50.0, r_max=80.0, q0_raw=1.0, q1_raw=1.0, q0_red=1.0, q1_red=1.0), "L4=1", False),
        ("C12a_L5_ultra", make_cols(region_s227=REG_CR_ULTRALOWPZ, pz0_gev=40.5), "(L5)", False),
        ("C12b_L5_lowpz", make_cols(region_s227=REG_CR_LOWPZ, pz0_gev=100.01), "(L5)", False),
        # R2/R3 hardening regressions
        ("R2_cal_down_false", make_cols(flag_clear=FLAG_DOWN_VALID | FLAG_DOWN_NOPS23_VALID, dt0=np.nan, dt1=np.nan, raw_delay_max=0.1), "(L1)", False),
        ("R2_deadzone_42p5", make_cols(region_s227=REG_NONE, flag_clear=FLAG_PASS_KIN_SR_NOM | FLAG_IN_EMAX | FLAG_IS_W1_PROMPT2H, pz0_gev=42.5, r_max=80.0, q0_raw=1.0, q1_raw=1.0, q0_red=1.0, q1_red=1.0), "L4=1", False),
        ("R2_boundary_45p0", make_cols(region_s227=REG_NONE, flag_clear=FLAG_PASS_KIN_SR_NOM | FLAG_IN_EMAX | FLAG_IS_W1_PROMPT2H, pz0_gev=45.0, r_max=80.0, q0_raw=1.0, q1_raw=1.0, q0_red=1.0, q1_red=1.0), "L4=1", False),
        ("R2_unknown_pid255", make_cols(period_id=255, q0_raw=1.0, q1_raw=1.0, q0_red=1.0, q1_red=1.0), "L4=1", False),
        ("R2_w2_needs_q30", make_cols(flag_set=FLAG_IS_W2_NEGMIRROR, q0_raw=1.0, q1_raw=1.0, q0_red=1.0, q1_red=1.0, dt0=-3.0, dt1=0.2, dt0_nops23=-3.0, dt1_nops23=0.2), "L4=1", False),
        ("R3_forged_mc_in_data", make_cols(flag_set=FLAG_IS_MC, dt0=5.0, dt0_nops23=5.0), "(L5)", False),
        ("R3_forged_cosmic_dist0", make_cols(region_s227=REG_COSMIC, dist_coll=0, dt0=5.0, dt0_nops23=5.0), "(L1)", False),
        # 3 Negative Controls (MUST pass cleanly!)
        ("NC1_MC", make_cols(flag_set=FLAG_IS_MC, dt0=5.0, dt0_nops23=5.0), None, True),
        ("NC2_NonColl", make_cols(dist_coll=5, dt0=5.0, dt0_nops23=5.0), None, False),
        ("NC3_Prompt2H", make_cols(dt0=0.3, dt1=0.2, dt0_nops23=0.3, dt1_nops23=0.2), None, False),
    ]
    for name, cols, expect_token, is_mc_st in tests:
        err_msg: str | None = None
        try:
            verify_stream_blinding(
                f"self_test:{name}",
                cols,
                is_tier2=True,
                pre_vetogm_offsets=syn_offsets,
                is_mc_stream=is_mc_st,
            )
        except RuntimeError as exc:
            err_msg = str(exc)
        if expect_token is None:
            if err_msg is not None:
                raise RuntimeError(f"Production self-test blinding failed on {name}: unexpectedly blocked ({err_msg})")
        else:
            if err_msg is None or expect_token not in err_msg:
                raise RuntimeError(
                    f"Production self-test blinding failed on {name}: expected token '{expect_token}', got '{err_msg}'"
                )
    return True


# ══════════════════════════════════════════════════════════════════════════════
# 1. Global Mixed-Weight Efficiency & Adaptive 4-Edge VetoNu erfc Tomography
# ══════════════════════════════════════════════════════════════════════════════

def weighted_eff_and_err(
    pass_arr: np.ndarray,
    tot_arr: np.ndarray,
    pass_w2: np.ndarray,
    tot_w2: np.ndarray,
    min_err: float = 0.002,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact weighted binomial efficiency with global mixed-weight w_p_global/w_f_global
    guard preventing Stage 226 zero-pass/all-pass variance collapse.
    """
    t = np.asarray(tot_arr, dtype=np.float64)
    p = np.clip(np.asarray(pass_arr, dtype=np.float64), 0.0, np.maximum(t, 0.0))
    w2_t = np.maximum(np.asarray(tot_w2, dtype=np.float64), 0.0)
    w2_p = np.clip(np.asarray(pass_w2, dtype=np.float64), 0.0, w2_t)
    w2_f = np.maximum(w2_t - w2_p, 0.0)

    valid = (t > 0.0) & (w2_t > 0.0)
    eff = np.where(valid, p / np.maximum(t, 1e-12), np.nan)
    n_eff = np.where(valid, (t * t) / np.maximum(w2_t, 1e-12), 0.0)

    var_exact = np.where(
        valid,
        (((1.0 - eff) ** 2) * w2_p + (eff**2) * w2_f) / np.maximum(t * t, 1e-12),
        np.nan,
    )

    f_cnt = np.maximum(t - p, 0.0)
    pos_p = valid & (p > 0.0) & (w2_p > 0.0)
    pos_f = valid & (f_cnt > 0.0) & (w2_f > 0.0)
    w_eff_bin = np.where(valid, w2_t / np.maximum(t, 1e-12), 1.0)
    w_t_global = (
        max(float(np.sum(w2_t[valid])) / max(float(np.sum(t[valid])), 1e-12), 1.0)
        if np.any(valid)
        else 1.0
    )
    w_p_global = (
        max(float(np.sum(w2_p[pos_p])) / max(float(np.sum(p[pos_p])), 1e-12), 1.0)
        if np.any(pos_p)
        else w_t_global
    )
    w_f_global = (
        max(float(np.sum(w2_f[pos_f])) / max(float(np.sum(f_cnt[pos_f])), 1e-12), 1.0)
        if np.any(pos_f)
        else w_t_global
    )
    w_p_scale = np.maximum(w_eff_bin, w_p_global)
    w_f_scale = np.maximum(w_eff_bin, w_f_global)
    var_boundary = np.where(
        valid,
        (((1.0 - eff) ** 2) * (w_p_scale**2)) / np.maximum((t + w_p_scale) ** 2, 1e-12)
        + ((eff**2) * (w_f_scale**2)) / np.maximum((t + w_f_scale) ** 2, 1e-12),
        np.nan,
    )
    var_floor = np.maximum(var_boundary, 1.0 / np.maximum(4.0 * (n_eff**2), 4.0))
    err = np.sqrt(np.maximum(var_exact, var_floor))
    err = np.where(valid, np.maximum(err, min_err), np.nan)
    return eff, err, n_eff


def fit_1d_erfc_edge_adaptive(
    coords: np.ndarray,
    pass_1d: np.ndarray,
    tot_1d: np.ndarray,
    pass_w2_1d: np.ndarray,
    tot_w2_1d: np.ndarray,
    win_lo: float,
    win_hi: float,
    edge_init: float,
    rising: bool,
) -> dict[str, Any]:
    """Adaptive 2-pass 1D normal-CDF (erfc) fit around the observed 50% transition,
    using geomDB CAD edge as initial guess without pegging against tight bounds.
    """
    eff, err, n_eff = weighted_eff_and_err(pass_1d, tot_1d, pass_w2_1d, tot_w2_1d, min_err=0.002)
    mask = (
        (coords >= win_lo)
        & (coords <= win_hi)
        & np.isfinite(eff)
        & np.isfinite(err)
        & (err > 0.0)
        & (n_eff >= 2.0)
    )
    n_pts = int(np.count_nonzero(mask))
    if n_pts < 8:
        return {
            "valid": False,
            "edge_mm": None,
            "err_mm": None,
            "sigma_mm": None,
            "eps0": None,
            "bg": None,
            "chi2_ndof": None,
            "n_bins": n_pts,
        }

    cf, ef, sf = coords[mask], eff[mask], err[mask]
    if float(np.max(ef)) < 0.55 or float(np.min(ef)) > 0.45:
        return {
            "valid": False,
            "edge_mm": None,
            "err_mm": None,
            "sigma_mm": None,
            "eps0": None,
            "bg": None,
            "chi2_ndof": None,
            "n_bins": n_pts,
        }

    # Estimate empirical 50% crossing to center adaptive bounds cleanly
    mid_level = 0.5 * (float(np.percentile(ef, 90)) + float(np.percentile(ef, 10)))
    idx_mid = int(np.argmin(np.abs(ef - mid_level)))
    c_est = float(cf[idx_mid]) if math.isfinite(float(cf[idx_mid])) else edge_init

    c_lo = max(win_lo + 2.0, min(edge_init, c_est) - 35.0)
    c_hi = min(win_hi - 2.0, max(edge_init, c_est) + 35.0)
    if c_hi <= c_lo + 4.0:
        c_lo = win_lo + 2.0
        c_hi = win_hi - 2.0
    c0 = float(np.clip(c_est, c_lo + 1.0, c_hi - 1.0))
    sign = 1.0 if rising else -1.0

    def resid(par: np.ndarray) -> np.ndarray:
        eps0, c_edge, sig, bg = par
        pred = eps0 * ndtr(sign * (cf - c_edge) / np.maximum(sig, 1e-4)) + bg
        return (ef - pred) / sf

    p0 = np.array([0.96, c0, 7.0, 0.02], dtype=np.float64)
    lb = np.array([0.40, c_lo, 0.5, 0.0], dtype=np.float64)
    ub = np.array([1.05, c_hi, 45.0, 0.30], dtype=np.float64)
    p0 = np.clip(p0, lb + 1e-4, ub - 1e-4)

    try:
        res = least_squares(resid, p0, bounds=(lb, ub), method="trf", max_nfev=6000)
        ndof = max(1, n_pts - 4)
        chi2 = float(np.sum(res.fun**2))
        chi2_ndof = chi2 / ndof
        cov = np.linalg.pinv(res.jac.T @ res.jac) * max(1.0, chi2_ndof)
        err_c = float(math.sqrt(max(cov[1, 1], 0.0)))
        edge_val = float(res.x[1])
        not_pegged = (edge_val > c_lo + 0.5) and (edge_val < c_hi - 0.5)
        ok = bool(res.success and math.isfinite(edge_val) and math.isfinite(err_c) and err_c < 20.0 and not_pegged)
        return {
            "valid": ok,
            "edge_mm": edge_val,
            "err_mm": max(err_c, 0.05),
            "sigma_mm": float(res.x[2]),
            "eps0": float(res.x[0]),
            "bg": float(res.x[3]),
            "chi2_ndof": float(chi2_ndof),
            "n_bins": n_pts,
        }
    except (ValueError, RuntimeError, np.linalg.LinAlgError):
        return {
            "valid": False,
            "edge_mm": None,
            "err_mm": None,
            "sigma_mm": None,
            "eps0": None,
            "bg": None,
            "chi2_ndof": None,
            "n_bins": n_pts,
        }


def analyze_vetonu_4edge_tomo(meta_npz: dict[str, np.ndarray]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Fit all 4 real-data VetoNu edges (x_L, x_R, y_B, y_T) per layer (vn0, vn1, or)
    and per era group using geomDB [-140,+160]x[-196,+154] mm as initial guess,
    explicitly reporting Data - geomDB residuals.
    """
    edges_1d = meta_npz.get("tomo_vn4e_edges_1d")
    if edges_1d is None:
        return {"valid_4edges": False, "note": "missing tomo_vn4e_edges_1d"}, []
    coords = 0.5 * (edges_1d[:-1] + edges_1d[1:])

    # Exact §0 geomDB VetoNu initial guesses & generous adaptive windows
    cad = GEOMDB_CAD["vetonu"]
    edge_specs = [
        ("x_L", "x", -250.0, -50.0, cad["x_bounds_mm"][0], True),
        ("x_R", "x", 60.0, 250.0, cad["x_bounds_mm"][1], False),
        ("y_B", "y", -275.0, -100.0, cad["y_bounds_mm"][0], True),
        ("y_T", "y", 60.0, 250.0, cad["y_bounds_mm"][1], False),
    ]

    # Avoid double-counting overlapping Vault vs strided Tier-2 histograms:
    # Primary Data uses unprescaled `data_vault` (full r_vn < 280 coverage of all 4 edges);
    # falls back to mutually disjoint Tier-2 (`data_vetogm`, `data_wide`) only if Vault keys are absent.
    vault_has_tomo = any(k.startswith("tomo_vn4e__data_vault__") for k in meta_npz.keys())
    data_streams: tuple[str, ...] = ("data_vault",) if vault_has_tomo else ("data_vetogm", "data_wide")
    tier2_data_streams: tuple[str, ...] = ("data_vetogm", "data_wide")
    fluka_has_tomo = any(k.startswith("tomo_vn4e__fluka_v6__") for k in meta_npz.keys())
    mc_streams: tuple[str, ...] = ("fluka_v6",) if fluka_has_tomo else ("mc_muon_eos",)
    era_groups: dict[str, list[str]] = {
        "all": list(PERIOD_ID_TO_NAME.values()),
        "2022_2023": ["2022", "2023"],
        "2024_pre_post": ["2024_preCaloNu", "2024_postCaloNu"],
        "2024_CaloNu": ["2024_CaloNu"],
        "2025_2026": ["2025_p0013", "2025_p0014", "2026"],
    }

    def collect_1d(streams: tuple[str, ...], periods: list[str], ax: str, pr: str, suf: str) -> np.ndarray:
        acc = np.zeros(len(coords), dtype=np.float64)
        for st in streams:
            for per in periods:
                key = f"tomo_vn4e__{st}__{per}__h_vn4e_1d_{ax}_{pr}_{suf}"
                if key in meta_npz:
                    acc += np.asarray(meta_npz[key], dtype=np.float64)
        return acc

    def fit_group(streams: tuple[str, ...], periods: list[str], pr: str) -> dict[str, Any]:
        edges_out: dict[str, Any] = {}
        sigmas: list[float] = []
        chi2s: list[float] = []
        for ename, ax, wlo, whi, einit, rising in edge_specs:
            p_arr = collect_1d(streams, periods, ax, pr, "pass")
            t_arr = collect_1d(streams, periods, ax, pr, "tot")
            pw2 = collect_1d(streams, periods, ax, pr, "pass_w2")
            tw2 = collect_1d(streams, periods, ax, pr, "tot_w2")
            fit = fit_1d_erfc_edge_adaptive(coords, p_arr, t_arr, pw2, tw2, wlo, whi, einit, rising)
            edges_out[ename] = fit
            if fit["valid"]:
                sigmas.append(float(fit["sigma_mm"]))
                chi2s.append(float(fit["chi2_ndof"]))
        valid_4 = all(edges_out[e]["valid"] for e in ("x_L", "x_R", "y_B", "y_T"))
        rec: dict[str, Any] = {
            "x_L": edges_out["x_L"]["edge_mm"],
            "err_x_L": edges_out["x_L"]["err_mm"],
            "x_R": edges_out["x_R"]["edge_mm"],
            "err_x_R": edges_out["x_R"]["err_mm"],
            "y_B": edges_out["y_B"]["edge_mm"],
            "err_y_B": edges_out["y_B"]["err_mm"],
            "y_T": edges_out["y_T"]["edge_mm"],
            "err_y_T": edges_out["y_T"]["err_mm"],
            "sigma_mm": float(np.median(sigmas)) if sigmas else None,
            "chi2_ndof": float(np.mean(chi2s)) if chi2s else None,
            "valid_4edges": valid_4,
            "edge_details": edges_out,
        }
        if valid_4:
            x_l, x_r = float(rec["x_L"]), float(rec["x_R"])
            y_b, y_t = float(rec["y_B"]), float(rec["y_T"])
            rec["data_minus_geomdb_mm"] = {
                "dx_L": x_l - cad["x_bounds_mm"][0],
                "dx_R": x_r - cad["x_bounds_mm"][1],
                "dy_B": y_b - cad["y_bounds_mm"][0],
                "dy_T": y_t - cad["y_bounds_mm"][1],
                "dx_center": 0.5 * (x_l + x_r) - cad["center_mm"][0],
                "dy_center": 0.5 * (y_b + y_t) - cad["center_mm"][1],
                "dWx": (x_r - x_l) - cad["width_x_mm"],
                "dHy": (y_t - y_b) - cad["length_y_mm"],
            }
        else:
            rec["data_minus_geomdb_mm"] = None
        return rec

    by_layer: dict[str, Any] = {}
    by_era_group: dict[str, Any] = {}
    tsv_rows: list[dict[str, Any]] = []

    for pr_key, pr_lbl in (("vn0", "vn0"), ("vn1", "vn1"), ("vnor", "or")):
        d_fit = fit_group(data_streams, era_groups["all"], pr_key)
        m_fit = fit_group(mc_streams, era_groups["all"], pr_key)
        by_layer[pr_lbl] = {"data": d_fit, "mc": m_fit}
        for ename, _, _, _, cad_val, _ in edge_specs:
            de = d_fit["edge_details"][ename]
            me = m_fit["edge_details"][ename]
            tsv_rows.append(
                {
                    "era_group": "all",
                    "layer": pr_lbl,
                    "edge": ename,
                    "geomdb_mm": cad_val,
                    "data_edge_mm": de["edge_mm"],
                    "data_err_mm": de["err_mm"],
                    "data_sigma_mm": de["sigma_mm"],
                    "data_chi2_ndof": de["chi2_ndof"],
                    "mc_edge_mm": me["edge_mm"],
                    "mc_err_mm": me["err_mm"],
                    "data_minus_geomdb_mm": (de["edge_mm"] - cad_val) if de["valid"] else None,
                }
            )

    for eg_name, periods in era_groups.items():
        d_fit = fit_group(data_streams, periods, "vnor")
        by_era_group[eg_name] = d_fit

    tier2_crosscheck = fit_group(tier2_data_streams, era_groups["all"], "vnor")

    prim = by_layer["or"]["data"]
    summary = {
        "primary_data_streams": list(data_streams),
        "primary_mc_streams": list(mc_streams),
        "geomdb_initial_bounds_mm": {
            "x_L": cad["x_bounds_mm"][0],
            "x_R": cad["x_bounds_mm"][1],
            "y_B": cad["y_bounds_mm"][0],
            "y_T": cad["y_bounds_mm"][1],
        },
        "x_L": prim["x_L"],
        "err_x_L": prim["err_x_L"],
        "x_R": prim["x_R"],
        "err_x_R": prim["err_x_R"],
        "y_B": prim["y_B"],
        "err_y_B": prim["err_y_B"],
        "y_T": prim["y_T"],
        "err_y_T": prim["err_y_T"],
        "sigma_mm": prim["sigma_mm"],
        "chi2_ndof": prim["chi2_ndof"],
        "valid_4edges": prim["valid_4edges"],
        "data_minus_geomdb_mm": prim["data_minus_geomdb_mm"],
        "by_layer": by_layer,
        "by_era_group": by_era_group,
        "tier2_crosscheck": tier2_crosscheck,
    }
    return summary, tsv_rows


# ══════════════════════════════════════════════════════════════════════════════
# 2. VetoGm Per-Run Digitizer-2 Timing & MIP Calibration (Pass-0 & Full)
# ══════════════════════════════════════════════════════════════════════════════

def fit_vetogm_calibration(
    streams_cols: list[dict[str, np.memmap]],
    manifest_runs: dict[str, Any],
    min_run_hits: int = 5,
) -> dict[str, Any]:
    """Fit per-run VetoGm0/1 Digitizer-2 median `gm_dt_raw` offset, robust MAD sigma,
    MIP raw charge median, time-walk slope, and before-vs-after halo tagging recovery.
    Uses ONLY strictly unblinded W1 Prompt-2H + CR-Halo-VN + VR-Outer-Atlas rows!
    """
    vetogm_active_runs = {
        int(r)
        for r, v in manifest_runs.items()
        if bool(v.get("vetogm_active", False)) and not bool(v.get("dead_vetonu_hv", False))
    }

    run_gm0_dt: dict[int, list[np.ndarray]] = {}
    run_gm0_q: dict[int, list[np.ndarray]] = {}
    run_gm1_dt: dict[int, list[np.ndarray]] = {}
    run_gm1_q: dict[int, list[np.ndarray]] = {}
    halo_before_uncal = 0
    halo_evt_runs: list[np.ndarray] = []
    halo_evt_g0_ok: list[np.ndarray] = []
    halo_evt_g0_dt: list[np.ndarray] = []
    halo_evt_g0_q: list[np.ndarray] = []
    halo_evt_g1_ok: list[np.ndarray] = []
    halo_evt_g1_dt: list[np.ndarray] = []
    halo_evt_g1_q: list[np.ndarray] = []
    seen_event_keys: set[int] = set()

    for cols in streams_cols:
        if cols is None:
            continue
        flags = np.asarray(cols["flags_s227"], dtype=np.uint32)
        reg = np.asarray(cols["region_s227"], dtype=np.uint8)
        runs = np.asarray(cols["run"], dtype=np.int32)
        evids = np.asarray(cols["event_id"], dtype=np.uint64)
        r_vn = np.asarray(cols["r_vn"], dtype=np.float64)
        gm0_q = np.asarray(cols["gm0_q_raw"], dtype=np.float64)
        gm1_q = np.asarray(cols["gm1_q_raw"], dtype=np.float64)
        gm0_dt = np.asarray(cols["gm0_dt_raw"], dtype=np.float64)
        gm1_dt = np.asarray(cols["gm1_dt_raw"], dtype=np.float64)

        # Strictly unblinded W1 Prompt-2H or halo/outer-atlas on vetogm_active runs (ZERO L2/L3/L4!)
        blind_any = (flags & (FLAG_BLIND_L2 | FLAG_BLIND_L3 | FLAG_BLIND_L4)) != 0
        unblind_tag = (
            ((flags & FLAG_VETOGM_ACTIVE) != 0)
            & ((flags & FLAG_DEAD_VN_HV) == 0)
            & ((flags & FLAG_DOWN_VALID) != 0)
            & (~blind_any)
            & (
                ((flags & FLAG_IS_W1_PROMPT2H) != 0)
                | (reg == REG_CR_HALO_VN)
                | (reg == REG_CR_EDGE_VN)
                | (reg == REG_VR_OUTER_ATLAS)
                | (np.isfinite(r_vn) & (r_vn >= 120.0))
            )
        )
        if not np.any(unblind_tag):
            continue

        # Exact (run, event_id) deduplication across overlapping Vault & Tier-2A streams
        cand_idx = np.flatnonzero(unblind_tag)
        keys = (runs[cand_idx].astype(np.uint64) << np.uint64(40)) | (evids[cand_idx] & np.uint64(0xFFFFFFFFFF))
        if seen_event_keys:
            seen_arr = np.fromiter(seen_event_keys, dtype=np.uint64, count=len(seen_event_keys))
            keep_local = ~np.isin(keys, seen_arr)
            cand_idx = cand_idx[keep_local]
            keys = keys[keep_local]
        if len(cand_idx) == 0:
            continue
        uniq_keys, uniq_pos = np.unique(keys, return_index=True)
        cand_idx = cand_idx[uniq_pos]
        seen_event_keys.update(int(k) for k in uniq_keys)

        runs_c = runs[cand_idx]
        r_vn_c = r_vn[cand_idx]
        g0_q = gm0_q[cand_idx]
        g1_q = gm1_q[cand_idx]
        g0_dt = gm0_dt[cand_idx]
        g1_dt = gm1_dt[cand_idx]

        m0 = np.isfinite(g0_q) & (g0_q >= 30.0) & np.isfinite(g0_dt) & (np.abs(g0_dt) < 250.0)
        m1 = np.isfinite(g1_q) & (g1_q >= 30.0) & np.isfinite(g1_dt) & (np.abs(g1_dt) < 250.0)

        # Halo subset (r_vn >= 120 mm) for event-level before-vs-after tag count (h0 | h1)
        m_halo = np.isfinite(r_vn_c) & (r_vn_c >= 120.0)
        h0 = m_halo & np.isfinite(g0_q) & (g0_q >= 30.0) & np.isfinite(g0_dt)
        h1 = m_halo & np.isfinite(g1_q) & (g1_q >= 30.0) & np.isfinite(g1_dt)
        halo_any = h0 | h1
        halo_before_uncal += int(
            np.count_nonzero((h0 & (np.abs(g0_dt) < 4.5)) | (h1 & (np.abs(g1_dt) < 4.5)))
        )
        if np.any(halo_any):
            halo_evt_runs.append(runs_c[halo_any])
            halo_evt_g0_ok.append(h0[halo_any])
            halo_evt_g0_dt.append(g0_dt[halo_any])
            halo_evt_g0_q.append(g0_q[halo_any])
            halo_evt_g1_ok.append(h1[halo_any])
            halo_evt_g1_dt.append(g1_dt[halo_any])
            halo_evt_g1_q.append(g1_q[halo_any])

        if np.any(m0):
            r0, d0, q0 = runs_c[m0], g0_dt[m0], g0_q[m0]
            for rn in np.unique(r0):
                rni = int(rn)
                if vetogm_active_runs and rni not in vetogm_active_runs:
                    continue
                sel = r0 == rn
                run_gm0_dt.setdefault(rni, []).append(d0[sel])
                run_gm0_q.setdefault(rni, []).append(q0[sel])
        if np.any(m1):
            r1, d1, q1 = runs_c[m1], g1_dt[m1], g1_q[m1]
            for rn in np.unique(r1):
                rni = int(rn)
                if vetogm_active_runs and rni not in vetogm_active_runs:
                    continue
                sel = r1 == rn
                run_gm1_dt.setdefault(rni, []).append(d1[sel])
                run_gm1_q.setdefault(rni, []).append(q1[sel])

    all_runs = sorted(set(run_gm0_dt.keys()) | set(run_gm1_dt.keys()))
    runs_out: dict[str, Any] = {}
    tw_dt_list: list[np.ndarray] = []
    tw_q_list: list[np.ndarray] = []

    def robust_stats(vals: np.ndarray) -> tuple[float, float]:
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        sig = max(1.4826 * mad, 0.15)
        # Re-center inside +-3*sig core
        core = vals[np.abs(vals - med) <= max(4.5, 3.0 * sig)]
        if len(core) >= 5:
            med = float(np.median(core))
            sig = max(1.4826 * float(np.median(np.abs(core - med))), 0.15)
        return med, sig

    for rn in all_runs:
        d0 = np.concatenate(run_gm0_dt[rn]) if rn in run_gm0_dt else np.empty(0, dtype=np.float64)
        q0 = np.concatenate(run_gm0_q[rn]) if rn in run_gm0_q else np.empty(0, dtype=np.float64)
        d1 = np.concatenate(run_gm1_dt[rn]) if rn in run_gm1_dt else np.empty(0, dtype=np.float64)
        q1 = np.concatenate(run_gm1_q[rn]) if rn in run_gm1_q else np.empty(0, dtype=np.float64)

        v0 = len(d0) >= min_run_hits
        v1 = len(d1) >= min_run_hits
        gm0_t0, gm0_sig = robust_stats(d0) if v0 else (None, None)
        gm1_t0, gm1_sig = robust_stats(d1) if v1 else (None, None)
        gm0_mip = float(np.median(q0)) if len(q0) >= min_run_hits else None
        gm1_mip = float(np.median(q1)) if len(q1) >= min_run_hits else None

        if v0 and gm0_t0 is not None:
            tw_dt_list.append(d0 - gm0_t0)
            tw_q_list.append(q0)
        if v1 and gm1_t0 is not None:
            tw_dt_list.append(d1 - gm1_t0)
            tw_q_list.append(q1)

        runs_out[str(rn)] = {
            "gm0_t0_ns": gm0_t0,
            "gm0_sigma_ns": gm0_sig,
            "gm0_valid": v0,
            "gm1_t0_ns": gm1_t0,
            "gm1_sigma_ns": gm1_sig,
            "gm1_valid": v1,
            "gm0_mip_pc": gm0_mip,
            "gm1_mip_pc": gm1_mip,
            "n_tagged_gm0": int(len(d0)),
            "n_tagged_gm1": int(len(d1)),
            "n_tagged": int(len(d0) + len(d1)),
            "valid": bool(v0 or v1),
        }

    # Global time-walk slope: dt_cal = a + b / sqrt(q_raw)
    tw_slope = 0.0
    tw_intercept = 0.0
    if tw_dt_list:
        dt_all = np.concatenate(tw_dt_list)
        q_all = np.concatenate(tw_q_list)
        good_tw = np.isfinite(dt_all) & (np.abs(dt_all) < 6.0) & np.isfinite(q_all) & (q_all >= 30.0)
        if np.count_nonzero(good_tw) >= 20:
            x_inv = 1.0 / np.sqrt(q_all[good_tw])
            y_dt = dt_all[good_tw]
            A = np.column_stack([np.ones_like(x_inv), x_inv])
            coef, *_ = np.linalg.lstsq(A, y_dt, rcond=None)
            tw_intercept = float(coef[0])
            tw_slope = float(coef[1])

    # Count halo tags AFTER per-run + time-walk calibration at EVENT level (h0_cal | h1_cal), matching before_uncalibrated!
    halo_after_cal = 0
    if halo_evt_runs:
        hr = np.concatenate(halo_evt_runs)
        h0_ok = np.concatenate(halo_evt_g0_ok)
        h0_dt = np.concatenate(halo_evt_g0_dt)
        h0_q = np.concatenate(halo_evt_g0_q)
        h1_ok = np.concatenate(halo_evt_g1_ok)
        h1_dt = np.concatenate(halo_evt_g1_dt)
        h1_q = np.concatenate(halo_evt_g1_q)
        for rn_val in np.unique(hr):
            info = runs_out.get(str(int(rn_val)))
            if not info:
                continue
            sel = hr == rn_val
            evt_pass = np.zeros(int(np.count_nonzero(sel)), dtype=bool)
            if info["gm0_valid"] and info["gm0_t0_ns"] is not None:
                q0s = np.maximum(h0_q[sel], 1.0)
                dt0_cal = (h0_dt[sel] - float(info["gm0_t0_ns"])) - (tw_intercept + tw_slope / np.sqrt(q0s))
                evt_pass |= h0_ok[sel] & np.isfinite(dt0_cal) & (np.abs(dt0_cal) < 4.5)
            if info["gm1_valid"] and info["gm1_t0_ns"] is not None:
                q1s = np.maximum(h1_q[sel], 1.0)
                dt1_cal = (h1_dt[sel] - float(info["gm1_t0_ns"])) - (tw_intercept + tw_slope / np.sqrt(q1s))
                evt_pass |= h1_ok[sel] & np.isfinite(dt1_cal) & (np.abs(dt1_cal) < 4.5)
            halo_after_cal += int(np.count_nonzero(evt_pass))

    return {
        "n_vetogm_active_runs_manifest": len(vetogm_active_runs),
        "n_runs_calibrated": sum(1 for v in runs_out.values() if v["valid"]),
        "time_walk_model": {
            "formula": "dt_tw = intercept + slope / sqrt(q_raw_pc)",
            "intercept_ns": tw_intercept,
            "slope_ns_sqrt_pc": tw_slope,
        },
        "n_halo_tagged_before_vs_after": {
            "before_uncalibrated": int(halo_before_uncal),
            "after_calibrated": int(halo_after_cal),
        },
        "runs": runs_out,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 3. 7-Era Smooth Regularized 5D Muon Flux Reweighting & 2025/2023 FLUKA Ratio
# ══════════════════════════════════════════════════════════════════════════════

def _extract_5d_flux_rows(
    cols: dict[str, np.memmap],
    is_mc: bool,
    partition_mode: str = "all",
) -> dict[str, np.ndarray]:
    """Extract strictly unblinded incoming 5D muon phase-space
    (x_vn, y_vn, tx, ty, ln_p) + charge + period_id + weight + run WITHOUT pre-subsampling
    so era/charge splitting occurs before any subsampling.
    partition_mode:
      - 'vault_core'      : strictly inside Vault envelope (r_max<135 & r_ift<135 & theta<55 & pz0>=25)
      - 'tier2_complement': exact complement outside Vault envelope (zero double-counting!)
      - 'all'             : all unblinded rows
    """
    flags = np.asarray(cols["flags_s227"], dtype=np.uint32)
    reg = np.asarray(cols["region_s227"], dtype=np.uint8)
    p0 = np.asarray(cols["p0_gev"], dtype=np.float64)
    pz0 = np.asarray(cols["pz0_gev"], dtype=np.float64)
    px0 = np.asarray(cols["px0_gev"], dtype=np.float64)
    py0 = np.asarray(cols["py0_gev"], dtype=np.float64)
    x_vn = np.asarray(cols["x_vn"], dtype=np.float64)
    y_vn = np.asarray(cols["y_vn"], dtype=np.float64)
    r_vn = np.asarray(cols["r_vn"], dtype=np.float64)
    r_max = np.asarray(cols["r_max"], dtype=np.float64)
    r_ift = np.asarray(cols["r_ift"], dtype=np.float64)
    theta = np.asarray(cols["theta_mrad"], dtype=np.float64)
    chg = np.asarray(cols["charge"], dtype=np.int8)
    pid = np.asarray(cols["period_id"], dtype=np.uint8)
    w = np.asarray(cols["weight"], dtype=np.float64)
    runs = np.asarray(cols["run"], dtype=np.int32)

    kin_ok = (
        np.isfinite(p0) & (p0 >= 12.0) & (p0 <= 3000.0)
        & np.isfinite(pz0) & (pz0 > 0.0)
        & np.isfinite(px0) & np.isfinite(py0)
        & np.isfinite(x_vn) & np.isfinite(y_vn)
        & np.isfinite(r_vn) & (r_vn < 280.0)
        & np.isfinite(theta) & (theta < 130.0)
        & ((chg == -1) | (chg == 1))
        & np.isfinite(w) & (w > 0.0)
    )
    if is_mc:
        sel = kin_ok & ((flags & FLAG_PASS_DOWN_SCINT_NOM) != 0)
    else:
        blind_any = (flags & (FLAG_BLIND_L2 | FLAG_BLIND_L3 | FLAG_BLIND_L4)) != 0
        sel = (
            kin_ok
            & ((flags & FLAG_IS_COLL) != 0)
            & ((flags & FLAG_DEAD_VN_HV) == 0)
            & ((flags & FLAG_PASS_DOWN_SCINT_NOM) != 0)
            & (~blind_any)
            & (
                ((flags & FLAG_IS_W1_PROMPT2H) != 0)
                | (reg == REG_CR_ULTRALOWPZ)
                | (reg == REG_CR_EDGE_VN)
                | (reg == REG_CR_HALO_VN)
                | (reg == REG_VR_OUTER_ATLAS)
            )
        )
        # Vault V3/V4 omits 2022-2024 (has_vg==0) high-pz r_vn>=120 outer tracks (since inCrHaloVn requires hasVetoGm):
        # exclude that exact empty slice from `in_vault_covered` so Tier-2 `data_wide` fills it cleanly with 0 double-counting!
        has_vg = (flags & FLAG_HAS_VETOGM) != 0
        vault_22_24_halo_gap = (
            (~has_vg)
            & (pz0 > 100.0)
            & (r_vn >= 120.0)
            & ((r_max >= 95.0) | (r_ift >= 95.0) | (theta >= 25.0))
        )
        in_vault_covered = (
            np.isfinite(r_max) & (r_max < 135.0)
            & np.isfinite(r_ift) & (r_ift < 135.0)
            & (theta < 55.0)
            & (pz0 >= 25.0)
            & (~vault_22_24_halo_gap)
        )
        if partition_mode == "vault_core":
            sel &= in_vault_covered
        elif partition_mode == "tier2_complement":
            sel &= ~in_vault_covered

    idx = np.flatnonzero(sel)
    w_sel = w[idx].copy()

    # For FLUKA MC (fluka_v6 + fluka_210007 joined), normalize stratum_id==20 (raw 210007)
    # onto stratum_id==0 (Vault V6 luminosity-normalized) in r_vn in [100,160), then PARTITION
    # DISJOINTLY (stratum_id==0 for r_vn < 160 mm, rescaled stratum_id==20 for r_vn >= 160 mm)
    # so there is ZERO 2x double-counting in the overlap region!
    if is_mc and "stratum_id" in cols and len(idx) > 0:
        sid = np.asarray(cols["stratum_id"], dtype=np.uint8)[idx]
        m_v6 = sid == 0
        m_21 = sid == 20
        if np.any(m_v6) and np.any(m_21):
            rv = r_vn[idx]
            ov_v6 = m_v6 & (rv >= 100.0) & (rv < 160.0)
            ov_21 = m_21 & (rv >= 100.0) & (rv < 160.0)
            sw_v6 = float(np.sum(w_sel[ov_v6])) if np.any(ov_v6) else 0.0
            sw_21 = float(np.sum(w_sel[ov_21])) if np.any(ov_21) else 0.0
            if sw_v6 > 0.0 and sw_21 > 0.0:
                w_sel[m_21] *= (sw_v6 / sw_21)
                keep_disjoint = (m_v6 & (rv < 160.0)) | (m_21 & (rv >= 160.0))
                idx = idx[keep_disjoint]
                w_sel = w_sel[keep_disjoint]
            else:
                # No overlap -> keep Vault V6 only so relative flux norm is never corrupted
                idx = idx[m_v6]
                w_sel = w_sel[m_v6]

    tx = px0[idx] / np.maximum(pz0[idx], 1e-6)
    ty = py0[idx] / np.maximum(pz0[idx], 1e-6)
    ln_p = np.log(p0[idx])
    return {
        "X": np.column_stack([x_vn[idx], y_vn[idx], tx, ty, ln_p]).astype(np.float64),
        "charge": chg[idx],
        "period_id": pid[idx],
        "w": w_sel,
        "run": runs[idx],
    }


def _subsample_cell(
    X: np.ndarray,
    w: np.ndarray,
    max_rows: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if len(w) <= max_rows:
        return X, w
    rng = np.random.default_rng(seed)
    sel = np.sort(rng.choice(len(w), size=max_rows, replace=False))
    scale = float(np.sum(w)) / max(float(np.sum(w[sel])), 1e-12)
    return X[sel], w[sel] * scale


def fit_5d_flux_by_era(
    data_vault: dict[str, np.memmap] | None,
    data_vetogm: dict[str, np.memmap] | None,
    data_wide: dict[str, np.memmap] | None,
    fluka_cols: dict[str, np.memmap] | None,
    meta_npz: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Fit 7-era smooth regularized 5D log-ratio reweighting histograms w_e(x,y,tx,ty,ln_p,q)
    with octant-holdout closure and 2025/2023 FLUKA fort.30 ratio.
    """
    out: dict[str, Any] = {
        "feature_order": ["x_vn_mm", "y_vn_mm", "tx", "ty", "ln_p_gev"],
        "domain": {"r_vn_max_mm": 280.0, "theta_max_mrad": 130.0, "p_range_gev": [12.0, 3000.0]},
        "total_muon_flux_norm": 1.0,
        "eras": {},
        "octant_holdout_closure": {},
        "fluka_2025_over_2023_ratio": {"total_ratio": 1.0},
    }

    # 1) Exact per-primary 2025 / 2023 FLUKA fort.30 generator ratio from s227_soa_meta.npz
    w25 = meta_npz.get("fluka_2025_fort30__sum_w")
    w23 = meta_npz.get("fluka_2023_largescoplane__sum_w")
    w25_2 = meta_npz.get("fluka_2025_fort30__sum_w2")
    w23_2 = meta_npz.get("fluka_2023_largescoplane__sum_w2")
    if w25 is not None and w23 is not None:
        has_nprim = (
            "fluka_2025_fort30__n_primaries" in meta_npz
            and "fluka_2023_largescoplane__n_primaries" in meta_npz
        )
        n25 = float(np.asarray(meta_npz["fluka_2025_fort30__n_primaries"]).ravel()[0]) if has_nprim else 5.0e8
        n23 = float(np.asarray(meta_npz["fluka_2023_largescoplane__n_primaries"]).ravel()[0]) if has_nprim else 1.0e8
        # If soa_builder already normalized sum_w by 1/N_prim, use directly; otherwise divide here!
        w25_pp = np.asarray(w25, dtype=np.float64) if has_nprim else (np.asarray(w25, dtype=np.float64) / max(n25, 1.0))
        w23_pp = np.asarray(w23, dtype=np.float64) if has_nprim else (np.asarray(w23, dtype=np.float64) / max(n23, 1.0))
        w25_2_pp = (
            (np.asarray(w25_2, dtype=np.float64) if has_nprim else (np.asarray(w25_2, dtype=np.float64) / max(n25 * n25, 1.0)))
            if w25_2 is not None
            else None
        )
        w23_2_pp = (
            (np.asarray(w23_2, dtype=np.float64) if has_nprim else (np.asarray(w23_2, dtype=np.float64) / max(n23 * n23, 1.0)))
            if w23_2 is not None
            else None
        )
        x_e = np.asarray(meta_npz["fort30_x_edges_mm"], dtype=np.float64)
        y_e = np.asarray(meta_npz["fort30_y_edges_mm"], dtype=np.float64)
        lnp_e = np.asarray(meta_npz["fort30_lnp_edges"], dtype=np.float64)
        xc = 0.5 * (x_e[:-1] + x_e[1:])
        yc = 0.5 * (y_e[:-1] + y_e[1:])
        rr = np.hypot(xc[:, None], yc[None, :])
        r_bins = [(0.0, 100.0, "r_0_100"), (100.0, 160.0, "r_100_160"), (160.0, 280.0, "r_160_280")]
        tot25_pp = float(np.sum(w25_pp))
        tot23_pp = float(np.sum(w23_pp))
        raw25_in = (
            float(np.asarray(meta_npz["fluka_2025_fort30__raw_sum_w_in_acc"]).ravel()[0])
            if "fluka_2025_fort30__raw_sum_w_in_acc" in meta_npz
            else (tot25_pp * n25)
        )
        raw23_in = (
            float(np.asarray(meta_npz["fluka_2023_largescoplane__raw_sum_w_in_acc"]).ravel()[0])
            if "fluka_2023_largescoplane__raw_sum_w_in_acc" in meta_npz
            else (tot23_pp * n23)
        )
        ratio_by_charge: dict[str, Any] = {
            "total_ratio": float(tot25_pp / tot23_pp) if tot23_pp > 1e-30 else 1.0,
            "normalization": "per_primary",
            "n_primaries_2025": n25,
            "n_primaries_2023": n23,
            "sum_w_per_primary_2025": tot25_pp,
            "sum_w_per_primary_2023": tot23_pp,
            "raw_sum_w_2025_total": raw25_in,
            "raw_sum_w_2023_total": raw23_in,
            "raw_sum_w_ratio_unnormalized": float(raw25_in / raw23_in) if raw23_in > 1e-30 else None,
        }
        for qi, qlbl in ((0, "mu-"), (1, "mu+")):
            s25_tot = float(np.sum(w25_pp[qi]))
            s23_tot = float(np.sum(w23_pp[qi]))
            # Normalize to unit shape density before comparing radial/energy spectra
            p25_xy = np.sum(w25_pp[qi], axis=(2, 3, 4)) / max(s25_tot, 1e-30)
            p23_xy = np.sum(w23_pp[qi], axis=(2, 3, 4)) / max(s23_tot, 1e-30)
            p25_p = np.sum(w25_pp[qi], axis=(0, 1, 2, 3)) / max(s25_tot, 1e-30)
            p23_p = np.sum(w23_pp[qi], axis=(0, 1, 2, 3)) / max(s23_tot, 1e-30)
            rb_out = {}
            for rlo, rhi, rlbl in r_bins:
                rmask = (rr >= rlo) & (rr < rhi)
                f25 = float(np.sum(p25_xy[rmask]))
                f23 = float(np.sum(p23_xy[rmask]))
                rb_out[rlbl] = {
                    "frac_2025": f25,
                    "frac_2023": f23,
                    "ratio_2025_over_2023": (f25 / f23) if f23 > 0.0 else None,
                }
            ratio_by_charge[qlbl] = {
                "sum_w_per_primary_2025": s25_tot,
                "sum_w_per_primary_2023": s23_tot,
                "per_primary_ratio_2025_over_2023": float(s25_tot / s23_tot) if s23_tot > 1e-30 else None,
                "radial_shape_ratio": rb_out,
                "lnp_edges": [float(v) for v in lnp_e],
                "lnp_ratio_2025_over_2023": [
                    float(a / b) if b > 1e-12 else None for a, b in zip(p25_p, p23_p)
                ],
                "kish_neff_2025": float((s25_tot**2) / max(float(np.sum(w25_2_pp[qi])), 1e-30)) if w25_2_pp is not None else None,
                "kish_neff_2023": float((s23_tot**2) / max(float(np.sum(w23_2_pp[qi])), 1e-30)) if w23_2_pp is not None else None,
            }
        out["fluka_2025_over_2023_ratio"] = ratio_by_charge

    if fluka_cols is None:
        return out

    # 2) Extract non-overlapping Data (Vault core + Tier-2 exact complement) & FLUKA 5D rows
    d_chunks: list[dict[str, np.ndarray]] = []
    if data_vault is not None:
        d_chunks.append(_extract_5d_flux_rows(data_vault, is_mc=False, partition_mode="vault_core"))
        t2_mode = "tier2_complement"
    else:
        t2_mode = "all"
    for c_t2 in (data_vetogm, data_wide):
        if c_t2 is not None:
            d_chunks.append(_extract_5d_flux_rows(c_t2, is_mc=False, partition_mode=t2_mode))
    d_chunks = [ch for ch in d_chunks if len(ch["w"]) > 0]
    mc_data = _extract_5d_flux_rows(fluka_cols, is_mc=True, partition_mode="all")
    if not d_chunks or len(mc_data["w"]) < 200:
        return out

    X_d_all = np.vstack([ch["X"] for ch in d_chunks])
    q_d_all = np.concatenate([ch["charge"] for ch in d_chunks])
    pid_d_all = np.concatenate([ch["period_id"] for ch in d_chunks])
    w_d_all = np.concatenate([ch["w"] for ch in d_chunks])
    r_d_all = np.concatenate([ch["run"] for ch in d_chunks])
    out["total_muon_flux_norm"] = float(np.sum(w_d_all)) / max(float(np.sum(mc_data["w"])), 1e-12)

    # Compact 5D bin edges for fast Contract-2 lookup table (saved in JSON & used by WP3 MFMC!)
    # Marginalized + 3D (r_vn, theta, ln_p) smooth log-ratio lookup + XGBoost OOF Kish diagnostics
    r_edges = np.array([0.0, 60.0, 95.0, 120.0, 150.0, 185.0, 225.0, 280.0], dtype=np.float64)
    th_edges = np.array([0.0, 15.0, 25.0, 40.0, 60.0, 90.0, 130.0], dtype=np.float64)
    lnp_edges = np.linspace(math.log(12.0), math.log(3000.0), 9)
    out["lookup_edges"] = {
        "r_vn_mm": [float(v) for v in r_edges],
        "theta_mrad": [float(v) for v in th_edges],
        "ln_p_gev": [float(v) for v in lnp_edges],
    }

    def fit_single_reweight(
        X_d: np.ndarray,
        w_d: np.ndarray,
        X_m: np.ndarray,
        w_m: np.ndarray,
        seed: int,
    ) -> dict[str, Any]:
        n_d = len(w_d)
        n_m = len(w_m)
        if n_d < 100 or n_m < 100:
            return {"valid": False, "n_data": int(n_d), "n_mc": int(n_m)}

        # 5-fold OOF regularized XGBoost density-ratio classifier (strict nthread=1!)
        rng = np.random.default_rng(seed)
        n_folds = 5
        fd = rng.integers(0, n_folds, size=n_d)
        fm = rng.integers(0, n_folds, size=n_m)
        log_odds = np.zeros(n_m, dtype=np.float64)

        for k in range(n_folds):
            tr_d = fd != k
            tr_m = fm != k
            va_m = fm == k
            if not np.any(va_m) or not np.any(tr_d) or not np.any(tr_m):
                continue
            sw_d = float(np.sum(w_d[tr_d]))
            sw_m = float(np.sum(w_m[tr_m]))
            neff_d = (sw_d * sw_d) / max(float(np.sum(w_d[tr_d] ** 2)), 1e-12)
            neff_m = (sw_m * sw_m) / max(float(np.sum(w_m[tr_m] ** 2)), 1e-12)
            n_scale = max(10000.0, min(neff_d, neff_m))
            wd_norm = w_d[tr_d] * (n_scale / max(sw_d, 1e-12))
            wm_norm = w_m[tr_m] * (n_scale / max(sw_m, 1e-12))

            X_tr = np.vstack([X_d[tr_d], X_m[tr_m]])
            y_tr = np.concatenate([np.ones(np.count_nonzero(tr_d)), np.zeros(np.count_nonzero(tr_m))])
            sw_tr = np.concatenate([wd_norm, wm_norm])

            clf = xgb.XGBClassifier(
                n_estimators=80,
                max_depth=4,
                learning_rate=0.08,
                subsample=0.8,
                colsample_bytree=0.9,
                min_child_weight=50.0,
                reg_lambda=20.0,
                reg_alpha=1.0,
                objective="binary:logistic",
                tree_method="hist",
                nthread=1,
                random_state=seed + k,
                verbosity=0,
            )
            clf.fit(X_tr, y_tr, sample_weight=sw_tr)
            p_va = np.clip(clf.predict_proba(X_m[va_m])[:, 1].astype(np.float64), 1e-5, 1.0 - 1e-5)
            log_odds[va_m] = np.log(p_va / (1.0 - p_va))

        ratio = np.exp(np.clip(log_odds, -6.0, 6.0))
        cap = float(np.percentile(ratio, 99.5))
        ratio = np.clip(ratio, 0.05, max(cap, 1.0))
        w_rw = w_m * ratio
        w_rw *= float(np.sum(w_d)) / max(float(np.sum(w_rw)), 1e-12)
        neff = float((np.sum(w_rw) ** 2) / max(float(np.sum(w_rw**2)), 1e-12))

        # Project smooth regularized 3D (r_vn, theta, ln_p) weight tensor for fast lookup
        r_m = np.hypot(X_m[:, 0], X_m[:, 1])
        th_m = np.hypot(X_m[:, 2], X_m[:, 3]) * 1000.0
        lnp_m = X_m[:, 4]
        h_num, _ = np.histogramdd(
            np.column_stack([r_m, th_m, lnp_m]),
            bins=[r_edges, th_edges, lnp_edges],
            weights=w_rw,
        )
        h_den, _ = np.histogramdd(
            np.column_stack([r_m, th_m, lnp_m]),
            bins=[r_edges, th_edges, lnp_edges],
            weights=w_m,
        )
        # Empirical Bayes shrinkage toward global norm ratio
        g_norm = float(np.sum(w_rw)) / max(float(np.sum(w_m)), 1e-12)
        prior_n = 5.0
        w_grid = (h_num + prior_n * g_norm) / np.maximum(h_den + prior_n, 1e-12)
        log_w_grid = np.log(np.clip(w_grid / max(g_norm, 1e-12), 0.1, 10.0))

        return {
            "valid": True,
            "n_data": int(n_d),
            "n_mc": int(n_m),
            "sum_w_data": float(np.sum(w_d)),
            "kish_neff": neff,
            "ratio_p99p5_cap": cap,
            "global_scale_data_over_mc": g_norm,
            "log_ratio_3d_grid": log_w_grid.tolist(),
        }

    # Fit per-era7 x charge (-1, +1) — split by era/charge BEFORE any subsampling!
    for e_idx, era in enumerate(ERA7_ORDER):
        era_pids = [5, 6] if era == "2025" else [k for k, v in PERIOD_ID_TO_NAME.items() if v == era]
        e_mask = np.isin(pid_d_all, era_pids)
        matched_runs = sorted(int(x) for x in np.unique(r_d_all[e_mask])) if np.any(e_mask) else []
        era_rec: dict[str, Any] = {
            "unique_data_runs": len(matched_runs),
            "by_charge": {},
        }
        for q_val, q_lbl in ((-1, "mu-"), (1, "mu+")):
            dm = e_mask & (q_d_all == q_val)
            mm = mc_data["charge"] == q_val
            cell_seed = 22710 + e_idx * 10 + (0 if q_val < 0 else 1)
            Xd_cell, wd_cell = _subsample_cell(X_d_all[dm], w_d_all[dm], max_rows=150_000, seed=cell_seed)
            Xm_cell, wm_cell = _subsample_cell(mc_data["X"][mm], mc_data["w"][mm], max_rows=200_000, seed=cell_seed + 5)
            era_rec["by_charge"][q_lbl] = fit_single_reweight(
                Xd_cell, wd_cell, Xm_cell, wm_cell, seed=cell_seed
            )
        out["eras"][era] = era_rec

    # 3) Octant-holdout closure test (hold out phi octant 0: [-pi, -3pi/4), test density closure)
    Xd_ho, wd_ho = _subsample_cell(X_d_all, w_d_all, max_rows=250_000, seed=22770)
    Xm_ho, wm_ho = _subsample_cell(mc_data["X"], mc_data["w"], max_rows=250_000, seed=22771)
    phi_d = np.arctan2(Xd_ho[:, 1], Xd_ho[:, 0])
    phi_m = np.arctan2(Xm_ho[:, 1], Xm_ho[:, 0])
    hold_d = (phi_d >= -math.pi) & (phi_d < -0.75 * math.pi)
    hold_m = (phi_m >= -math.pi) & (phi_m < -0.75 * math.pi)
    if np.count_nonzero(~hold_d) >= 500 and np.count_nonzero(hold_d) >= 50 and np.count_nonzero(hold_m) >= 50:
        tr_d = ~hold_d
        tr_m = ~hold_m
        sw_d = float(np.sum(wd_ho[tr_d]))
        sw_m = float(np.sum(wm_ho[tr_m]))
        neff_d = (sw_d * sw_d) / max(float(np.sum(wd_ho[tr_d] ** 2)), 1e-12)
        neff_m = (sw_m * sw_m) / max(float(np.sum(wm_ho[tr_m] ** 2)), 1e-12)
        n_scale_ho = max(10000.0, min(neff_d, neff_m))
        clf = xgb.XGBClassifier(
            n_estimators=80,
            max_depth=4,
            learning_rate=0.08,
            min_child_weight=50.0,
            reg_lambda=20.0,
            tree_method="hist",
            nthread=1,
            random_state=22777,
            verbosity=0,
        )
        X_tr = np.vstack([Xd_ho[tr_d], Xm_ho[tr_m]])
        y_tr = np.concatenate([np.ones(np.count_nonzero(tr_d)), np.zeros(np.count_nonzero(tr_m))])
        sw_tr = np.concatenate(
            [
                wd_ho[tr_d] * (n_scale_ho / max(sw_d, 1e-12)),
                wm_ho[tr_m] * (n_scale_ho / max(sw_m, 1e-12)),
            ]
        )
        clf.fit(X_tr, y_tr, sample_weight=sw_tr)
        p_ho = np.clip(clf.predict_proba(Xm_ho[hold_m])[:, 1].astype(np.float64), 1e-5, 1.0 - 1e-5)
        w_ho_pred = wm_ho[hold_m] * np.clip(p_ho / (1.0 - p_ho), 0.05, 20.0) * (sw_d / max(sw_m, 1e-12))
        obs_ho = float(np.sum(wd_ho[hold_d]))
        pred_ho = float(np.sum(w_ho_pred))
        rel_err = (pred_ho - obs_ho) / max(obs_ho, 1e-12)
        out["octant_holdout_closure"] = {
            "held_out_octant": 0,
            "phi_range_rad": [-math.pi, -0.75 * math.pi],
            "obs_sum_w": obs_ho,
            "pred_sum_w": pred_ho,
            "rel_err": float(rel_err),
            "passes_10pct": bool(abs(rel_err) < 0.10),
        }

    return out


# ══════════════════════════════════════════════════════════════════════════════
# 4. G3 `t0_quiet` Decomposition of Stage 226's 4,408 CR-Geom-Far Events
# ══════════════════════════════════════════════════════════════════════════════

def decompose_g3_t0_quiet(
    data_vault: dict[str, np.memmap] | None,
    tier2_streams: list[dict[str, np.memmap] | None] | None = None,
) -> dict[str, Any]:
    """Exact breakdown of CR-Geom-Far t0_quiet events (`pz0>100, r_vn<120, r_max<135,
    r_ift<135, theta<55`, `(r_max>=125 || r_ift>=118 || theta>=45)`, `q0_raw<40 && q1_raw<40`)
    by (r_max<100 vs >=100) x (v10/11 quiet vs hit) x (in_station0/n_clusters0) x (x_vn, y_vn quadrant).
    Primary rates come from unprescaled `data_vault`; `in_station0`/`n_clusters0` are also
    evaluated on raw-PHYS Tier-2 (`data_vetogm` + `data_wide`) where those branches are populated!
    """
    def _select_t0_quiet(cols: dict[str, np.memmap]) -> np.ndarray:
        flags = np.asarray(cols["flags_s227"], dtype=np.uint32)
        pz0 = np.asarray(cols["pz0_gev"], dtype=np.float64)
        r_max = np.asarray(cols["r_max"], dtype=np.float64)
        r_ift = np.asarray(cols["r_ift"], dtype=np.float64)
        r_vn = np.asarray(cols["r_vn"], dtype=np.float64)
        theta = np.asarray(cols["theta_mrad"], dtype=np.float64)
        q0 = np.asarray(cols["q0_raw"], dtype=np.float64)
        q1 = np.asarray(cols["q1_raw"], dtype=np.float64)
        blind_any = (flags & (FLAG_BLIND_L2 | FLAG_BLIND_L3 | FLAG_BLIND_L4)) != 0
        cr_geom_far = (
            ((flags & FLAG_IS_COLL) != 0)
            & ((flags & FLAG_DEAD_VN_HV) == 0)
            & ((flags & FLAG_PASS_DOWN_SCINT_NOM) != 0)
            & (~blind_any)
            & np.isfinite(pz0) & (pz0 > 100.0)
            & np.isfinite(r_vn) & (r_vn < 120.0)
            & np.isfinite(r_max) & (r_max < 135.0)
            & np.isfinite(r_ift) & (r_ift < 135.0)
            & np.isfinite(theta) & (theta < 55.0)
            & ((r_max >= 125.0) | (r_ift >= 118.0) | (theta >= 45.0))
        )
        return cr_geom_far & np.isfinite(q0) & (q0 < 40.0) & np.isfinite(q1) & (q1 < 40.0)

    if data_vault is None:
        return {"valid": False, "n_total_raw": 0, "sum_w_total": 0.0}

    t0_quiet = _select_t0_quiet(data_vault)
    r_max = np.asarray(data_vault["r_max"], dtype=np.float64)
    v10 = np.asarray(data_vault["v10_q_raw"], dtype=np.float64)
    v11 = np.asarray(data_vault["v11_q_raw"], dtype=np.float64)
    x_vn = np.asarray(data_vault["x_vn"], dtype=np.float64)
    y_vn = np.asarray(data_vault["y_vn"], dtype=np.float64)
    in_st0 = np.asarray(data_vault["in_station0"], dtype=np.uint8)
    n_cl0 = np.asarray(data_vault["n_clusters0"], dtype=np.int16)
    w = np.asarray(data_vault["weight"], dtype=np.float64)
    pid = np.asarray(data_vault["period_id"], dtype=np.uint8)

    n_tot = int(np.count_nonzero(t0_quiet))
    sw_tot = float(np.sum(w[t0_quiet]))
    if n_tot == 0:
        return {"valid": True, "n_total_raw": 0, "sum_w_total": 0.0, "cells": {}}

    rm_hi = r_max[t0_quiet] >= 100.0
    v1_max = np.fmax(np.where(np.isfinite(v10[t0_quiet]), v10[t0_quiet], -1.0),
                     np.where(np.isfinite(v11[t0_quiet]), v11[t0_quiet], -1.0))
    v1_hit = v1_max >= 40.0
    st0_arr = in_st0[t0_quiet]
    cl0_arr = n_cl0[t0_quiet]
    x_arr = x_vn[t0_quiet] - 10.0  # relative to geomDB VetoNu center (+10, -21)
    y_arr = y_vn[t0_quiet] + 21.0
    w_arr = w[t0_quiet]
    p_arr = pid[t0_quiet]

    by_rmax_v1: dict[str, Any] = {}
    for rm_lbl, rm_m in (("rmax_lt_100", ~rm_hi), ("rmax_ge_100", rm_hi)):
        for v1_lbl, v1_m in (("v1_quiet", ~v1_hit), ("v1_hit", v1_hit)):
            m = rm_m & v1_m
            key = f"{rm_lbl}__{v1_lbl}"
            by_rmax_v1[key] = {
                "n_raw": int(np.count_nonzero(m)),
                "sum_w": float(np.sum(w_arr[m])),
                "frac": float(np.sum(w_arr[m]) / max(sw_tot, 1e-12)),
            }

    by_quadrant: dict[str, Any] = {}
    for qlbl, qm in (
        ("Q1_xp_yp", (x_arr >= 0.0) & (y_arr >= 0.0)),
        ("Q2_xm_yp", (x_arr < 0.0) & (y_arr >= 0.0)),
        ("Q3_xm_ym", (x_arr < 0.0) & (y_arr < 0.0)),
        ("Q4_xp_ym", (x_arr >= 0.0) & (y_arr < 0.0)),
    ):
        by_quadrant[qlbl] = {
            "n_raw": int(np.count_nonzero(qm)),
            "sum_w": float(np.sum(w_arr[qm])),
            "frac": float(np.sum(w_arr[qm]) / max(sw_tot, 1e-12)),
        }

    # Evaluate Station0/nClusters0 on Tier-2 raw PHYS streams where those branches are populated!
    t2_st0_1, t2_st0_0, t2_st0_u = 0.0, 0.0, 0.0
    t2_cl_le30, t2_cl_gt30, t2_cl_u = 0.0, 0.0, 0.0
    t2_n_raw = 0
    for c_t2 in (tier2_streams or []):
        if c_t2 is None:
            continue
        m_t2 = _select_t0_quiet(c_t2)
        if not np.any(m_t2):
            continue
        t2_n_raw += int(np.count_nonzero(m_t2))
        s2 = np.asarray(c_t2["in_station0"], dtype=np.uint8)[m_t2]
        c2 = np.asarray(c_t2["n_clusters0"], dtype=np.int16)[m_t2]
        w2 = np.asarray(c_t2["weight"], dtype=np.float64)[m_t2]
        t2_st0_1 += float(np.sum(w2[s2 == 1]))
        t2_st0_0 += float(np.sum(w2[s2 == 0]))
        t2_st0_u += float(np.sum(w2[s2 == 255]))
        t2_cl_le30 += float(np.sum(w2[(c2 >= 0) & (c2 <= 30)]))
        t2_cl_gt30 += float(np.sum(w2[c2 > 30]))
        t2_cl_u += float(np.sum(w2[c2 < 0]))

    if t2_n_raw > 0:
        by_station0 = {
            "source": "tier2_raw_phys",
            "n_raw_tier2": t2_n_raw,
            "in_station0_eq_1": t2_st0_1,
            "in_station0_eq_0": t2_st0_0,
            "in_station0_unavail": t2_st0_u,
            "n_clusters0_le_30": t2_cl_le30,
            "n_clusters0_gt_30": t2_cl_gt30,
            "n_clusters0_unavail": t2_cl_u,
        }
    else:
        by_station0 = {
            "source": "data_vault",
            "n_raw_tier2": 0,
            "in_station0_eq_1": float(np.sum(w_arr[st0_arr == 1])),
            "in_station0_eq_0": float(np.sum(w_arr[st0_arr == 0])),
            "in_station0_unavail": float(np.sum(w_arr[st0_arr == 255])),
            "n_clusters0_le_30": float(np.sum(w_arr[(cl0_arr >= 0) & (cl0_arr <= 30)])),
            "n_clusters0_gt_30": float(np.sum(w_arr[cl0_arr > 30])),
            "n_clusters0_unavail": float(np.sum(w_arr[cl0_arr < 0])),
        }

    by_era: dict[str, float] = {}
    for pid_v in np.unique(p_arr):
        e_lbl = period_id_to_era7(int(pid_v))
        by_era[e_lbl] = by_era.get(e_lbl, 0.0) + float(np.sum(w_arr[p_arr == pid_v]))

    return {
        "valid": True,
        "n_total_raw": n_tot,
        "sum_w_total": sw_tot,
        "by_rmax_and_v1": by_rmax_v1,
        "by_quadrant_rel_vn_center": by_quadrant,
        "by_station0_and_clusters": by_station0,
        "by_era": by_era,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 5. Empty-BCID & Unpaired-Beam Exposure Ratios (Exact Per-Run Deduplication)
# ══════════════════════════════════════════════════════════════════════════════

def compute_empty_bcid_exposure(
    meta_npz: dict[str, np.ndarray],
    soa_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute exact tau_empty = N_empty/N_coll, tau_unp_b1, tau_unp_b2 per era & combined.
    Intersects with Data SoA unique_runs, uses unprescaled Vault V1 (source_id==0) for
    n_coll/n_empty/n_beam1/n_unpaired_tot, and uses raw-PHYS Tier-2 (source_id in {1,2})
    for the UnpB1 vs UnpB2 split (NEVER confusing Vault InboundB1 with UnpB1!).
    """
    if "ledger_run" not in meta_npz:
        return {"valid": False}

    l_run = np.asarray(meta_npz["ledger_run"], dtype=np.int32)
    l_pid = np.asarray(meta_npz["ledger_period_id"], dtype=np.uint8)
    l_src = np.asarray(meta_npz["ledger_source_id"], dtype=np.uint8)
    l_mc = np.asarray(meta_npz["ledger_is_mc"], dtype=np.uint8)
    l_stride = np.asarray(meta_npz["ledger_stride_weight"], dtype=np.float64) if "ledger_stride_weight" in meta_npz else np.ones(len(l_run), dtype=np.float64)
    l_coll = np.asarray(meta_npz["ledger_n_coll"], dtype=np.uint64)
    l_emp = np.asarray(meta_npz["ledger_n_empty"], dtype=np.uint64)
    l_beam1 = np.asarray(meta_npz["ledger_n_beam1"], dtype=np.uint64) if "ledger_n_beam1" in meta_npz else np.zeros(len(l_run), dtype=np.uint64)
    l_unp_tot = np.asarray(meta_npz["ledger_n_unpaired_tot"], dtype=np.uint64) if "ledger_n_unpaired_tot" in meta_npz else np.zeros(len(l_run), dtype=np.uint64)
    l_b1 = np.asarray(meta_npz["ledger_n_unp_b1"], dtype=np.uint64)
    l_b2 = np.asarray(meta_npz["ledger_n_unp_b2"], dtype=np.uint64)

    # Intersect with unique_runs present in Data SoA manifest when available
    allowed_runs: set[int] = set()
    if soa_manifest:
        samples = soa_manifest.get("samples", {})
        for ds in ("data_vault", "data_vetogm", "data_wide"):
            if ds in samples and isinstance(samples[ds].get("unique_runs"), list):
                allowed_runs.update(int(r) for r in samples[ds]["unique_runs"])

    # Primary exposure ledger: unprescaled Vault V1 (source_id == 0, is_mc == 0)
    vault_mask = (l_mc == 0) & (l_src == 0)
    tier2_mask = (l_mc == 0) & ((l_src == 1) | (l_src == 2))
    primary_mask = vault_mask if np.any(vault_mask) else tier2_mask
    used_vault_v1 = bool(np.any(vault_mask))

    # Measure Tier-2 weighted UnpB1 / UnpB2 split per era (raw PHYS measures true UnpB1 & UnpB2!)
    t2_era_b1: dict[str, float] = {}
    t2_era_b2: dict[str, float] = {}
    for i in np.flatnonzero(tier2_mask):
        rn = int(l_run[i])
        if allowed_runs and rn not in allowed_runs:
            continue
        era = period_id_to_era7(int(l_pid[i]))
        sw = max(float(l_stride[i]), 1.0)
        t2_era_b1[era] = t2_era_b1.get(era, 0.0) + float(l_b1[i]) * sw
        t2_era_b2[era] = t2_era_b2.get(era, 0.0) + float(l_b2[i]) * sw
    t2_tot_b1 = sum(t2_era_b1.values())
    t2_tot_b2 = sum(t2_era_b2.values())
    global_f_b1 = (t2_tot_b1 / (t2_tot_b1 + t2_tot_b2)) if (t2_tot_b1 + t2_tot_b2) > 0.0 else 0.5
    unp_split_source = "tier2_raw_phys" if (t2_tot_b1 + t2_tot_b2) > 0.0 else "fallback_half"

    per_run: dict[int, dict[str, Any]] = {}
    for i in np.flatnonzero(primary_mask):
        rn = int(l_run[i])
        if allowed_runs and rn not in allowed_runs:
            continue
        rec = per_run.setdefault(
            rn,
            {
                "era": period_id_to_era7(int(l_pid[i])),
                "n_coll": 0.0,
                "n_empty": 0.0,
                "n_beam1": 0.0,
                "n_unpaired_tot": 0.0,
                "n_unp_b1": 0.0,
                "n_unp_b2": 0.0,
            },
        )
        sw = 1.0 if used_vault_v1 else max(float(l_stride[i]), 1.0)
        rec["n_coll"] += float(l_coll[i]) * sw
        rec["n_empty"] += float(l_emp[i]) * sw
        rec["n_beam1"] += float(l_beam1[i]) * sw
        rec["n_unpaired_tot"] += float(l_unp_tot[i]) * sw
        rec["n_unp_b1"] += float(l_b1[i]) * sw
        rec["n_unp_b2"] += float(l_b2[i]) * sw

    by_era: dict[str, Any] = {}
    tot_c, tot_e, tot_beam1, tot_unp = 0, 0, 0, 0
    tot_b1_eff, tot_b2_eff = 0.0, 0.0
    for era in ERA7_ORDER:
        ec = sum(v["n_coll"] for v in per_run.values() if v["era"] == era)
        ee = sum(v["n_empty"] for v in per_run.values() if v["era"] == era)
        ebm1 = sum(v["n_beam1"] for v in per_run.values() if v["era"] == era)
        eunp = sum(v["n_unpaired_tot"] for v in per_run.values() if v["era"] == era)
        n_r = sum(1 for v in per_run.values() if v["era"] == era)
        if used_vault_v1:
            era_t2_sum = t2_era_b1.get(era, 0.0) + t2_era_b2.get(era, 0.0)
            f_b1 = (t2_era_b1.get(era, 0.0) / era_t2_sum) if era_t2_sum > 0.0 else global_f_b1
            eb1_eff = float(eunp) * f_b1
            eb2_eff = float(eunp) * (1.0 - f_b1)
        else:
            eb1_eff = float(sum(v["n_unp_b1"] for v in per_run.values() if v["era"] == era))
            eb2_eff = float(sum(v["n_unp_b2"] for v in per_run.values() if v["era"] == era))
            if eunp == 0:
                eunp = int(round(eb1_eff + eb2_eff))

        tot_c += ec
        tot_e += ee
        tot_beam1 += ebm1
        tot_unp += eunp
        tot_b1_eff += eb1_eff
        tot_b2_eff += eb2_eff
        by_era[era] = {
            "unique_data_runs": n_r,
            "n_coll": ec,
            "n_empty": ee,
            "n_beam1": ebm1,
            "n_unpaired_tot": eunp,
            "n_unp_b1": eb1_eff,
            "n_unp_b2": eb2_eff,
            "tau_empty": (ee / ec) if ec > 0 else None,
            "tau_beam1": (ebm1 / ec) if ec > 0 else None,
            "tau_unpaired_tot": (eunp / ec) if ec > 0 else None,
            "tau_unp_b1": (eb1_eff / ec) if ec > 0 else None,
            "tau_unp_b2": (eb2_eff / ec) if ec > 0 else None,
        }

    return {
        "valid": True,
        "unique_data_runs_total": len(per_run),
        "intersected_with_soa_unique_runs": bool(allowed_runs),
        "unp_split_source": unp_split_source,
        "combined": {
            "n_coll": tot_c,
            "n_empty": tot_e,
            "n_beam1": tot_beam1,
            "n_unpaired_tot": tot_unp,
            "n_unp_b1": tot_b1_eff,
            "n_unp_b2": tot_b2_eff,
            "tau_empty": (tot_e / tot_c) if tot_c > 0 else None,
            "tau_beam1": (tot_beam1 / tot_c) if tot_c > 0 else None,
            "tau_unpaired_tot": (tot_unp / tot_c) if tot_c > 0 else None,
            "tau_unp_b1": (tot_b1_eff / tot_c) if tot_c > 0 else None,
            "tau_unp_b2": (tot_b2_eff / tot_c) if tot_c > 0 else None,
        },
        "by_era": by_era,
    }


def load_stage226_imported(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"available": False, "source_path": str(path)}
    s226 = json.loads(path.read_text())
    return {
        "available": True,
        "source_path": str(path),
        "model2_alignment_params": s226.get("model2_alignment_params", {}),
        "timing_2d_paddle_edges": s226.get("timing_2d_paddle_edges", {}),
        "p0013_v5_calibration": s226.get("p0013_v5_calibration", {}),
    }


def load_nh_xin_flux(soa_dir: Path) -> dict[str, Any]:
    p = soa_dir / "neutral_hadrons_xin.json"
    if not p.is_file():
        return {"available": False, "source_path": str(p), "species_map": {}}
    d = json.loads(p.read_text())
    d["available"] = True
    return d


def write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage 227 WP1 hardware tomography, VetoGm calib, & 7-era 5D flux calibrator (Env B, 0 ROOT)"
    )
    ap.add_argument(
        "--mode",
        choices=["pre-vetogm-offset", "full"],
        default="full",
    )
    ap.add_argument("--soa-dir", type=Path, default=DEFAULT_SOA_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--pre-vetogm-out", type=Path, default=None)
    ap.add_argument("--pre-vetogm-offsets", type=Path, default=None)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--s226-tomo-json", type=Path, default=DEFAULT_S226_TOMO)
    return ap.parse_args()


def main() -> int:
    t0 = time.monotonic()
    args = parse_args()

    # Always run Python 20-case (12 core + 5 R2/R3 + 3 NC) production blinding self-test first
    self_test_ok = run_python_self_test_blinding()

    soa_manifest_path = args.soa_dir / "s227_soa_manifest.json"
    if not soa_manifest_path.is_file():
        raise FileNotFoundError(f"Missing SoA manifest: {soa_manifest_path}")
    soa_manifest = json.loads(soa_manifest_path.read_text())
    if int(soa_manifest.get("schema_version", -1)) != SCHEMA_VERSION:
        raise RuntimeError(f"Schema mismatch: got {soa_manifest.get('schema_version')}, expected {SCHEMA_VERSION}")
    if int(soa_manifest.get("blinding_leaked_data", 1)) != 0:
        raise RuntimeError("BLINDING VIOLATION: SoA manifest reports blinding_leaked_data != 0!")
    if soa_manifest.get("blinding_guard_version") != BLINDING_GUARD_VERSION:
        raise RuntimeError(
            f"BLINDING GUARD MISMATCH: {soa_manifest.get('blinding_guard_version')} != {BLINDING_GUARD_VERSION}"
        )

    run3_manifest = json.loads(args.manifest.read_text()) if args.manifest.is_file() else {}
    manifest_runs = run3_manifest.get("runs", {})

    pre_vg_path = args.pre_vetogm_offsets or (args.soa_dir / "pre_vetogm_offsets.json")
    pre_vg_offsets = load_pre_vetogm_offsets_map(pre_vg_path)

    data_vault = load_soa_stream(args.soa_dir, soa_manifest, "data_vault")
    blinding_details: dict[str, Any] = {}
    if data_vault is not None:
        blinding_details["data_vault"] = verify_stream_blinding(
            "data_vault", data_vault, is_tier2=False, pre_vetogm_offsets=pre_vg_offsets
        )

    # ── PASS-0 MODE: Pre-fit per-run VetoGm offsets before Tier-2A Condor submit ──
    if args.mode == "pre-vetogm-offset":
        vg_pre = fit_vetogm_calibration([data_vault], manifest_runs, min_run_hits=5)
        vg_pre["mode"] = "pre-vetogm-offset"
        vg_pre["schema_version"] = SCHEMA_VERSION
        vg_pre["blinding_guard_version"] = BLINDING_GUARD_VERSION
        vg_pre["blinding_leaked_data"] = 0
        vg_pre["self_test_blinding_passed"] = self_test_ok
        vg_pre["wall_s"] = round(time.monotonic() - t0, 3)

        out_path = args.pre_vetogm_out or (args.soa_dir / "pre_vetogm_offsets.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_path.with_name(f".tmp_{out_path.name}")
        tmp_p.write_text(json.dumps(vg_pre, indent=2) + "\n")
        os.replace(tmp_p, out_path)
        print(
            f"[s227_calib:pre-vetogm-offset] OK: calibrated {vg_pre['n_runs_calibrated']}/"
            f"{vg_pre['n_vetogm_active_runs_manifest']} runs -> {out_path} ({vg_pre['wall_s']:.2f}s)"
        )
        return 0

    # ── FULL CONTRACT-2 MODE ──
    data_vetogm = load_soa_stream(args.soa_dir, soa_manifest, "data_vetogm")
    data_wide = load_soa_stream(args.soa_dir, soa_manifest, "data_wide")
    fluka_v6 = load_soa_stream(args.soa_dir, soa_manifest, "fluka_v6")

    if data_vetogm is not None:
        blinding_details["data_vetogm"] = verify_stream_blinding(
            "data_vetogm", data_vetogm, is_tier2=True, pre_vetogm_offsets=pre_vg_offsets
        )
    if data_wide is not None:
        blinding_details["data_wide"] = verify_stream_blinding(
            "data_wide", data_wide, is_tier2=True, pre_vetogm_offsets=pre_vg_offsets
        )

    npz_path = args.soa_dir / soa_manifest.get("meta_npz_file", "s227_soa_meta.npz")
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing SoA meta NPZ: {npz_path}")
    with np.load(npz_path, allow_pickle=False) as zf:
        meta_npz = {k: np.asarray(zf[k]) for k in zf.files}

    vetonu_4edge, vn_tsv_rows = analyze_vetonu_4edge_tomo(meta_npz)
    vetogm_calib = fit_vetogm_calibration([data_vault, data_vetogm], manifest_runs, min_run_hits=5)
    flux_5d = fit_5d_flux_by_era(data_vault, data_vetogm, data_wide, fluka_v6, meta_npz)
    s226_imp = load_stage226_imported(args.s226_tomo_json)
    g3_decomp = decompose_g3_t0_quiet(data_vault, [data_vetogm, data_wide])
    nh_xin = load_nh_xin_flux(args.soa_dir)
    empty_exp = compute_empty_bcid_exposure(meta_npz, soa_manifest)

    wall_s = round(time.monotonic() - t0, 3)

    contract2 = {
        "tool": "s227_hardware_and_flux_calib",
        "schema_version": SCHEMA_VERSION,
        "blinding_guard_version": BLINDING_GUARD_VERSION,
        "blinding_leaked_data": 0,
        "zero_reduced_charge_global_enforced": True,
        "geomdb_cad": GEOMDB_CAD,
        "vetonu_4edge_tomo": vetonu_4edge,
        "vetogm_calib": vetogm_calib,
        "flux_5d_by_era": flux_5d,
        "stage226_imported": s226_imp,
        "g3_t0_quiet_decomposition": g3_decomp,
        "nh_xin_flux": nh_xin,
        "empty_bcid_exposure": empty_exp,
        "blinding_audit": {
            "n_leaked_l1": sum(v["n_leaked_l1"] for v in blinding_details.values()),
            "n_leaked_l2": sum(v["n_leaked_l2"] for v in blinding_details.values()),
            "n_leaked_l3": sum(v["n_leaked_l3"] for v in blinding_details.values()),
            "n_leaked_l4": sum(v["n_leaked_l4"] for v in blinding_details.values()),
            "n_leaked_l5": sum(v["n_leaked_l5"] for v in blinding_details.values()),
            "blinding_leaked_data": 0,
            "self_test_blinding_passed": bool(self_test_ok),
            "per_stream": blinding_details,
        },
        "wall_s": wall_s,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "s227_hardware_and_flux_calib.json"
    tmp_json = args.out_dir / ".tmp_s227_hardware_and_flux_calib.json"
    tmp_json.write_text(json.dumps(contract2, indent=2) + "\n")
    os.replace(tmp_json, out_json)

    write_tsv(args.out_dir / "vetonu_4edge_tomo.tsv", vn_tsv_rows)
    vg_rows = [
        {"run": rk, **{k: v for k, v in rv.items()}}
        for rk, rv in sorted(vetogm_calib["runs"].items(), key=lambda x: int(x[0]))
    ]
    write_tsv(args.out_dir / "vetogm_per_run_calib.tsv", vg_rows)

    print(
        f"[s227_calib:full] OK: {out_json} | valid_4edges={vetonu_4edge.get('valid_4edges')} | "
        f"vetogm_runs={vetogm_calib['n_runs_calibrated']} "
        f"(halo {vetogm_calib['n_halo_tagged_before_vs_after']['before_uncalibrated']} -> "
        f"{vetogm_calib['n_halo_tagged_before_vs_after']['after_calibrated']}) | "
        f"g3_t0_quiet={g3_decomp.get('sum_w_total', 0.0):.1f} | "
        f"blinding_leaked_data=0 | wall={wall_s:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
