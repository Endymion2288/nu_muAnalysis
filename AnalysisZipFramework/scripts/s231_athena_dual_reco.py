#!/usr/bin/env python3
"""
s231_athena_dual_reco.py — Stage 231 Unified Env C Athena ComponentAccumulator Driver.

Supports five modes (`--input-mode`):
  - mc_rdo        : Digitized MC RDO -> single-pass 4r16 + 3r16 + 5x5 Cov + Truth + Timing
  - data_xaod     : Existing Data xAOD -> grouped target-event single-pass 4r16 + 3r16 + Orig_3ST + 5x5 Cov
  - data_raw25    : Raw 2025 ByteStream -> cluster-gated single-pass 4r16 + 3r16 + 5x5 Cov + Timing
  - mfis_gen      : Targeted lf_ext260 > 0 3D-Yoke MFIS ParticleGun + G4 simulation (TI12MC04 / TI12MCCaloNu)
  - calonu_nh_gen : Custom TI12MCCaloNu Neutral Hadron ParticleGun + G4 simulation (K_S, K_L, n, nbar, Lambda, Lambdabar)

Hard Invariants (Stage 231 arch_plan_stage231.md, Gate Sets A & B):
  1. Single-pass reconstruction with Output.doWritexAOD = False (zero xAODs written).
  2. GeometryRotation = True paired strictly with rotated complete FASERNU-04 material map
     (`material-maps-fasernu04-complete-rotated-rowmajor.json.gz`).
  3. Pre-gate unfiltered bookkeeping (`S231PreGateAlg` in `S231PreGateSeq` BEFORE `S231GatedSeq`):
       - MC: 100.0% unfiltered truth denominators (`TruthParticles` / `BeamTruthEvent`) -> `truth_denom.npz`.
       - Data: 100.0% unfiltered `TAP == 16` and `TAP & 16` LHC BCID slot counters
         (hard-excluding `|dist_coll| >= 3564` from physical buckets) -> `bcid_ledger.json`.
  4. Lossless short-circuit gate via `AthSequencer("S231GatedSeq", StopOverride=False)`:
       - Sub-sequence layout guarantees exact execution order while calling
         `acc.foreach_component("*").OutputLevel = INFO` strictly BEFORE adding ANY `PyAthena.Alg`:
         `S231PreGateSeq` -> `S231GatedSeq[ S231PreClusterSeq -> S231FilterSeq -> S231RecoSeq -> S231PostCovSeq ]`.
       - On `mc_rdo` & `data_raw25`: `FaserSCT_ClusterizationCfg` -> `S231PreCkfGateFilter`
         (`nS1 >= 2 and nS2 >= 2 and nS3 >= 2`, disableable via `--disable-pre-ckf-gate` for Wave 0 parity).
         On `data_raw25`, `WaveformReconstructionCfg(KeepAll=False, Prescale=0)` and
         `CalorimeterReconstructionCfg` sit INSIDE `S231RecoSeq` AFTER the cluster gate.
       - On `data_xaod`: `S231TargetEventFilter` (`eventNumber in target_ids`).
  5. Distinct StoreGate keys (`S231_*`), TWO explicitly named `CompFactory.MergeTracksAlg`
     (`MergeTrackAlg_4ST`, `MergeTrackAlg_3ST`), ONE `NtupleDumperAlgCfg` (`4r16`, `UseIFT=True`,
     `TrackType="merge"`, `DoBlinding=False, DoTrackFilter=False, DoScintFilter=False,
     DoTrigFilter=False, StableOnly=False`), and `S231PairedTrackAndCovAlg` writing 1:1 entry-locked
     `$SCRATCH/paired_cov_3st.npz` (4r16 + 3r16 + Orig_3ST + 5x5 covariances + `r_max_S123` excluding z < -1000 mm).
  6. ZERO dependence on VetoNu reduced charge anywhere.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# 1. Locked Constants & Physics Helpers (Synced 1:1 with UnifiedConsumers.h)
# ---------------------------------------------------------------------------

DEFAULT_MATERIAL_MAP = (
    "/eos/home-x/xcheng/FASER/geoRotation_test_results/stage16_matrix/builds/"
    "exp_stage16_kf_merge_fix/run/data/FaserActsGeometry/"
    "material-maps-fasernu04-complete-rotated-rowmajor.json.gz"
)

SEG_Z_WINDOWS: tuple[tuple[float, float], ...] = (
    (-2100.0, -1700.0),  # Station 0 (IFT)
    (-150.0, 250.0),     # Station 1
    (1050.0, 1450.0),    # Station 2
    (2250.0, 2650.0),    # Station 3
)

DIST_LOS_MM = 480000.0
CANONICAL_LOS_Y_SHIFT_MM = -12.3  # Matches UnifiedConsumers.h:35, 166 (-kLosYShiftMm)
TRUTH_Z_PB_SPLIT_MM = -1920.0     # arch_plan_stage231.md §3.2 Block 6
MAX_DIST_COLL_VALID = 3564        # Gate A3: exclude |dist_coll| >= 3564
IFT_Z_CUT_MM = -1000.0            # Exclude z < -1000 mm from r_max_S123

# Exact 30-bin (5 y x 6 q/E) and 35-bin (5 y x 7 q/E) edges (s226_4st_pilot_analyzer.py:92-104)
Y_EDGES = (8.5, 9.0, 9.25, 9.5, 10.0, 99.0)
QOP_EDGES_6 = (
    -1.0 / 100.0, -1.0 / 300.0, -1.0 / 600.0, -1.0 / 1000.0,
    +1.0 / 1000.0, +1.0 / 300.0, +1.0 / 100.0,
)
QOP_EDGES_7 = (
    -1.0 / 100.0, -1.0 / 300.0, -1.0 / 600.0, -1.0 / 1000.0,
    0.0, +1.0 / 1000.0, +1.0 / 300.0, +1.0 / 100.0,
)

# 4D truth flux-reweighting denominator grid:
# 2 flavors (0: nu_mu, 1: nubar_mu) x 15 ln(E_nu/GeV) [4.6..8.5] x 12 r_v [0..120] x 4 z_v
FLUX4D_LNE_EDGES = np.linspace(4.6, 8.5, 16, dtype=np.float64)
FLUX4D_RV_EDGES = np.linspace(0.0, 120.0, 13, dtype=np.float64)
FLUX4D_ZV_EDGES = np.array([-3050.0, -2500.0, -1950.0, -1600.0, 3000.0], dtype=np.float64)
FLUX4D_SHAPE = (2, 15, 12, 4)

# Custom TI12MCCaloNu Neutral Hadron Gun PDG masses [MeV] (PDG 2024)
NH_SPECIES_MASS_MEV: dict[int, float] = {
    310: 497.611,    # K_S^0
    130: 497.611,    # K_L^0
    2112: 939.565,   # n
    -2112: 939.565,  # nbar
    3122: 1115.683,  # Lambda
    -3122: 1115.683, # Lambdabar
}


def _to_faser_vec(vx: float, vy: float, vz: float, rotated: bool) -> tuple[float, float, float]:
    """Inverse of GeometryRotation (x_A, y_A, z_A) = (z_F, y_F, -x_F) -> (x_F, y_F, z_F)."""
    if rotated:
        return (-vz, vy, vx)
    return (vx, vy, vz)


def _is_spd_5x5(c15: list[float]) -> bool:
    """Exact Cholesky SPD check on upper-triangle 15-element symmetric 5x5 covariance."""
    if len(c15) != 15 or not all(math.isfinite(x) for x in c15):
        return False
    m = [[0.0] * 5 for _ in range(5)]
    idx = 0
    for r in range(5):
        for c in range(r, 5):
            m[r][c] = float(c15[idx])
            m[c][r] = float(c15[idx])
            idx += 1
    L = [[0.0] * 5 for _ in range(5)]
    for i in range(5):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                val = m[i][i] - s
                if not (math.isfinite(val) and val > 0.0):
                    return False
                L[i][j] = math.sqrt(val)
            else:
                L[i][j] = (m[i][j] - s) / L[j][j]
    return True


def _in_fasernu_box(x: float, y: float, z: float) -> bool:
    """Exact match to UnifiedConsumers.h:108 inFaserNuBoxExact."""
    return (-115.0 < x < 135.0) and (-171.0 < y < 129.0) and (-3000.0 < z < -1950.0)


def _in_lead_block(x: float, y: float, z: float) -> bool:
    """Exact match to UnifiedConsumers.h:114 inLeadBlockExact."""
    return (-300.0 < x < 300.0) and (-300.0 < y < 300.0) and (-1769.65 < z < -1619.65)


def _default_mc_crossing_angle_urad(run: int) -> float:
    """Exact match to UnifiedConsumers.h:128 defaultMcCrossingAngleUrad (+ 2022/23 DSIDs 200205..200212)."""
    if (
        (200080 <= run <= 200090)
        or (200104 <= run <= 200115)
        or (200131 <= run <= 200136)
        or (200205 <= run <= 200212)
    ):
        return -160.0
    return 150.0


def _compute_rapidity_los(x_mm: float, y_mm: float, ca_urad: float,
                          los_shift_mm: float = CANONICAL_LOS_Y_SHIFT_MM) -> float:
    if not (math.isfinite(x_mm) and math.isfinite(y_mm)):
        return float("nan")
    y_los = DIST_LOS_MM * math.tan(ca_urad * 1.0e-6) + los_shift_mm
    r_rel = math.hypot(x_mm, y_mm - y_los)
    if r_rel <= 0.0:
        return 20.0
    theta = math.atan2(r_rel, DIST_LOS_MM)
    return -math.log(math.tan(0.5 * theta))


def _rapidity_bin5(y: float) -> int:
    if not math.isfinite(y) or y < 8.5:
        return -1
    if y < 9.0:
        return 0
    if y < 9.25:
        return 1
    if y < 9.5:
        return 2
    if y < 10.0:
        return 3
    return 4


def _inv_energy_bin6(q_over_e: float) -> int:
    if not math.isfinite(q_over_e) or q_over_e < QOP_EDGES_6[0] or q_over_e > QOP_EDGES_6[-1]:
        return -1
    for i in range(6):
        if q_over_e < QOP_EDGES_6[i + 1]:
            return i
    return 5


def _inv_energy_bin7(q_over_e: float) -> int:
    if not math.isfinite(q_over_e) or q_over_e < QOP_EDGES_7[0] or q_over_e > QOP_EDGES_7[-1]:
        return -1
    for i in range(7):
        if q_over_e < QOP_EDGES_7[i + 1]:
            return i
    return 6


def classify_truth_particles(
    run: int,
    pdgs: list[int],
    pxs_mev: list[float],
    pys_mev: list[float],
    pzs_mev: list[float],
    ms_mev: list[float],
    prod_xs: list[float],
    prod_ys: list[float],
    prod_zs: list[float],
    dec_xs: list[float],
    dec_ys: list[float],
    dec_zs: list[float],
    crossing_angle_urad: float | None = None,
) -> dict[str, Any]:
    """Classify MC truth event identically to UnifiedEngineCore.cxx:140-226 + 2-comp split at z=-1920 mm."""
    out = {
        "truth_pdg": 0,
        "truth_nu_pdg": 0,
        "truth_E_nu_gev": float("nan"),
        "truth_p_lep_gev": float("nan"),
        "truth_px_lep": float("nan"),
        "truth_py_lep": float("nan"),
        "truth_pz_lep": float("nan"),
        "truth_y_inel": float("nan"),
        "truth_vx_mm": float("nan"),
        "truth_vy_mm": float("nan"),
        "truth_vz_mm": float("nan"),
        "truth_vr_mm": float("nan"),
        "genie_class_2comp": 0,
        "truth_bin30": -1,
        "truth_bin35": -1,
    }
    if not pdgs or not pzs_mev or not dec_zs:
        return out

    pdg0 = int(pdgs[0])
    ap0 = abs(pdg0)
    out["truth_pdg"] = pdg0

    # Non-neutrino primary (FLUKA, NH gun, Muon gun, MFIS)
    if ap0 not in (12, 14, 16):
        # Keep primary index 0 for Neutral Hadron / single-particle guns so secondary decay muons
        # NEVER hijack the primary truth particle; only search for muon on FLUKA proton-origin events.
        if pdg0 in NH_SPECIES_MASS_MEV or ap0 == 13:
            pidx = 0
        else:
            pidx = next((i for i, p in enumerate(pdgs) if abs(int(p)) == 13), 0)
        out["truth_pdg"] = int(pdgs[pidx])
        px = float(pxs_mev[pidx]) * 1.0e-3 if pidx < len(pxs_mev) else float("nan")
        py = float(pys_mev[pidx]) * 1.0e-3 if pidx < len(pys_mev) else float("nan")
        pz = float(pzs_mev[pidx]) * 1.0e-3 if pidx < len(pzs_mev) else float("nan")
        m = float(ms_mev[pidx]) * 1.0e-3 if pidx < len(ms_mev) else 0.0
        p_tot = math.sqrt(px * px + py * py + pz * pz) if all(math.isfinite(v) for v in (px, py, pz)) else float("nan")
        vx = float(prod_xs[pidx]) if pidx < len(prod_xs) else float("nan")
        vy = float(prod_ys[pidx]) if pidx < len(prod_ys) else float("nan")
        vz = float(prod_zs[pidx]) if pidx < len(prod_zs) else float("nan")
        if abs(vx) >= 1.0e5:
            vx = float("nan")
        if abs(vy) >= 1.0e5:
            vy = float("nan")
        if abs(vz) >= 1.0e5:
            vz = float("nan")
        out["truth_p_lep_gev"] = p_tot
        out["truth_px_lep"] = px
        out["truth_py_lep"] = py
        out["truth_pz_lep"] = pz
        out["truth_E_nu_gev"] = math.hypot(p_tot, m) if math.isfinite(p_tot) else float("nan")
        out["truth_vx_mm"] = vx
        out["truth_vy_mm"] = vy
        out["truth_vz_mm"] = vz
        out["truth_vr_mm"] = math.hypot(vx, vy) if (math.isfinite(vx) and math.isfinite(vy)) else float("nan")
        return out

    # GENIE Neutrino event
    out["truth_nu_pdg"] = pdg0
    px0 = float(pxs_mev[0]) if pxs_mev else 0.0
    py0 = float(pys_mev[0]) if pys_mev else 0.0
    pz0 = float(pzs_mev[0])
    m0 = float(ms_mev[0]) if ms_mev else 0.0
    vx = float(dec_xs[0]) if dec_xs else float("nan")
    vy = float(dec_ys[0]) if dec_ys else float("nan")
    vz = float(dec_zs[0]) if dec_zs else float("nan")
    if abs(vx) >= 1.0e5:
        vx = float("nan")
    if abs(vy) >= 1.0e5:
        vy = float("nan")
    if abs(vz) >= 1.0e5:
        vz = float("nan")
    vr = math.hypot(vx, vy) if (math.isfinite(vx) and math.isfinite(vy)) else float("nan")
    e_nu_gev = math.sqrt(px0 * px0 + py0 * py0 + pz0 * pz0 + m0 * m0) * 1.0e-3
    pz_nu_gev = pz0 * 1.0e-3

    out["truth_E_nu_gev"] = e_nu_gev
    out["truth_vx_mm"] = vx
    out["truth_vy_mm"] = vy
    out["truth_vz_mm"] = vz
    out["truth_vr_mm"] = vr

    is_cc = any(abs(int(p)) in (11, 13, 15) for p in pdgs)
    in_box = math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz) and _in_fasernu_box(vx, vy, vz)
    in_lead = math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz) and _in_lead_block(vx, vy, vz)

    # 2-component non-fiducial split strictly at truth_z_mm = -1920.0 (arch_plan §2.3 & §3.2)
    if is_cc and ap0 == 14 and (in_box or in_lead) and math.isfinite(vr) and vr < 100.0 and pz_nu_gev > 100.0:
        gcls = 1  # FidSig
    elif is_cc and ap0 == 14:
        gcls = 2 if (math.isfinite(vz) and vz <= TRUTH_Z_PB_SPLIT_MM) else 3  # 2=B_nf_RadW, 3=B_nf_PbMag
    else:
        gcls = 4  # B_nu_ot (nu_e, nu_tau CC, or NC)
    out["genie_class_2comp"] = gcls

    # Match primary charged lepton at neutrino decay vertex
    target_lep = (pdg0 - 1) if pdg0 > 0 else (pdg0 + 1)
    cands = []
    for i, p in enumerate(pdgs):
        if int(p) != target_lep:
            continue
        if i < len(prod_xs) and i < len(prod_ys) and i < len(prod_zs):
            if (
                math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz)
                and abs(float(prod_xs[i]) - vx) <= 1.0e-4
                and abs(float(prod_ys[i]) - vy) <= 1.0e-4
                and abs(float(prod_zs[i]) - vz) <= 1.0e-4
            ):
                cands.append(i)
    if len(cands) == 1:
        ci = cands[0]
        lpx = float(pxs_mev[ci]) * 1.0e-3
        lpy = float(pys_mev[ci]) * 1.0e-3
        lpz = float(pzs_mev[ci]) * 1.0e-3
        lm = (float(ms_mev[ci]) * 1.0e-3) if ci < len(ms_mev) else 0.1056583755
        lp = math.sqrt(lpx * lpx + lpy * lpy + lpz * lpz)
        le = math.hypot(lp, lm)
        out["truth_px_lep"] = lpx
        out["truth_py_lep"] = lpy
        out["truth_pz_lep"] = lpz
        out["truth_p_lep_gev"] = lp
        if math.isfinite(e_nu_gev) and e_nu_gev > 1.0e-6:
            out["truth_y_inel"] = 1.0 - le / e_nu_gev

    if gcls == 1 and math.isfinite(e_nu_gev) and e_nu_gev > 0.0:
        ca = (
            float(crossing_angle_urad)
            if (crossing_angle_urad is not None and math.isfinite(crossing_angle_urad) and abs(crossing_angle_urad) > 1.0)
            else _default_mc_crossing_angle_urad(run)
        )
        y_los = _compute_rapidity_los(vx, vy, ca, CANONICAL_LOS_Y_SHIFT_MM)
        q_lep = -1.0 if pdg0 > 0 else +1.0
        q_over_e = q_lep / e_nu_gev
        iy = _rapidity_bin5(y_los)
        ie6 = _inv_energy_bin6(q_over_e)
        ie7 = _inv_energy_bin7(q_over_e)
        if iy >= 0 and ie6 >= 0:
            out["truth_bin30"] = iy * 6 + ie6
        if iy >= 0 and ie7 >= 0:
            out["truth_bin35"] = iy * 7 + ie7

    return out


def _resolve_geom_and_cond(geom: str, is_mc: bool, cond_override: str) -> tuple[str, str, bool]:
    """Map FASER geom tag -> (FaserVersion, GlobalTag, use_lhc)."""
    table = {
        "TI12MC03": ("FASERNU-03", "OFLCOND-FASER-03", False),
        "TI12MC04": ("FASERNU-04", "OFLCOND-FASER-06", False),
        "TI12MC05": ("FASERNU-05", "OFLCOND-FASER-06", False),
        "TI12MCCaloNu": ("FASERNU-CALONU", "OFLCOND-FASER-CALONU", False),
        "TI12Data03": ("FASERNU-03", "OFLCOND-FASER-04", True),
        "TI12Data04": ("FASERNU-04", "OFLCOND-FASER-06", True),
        "TI12Data05": ("FASERNU-05", "OFLCOND-FASER-06", True),
        "TI12DataCaloNu": ("FASERNU-CALONU", "OFLCOND-FASER-CALONU", True),
    }
    if geom not in table:
        raise ValueError(f"Unsupported --geom {geom!r}; expected one of {sorted(table)}")
    fver, gtag, use_lhc = table[geom]
    if cond_override:
        gtag = cond_override
    if is_mc:
        use_lhc = False
    return fver, gtag, use_lhc


def _pack_track_collection(
    tc: Any,
    sct_id: Any,
    *,
    rotated: bool,
    is_merge: bool,
    is_backward_default: bool,
    want_st0_cov: bool,
    want_sublead: bool,
) -> dict[str, Any]:
    """Extract leading S1&S2&S3 track state, hitSet, r_max_S123 (z>=-1000), 5x5 covariances, and subleading track."""
    nan = float("nan")
    empty_cov15 = [nan] * 15
    empty_vec6 = [nan] * 6
    res: dict[str, Any] = {
        "long_tracks": 0,
        "valid": 0,
        "charge": 0,
        "p0": nan, "px0": nan, "py0": nan, "pz0": nan,
        "p1": nan, "px1": nan, "py1": nan, "pz1": nan,
        "x0": nan, "y0": nan, "z0": nan,
        "x1": nan, "y1": nan, "z1": nan,
        "chi2": nan, "ndof": nan,
        "n_layers": 0, "n_meas": -1, "is_fwd": -1,
        "hit_set": 0, "n_hits_st0": -1, "n_planes_st0": -1,
        "r_max_s123": nan, "r_max_all": nan, "x_max": nan, "y_max": nan, "z_max": nan,
        "cov_pd": 0,
        "cov15_s0": list(empty_cov15), "pos6_s0": list(empty_vec6), "basis6_s0": list(empty_vec6),
        "cov15_s1": list(empty_cov15), "pos6_s1": list(empty_vec6), "basis6_s1": list(empty_vec6),
        "sub_pz0": nan, "sub_rmax": nan, "sub_q": 0,
    }
    if tc is None or len(tc) == 0:
        return res

    long_cands: list[tuple[float, dict[str, Any], Any]] = []
    for trk in tc:
        if trk is None:
            continue
        tps = trk.trackParameters()
        if tps is None or len(tps) == 0:
            continue

        # Build exact NtupleDumperAlg.cxx:1661-1670 hitSet, stationMap, layerMap
        st_seen: set[int] = set()
        layer_seen: set[tuple[int, int]] = set()
        hit_set = 0
        n_meas = -1
        mot = trk.measurementsOnTrack()
        if mot is not None:
            n_meas = int(len(mot))
            for meas in mot:
                if meas is None:
                    continue
                ident = None
                try:
                    if hasattr(meas, "identify"):
                        ident = meas.identify()
                except Exception:
                    ident = None
                if ident is None:
                    try:
                        if hasattr(meas, "prepRawData") and meas.prepRawData():
                            ident = meas.prepRawData().identify()
                    except Exception:
                        ident = None
                if ident is None:
                    try:
                        surf = meas.associatedSurface()
                        if surf is not None and hasattr(surf, "associatedDetectorElementIdentifier"):
                            ident = surf.associatedDetectorElementIdentifier()
                    except Exception:
                        ident = None
                if ident is not None and sct_id is not None:
                    try:
                        st = int(sct_id.station(ident))
                        ly = int(sct_id.layer(ident))
                        sd = int(sct_id.side(ident))
                        if 0 <= st <= 3 and 0 <= ly <= 2 and 0 <= sd <= 1:
                            st_seen.add(st)
                            layer_seen.add((st, ly))
                            hit_set |= (1 << (23 - (st * 6 + ly * 2 + sd)))
                    except Exception:
                        continue

        # Fallback via trackStateOnSurfaces (hoist need_tsos_hitset BEFORE loop & require Measurement TSOS type(0)!)
        need_tsos_hitset = (n_meas > 0 and hit_set == 0 and sct_id is not None)
        if need_tsos_hitset or (hit_set == 0 and not {1, 2, 3}.issubset(st_seen)):
            tsos_all = trk.trackStateOnSurfaces()
            if tsos_all is not None:
                for tsos in tsos_all:
                    if not tsos:
                        continue
                    if hasattr(tsos, "type") and not tsos.type(0):
                        continue
                    m_tsos = tsos.measurementOnTrack()
                    if not m_tsos:
                        continue
                    if need_tsos_hitset:
                        try:
                            surf = m_tsos.associatedSurface()
                            if surf is not None and hasattr(surf, "associatedDetectorElementIdentifier"):
                                ident = surf.associatedDetectorElementIdentifier()
                                st = int(sct_id.station(ident))
                                ly = int(sct_id.layer(ident))
                                sd = int(sct_id.side(ident))
                                if 0 <= st <= 3 and 0 <= ly <= 2 and 0 <= sd <= 1:
                                    st_seen.add(st)
                                    layer_seen.add((st, ly))
                                    hit_set |= (1 << (23 - (st * 6 + ly * 2 + sd)))
                        except Exception:
                            pass
                    tp = tsos.trackParameters()
                    if not tp:
                        continue
                    p = tp.position()
                    _, _, zf = _to_faser_vec(float(p.x()), float(p.y()), float(p.z()), rotated)
                    for k, (zlo, zhi) in enumerate(SEG_Z_WINDOWS):
                        if zlo <= zf <= zhi:
                            st_seen.add(k)
                            break

        if n_meas > 0 and hit_set == 0 and sct_id is not None:
            raise RuntimeError(
                f"_pack_track_collection: failed to decode hitSet for track with n_meas={n_meas} "
                f"(check libTrackerRIO_OnTrackDict.so preload!)"
            )

        if not ({1, 2, 3}.issubset(st_seen)):
            continue

        # Compute r_max_all AND r_max_s123 (strictly excluding z < -1000 mm!)
        rmax_all = -1.0
        rmax_s123 = -1.0
        xmax_s123, ymax_s123, zmax_s123 = nan, nan, nan
        for tp in tps:
            if tp is None:
                continue
            p = tp.position()
            xf, yf, zf = _to_faser_vec(float(p.x()), float(p.y()), float(p.z()), rotated)
            r = math.hypot(xf, yf)
            if r > rmax_all:
                rmax_all = r
            if zf >= IFT_Z_CUT_MM and r > rmax_s123:
                rmax_s123 = r
                xmax_s123, ymax_s123, zmax_s123 = xf, yf, zf

        tp_up = tps.front()
        tp_dn = tps.back()
        if tp_up is None or tp_dn is None:
            continue
        p0_pos, p0_mom = tp_up.position(), tp_up.momentum()
        p1_pos, p1_mom = tp_dn.position(), tp_dn.momentum()
        x0, y0, z0 = _to_faser_vec(float(p0_pos.x()), float(p0_pos.y()), float(p0_pos.z()), rotated)
        px0, py0, pz0 = _to_faser_vec(
            float(p0_mom.x()) * 1.0e-3, float(p0_mom.y()) * 1.0e-3, float(p0_mom.z()) * 1.0e-3, rotated
        )
        x1, y1, z1 = _to_faser_vec(float(p1_pos.x()), float(p1_pos.y()), float(p1_pos.z()), rotated)
        px1, py1, pz1 = _to_faser_vec(
            float(p1_mom.x()) * 1.0e-3, float(p1_mom.y()) * 1.0e-3, float(p1_mom.z()) * 1.0e-3, rotated
        )
        if not math.isfinite(pz0):
            continue

        fq = trk.fitQuality()
        chi2 = float(fq.chiSquared()) if fq is not None else nan
        ndof = float(fq.numberDoF()) if fq is not None else nan
        charge = int(round(float(tp_up.charge())))

        # Forward vs backward tag (matches NtupleDumperAlg.cxx:1744-1765 & TrkTrack/TrackInfo.h)
        if is_merge:
            try:
                fitter_id = int(trk.info().trackFitter())
                # Trk::TrackInfo::Unknown == 0 (backward), Trk::TrackInfo::KalmanFitter == 3 (forward)
                is_fwd = 1 if fitter_id == 3 else (0 if fitter_id == 0 else -1)
            except Exception:
                is_fwd = -1
        else:
            is_fwd = 0 if is_backward_default else 1

        s0_mask = (hit_set >> 18) & 0x3F
        n_hits_st0 = bin(s0_mask).count("1") if hit_set > 0 else (0 if 0 not in st_seen else -1)
        plane_mask_st0 = (
            (1 if (s0_mask & 0x30) else 0)
            | (2 if (s0_mask & 0x0C) else 0)
            | (4 if (s0_mask & 0x03) else 0)
        )
        n_planes_st0 = bin(plane_mask_st0).count("1") if hit_set > 0 else (0 if 0 not in st_seen else -1)

        cand = {
            "charge": charge,
            "p0": math.sqrt(px0 * px0 + py0 * py0 + pz0 * pz0),
            "px0": px0, "py0": py0, "pz0": pz0,
            "p1": math.sqrt(px1 * px1 + py1 * py1 + pz1 * pz1),
            "px1": px1, "py1": py1, "pz1": pz1,
            "x0": x0, "y0": y0, "z0": z0,
            "x1": x1, "y1": y1, "z1": z1,
            "chi2": chi2, "ndof": ndof,
            "n_layers": len(layer_seen) if layer_seen else 0,
            "n_meas": n_meas,
            "is_fwd": is_fwd,
            "hit_set": hit_set & 0xFFFFFFFF,
            "n_hits_st0": n_hits_st0,
            "n_planes_st0": n_planes_st0,
            "r_max_s123": rmax_s123 if rmax_s123 >= 0.0 else nan,
            "r_max_all": rmax_all if rmax_all >= 0.0 else nan,
            "x_max": xmax_s123, "y_max": ymax_s123, "z_max": zmax_s123,
        }
        long_cands.append((pz0, cand, trk))

    res["long_tracks"] = len(long_cands)
    if not long_cands:
        return res

    # Sort descending by pz0 [GeV]
    long_cands.sort(key=lambda item: item[0], reverse=True)
    _, lead_cand, lead_trk = long_cands[0]
    res.update(lead_cand)
    res["valid"] = 1

    if want_sublead and len(long_cands) >= 2:
        _, sub_cand, _ = long_cands[1]
        res["sub_pz0"] = float(sub_cand["pz0"])
        res["sub_rmax"] = float(sub_cand["r_max_s123"])
        res["sub_q"] = int(sub_cand["charge"])

    # Extract exact 5x5 station covariances (S0, S1) + verify SPD across stations
    def _pack_tp(tp: Any) -> dict[str, Any] | None:
        cov = tp.covariance()
        if not cov:
            return None
        c15 = [float(cov(r, c)) for r in range(5) for c in range(r, 5)]
        p, m = tp.position(), tp.momentum()
        xf, yf, zf = _to_faser_vec(float(p.x()), float(p.y()), float(p.z()), rotated)
        pxf, pyf, pzf = _to_faser_vec(
            float(m.x()) * 1.0e-3, float(m.y()) * 1.0e-3, float(m.z()) * 1.0e-3, rotated
        )
        mat = tp.associatedSurface().transform().matrix()
        u0 = _to_faser_vec(float(mat(0, 0)), float(mat(1, 0)), float(mat(2, 0)), rotated)
        u1 = _to_faser_vec(float(mat(0, 1)), float(mat(1, 1)), float(mat(2, 1)), rotated)
        return {
            "cov15": c15,
            "pos6": [xf, yf, zf, pxf, pyf, pzf],
            "basis6": [u0[0], u0[1], u0[2], u1[0], u1[1], u1[2]],
            "pd": _is_spd_5x5(c15),
        }

    stations: dict[int, dict[str, Any]] = {}
    tsos_list = lead_trk.trackStateOnSurfaces()
    if tsos_list is not None:
        for tsos in tsos_list:
            if not tsos:
                continue
            tp = tsos.trackParameters()
            if not tp:
                continue
            rec = _pack_tp(tp)
            if rec is None:
                continue
            zf = rec["pos6"][2]
            for k, (zlo, zhi) in enumerate(SEG_Z_WINDOWS):
                if zlo <= zf <= zhi and k not in stations:
                    stations[k] = rec
                    break

    pd_flags = []
    if want_st0_cov and 0 in stations:
        s0 = stations[0]
        res["cov15_s0"] = s0["cov15"]
        res["pos6_s0"] = s0["pos6"]
        res["basis6_s0"] = s0["basis6"]
        pd_flags.append(bool(s0["pd"]))
    if 1 in stations:
        s1 = stations[1]
        res["cov15_s1"] = s1["cov15"]
        res["pos6_s1"] = s1["pos6"]
        res["basis6_s1"] = s1["basis6"]
        pd_flags.append(bool(s1["pd"]))
    res["cov_pd"] = 1 if (pd_flags and all(pd_flags)) else 0
    return res


# ---------------------------------------------------------------------------
# 2. Custom G4 Simulation Modes (`mfis_gen` and `calonu_nh_gen`)
# ---------------------------------------------------------------------------

def _verify_ext260_fieldmap_datapath(fieldmap_datapath: str, *, require_ext260: bool) -> None:
    """Fail-closed verification that MagneticFieldMaps/FaserFieldTable_v2.root resolves to 105x105 ext260."""
    dp = (fieldmap_datapath or "").strip()
    if dp:
        dp_real = os.path.realpath(dp)
        cur = os.environ.get("DATAPATH", "")
        parts = [p for p in cur.split(":") if p]
        if not parts or os.path.realpath(parts[0]) != dp_real:
            os.environ["DATAPATH"] = f"{dp_real}:{cur}" if cur else dp_real
    if not require_ext260:
        return
    if not dp:
        raise RuntimeError(
            "FAIL-CLOSED FIELDMAP CHECK: mfis_gen with |x|,|y|,r > 200 mm REQUIRES --fieldmap-datapath "
            "pointing to ext260 MagneticFieldMaps/FaserFieldTable_v2.root!"
        )
    dp_real = os.path.realpath(dp)
    resolved = ""
    try:
        import ROOT
        if hasattr(ROOT, "PathResolver"):
            resolved = str(ROOT.PathResolver.find_file("MagneticFieldMaps/FaserFieldTable_v2.root", "DATAPATH"))
    except Exception:
        resolved = ""
    if not resolved:
        for d in os.environ.get("DATAPATH", "").split(":"):
            cand = Path(d) / "MagneticFieldMaps" / "FaserFieldTable_v2.root"
            if cand.is_file():
                resolved = str(cand)
                break
    if not resolved or not os.path.realpath(resolved).startswith(dp_real + "/"):
        raise RuntimeError(
            f"FAIL-CLOSED FIELDMAP CHECK: PathResolver resolved {resolved!r}, expected inside {dp_real!r}"
        )
    import ROOT
    tf = ROOT.TFile.Open(resolved, "READ")
    if not tf or tf.IsZombie():
        raise RuntimeError(f"FAIL-CLOSED FIELDMAP CHECK: cannot open {resolved!r}")
    try:
        bm = tf.Get("BFieldMap")
        if not bm or int(bm.GetEntries()) != 1:
            raise RuntimeError(f"FAIL-CLOSED FIELDMAP CHECK: invalid BFieldMap in {resolved!r}")
        bm.GetEntry(0)
        nx, ny = int(bm.nmeshx), int(bm.nmeshy)
        if (nx, ny) != (105, 105):
            raise RuntimeError(
                f"FAIL-CLOSED FIELDMAP CHECK: expected ext260 (105x105), got ({nx}x{ny}) in {resolved!r}"
            )
    finally:
        tf.Close()
    print(f"[s231] PathResolver verified ext260 (105x105) field map: {resolved}", flush=True)


def run_mfis_or_nh_sim(args: argparse.Namespace) -> int:
    """Run G4 simulation (HITS output) for `mfis_gen` (3D-yoke muons) or `calonu_nh_gen` (NH gun)."""
    if int(args.nevents) <= 0:
        raise ValueError(f"Simulation mode {args.input_mode!r} requires --nevents > 0, got {args.nevents}")
    need_ext260 = False
    if args.input_mode == "mfis_gen":
        if args.pos_mode == "rect":
            max_abs = max(abs(float(args.xrange[0])), abs(float(args.xrange[1])),
                          abs(float(args.yrange[0])), abs(float(args.yrange[1])))
        else:
            max_abs = math.hypot(float(args.xpos), float(args.ypos)) + float(args.radius[1])
        need_ext260 = (max_abs > 200.0) or bool(args.fieldmap_datapath)
    _verify_ext260_fieldmap_datapath(args.fieldmap_datapath, require_ext260=need_ext260)
    t0 = time.time()
    from AthenaCommon.Configurable import Configurable
    from AthenaCommon.Logging import log
    from AthenaCommon.PhysicalConstants import pi
    from AthenaCommon.SystemOfUnits import GeV
    from AthenaConfiguration.Enums import BeamType, ProductionStep
    from Campaigns.Utils import Campaign
    from CalypsoConfiguration.AllConfigFlags import initConfigFlags
    from CalypsoConfiguration.DetectorConfigFlags import setupDetectorsFromList
    from CalypsoConfiguration.MainServicesConfig import MainServicesCfg
    from FaserParticleGun.FaserParticleGunConfig import FaserParticleGunCfg
    from G4FaserAlg.G4FaserAlgConfig import G4FaserAlgCfg, getG4FaserAlgItemList
    from McEventSelector.McEventSelectorConfig import McEventSelectorCfg
    from OutputStreamAthenaPool.OutputStreamConfig import OutputStreamCfg
    from xAODEventInfoCnv.xAODEventInfoCnvConfig import EventInfoCnvAlgCfg
    from xAODMetaDataCnv.InfileMetaDataConfig import SetupMetaDataForStreamCfg
    import ParticleGun as PG

    Configurable.configurableRun3Behavior = 1
    outfile = args.out_hits or f"FaserMC-{args.short_tag}-{args.run:06d}-{args.segment:05d}-HITS.root"

    cf = initConfigFlags()
    cf.Exec.MaxEvents = int(args.nevents)
    cf.Exec.SkipEvents = int(args.segment) * int(args.nevents)
    cf.Common.ProductionStep = ProductionStep.Simulation
    cf.Common.MsgSourceLength = 30
    cf.Input.RunNumbers = [int(args.run)]
    cf.Input.OverrideRunNumber = True
    cf.Input.LumiBlockNumbers = [int(args.segment) + 1]
    cf.Input.isMC = True
    cf.Input.MCCampaign = Campaign.Unknown
    cf.Input.TypedCollections = []
    cf.Input.MetadataItems = []
    cf.IOVDb.DatabaseInstance = "OFLP200"
    cf.Output.HITSFileName = outfile
    cf.Beam.Type = BeamType.Collisions
    cf.GeoModel.Layout = "FASER"
    cf.Sim.PhysicsList = str(args.physics_list)
    cf.Sim.ReleaseGeoModel = False
    cf.Sim.IncludeParentsInG4Event = True
    cf.addFlag("Input.InitialTimeStamp", 0)
    cf.addFlag("Sim.Gun", {"Generator": "SingleParticle"})

    if args.geom == "TI12MC04":
        cf.GeoModel.FaserVersion = "FASERNU-04"
        cf.IOVDb.GlobalTag = "OFLCOND-FASER-06"
        detectors = ["Veto", "VetoNu", "Preshower", "FaserSCT", "Ecal", "Trigger", "Dipole", "Emulsion", "Trench"]
    elif args.geom == "TI12MCCaloNu":
        cf.GeoModel.FaserVersion = "FASERNU-CALONU"
        cf.IOVDb.GlobalTag = "OFLCOND-FASER-CALONU"
        detectors = ["Veto", "VetoNu", "Preshower", "FaserSCT", "Ecal", "CaloNu", "Trigger", "Dipole", "Trench"]
    else:
        raise ValueError(f"Sim mode requires TI12MC04 or TI12MCCaloNu, got {args.geom!r}")

    if args.input_mode == "mfis_gen":
        sg_dict: dict[str, Any] = {
            "Generator": "SingleParticle",
            "pid": {-13, 13},
            "mass": 105.6583755,
            "randomSeed": Path(outfile).name,
            "z": float(args.zpos),
            "energy": PG.LogSampler(float(args.min_e) * GeV, float(args.max_e) * GeV),
        }
        if args.pos_mode == "rect":
            sg_dict["x"] = [float(args.xrange[0]), float(args.xrange[1])]
            sg_dict["y"] = [float(args.yrange[0]), float(args.yrange[1])]
        else:
            sg_dict["radius"] = [float(args.radius[0]), float(args.radius[1])]
            sg_dict["x"] = float(args.xpos)
            sg_dict["y"] = float(args.ypos)
        if args.ang_mode == "box":
            parts = str(args.ang_distr).split(":")
            if len(parts) != 6:
                raise ValueError(f"Expected 6-part --ang-distr, got {args.ang_distr!r}")
            sg_dict["ang_distr"] = args.ang_distr
            sg_dict["theta_x"] = PG.TH2Sampler(*parts)
            sg_dict["theta_y"] = None
        else:
            sg_dict["theta"] = PG.GaussianSampler(0, float(args.angle), oneside=True)
            sg_dict["phi"] = [0, 2 * pi]
    else:
        # calonu_nh_gen: custom Neutral Hadron gun in TI12MCCaloNu
        pid = int(args.nh_pid)
        if pid not in NH_SPECIES_MASS_MEV:
            raise ValueError(f"Unsupported --nh-pid={pid}; expected one of {sorted(NH_SPECIES_MASS_MEV)}")
        sg_dict = {
            "Generator": "SingleParticle",
            "pid": pid,
            "mass": NH_SPECIES_MASS_MEV[pid],
            "randomSeed": Path(outfile).name,
            "x": float(args.xpos),
            "y": float(args.ypos),
            "z": float(args.zpos),
            "radius": [float(args.radius[0]), float(args.radius[1])],
            "theta": PG.GaussianSampler(0, float(args.angle), oneside=True),
            "phi": [0, 2 * pi],
            "energy": PG.LogSampler(float(args.min_e) * GeV, float(args.max_e) * GeV),
        }

    cf.Sim.Gun = sg_dict
    setupDetectorsFromList(cf, detectors, toggle_geometry=True)
    cf.lock()

    cfg = MainServicesCfg(cf)
    for sub in (
        FaserParticleGunCfg(cf),
        McEventSelectorCfg(cf),
        EventInfoCnvAlgCfg(cf, disableBeamSpot=True),
        G4FaserAlgCfg(cf, RandomStreamName=Path(outfile).name),
        OutputStreamCfg(
            cf, "HITS", ItemList=getG4FaserAlgItemList(cf), disableEventTag=True, AcceptAlgs=["G4FaserAlg"]
        ),
        SetupMetaDataForStreamCfg(cf, "HITS", AcceptAlgs=["G4FaserAlg"]),
    ):
        cfg.merge(sub)
    sc = cfg.run()
    log.info("S231 %s G4FaserAlg finished in %.2f s", args.input_mode, time.time() - t0)
    return 0 if sc.isSuccess() else 1


# ---------------------------------------------------------------------------
# 3. Unified Single-Pass Dual 4r16 + 3r16 (+ Orig_3ST) Athena Driver
# ---------------------------------------------------------------------------

def run_dual_reco(args: argparse.Namespace) -> int:
    """Run unified single-pass 4r16 + 3r16 + 5x5 Cov + Pre-Gate Bookkeeping (doWritexAOD=False)."""
    if args.fieldmap_datapath:
        _verify_ext260_fieldmap_datapath(args.fieldmap_datapath, require_ext260=True)
    t0 = time.time()
    mode = str(args.input_mode)
    is_mc = (mode == "mc_rdo")
    is_xaod = (mode == "data_xaod")
    is_raw25 = (mode == "data_raw25")

    input_files = [f for f in args.inputs if f]
    if not input_files:
        raise ValueError("At least one input file (--inputs) is required")

    mat_map = str(args.material_map or DEFAULT_MATERIAL_MAP).strip()
    if not Path(mat_map).is_file():
        raise FileNotFoundError(f"Missing rotated material map: {mat_map}")

    # Validate optional ExplicitROOT POOL collection (Design A1 — data_xaod only, fail-closed)
    explicit_coll = str(getattr(args, "explicit_collection", "") or "").strip()
    if explicit_coll:
        if not is_xaod:
            raise ValueError(f"--explicit-collection is only supported in data_xaod mode, got {mode!r}")
        if not Path(explicit_coll).is_file():
            raise FileNotFoundError(f"Missing --explicit-collection file: {explicit_coll}")
        if not Path("PoolFileCatalog.xml").is_file():
            raise FileNotFoundError(
                "Missing PoolFileCatalog.xml in working directory (required by ExplicitROOT; "
                "ensure rm -f PoolFileCatalog.xml* runs BEFORE s231_xaod_target_indexer, not after!)"
            )

    # Load optional target event IDs (+ Design A1 orig_global_entry_idx & total input count) for data_xaod
    target_event_ids: set[int] | None = None
    orig_gidx_map: dict[int, int] = {}
    n_events_total_input_override: int = -1
    if args.target_events_json:
        raw_t = json.loads(Path(args.target_events_json).read_text(encoding="utf-8"))
        if isinstance(raw_t, dict) and "event_ids" in raw_t:
            target_event_ids = {int(x) for x in raw_t["event_ids"]}
            raw_gmap = raw_t.get("global_idx_map")
            if isinstance(raw_gmap, dict):
                orig_gidx_map = {int(k): int(v) for k, v in raw_gmap.items()}
            if "n_events_total_input" in raw_t and raw_t["n_events_total_input"] is not None:
                n_events_total_input_override = int(raw_t["n_events_total_input"])
        elif isinstance(raw_t, list):
            target_event_ids = {int(x["event_id"]) if isinstance(x, dict) else int(x) for x in raw_t}
        else:
            raise ValueError(f"Unrecognized target-events JSON structure in {args.target_events_json}")

    from AthenaCommon.Configurable import Configurable
    Configurable.configurableRun3Behavior = True
    from AthenaCommon.Constants import INFO, VERBOSE
    from AthenaCommon.Logging import log
    from AthenaConfiguration.ComponentAccumulator import ComponentAccumulator
    from AthenaConfiguration.ComponentFactory import CompFactory
    from AthenaPython import PyAthena
    from CalypsoConfiguration.AllConfigFlags import initConfigFlags
    from CalypsoConfiguration.MainServicesConfig import MainServicesCfg
    from FaserActsKalmanFilter.CKF2Config import CKF2Cfg
    from FaserGeoModel.FaserGeoModelConfig import FaserGeometryCfg
    from NtupleDumper.NtupleDumperConfig import NtupleDumperAlgCfg
    from TrackerSegmentFit.GhostBustersConfig import GhostBustersCfg
    from TrackerSegmentFit.TrackerSegmentFitConfig import SegmentFitAlgCfg

    fver, gtag, use_lhc = _resolve_geom_and_cond(args.geom, is_mc, args.cond)

    cf = initConfigFlags()
    cf.Input.Files = input_files
    cf.Input.isMC = is_mc
    cf.IOVDb.DatabaseInstance = "OFLP200" if is_mc else "CONDBR3"
    cf.Input.ProjectName = "data21" if is_xaod else "data20"
    cf.Common.isOnline = False
    cf.Beam.NumberOfCollisions = 0.0
    cf.GeoModel.FaserVersion = fver
    cf.IOVDb.GlobalTag = gtag
    cf.Detector.GeometryFaserSCT = True
    if fver == "FASERNU-05":
        cf.Detector.GeometryFaserPixel = True
    cf.Exec.SkipEvents = int(args.skip)
    cf.Exec.MaxEvents = int(args.nevents)

    # Mandatory GeoRotation + Complete FASERNU-04 Rotated Material Map (Gate B1)
    cf.TrackingGeometry.GeometryRotation = True
    cf.TrackingGeometry.UseFixed4StMaterialMap = True
    cf.TrackingGeometry.UseCompleteFASERNU04MaterialMap = True
    cf.TrackingGeometry.MaterialSource = mat_map

    # Hard zero-xAOD output lock (Gate B1: zero_xaods_on_eos = true)
    cf.Output.doWriteESD = False
    cf.addFlag("Output.doWritexAOD", False)
    if not is_mc:
        cf.Input.TypedCollections = []
        cf.Input.MetadataItems = []
    cf.lock()

    acc = MainServicesCfg(cf)
    if is_raw25:
        from FaserByteStreamCnvSvc.FaserByteStreamCnvSvcConfig import FaserByteStreamCnvSvcCfg
        acc.merge(FaserByteStreamCnvSvcCfg(cf))
    else:
        from AthenaPoolCnvSvc.PoolReadConfig import PoolReadCfg
        acc.merge(PoolReadCfg(cf))
        if explicit_coll:
            ev_sel = acc.getService("EventSelector")
            ev_sel.CollectionType = "ExplicitROOT"
            ev_sel.InputCollections = [f"PFN:{os.path.abspath(explicit_coll)}"]
            acc.getService("AthenaPoolCnvSvc").InputPoolAttributes = [
                "DatabaseName = '*'; ContainerName = 'CollectionTree'; TREE_CACHE = '0'"
            ]

    acc.merge(FaserGeometryCfg(cf))

    # Explicit sequencer hierarchy so foreach_component("*") runs strictly BEFORE PyAthena.Alg
    # while guaranteeing exact execution order:
    #   S231PreGateSeq -> S231GatedSeq[ S231PreClusterSeq -> S231FilterSeq -> S231RecoSeq -> S231PostCovSeq ]
    acc.addSequence(CompFactory.AthSequencer("S231PreGateSeq", StopOverride=False), parentName="AthAlgSeq")
    acc.addSequence(CompFactory.AthSequencer("S231GatedSeq", StopOverride=False), parentName="AthAlgSeq")
    acc.addSequence(CompFactory.AthSequencer("S231PreClusterSeq", StopOverride=False), parentName="S231GatedSeq")
    acc.addSequence(CompFactory.AthSequencer("S231FilterSeq", StopOverride=False), parentName="S231GatedSeq")
    acc.addSequence(CompFactory.AthSequencer("S231RecoSeq", StopOverride=False), parentName="S231GatedSeq")
    acc.addSequence(CompFactory.AthSequencer("S231PostCovSeq", StopOverride=False), parentName="S231GatedSeq")

    # Pre-gate lightweight inputs needed for 100% unfiltered bookkeeping
    # CRITICAL: instantiate xAODTruthCnvAlg DIRECTLY (NOT xAODTruthCnvAlgCfg, which merges
    # OutputStreamCfg("xAOD") and would write myxAOD.pool.root violating doWritexAOD=False!).
    if is_mc:
        truth_cnv = CompFactory.xAODMaker.xAODTruthCnvAlg(
            "xAODTruthCnvAlg",
            WriteTruthMetaData=False,
            AODContainerName="TruthEvent",
            EventInfo="McEventInfo",
        )
        acc.addEventAlgo(truth_cnv, sequenceName="S231PreGateSeq")
    elif is_raw25 and use_lhc:
        from LHCDataAlgs.LHCDataAlgConfig import LHCDataAlgCfg
        acc.merge(LHCDataAlgCfg(cf), sequenceName="S231PreGateSeq")

    # 1. Pre-Filter Clusterization (on mc_rdo & data_raw25; data_xaod already has SCT_ClusterContainer)
    if is_mc or is_raw25:
        from TrackerPrepRawDataFormation.TrackerPrepRawDataFormationConfig import FaserSCT_ClusterizationCfg
        acc.merge(
            FaserSCT_ClusterizationCfg(cf, DataObjectName="SCT_RDOs", checkBadChannels=True),
            sequenceName="S231PreClusterSeq",
        )

    # 2. Gated Heavy Reconstruction inside S231RecoSeq (skipped whenever S231FilterSeq fails!)
    if is_mc or is_raw25:
        from WaveRecAlgs.WaveRecAlgsConfig import WaveformReconstructionCfg
        from CaloRecAlgs.CaloRecAlgsConfig import CalorimeterReconstructionCfg
        from TrackerSpacePointFormation.TrackerSpacePointFormationConfig import TrackerSpacePointFinderCfg

        # Prescale=0 & KeepAll=False disables raw waveform storage (arch_plan §2.1), keeping WaveformHitContainer
        acc.merge(
            WaveformReconstructionCfg(cf, KeepAll=False, Prescale=0, KeepOverflow=False),
            sequenceName="S231RecoSeq",
        )
        acc.merge(
            CalorimeterReconstructionCfg(cf, MC_calibTag=str(args.mc_calib_tag)),
            sequenceName="S231RecoSeq",
        )
        if args.use_pixel_preshower and cf.Detector.EnableFaserPixel:
            # CRITICAL: instantiate PixelPrepRawDataAlg directly (NOT PixelPrepRawDataCfg, which
            # unconditionally calls PixelPrepRawDataOutputCfg -> OutputStreamCfg("xAOD") and writes myxAOD.pool.root!)
            from PixelConditionsTool.PixelConditionsConfig import PixelDigiPoolConditionsToolCfg
            px_cond_tool = acc.popToolsAndMerge(PixelDigiPoolConditionsToolCfg(cf))
            px_alg = CompFactory.FaserPixel.PixelPrepRawDataAlg(
                "PixelPrepRawDataAlg",
                PixelRawContainerKey="Pixel_RDOs",
                PixelHitContainerKey="PixelRecHit",
                PixelPositionTool=CompFactory.PixelPositionTool("PixelPositionTool"),
                PixelConditionsTool=px_cond_tool,
            )
            acc.addEventAlgo(px_alg, sequenceName="S231RecoSeq")
        acc.merge(TrackerSpacePointFinderCfg(cf), sequenceName="S231RecoSeq")

    # Distinct StoreGate keys (--retrack-distinct-sg-keys invariant)
    k_segfit = "S231_SegmentFit"
    k_segs = "S231_Segments"
    k_4f = "S231_CKFTrackCollection"
    k_4b = "S231_CKFTrackCollectionBackward"
    k_3f = "S231_CKFTrackCollectionWithoutIFT"
    k_3b = "S231_CKFTrackCollectionBackwardWithoutIFT"
    k_4m = "S231_CKFTrackCollectionMerge"
    k_3m = "S231_CKFTrackCollectionMergeWithoutIFT"
    orig_keys = ("CKFTrackCollectionBackwardWithoutIFT", "CKFTrackCollectionWithoutIFT")

    acc.merge(
        SegmentFitAlgCfg(
            cf,
            ClustersName="SCT_ClusterContainer",
            OutputCollection=k_segfit,
            ReducedChi2Cut=25.0,
            SharedHitFraction=0.61,
            MinClustersPerFit=5,
            TanThetaXZCut=0.083,
        ),
        sequenceName="S231RecoSeq",
    )
    acc.merge(
        GhostBustersCfg(cf, TrackCollection=k_segfit, OutputCollection=k_segs),
        sequenceName="S231RecoSeq",
    )

    seed_kw = {"seedToolKwargs": {"TrackCollection": k_segs}}
    acc.merge(
        CKF2Cfg(cf, actsOutputTag="s231_4st_fwd", OutputCollection=k_4f,
                BackwardPropagation=False, noDiagnostics=True, **seed_kw),
        sequenceName="S231RecoSeq",
    )
    acc.merge(
        CKF2Cfg(cf, name="CKF_Back", actsOutputTag="s231_4st_bwd", OutputCollection=k_4b,
                BackwardPropagation=True, noDiagnostics=True, **seed_kw),
        sequenceName="S231RecoSeq",
    )
    acc.merge(
        CKF2Cfg(cf, name="CKF_woIFT", maskedLayers=[0, 1, 2, 3, 4, 5],
                actsOutputTag="s231_3st_fwd", OutputCollection=k_3f,
                BackwardPropagation=False, noDiagnostics=True, **seed_kw),
        sequenceName="S231RecoSeq",
    )
    acc.merge(
        CKF2Cfg(cf, name="CKF_Back_woIFT", maskedLayers=[0, 1, 2, 3, 4, 5],
                actsOutputTag="s231_3st_bwd", OutputCollection=k_3b,
                BackwardPropagation=True, noDiagnostics=True, **seed_kw),
        sequenceName="S231RecoSeq",
    )

    # TWO explicitly named CompFactory.MergeTracksAlg (Finding F2: MergeTrackCfg hardcodes "MergeTrackAlg")
    acc.addEventAlgo(
        CompFactory.MergeTracksAlg(
            "MergeTrackAlg_4ST",
            TrackCollectionForward=k_4f,
            TrackCollectionBackward=k_4b,
            MergeTrackCollection=k_4m,
        ),
        sequenceName="S231RecoSeq",
    )
    acc.addEventAlgo(
        CompFactory.MergeTracksAlg(
            "MergeTrackAlg_3ST",
            TrackCollectionForward=k_3f,
            TrackCollectionBackward=k_3b,
            MergeTrackCollection=k_3m,
        ),
        sequenceName="S231RecoSeq",
    )

    # ONE NtupleDumperAlgCfg attached to 4r16 (Finding F1: THistSvc /HIST2/tree singleton)
    # Note Finding F6: Keep UsePixelPreshower=False unless explicitly requested via --use-pixel-preshower.
    nt_kwargs: dict[str, Any] = {
        "DoBlinding": False,
        "DoTrackFilter": False,
        "DoScintFilter": False,
        "DoTrigFilter": False,
        "StableOnly": False,
        "UseIFT": True,
        "TrackType": "merge",
        "TrackCollection": k_4m,
        "TrackCollectionWithoutIFT": k_4m,
        "GhostBustedTrackSegmentCollection": k_segs,
        "TrackSegmentCollection": k_segfit,
        "UsePixelPreshower": bool(args.use_pixel_preshower and cf.Detector.EnableFaserPixel),
        "VetoVetoNuTimeDifference": 27.21 if is_mc else 33.165,
        "PreshowerVetoNuTimeDifference": 51.41 if is_mc else 53.625,
    }
    if is_mc and args.use_genie_weights:
        nt_kwargs["UseGenieWeights"] = True
    if is_mc and args.use_fluka_weights:
        nt_kwargs["UseFlukaWeights"] = True

    acc.merge(
        NtupleDumperAlgCfg(cf, str(args.out_phys), **nt_kwargs),
        sequenceName="S231RecoSeq",
    )

    # DBReplicaSvc hack for real-data SQLite access (matches faser_reco.py & faser_ntuple_maker.py)
    if not is_mc:
        replicaSvc = acc.getService("DBReplicaSvc")
        replicaSvc.COOLSQLiteVetoPattern = ""
        replicaSvc.UseCOOLSQLite = True
        replicaSvc.UseCOOLFrontier = False
        replicaSvc.UseGeomSQLite = True

    # Event printout interval
    eventLoop = CompFactory.AthenaEventLoopMgr()
    eventLoop.EventPrintoutInterval = 500
    acc.addService(eventLoop)

    # CRITICAL (Finding F2): Call foreach_component("*") STRICTLY BEFORE adding any PyAthena.Alg!
    acc.foreach_component("*").OutputLevel = VERBOSE if args.verbose else INFO
    acc.foreach_component("*ClassID*").OutputLevel = INFO
    acc.getService("MessageSvc").Format = "% F%40W%S%7W%R%T %0W%M"

    # -----------------------------------------------------------------------
    # Shared In-Process State for Pre-Gate Bookkeeping, Filter, and Cov Alg
    # -----------------------------------------------------------------------
    shared_state: dict[str, Any] = {
        "n_events_input": 0,
        "n_events_passed_gate": 0,
        "cur_global_idx": -1,
        # MC truth accumulators
        "n_fid_cc_numu": 0,
        "n_nf_radw": 0,
        "n_nf_pbmag": 0,
        "n_nu_ot": 0,
        "denom_bin30": np.zeros(30, dtype=np.float64),
        "denom_bin35": np.zeros(35, dtype=np.float64),
        "flux4d": np.zeros(FLUX4D_SHAPE, dtype=np.float64),
        "run_seen": set(),
        # Data BCID TAP == 16 & TAP & 16 ledger per run
        "bcid_ledger": {},
        # Entry-locked paired track + 5x5 cov lists (1:1 with NtupleDumperAlg rows)
        "rows": [],
    }

    def _bcid_bucket(run_id: int) -> dict[str, int]:
        led = shared_state["bcid_ledger"]
        if run_id not in led:
            led[run_id] = {
                "run": int(run_id),
                "n_total": 0,
                "n_unstable_beams": 0,
                "n_missing_trig_lhc": 0,
                "n_bad_3564": 0, "n_coll": 0, "n_empty": 0,
                "n_unp_b1": 0, "n_unp_b2": 0, "n_inb_b1": 0,
                "n_tap16_coll": 0, "n_tap16_empty": 0,
                "n_tap16_unp_b1": 0, "n_tap16_unp_b2": 0,
                "n_tap16_inb_b1": 0, "n_tap16_bad3564": 0,
                "n_tap_and16_coll": 0, "n_tap_and16_empty": 0,
                "n_tap_and16_unp_b1": 0, "n_tap_and16_unp_b2": 0,
                "n_tap_and16_inb_b1": 0, "n_tap_and16_bad3564": 0,
            }
        return led[run_id]

    class S231PreGateAlg(PyAthena.Alg):
        """Runs BEFORE S231GatedSeq on 100.0% of events for exact MC truth denoms & Data TAP==16 ledger."""

        def __init__(self, name: str = "S231PreGateAlg"):
            super(S231PreGateAlg, self).__init__(name, OutputLevel=INFO)
            self.sg = None

        def initialize(self):
            import ROOT
            try:
                ROOT.gSystem.Load("libxAODFaserEventInfoDict.so")
            except Exception:
                pass
            self.sg = PyAthena.py_svc("StoreGateSvc")
            if self.sg is None:
                self.msg.error("S231PreGateAlg: cannot retrieve StoreGateSvc")
                return PyAthena.StatusCode.Failure
            return PyAthena.StatusCode.Success

        def execute(self):
            idx = shared_state["n_events_input"]
            shared_state["n_events_input"] = idx + 1
            shared_state["cur_global_idx"] = idx

            ei = self.sg["EventInfo"]
            run_id = int(ei.runNumber())
            shared_state["run_seen"].add(run_id)

            if is_mc:
                pdgs, pxs, pys, pzs, ms = [], [], [], [], []
                pxv, pyv, pzv, dxv, dyv, dzv = [], [], [], [], [], []
                tp_cont = None
                try:
                    if self.sg.contains("xAOD::TruthParticleContainer", "TruthParticles"):
                        tp_cont = self.sg["TruthParticles"]
                except Exception:
                    tp_cont = None

                if tp_cont is not None and len(tp_cont) > 0:
                    for ipart, pt in enumerate(tp_cont):
                        if ipart > 9:
                            break
                        pdgs.append(int(pt.pdgId()))
                        pxs.append(float(pt.px()))
                        pys.append(float(pt.py()))
                        pzs.append(float(pt.pz()))
                        ms.append(float(pt.m()))
                        if pt.hasProdVtx():
                            pv = pt.prodVtx()
                            pxv.append(float(pv.x()))
                            pyv.append(float(pv.y()))
                            pzv.append(float(pv.z()))
                        else:
                            pxv.append(999999.0); pyv.append(999999.0); pzv.append(999999.0)
                        if pt.hasDecayVtx():
                            dv = pt.decayVtx()
                            dxv.append(float(dv.x()))
                            dyv.append(float(dv.y()))
                            dzv.append(float(dv.z()))
                        else:
                            dxv.append(999999.0); dyv.append(999999.0); dzv.append(999999.0)
                else:
                    # Fallback directly to McEventCollection ("TruthEvent" before "BeamTruthEvent")
                    for mc_key in ("TruthEvent", "BeamTruthEvent"):
                        try:
                            if not self.sg.contains("McEventCollection", mc_key):
                                continue
                            mc_coll = self.sg[mc_key]
                            if mc_coll is not None and len(mc_coll) > 0:
                                gen_ev = mc_coll[0]
                                for ipart, pt in enumerate(gen_ev.particles()):
                                    if ipart > 9:
                                        break
                                    mom = pt.momentum()
                                    pdgs.append(int(pt.pdg_id()))
                                    pxs.append(float(mom.px()))
                                    pys.append(float(mom.py()))
                                    pzs.append(float(mom.pz()))
                                    gen_m = float(pt.generated_mass()) if hasattr(pt, "generated_mass") else float(mom.m())
                                    ms.append(gen_m)
                                    pv = pt.production_vertex()
                                    if pv is not None:
                                        pos = pv.position()
                                        pxv.append(float(pos.x())); pyv.append(float(pos.y())); pzv.append(float(pos.z()))
                                    else:
                                        pxv.append(999999.0); pyv.append(999999.0); pzv.append(999999.0)
                                    dv = pt.end_vertex()
                                    if dv is not None:
                                        pos = dv.position()
                                        dxv.append(float(pos.x())); dyv.append(float(pos.y())); dzv.append(float(pos.z()))
                                    else:
                                        dxv.append(999999.0); dyv.append(999999.0); dzv.append(999999.0)
                                break
                        except Exception:
                            continue

                ca_urad: float | None = None
                try:
                    if hasattr(ei, "crossingAngle"):
                        ca_v = float(ei.crossingAngle())
                        if math.isfinite(ca_v) and 1.0 < abs(ca_v) < 1000.0:
                            ca_urad = ca_v
                    if ca_urad is None and self.sg.contains("xAOD::FaserEventInfo", "FaserEventInfo"):
                        fei = self.sg.retrieve("xAOD::FaserEventInfo", "FaserEventInfo")
                        if fei is not None and hasattr(fei, "crossingAngle"):
                            ca_v = float(fei.crossingAngle())
                            if math.isfinite(ca_v) and 1.0 < abs(ca_v) < 1000.0:
                                ca_urad = ca_v
                    if ca_urad is None and self.sg.contains("xAOD::FaserLHCData", "FaserLHCData"):
                        lhc_mc = self.sg["FaserLHCData"]
                        if lhc_mc is not None and hasattr(lhc_mc, "crossingAngle"):
                            ca_v = float(lhc_mc.crossingAngle())
                            if math.isfinite(ca_v) and 1.0 < abs(ca_v) < 1000.0:
                                ca_urad = ca_v
                except Exception:
                    ca_urad = None

                tinfo = classify_truth_particles(
                    run_id, pdgs, pxs, pys, pzs, ms, pxv, pyv, pzv, dxv, dyv, dzv,
                    crossing_angle_urad=ca_urad,
                )
                gcls = int(tinfo["genie_class_2comp"])
                if gcls == 1:
                    shared_state["n_fid_cc_numu"] += 1
                elif gcls == 2:
                    shared_state["n_nf_radw"] += 1
                elif gcls == 3:
                    shared_state["n_nf_pbmag"] += 1
                elif gcls == 4:
                    shared_state["n_nu_ot"] += 1

                b30 = int(tinfo["truth_bin30"])
                b35 = int(tinfo["truth_bin35"])
                if 0 <= b30 < 30:
                    shared_state["denom_bin30"][b30] += 1.0
                if 0 <= b35 < 35:
                    shared_state["denom_bin35"][b35] += 1.0

                # 4D truth flux denominator for nu_mu (+14) and nubar_mu (-14)
                nu_pdg = int(tinfo["truth_nu_pdg"])
                e_nu = float(tinfo["truth_E_nu_gev"])
                vr = float(tinfo["truth_vr_mm"])
                vz = float(tinfo["truth_vz_mm"])
                if abs(nu_pdg) == 14 and math.isfinite(e_nu) and e_nu > 0.0 and math.isfinite(vr) and math.isfinite(vz):
                    ifl = 0 if nu_pdg > 0 else 1
                    lne = math.log(e_nu)
                    ie = int(np.searchsorted(FLUX4D_LNE_EDGES, lne, side="right")) - 1
                    ir = int(np.searchsorted(FLUX4D_RV_EDGES, vr, side="right")) - 1
                    iz = int(np.searchsorted(FLUX4D_ZV_EDGES, vz, side="right")) - 1
                    if 0 <= ie < FLUX4D_SHAPE[1] and 0 <= ir < FLUX4D_SHAPE[2] and 0 <= iz < FLUX4D_SHAPE[3]:
                        shared_state["flux4d"][ifl, ie, ir, iz] += 1.0
            else:
                # Real Data: exact TAP == 16 and TAP & 16 LHC BCID slot counters (Finding F4)
                # Matches locator slot priority: bad3564 -> coll -> adj -> inb_b1 -> unp_b1 -> unp_b2 -> empty
                rec = _bcid_bucket(run_id)
                if not (
                    self.sg.contains("xAOD::FaserTriggerData", "FaserTriggerData")
                    and self.sg.contains("xAOD::FaserLHCData", "FaserLHCData")
                ):
                    rec["n_missing_trig_lhc"] += 1
                    self.msg.warning(f"S231PreGateAlg: missing FaserTriggerData or FaserLHCData on run={run_id}")
                    return PyAthena.StatusCode.Success

                trig = self.sg["FaserTriggerData"]
                lhc = self.sg["FaserLHCData"]
                tap = int(trig.tap())
                stable_beams = bool(lhc.stableBeams())
                dc = int(lhc.distanceToCollidingBCID())
                u1 = int(lhc.distanceToUnpairedB1())
                u2 = int(lhc.distanceToUnpairedB2())
                ib1 = int(lhc.distanceToInboundB1())

                rec["n_total"] += 1
                if not stable_beams:
                    rec["n_unstable_beams"] += 1
                    return PyAthena.StatusCode.Success

                if abs(dc) >= MAX_DIST_COLL_VALID:
                    slot = "bad3564"
                    rec["n_bad_3564"] += 1
                elif dc == 0:
                    slot = "coll"
                    rec["n_coll"] += 1
                elif abs(dc) == 1:
                    slot = ""  # Adjacent BCID excluded from both coll and noncoll
                elif ib1 == 0:
                    slot = "inb_b1"
                    rec["n_inb_b1"] += 1
                elif u1 == 0:
                    slot = "unp_b1"
                    rec["n_unp_b1"] += 1
                elif u2 == 0:
                    slot = "unp_b2"
                    rec["n_unp_b2"] += 1
                else:
                    slot = "empty"
                    rec["n_empty"] += 1

                is_tap16 = (tap == 16)
                is_tap_and16 = ((tap & 16) != 0)
                if slot and (is_tap16 or is_tap_and16):
                    if is_tap16:
                        rec[f"n_tap16_{slot}"] += 1
                    if is_tap_and16:
                        rec[f"n_tap_and16_{slot}"] += 1

            return PyAthena.StatusCode.Success

    class S231PreCkfGateFilter(PyAthena.AthFilterAlgorithm):
        """Lossless pre-CKF SCT_ClusterContainer gate: nS1>=1 && nS2>=1 && nS3>=1 && (nS1+nS2+nS3)>=6.

        Verified 0.0000% loss on real 2025 Data (0/19,929) & FLUKA 210012 (0/521) — eliminating the
        0.401% dead-strip-side loss observed with nS>=2 on real 2025 Data while retaining 5.7x FLUKA speedup.
        """

        def __init__(self, name: str = "S231PreCkfGateFilter", disable_gate: bool = False):
            super(S231PreCkfGateFilter, self).__init__(name=name)
            self.disable_gate = bool(disable_gate)
            self.sg = None
            self.sct_id = None
            self.n_proc = 0
            self.n_pass = 0

        def initialize(self):
            self.sg = PyAthena.py_svc("StoreGateSvc")
            det = PyAthena.py_svc("StoreGateSvc/DetectorStore")
            if self.sg is None or det is None:
                self.msg.error("S231PreCkfGateFilter: missing StoreGateSvc or DetectorStore")
                return PyAthena.StatusCode.Failure
            self.sct_id = det["FaserSCT_ID"]
            if self.sct_id is None:
                self.msg.error("S231PreCkfGateFilter: cannot retrieve FaserSCT_ID")
                return PyAthena.StatusCode.Failure
            self.msg.info(f"S231PreCkfGateFilter initialized (disable_gate={self.disable_gate})")
            return PyAthena.StatusCode.Success

        def execute(self):
            self.n_proc += 1
            if self.disable_gate:
                passed = True
            else:
                n_st = [0, 0, 0, 0]
                try:
                    cont = self.sg["SCT_ClusterContainer"]
                    if cont is not None:
                        for coll in cont:
                            if coll is None:
                                continue
                            st = int(self.sct_id.station(coll.identify()))
                            if 0 <= st < 4:
                                n_st[st] += int(coll.size())
                except Exception as exc:
                    self.msg.warning(f"S231PreCkfGateFilter: SCT_ClusterContainer lookup error ({exc}); fail-open")
                    passed = True
                else:
                    passed = (
                        n_st[1] >= 1
                        and n_st[2] >= 1
                        and n_st[3] >= 1
                        and (n_st[1] + n_st[2] + n_st[3]) >= 6
                    )

            if passed:
                self.n_pass += 1
                shared_state["n_events_passed_gate"] += 1
            self.setFilterPassed(passed)
            return PyAthena.StatusCode.Success

        def finalize(self):
            frac = (100.0 * self.n_pass / self.n_proc) if self.n_proc > 0 else 0.0
            self.msg.info(f"S231PreCkfGateFilter: passed {self.n_pass}/{self.n_proc} ({frac:.2f}%)")
            return PyAthena.StatusCode.Success

    class S231TargetEventFilter(PyAthena.AthFilterAlgorithm):
        """Fast event-number filter for grouped data_xaod single-pass retracking."""

        def __init__(self, name: str = "S231TargetEventFilter", targets: set[int] | None = None):
            super(S231TargetEventFilter, self).__init__(name=name)
            self.targets = targets
            self.sg = None
            self.n_proc = 0
            self.n_pass = 0

        def initialize(self):
            self.sg = PyAthena.py_svc("StoreGateSvc")
            if self.sg is None:
                return PyAthena.StatusCode.Failure
            nt = len(self.targets) if self.targets is not None else -1
            self.msg.info(f"S231TargetEventFilter initialized (n_targets={nt})")
            return PyAthena.StatusCode.Success

        def execute(self):
            self.n_proc += 1
            if self.targets is None:
                passed = True
            else:
                ei = self.sg["EventInfo"]
                passed = (int(ei.eventNumber()) in self.targets)
            if passed:
                self.n_pass += 1
                shared_state["n_events_passed_gate"] += 1
            self.setFilterPassed(passed)
            return PyAthena.StatusCode.Success

        def finalize(self):
            self.msg.info(f"S231TargetEventFilter: passed {self.n_pass}/{self.n_proc}")
            return PyAthena.StatusCode.Success

    class S231PairedTrackAndCovAlg(PyAthena.Alg):
        """Reads 4r16, 3r16, and Orig_3ST (on data_xaod) + 5x5 covariances 1:1 with NtupleDumperAlg."""

        def __init__(self, name: str = "S231PairedTrackAndCovAlg"):
            super(S231PairedTrackAndCovAlg, self).__init__(name, OutputLevel=INFO)
            self.sg = None
            self.sct_id = None

        def initialize(self):
            import ROOT
            for dict_lib in (
                "libTrackerRIO_OnTrackDict.so",
                "libTrkMeasurementBaseDict.so",
                "libTrkSurfacesDict.so",
            ):
                try:
                    ROOT.gSystem.Load(dict_lib)
                except Exception:
                    pass
            self.sg = PyAthena.py_svc("StoreGateSvc")
            det = PyAthena.py_svc("StoreGateSvc/DetectorStore")
            if self.sg is None or det is None:
                return PyAthena.StatusCode.Failure
            self.sct_id = det["FaserSCT_ID"]
            if self.sct_id is None:
                self.msg.error("S231PairedTrackAndCovAlg: cannot retrieve FaserSCT_ID")
                return PyAthena.StatusCode.Failure
            return PyAthena.StatusCode.Success

        def _get_tc_with_key(self, keys: tuple[str, ...]):
            for k in keys:
                try:
                    if self.sg.contains("TrackCollection", k):
                        return self.sg[k], k
                except Exception:
                    continue
            return None, ""

        def execute(self):
            # Mirror NtupleDumperAlg's exact preconditions so entry index stays 1:1 locked!
            if is_mc:
                if not self.sg.contains("McEventCollection", "BeamTruthEvent"):
                    return PyAthena.StatusCode.Success
                mc_coll = self.sg["BeamTruthEvent"]
                if mc_coll is None or len(mc_coll) == 0:
                    return PyAthena.StatusCode.Success
            else:
                # Fail-closed on Data if Trigger/LHC containers are absent (prevents silent 1:1 desync)
                if not (
                    self.sg.contains("xAOD::FaserTriggerData", "FaserTriggerData")
                    and self.sg.contains("xAOD::FaserLHCData", "FaserLHCData")
                ):
                    self.msg.error("S231PairedTrackAndCovAlg: missing FaserTriggerData or FaserLHCData on Data")
                    return PyAthena.StatusCode.Failure
                if self.sg["FaserTriggerData"] is None or self.sg["FaserLHCData"] is None:
                    self.msg.error("S231PairedTrackAndCovAlg: null FaserTriggerData or FaserLHCData on Data")
                    return PyAthena.StatusCode.Failure

            ei = self.sg["EventInfo"]
            run_id = int(ei.runNumber())
            ev_id = int(ei.eventNumber())

            tc_4r16, _ = self._get_tc_with_key((k_4m,))
            tc_3r16, _ = self._get_tc_with_key((k_3m,))
            tc_orig, orig_matched_key = self._get_tc_with_key(orig_keys) if is_xaod else (None, "")

            p4 = _pack_track_collection(
                tc_4r16, self.sct_id, rotated=True, is_merge=True, is_backward_default=False,
                want_st0_cov=True, want_sublead=True,
            )
            p3 = _pack_track_collection(
                tc_3r16, self.sct_id, rotated=True, is_merge=True, is_backward_default=False,
                want_st0_cov=False, want_sublead=False,
            )
            po = _pack_track_collection(
                tc_orig, self.sct_id, rotated=False, is_merge=False,
                is_backward_default=("Backward" in orig_matched_key),
                want_st0_cov=False, want_sublead=False,
            )

            shared_state["rows"].append(
                {
                    "global_entry_idx": int(orig_gidx_map.get(ev_id, shared_state["cur_global_idx"])),
                    "run": run_id,
                    "event_id": ev_id,
                    "t4": p4,
                    "t3": p3,
                    "orig": po,
                }
            )
            return PyAthena.StatusCode.Success

    # Add PyAthena algorithms STRICTLY AFTER acc.foreach_component("*").OutputLevel = INFO!
    acc.addEventAlgo(S231PreGateAlg("S231PreGateAlg"), sequenceName="S231PreGateSeq")
    if is_xaod:
        acc.addEventAlgo(
            S231TargetEventFilter("S231TargetEventFilter", targets=target_event_ids),
            sequenceName="S231FilterSeq",
        )
    else:
        acc.addEventAlgo(
            S231PreCkfGateFilter("S231PreCkfGateFilter", disable_gate=bool(args.disable_pre_ckf_gate)),
            sequenceName="S231FilterSeq",
        )
    acc.addEventAlgo(S231PairedTrackAndCovAlg("S231PairedTrackAndCovAlg"), sequenceName="S231PostCovSeq")

    sc = acc.run(maxEvents=int(args.nevents))
    elapsed = time.time() - t0
    log.info("S231 dual reco (%s) finished in %.2f s (n_in=%d, n_pass=%d, n_cov_rows=%d)",
             mode, elapsed, shared_state["n_events_input"], shared_state["n_events_passed_gate"],
             len(shared_state["rows"]))
    if not sc.isSuccess():
        raise RuntimeError(f"S231 dual reco ({mode}) Athena run FAILED!")

    # Fail-closed Design A1 recall check: every indexed target in POOLCollectionTree MUST pass!
    if explicit_coll and target_event_ids is not None:
        max_ev_i = int(args.nevents)
        expected_pass = len(target_event_ids) if max_ev_i < 0 else min(len(target_event_ids), max_ev_i)
        if int(shared_state["n_events_passed_gate"]) != expected_pass:
            raise RuntimeError(
                f"EXPLICIT_COLLECTION RECALL MISMATCH: passed={shared_state['n_events_passed_gate']} "
                f"!= expected={expected_pass} (len_targets={len(target_event_ids)}, n_in={shared_state['n_events_input']})"
            )

    n_ev_in_reported = (
        int(n_events_total_input_override)
        if n_events_total_input_override > 0
        else int(shared_state["n_events_input"])
    )

    # Persist entry-locked paired track + 5x5 covariance sidecar -> paired_cov_3st.npz
    _write_paired_cov_npz(Path(args.out_cov_npz), shared_state["rows"])

    # Persist 100% unfiltered truth denominators -> truth_denom.npz (always written so worker reducer has uniform input)
    _write_truth_denom_npz(
        Path(args.out_truth_npz),
        shared_state,
        is_mc=is_mc,
        n_events_input_override=n_ev_in_reported,
    )

    # Persist 100% unfiltered BCID TAP==16 ledger -> bcid_ledger.json
    if args.out_bcid_json:
        out_bcid_p = Path(args.out_bcid_json)
        out_bcid_p.parent.mkdir(parents=True, exist_ok=True)
        ledger_rows = [shared_state["bcid_ledger"][r] for r in sorted(shared_state["bcid_ledger"])]
        out_bcid_p.write_text(
            json.dumps(
                {
                    "mode": mode,
                    "is_mc": is_mc,
                    "n_events_input": n_ev_in_reported,
                    "n_events_indexed": int(shared_state["n_events_input"]),
                    "n_events_passed_gate": int(shared_state["n_events_passed_gate"]),
                    "explicit_collection": bool(explicit_coll),
                    "runs": ledger_rows,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
    return 0


def _write_paired_cov_npz(path: Path, rows: list[dict[str, Any]]) -> None:
    """Serialize entry-locked paired 4r16 + 3r16 + Orig_3ST + 5x5 covs into compact dense NPZ."""
    n = len(rows)
    out: dict[str, np.ndarray] = {
        "global_entry_idx": np.array([r["global_entry_idx"] for r in rows], dtype=np.int64),
        "run": np.array([r["run"] for r in rows], dtype=np.uint32),
        "event_id": np.array([r["event_id"] for r in rows], dtype=np.uint64),
    }

    scalar_specs = (
        ("long_tracks", np.int16),
        ("valid", np.uint8),
        ("charge", np.int8),
        ("p0", np.float32), ("px0", np.float32), ("py0", np.float32), ("pz0", np.float32),
        ("p1", np.float32), ("px1", np.float32), ("py1", np.float32), ("pz1", np.float32),
        ("x0", np.float32), ("y0", np.float32), ("z0", np.float32),
        ("x1", np.float32), ("y1", np.float32), ("z1", np.float32),
        ("chi2", np.float32), ("ndof", np.float32),
        ("n_layers", np.uint8), ("n_meas", np.int16), ("is_fwd", np.int8),
        ("hit_set", np.uint32), ("n_hits_st0", np.int8), ("n_planes_st0", np.int8),
        ("r_max_s123", np.float32), ("r_max_all", np.float32),
        ("x_max", np.float32), ("y_max", np.float32), ("z_max", np.float32),
        ("cov_pd", np.uint8),
    )
    for tag in ("t4", "t3", "orig"):
        for col, dt in scalar_specs:
            out[f"{tag}_{col}"] = np.array([r[tag][col] for r in rows], dtype=dt)
        if n > 0:
            out[f"{tag}_cov15_s1"] = np.array([r[tag]["cov15_s1"] for r in rows], dtype=np.float32)
            out[f"{tag}_pos6_s1"] = np.array([r[tag]["pos6_s1"] for r in rows], dtype=np.float32)
            out[f"{tag}_basis6_s1"] = np.array([r[tag]["basis6_s1"] for r in rows], dtype=np.float32)
        else:
            out[f"{tag}_cov15_s1"] = np.zeros((0, 15), dtype=np.float32)
            out[f"{tag}_pos6_s1"] = np.zeros((0, 6), dtype=np.float32)
            out[f"{tag}_basis6_s1"] = np.zeros((0, 6), dtype=np.float32)

    # Extra Station-0 cov + subleading track for 4r16
    if n > 0:
        out["t4_cov15_s0"] = np.array([r["t4"]["cov15_s0"] for r in rows], dtype=np.float32)
        out["t4_pos6_s0"] = np.array([r["t4"]["pos6_s0"] for r in rows], dtype=np.float32)
        out["t4_basis6_s0"] = np.array([r["t4"]["basis6_s0"] for r in rows], dtype=np.float32)
    else:
        out["t4_cov15_s0"] = np.zeros((0, 15), dtype=np.float32)
        out["t4_pos6_s0"] = np.zeros((0, 6), dtype=np.float32)
        out["t4_basis6_s0"] = np.zeros((0, 6), dtype=np.float32)
    out["t4_sub_pz0"] = np.array([r["t4"]["sub_pz0"] for r in rows], dtype=np.float32)
    out["t4_sub_rmax"] = np.array([r["t4"]["sub_rmax"] for r in rows], dtype=np.float32)
    out["t4_sub_q"] = np.array([r["t4"]["sub_q"] for r in rows], dtype=np.int8)

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)


def _write_truth_denom_npz(
    path: Path,
    state: dict[str, Any],
    *,
    is_mc: bool,
    n_events_input_override: int | None = None,
) -> None:
    """Serialize 100% unfiltered truth denominators accumulated BEFORE the pre-CKF gate."""
    path.parent.mkdir(parents=True, exist_ok=True)
    runs_sorted = sorted(state["run_seen"])
    run_rep = int(runs_sorted[0]) if runs_sorted else 0
    n_ev_in = int(n_events_input_override) if n_events_input_override is not None else int(state["n_events_input"])
    np.savez_compressed(
        path,
        is_mc=np.array(1 if is_mc else 0, dtype=np.uint8),
        run=np.array(run_rep, dtype=np.uint32),
        n_events_input=np.array(n_ev_in, dtype=np.int64),
        n_events_passed_gate=np.array(int(state["n_events_passed_gate"]), dtype=np.int64),
        n_fid_cc_numu=np.array(int(state["n_fid_cc_numu"]), dtype=np.int64),
        n_nf_radw=np.array(int(state["n_nf_radw"]), dtype=np.int64),
        n_nf_pbmag=np.array(int(state["n_nf_pbmag"]), dtype=np.int64),
        n_nu_ot=np.array(int(state["n_nu_ot"]), dtype=np.int64),
        denom_bin30=np.asarray(state["denom_bin30"], dtype=np.float64),
        denom_bin35=np.asarray(state["denom_bin35"], dtype=np.float64),
        flux4d_flat=np.asarray(state["flux4d"], dtype=np.float64).reshape(-1),
    )


# ---------------------------------------------------------------------------
# 4. CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Stage 231 Unified Env C Athena Dual 4r16+3r16 Driver")
    ap.add_argument(
        "--input-mode",
        required=True,
        choices=["mc_rdo", "data_xaod", "data_raw25", "mfis_gen", "calonu_nh_gen"],
        help="Execution mode",
    )
    ap.add_argument("--inputs", nargs="*", default=[], help="Input RDO / xAOD / RAW file paths or URLs")
    ap.add_argument("--geom", required=True, help="FASER geometry tag (TI12MC04, TI12MCCaloNu, TI12Data03..05, etc.)")
    ap.add_argument("--cond", default="", help="Optional global conditions tag override")
    ap.add_argument("--material-map", default=DEFAULT_MATERIAL_MAP, help="Absolute path to rotated ACTS material map")
    ap.add_argument("--fieldmap-datapath", default="", help="Optional DATAPATH dir containing ext260 MagneticFieldMaps/FaserFieldTable_v2.root")
    ap.add_argument("--mc-calib-tag", default="", help="Optional MC calorimeter calibration tag")
    ap.add_argument("--skip", type=int, default=0, help="Events to skip")
    ap.add_argument("--nevents", type=int, default=-1, help="Max events (-1 = all)")
    ap.add_argument("--out-phys", default="phys_4st_ephemeral.root", help="Ephemeral scratch 4r16 PHYS output")
    ap.add_argument("--out-cov-npz", default="paired_cov_3st.npz", help="Paired 4r16+3r16+Orig3ST+5x5 cov NPZ")
    ap.add_argument("--out-truth-npz", default="truth_denom.npz", help="Unfiltered pre-gate MC truth denominator NPZ")
    ap.add_argument("--out-bcid-json", default="bcid_ledger.json", help="Unfiltered pre-gate Data TAP==16 BCID ledger")
    ap.add_argument("--target-events-json", default="", help="Optional target event IDs JSON for data_xaod")
    ap.add_argument("--explicit-collection", default="", help="Optional ExplicitROOT POOLCollectionTree ROOT file (data_xaod only)")
    ap.add_argument("--disable-pre-ckf-gate", action="store_true", help="Disable pre-CKF cluster gate (Wave 0 parity)")
    ap.add_argument("--use-pixel-preshower", action="store_true", help="Enable UsePixelPreshower on FASERNU-05")
    ap.add_argument("--use-genie-weights", action="store_true", help="Enable NtupleDumperAlg UseGenieWeights")
    ap.add_argument("--use-fluka-weights", action="store_true", help="Enable NtupleDumperAlg UseFlukaWeights")
    ap.add_argument("--verbose", action="store_true", help="Enable VERBOSE Athena logging")

    # Generator flags for mfis_gen & calonu_nh_gen
    ap.add_argument("--out-hits", default="", help="Output HITS file for sim modes")
    ap.add_argument("--run", type=int, default=294001, help="MC run number for sim modes")
    ap.add_argument("--segment", type=int, default=0, help="Segment index for sim modes")
    ap.add_argument("--short-tag", default="S231GEN", help="Short tag for sim HITS filename")
    ap.add_argument("--physics-list", default="FTFP_BERT", help="Geant4 physics list for sim modes")
    ap.add_argument("--pos-mode", choices=["rect", "annulus"], default="rect")
    ap.add_argument("--xrange", type=float, nargs=2, default=[-240.0, -130.0])
    ap.add_argument("--yrange", type=float, nargs=2, default=[-186.0, 144.0])
    ap.add_argument("--xpos", type=float, default=0.0)
    ap.add_argument("--ypos", type=float, default=0.0)
    ap.add_argument("--zpos", type=float, default=-3200.0)
    ap.add_argument("--radius", type=float, nargs=2, default=[0.0, 110.0])
    ap.add_argument("--ang-mode", choices=["box", "iso_gauss"], default="box")
    ap.add_argument("--ang-distr", default="")
    ap.add_argument("--angle", type=float, default=0.005)
    ap.add_argument("--min-e", type=float, default=25.0)
    ap.add_argument("--max-e", type=float, default=100.0)
    ap.add_argument("--nh-pid", type=int, default=310, help="PDG ID for calonu_nh_gen")
    return ap


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()
    if args.input_mode in ("mfis_gen", "calonu_nh_gen"):
        return run_mfis_or_nh_sim(args)
    return run_dual_reco(args)


if __name__ == "__main__":
    raise SystemExit(main())
