"""Unit tests verifying Python and C++ TimingBlindingGuard parity across all regions,
boundaries (Y_Trig == +/-20), NaN/Inf fail-closed behavior, p0013 effective PS,
false zero-charge protection, and measure_reduced_charge_timediffs.py blinding."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import ROOT

SCRIPT_DIR = Path(__file__).resolve().parent
INCLUDE_DIR = SCRIPT_DIR.parent / "include"
sys.path.insert(0, str(SCRIPT_DIR))

from timing_blinding_guard import (
    GUARD_VERSION,
    compute_blinded_mask,
    compute_effective_preshower_charge_arrays,
    filter_unblinded_arrays,
)
from measure_reduced_charge_timediffs import select_unblinded_throughgoing_timediffs


def _make_base_case(**overrides) -> dict:
    case = dict(
        name="base",
        is_mc=False,
        distance_to_colliding_bcid=0,
        long_tracks=1,
        veto20_charge=80.0,
        veto21_charge=80.0,
        timing_charge_top=60.0,
        timing_charge_bottom=60.0,
        preshower0_charge=5.0,
        preshower1_charge=5.0,
        preshower0_charge_eff=-1.0,
        preshower1_charge_eff=-1.0,
        lead_y_at_trig=35.0,
        lead_pz0_gev=250.0,
        lead_n_layers=9,
        lead_ndof=12.0,
        lead_chi2_ndf=2.5,
        lead_r_max=50.0,
        lead_r_ift=48.0,
        lead_r_vetonu=45.0,
        lead_theta_mrad=10.0,
        vetonu0_raw_charge=5.0,
        vetonu1_raw_charge=5.0,
        vetonu0_reduced_charge=5.0,
        vetonu1_reduced_charge=5.0,
        has_calibrated_time=True,
        valid_downstream_ref=True,
        valid_cal0=True,
        dt0_ns=0.0,
        valid_cal1=True,
        dt1_ns=0.0,
        raw_delay_max_ns=0.0,
    )
    case.update(overrides)
    return case


def _make_timediffs_event(
    *,
    run: int = 16023,
    dist_bcid: int = 0,
    long_tracks: int = 1,
    pz_mev: float = 250000.0,
    r_max: float = 50.0,
    r_ift_x: float = 30.0,
    r_vn_x: float = 30.0,
    y_trig: float = 35.0,
    v20_q: float = 80.0,
    v21_q: float = 80.0,
    ps0_q: float = 5.0,
    ps1_q: float = 5.0,
    ps0_raw: float = 5.0,
    ps1_raw: float = 5.0,
    vn0_raw: float = 80.0,
    vn1_raw: float = 80.0,
    vn0_lt: float = 160.0,
    vn1_lt: float = 160.0,
    vn0_st: int = 0,
    vn1_st: int = 0,
    v20_lt: float = 193.2,
    v21_lt: float = 193.2,
    v20_st: int = 0,
    v21_st: int = 0,
    tr_lt: float = 194.8,
    tr_st: int = 0,
    ps_lt: float = 213.6,
    ps_st: int = 0,
) -> dict:
    return {
        "run": run,
        "distanceToCollidingBCID": dist_bcid,
        "longTracks": long_tracks,
        "VetoNu0_raw_charge": vn0_raw,
        "VetoNu1_raw_charge": vn1_raw,
        "Veto20_charge": v20_q,
        "Veto21_charge": v21_q,
        "Timing0_charge": 30.0,
        "Timing1_charge": 30.0,
        "Timing2_charge": 30.0,
        "Timing3_charge": 30.0,
        "Preshower0_charge": ps0_q,
        "Preshower1_charge": ps1_q,
        "Preshower0_raw_charge": ps0_raw,
        "Preshower1_raw_charge": ps1_raw,
        "Track_px0": np.array([1000.0]),
        "Track_py0": np.array([0.0]),
        "Track_pz0": np.array([pz_mev]),
        "Track_nLayers": np.array([9]),
        "Track_nDoF": np.array([12.0]),
        "Track_Chi2": np.array([24.0]),
        "Track_r_atMaxRadius": np.array([r_max]),
        "Track_X_atVetoStation2": np.array([r_ift_x]),
        "Track_Y_atVetoStation2": np.array([0.0]),
        "Track_X_atVetoNu": np.array([r_vn_x]),
        "Track_Y_atVetoNu": np.array([0.0]),
        "Track_Y_atTrig": np.array([y_trig]),
        "VetoNu0_localtime": vn0_lt,
        "VetoNu0_status": vn0_st,
        "VetoNu1_localtime": vn1_lt,
        "VetoNu1_status": vn1_st,
        "Veto20_localtime": v20_lt,
        "Veto20_status": v20_st,
        "Veto21_localtime": v21_lt,
        "Veto21_status": v21_st,
        "Timing0_localtime": tr_lt,
        "Timing0_status": tr_st,
        "Timing1_localtime": tr_lt,
        "Timing1_status": tr_st,
        "Timing2_localtime": tr_lt,
        "Timing2_status": tr_st,
        "Timing3_localtime": tr_lt,
        "Timing3_status": tr_st,
        "Preshower0_localtime": ps_lt,
        "Preshower0_status": ps_st,
        "Preshower1_localtime": ps_lt,
        "Preshower1_status": ps_st,
    }


def _pack_events(events: list[dict]) -> dict[str, np.ndarray]:
    keys = list(events[0].keys())
    out = {}
    for k in keys:
        if k.startswith("Track_"):
            arr = np.empty(len(events), dtype=object)
            for i, ev in enumerate(events):
                arr[i] = ev[k]
            out[k] = arr
        else:
            out[k] = np.array([ev[k] for ev in events])
    return out


def test_measure_reduced_charge_timediffs_blinding() -> None:
    """Verify measure_reduced_charge_timediffs.py excludes 100% of SR-ZoneB DATA events
    with exact zero diff when masked SR-ZoneB mock DATA events are added, and rejects
    negative/sentinel localtimes before +16 ns digitizer-2 correction."""
    open_events = [
        # Orthogonal low-momentum muon (pz = 50 GeV <= 100 GeV -> NOT in kinematic SR)
        _make_timediffs_event(pz_mev=50000.0, v20_lt=193.165, v21_lt=193.165, vn0_lt=160.0, vn1_lt=160.0),
        # Orthogonal CR-Geom muon (rMax = 110 mm >= 95 mm -> NOT in kinematic SR)
        _make_timediffs_event(r_max=110.0, v20_lt=193.5, v21_lt=193.5, vn0_lt=160.0, vn1_lt=160.0),
        # Orthogonal CR-NonColl muon (distBCID = 5 -> NOT colliding)
        _make_timediffs_event(dist_bcid=5, v20_lt=194.0, v21_lt=194.0, vn0_lt=160.0, vn1_lt=160.0),
        # Orthogonal low-pz muon with negative sentinel localtime on digitizer 2 (status=512, lt=-1.0)
        # Must NOT turn into +15.0 ns! V20 is bad (-1.0), V21 is valid (193.0) -> mean must be 193.0
        _make_timediffs_event(pz_mev=40000.0, v20_lt=-1.0, v20_st=512, v21_lt=193.0, v21_st=0, vn0_lt=160.0, vn1_lt=160.0),
        # Orthogonal low-pz muon with GFIT_FAILED (status=16) on V20 -> must be excluded from Veto2 mean!
        _make_timediffs_event(pz_mev=40000.0, v20_lt=250.0, v20_st=16, v21_lt=193.0, v21_st=0, vn0_lt=160.0, vn1_lt=160.0),
    ]
    masked_sr_zoneb_events = [
        # Standard delayed SR-ZoneB collision event
        _make_timediffs_event(pz_mev=300000.0, r_max=50.0, v20_lt=193.2, vn0_lt=165.0, vn1_lt=165.0),
        # Exact Y_Trig == +20.0 boundary SR-ZoneB event
        _make_timediffs_event(pz_mev=300000.0, y_trig=20.0, vn0_lt=166.0, vn1_lt=166.0),
        # Exact Y_Trig == -20.0 boundary SR-ZoneB event
        _make_timediffs_event(pz_mev=300000.0, y_trig=-20.0, vn0_lt=166.0, vn1_lt=166.0),
        # Broken p0013 PS SR-ZoneB event (fitted PS=0, raw PS=4.0 -> eff=3.712 > 2.5)
        _make_timediffs_event(run=19415, pz_mev=300000.0, ps0_q=0.0, ps1_q=0.0, ps0_raw=4.0, ps1_raw=4.0, vn0_lt=167.0, vn1_lt=167.0),
    ]

    res_open = select_unblinded_throughgoing_timediffs(_pack_events(open_events), is_mc=False)
    res_aug = select_unblinded_throughgoing_timediffs(_pack_events(open_events + masked_sr_zoneb_events), is_mc=False)

    assert res_open["ok"] and res_aug["ok"]
    assert res_open["n_blinded"] == 0
    assert res_aug["n_blinded"] == len(masked_sr_zoneb_events), f"Expected {len(masked_sr_zoneb_events)} blinded, got {res_aug['n_blinded']}"
    assert res_open["n_selected"] == len(open_events)
    assert res_aug["n_selected"] == len(open_events)
    for k in ("vv", "vt", "vp01"):
        np.testing.assert_array_equal(res_open[k], res_aug[k])

    # Verify negative sentinel lt=-1.0 with status=512 AND GFIT_FAILED status=16 were excluded from V2 mean
    assert abs(float(res_open["vv"][3]) - 33.0) < 1e-4, f"Expected 33.0 ns (sentinel rejected), got {res_open['vv'][3]}"
    assert abs(float(res_open["vv"][4]) - 33.0) < 1e-4, f"Expected 33.0 ns (GFIT_FAILED rejected), got {res_open['vv'][4]}"

    # Verify MC mode keeps SR-ZoneB events unblinded
    res_mc = select_unblinded_throughgoing_timediffs(_pack_events(masked_sr_zoneb_events), is_mc=True)
    assert res_mc["ok"] and res_mc["n_blinded"] == 0 and res_mc["n_selected"] == len(masked_sr_zoneb_events)

    # Verify fail-closed KeyError when a blinding column is missing on DATA
    incomplete = _pack_events(open_events)
    del incomplete["Track_r_atMaxRadius"]
    raised = False
    try:
        select_unblinded_throughgoing_timediffs(incomplete, is_mc=False)
    except KeyError:
        raised = True
    assert raised, "measure_reduced_charge_timediffs must fail closed if blinding columns are missing on DATA"
    print("PASS measure_reduced_charge_timediffs.py blinding + sentinel + GFIT_FAILED + fail-closed tests")


def run_tests() -> None:
    guard_header = str(INCLUDE_DIR / "TimingBlindingGuard.h")
    assert ROOT.gInterpreter.Declare(f'#include "{guard_header}"'), "Failed to compile TimingBlindingGuard.h"

    cpp_ver = str(ROOT.TimingBlinding.kGuardVersion)
    assert cpp_ver == GUARD_VERSION, f"Version mismatch: C++ '{cpp_ver}' vs Python '{GUARD_VERSION}'"
    print(f"PASS guard version parity: {cpp_ver}")

    # Verify C++/Python computeEffectivePreshowerCharge parity
    ps_cases = [
        (False, 5.0, 10.0, 5.0),
        (False, 0.0, 10.0, 0.0),
        (False, float("nan"), 10.0, float("nan")),
        (False, float("inf"), 10.0, float("nan")),
        (True, 5.0, 10.0, 5.0),
        (True, 0.0, 4.0, 0.928 * 4.0),
        (True, -1.0, 4.0, 0.928 * 4.0),
        (True, float("nan"), 4.0, 0.928 * 4.0),
        (True, float("inf"), 4.0, 0.928 * 4.0),
        (True, 0.0, float("nan"), float("nan")),
        (True, 0.0, float("inf"), float("nan")),
    ]
    for brk, qf, qr, exp in ps_cases:
        c_val = float(ROOT.ReducedChargePolicy.computeEffectivePreshowerCharge(brk, np.float32(qf), np.float32(qr)))
        p_val = float(compute_effective_preshower_charge_arrays(np.array([brk]), np.array([qf]), np.array([qr]))[0])
        if math.isnan(exp):
            assert math.isnan(c_val) and math.isnan(p_val), f"Expected NaN for {(brk, qf, qr)}, got C++={c_val}, Py={p_val}"
        else:
            assert abs(c_val - exp) < 1e-4 and abs(p_val - exp) < 1e-4, f"PS mismatch for {(brk, qf, qr)}: C++={c_val}, Py={p_val}, exp={exp}"
    print(f"PASS {len(ps_cases)} C++/Python computeEffectivePreshowerCharge parity tests")

    cases = [
        (_make_base_case(name="zoneA_open"), False),
        (_make_base_case(name="cr_prompt_2hit", vetonu0_raw_charge=80.0, vetonu1_raw_charge=85.0, vetonu0_reduced_charge=80.0, vetonu1_reduced_charge=85.0, dt0_ns=0.1, dt1_ns=-0.2), False),
        (_make_base_case(name="cr_prompt_boundary_1p49", vetonu0_raw_charge=40.0, vetonu0_reduced_charge=40.0, dt0_ns=1.49), False),
        (_make_base_case(name="cr_prompt_neg_1p49", vetonu0_raw_charge=40.0, vetonu0_reduced_charge=40.0, dt0_ns=-1.49), False),
        (_make_base_case(name="sr_zoneB_boundary_1p5001", vetonu0_raw_charge=40.0, vetonu0_reduced_charge=40.0, dt0_ns=1.5001), True),
        (_make_base_case(name="sr_zoneB_2hit_delayed", vetonu0_raw_charge=90.0, vetonu1_raw_charge=95.0, vetonu0_reduced_charge=90.0, vetonu1_reduced_charge=95.0, dt0_ns=2.5, dt1_ns=3.1), True),
        (_make_base_case(name="sr_zoneB_1hit_vetonu1_stop", vetonu0_raw_charge=4.0, vetonu1_raw_charge=45.0, vetonu0_reduced_charge=4.0, vetonu1_reduced_charge=45.0, dt0_ns=0.0, dt1_ns=4.0), True),
        (_make_base_case(name="sr_zoneB_p0013_no_reduced", vetonu0_raw_charge=32.0, vetonu1_raw_charge=8.0, vetonu0_reduced_charge=-1.0, vetonu1_reduced_charge=-1.0, dt0_ns=3.0), True),
        (_make_base_case(name="sr_zoneB_invalid_down_ref", vetonu0_raw_charge=45.0, vetonu0_reduced_charge=45.0, valid_downstream_ref=False, dt0_ns=0.0), True),
        (_make_base_case(name="sr_zoneB_nan_dt0", vetonu0_raw_charge=45.0, vetonu0_reduced_charge=45.0, dt0_ns=float("nan")), True),
        (_make_base_case(name="sr_zoneB_inf_dt0", vetonu0_raw_charge=45.0, vetonu0_reduced_charge=45.0, dt0_ns=float("inf")), True),
        (_make_base_case(name="sr_zoneB_ninf_dt0", vetonu0_raw_charge=45.0, vetonu0_reduced_charge=45.0, dt0_ns=float("-inf")), True),
        (_make_base_case(name="sr_zoneB_precalib_raw_unsafe", vetonu0_raw_charge=50.0, vetonu0_reduced_charge=50.0, has_calibrated_time=False, raw_delay_max_ns=0.8), True),
        (_make_base_case(name="sr_zoneB_precalib_raw_nan", vetonu0_raw_charge=50.0, vetonu0_reduced_charge=50.0, has_calibrated_time=False, raw_delay_max_ns=float("nan")), True),
        (_make_base_case(name="cr_prompt_precalib_safe", vetonu0_raw_charge=50.0, vetonu0_reduced_charge=50.0, has_calibrated_time=False, raw_delay_max_ns=0.3), False),
        (_make_base_case(name="cr_geom_rmax_sideband", lead_r_max=102.0, vetonu0_raw_charge=90.0, vetonu0_reduced_charge=90.0, dt0_ns=5.0), False),
        (_make_base_case(name="cr_geom_theta_sideband", lead_theta_mrad=30.0, vetonu1_raw_charge=90.0, vetonu1_reduced_charge=90.0, dt1_ns=6.0), False),
        (_make_base_case(name="cr_noncoll_beam1", distance_to_colliding_bcid=5, vetonu0_raw_charge=90.0, vetonu0_reduced_charge=90.0, dt0_ns=8.0), False),
        (_make_base_case(name="mc_genie_unblinded", is_mc=True, vetonu0_raw_charge=90.0, vetonu0_reduced_charge=90.0, dt0_ns=7.5), False),
        (_make_base_case(name="sr_zoneB_top_hit_nan_bottom", lead_y_at_trig=35.0, timing_charge_top=60.0, timing_charge_bottom=float("nan"), vetonu0_raw_charge=50.0, vetonu0_reduced_charge=50.0, dt0_ns=3.0), True),
        (_make_base_case(name="sr_zoneB_bot_hit_nan_top", lead_y_at_trig=-35.0, timing_charge_top=float("nan"), timing_charge_bottom=60.0, vetonu1_raw_charge=50.0, vetonu1_reduced_charge=50.0, dt1_ns=3.0), True),
        # Boundary consistency: Y_Trig == +20.0 and -20.0 (Audit P2)
        (_make_base_case(name="sr_zoneB_ytrig_exact_pos20", lead_y_at_trig=20.0, timing_charge_top=12.0, timing_charge_bottom=12.0, vetonu0_raw_charge=80.0, vetonu0_reduced_charge=80.0, dt0_ns=5.0), True),
        (_make_base_case(name="sr_zoneB_ytrig_exact_neg20", lead_y_at_trig=-20.0, timing_charge_top=12.0, timing_charge_bottom=12.0, vetonu0_raw_charge=80.0, vetonu0_reduced_charge=80.0, dt0_ns=5.0), True),
        (_make_base_case(name="outside_ytrig_pos20_low_sum", lead_y_at_trig=20.0, timing_charge_top=8.0, timing_charge_bottom=8.0, vetonu0_raw_charge=80.0, vetonu0_reduced_charge=80.0, dt0_ns=5.0), False),
        # Non-finite VetoNu charge fail-closed tests (Audit P2)
        (_make_base_case(name="sr_zoneB_nan_raw_failclosed", vetonu0_raw_charge=float("nan"), vetonu0_reduced_charge=5.0, dt0_ns=5.0), True),
        (_make_base_case(name="sr_zoneB_inf_raw_failclosed", vetonu0_raw_charge=float("inf"), vetonu0_reduced_charge=5.0, dt0_ns=5.0), True),
        (_make_base_case(name="sr_zoneB_ninf_raw_failclosed", vetonu0_raw_charge=float("-inf"), vetonu0_reduced_charge=5.0, dt0_ns=5.0), True),
        (_make_base_case(name="sr_zoneB_nan_red_failclosed", vetonu0_raw_charge=5.0, vetonu0_reduced_charge=float("nan"), dt0_ns=5.0), True),
        (_make_base_case(name="sr_zoneB_inf_red_failclosed", vetonu0_raw_charge=5.0, vetonu0_reduced_charge=float("inf"), dt0_ns=5.0), True),
        (_make_base_case(name="sr_zoneB_ninf_red_failclosed", vetonu0_raw_charge=5.0, vetonu0_reduced_charge=float("-inf"), dt0_ns=5.0), True),
        # False zero-charge bug (raw=80, red=0) still conservatively blinded
        (_make_base_case(name="sr_zoneB_false_zero_bug", vetonu0_raw_charge=80.0, vetonu0_reduced_charge=0.0, dt0_ns=5.0), True),
        # Broken PS p0013 effective charge superset blinding
        (_make_base_case(name="sr_zoneB_p0013_ps_eff_blinded", preshower0_charge=0.0, preshower1_charge=0.0, preshower0_charge_eff=3.712, preshower1_charge_eff=3.712, vetonu0_raw_charge=80.0, vetonu0_reduced_charge=80.0, dt0_ns=5.0), True),
        (_make_base_case(name="outside_p0013_ps_eff_below_cut", preshower0_charge=0.0, preshower1_charge=0.0, preshower0_charge_eff=2.4, preshower1_charge_eff=3.712, vetonu0_raw_charge=80.0, vetonu0_reduced_charge=80.0, dt0_ns=5.0), False),
        # Non-finite kinematics rejected from SR
        (_make_base_case(name="outside_inf_pz0_rejected", lead_pz0_gev=float("inf"), vetonu0_raw_charge=80.0, vetonu0_reduced_charge=80.0, dt0_ns=5.0), False),
        (_make_base_case(name="outside_inf_v20_rejected", veto20_charge=float("inf"), vetonu0_raw_charge=80.0, vetonu0_reduced_charge=80.0, dt0_ns=5.0), False),
        (_make_base_case(name="outside_nan_ytrig_rejected", lead_y_at_trig=float("nan"), vetonu0_raw_charge=80.0, vetonu0_reduced_charge=80.0, dt0_ns=5.0), False),
    ]

    for c, expected in cases:
        ev = ROOT.TimingBlinding.EventKinematicsAndVeto()
        ev.isMC = bool(c["is_mc"])
        ev.distanceToCollidingBCID = int(c["distance_to_colliding_bcid"])
        ev.longTracks = int(c["long_tracks"])
        ev.veto20Charge = float(c["veto20_charge"])
        ev.veto21Charge = float(c["veto21_charge"])
        ev.timingChargeTop = float(c["timing_charge_top"])
        ev.timingChargeBottom = float(c["timing_charge_bottom"])
        ev.preshower0Charge = float(c["preshower0_charge"])
        ev.preshower1Charge = float(c["preshower1_charge"])
        ev.preshower0ChargeEff = float(c["preshower0_charge_eff"])
        ev.preshower1ChargeEff = float(c["preshower1_charge_eff"])
        ev.leadYatTrig = float(c["lead_y_at_trig"])
        ev.leadPz0GeV = float(c["lead_pz0_gev"])
        ev.leadNLayers = int(c["lead_n_layers"])
        ev.leadNDoF = float(c["lead_ndof"])
        ev.leadChi2NDF = float(c["lead_chi2_ndf"])
        ev.leadRMax = float(c["lead_r_max"])
        ev.leadRIFT = float(c["lead_r_ift"])
        ev.leadRVetoNu = float(c["lead_r_vetonu"])
        ev.leadThetaMrad = float(c["lead_theta_mrad"])
        ev.vetoNu0RawCharge = float(c["vetonu0_raw_charge"])
        ev.vetoNu1RawCharge = float(c["vetonu1_raw_charge"])
        ev.vetoNu0ReducedCharge = float(c["vetonu0_reduced_charge"])
        ev.vetoNu1ReducedCharge = float(c["vetonu1_reduced_charge"])

        cpp_res = bool(
            ROOT.TimingBlinding.isBlindedSRZoneB(
                ev,
                bool(c["has_calibrated_time"]),
                bool(c["valid_downstream_ref"]),
                bool(c["valid_cal0"]),
                float(c["dt0_ns"]),
                bool(c["valid_cal1"]),
                float(c["dt1_ns"]),
                float(c["raw_delay_max_ns"]),
            )
        )
        py_res = bool(
            compute_blinded_mask(
                is_mc=bool(c["is_mc"]),
                distance_to_colliding_bcid=np.array([c["distance_to_colliding_bcid"]], dtype=np.int32),
                long_tracks=np.array([c["long_tracks"]], dtype=np.int32),
                veto20_charge=np.array([c["veto20_charge"]], dtype=np.float32),
                veto21_charge=np.array([c["veto21_charge"]], dtype=np.float32),
                timing_charge_top=np.array([c["timing_charge_top"]], dtype=np.float32),
                timing_charge_bottom=np.array([c["timing_charge_bottom"]], dtype=np.float32),
                preshower0_charge=np.array([c["preshower0_charge"]], dtype=np.float32),
                preshower1_charge=np.array([c["preshower1_charge"]], dtype=np.float32),
                preshower0_charge_eff=np.array([c["preshower0_charge_eff"]], dtype=np.float32),
                preshower1_charge_eff=np.array([c["preshower1_charge_eff"]], dtype=np.float32),
                lead_y_at_trig=np.array([c["lead_y_at_trig"]], dtype=np.float64),
                lead_pz0_gev=np.array([c["lead_pz0_gev"]], dtype=np.float64),
                lead_n_layers=np.array([c["lead_n_layers"]], dtype=np.uint32),
                lead_ndof=np.array([c["lead_ndof"]], dtype=np.float64),
                lead_chi2_ndf=np.array([c["lead_chi2_ndf"]], dtype=np.float64),
                lead_r_max=np.array([c["lead_r_max"]], dtype=np.float64),
                lead_r_ift=np.array([c["lead_r_ift"]], dtype=np.float64),
                lead_r_vetonu=np.array([c["lead_r_vetonu"]], dtype=np.float64),
                lead_theta_mrad=np.array([c["lead_theta_mrad"]], dtype=np.float64),
                vetonu0_raw_charge=np.array([c["vetonu0_raw_charge"]], dtype=np.float32),
                vetonu1_raw_charge=np.array([c["vetonu1_raw_charge"]], dtype=np.float32),
                vetonu0_reduced_charge=np.array([c["vetonu0_reduced_charge"]], dtype=np.float32),
                vetonu1_reduced_charge=np.array([c["vetonu1_reduced_charge"]], dtype=np.float32),
                has_calibrated_time=bool(c["has_calibrated_time"]),
                valid_downstream_ref=np.array([c["valid_downstream_ref"]], dtype=bool),
                valid_cal0=np.array([c["valid_cal0"]], dtype=bool),
                dt0_ns=np.array([c["dt0_ns"]], dtype=np.float64),
                valid_cal1=np.array([c["valid_cal1"]], dtype=bool),
                dt1_ns=np.array([c["dt1_ns"]], dtype=np.float64),
                raw_delay_max_ns=np.array([c["raw_delay_max_ns"]], dtype=np.float64),
            )[0]
        )
        assert cpp_res == expected, f"C++ mismatch on {c['name']}: got {cpp_res}, expected {expected}"
        assert py_res == expected, f"Python mismatch on {c['name']}: got {py_res}, expected {expected}"
        print(f"PASS {c['name']:36s} blinded={expected}")

    # Verify filter_unblinded_arrays refuses bypass
    raised = False
    try:
        filter_unblinded_arrays({"run": np.array([16023])}, enforce_blinding=False)
    except RuntimeError:
        raised = True
    assert raised, "filter_unblinded_arrays must raise if enforce_blinding=False"

    test_measure_reduced_charge_timediffs_blinding()
    print(f"ALL {len(cases)} C++/Python TimingBlindingGuard unit tests + PS eff + timediffs blinding + bypass refusal PASSED.")


if __name__ == "__main__":
    run_tests()
