#!/usr/bin/env python3
"""
test_s231_prod_blinding.py — Stage 231 Pre-Submission Unit Tests for Module 1 (impl-athena).

Verifies (strictly single-core, zero Athena/Condor execution, zero real 2025-26 SR access):
  1. 100.0% fail-closed blocking of `NoRedQBlindingGuard v3.0` on synthetic TI12MC04 &
     TI12MCCaloNu SR events stamped `run = 19878` (2025) and `run = 22132` (2026):
       - Zone A quiet (`q0_raw, q1_raw < 9.6 pC`)
       - Delayed Zone B backscatter (`dt > +1.5 ns` cal / `> +0.5 ns` uncal)
       - `[9.6, 30) pC` transition band (prompt, delayed, missing timing) & uncal `[30, 40) pC`
       - Bad waveform status (`4, 8, 16, 64, 128, 256, 1024, -1`)
       - Conservative `E_max` exact boundaries (`pz0=70`, `r_max=105`, `r_ift=130`, `r_vn=150`, `theta=55`),
         decoupled `r_max_all_mm` fail-closed parity (`NaN / 999999 / 95`), non-finite kinematics,
         0-track + high raw charge (`70 pC`)
       - `{4ST, Rot3ST, Orig3ST}` union envelope + cross-view W1/W2 disagreement
       - W2 Neg-Mirror NaN-charge fail-closed, W3 VetoGm uncalibrated fail-closed
       - Dead VetoNu HV runs (`20667, 20668, 20675, 20677`), `-3564` BCID sentinel, adjacent `|dc|=1`
       - Unblinded `2022-2024` (`run <= 17230`, `17230` vs `17231`, `run=0` fail-closed, `-3564` blocked) & `is_mc=True`
       - Verified non-blind CR whitelist (`W1`, calibrated `W2`, `W3`, `CR-LowPz`, `VR1/VR2`, `NonColl`)
         with exact `cr_flags_mask` and `BlindingAuditCountersV3` assertions
       - Exhaustive `verify_stored_row_safe_v3` breach detection (`run<=0`, `BAD_BCID_3564`, `FLAG_IS_MC`,
         `is_coll==is_noncoll`, `dead_vn && W1/W2`, `decision.blinded`)
  2. Gate A1 Zero-Reduced-Charge static AST/identifier/folded-string scan across all 3 Python
     production scripts AND all 3 C++ files (`S231NoRedQBlindingGuard.h`, `s231_data_unbiased_locator.cxx`,
     `s231_fast_soa_builder.cxx`) + runtime output schema lock across all 6 forbidden branch patterns.
  3. FLUKA `x50` duplicate `(run, eventID)` collision-free `uid64` uniqueness, 16-bit `dataset_id` clamp,
     `Track_hitSet` Station-0 6-bit decoding & 3-station re-alignment.
  4. MeV -> GeV conversion (`* 1e-3`), `999999.0` -> `NaN` sanitization, `p0013` PS repair & `19878/20012`
     exclusion, `compute_conservative_raw_delays` pair-both requirement, `WorkerTimingCalibrator` smoke test,
     2-component GENIE truth classification (`z = -1920.0 mm` boundary, class-4 `B_nu_ot`, 30/35-bin indices),
     and `submit_s231_condor.py` split locks, Tier-1 live `duty < 0.65` schedd checks, and `resolve_phys_to_xaods`.
"""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_env_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import ast
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent
FRAMEWORK_DIR = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from s231_athena_dual_reco import classify_truth_particles  # noqa: E402
from s231_worker_compact_shard import (  # noqa: E402
    BlindingAuditCountersV3,
    EventInputV3,
    FLAG_BAD_BCID_3564,
    FLAG_DEAD_VN_HV,
    FLAG_IN_UNION_EMAX,
    FLAG_IS_COLL,
    FLAG_IS_CR_LOWPZ_LT70,
    FLAG_IS_MC,
    FLAG_IS_NONCOLL_VALID,
    FLAG_IS_VR12_OUTER,
    FLAG_IS_W1_PROMPT2H,
    FLAG_IS_W2_NEGMIRROR,
    FLAG_IS_W3_VETOGM_PROMPT,
    K_ST1_MASK,
    K_ST2_MASK,
    K_ST3_MASK,
    LHC_CLOCK_PERIOD_NS,
    NAN,
    TrackViewV3,
    WAVE_BIT_OVERFLOW,
    WorkerTimingCalibrator,
    assert_zero_forbidden_branches,
    build_arg_parser as build_compact_arg_parser,
    compact_shard,
    compute_conservative_raw_delays,
    compute_effective_preshower_charge,
    compute_uid64,
    compute_vetogm_raw_delays,
    decode_hitset_st0,
    evaluate_and_audit_v3,
    evaluate_noredq_blinding_v3,
    infer_period_and_era,
    is_broken_ps_p0013_run,
    mev_to_gev,
    realign_hitset_for_3station_tracks,
    sanitize_coord,
    verify_stored_row_safe_v3,
)
from submit_s231_condor import (  # noqa: E402
    BLACKLISTED_SCHEDDS,
    HEALTHY_TIER1_SCHEDDS,
    KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS,
    assert_job_matches_split,
    build_collision_free_subshards,
    build_env_c_overlay_tarball,
    merge_locator_summaries,
    merge_wave,
    query_healthy_tier1_schedds,
    query_live_condor_job_ids,
    resolve_phys_to_xaods,
    submit_striped,
)


def _sr_track_view(
    *,
    pz0: float = 350.0,
    r_max: float = 72.0,
    r_max_all: float | None = None,
    r_ift: float = 70.0,
    r_vn: float = 85.0,
    theta: float = 10.0,
    has_cal: bool = True,
    valid_down: bool = True,
    valid_cal0: bool = True,
    dt0: float = 0.0,
    valid_cal1: bool = True,
    dt1: float = 0.0,
    raw_d0: float = 0.0,
    raw_d1: float = 0.0,
) -> TrackViewV3:
    return TrackViewV3(
        valid=True,
        long_tracks=1,
        pz0_gev=pz0,
        r_max_s123_mm=r_max,
        r_max_all_mm=r_max if r_max_all is None else r_max_all,
        r_ift_mm=r_ift,
        r_vn_mm=r_vn,
        theta_mrad=theta,
        has_calibrated_time=has_cal,
        valid_down_ref=valid_down,
        valid_vn0_cal=valid_cal0,
        dt0_ns=dt0,
        valid_vn1_cal=valid_cal1,
        dt1_ns=dt1,
        raw_delay0_ns=raw_d0,
        raw_delay1_ns=raw_d1,
    )


def _outside_emax_view(
    *,
    pz0: float = 45.0,
    r_max: float = 120.0,
    r_max_all: float | None = None,
    r_ift: float = 140.0,
    r_vn: float = 170.0,
    theta: float = 65.0,
) -> TrackViewV3:
    return TrackViewV3(
        valid=True,
        long_tracks=1,
        pz0_gev=pz0,
        r_max_s123_mm=r_max,
        r_max_all_mm=r_max if r_max_all is None else r_max_all,
        r_ift_mm=r_ift,
        r_vn_mm=r_vn,
        theta_mrad=theta,
        has_calibrated_time=False,
    )


def _fold_string_expr(node: ast.AST) -> str | None:
    """Fold constant strings, string BinOp(Add) concatenations, and constant parts of JoinedStr."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _fold_string_expr(node.left)
        right = _fold_string_expr(node.right)
        if left is not None and right is not None:
            return left + right
        return None
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for v in node.values:
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                parts.append(v.value)
        return "".join(parts)
    return None


class TestNoRedQBlindingGuardV3(unittest.TestCase):
    """Gate A2: 100.0% fail-closed blocking of synthetic 2025/2026 SR events & unblinded Era-A/MC."""

    def test_unblinded_2022_2024_mc_and_run_zero_boundary(self) -> None:
        """Verify run<=17230 unblinded, 17230 vs 17231 boundary, run<=0 fail-closed, -3564 blocked, is_mc=True."""
        # 1. Exact 17230 (allowed) vs 17231 (blocked) on Zone A quiet SR event
        v_sr = _sr_track_view(pz0=420.0, r_max=65.0, r_max_all=68.0, has_cal=True)
        ev_17230 = EventInputV3(
            is_mc=False, run=17230, dist_coll=0,
            vn0_raw_charge=0.5, vn1_raw_charge=0.5, vn0_status=0, vn1_status=0,
            views=(v_sr, v_sr, TrackViewV3()),
        )
        ev_17231 = EventInputV3(
            is_mc=False, run=17231, dist_coll=0,
            vn0_raw_charge=0.5, vn1_raw_charge=0.5, vn0_status=0, vn1_status=0,
            views=(v_sr, v_sr, TrackViewV3()),
        )
        d_17230 = evaluate_noredq_blinding_v3(ev_17230)
        d_17231 = evaluate_noredq_blinding_v3(ev_17231)
        self.assertFalse(d_17230.blinded)
        self.assertEqual(d_17230.reason, "Allowed")
        self.assertTrue(d_17230.in_union_emax)
        self.assertTrue(d_17231.blinded)

        # 2. Early 2022/2023/2024 unblinded runs (e.g. 8115, 11000, 16500) allowed even with quiet VetoNu
        for r_era_a in (8115, 11000, 16500, 17230):
            dec = evaluate_noredq_blinding_v3(EventInputV3(
                is_mc=False, run=r_era_a, dist_coll=0,
                vn0_raw_charge=0.2, vn1_raw_charge=0.1, vn0_status=0, vn1_status=0,
                views=(v_sr, TrackViewV3(), TrackViewV3()),
            ))
            self.assertFalse(dec.blinded, f"Unblinded Era-A run {r_era_a} must be allowed")

        # 3. run == 0 and run < 0 on Data MUST fail-closed in evaluate, evaluate_and_audit, verify_stored_row_safe_v3
        for bad_run in (0, -1):
            ctr = BlindingAuditCountersV3()
            dec = evaluate_and_audit_v3(
                EventInputV3(
                    is_mc=False, run=bad_run, dist_coll=0,
                    vn0_raw_charge=70.0, vn1_raw_charge=70.0, vn0_status=0, vn1_status=0,
                    views=(_sr_track_view(has_cal=True, dt0=0.0, dt1=0.0), TrackViewV3(), TrackViewV3()),
                ),
                ctr,
            )
            self.assertTrue(dec.blinded)
            self.assertEqual(dec.reason, "InvalidRunZero")
            self.assertEqual(ctr.n_checked_data_2526, 1)
            self.assertEqual(ctr.n_blocked_data_2526, 1)
            ok_row = verify_stored_row_safe_v3(False, bad_run, FLAG_IS_COLL | FLAG_IS_W1_PROMPT2H, None, ctr)
            self.assertFalse(ok_row)
            self.assertEqual(ctr.blinding_leaked_data_2526, 1)

        # 4. 2022-24 Data with |dist_coll| >= 3564 MUST still be flagged FLAG_BAD_BCID_3564 & blocked!
        ctr_bcid = BlindingAuditCountersV3()
        for bad_dc in (-3564, 3564):
            dec = evaluate_and_audit_v3(
                EventInputV3(
                    is_mc=False, run=16500, dist_coll=bad_dc,
                    vn0_raw_charge=70.0, vn1_raw_charge=70.0, vn0_status=0, vn1_status=0,
                    views=(v_sr, TrackViewV3(), TrackViewV3()),
                ),
                ctr_bcid,
            )
            self.assertTrue(dec.blinded)
            self.assertTrue(dec.bad_bcid_3564)
            self.assertNotEqual(dec.cr_flags_mask & FLAG_BAD_BCID_3564, 0)
        self.assertEqual(ctr_bcid.n_bad_bcid_3564, 2)
        self.assertEqual(ctr_bcid.n_checked_data_2526, 0)

        # 5. is_mc=True is ALWAYS allowed (including quiet SR, 0-track, run=0, dist_coll=-3564)
        for mc_run, mc_dc, mc_views in (
            (200082, 0, (v_sr, TrackViewV3(), TrackViewV3())),
            (210012, -3564, (TrackViewV3(), TrackViewV3(), TrackViewV3())),
            (0, 0, (v_sr, v_sr, v_sr)),
        ):
            ctr_mc = BlindingAuditCountersV3()
            dec_mc = evaluate_and_audit_v3(
                EventInputV3(
                    is_mc=True, run=mc_run, dist_coll=mc_dc,
                    vn0_raw_charge=0.0, vn1_raw_charge=0.0, vn0_status=0, vn1_status=0,
                    views=mc_views,
                ),
                ctr_mc,
            )
            self.assertFalse(dec_mc.blinded)
            self.assertEqual(dec_mc.reason, "Allowed")
            self.assertEqual(ctr_mc.n_checked_data_2526, 0)
            self.assertTrue(verify_stored_row_safe_v3(True, mc_run, FLAG_IS_MC | FLAG_IN_UNION_EMAX, dec_mc, ctr_mc))
            self.assertEqual(ctr_mc.blinding_leaked_data_2526, 0)

    def test_synthetic_sr_suite_100pct_blocked_runs_19878_and_22132(self) -> None:
        """Exhaustive synthetic TI12MC04 & TI12MCCaloNu SR events stamped run=19878/22132."""
        for run_id in (19878, 22132):
            cases: list[tuple[str, EventInputV3]] = []

            # 1. Zone A quiet VetoNu (raw_charge < 9.6 pC) - calibrated & uncalibrated
            for has_cal in (False, True):
                v = _sr_track_view(pz0=420.0, r_max=65.0, r_max_all=67.0, has_cal=has_cal)
                cases.append((
                    f"zoneA_cal{int(has_cal)}",
                    EventInputV3(
                        is_mc=False, run=run_id, dist_coll=0,
                        vn0_raw_charge=1.2, vn1_raw_charge=0.8, vn0_status=0, vn1_status=0,
                        views=(v, v, TrackViewV3()),
                    ),
                ))

            # 2. Delayed Zone B backscatter (q >= 40 pC, dt > +1.5 ns cal / > +0.5 ns uncal)
            cases.append((
                "zoneB_delayed_cal",
                EventInputV3(
                    is_mc=False, run=run_id, dist_coll=0,
                    vn0_raw_charge=68.0, vn1_raw_charge=71.0, vn0_status=0, vn1_status=0,
                    views=(_sr_track_view(has_cal=True, dt0=4.2, dt1=4.5), TrackViewV3(), TrackViewV3()),
                ),
            ))
            cases.append((
                "zoneB_delayed_uncal",
                EventInputV3(
                    is_mc=False, run=run_id, dist_coll=0,
                    vn0_raw_charge=68.0, vn1_raw_charge=71.0, vn0_status=0, vn1_status=0,
                    views=(_sr_track_view(has_cal=False, raw_d0=0.9, raw_d1=1.2), TrackViewV3(), TrackViewV3()),
                ),
            ))
            cases.append((
                "zoneB_one_layer_delayed",
                EventInputV3(
                    is_mc=False, run=run_id, dist_coll=0,
                    vn0_raw_charge=65.0, vn1_raw_charge=65.0, vn0_status=0, vn1_status=0,
                    views=(_sr_track_view(has_cal=True, dt0=-0.1, dt1=2.1), TrackViewV3(), TrackViewV3()),
                ),
            ))
            cases.append((
                "zoneB_1hit_only_prompt",
                EventInputV3(
                    is_mc=False, run=run_id, dist_coll=0,
                    vn0_raw_charge=65.0, vn1_raw_charge=2.0, vn0_status=0, vn1_status=0,
                    views=(_sr_track_view(has_cal=True, dt0=0.0, dt1=0.0), TrackViewV3(), TrackViewV3()),
                ),
            ))

            # 3. [9.6, 30) pC transition band (prompt, delayed, missing timing) AND uncal [30, 40) pC
            for lbl, dt_val in (("prompt", 0.0), ("delayed", 3.5), ("nan", NAN)):
                cases.append((
                    f"band_9p6_30_{lbl}",
                    EventInputV3(
                        is_mc=False, run=run_id, dist_coll=0,
                        vn0_raw_charge=18.5, vn1_raw_charge=22.0, vn0_status=0, vn1_status=0,
                        views=(_sr_track_view(has_cal=True, dt0=dt_val, dt1=dt_val), TrackViewV3(), TrackViewV3()),
                    ),
                ))
            cases.append((
                "band_30_40_uncalibrated_prompt_blocked",
                EventInputV3(
                    is_mc=False, run=run_id, dist_coll=0,
                    vn0_raw_charge=35.0, vn1_raw_charge=36.0, vn0_status=0, vn1_status=0,
                    views=(_sr_track_view(has_cal=False, raw_d0=0.0, raw_d1=0.0), TrackViewV3(), TrackViewV3()),
                ),
            ))

            # 4. Bad waveform status on W1/W2 (strict timing passes ONLY 0 and 512!)
            for bad_st in (4, 8, 16, 64, 128, 256, 1024, -1):
                cases.append((
                    f"bad_waveform_status_vn0_{bad_st}",
                    EventInputV3(
                        is_mc=False, run=run_id, dist_coll=0,
                        vn0_raw_charge=70.0, vn1_raw_charge=70.0, vn0_status=bad_st, vn1_status=0,
                        views=(_sr_track_view(has_cal=True, dt0=0.0, dt1=0.0), TrackViewV3(), TrackViewV3()),
                    ),
                ))
                cases.append((
                    f"bad_waveform_status_vn1_{bad_st}",
                    EventInputV3(
                        is_mc=False, run=run_id, dist_coll=0,
                        vn0_raw_charge=70.0, vn1_raw_charge=70.0, vn0_status=0, vn1_status=bad_st,
                        views=(_sr_track_view(has_cal=True, dt0=0.0, dt1=0.0), TrackViewV3(), TrackViewV3()),
                    ),
                ))

            # 5. E_max boundaries, decoupled r_max_all_mm fail-closed parity, sentinels, 0-track + high charge
            cases.append((
                "emax_exact_pz70",
                EventInputV3(
                    is_mc=False, run=run_id, dist_coll=0,
                    vn0_raw_charge=0.5, vn1_raw_charge=0.5, vn0_status=0, vn1_status=0,
                    views=(_sr_track_view(pz0=70.0, r_max=105.0, r_max_all=105.0, r_ift=130.0, r_vn=150.0, theta=55.0),
                           TrackViewV3(), TrackViewV3()),
                ),
            ))
            for lbl_all, bad_rmax_all in (("nan", NAN), ("sentinel_999999", 999999.0), ("inner_95", 95.0)):
                cases.append((
                    f"decoupled_rmax_s123_115_rmax_all_{lbl_all}",
                    EventInputV3(
                        is_mc=False, run=run_id, dist_coll=0,
                        vn0_raw_charge=0.5, vn1_raw_charge=0.5, vn0_status=0, vn1_status=0,
                        views=(
                            _sr_track_view(pz0=250.0, r_max=115.0, r_max_all=bad_rmax_all, r_ift=90.0, r_vn=95.0, theta=12.0),
                            TrackViewV3(),
                            TrackViewV3(),
                        ),
                    ),
                ))
            cases.append((
                "emax_nan_kinematics",
                EventInputV3(
                    is_mc=False, run=run_id, dist_coll=0,
                    vn0_raw_charge=0.5, vn1_raw_charge=0.5, vn0_status=0, vn1_status=0,
                    views=(_sr_track_view(pz0=NAN, r_max=NAN, r_max_all=NAN, r_ift=NAN, r_vn=NAN, theta=NAN),
                           TrackViewV3(), TrackViewV3()),
                ),
            ))
            cases.append((
                "emax_999999_sentinel",
                EventInputV3(
                    is_mc=False, run=run_id, dist_coll=0,
                    vn0_raw_charge=0.5, vn1_raw_charge=0.5, vn0_status=0, vn1_status=0,
                    views=(_sr_track_view(pz0=150.0, r_max=999999.0, r_max_all=999999.0, r_ift=999999.0, r_vn=999999.0),
                           TrackViewV3(), TrackViewV3()),
                ),
            ))
            cases.append((
                "zero_valid_tracks_quiet",
                EventInputV3(
                    is_mc=False, run=run_id, dist_coll=0,
                    vn0_raw_charge=0.5, vn1_raw_charge=0.5, vn0_status=0, vn1_status=0,
                    views=(TrackViewV3(), TrackViewV3(), TrackViewV3()),
                ),
            ))
            cases.append((
                "zero_valid_tracks_high_charge_70pC",
                EventInputV3(
                    is_mc=False, run=run_id, dist_coll=0,
                    vn0_raw_charge=70.0, vn1_raw_charge=70.0, vn0_status=0, vn1_status=0,
                    views=(TrackViewV3(), TrackViewV3(), TrackViewV3()),
                ),
            ))

            # 6. {4ST, Rot3ST, Orig3ST} UNION envelope + cross-view W1/W2 disagreement!
            out_v = _outside_emax_view(pz0=45.0, r_max=125.0, r_max_all=126.0)
            in_v = _sr_track_view(pz0=220.0, r_max=82.0, r_max_all=84.0)
            cases.append((
                "union_only_4st_in_emax",
                EventInputV3(
                    is_mc=False, run=run_id, dist_coll=0,
                    vn0_raw_charge=0.5, vn1_raw_charge=0.5, vn0_status=0, vn1_status=0,
                    views=(in_v, out_v, out_v),
                ),
            ))
            cases.append((
                "union_only_rot3st_in_emax",
                EventInputV3(
                    is_mc=False, run=run_id, dist_coll=0,
                    vn0_raw_charge=0.5, vn1_raw_charge=0.5, vn0_status=0, vn1_status=0,
                    views=(out_v, in_v, out_v),
                ),
            ))
            cases.append((
                "union_only_orig3st_in_emax",
                EventInputV3(
                    is_mc=False, run=run_id, dist_coll=0,
                    vn0_raw_charge=0.5, vn1_raw_charge=0.5, vn0_status=0, vn1_status=0,
                    views=(out_v, out_v, in_v),
                ),
            ))
            # Cross-view W1 disagreement: view0 prompt, view1 delayed -> MUST block!
            cases.append((
                "cross_view_w1_prompt_vs_delayed",
                EventInputV3(
                    is_mc=False, run=run_id, dist_coll=0,
                    vn0_raw_charge=68.0, vn1_raw_charge=70.0, vn0_status=0, vn1_status=0,
                    views=(
                        _sr_track_view(has_cal=True, dt0=0.0, dt1=0.1),
                        _sr_track_view(has_cal=True, dt0=0.0, dt1=3.2),
                        TrackViewV3(),
                    ),
                ),
            ))
            # Cross-view W1 vs W2 disagreement: view0 prompt W1, view1 early W2 -> MUST block!
            cases.append((
                "cross_view_w1_vs_w2_disagreement",
                EventInputV3(
                    is_mc=False, run=run_id, dist_coll=0,
                    vn0_raw_charge=68.0, vn1_raw_charge=70.0, vn0_status=0, vn1_status=0,
                    views=(
                        _sr_track_view(has_cal=True, dt0=0.0, dt1=0.0),
                        _sr_track_view(has_cal=True, dt0=-12.0, dt1=0.0),
                        TrackViewV3(),
                    ),
                ),
            ))

            # 7. W2 Neg-Mirror fail-closed: uncalibrated, NaN second-layer charge, or mixed early+delayed
            cases.append((
                "w2_uncalibrated_fail_closed",
                EventInputV3(
                    is_mc=False, run=run_id, dist_coll=0,
                    vn0_raw_charge=65.0, vn1_raw_charge=1.0, vn0_status=0, vn1_status=0,
                    views=(_sr_track_view(has_cal=False, raw_d0=-12.0, raw_d1=-12.0), TrackViewV3(), TrackViewV3()),
                ),
            ))
            cases.append((
                "w2_nan_vn1_charge_fail_closed",
                EventInputV3(
                    is_mc=False, run=run_id, dist_coll=0,
                    vn0_raw_charge=65.0, vn1_raw_charge=NAN, vn0_status=0, vn1_status=0,
                    views=(_sr_track_view(has_cal=True, dt0=-12.0, dt1=-0.2), TrackViewV3(), TrackViewV3()),
                ),
            ))
            cases.append((
                "w2_nan_vn0_charge_fail_closed",
                EventInputV3(
                    is_mc=False, run=run_id, dist_coll=0,
                    vn0_raw_charge=NAN, vn1_raw_charge=65.0, vn0_status=0, vn1_status=0,
                    views=(_sr_track_view(has_cal=True, dt0=-0.2, dt1=-12.0), TrackViewV3(), TrackViewV3()),
                ),
            ))
            cases.append((
                "w2_mixed_early_and_delayed_fail_closed",
                EventInputV3(
                    is_mc=False, run=run_id, dist_coll=0,
                    vn0_raw_charge=65.0, vn1_raw_charge=50.0, vn0_status=0, vn1_status=0,
                    views=(_sr_track_view(has_cal=True, dt0=-12.0, dt1=3.0), TrackViewV3(), TrackViewV3()),
                ),
            ))

            # 8. W3 VetoGm prompt inside E_max without W1/W2 (even with valid VetoGm timing) -> BLOCKED!
            cases.append((
                "w3_inside_emax_without_w12_blocked",
                EventInputV3(
                    is_mc=False, run=run_id, dist_coll=0,
                    vn0_raw_charge=0.5, vn1_raw_charge=0.5, vn0_status=0, vn1_status=0,
                    has_vetogm=True, gm0_raw_charge=80.0, gm1_raw_charge=85.0,
                    gm0_status=0, gm1_status=0, gm_timing_valid=True, gm0_dt_ns=0.2, gm1_dt_ns=-0.3,
                    views=(in_v, TrackViewV3(), TrackViewV3()),
                ),
            ))

            # 9. Bad BCID -3564/+3564/-9999 & adjacent BCID +/-1
            bad_dc_list = (-3564, 3564, -9999, -1, 1)
            for bad_dc in bad_dc_list:
                cases.append((
                    f"bad_or_adj_bcid_{bad_dc}",
                    EventInputV3(
                        is_mc=False, run=run_id, dist_coll=bad_dc,
                        vn0_raw_charge=70.0, vn1_raw_charge=70.0, vn0_status=0, vn1_status=0,
                        views=(_sr_track_view(has_cal=True, dt0=0.0, dt1=0.0), TrackViewV3(), TrackViewV3()),
                    ),
                ))

            ctr = BlindingAuditCountersV3()
            for name, ev in cases:
                dec = evaluate_and_audit_v3(ev, ctr)
                self.assertTrue(
                    dec.blinded,
                    f"BLINDING LEAK on run={run_id} case={name!r}: dec={dec}",
                )
                if name.startswith("decoupled_rmax_s123_115"):
                    self.assertFalse(dec.is_vr12_outer, f"VR12 fail-open on {name}")
                    self.assertTrue(dec.in_union_emax, f"E_max fail-open on {name}")
                    self.assertEqual(dec.cr_flags_mask & FLAG_IS_VR12_OUTER, 0)
            self.assertEqual(ctr.n_blocked_data_2526, len(cases))
            self.assertEqual(ctr.n_allowed_cr_data_2526, 0)
            self.assertEqual(ctr.blinding_leaked_data_2526, 0)
            self.assertEqual(ctr.n_bad_bcid_3564, 3)

    def test_exact_emax_boundaries_and_w3_vetogm_uncal_fail_closed(self) -> None:
        """Exact boundary values for pz0/r_max/r_ift/r_vn/theta + W3 uncalibrated fail-closed."""
        # Each pair: (inside_kwargs -> blinded=True, outside_kwargs -> blinded=False)
        boundary_pairs = [
            ("pz0", {"pz0": 70.0}, {"pz0": 69.9}),
            ("r_max", {"r_max": 105.0, "r_max_all": 105.0}, {"r_max": 105.1, "r_max_all": 105.1}),
            ("r_ift", {"r_ift": 130.0}, {"r_ift": 130.1}),
            ("r_vn", {"r_vn": 150.0}, {"r_vn": 150.1}),
            ("theta", {"theta": 55.0}, {"theta": 55.1}),
        ]
        for lbl, kw_in, kw_out in boundary_pairs:
            ev_in = EventInputV3(
                is_mc=False, run=19878, dist_coll=0,
                vn0_raw_charge=0.5, vn1_raw_charge=0.5, vn0_status=0, vn1_status=0,
                views=(_sr_track_view(**kw_in), TrackViewV3(), TrackViewV3()),
            )
            ev_out = EventInputV3(
                is_mc=False, run=19878, dist_coll=0,
                vn0_raw_charge=0.5, vn1_raw_charge=0.5, vn0_status=0, vn1_status=0,
                views=(_sr_track_view(**kw_out), TrackViewV3(), TrackViewV3()),
            )
            d_in = evaluate_noredq_blinding_v3(ev_in)
            d_out = evaluate_noredq_blinding_v3(ev_out)
            self.assertTrue(d_in.blinded, f"Boundary {lbl} INSIDE must be blinded")
            self.assertTrue(d_in.in_union_emax)
            self.assertFalse(d_out.blinded, f"Boundary {lbl} OUTSIDE must be allowed")
            self.assertFalse(d_out.in_union_emax)

        # W3 VetoGm prompt: strictly requires gm_timing_valid && |gm_dt| <= 4.5 ns!
        v_out = _outside_emax_view(pz0=45.0, r_max=120.0, r_max_all=121.0)
        d_w3_uncal = evaluate_noredq_blinding_v3(EventInputV3(
            is_mc=False, run=19878, dist_coll=0,
            vn0_raw_charge=0.5, vn1_raw_charge=0.5, vn0_status=0, vn1_status=0,
            has_vetogm=True, gm0_raw_charge=80.0, gm1_raw_charge=80.0,
            gm0_status=0, gm1_status=0, gm_timing_valid=False, gm0_dt_ns=0.0, gm1_dt_ns=0.0,
            views=(v_out, TrackViewV3(), TrackViewV3()),
        ))
        self.assertFalse(d_w3_uncal.is_w3_vetogm_prompt)
        self.assertEqual(d_w3_uncal.cr_flags_mask & FLAG_IS_W3_VETOGM_PROMPT, 0)

        d_w3_late = evaluate_noredq_blinding_v3(EventInputV3(
            is_mc=False, run=19878, dist_coll=0,
            vn0_raw_charge=0.5, vn1_raw_charge=0.5, vn0_status=0, vn1_status=0,
            has_vetogm=True, gm0_raw_charge=80.0, gm1_raw_charge=80.0,
            gm0_status=0, gm1_status=0, gm_timing_valid=True, gm0_dt_ns=0.0, gm1_dt_ns=4.6,
            views=(v_out, TrackViewV3(), TrackViewV3()),
        ))
        self.assertFalse(d_w3_late.is_w3_vetogm_prompt)

        d_w3_ok = evaluate_noredq_blinding_v3(EventInputV3(
            is_mc=False, run=19878, dist_coll=0,
            vn0_raw_charge=0.5, vn1_raw_charge=0.5, vn0_status=0, vn1_status=0,
            has_vetogm=True, gm0_raw_charge=80.0, gm1_raw_charge=80.0,
            gm0_status=0, gm1_status=512, gm_timing_valid=True, gm0_dt_ns=-1.2, gm1_dt_ns=2.0,
            views=(v_out, TrackViewV3(), TrackViewV3()),
        ))
        self.assertFalse(d_w3_ok.blinded)
        self.assertTrue(d_w3_ok.is_w3_vetogm_prompt)
        self.assertNotEqual(d_w3_ok.cr_flags_mask & FLAG_IS_W3_VETOGM_PROMPT, 0)

    def test_dead_vetonu_hv_runs_blocked(self) -> None:
        for dead_run in (20667, 20668, 20675, 20677):
            ev = EventInputV3(
                is_mc=False, run=dead_run, dist_coll=0,
                vn0_raw_charge=70.0, vn1_raw_charge=70.0, vn0_status=0, vn1_status=0,
                views=(_sr_track_view(has_cal=True, dt0=0.0, dt1=0.0), TrackViewV3(), TrackViewV3()),
            )
            dec = evaluate_noredq_blinding_v3(ev)
            self.assertTrue(dec.blinded, f"Dead VetoNu HV run {dead_run} must be blinded!")
            self.assertFalse(dec.is_w1_prompt2h)
            self.assertFalse(dec.is_w2_negmirror)

    def test_verified_nonblind_crs_allowed_on_2526(self) -> None:
        for run_id in (19878, 22132):
            # W1 Prompt 2H (calibrated)
            d_w1_cal = evaluate_noredq_blinding_v3(EventInputV3(
                is_mc=False, run=run_id, dist_coll=0,
                vn0_raw_charge=62.0, vn1_raw_charge=64.0, vn0_status=0, vn1_status=512,
                views=(_sr_track_view(has_cal=True, dt0=0.2, dt1=-0.3), TrackViewV3(), TrackViewV3()),
            ))
            self.assertFalse(d_w1_cal.blinded)
            self.assertTrue(d_w1_cal.is_w1_prompt2h)
            self.assertNotEqual(d_w1_cal.cr_flags_mask & FLAG_IS_W1_PROMPT2H, 0)

            # W1 Prompt 2H (uncalibrated >= 40 pC, raw delay in [-2.5, +0.5] ns)
            d_w1_uncal = evaluate_noredq_blinding_v3(EventInputV3(
                is_mc=False, run=run_id, dist_coll=0,
                vn0_raw_charge=55.0, vn1_raw_charge=58.0, vn0_status=0, vn1_status=0,
                views=(_sr_track_view(has_cal=False, raw_d0=-0.4, raw_d1=0.2), TrackViewV3(), TrackViewV3()),
            ))
            self.assertFalse(d_w1_uncal.blinded)
            self.assertTrue(d_w1_uncal.is_w1_prompt2h)
            self.assertNotEqual(d_w1_uncal.cr_flags_mask & FLAG_IS_W1_PROMPT2H, 0)

            # W2 Neg-Mirror (calibrated, both charges finite)
            d_w2 = evaluate_noredq_blinding_v3(EventInputV3(
                is_mc=False, run=run_id, dist_coll=0,
                vn0_raw_charge=60.0, vn1_raw_charge=5.0, vn0_status=0, vn1_status=0,
                views=(_sr_track_view(has_cal=True, dt0=-25.0, dt1=-0.5), TrackViewV3(), TrackViewV3()),
            ))
            self.assertFalse(d_w2.blinded)
            self.assertTrue(d_w2.is_w2_negmirror)
            self.assertNotEqual(d_w2.cr_flags_mask & FLAG_IS_W2_NEGMIRROR, 0)

            # CR-LowPz (< 70 GeV across ALL views)
            v_lo = _sr_track_view(pz0=42.0, r_max=60.0, r_max_all=62.0, has_cal=False)
            d_lo = evaluate_noredq_blinding_v3(EventInputV3(
                is_mc=False, run=run_id, dist_coll=0,
                vn0_raw_charge=0.5, vn1_raw_charge=0.5, vn0_status=0, vn1_status=0,
                views=(v_lo, v_lo, TrackViewV3()),
            ))
            self.assertFalse(d_lo.blinded)
            self.assertTrue(d_lo.is_cr_lowpz_lt70)
            self.assertFalse(d_lo.in_union_emax)
            self.assertNotEqual(d_lo.cr_flags_mask & FLAG_IS_CR_LOWPZ_LT70, 0)

            # VR1/VR2 outer (> 105 mm on BOTH r_max_s123 & r_max_all across ALL views)
            v_vr = _sr_track_view(pz0=250.0, r_max=118.0, r_max_all=121.0, has_cal=False)
            d_vr = evaluate_noredq_blinding_v3(EventInputV3(
                is_mc=False, run=run_id, dist_coll=0,
                vn0_raw_charge=0.5, vn1_raw_charge=0.5, vn0_status=0, vn1_status=0,
                views=(v_vr, v_vr, TrackViewV3()),
            ))
            self.assertFalse(d_vr.blinded)
            self.assertTrue(d_vr.is_vr12_outer)
            self.assertFalse(d_vr.in_union_emax)
            self.assertNotEqual(d_vr.cr_flags_mask & FLAG_IS_VR12_OUTER, 0)

            # Valid Non-Colliding BCID (1 < |dist_coll| < 3564)
            d_nc = evaluate_noredq_blinding_v3(EventInputV3(
                is_mc=False, run=run_id, dist_coll=12,
                vn0_raw_charge=0.5, vn1_raw_charge=0.5, vn0_status=0, vn1_status=0,
                views=(_sr_track_view(), TrackViewV3(), TrackViewV3()),
            ))
            self.assertFalse(d_nc.blinded)
            self.assertTrue(d_nc.is_noncoll_valid)
            self.assertNotEqual(d_nc.cr_flags_mask & FLAG_IS_NONCOLL_VALID, 0)

    def test_verify_stored_row_safe_catches_all_breach_modes(self) -> None:
        ctr = BlindingAuditCountersV3()
        # 1. Breach: colliding + in E_max without W1/W2 on run 22132
        self.assertFalse(verify_stored_row_safe_v3(False, 22132, FLAG_IS_COLL | FLAG_IN_UNION_EMAX, None, ctr))
        # 2. Safe: colliding + in E_max WITH W1 or WITH W2
        self.assertTrue(verify_stored_row_safe_v3(False, 22132, FLAG_IS_COLL | FLAG_IN_UNION_EMAX | FLAG_IS_W1_PROMPT2H, None, ctr))
        self.assertTrue(verify_stored_row_safe_v3(False, 22132, FLAG_IS_COLL | FLAG_IN_UNION_EMAX | FLAG_IS_W2_NEGMIRROR, None, ctr))
        # 3. Safe: non-colliding valid
        self.assertTrue(verify_stored_row_safe_v3(False, 19878, FLAG_IS_NONCOLL_VALID | FLAG_IN_UNION_EMAX, None, ctr))
        # Also verify run <= 0 + dist_coll == -3564 sets bad_bcid_3564 & FLAG_IN_UNION_EMAX | FLAG_BAD_BCID_3564
        dec_r0_bcid = evaluate_noredq_blinding_v3(EventInputV3(is_mc=False, run=0, dist_coll=-3564))
        self.assertTrue(dec_r0_bcid.blinded and dec_r0_bcid.bad_bcid_3564)
        self.assertEqual(dec_r0_bcid.cr_flags_mask, FLAG_IN_UNION_EMAX | FLAG_BAD_BCID_3564)
        # 4. Breach: BAD_BCID_3564
        self.assertFalse(verify_stored_row_safe_v3(False, 19878, FLAG_BAD_BCID_3564, None, ctr))
        # 5. Breach: run <= 0 on Data
        self.assertFalse(verify_stored_row_safe_v3(False, 0, FLAG_IS_COLL | FLAG_IS_W1_PROMPT2H, None, ctr))
        # 6. Breach: FLAG_IS_MC bit set on real Data row
        self.assertFalse(verify_stored_row_safe_v3(False, 19878, FLAG_IS_MC | FLAG_IS_COLL | FLAG_IS_W1_PROMPT2H, None, ctr))
        # 7. Breach: contradictory is_coll == is_noncoll (both True OR both False)
        self.assertFalse(verify_stored_row_safe_v3(False, 19878, FLAG_IS_COLL | FLAG_IS_NONCOLL_VALID | FLAG_IS_W1_PROMPT2H, None, ctr))
        self.assertFalse(verify_stored_row_safe_v3(False, 19878, FLAG_IS_W1_PROMPT2H, None, ctr))
        # 8. Breach: dead VetoNu HV (via flag OR run number 20667) with W1/W2 claimed
        self.assertFalse(verify_stored_row_safe_v3(False, 19878, FLAG_IS_COLL | FLAG_DEAD_VN_HV | FLAG_IS_W1_PROMPT2H, None, ctr))
        self.assertFalse(verify_stored_row_safe_v3(False, 20667, FLAG_IS_COLL | FLAG_IS_W2_NEGMIRROR, None, ctr))
        # 9. Breach: decision.blinded == True even if flags look benign
        dec_blind = evaluate_noredq_blinding_v3(EventInputV3(is_mc=False, run=19878, dist_coll=0))
        self.assertTrue(dec_blind.blinded)
        self.assertFalse(verify_stored_row_safe_v3(False, 19878, FLAG_IS_COLL | FLAG_IS_W1_PROMPT2H, dec_blind, ctr))
        self.assertEqual(ctr.blinding_leaked_data_2526, 9)


class TestGateA1ZeroReducedChargeLock(unittest.TestCase):
    """Gate A1: Static AST + identifier + folded-string scan (Py & C++) + runtime schema lock."""

    def test_production_python_and_cpp_contain_zero_forbidden_tokens(self) -> None:
        forbidden_tokens = (
            "reduced_" + "charge",
            "q0_" + "red",
            "q1_" + "red",
            "vn0_" + "red_q",
            "vn1_" + "red_q",
            "Aux" + "ReducedChargeLoader",
            "cuts_" + "timing",
        )
        py_files = (
            SCRIPTS_DIR / "s231_athena_dual_reco.py",
            SCRIPTS_DIR / "s231_worker_compact_shard.py",
            SCRIPTS_DIR / "submit_s231_condor.py",
        )
        cpp_files = (
            FRAMEWORK_DIR / "include" / "S231NoRedQBlindingGuard.h",
            FRAMEWORK_DIR / "s231_data_unbiased_locator.cxx",
            FRAMEWORK_DIR / "s231_fast_soa_builder.cxx",
            FRAMEWORK_DIR / "s231_xaod_target_indexer.cxx",
        )

        # 1. Python files: raw source scan + deep AST walk (identifiers, attrs, defs, args, folded strings)
        for fp in py_files:
            self.assertTrue(fp.is_file(), f"Missing production Python file: {fp}")
            src = fp.read_text(encoding="utf-8")
            low = src.lower()
            for tok in forbidden_tokens:
                self.assertNotIn(tok.lower(), low, f"Gate A1 VIOLATION (source): found {tok!r} in {fp.name}")

            tree = ast.parse(src, filename=str(fp))
            # Collect AST node ids belonging strictly to the _FORBIDDEN_OUT_SUBSTRINGS guard tuple
            exempt_str_nodes: set[int] = set()
            if fp.name == "s231_worker_compact_shard.py":
                for top_node in tree.body:
                    if (
                        isinstance(top_node, ast.AnnAssign)
                        and isinstance(top_node.target, ast.Name)
                        and top_node.target.id == "_FORBIDDEN_OUT_SUBSTRINGS"
                        and top_node.value is not None
                    ):
                        for sub in ast.walk(top_node.value):
                            exempt_str_nodes.add(id(sub))

            ident_atoms: list[str] = []
            str_atoms: list[str] = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    ident_atoms.append(node.id)
                elif isinstance(node, ast.Attribute):
                    ident_atoms.append(node.attr)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    ident_atoms.append(node.name)
                elif isinstance(node, ast.arg):
                    ident_atoms.append(node.arg)
                elif isinstance(node, ast.alias):
                    ident_atoms.append(node.name)
                    if node.asname:
                        ident_atoms.append(node.asname)
                elif isinstance(node, ast.keyword) and node.arg:
                    ident_atoms.append(node.arg)
                if id(node) not in exempt_str_nodes:
                    folded = _fold_string_expr(node)
                    if folded:
                        str_atoms.append(folded)

            for atom in ident_atoms + str_atoms:
                alow = atom.lower()
                for tok in forbidden_tokens:
                    self.assertNotIn(
                        tok.lower(),
                        alow,
                        f"Gate A1 VIOLATION (AST/folded string): {atom!r} matches {tok!r} in {fp.name}",
                    )

        # 2. C++ files: raw source scan across all 3 Module-0 files
        for fp in cpp_files:
            self.assertTrue(fp.is_file(), f"Missing C++ file for Gate A1 scan: {fp}")
            low = fp.read_text(encoding="utf-8").lower()
            for tok in forbidden_tokens:
                self.assertNotIn(tok.lower(), low, f"Gate A1 VIOLATION (C++ source): found {tok!r} in {fp.name}")

    def test_runtime_schema_lock_rejects_all_forbidden_branches(self) -> None:
        assert_zero_forbidden_branches(["uid64", "pmt_q_raw", "ps0_q_eff", "t4_pz0"])
        forbidden_branches = (
            "VetoNu0_" + "reduced_" + "charge",
            "VetoNu1_" + "reduced_" + "charge",
            "VetoNu_total_" + "reduced_" + "charge",
            "q0_" + "red",
            "q1_" + "red",
            "vn0_" + "red_q",
            "vn1_" + "red_q",
        )
        for bad_br in forbidden_branches:
            with self.assertRaises(RuntimeError, msg=f"Runtime schema lock failed to reject {bad_br!r}"):
                assert_zero_forbidden_branches(["uid64", bad_br])


class TestPhysicsUnitsBitDecodeCalibAndUid64(unittest.TestCase):
    """Gate B2: FLUKA uid64 uniqueness, Track_hitSet decode, MeV->GeV, p0013, raw delays, calib, truth."""

    def test_fluka_duplicate_event_id_uid64_collision_free_and_16bit_clamp(self) -> None:
        uids = set()
        for fseq in range(20):
            for eidx in range(500):
                uids.add(compute_uid64(dataset_id=212, file_seq=fseq, entry_idx=eidx))
        self.assertEqual(len(uids), 10000)
        fold0 = sum(1 for u in uids if (u & 1) == 0)
        self.assertEqual(fold0, 5000)
        # 16-bit dataset_id boundary check matching Schema 23101 UShort_t branch
        self.assertGreater(compute_uid64(dataset_id=(1 << 16) - 1, file_seq=0, entry_idx=0), 0)
        with self.assertRaises(ValueError):
            compute_uid64(dataset_id=(1 << 16), file_seq=0, entry_idx=0)
        with self.assertRaises(ValueError):
            compute_uid64(dataset_id=-1, file_seq=0, entry_idx=0)

    def test_track_hitset_st0_decode_and_3station_realignment(self) -> None:
        nh, np0, pmask = decode_hitset_st0(0xFC0000 | K_ST1_MASK | K_ST2_MASK | K_ST3_MASK)
        self.assertEqual((nh, np0, pmask), (6, 3, 0b111))
        hs_partial = (1 << 23) | (1 << 22) | (1 << 19) | K_ST1_MASK | K_ST2_MASK | K_ST3_MASK
        nh, np0, pmask = decode_hitset_st0(hs_partial)
        self.assertEqual((nh, np0, pmask), (3, 2, 0b101))
        nh, np0, pmask = decode_hitset_st0(K_ST1_MASK | K_ST2_MASK | K_ST3_MASK)
        self.assertEqual((nh, np0, pmask), (0, 0, 0))

        h_2st = (1 << 23) | K_ST1_MASK | K_ST2_MASK
        al_hs, al_nm = realign_hitset_for_3station_tracks([h_2st, hs_partial], [12, 21], n_long_tracks=1)
        self.assertEqual(al_hs, [hs_partial])
        self.assertEqual(al_nm, [21])

    def test_mev_to_gev_sentinels_p0013_repair_and_period_mapping(self) -> None:
        self.assertAlmostEqual(mev_to_gev(500000.0), 500.0, places=9)
        self.assertTrue(math.isnan(mev_to_gev(NAN)))
        self.assertTrue(math.isnan(sanitize_coord(999999.0)))
        self.assertTrue(math.isnan(sanitize_coord(-999999.0)))
        self.assertAlmostEqual(sanitize_coord(-3112.0), -3112.0, places=6)

        # Broken p0013 range [19413..20142] strictly excludes 19337..19412, 19878, 20012, and >=20143
        self.assertFalse(is_broken_ps_p0013_run(19336))
        self.assertFalse(is_broken_ps_p0013_run(19337))
        self.assertFalse(is_broken_ps_p0013_run(19412))
        self.assertTrue(is_broken_ps_p0013_run(19413))
        self.assertTrue(is_broken_ps_p0013_run(20100))
        self.assertTrue(is_broken_ps_p0013_run(20142))
        self.assertFalse(is_broken_ps_p0013_run(20143))
        self.assertFalse(is_broken_ps_p0013_run(19878))
        self.assertFalse(is_broken_ps_p0013_run(20012))
        self.assertFalse(is_broken_ps_p0013_run(20678))
        self.assertEqual(infer_period_and_era(19878, False), (6, 3))
        self.assertEqual(infer_period_and_era(20012, False), (6, 3))
        self.assertEqual(infer_period_and_era(19336, False), (6, 3))
        self.assertEqual(infer_period_and_era(19500, False), (5, 3))
        self.assertEqual(infer_period_and_era(21499, False), (6, 3))
        self.assertEqual(infer_period_and_era(21500, False), (7, 3))

        # p0013 repair applies ONLY when q_fit <= 0 or NaN, preserving positive q_fit!
        self.assertAlmostEqual(compute_effective_preshower_charge(True, 0.0, 10.0), 9.28, places=6)
        self.assertAlmostEqual(compute_effective_preshower_charge(True, NAN, 10.0), 9.28, places=6)
        self.assertAlmostEqual(compute_effective_preshower_charge(True, 12.5, 10.0), 12.5, places=6)
        self.assertAlmostEqual(compute_effective_preshower_charge(False, 5.5, 10.0), 5.5, places=6)

    def test_conservative_raw_delays_period_aware_and_pair_both_requirement(self) -> None:
        st_ok = [0] * 16
        # 1. 2025/p0014 run 19878 (V2-VN=33.166, PS-VN=13.330):
        loc = [NAN] * 16
        loc[0], loc[1] = 100.0, 100.2
        # Only V20 finite (V21 NaN) and no PS -> MUST return (NaN, NaN)
        loc[4] = 133.166
        d0, d1 = compute_conservative_raw_delays(st_ok, loc, run=19878)
        self.assertTrue(math.isnan(d0) and math.isnan(d1))
        # Both PS0 & PS1 finite (giving +1.5 ns delay) -> uses PS pair when V2 incomplete
        loc[10], loc[11] = 111.830, 111.830  # exp_lt = 111.830 - 13.330 = 98.5 -> d0 = +1.5, d1 = +1.7
        d0, d1 = compute_conservative_raw_delays(st_ok, loc, run=19878)
        self.assertAlmostEqual(d0, 1.5, places=5)
        self.assertAlmostEqual(d1, 1.7, places=5)
        # Distinct V2 time (giving +0.0 ns) -> proves V2 pair is preferred over PS pair!
        loc[4], loc[5] = 133.166, 133.166
        d0, d1 = compute_conservative_raw_delays(st_ok, loc, run=19878)
        self.assertAlmostEqual(d0, 0.0, places=5)
        self.assertAlmostEqual(d1, 0.2, places=5)

        # 2. Broken p0013 run 19500 DISABLES PS fallback completely (returns NaN when V2 absent!)
        loc_p13 = [NAN] * 16
        loc_p13[0], loc_p13[1] = 100.0, 100.2
        loc_p13[10], loc_p13[11] = 113.330, 113.330
        d0_p13, d1_p13 = compute_conservative_raw_delays(st_ok, loc_p13, run=19500)
        self.assertTrue(math.isnan(d0_p13) and math.isnan(d1_p13))

        # 3. 2024 CaloNu run 16500 (V2-VN=35.783, PS-VN=53.512) & non-CaloNu run 15000 (33.165, 53.625)
        loc_cn = [NAN] * 16
        loc_cn[0], loc_cn[1] = 100.0, 100.0
        loc_cn[4], loc_cn[5] = 135.783, 135.783
        d0_cn, _ = compute_conservative_raw_delays(st_ok, loc_cn, run=16500)
        self.assertAlmostEqual(d0_cn, 0.0, places=5)
        loc_pre = [NAN] * 16
        loc_pre[0], loc_pre[1] = 100.0, 100.0
        loc_pre[10], loc_pre[11] = 153.625, 153.625
        d0_pre, _ = compute_conservative_raw_delays(st_ok, loc_pre, run=15000)
        self.assertAlmostEqual(d0_pre, 0.0, places=5)

        # 4. VetoGm localtime fallback (-49.13 / -51.26 s0, -16 ns Dig-2 shift for s512)
        loc_gm = [NAN] * 16
        loc_gm[6] = 200.0
        g0, g1 = compute_vetogm_raw_delays(st_ok, loc_gm, [0, 512], [200.0 - 49.13, 200.0 - 51.26 - 16.0])
        self.assertAlmostEqual(g0, 0.0, places=5)
        self.assertAlmostEqual(g1, 0.0, places=5)

    def _build_synth_calib_dir(self, td: str) -> Path:
        cdir = Path(td)
        ch_names = [
            "VetoNu0", "VetoNu1", "Veto10", "Veto11", "Veto20", "Veto21",
            "Timing01", "Timing23", "Preshower0", "Preshower1", "Preshower2", "Preshower3",
        ]
        ro = {
            "runs": {
                "19878": {
                    "period": "2025",
                    "channels": {cn: {"t_ref_bcid": 0.0, "t_trig_rel_ref": 0.0} for cn in ch_names},
                }
            }
        }
        tm = {
            "grid_n": 2,
            "grid_min_mm": -150.0,
            "grid_max_mm": 150.0,
            "periods": {
                "2025": {
                    "timing_pair_calib": {
                        "Timing01": {
                            "valid": True,
                            "dt_ref_ns": 1.6,
                            "slope_lr_ns_per_mm": 0.014,
                            "max_abs_resid_ns": 3.5,
                            "enable_single_pmt_rescue": True,
                        },
                        "Timing23": {
                            "valid": True,
                            "dt_ref_ns": 0.2,
                            "slope_lr_ns_per_mm": 0.015,
                            "max_abs_resid_ns": 3.5,
                            "enable_single_pmt_rescue": True,
                        },
                    },
                    "covariance_model": {
                        "rho_same_plate": 0.18,
                        "rho_same_station": 0.14,
                        "sigma_shared_board_ns": 0.04,
                        "sigma_track_extrap_ns": 0.03,
                        "track_corr_length_m": 2.0,
                        "sigma_global_common_ns": 0.0,
                    },
                    "channels": {
                        cn: {
                            "t_bar": [0.0] * 4,
                            "sigma_2d": [0.30] * 4,
                            "has_power_law": [False] * 4,
                            "time_walk_q": [0.0, 200.0],
                            "time_walk_dt": [0.0, 0.0],
                        }
                        for cn in ch_names
                    },
                }
            },
        }
        (cdir / "ref_offsets_run3.json").write_text(json.dumps(ro), encoding="utf-8")
        (cdir / "tof_maps_run3.json").write_text(json.dumps(tm), encoding="utf-8")
        return cdir

    def test_worker_timing_calibrator_wrap_beamcore_rescue_gls_and_trim(self) -> None:
        """Unit test WorkerTimingCalibrator: fail-closed init, circular wrap, y_trig core, WaveOverflow rescue, GLS & 3.5sigma LOO trim."""
        with self.assertRaises(FileNotFoundError):
            WorkerTimingCalibrator(Path("/nonexistent/s231_calib_dir_xyz"))

        with tempfile.TemporaryDirectory() as td:
            cal = WorkerTimingCalibrator(self._build_synth_calib_dir(td))
            self.assertTrue(cal.has_run(19878))

            # 1. Non-vacuous circular LHC wraparound + beam-core y_trig=0.0 Timing01/Timing23 charge selection + W2 Neg-Mirror!
            #    Disable ALL other downstream stations (st=-1 except VetoNu0/1 and Timing0..3), put strictly higher charge
            #    on Timing01 (80+80=160 pC) than Timing23 (50+50=100 pC), wrap Timing01 across LHC_CLOCK_PERIOD_NS at 0.0 ns
            #    (b0=LHC-0.80, b1=+0.80 -> circular midpoint=0.0 ns; non-circular avg would err by ~12.48 ns!), and place
            #    Timing23 at distinct +2.0 ns (b8=1.90, b9=2.10, trig=2.0) so Timing01 MUST be the sole selected downstream ref!
            st = [-1] * 16
            st[0], st[1] = 0, 0
            st[6], st[7], st[8], st[9] = 0, 0, 0, 0
            bcid = [0.0] * 16
            trig = [0.0] * 16
            qraw = [65.0] * 16
            bcid[6] = LHC_CLOCK_PERIOD_NS - 0.80
            bcid[7] = 0.80
            qraw[6], qraw[7] = 80.0, 80.0  # Timing01 sum=160 pC -> selected over Timing23 (100 pC) at y_trig=0!
            bcid[8], bcid[9] = 1.90, 2.10
            trig[8], trig[9] = 2.0, 2.0
            qraw[8], qraw[9] = 50.0, 50.0
            # Shift VetoNu0 early by -12.0 ns (W2 Neg-Mirror), keep VetoNu1 at 15 pC (> 10 pC sub-MIP floor)
            bcid[0], trig[0] = -12.0, -12.0
            qraw[1] = 15.0
            plane_xy = [(0.0, 0.0)] * 6  # y_trig = 0.0 in [-5, +5] beam core!
            has_cal, valid_down, v0, dt0, v1, dt1 = cal.calibrate_view(19878, st, bcid, trig, qraw, plane_xy)
            self.assertTrue(has_cal and valid_down and v0 and v1)
            self.assertAlmostEqual(dt0, -12.0, places=3)
            self.assertAlmostEqual(dt1, 0.0, places=3)
            dec = evaluate_noredq_blinding_v3(EventInputV3(
                is_mc=False, run=19878, dist_coll=0,
                vn0_raw_charge=qraw[0], vn1_raw_charge=qraw[1], vn0_status=0, vn1_status=0,
                views=(
                    _sr_track_view(
                        has_cal=has_cal, valid_down=valid_down,
                        valid_cal0=v0, dt0=dt0, valid_cal1=v1, dt1=dt1,
                    ),
                    TrackViewV3(),
                    TrackViewV3(),
                ),
            ))
            self.assertFalse(dec.blinded)
            self.assertTrue(dec.is_w2_negmirror)

            # 2. Single-PMT WaveOverflow rescue on Timing01 (slot 6 good, slot 7 WaveOverflow=4) vs non-overflow rejection!
            st_ovf = [-1] * 16
            st_ovf[0], st_ovf[1] = 0, 0
            st_ovf[6], st_ovf[7] = 0, WAVE_BIT_OVERFLOW
            bcid_ovf = [0.0] * 16
            trig_ovf = [0.0] * 16
            # With dt_ref=1.6 at x=0, half_shift=+0.8 -> bg=-0.8 shifts to 0.0 ns!
            bcid_ovf[6] = LHC_CLOCK_PERIOD_NS - 0.8
            trig_ovf[6] = -0.8
            q_ovf = [65.0] * 16
            q_ovf[6] = 25.0  # 2 * 25 = 50 > 35 pC MIP threshold after rescue!
            _, dn_ovf, _, dt0_ovf, _, _ = cal.calibrate_view(19878, st_ovf, bcid_ovf, trig_ovf, q_ovf, plane_xy)
            self.assertTrue(dn_ovf)
            self.assertAlmostEqual(dt0_ovf, 0.0, places=3)

            # Non-overflow bad status (BaselineFailed = 8) on slot 7 MUST NOT rescue!
            st_bad = list(st_ovf)
            st_bad[7] = 8
            _, dn_bad, _, _, _, _ = cal.calibrate_view(19878, st_bad, bcid_ovf, trig_ovf, q_ovf, plane_xy)
            self.assertFalse(dn_bad)

            # 3. Exact 3.5-sigma GLS LOO outlier trimming + post-trim GLS refit!
            st_tr = [0] * 16
            bcid_tr = [0.0] * 16
            trig_tr = [0.0] * 16
            q_tr = [70.0] * 16
            bcid_tr[6], bcid_tr[7] = -0.8, 0.8
            bcid_tr[8], bcid_tr[9] = -0.1, 0.1
            # Inject a +5.0 ns outlier on Veto10 (slot 2); all other downstream stations sit at 0.0 ns
            bcid_tr[2], trig_tr[2] = 5.0, 5.0
            _, dn_tr, _, dt0_tr, _, _ = cal.calibrate_view(19878, st_tr, bcid_tr, trig_tr, q_tr, plane_xy)
            self.assertTrue(dn_tr)
            # If Veto10 (+5.0 ns) was trimmed and GLS refit cleanly, dt0 = 0.0 - t0_dn must be ~0.0 ns (NOT ~-0.6 ns!)
            self.assertAlmostEqual(dt0_tr, 0.0, places=3)

    def test_genie_truth_2comp_split_z_boundary_class4_and_bin30_35(self) -> None:
        # Fiducial nu_mu CC at E = 1500 GeV (>1 TeV -> bin30 ie=3, bin35 ie=3 for nu_mu vs ie=4 for nubar_mu)
        t_numu = classify_truth_particles(
            run=200082,
            pdgs=[14, 13],
            pxs_mev=[0.0, 100.0], pys_mev=[0.0, 100.0], pzs_mev=[1.5e6, 1.0e6], ms_mev=[0.0, 105.66],
            prod_xs=[0.0, 10.0], prod_ys=[0.0, -20.0], prod_zs=[-480000.0, -2500.0],
            dec_xs=[10.0, 999999.0], dec_ys=[-20.0, 999999.0], dec_zs=[-2500.0, 999999.0],
        )
        self.assertEqual(t_numu["genie_class_2comp"], 1)
        self.assertGreaterEqual(t_numu["truth_bin30"], 0)
        self.assertEqual(t_numu["truth_bin30"] % 6, 3)
        self.assertEqual(t_numu["truth_bin35"] % 7, 3)

        # nubar_mu CC at E = 1500 GeV -> bin30 ie=3 (merged), bin35 ie=4 (3+)
        t_nubar = classify_truth_particles(
            run=200082,
            pdgs=[-14, -13],
            pxs_mev=[0.0, 100.0], pys_mev=[0.0, 100.0], pzs_mev=[1.5e6, 1.0e6], ms_mev=[0.0, 105.66],
            prod_xs=[0.0, 10.0], prod_ys=[0.0, -20.0], prod_zs=[-480000.0, -2500.0],
            dec_xs=[10.0, 999999.0], dec_ys=[-20.0, 999999.0], dec_zs=[-2500.0, 999999.0],
        )
        self.assertEqual(t_nubar["genie_class_2comp"], 1)
        self.assertEqual(t_nubar["truth_bin30"] % 6, 3)
        self.assertEqual(t_nubar["truth_bin35"] % 7, 4)

        # Exact z = -1920.0 mm boundary -> class 2 (RadialW, z <= -1920.0)
        t_z_edge = classify_truth_particles(
            run=200082,
            pdgs=[14, 13],
            pxs_mev=[0.0, 0.0], pys_mev=[0.0, 0.0], pzs_mev=[5.0e5, 3.0e5], ms_mev=[0.0, 105.66],
            prod_xs=[0.0, 115.0], prod_ys=[0.0, 0.0], prod_zs=[-480000.0, -1920.0],
            dec_xs=[115.0, 999999.0], dec_ys=[0.0, 999999.0], dec_zs=[-1920.0, 999999.0],
        )
        self.assertEqual(t_z_edge["genie_class_2comp"], 2)

        # Downstream Pb/Mag just past boundary (z = -1919.9 > -1920.0) -> class 3
        t_pb = classify_truth_particles(
            run=200082,
            pdgs=[14, 13],
            pxs_mev=[0.0, 0.0], pys_mev=[0.0, 0.0], pzs_mev=[5.0e5, 3.0e5], ms_mev=[0.0, 105.66],
            prod_xs=[0.0, 115.0], prod_ys=[0.0, 0.0], prod_zs=[-480000.0, -1919.9],
            dec_xs=[115.0, 999999.0], dec_ys=[0.0, 999999.0], dec_zs=[-1919.9, 999999.0],
        )
        self.assertEqual(t_pb["genie_class_2comp"], 3)

        # Class 4 (B_nu_ot): nu_e CC and nu_mu NC
        t_nue = classify_truth_particles(
            run=200082,
            pdgs=[12, 11],
            pxs_mev=[0.0, 0.0], pys_mev=[0.0, 0.0], pzs_mev=[5.0e5, 3.0e5], ms_mev=[0.0, 0.511],
            prod_xs=[0.0, 10.0], prod_ys=[0.0, 0.0], prod_zs=[-480000.0, -2500.0],
            dec_xs=[10.0, 999999.0], dec_ys=[0.0, 999999.0], dec_zs=[-2500.0, 999999.0],
        )
        self.assertEqual(t_nue["genie_class_2comp"], 4)
        t_nc = classify_truth_particles(
            run=200082,
            pdgs=[14, 14],
            pxs_mev=[0.0, 0.0], pys_mev=[0.0, 0.0], pzs_mev=[5.0e5, 3.0e5], ms_mev=[0.0, 0.0],
            prod_xs=[0.0, 10.0], prod_ys=[0.0, 0.0], prod_zs=[-480000.0, -2500.0],
            dec_xs=[10.0, 999999.0], dec_ys=[0.0, 999999.0], dec_zs=[-2500.0, 999999.0],
        )
        self.assertEqual(t_nc["genie_class_2comp"], 4)


class TestCondorSplitScheddAndXaodResolver(unittest.TestCase):
    """Gate B4: Separate submitter invocation locks, live Tier-1 schedd check, PHYS->xAOD resolver."""

    def test_cross_split_locks_positive_and_fail_closed(self) -> None:
        # Positive paths (must NOT exit!)
        assert_job_matches_split(
            {"job_id": "ok_mc", "is_mc": True, "run": 200082, "inputs": ["/eos/experiment/faser/sim/mc24/genie/x.RDO.root"]},
            "mc",
        )
        assert_job_matches_split(
            {"job_id": "ok_2224", "is_mc": False, "run": 16500, "runs": [16500], "inputs": ["/eos/experiment/faser/rec/2024/r0022/016500/Faser-Physics-016500-00000-r0022-xAOD.root"]},
            "data2224",
        )
        assert_job_matches_split(
            {"job_id": "ok_2526", "is_mc": False, "run": 19878, "runs": [19878, 22132], "inputs": ["/eos/experiment/faser/rec/2025/p0014/019878/Faser-Physics-019878-00000-p0014-xAOD.root"]},
            "data2526",
        )

        # Negative paths -> SystemExit(2)
        bad_cases = [
            ({"job_id": "bad", "is_mc": False, "run": 19878}, "data2224"),
            ({"job_id": "bad8248", "is_mc": False, "run": 8248}, "data2224"),
            ({"job_id": "bad8248_runs", "is_mc": False, "run": 8115, "runs": [8115, 8248]}, "data2224"),
            ({"job_id": "bad_input_run", "is_mc": False, "run": 16500, "inputs": ["/eos/experiment/faser/rec/2025/p0014/019878/Faser-Physics-019878-00000-p0014-xAOD.root"]}, "data2224"),
            ({"job_id": "bad24", "is_mc": False, "run": 16500}, "data2526"),
            ({"job_id": "bad_run0", "is_mc": False, "run": 0}, "data2224"),
            ({"job_id": "badmc", "is_mc": True, "run": 200082, "inputs": ["/eos/experiment/faser/raw/2025/019878/x.raw"]}, "mc"),
        ]
        for job, split in bad_cases:
            with self.assertRaises(SystemExit, msg=f"Failed to block {job['job_id']} in {split}") as cm:
                assert_job_matches_split(job, split)
            self.assertEqual(cm.exception.code, 2)

    def test_degraded_schedds_hard_blacklisted_and_live_duty_checked(self) -> None:
        self.assertEqual(len(HEALTHY_TIER1_SCHEDDS), 8)
        self.assertTrue(set(HEALTHY_TIER1_SCHEDDS).isdisjoint(BLACKLISTED_SCHEDDS))
        for bad_s in ("bigbird20", "bigbird21", "bigbird23.cern.ch", "bigbird101", "bigbird103"):
            with self.assertRaises(RuntimeError):
                query_healthy_tier1_schedds([bad_s], live_check=False)

        # Positive path + deduplication (live_check=False)
        dedup = query_healthy_tier1_schedds(["bigbird19", "bigbird19.cern.ch", "bigbird22"], live_check=False)
        self.assertEqual(dedup, ["bigbird19.cern.ch", "bigbird22.cern.ch"])

        # Mocked live condor_status: duty < 0.65 passes, duty >= 0.65 fails closed!
        fake_ok = subprocess.CompletedProcess(
            args=["condor_status"], returncode=0,
            stdout="bigbird19.cern.ch 10 20 0.25\nbigbird22.cern.ch 5 8 0.72\n",
            stderr="",
        )
        with mock.patch("submit_s231_condor.subprocess.run", return_value=fake_ok):
            self.assertEqual(query_healthy_tier1_schedds(["bigbird19"], live_check=True), ["bigbird19.cern.ch"])
            with self.assertRaises(RuntimeError):
                query_healthy_tier1_schedds(["bigbird22"], live_check=True)
            # Default pool selects only healthy Tier-1 with duty < 0.65
            self.assertEqual(query_healthy_tier1_schedds(None, live_check=True), ["bigbird19.cern.ch"])

    def test_resolve_phys_to_xaods_p0013_skip_regex_cache_and_missing_fail_closed(self) -> None:
        manifest_runs = {"19500": {"reco_tag": "2025/p0013"}, "16500": {"reco_tag": "2024/r0022"}}
        xaods, status = resolve_phys_to_xaods(
            19500, "/eos/experiment/faser/phys/2025/p0013/Faser-Physics-019500-00000-00009-p0013-PHYS.root", manifest_runs
        )
        self.assertEqual((xaods, status), ([], "skipped_2025_no_xaod"))
        with self.assertRaises(FileNotFoundError):
            resolve_phys_to_xaods(16500, "/nonexistent/Faser-Physics-016500-00000-r0022-xAOD.root", manifest_runs)

        # Verify PHYS segment-range regex path + per-run rec_dir_cache (os.listdir called once!)
        fake_files = [
            "Faser-Physics-016500-00001-r0022-xAOD.root",
            "Faser-Physics-016500-00002-r0022-xAOD.root",
            "Faser-Physics-016500-00003-r0022-xAOD.root",
            "Faser-Physics-016500-00004-r0022-xAOD.root",
        ]
        cache: dict[str, dict[int, str]] = {}
        with mock.patch("submit_s231_condor.Path.is_dir", return_value=True), \
             mock.patch("submit_s231_condor.os.listdir", return_value=fake_files) as m_ld:
            res1, st1 = resolve_phys_to_xaods(
                16500,
                "/eos/experiment/faser/phys/2024/r0022/Faser-Physics-016500-00002-00003-r0022-PHYS.root",
                manifest_runs,
                rec_dir_cache=cache,
            )
            res2, st2 = resolve_phys_to_xaods(
                16500,
                "/eos/experiment/faser/phys/2024/r0022/Faser-Physics-016500-00004-r0022-PHYS.root",
                manifest_runs,
                rec_dir_cache=cache,
            )
        self.assertEqual(st1, "ok")
        self.assertEqual(st2, "ok")
        self.assertEqual(len(res1), 2)
        self.assertTrue(res1[0].endswith("00002-r0022-xAOD.root") and res1[1].endswith("00003-r0022-xAOD.root"))
        self.assertEqual(len(res2), 1)
        self.assertTrue(res2[0].endswith("00004-r0022-xAOD.root"))
        self.assertEqual(m_ld.call_count, 1)

    def test_merge_locator_summaries_additive_and_tau_recompute(self) -> None:
        """Verify additive merge of blinding_audit, bcid_livetime (+ tau_*_tap16), w7, and 7-bin v1_acc_b5."""
        with tempfile.TemporaryDirectory() as td:
            p1, p2 = Path(td) / "j1_summary.json", Path(td) / "j2_summary.json"
            s1 = {
                "era_mode": "data2526",
                "n_input_files": 2,
                "n_targets_total": 10,
                "blinding_leaked_data_2526": 0,
                "blinding_audit": {"n_checked_total": 100, "n_blocked_data_2526": 12},
                "stream_counts": {"d1_ltge1_coll": 3},
                "bcid_livetime_by_run": {
                    "19878": {
                        "run": 19878, "period": "2025", "excluded_8248": False,
                        "n_tap16_coll": 100, "n_tap16_empty": 20, "n_tap16_unp_b1": 10,
                        "n_tap16_unp_b2": 5, "n_tap16_inb_b1": 2, "tau_empty_tap16": 0.2,
                    }
                },
                "bcid_livetime_by_period": {
                    "2025": {
                        "run": 0, "period": "2025", "excluded_8248": False,
                        "n_tap16_coll": 100, "n_tap16_empty": 20, "n_tap16_unp_b1": 10,
                        "n_tap16_unp_b2": 5, "n_tap16_inb_b1": 2, "tau_empty_tap16": 0.2,
                    }
                },
                "w7_ineff_by_period": {"2025": {"W7_raw40": {"n_denom": 50, "n_miss": 1}}},
                "v1_acc_b5_edges": {"q_edges_pc": [0, 12, 30, 55, 130, 150, 180, 1e9]},
                "v1_acc_b5_by_period": {"2025": {"nowidth": [[1, 2, 3, 4, 5, 6, 7]]}},
            }
            s2 = {
                "era_mode": "data2526",
                "n_input_files": 3,
                "n_targets_total": 15,
                "blinding_leaked_data_2526": 0,
                "blinding_audit": {"n_checked_total": 200, "n_blocked_data_2526": 18},
                "stream_counts": {"d1_ltge1_coll": 7},
                "bcid_livetime_by_run": {
                    "19878": {
                        "run": 19878, "period": "2025", "excluded_8248": False,
                        "n_tap16_coll": 300, "n_tap16_empty": 100, "n_tap16_unp_b1": 50,
                        "n_tap16_unp_b2": 35, "n_tap16_inb_b1": 18, "tau_empty_tap16": 100.0 / 300.0,
                    }
                },
                "bcid_livetime_by_period": {
                    "2025": {
                        "run": 0, "period": "2025", "excluded_8248": False,
                        "n_tap16_coll": 300, "n_tap16_empty": 100, "n_tap16_unp_b1": 50,
                        "n_tap16_unp_b2": 35, "n_tap16_inb_b1": 18, "tau_empty_tap16": 100.0 / 300.0,
                    }
                },
                "w7_ineff_by_period": {"2025": {"W7_raw40": {"n_denom": 70, "n_miss": 2}}},
                "v1_acc_b5_edges": {"q_edges_pc": [0, 12, 30, 55, 130, 150, 180, 1e9]},
                "v1_acc_b5_by_period": {"2025": {"nowidth": [[10, 20, 30, 40, 50, 60, 70]]}},
            }
            p1.write_text(json.dumps(s1), encoding="utf-8")
            p2.write_text(json.dumps(s2), encoding="utf-8")
            m = merge_locator_summaries([p1, p2], "wave1c_loc", "data2526", "/tmp/t.tsv", 22)
            self.assertEqual(m["blinding_leaked_data_2526"], 0)
            self.assertEqual(m["blinding_audit"]["n_blocked_data_2526"], 30)
            # Non-vacuous unequal-ratio tau_*_tap16 verification on BOTH run and period!
            # s1: 20/100=0.20, s2: 100/300=0.3333 -> merged: 120/400=0.30 (neither 0.20 nor 0.3333 nor 0.5333!)
            for bucket in (m["bcid_livetime_by_run"]["19878"], m["bcid_livetime_by_period"]["2025"]):
                self.assertEqual(bucket["n_tap16_coll"], 400)
                self.assertAlmostEqual(bucket["tau_empty_tap16"], 120.0 / 400.0, places=9)
                self.assertAlmostEqual(bucket["tau_unp_b1_tap16"], 60.0 / 400.0, places=9)
                self.assertAlmostEqual(bucket["tau_unp_b2_tap16"], 40.0 / 400.0, places=9)
                self.assertAlmostEqual(bucket["tau_inb_b1_tap16"], 20.0 / 400.0, places=9)
            self.assertEqual(m["bcid_livetime_by_run"]["19878"]["run"], 19878)
            self.assertEqual(m["w7_ineff_by_period"]["2025"]["W7_raw40"]["n_denom"], 120)
            self.assertEqual(m["v1_acc_b5_by_period"]["2025"]["nowidth"], [[11, 22, 33, 44, 55, 66, 77]])

            # Array-length mismatch MUST fail closed with ValueError
            s2_bad_len = json.loads(json.dumps(s2))
            s2_bad_len["v1_acc_b5_by_period"]["2025"]["nowidth"] = [[1, 2, 3]]
            p2.write_text(json.dumps(s2_bad_len), encoding="utf-8")
            with self.assertRaises(ValueError):
                merge_locator_summaries([p1, p2], "wave1c_loc", "data2526", "/tmp/t.tsv", 22)

            # Inconsistent v1_acc_b5_edges MUST fail closed with ValueError
            s2_bad_edges = json.loads(json.dumps(s2))
            s2_bad_edges["v1_acc_b5_edges"] = {"q_edges_pc": [0, 15, 30, 55, 130, 150, 180, 1e9]}
            p2.write_text(json.dumps(s2_bad_edges), encoding="utf-8")
            with self.assertRaises(ValueError):
                merge_locator_summaries([p1, p2], "wave1c_loc", "data2526", "/tmp/t.tsv", 22)

            # Blinding leak (blinding_leaked_data_2526 == 1) MUST fail closed with RuntimeError
            s2_leak = json.loads(json.dumps(s2))
            s2_leak["blinding_leaked_data_2526"] = 1
            p2.write_text(json.dumps(s2_leak), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                merge_locator_summaries([p1, p2], "wave1c_loc", "data2526", "/tmp/t.tsv", 22)

    def test_write_empty_shard_schema_and_fail_closed_mc(self) -> None:
        """Verify --write-empty-shard writes valid 218-branch Schema 23101 ROOT + ok audit & rejects MC."""
        import ROOT

        with tempfile.TemporaryDirectory() as td:
            out_root = Path(td) / "shard_empty.root"
            out_json = Path(td) / "empty_audit.json"
            ap = build_compact_arg_parser()
            args = ap.parse_args(
                [
                    "--job-id", "retrack_data2224_r14593_j0966_s00",
                    "--write-empty-shard",
                    "--n-events-input", "123456",
                    "--out-root", str(out_root),
                    "--out-json", str(out_json),
                    "--run", "14593",
                    "--geom", "TI12Data04",
                    "--dataset-id", "6024",
                    "--file-seq", "2118",
                    "--sample-kind", "0",
                    "--stream-tag", "1",
                    "--sample-weight", "1.0",
                ]
            )
            aud = compact_shard(args)
            self.assertEqual(aud["status"], "ok")
            self.assertTrue(aud["empty_subshard"])
            self.assertEqual(aud["n_written"], 0)
            self.assertEqual(aud["n_events_input"], 123456)
            self.assertEqual(aud["blinding_leaked_data_2526"], 0)
            self.assertTrue(aud["zero_xaods_on_eos"])
            self.assertTrue(aud["noredq_schema_verified"])
            self.assertTrue(out_root.is_file() and out_root.stat().st_size > 0)
            self.assertTrue(out_json.is_file())

            f = ROOT.TFile.Open(str(out_root), "READ")
            self.assertTrue(f and not f.IsZombie())
            try:
                t = f.Get("s231_events")
                td_t = f.Get("s231_truth_denoms")
                bl_t = f.Get("s231_bcid_livetime_ledger")
                self.assertIsNotNone(t)
                self.assertIsNotNone(td_t)
                self.assertIsNotNone(bl_t)
                self.assertEqual(t.GetEntries(), 0)
                self.assertEqual(td_t.GetEntries(), 0)
                self.assertEqual(bl_t.GetEntries(), 0)
                bnames = [b.GetName() for b in t.GetListOfBranches()]
                self.assertEqual(len(bnames), 218)
                assert_zero_forbidden_branches(bnames)
            finally:
                f.Close()

            # MC + --write-empty-shard MUST fail closed!
            bad_args = ap.parse_args(
                [
                    "--job-id", "bad_mc_empty",
                    "--write-empty-shard",
                    "--is-mc",
                    "--out-root", str(Path(td) / "bad.root"),
                    "--out-json", str(Path(td) / "bad.json"),
                ]
            )
            with self.assertRaises(ValueError):
                compact_shard(bad_args)

    def test_design_d_collision_free_subshards_and_uid64_guard(self) -> None:
        """Verify Design D sub-sharding preserves done+live verbatim, allocates unique file_seq, filters corrupt xAODs."""
        def _mk_job(jid: str, run: int, fseq: int, n_xaods: int, corrupt_name: str = "") -> dict:
            inps = [f"root://eospublic.cern.ch//eos/experiment/faser/rec/2024/r0022/{run:06d}/Faser-Physics-{run:06d}-{k:05d}-r0022-xAOD.root" for k in range(n_xaods)]
            if corrupt_name:
                inps[0] = f"root://eospublic.cern.ch//eos/experiment/faser/rec/2024/r0022/{run:06d}/{corrupt_name}"
            return {
                "job_id": jid,
                "job_type": "athena_dual",
                "input_mode": "data_xaod",
                "vault_group": "s231_data_2224",
                "is_mc": False,
                "run": run,
                "geom": "TI12Data04",
                "cond": "OFLCOND-FASER-06",
                "material_map": "/tmp/mat.json.gz",
                "dataset_id": 6024,
                "file_seq": fseq,
                "sample_kind": 0,
                "stream_tag": 1,
                "sample_weight": 1.0,
                "inputs": inps,
                "target_event_ids": [101, 202, 303],
                "target_stream_tags": {"101": 1, "202": 2, "303": 1},
            }

        j_done = _mk_job("retrack_data2224_r15024_j0000", 15024, 0, 50)
        j_live = _mk_job("retrack_data2224_r15024_j0001", 15024, 1, 50)
        j_dead_big = _mk_job("retrack_data2224_r15024_j0002", 15024, 2, 60, corrupt_name="Faser-Physics-015024-00309-r0022-xAOD.root")
        j_dead_small = _mk_job("retrack_data2224_r15024_j0003", 15024, 3, 10)
        orig_jobs = [j_done, j_live, j_dead_big, j_dead_small]

        updated, submit_ids, rep, dead_ids = build_collision_free_subshards(
            orig_jobs,
            done_ids={"retrack_data2224_r15024_j0000"},
            missing_ids={"retrack_data2224_r15024_j0001", "retrack_data2224_r15024_j0002"},
            bad_ids={"retrack_data2224_r15024_j0003"},
            live_ids={"retrack_data2224_r15024_j0001"},
            subshard_max_xaods=25,
            dataset_split="data2224",
        )
        self.assertEqual(dead_ids, {"retrack_data2224_r15024_j0002", "retrack_data2224_r15024_j0003"})
        # 59 kept xAODs in j_dead_big -> 3 sub-shards (25 + 25 + 9) + 1 unsplit j_dead_small = 4 submitted!
        self.assertEqual(rep["n_done_preserved"], 1)
        self.assertEqual(rep["n_live_excluded"], 1)
        self.assertEqual(rep["n_dead_replaced"], 2)
        self.assertEqual(rep["n_new_subshards_to_submit"], 4)
        self.assertEqual(len(updated), 6)  # 1 done + 1 live + 3 sub-shards + 1 unsplit dead

        by_id = {j["job_id"]: j for j in updated}
        self.assertEqual(by_id["retrack_data2224_r15024_j0000"], j_done)
        self.assertEqual(by_id["retrack_data2224_r15024_j0001"], j_live)
        self.assertNotIn("retrack_data2224_r15024_j0002", by_id)
        for k, exp_n in ((0, 25), (1, 25), (2, 9)):
            sj = by_id[f"retrack_data2224_r15024_j0002_s{k:02d}"]
            self.assertTrue(sj["is_subshard"])
            self.assertTrue(sj.get("allow_partial_slice"))
            self.assertEqual(sj["parent_job_id"], "retrack_data2224_r15024_j0002")
            self.assertEqual(len(sj["inputs"]), exp_n)
            self.assertGreaterEqual(sj["file_seq"], 4)
            for p in sj["inputs"]:
                self.assertNotIn(Path(p).name, KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS)
        self.assertEqual(len({(j["dataset_id"], j["file_seq"]) for j in updated}), len(updated))
        self.assertEqual(submit_ids, {
            "retrack_data2224_r15024_j0002_s00",
            "retrack_data2224_r15024_j0002_s01",
            "retrack_data2224_r15024_j0002_s02",
            "retrack_data2224_r15024_j0003",
        })

        # query_live_condor_job_ids MUST fail closed on non-zero condor_q rc
        fake_fail = subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="schedd unreachable")
        with mock.patch("submit_s231_condor.subprocess.run", return_value=fake_fail):
            with self.assertRaises(RuntimeError):
                query_live_condor_job_ids(["bigbird19.cern.ch"], {"j1"})

        # merge_wave MUST fail closed on duplicate (dataset_id, file_seq)
        with tempfile.TemporaryDirectory() as td:
            st_dir = Path(td) / "stage"
            st_dir.mkdir(parents=True)
            dup_jobs = [dict(j_done, job_id="j_a", file_seq=7), dict(j_done, job_id="j_b", file_seq=7)]
            (st_dir / "jobs_manifest.json").write_text(json.dumps(dup_jobs), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                merge_wave(st_dir, Path(td) / "tmp", Path(td) / "vault", "wave1c_retrack", "data2224")

    def test_tiered_and_subtail_submit_striped_isolation(self) -> None:
        """Verify tiered submit_striped (standard vs himem_muongun) & subtail dry-run never mutates live manifest."""
        with tempfile.TemporaryDirectory() as td:
            st_dir = Path(td) / "stage"
            tmp_dir = Path(td) / "eos_tmp"
            st_dir.mkdir(parents=True)
            orig_sentinel = '[{"sentinel": true}]\n'
            (st_dir / "jobs_manifest.json").write_text(orig_sentinel, encoding="utf-8")

            j_sub = {
                "job_id": "retrack_data2224_r15024_j0002_s00",
                "job_type": "athena_dual",
                "input_mode": "data_xaod",
                "vault_group": "s231_data_2224",
                "is_mc": False,
                "run": 15024,
                "geom": "TI12Data04",
                "cond": "OFLCOND-FASER-06",
                "material_map": "/tmp/mat.json.gz",
                "dataset_id": 6024,
                "file_seq": 2118,
                "sample_kind": 0,
                "stream_tag": 1,
                "sample_weight": 1.0,
                "inputs": ["root://eospublic.cern.ch//eos/experiment/faser/rec/2024/r0022/015024/Faser-Physics-015024-00000-r0022-xAOD.root"],
                "target_event_ids": [101],
                "target_stream_tags": {"101": 1},
                "is_subshard": True,
            }
            res = submit_striped(
                st_dir, tmp_dir, "wave1c_retrack", "data2224", [j_sub],
                schedds=["bigbird19.cern.ch"],
                dry_run=True,
                submit_job_ids={"retrack_data2224_r15024_j0002_s00"},
                use_local_overlay=True,
                use_xaod_indexer=True,
                job_flavour_override="longlunch",
                subtail_mode=True,
            )
            # Live jobs_manifest.json MUST stay untouched during subtail dry-run plan!
            self.assertEqual((st_dir / "jobs_manifest.json").read_text(encoding="utf-8"), orig_sentinel)
            self.assertTrue((st_dir / "jobs_manifest_subtail_plan.json").is_file())
            self.assertTrue((st_dir / "bundle_subtail.tar.gz").is_file())
            self.assertTrue((st_dir / "run_s231_worker_subtail.sh").is_file())
            self.assertTrue((st_dir / "submit_bigbird19_subtail.sub").is_file())
            self.assertTrue((st_dir / "submission_receipt_subtail.json").is_file())
            self.assertEqual(res["job_flavour"], "longlunch")
            self.assertTrue(res["use_local_overlay"])
            self.assertTrue(res["use_xaod_indexer"])
            wtxt = (st_dir / "run_s231_worker_subtail.sh").read_text(encoding="utf-8")
            self.assertIn("s231_xaod_target_indexer", wtxt)
            self.assertIn("--write-empty-shard", wtxt)
            self.assertIn("--explicit-collection", wtxt)
            self.assertIn("env_c_overlay_runtime.tar.zst", wtxt)
            self.assertIn('tar -xzf "bundle_subtail.tar.gz"', wtxt)

            # Tiered MC partitioning: standard (1c/3500MB/workday) vs himem_muongun (4c/12000MB/tomorrow)
            st_mc = Path(td) / "stage_mc"
            st_mc.mkdir(parents=True)
            j_std = {
                "job_id": "calonu_nh_ks_seg000", "job_type": "calonu_nh_full", "input_mode": "calonu_nh_gen",
                "vault_group": "s231_mc_calonu_nh", "is_mc": True, "run": 294010, "segment": 0, "short_tag": "S231NH",
                "geom": "TI12MCCaloNu", "cond": "", "material_map": "/tmp/m.json.gz", "dataset_id": 5010,
                "file_seq": 0, "sample_kind": 5, "stream_tag": 0, "sample_weight": 1.0, "nevents": 400, "nh_pid": 310,
                "mfis_stratum_id": -1, "use_ext260": False,
            }
            j_hi = {
                "job_id": "mugun_100047_j000", "job_type": "athena_dual", "input_mode": "mc_rdo",
                "vault_group": "s231_mc_muongun", "is_mc": True, "run": 100047,
                "geom": "TI12MC04", "cond": "", "material_map": "/tmp/m.json.gz", "dataset_id": 4047,
                "file_seq": 0, "sample_kind": 3, "stream_tag": 0, "sample_weight": 1.0, "nevents": -1,
                "inputs": ["root://eospublic.cern.ch//eos/experiment/faser/sim/mc24/particle_gun/100047/rdo/s0013/x.root"],
                "mfis_stratum_id": -1, "use_ext260": False,
            }
            res_mc = submit_striped(
                st_mc, Path(td) / "eos_mc", "wave1b", "mc", [j_std, j_hi],
                schedds=["bigbird19.cern.ch"], dry_run=True,
            )
            self.assertEqual(res_mc["job_flavour"], "tiered")
            self.assertEqual(res_mc["tiers"]["standard"]["request_cpus"], 1)
            self.assertEqual(res_mc["tiers"]["standard"]["request_memory_mb"], 3500)
            self.assertEqual(res_mc["tiers"]["standard"]["job_flavour"], "workday")
            self.assertEqual(res_mc["tiers"]["himem_muongun"]["request_cpus"], 4)
            self.assertEqual(res_mc["tiers"]["himem_muongun"]["request_memory_mb"], 12000)
            self.assertEqual(res_mc["tiers"]["himem_muongun"]["job_flavour"], "tomorrow")
            self.assertTrue((st_mc / "submit_bigbird19.sub").is_file())
            self.assertTrue((st_mc / "submit_bigbird19_himem.sub").is_file())

    def test_build_env_c_overlay_tarball_filter_and_symlink_lock(self) -> None:
        """Verify Design C overlay excludes *.dbg/objects-RelWithDebInfo, retains src/+rel symlinks, rejects /eos/ symlinks."""
        import tarfile

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t3 = root / "t3_run"
            s16 = root / "s16_run"
            asetup = root / "asetup.faser"
            asetup.write_text("# asetup\n", encoding="utf-8")

            for base in (t3, s16):
                (base / "lib").mkdir(parents=True)
                (base / "src" / "Pkg").mkdir(parents=True)
                (base / "include").mkdir(parents=True)
                (base / "objects-RelWithDebInfo").mkdir(parents=True)
                (base / "setup.sh").write_text("# setup\n", encoding="utf-8")
                (base / "lib" / "libDemo.so").write_bytes(b"ELF")
                (base / "lib" / "libDemo.so.dbg").write_bytes(b"DBG")
                (base / "objects-RelWithDebInfo" / "foo.o").write_bytes(b"OBJ")
                (base / "src" / "Pkg" / "Demo.h").write_text("// header\n", encoding="utf-8")
                os.symlink("../src/Pkg", base / "include" / "Pkg")

            out_zst = root / "overlay.tar.zst"
            with mock.patch("submit_s231_condor.TIER3_CALYPSO_RUN", str(t3)), \
                 mock.patch("submit_s231_condor.STAGE16_OVERLAY_RUN", str(s16)), \
                 mock.patch("submit_s231_condor.ASETUP_FASER", str(asetup)):
                res = build_env_c_overlay_tarball(out_zst)
                self.assertEqual(res["status"], "built")
                self.assertEqual(res["n_skipped_dbg"], 2)
                self.assertEqual(res["n_symlinks"], 2)
                self.assertTrue(out_zst.is_file() and out_zst.stat().st_size > 0)

                # Decompress via zstd -T1 and inspect members
                out_tar = root / "check.tar"
                rdec = subprocess.run(["zstd", "-T1", "-d", "-q", "-f", str(out_zst), "-o", str(out_tar)], capture_output=True, text=True)
                self.assertEqual(rdec.returncode, 0, rdec.stderr)
                with tarfile.open(out_tar, "r") as tf:
                    names = set(tf.getnames())
                self.assertIn("asetup.faser", names)
                self.assertIn("t3/lib/libDemo.so", names)
                self.assertIn("s16/src/Pkg/Demo.h", names)
                self.assertIn("t3/include/Pkg", names)
                self.assertFalse(any(n.endswith(".dbg") for n in names))
                self.assertFalse(any("objects-RelWithDebInfo" in n for n in names))

                # Absolute / /eos/ symlink MUST fail closed!
                os.symlink("/eos/home-x/forbidden", s16 / "include" / "BadLink")
                with self.assertRaises(RuntimeError):
                    build_env_c_overlay_tarball(root / "bad_overlay.tar.zst")


if __name__ == "__main__":
    unittest.main(verbosity=2)
