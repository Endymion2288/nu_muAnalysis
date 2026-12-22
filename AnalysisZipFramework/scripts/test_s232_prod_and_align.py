#!/usr/bin/env python3
"""
test_s232_prod_and_align.py — Stage 232 Module 1 Unit & Integration Test Suite.

Verifies (strictly single-core, zero Athena/Condor execution by default, zero 2025-26 SR access):
  1. Gate A1 (`NoRedQBlindingGuard-v3.1` 6-view union blinding & worker firewall):
       - Any single view among all 6 (`Orig_3ST, CKF_3ST, CKF_4ST_Fwd, CKF_4ST_Bwd,
         CKF_4ST_Bi, Seeded_7D_DAF`) entering E_max on colliding run=19878 / 22132 MUST block!
       - Cross-view W1 & W2 disagreement across any of the 6 views MUST block!
       - W2 Neg-Mirror (cal & uncal), W3 VetoGm (cal & uncal), `is_mc`, NaN/Inf/`999999` sentinels,
         0-valid-views fail-closed, exact `E_max` cut boundaries, bad PMT statuses, `17230` vs `17231`,
         `run <= 0`, `|dc|=3564` & `|dc|=1`, dead HV `20667/20668/20675/20677`, ALL
         `verify_stored_row_safe_v31` breach paths, worker `--dataset-split` exit-2 lock (incl.
         `run == 8248`), `_verify_block_c_and_spd`, and `_extract_lead_views_and_timing` TOF/pz0 guards.
  2. Gate A2 (Strict `NoRedQ` + Zero-Raw-ADC-Trace + Zero-PMT-Duration lock):
       - Full AST identifier (`Name`/`Attribute`/`FunctionDef`/`ClassDef`/`arg`/`alias`/`keyword`)
         + folded-string (genuine docstring-only exemption) + raw-source scan across ALL Stage 232
         Module 1 Python & C++ files!
       - Runtime `assert_schema_23201_noredq` rejects all forbidden charge/trace/duration aliases
         (incl. wildcard non-silicon width columns) while accepting all canonical `Schema 23201` branches.
  3. Exact 18-plane St1-3 compact `uint64_t` silicon cluster-ID overlap algebra (`compute_st123_overlap`).
  4. Gate B1/C1 Math & Production Driver Exactness:
       - Exact analytic 5x5 Jacobian `J_{ACTS-plane -> FaserPlanar}` vs central finite differences
         (`< 1e-9`) + exact round-trip `actsTargetPlane <-> faserPlanar` (`< 1e-13`).
       - Exact finite-angle 6-DOF `SE(3)` `R = Rz @ Ry @ Rx` orthogonality (`< 1e-15`), active-vs-inverse
         wafer-ray intersection round-trip (`< 1e-12`), and first-order §2.2 sign-table parity (`< 1e-12`).
       - Real production `s232_athena_quad_reco.py` contracts: hashable 1-tuple `ALIGN_SQLITE_FOLDERS`,
         `_resolve_geom_and_cond`, `_validate_reco_inputs` (`RAW25_MIN_WAVE_RANGE_RUN = 19635` &
         `KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS`).
  5. Real production `submit_s232_condor.py` contracts: `--dataset-split` exit-2 locks, `PoolFileCatalog.xml`
     non-collision & `rewrite_align_catalog_pfns` fail-closed checks, `render_worker_script` invariants,
     disjoint `_dataset_id_for_mc`, `build_mc_gen_jobs` counts (`40x1000` NH + `40x2000 MC04 + 20x2000 CaloNu`),
     `_split_fluka_rows_by_monotonic_evid`, corrupt xAOD exclusion, and deterministic Tier-1 schedd duty filter.
  6. Optional Env-A integration checks (enabled ONLY when `S232_RUN_INTEGRATION_TESTS=1`):
     C++ `S232BlindingAndIdGuard.h` compile + multi-scenario parity test + worker empty-shard &
     missing-metadata fail-closed ROOT test.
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

import argparse
import array
import ast
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
FRAMEWORK_DIR = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from s232_athena_quad_reco import (  # noqa: E402
    ALIGN_SQLITE_FOLDERS,
    KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS as QUAD_CORRUPT_XAODS,
    RAW25_MIN_WAVE_RANGE_RUN,
    _resolve_geom_and_cond,
    _validate_reco_inputs,
)
from s232_worker_compact_microvault import (  # noqa: E402
    BlindingAuditCountersV31,
    EventInput6ViewV31,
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
    NAN,
    NUM_TRACK_VIEWS,
    SCHEMA_23201_ALLOWED_BRANCHES,
    TrackViewV31,
    _extract_lead_views_and_timing,
    _load_meta_file,
    _load_meta_ordered_file,
    _verify_block_c_and_spd,
    assert_event_matches_dataset_split,
    assert_schema_23201_noredq,
    compact_microvault_shard,
    compute_st123_overlap,
    compute_uid64,
    evaluate_and_audit_v31,
    evaluate_noredq_blinding_v31,
    infer_era_id,
    verify_stored_row_safe_v31,
)
from submit_s232_condor import (  # noqa: E402
    BLACKLISTED_SCHEDDS,
    HEALTHY_TIER1_SCHEDDS,
    KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS,
    SAMPLE_KIND_CALONU_NH,
    SAMPLE_KIND_FLUKA,
    SAMPLE_KIND_GENIE_NOM,
    SAMPLE_KIND_MFIS,
    SAMPLE_KIND_MUONGUN,
    SAMPLE_KIND_NH,
    _dataset_id_for_mc,
    _partition_fluka_rows_by_entry_bounds,
    _validate_wave_split,
    assert_job_matches_split,
    build_mc_gen_jobs,
    filter_known_corrupt_xaods,
    query_healthy_tier1_schedds,
    render_worker_script,
    rewrite_align_catalog_pfns,
)


def _sr_view(**kwargs: float | bool | int) -> TrackViewV31:
    base: dict[str, object] = {
        "valid": True,
        "long_tracks": 1,
        "pz0_gev": 320.0,
        "r_max_s123_mm": 68.0,
        "r_max_all_mm": 70.0,
        "r_ift_mm": 66.0,
        "r_vn_mm": 80.0,
        "theta_mrad": 9.0,
        "has_calibrated_time": True,
        "valid_down_ref": True,
        "valid_vn0_cal": True,
        "dt0_ns": 0.0,
        "valid_vn1_cal": True,
        "dt1_ns": 0.0,
        "raw_delay0_ns": 0.0,
        "raw_delay1_ns": 0.0,
    }
    base.update(kwargs)
    return TrackViewV31(**base)  # type: ignore[arg-type]


def _out_view(**kwargs: float | bool | int) -> TrackViewV31:
    base: dict[str, object] = {
        "valid": True,
        "long_tracks": 1,
        "pz0_gev": 42.0,
        "r_max_s123_mm": 122.0,
        "r_max_all_mm": 124.0,
        "r_ift_mm": 145.0,
        "r_vn_mm": 175.0,
        "theta_mrad": 68.0,
        "has_calibrated_time": False,
    }
    base.update(kwargs)
    return TrackViewV31(**base)  # type: ignore[arg-type]


def _fold_string_expr(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _fold_string_expr(node.left)
        right = _fold_string_expr(node.right)
        return (left + right) if (left is not None and right is not None) else None
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str))
    return None


def _collect_docstring_const_ids(tree: ast.AST) -> set[int]:
    """Return AST node ids ONLY of genuine module/class/function docstring ast.Constant nodes."""
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    doc_ids.add(id(val))
    return doc_ids


class TestNoRedQBlindingGuardV31(unittest.TestCase):
    """Gate A1: 100.0% fail-closed 6-view union blinding across all 6 Stage 232 views."""

    def test_any_single_view_of_6_in_emax_blocks_2526(self) -> None:
        for run_id in (19878, 22132):
            ctr = BlindingAuditCountersV31()
            for vidx in range(NUM_TRACK_VIEWS):
                views = [_out_view() for _ in range(NUM_TRACK_VIEWS)]
                views[vidx] = _sr_view()
                ev = EventInput6ViewV31(
                    is_mc=False, run=run_id, dist_coll=0,
                    vn0_raw_charge=0.8, vn1_raw_charge=0.9, vn0_status=0, vn1_status=0,
                    views=tuple(views),
                )
                dec = evaluate_and_audit_v31(ev, ctr)
                self.assertTrue(dec.blinded, f"LEAK: run={run_id} view[{vidx}] in E_max was NOT blocked!")
                self.assertTrue(dec.in_union_emax)
            self.assertEqual(ctr.n_blocked_data_2526, NUM_TRACK_VIEWS)
            self.assertEqual(ctr.n_allowed_cr_data_2526, 0)
            self.assertEqual(ctr.blinding_leaked_data_2526, 0)

    def test_cross_view_w1_and_w2_disagreement_across_6_views_blocks(self) -> None:
        # W1 cross-view disagreement
        for bad_idx in range(NUM_TRACK_VIEWS):
            views = [_sr_view(has_calibrated_time=True, dt0_ns=0.0, dt1_ns=0.0) for _ in range(NUM_TRACK_VIEWS)]
            views[bad_idx] = _sr_view(has_calibrated_time=True, dt0_ns=0.0, dt1_ns=2.8)
            ev = EventInput6ViewV31(
                is_mc=False, run=22132, dist_coll=0,
                vn0_raw_charge=68.0, vn1_raw_charge=70.0, vn0_status=0, vn1_status=0,
                views=tuple(views),
            )
            dec = evaluate_noredq_blinding_v31(ev)
            self.assertTrue(dec.blinded, f"Cross-view W1 disagreement on view[{bad_idx}] must block!")
            self.assertFalse(dec.is_w1_prompt2h)

        # W2 Neg-Mirror valid across all 6 views -> allowed; single-view disagreement -> blocked
        v6_w2 = tuple(_sr_view(has_calibrated_time=True, dt0_ns=-10.0, dt1_ns=-12.0) for _ in range(NUM_TRACK_VIEWS))
        d_w2_ok = evaluate_noredq_blinding_v31(EventInput6ViewV31(
            is_mc=False, run=22132, dist_coll=0,
            vn0_raw_charge=45.0, vn1_raw_charge=45.0, vn0_status=0, vn1_status=0,
            views=v6_w2,
        ))
        self.assertFalse(d_w2_ok.blinded)
        self.assertTrue(d_w2_ok.is_w2_negmirror)
        self.assertNotEqual(d_w2_ok.cr_flags_mask & FLAG_IS_W2_NEGMIRROR, 0)

        for bad_idx in range(NUM_TRACK_VIEWS):
            views = list(v6_w2)
            views[bad_idx] = _sr_view(has_calibrated_time=True, dt0_ns=-10.0, dt1_ns=3.5)
            d_bad = evaluate_noredq_blinding_v31(EventInput6ViewV31(
                is_mc=False, run=22132, dist_coll=0,
                vn0_raw_charge=45.0, vn1_raw_charge=45.0, vn0_status=0, vn1_status=0,
                views=tuple(views),
            ))
            self.assertTrue(d_bad.blinded, f"Cross-view W2 disagreement on view[{bad_idx}] must block!")

        # Uncalibrated W2 MUST NOT unlock blinding (W2 requires calibrated timing!)
        v6_w2_uncal = tuple(_sr_view(has_calibrated_time=False, raw_delay0_ns=-10.0, raw_delay1_ns=-12.0) for _ in range(NUM_TRACK_VIEWS))
        d_w2_uncal = evaluate_noredq_blinding_v31(EventInput6ViewV31(
            is_mc=False, run=22132, dist_coll=0,
            vn0_raw_charge=55.0, vn1_raw_charge=55.0, vn0_status=0, vn1_status=0,
            views=v6_w2_uncal,
        ))
        self.assertTrue(d_w2_uncal.blinded)
        self.assertFalse(d_w2_uncal.is_w2_negmirror)

    def test_w3_vetogm_is_mc_sentinels_zero_views_and_emax_boundaries(self) -> None:
        v6_sr = tuple(_sr_view() for _ in range(NUM_TRACK_VIEWS))
        v6_lo = tuple(_sr_view(pz0_gev=45.0) for _ in range(NUM_TRACK_VIEWS))

        # W3 VetoGm prompt on E_max without W1/W2: MUST remain blinded AND is_w3_vetogm_prompt is False!
        d_w3_sr = evaluate_noredq_blinding_v31(EventInput6ViewV31(
            is_mc=False, run=22132, dist_coll=0,
            vn0_raw_charge=0.5, vn1_raw_charge=0.5, vn0_status=0, vn1_status=0,
            has_vetogm=True, gm0_raw_charge=50.0, gm1_raw_charge=55.0,
            gm0_status=0, gm1_status=512, gm_timing_valid=True, gm0_dt_ns=0.5, gm1_dt_ns=-0.4,
            views=v6_sr,
        ))
        self.assertTrue(d_w3_sr.blinded)
        self.assertFalse(d_w3_sr.is_w3_vetogm_prompt)
        self.assertEqual(d_w3_sr.cr_flags_mask & FLAG_IS_W3_VETOGM_PROMPT, 0)

        # W3 VetoGm prompt on CR outside E_max (or alongside W1/W2): MUST set FLAG_IS_W3_VETOGM_PROMPT!
        d_w3_cr = evaluate_noredq_blinding_v31(EventInput6ViewV31(
            is_mc=False, run=22132, dist_coll=0,
            vn0_raw_charge=0.5, vn1_raw_charge=0.5, vn0_status=0, vn1_status=0,
            has_vetogm=True, gm0_raw_charge=50.0, gm1_raw_charge=55.0,
            gm0_status=0, gm1_status=512, gm_timing_valid=True, gm0_dt_ns=0.5, gm1_dt_ns=-0.4,
            views=v6_lo,
        ))
        self.assertFalse(d_w3_cr.blinded)
        self.assertTrue(d_w3_cr.is_w3_vetogm_prompt)
        self.assertNotEqual(d_w3_cr.cr_flags_mask & FLAG_IS_W3_VETOGM_PROMPT, 0)

        # Non-vacuous W3 negative checks (on v6_lo where valid W3 passes): bad status, uncal, out-of-window, has_vetogm=False
        for kw in (
            {"gm0_status": 1},
            {"gm_timing_valid": False},
            {"gm0_dt_ns": 9.0},
            {"has_vetogm": False},
        ):
            base_kw: dict[str, object] = dict(
                is_mc=False, run=22132, dist_coll=0,
                vn0_raw_charge=0.5, vn1_raw_charge=0.5, vn0_status=0, vn1_status=0,
                has_vetogm=True, gm0_raw_charge=50.0, gm1_raw_charge=55.0,
                gm0_status=0, gm1_status=0, gm_timing_valid=True, gm0_dt_ns=0.5, gm1_dt_ns=0.5,
                views=v6_lo,
            )
            base_kw.update(kw)
            d_w3_bad = evaluate_noredq_blinding_v31(EventInput6ViewV31(**base_kw))  # type: ignore[arg-type]
            self.assertFalse(d_w3_bad.is_w3_vetogm_prompt, f"W3 must reject {kw}")

        # is_mc=True is NEVER blinded
        d_mc = evaluate_noredq_blinding_v31(EventInput6ViewV31(
            is_mc=True, run=200082, dist_coll=0,
            vn0_raw_charge=0.0, vn1_raw_charge=0.0, vn0_status=-1, vn1_status=-1,
            views=v6_sr,
        ))
        self.assertFalse(d_mc.blinded)

        # 0 valid views on colliding run > 17230 MUST fail closed
        v6_empty = tuple(TrackViewV31() for _ in range(NUM_TRACK_VIEWS))
        d_zero = evaluate_noredq_blinding_v31(EventInput6ViewV31(
            is_mc=False, run=22132, dist_coll=0,
            vn0_raw_charge=70.0, vn1_raw_charge=70.0, vn0_status=0, vn1_status=0,
            views=v6_empty,
        ))
        self.assertTrue(d_zero.blinded)

        # NaN / Inf / 999999 sentinel fail-closed on track kinematics (based on _sr_view so NO other field saves it!)
        for bad_val in (NAN, float("inf"), float("-inf"), 999999.0):
            for field_overrides in (
                {"pz0_gev": bad_val},
                {"r_max_s123_mm": bad_val, "r_max_all_mm": bad_val},
                {"r_ift_mm": bad_val},
                {"r_vn_mm": bad_val},
                {"theta_mrad": bad_val},
            ):
                views = [_out_view() for _ in range(NUM_TRACK_VIEWS)]
                views[2] = _sr_view(**field_overrides)
                d_s = evaluate_noredq_blinding_v31(EventInput6ViewV31(
                    is_mc=False, run=22132, dist_coll=0,
                    vn0_raw_charge=0.5, vn1_raw_charge=0.5, vn0_status=0, vn1_status=0,
                    views=tuple(views),
                ))
                self.assertTrue(d_s.blinded, f"Sentinel {field_overrides} must fail-closed!")

            # Charge & timing sentinels on W1 MUST fail closed (never unlock E_max!)
            for q_kw in ({"vn0_raw_charge": bad_val, "vn1_raw_charge": 70.0}, {"vn0_raw_charge": 70.0, "vn1_raw_charge": bad_val}):
                if bad_val == 999999.0:
                    continue  # huge positive charge is physically saturated MIP, not NaN/Inf
                d_q = evaluate_noredq_blinding_v31(EventInput6ViewV31(
                    is_mc=False, run=22132, dist_coll=0,
                    vn0_status=0, vn1_status=0, views=v6_sr, **q_kw,
                ))
                self.assertTrue(d_q.blinded, f"Charge sentinel {q_kw} must fail-closed!")
            v_dt_bad = tuple(_sr_view(dt0_ns=bad_val, raw_delay0_ns=bad_val) for _ in range(NUM_TRACK_VIEWS))
            d_dt = evaluate_noredq_blinding_v31(EventInput6ViewV31(
                is_mc=False, run=22132, dist_coll=0,
                vn0_raw_charge=70.0, vn1_raw_charge=70.0, vn0_status=0, vn1_status=0,
                views=v_dt_bad,
            ))
            self.assertTrue(d_dt.blinded, f"Timing sentinel dt0={bad_val} must fail-closed!")

        # Exact E_max boundaries: pz0 == 70.0 blocks, pz0 == 69.999 allows (CR-LowPz)
        v_p70 = tuple(_sr_view(pz0_gev=70.0) for _ in range(NUM_TRACK_VIEWS))
        v_p69 = tuple(_sr_view(pz0_gev=69.999) for _ in range(NUM_TRACK_VIEWS))
        self.assertTrue(evaluate_noredq_blinding_v31(EventInput6ViewV31(
            is_mc=False, run=22132, dist_coll=0, vn0_raw_charge=0.5, vn1_raw_charge=0.5,
            vn0_status=0, vn1_status=0, views=v_p70,
        )).blinded)
        d_lo = evaluate_noredq_blinding_v31(EventInput6ViewV31(
            is_mc=False, run=22132, dist_coll=0, vn0_raw_charge=0.5, vn1_raw_charge=0.5,
            vn0_status=0, vn1_status=0, views=v_p69,
        ))
        self.assertFalse(d_lo.blinded)
        self.assertNotEqual(d_lo.cr_flags_mask & FLAG_IS_CR_LOWPZ_LT70, 0)

        # VR1/2 outer boundary: r_max_s123=105.0 (exclusive < 105 in E_max -> outer allowed) vs 104.999 (blocks)
        v_r104 = tuple(_sr_view(r_max_s123_mm=104.999, r_max_all_mm=104.999) for _ in range(NUM_TRACK_VIEWS))
        v_r106 = tuple(_sr_view(r_max_s123_mm=106.0, r_max_all_mm=106.0) for _ in range(NUM_TRACK_VIEWS))
        self.assertTrue(evaluate_noredq_blinding_v31(EventInput6ViewV31(
            is_mc=False, run=22132, dist_coll=0, vn0_raw_charge=0.5, vn1_raw_charge=0.5,
            vn0_status=0, vn1_status=0, views=v_r104,
        )).blinded)
        d_vr = evaluate_noredq_blinding_v31(EventInput6ViewV31(
            is_mc=False, run=22132, dist_coll=0, vn0_raw_charge=0.5, vn1_raw_charge=0.5,
            vn0_status=0, vn1_status=0, views=v_r106,
        ))
        self.assertFalse(d_vr.blinded)
        self.assertNotEqual(d_vr.cr_flags_mask & FLAG_IS_VR12_OUTER, 0)

        # Bad PMT statuses (-1, 1, 2) reject W1 even with high charge & prompt timing
        for bad_st in (-1, 1, 2, 4):
            d_st = evaluate_noredq_blinding_v31(EventInput6ViewV31(
                is_mc=False, run=22132, dist_coll=0,
                vn0_raw_charge=70.0, vn1_raw_charge=70.0, vn0_status=bad_st, vn1_status=0,
                views=v6_sr,
            ))
            self.assertTrue(d_st.blinded, f"Bad vn0_status={bad_st} must NOT pass W1!")

    def test_boundaries_dead_hv_bcid_noncoll_and_verify_stored_row_safe(self) -> None:
        v6_sr = tuple(_sr_view() for _ in range(NUM_TRACK_VIEWS))
        # 17230 allowed vs 17231 blocked
        self.assertFalse(evaluate_noredq_blinding_v31(EventInput6ViewV31(
            is_mc=False, run=17230, dist_coll=0, vn0_raw_charge=0.5, vn1_raw_charge=0.5,
            vn0_status=0, vn1_status=0, views=v6_sr,
        )).blinded)
        self.assertTrue(evaluate_noredq_blinding_v31(EventInput6ViewV31(
            is_mc=False, run=17231, dist_coll=0, vn0_raw_charge=0.5, vn1_raw_charge=0.5,
            vn0_status=0, vn1_status=0, views=v6_sr,
        )).blinded)
        # run == 0 fail-closed
        self.assertTrue(evaluate_noredq_blinding_v31(EventInput6ViewV31(
            is_mc=False, run=0, dist_coll=0, vn0_raw_charge=70.0, vn1_raw_charge=70.0,
            vn0_status=0, vn1_status=0, views=v6_sr,
        )).blinded)
        # -3564 & adjacent |dc|=1 blocked; |dc|=2 valid non-colliding allowed
        for dc in (-3564, 3564, -1, 1):
            self.assertTrue(evaluate_noredq_blinding_v31(EventInput6ViewV31(
                is_mc=False, run=22132, dist_coll=dc, vn0_raw_charge=70.0, vn1_raw_charge=70.0,
                vn0_status=0, vn1_status=0, views=v6_sr,
            )).blinded)
        d_nc = evaluate_noredq_blinding_v31(EventInput6ViewV31(
            is_mc=False, run=22132, dist_coll=5, vn0_raw_charge=0.5, vn1_raw_charge=0.5,
            vn0_status=0, vn1_status=0, views=v6_sr,
        ))
        self.assertFalse(d_nc.blinded)
        self.assertNotEqual(d_nc.cr_flags_mask & FLAG_IS_NONCOLL_VALID, 0)
        # Dead VetoNu HV blocked
        for dead_r in (20667, 20668, 20675, 20677):
            self.assertTrue(evaluate_noredq_blinding_v31(EventInput6ViewV31(
                is_mc=False, run=dead_r, dist_coll=0, vn0_raw_charge=70.0, vn1_raw_charge=70.0,
                vn0_status=0, vn1_status=0, views=v6_sr,
            )).blinded)
        # Verified W1 Prompt 2H across all 6 views allowed (status 0 & 512)
        d_w1 = evaluate_noredq_blinding_v31(EventInput6ViewV31(
            is_mc=False, run=22132, dist_coll=0, vn0_raw_charge=65.0, vn1_raw_charge=68.0,
            vn0_status=0, vn1_status=512, views=v6_sr,
        ))
        self.assertFalse(d_w1.blinded)
        self.assertNotEqual(d_w1.cr_flags_mask & FLAG_IS_W1_PROMPT2H, 0)

        # ALL verify_stored_row_safe_v31 breach paths + positive safe-row check
        d_blind = evaluate_noredq_blinding_v31(EventInput6ViewV31(
            is_mc=False, run=22132, dist_coll=0, vn0_raw_charge=0.5, vn1_raw_charge=0.5,
            vn0_status=0, vn1_status=0, views=v6_sr,
        ))
        breaches = [
            (False, 0, 0, None),
            (False, 22132, FLAG_BAD_BCID_3564, None),
            (False, 22132, FLAG_IS_COLL | FLAG_DEAD_VN_HV | FLAG_IS_W1_PROMPT2H, None),
            (False, 22132, FLAG_IS_COLL | FLAG_DEAD_VN_HV | FLAG_IS_W2_NEGMIRROR, None),
            (False, 20667, FLAG_IS_COLL | FLAG_IS_W1_PROMPT2H, None),  # dead HV run without bit!
            (False, 22132, FLAG_IS_COLL | FLAG_IN_UNION_EMAX, None),
            (False, 22132, FLAG_IS_COLL | FLAG_IS_NONCOLL_VALID, None),
            (False, 22132, FLAG_IS_MC, None),
            (False, 22132, FLAG_IS_COLL | FLAG_IS_W1_PROMPT2H, d_blind),
        ]
        ctr = BlindingAuditCountersV31()
        for b_mc, b_run, b_flags, b_dec in breaches:
            self.assertFalse(verify_stored_row_safe_v31(b_mc, b_run, b_flags, b_dec, ctr))
        self.assertEqual(ctr.blinding_leaked_data_2526, len(breaches))
        # Positive safe-row check (verified W1 on colliding 2026 run)
        ctr_ok = BlindingAuditCountersV31()
        self.assertTrue(verify_stored_row_safe_v31(False, 22132, FLAG_IS_COLL | FLAG_IN_UNION_EMAX | FLAG_IS_W1_PROMPT2H, d_w1, ctr_ok))
        self.assertEqual(ctr_ok.blinding_leaked_data_2526, 0)

    def test_worker_split_lock_block_c_spd_and_timing_guards(self) -> None:
        # Worker --dataset-split exit-2 lock (incl. run==8248)
        for sp, is_mc, r in (
            ("mc", False, 16500),
            ("data2224", True, 200082),
            ("data2224", False, 8248),
            ("data2224", False, 17231),
            ("data2224", False, 0),
            ("data2526", False, 17230),
            ("data2526", True, 22132),
            ("bogus", False, 16500),
        ):
            with self.assertRaises(SystemExit) as cm:
                assert_event_matches_dataset_split(sp, is_mc, r)
            self.assertEqual(cm.exception.code, 2)

        assert_event_matches_dataset_split("mc", True, 200082)
        assert_event_matches_dataset_split("data2224", False, 16500)
        assert_event_matches_dataset_split("data2526", False, 22132)

        # _verify_block_c_and_spd: valid SPD passes, wrong length / NaN / non-SPD fail closed
        c_spd = np.diag([1.0, 2.0, 1e-4, 1e-4, 1e-5])
        c15_ok = [float(c_spd[r, c]) for r in range(5) for c in range(r, 5)]
        n3, npd = _verify_block_c_and_spd(
            [0], [1], [0.0] * 5, c15_ok, [0.0] * 5, [0.0] * 25, [0.0] * 15, [0.0] * 30, [0.0] * 90
        )
        self.assertEqual((n3, npd), (1, 1))
        with self.assertRaises(RuntimeError):
            _verify_block_c_and_spd([0], [1], [0.0] * 4, c15_ok, [0.0] * 5, [0.0] * 25, [0.0] * 15, [0.0] * 30, [0.0] * 90)
        c15_bad = list(c15_ok)
        c15_bad[0] = -1.0  # non-SPD
        with self.assertRaises(RuntimeError):
            _verify_block_c_and_spd([0], [1], [0.0] * 5, c15_bad, [0.0] * 5, [0.0] * 25, [0.0] * 15, [0.0] * 30, [0.0] * 90)
        # NaN in Block C state or covariance MUST fail closed!
        with self.assertRaises(RuntimeError):
            _verify_block_c_and_spd([0], [1], [NAN, 0.0, 0.0, 0.0, 0.0], c15_ok, [0.0] * 5, [0.0] * 25, [0.0] * 15, [0.0] * 30, [0.0] * 90)
        c15_nan = list(c15_ok)
        c15_nan[3] = NAN
        with self.assertRaises(RuntimeError):
            _verify_block_c_and_spd([0], [1], [0.0] * 5, c15_nan, [0.0] * 5, [0.0] * 25, [0.0] * 15, [0.0] * 30, [0.0] * 90)

        # _extract_lead_views_and_timing: negative pz0 rejected & NaN xy_vn blocks calibrated W1
        fake_cal = mock.Mock()
        fake_cal.has_run.return_value = True
        fake_cal.calibrate_view.return_value = (True, False, True, 0.0, True, 0.0, 6, 10.0, 0.0, 0.0)
        meta = {
            "pmt_status": [0] * 14, "pmt_bcid": [0.0] * 14, "pmt_trig": [0.0] * 14,
            "pmt_loc": [0.0] * 12, "pmt_q_raw": [60.0] * 14,
        }
        views6, _, _, _ = _extract_lead_views_and_timing(
            22132,
            [0], [0], [0.1], [0.1], [-100.0],  # pz0 < 0!
            [0.0], [0.0], [10.0], [0.0], [0.0], [2300.0], [50.0], [50.0],
            [], meta, fake_cal, None, None,
        )
        self.assertFalse(views6[1].valid_vn0_cal)
        self.assertTrue(math.isnan(views6[1].theta_mrad))

        # 3ST-only Cat-B 4ST track (cid=4, z0=10.0 >= -1500) & cid=0 with 30 NaN t3_ift6 fallback to t3_pb_state5
        fake_cal.calibrate_view.return_value = (True, True, True, 0.1, True, -0.1, 6, 10.0, 0.0, 0.0)
        views_cb, _, _, _ = _extract_lead_views_and_timing(
            22132,
            [0, 4], [0, 0], [1.0, 1.0], [-0.5, -0.5], [100.0, 100.0],
            [5.0, 5.0], [-5.0, -5.0], [10.0, 10.0], [20.0, 20.0], [-15.0, -15.0], [2300.0, 2300.0],
            [25.0, 25.0], [25.0, 25.0],
            [NAN] * 30, meta, fake_cal, None, None,
            t3_s1_state5=[5.0, -5.0, 0.01, -0.005, 0.01],
            t3_pb_state5=[-11.5, 3.25, 0.01, -0.005, 0.01],
        )
        self.assertTrue(math.isfinite(views_cb[1].r_vn_mm) and views_cb[1].valid_vn0_cal)
        self.assertTrue(math.isfinite(views_cb[4].r_vn_mm) and views_cb[4].valid_vn0_cal)

        # compute_uid64 & infer_era_id sanity
        u = compute_uid64(5002, 7, 123)
        self.assertEqual((u >> 44) & 0xFFFF, 5002)
        self.assertEqual((u >> 26) & 0x3FFFF, 7)
        self.assertEqual(u & 0x3FFFFFF, 123)
        self.assertEqual(infer_era_id(8500, False), 0)
        self.assertEqual(infer_era_id(16500, False), 2)
        self.assertEqual(infer_era_id(22132, False), 3)

        # _load_meta_file keys by (run, event_id) and rejects run mismatch
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "meta.json"
            mp.write_text(json.dumps({"run": 22132, "events": {"101": {"run": 22132, "uid64": 99}}}), encoding="utf-8")
            loaded = _load_meta_file(mp)
            self.assertIn((22132, 101), loaded)
            self.assertEqual(loaded[(22132, 101)]["uid64"], 99)
            mp_bad = Path(td) / "meta_bad.json"
            mp_bad.write_text(json.dumps({"events": {"22132:101": {"run": 16500, "uid64": 1}}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                _load_meta_file(mp_bad)
            # _load_meta_ordered_file preserves intra-RDO duplicate event_ids in exact entry order (FLUKA x50)
            mp_ord = Path(td) / "meta_ord.json"
            mp_ord.write_text(
                json.dumps({"run": 210012, "events_ordered": [{"run": 210012, "event_id": 7, "uid64": 10}, {"run": 210012, "event_id": 7, "uid64": 11}]}),
                encoding="utf-8",
            )
            ord_list = _load_meta_ordered_file(mp_ord)
            self.assertIsNotNone(ord_list)
            assert ord_list is not None
            self.assertEqual([x["uid64"] for x in ord_list], [10, 11])
            self.assertIsNone(_load_meta_ordered_file(mp))


class TestExactSt123CompactIdOverlap(unittest.TestCase):
    """Gate C2: Exact sorted-set intersection on uint64_t compact silicon cluster IDs."""

    def test_overlap_handles_unsorted_duplicates_and_zeros(self) -> None:
        ids3 = [105, 101, 103, 101, 0, 107, 109, 111, 113, 115, 117, 119]
        ids4 = [119, 117, 115, 113, 111, 109, 107, 201, 202, 0]
        m = compute_st123_overlap(ids3, ids4)
        self.assertEqual(m["n3"], 10)
        self.assertEqual(m["n4"], 9)
        self.assertEqual(m["n_shared"], 7)
        self.assertAlmostEqual(float(m["f3to4"]), 0.7, places=12)
        self.assertAlmostEqual(float(m["f4to3"]), 7.0 / 9.0, places=12)
        self.assertAlmostEqual(float(m["jaccard"]), 7.0 / 12.0, places=12)


class TestGateA2NoRedQTraceDurationLock(unittest.TestCase):
    """Gate A2: Full AST + raw-source scan + runtime Schema 23201 branch assertion."""

    def test_runtime_schema_lock_rejects_all_forbidden_and_accepts_schema23201(self) -> None:
        valid_branches = sorted(SCHEMA_23201_ALLOWED_BRANCHES)
        assert_schema_23201_noredq(valid_branches, enforce_allowlist=True)
        # noredq audit metadata is allowed when allowlist not enforced
        assert_schema_23201_noredq(["uid64", "noredq_schema_verified", "cl_width", "half_width_u_mm"])

        forbidden_cases = (
            "VetoNu_total_" + "red" + "uced_charge",
            "vn0_" + "red" + "_q",
            "vn0_" + "q_" + "red",
            "vn0_" + "q" + "red",
            "vn0_" + "red" + "q",
            "vn0_" + "re" + "int_charge",
            "fallback" + "vetonu_q",
            "raw_" + "wave" + "form_adc",
            "pmt_" + "wave_" + "adc",
            "raw_" + "wave",
            "trig_" + "wf" + "m",
            "pmt_" + "wid" + "th",
            "vetonu_" + "wid" + "th",
            "VetoNu0_" + "wid" + "th",
            "vn0_" + "wid" + "th",
            "Timing0_" + "wid" + "th",
        )
        for bad_col in forbidden_cases:
            with self.assertRaises(RuntimeError, msg=f"Failed to reject forbidden column {bad_col!r}"):
                assert_schema_23201_noredq(valid_branches + [bad_col])

        # Unknown branch rejected when enforce_allowlist=True
        with self.assertRaises(RuntimeError):
            assert_schema_23201_noredq(valid_branches + ["unexpected_mystery_branch"], enforce_allowlist=True)

    def test_static_ast_and_raw_source_scan_zero_forbidden_tokens(self) -> None:
        forbidden = (
            "red" + "uced_charge",
            "q0_" + "red",
            "q1_" + "red",
            "q_" + "red",
            "re" + "int",
            "wave" + "form",
            "raw_" + "wave",
            "wave_" + "adc",
            "pmt_" + "wid" + "th",
            "vetonu_" + "wid" + "th",
            "vetonu0_" + "wid" + "th",
            "vetonu1_" + "wid" + "th",
            "vn0_" + "wid" + "th",
            "timing0_" + "wid" + "th",
            "Wave" + "formReconstructionCfg",
            "NtupleDumper" + "AlgCfg",
        )
        py_files = (
            SCRIPTS_DIR / "s232_athena_quad_reco.py",
            SCRIPTS_DIR / "s232_worker_compact_microvault.py",
            SCRIPTS_DIR / "submit_s232_condor.py",
        )
        cpp_files = (
            FRAMEWORK_DIR / "include" / "S232BlindingAndIdGuard.h",
            FRAMEWORK_DIR / "s232_athena_pkg" / "S232RichIftDump" / "S232RichIftDumpAlg.h",
            FRAMEWORK_DIR / "s232_athena_pkg" / "S232RichIftDump" / "S232RichIftDumpAlg.cxx",
        )
        for fp in py_files:
            self.assertTrue(fp.is_file(), f"Missing {fp}")
            src = fp.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(fp))
            doc_ids = _collect_docstring_const_ids(tree)
            exempt: set[int] = set()
            if fp.name == "s232_worker_compact_microvault.py":
                for top in tree.body:
                    if (
                        isinstance(top, ast.AnnAssign)
                        and isinstance(top.target, ast.Name)
                        and top.target.id == "_FORBIDDEN_SCHEMA23201_TOKENS"
                        and top.value is not None
                    ):
                        for sub in ast.walk(top.value):
                            exempt.add(id(sub))

            # 1. Full AST identifier & folded-string check (ALL identifier node types!)
            for node in ast.walk(tree):
                if id(node) in exempt:
                    continue
                ident_names: list[str] = []
                if isinstance(node, ast.Name):
                    ident_names.append(node.id)
                elif isinstance(node, ast.Attribute):
                    ident_names.append(node.attr)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    ident_names.append(node.name)
                elif isinstance(node, ast.arg):
                    ident_names.append(node.arg)
                elif isinstance(node, ast.alias):
                    ident_names.append(node.name)
                    if node.asname:
                        ident_names.append(node.asname)
                elif isinstance(node, ast.keyword) and node.arg:
                    ident_names.append(node.arg)
                for ident in ident_names:
                    for tok in forbidden:
                        self.assertNotIn(tok.lower(), ident.lower(), f"Forbidden ident {ident!r} in {fp.name}")

                if id(node) in doc_ids:
                    continue
                folded = _fold_string_expr(node)
                if folded:
                    for tok in forbidden:
                        self.assertNotIn(tok.lower(), folded.lower(), f"Forbidden str {folded!r} in {fp.name}")

            # 2. Raw Python source check (catches comments & docstrings too!)
            raw_low = src.lower()
            for tok in forbidden:
                self.assertNotIn(tok.lower(), raw_low, f"Forbidden raw-source token {tok!r} in {fp.name}")

        for fp in cpp_files:
            self.assertTrue(fp.is_file(), f"Missing {fp}")
            low = fp.read_text(encoding="utf-8").lower()
            for tok in forbidden[:14]:
                self.assertNotIn(tok.lower(), low, f"Forbidden C++ token {tok!r} in {fp.name}")


class TestActsPlanarJacobianAndAlignSignConventions(unittest.TestCase):
    """Gate B1 & C1: Exact analytic 5x5 Jacobian, Stage-16 cov rescaling SPD, and finite-angle SE(3) parity."""

    @staticmethod
    def _acts_to_planar(b: np.ndarray) -> np.ndarray:
        l0, l1, ph, th, qop = b
        x_f = l1
        y_f = l0
        tx = -(math.cos(th) / math.sin(th)) / math.cos(ph)
        ty = math.tan(ph)
        return np.array([x_f, y_f, tx, ty, qop], dtype=np.float64)

    @staticmethod
    def _acts_to_planar_jac(b: np.ndarray) -> np.ndarray:
        _, _, ph, th, _ = b
        s_th, c_th = math.sin(th), math.cos(th)
        s_ph, c_ph = math.sin(ph), math.cos(ph)
        cot_th = c_th / s_th
        sec_ph = 1.0 / c_ph
        tan_ph = s_ph * sec_ph
        J = np.zeros((5, 5), dtype=np.float64)
        J[0, 1] = 1.0
        J[1, 0] = 1.0
        J[2, 2] = -cot_th * sec_ph * tan_ph
        J[2, 3] = (1.0 / (s_th * s_th)) * sec_ph
        J[3, 2] = sec_ph * sec_ph
        J[4, 4] = 1.0
        return J

    @staticmethod
    def _planar_to_acts(x: np.ndarray) -> np.ndarray:
        xf, yf, tx, ty, qop = x
        inv_n = 1.0 / math.sqrt(1.0 + tx * tx + ty * ty)
        dx_a, dy_a, dz_a = inv_n, ty * inv_n, -tx * inv_n
        return np.array([yf, xf, math.atan2(dy_a, dx_a), math.acos(max(-1.0, min(1.0, dz_a))), qop], dtype=np.float64)

    def test_exact_analytic_5x5_jacobian_and_roundtrip(self) -> None:
        rng = np.random.default_rng(232)
        # Exact binary64 power-of-2 step avoids rounding mismatch when computing (bp - bm)
        eps = 2.0 ** -20
        for _ in range(25):
            x = np.array([
                rng.uniform(-90.0, 90.0),
                rng.uniform(-90.0, 90.0),
                rng.uniform(-0.05, 0.05),
                rng.uniform(-0.05, 0.05),
                rng.uniform(-0.04, 0.04),
            ])
            b = self._planar_to_acts(x)
            x_rt = self._acts_to_planar(b)
            self.assertLess(float(np.max(np.abs(x_rt - x))), 1.0e-13)

            J_ana = self._acts_to_planar_jac(b)
            J_fd = np.zeros((5, 5), dtype=np.float64)
            for j in range(5):
                bp, bm = b.copy(), b.copy()
                bp[j] += eps
                bm[j] -= eps
                J_fd[:, j] = (self._acts_to_planar(bp) - self._acts_to_planar(bm)) / (bp[j] - bm[j])
            self.assertLess(float(np.max(np.abs(J_ana - J_fd))), 1.0e-10)

    def test_finite_angle_6dof_se3_roundtrip_and_tangent_signs(self) -> None:
        """Exact finite-angle SE(3) R = Rz@Ry@Rx active/inverse round-trip (< 1e-12) + exact §2.2 tangent signs."""
        z0 = -1860.15
        p0 = np.array([0.0, 0.0, z0], dtype=np.float64)

        def _rot(drx: float, dry: float, drz: float) -> np.ndarray:
            cx, sx = math.cos(drx), math.sin(drx)
            cy, sy = math.cos(dry), math.sin(dry)
            cz, sz = math.cos(drz), math.sin(drz)
            Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
            Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
            Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
            return Rz @ Ry @ Rx

        def _eval_res(alpha: np.ndarray, x: float, y: float, tx: float, ty: float) -> np.ndarray:
            dx0, dy0, dz0, drx, dry, drz = alpha
            R = _rot(drx, dry, drz)
            t_vec = np.array([dx0, dy0, dz0], dtype=np.float64)
            d_tr = np.array([tx, ty, 1.0], dtype=np.float64)
            p_base = np.array([x, y, z0], dtype=np.float64)
            n_mod = R[:, 2]
            dz_hit = -float(n_mod @ (p_base - p0 - t_vec)) / float(n_mod @ d_tr)
            p_hit = p_base + dz_hit * d_tr
            q_mod = p0 + R.T @ (p_hit - p0 - t_vec)
            # Active transform applied back to q_mod MUST recover p_hit to < 1e-12!
            p_rec = p0 + t_vec + R @ (q_mod - p0)
            self.assertLess(float(np.max(np.abs(p_rec - p_hit))), 1.0e-12)
            self.assertLess(abs(q_mod[2] - z0), 1.0e-12)
            # Cancellation-free displacement dq = q_mod - p_base = (R^T - I)(p_base - p0) + R^T (dz_hit*d_tr - t_vec)
            dq = (R.T - np.eye(3)) @ (p_base - p0) + R.T @ (dz_hit * d_tr - t_vec)
            return dq[:2]

        # 1. Finite-angle large misalignment round-trip (±25 mm dz, ±70 mrad ry, ±3.5 mrad rz)
        for sign in (+1.0, -1.0):
            alpha_big = sign * np.array([0.127, -0.140, 25.0, -0.023, 0.070, 0.0035], dtype=np.float64)
            R_big = _rot(alpha_big[3], alpha_big[4], alpha_big[5])
            self.assertLess(float(np.max(np.abs(R_big @ R_big.T - np.eye(3)))), 1.0e-15)
            self.assertAlmostEqual(float(np.linalg.det(R_big)), 1.0, places=15)
            for x, y, tx, ty in ((45.0, -30.0, 0.015, -0.022), (-60.0, 50.0, -0.018, 0.019)):
                _eval_res(alpha_big, x, y, tx, ty)

        # 2. Cancellation-free central FD Jacobian at alpha=0 matches arch_plan_stage232.md §2.2 to < 1e-11
        eps = 2.0 ** -22
        for x, y, tx, ty in ((45.0, -30.0, 0.015, -0.022), (-60.0, 50.0, -0.018, 0.019)):
            J_fd = np.zeros((2, 6), dtype=np.float64)
            for j in range(6):
                ap = np.zeros(6)
                am = np.zeros(6)
                ap[j] = eps
                am[j] = -eps
                J_fd[:, j] = (_eval_res(ap, x, y, tx, ty) - _eval_res(am, x, y, tx, ty)) / (2.0 * eps)
            J_exact = np.array([
                [-1.0, 0.0, tx, y * tx, -x * tx, +y],
                [0.0, -1.0, ty, y * ty, -x * ty, -x],
            ], dtype=np.float64)
            self.assertLess(float(np.max(np.abs(J_fd - J_exact))), 1.0e-11)


class TestQuadRecoAndCondorContracts(unittest.TestCase):
    """Verify real production contracts in s232_athena_quad_reco.py & submit_s232_condor.py."""

    def test_quad_reco_sqlite_tuple_geom_and_input_guards(self) -> None:
        # Hashable 1-tuple required by Athena 24.0.41 IOVDbSvcConfig.getSqliteContent (@functools.cache)
        self.assertIsInstance(ALIGN_SQLITE_FOLDERS, tuple)
        self.assertEqual(ALIGN_SQLITE_FOLDERS, ("/Tracker/Align",))
        self.assertIsInstance(hash(ALIGN_SQLITE_FOLDERS), int)

        # Geometry mapping & override
        self.assertEqual(_resolve_geom_and_cond("TI12Data03", False, ""), ("FASERNU-03", "OFLCOND-FASER-04"))
        self.assertEqual(_resolve_geom_and_cond("TI12DataCaloNu", False, ""), ("FASERNU-CALONU", "OFLCOND-FASER-CALONU"))
        self.assertEqual(_resolve_geom_and_cond("TI12MC04", True, "CUSTOM-TAG"), ("FASERNU-04", "CUSTOM-TAG"))
        with self.assertRaises(ValueError):
            _resolve_geom_and_cond("TI12BOGUS", False, "")

        # data_raw25 enforces RAW25_MIN_WAVE_RANGE_RUN = 19635
        self.assertEqual(RAW25_MIN_WAVE_RANGE_RUN, 19635)
        _validate_reco_inputs("data_raw25", ["/eos/experiment/faser/raw/2025/019635/Faser-Physics-019635-00010.raw"])
        with self.assertRaises(ValueError):
            _validate_reco_inputs("data_raw25", ["/eos/experiment/faser/raw/2025/019634/Faser-Physics-019634-00010.raw"])

        # data_xaod rejects KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS
        self.assertEqual(QUAD_CORRUPT_XAODS, KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS)
        for bad_bn in sorted(QUAD_CORRUPT_XAODS):
            with self.assertRaises(ValueError):
                _validate_reco_inputs("data_xaod", [f"root://eospublic.cern.ch//eos/experiment/faser/rec/{bad_bn}"])

    def test_dataset_split_fail_closed_exits_2(self) -> None:
        bad_cases = [
            ("mc", {"job_id": "bad1", "is_mc": False, "run": 16500}),
            ("mc", {"job_id": "bad2", "is_mc": True, "run": 200082, "inputs": ["/eos/experiment/faser/rec/2024/Faser-Physics-016500-00001-xAOD.root"]}),
            ("data2224", {"job_id": "bad3", "is_mc": False, "run": 8248}),
            ("data2224", {"job_id": "bad4", "is_mc": False, "run": 17231}),
            ("data2224", {"job_id": "bad4b", "is_mc": False, "run": 0}),
            ("data2224", {"job_id": "bad4c", "is_mc": False, "run": 16500, "inputs": ["/eos/experiment/faser/rec/2026/p0015/022132/Faser-Physics-022132-00001-p0015-xAOD.root"]}),
            ("data2526", {"job_id": "bad5", "is_mc": False, "run": 17230}),
            ("data2526", {"job_id": "bad5b", "is_mc": False, "run": 0}),
            ("data2526", {"job_id": "bad5c", "is_mc": False, "run": 22132, "inputs": ["/eos/experiment/faser/rec/2024/r0022/016500/Faser-Physics-016500-00001-r0022-xAOD.root"]}),
            ("data2526", {"job_id": "bad6", "is_mc": True, "run": 22132}),
            ("unknown", {"job_id": "bad7", "is_mc": False, "run": 16500}),
        ]
        for split, job in bad_cases:
            with self.assertRaises(SystemExit) as cm:
                assert_job_matches_split(job, split)
            self.assertEqual(cm.exception.code, 2, f"Expected exit(2) for {split} / {job}")

        # _validate_wave_split exit-2 lock
        for bad_w, bad_sp in (
            ("wave1_data2224", "data2526"),
            ("wave1_data2526", "data2224"),
            ("wave1_raw25", "mc"),
            ("wave1_mc_core", "data2224"),
        ):
            with self.assertRaises(SystemExit) as cm:
                _validate_wave_split(bad_w, bad_sp)
            self.assertEqual(cm.exception.code, 2)

        assert_job_matches_split({"job_id": "ok_mc", "is_mc": True, "run": 200082, "inputs": ["/eos/experiment/fasernu-data0/faser/sim/mc24/genie/200082/rdo/s0014/a.root"]}, "mc")
        assert_job_matches_split({"job_id": "ok_24", "is_mc": False, "run": 16500, "inputs": ["/eos/experiment/faser/rec/2024/r0022/016500/Faser-Physics-016500-00001-r0022-xAOD.root"]}, "data2224")
        assert_job_matches_split({"job_id": "ok_26", "is_mc": False, "run": 22132, "inputs": ["/eos/experiment/faser/rec/2026/p0015/022132/Faser-Physics-022132-00001-p0015-xAOD.root"]}, "data2526")

    def test_rewrite_align_catalog_and_worker_script_non_collision(self) -> None:
        xml_in = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<POOLFILECATALOG>\n'
            '  <File ID="11111111-2222-3333-4444-555555555555">\n'
            '    <physical><pfn filetype="ROOT_All" name="/eos/home-x/xcheng/FASER/nu_muAnalysis/workbook/stage232_study/align/FASER-S232_2022_Align.pool.root"/></physical>\n'
            '  </File>\n'
            '  <File ID="AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE">\n'
            '    <physical><pfn filetype="ROOT_All" name="FASER-S232_2026_Align.pool.root"/></physical>\n'
            '  </File>\n'
            '</POOLFILECATALOG>\n'
        )
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "FASER-S232_2022_Align.pool.root").write_bytes(b"ok")
            (Path(td) / "FASER-S232_2026_Align.pool.root").write_bytes(b"ok")
            xml_out = rewrite_align_catalog_pfns(xml_in, td, verify_exists=True)
            self.assertIn('ID="11111111-2222-3333-4444-555555555555"', xml_out)
            self.assertIn(f'name="{td}/FASER-S232_2022_Align.pool.root"', xml_out)
            self.assertNotIn("/eos/", xml_out)
            with self.assertRaises(RuntimeError):
                rewrite_align_catalog_pfns("<POOLFILECATALOG/>", td)

        # Worker script preserves PoolFileCatalog.xml separation & exact strict assertions
        wsh = render_worker_script(Path("/eos/home-x/xcheng/tmp_s232"), "data2526", "root://eoshome-x.cern.ch//ov.tar.zst")
        self.assertIn('--out-catalog "$WORK_DIR/PoolFileCatalog.xml"', wsh)
        self.assertIn('--align-catalog "$ALIGN_DIR/s232_align_PoolFileCatalog.xml"', wsh)
        self.assertIn('Reading folder /Tracker/Align from sqlite', wsh)
        self.assertIn('--dataset-split "data2526"', wsh)
        self.assertIn('data_2526_sr_rows', wsh)
        self.assertIn('libFaserActsGeometryLib.so', wsh)

    def test_mc_dataset_ids_gen_sizing_and_fluka_split(self) -> None:
        # Disjoint dataset_id allocation (zero collision across GENIE/FLUKA/NH/MuonGun/MFIS/CaloNuNH)
        ids = {
            _dataset_id_for_mc(200082, SAMPLE_KIND_GENIE_NOM),
            _dataset_id_for_mc(210012, SAMPLE_KIND_FLUKA),
            _dataset_id_for_mc(100090, SAMPLE_KIND_NH),
            _dataset_id_for_mc(100049, SAMPLE_KIND_MUONGUN),
            _dataset_id_for_mc(294002, SAMPLE_KIND_MFIS),
            _dataset_id_for_mc(294003, SAMPLE_KIND_MFIS),
            _dataset_id_for_mc(294010, SAMPLE_KIND_CALONU_NH),
        }
        self.assertEqual(len(ids), 7)

        # build_mc_gen_jobs matches §3.1: 40x1000 CaloNu NH + 40x2000 MC04 MFIS + 20x2000 CaloNu MFIS
        gen_jobs = build_mc_gen_jobs()
        nh_jobs = [j for j in gen_jobs if j["input_mode"] == "calonu_nh_gen"]
        mf_mc04 = [j for j in gen_jobs if j["input_mode"] == "mfis_gen" and j["geom"] == "TI12MC04"]
        mf_cn = [j for j in gen_jobs if j["input_mode"] == "mfis_gen" and j["geom"] == "TI12MCCaloNu"]
        self.assertEqual(len(nh_jobs), 40)
        self.assertEqual(sum(j["nevents"] for j in nh_jobs), 40000)
        self.assertEqual(len(mf_mc04), 40)
        self.assertEqual(sum(j["nevents"] for j in mf_mc04), 80000)
        self.assertEqual(len(mf_cn), 20)
        self.assertEqual(sum(j["nevents"] for j in mf_cn), 40000)
        self.assertTrue(all(j["run"] == 294003 and j["dataset_id"] == 5003 for j in mf_cn))

        # FLUKA deterministic entry-bounds partitioner guarantees strictly 1 RDO/job AND preserves intra-RDO x50 duplicate event_ids!
        fl_rows = [
            (5, 10, {"uid64": 1}), (6, 10, {"uid64": 2}), (90, 50, {"uid64": 3}),
            (105, 10, {"uid64": 4}), (150, 40, {"uid64": 5}),
        ]
        grps = _partition_fluka_rows_by_entry_bounds(fl_rows, [100, 100])
        self.assertEqual(len(grps), 2)
        self.assertEqual([loc for loc, _ in grps[0]], [5, 6, 90])
        self.assertEqual([m["uid64"] for _, m in grps[0]], [1, 2, 3])
        self.assertEqual([m["event_id"] for _, m in grps[0]], [10, 10, 50])
        self.assertEqual([loc for loc, _ in grps[1]], [5, 50])
        self.assertEqual([m["uid64"] for _, m in grps[1]], [4, 5])
        with self.assertRaises(RuntimeError):
            _partition_fluka_rows_by_entry_bounds([(250, 1, {"uid64": 9})], [100, 100])
        with self.assertRaises(RuntimeError):
            _partition_fluka_rows_by_entry_bounds([(5, 10, {"uid64": 1}), (5, 11, {"uid64": 2})], [100, 100])

    def test_corrupt_xaod_filter_and_schedd_policy(self) -> None:
        in_paths = [
            "root://eospublic.cern.ch//eos/experiment/faser/rec/2026/p0015/022311/Faser-Physics-022311-00081-p0015-xAOD.root",
            "root://eospublic.cern.ch//eos/experiment/faser/rec/2026/p0015/022311/Faser-Physics-022311-00082-p0015-xAOD.root",
            "root://eospublic.cern.ch//eos/experiment/faser/rec/2024/r0022/015024/Faser-Physics-015024-00309-r0022-xAOD.root",
        ]
        kept, skipped = filter_known_corrupt_xaods(in_paths)
        self.assertEqual(len(kept), 1)
        self.assertEqual(set(skipped), set(KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS))

        # Deterministic sorted check of ALL blacklisted schedds + unknown schedd
        for bad_s in sorted(BLACKLISTED_SCHEDDS):
            with self.assertRaises(RuntimeError):
                query_healthy_tier1_schedds([bad_s], live_check=False)
        with self.assertRaises(RuntimeError):
            query_healthy_tier1_schedds(["bigbird999.cern.ch"], live_check=False)

        # Live duty >= 0.65 rejected, high-duty explicitly requested schedd rejected, condor_status error rejected
        fake_out = (
            "bigbird19.cern.ch 10 20 0.25\n"
            "bigbird22.cern.ch 5 10 0.80\n"
            "bigbird12.cern.ch 2 4 0.15\n"
        )
        fake_res = mock.Mock(returncode=0, stdout=fake_out, stderr="")
        with mock.patch("subprocess.run", return_value=fake_res):
            healthy = query_healthy_tier1_schedds(None, max_duty=0.65, live_check=True)
            self.assertEqual(healthy, ["bigbird12.cern.ch", "bigbird19.cern.ch"])
            self.assertTrue(all(s in HEALTHY_TIER1_SCHEDDS for s in healthy))
            with self.assertRaises(RuntimeError):
                query_healthy_tier1_schedds(["bigbird22.cern.ch"], max_duty=0.65, live_check=True)

        fail_res = mock.Mock(returncode=1, stdout="", stderr="collector timeout")
        with mock.patch("subprocess.run", return_value=fail_res):
            with self.assertRaises(RuntimeError):
                query_healthy_tier1_schedds(None, max_duty=0.65, live_check=True)


@unittest.skipUnless(
    os.environ.get("S232_RUN_INTEGRATION_TESTS") == "1",
    "Set S232_RUN_INTEGRATION_TESTS=1 after review approval to run C++ header & ROOT parity checks",
)
class TestS232CppHeaderAndWorkerIntegration(unittest.TestCase):
    """Post-review integration tests: C++ S232BlindingAndIdGuard.h multi-scenario parity & worker firewall."""

    def test_cpp_blinding_and_id_guard_compiles_and_passes(self) -> None:
        inc_dir = FRAMEWORK_DIR / "include"
        cpp_src = r"""
#include "S232BlindingAndIdGuard.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

static S231Blinding::TrackView makeView(double pz, double rm, bool cal, double dt0, double dt1) {
    S231Blinding::TrackView v{};
    v.valid = true; v.longTracks = 1; v.pz0GeV = pz;
    v.rMaxS123Mm = rm; v.rMaxAllMm = rm + 1.0; v.rIftMm = rm; v.rVnMm = rm + 5.0; v.thetaMrad = 8.0;
    v.hasCalibratedTime = cal; v.validDownRef = cal;
    v.validVn0Cal = cal; v.dt0Ns = dt0; v.validVn1Cal = cal; v.dt1Ns = dt1;
    return v;
}

int main() {
    using namespace S231Blinding;
    using namespace S232Blinding;

    // 1. Any single view among all 6 in E_max blocks run=22132
    for (size_t k = 0; k < kNumTrackViews; ++k) {
        EventInput6View ev{};
        ev.isMC = false; ev.run = 22132u; ev.distColl = 0;
        ev.vn0RawCharge = 0.5f; ev.vn1RawCharge = 0.5f; ev.vn0Status = 0; ev.vn1Status = 0;
        for (size_t i = 0; i < kNumTrackViews; ++i) ev.views[i] = makeView(45.0, 120.0, false, 0.0, 0.0);
        ev.views[k] = makeView(300.0, 60.0, true, 0.0, 0.0);
        BlindingAuditCounters ctr{};
        auto dec = evaluateAndAudit6View(ev, ctr);
        assert(dec.blinded && dec.inUnionEmax && ctr.nBlockedData2526 == 1ULL && ctr.blindingLeakedData2526 == 0ULL);
    }

    // 2. W1 & W2 valid across all 6 views allowed; dead HV & BCID -3564 blocked
    EventInput6View evW1{};
    evW1.isMC = false; evW1.run = 22132u; evW1.distColl = 0;
    evW1.vn0RawCharge = 65.0f; evW1.vn1RawCharge = 68.0f; evW1.vn0Status = 0; evW1.vn1Status = 512;
    for (size_t i = 0; i < kNumTrackViews; ++i) evW1.views[i] = makeView(300.0, 60.0, true, 0.0, 0.0);
    auto dW1 = evaluate6View(evW1);
    assert(!dW1.blinded && dW1.isW1Prompt2H);

    EventInput6View evDead = evW1; evDead.run = 20667u;
    assert(evaluate6View(evDead).blinded);
    EventInput6View evBcid = evW1; evBcid.distColl = -3564;
    assert(evaluate6View(evBcid).blinded);

    EventInput6View evW2 = evW1;
    for (size_t i = 0; i < kNumTrackViews; ++i) evW2.views[i] = makeView(300.0, 60.0, true, -10.0, -12.0);
    auto dW2 = evaluate6View(evW2);
    assert(!dW2.blinded && dW2.isW2NegMirror);

    // 3. Exact St1-3 compact ID overlap
    const uint64_t ids3[] = {105, 101, 103, 101, 0, 107, 109, 111, 113, 115, 117, 119};
    const uint64_t ids4[] = {119, 117, 115, 113, 111, 109, 107, 201, 202, 0};
    auto ov = computeSt123Overlap(ids3, 12, ids4, 10);
    assert(ov.n3 == 10 && ov.n4 == 9 && ov.nShared == 7 && passesSt123MatchGate(ov));
    assert(std::abs(ov.f3to4 - 0.7) < 1e-12);

    // 4. Schema 23201 NoRedQ & wildcard non-silicon width lock
    assertSchema23201NoRedQ({"uid64", "trk_s123_ids", "cl_width", "half_width_u_mm", "t3_s1_cov15"});
    const std::vector<std::string> badCols = {
        std::string("VetoNu_") + "red" + "uced_charge",
        std::string("vn0_") + "wid" + "th",
        std::string("vn0_") + "q_" + "red",
        std::string("raw_") + "wave",
    };
    for (const auto& bc : badCols) {
        bool caught = false;
        try { assertSchema23201NoRedQ({"uid64", bc}); } catch (const std::runtime_error&) { caught = true; }
        assert(caught);
    }
    std::cout << "CPP_S232_BLINDING_PASS\n";
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            src_p = Path(td) / "test_s232_guard.cxx"
            bin_p = Path(td) / "test_s232_guard"
            src_p.write_text(cpp_src, encoding="utf-8")
            res_c = subprocess.run(
                ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", f"-I{inc_dir}", str(src_p), "-o", str(bin_p)],
                capture_output=True, text=True,
            )
            self.assertEqual(res_c.returncode, 0, f"g++ failed:\n{res_c.stderr}")
            res_r = subprocess.run([str(bin_p)], capture_output=True, text=True)
            self.assertEqual(res_r.returncode, 0, f"test_s232_guard failed:\n{res_r.stderr}")
            self.assertIn("CPP_S232_BLINDING_PASS", res_r.stdout)

    def test_worker_empty_shard_and_missing_meta_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_r = Path(td) / "empty.root"
            out_j = Path(td) / "empty_audit.json"
            ns = argparse.Namespace(
                job_id="test_emp", dataset_split="data2526", in_rich_raw="",
                write_empty_shard=True, target_meta_json="", calib_dir="",
                out_root=str(out_r), out_json=str(out_j), run=22132, geom="TI12Data05",
                is_mc=False, dataset_id=6500, file_seq=0, sample_kind=0, stream_tag=2,
                wall_s=0.1, cpu_s=0.1,
            )
            aud = compact_microvault_shard(ns)
            self.assertEqual(aud["data_2526_sr_rows"], 0)
            self.assertEqual(aud["blinding_leaked_data_2526"], 0)
            self.assertTrue(out_r.is_file() and out_r.stat().st_size > 0)

            # Missing --target-meta-json on data2526 non-empty shard MUST raise FileNotFoundError!
            ns2 = argparse.Namespace(
                job_id="test_nometa", dataset_split="data2526", in_rich_raw=str(out_r),
                write_empty_shard=False, target_meta_json="", calib_dir="",
                out_root=str(Path(td) / "out2.root"), out_json=str(Path(td) / "out2.json"),
                run=22132, geom="TI12Data05", is_mc=False, dataset_id=6500, file_seq=1,
                sample_kind=0, stream_tag=2, wall_s=0.1, cpu_s=0.1,
            )
            with self.assertRaises(FileNotFoundError):
                compact_microvault_shard(ns2)

            # Row-level missing-meta fail-closed drop on run=22132 & CLI vs tree is_mc exit(2)
            import ROOT
            ROOT.ROOT.DisableImplicitMT()
            raw_1ev = Path(td) / "raw_1ev.root"
            tf_in = ROOT.TFile.Open(str(out_r), "READ")
            tf_1 = ROOT.TFile.Open(str(raw_1ev), "RECREATE")
            wf_c = tf_in.Get("s232_wafer_frames").CloneTree(0)
            ev_c = tf_in.Get("s232_rich_ift").CloneTree(0)
            b_run = array.array("I", [22132])
            b_ev = array.array("Q", [777])
            b_mc = array.array("B", [0])
            ev_c.SetBranchAddress("run", b_run)
            ev_c.SetBranchAddress("event_id", b_ev)
            ev_c.SetBranchAddress("is_mc", b_mc)
            ev_c.Fill()
            wf_c.Write()
            ev_c.Write()
            tf_1.Close()
            tf_in.Close()

            empty_meta = Path(td) / "empty_meta.json"
            empty_meta.write_text(json.dumps({"run": 22132, "events": {}}), encoding="utf-8")
            ns3 = argparse.Namespace(
                job_id="test_drop", dataset_split="data2526", in_rich_raw=str(raw_1ev),
                write_empty_shard=False, target_meta_json=str(empty_meta), calib_dir="",
                out_root=str(Path(td) / "out3.root"), out_json=str(Path(td) / "out3.json"),
                run=22132, geom="TI12Data05", is_mc=False, dataset_id=6500, file_seq=2,
                sample_kind=0, stream_tag=2, wall_s=0.1, cpu_s=0.1,
            )
            aud3 = compact_microvault_shard(ns3)
            self.assertEqual(aud3["n_in"], 1)
            self.assertEqual(aud3["n_out"], 0)
            self.assertEqual(aud3["n_blinded_dropped"], 1)
            self.assertEqual(aud3["data_2526_sr_rows"], 0)

            # CLI --is-mc=True contradicting tree is_mc=0 MUST exit(2)!
            ns4 = argparse.Namespace(
                job_id="test_mc_mismatch", dataset_split="mc", in_rich_raw=str(raw_1ev),
                write_empty_shard=False, target_meta_json="", calib_dir="",
                out_root=str(Path(td) / "out4.root"), out_json=str(Path(td) / "out4.json"),
                run=200082, geom="TI12MC04", is_mc=True, dataset_id=1082, file_seq=0,
                sample_kind=1, stream_tag=0, wall_s=0.1, cpu_s=0.1,
            )
            with self.assertRaises(SystemExit) as cm:
                compact_microvault_shard(ns4)
            self.assertEqual(cm.exception.code, 2)

            # data2224 metadata omitting dist_coll MUST fail loudly (ValueError, NEVER silent 0-row drop!)
            raw_24 = Path(td) / "raw_24.root"
            tf_in2 = ROOT.TFile.Open(str(out_r), "READ")
            tf_24 = ROOT.TFile.Open(str(raw_24), "RECREATE")
            wf_24 = tf_in2.Get("s232_wafer_frames").CloneTree(0)
            ev_24 = tf_in2.Get("s232_rich_ift").CloneTree(0)
            b_r24 = array.array("I", [16500])
            b_e24 = array.array("Q", [888])
            b_m24 = array.array("B", [0])
            ev_24.SetBranchAddress("run", b_r24)
            ev_24.SetBranchAddress("event_id", b_e24)
            ev_24.SetBranchAddress("is_mc", b_m24)
            ev_24.Fill()
            wf_24.Write()
            ev_24.Write()
            tf_24.Close()
            tf_in2.Close()

            meta_24_nodc = Path(td) / "meta_24_nodc.json"
            meta_24_nodc.write_text(
                json.dumps({"run": 16500, "events": {"888": {"run": 16500, "uid64": 123}}}),
                encoding="utf-8",
            )
            ns5 = argparse.Namespace(
                job_id="test_24_nodc", dataset_split="data2224", in_rich_raw=str(raw_24),
                write_empty_shard=False, target_meta_json=str(meta_24_nodc), calib_dir="",
                out_root=str(Path(td) / "out5.root"), out_json=str(Path(td) / "out5.json"),
                run=16500, geom="TI12DataCaloNu", is_mc=False, dataset_id=6200, file_seq=0,
                sample_kind=0, stream_tag=2, wall_s=0.1, cpu_s=0.1,
            )
            with self.assertRaises(ValueError):
                compact_microvault_shard(ns5)

            # Valid Era-A data2224 compaction with dist_coll=0 writes 1 row cleanly (verifies ULong64_t & UChar_t ROOT 6.38!)
            meta_24_ok = Path(td) / "meta_24_ok.json"
            meta_24_ok.write_text(
                json.dumps({"run": 16500, "events": {"888": {"run": 16500, "uid64": 123456789, "dist_coll": 0, "stream_tag": 2}}}),
                encoding="utf-8",
            )
            ns6 = argparse.Namespace(
                job_id="test_24_ok", dataset_split="data2224", in_rich_raw=str(raw_24),
                write_empty_shard=False, target_meta_json=str(meta_24_ok), calib_dir="",
                out_root=str(Path(td) / "out6.root"), out_json=str(Path(td) / "out6.json"),
                run=16500, geom="TI12DataCaloNu", is_mc=False, dataset_id=6200, file_seq=0,
                sample_kind=0, stream_tag=2, wall_s=0.1, cpu_s=0.1,
            )
            aud6 = compact_microvault_shard(ns6)
            self.assertEqual(aud6["n_in"], 1)
            self.assertEqual(aud6["n_out"], 1)
            self.assertEqual(aud6["data_2526_sr_rows"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
