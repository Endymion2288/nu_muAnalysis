#!/usr/bin/env python3
"""
s235_compact_merge.py — Stage 235 Track 2 Single-Core Schema 23401 Shard Compactor
& Deterministic Duplicate-Free Vault Merger (`NoRedQBlindingGuard-v3.2` Fail-Closed).

Supports two modes (`--mode`):
  1. `compact_shard` : Worker-side post-Athena Schema 23401 compactor & auditor:
       - Verifies `s234_run_audit` (`schema_version == 23401`,
         `is_stock_92edaf0d_geom_lib == 1`, `|dz_geo_measured - dz_geo_expected| <= 1e-4 mm`,
         `|dz_geo_measured - expected_dz_geo_mm| <= 1e-4 mm`, `|dz_geo_expected - expected_dz_geo_mm| <= 1e-4 mm`).
       - Deduplicates & validates `s234_wafer_frames` (exact 192 wafers / `(config_id, run_iov_id)`,
         conflicting-duplicate detection, finite/orthonormal/right-handed frames, positive dimensions,
         `|meanSt123DefZ - 1237.4000| <= 1e-4 mm`, `|meanSt0DefZ - (-1860.1500 + dz_geo)| <= 1e-4 mm`,
         emitted in canonical sorted `(config_id, run_iov_id, wafer_hash)` order).
       - Enforces `NoRedQBlindingGuard-v3.2` strictly in RAM BEFORE `TTree::Fill`
         (`blinding_leaked_data_2526 == 0`, `data_2526_sr_rows == 0`, `run > 17230` Data
         strictly `stream_tag in {2, 3}` with verified CR decision, zero `stream_tag` laundering).
       - Enforces Gate D3 exact 100.000% 5-way `Pl0..Pl5` conservation on EVERY track.
       - Enforces Gate A2/A3 Schema 23401 exact branch allowlist, zero xAODs, zero temp files.
       - Atomic ZSTD-9 ROOT write + atomic JSON audit sidecar (`allow_nan=False`).
  2. `merge_shards`  : 1-core deterministic merger (`hadd -f509 -n 100` + deduplication pass):
       - Pre-validates every input shard for all 3 Schema 23401 trees & non-empty `s234_run_audit`.
       - Runs the exact same full wafer-frame audit (192 wafers/IOV, conflicting-duplicate rejection,
         orthonormality, positive dims, `meanSt123DefZ == 1237.4000`, `meanSt0DefZ == -1860.15 + dz_geo`).
       - Enforces `NoRedQBlindingGuard-v3.2` on EVERY row (`run <= 0`, `run == 8248`, `FLAG_BLINDING_LEAK`,
         `FLAG_IS_CLEAN_ALIGN_RAW`, `run > 17230`), cross-tree `(config_id, run_iov_id)` coverage,
         deduplicates MC on `(config_id, uid64)` and real Data on BOTH `(config_id, uid64)` AND
         `(config_id, run, event_id)`, emitting deterministic sorted `(config_id, run, event_id, uid64)` order.

Reuses frozen `s234_worker_compact_vault.py` helpers read-only (ZERO edits to frozen files!).
"""

from __future__ import annotations

import os

# Pin ALL 8 single-thread CPU env vars BEFORE importing numpy/ROOT!
for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "ROOT_MAX_THREADS",
    "NUMBA_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_env_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import array
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from s234_worker_compact_vault import (  # noqa: E402
    ATHENA_AND_S234_PRESERVED_FLAGS_MASK,
    BAD_BCID_SENTINEL_ABS,
    CALONU_RUN_MIN,
    CALONU_RUN_MAX,
    CLEAN_ALIGN_ALLOWED_RUNS,
    DEAD_VETONU_HV_RUNS,
    FLAG_BAD_BCID_3564,
    FLAG_BLINDING_LEAK,
    FLAG_DEAD_VN_HV,
    FLAG_DOWN_VALID_3ST,
    FLAG_DOWN_VALID_4ST,
    FLAG_HAS_VETOGM,
    FLAG_IS_CALONU,
    FLAG_IS_CLEAN_ALIGN_RAW,
    FLAG_IS_COLL,
    FLAG_IS_MC,
    FLAG_IS_P0013,
    FLAG_IS_RANDOM_ONLY,
    FLAG_PASS_PHYS_TRIG,
    FLAG_VN0_CAL_VALID_4ST,
    FLAG_VN1_CAL_VALID_4ST,
    GUARD_VERSION,
    NAN,
    P0013_EXCLUDED_RUNS,
    P0013_RUN_MAX,
    P0013_RUN_MIN,
    PHYS_INPUT_BITS_MASK,
    RUN_8248_EXCLUDED,
    SAMPLE_KIND_CLEAN_ALIGN,
    SCHEMA_VERSION,
    STREAM_TAG_CLEAN_ALIGN,
    TAP_RANDOM_BIT,
    UINT32_MASK,
    UNBLINDED_MAX_RUN,
    BlindingAuditCountersV32,
    EventInput7ViewV32,
    _assert_zero_xaods_and_clean_scratch,
    _extract_lead_views_and_timing_s234,
    _load_meta_unified,
    _to_u8,
    _write_empty_vault_s234,
    assert_192_wafer_frames_complete,
    assert_5way_pl6_conservation,
    assert_schema_23401_trees_exact,
    compute_uid64,
    evaluate_and_audit_v32,
    infer_era_id,
    verify_stored_row_safe_v32,
)


# ---------------------------------------------------------------------------
# 1. Stage 235 Dataset Splits, Atomic JSON (`allow_nan=False`), & Blinding Locks
# ---------------------------------------------------------------------------

DATASET_SPLITS_S235: tuple[str, ...] = (
    "clean3st",
    "raw25_cr",
    "data26_cr",
    "mc_lowp",
    "exp2a_scan",
    "exp2b_iter",
    "g4_sim3b",
)

ALLOWED_2526_CR_STREAM_TAGS: frozenset[int] = frozenset({2, 3})
NOMINAL_ST123_DEF_Z_MM = 1237.4000
NOMINAL_ST0_DEF_Z_MM = -1860.1500
DZ_GEO_TOL_MM = 1.0e-4


def _sanitize_for_strict_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_strict_json(x) for x in obj.tolist()]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (set, frozenset)):
        return [_sanitize_for_strict_json(x) for x in sorted(obj, key=str)]
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    return obj


def write_json_atomic_strict(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomic JSON write enforcing `allow_nan=False` and zero leftover temp files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_for_strict_json(payload)
    encoded = json.dumps(clean, indent=2, allow_nan=False) + "\n"
    tmp = path.with_name(f".tmp_{path.name}.{os.getpid()}.s235.tmp")
    try:
        tmp.write_text(encoded, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def assert_event_row_blinding_s235(
    *,
    is_mc: bool,
    run: int,
    stream_tag: int | None,
    flags_s234: int | None = None,
    context: str = "",
) -> None:
    """Pure-Python fail-closed `NoRedQBlindingGuard-v3.2` row check.

    - When `flags_s234 is None` (header/unit-test check): validates `(is_mc, run, stream_tag)`
      so valid CR rows `(is_mc=False, run=22132, stream_tag=2)` pass while `stream_tag=1`,
      `stream_tag=None`, `run <= 0`, or `run == 8248` fail closed with `RuntimeError`.
    - When `flags_s234 is not None` (stored `s234_events` row check in compactor/merger):
      additionally enforces full `verify_stored_row_safe_v32` (rejecting `flags_s234 == 0`,
      `FLAG_BLINDING_LEAK`, `FLAG_BAD_BCID_3564`, `FLAG_IS_CLEAN_ALIGN_RAW` misuse, etc.).
    """
    ctx = f" ({context})" if context else ""
    if flags_s234 is not None:
        if isinstance(flags_s234, bool) or not isinstance(flags_s234, (int, np.integer)):
            raise RuntimeError(f"BLINDING VIOLATION{ctx}: invalid flags_s234={flags_s234!r}!")
        fl = int(flags_s234)
        if (fl & FLAG_BLINDING_LEAK) != 0:
            raise RuntimeError(f"BLINDING VIOLATION{ctx}: FLAG_BLINDING_LEAK bit set on run={run}!")
    else:
        fl = None

    if is_mc:
        if fl is not None and (fl & FLAG_IS_CLEAN_ALIGN_RAW) != 0:
            raise RuntimeError(f"BLINDING VIOLATION{ctx}: FLAG_IS_CLEAN_ALIGN_RAW set on MC row!")
        return

    if stream_tag is None or isinstance(stream_tag, bool) or not isinstance(stream_tag, (int, np.integer)):
        raise RuntimeError(f"BLINDING VIOLATION{ctx}: real Data row has invalid stream_tag={stream_tag!r}!")
    r = int(run)
    st = int(stream_tag)
    if r <= 0:
        raise RuntimeError(f"BLINDING VIOLATION{ctx}: real Data row has run={r} <= 0!")
    if r == RUN_8248_EXCLUDED:
        raise RuntimeError(f"BLINDING/RUN VIOLATION{ctx}: excluded run {RUN_8248_EXCLUDED}!")
    if fl is not None and (fl & FLAG_IS_CLEAN_ALIGN_RAW) != 0 and (r not in CLEAN_ALIGN_ALLOWED_RUNS):
        raise RuntimeError(
            f"BLINDING VIOLATION{ctx}: FLAG_IS_CLEAN_ALIGN_RAW set on non-CleanAlign run={r}!"
        )
    if r > UNBLINDED_MAX_RUN:
        if st not in ALLOWED_2526_CR_STREAM_TAGS:
            raise RuntimeError(
                f"BLINDING VIOLATION{ctx}: 2025-2026 Data run={r} has forbidden stream_tag={st} "
                f"(ONLY CR tags {{2, 3}} allowed; SR=1 strictly forbidden)!"
            )
    if fl is not None:
        if r > UNBLINDED_MAX_RUN and (
            (fl & FLAG_IS_MC) != 0 or (fl & FLAG_BAD_BCID_3564) != 0
        ):
            raise RuntimeError(
                f"BLINDING VIOLATION{ctx}: invalid flags_s234=0x{fl:x} on 2025-2026 CR run={r}!"
            )
        ctr = BlindingAuditCountersV32()
        if not verify_stored_row_safe_v32(False, r, st, fl, None, ctr) or ctr.blinding_leaked_data_2526 != 0:
            raise RuntimeError(
                f"BLINDING VIOLATION{ctx}: run={r} stream_tag={st} flags=0x{fl:x} failed verify_stored_row_safe_v32!"
            )


def assert_event_matches_dataset_split_s235(
    dataset_split: str,
    is_mc: bool,
    run: int,
    *,
    stream_tag: int | None = None,
    context: str = "",
) -> None:
    """Fail-closed Stage 235 cross-split separation lock (raises RuntimeError on violation)."""
    sp = str(dataset_split or "").strip()
    ctx = f" ({context})" if context else ""
    r = int(run)

    if sp in ("mc_lowp", "g4_sim3b"):
        if not is_mc:
            raise RuntimeError(f"BLINDING LOCK{ctx}: non-MC event run={r} in split {sp!r}!")
        return

    if sp == "clean3st":
        if is_mc or r not in CLEAN_ALIGN_ALLOWED_RUNS:
            raise RuntimeError(
                f"BLINDING LOCK{ctx}: split 'clean3st' requires CleanAlignment3ST run in "
                f"{sorted(CLEAN_ALIGN_ALLOWED_RUNS)}, got is_mc={is_mc}, run={r}!"
            )
        if stream_tag is not None and int(stream_tag) != STREAM_TAG_CLEAN_ALIGN:
            raise RuntimeError(
                f"BLINDING LOCK{ctx}: split 'clean3st' requires stream_tag={STREAM_TAG_CLEAN_ALIGN}, got {stream_tag}!"
            )
        return

    if sp in ("raw25_cr", "data26_cr"):
        if is_mc or r <= UNBLINDED_MAX_RUN:
            raise RuntimeError(
                f"BLINDING LOCK{ctx}: split {sp!r} requires real Data run > {UNBLINDED_MAX_RUN}, "
                f"got is_mc={is_mc}, run={r}!"
            )
        if stream_tag is not None and int(stream_tag) not in ALLOWED_2526_CR_STREAM_TAGS:
            raise RuntimeError(
                f"BLINDING LOCK{ctx}: split {sp!r} requires stream_tag in {{2, 3}}, got {stream_tag}!"
            )
        return

    if sp in ("exp2a_scan", "exp2b_iter"):
        if is_mc:
            return
        if r in CLEAN_ALIGN_ALLOWED_RUNS:
            if stream_tag is not None and int(stream_tag) != STREAM_TAG_CLEAN_ALIGN:
                raise RuntimeError(
                    f"BLINDING LOCK{ctx}: split {sp!r} CleanAlignment3ST run={r} requires "
                    f"stream_tag={STREAM_TAG_CLEAN_ALIGN}, got {stream_tag}!"
                )
            return
        if r > UNBLINDED_MAX_RUN:
            if stream_tag is not None and int(stream_tag) not in ALLOWED_2526_CR_STREAM_TAGS:
                raise RuntimeError(
                    f"BLINDING LOCK{ctx}: split {sp!r} 2526 Data requires stream_tag in {{2, 3}}, got {stream_tag}!"
                )
            return
        raise RuntimeError(
            f"BLINDING LOCK{ctx}: split {sp!r} rejects non-whitelisted Era-A run={r} (0 SR policy)!"
        )

    raise RuntimeError(f"BLINDING LOCK{ctx}: unknown --dataset-split {sp!r}!")


# ---------------------------------------------------------------------------
# 2. Shared Fail-Closed Wafer-Frame Audit, Conflict Check & Sorted Writer
# ---------------------------------------------------------------------------

def _audit_dedup_and_write_wafer_frames(
    in_wf: Any,
    out_wf: Any,
    *,
    expected_config_id: int | None,
    expected_dz_geo_mm: float | None,
    allow_empty: bool,
    context: str,
) -> tuple[int, dict[tuple[int, int], set[int]], dict[tuple[int, int], float]]:
    """Validate, conflict-check, and write `s234_wafer_frames` in sorted `(config_id, run_iov_id, wafer_hash)` order.

    Enforces:
      - Finite, unit-norm, orthogonal, right-handed `(u, v, n)` frames + positive dims (`half_width_u_mm`,
        `half_length_v_mm`, `pitch_mm`).
      - Conflicting duplicate `(config_id, run_iov_id, wafer_hash)` rejection across shards.
      - Exact 192 wafers (48 per station) per `(config_id, run_iov_id)`.
      - `|meanSt123DefZ - 1237.4000| <= 1e-4 mm` (144 St1-3 wafers) AND
        `|meanSt0DefZ - (-1860.1500 + expected_dz_geo_mm)| <= 1e-4 mm` (48 St0 wafers, when `expected_dz_geo_mm` given).
    """
    seen_payload: dict[tuple[int, int, int], tuple[tuple[int, ...], tuple[float, ...], tuple[float, ...], int]] = {}
    wafers_by_key: dict[tuple[int, int], set[int]] = {}
    station_counts_by_key: dict[tuple[int, int], dict[int, int]] = {}
    st0_def_z_by_key: dict[tuple[int, int], list[float]] = {}
    st123_def_z_by_key: dict[tuple[int, int], list[float]] = {}
    z_ift_mid_by_key: dict[tuple[int, int], list[float]] = {}

    eta_leaf = in_wf.GetLeaf("eta_mod")
    if eta_leaf is None:
        raise RuntimeError(f"Missing required leaf 'eta_mod' in s234_wafer_frames ({context})")

    for i in range(int(in_wf.GetEntries())):
        in_wf.GetEntry(i)
        cfg_id = int(in_wf.config_id)
        if expected_config_id is not None and cfg_id != int(expected_config_id):
            raise RuntimeError(
                f"CONFIG_ID MISMATCH in s234_wafer_frames ({context}): tree={cfg_id} != expected={int(expected_config_id)}"
            )
        iov_id = int(in_wf.run_iov_id)
        wh = int(in_wf.wafer_hash)
        st_idx = _to_u8(in_wf.station)
        ly_idx = _to_u8(in_wf.layer)
        phi_idx = _to_u8(in_wf.phi_mod)
        eta_idx = int(eta_leaf.GetValueLong64())
        side_idx = _to_u8(in_wf.side)
        wid64 = int(in_wf.wafer_id64)
        wgood = _to_u8(in_wf.wafer_is_good)

        vecs_d: list[float] = []
        hat_vecs: dict[str, tuple[float, float, float]] = {}
        for arr_nm, vec3 in (
            ("def_center_f", in_wf.def_center_f),
            ("center_f", in_wf.center_f),
            ("u_hat_f", in_wf.u_hat_f),
            ("v_hat_f", in_wf.v_hat_f),
            ("n_hat_f", in_wf.n_hat_f),
        ):
            vals = (float(vec3[0]), float(vec3[1]), float(vec3[2]))
            if not all(math.isfinite(x) for x in vals):
                raise RuntimeError(f"Non-finite {arr_nm} on wafer_hash={wh} ({context}): {vals}")
            vecs_d.extend(vals)
            if arr_nm.endswith("_hat_f"):
                nrm = math.sqrt(vals[0] * vals[0] + vals[1] * vals[1] + vals[2] * vals[2])
                if abs(nrm - 1.0) > 1.0e-4:
                    raise RuntimeError(f"Non-unit {arr_nm} (norm={nrm:.6f}) on wafer_hash={wh} ({context})")
                hat_vecs[arr_nm] = vals

        u_v, v_v, n_v = hat_vecs["u_hat_f"], hat_vecs["v_hat_f"], hat_vecs["n_hat_f"]
        uv_dot = u_v[0] * v_v[0] + u_v[1] * v_v[1] + u_v[2] * v_v[2]
        un_dot = u_v[0] * n_v[0] + u_v[1] * n_v[1] + u_v[2] * n_v[2]
        vn_dot = v_v[0] * n_v[0] + v_v[1] * n_v[1] + v_v[2] * n_v[2]
        if max(abs(uv_dot), abs(un_dot), abs(vn_dot)) > 1.0e-4:
            raise RuntimeError(f"Non-orthogonal wafer frame on wafer_hash={wh} ({context})")
        cx = u_v[1] * v_v[2] - u_v[2] * v_v[1]
        cy = u_v[2] * v_v[0] - u_v[0] * v_v[2]
        cz = u_v[0] * v_v[1] - u_v[1] * v_v[0]
        handed = cx * n_v[0] + cy * n_v[1] + cz * n_v[2]
        if abs(handed - 1.0) > 1.0e-4:
            raise RuntimeError(f"Left-handed wafer frame on wafer_hash={wh} ({context}): (u x v)·n={handed:.6f}")

        dims_f = (float(in_wf.half_width_u_mm), float(in_wf.half_length_v_mm), float(in_wf.pitch_mm))
        for dim_nm, dim_val in zip(("half_width_u_mm", "half_length_v_mm", "pitch_mm"), dims_f):
            if not (math.isfinite(dim_val) and dim_val > 0.0):
                raise RuntimeError(f"Invalid {dim_nm}={dim_val!r} on wafer_hash={wh} ({context})")

        disc_sig = (st_idx, ly_idx, phi_idx, eta_idx, side_idx, wid64, wgood)
        k3 = (cfg_id, iov_id, wh)
        if k3 in seen_payload:
            prev_disc, prev_d, prev_f, _ = seen_payload[k3]
            if prev_disc != disc_sig:
                raise RuntimeError(
                    f"CONFLICTING DUPLICATE WAFER FRAME ({context}) for {k3}: discrete {disc_sig} != {prev_disc}"
                )
            max_d_diff = max(abs(a - b) for a, b in zip(vecs_d, prev_d))
            max_f_diff = max(abs(a - b) for a, b in zip(dims_f, prev_f))
            if max_d_diff > 1.0e-9 or max_f_diff > 1.0e-6:
                raise RuntimeError(
                    f"CONFLICTING DUPLICATE WAFER FRAME ({context}) for {k3}: "
                    f"max_vec_diff={max_d_diff:.3e}, max_dim_diff={max_f_diff:.3e}"
                )
            continue

        seen_payload[k3] = (disc_sig, tuple(vecs_d), dims_f, i)
        key2 = (cfg_id, iov_id)
        wafers_by_key.setdefault(key2, set()).add(wh)
        sc_map = station_counts_by_key.setdefault(key2, {})
        sc_map[st_idx] = sc_map.get(st_idx, 0) + 1
        def_z = vecs_d[2]
        cen_z = vecs_d[5]
        if st_idx == 0:
            st0_def_z_by_key.setdefault(key2, []).append(def_z)
            z_ift_mid_by_key.setdefault(key2, []).append(cen_z)
        elif st_idx in (1, 2, 3):
            st123_def_z_by_key.setdefault(key2, []).append(def_z)

    assert_192_wafer_frames_complete(
        wafers_by_key, station_counts_by_key, allow_empty=allow_empty, context=context
    )

    # Verify meanSt123DefZ == 1237.4000 mm & meanSt0DefZ == -1860.1500 + dz_geo per (config_id, run_iov_id)
    for k2 in sorted(wafers_by_key.keys()):
        z123_list = st123_def_z_by_key.get(k2, [])
        if len(z123_list) != 144:
            raise RuntimeError(f"WAFER GEOMETRY CHECK ({context}) {k2}: expected 144 St1-3 wafers, got {len(z123_list)}")
        mean_z123 = float(np.mean(z123_list))
        if abs(mean_z123 - NOMINAL_ST123_DEF_Z_MM) > DZ_GEO_TOL_MM:
            raise RuntimeError(
                f"WAFER GEOMETRY CHECK ({context}) {k2}: meanSt123DefZ={mean_z123:.6f} mm "
                f"!= {NOMINAL_ST123_DEF_Z_MM:.4f} mm (tol {DZ_GEO_TOL_MM})"
            )
        z0_list = st0_def_z_by_key.get(k2, [])
        if len(z0_list) != 48:
            raise RuntimeError(f"WAFER GEOMETRY CHECK ({context}) {k2}: expected 48 St0 wafers, got {len(z0_list)}")
        if expected_dz_geo_mm is not None:
            exp_z0 = NOMINAL_ST0_DEF_Z_MM + float(expected_dz_geo_mm)
            mean_z0 = float(np.mean(z0_list))
            if abs(mean_z0 - exp_z0) > DZ_GEO_TOL_MM:
                raise RuntimeError(
                    f"WAFER GEOMETRY CHECK ({context}) {k2}: meanSt0DefZ={mean_z0:.6f} mm "
                    f"!= {exp_z0:.6f} mm (dz_geo={expected_dz_geo_mm:.4f}, tol {DZ_GEO_TOL_MM})"
                )

    # Emit in deterministic canonical sorted (config_id, run_iov_id, wafer_hash) order
    n_wf_out = 0
    for k3 in sorted(seen_payload.keys()):
        entry_idx = seen_payload[k3][3]
        in_wf.GetEntry(entry_idx)
        out_wf.Fill()
        n_wf_out += 1

    z_ift_mid_map: dict[tuple[int, int], float] = {
        k2: float(np.mean(zs)) for k2, zs in z_ift_mid_by_key.items() if zs
    }
    return n_wf_out, wafers_by_key, z_ift_mid_map


# ---------------------------------------------------------------------------
# 3. Mode 1: Single-Core Schema 23401 Shard Compactor
# ---------------------------------------------------------------------------

def compact_s235_shard(args: argparse.Namespace) -> dict[str, Any]:
    """Compact & audit a single Stage 235 Athena output ROOT shard into Schema 23401 ZSTD-9."""
    t0 = time.monotonic()
    out_root = Path(args.out_root)
    out_json = Path(args.out_json)
    is_mc = bool(args.is_mc)
    run_arg = int(args.run)
    dataset_split = str(args.dataset_split)
    expected_dz_geo = float(args.dz_geo_mm)
    if not math.isfinite(expected_dz_geo):
        raise ValueError(f"Non-finite --dz-geo-mm: {args.dz_geo_mm!r}")

    meta_arg = str(args.target_meta_json or "").strip()

    is_clean_align_sample = (
        (not is_mc)
        and (
            dataset_split == "clean3st"
            or (
                dataset_split in ("exp2a_scan", "exp2b_iter")
                and int(args.stream_tag) == STREAM_TAG_CLEAN_ALIGN
                and run_arg in CLEAN_ALIGN_ALLOWED_RUNS
            )
        )
    )
    is_2526_cr_sample = (
        (not is_mc)
        and (
            dataset_split in ("raw25_cr", "data26_cr")
            or (dataset_split in ("exp2a_scan", "exp2b_iter") and run_arg > UNBLINDED_MAX_RUN)
        )
    )

    if (not is_mc) and dataset_split in ("exp2a_scan", "exp2b_iter") and run_arg == 0 and (not meta_arg):
        raise RuntimeError(
            f"FAIL-CLOSED BLINDING LOCK: non-MC {dataset_split} shard with --run 0 REQUIRES --target-meta-json!"
        )

    if run_arg != 0 or args.write_empty_shard or is_mc or is_clean_align_sample or is_2526_cr_sample:
        assert_event_matches_dataset_split_s235(
            dataset_split,
            is_mc,
            run_arg,
            stream_tag=(int(args.stream_tag) if not is_mc else None),
            context=f"job_id={args.job_id}",
        )

    if is_clean_align_sample:
        if int(args.stream_tag) != STREAM_TAG_CLEAN_ALIGN:
            raise RuntimeError(
                f"BLINDING LOCK: CleanAlignment3ST shard requires --stream-tag {STREAM_TAG_CLEAN_ALIGN}, "
                f"got {args.stream_tag}!"
            )
        if int(args.sample_kind) != SAMPLE_KIND_CLEAN_ALIGN:
            raise RuntimeError(
                f"BLINDING LOCK: CleanAlignment3ST shard requires --sample-kind {SAMPLE_KIND_CLEAN_ALIGN}, "
                f"got {args.sample_kind}!"
            )
    elif int(args.stream_tag) == STREAM_TAG_CLEAN_ALIGN:
        raise RuntimeError(
            f"BLINDING LOCK: --stream-tag {STREAM_TAG_CLEAN_ALIGN} forbidden on non-CleanAlignment3ST shard!"
        )

    n_scratch_xaods_cleaned = _assert_zero_xaods_and_clean_scratch(out_root, str(args.scratch_dir or ""))

    if args.write_empty_shard:
        _write_empty_vault_s234(out_root)
        audit = {
            "status": "ok",
            "schema_version": SCHEMA_VERSION,
            "guard_version": GUARD_VERSION,
            "dataset_split": dataset_split,
            "job_id": str(args.job_id),
            "config_id": int(args.config_id),
            "config_name": str(args.config_name),
            "dz_geo_mm": expected_dz_geo,
            "max_dz_geo_err_mm": 0.0,
            "is_stock_92edaf0d_geom_lib_values": [],
            "run": run_arg,
            "is_mc": is_mc,
            "dataset_id": int(args.dataset_id),
            "file_seq": int(args.file_seq),
            "sample_kind": SAMPLE_KIND_CLEAN_ALIGN if is_clean_align_sample else int(args.sample_kind),
            "n_run_audit_rows": 0,
            "n_wafer_frames": 0,
            "n_wafer_iovs": 0,
            "n_events_raw": 0,
            "n_written": 0,
            "n_tracks_checked_5way": 0,
            "n_live_planes_checked_5way": 0,
            "five_way_conservation_verified": True,
            "wafer_192_verified": True,
            "n_checked_total": 0,
            "n_checked_data_2526": 0,
            "n_bad_bcid_3564": 0,
            "n_blocked_data_2526": 0,
            "n_allowed_cr_data_2526": 0,
            "n_sr_events": 0,
            "data_2526_sr_rows": 0,
            "blinding_leaked_data_2526": 0,
            "noredq_schema_verified": True,
            "zero_xaods_on_eos": True,
            "n_scratch_xaods_cleaned": n_scratch_xaods_cleaned,
            "wall_s": round(float(args.wall_s) + (time.monotonic() - t0), 3),
            "cpu_s": round(float(args.cpu_s), 3),
        }
        write_json_atomic_strict(out_json, audit)
        return audit

    raw_path = Path(args.in_raw_root)
    if not raw_path.is_file():
        raise FileNotFoundError(f"Missing raw Stage 235 Athena ROOT input: {raw_path}")

    if is_2526_cr_sample and not meta_arg:
        raise FileNotFoundError(
            "FAIL-CLOSED NoRedQBlindingGuard-v3.2: 2025-2026 CR shard REQUIRES --target-meta-json "
            "(raw PMT/timing + BCID metadata from frozen S231 CR vaults for independent RAM firewall)!"
        )
    ev_meta_map: dict[tuple[int, int], dict[str, Any]] = {}
    ev_meta_ordered: list[dict[str, Any]] | None = None
    if meta_arg:
        ev_meta_ordered, ev_meta_map = _load_meta_unified(Path(meta_arg), default_run=run_arg)

    timing_cal = None
    raw_delay_fn = None
    gm_delay_fn = None
    if (not is_mc) and (not is_clean_align_sample):
        from s231_worker_compact_shard import (
            WorkerTimingCalibrator,
            compute_conservative_raw_delays,
            compute_vetogm_raw_delays,
        )
        raw_delay_fn = compute_conservative_raw_delays
        gm_delay_fn = compute_vetogm_raw_delays
        calib_arg = str(args.calib_dir or "").strip()
        if calib_arg:
            cdir = Path(calib_arg)
            for req_fn in ("ref_offsets_run3.json", "tof_maps_run3.json"):
                if not (cdir / req_fn).is_file():
                    raise FileNotFoundError(
                        f"FAIL-CLOSED CALIB CHECK: --calib-dir={cdir} missing required {req_fn}"
                    )
            timing_cal = WorkerTimingCalibrator(cdir)

    import ROOT
    ROOT.ROOT.DisableImplicitMT()

    in_f = ROOT.TFile.Open(str(raw_path), "READ")
    if not in_f or in_f.IsZombie():
        raise RuntimeError(f"Failed to open raw Stage 235 ROOT file: {raw_path}")

    out_root.parent.mkdir(parents=True, exist_ok=True)
    tmp_root = out_root.with_name(f".{out_root.name}.{os.getpid()}.s235.tmp")

    ctr = BlindingAuditCountersV32()
    n_au_out = 0
    n_wf_out = 0
    n_raw_ev = 0
    n_written = 0
    n_sr_written = 0
    n_trk_5way = 0
    n_live_5way = 0
    n_wafer_iovs = 0
    max_dz_geo_err_mm = 0.0
    is_stock_lib_vals: set[int] = set()

    try:
        for req_tree in ("s234_run_audit", "s234_wafer_frames", "s234_events"):
            if not in_f.GetKey(req_tree):
                raise RuntimeError(f"Missing required Schema 23401 tree {req_tree!r} in {raw_path}")
        in_au = in_f.Get("s234_run_audit")
        in_wf = in_f.Get("s234_wafer_frames")
        in_ev = in_f.Get("s234_events")
        if not in_au or not in_wf or not in_ev:
            raise RuntimeError(f"Failed to load Schema 23401 trees from {raw_path}")

        assert_schema_23401_trees_exact(
            [b.GetName() for b in in_au.GetListOfBranches()],
            [b.GetName() for b in in_wf.GetListOfBranches()],
            [b.GetName() for b in in_ev.GetListOfBranches()],
            context=f"input:{raw_path.name}",
        )

        out_f = ROOT.TFile.Open(str(tmp_root), "RECREATE")
        if not out_f or out_f.IsZombie():
            raise RuntimeError(f"Failed to create compacted Stage 235 ROOT file: {tmp_root}")
        try:
            out_f.SetCompressionAlgorithm(ROOT.RCompressionSetting.EAlgorithm.kZSTD)
            out_f.SetCompressionLevel(9)

            # 1. Validate & copy s234_run_audit (strict stock 92edaf0d provenance & <= 1e-4 mm dz_geo!)
            out_au = in_au.CloneTree(0)
            out_au.SetAutoSave(0)
            n_au_in = int(in_au.GetEntries())
            if n_au_in <= 0:
                raise RuntimeError(f"FAIL-CLOSED RUN AUDIT: s234_run_audit has 0 rows in {raw_path}")
            audit_iov_keys: set[tuple[int, int]] = set()
            for i in range(n_au_in):
                in_au.GetEntry(i)
                sv = int(in_au.schema_version)
                if sv != SCHEMA_VERSION:
                    raise RuntimeError(
                        f"SCHEMA VERSION MISMATCH in s234_run_audit: got {sv}, expected {SCHEMA_VERSION}"
                    )
                au_cfg_id = int(in_au.config_id)
                if au_cfg_id != int(args.config_id):
                    raise RuntimeError(
                        f"CONFIG_ID MISMATCH in s234_run_audit: tree={au_cfg_id} != CLI={int(args.config_id)}"
                    )
                audit_iov_keys.add((au_cfg_id, int(in_au.run_iov_id)))
                if str(args.config_name).strip() and str(in_au.config_name) != str(args.config_name).strip():
                    raise RuntimeError(
                        f"CONFIG_NAME MISMATCH in s234_run_audit: tree={str(in_au.config_name)!r} "
                        f"!= CLI={str(args.config_name).strip()!r}"
                    )
                dz_exp = float(in_au.dz_geo_expected_mm)
                dz_meas = float(in_au.dz_geo_measured_mm)
                if not (math.isfinite(dz_exp) and math.isfinite(dz_meas)):
                    raise RuntimeError(f"Non-finite dz_geo in s234_run_audit: exp={dz_exp}, meas={dz_meas}")
                dz_err = max(abs(dz_meas - dz_exp), abs(dz_meas - expected_dz_geo), abs(dz_exp - expected_dz_geo))
                max_dz_geo_err_mm = max(max_dz_geo_err_mm, dz_err)
                if dz_err > DZ_GEO_TOL_MM:
                    raise RuntimeError(
                        f"DZ_GEO AUDIT VIOLATION: max_err={dz_err:.6g} mm > {DZ_GEO_TOL_MM} mm "
                        f"(meas={dz_meas}, exp={dz_exp}, cli={expected_dz_geo})"
                    )
                is_stock = _to_u8(in_au.is_stock_92edaf0d_geom_lib)
                is_stock_lib_vals.add(is_stock)
                if is_stock != 1:
                    raise RuntimeError(
                        f"STOCK-LIB PROVENANCE VIOLATION: is_stock_92edaf0d_geom_lib={is_stock} != 1 "
                        f"(geom_lib_path={str(in_au.geom_lib_path)!r})"
                    )
                out_au.Fill()
                n_au_out += 1

            # 2. Deduplicate, conflict-check & validate 192-wafer frames (meanSt123DefZ & meanSt0DefZ!)
            n_raw_ev = int(in_ev.GetEntries())
            out_wf = in_wf.CloneTree(0)
            out_wf.SetAutoSave(0)
            n_wf_out, wafers_by_key, z_ift_mid_map = _audit_dedup_and_write_wafer_frames(
                in_wf,
                out_wf,
                expected_config_id=int(args.config_id),
                expected_dz_geo_mm=expected_dz_geo,
                allow_empty=(n_raw_ev == 0),
                context=raw_path.name,
            )
            n_wafer_iovs = len(wafers_by_key)

            # 3. Compact s234_events with RAM NoRedQBlindingGuard-v3.2 & Gate D3 5-way conservation
            out_ev = in_ev.CloneTree(0)
            out_ev.SetAutoSave(0)
            b_uid64 = array.array("Q", [0])
            b_dsid = array.array("H", [0])
            b_skind = array.array("B", [0])
            b_stag = array.array("B", [0])
            b_era = array.array("B", [0])
            b_flags = array.array("I", [0])

            out_ev.SetBranchAddress("uid64", b_uid64)
            out_ev.SetBranchAddress("dataset_id", b_dsid)
            out_ev.SetBranchAddress("sample_kind", b_skind)
            out_ev.SetBranchAddress("stream_tag", b_stag)
            out_ev.SetBranchAddress("era_id", b_era)
            out_ev.SetBranchAddress("flags_s234", b_flags)

            if ev_meta_ordered is not None and len(ev_meta_ordered) != n_raw_ev:
                raise RuntimeError(
                    f"FAIL-CLOSED ORDERED METADATA MISMATCH: len={len(ev_meta_ordered)} != n_raw_ev={n_raw_ev}"
                )

            for i in range(n_raw_ev):
                in_ev.GetEntry(i)
                ev_run = int(in_ev.run)
                ev_id = int(in_ev.event_id)
                tree_cfg_id = int(in_ev.config_id)
                if tree_cfg_id != int(args.config_id):
                    raise RuntimeError(
                        f"CONFIG_ID MISMATCH in s234_events at run={ev_run} ev={ev_id}: "
                        f"tree={tree_cfg_id} != CLI={int(args.config_id)}"
                    )
                tree_is_mc = (_to_u8(in_ev.is_mc) != 0)
                if tree_is_mc != is_mc:
                    raise RuntimeError(
                        f"BLINDING LOCK: CLI --is-mc={is_mc} contradicts tree is_mc={tree_is_mc} "
                        f"at run={ev_run} ev={ev_id}!"
                    )
                assert_event_matches_dataset_split_s235(
                    dataset_split, is_mc, ev_run, context=f"run={ev_run},ev={ev_id}"
                )

                ev_iov = int(in_ev.run_iov_id)
                if (tree_cfg_id, ev_iov) not in wafers_by_key:
                    raise RuntimeError(
                        f"CROSS-TREE COVERAGE VIOLATION: (config_id={tree_cfg_id}, run_iov_id={ev_iov}) "
                        f"at run={ev_run} ev={ev_id} missing from s234_wafer_frames!"
                    )
                if (tree_cfg_id, ev_iov) not in audit_iov_keys:
                    raise RuntimeError(
                        f"CROSS-TREE COVERAGE VIOLATION: (config_id={tree_cfg_id}, run_iov_id={ev_iov}) "
                        f"at run={ev_run} ev={ev_id} missing from s234_run_audit!"
                    )

                raw_flags = int(in_ev.flags_s234)
                if (raw_flags & FLAG_BLINDING_LEAK) != 0:
                    if (not is_mc) and (ev_run <= 0 or ev_run > UNBLINDED_MAX_RUN):
                        ctr.blinding_leaked_data_2526 += 1
                    raise RuntimeError(
                        f"BLINDING BREACH: upstream FLAG_BLINDING_LEAK set at run={ev_run} ev={ev_id}!"
                    )
                if (not is_clean_align_sample) and ((raw_flags & FLAG_IS_CLEAN_ALIGN_RAW) != 0):
                    if (not is_mc) and (ev_run <= 0 or ev_run > UNBLINDED_MAX_RUN):
                        ctr.blinding_leaked_data_2526 += 1
                    raise RuntimeError(
                        f"BLINDING BREACH: FLAG_IS_CLEAN_ALIGN_RAW set on non-CleanAlign shard "
                        f"(run={ev_run}, ev={ev_id})!"
                    )

                base_flags = raw_flags & ATHENA_AND_S234_PRESERVED_FLAGS_MASK
                if is_mc:
                    base_flags |= FLAG_IS_MC

                if is_clean_align_sample:
                    if run_arg != 0 and ev_run != run_arg:
                        raise RuntimeError(
                            f"BLINDING LOCK: CleanAlign3ST event run={ev_run} != --run {run_arg} at ev={ev_id}!"
                        )
                    uid_val = ((ev_run & UINT32_MASK) << 32) | (ev_id & UINT32_MASK)
                    dsid_val = int(args.dataset_id)
                    skind_val = SAMPLE_KIND_CLEAN_ALIGN
                    stag_val = STREAM_TAG_CLEAN_ALIGN
                    era_val = infer_era_id(ev_run, False, args.geom)
                    out_flags = base_flags | FLAG_IS_CLEAN_ALIGN_RAW
                    if CALONU_RUN_MIN <= ev_run <= CALONU_RUN_MAX:
                        out_flags |= FLAG_IS_CALONU
                    ctr.n_checked_total += 1
                    assert_event_row_blinding_s235(
                        is_mc=False, run=ev_run, stream_tag=stag_val, flags_s234=out_flags,
                        context=f"clean3st run={ev_run} ev={ev_id}",
                    )
                    nt_i, nl_i = assert_5way_pl6_conservation(
                        in_ev.trk_coll,
                        in_ev.trk_ift_exp_live_wafers,
                        in_ev.trk_ift_pl6_state,
                        in_ev.trk_ift_pl6_du_mm,
                        in_ev.trk_ift_pl6_pull,
                        in_ev.trk_ift_pl6_chi2_road,
                        in_ev.trk_ift_pl6_meas_chi2,
                        context=f"run={ev_run},ev={ev_id}",
                    )
                    n_trk_5way += nt_i
                    n_live_5way += nl_i
                    b_uid64[0] = int(uid_val)
                    b_dsid[0] = int(dsid_val)
                    b_skind[0] = int(skind_val)
                    b_stag[0] = int(stag_val)
                    b_era[0] = int(era_val)
                    b_flags[0] = int(out_flags)
                    out_ev.Fill()
                    n_written += 1
                    continue

                if ev_meta_ordered is not None:
                    meta = ev_meta_ordered[i]
                    if "run" in meta and int(meta["run"]) != ev_run:
                        raise RuntimeError(
                            f"FAIL-CLOSED ORDERED METADATA RUN MISMATCH at entry {i}: "
                            f"meta={meta['run']} != tree={ev_run}"
                        )
                    if "event_id" in meta and int(meta["event_id"]) != ev_id:
                        raise RuntimeError(
                            f"FAIL-CLOSED ORDERED METADATA EVENT_ID MISMATCH at entry {i}: "
                            f"meta={meta['event_id']} != tree={ev_id}"
                        )
                else:
                    meta = ev_meta_map.get((ev_run, ev_id))
                    if meta is None and is_mc:
                        meta = ev_meta_map.get((run_arg, ev_id)) or ev_meta_map.get((0, ev_id))

                tree_stag = _to_u8(in_ev.stream_tag)
                if (not is_mc) and tree_stag == 1:
                    if ev_run <= 0 or ev_run > UNBLINDED_MAX_RUN:
                        ctr.blinding_leaked_data_2526 += 1
                    raise RuntimeError(
                        f"CRITICAL BLINDING BREACH: upstream tree stream_tag==1 (SR) on run={ev_run} ev={ev_id}!"
                    )
                if (not is_mc) and (ev_run <= 0 or ev_run > UNBLINDED_MAX_RUN):
                    if meta is None:
                        ctr.n_checked_total += 1
                        ctr.n_checked_data_2526 += 1
                        ctr.n_blocked_data_2526 += 1
                        continue
                    if "stream_tag" not in meta or "uid64" not in meta:
                        ctr.blinding_leaked_data_2526 += 1
                        raise RuntimeError(
                            f"FAIL-CLOSED BLINDING LOCK: 2025-2026 Data meta for run={ev_run} ev={ev_id} "
                            f"MUST carry explicit 'stream_tag' and 'uid64' (no fallback to CLI --stream-tag)!"
                        )
                    raw_meta_st = meta["stream_tag"]
                    if isinstance(raw_meta_st, bool) or not isinstance(raw_meta_st, int):
                        ctr.blinding_leaked_data_2526 += 1
                        raise RuntimeError(
                            f"FAIL-CLOSED BLINDING LOCK: non-integer meta['stream_tag']={raw_meta_st!r} "
                            f"at run={ev_run} ev={ev_id}!"
                        )
                    if tree_stag != 0 and tree_stag != raw_meta_st:
                        ctr.blinding_leaked_data_2526 += 1
                        raise RuntimeError(
                            f"FAIL-CLOSED BLINDING LOCK: tree stream_tag={tree_stag} != meta stream_tag={raw_meta_st} "
                            f"at run={ev_run} ev={ev_id}!"
                        )
                    stag_val = int(raw_meta_st)
                    uid_val = int(meta["uid64"])
                    dsid_val = int(meta.get("dataset_id", args.dataset_id))
                    skind_val = int(meta.get("sample_kind", args.sample_kind))
                    era_val = int(meta.get("era_id", infer_era_id(ev_run, False, args.geom)))
                else:
                    # Parse meta['stream_tag'] independently of 'uid64' so metadata SR tags are never ignored!
                    if meta is not None and "stream_tag" in meta:
                        raw_meta_st = meta["stream_tag"]
                        if isinstance(raw_meta_st, bool) or not isinstance(raw_meta_st, int):
                            raise RuntimeError(f"Invalid meta['stream_tag']={raw_meta_st!r} at run={ev_run} ev={ev_id}")
                        stag_val = int(raw_meta_st)
                    else:
                        stag_val = int(args.stream_tag)
                    if meta is not None and "uid64" in meta:
                        uid_val = int(meta["uid64"])
                        dsid_val = int(meta.get("dataset_id", args.dataset_id))
                        skind_val = int(meta.get("sample_kind", args.sample_kind))
                        era_val = int(meta.get("era_id", infer_era_id(ev_run, is_mc, args.geom)))
                    else:
                        uid_val = compute_uid64(int(args.dataset_id), int(args.file_seq), i)
                        dsid_val = int(args.dataset_id)
                        skind_val = int(args.sample_kind)
                        era_val = infer_era_id(ev_run, is_mc, args.geom)

                if stag_val == STREAM_TAG_CLEAN_ALIGN:
                    if (not is_mc) and (ev_run <= 0 or ev_run > UNBLINDED_MAX_RUN):
                        ctr.blinding_leaked_data_2526 += 1
                    raise RuntimeError(
                        f"CRITICAL BLINDING BREACH: stream_tag={STREAM_TAG_CLEAN_ALIGN} forbidden on "
                        f"non-CleanAlign split {dataset_split!r} at run={ev_run} ev={ev_id}!"
                    )
                if (not is_mc) and stag_val == 1:
                    if ev_run <= 0 or ev_run > UNBLINDED_MAX_RUN:
                        ctr.blinding_leaked_data_2526 += 1
                    raise RuntimeError(
                        f"CRITICAL BLINDING BREACH: stream_tag==1 (SR) forbidden in Stage 235 Track 2 "
                        f"split {dataset_split!r} at run={ev_run} ev={ev_id}!"
                    )
                assert_event_matches_dataset_split_s235(
                    dataset_split,
                    is_mc,
                    ev_run,
                    stream_tag=(stag_val if not is_mc else None),
                    context=f"run={ev_run},ev={ev_id}",
                )

                z_ift_m = z_ift_mid_map[(tree_cfg_id, ev_iov)]

                views7, gm_tim_ok, gm0_dt, gm1_dt = _extract_lead_views_and_timing_s234(
                    ev_run,
                    in_ev.trk_coll, in_ev.trk_rank,
                    in_ev.trk_px0, in_ev.trk_py0, in_ev.trk_pz0,
                    in_ev.trk_x0, in_ev.trk_y0, in_ev.trk_z0,
                    in_ev.trk_r_max_s123, in_ev.trk_r_max_all,
                    in_ev.trk_s1_x, in_ev.trk_s1_y, in_ev.trk_s1_tx, in_ev.trk_s1_ty,
                    in_ev.trk_ift_mid_x, in_ev.trk_ift_mid_y,
                    in_ev.trk_ift_mid_tx, in_ev.trk_ift_mid_ty, in_ev.trk_ift_mid_r,
                    meta, timing_cal, raw_delay_fn, gm_delay_fn,
                    z_ift_mid_mm=z_ift_m,
                )

                m_obj = meta or {}
                p_q = m_obj.get("pmt_q_raw") or [NAN, NAN]
                p_s = m_obj.get("pmt_status") or [-1, -1]
                g_q = m_obj.get("gm_q_raw") or [NAN, NAN]
                g_s = m_obj.get("gm_status") or [-1, -1]
                if "dist_coll" in m_obj and m_obj["dist_coll"] is not None:
                    dc_val = int(m_obj["dist_coll"])
                elif is_mc:
                    dc_val = 0
                else:
                    dc_val = -BAD_BCID_SENTINEL_ABS

                ev_in = EventInput7ViewV32(
                    is_mc=is_mc,
                    is_cosmic=False,
                    run=ev_run,
                    dist_coll=dc_val,
                    tap=int(m_obj.get("tap", 0)),
                    input_bits=int(m_obj.get("input_bits", 0)),
                    dead_vetonu_hv=bool(m_obj.get("dead_vetonu_hv", False)),
                    vn0_raw_charge=float(p_q[0]),
                    vn1_raw_charge=float(p_q[1]),
                    vn0_status=int(p_s[0]),
                    vn1_status=int(p_s[1]),
                    has_vetogm=bool(m_obj.get("has_vetogm", False)),
                    gm0_raw_charge=float(g_q[0]),
                    gm1_raw_charge=float(g_q[1]),
                    gm0_status=int(g_s[0]),
                    gm1_status=int(g_s[1]),
                    gm_timing_valid=bool(gm_tim_ok),
                    gm0_dt_ns=float(gm0_dt),
                    gm1_dt_ns=float(gm1_dt),
                    views=views7,
                )

                dec = evaluate_and_audit_v32(ev_in, ctr)
                if dec.blinded:
                    continue

                out_flags = base_flags | int(dec.cr_flags_mask)
                if dec.is_coll:
                    out_flags |= FLAG_IS_COLL
                if (int(ev_in.input_bits) & PHYS_INPUT_BITS_MASK) != 0:
                    out_flags |= FLAG_PASS_PHYS_TRIG
                if int(ev_in.tap) == TAP_RANDOM_BIT:
                    out_flags |= FLAG_IS_RANDOM_ONLY
                if ev_in.dead_vetonu_hv or ((not is_mc) and ev_run in DEAD_VETONU_HV_RUNS):
                    out_flags |= FLAG_DEAD_VN_HV
                if (not is_mc) and (CALONU_RUN_MIN <= ev_run <= CALONU_RUN_MAX):
                    out_flags |= FLAG_IS_CALONU
                if (
                    (not is_mc)
                    and (P0013_RUN_MIN <= ev_run <= P0013_RUN_MAX)
                    and (ev_run not in P0013_EXCLUDED_RUNS)
                ):
                    out_flags |= FLAG_IS_P0013
                if ev_in.has_vetogm:
                    out_flags |= FLAG_HAS_VETOGM
                if views7[3].valid_down_ref:
                    out_flags |= FLAG_DOWN_VALID_4ST
                if views7[0].valid_down_ref:
                    out_flags |= FLAG_DOWN_VALID_3ST
                if views7[3].valid_vn0_cal:
                    out_flags |= FLAG_VN0_CAL_VALID_4ST
                if views7[3].valid_vn1_cal:
                    out_flags |= FLAG_VN1_CAL_VALID_4ST

                assert_event_row_blinding_s235(
                    is_mc=is_mc, run=ev_run, stream_tag=stag_val, flags_s234=out_flags,
                    context=f"compact run={ev_run} ev={ev_id}",
                )
                if not verify_stored_row_safe_v32(is_mc, ev_run, stag_val, out_flags, dec, ctr):
                    raise RuntimeError(
                        f"CRITICAL BLINDING BREACH: row run={ev_run} ev={ev_id} failed verify_stored_row_safe_v32!"
                    )

                nt_i, nl_i = assert_5way_pl6_conservation(
                    in_ev.trk_coll,
                    in_ev.trk_ift_exp_live_wafers,
                    in_ev.trk_ift_pl6_state,
                    in_ev.trk_ift_pl6_du_mm,
                    in_ev.trk_ift_pl6_pull,
                    in_ev.trk_ift_pl6_chi2_road,
                    in_ev.trk_ift_pl6_meas_chi2,
                    context=f"run={ev_run},ev={ev_id}",
                )
                n_trk_5way += nt_i
                n_live_5way += nl_i

                b_uid64[0] = int(uid_val)
                b_dsid[0] = int(dsid_val)
                b_skind[0] = int(skind_val)
                b_stag[0] = int(stag_val)
                b_era[0] = int(era_val)
                b_flags[0] = int(out_flags)

                out_ev.Fill()
                n_written += 1
                if (not is_mc) and (stag_val == 1):
                    n_sr_written += 1

            assert_schema_23401_trees_exact(
                [b.GetName() for b in out_au.GetListOfBranches()],
                [b.GetName() for b in out_wf.GetListOfBranches()],
                [b.GetName() for b in out_ev.GetListOfBranches()],
                context=f"output:{out_root.name}",
            )
            out_au.Write("", ROOT.TObject.kOverwrite)
            out_wf.Write("", ROOT.TObject.kOverwrite)
            out_ev.Write("", ROOT.TObject.kOverwrite)
        finally:
            out_f.Close()

        if ctr.blinding_leaked_data_2526 != 0:
            raise RuntimeError(f"CRITICAL BLINDING LEAK DETECTED: {ctr.blinding_leaked_data_2526}")

        os.replace(tmp_root, out_root)
    finally:
        in_f.Close()
        if tmp_root.exists():
            tmp_root.unlink()

    n_scratch_xaods_cleaned += _assert_zero_xaods_and_clean_scratch(out_root, str(args.scratch_dir or ""))

    audit = {
        "status": "ok",
        "schema_version": SCHEMA_VERSION,
        "guard_version": GUARD_VERSION,
        "dataset_split": dataset_split,
        "job_id": str(args.job_id),
        "config_id": int(args.config_id),
        "config_name": str(args.config_name),
        "dz_geo_mm": expected_dz_geo,
        "max_dz_geo_err_mm": float(max_dz_geo_err_mm),
        "is_stock_92edaf0d_geom_lib_values": sorted(is_stock_lib_vals),
        "run": run_arg,
        "is_mc": is_mc,
        "dataset_id": int(args.dataset_id),
        "file_seq": int(args.file_seq),
        "sample_kind": SAMPLE_KIND_CLEAN_ALIGN if is_clean_align_sample else int(args.sample_kind),
        "n_run_audit_rows": n_au_out,
        "n_wafer_frames": n_wf_out,
        "n_wafer_iovs": n_wafer_iovs,
        "n_events_raw": n_raw_ev,
        "n_written": n_written,
        "n_tracks_checked_5way": n_trk_5way,
        "n_live_planes_checked_5way": n_live_5way,
        "five_way_conservation_verified": True,
        "wafer_192_verified": True,
        "n_checked_total": ctr.n_checked_total,
        "n_checked_data_2526": ctr.n_checked_data_2526,
        "n_bad_bcid_3564": ctr.n_bad_bcid_3564,
        "n_blocked_data_2526": ctr.n_blocked_data_2526,
        "n_allowed_cr_data_2526": ctr.n_allowed_cr_data_2526,
        "n_sr_events": n_sr_written,
        "data_2526_sr_rows": ctr.blinding_leaked_data_2526,
        "blinding_leaked_data_2526": ctr.blinding_leaked_data_2526,
        "noredq_schema_verified": True,
        "zero_xaods_on_eos": True,
        "n_scratch_xaods_cleaned": n_scratch_xaods_cleaned,
        "wall_s": round(float(args.wall_s) + (time.monotonic() - t0), 3),
        "cpu_s": round(float(args.cpu_s), 3),
    }
    write_json_atomic_strict(out_json, audit)
    return audit


# ---------------------------------------------------------------------------
# 4. Mode 2: Deterministic 1-Core Schema 23401 Shard Merger & Auditor
# ---------------------------------------------------------------------------

def _prevalidate_input_shard(shard_path: Path) -> None:
    """Fail-closed per-shard pre-check before hadd: non-zombie, all 3 Schema 23401 trees, non-empty audit."""
    import ROOT
    ROOT.ROOT.DisableImplicitMT()

    tf = ROOT.TFile.Open(str(shard_path), "READ")
    if not tf or tf.IsZombie():
        raise RuntimeError(f"Corrupt/zombie shard ROOT file: {shard_path}")
    try:
        for req_tree in ("s234_run_audit", "s234_wafer_frames", "s234_events"):
            if not tf.GetKey(req_tree):
                raise RuntimeError(f"Shard {shard_path.name} missing required Schema 23401 tree {req_tree!r}")
        au = tf.Get("s234_run_audit")
        ev = tf.Get("s234_events")
        if int(ev.GetEntries()) > 0 and int(au.GetEntries()) <= 0:
            raise RuntimeError(
                f"FAIL-CLOSED SHARD AUDIT: {shard_path.name} has {int(ev.GetEntries())} events "
                f"but 0 s234_run_audit rows!"
            )
    finally:
        tf.Close()


def deduplicate_and_audit_merged_vault_s235(
    root_path: Path,
    *,
    expected_dz_geo_mm: float | None = None,
    require_2526_cr_only: bool = False,
) -> dict[str, Any]:
    """1-core deterministic post-hadd deduplication & fail-closed Schema 23401 audit.

    Verifies:
      - Exact Schema 23401 branch allowlist (Gate A2/A3 NoRedQ) on all 3 trees.
      - Non-empty `s234_run_audit` whenever `n_ev_in > 0`, `is_stock_92edaf0d_geom_lib == 1`,
        and `|dz_geo_measured - expected| <= 1e-4 mm` (requiring finite `expected_dz_geo_mm`).
      - Full wafer-frame validation (192 wafers/IOV, conflicting-duplicate rejection, orthonormality,
        positive dims, `meanSt123DefZ == 1237.4000`, `meanSt0DefZ == -1860.15 + dz_geo`) in sorted order.
      - Full `NoRedQBlindingGuard-v3.2` on EVERY row (`run <= 0`, `run == 8248`, `FLAG_BLINDING_LEAK`,
        `FLAG_IS_CLEAN_ALIGN_RAW`, `run > 17230`), cross-tree `(config_id, run_iov_id)` coverage,
        MC dedup on `(config_id, uid64)` & real Data dedup on BOTH `(config_id, uid64)` AND
        `(config_id, run, event_id)`, preserving deterministic ascending shard/entry order
        (fast-cloning ZSTD baskets when `n_ev_dup == 0` and streaming sequentially when `n_ev_dup > 0`).
    """
    if expected_dz_geo_mm is not None and not math.isfinite(float(expected_dz_geo_mm)):
        raise ValueError(f"Non-finite expected_dz_geo_mm: {expected_dz_geo_mm!r}")

    import ROOT
    ROOT.ROOT.DisableImplicitMT()

    dedup_tmp = root_path.with_name(f".dedup_{root_path.name}.{os.getpid()}.s235.tmp")
    tf_in = ROOT.TFile.Open(str(root_path), "READ")
    if not tf_in or tf_in.IsZombie():
        raise RuntimeError(f"Cannot open merged ROOT file: {root_path}")

    n_au_rows = 0
    n_wf_unique = 0
    n_ev_unique = 0
    n_ev_dup = 0
    max_dz_err_mm = 0.0
    tf_out = None
    try:
        for req_tree in ("s234_run_audit", "s234_wafer_frames", "s234_events"):
            if not tf_in.GetKey(req_tree):
                raise RuntimeError(f"Missing {req_tree!r} in merged ROOT file {root_path}")
        au_in = tf_in.Get("s234_run_audit")
        wf_in = tf_in.Get("s234_wafer_frames")
        ev_in = tf_in.Get("s234_events")

        assert_schema_23401_trees_exact(
            [b.GetName() for b in au_in.GetListOfBranches()],
            [b.GetName() for b in wf_in.GetListOfBranches()],
            [b.GetName() for b in ev_in.GetListOfBranches()],
            context=f"merged:{root_path.name}",
        )

        n_ev_in = int(ev_in.GetEntries())
        n_au_rows = int(au_in.GetEntries())
        if n_ev_in > 0 and n_au_rows <= 0:
            raise RuntimeError(
                f"FAIL-CLOSED MERGED AUDIT ({root_path.name}): {n_ev_in} events but 0 s234_run_audit rows!"
            )

        audit_iov_keys: set[tuple[int, int]] = set()
        for i in range(n_au_rows):
            au_in.GetEntry(i)
            if int(au_in.schema_version) != SCHEMA_VERSION:
                raise RuntimeError(f"Merged schema_version={int(au_in.schema_version)} != {SCHEMA_VERSION}")
            if _to_u8(au_in.is_stock_92edaf0d_geom_lib) != 1:
                raise RuntimeError(
                    f"Merged stock-lib provenance FAILED: is_stock_92edaf0d_geom_lib="
                    f"{_to_u8(au_in.is_stock_92edaf0d_geom_lib)} != 1!"
                )
            audit_iov_keys.add((int(au_in.config_id), int(au_in.run_iov_id)))
            dz_exp = float(au_in.dz_geo_expected_mm)
            dz_meas = float(au_in.dz_geo_measured_mm)
            if not (math.isfinite(dz_exp) and math.isfinite(dz_meas)):
                raise RuntimeError(f"Merged non-finite dz_geo: exp={dz_exp}, meas={dz_meas}")
            dz_err = abs(dz_meas - dz_exp)
            if expected_dz_geo_mm is not None:
                dz_err = max(dz_err, abs(dz_meas - float(expected_dz_geo_mm)), abs(dz_exp - float(expected_dz_geo_mm)))
            max_dz_err_mm = max(max_dz_err_mm, dz_err)
            if dz_err > DZ_GEO_TOL_MM:
                raise RuntimeError(f"Merged dz_geo drift {dz_err:.6g} mm > {DZ_GEO_TOL_MM} mm!")

        tf_out = ROOT.TFile.Open(str(dedup_tmp), "RECREATE")
        if not tf_out or tf_out.IsZombie():
            raise RuntimeError(f"Cannot create dedup temp ROOT file: {dedup_tmp}")
        tf_out.SetCompressionAlgorithm(ROOT.RCompressionSetting.EAlgorithm.kZSTD)
        tf_out.SetCompressionLevel(9)

        au_out = au_in.CloneTree(-1, "fast")
        au_out.SetAutoSave(0)
        au_out.Write("", ROOT.TObject.kOverwrite)

        # Full wafer-frame validation, conflict check, defZ check & sorted emission
        wf_out = wf_in.CloneTree(0)
        wf_out.SetAutoSave(0)
        n_wf_unique, wafers_by_key, _ = _audit_dedup_and_write_wafer_frames(
            wf_in,
            wf_out,
            expected_config_id=None,
            expected_dz_geo_mm=expected_dz_geo_mm,
            allow_empty=(n_ev_in == 0),
            context=root_path.name,
        )
        wf_out.Write("", ROOT.TObject.kOverwrite)

        # Branch-restricted pre-scan: FULL blinding check on EVERY row, cross-tree coverage,
        # MC (cfg, uid64) & Data (cfg, uid64) + (cfg, run, event_id) dedup (preserving ascending entry order).
        ev_in.SetBranchStatus("*", 0)
        for bn in ("is_mc", "run", "event_id", "run_iov_id", "stream_tag", "flags_s234", "config_id", "uid64"):
            if ev_in.GetBranch(bn):
                ev_in.SetBranchStatus(bn, 1)

        seen_uid: set[tuple[int, int]] = set()
        seen_data_re: set[tuple[int, int, int]] = set()
        kept_indices: list[int] = []
        ctr_chk = BlindingAuditCountersV32()

        for i in range(n_ev_in):
            ev_in.GetEntry(i)
            ev_is_mc = (_to_u8(ev_in.is_mc) != 0)
            r = int(ev_in.run)
            ev_id = int(ev_in.event_id)
            cfg_id = int(ev_in.config_id)
            iov_id = int(ev_in.run_iov_id)
            uid_v = int(ev_in.uid64)
            stag = _to_u8(ev_in.stream_tag)
            fl = int(ev_in.flags_s234)

            if require_2526_cr_only and (ev_is_mc or r <= UNBLINDED_MAX_RUN or stag not in ALLOWED_2526_CR_STREAM_TAGS):
                raise RuntimeError(
                    f"CRITICAL BLINDING LEAK IN {root_path.name}: require_2526_cr_only violated by "
                    f"is_mc={ev_is_mc} run={r} stream_tag={stag} at entry {i}!"
                )
            assert_event_row_blinding_s235(
                is_mc=ev_is_mc, run=r, stream_tag=stag, flags_s234=fl,
                context=f"merged {root_path.name} entry={i}",
            )
            if not verify_stored_row_safe_v32(ev_is_mc, r, stag, fl, None, ctr_chk):
                raise RuntimeError(
                    f"CRITICAL BLINDING LEAK IN {root_path.name}: entry {i} failed verify_stored_row_safe_v32!"
                )

            if (cfg_id, iov_id) not in wafers_by_key:
                raise RuntimeError(
                    f"CROSS-TREE COVERAGE VIOLATION ({root_path.name}): (config_id={cfg_id}, run_iov_id={iov_id}) "
                    f"at run={r} ev={ev_id} missing from s234_wafer_frames!"
                )
            if (cfg_id, iov_id) not in audit_iov_keys:
                raise RuntimeError(
                    f"CROSS-TREE COVERAGE VIOLATION ({root_path.name}): (config_id={cfg_id}, run_iov_id={iov_id}) "
                    f"at run={r} ev={ev_id} missing from s234_run_audit!"
                )

            uk = (cfg_id, uid_v)
            if uk in seen_uid:
                n_ev_dup += 1
                continue
            if not ev_is_mc:
                rek = (cfg_id, r, ev_id)
                if rek in seen_data_re:
                    n_ev_dup += 1
                    continue
                seen_data_re.add(rek)
            seen_uid.add(uk)
            kept_indices.append(i)

        ev_in.SetBranchStatus("*", 1)
        if ctr_chk.blinding_leaked_data_2526 != 0:
            raise RuntimeError(
                f"CRITICAL BLINDING LEAK IN MERGED TREE {root_path}: leaked={ctr_chk.blinding_leaked_data_2526} != 0!"
            )

        if n_ev_dup == 0:
            ev_out = ev_in.CloneTree(-1, "fast")
            ev_out.SetAutoSave(0)
            n_ev_unique = n_ev_in
        else:
            ev_out = ev_in.CloneTree(0)
            ev_out.SetAutoSave(0)
            for idx_keep in kept_indices:
                ev_in.GetEntry(idx_keep)
                ev_out.Fill()
                n_ev_unique += 1

        ev_out.Write("", ROOT.TObject.kOverwrite)
        tf_out.Close()
        tf_out = None
        tf_in.Close()
        tf_in = None
        os.replace(dedup_tmp, root_path)
    finally:
        if tf_out is not None:
            tf_out.Close()
        if tf_in is not None:
            tf_in.Close()
        if dedup_tmp.exists():
            dedup_tmp.unlink()

    return {
        "n_run_audit_rows": n_au_rows,
        "n_unique_wafer_frames": n_wf_unique,
        "n_unique_events": n_ev_unique,
        "n_duplicate_events_dropped": n_ev_dup,
        "max_dz_geo_err_mm": float(max_dz_err_mm),
        "data_2526_sr_rows": 0,
        "blinding_leaked_data_2526": 0,
        "is_stock_92edaf0d_geom_lib_verified": True,
        "noredq_schema_verified": True,
    }


def merge_s235_shards(
    shard_paths: Sequence[Path],
    out_root: Path,
    *,
    out_json: Path | None = None,
    expected_dz_geo_mm: float | None = None,
    require_2526_cr_only: bool = False,
) -> dict[str, Any]:
    """Deterministic 1-core `hadd -f509` + deduplication/blinding audit with 0 leftover temp files."""
    t0 = time.monotonic()
    if expected_dz_geo_mm is not None and not math.isfinite(float(expected_dz_geo_mm)):
        raise ValueError(f"Non-finite expected_dz_geo_mm: {expected_dz_geo_mm!r}")

    sorted_shards = sorted(Path(p) for p in shard_paths)
    if not sorted_shards:
        raise ValueError("merge_s235_shards requires at least one shard ROOT file")
    for sp in sorted_shards:
        if not (sp.is_file() and sp.stat().st_size > 0):
            raise FileNotFoundError(f"Missing or zero-byte shard ROOT file: {sp}")
        _prevalidate_input_shard(sp)

    out_root.parent.mkdir(parents=True, exist_ok=True)
    tmp_root = out_root.with_name(f".tmp_merge_{out_root.name}.{os.getpid()}.s235.tmp")
    list_f = out_root.with_name(f".tmp_hadd_{out_root.stem}.{os.getpid()}.txt")

    hadd_env = dict(os.environ)
    hadd_env["ROOT_MAX_THREADS"] = "1"
    hadd_env["OMP_NUM_THREADS"] = "1"
    hadd_env["XRD_PARALLELEVTLOOP"] = "1"
    hadd_env["XRD_SUBSTREAMSPERCHANNEL"] = "1"
    hadd_env["XRD_STREAMTIMEOUT"] = "600"
    hadd_env.pop("XRD_READAHEAD", None)

    try:
        if len(sorted_shards) == 1:
            shutil.copy2(sorted_shards[0], tmp_root)
        else:
            list_f.write_text("".join(f"{p}\n" for p in sorted_shards), encoding="utf-8")
            res = subprocess.run(
                ["hadd", "-f509", "-n", "100", str(tmp_root), f"@{list_f}"],
                env=hadd_env,
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                raise RuntimeError(f"hadd -f509 failed for {out_root.name}: {res.stderr.strip()}")
        stats = deduplicate_and_audit_merged_vault_s235(
            tmp_root,
            expected_dz_geo_mm=expected_dz_geo_mm,
            require_2526_cr_only=require_2526_cr_only,
        )
        os.replace(tmp_root, out_root)
    finally:
        if tmp_root.exists():
            tmp_root.unlink()
        if list_f.exists():
            list_f.unlink()

    leftovers = [p for p in out_root.parent.glob(f".*{os.getpid()}.s235.tmp") if p.exists()]
    if leftovers:
        raise RuntimeError(f"TEMP FILE HYGIENE VIOLATION: unexpected leftover temp files: {leftovers}")

    summary = {
        "status": "merged",
        "schema_version": SCHEMA_VERSION,
        "guard_version": GUARD_VERSION,
        "out_root": str(out_root),
        "n_shards": len(sorted_shards),
        "size_mb": round(out_root.stat().st_size / 1048576.0, 3),
        "wall_s": round(time.monotonic() - t0, 3),
        **stats,
    }
    if out_json is not None:
        write_json_atomic_strict(out_json, summary)
    return summary


# ---------------------------------------------------------------------------
# 5. CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Stage 235 Single-Core Schema 23401 Shard Compactor & Deterministic Merger"
    )
    ap.add_argument(
        "--mode",
        default="compact_shard",
        choices=["compact_shard", "merge_shards"],
        help="Operation mode: compact_shard (worker-side) or merge_shards (vault-level merge)",
    )
    ap.add_argument("--job-id", default="")
    ap.add_argument("--dataset-split", default="clean3st", choices=list(DATASET_SPLITS_S235))
    ap.add_argument("--in-raw-root", default="")
    ap.add_argument("--write-empty-shard", action="store_true")
    ap.add_argument("--target-meta-json", default="")
    ap.add_argument("--calib-dir", default="")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--config-id", type=int, default=0)
    ap.add_argument("--config-name", default="")
    ap.add_argument("--dz-geo-mm", type=float, default=0.0)
    ap.add_argument("--run", type=int, default=0)
    ap.add_argument("--geom", default="TI12MC04")
    ap.add_argument("--is-mc", action="store_true")
    ap.add_argument("--dataset-id", type=int, default=0)
    ap.add_argument("--file-seq", type=int, default=0)
    ap.add_argument("--sample-kind", type=int, default=0)
    ap.add_argument("--stream-tag", type=int, default=0)
    ap.add_argument("--scratch-dir", default="")
    ap.add_argument("--wall-s", type=float, default=0.0)
    ap.add_argument("--cpu-s", type=float, default=0.0)
    ap.add_argument("--inputs", nargs="*", default=[], help="Shard ROOT files for --mode merge_shards")
    ap.add_argument(
        "--expected-dz-geo-mm",
        type=float,
        default=None,
        help="Optional expected dz_geo_mm enforced across all merged run_audit & wafer_frames rows",
    )
    ap.add_argument(
        "--require-2526-cr-only",
        action="store_true",
        help="Fail closed if merged vault contains any row outside 2025-2026 CR (run > 17230, stream_tag in {2,3})",
    )
    return ap


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()
    if args.mode == "merge_shards":
        out_json = Path(args.out_json) if str(args.out_json or "").strip() else None
        res = merge_s235_shards(
            [Path(p) for p in args.inputs],
            Path(args.out_root),
            out_json=out_json,
            expected_dz_geo_mm=args.expected_dz_geo_mm,
            require_2526_cr_only=bool(args.require_2526_cr_only),
        )
    else:
        if not args.job_id or not args.out_json:
            ap.error("--mode compact_shard requires --job-id and --out-json")
        res = compact_s235_shard(args)
    print(json.dumps(_sanitize_for_strict_json(res), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
