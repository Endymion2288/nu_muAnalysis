#!/usr/bin/env python3
"""
s235_p12_condor_submit.py — Stage 235 Track 2 Unified HTCondor Campaign Manager
for Pillars 1 & 2 (`w2a_p1_schemes`: 281 jobs; `w2b_p2_scan2a`: 386 jobs).

Reuses compiled `build_s234_athena/run` (`S234GeoModelStudyAlg`, Schema 23401) on 100%
pure stock `round2_validation_92edaf0d/install/lib/libFaserActsGeometryLib.so`
(ZERO Athena C++ rebuild!).

Managed Waves (`--wave`):
  - `w2a_p1_schemes` (Pillar 1 — 281 jobs total):
      * 5-Year Data (0 SR): 2022 (`008294`, 4 shards), 2023 (`011705`, 4 shards),
        2024 (`016661`, 5 shards), 2025 (`raw25 CR`, 10 shards, 0 SR),
        2026 (`data_2526_cr`, 16 grouped ExplicitROOT run-buckets, 0 SR)
        x 4 Schemes (`A`, `B`, `C`, `D`) + `C'` (`016661`, 5 shards) = 161 jobs (`longlunch`).
      * MC Truth Year-Residual Injection (`mc_lowp`, 12 slices = 150k ev/pt, env=7.0 mm):
        10 points `{-27.00, -2.00, -1.50, -1.00, -0.50, 0.00, +0.50, +1.00, +1.50, +2.00} mm`
        x 12 slices = 120 jobs (`longlunch`).
  - `w2b_p2_scan2a` (Pillar 2 Exp 2A — 386 jobs total):
      * 19 `dz_cool` points `{-11.5, -10.0, -6.5, -5.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0,
        +0.5, +1.0, +1.5, +2.0, +3.0, +5.0, +6.5, +10.0, +11.5} mm` x dual envelope `{2.0, 7.0} mm`:
          - `016661` (40% subset = 2 shards/pt x 38) = 76 jobs (`microcentury`)
          - `2025 raw25 CR` (50% subset = 5 shards/pt x 38, 0 SR) = 190 jobs (`microcentury`)
          - `mc_lowp` (4 shards = 50k ev/pt: 19 pts at env=2.0 + 11 key pts at env=7.0) = 120 jobs (`microcentury`)

Hard Stage 235 Invariants (`arch_plan_stage235.md` §§1, 2, 4, 5):
  - All 8 single-thread CPU env vars pinned to `"1"` before importing `numpy`.
  - Submit dirs strictly under `~/condor/nu_muAnalysis/stage235_<wave>/`.
  - Striped across `HEALTHY_TIER1_SCHEDDS` (`duty < 0.65`).
  - Fail-closed `NoRedQBlindingGuard-v3.2` attestation (`data_2526_sr_rows == 0`,
    `allowed_stream_tags <= {2, 3}`) on all `2025-2026` CR shards; blocklist for corrupt
    `Faser-Physics-022311-00082-p0015-xAOD.root` & `Faser-Physics-015024-00309-r0022-xAOD.root`.
  - Merged EOS vaults written to `ntuples/s235_p12_vault_v1/` via `s235_compact_merge.py`.
"""

from __future__ import annotations

import os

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
import csv
import glob
import gzip
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Sequence
import xml.etree.ElementTree as ET

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPTS_DIR.parent.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from condor_schedd_utils import (  # noqa: E402
    DEFAULT_CONDOR_ROOT,
    LCG_CPU_VIEW_SETUP,
    build_condor_submit_cmd,
    build_condor_submit_env,
    format_condor_q_hint,
)
from s234_worker_compact_vault import (  # noqa: E402
    CLEAN_ALIGN_ALLOWED_RUNS,
    DEAD_VETONU_HV_RUNS,
    GUARD_VERSION,
    SAMPLE_KIND_CLEAN_ALIGN,
    SCHEMA_VERSION,
    STREAM_TAG_CLEAN_ALIGN,
    UNBLINDED_MAX_RUN,
)
from submit_s234_condor import (  # noqa: E402
    ASETUP_FASER,
    CALYPSO_92EDAF0D_INSTALL,
    CLEAN3ST_ERA_SPECS,
    DEFAULT_BUILD_S231_CPP_DIR,
    DEFAULT_OV_S234_RUN,
    DEFAULT_S231_VAULT_ROOT,
    ENV_UNSET_BLOCK,
    HEALTHY_TIER1_SCHEDDS,
    KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS,
    RAW25_MIN_WAVE_RANGE_RUN,
    SAMPLE_KIND_DATA,
    SAMPLE_KIND_MUONGUN,
    TIMING_CALIB_DIR,
    _copy_atomic,
    _parse_catalog_pool_basenames,
    _stratified_sample,
    _write_atomic,
    query_healthy_tier1_schedds,
    rewrite_align_catalog_pfns,
    to_xrootd_url,
)
from s235_compact_merge import (  # noqa: E402
    assert_event_matches_dataset_split_s235,
    merge_s235_shards,
    write_json_atomic_strict,
)


# ---------------------------------------------------------------------------
# 1. Locked Stage 235 Paths, Schemes, Grids & Constants
# ---------------------------------------------------------------------------

OVERLAY_FORMAT_VERSION_S235 = 1
MAX_OVERLAY_TARZST_BYTES = 180 * 1024 * 1024  # Generous cap for 19+19 Exp2A COOL bundles (< 180 MiB)

DEFAULT_S235_GEOM_ALIGN_DIR = REPO_DIR / "workbook" / "stage235_study" / "geom_align"
DEFAULT_EOS_TMP_ROOT = REPO_DIR / "ntuples" / "stage235_tmp"
DEFAULT_EOS_VAULT_ROOT = REPO_DIR / "ntuples" / "s235_p12_vault_v1"
DEFAULT_CACHE_DIR = Path("/tmp/xcheng_s235_cache")
DATA26_CR_MIN_RUN = 21500

# 5-Year Unbiased Optimal dz_opt(year) [mm] (arch_plan_stage235.md §2 Track 1 & audit_s235_yearopt_corr.md)
YEAR_OPT_DZ_MM: dict[int, float] = {
    2022: -26.479,
    2023: -27.773,
    2024: -25.986,
    2025: -26.935,
    2026: -27.460,
}
YEAR_TO_2DIGIT: dict[int, str] = {2022: "22", 2023: "23", 2024: "24", 2025: "25", 2026: "26"}

# Pillar 1 MC Truth Year-Residual Injection Grid (10 points at env = 7.0 mm)
P1_MC_INJ_GRID: tuple[tuple[int, str, str, float], ...] = (
    (210, "P1_MC_M2700", "m2700", -27.000),
    (211, "P1_MC_M0200", "m0200", -2.000),
    (212, "P1_MC_M0150", "m0150", -1.500),
    (213, "P1_MC_M0100", "m0100", -1.000),
    (214, "P1_MC_M0050", "m0050", -0.500),
    (215, "P1_MC_0000",  "0000",   0.000),
    (216, "P1_MC_P0050", "p0050", +0.500),
    (217, "P1_MC_P0100", "p0100", +1.000),
    (218, "P1_MC_P0150", "p0150", +1.500),
    (219, "P1_MC_P0200", "p0200", +2.000),
)

# Pillar 2 Exp 2A 19-Point COOL dz_cool Scan Grid [mm]
EXP2A_DZ_COOL_GRID: tuple[tuple[str, float], ...] = (
    ("m1150", -11.500),
    ("m1000", -10.000),
    ("m0650", -6.500),
    ("m0500", -5.000),
    ("m0300", -3.000),
    ("m0200", -2.000),
    ("m0150", -1.500),
    ("m0100", -1.000),
    ("m0050", -0.500),
    ("0000",   0.000),
    ("p0050", +0.500),
    ("p0100", +1.000),
    ("p0150", +1.500),
    ("p0200", +2.000),
    ("p0300", +3.000),
    ("p0500", +5.000),
    ("p0650", +6.500),
    ("p1000", +10.000),
    ("p1150", +11.500),
)

# 11 Key Cliff/Window Points for mc_lowp at env = 7.0 mm (19*4 + 11*4 = 120 MC jobs -> 386 total Wave 2B!)
EXP2A_MC_ENV7_KEY_TAGS: frozenset[str] = frozenset({
    "m1150", "m1000", "m0650", "m0500", "m0200", "0000", "p0200", "p0500", "p0650", "p1000", "p1150",
})


def _matmap_rel(geom: str, dz_tag: str) -> str:
    det = "fasernu05" if str(geom).strip() in ("TI12Data05", "TI12MC05") else "fasernu04"
    return f"matmaps/matmap_{det}_dz_{dz_tag}.json"


def _geomdb_rel(dz_geo_mm: float, dz_tag: str) -> str:
    if abs(float(dz_geo_mm)) <= 1.0e-6:
        return ""
    return f"geomdb/geomDB_dz_{dz_tag}.sqlite"


def _stage_dir_for_wave(wave: str, condor_root: Path = DEFAULT_CONDOR_ROOT) -> Path:
    return condor_root / f"stage235_{wave}"


def _eos_tmp_for_wave(wave: str, eos_tmp_root: Path = DEFAULT_EOS_TMP_ROOT) -> Path:
    return eos_tmp_root / wave


# ---------------------------------------------------------------------------
# 2. Frozen S231 CR Metadata Extractors (2025 raw25 CR & 2026 CR, 0-Thread uproot!)
# ---------------------------------------------------------------------------

def _extract_s231_cr_meta_by_run(
    s231_vault_path: Path,
    *,
    allowed_stream_tags: frozenset[int],
    min_run: int,
) -> dict[int, dict[int, dict[str, Any]]]:
    """Extract strictly CR-only (`stream_tag in allowed_stream_tags`, 0 SR) metadata via 0-thread uproot."""
    import uproot

    if not s231_vault_path.is_file():
        raise FileNotFoundError(f"Missing frozen Stage 231 CR vault: {s231_vault_path}")

    keep_branches = [
        "uid64", "event_id", "run", "dataset_id", "is_mc", "sample_kind",
        "stream_tag", "era_id", "dist_coll", "tap", "input_bits",
        "pmt_q_raw", "pmt_status", "pmt_bcid", "pmt_trig", "pmt_loc",
        "gm_q_raw", "gm_status", "gm_loc", "gm_trig",
    ]
    by_run: dict[int, dict[int, dict[str, Any]]] = {}
    _triv = uproot.TrivialExecutor()
    with uproot.open(
        str(s231_vault_path),
        handler=uproot.MultithreadedFileSource,
        use_threads=False,
        num_workers=1,
        array_cache=None,
        decompression_executor=_triv,
        interpretation_executor=_triv,
    ) as tf:
        tr = tf["s231_events"]
        avail = set(tr.keys())
        missing = sorted(set(keep_branches) - avail)
        if missing:
            raise RuntimeError(f"Missing required metadata branches in {s231_vault_path}: {missing}")

        for arr in tr.iterate(
            keep_branches,
            step_size=250_000,
            library="np",
            decompression_executor=_triv,
            interpretation_executor=_triv,
        ):
            run_a = np.asarray(arr["run"], dtype=np.int64)
            n = int(run_a.size)
            if n == 0:
                continue
            ev_is_mc = np.asarray(arr["is_mc"], dtype=np.uint8) != 0
            stag_a = np.asarray(arr["stream_tag"], dtype=np.uint8)

            # Fail-closed blinding check across ENTIRE vault (0 SR rows allowed!)
            bad_sr = ev_is_mc | (run_a <= UNBLINDED_MAX_RUN) | np.logical_not(np.isin(stag_a, sorted(allowed_stream_tags)))
            if np.any(bad_sr):
                i0 = int(np.flatnonzero(bad_sr)[0])
                raise RuntimeError(
                    f"FAIL-CLOSED BLINDING GUARD on {s231_vault_path}: forbidden row "
                    f"is_mc={bool(ev_is_mc[i0])} run={int(run_a[i0])} stream_tag={int(stag_a[i0])}!"
                )

            sel = run_a >= int(min_run)
            if not np.any(sel):
                continue

            uid_a = np.asarray(arr["uid64"], dtype=np.uint64)
            evid_a = np.asarray(arr["event_id"], dtype=np.int64)
            dsid_a = np.asarray(arr["dataset_id"], dtype=np.int64)
            sk_a = np.asarray(arr["sample_kind"], dtype=np.uint8)
            era_a = np.asarray(arr["era_id"], dtype=np.uint8)
            dc_a = np.asarray(arr["dist_coll"], dtype=np.int32)
            tap_a = np.asarray(arr["tap"], dtype=np.int32)
            ib_a = np.asarray(arr["input_bits"], dtype=np.int32)
            pq_a = np.asarray(arr["pmt_q_raw"], dtype=np.float64)
            ps_a = np.asarray(arr["pmt_status"], dtype=np.int64)
            pb_a = np.asarray(arr["pmt_bcid"], dtype=np.float64)
            pt_a = np.asarray(arr["pmt_trig"], dtype=np.float64)
            pl_a = np.asarray(arr["pmt_loc"], dtype=np.float64)
            gq_a = np.asarray(arr["gm_q_raw"], dtype=np.float64)
            gs_a = np.asarray(arr["gm_status"], dtype=np.int64)
            gl_a = np.asarray(arr["gm_loc"], dtype=np.float64)
            gt_a = np.asarray(arr["gm_trig"], dtype=np.float64)

            for i in np.flatnonzero(sel):
                r_i = int(run_a[i])
                ev_i = int(evid_a[i])
                by_run.setdefault(r_i, {})[ev_i] = {
                    "uid64": int(uid_a[i]),
                    "run": r_i,
                    "event_id": ev_i,
                    "dataset_id": int(dsid_a[i]),
                    "sample_kind": int(sk_a[i]),
                    "stream_tag": int(stag_a[i]),
                    "era_id": int(era_a[i]),
                    "dist_coll": int(dc_a[i]),
                    "tap": int(tap_a[i]),
                    "input_bits": int(ib_a[i]),
                    "dead_vetonu_hv": bool(r_i in DEAD_VETONU_HV_RUNS),
                    "pmt_q_raw": [float(x) for x in pq_a[i]],
                    "pmt_status": [int(x) for x in ps_a[i]],
                    "pmt_bcid": [float(x) for x in pb_a[i]],
                    "pmt_trig": [float(x) for x in pt_a[i]],
                    "pmt_loc": [float(x) for x in pl_a[i]],
                    "has_vetogm": bool(gq_a.shape[1] >= 2 and np.any(np.isfinite(gq_a[i, :2]))),
                    "gm_q_raw": [float(x) for x in gq_a[i]],
                    "gm_status": [int(x) for x in gs_a[i]],
                    "gm_loc": [float(x) for x in gl_a[i]],
                    "gm_trig": [float(x) for x in gt_a[i]],
                }
    return by_run


def _resolve_2026_phys_to_xaods(
    run: int,
    phys_path: str,
    rec_dir_cache: dict[str, dict[int, str]],
) -> tuple[list[str], bool]:
    """Resolve 2026 PHYS segment range to live `/eos/experiment/faser/rec/2026/p0015/` xAODs,
    strictly skipping corrupt blocklisted files."""
    rec_dir = Path(f"/eos/experiment/faser/rec/2026/p0015/{run:06d}")
    if not rec_dir.is_dir():
        return [], False

    m = re.search(rf"Faser-Physics-{run:06d}-(\d{{5}})(?:-(\d{{5}}))?-", Path(phys_path).name)
    if not m:
        return [], False
    seg_lo = int(m.group(1))
    seg_hi = int(m.group(2)) if m.group(2) is not None else seg_lo

    rec_key = str(rec_dir)
    if rec_key not in rec_dir_cache:
        seg_index: dict[int, str] = {}
        pat = re.compile(rf"^Faser-Physics-{run:06d}-(\d{{5}})-p0015-xAOD\.root$")
        for fname in sorted(os.listdir(rec_dir)):
            if fname in KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS:
                continue
            mm = pat.match(fname)
            if mm:
                seg_index[int(mm.group(1))] = str(rec_dir / fname)
        rec_dir_cache[rec_key] = seg_index

    seg_index = rec_dir_cache[rec_key]
    found = [seg_index[s] for s in range(seg_lo, seg_hi + 1) if s in seg_index]
    skipped_corrupt = any(
        (f"Faser-Physics-{run:06d}-{s:05d}-p0015-xAOD.root" in KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS)
        for s in range(seg_lo, seg_hi + 1)
    )
    is_partial = skipped_corrupt or (len(found) < (seg_hi - seg_lo + 1))
    return found, is_partial


# ---------------------------------------------------------------------------
# 3. Wave 2A (`w2a_p1_schemes`, 281 jobs) & Wave 2B (`w2b_p2_scan2a`, 386 jobs) Builders
# ---------------------------------------------------------------------------

def _build_clean3st_p1_slices() -> list[dict[str, Any]]:
    """Build exact 13 CleanAlignment3ST slices: 008294 (4), 011705 (4), 016661 (5)."""
    slices: list[dict[str, Any]] = []

    # 2022 (008294): 4 shards spanning 30 stratified files (8+8+7+7)
    f_8294 = _stratified_sample(sorted(glob.glob(str(CLEAN3ST_ERA_SPECS[0]["glob"]))), 30)
    if len(f_8294) < 4:
        raise FileNotFoundError(f"Expected >= 4 CleanAlignment3ST 008294 files, found {len(f_8294)}")
    chunks_8294 = [list(c) for c in np.array_split(f_8294, 4)]
    for s_i, grp in enumerate(chunks_8294):
        slices.append({
            "year": 2022, "era_tag": "008294", "run": 8294,
            "geom": "TI12Data03", "cond": "OFLCOND-FASER-04",
            "dataset_id": 9100, "slice_idx": s_i,
            "inputs": [to_xrootd_url(fp) for fp in grp],
            "skip": 0, "nevents": -1,
        })

    # 2023 (011705): 4 shards spanning 15 stratified files (4+4+4+3)
    f_11705 = _stratified_sample(sorted(glob.glob(str(CLEAN3ST_ERA_SPECS[1]["glob"]))), 15)
    if len(f_11705) < 4:
        raise FileNotFoundError(f"Expected >= 4 CleanAlignment3ST 011705 files, found {len(f_11705)}")
    chunks_11705 = [list(c) for c in np.array_split(f_11705, 4)]
    for s_i, grp in enumerate(chunks_11705):
        slices.append({
            "year": 2023, "era_tag": "011705", "run": 11705,
            "geom": "TI12Data04", "cond": "OFLCOND-FASER-06",
            "dataset_id": 9200, "slice_idx": s_i,
            "inputs": [to_xrootd_url(fp) for fp in grp],
            "skip": 0, "nevents": -1,
        })

    # 2024 (016661): 5 shards spanning 10 stratified files (2 files/shard, capped 13,800 ev/shard)
    all_16661 = sorted(glob.glob(str(CLEAN3ST_ERA_SPECS[2]["glob"])))
    if len(all_16661) < 5:
        raise FileNotFoundError(f"Expected >= 5 CleanAlignment3ST 016661 files, found {len(all_16661)}")
    f_16661 = _stratified_sample(all_16661, min(10, len(all_16661)))
    chunks_16661 = [list(c) for c in np.array_split(f_16661, 5)]
    for s_i, grp in enumerate(chunks_16661):
        slices.append({
            "year": 2024, "era_tag": "016661", "run": 16661,
            "geom": "TI12Data04", "cond": "OFLCOND-FASER-06",
            "dataset_id": 9300, "slice_idx": s_i,
            "inputs": [to_xrootd_url(fp) for fp in grp],
            "skip": 0, "nevents": 13800,
        })

    assert len(slices) == 13
    return slices


def _build_raw25_cr_slices(s231_vault_dir: Path, n_shards: int = 10) -> list[dict[str, Any]]:
    """Select `n_shards` evenly stratified 2025 raw25 CR runs (100% stream_tag==3, 0 SR)."""
    active_by_run = _extract_s231_cr_meta_by_run(
        s231_vault_dir / "s231_data_raw25_cr.root",
        allowed_stream_tags=frozenset({3}),
        min_run=RAW25_MIN_WAVE_RANGE_RUN,
    )
    run_entries: list[tuple[int, str, dict[int, dict[str, Any]]]] = []
    for rnum in sorted(active_by_run.keys()):
        rstr = f"{rnum:06d}"
        rfiles = sorted(glob.glob(f"/eos/experiment/faser/raw/2025/{rstr}/Faser-Physics-{rstr}-*.raw"))
        if rfiles:
            run_entries.append((rnum, rfiles[len(rfiles) // 2], active_by_run[rnum]))
    if len(run_entries) < n_shards:
        raise FileNotFoundError(
            f"Expected >= {n_shards} 2025 raw25 CR runs (>= {RAW25_MIN_WAVE_RANGE_RUN}), found {len(run_entries)}"
        )
    idxs = (
        [int(round(i * (len(run_entries) - 1) / float(n_shards - 1))) for i in range(n_shards)]
        if n_shards > 1
        else [0]
    )
    out: list[dict[str, Any]] = []
    for ord_i, r_idx in enumerate(idxs):
        rnum, fp, ev_map = run_entries[r_idx]
        out.append({
            "year": 2025,
            "run": int(rnum),
            "slice_idx": ord_i,
            "inputs": [to_xrootd_url(fp)],
            "target_event_ids": sorted(ev_map.keys()),
            "target_meta": {str(k): v for k, v in sorted(ev_map.items())},
        })
    return out


def _build_2026_cr_run_buckets(
    s231_vault_dir: Path,
    n_buckets: int = 16,
) -> list[dict[str, Any]]:
    """Pack 2026 CR (`run >= 21500, stream_tag == 2, 0 SR`) runs into `n_buckets` ExplicitROOT run-buckets."""
    loc_tsv = s231_vault_dir / "s231_locator_wave1c_loc_data2526_targets.tsv"
    if not loc_tsv.is_file():
        raise FileNotFoundError(f"Missing 2025-2026 CR locator TSV: {loc_tsv}")
    active_by_run = _extract_s231_cr_meta_by_run(
        s231_vault_dir / "s231_data_2526_cr.root",
        allowed_stream_tags=frozenset({2, 3}),
        min_run=DATA26_CR_MIN_RUN,
    )

    rec_cache: dict[str, dict[int, str]] = {}
    fp_cache: dict[tuple[int, str], tuple[list[str], bool]] = {}
    by_run_xaods: dict[int, set[str]] = {}
    by_run_eids: dict[int, set[int]] = {}
    by_run_partial: dict[int, bool] = {}

    with open(loc_tsv, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            r = int(row["run"])
            stag = int(row["stream_tag"])
            if stag not in (2, 3):
                raise RuntimeError(
                    f"FAIL-CLOSED BLINDING LOCK on {loc_tsv}: forbidden stream_tag={stag} at run={r}!"
                )
            if r < DATA26_CR_MIN_RUN:
                continue
            ev_id = int(row["event_id"])
            rmap = active_by_run.get(r)
            if not rmap or ev_id not in rmap:
                continue
            fp_str = str(row["file_path"]).strip()
            rk = (r, fp_str)
            if rk not in fp_cache:
                fp_cache[rk] = _resolve_2026_phys_to_xaods(r, fp_str, rec_cache)
            xaods, skipped_corrupt = fp_cache[rk]
            if not xaods:
                continue
            by_run_xaods.setdefault(r, set()).update(xaods)
            by_run_eids.setdefault(r, set()).add(ev_id)
            by_run_partial[r] = by_run_partial.get(r, False) or bool(skipped_corrupt)

    runs_sorted = sorted(by_run_eids.keys())
    if not runs_sorted:
        raise FileNotFoundError("Zero 2026 CR runs (>= 21500) resolved with live p0015 xAODs!")

    n_eff = min(int(n_buckets), len(runs_sorted))
    # Greedy LPT bin-packing sorted descending by (n_xaods, n_events) to eliminate 12x-15x bucket imbalance!
    runs_by_load = sorted(
        runs_sorted,
        key=lambda r_v: (-len(by_run_xaods[r_v]), -len(by_run_eids[r_v]), int(r_v)),
    )
    bucket_loads: list[list[int]] = [[0, 0] for _ in range(n_eff)]  # [n_xaods, n_events]
    run_chunks: list[list[int]] = [[] for _ in range(n_eff)]
    for r_val in runs_by_load:
        best_b = min(range(n_eff), key=lambda bi: (bucket_loads[bi][0], bucket_loads[bi][1], bi))
        run_chunks[best_b].append(int(r_val))
        bucket_loads[best_b][0] += len(by_run_xaods[r_val])
        bucket_loads[best_b][1] += len(by_run_eids[r_val])
    run_chunks = [sorted(c) for c in run_chunks if c]
    buckets: list[dict[str, Any]] = []
    for b_idx, r_chunk in enumerate(run_chunks):
        run_groups: list[dict[str, Any]] = []
        all_inputs: list[str] = []
        run_event_pairs: list[list[int]] = []
        merged_meta: dict[str, dict[str, Any]] = {}
        for r_val in r_chunk:
            r_int = int(r_val)
            inps_r = [to_xrootd_url(p) for p in sorted(by_run_xaods[r_int])]
            eids_r = sorted(by_run_eids[r_int])
            for ev_id in eids_r:
                run_event_pairs.append([r_int, int(ev_id)])
                merged_meta[f"{r_int}:{ev_id}"] = active_by_run[r_int][ev_id]
            run_groups.append({
                "run": r_int,
                "inputs": inps_r,
                "event_ids": eids_r,
                "allow_partial_slice": bool(by_run_partial.get(r_int, False)),
            })
            all_inputs.extend(inps_r)
        buckets.append({
            "year": 2026,
            "b_idx": b_idx,
            "runs": [int(x) for x in r_chunk],
            "inputs": all_inputs,
            "run_groups": run_groups,
            "run_event_pairs": run_event_pairs,
            "target_meta": merged_meta,
        })
    return buckets


def _build_mc_lowp_12_slices() -> list[dict[str, Any]]:
    """Core 12-slice mc_lowp set (150k ev/pt): 10 GeV (2) + 30 GeV (2) + logE (8)."""
    def _glob_mc(pat: str) -> list[str]:
        fs = sorted(glob.glob(pat))
        if not fs:
            raise FileNotFoundError(f"Missing mc_lowp RDO files: {pat}")
        return fs

    slices: list[dict[str, Any]] = []
    f_10 = _glob_mc("/eos/experiment/faser/sim/mc22/particle_gun/100010/rdo/s0008/*.root")
    for k in range(2):
        slices.append({
            "tag": f"pg10_s{k}", "dsid": 100010, "geom": "TI12MC03",
            "input": f_10[0], "skip": 12500 * k, "nevents": 12500,
        })
    f_30 = _glob_mc("/eos/experiment/faser/sim/mc22/particle_gun/100011/rdo/s0008/*.root")
    for k in range(2):
        slices.append({
            "tag": f"pg30_s{k}", "dsid": 100011, "geom": "TI12MC03",
            "input": f_30[0], "skip": 12500 * k, "nevents": 12500,
        })
    f_log = _glob_mc("/eos/experiment/faser/sim/mc22/particle_gun/100015/rdo/s0008/*.root")[:4]
    if len(f_log) < 4:
        raise FileNotFoundError(f"Expected 4 mc22/100015 RDO files, found {len(f_log)}")
    for fi, fp in enumerate(f_log):
        for k in range(2):
            slices.append({
                "tag": f"pglog_f{fi}s{k}", "dsid": 100015, "geom": "TI12MC03",
                "input": fp, "skip": 12500 * k, "nevents": 12500,
            })
    assert len(slices) == 12
    return slices


def _scheme_cfg_for_year(scheme_key: str, year: int, geom: str) -> dict[str, Any]:
    yr2 = YEAR_TO_2DIGIT[int(year)]
    if scheme_key == "A":
        return {
            "config_id": 200, "config_name": "S235_SCHEME_A",
            "dz_geo_mm": 0.000, "dz_tag": "0000", "ift_env_margin_mm": 7.0,
            "align_bundle": "s235_rigid5_schemeA_geo0_cool0",
            "geomdb_rel": "", "matmap_rel": _matmap_rel(geom, "0000"),
        }
    if scheme_key == "B":
        return {
            "config_id": 201, "config_name": "S235_SCHEME_B",
            "dz_geo_mm": -27.000, "dz_tag": "m2700", "ift_env_margin_mm": 7.0,
            "align_bundle": "s235_rigid5_schemeB_geom27_cool0",
            "geomdb_rel": _geomdb_rel(-27.000, "m2700"), "matmap_rel": _matmap_rel(geom, "m2700"),
        }
    if scheme_key == "C":
        return {
            "config_id": 202, "config_name": "S235_SCHEME_C",
            "dz_geo_mm": -27.000, "dz_tag": "m2700", "ift_env_margin_mm": 7.0,
            "align_bundle": "s235_rigid5_schemeC_geom27_coolyr",
            "geomdb_rel": _geomdb_rel(-27.000, "m2700"), "matmap_rel": _matmap_rel(geom, "m2700"),
        }
    if scheme_key == "D":
        dz_y = float(YEAR_OPT_DZ_MM[int(year)])
        dz_tag = f"opt{yr2}"
        return {
            "config_id": 203, "config_name": "S235_SCHEME_D",
            "dz_geo_mm": dz_y, "dz_tag": dz_tag, "ift_env_margin_mm": 7.0,
            "align_bundle": f"s235_rigid5_schemeD_geoyr_cool0_{yr2}",
            "geomdb_rel": _geomdb_rel(dz_y, dz_tag), "matmap_rel": _matmap_rel(geom, dz_tag),
        }
    if scheme_key == "CP":
        return {
            "config_id": 204, "config_name": "S235_SCHEME_CP",
            "dz_geo_mm": -27.000, "dz_tag": "m2700", "ift_env_margin_mm": 7.0,
            "align_bundle": "s235_rigid5_schemeCp_016661",
            "geomdb_rel": _geomdb_rel(-27.000, "m2700"), "matmap_rel": _matmap_rel(geom, "m2700"),
        }
    raise ValueError(f"Unknown Pillar 1 scheme_key: {scheme_key!r}")


def build_w2a_p1_schemes_jobs(s231_vault_dir: Path) -> list[dict[str, Any]]:
    """Wave 2A (`w2a_p1_schemes`): 161 5-yr Data jobs (A/B/C/D + C') + 120 MC truth jobs = 281 jobs."""
    clean_slices = _build_clean3st_p1_slices()
    raw25_slices = _build_raw25_cr_slices(s231_vault_dir, n_shards=10)
    cr26_buckets = _build_2026_cr_run_buckets(s231_vault_dir, n_buckets=16)
    mc_slices = _build_mc_lowp_12_slices()

    jobs: list[dict[str, Any]] = []

    # 1. Schemes A, B, C, D across all 5 years (39 shards/scheme x 4 = 156 jobs)
    for skey in ("A", "B", "C", "D"):
        for sl in clean_slices:
            cfg = _scheme_cfg_for_year(skey, sl["year"], sl["geom"])
            jrec = {
                "job_id": f"s235_p1_{skey.lower()}_{sl['era_tag']}_s{sl['slice_idx']:02d}",
                "vault_group": f"p1_{cfg['config_name']}_{sl['era_tag']}",
                "dataset_split": "clean3st",
                "input_mode": "clean_align_raw",
                "is_mc": False,
                "run": int(sl["run"]),
                "geom": str(sl["geom"]),
                "cond": str(sl["cond"]),
                "dataset_id": int(sl["dataset_id"]),
                "file_seq": int(sl["slice_idx"]),
                "sample_kind": SAMPLE_KIND_CLEAN_ALIGN,
                "stream_tag": STREAM_TAG_CLEAN_ALIGN,
                "inputs": list(sl["inputs"]),
                "skip": int(sl["skip"]),
                "nevents": int(sl["nevents"]),
                **cfg,
            }
            assert_event_matches_dataset_split_s235("clean3st", False, jrec["run"], stream_tag=jrec["stream_tag"])
            jobs.append(jrec)

        for sl in raw25_slices:
            cfg = _scheme_cfg_for_year(skey, 2025, "TI12Data05")
            jrec = {
                "job_id": f"s235_p1_{skey.lower()}_raw25_r{sl['run']}_s{sl['slice_idx']:02d}",
                "vault_group": f"p1_{cfg['config_name']}_raw25_cr",
                "dataset_split": "raw25_cr",
                "input_mode": "data_raw25",
                "is_mc": False,
                "run": int(sl["run"]),
                "geom": "TI12Data05",
                "cond": "OFLCOND-FASER-06",
                "dataset_id": 9400,
                "file_seq": int(sl["slice_idx"]),
                "sample_kind": SAMPLE_KIND_DATA,
                "stream_tag": 3,
                "inputs": list(sl["inputs"]),
                "target_event_ids": list(sl["target_event_ids"]),
                "target_meta": dict(sl["target_meta"]),
                "allowed_stream_tags": [3],
                "skip": 0,
                "nevents": -1,
                **cfg,
            }
            assert_event_matches_dataset_split_s235("raw25_cr", False, jrec["run"], stream_tag=3)
            jobs.append(jrec)

        for bkt in cr26_buckets:
            cfg = _scheme_cfg_for_year(skey, 2026, "TI12Data05")
            jrec = {
                "job_id": f"s235_p1_{skey.lower()}_data26cr_b{bkt['b_idx']:02d}",
                "vault_group": f"p1_{cfg['config_name']}_data26_cr",
                "dataset_split": "data26_cr",
                "input_mode": "data_xaod_2526_cr",
                "is_mc": False,
                "run": int(bkt["runs"][0]),
                "runs": list(bkt["runs"]),
                "geom": "TI12Data05",
                "cond": "OFLCOND-FASER-06",
                "dataset_id": 9500,
                "file_seq": int(bkt["b_idx"]),
                "sample_kind": SAMPLE_KIND_DATA,
                "stream_tag": 2,
                "inputs": list(bkt["inputs"]),
                "run_groups": list(bkt["run_groups"]),
                "run_event_pairs": list(bkt["run_event_pairs"]),
                "target_meta": dict(bkt["target_meta"]),
                "allowed_stream_tags": [2],
                "skip": 0,
                "nevents": -1,
                **cfg,
            }
            assert_event_matches_dataset_split_s235("data26_cr", False, jrec["run"], stream_tag=2)
            jobs.append(jrec)

    # 2. Scheme C' (016661 only, 5 shards -> 161 Data jobs total)
    for sl in [s for s in clean_slices if s["era_tag"] == "016661"]:
        cfg = _scheme_cfg_for_year("CP", 2024, sl["geom"])
        jrec = {
            "job_id": f"s235_p1_cp_{sl['era_tag']}_s{sl['slice_idx']:02d}",
            "vault_group": f"p1_{cfg['config_name']}_{sl['era_tag']}",
            "dataset_split": "clean3st",
            "input_mode": "clean_align_raw",
            "is_mc": False,
            "run": int(sl["run"]),
            "geom": str(sl["geom"]),
            "cond": str(sl["cond"]),
            "dataset_id": int(sl["dataset_id"]),
            "file_seq": int(sl["slice_idx"]),
            "sample_kind": SAMPLE_KIND_CLEAN_ALIGN,
            "stream_tag": STREAM_TAG_CLEAN_ALIGN,
            "inputs": list(sl["inputs"]),
            "skip": int(sl["skip"]),
            "nevents": int(sl["nevents"]),
            **cfg,
        }
        jobs.append(jrec)

    # 3. MC Truth Year-Residual Injection (10 pts x 12 slices = 120 jobs -> 281 total)
    for cfg_id, cfg_name, dz_tag, dz_val in P1_MC_INJ_GRID:
        for sl_i, sl in enumerate(mc_slices):
            jrec = {
                "job_id": f"s235_p1_mc_{dz_tag}_{sl['tag']}",
                "vault_group": f"p1_mc_lowp_{cfg_name}",
                "dataset_split": "mc_lowp",
                "input_mode": "mc_rdo",
                "is_mc": True,
                "run": int(sl["dsid"]),
                "geom": str(sl["geom"]),
                "cond": "",
                "dataset_id": 9600,
                "file_seq": sl_i,
                "sample_kind": SAMPLE_KIND_MUONGUN,
                "stream_tag": 0,
                "inputs": [to_xrootd_url(str(sl["input"]))],
                "skip": int(sl["skip"]),
                "nevents": int(sl["nevents"]),
                "config_id": int(cfg_id),
                "config_name": str(cfg_name),
                "dz_geo_mm": float(dz_val),
                "dz_tag": str(dz_tag),
                "ift_env_margin_mm": 7.0,
                "align_bundle": "none",
                "geomdb_rel": _geomdb_rel(dz_val, dz_tag),
                "matmap_rel": _matmap_rel(str(sl["geom"]), dz_tag),
            }
            jobs.append(jrec)

    return jobs


def build_w2b_p2_scan2a_jobs(s231_vault_dir: Path) -> list[dict[str, Any]]:
    """Wave 2B (`w2b_p2_scan2a`): 19 dz_cool x {2.0, 7.0} mm env scan = 76 + 190 + 120 = 386 jobs."""
    clean_16661 = [s for s in _build_clean3st_p1_slices() if s["era_tag"] == "016661"][:2]
    raw25_sub = _build_raw25_cr_slices(s231_vault_dir, n_shards=5)
    mc_all = _build_mc_lowp_12_slices()
    mc_rep4 = [mc_all[0], mc_all[2], mc_all[4], mc_all[6]]  # 1x10GeV + 1x30GeV + 2xlogE = 50k ev/pt

    jobs: list[dict[str, Any]] = []
    for env_idx, env_mm in enumerate((2.0, 7.0)):
        env_tag = "e20" if env_mm < 4.0 else "e70"
        for pt_idx, (c_tag, c_val) in enumerate(EXP2A_DZ_COOL_GRID):
            cfg_id = 300 + env_idx * 50 + pt_idx
            cfg_name = f"EXP2A_{env_tag.upper()}_{c_tag.upper()}"

            # 1. 016661 (2 shards/pt x 38 = 76 jobs)
            for sl in clean_16661:
                jrec = {
                    "job_id": f"s235_e2a_{env_tag}_{c_tag}_016661_s{sl['slice_idx']:02d}",
                    "vault_group": f"exp2a_{env_tag}_{c_tag}_016661",
                    "dataset_split": "exp2a_scan",
                    "input_mode": "clean_align_raw",
                    "is_mc": False,
                    "run": 16661,
                    "geom": "TI12Data04",
                    "cond": "OFLCOND-FASER-06",
                    "dataset_id": 9310,
                    "file_seq": int(sl["slice_idx"]),
                    "sample_kind": SAMPLE_KIND_CLEAN_ALIGN,
                    "stream_tag": STREAM_TAG_CLEAN_ALIGN,
                    "inputs": list(sl["inputs"]),
                    "skip": int(sl["skip"]),
                    "nevents": int(sl["nevents"]),
                    "config_id": int(cfg_id),
                    "config_name": cfg_name,
                    "dz_geo_mm": -27.000,
                    "dz_cool_mm": float(c_val),
                    "dz_tag": "m2700",
                    "ift_env_margin_mm": float(env_mm),
                    "align_bundle": f"s235_exp2a_cool_{c_tag}",
                    "geomdb_rel": _geomdb_rel(-27.000, "m2700"),
                    "matmap_rel": _matmap_rel("TI12Data04", "m2700"),
                }
                jobs.append(jrec)

            # 2. 2025 raw25 CR (5 shards/pt x 38 = 190 jobs, 0 SR)
            for sl in raw25_sub:
                jrec = {
                    "job_id": f"s235_e2a_{env_tag}_{c_tag}_raw25_r{sl['run']}_s{sl['slice_idx']:02d}",
                    "vault_group": f"exp2a_{env_tag}_{c_tag}_raw25_cr",
                    "dataset_split": "exp2a_scan",
                    "input_mode": "data_raw25",
                    "is_mc": False,
                    "run": int(sl["run"]),
                    "geom": "TI12Data05",
                    "cond": "OFLCOND-FASER-06",
                    "dataset_id": 9410,
                    "file_seq": int(sl["slice_idx"]),
                    "sample_kind": SAMPLE_KIND_DATA,
                    "stream_tag": 3,
                    "inputs": list(sl["inputs"]),
                    "target_event_ids": list(sl["target_event_ids"]),
                    "target_meta": dict(sl["target_meta"]),
                    "allowed_stream_tags": [3],
                    "skip": 0,
                    "nevents": -1,
                    "config_id": int(cfg_id),
                    "config_name": cfg_name,
                    "dz_geo_mm": -27.000,
                    "dz_cool_mm": float(c_val),
                    "dz_tag": "m2700",
                    "ift_env_margin_mm": float(env_mm),
                    "align_bundle": f"s235_exp2a_cool_{c_tag}",
                    "geomdb_rel": _geomdb_rel(-27.000, "m2700"),
                    "matmap_rel": _matmap_rel("TI12Data05", "m2700"),
                }
                jobs.append(jrec)

            # 3. mc_lowp (4 shards/pt: all 19 pts at env=2.0 + 11 key cliff/window pts at env=7.0 = 120 jobs)
            if env_mm < 4.0 or (c_tag in EXP2A_MC_ENV7_KEY_TAGS):
                for sl_i, sl in enumerate(mc_rep4):
                    jrec = {
                        "job_id": f"s235_e2a_{env_tag}_{c_tag}_mc_{sl['tag']}",
                        "vault_group": f"exp2a_{env_tag}_{c_tag}_mc_lowp",
                        "dataset_split": "exp2a_scan",
                        "input_mode": "mc_rdo",
                        "is_mc": True,
                        "run": int(sl["dsid"]),
                        "geom": str(sl["geom"]),
                        "cond": "",
                        "dataset_id": 9610,
                        "file_seq": sl_i,
                        "sample_kind": SAMPLE_KIND_MUONGUN,
                        "stream_tag": 0,
                        "inputs": [to_xrootd_url(str(sl["input"]))],
                        "skip": int(sl["skip"]),
                        "nevents": int(sl["nevents"]),
                        "config_id": int(cfg_id),
                        "config_name": cfg_name,
                        "dz_geo_mm": 0.000,
                        "dz_cool_mm": float(c_val),
                        "dz_tag": "0000",
                        "ift_env_margin_mm": float(env_mm),
                        "align_bundle": f"s235_exp2a_mc_cool_{c_tag}",
                        "geomdb_rel": "",
                        "matmap_rel": _matmap_rel(str(sl["geom"]), "0000"),
                    }
                    jobs.append(jrec)

    assert len(jobs) == 386, f"Expected 386 Wave 2B jobs, got {len(jobs)}"
    return jobs


# ---------------------------------------------------------------------------
# 4. Per-Wave Clean Runtime Overlay Tarball Builder (Zero Symlinks, Pure Stock 92edaf0d)
# ---------------------------------------------------------------------------

def _resolve_s235_cool_bundle(bundle_key: str, geom_align_dir: Path) -> tuple[Path, Path, list[Path]]:
    bdir = geom_align_dir / "cool" / bundle_key
    if not bdir.is_dir():
        raise FileNotFoundError(f"Missing Stage 235 COOL bundle dir: {bdir}")
    dbs = sorted(bdir.glob("*.db"))
    cats = sorted(bdir.glob("*PoolFileCatalog.xml"))
    if not (dbs and cats):
        raise FileNotFoundError(f"Missing *.db or *PoolFileCatalog.xml in {bdir}")
    db_p, cat_p = dbs[0], cats[0]
    pools = [bdir / bn for bn in _parse_catalog_pool_basenames(cat_p)]
    for pp in pools:
        if not (pp.is_file() and pp.stat().st_size > 0):
            raise FileNotFoundError(f"Missing POOL file for {bundle_key}: {pp}")
    return db_p, cat_p, pools


def _collect_s235_overlay_fingerprints(
    *,
    needed_geomdb_rels: Sequence[str],
    needed_matmap_rels: Sequence[str],
    needed_cool_bundles: Sequence[str],
    ov_s234_run: Path,
    geom_align_dir: Path,
) -> tuple[
    list[tuple[str, Path]],
    list[tuple[str, Path]],
    dict[str, tuple[Path, Path, list[Path]]],
    list[list[Any]],
]:
    c92_root = Path(CALYPSO_92EDAF0D_INSTALL)
    asetup_p = Path(ASETUP_FASER)

    geomdb_files: list[tuple[str, Path]] = []
    for rel in sorted({r for r in needed_geomdb_rels if r}):
        p = geom_align_dir / rel
        if not (p.is_file() and p.stat().st_size > 0):
            raise FileNotFoundError(f"Missing patched geomDB_sqlite: {p}")
        geomdb_files.append((rel, p))

    matmap_files: list[tuple[str, Path]] = []
    for rel in sorted({r for r in needed_matmap_rels if r}):
        p = geom_align_dir / rel
        if not (p.is_file() and p.stat().st_size > 0):
            raise FileNotFoundError(f"Missing Mode-1 rotated matmap JSON: {p}")
        with p.open("rb") as fh:
            head = fh.read(64)
        if head[:2] == b"\x1f\x8b" or head.lstrip(b"\xef\xbb\xbf \t\r\n")[:1] != b"{":
            raise RuntimeError(f"Material map is not uncompressed JSON: {p}")
        matmap_files.append((rel, p))

    cool_bundles: dict[str, tuple[Path, Path, list[Path]]] = {}
    for bkey in sorted({b for b in needed_cool_bundles if b and b != "none"}):
        cool_bundles[bkey] = _resolve_s235_cool_bundle(bkey, geom_align_dir)

    fp_paths: list[Path] = [
        asetup_p,
        c92_root / "setup.sh",
        c92_root / "lib" / "libFaserActsGeometryLib.so",
        c92_root / "lib" / "libFaserActsGeometry.so",
        c92_root / "lib" / "libFaserActsKalmanFilter.so",
        c92_root / "include" / "FaserDetDescr" / "FaserDetectorID.h",
        ov_s234_run / "setup.sh",
        ov_s234_run / "lib" / "libTrkAlgorithms.so",
        ov_s234_run / "lib" / "libS234GeoModelStudy.so",
        ov_s234_run / "lib" / "S234WorkDir.components",
        ov_s234_run / "lib" / "S234WorkDir.confdb2",
    ]
    fp_paths.extend(p for _, p in geomdb_files)
    fp_paths.extend(p for _, p in matmap_files)
    for db_p, cat_p, pools in cool_bundles.values():
        fp_paths.extend([db_p, cat_p])
        fp_paths.extend(pools)

    fingerprints: list[list[Any]] = []
    for p in fp_paths:
        if not p.is_file():
            raise FileNotFoundError(f"Missing overlay source file for fingerprint: {p}")
        st = p.stat()
        fingerprints.append([os.path.realpath(str(p)), int(st.st_size), int(st.st_mtime_ns)])
    fingerprints.sort(key=lambda x: x[0])
    return geomdb_files, matmap_files, cool_bundles, fingerprints


def _verify_s235_overlay_members(
    tar_zst: Path,
    *,
    geomdb_rels: Sequence[str],
    matmap_rels: Sequence[str],
    cool_bundle_keys: Sequence[str],
) -> None:
    """Fail-closed post-build archive check: 0 symlinks, size cap, required core/DB/matmap/COOL members."""
    if not (tar_zst.is_file() and tar_zst.stat().st_size > 0):
        raise FileNotFoundError(f"Missing or empty overlay tarball: {tar_zst}")
    if tar_zst.stat().st_size >= MAX_OVERLAY_TARZST_BYTES:
        raise RuntimeError(f"Overlay tarball {tar_zst} exceeds size ceiling: {tar_zst.stat().st_size / 1048576.0:.2f} MiB")
    res_v = subprocess.run(["tar", "--zstd", "-tvf", str(tar_zst)], capture_output=True, text=True)
    if res_v.returncode != 0:
        raise RuntimeError(f"Failed to verify overlay tarball {tar_zst}: {res_v.stderr.strip()}")
    symlinks: list[str] = []
    members: set[str] = set()
    for ln in res_v.stdout.splitlines():
        if not ln.strip():
            continue
        if ln.startswith("l"):
            symlinks.append(ln)
            continue
        parts = ln.split(None, 5)
        if len(parts) >= 6:
            members.add(parts[5].lstrip("./").rstrip("/"))
    if symlinks:
        raise RuntimeError(f"ZERO-SYMLINK OVERLAY VIOLATION in {tar_zst}: {symlinks[:5]}")

    req = [
        "asetup.faser", "c92/setup.sh",
        "c92/lib/libFaserActsGeometryLib.so", "c92/lib/libFaserActsGeometry.so", "c92/lib/libFaserActsKalmanFilter.so",
        "s234/setup.sh", "s234/lib/libTrkAlgorithms.so", "s234/lib/libS234GeoModelStudy.so",
        "s234/lib/S234WorkDir.components", "s234/lib/S234WorkDir.confdb2",
        "cool_dbs/cool_manifest.json",
    ] + [r for r in geomdb_rels if r] + [r for r in matmap_rels if r]
    missing = [m for m in req if m not in members]
    if missing:
        raise RuntimeError(f"OVERLAY VERIFICATION FAILED: missing required members: {missing[:15]}")
    for forbidden in (
        "s234/lib/libFaserActsGeometryLib.so", "s234/lib/libFaserActsGeometry.so",
        "s234/lib/libFaserActsKalmanFilter.so",
        "s234/python/FaserActsGeometry", "s234/python/TrkAlgorithms", "s234/python/FaserActsKalmanFilter",
    ):
        if forbidden in members or any(m.startswith(forbidden + "/") for m in members):
            raise RuntimeError(f"OVERLAY SHADOWING VIOLATION: forbidden member {forbidden!r} in {tar_zst}!")
    for bkey in cool_bundle_keys:
        if not bkey or bkey == "none":
            continue
        b_mems = [m for m in members if m.startswith(f"cool_dbs/{bkey}/")]
        if not (
            any(m.endswith(".db") for m in b_mems)
            and any(m.endswith("PoolFileCatalog.xml") for m in b_mems)
            and any(m.endswith(".pool.root") for m in b_mems)
        ):
            raise RuntimeError(f"OVERLAY COOL BUNDLE INCOMPLETE for {bkey!r} in {tar_zst}!")


def build_s235_wave_overlay_tarball(
    dst_path: Path,
    *,
    needed_geomdb_rels: Sequence[str],
    needed_matmap_rels: Sequence[str],
    needed_cool_bundles: Sequence[str],
    ov_s234_run: Path = DEFAULT_OV_S234_RUN,
    geom_align_dir: Path = DEFAULT_S235_GEOM_ALIGN_DIR,
) -> dict[str, Any]:
    """Build clean Stage 235 Env C runtime overlay tar.zst (0 symlinks, pure stock 92edaf0d + S234WorkDir)."""
    t0 = time.monotonic()
    c92_root = Path(CALYPSO_92EDAF0D_INSTALL)
    asetup_p = Path(ASETUP_FASER)
    for req_p in (c92_root, ov_s234_run, asetup_p):
        if not req_p.exists():
            raise FileNotFoundError(f"Missing required overlay source: {req_p}")

    strip_bin = shutil.which("strip") or "/usr/bin/strip"
    if not Path(strip_bin).is_file():
        raise FileNotFoundError(f"Missing strip binary: {strip_bin}")

    for req_s234 in (
        "setup.sh", "lib/libTrkAlgorithms.so", "lib/libS234GeoModelStudy.so",
        "lib/S234WorkDir.components", "lib/S234WorkDir.confdb2",
    ):
        lp = ov_s234_run / req_s234
        if not (lp.is_file() and lp.stat().st_size > 0):
            raise FileNotFoundError(f"Missing compiled S234WorkDir artifact: {lp}")

    for forbidden_s234 in (
        "lib/libFaserActsGeometryLib.so",
        "lib/libFaserActsGeometry.so",
        "lib/libFaserActsKalmanFilter.so",
        "python/FaserActsGeometry",
        "python/TrkAlgorithms",
        "python/FaserActsKalmanFilter",
    ):
        if (ov_s234_run / forbidden_s234).exists():
            raise RuntimeError(f"Forbidden library/PYTHONPATH override in S234WorkDir: {ov_s234_run / forbidden_s234}")

    geomdb_files, matmap_files, cool_bundles, fingerprints = _collect_s235_overlay_fingerprints(
        needed_geomdb_rels=needed_geomdb_rels,
        needed_matmap_rels=needed_matmap_rels,
        needed_cool_bundles=needed_cool_bundles,
        ov_s234_run=ov_s234_run,
        geom_align_dir=geom_align_dir,
    )

    dst_path = dst_path.expanduser().resolve()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = dst_path.with_name(f".tmp_{dst_path.stem}.{os.getpid()}.tar")
    tmp_zst = dst_path.with_name(f".tmp_{dst_path.name}.{os.getpid()}.s235.tmp")
    skip_dirs = {"objects-RelWithDebInfo", "objects-Release", "src", "include", "test", "tests", "__pycache__"}
    n_files = 0
    n_stripped = 0

    with tempfile.TemporaryDirectory(prefix=f"s235_ov_{os.getpid()}_") as tmpdir:
        tmp_p = Path(tmpdir)

        def _add_stripped_so(tar: tarfile.TarFile, real_so: str, arc_name: str) -> None:
            nonlocal n_files, n_stripped
            tso = tmp_p / f"lib_{n_stripped}_{os.path.basename(real_so)}"
            shutil.copy2(real_so, tso)
            os.chmod(tso, 0o755)
            sres = subprocess.run([strip_bin, "--strip-debug", str(tso)], capture_output=True, text=True)
            if sres.returncode != 0:
                raise RuntimeError(f"strip failed on {real_so}: {sres.stderr.strip()}")
            ti = tarfile.TarInfo(name=arc_name)
            ti.type = tarfile.REGTYPE
            ti.mode = 0o755
            ti.size = tso.stat().st_size
            ti.mtime = int(os.path.getmtime(real_so))
            with tso.open("rb") as fh:
                tar.addfile(ti, fileobj=fh)
            tso.unlink()
            n_stripped += 1
            n_files += 1

        def _add_reg(tar: tarfile.TarFile, real_fp: str, arc_name: str) -> None:
            nonlocal n_files
            st = os.stat(real_fp)
            ti = tarfile.TarInfo(name=arc_name)
            ti.type = tarfile.REGTYPE
            ti.mode = st.st_mode & 0o777
            ti.size = st.st_size
            ti.mtime = int(st.st_mtime)
            with open(real_fp, "rb") as fh:
                tar.addfile(ti, fileobj=fh)
            n_files += 1

        def _add_tree(tar: tarfile.TarFile, src_root: Path, arc_prefix: str) -> None:
            allowed_real = os.path.realpath(str(src_root)).rstrip("/")
            ti_r = tarfile.TarInfo(name=arc_prefix)
            ti_r.type = tarfile.DIRTYPE
            ti_r.mode = 0o755
            tar.addfile(ti_r)
            for dirpath, dirnames, filenames in os.walk(str(src_root), followlinks=False):
                dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
                rel_d = os.path.relpath(dirpath, str(src_root))
                base_arc = arc_prefix if rel_d == "." else f"{arc_prefix}/{rel_d}"
                for dname in list(dirnames):
                    full_d = os.path.join(dirpath, dname)
                    arc_d = f"{base_arc}/{dname}"
                    if os.path.islink(full_d):
                        real_d = os.path.realpath(full_d)
                        if not (real_d == allowed_real or real_d.startswith(allowed_real + "/")):
                            raise RuntimeError(f"Escaping symlink in overlay: {full_d} -> {real_d}")
                        dirnames.remove(dname)
                        _add_tree(tar, Path(real_d), arc_d)
                    else:
                        ti_d = tarfile.TarInfo(name=arc_d)
                        ti_d.type = tarfile.DIRTYPE
                        ti_d.mode = 0o755
                        tar.addfile(ti_d)
                for fname in sorted(filenames):
                    if fname.endswith((".dbg", ".pyc", "_test.py")) or (
                        fname.startswith("test_") and fname.endswith(".py")
                    ):
                        continue
                    full_f = os.path.join(dirpath, fname)
                    if os.path.islink(full_f):
                        tgt = os.readlink(full_f)
                        real_f = os.path.realpath(full_f)
                        if (
                            tgt.startswith("/")
                            or "/eos/" in tgt
                            or not real_f.startswith(allowed_real + "/")
                            or not os.path.isfile(real_f)
                        ):
                            raise RuntimeError(f"Escaping/broken file symlink in overlay: {full_f} -> {tgt}")
                    else:
                        real_f = full_f
                    if not os.path.isfile(real_f):
                        continue
                    arc_f = f"{base_arc}/{fname}"
                    if fname.endswith(".so") or ".so." in fname:
                        _add_stripped_so(tar, real_f, arc_f)
                    else:
                        _add_reg(tar, real_f, arc_f)

        def _add_headers(tar: tarfile.TarFile, inc_root: Path, arc_prefix: str, allowed_root: Path) -> None:
            allowed_real = os.path.realpath(str(allowed_root)).rstrip("/")
            exts = (".h", ".hh", ".hpp", ".icc", ".ipp", ".tcc", ".def")
            seen_dirs: set[str] = set()
            ti_r = tarfile.TarInfo(name=arc_prefix)
            ti_r.type = tarfile.DIRTYPE
            ti_r.mode = 0o755
            tar.addfile(ti_r)
            for dirpath, dirnames, filenames in os.walk(str(inc_root), followlinks=True):
                rd = os.path.realpath(dirpath)
                if not (rd == allowed_real or rd.startswith(allowed_real + "/")) or rd in seen_dirs:
                    dirnames[:] = []
                    continue
                seen_dirs.add(rd)
                dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
                rel_d = os.path.relpath(dirpath, str(inc_root))
                base_arc = arc_prefix if rel_d == "." else f"{arc_prefix}/{rel_d}"
                if rel_d != ".":
                    ti_d = tarfile.TarInfo(name=base_arc)
                    ti_d.type = tarfile.DIRTYPE
                    ti_d.mode = 0o755
                    tar.addfile(ti_d)
                for fname in sorted(filenames):
                    if not fname.endswith(exts):
                        continue
                    real_f = os.path.realpath(os.path.join(dirpath, fname))
                    if os.path.isfile(real_f) and real_f.startswith(allowed_real + "/"):
                        _add_reg(tar, real_f, f"{base_arc}/{fname}")

        try:
            with tarfile.open(tmp_tar, "w") as tar:
                _add_tree(tar, c92_root, "c92")
                _add_headers(tar, c92_root / "include", "c92/include", c92_root)
                _add_tree(tar, ov_s234_run, "s234")
                for rel, fp in geomdb_files:
                    _add_reg(tar, os.path.realpath(str(fp)), rel)
                for rel, fp in matmap_files:
                    _add_reg(tar, os.path.realpath(str(fp)), rel)

                cool_manifest: dict[str, dict[str, Any]] = {}
                for bkey, (db_p, cat_p, pools) in sorted(cool_bundles.items()):
                    b_arc = f"cool_dbs/{bkey}"
                    _add_reg(tar, os.path.realpath(str(db_p)), f"{b_arc}/{db_p.name}")
                    sanitized_cat = rewrite_align_catalog_pfns(cat_p.read_text(encoding="utf-8"), ".")
                    tmp_cat = tmp_p / f"san_{bkey}_{cat_p.name}"
                    tmp_cat.write_text(sanitized_cat, encoding="utf-8")
                    _add_reg(tar, str(tmp_cat), f"{b_arc}/{cat_p.name}")
                    for pp in pools:
                        _add_reg(tar, os.path.realpath(str(pp)), f"{b_arc}/{pp.name}")
                    cool_manifest[bkey] = {
                        "dir": b_arc,
                        "db": f"{b_arc}/{db_p.name}",
                        "catalog": f"{b_arc}/{cat_p.name}",
                        "n_pools": len(pools),
                    }
                cm_path = tmp_p / "cool_manifest.json"
                cm_path.write_text(json.dumps(cool_manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                _add_reg(tar, str(cm_path), "cool_dbs/cool_manifest.json")
                _add_reg(tar, os.path.realpath(str(asetup_p)), "asetup.faser")

            res = subprocess.run(
                ["zstd", "-T1", "-3", "-q", "-f", str(tmp_tar), "-o", str(tmp_zst)],
                capture_output=True, text=True,
            )
            if res.returncode != 0:
                raise RuntimeError(f"zstd compression failed: {res.stderr.strip()}")
            zst_sz = tmp_zst.stat().st_size
            if zst_sz >= MAX_OVERLAY_TARZST_BYTES:
                raise RuntimeError(
                    f"Overlay tarball {tmp_zst} exceeds ceiling: {zst_sz / 1048576.0:.2f} MiB"
                )
            _verify_s235_overlay_members(
                tmp_zst,
                geomdb_rels=[r for r, _ in geomdb_files],
                matmap_rels=[r for r, _ in matmap_files],
                cool_bundle_keys=sorted(cool_bundles.keys()),
            )
            os.replace(tmp_zst, dst_path)
        finally:
            tmp_tar.unlink(missing_ok=True)
            tmp_zst.unlink(missing_ok=True)

    meta = {
        "status": "built",
        "overlay_format_version": OVERLAY_FORMAT_VERSION_S235,
        "path": str(dst_path),
        "size_mb": round(dst_path.stat().st_size / 1048576.0, 3),
        "n_files": n_files,
        "n_symlinks": 0,
        "n_stripped_so": n_stripped,
        "n_geomdb": len(geomdb_files),
        "n_matmaps": len(matmap_files),
        "n_cool_bundles": len(cool_bundles),
        "geomdb_rels": [r for r, _ in geomdb_files],
        "matmap_rels": [r for r, _ in matmap_files],
        "cool_bundles": sorted(cool_bundles.keys()),
        "fingerprints": fingerprints,
        "wall_s": round(time.monotonic() - t0, 2),
    }
    write_json_atomic_strict(dst_path.with_name(f"{dst_path.name}.meta.json"), meta)
    return meta


# ---------------------------------------------------------------------------
# 5. Worker Script Renderer, Bundle Builder & Striped Submission
# ---------------------------------------------------------------------------

def render_s235_worker_script(eos_tmp_dir: Path, overlay_url: str, *, bundle_name: str = "bundle.tar.gz") -> str:
    eos_url = to_xrootd_url(str(eos_tmp_dir)).rstrip("/")
    return f"""#!/usr/bin/env bash
set -euo pipefail
JOB_ID="$1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1 ROOT_MAX_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CCACHE_DISABLE=1
export XrdSecPROTOCOL=krb5,unix XRD_PARALLELEVTLOOP=1 XRD_SUBSTREAMSPERCHANNEL=1 XRD_STREAMTIMEOUT=600
unset XRD_READAHEAD

SCRATCH=$(mktemp -d "${{_CONDOR_SCRATCH_DIR:-/tmp}}/s235_${{JOB_ID}}.XXXXXX")
ORIG_PWD="$(pwd)"
trap 'cd / 2>/dev/null || true; rm -rf "$SCRATCH"' EXIT
tar -xzf "{bundle_name}" -C "$SCRATCH"
if [[ -f "$ORIG_PWD/${{JOB_ID}}.json.gz" ]]; then
    cp -f "$ORIG_PWD/${{JOB_ID}}.json.gz" "$SCRATCH/target_meta.json.gz"
fi
cd "$SCRATCH"

python3 - "$SCRATCH/jobs_manifest.json" "$JOB_ID" "$SCRATCH/job.json" "$SCRATCH/job.env" <<'PY'
import json, shlex, sys
from pathlib import Path
jobs = {{x["job_id"]: x for x in json.loads(Path(sys.argv[1]).read_text())}}
j = jobs[sys.argv[2]]
Path(sys.argv[3]).write_text(json.dumps(j, allow_nan=False) + "\\n", encoding="utf-8")
if j.get("target_event_ids") or j.get("run_event_pairs"):
    t_payload = {{
        "blinding_guard_version": "{GUARD_VERSION}",
        "data_2526_sr_rows": 0,
        "blinding_leaked_data_2526": 0,
        "allowed_stream_tags": j.get("allowed_stream_tags", [2, 3]),
    }}
    if j.get("target_event_ids"):
        t_payload["event_ids"] = j["target_event_ids"]
    if j.get("run_event_pairs"):
        t_payload["run_event_pairs"] = j["run_event_pairs"]
    Path("target_events.json").write_text(json.dumps(t_payload, allow_nan=False) + "\\n", encoding="utf-8")
lines = [
    f"DATASET_SPLIT={{shlex.quote(str(j['dataset_split']))}}",
    f"INPUT_MODE={{shlex.quote(str(j['input_mode']))}}",
    f"CONFIG_ID={{int(j['config_id'])}}",
    f"CONFIG_NAME={{shlex.quote(str(j['config_name']))}}",
    f"DZ_GEO_MM={{shlex.quote(str(j['dz_geo_mm']))}}",
    f"IFT_ENV_MARGIN_MM={{shlex.quote(str(j.get('ift_env_margin_mm', 7.0)))}}",
    f"ALIGN_BUNDLE={{shlex.quote(str(j.get('align_bundle', 'none')))}}",
    f"GEOMDB_REL={{shlex.quote(str(j.get('geomdb_rel', '')))}}",
    f"MATMAP_REL={{shlex.quote(str(j.get('matmap_rel', '')))}}",
    f"GEOM={{shlex.quote(str(j['geom']))}}",
    f"COND={{shlex.quote(str(j.get('cond', '')))}}",
    f"IS_MC={{1 if j.get('is_mc', False) else 0}}",
    f"RUN={{int(j.get('run', 0))}}",
    f"DATASET_ID={{int(j.get('dataset_id', 0))}}",
    f"FILE_SEQ={{int(j.get('file_seq', 0))}}",
    f"SAMPLE_KIND={{int(j.get('sample_kind', 0))}}",
    f"STREAM_TAG={{int(j.get('stream_tag', 0))}}",
    f"NEVENTS={{int(j.get('nevents', -1))}}",
    f"SKIP={{int(j.get('skip', 0))}}",
]
Path(sys.argv[4]).write_text("\\n".join(lines) + "\\n", encoding="utf-8")
PY
source "$SCRATCH/job.env"
T0=$(python3 -c 'import time; print(f"{{time.monotonic():.6f}}")')

WORK_DIR="$SCRATCH/work"; ENV_DIR="$SCRATCH/env"; mkdir -p "$WORK_DIR/tmp" "$ENV_DIR"

# Stage 1: Multi-run ExplicitROOT indexing for data_xaod_2526_cr (fail-closed if indexer missing!)
USE_EXPLICIT_COLL=0
IS_PARTIAL_SLICE=0
FIRST_MATCHED_URL=""
if [[ "$INPUT_MODE" == "data_xaod_2526_cr" ]]; then
    [[ -x "$SCRATCH/s231_xaod_target_indexer" ]] || {{ echo "ERROR: missing executable s231_xaod_target_indexer for data_xaod_2526_cr" >&2; exit 15; }}
    rm -f "$WORK_DIR"/PoolFileCatalog.xml* "$WORK_DIR/s235_targets_coll.root"
    (
        set -euo pipefail
        {ENV_UNSET_BLOCK}
        set --; set +eu; source "{LCG_CPU_VIEW_SETUP}"; set -eu
        python3 - "$SCRATCH/job.json" "$SCRATCH/s231_xaod_target_indexer" "$WORK_DIR" "$SCRATCH/idx.env" "$SCRATCH/target_events.json" <<'PY'
import json, shlex, subprocess, sys
from pathlib import Path
import xml.etree.ElementTree as ET

j = json.loads(Path(sys.argv[1]).read_text())
idx_bin = sys.argv[2]
wdir = Path(sys.argv[3])
tgt_out_p = Path(sys.argv[5])
rgs = j.get("run_groups") or []
attested_pairs = {{(int(p[0]), int(p[1])) for p in (j.get("run_event_pairs") or [])}}
if not attested_pairs:
    raise RuntimeError("BLINDING LOCK: job.json missing non-empty attested run_event_pairs!")
coll_parts, cat_files_by_id = [], {{}}
matched_pairs = []
first_url, total_matched = "", 0
any_partial = False
for k, rg in enumerate(rgs):
    rnum = int(rg["run"])
    if rg.get("allow_partial_slice", False):
        any_partial = True
    inp_f = wdir / f"inputs_r{{rnum}}_{{k}}.list"
    tgt_f = wdir / f"targets_r{{rnum}}_{{k}}.json"
    col_f = wdir / f"coll_r{{rnum}}_{{k}}.root"
    cat_f = wdir / f"cat_r{{rnum}}_{{k}}.xml"
    enr_f = wdir / f"enr_r{{rnum}}_{{k}}.json"
    sum_f = wdir / f"sum_r{{rnum}}_{{k}}.json"
    inp_f.write_text("\\n".join(rg["inputs"]) + "\\n", encoding="utf-8")
    tgt_f.write_text(json.dumps({{"event_ids": rg["event_ids"]}}, allow_nan=False) + "\\n", encoding="utf-8")
    cmd = [
        idx_bin, "--expected-run", str(rnum), "--inputs-list", str(inp_f),
        "--target-events-json", str(tgt_f), "--out-collection", str(col_f),
        "--out-catalog", str(cat_f), "--out-enriched-json", str(enr_f), "--out-summary-json", str(sum_f),
    ]
    if rg.get("allow_partial_slice", False):
        cmd.append("--partial-slice")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"s231_xaod_target_indexer failed for run {{rnum}}: {{res.stderr[-400:]}}")
    s = json.loads(sum_f.read_text(encoding="utf-8"))
    n_m = int(s.get("n_targets_matched", 0))
    if n_m <= 0:
        continue
    total_matched += n_m
    if not first_url:
        first_url = str(s.get("first_matched_url", ""))
    coll_parts.append(str(col_f))
    for elem in ET.parse(str(cat_f)).getroot().findall("File"):
        fid = elem.attrib.get("ID", "")
        if fid and fid not in cat_files_by_id:
            cat_files_by_id[fid] = ET.tostring(elem, encoding="unicode")
    # Extract matched event IDs from enr_r{{rnum}}_{{k}}.json and assert strict subset of attested pairs!
    enr_obj = json.loads(enr_f.read_text(encoding="utf-8"))
    raw_evs = enr_obj.get("event_ids") if isinstance(enr_obj, dict) else enr_obj
    if raw_evs is None and isinstance(enr_obj, dict):
        raw_evs = enr_obj.get("events") or enr_obj.get("matched_events") or []
    for item in (raw_evs or []):
        ev_i = int(item["event_id"]) if isinstance(item, dict) else int(item)
        if (rnum, ev_i) not in attested_pairs:
            raise RuntimeError(f"BLINDING LOCK: indexed (run={{rnum}}, ev={{ev_i}}) not in attested CR pairs!")
        matched_pairs.append([rnum, ev_i])

if total_matched > 0:
    if len(matched_pairs) != total_matched:
        raise RuntimeError(
            f"BLINDING LOCK: matched_pairs len={{len(matched_pairs)}} != total_matched={{total_matched}}!"
        )
    out_coll = wdir / "s235_targets_coll.root"
    if len(coll_parts) == 1:
        Path(coll_parts[0]).rename(out_coll)
    else:
        hres = subprocess.run(["hadd", "-f101", str(out_coll)] + coll_parts, capture_output=True, text=True)
        if hres.returncode != 0:
            raise RuntimeError(f"hadd -f101 failed: {{hres.stderr}}")
    cat_lines = [
        '<?xml version="1.0" encoding="UTF-8" standalone="no" ?>',
        '<!-- Edited By POOL -->',
        '<!DOCTYPE POOLFILECATALOG SYSTEM "InMemory">',
        '<POOLFILECATALOG>',
    ] + ["  " + cat_files_by_id[fid].strip() for fid in sorted(cat_files_by_id)] + ["</POOLFILECATALOG>"]
    (wdir / "PoolFileCatalog.xml").write_text("\\n".join(cat_lines) + "\\n", encoding="utf-8")
    t_payload = {{
        "blinding_guard_version": "{GUARD_VERSION}",
        "data_2526_sr_rows": 0,
        "blinding_leaked_data_2526": 0,
        "allowed_stream_tags": j.get("allowed_stream_tags", [2]),
        "run_event_pairs": matched_pairs,
    }}
    tgt_out_p.write_text(json.dumps(t_payload, allow_nan=False) + "\\n", encoding="utf-8")
Path(sys.argv[4]).write_text(
    f"N_MATCHED={{total_matched}}\\nFIRST_MATCHED_URL={{shlex.quote(first_url)}}\\nIS_PARTIAL_SLICE={{1 if any_partial else 0}}\\n",
    encoding="utf-8",
)
PY
    )
    source "$SCRATCH/idx.env"
    if [[ "$N_MATCHED" -eq 0 ]]; then
        (
            set -euo pipefail
            {ENV_UNSET_BLOCK}
            set --; set +eu; source "{LCG_CPU_VIEW_SETUP}"; set -eu
            OUT_ROOT="$SCRATCH/shard_${{JOB_ID}}.root"
            OUT_JSON="$SCRATCH/${{JOB_ID}}_audit.json"
            python3 "$SCRATCH/s235_compact_merge.py" --mode compact_shard --write-empty-shard \\
                --job-id "$JOB_ID" --dataset-split "$DATASET_SPLIT" \\
                --out-root "$OUT_ROOT" --out-json "$OUT_JSON" \\
                --config-id "$CONFIG_ID" --config-name "$CONFIG_NAME" --dz-geo-mm "$DZ_GEO_MM" \\
                --run "$RUN" --geom "$GEOM" --dataset-id "$DATASET_ID" \\
                --file-seq "$FILE_SEQ" --sample-kind "$SAMPLE_KIND" --stream-tag "$STREAM_TAG" \\
                --scratch-dir "$SCRATCH"
            python3 - "$OUT_JSON" <<'PY'
import json, sys
a = json.loads(open(sys.argv[1]).read())
assert (
    a.get("status") == "ok"
    and int(a.get("schema_version", 0)) == {SCHEMA_VERSION}
    and int(a.get("blinding_leaked_data_2526", -1)) == 0
    and int(a.get("data_2526_sr_rows", -1)) == 0
    and a.get("zero_xaods_on_eos") is True
    and a.get("noredq_schema_verified") is True
    and a.get("five_way_conservation_verified") is True
    and a.get("wafer_192_verified") is True
), f"Empty-shard audit failed: {{a}}"
PY
            xrdcp --retry 3 --silent --force --posc "$OUT_ROOT" "{eos_url}/shards/shard_${{JOB_ID}}.root"
            xrdcp --retry 3 --silent --force --posc "$OUT_JSON" "{eos_url}/audits/${{JOB_ID}}_audit.json"
        )
        exit 0
    fi
    USE_EXPLICIT_COLL=1
fi

# Stage 2: Unpack overlay (pure stock 92edaf0d + 2-target S234WorkDir + geomDB + matmaps + COOL DBs)
xrdcp --retry 5 --silent --force "{overlay_url}" "$SCRATCH/env_c_s235_overlay.tar.zst"
[[ -s "$SCRATCH/env_c_s235_overlay.tar.zst" ]] || {{ echo "ERROR: overlay stage-in failed" >&2; exit 14; }}
mkdir -p "$SCRATCH/overlay"
tar --zstd -xf "$SCRATCH/env_c_s235_overlay.tar.zst" -C "$SCRATCH/overlay"
rm -f "$SCRATCH/env_c_s235_overlay.tar.zst"

OV_ASETUP="$SCRATCH/overlay/asetup.faser"
OV_C92="$SCRATCH/overlay/c92"
OV_S234="$SCRATCH/overlay/s234"
MAT_MAP="$SCRATCH/overlay/$MATMAP_REL"
GEOMDB_PATH=""
[[ -n "$GEOMDB_REL" ]] && GEOMDB_PATH="$SCRATCH/overlay/$GEOMDB_REL"

ALIGN_SQLITE=""
ALIGN_CATALOG=""
if [[ "$ALIGN_BUNDLE" != "none" && -n "$ALIGN_BUNDLE" ]]; then
    python3 - "$SCRATCH/overlay/cool_dbs/cool_manifest.json" "$SCRATCH/overlay" "$ALIGN_BUNDLE" "$SCRATCH/align_PoolFileCatalog.xml" "$SCRATCH/cool.env" <<'PY'
import json, os, re, shlex, sys
from pathlib import Path
cm = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
ov = Path(sys.argv[2])
entry = cm[sys.argv[3]]
adir = (ov / entry["dir"]).resolve()
db_p = (ov / entry["db"]).resolve()
cat_p = (ov / entry["catalog"]).resolve()
txt = cat_p.read_text(encoding="utf-8")
rewritten = []
def _r(m):
    bn = os.path.basename(m.group(2).split(":", 1)[-1] if "://" not in m.group(2) else m.group(2))
    npfn = f"{{adir}}/{{bn}}"
    rewritten.append(npfn)
    return f"{{m.group(1)}}{{npfn}}{{m.group(3)}}"
new_txt, n_rep = re.subn(r'(<pfn\\b[^>]*\\bname=")([^"]+)(")', _r, txt)
assert n_rep > 0 and "/eos/" not in new_txt
missing_pools = [p for p in rewritten if not Path(p).is_file()]
assert not missing_pools, f"Missing rewritten COOL POOL files: {{missing_pools}}"
Path(sys.argv[4]).write_text(new_txt, encoding="utf-8")
Path(sys.argv[5]).write_text(
    f"ALIGN_SQLITE={{shlex.quote(str(db_p))}}\\nALIGN_CATALOG={{shlex.quote(str(Path(sys.argv[4])))}}\\n",
    encoding="utf-8",
)
PY
    source "$SCRATCH/cool.env"
fi

# Stage 3: Pristine Env C Athena Direct-GeoModel Reco
(
    set -euo pipefail
    export TMPDIR="$WORK_DIR/tmp"
    {ENV_UNSET_BLOCK}
    set --; set +eu
    export ATLAS_LOCAL_ROOT_BASE=/cvmfs/atlas.cern.ch/repo/ATLASLocalRootBase
    cd "$ENV_DIR"; ENV_RC=0
    source "${{ATLAS_LOCAL_ROOT_BASE}}/user/atlasLocalSetup.sh" --quiet > "$WORK_DIR/env.log" 2>&1 || ENV_RC=$?
    [[ $ENV_RC -eq 0 ]] && {{ source "${{AtlasSetup}}/scripts/asetup.sh" --input="$OV_ASETUP" Athena,24.0.41 >> "$WORK_DIR/env.log" 2>&1 || ENV_RC=$?; }}
    [[ $ENV_RC -eq 0 ]] && {{ source "$OV_C92/setup.sh" >> "$WORK_DIR/env.log" 2>&1 || ENV_RC=$?; }}
    [[ $ENV_RC -eq 0 ]] && {{ unset S234WorkDir_SET_UP S234WorkDir_EXTONLY_SET_UP S234WorkDir_RELONLY_SET_UP || true; source "$OV_S234/setup.sh" >> "$WORK_DIR/env.log" 2>&1 || ENV_RC=$?; }}
    set -eu
    if [[ $ENV_RC -ne 0 ]]; then tail -n 40 "$WORK_DIR/env.log" >&2 || true; exit "$ENV_RC"; fi

    # Fail-closed Env C precedence & zero-LCG_109/zero-override check (100% pure stock 92edaf0d!)
    python3 - "$OV_C92" "$OV_S234" "$MAT_MAP" <<'PY'
import importlib.util, os, sys
from pathlib import Path
c92_root = os.path.realpath(sys.argv[1]).rstrip("/")
c92_lib = os.path.realpath(str(Path(sys.argv[1]) / "lib")).rstrip("/")
s234_lib = os.path.realpath(str(Path(sys.argv[2]) / "lib")).rstrip("/")
mat_map = sys.argv[3]
assert "/eos/home-x" not in mat_map and Path(mat_map).is_file(), f"Invalid MAT_MAP: {{mat_map!r}}"
with open(mat_map, "rb") as _mfh:
    assert _mfh.read(1) == b"{{", f"Material map must be uncompressed JSON: {{mat_map!r}}"
for env_k in ("PATH", "LD_LIBRARY_PATH", "PYTHONPATH", "DATAPATH", "CALIBPATH", "JOBOPTSEARCHPATH", "ROOTSYS"):
    for p in [x for x in os.environ.get(env_k, "").split(":") if x]:
        for bad_tok in ("LCG_109", "/eos/home-x", "geoRotation_calypso_latest", "build_s232_athena", "build_s233_athena"):
            assert bad_tok not in p, f"Env C violation in {{env_k}}: {{p!r}} contains {{bad_tok!r}}"
ldp = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p]
for lib, root in (
    ("libFaserActsGeometryLib.so", c92_lib),
    ("libFaserActsGeometry.so", c92_lib),
    ("libFaserActsKalmanFilter.so", c92_lib),
    ("libTrkAlgorithms.so", s234_lib),
    ("libS234GeoModelStudy.so", s234_lib),
):
    first = next((os.path.realpath(str(Path(d) / lib)) for d in ldp if (Path(d) / lib).is_file()), "")
    assert first.startswith(root + "/"), f"Precedence FAILED for {{lib}}: {{first!r}} expected under {{root}}"
for mod_name in (
    "FaserActsGeometry.ActsGeometryConfig",
    "FaserActsKalmanFilter.CKF2Config",
    "TrkAlgorithms.MergeTracksConfig",
):
    spec = importlib.util.find_spec(mod_name)
    assert spec is not None and spec.origin and os.path.realpath(spec.origin).startswith(c92_root + "/"), f"PYTHONPATH shadowing for {{mod_name}}!"
PY
    cd "$WORK_DIR"

    RECO_INPUTS=()
    if [[ "$USE_EXPLICIT_COLL" == "1" ]]; then
        RECO_INPUTS=("$FIRST_MATCHED_URL")
    else
        rm -f "$WORK_DIR"/PoolFileCatalog.xml*
        mapfile -t RECO_INPUTS < <(python3 -c 'import json, sys; [print(x) for x in json.load(open(sys.argv[1]))["inputs"]]' "$SCRATCH/job.json")
    fi

    STUDY_RUN_IOV="$RUN"
    [[ "$INPUT_MODE" == "data_xaod_2526_cr" ]] && STUDY_RUN_IOV="0"
    STUDY_ARGS=(
        --input-mode "$INPUT_MODE"
        --config-id "$CONFIG_ID"
        --config-name "$CONFIG_NAME"
        --geom "$GEOM"
        --expected-dz-geo-mm "$DZ_GEO_MM"
        --material-map "$MAT_MAP"
        --ift-env-margin-mm "$IFT_ENV_MARGIN_MM"
        --enable-preref-shadow
        --skip "$SKIP"
        --nevents "$NEVENTS"
        --out-root "$SCRATCH/s235_raw.root"
        --run-iov-id "$STUDY_RUN_IOV"
        --dataset-id "$DATASET_ID"
        --sample-kind "$SAMPLE_KIND"
        --stream-tag "$STREAM_TAG"
        --inputs "${{RECO_INPUTS[@]}}"
    )
    [[ -n "$COND" ]] && STUDY_ARGS+=(--cond "$COND")
    [[ -n "$GEOMDB_PATH" ]] && STUDY_ARGS+=(--geom-sqlite "$GEOMDB_PATH")
    if [[ -n "$ALIGN_SQLITE" && -n "$ALIGN_CATALOG" ]]; then
        STUDY_ARGS+=(--align-sqlite "$ALIGN_SQLITE" --align-catalog "$ALIGN_CATALOG")
    fi
    if [[ "$USE_EXPLICIT_COLL" == "1" ]]; then
        STUDY_ARGS+=(--explicit-collection "$WORK_DIR/s235_targets_coll.root")
        [[ "$IS_PARTIAL_SLICE" == "1" ]] && STUDY_ARGS+=(--allow-partial-slice)
    fi
    if [[ -f "$SCRATCH/target_events.json" ]]; then
        STUDY_ARGS+=(--target-events-json "$SCRATCH/target_events.json")
    fi

    unset LD_PRELOAD S233_ACTS_IFT_ZSHIFT_MM S233_ALLOW_REMAP_SKIP_PASSIVE || true
    python3 "$SCRATCH/s235_direct_geomodel_reco.py" "${{STUDY_ARGS[@]}}" > "$WORK_DIR/reco.log" 2>&1 || {{ tail -n 60 "$WORK_DIR/reco.log" >&2; exit 18; }}

    grep -Fq "GeometryRotation is: true" "$WORK_DIR/reco.log" || {{ echo "ERROR: missing GeometryRotation is: true" >&2; exit 21; }}
    grep -Fq "Post-build material audit PASSED" "$WORK_DIR/reco.log" || {{ echo "ERROR: missing Post-build material audit PASSED" >&2; exit 22; }}
    MAT_BASE="$(basename "$MAT_MAP")"
    grep -Fq "$MAT_BASE" "$WORK_DIR/reco.log" || {{ echo "ERROR: expected material map $MAT_BASE not confirmed in reco.log" >&2; exit 22; }}
    grep -Eq "MergeTrackAlg_4ST.*finalize" "$WORK_DIR/reco.log" || {{ echo "ERROR: MergeTrackAlg_4ST finalize missing" >&2; exit 23; }}
    grep -Eq "MergeTrackAlg_3ST.*finalize" "$WORK_DIR/reco.log" || {{ echo "ERROR: MergeTrackAlg_3ST finalize missing" >&2; exit 24; }}
    grep -Eq "S234GeoModelStudyAlg.*finalize" "$WORK_DIR/reco.log" || {{ echo "ERROR: S234GeoModelStudyAlg finalize missing" >&2; exit 25; }}
    if [[ -n "$ALIGN_SQLITE" ]]; then
        grep -Fq "Reading folder /Tracker/Align from sqlite" "$WORK_DIR/reco.log" || {{ echo "ERROR: /Tracker/Align NOT loaded from sqlite" >&2; exit 26; }}
    fi
    if find "$WORK_DIR" -maxdepth 3 -name "*xAOD*.root" | grep -q .; then
        echo "ERROR: Unexpected xAOD written despite doWritexAOD=False!" >&2; exit 27
    fi
)
rm -rf "$WORK_DIR" "$ENV_DIR" "$SCRATCH/overlay"

T1=$(python3 -c 'import time; print(f"{{time.monotonic():.6f}}")')
WALL_C=$(python3 -c 'import sys; print(f"{{float(sys.argv[2]) - float(sys.argv[1]):.3f}}")' "$T0" "$T1")

# Stage 4: Pristine Env A Compaction + NoRedQBlindingGuard-v3.2 + Stage-Out
(
    set -euo pipefail
    {ENV_UNSET_BLOCK}
    set --; set +eu; source "{LCG_CPU_VIEW_SETUP}"; set -eu
    OUT_ROOT="$SCRATCH/shard_${{JOB_ID}}.root"
    OUT_JSON="$SCRATCH/${{JOB_ID}}_audit.json"
    COMP_ARGS=(
        --mode compact_shard
        --job-id "$JOB_ID"
        --dataset-split "$DATASET_SPLIT"
        --in-raw-root "$SCRATCH/s235_raw.root"
        --out-root "$OUT_ROOT"
        --out-json "$OUT_JSON"
        --config-id "$CONFIG_ID"
        --config-name "$CONFIG_NAME"
        --dz-geo-mm "$DZ_GEO_MM"
        --run "$RUN" --geom "$GEOM"
        --dataset-id "$DATASET_ID" --file-seq "$FILE_SEQ"
        --sample-kind "$SAMPLE_KIND" --stream-tag "$STREAM_TAG"
        --scratch-dir "$SCRATCH"
        --wall-s "$WALL_C"
    )
    [[ "$IS_MC" == "1" ]] && COMP_ARGS+=(--is-mc)
    [[ -f "$SCRATCH/target_meta.json.gz" ]] && COMP_ARGS+=(--target-meta-json "$SCRATCH/target_meta.json.gz")
    [[ -d "$SCRATCH/timing_calib" ]] && COMP_ARGS+=(--calib-dir "$SCRATCH/timing_calib")

    python3 "$SCRATCH/s235_compact_merge.py" "${{COMP_ARGS[@]}}"
    rm -f "$SCRATCH/s235_raw.root"

    python3 - "$OUT_JSON" <<'PY'
import json, sys
a = json.loads(open(sys.argv[1]).read())
assert (
    a.get("status") == "ok"
    and int(a.get("schema_version", 0)) == {SCHEMA_VERSION}
    and int(a.get("blinding_leaked_data_2526", -1)) == 0
    and int(a.get("data_2526_sr_rows", -1)) == 0
    and a.get("zero_xaods_on_eos") is True
    and a.get("noredq_schema_verified") is True
    and a.get("five_way_conservation_verified") is True
    and a.get("wafer_192_verified") is True
), f"Worker audit failed: {{a}}"
PY
    xrdcp --retry 3 --silent --force --posc "$OUT_ROOT" "{eos_url}/shards/shard_${{JOB_ID}}.root"
    xrdcp --retry 3 --silent --force --posc "$OUT_JSON" "{eos_url}/audits/${{JOB_ID}}_audit.json"
)
"""


def write_s235_wave_bundle(
    stage_dir: Path,
    jobs: list[dict[str, Any]],
    *,
    include_indexer: bool,
    include_timing_calib: bool,
) -> tuple[Path, bool]:
    bsrc = stage_dir / f".bundle_src_{os.getpid()}"
    bpath = stage_dir / "bundle.tar.gz"
    tmp_b = stage_dir / f".tmp_bundle_{os.getpid()}.tar.gz"
    shutil.rmtree(bsrc, ignore_errors=True)
    try:
        bsrc.mkdir(parents=True, exist_ok=True)
        stage_meta_dir = stage_dir / "meta"
        stage_meta_dir.mkdir(parents=True, exist_ok=True)
        slim_jobs: list[dict[str, Any]] = []
        has_meta = False
        gz_cache: dict[tuple[Any, ...], bytes] = {}
        gz_canon: dict[tuple[Any, ...], Path] = {}
        tmeta_canon: dict[tuple[Any, ...], dict[str, Any]] = {}
        for j in jobs:
            jc = dict(j)
            jid = str(jc["job_id"])
            tmeta = jc.pop("target_meta", None)
            m_persist = stage_meta_dir / f"{jid}.json.gz"
            if tmeta:
                has_meta = True
                run_i = int(jc.get("run", 0))
                base_ckey = (
                    str(jc.get("input_mode", "")),
                    run_i,
                    int(jc.get("file_seq", 0)),
                    tuple(int(r) for r in (jc.get("runs") or ())),
                    tuple(str(p) for p in (jc.get("inputs") or ())),
                    tuple(str(p) for p in (jc.get("input_paths") or ())),
                    len(tmeta),
                )
                variant_idx = 0
                while True:
                    ckey = (base_ckey, variant_idx)
                    if ckey not in tmeta_canon:
                        tmeta_canon[ckey] = tmeta
                        gz_cache[ckey] = gzip.compress(
                            json.dumps({"run": run_i, "events": tmeta}, separators=(",", ":")).encode("utf-8"),
                            compresslevel=1,
                        )
                        break
                    if tmeta == tmeta_canon[ckey]:
                        break
                    variant_idx += 1

                canon_p = gz_canon.get(ckey)
                if canon_p is None:
                    tmp_gz = stage_meta_dir / f".tmp_{jid}.{os.getpid()}.json.gz"
                    try:
                        tmp_gz.write_bytes(gz_cache[ckey])
                        os.replace(tmp_gz, m_persist)
                    finally:
                        tmp_gz.unlink(missing_ok=True)
                    gz_canon[ckey] = m_persist
                elif m_persist != canon_p:
                    tmp_gz = stage_meta_dir / f".tmp_{jid}.{os.getpid()}.json.gz"
                    try:
                        tmp_gz.unlink(missing_ok=True)
                        try:
                            os.link(canon_p, tmp_gz)
                        except OSError:
                            tmp_gz.unlink(missing_ok=True)
                            tmp_gz.write_bytes(gz_cache[ckey])
                        os.replace(tmp_gz, m_persist)
                    finally:
                        tmp_gz.unlink(missing_ok=True)
            elif jc.get("target_event_ids") or jc.get("run_event_pairs"):
                if not m_persist.is_file():
                    raise FileNotFoundError(f"Missing persisted per-job metadata {m_persist} for {jid}!")
                has_meta = True
            slim_jobs.append(jc)

        m_txt = json.dumps(slim_jobs, separators=(",", ":"), allow_nan=False) + "\n"
        (bsrc / "jobs_manifest.json").write_text(m_txt, encoding="utf-8")
        _write_atomic(stage_dir / "jobs_manifest.json", m_txt)

        members = ["jobs_manifest.json"]
        worker_scripts = [
            "s235_direct_geomodel_reco.py",
            "s235_compact_merge.py",
            "s234_worker_compact_vault.py",
        ]
        if include_timing_calib:
            worker_scripts.append("s231_worker_compact_shard.py")
        for fn in worker_scripts:
            src = SCRIPTS_DIR / fn
            if not src.is_file():
                raise FileNotFoundError(f"Missing required worker script: {src}")
            shutil.copy2(src, bsrc / fn)
            members.append(fn)

        if include_timing_calib:
            tcal_dst = bsrc / "timing_calib"
            tcal_dst.mkdir(parents=True, exist_ok=True)
            for fn in ("ref_offsets_run3.json", "tof_maps_run3.json"):
                shutil.copy2(TIMING_CALIB_DIR / fn, tcal_dst / fn)
            members.append("timing_calib")

        if include_indexer:
            idx_bin = DEFAULT_BUILD_S231_CPP_DIR / "s231_xaod_target_indexer"
            if not (idx_bin.is_file() and os.access(idx_bin, os.X_OK)):
                raise FileNotFoundError(f"Missing executable {idx_bin} required for ExplicitROOT!")
            shutil.copy2(idx_bin, bsrc / "s231_xaod_target_indexer")
            os.chmod(bsrc / "s231_xaod_target_indexer", 0o755)
            members.append("s231_xaod_target_indexer")

        with tarfile.open(tmp_b, "w:gz") as tar:
            for fn in members:
                tar.add(bsrc / fn, arcname=fn)
        os.replace(tmp_b, bpath)
    finally:
        shutil.rmtree(bsrc, ignore_errors=True)
        tmp_b.unlink(missing_ok=True)
    return bpath, has_meta


def submit_s235_wave(
    wave: str,
    jobs: list[dict[str, Any]],
    *,
    stage_dir: Path,
    eos_tmp_dir: Path,
    schedds: list[str],
    dry_run: bool,
    overlay_tarzst: Path,
    geom_align_dir: Path = DEFAULT_S235_GEOM_ALIGN_DIR,
    ov_s234_run: Path = DEFAULT_OV_S234_RUN,
    submit_job_ids: set[str] | None = None,
    job_flavour: str = "auto",
) -> dict[str, Any]:
    if not jobs:
        raise RuntimeError(f"Zero jobs constructed for wave={wave}")

    seen_keys: set[tuple[int, int, int]] = set()
    for j in jobs:
        all_runs_j = list(j.get("runs") or [])
        if int(j.get("run", 0)) != 0:
            all_runs_j.append(int(j["run"]))
        for inp_p in (j.get("inputs") or []):
            mm_r = re.search(r"Faser-Physics-(\d{6})-", str(inp_p))
            if mm_r:
                all_runs_j.append(int(mm_r.group(1)))
        for r_chk in sorted(set(all_runs_j) or {int(j.get("run", 0))}):
            assert_event_matches_dataset_split_s235(
                j["dataset_split"], bool(j["is_mc"]), r_chk,
                stream_tag=(int(j["stream_tag"]) if not j["is_mc"] else None),
                context=j["job_id"],
            )
        dfk = (int(j["config_id"]), int(j["dataset_id"]), int(j["file_seq"]))
        if dfk in seen_keys:
            raise RuntimeError(f"Duplicate (config_id, dataset_id, file_seq)={dfk} in wave {wave}!")
        seen_keys.add(dfk)

    active_jobs = [j for j in jobs if (submit_job_ids is None or j["job_id"] in submit_job_ids)]
    if not active_jobs:
        return {"wave": wave, "n_jobs": 0, "status": "nothing_to_submit"}

    effective_flavour = (
        ("longlunch" if wave == "w2a_p1_schemes" else "microcentury")
        if job_flavour == "auto"
        else str(job_flavour)
    )

    ov_dst = eos_tmp_dir / "overlay" / f"env_c_s235_{wave}_overlay.tar.zst"
    if not dry_run:
        needed_gdbs = sorted({str(j.get("geomdb_rel", "")) for j in jobs if j.get("geomdb_rel")})
        needed_maps = sorted({str(j.get("matmap_rel", "")) for j in jobs if j.get("matmap_rel")})
        needed_cools = sorted({str(j.get("align_bundle", "")) for j in jobs if j.get("align_bundle") and j.get("align_bundle") != "none"})
        ov_resolved = overlay_tarzst.expanduser().resolve()
        meta_p = ov_resolved.with_name(f"{ov_resolved.name}.meta.json")
        need_rebuild = True
        if ov_resolved.is_file() and ov_resolved.stat().st_size > 0 and meta_p.is_file():
            _, _, _, cur_fps = _collect_s235_overlay_fingerprints(
                needed_geomdb_rels=needed_gdbs,
                needed_matmap_rels=needed_maps,
                needed_cool_bundles=needed_cools,
                ov_s234_run=ov_s234_run,
                geom_align_dir=geom_align_dir,
            )
            try:
                meta_obj = json.loads(meta_p.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                meta_obj = {}
            if (
                meta_obj.get("overlay_format_version") == OVERLAY_FORMAT_VERSION_S235
                and int(meta_obj.get("n_symlinks", -1)) == 0
                and meta_obj.get("geomdb_rels") == needed_gdbs
                and meta_obj.get("matmap_rels") == needed_maps
                and meta_obj.get("cool_bundles") == needed_cools
                and meta_obj.get("fingerprints") == cur_fps
            ):
                need_rebuild = False
        if need_rebuild:
            build_s235_wave_overlay_tarball(
                ov_resolved,
                needed_geomdb_rels=needed_gdbs,
                needed_matmap_rels=needed_maps,
                needed_cool_bundles=needed_cools,
                ov_s234_run=ov_s234_run,
                geom_align_dir=geom_align_dir,
            )
        _verify_s235_overlay_members(
            ov_resolved, geomdb_rels=needed_gdbs, matmap_rels=needed_maps, cool_bundle_keys=needed_cools
        )
        _copy_atomic(ov_resolved, ov_dst)
    overlay_url = to_xrootd_url(str(ov_dst))

    (stage_dir / "logs").mkdir(parents=True, exist_ok=True)
    (eos_tmp_dir / "shards").mkdir(parents=True, exist_ok=True)
    (eos_tmp_dir / "audits").mkdir(parents=True, exist_ok=True)

    need_indexer = any(j.get("input_mode") == "data_xaod_2526_cr" for j in jobs)
    need_timing = any(j.get("input_mode") in ("data_raw25", "data_xaod_2526_cr") for j in jobs)
    bpath, has_meta = write_s235_wave_bundle(
        stage_dir, jobs, include_indexer=need_indexer, include_timing_calib=need_timing
    )
    runner = stage_dir / "run_s235_worker.sh"
    _write_atomic(runner, render_s235_worker_script(eos_tmp_dir, overlay_url), mode=0o755)

    # Split jobs with vs without per-job metadata into separate submit blocks if mixed
    info: dict[str, Any] = {
        "wave": wave,
        "schema_version": SCHEMA_VERSION,
        "n_jobs_total": len(jobs),
        "n_jobs": len(active_jobs),
        "job_flavour": effective_flavour,
        "stage_dir": str(stage_dir),
        "eos_tmp_dir": str(eos_tmp_dir),
        "overlay_url": overlay_url,
        "dry_run": dry_run,
        "schedds": {},
    }

    meta_dir = stage_dir / "meta"
    for grp_tag, grp_jobs, grp_mem_mb, grp_flavour in (
        (
            "data26cr",
            [j for j in active_jobs if j.get("input_mode") == "data_xaod_2526_cr"],
            6000,
            ("workday" if job_flavour == "auto" else effective_flavour),
        ),
        (
            "withmeta",
            [j for j in active_jobs if j.get("input_mode") != "data_xaod_2526_cr" and (meta_dir / f"{j['job_id']}.json.gz").is_file()],
            4000,
            effective_flavour,
        ),
        (
            "nometa",
            [j for j in active_jobs if j.get("input_mode") != "data_xaod_2526_cr" and not (meta_dir / f"{j['job_id']}.json.gz").is_file()],
            4000,
            effective_flavour,
        ),
    ):
        if not grp_jobs:
            continue
        transfer_inputs = f"{bpath}, {meta_dir}/$(JOB_ID).json.gz" if (has_meta and grp_tag in ("data26cr", "withmeta")) else str(bpath)
        buckets: dict[str, list[dict[str, Any]]] = {s: [] for s in schedds}
        for idx, j in enumerate(grp_jobs):
            buckets[schedds[idx % len(schedds)]].append(j)
        for s_name, s_jobs in buckets.items():
            if not s_jobs:
                continue
            short = s_name.split(".", 1)[0]
            jlist = stage_dir / f"job_ids_{grp_tag}_{short}.txt"
            _write_atomic(jlist, "\n".join(j["job_id"] for j in s_jobs) + "\n")
            sub_txt = f"""universe = vanilla
initialdir = {stage_dir}
executable = {runner}
arguments = $(JOB_ID)
output = {stage_dir}/logs/$(JOB_ID).out
error = {stage_dir}/logs/$(JOB_ID).err
log = {stage_dir}/logs/condor_{grp_tag}_{short}.log
should_transfer_files = YES
when_to_transfer_output = ON_EXIT
transfer_input_files = {transfer_inputs}
transfer_output_files = ""
request_cpus = 1
request_memory = {grp_mem_mb}
request_disk = 6000000
+JobFlavour = "{grp_flavour}"
requirements = (OpSysAndVer =?= "AlmaLinux9")
MY.SendCredential = True
max_retries = 2
queue JOB_ID from {jlist}
"""
            sub_p = stage_dir / f"submit_{grp_tag}_{short}.sub"
            _write_atomic(sub_p, sub_txt)
            key_r = f"{s_name}:{grp_tag}"
            if dry_run:
                info["schedds"][key_r] = {"n_jobs": len(s_jobs), "sub_file": str(sub_p), "status": "dry_run"}
            else:
                res = subprocess.run(
                    build_condor_submit_cmd(sub_p, s_name),
                    env=build_condor_submit_env(s_name),
                    cwd=str(stage_dir),
                    capture_output=True,
                    text=True,
                )
                if res.returncode != 0:
                    raise RuntimeError(f"condor_submit failed on {s_name}: {res.stderr.strip()}")
                info["schedds"][key_r] = {
                    "n_jobs": len(s_jobs),
                    "sub_file": str(sub_p),
                    "stdout": res.stdout.strip(),
                    "condor_q": format_condor_q_hint(s_name),
                    "status": "submitted",
                }

    write_json_atomic_strict(stage_dir / "submission_receipt.json", info)
    return info


# ---------------------------------------------------------------------------
# 6. Status, Merge (`s235_compact_merge.py`), & Cleanup
# ---------------------------------------------------------------------------

def status_s235_wave(stage_dir: Path, eos_tmp_dir: Path) -> dict[str, Any]:
    manifest_p = stage_dir / "jobs_manifest.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Missing jobs_manifest.json in {stage_dir}")
    jobs = json.loads(manifest_p.read_text(encoding="utf-8"))
    done, missing, bad = [], [], []
    for j in jobs:
        jid = j["job_id"]
        shd = eos_tmp_dir / "shards" / f"shard_{jid}.root"
        aud = eos_tmp_dir / "audits" / f"{jid}_audit.json"
        if shd.is_file() and aud.is_file():
            try:
                a = json.loads(aud.read_text(encoding="utf-8"))
                ok = (
                    shd.stat().st_size > 0
                    and isinstance(a, dict)
                    and a.get("status") == "ok"
                    and int(a.get("schema_version", 0)) == SCHEMA_VERSION
                    and int(a.get("blinding_leaked_data_2526", -1)) == 0
                    and int(a.get("data_2526_sr_rows", -1)) == 0
                    and a.get("zero_xaods_on_eos") is True
                    and a.get("noredq_schema_verified") is True
                    and a.get("five_way_conservation_verified") is True
                    and a.get("wafer_192_verified") is True
                )
            except (json.JSONDecodeError, OSError, ValueError, TypeError):
                ok = False
            (done if ok else bad).append(jid)
        else:
            missing.append(jid)
    return {
        "n_total": len(jobs), "n_done": len(done), "n_missing": len(missing),
        "n_bad": len(bad), "missing_ids": missing, "bad_ids": bad,
    }


def merge_s235_wave(
    wave: str,
    stage_dir: Path,
    eos_tmp_dir: Path,
    eos_vault_dir: Path,
) -> dict[str, Any]:
    manifest_p = stage_dir / "jobs_manifest.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Missing jobs_manifest.json in {stage_dir}")
    jobs = json.loads(manifest_p.read_text(encoding="utf-8"))

    by_group: dict[str, list[Path]] = {}
    group_dz: dict[str, float] = {}
    group_cr2526: dict[str, bool] = {}
    missing: list[str] = []
    tot_written = 0

    stray_xaods = list(eos_tmp_dir.rglob("*xAOD*.root")) if eos_tmp_dir.exists() else []
    if stray_xaods:
        raise RuntimeError(f"ZERO-XAOD VIOLATION in {eos_tmp_dir}: {stray_xaods[:5]}")

    for j in jobs:
        jid = j["job_id"]
        shd = eos_tmp_dir / "shards" / f"shard_{jid}.root"
        aud_p = eos_tmp_dir / "audits" / f"{jid}_audit.json"
        if not (shd.is_file() and aud_p.is_file() and shd.stat().st_size > 0):
            missing.append(jid)
            continue
        aud = json.loads(aud_p.read_text(encoding="utf-8"))
        if (
            aud.get("status") != "ok"
            or int(aud.get("schema_version", 0)) != SCHEMA_VERSION
            or int(aud.get("blinding_leaked_data_2526", -1)) != 0
            or int(aud.get("data_2526_sr_rows", -1)) != 0
            or aud.get("zero_xaods_on_eos") is not True
            or aud.get("noredq_schema_verified") is not True
            or aud.get("five_way_conservation_verified") is not True
            or aud.get("wafer_192_verified") is not True
        ):
            raise RuntimeError(f"Audit failure or safety invariant violation on shard {jid}: {aud}")
        tot_written += int(aud.get("n_written", 0))
        vg = str(j["vault_group"])
        by_group.setdefault(vg, []).append(shd)
        group_dz[vg] = float(j["dz_geo_mm"])
        group_cr2526[vg] = group_cr2526.get(vg, True) and (j["input_mode"] in ("data_raw25", "data_xaod_2526_cr"))

    if missing:
        raise RuntimeError(f"Cannot merge {wave}: {len(missing)}/{len(jobs)} shards missing!")

    eos_vault_dir.mkdir(parents=True, exist_ok=True)
    merged_outputs: dict[str, Any] = {}
    for vg, shard_list in sorted(by_group.items()):
        out_root = eos_vault_dir / f"{vg}.root"
        res = merge_s235_shards(
            shard_list,
            out_root,
            expected_dz_geo_mm=group_dz[vg],
            require_2526_cr_only=group_cr2526[vg],
        )
        merged_outputs[vg] = res

    summary = {
        "status": "merged",
        "wave": wave,
        "schema_version": SCHEMA_VERSION,
        "guard_version": GUARD_VERSION,
        "n_jobs_merged": len(jobs),
        "n_events_written": tot_written,
        "data_2526_sr_rows": 0,
        "blinding_leaked_data_2526": 0,
        "merged_outputs": merged_outputs,
    }
    write_json_atomic_strict(stage_dir / "merge_audit.json", summary)
    return summary


def cleanup_s235_wave(stage_dir: Path, eos_tmp_dir: Path, eos_tmp_root: Path = DEFAULT_EOS_TMP_ROOT) -> dict[str, Any]:
    audit_p = stage_dir / "merge_audit.json"
    if not audit_p.is_file():
        raise RuntimeError(f"Refusing cleanup before merge: missing {audit_p}")
    ma = json.loads(audit_p.read_text(encoding="utf-8"))
    if (
        ma.get("status") != "merged"
        or int(ma.get("blinding_leaked_data_2526", -1)) != 0
        or int(ma.get("data_2526_sr_rows", -1)) != 0
    ):
        raise RuntimeError(f"Refusing cleanup on unverified merge_audit.json: {ma}")
    merged_map = ma.get("merged_outputs") or {}
    if not merged_map:
        raise RuntimeError(f"Refusing cleanup: empty merged_outputs in {audit_p}")
    for vg, vinfo in merged_map.items():
        vp = Path(str((vinfo or {}).get("out_root", "")))
        if not (vp.is_file() and vp.stat().st_size > 0):
            raise RuntimeError(f"Refusing cleanup: merged output missing/empty for {vg}: {vp}")
    root_real = Path(os.path.realpath(str(eos_tmp_root)))
    tmp_real = Path(os.path.realpath(str(eos_tmp_dir)))
    if tmp_real == root_real or root_real not in tmp_real.parents:
        raise RuntimeError(f"Refusing cleanup outside confined EOS tmp root: {tmp_real}")
    removed: list[str] = []
    if eos_tmp_dir.exists():
        shutil.rmtree(eos_tmp_dir)
        removed.append(str(eos_tmp_dir))
    bundle = stage_dir / "bundle.tar.gz"
    if bundle.is_file():
        bundle.unlink()
        removed.append(str(bundle))
    return {"status": "cleaned", "removed": removed}


# ---------------------------------------------------------------------------
# 7. CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Stage 235 Track 2 HTCondor Campaign Manager (Wave 2A Pillar 1 & Wave 2B Exp 2A)"
    )
    ap.add_argument("--wave", required=True, choices=["w2a_p1_schemes", "w2b_p2_scan2a"])
    ap.add_argument(
        "--action",
        required=True,
        choices=["build_overlay", "plan", "submit", "status", "merge", "cleanup"],
    )
    ap.add_argument("--resume", action="store_true", help="Submit only missing+bad jobs from existing manifest")
    ap.add_argument("--only-job-ids", nargs="+", default=None)
    ap.add_argument("--smoke-first-n", type=int, default=None)
    ap.add_argument("--schedds", nargs="*", default=None)
    ap.add_argument("--job-flavour", default="auto", choices=["auto", "microcentury", "longlunch", "workday"])
    ap.add_argument("--geom-align-dir", default=str(DEFAULT_S235_GEOM_ALIGN_DIR))
    ap.add_argument("--ov-s234-run", default=str(DEFAULT_OV_S234_RUN))
    ap.add_argument("--s231-vault-dir", default=str(DEFAULT_S231_VAULT_ROOT))
    ap.add_argument("--condor-root", default=str(DEFAULT_CONDOR_ROOT))
    ap.add_argument("--eos-tmp-root", default=str(DEFAULT_EOS_TMP_ROOT))
    ap.add_argument("--eos-vault-root", default=str(DEFAULT_EOS_VAULT_ROOT))
    ap.add_argument("--overlay-tarzst", default="")
    return ap


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()
    wave = str(args.wave)
    condor_root = Path(args.condor_root).expanduser()
    eos_tmp_root = Path(args.eos_tmp_root).expanduser()
    stage_dir = _stage_dir_for_wave(wave, condor_root)
    eos_tmp_dir = _eos_tmp_for_wave(wave, eos_tmp_root)
    eos_vault_dir = Path(args.eos_vault_root).expanduser()
    geom_align_dir = Path(args.geom_align_dir).expanduser()
    ov_s234_run = Path(args.ov_s234_run).expanduser()
    s231_vault_dir = Path(args.s231_vault_dir).expanduser()
    overlay_tarzst = (
        Path(args.overlay_tarzst).expanduser()
        if str(args.overlay_tarzst).strip()
        else (DEFAULT_CACHE_DIR / f"env_c_s235_{wave}_overlay.tar.zst")
    )

    if args.action == "status":
        out = status_s235_wave(stage_dir, eos_tmp_dir)
        print(json.dumps(out, indent=2, allow_nan=False))
        return 0
    if args.action == "merge":
        out = merge_s235_wave(wave, stage_dir, eos_tmp_dir, eos_vault_dir)
        print(json.dumps(out, indent=2, allow_nan=False))
        return 0
    if args.action == "cleanup":
        out = cleanup_s235_wave(stage_dir, eos_tmp_dir, eos_tmp_root)
        print(json.dumps(out, indent=2, allow_nan=False))
        return 0

    # Mutual-exclusion validation across --resume / --only-job-ids / --smoke-first-n
    n_sel_flags = sum(
        1 for f in (bool(args.resume), args.only_job_ids is not None, args.smoke_first_n is not None) if f
    )
    if n_sel_flags > 1:
        raise ValueError("--resume, --only-job-ids, and --smoke-first-n are mutually exclusive!")

    if args.resume:
        manifest_p = stage_dir / "jobs_manifest.json"
        if not manifest_p.is_file():
            raise FileNotFoundError(
                f"FAIL-CLOSED --resume: missing existing manifest {manifest_p} (run --action submit first!)"
            )
        jobs = json.loads(manifest_p.read_text(encoding="utf-8"))
        st = status_s235_wave(stage_dir, eos_tmp_dir)
        submit_ids: set[str] | None = set(st["missing_ids"]) | set(st["bad_ids"])
    else:
        jobs = (
            build_w2a_p1_schemes_jobs(s231_vault_dir)
            if wave == "w2a_p1_schemes"
            else build_w2b_p2_scan2a_jobs(s231_vault_dir)
        )
        submit_ids = None

    if args.only_job_ids is not None:
        known_ids = {j["job_id"] for j in jobs}
        unknown_ids = sorted(set(args.only_job_ids) - known_ids)
        if unknown_ids:
            raise ValueError(f"Unknown --only-job-ids for wave {wave}: {unknown_ids[:10]}")
        submit_ids = set(args.only_job_ids)
    elif args.smoke_first_n is not None:
        if int(args.smoke_first_n) <= 0:
            raise ValueError(f"--smoke-first-n must be > 0, got {args.smoke_first_n}")
        submit_ids = {j["job_id"] for j in jobs[: int(args.smoke_first_n)]}

    if args.action == "build_overlay":
        out = build_s235_wave_overlay_tarball(
            overlay_tarzst,
            needed_geomdb_rels=[str(j.get("geomdb_rel", "")) for j in jobs],
            needed_matmap_rels=[str(j.get("matmap_rel", "")) for j in jobs],
            needed_cool_bundles=[str(j.get("align_bundle", "")) for j in jobs],
            ov_s234_run=ov_s234_run,
            geom_align_dir=geom_align_dir,
        )
        print(json.dumps(out, indent=2, allow_nan=False))
        return 0

    dry_run = (args.action == "plan")
    schedds = (
        query_healthy_tier1_schedds(args.schedds, live_check=(not dry_run))
        if (args.schedds or not dry_run)
        else list(HEALTHY_TIER1_SCHEDDS)
    )
    out = submit_s235_wave(
        wave,
        jobs,
        stage_dir=stage_dir,
        eos_tmp_dir=eos_tmp_dir,
        schedds=schedds,
        dry_run=dry_run,
        overlay_tarzst=overlay_tarzst,
        geom_align_dir=geom_align_dir,
        ov_s234_run=ov_s234_run,
        submit_job_ids=submit_ids,
        job_flavour=args.job_flavour,
    )
    print(json.dumps(out, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
