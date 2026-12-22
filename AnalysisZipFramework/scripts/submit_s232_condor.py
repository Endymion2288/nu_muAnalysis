#!/usr/bin/env python3
"""
submit_s232_condor.py — Stage 232 Master HTCondor Orchestrator, Active-Superset Ledger Builder,
`$SCRATCH` Overlay Packager (`OV_T3 + OV_S16 + OV_S232 + align_db`), Tier-1 Schedd Striper,
Status/Resume Inspector, Single-Core ZSTD-9 Merger (`hadd -f509`), and Verified Cleaner.

Hard Stage 232 Invariants (arch_plan_stage232.md §1–§3, §4.3(c), Gate Sets A–C):
  1. Condor root strictly under `~/condor/nu_muAnalysis/stage232_study/<wave>/<dataset_split>/`.
  2. Strict `--dataset-split {mc, data2224, data2526}` fail-closed lock (`sys.exit(2)` on violation!).
  3. Zero locator re-run: Data Active Superset ledgers intersect Stage 231 vaults directly with
     Stage 231's already-saved `s231_locator_wave1c_loc_{data2224,data2526}_targets.tsv`.
  4. Bundles `$SCRATCH` overlay (`OV_T3 + OV_S16 + OV_S232 + align_db + asetup.faser`, ~78.3 MiB,
     `-T1` zstd, zero `*.dbg`, zero EOS symlinks) and rewrites `s232_align_PoolFileCatalog.xml`
     PFNs to `$SCRATCH/overlay/align_db/` on the worker (zero EOS reads, zero clash with
     `s231_xaod_target_indexer` `ExplicitROOT` `PoolFileCatalog.xml`!).
  5. Uses ONLY healthy Tier-1 schedds (`duty < 0.65`) from `HEALTHY_TIER1_SCHEDDS`.
  6. Supports `data_xaod`, `data_raw25` (`RAW25_MIN_WAVE_RANGE_RUN = 19635`), `mc_rdo`
     (`ExplicitROOT` + `S232TargetEventFilter` fallback), `calonu_nh_gen`, `mfis_gen` (`ext260`).
  7. Merge strictly 1-core `hadd -f509` + deduplicates `s232_wafer_frames` by `(run_iov_id, wafer_hash)`
     + asserts `blinding_leaked_data_2526 == 0` and `0 B` xAODs on EOS.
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
import csv
import glob
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any, Sequence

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
from s231_unified_43st_bkg_engine import NoRedQBlindingGuardV3  # noqa: E402
from s232_worker_compact_microvault import (  # noqa: E402
    BAD_BCID_SENTINEL_ABS,
    BlindingAuditCountersV31,
    DEAD_VETONU_HV_RUNS,
    FLAG_BAD_BCID_3564,
    FLAG_DEAD_VN_HV,
    FLAG_IN_UNION_EMAX,
    FLAG_IS_COLL,
    FLAG_IS_NONCOLL_VALID,
    FLAG_IS_W1_PROMPT2H,
    FLAG_IS_W2_NEGMIRROR,
    _to_u8,
    verify_stored_row_safe_v31,
)

# ---------------------------------------------------------------------------
# 1. Locked Constants, Paths, Schedd Policy & Blinding Locks
# ---------------------------------------------------------------------------

SCHEMA_VERSION = 23201
DEFAULT_STAGE_ROOT = DEFAULT_CONDOR_ROOT / "stage232_study"
DEFAULT_EOS_TMP_ROOT = REPO_DIR / "ntuples" / "stage232_tmp"
DEFAULT_EOS_VAULT_ROOT = REPO_DIR / "ntuples" / "s232_rich_ift_vault_v1"
DEFAULT_S231_VAULT_ROOT = REPO_DIR / "ntuples" / "s231_noredq_43st_vault_v1"
DEFAULT_BUILD_S231_CPP_DIR = REPO_DIR / "build_s231"
DEFAULT_OV_S232_RUN = REPO_DIR / "build_s232_athena" / "run"
DEFAULT_ALIGN_DB_DIR = REPO_DIR / "workbook" / "stage232_study" / "align"
DEFAULT_CACHE_DIR = Path("/tmp/xcheng_s232_cache")
DEFAULT_OVERLAY_TARZST = DEFAULT_CACHE_DIR / "env_c_s232_overlay_runtime.tar.zst"
DEFAULT_EXT260_ROOT = Path("/tmp/xcheng_s231_cache/MagneticFieldMaps/FaserFieldTable_v2_ext260.root")

ASETUP_FASER = "/eos/home-x/xcheng/FASER/calypso/asetup.faser"
TIER3_CALYPSO_RUN = (
    "/eos/home-x/xcheng/FASER/geoRotation_test_results/"
    "sazhang_combined_mr/builds/feat_georotation_tracking_mr/run"
)
STAGE16_OVERLAY_RUN = (
    "/eos/home-x/xcheng/FASER/geoRotation_test_results/"
    "stage16_matrix/builds/exp_stage16_kf_merge_fix/run"
)
ROTATED_MATERIAL_MAP = (
    f"{STAGE16_OVERLAY_RUN}/data/FaserActsGeometry/"
    "material-maps-fasernu04-complete-rotated-rowmajor.json.gz"
)
TIMING_CALIB_DIR = REPO_DIR / "AnalysisZipFramework" / "config" / "timing_calib"
MANIFEST_RUN3_JSON = TIMING_CALIB_DIR / "run3_timing_manifest.json"

ENV_UNSET_BLOCK = (
    "unset LD_LIBRARY_PATH PYTHONPATH PYTHONHOME CMAKE_PREFIX_PATH ATLAS_LOCAL_ROOT_BASE AtlasSetup "
    "WorkDir_DIR Calypso_DIR Athena_DIR S232WorkDir_DIR CALIBPATH DATAPATH "
    "Calypso_SET_UP Calypso_EXTONLY_SET_UP Calypso_RELONLY_SET_UP "
    "WorkDir_SET_UP WorkDir_EXTONLY_SET_UP WorkDir_RELONLY_SET_UP "
    "S232WorkDir_SET_UP S232WorkDir_EXTONLY_SET_UP S232WorkDir_RELONLY_SET_UP "
    "FASER_ACTS_MATERIAL_MAP FASER_ACTS_UNROTATED_MATERIAL_MAP JOBOPTSEARCHPATH "
    "ROOT_INCLUDE_PATH XMLPATH ROOTSYS || true"
)

HEALTHY_TIER1_SCHEDDS: tuple[str, ...] = (
    "bigbird19.cern.ch",
    "bigbird22.cern.ch",
    "bigbird12.cern.ch",
    "bigbird26.cern.ch",
    "bigbird10.cern.ch",
    "bigbird11.cern.ch",
    "bigbird15.cern.ch",
    "bigbird16.cern.ch",
)
BLACKLISTED_SCHEDDS: frozenset[str] = frozenset(
    {
        "bigbird08.cern.ch", "bigbird13.cern.ch", "bigbird14.cern.ch",
        "bigbird17.cern.ch", "bigbird18.cern.ch", "bigbird20.cern.ch",
        "bigbird21.cern.ch", "bigbird23.cern.ch", "bigbird24.cern.ch",
        "bigbird25.cern.ch", "bigbird27.cern.ch", "bigbird101.cern.ch",
        "bigbird103.cern.ch",
    }
)
MAX_SCHEDD_DUTY = 0.65

UNBLINDED_MAX_RUN = 17230
EXCLUDED_RUN_8248 = 8248
RAW25_MIN_WAVE_RANGE_RUN = 19635
CALONU_RUN_MIN = 15821
CALONU_RUN_MAX = 16924

# Inherited Stage 231 verified corrupt/offline official EOS xAOD exclusions
KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS: frozenset[str] = frozenset(
    {
        "Faser-Physics-022311-00082-p0015-xAOD.root",
        "Faser-Physics-015024-00309-r0022-xAOD.root",
    }
)

FORBIDDEN_DATA_TOKENS: tuple[str, ...] = (
    "/phys/", "/data22", "/data23", "/data24", "/data25", "/data26",
    "physics_main", "/2022/", "/2023/", "/2024/", "/2025/", "/2026/",
    "faser-physics", "/raw/202", "/rec/202",
)

# Sample kind IDs (synced with Schema 23101 & 23201)
SAMPLE_KIND_DATA = 0
SAMPLE_KIND_GENIE_NOM = 1
SAMPLE_KIND_GENIE_HS100 = 2
SAMPLE_KIND_GENIE_DOWN = 3
SAMPLE_KIND_GENIE_ALTG4 = 4
SAMPLE_KIND_GENIE_FLUXCHK = 5
SAMPLE_KIND_FLUKA = 6
SAMPLE_KIND_NH = 7
SAMPLE_KIND_MUONGUN = 8
SAMPLE_KIND_MFIS = 9
SAMPLE_KIND_CALONU_NH = 10

# Support-focused lf_ext260 > 0 3D-Yoke MFIS strata (identical to Stage 231)
S232_MFIS_STRATA_SPEC: tuple[dict[str, Any], ...] = (
    {
        "stratum_id": 0, "name": "S0_HL_25_55", "units": 4, "zpos_mm": -3200.0,
        "pos_mode": "rect", "ang_mode": "box",
        "x_min_mm": -240.0, "x_max_mm": -130.0, "y_min_mm": -170.0, "y_max_mm": 130.0,
        "tx0_rad": 0.032, "ty0_rad": 0.004, "half_tx_rad": 0.028, "half_ty_rad": 0.040,
        "min_e_gev": 25.0, "max_e_gev": 55.0,
    },
    {
        "stratum_id": 1, "name": "S1_HR_25_55", "units": 4, "zpos_mm": -3200.0,
        "pos_mode": "rect", "ang_mode": "box",
        "x_min_mm": 150.0, "x_max_mm": 260.0, "y_min_mm": -170.0, "y_max_mm": 130.0,
        "tx0_rad": -0.036, "ty0_rad": 0.004, "half_tx_rad": 0.028, "half_ty_rad": 0.040,
        "min_e_gev": 25.0, "max_e_gev": 55.0,
    },
    {
        "stratum_id": 2, "name": "S2_HL_55_90", "units": 4, "zpos_mm": -3200.0,
        "pos_mode": "rect", "ang_mode": "box",
        "x_min_mm": -240.0, "x_max_mm": -130.0, "y_min_mm": -170.0, "y_max_mm": 130.0,
        "tx0_rad": 0.032, "ty0_rad": 0.004, "half_tx_rad": 0.028, "half_ty_rad": 0.040,
        "min_e_gev": 55.0, "max_e_gev": 90.0,
    },
    {
        "stratum_id": 3, "name": "S3_HR_55_90", "units": 5, "zpos_mm": -3200.0,
        "pos_mode": "rect", "ang_mode": "box",
        "x_min_mm": 150.0, "x_max_mm": 260.0, "y_min_mm": -170.0, "y_max_mm": 130.0,
        "tx0_rad": -0.036, "ty0_rad": 0.004, "half_tx_rad": 0.028, "half_ty_rad": 0.040,
        "min_e_gev": 55.0, "max_e_gev": 90.0,
    },
    {
        "stratum_id": 4, "name": "S4_DEF_OWENZHOU", "units": 3, "zpos_mm": -3200.0,
        "pos_mode": "annulus", "ang_mode": "iso_gauss",
        "xpos_mm": 10.0, "ypos_mm": -21.0, "r_min_mm": 125.0, "r_max_mm": 260.0,
        "sigma_theta_rad": 0.045, "min_e_gev": 25.0, "max_e_gev": 2000.0,
    },
)

CALONU_NH_SPECIES_SPEC: tuple[tuple[str, int, int], ...] = (
    ("ks", 310, 8),
    ("kl", 130, 8),
    ("n", 2112, 8),
    ("nbar", -2112, 8),
    ("lam", 3122, 4),
    ("lambar", -3122, 4),
)

# ---------------------------------------------------------------------------
# 2. XRootD, Split Locks, Catalog Rewriter, Schedd Query
# ---------------------------------------------------------------------------

def to_xrootd_url(path: str) -> str:
    if path.startswith("root://"):
        return path
    if path.startswith("/eos/home-") and len(path) > 12 and path[11] == "/":
        letter = path[10]
        return f"root://eoshome-{letter}.cern.ch//eos/user/{letter}/{path[12:]}"
    if path.startswith("/eos/user/x/"):
        return f"root://eoshome-x.cern.ch/{path}"
    if path.startswith("/eos/user/"):
        return f"root://eosuser.cern.ch/{path}"
    if path.startswith("/eos/experiment/"):
        return f"root://eospublic.cern.ch/{path}"
    return path


def _strip_xrootd_prefix(path: str) -> str:
    if path.startswith("root://"):
        idx = path.find("//eos/")
        if idx >= 0:
            return path[idx + 1:]
        idx2 = path.find("/eos/")
        if idx2 >= 0:
            return path[idx2:]
    return path


def _write_atomic(path: Path, text: str, *, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp_{path.name}.{os.getpid()}")
    try:
        tmp.write_text(text, encoding="utf-8")
        if mode is not None:
            tmp.chmod(mode)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _copy_atomic(src: Path, dst: Path) -> None:
    """Atomically copy `src` -> `dst` via PID-scoped staging file + os.replace (safe on --resume)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".tmp_{dst.name}.{os.getpid()}")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink()


def _stratified_sample(paths: list[str], target: int) -> list[str]:
    """Exact Stage 231 deterministic stratified file sampler (1:1 w/ submit_s231_condor.py)."""
    paths = sorted(paths)
    if target <= 0 or len(paths) <= target:
        return paths
    idxs = (
        [int(round(i * (len(paths) - 1) / float(target - 1))) for i in range(target)]
        if target > 1
        else [0]
    )
    seen: set[int] = set()
    out: list[str] = []
    for ix in idxs:
        while ix in seen and ix + 1 < len(paths):
            ix += 1
        seen.add(ix)
        out.append(paths[ix])
    return out


def _dataset_id_for_mc(dsid: int, sample_kind: int) -> int:
    """Disjoint 16-bit dataset_id namespace matching Stage 231 (0..65535, ZERO collisions)."""
    if sample_kind in (
        SAMPLE_KIND_GENIE_NOM,
        SAMPLE_KIND_GENIE_HS100,
        SAMPLE_KIND_GENIE_DOWN,
        SAMPLE_KIND_GENIE_ALTG4,
        SAMPLE_KIND_GENIE_FLUXCHK,
    ):
        return 1000 + (int(dsid) - 200000)
    if sample_kind == SAMPLE_KIND_FLUKA:
        return 3000 + (int(dsid) - 210000)
    if sample_kind in (SAMPLE_KIND_NH, SAMPLE_KIND_MUONGUN):
        return 4000 + (int(dsid) - 100000)
    if sample_kind == SAMPLE_KIND_MFIS:
        return 5003 if int(dsid) == 294003 else 5002
    if sample_kind == SAMPLE_KIND_CALONU_NH:
        return 5010
    raise ValueError(f"Unsupported MC (dsid={dsid}, sample_kind={sample_kind}) for dataset_id allocation")


def rewrite_align_catalog_pfns(
    catalog_xml: str,
    new_dir: str,
    *,
    verify_exists: bool = False,
) -> str:
    """Rewrite all `<pfn ... name="..."/>` paths inside s232_align_PoolFileCatalog.xml to `<new_dir>/<basename>`.

    Fail-closed assertions: `n_replaced > 0`, zero `/eos/` paths remaining, and optional on-disk check.
    """
    clean_dir = new_dir.rstrip("/")
    rewritten_paths: list[str] = []

    def _repl(match: re.Match[str]) -> str:
        prefix, old_pfn, suffix = match.group(1), match.group(2), match.group(3)
        bname = os.path.basename(old_pfn.split(":", 1)[-1] if "://" not in old_pfn else old_pfn)
        new_pfn = f"{clean_dir}/{bname}"
        rewritten_paths.append(new_pfn)
        return f"{prefix}{new_pfn}{suffix}"

    out_xml, n_replaced = re.subn(r'(<pfn\b[^>]*\bname=")([^"]+)(")', _repl, catalog_xml)
    if n_replaced <= 0:
        raise RuntimeError("FAIL-CLOSED CATALOG REWRITE: zero <pfn name=...> entries matched in align catalog!")
    if "/eos/" in out_xml:
        raise RuntimeError("FAIL-CLOSED CATALOG REWRITE: residual /eos/ path remains in rewritten align catalog!")
    if verify_exists:
        missing = [p for p in rewritten_paths if not Path(p).is_file()]
        if missing:
            raise FileNotFoundError(f"FAIL-CLOSED CATALOG REWRITE: missing rewritten align POOL file(s): {missing}")
    return out_xml


def _extract_runs_from_paths(paths: Sequence[str]) -> list[int]:
    out: list[int] = []
    for p in paths:
        m = re.search(r"Faser-Physics-(\d{6})-", str(p))
        if m:
            out.append(int(m.group(1)))
    return out


def assert_job_matches_split(job: dict[str, Any], dataset_split: str) -> None:
    """Fail-closed cross-run separation lock (exits with status code 2 on ANY violation!)."""
    is_mc = bool(job.get("is_mc", False))
    run_main = int(job.get("run", 0))
    runs_set: set[int] = set()
    if run_main != 0:
        runs_set.add(run_main)
    for r in job.get("runs", []) or []:
        runs_set.add(int(r))
    for r_in in _extract_runs_from_paths(job.get("inputs", []) or []):
        runs_set.add(r_in)

    if dataset_split == "mc":
        if not is_mc:
            print(f"[FATAL BLINDING LOCK] Non-MC job {job.get('job_id')!r} in --dataset-split mc!", file=sys.stderr)
            sys.exit(2)
        for v in job.values():
            vals = v if isinstance(v, list) else [v]
            for elem in vals:
                if isinstance(elem, str) and any(tok in elem.lower() for tok in FORBIDDEN_DATA_TOKENS):
                    print(f"[FATAL BLINDING LOCK] Real-data path {elem!r} in MC job {job.get('job_id')!r}!", file=sys.stderr)
                    sys.exit(2)
    elif dataset_split == "data2224":
        if is_mc or not runs_set:
            print(f"[FATAL BLINDING LOCK] Invalid MC/empty-run job {job.get('job_id')!r} in data2224!", file=sys.stderr)
            sys.exit(2)
        for r in sorted(runs_set):
            if r <= 0 or r > UNBLINDED_MAX_RUN or r == EXCLUDED_RUN_8248:
                print(
                    f"[FATAL BLINDING LOCK] Run {r} forbidden in --dataset-split data2224 "
                    f"(allowed 1..{UNBLINDED_MAX_RUN}, != {EXCLUDED_RUN_8248})!",
                    file=sys.stderr,
                )
                sys.exit(2)
    elif dataset_split == "data2526":
        if is_mc or not runs_set:
            print(f"[FATAL BLINDING LOCK] Invalid MC/empty-run job {job.get('job_id')!r} in data2526!", file=sys.stderr)
            sys.exit(2)
        for r in sorted(runs_set):
            if r <= UNBLINDED_MAX_RUN:
                print(
                    f"[FATAL BLINDING LOCK] Era-A run {r} forbidden in --dataset-split data2526 "
                    f"(requires run > {UNBLINDED_MAX_RUN})!",
                    file=sys.stderr,
                )
                sys.exit(2)
    else:
        print(f"[FATAL BLINDING LOCK] Unknown --dataset-split {dataset_split!r}", file=sys.stderr)
        sys.exit(2)


def query_healthy_tier1_schedds(
    requested_schedds: list[str] | None = None,
    max_duty: float = MAX_SCHEDD_DUTY,
    timeout_sec: int = 12,
    *,
    live_check: bool = True,
) -> list[str]:
    req_set: list[str] | None = None
    if requested_schedds is not None:
        req_set = []
        seen: set[str] = set()
        for s in requested_schedds:
            fqdn = s.strip().lower()
            if "." not in fqdn:
                fqdn = f"{fqdn}.cern.ch"
            if fqdn in BLACKLISTED_SCHEDDS or fqdn not in HEALTHY_TIER1_SCHEDDS:
                raise RuntimeError(f"FAIL-CLOSED SCHEDD CHECK: {fqdn!r} forbidden (pool={HEALTHY_TIER1_SCHEDDS})")
            if fqdn not in seen:
                seen.add(fqdn)
                req_set.append(fqdn)
        if not req_set:
            raise RuntimeError("FAIL-CLOSED SCHEDD CHECK: empty --schedds list")
        if not live_check:
            return req_set

    cmd = [
        "condor_status", "-schedd", "-af",
        "Name", "TotalIdleJobs", "TotalRunningJobs", "RecentDaemonCoreDutyCycle",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
    if res.returncode != 0:
        raise RuntimeError(f"condor_status -schedd failed (rc={res.returncode}): {res.stderr.strip()}")

    live_table: dict[str, tuple[float, float, float]] = {}
    for line in res.stdout.splitlines():
        parts = line.strip().split()
        if len(parts) < 4:
            continue
        name = parts[0].strip().lower()
        try:
            idle, running, duty = float(parts[1]), float(parts[2]), float(parts[3])
        except ValueError:
            continue
        if math.isfinite(idle) and math.isfinite(running) and math.isfinite(duty):
            live_table[name] = (idle, running, duty)

    pool = req_set if req_set is not None else list(HEALTHY_TIER1_SCHEDDS)
    ranked: list[tuple[float, float, str]] = []
    for name in pool:
        if name in BLACKLISTED_SCHEDDS or name not in HEALTHY_TIER1_SCHEDDS:
            continue
        info = live_table.get(name)
        if info is None:
            if req_set is not None:
                raise RuntimeError(f"FAIL-CLOSED SCHEDD CHECK: {name!r} absent from condor_status")
            continue
        idle, running, duty = info
        if idle < 0.0 or running < 0.0 or not (0.0 <= duty < max_duty):
            if req_set is not None:
                raise RuntimeError(f"FAIL-CLOSED SCHEDD CHECK: {name!r} duty={duty:.3f} >= {max_duty:.2f}")
            continue
        ranked.append((idle + 0.25 * running, duty, name))

    if not ranked:
        raise RuntimeError(f"FAIL-CLOSED SCHEDD CHECK: zero healthy Tier-1 schedds (duty < {max_duty:.2f})")
    ranked.sort()
    return [name for _, _, name in ranked]


def _geom_cond_for_data_run(run: int) -> tuple[str, str]:
    if run < 10000:
        return "TI12Data03", "OFLCOND-FASER-04"
    if run < 14000:
        return "TI12Data04", "OFLCOND-FASER-06"
    if CALONU_RUN_MIN <= run <= CALONU_RUN_MAX:
        return "TI12DataCaloNu", "OFLCOND-FASER-CALONU"
    if run <= UNBLINDED_MAX_RUN:
        return "TI12Data04", "OFLCOND-FASER-06"
    return "TI12Data05", "OFLCOND-FASER-06"


def filter_known_corrupt_xaods(xaod_paths: Sequence[str]) -> tuple[list[str], list[str]]:
    """Filter KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS, returning (kept, skipped_basenames)."""
    kept, skipped = [], []
    for p in xaod_paths:
        bn = Path(_strip_xrootd_prefix(str(p))).name
        if bn in KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS:
            skipped.append(bn)
        else:
            kept.append(str(p))
    return kept, skipped


def resolve_phys_to_xaods(
    run: int,
    phys_or_xaod_path: str,
    manifest_runs: dict[str, Any],
    *,
    rec_dir_cache: dict[str, dict[int, str]] | None = None,
    skipped_corrupt_out: list[str] | None = None,
) -> tuple[list[str], str]:
    """Resolve Stage 231 locator TSV PHYS path -> EOS rec/*-xAOD.root list (zero locator re-run!)."""
    local_p = _strip_xrootd_prefix(phys_or_xaod_path.strip())
    if local_p.endswith("-xAOD.root"):
        if Path(local_p).name in KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS:
            if skipped_corrupt_out is not None:
                skipped_corrupt_out.append(Path(local_p).name)
            return [], "skipped_corrupt_xaod"
        if not os.path.isfile(local_p):
            raise FileNotFoundError(f"Explicit xAOD missing on EOS: {local_p}")
        return [local_p], "ok"

    r_info = manifest_runs.get(str(run), {})
    reco_tag = str(r_info.get("reco_tag", ""))
    if run < 10000:
        rec_dir = Path(f"/eos/experiment/faser/rec/2022/r0021/{run:06d}")
    elif run < 14000:
        rec_dir = Path(f"/eos/experiment/faser/rec/2023/r0021/{run:06d}")
    elif run <= UNBLINDED_MAX_RUN:
        rec_dir = Path(f"/eos/experiment/faser/rec/2024/r0022/{run:06d}")
    elif run < 22000:
        if reco_tag == "2025/p0013":
            return [], "skipped_2025_no_xaod"
        rec_dir = Path(f"/eos/experiment/faser/rec/2025/p0014/{run:06d}")
        if not rec_dir.is_dir():
            return [], "skipped_2025_no_xaod"
    else:
        rec_dir = Path(f"/eos/experiment/faser/rec/2026/p0015/{run:06d}")

    if not rec_dir.is_dir():
        raise FileNotFoundError(f"Missing EOS rec/ directory for run {run}: {rec_dir}")

    m = re.search(rf"Faser-Physics-{run:06d}-(\d{{5}})(?:-(\d{{5}}))?-", Path(local_p).name)
    if not m:
        raise RuntimeError(f"Cannot parse segment range from {local_p!r} for run {run}")
    seg_lo = int(m.group(1))
    seg_hi = int(m.group(2)) if m.group(2) is not None else seg_lo

    rec_key = str(rec_dir)
    if rec_dir_cache is not None and rec_key in rec_dir_cache:
        seg_index = rec_dir_cache[rec_key]
    else:
        seg_index = {}
        pat = re.compile(rf"^Faser-Physics-{run:06d}-(\d{{5}}).*-xAOD\.root$")
        for fname in sorted(os.listdir(rec_dir)):
            if fname in KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS:
                continue
            mm = pat.match(fname)
            if mm:
                s_i = int(mm.group(1))
                if s_i not in seg_index:
                    seg_index[s_i] = str(rec_dir / fname)
        if rec_dir_cache is not None:
            rec_dir_cache[rec_key] = seg_index

    found = [seg_index[seg] for seg in range(seg_lo, seg_hi + 1) if seg in seg_index]
    if skipped_corrupt_out is not None:
        pat_bad = re.compile(rf"^Faser-Physics-{run:06d}-(\d{{5}}).*-xAOD\.root$")
        for bad_fn in sorted(KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS):
            mm_bad = pat_bad.match(bad_fn)
            if mm_bad:
                s_bad = int(mm_bad.group(1))
                if seg_lo <= s_bad <= seg_hi and s_bad not in seg_index:
                    skipped_corrupt_out.append(bad_fn)
    if not found:
        raise FileNotFoundError(f"Zero xAOD files matched {seg_lo:05d}..{seg_hi:05d} in {rec_dir}")
    return found, "ok"


# ---------------------------------------------------------------------------
# 3. Active Superset Extractor from Frozen Stage 231 Vaults (Env A, 1-Core)
# ---------------------------------------------------------------------------

def extract_active_superset_from_s231_vault(
    s231_vault_root: Path,
    *,
    is_mc: bool,
    dataset_split: str,
) -> dict[int, dict[int, dict[str, Any]]]:
    """Extract unbiased Active Superset per-run event metadata directly from Stage 231 Data vaults.

    Uses strictly 1-core vectorized `uproot` chunked reading (`decompression_executor=None`,
    `interpretation_executor=None`) for >100x speedup over row-by-row PyROOT while preserving 100%
    of fail-closed `--dataset-split` locks (`sys.exit(2)` on ANY out-of-split row or ANY `data2526`
    `stream_tag not in (2, 3)` row) and full 46-column `NoRedQBlindingGuardV3.assert_zero_2526_sr_leak`
    verification on EVERY chunk of `data2526`!
    """
    import uproot

    if not s231_vault_root.is_file():
        raise FileNotFoundError(f"Missing Stage 231 vault: {s231_vault_root}")

    by_run: dict[int, dict[int, dict[str, Any]]] = {}
    rmax_cut = 115.0 if is_mc else 108.0
    dead_hv_arr = np.asarray(sorted(DEAD_VETONU_HV_RUNS), dtype=np.int64)

    keep_branches = [
        "uid64", "event_id", "run", "dataset_id", "is_mc", "sample_kind",
        "stream_tag", "era_id", "flags_s231", "dist_coll", "tap", "input_bits",
        "t4_valid", "t4_long_tracks", "t4_pz0", "t4_p0", "t4_px0", "t4_py0",
        "t4_r_max_s123", "t4_r_max_all", "t4_x_v2", "t4_y_v2", "t4_x_vn", "t4_y_vn",
        "t3_valid", "t3_long_tracks", "t3_pz0", "t3_p0", "t3_px0", "t3_py0",
        "t3_r_max_s123", "t3_r_max_all", "t3_x_v2", "t3_y_v2", "t3_x_vn", "t3_y_vn",
        "orig_valid", "orig_long_tracks", "orig_pz0", "orig_px0", "orig_py0",
        "orig_r_max_s123", "orig_r_max_all", "orig_x_v2", "orig_y_v2", "orig_x_vn", "orig_y_vn",
    ]
    if not is_mc:
        keep_branches += [
            "pmt_q_raw", "pmt_status", "pmt_bcid", "pmt_trig", "pmt_loc",
            "gm_q_raw", "gm_status", "gm_loc", "gm_trig",
            "dt0_4st", "dt1_4st", "t0_down_4st",
            "dt0_3st", "dt1_3st", "t0_down_3st",
        ]

    _triv_exec = uproot.TrivialExecutor()
    with uproot.open(
        str(s231_vault_root),
        handler=uproot.MultithreadedFileSource,
        use_threads=False,
        num_workers=1,
        array_cache=None,
        decompression_executor=_triv_exec,
        interpretation_executor=_triv_exec,
    ) as tf:
        if "s231_events" not in tf:
            raise RuntimeError(f"Missing s231_events tree in {s231_vault_root}")
        tr = tf["s231_events"]
        avail = set(tr.keys())
        use_branches = [bn for bn in keep_branches if bn in avail]
        req_core = {
            "uid64", "event_id", "run", "dataset_id", "is_mc", "sample_kind",
            "stream_tag", "era_id", "flags_s231", "dist_coll",
            "t4_valid", "t4_pz0", "t4_r_max_s123",
            "t3_valid", "t3_pz0", "t3_p0", "t3_r_max_s123",
            "orig_valid", "orig_pz0", "orig_r_max_s123",
        }
        if not is_mc:
            req_core |= {
                "tap", "input_bits",
                "pmt_q_raw", "pmt_status", "pmt_bcid", "pmt_trig", "pmt_loc",
                "gm_q_raw", "gm_status", "gm_loc", "gm_trig",
            }
        missing_core = sorted(req_core - avail)
        if missing_core:
            raise RuntimeError(f"Missing required branches in {s231_vault_root}: {missing_core}")

        for arr in tr.iterate(
            use_branches,
            step_size=250_000,
            library="np",
            decompression_executor=_triv_exec,
            interpretation_executor=_triv_exec,
        ):
            run_a = np.asarray(arr["run"], dtype=np.int64)
            n = int(run_a.size)
            if n == 0:
                continue
            ev_is_mc = np.asarray(arr["is_mc"], dtype=np.uint8) != 0

            # Fail-closed exit(2) on ANY out-of-split row in the vault (NEVER silent continue!)
            if dataset_split == "mc":
                bad = ~ev_is_mc
                if np.any(bad):
                    i0 = int(np.flatnonzero(bad)[0])
                    print(
                        f"[FATAL BLINDING LOCK] Non-MC row run={int(run_a[i0])} in MC vault {s231_vault_root}",
                        file=sys.stderr,
                    )
                    sys.exit(2)
            elif dataset_split == "data2224":
                bad = ev_is_mc | (run_a <= 0) | (run_a > UNBLINDED_MAX_RUN) | (run_a == EXCLUDED_RUN_8248)
                if np.any(bad):
                    i0 = int(np.flatnonzero(bad)[0])
                    print(
                        f"[FATAL BLINDING LOCK] Out-of-split row is_mc={bool(ev_is_mc[i0])} "
                        f"run={int(run_a[i0])} in {s231_vault_root}",
                        file=sys.stderr,
                    )
                    sys.exit(2)
            elif dataset_split == "data2526":
                bad = ev_is_mc | (run_a <= UNBLINDED_MAX_RUN)
                if np.any(bad):
                    i0 = int(np.flatnonzero(bad)[0])
                    print(
                        f"[FATAL BLINDING LOCK] Out-of-split row is_mc={bool(ev_is_mc[i0])} "
                        f"run={int(run_a[i0])} in {s231_vault_root}",
                        file=sys.stderr,
                    )
                    sys.exit(2)

            stag_a = np.asarray(arr["stream_tag"], dtype=np.uint8)
            flags_a = np.asarray(arr["flags_s231"], dtype=np.uint32)
            dc_a = np.asarray(arr["dist_coll"], dtype=np.int64)
            evid_a = np.asarray(arr["event_id"], dtype=np.uint64)

            if dataset_split == "data2526":
                # Hard fail-closed exit(2) unconditionally on ANY stream_tag not in (2, 3) in data2526!
                bad_st = (stag_a != 2) & (stag_a != 3)
                if np.any(bad_st):
                    i0 = int(np.flatnonzero(bad_st)[0])
                    print(
                        f"[FATAL BLINDING LOCK] Forbidden stream_tag={int(stag_a[i0])} row "
                        f"run={int(run_a[i0])} ev={int(evid_a[i0])} in data2526 vault {s231_vault_root}!",
                        file=sys.stderr,
                    )
                    sys.exit(2)
                vault_chk: dict[str, np.ndarray] = {
                    "is_mc": np.zeros(n, dtype=np.uint8),
                    "run": run_a,
                    "dist_coll": dc_a,
                    "flags_s231": flags_a,
                    "pmt_q_raw": np.asarray(arr["pmt_q_raw"], dtype=np.float64)[:, :14],
                    "pmt_status": np.asarray(arr["pmt_status"], dtype=np.int64)[:, :14],
                    "pmt_loc": np.asarray(arr["pmt_loc"], dtype=np.float64)[:, :12],
                }
                for tbn in ("dt0_4st", "dt1_4st", "t0_down_4st", "dt0_3st", "dt1_3st", "t0_down_3st"):
                    if tbn in arr:
                        vault_chk[tbn] = np.asarray(arr[tbn], dtype=np.float64)
                for _pfx in ("t4_", "t3_", "orig_"):
                    vault_chk[f"{_pfx}valid"] = (np.asarray(arr[f"{_pfx}valid"], dtype=np.uint8) != 0).astype(np.uint8)
                    lt_k = f"{_pfx}long_tracks"
                    vault_chk[lt_k] = (
                        np.asarray(arr[lt_k], dtype=np.int64) if lt_k in arr else np.zeros(n, dtype=np.int64)
                    )
                    for _sfx in ("pz0", "px0", "py0", "r_max_s123", "r_max_all", "x_v2", "y_v2", "x_vn", "y_vn"):
                        kbn = f"{_pfx}{_sfx}"
                        vault_chk[kbn] = (
                            np.asarray(arr[kbn], dtype=np.float64) if kbn in arr else np.full(n, np.nan, dtype=np.float64)
                        )
                NoRedQBlindingGuardV3.assert_zero_2526_sr_leak(
                    vault_chk, label=f"s232_ledger_{s231_vault_root.name}"
                )

            v4 = np.asarray(arr["t4_valid"], dtype=np.uint8) != 0
            v3 = np.asarray(arr["t3_valid"], dtype=np.uint8) != 0
            vo = np.asarray(arr["orig_valid"], dtype=np.uint8) != 0
            t4_pz = np.asarray(arr["t4_pz0"], dtype=np.float64)
            t3_pz = np.asarray(arr["t3_pz0"], dtype=np.float64)
            to_pz = np.asarray(arr["orig_pz0"], dtype=np.float64)
            t4_rm = np.asarray(arr["t4_r_max_s123"], dtype=np.float64)
            t3_rm = np.asarray(arr["t3_r_max_s123"], dtype=np.float64)
            to_rm = np.asarray(arr["orig_r_max_s123"], dtype=np.float64)
            t3_p0 = np.asarray(arr["t3_p0"], dtype=np.float64)

            pz_max = np.maximum(
                np.maximum(np.where(v4 & np.isfinite(t4_pz), t4_pz, -1.0), np.where(v3 & np.isfinite(t3_pz), t3_pz, -1.0)),
                np.where(vo & np.isfinite(to_pz), to_pz, -1.0),
            )
            rm_min = np.minimum(
                np.minimum(np.where(v4 & np.isfinite(t4_rm), t4_rm, 1e9), np.where(v3 & np.isfinite(t3_rm), t3_rm, 1e9)),
                np.where(vo & np.isfinite(to_rm), to_rm, 1e9),
            )

            valid_bcid = (np.abs(dc_a) < BAD_BCID_SENTINEL_ABS) & ((flags_a & np.uint32(FLAG_BAD_BCID_3564)) == 0)
            in_kin_superset = (pz_max >= 70.0) & (rm_min < rmax_cut)
            if not is_mc:
                in_bore_cr = (
                    ((stag_a == 2) | (stag_a == 3))
                    & v3
                    & np.isfinite(t3_rm)
                    & (t3_rm < 105.0)
                    & np.isfinite(t3_p0)
                    & (t3_p0 >= 25.0)
                )
                in_noncoll = (
                    valid_bcid
                    & (np.abs(dc_a) >= 2)
                    & ((flags_a & np.uint32(FLAG_IS_COLL)) == 0)
                    & ((flags_a & np.uint32(FLAG_IS_NONCOLL_VALID)) != 0)
                    & (pz_max >= 70.0)
                )
            else:
                in_bore_cr = np.zeros(n, dtype=bool)
                in_noncoll = np.zeros(n, dtype=bool)

            keep = (v4 | v3 | vo) & (in_kin_superset | in_bore_cr | in_noncoll)
            if dataset_split == "data2526":
                keep = keep & valid_bcid
                dead_hv_m = np.isin(run_a, dead_hv_arr) | ((flags_a & np.uint32(FLAG_DEAD_VN_HV)) != 0)
                relies_w12_m = (flags_a & np.uint32(FLAG_IS_W1_PROMPT2H | FLAG_IS_W2_NEGMIRROR)) != 0
                bad_hv = keep & dead_hv_m & relies_w12_m
                if np.any(bad_hv):
                    i0 = int(np.flatnonzero(bad_hv)[0])
                    print(
                        f"[FATAL BLINDING LOCK] Dead-VetoNu-HV run={int(run_a[i0])} ev={int(evid_a[i0])} "
                        f"flagged W1/W2 in data2526 vault {s231_vault_root}!",
                        file=sys.stderr,
                    )
                    sys.exit(2)

            k_idx = np.flatnonzero(keep)
            if k_idx.size == 0:
                continue

            runs_l = run_a[k_idx].tolist()
            evids_l = evid_a[k_idx].tolist()
            uids_l = np.asarray(arr["uid64"], dtype=np.uint64)[k_idx].tolist()
            dsids_l = np.asarray(arr["dataset_id"], dtype=np.int64)[k_idx].tolist()
            skinds_l = np.asarray(arr["sample_kind"], dtype=np.uint8)[k_idx].tolist()
            stags_l = stag_a[k_idx].tolist()
            eras_l = np.asarray(arr["era_id"], dtype=np.uint8)[k_idx].tolist()

            if not is_mc:
                dcs_l = dc_a[k_idx].tolist()
                taps_l = np.asarray(arr["tap"], dtype=np.int64)[k_idx].tolist()
                ibits_l = np.asarray(arr["input_bits"], dtype=np.int64)[k_idx].tolist()
                fl_k = flags_a[k_idx]
                dead_l = (np.isin(run_a[k_idx], dead_hv_arr) | ((fl_k & np.uint32(FLAG_DEAD_VN_HV)) != 0)).tolist()
                hgm_l = ((fl_k & np.uint32(1 << 7)) != 0).tolist()
                pq_l = np.asarray(arr["pmt_q_raw"], dtype=np.float64)[k_idx, :14].tolist()
                ps_l = np.asarray(arr["pmt_status"], dtype=np.int64)[k_idx, :14].tolist()
                pb_l = np.asarray(arr["pmt_bcid"], dtype=np.float64)[k_idx, :14].tolist()
                pt_l = np.asarray(arr["pmt_trig"], dtype=np.float64)[k_idx, :14].tolist()
                pl_l = np.asarray(arr["pmt_loc"], dtype=np.float64)[k_idx, :12].tolist()
                gq_l = np.asarray(arr["gm_q_raw"], dtype=np.float64)[k_idx, :2].tolist()
                gs_l = np.asarray(arr["gm_status"], dtype=np.int64)[k_idx, :2].tolist()
                gl_l = np.asarray(arr["gm_loc"], dtype=np.float64)[k_idx, :2].tolist()
                gt_l = np.asarray(arr["gm_trig"], dtype=np.float64)[k_idx, :2].tolist()
                for j in range(len(runs_l)):
                    r = int(runs_l[j])
                    u = int(uids_l[j])
                    by_run.setdefault(r, {})[int(evids_l[j])] = {
                        "run": r,
                        "uid64": u,
                        "orig_file_seq": (u >> 26) & 0x3FFFF,
                        "dataset_id": int(dsids_l[j]),
                        "sample_kind": int(skinds_l[j]),
                        "stream_tag": int(stags_l[j]),
                        "era_id": int(eras_l[j]),
                        "dist_coll": int(dcs_l[j]),
                        "tap": int(taps_l[j]),
                        "input_bits": int(ibits_l[j]),
                        "dead_vetonu_hv": bool(dead_l[j]),
                        "has_vetogm": bool(hgm_l[j]),
                        "pmt_q_raw": pq_l[j],
                        "pmt_status": ps_l[j],
                        "pmt_bcid": pb_l[j],
                        "pmt_trig": pt_l[j],
                        "pmt_loc": pl_l[j],
                        "gm_q_raw": gq_l[j],
                        "gm_status": gs_l[j],
                        "gm_loc": gl_l[j],
                        "gm_trig": gt_l[j],
                    }
            else:
                for j in range(len(runs_l)):
                    r = int(runs_l[j])
                    u = int(uids_l[j])
                    by_run.setdefault(r, {})[int(evids_l[j])] = {
                        "run": r,
                        "uid64": u,
                        "orig_file_seq": (u >> 26) & 0x3FFFF,
                        "dataset_id": int(dsids_l[j]),
                        "sample_kind": int(skinds_l[j]),
                        "stream_tag": int(stags_l[j]),
                        "era_id": int(eras_l[j]),
                    }
    return by_run


def _partition_fluka_rows_by_entry_bounds(
    rows: list[tuple[int, int, dict[str, Any]]],
    rdo_entry_counts: Sequence[int],
) -> list[list[tuple[int, dict[str, Any]]]]:
    """Deterministically partition FLUKA `(global_entry_idx, event_id, meta)` rows by unique `local_idx` per RDO.

    Official FASER FLUKA `x50` RDOs have tens of thousands of duplicate `event_id`s WITHIN a single RDO
    (`nsamples=50` resampling). Partitioning strictly by unique `local_idx = global_entry_idx - bounds[f_idx]`
    preserves 100% of copies `1..50` in exact order for direct `ExplicitROOT` indexing (1 RDO/job)!
    Returns per-RDO sorted list of `(local_idx, meta_with_event_id)`.
    """
    n_files = len(rdo_entry_counts)
    if n_files <= 0:
        raise ValueError("rdo_entry_counts must be non-empty")
    bounds: list[int] = [0]
    for cnt in rdo_entry_counts:
        if int(cnt) < 0:
            raise ValueError(f"Negative RDO entry count: {cnt}")
        bounds.append(bounds[-1] + int(cnt))
    total_ent = bounds[-1]

    per_file_map: list[dict[int, dict[str, Any]]] = [{} for _ in range(n_files)]
    for eidx, ev_id, meta in rows:
        if eidx < 0 or eidx >= total_ent:
            raise RuntimeError(
                f"FAIL-CLOSED FLUKA PARTITION: global_entry_idx={eidx} outside [0, {total_ent}) "
                f"(rdo_entry_counts={list(rdo_entry_counts)})"
            )
        f_idx = 0
        while f_idx + 1 < n_files and eidx >= bounds[f_idx + 1]:
            f_idx += 1
        local_idx = int(eidx - bounds[f_idx])
        if local_idx in per_file_map[f_idx]:
            raise RuntimeError(
                f"FAIL-CLOSED FLUKA PARTITION: duplicate local_idx={local_idx} within RDO idx={f_idx}!"
            )
        m_copy = dict(meta)
        m_copy["event_id"] = int(ev_id)
        per_file_map[f_idx][local_idx] = m_copy
    return [sorted(m.items(), key=lambda kv: kv[0]) for m in per_file_map]


def _get_rdo_collection_entries(rdo_path: str, cache: dict[str, int]) -> int:
    """Query exact `CollectionTree->GetEntries()` for an EOS RDO file (cached per path).

    Official Athena POOL RDOs with 0 events legitimately omit `CollectionTree` while keeping
    `MetaData`; return `0` in that case and still fail closed if both are absent.
    """
    if rdo_path in cache:
        return cache[rdo_path]
    import ROOT
    ROOT.ROOT.DisableImplicitMT()
    tf = ROOT.TFile.Open(to_xrootd_url(rdo_path), "READ")
    if not tf or tf.IsZombie():
        raise RuntimeError(f"Cannot open RDO to query CollectionTree entries: {rdo_path}")
    try:
        tr = tf.Get("CollectionTree")
        if not tr:
            if tf.GetKey("MetaData"):
                n = 0
            else:
                raise RuntimeError(f"Missing both CollectionTree and MetaData in RDO: {rdo_path}")
        else:
            n = int(tr.GetEntries())
    finally:
        tf.Close()
    cache[rdo_path] = n
    return n


def extract_mc_superset_by_run_fseq(
    s231_vault_root: Path,
    *,
    max_muongun_rows: int = 200000,
) -> dict[int, dict[int, list[tuple[int, int, dict[str, Any]]]]]:
    """Extract MC Active Superset keyed by `{dsid: {orig_file_seq: [(entry_idx, event_id, meta), ...]}}`.

    Uses strictly 1-core vectorized `uproot` chunked reading (`decompression_executor=None`,
    `interpretation_executor=None`) so even 18.7M-row MuonGun finishes in ~45s and <450 MiB RAM!
    Key guarantees:
      - Preserves 100% of FLUKA repeating `(run, event_id)` rows across and within 2-file S231 shards!
      - Keeps 25-70 GeV FLUKA inside-bore CRs (`VR2_bore` / Wave-1 null check: `t3_valid & r_max < 105 & p0 >= 25`)!
      - Applies exact post-cut equal stratified sampling across ALL MuonGun DSIDs (`200k / N_dsid` each)
        storing compact 1D NumPy arrays per DSID during the 18.7M scan and allocating `meta`
        dicts ONLY for the 200k selected rows!
      - Fails closed (`sys.exit(2)`) on ANY non-MC row!
    """
    import uproot

    if not s231_vault_root.is_file():
        raise FileNotFoundError(f"Missing Stage 231 MC vault: {s231_vault_root}")

    vname_low = s231_vault_root.name.lower()
    is_muongun = ("muongun" in vname_low)
    is_fluka = ("fluka" in vname_low)

    out: dict[int, dict[int, list[tuple[int, int, dict[str, Any]]]]] = {}
    # Per-DSID lists of compact 1D NumPy slices: (uid64, ev_id, dsid_u16, skind, stag, era_id)
    muon_chunks_by_dsid: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}

    mc_branches = [
        "uid64", "event_id", "run", "dataset_id", "is_mc", "sample_kind",
        "stream_tag", "era_id", "t4_valid", "t4_pz0", "t4_r_max_s123",
        "t3_valid", "t3_pz0", "t3_p0", "t3_r_max_s123", "orig_valid", "orig_pz0", "orig_r_max_s123",
    ]
    _triv_exec = uproot.TrivialExecutor()
    with uproot.open(
        str(s231_vault_root),
        handler=uproot.MultithreadedFileSource,
        use_threads=False,
        num_workers=1,
        array_cache=None,
        decompression_executor=_triv_exec,
        interpretation_executor=_triv_exec,
    ) as tf:
        if "s231_events" not in tf:
            raise RuntimeError(f"Missing s231_events tree in {s231_vault_root}")
        tr = tf["s231_events"]
        avail = set(tr.keys())
        missing_mc = sorted(set(mc_branches) - avail)
        if missing_mc:
            raise RuntimeError(f"Missing required MC branches in {s231_vault_root}: {missing_mc}")

        for arr in tr.iterate(
            mc_branches,
            step_size=500_000,
            library="np",
            decompression_executor=_triv_exec,
            interpretation_executor=_triv_exec,
        ):
            is_mc_a = np.asarray(arr["is_mc"], dtype=np.uint8)
            if is_mc_a.size == 0:
                continue
            bad_mc = (is_mc_a == 0)
            if np.any(bad_mc):
                i0 = int(np.flatnonzero(bad_mc)[0])
                print(
                    f"[FATAL BLINDING LOCK] Real-Data row run={int(arr['run'][i0])} in MC vault {s231_vault_root}!",
                    file=sys.stderr,
                )
                sys.exit(2)

            v4 = np.asarray(arr["t4_valid"], dtype=np.uint8) != 0
            v3 = np.asarray(arr["t3_valid"], dtype=np.uint8) != 0
            vo = np.asarray(arr["orig_valid"], dtype=np.uint8) != 0
            t4_pz = np.asarray(arr["t4_pz0"], dtype=np.float64)
            t3_pz = np.asarray(arr["t3_pz0"], dtype=np.float64)
            to_pz = np.asarray(arr["orig_pz0"], dtype=np.float64)
            t4_rm = np.asarray(arr["t4_r_max_s123"], dtype=np.float64)
            t3_rm = np.asarray(arr["t3_r_max_s123"], dtype=np.float64)
            to_rm = np.asarray(arr["orig_r_max_s123"], dtype=np.float64)

            pz_max = np.maximum(
                np.maximum(np.where(v4 & np.isfinite(t4_pz), t4_pz, -1.0), np.where(v3 & np.isfinite(t3_pz), t3_pz, -1.0)),
                np.where(vo & np.isfinite(to_pz), to_pz, -1.0),
            )
            rm_min = np.minimum(
                np.minimum(np.where(v4 & np.isfinite(t4_rm), t4_rm, 1e9), np.where(v3 & np.isfinite(t3_rm), t3_rm, 1e9)),
                np.where(vo & np.isfinite(to_rm), to_rm, 1e9),
            )
            in_kin = (pz_max >= 70.0) & (rm_min < 115.0)
            if is_fluka:
                t3_p0 = np.asarray(arr["t3_p0"], dtype=np.float64)
                in_fluka_bore_cr = v3 & np.isfinite(t3_rm) & (t3_rm < 105.0) & np.isfinite(t3_p0) & (t3_p0 >= 25.0)
            else:
                in_fluka_bore_cr = np.zeros(is_mc_a.size, dtype=bool)

            keep = (v4 | v3 | vo) & (in_kin | in_fluka_bore_cr)
            k_idx = np.flatnonzero(keep)
            if k_idx.size == 0:
                continue

            run_k = np.asarray(arr["run"], dtype=np.int64)[k_idx]
            uid_k = np.asarray(arr["uid64"], dtype=np.uint64)[k_idx]
            ev_k = np.asarray(arr["event_id"], dtype=np.uint64)[k_idx]
            ds16_k = np.asarray(arr["dataset_id"], dtype=np.uint16)[k_idx]
            sk_k = np.asarray(arr["sample_kind"], dtype=np.uint8)[k_idx]
            st_k = np.asarray(arr["stream_tag"], dtype=np.uint8)[k_idx]
            er_k = np.asarray(arr["era_id"], dtype=np.uint8)[k_idx]

            if is_muongun:
                for d_val in np.unique(run_k):
                    dm = (run_k == d_val)
                    muon_chunks_by_dsid.setdefault(int(d_val), []).append(
                        (uid_k[dm], ev_k[dm], ds16_k[dm], sk_k[dm], st_k[dm], er_k[dm])
                    )
            else:
                fseq_l = ((uid_k >> np.uint64(26)) & np.uint64(0x3FFFF)).tolist()
                eidx_l = (uid_k & np.uint64(0x3FFFFFF)).tolist()
                run_l = run_k.tolist()
                uid_l = uid_k.tolist()
                ev_l = ev_k.tolist()
                ds16_l = ds16_k.tolist()
                sk_l = sk_k.tolist()
                st_l = st_k.tolist()
                er_l = er_k.tolist()
                for j in range(len(run_l)):
                    dsid = int(run_l[j])
                    meta = {
                        "run": dsid,
                        "uid64": int(uid_l[j]),
                        "dataset_id": int(ds16_l[j]),
                        "sample_kind": int(sk_l[j]),
                        "stream_tag": int(st_l[j]),
                        "era_id": int(er_l[j]),
                    }
                    out.setdefault(dsid, {}).setdefault(int(fseq_l[j]), []).append((int(eidx_l[j]), int(ev_l[j]), meta))

    if is_muongun and muon_chunks_by_dsid:
        dsids_sorted = sorted(muon_chunks_by_dsid.keys())
        per_dsid = max(1, max_muongun_rows // len(dsids_sorted))
        rem = max(0, max_muongun_rows - per_dsid * len(dsids_sorted))
        for di, dsid in enumerate(dsids_sorted):
            chunks = muon_chunks_by_dsid.pop(dsid)
            uid_all = np.concatenate([c[0] for c in chunks])
            ev_all = np.concatenate([c[1] for c in chunks])
            ds16_all = np.concatenate([c[2] for c in chunks])
            sk_all = np.concatenate([c[3] for c in chunks])
            st_all = np.concatenate([c[4] for c in chunks])
            er_all = np.concatenate([c[5] for c in chunks])
            del chunks

            n_pool = int(uid_all.size)
            target_n = per_dsid + (1 if di < rem else 0)
            if n_pool <= target_n:
                sel = np.arange(n_pool, dtype=np.int64)
            elif target_n <= 1:
                sel = np.array([0], dtype=np.int64)
            else:
                raw_ix = np.rint(np.linspace(0.0, float(n_pool - 1), target_n)).astype(np.int64)
                sel = np.empty(target_n, dtype=np.int64)
                prev = -1
                for k in range(target_n):
                    ix = int(raw_ix[k])
                    if ix <= prev:
                        ix = prev + 1
                    if ix >= n_pool:
                        ix = n_pool - 1
                    sel[k] = ix
                    prev = ix

            uid_p = uid_all[sel]
            fseq_l = ((uid_p >> np.uint64(26)) & np.uint64(0x3FFFF)).tolist()
            eidx_l = (uid_p & np.uint64(0x3FFFFFF)).tolist()
            uid_l = uid_p.tolist()
            ev_l = ev_all[sel].tolist()
            ds16_l = ds16_all[sel].tolist()
            sk_l = sk_all[sel].tolist()
            st_l = st_all[sel].tolist()
            er_l = er_all[sel].tolist()
            del uid_all, ev_all, ds16_all, sk_all, st_all, er_all

            ds_map = out.setdefault(dsid, {})
            for j in range(len(uid_l)):
                meta = {
                    "run": dsid,
                    "uid64": int(uid_l[j]),
                    "dataset_id": int(ds16_l[j]),
                    "sample_kind": int(sk_l[j]),
                    "stream_tag": int(st_l[j]),
                    "era_id": int(er_l[j]),
                }
                ds_map.setdefault(int(fseq_l[j]), []).append((int(eidx_l[j]), int(ev_l[j]), meta))
    return out


# ---------------------------------------------------------------------------
# 4. `$SCRATCH` Overlay Builder (`OV_T3 + OV_S16 + OV_S232 + align_db`)
# ---------------------------------------------------------------------------

def build_env_c_s232_overlay_tarball(
    dst_path: Path,
    *,
    ov_s232_run: Path = DEFAULT_OV_S232_RUN,
    align_db_dir: Path = DEFAULT_ALIGN_DB_DIR,
    include_align_db: bool = True,
) -> dict[str, Any]:
    """Build stripped ~78.3 MiB Env C Stage 232 runtime overlay tar.zst (`-T1`, zero *.dbg, zero EOS symlinks)."""
    t0 = time.monotonic()
    t3_root = Path(TIER3_CALYPSO_RUN)
    s16_root = Path(STAGE16_OVERLAY_RUN)
    asetup_p = Path(ASETUP_FASER)
    for req_p in (t3_root, s16_root, ov_s232_run, asetup_p):
        if not req_p.exists():
            raise FileNotFoundError(f"Missing required Env C overlay source: {req_p}")
    for req_s232_lib in (
        "libS232RichIftDump.so",
        "libFaserActsGeometryLib.so",
        "libFaserActsKalmanFilter.so",
        "S232WorkDir.components",
        "S232WorkDir.confdb2",
    ):
        lp = ov_s232_run / "lib" / req_s232_lib
        if not (lp.is_file() and lp.stat().st_size > 0):
            raise FileNotFoundError(
                f"Missing or empty compiled OV_S232 artifact: {lp} (run build_s232_athena.sh first!)"
            )
    for forbidden_s232_lib in ("libFaserActsGeometry.so", "libTrkAlgorithms.so"):
        fp_bad = ov_s232_run / "lib" / forbidden_s232_lib
        if fp_bad.exists():
            raise RuntimeError(
                f"Unexpected stale/duplicate library in OV_S232 lib/: {fp_bad} (must come from OV_S16!)"
            )
    comp_txt = (ov_s232_run / "lib" / "S232WorkDir.components").read_text(encoding="utf-8")
    for req_comp in ("S232RichIftDumpAlg", "CKF2"):
        if req_comp not in comp_txt:
            raise RuntimeError(f"Missing required Gaudi component {req_comp!r} in S232WorkDir.components!")
    # Fail closed on partial Python packages that would shadow OV_S16 on PYTHONPATH!
    for py_pkg, req_mods in (
        ("FaserActsKalmanFilter", ("CKF2Config.py", "FaserActsConfigFlags.py")),
        ("FaserActsGeometry", ("ActsGeometryConfig.py", "FaserActsGeometryConfigFlags.py")),
    ):
        pdir = ov_s232_run / "python" / py_pkg
        if pdir.exists():
            for rm in req_mods:
                mp = pdir / rm
                if not (mp.is_file() and mp.stat().st_size > 0):
                    raise RuntimeError(
                        f"Partial python package {pdir} missing {rm} (would shadow OV_S16 on PYTHONPATH!)"
                    )

    dst_path = dst_path.expanduser().resolve()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = dst_path.with_name(f".tmp_{dst_path.stem}.{os.getpid()}.tar")
    tmp_zst = dst_path.with_name(f".tmp_{dst_path.name}.{os.getpid()}")

    n_files = 0
    n_symlinks = 0
    n_skipped_dbg = 0

    def _add_tree(tar: tarfile.TarFile, src_root: Path, arc_prefix: str) -> None:
        nonlocal n_files, n_symlinks, n_skipped_dbg
        tar.addfile(tar.gettarinfo(str(src_root), arcname=arc_prefix))
        for dirpath, dirnames, filenames in os.walk(str(src_root), followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if d != "objects-RelWithDebInfo")
            rel_dir = os.path.relpath(dirpath, str(src_root))
            base_arc = arc_prefix if rel_dir == "." else f"{arc_prefix}/{rel_dir}"

            for dname in list(dirnames):
                full_d = os.path.join(dirpath, dname)
                arc_d = f"{base_arc}/{dname}"
                if os.path.islink(full_d):
                    tgt = os.readlink(full_d)
                    res_arc = os.path.normpath(os.path.join(os.path.dirname(arc_d), tgt))
                    if tgt.startswith("/") or "/eos/" in tgt or res_arc == ".." or res_arc.startswith("../") or os.path.isabs(res_arc):
                        raise RuntimeError(f"Forbidden absolute/EOS/escaping symlink in overlay: {full_d} -> {tgt}")
                    tar.addfile(tar.gettarinfo(full_d, arcname=arc_d))
                    n_symlinks += 1
                    dirnames.remove(dname)
                else:
                    tar.addfile(tar.gettarinfo(full_d, arcname=arc_d))

            for fname in sorted(filenames):
                if fname.endswith(".dbg"):
                    n_skipped_dbg += 1
                    continue
                full_f = os.path.join(dirpath, fname)
                arc_f = f"{base_arc}/{fname}"
                if os.path.islink(full_f):
                    tgt = os.readlink(full_f)
                    res_arc = os.path.normpath(os.path.join(os.path.dirname(arc_f), tgt))
                    if tgt.startswith("/") or "/eos/" in tgt or res_arc == ".." or res_arc.startswith("../") or os.path.isabs(res_arc):
                        raise RuntimeError(f"Forbidden absolute/EOS/escaping symlink in overlay: {full_f} -> {tgt}")
                    tar.addfile(tar.gettarinfo(full_f, arcname=arc_f))
                    n_symlinks += 1
                else:
                    ti = tar.gettarinfo(full_f, arcname=arc_f)
                    with open(full_f, "rb") as fh:
                        tar.addfile(ti, fileobj=fh)
                    n_files += 1

    try:
        with tarfile.open(tmp_tar, "w") as tar:
            _add_tree(tar, t3_root, "t3")
            _add_tree(tar, s16_root, "s16")
            _add_tree(tar, ov_s232_run, "s232")
            if include_align_db:
                req_align = [
                    align_db_dir / "s232_tracker_align.db",
                    align_db_dir / "s232_align_PoolFileCatalog.xml",
                ]
                pools = sorted(align_db_dir.glob("FASER-S232_*_Align.pool.root"))
                for rf in req_align:
                    if not rf.is_file():
                        raise FileNotFoundError(f"Missing required alignment DB artifact: {rf}")
                if not pools:
                    raise FileNotFoundError(f"Missing FASER-S232_*_Align.pool.root in {align_db_dir}")
                for af in req_align + pools:
                    tar.add(str(af), arcname=f"align_db/{af.name}", recursive=False)
                    n_files += 1
            if os.path.islink(str(asetup_p)):
                raise RuntimeError(f"Forbidden symlink for asetup.faser: {asetup_p}")
            tar.add(str(asetup_p), arcname="asetup.faser", recursive=False)
            n_files += 1

        res = subprocess.run(
            ["zstd", "-T1", "-3", "-q", "-f", str(tmp_tar), "-o", str(tmp_zst)],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"zstd compression failed: {res.stderr.strip()}")
        os.replace(tmp_zst, dst_path)
    finally:
        if tmp_tar.exists():
            tmp_tar.unlink()
        if tmp_zst.exists():
            tmp_zst.unlink()

    return {
        "status": "built",
        "path": str(dst_path),
        "size_mb": round(dst_path.stat().st_size / 1048576.0, 3),
        "n_files": n_files,
        "n_symlinks": n_symlinks,
        "n_skipped_dbg": n_skipped_dbg,
        "include_align_db": include_align_db,
        "wall_s": round(time.monotonic() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 5. Wave Job Plan Builders (Active Superset, Zero Locator Re-Run!)
# ---------------------------------------------------------------------------

def _find_rdo_files(base_dir: str, dsid: int, subtags: tuple[str, ...]) -> list[str]:
    for tag in subtags:
        p = sorted(glob.glob(f"{base_dir}/{dsid}/rdo/{tag}/*.root"))
        if p:
            return p
    return []


def build_data_xaod_jobs(
    dataset_split: str,
    s231_vault_dir: Path,
    *,
    events_per_job: int = 500,
    max_xaods_per_job: int = 200,
) -> list[dict[str, Any]]:
    """Intersect Active Superset from S231 vault with frozen S231 locator TSV (ZERO locator re-run!)."""
    if dataset_split not in ("data2224", "data2526"):
        print(f"[FATAL BLINDING LOCK] build_data_xaod_jobs forbids split={dataset_split!r}", file=sys.stderr)
        sys.exit(2)

    vault_name = "s231_data_2224.root" if dataset_split == "data2224" else "s231_data_2526_cr.root"
    loc_tsv = s231_vault_dir / f"s231_locator_wave1c_loc_{dataset_split}_targets.tsv"
    if not loc_tsv.is_file():
        raise FileNotFoundError(f"Missing frozen Stage 231 locator TSV: {loc_tsv}")

    active_by_run = extract_active_superset_from_s231_vault(
        s231_vault_dir / vault_name, is_mc=False, dataset_split=dataset_split
    )
    manifest_runs = json.loads(MANIFEST_RUN3_JSON.read_text(encoding="utf-8"))["runs"]

    # Map (run, phys_path) -> {event_id: meta} with fail-closed split + blinding check on EVERY TSV row!
    by_phys: dict[tuple[int, str], dict[int, dict[str, Any]]] = {}
    with open(loc_tsv, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            r = int(row["run"])
            if dataset_split == "data2224" and (r <= 0 or r > UNBLINDED_MAX_RUN or r == EXCLUDED_RUN_8248):
                print(
                    f"[FATAL BLINDING LOCK] Out-of-split run={r} in locator TSV {loc_tsv} for data2224!",
                    file=sys.stderr,
                )
                sys.exit(2)
            if dataset_split == "data2526":
                if r <= UNBLINDED_MAX_RUN:
                    print(
                        f"[FATAL BLINDING LOCK] Out-of-split run={r} in locator TSV {loc_tsv} for data2526!",
                        file=sys.stderr,
                    )
                    sys.exit(2)
                if int(row.get("stream_tag", 2)) == 1:
                    print(
                        f"[FATAL BLINDING LOCK] Forbidden stream_tag=1 row run={r} in data2526 locator TSV {loc_tsv}!",
                        file=sys.stderr,
                    )
                    sys.exit(2)
            ev_id = int(row["event_id"])
            rmap = active_by_run.get(r)
            if not rmap or ev_id not in rmap:
                continue
            by_phys.setdefault((r, str(row["file_path"]).strip()), {})[ev_id] = rmap[ev_id]

    rec_cache: dict[str, dict[int, str]] = {}
    jobs: list[dict[str, Any]] = []
    vgroup = "s232_data_2224_rich" if dataset_split == "data2224" else "s232_data_2526_cr_rich"
    dsid = 6200 if dataset_split == "data2224" else 6500

    cur_run = -1
    cur_xaods: set[str] = set()
    cur_meta: dict[int, dict[str, Any]] = {}
    cur_partial = False

    def _flush() -> None:
        if not cur_xaods or not cur_meta:
            return
        geom, cond = _geom_cond_for_data_run(cur_run)
        fseq = len(jobs)
        jrec: dict[str, Any] = {
            "job_id": f"s232_{dataset_split}_r{cur_run}_j{fseq:04d}",
            "job_type": "athena_quad",
            "input_mode": "data_xaod",
            "vault_group": vgroup,
            "is_mc": False,
            "use_align_s232": True,
            "run": cur_run,
            "geom": geom,
            "cond": cond,
            "material_map": ROTATED_MATERIAL_MAP,
            "dataset_id": dsid,
            "file_seq": fseq,
            "sample_kind": SAMPLE_KIND_DATA,
            "stream_tag": 2,
            "inputs": [to_xrootd_url(p) for p in sorted(cur_xaods)],
            "target_event_ids": sorted(cur_meta.keys()),
            "target_meta": {str(k): v for k, v in sorted(cur_meta.items())},
            "nevents": -1,
            "skip": 0,
            "use_ext260": False,
            "allow_partial_slice": cur_partial,
        }
        assert_job_matches_split(jrec, dataset_split)
        jobs.append(jrec)

    for (r, src_fp), ev_map in sorted(by_phys.items()):
        skipped_bad: list[str] = []
        xaods, status = resolve_phys_to_xaods(
            r, src_fp, manifest_runs, rec_dir_cache=rec_cache, skipped_corrupt_out=skipped_bad
        )
        if status != "ok" or not xaods:
            continue
        xset = set(xaods)
        if cur_xaods and (
            r != cur_run
            or len(cur_meta) + len(ev_map) > events_per_job
            or len(cur_xaods | xset) > max_xaods_per_job
        ):
            _flush()
            cur_xaods, cur_meta, cur_partial = set(), {}, False
        cur_run = r
        cur_xaods.update(xset)
        if skipped_bad:
            cur_partial = True
        cur_meta.update(ev_map)
    _flush()
    return jobs


def build_data_raw25_jobs(s231_vault_dir: Path) -> list[dict[str, Any]]:
    """Build Stage 232 aligned raw/2025/p0013 CR jobs (strictly run >= RAW25_MIN_WAVE_RANGE_RUN)."""
    active_by_run = extract_active_superset_from_s231_vault(
        s231_vault_dir / "s231_data_raw25_cr.root", is_mc=False, dataset_split="data2526"
    )
    jobs: list[dict[str, Any]] = []
    for fseq, rnum in enumerate(sorted(active_by_run.keys())):
        if rnum < RAW25_MIN_WAVE_RANGE_RUN:
            continue
        rstr = f"{rnum:06d}"
        rfiles = sorted(glob.glob(f"/eos/experiment/faser/raw/2025/{rstr}/Faser-Physics-{rstr}-*.raw"))
        if not rfiles:
            continue
        fp = rfiles[len(rfiles) // 2]
        ev_map = active_by_run[rnum]
        jrec: dict[str, Any] = {
            "job_id": f"s232_raw25_{rnum}_j{fseq:03d}",
            "job_type": "athena_quad",
            "input_mode": "data_raw25",
            "vault_group": "s232_data_raw25_cr_rich",
            "is_mc": False,
            "use_align_s232": True,
            "run": rnum,
            "geom": "TI12Data05",
            "cond": "OFLCOND-FASER-06",
            "material_map": ROTATED_MATERIAL_MAP,
            "dataset_id": 6513,
            "file_seq": fseq,
            "sample_kind": SAMPLE_KIND_DATA,
            "stream_tag": 3,
            "inputs": [to_xrootd_url(fp)],
            "target_event_ids": sorted(ev_map.keys()),
            "target_meta": {str(k): v for k, v in sorted(ev_map.items())},
            "nevents": -1,
            "skip": 0,
            "use_ext260": False,
        }
        assert_job_matches_split(jrec, "data2526")
        jobs.append(jrec)
    return jobs


def _resolve_s231_mc_rdo_layout(dsid: int, sample_kind: int) -> tuple[list[str], str, int]:
    """Resolve EXACT Stage 231 EOS RDO file list, geometry, and `s231_fpj` for `(dsid, sample_kind)`.

    Mirrors `submit_s231_condor.py:855-951` 1:1 so `orig_file_seq = (uid64 >> 26) & 0x3FFFF` maps
    EXACTLY to `rdo_files[s231_fpj * orig_fseq : s231_fpj * (orig_fseq + 1)]` (zero FLUKA/HS100/Down/
    Alt-G4/FluxChk mismatch, zero over-globbing, and fail-closed `FileNotFoundError` on empty RDOs!).
    """
    gbase = "/eos/experiment/fasernu-data0/faser/sim/mc24/genie"
    fbase = "/eos/experiment/faser/data0/sim/mc24/fluka"
    pg22 = "/eos/experiment/fasernu-data0/faser/sim/mc22/particle_gun"
    pg24 = "/eos/experiment/faser/sim/mc24/particle_gun"

    if sample_kind == SAMPLE_KIND_GENIE_NOM:
        is_cn = (dsid in (200139, 200140, 200146))
        tags = ("s0015", "s0015b") if is_cn else ("s0014",)
        geom = "TI12MCCaloNu" if is_cn else "TI12MC04"
        files = _find_rdo_files(gbase, dsid, tags)
        fpj = 3
    elif sample_kind == SAMPLE_KIND_GENIE_HS100:
        files = _stratified_sample(_find_rdo_files(gbase, dsid, ("s0014",)), max(1, 250 // 6))
        geom = "TI12MC04"
        fpj = 3
    elif sample_kind == SAMPLE_KIND_GENIE_DOWN:
        files = _stratified_sample(_find_rdo_files(gbase, dsid, ("s0014", "s0015")), max(1, 600 // 25))
        geom = "TI12MC04"
        fpj = 5
    elif sample_kind == SAMPLE_KIND_GENIE_ALTG4:
        is_cn = (200172 <= dsid <= 200183)
        tags = ("s0015b", "master_dev", "s0015") if is_cn else ("master_dev", "s0014")
        geom = "TI12MCCaloNu" if is_cn else "TI12MC04"
        all_f = _find_rdo_files(gbase, dsid, tags)
        n_pick = max(1, int(round(len(all_f) / 3.0))) if all_f else 0
        files = _stratified_sample(all_f, n_pick) if all_f else []
        fpj = 3
    elif sample_kind == SAMPLE_KIND_GENIE_FLUXCHK:
        is_cn = (200137 <= dsid <= 200147)
        tags = ("s0015", "s0015b") if is_cn else ("s0014",)
        geom = "TI12MCCaloNu" if is_cn else "TI12MC04"
        files = _find_rdo_files(gbase, dsid, tags)[:1]
        fpj = 1
    elif sample_kind == SAMPLE_KIND_FLUKA:
        files = _stratified_sample(_find_rdo_files(fbase, dsid, ("s0013",)), 20)
        geom = "TI12MC04"
        fpj = 2
    elif sample_kind == SAMPLE_KIND_NH:
        if 100090 <= dsid <= 100101:
            files = _find_rdo_files(pg22, dsid, ("s0010", "s0013"))
        else:
            files = _find_rdo_files(pg24, dsid, ("s0013",))
        geom = "TI12MC04"
        fpj = 5
    elif sample_kind == SAMPLE_KIND_MUONGUN:
        if dsid in (100049, 100050):
            files = _find_rdo_files(pg24, dsid, ("s0015", "s0013"))
            geom = "TI12MCCaloNu"
            fpj = 5
        else:
            files = _find_rdo_files(pg24, dsid, ("s0013",))
            geom = "TI12MC04"
            fpj = 1
    else:
        raise ValueError(f"Unsupported MC RDO sample_kind={sample_kind} for dsid={dsid}")

    if not files:
        raise FileNotFoundError(
            f"FAIL-CLOSED RDO DISCOVERY: zero EOS RDO files found for dsid={dsid}, sample_kind={sample_kind}!"
        )
    return files, geom, fpj


def build_mc_rdo_jobs(
    s231_vault_dir: Path,
    *,
    wave: str,
) -> list[dict[str, Any]]:
    """Build Stage 232 MC RDO quad-reco jobs matched 1:1 to Stage 231 `orig_file_seq` RDO slices.

    Eliminates full-DSID event-map cloning (every shard gets ONLY its exact `orig_file_seq` events!),
    preserves exact FLUKA repeating-`event_id` pairing via monotonic RDO split, and fails closed on
    any missing Stage 231 vault or EOS RDO directory!
    """
    if wave == "wave1_mc_muongun":
        specs = [("s231_mc_muongun.root", "s232_mc_muongun_slice_rich", SAMPLE_KIND_MUONGUN)]
    else:
        specs = [
            ("s231_mc_nom10.root", "s232_mc_nom10_rich", SAMPLE_KIND_GENIE_NOM),
            ("s231_mc_hs100.root", "s232_mc_hs100_rich", SAMPLE_KIND_GENIE_HS100),
            ("s231_mc_down.root", "s232_mc_down_rich", SAMPLE_KIND_GENIE_DOWN),
            ("s231_mc_altg4.root", "s232_mc_altg4_rich", SAMPLE_KIND_GENIE_ALTG4),
            ("s231_mc_flux_chk.root", "s232_mc_flux_chk_rich", SAMPLE_KIND_GENIE_FLUXCHK),
            ("s231_mc_fluka.root", "s232_mc_fluka_rich", SAMPLE_KIND_FLUKA),
            ("s231_mc_nh.root", "s232_mc_nh_rich", SAMPLE_KIND_NH),
        ]

    jobs: list[dict[str, Any]] = []
    used_ds_fseq: set[tuple[int, int]] = set()
    fluka_rdo_entries_cache: dict[str, int] = {}
    for vfile, vgroup, skind in specs:
        vp = s231_vault_dir / vfile
        if not vp.is_file():
            raise FileNotFoundError(f"Missing required Stage 231 MC vault for {wave}: {vp}")
        active_by_dsid_fseq = extract_mc_superset_by_run_fseq(vp)
        if not active_by_dsid_fseq:
            raise RuntimeError(f"Zero Active Superset MC events extracted from {vp}")

        for dsid, fseq_map in sorted(active_by_dsid_fseq.items()):
            rdo_files, geom, s231_fpj = _resolve_s231_mc_rdo_layout(dsid, skind)
            dataset_id = _dataset_id_for_mc(dsid, skind)
            ds_job_seq = 0

            for orig_fseq, rows in sorted(fseq_map.items()):
                start = orig_fseq * s231_fpj
                chunk = rdo_files[start:start + s231_fpj]
                if not chunk:
                    raise RuntimeError(
                        f"FAIL-CLOSED RDO SLICE MISMATCH: dsid={dsid} orig_file_seq={orig_fseq} "
                        f"start={start} exceeds len(rdo_files)={len(rdo_files)} (s231_fpj={s231_fpj})"
                    )

                if skind in (
                    SAMPLE_KIND_GENIE_NOM,
                    SAMPLE_KIND_GENIE_HS100,
                    SAMPLE_KIND_GENIE_DOWN,
                    SAMPLE_KIND_GENIE_ALTG4,
                    SAMPLE_KIND_GENIE_FLUXCHK,
                    SAMPLE_KIND_FLUKA,
                    SAMPLE_KIND_NH,
                    SAMPLE_KIND_MUONGUN,
                ):
                    # Strictly 1 RDO file per MC job indexed directly by unique local_idx (verified 1:1 with
                    # CollectionTree across all 8 MC vaults; avoids s231_xaod_target_indexer EventInfoAux.
                    # mismatch on RDOs and handles intra/inter-RDO dup event_ids; splits >1250-ev RDOs!)
                    rdo_counts = [_get_rdo_collection_entries(p, fluka_rdo_entries_cache) for p in chunk]
                    per_rdo_items = _partition_fluka_rows_by_entry_bounds(rows, rdo_counts)
                    max_items_per_job = 1250
                    for sub_i, items in enumerate(per_rdo_items):
                        if not items:
                            continue
                        n_chunks = (len(items) + max_items_per_job - 1) // max_items_per_job
                        for c_i in range(n_chunks):
                            sub_items = items[c_i * max_items_per_job : (c_i + 1) * max_items_per_job]
                            key_df = (dataset_id, ds_job_seq)
                            if key_df in used_ds_fseq:
                                raise RuntimeError(f"UID64 COLLISION: duplicate (dataset_id, file_seq)={key_df}")
                            used_ds_fseq.add(key_df)
                            csfx = "" if n_chunks == 1 else f"c{c_i}"
                            jrec: dict[str, Any] = {
                                "job_id": f"s232_{vgroup.replace('s232_mc_', '')}_{dsid}_f{orig_fseq:03d}s{sub_i}{csfx}",
                                "job_type": "athena_quad",
                                "input_mode": "mc_rdo",
                                "vault_group": vgroup,
                                "is_mc": True,
                                "use_align_s232": False,
                                "run": int(dsid),
                                "geom": geom,
                                "cond": "",
                                "material_map": ROTATED_MATERIAL_MAP,
                                "dataset_id": int(dataset_id),
                                "file_seq": int(ds_job_seq),
                                "sample_kind": int(skind),
                                "stream_tag": 0,
                                "inputs": [to_xrootd_url(chunk[sub_i])],
                                "target_entry_indices": [loc for loc, _ in sub_items],
                                "target_meta_ordered": [m for _, m in sub_items],
                                "disable_pre_ckf_gate": True,
                                "nevents": -1,
                                "skip": 0,
                                "allow_partial_slice": False,
                                "use_ext260": False,
                            }
                            assert_job_matches_split(jrec, "mc")
                            jobs.append(jrec)
                            ds_job_seq += 1
                    continue

                ev_map: dict[int, dict[str, Any]] = {}
                for _eidx, ev_id, meta in rows:
                    if ev_id in ev_map:
                        raise RuntimeError(
                            f"Unexpected duplicate event_id={ev_id} in non-FLUKA dsid={dsid} orig_fseq={orig_fseq}"
                        )
                    ev_map[ev_id] = meta

                if not ev_map:
                    continue
                key_df = (dataset_id, ds_job_seq)
                if key_df in used_ds_fseq:
                    raise RuntimeError(f"UID64 COLLISION: duplicate (dataset_id, file_seq)={key_df}")
                used_ds_fseq.add(key_df)
                jrec = {
                    "job_id": f"s232_{vgroup.replace('s232_mc_', '')}_{dsid}_f{orig_fseq:03d}",
                    "job_type": "athena_quad",
                    "input_mode": "mc_rdo",
                    "vault_group": vgroup,
                    "is_mc": True,
                    "use_align_s232": False,  # Production MC keeps nominal TRACKER-ALIGN-02 identity!
                    "run": int(dsid),
                    "geom": geom,
                    "cond": "",
                    "material_map": ROTATED_MATERIAL_MAP,
                    "dataset_id": int(dataset_id),
                    "file_seq": int(ds_job_seq),
                    "sample_kind": int(skind),
                    "stream_tag": 0,
                    "inputs": [to_xrootd_url(p) for p in chunk],
                    "target_event_ids": sorted(ev_map.keys()),
                    "target_meta": {str(k): v for k, v in sorted(ev_map.items())},
                    "nevents": -1,
                    "skip": 0,
                    "allow_partial_slice": False,
                    "use_ext260": False,
                }
                assert_job_matches_split(jrec, "mc")
                jobs.append(jrec)
                ds_job_seq += 1
    return jobs


def build_mc_gen_jobs() -> list[dict[str, Any]]:
    """Regenerate CaloNu NH (40 shards x 1,000 = 40k gen -> ~6.3k reco) & ext260 MFIS (60 shards x 2,000 = 120k gen -> ~32k reco).

    Matches Stage 231 §3.1 generated statistics and BOTH TI12MC04 (run=294002, dataset_id=5002)
    and TI12MCCaloNu (run=294003, dataset_id=5003) MFIS geometries!
    """
    jobs: list[dict[str, Any]] = []
    # 1. CaloNu NH: 40 shards x 1,000 events = 40,000 generated -> ~6,330 reco rows
    seg_nh = 0
    for sp_name, pid, n_sh in CALONU_NH_SPECIES_SPEC:
        for k in range(n_sh):
            jrec = {
                "job_id": f"s232_calonu_nh_{sp_name}_j{k:02d}",
                "job_type": "calonu_nh_full",
                "input_mode": "calonu_nh_gen",
                "vault_group": "s232_mc_calonu_nh_rich",
                "is_mc": True,
                "use_align_s232": False,
                "run": 294010,
                "segment": seg_nh,
                "short_tag": f"S232NH{sp_name[:2].upper()}",
                "geom": "TI12MCCaloNu",
                "cond": "",
                "material_map": ROTATED_MATERIAL_MAP,
                "dataset_id": 5010,
                "file_seq": seg_nh,
                "sample_kind": SAMPLE_KIND_CALONU_NH,
                "stream_tag": 0,
                "nevents": 1000,
                "nh_pid": pid,
                "use_ext260": False,
            }
            assert_job_matches_split(jrec, "mc")
            jobs.append(jrec)
            seg_nh += 1

    # 2. MFIS ext260: 40 shards TI12MC04 (run=294002, dataset_id=5002) + 20 shards TI12MCCaloNu (run=294003, dataset_id=5003)
    #    60 shards x 2,000 events = 120,000 generated -> ~32,000 reco rows (exact §3.1 target!)
    for glbl, tag, run_id, geom, mult, dsid in (
        ("mc04", "S232M4", 294002, "TI12MC04", 2, 5002),
        ("calonu", "S232CN", 294003, "TI12MCCaloNu", 1, 5003),
    ):
        seg_mf = 0
        for st in S232_MFIS_STRATA_SPEC:
            n_sh = int(st["units"]) * mult
            for k in range(n_sh):
                jrec = {
                    "job_id": f"s232_mfis_{glbl}_s{st['stratum_id']}_seg{seg_mf:03d}",
                    "job_type": "mfis_full",
                    "input_mode": "mfis_gen",
                    "vault_group": "s232_mc_mfis_rich",
                    "is_mc": True,
                    "use_align_s232": False,
                    "run": run_id,
                    "segment": seg_mf,
                    "short_tag": tag,
                    "geom": geom,
                    "cond": "",
                    "material_map": ROTATED_MATERIAL_MAP,
                    "dataset_id": dsid,
                    "file_seq": seg_mf,
                    "sample_kind": SAMPLE_KIND_MFIS,
                    "stream_tag": 0,
                    "nevents": 2000,
                    "stratum": dict(st),
                    "use_ext260": True,
                }
                assert_job_matches_split(jrec, "mc")
                jobs.append(jrec)
                seg_mf += 1
    return jobs


# ---------------------------------------------------------------------------
# 6. Worker Script Renderer, Bundle Builder & Striped Submission
# ---------------------------------------------------------------------------

def render_worker_script(
    eos_tmp_dir: Path,
    dataset_split: str,
    overlay_url: str,
    *,
    ext260_url: str = "",
    bundle_name: str = "bundle.tar.gz",
) -> str:
    eos_url = to_xrootd_url(str(eos_tmp_dir)).rstrip("/")
    return f"""#!/usr/bin/env bash
set -euo pipefail
JOB_ID="$1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CCACHE_DISABLE=1
export XrdSecPROTOCOL=krb5,unix XRD_PARALLELEVTLOOP=1 XRD_SUBSTREAMSPERCHANNEL=1 XRD_STREAMTIMEOUT=600
unset XRD_READAHEAD

SCRATCH=$(mktemp -d "${{_CONDOR_SCRATCH_DIR:-/tmp}}/s232_${{JOB_ID}}.XXXXXX")
ORIG_PWD="$(pwd)"
trap 'cd / 2>/dev/null || true; rm -rf "$SCRATCH"' EXIT
tar -xzf "{bundle_name}" -C "$SCRATCH"
# Copy ONLY this job's per-job metadata file (transferred via transfer_input_files, NOT monolithic bundle!)
if [[ -f "$ORIG_PWD/${{JOB_ID}}.json.gz" ]]; then
    cp -f "$ORIG_PWD/${{JOB_ID}}.json.gz" "$SCRATCH/target_meta.json.gz"
fi
cd "$SCRATCH"

python3 - "$SCRATCH/jobs_manifest.json" "$JOB_ID" "$SCRATCH/job.json" "$SCRATCH/job.env" <<'PY'
import json, re, shlex, sys
from pathlib import Path
jobs = {{x["job_id"]: x for x in json.loads(Path(sys.argv[1]).read_text())}}
j = jobs[sys.argv[2]]
split = {dataset_split!r}
is_mc = bool(j.get("is_mc", False))
runs_chk = set()
if int(j.get("run", 0)) != 0:
    runs_chk.add(int(j["run"]))
for p in j.get("inputs", []) or []:
    m = re.search(r"Faser-Physics-(\\d{{6}})-", str(p))
    if m:
        runs_chk.add(int(m.group(1)))
if split == "mc":
    assert is_mc, "BLINDING: non-MC job in mc split"
elif split == "data2224":
    assert (not is_mc) and runs_chk and all((1 <= r <= {UNBLINDED_MAX_RUN} and r != {EXCLUDED_RUN_8248}) for r in runs_chk), f"BLINDING: runs={{runs_chk}}"
elif split == "data2526":
    assert (not is_mc) and runs_chk and all(r > {UNBLINDED_MAX_RUN} for r in runs_chk), f"BLINDING: runs={{runs_chk}}"
Path(sys.argv[3]).write_text(json.dumps(j) + "\\n")
if j.get("target_event_ids"):
    Path("target_events.json").write_text(json.dumps({{"event_ids": j["target_event_ids"]}}) + "\\n")
if j.get("target_entry_indices"):
    Path("target_entry_indices.json").write_text(json.dumps({{"entry_indices": j["target_entry_indices"]}}) + "\\n")
if j.get("target_meta_ordered"):
    Path("target_meta.json").write_text(json.dumps({{"run": int(j.get("run", 0)), "events_ordered": j["target_meta_ordered"]}}) + "\\n")
elif j.get("target_meta"):
    Path("target_meta.json").write_text(json.dumps({{"run": int(j.get("run", 0)), "events": j["target_meta"]}}) + "\\n")
elif Path(f"meta/{{j['job_id']}}.json.gz").is_file():
    import shutil as _sh
    _sh.copy2(f"meta/{{j['job_id']}}.json.gz", "target_meta.json.gz")
lines = [
    f"JOB_TYPE={{shlex.quote(str(j['job_type']))}}",
    f"INPUT_MODE={{shlex.quote(str(j.get('input_mode', '')))}}",
    f"GEOM={{shlex.quote(str(j.get('geom', 'TI12MC04')))}}",
    f"COND={{shlex.quote(str(j.get('cond', '')))}}",
    f"MAT_MAP={{shlex.quote(str(j.get('material_map', {ROTATED_MATERIAL_MAP!r})))}}",
    f"IS_MC={{1 if is_mc else 0}}",
    f"USE_ALIGN_S232={{1 if j.get('use_align_s232', False) else 0}}",
    f"ALLOW_PARTIAL_SLICE={{1 if j.get('allow_partial_slice', False) else 0}}",
    f"DISABLE_GATE={{1 if (j.get('disable_pre_ckf_gate', False) or bool(j.get('target_entry_indices'))) else 0}}",
    f"RUN={{int(j.get('run', 0))}}",
    f"DATASET_ID={{int(j.get('dataset_id', 0))}}",
    f"FILE_SEQ={{int(j.get('file_seq', 0))}}",
    f"SAMPLE_KIND={{int(j.get('sample_kind', 0))}}",
    f"STREAM_TAG={{int(j.get('stream_tag', 0))}}",
    f"NEVENTS={{int(j.get('nevents', -1))}}",
    f"SKIP={{int(j.get('skip', 0))}}",
    f"USE_EXT260={{1 if j.get('use_ext260', False) else 0}}",
]
Path(sys.argv[4]).write_text("\\n".join(lines) + "\\n")
PY
source "$SCRATCH/job.env"
T0=$(python3 -c 'import time; print(f"{{time.monotonic():.6f}}")')

EXT260_DP=""
if [[ "$USE_EXT260" == "1" ]]; then
    EXT260_DP="$SCRATCH/ext260_datapath"
    mkdir -p "$EXT260_DP/MagneticFieldMaps"
    xrdcp --retry 3 --silent --force "{ext260_url}" "$EXT260_DP/MagneticFieldMaps/FaserFieldTable_v2.root"
    [[ -s "$EXT260_DP/MagneticFieldMaps/FaserFieldTable_v2.root" ]] || {{ echo "ERROR: ext260 stage-in failed" >&2; exit 15; }}
fi

WORK_DIR="$SCRATCH/work"; ENV_DIR="$SCRATCH/env"; mkdir -p "$WORK_DIR/tmp" "$ENV_DIR"

# Stage 1: ExplicitROOT indexing (direct local_idx for FLUKA x50 dup event_ids, or s231_xaod_target_indexer!)
USE_EXPLICIT_COLL=0
FIRST_MATCHED_URL=""
if [[ "$INPUT_MODE" == "mc_rdo" && -f "$SCRATCH/target_entry_indices.json" ]]; then
    rm -f "$WORK_DIR"/PoolFileCatalog.xml* "$WORK_DIR/s232_targets_coll.root"
    (
        set -euo pipefail
        {ENV_UNSET_BLOCK}
        set --; set +eu; source "{LCG_CPU_VIEW_SETUP}"; set -eu
        python3 - "$SCRATCH/job.json" "$SCRATCH/target_entry_indices.json" "$WORK_DIR/s232_targets_coll.root" "$WORK_DIR/PoolFileCatalog.xml" "$SCRATCH/idx.env" <<'PY'
import json, shlex, sys, time
from pathlib import Path
from xml.sax.saxutils import escape as xml_esc
import numpy as np
import ROOT
ROOT.ROOT.DisableImplicitMT()

j = json.loads(Path(sys.argv[1]).read_text())
indices = [int(x) for x in json.loads(Path(sys.argv[2]).read_text())["entry_indices"]]
assert len(j["inputs"]) == 1, f"Direct entry-index ExplicitROOT requires 1 RDO, got {{len(j['inputs'])}}"
assert len(indices) > 0, "Empty target_entry_indices"
url = str(j["inputs"][0])

def _tag(s: str, k: str) -> str:
    needle = f"[{{k}}="
    p = s.find(needle)
    if p < 0:
        return ""
    v0 = p + len(needle)
    v1 = s.find("]", v0)
    return s[v0:v1] if v1 > v0 else ""

tf = None
for att in range(3):
    tf = ROOT.TFile.Open(url, "READ")
    if tf and not tf.IsZombie() and tf.IsOpen():
        break
    time.sleep(2)
if not tf or tf.IsZombie():
    raise RuntimeError(f"Cannot open FLUKA RDO {{url}}")
try:
    ct = tf.Get("CollectionTree")
    assert ct is not None, f"Missing CollectionTree in {{url}}"
    n_ent = int(ct.GetEntries())
    for loc in indices:
        if loc < 0 or loc >= n_ent or (loc >> 32) != 0:
            raise RuntimeError(f"FLUKA local_idx={{loc}} out of bounds [0, {{n_ent}}) in {{url}}")
    tp = tf.Get("##Params")
    assert tp is not None, f"Missing ##Params in {{url}}"
    lf_p = tp.GetLeaf("db_string")
    assert lf_p is not None, f"Missing db_string leaf in ##Params of {{url}}"
    guid = ""
    for i in range(int(tp.GetEntries())):
        tp.GetEntry(i)
        s = lf_p.GetValueString() or ""
        if "[NAME=FID]" in s:
            v = _tag(s, "VALUE")
            if v:
                guid = v
    assert guid, f"Missing FID GUID in ##Params of {{url}}"
    tl = tf.Get("##Links")
    assert tl is not None, f"Missing ##Links in {{url}}"
    lf_l = tl.GetLeaf("db_string")
    assert lf_l is not None, f"Missing db_string leaf in ##Links of {{url}}"
    clid = tech = oid_hi = ""
    for i in range(int(tl.GetEntries())):
        tl.GetEntry(i)
        s = lf_l.GetValueString() or ""
        if "[CNT=POOLContainer(DataHeader)]" not in s:
            continue
        db = _tag(s, "DB")
        if db not in ("00000000-0000-0000-0000-000000000000", guid):
            continue
        oid = _tag(s, "OID")
        if "-" not in oid:
            continue
        hi, lo = oid.split("-", 1)
        if lo != "FFFFFFFFFFFFFFFF":
            continue
        clid, tech, oid_hi = _tag(s, "CLID"), _tag(s, "TECH"), hi
        if clid and tech and oid_hi:
            break
    assert clid and tech and oid_hi, f"Missing local DataHeader link in ##Links of {{url}}"
finally:
    tf.Close()

zlib1 = ROOT.CompressionSettings(ROOT.RCompressionSetting.EAlgorithm.kZLIB, 1)
out_c = ROOT.TFile.Open(sys.argv[3], "RECREATE", "", zlib1)
if not out_c or out_c.IsZombie():
    raise RuntimeError(f"Cannot create {{sys.argv[3]}}")
try:
    tr = ROOT.TTree("POOLCollectionTree", "Stage 232 Direct FLUKA ExplicitROOT collection")
    buf = np.zeros(512, dtype=np.uint8)
    tr.Branch("Token", buf, "Token/C")
    for loc in indices:
        tok = f"[DB={{guid}}][CNT=POOLContainer(DataHeader)][CLID={{clid}}][TECH={{tech}}][OID={{oid_hi}}-{{loc:016X}}]".encode("ascii")
        assert len(tok) < 512
        buf[:] = 0
        buf[:len(tok)] = np.frombuffer(tok, dtype=np.uint8)
        tr.Fill()
    tr.Write()
finally:
    out_c.Close()

xml_txt = (
    '<?xml version="1.0" encoding="UTF-8" standalone="no" ?>\\n'
    '<!-- Edited By POOL -->\\n'
    '<!DOCTYPE POOLFILECATALOG SYSTEM "InMemory">\\n'
    '<POOLFILECATALOG>\\n'
    f'  <File ID="{{xml_esc(guid)}}">\\n'
    '    <physical>\\n'
    f'      <pfn filetype="ROOT_All" name="{{xml_esc(url)}}"/>\\n'
    '    </physical>\\n'
    '    <logical/>\\n'
    '  </File>\\n'
    '</POOLFILECATALOG>\\n'
)
Path(sys.argv[4]).write_text(xml_txt, encoding="utf-8")
Path(sys.argv[5]).write_text(f"FIRST_MATCHED_URL={{shlex.quote(url)}}\\n", encoding="utf-8")
PY
    )
    source "$SCRATCH/idx.env"
    [[ -n "$FIRST_MATCHED_URL" && -s "$WORK_DIR/s232_targets_coll.root" && -s "$WORK_DIR/PoolFileCatalog.xml" ]] || {{ echo "ERROR: FLUKA direct ExplicitROOT build failed!" >&2; exit 35; }}
    USE_EXPLICIT_COLL=1
elif [[ ( "$INPUT_MODE" == "data_xaod" || "$INPUT_MODE" == "mc_rdo" ) && -f "$SCRATCH/target_events.json" && -x "$SCRATCH/s231_xaod_target_indexer" ]]; then
    rm -f "$WORK_DIR"/PoolFileCatalog.xml* "$WORK_DIR/s232_targets_coll.root" "$WORK_DIR/indexer_summary.json"
    python3 -c 'import json; j=json.load(open("job.json")); open("work/inputs.list","w").write("\\n".join(j["inputs"])+"\\n")'
    IDX_RC=0
    (
        set -euo pipefail
        {ENV_UNSET_BLOCK}
        set --; set +eu; source "{LCG_CPU_VIEW_SETUP}"; set -eu
        IDX_ARGS=(
            --expected-run "$RUN"
            --inputs-list "$WORK_DIR/inputs.list"
            --target-events-json "$SCRATCH/target_events.json"
            --out-collection "$WORK_DIR/s232_targets_coll.root"
            --out-catalog "$WORK_DIR/PoolFileCatalog.xml"
            --out-enriched-json "$SCRATCH/target_events_indexed.json"
            --out-summary-json "$WORK_DIR/indexer_summary.json"
        )
        [[ "$ALLOW_PARTIAL_SLICE" == "1" ]] && IDX_ARGS+=(--partial-slice)
        "$SCRATCH/s231_xaod_target_indexer" "${{IDX_ARGS[@]}}" > "$WORK_DIR/indexer.log" 2>&1
    ) || IDX_RC=$?
    if [[ "$IDX_RC" -eq 0 && -s "$WORK_DIR/indexer_summary.json" ]]; then
        python3 - "$WORK_DIR/indexer_summary.json" "$SCRATCH/idx.env" <<'PY'
import json, shlex, sys
from pathlib import Path
s = json.loads(Path(sys.argv[1]).read_text())
Path(sys.argv[2]).write_text(
    f"N_MATCHED={{int(s.get('n_targets_matched', 0))}}\\n"
    f"FIRST_MATCHED_URL={{shlex.quote(str(s.get('first_matched_url', ''))) }}\\n"
)
PY
        source "$SCRATCH/idx.env"
        if [[ "$N_MATCHED" -eq 0 ]]; then
            # Zero-match chunk: emit valid empty Schema 23201 shard (<1s) + verify audit!
            (
                set -euo pipefail
                {ENV_UNSET_BLOCK}
                set --; set +eu; source "{LCG_CPU_VIEW_SETUP}"; set -eu
                OUT_ROOT="$SCRATCH/shard_${{JOB_ID}}.root"
                OUT_JSON="$SCRATCH/${{JOB_ID}}_audit.json"
                EMP_ARGS=(
                    --job-id "$JOB_ID" --dataset-split "{dataset_split}" --write-empty-shard
                    --out-root "$OUT_ROOT" --out-json "$OUT_JSON"
                    --run "$RUN" --geom "$GEOM" --dataset-id "$DATASET_ID"
                    --file-seq "$FILE_SEQ" --sample-kind "$SAMPLE_KIND" --stream-tag "$STREAM_TAG"
                )
                [[ "$IS_MC" == "1" ]] && EMP_ARGS+=(--is-mc)
                python3 "$SCRATCH/s232_worker_compact_microvault.py" "${{EMP_ARGS[@]}}"
                python3 - "$OUT_JSON" <<'PY'
import json, sys
a = json.loads(open(sys.argv[1]).read())
assert (
    a.get("status") == "ok"
    and int(a.get("blinding_leaked_data_2526", -1)) == 0
    and int(a.get("data_2526_sr_rows", -1)) == 0
    and a.get("zero_xaods_on_eos") is True
    and a.get("noredq_schema_verified") is True
), f"Empty-shard audit failed: {{a}}"
PY
                xrdcp --retry 3 --silent --force --posc "$OUT_ROOT" "{eos_url}/shards/shard_${{JOB_ID}}.root"
                xrdcp --retry 3 --silent --force --posc "$OUT_JSON" "{eos_url}/audits/${{JOB_ID}}_audit.json"
            )
            exit 0
        fi
        if [[ -n "$FIRST_MATCHED_URL" && -s "$WORK_DIR/s232_targets_coll.root" && -s "$WORK_DIR/PoolFileCatalog.xml" ]]; then
            USE_EXPLICIT_COLL=1
        else
            echo "ERROR: s231_xaod_target_indexer matched N=$N_MATCHED > 0 but collection/catalog missing!" >&2
            exit 34
        fi
    elif [[ "$INPUT_MODE" == "data_xaod" ]]; then
        echo "ERROR: s231_xaod_target_indexer failed on data_xaod (rc=$IDX_RC)" >&2
        tail -n 50 "$WORK_DIR/indexer.log" >&2 || true
        exit 33
    else
        # Safe fallback to S232TargetEventFilter on mc_rdo if RDO lacks EventAuxInfo_v3
        rm -f "$WORK_DIR"/PoolFileCatalog.xml* "$WORK_DIR/s232_targets_coll.root"
    fi
fi

# Stage 2: Unpack $SCRATCH overlay (OV_T3 + OV_S16 + OV_S232 + align_db) & rewrite align catalog PFNs!
xrdcp --retry 5 --silent --force "{overlay_url}" "$SCRATCH/env_c_s232_overlay_runtime.tar.zst"
[[ -s "$SCRATCH/env_c_s232_overlay_runtime.tar.zst" ]] || {{ echo "ERROR: overlay stage-in failed" >&2; exit 14; }}
mkdir -p "$SCRATCH/overlay"
tar --zstd -xf "$SCRATCH/env_c_s232_overlay_runtime.tar.zst" -C "$SCRATCH/overlay"
rm -f "$SCRATCH/env_c_s232_overlay_runtime.tar.zst"

OV_ASETUP="$SCRATCH/overlay/asetup.faser"
OV_T3="$SCRATCH/overlay/t3"
OV_S16="$SCRATCH/overlay/s16"
OV_S232="$SCRATCH/overlay/s232"
ALIGN_DIR="$SCRATCH/overlay/align_db"
if [[ "$MAT_MAP" == "{STAGE16_OVERLAY_RUN}/"* ]]; then
    MAT_MAP="$OV_S16/${{MAT_MAP#{STAGE16_OVERLAY_RUN}/}}"
fi
if [[ "$USE_ALIGN_S232" == "1" ]]; then
    python3 - "$ALIGN_DIR/s232_align_PoolFileCatalog.xml" "$ALIGN_DIR" <<'PY'
import os, re, sys
from pathlib import Path
cat_p, adir = Path(sys.argv[1]), sys.argv[2].rstrip("/")
txt = cat_p.read_text(encoding="utf-8")
rewritten = []
def _r(m):
    bn = os.path.basename(m.group(2).split(":", 1)[-1] if "://" not in m.group(2) else m.group(2))
    npfn = f"{{adir}}/{{bn}}"
    rewritten.append(npfn)
    return f"{{m.group(1)}}{{npfn}}{{m.group(3)}}"
new_txt, n_rep = re.subn(r'(<pfn\\b[^>]*\\bname=")([^"]+)(")', _r, txt)
assert n_rep > 0, "Align catalog rewrite replaced 0 PFNs!"
assert "/eos/" not in new_txt, "Residual /eos/ path in rewritten align catalog!"
missing = [p for p in rewritten if not Path(p).is_file()]
assert not missing, f"Missing rewritten align POOL files: {{missing}}"
cat_p.write_text(new_txt, encoding="utf-8")
PY
fi

# Stage 3: Pristine Env C Athena Single-Pass Quad-Reco
(
    set -euo pipefail
    export TMPDIR="$WORK_DIR/tmp"
    {ENV_UNSET_BLOCK}
    set --; set +eu
    export ATLAS_LOCAL_ROOT_BASE=/cvmfs/atlas.cern.ch/repo/ATLASLocalRootBase
    cd "$ENV_DIR"; ENV_RC=0
    source "${{ATLAS_LOCAL_ROOT_BASE}}/user/atlasLocalSetup.sh" --quiet > "$WORK_DIR/env.log" 2>&1 || ENV_RC=$?
    [[ $ENV_RC -eq 0 ]] && {{ source "${{AtlasSetup}}/scripts/asetup.sh" --input="$OV_ASETUP" Athena,24.0.41 >> "$WORK_DIR/env.log" 2>&1 || ENV_RC=$?; }}
    [[ $ENV_RC -eq 0 ]] && {{ source "$OV_T3/setup.sh" >> "$WORK_DIR/env.log" 2>&1 || ENV_RC=$?; }}
    if [[ $ENV_RC -eq 0 ]]; then
        unset WorkDir_SET_UP WorkDir_EXTONLY_SET_UP WorkDir_RELONLY_SET_UP || true
        source "$OV_S16/setup.sh" >> "$WORK_DIR/env.log" 2>&1 || ENV_RC=$?
    fi
    if [[ $ENV_RC -eq 0 ]]; then
        unset S232WorkDir_SET_UP S232WorkDir_EXTONLY_SET_UP S232WorkDir_RELONLY_SET_UP || true
        source "$OV_S232/setup.sh" >> "$WORK_DIR/env.log" 2>&1 || ENV_RC=$?
    fi
    set -eu
    if [[ $ENV_RC -ne 0 ]]; then tail -n 40 "$WORK_DIR/env.log" >&2 || true; exit "$ENV_RC"; fi
    python3 - "$OV_S16" "$OV_S232" "$MAT_MAP" <<'PY'
import importlib.util, os, sys
from pathlib import Path
s16_root = os.path.realpath(sys.argv[1]).rstrip("/")
s232_root = os.path.realpath(sys.argv[2]).rstrip("/")
s16_lib = os.path.realpath(str(Path(sys.argv[1]) / "lib")).rstrip("/")
s232_lib = os.path.realpath(str(Path(sys.argv[2]) / "lib")).rstrip("/")
mat_map = sys.argv[3]
assert "/eos/home-x" not in mat_map and Path(mat_map).is_file(), f"Invalid MAT_MAP: {{mat_map!r}}"
for env_k in ("LD_LIBRARY_PATH", "PYTHONPATH", "DATAPATH", "CALIBPATH", "JOBOPTSEARCHPATH"):
    for p in [x for x in os.environ.get(env_k, "").split(":") if x]:
        assert "LCG_109" not in p and "/eos/home-x" not in p, f"Env C violation in {{env_k}}: {{p!r}}"
ldp = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p]
for lib, root in (
    ("libFaserActsGeometry.so", s16_lib),
    ("libFaserActsGeometryLib.so", s232_lib),
    ("libFaserActsKalmanFilter.so", s232_lib),
    ("libTrkAlgorithms.so", s16_lib),
    ("libS232RichIftDump.so", s232_lib),
):
    first = next((os.path.realpath(str(Path(d) / lib)) for d in ldp if (Path(d) / lib).is_file()), "")
    assert first.startswith(root + "/"), f"Precedence FAILED for {{lib}}: {{first!r}}"
for mod_name, allowed_roots in (
    ("FaserActsKalmanFilter.CKF2Config", (s232_root, s16_root)),
    ("FaserActsKalmanFilter.FaserActsConfigFlags", (s232_root, s16_root)),
    ("FaserActsGeometry.ActsGeometryConfig", (s232_root, s16_root)),
):
    spec = importlib.util.find_spec(mod_name)
    assert spec is not None and spec.origin, f"Python import FAILED for {{mod_name}}"
    orig_real = os.path.realpath(spec.origin)
    assert any(orig_real.startswith(r + "/") for r in allowed_roots), (
        f"Python precedence FAILED for {{mod_name}}: {{orig_real!r}} not under {{allowed_roots}}"
    )
PY
    [[ -n "$EXT260_DP" ]] && export DATAPATH="$EXT260_DP:${{DATAPATH:-}}"
    cd "$WORK_DIR"

    RECO_INPUTS=()
    RECO_MODE="$INPUT_MODE"
    if [[ "$JOB_TYPE" == "mfis_full" || "$JOB_TYPE" == "calonu_nh_full" ]]; then
        rm -f "$WORK_DIR"/PoolFileCatalog.xml*
        python3 - "$SCRATCH/job.json" "$WORK_DIR" "$EXT260_DP" "$WORK_DIR/sim_args.txt" <<'PY'
import json, sys
from pathlib import Path
j = json.loads(Path(sys.argv[1]).read_text())
wdir, ext_dp, out_a = sys.argv[2], sys.argv[3], sys.argv[4]
args = ["--input-mode", j["input_mode"], "--geom", j["geom"],
        "--run", str(j["run"]), "--segment", str(j["segment"]),
        "--short-tag", j["short_tag"], "--nevents", str(j["nevents"])]
if ext_dp:
    args += ["--fieldmap-datapath", ext_dp]
if j["input_mode"] == "mfis_gen":
    st = j["stratum"]
    args += ["--pos-mode", st["pos_mode"], "--zpos", str(st["zpos_mm"]),
             "--ang-mode", st["ang_mode"], "--min-e", str(st["min_e_gev"]), "--max-e", str(st["max_e_gev"])]
    if st["pos_mode"] == "rect":
        args += ["--xrange", str(st["x_min_mm"]), str(st["x_max_mm"]), "--yrange", str(st["y_min_mm"]), str(st["y_max_mm"])]
    else:
        args += ["--xpos", str(st["xpos_mm"]), "--ypos", str(st["ypos_mm"]), "--radius", str(st["r_min_mm"]), str(st["r_max_mm"])]
    if st["ang_mode"] == "box":
        import ROOT
        f = ROOT.TFile.Open(f"{{wdir}}/ang_unit_box.root", "RECREATE")
        h = ROOT.TH2D("h2_unit_box", "unit box", 1, -1.0, 1.0, 1, -1.0, 1.0)
        h.SetBinContent(1, 1, 1.0); h.SetEntries(1); h.Write(); f.Close()
        args += ["--ang-distr", f"{{wdir}}/ang_unit_box.root:h2_unit_box:{{st['half_tx_rad']}}:{{st['half_ty_rad']}}:{{st['tx0_rad']}}:{{st['ty0_rad']}}"]
    else:
        args += ["--angle", str(st["sigma_theta_rad"])]
else:
    args += ["--nh-pid", str(j["nh_pid"]), "--zpos", "-3050.0", "--radius", "0.0", "110.0",
             "--angle", "0.005", "--min-e", "100.0", "--max-e", "3000.0"]
Path(out_a).write_text("\\n".join(args) + "\\n")
PY
        mapfile -t SIM_ARGS < "$WORK_DIR/sim_args.txt"
        python3 "$SCRATCH/s232_athena_quad_reco.py" "${{SIM_ARGS[@]}}" > "$WORK_DIR/sim.log" 2>&1 || {{ tail -n 50 "$WORK_DIR/sim.log" >&2; exit 16; }}
        HITS=$(ls "$WORK_DIR"/*-HITS.root | head -n 1); [[ -s "$HITS" ]]
        rm -f "$WORK_DIR"/PoolFileCatalog.xml*
        "$OV_T3/bin/faser_digi.py" "$HITS" --geom "$GEOM" > "$WORK_DIR/digi.log" 2>&1 || {{ tail -n 50 "$WORK_DIR/digi.log" >&2; exit 17; }}
        rm -f "$HITS" "$WORK_DIR"/PoolFileCatalog.xml*
        RDO=$(ls "$WORK_DIR"/*-RDO.root | head -n 1); [[ -s "$RDO" ]]
        RECO_INPUTS=("$RDO")
        RECO_MODE="mc_rdo"
    elif [[ "$USE_EXPLICIT_COLL" == "1" ]]; then
        RECO_INPUTS=("$FIRST_MATCHED_URL")
    else
        rm -f "$WORK_DIR"/PoolFileCatalog.xml*
        mapfile -t RECO_INPUTS < <(python3 -c 'import json, sys; [print(x) for x in json.load(open(sys.argv[1]))["inputs"]]' "$SCRATCH/job.json")
    fi

    QUAD_ARGS=(
        --input-mode "$RECO_MODE" --geom "$GEOM" --material-map "$MAT_MAP"
        --skip "$SKIP" --nevents "$NEVENTS"
        --out-rich-root "$SCRATCH/s232_rich_ift_raw.root"
        --inputs "${{RECO_INPUTS[@]}}"
    )
    [[ -n "$COND" ]] && QUAD_ARGS+=(--cond "$COND")
    [[ -n "$EXT260_DP" ]] && QUAD_ARGS+=(--fieldmap-datapath "$EXT260_DP")
    if [[ "$USE_ALIGN_S232" == "1" ]]; then
        QUAD_ARGS+=(--align-sqlite "$ALIGN_DIR/s232_tracker_align.db" --align-catalog "$ALIGN_DIR/s232_align_PoolFileCatalog.xml")
    fi
    if [[ "$USE_EXPLICIT_COLL" == "1" ]]; then
        QUAD_ARGS+=(--explicit-collection "$WORK_DIR/s232_targets_coll.root")
        if [[ -f "$SCRATCH/target_events_indexed.json" ]]; then
            QUAD_ARGS+=(--target-events-json "$SCRATCH/target_events_indexed.json")
        elif [[ "$DISABLE_GATE" == "1" ]]; then
            QUAD_ARGS+=(--disable-pre-ckf-gate)
        fi
    elif [[ -f "$SCRATCH/target_events.json" ]]; then
        QUAD_ARGS+=(--target-events-json "$SCRATCH/target_events.json")
    elif [[ "$DISABLE_GATE" == "1" ]]; then
        QUAD_ARGS+=(--disable-pre-ckf-gate)
    fi

    python3 "$SCRATCH/s232_athena_quad_reco.py" "${{QUAD_ARGS[@]}}" > "$WORK_DIR/reco.log" 2>&1 || {{ tail -n 60 "$WORK_DIR/reco.log" >&2; exit 18; }}

    # Mandatory Stage 232 log assertions (fail-closed!)
    grep -Fq "GeometryRotation is: true" "$WORK_DIR/reco.log" || {{ echo "ERROR: missing GeometryRotation is: true" >&2; exit 21; }}
    grep -Fq "material-maps-fasernu04-complete-rotated-rowmajor.json.gz" "$WORK_DIR/reco.log" || {{ echo "ERROR: rotated material map not confirmed in reco.log" >&2; exit 22; }}
    grep -Eq "MergeTrackAlg_4ST.*finalize" "$WORK_DIR/reco.log" || {{ echo "ERROR: MergeTrackAlg_4ST finalize missing" >&2; exit 23; }}
    grep -Eq "MergeTrackAlg_3ST.*finalize" "$WORK_DIR/reco.log" || {{ echo "ERROR: MergeTrackAlg_3ST finalize missing" >&2; exit 24; }}
    grep -Eq "S232RichIftDumpAlg.*finalize" "$WORK_DIR/reco.log" || {{ echo "ERROR: S232RichIftDumpAlg finalize missing" >&2; exit 25; }}
    if [[ "$USE_ALIGN_S232" == "1" ]]; then
        grep -Fq "Reading folder /Tracker/Align from sqlite" "$WORK_DIR/reco.log" || {{ echo "ERROR: /Tracker/Align NOT loaded from sqlite (CVMFS fallback?)" >&2; exit 26; }}
    fi
    if [[ "$USE_EXT260" == "1" ]]; then
        grep -Fq "PathResolver verified ext260 (105x105) field map" "$WORK_DIR/reco.log" || {{ echo "ERROR: ext260 field map not confirmed in reco.log" >&2; exit 28; }}
    fi
    if find "$WORK_DIR" -maxdepth 2 -name "*xAOD*.root" | grep -q .; then
        echo "ERROR: Unexpected xAOD written despite doWritexAOD=False!" >&2; exit 27
    fi
)
rm -rf "$WORK_DIR" "$ENV_DIR" "$SCRATCH/overlay"

T1=$(python3 -c 'import time; print(f"{{time.monotonic():.6f}}")')
WALL_C=$(python3 -c 'import sys; print(f"{{float(sys.argv[2]) - float(sys.argv[1]):.3f}}")' "$T0" "$T1")
times > "$SCRATCH/cpu_times.txt"
CPU_C=$(python3 - "$SCRATCH/cpu_times.txt" <<'PY'
import re, sys
tot = sum(int(a) * 60.0 + float(b) for a, b in re.findall(r"(\\d+)m([\\d.]+)s", open(sys.argv[1]).read()))
print(f"{{tot:.3f}}")
PY
)

# Stage 4: Pristine Env A Compaction + NoRedQBlindingGuard-v3.1 (6-View) RAM Firewall + Atomic Stage-Out
(
    set -euo pipefail
    {ENV_UNSET_BLOCK}
    set --; set +eu; source "{LCG_CPU_VIEW_SETUP}"; set -eu
    OUT_ROOT="$SCRATCH/shard_${{JOB_ID}}.root"
    OUT_JSON="$SCRATCH/${{JOB_ID}}_audit.json"
    COMP_ARGS=(
        --job-id "$JOB_ID"
        --dataset-split "{dataset_split}"
        --in-rich-raw "$SCRATCH/s232_rich_ift_raw.root"
        --out-root "$OUT_ROOT"
        --out-json "$OUT_JSON"
        --run "$RUN" --geom "$GEOM"
        --dataset-id "$DATASET_ID" --file-seq "$FILE_SEQ"
        --sample-kind "$SAMPLE_KIND" --stream-tag "$STREAM_TAG"
        --wall-s "$WALL_C" --cpu-s "$CPU_C"
    )
    [[ "$IS_MC" == "1" ]] && COMP_ARGS+=(--is-mc)
    if [[ -f "$SCRATCH/target_meta.json.gz" ]]; then
        COMP_ARGS+=(--target-meta-json "$SCRATCH/target_meta.json.gz")
    elif [[ -f "$SCRATCH/target_meta.json" ]]; then
        COMP_ARGS+=(--target-meta-json "$SCRATCH/target_meta.json")
    fi
    [[ -d "$SCRATCH/timing_calib" ]] && COMP_ARGS+=(--calib-dir "$SCRATCH/timing_calib")

    python3 "$SCRATCH/s232_worker_compact_microvault.py" "${{COMP_ARGS[@]}}"
    rm -f "$SCRATCH/s232_rich_ift_raw.root"

    python3 - "$OUT_JSON" <<'PY'
import json, sys
a = json.loads(open(sys.argv[1]).read())
assert (
    a.get("status") == "ok"
    and int(a.get("blinding_leaked_data_2526", -1)) == 0
    and int(a.get("data_2526_sr_rows", -1)) == 0
    and a.get("zero_xaods_on_eos") is True
    and a.get("noredq_schema_verified") is True
), f"Worker audit failed: {{a}}"
PY
    # Atomic stage-out: ROOT FIRST, audit JSON SECOND!
    xrdcp --retry 3 --silent --force --posc "$OUT_ROOT" "{eos_url}/shards/shard_${{JOB_ID}}.root"
    xrdcp --retry 3 --silent --force --posc "$OUT_JSON" "{eos_url}/audits/${{JOB_ID}}_audit.json"
)
"""


def write_wave_bundle(
    stage_dir: Path,
    jobs: list[dict[str, Any]],
    *,
    include_indexer: bool = True,
    include_timing_calib: bool = False,
) -> tuple[Path, bool]:
    """Write lean `bundle.tar.gz` (ZERO per-job `meta/` inside bundle!) and per-job `stage_dir/meta/<jid>.json.gz`.

    Each job receives ONLY its own `meta/$(JOB_ID).json.gz` via HTCondor `transfer_input_files`
    (preventing monolithic bundle spool storms!), and fails closed on `--resume` if persisted
    per-job metadata is missing!
    Returns `(bundle_path, has_per_job_meta)`.
    """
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
        for j in jobs:
            jc = dict(j)
            jid = str(jc["job_id"])
            tmeta = jc.pop("target_meta", None)
            tmeta_ord = jc.pop("target_meta_ordered", None)
            m_persist = stage_meta_dir / f"{jid}.json.gz"
            if tmeta_ord:
                has_meta = True
                tmp_gz = stage_meta_dir / f".tmp_{jid}.{os.getpid()}.json.gz"
                try:
                    with gzip.open(tmp_gz, "wt", encoding="utf-8") as gz_fh:
                        json.dump({"run": int(jc.get("run", 0)), "events_ordered": tmeta_ord}, gz_fh, separators=(",", ":"))
                    os.replace(tmp_gz, m_persist)
                finally:
                    if tmp_gz.exists():
                        tmp_gz.unlink()
            elif tmeta:
                has_meta = True
                tmp_gz = stage_meta_dir / f".tmp_{jid}.{os.getpid()}.json.gz"
                try:
                    with gzip.open(tmp_gz, "wt", encoding="utf-8") as gz_fh:
                        json.dump({"run": int(jc.get("run", 0)), "events": tmeta}, gz_fh, separators=(",", ":"))
                    os.replace(tmp_gz, m_persist)
                finally:
                    if tmp_gz.exists():
                        tmp_gz.unlink()
            elif jc.get("target_event_ids") or jc.get("target_entry_indices"):
                if not m_persist.is_file():
                    raise FileNotFoundError(
                        f"FAIL-CLOSED RESUME METADATA CHECK: missing persisted per-job metadata {m_persist} "
                        f"required for uid64 join on job {jid}!"
                    )
                has_meta = True
            slim_jobs.append(jc)

        m_txt = json.dumps(slim_jobs, separators=(",", ":")) + "\n"
        (bsrc / "jobs_manifest.json").write_text(m_txt, encoding="utf-8")
        _write_atomic(stage_dir / "jobs_manifest.json", m_txt)

        members = ["jobs_manifest.json"]
        worker_scripts = ["s232_athena_quad_reco.py", "s232_worker_compact_microvault.py"]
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
                src = TIMING_CALIB_DIR / fn
                if not src.is_file():
                    raise FileNotFoundError(f"Missing required timing calibration JSON: {src}")
                shutil.copy2(src, tcal_dst / fn)
            members.append("timing_calib")

        if include_indexer:
            idx_bin = DEFAULT_BUILD_S231_CPP_DIR / "s231_xaod_target_indexer"
            if not (idx_bin.is_file() and os.access(idx_bin, os.X_OK)):
                raise FileNotFoundError(
                    f"FAIL-CLOSED INDEXER CHECK: missing executable {idx_bin} required for ExplicitROOT!"
                )
            shutil.copy2(idx_bin, bsrc / "s231_xaod_target_indexer")
            os.chmod(bsrc / "s231_xaod_target_indexer", 0o755)
            members.append("s231_xaod_target_indexer")

        with tarfile.open(tmp_b, "w:gz") as tar:
            for fn in members:
                tar.add(bsrc / fn, arcname=fn)
        os.replace(tmp_b, bpath)
    finally:
        shutil.rmtree(bsrc, ignore_errors=True)
        if tmp_b.exists():
            tmp_b.unlink()
    return bpath, has_meta


def submit_striped(
    stage_dir: Path,
    eos_tmp_dir: Path,
    wave: str,
    dataset_split: str,
    jobs: list[dict[str, Any]],
    *,
    schedds: list[str],
    dry_run: bool,
    overlay_tarzst: Path = DEFAULT_OVERLAY_TARZST,
    ext260_root: Path = DEFAULT_EXT260_ROOT,
    submit_job_ids: set[str] | None = None,
    job_flavour: str = "longlunch",
) -> dict[str, Any]:
    if not jobs:
        raise RuntimeError(f"Zero jobs constructed for wave={wave}, split={dataset_split}")
    seen_df: set[tuple[int, int]] = set()
    for j in jobs:
        assert_job_matches_split(j, dataset_split)
        df_key = (int(j.get("dataset_id", 0)), int(j.get("file_seq", 0)))
        if df_key in seen_df:
            raise RuntimeError(f"UID64 COLLISION in wave {wave}: duplicate (dataset_id, file_seq)={df_key}")
        seen_df.add(df_key)

    active_jobs = [j for j in jobs if (submit_job_ids is None or j["job_id"] in submit_job_ids)]
    if not active_jobs:
        return {"wave": wave, "dataset_split": dataset_split, "n_jobs": 0, "status": "nothing_to_submit"}

    # Auto-promote calonu_nh_full (>=1,000 ev/job -> ~6.17 h at 22.2 s/ev) to 'tomorrow' so it never times out on longlunch!
    effective_flavour = str(job_flavour)
    if (
        any(j.get("job_type") == "calonu_nh_full" and int(j.get("nevents", 0)) >= 1000 for j in active_jobs)
        and effective_flavour != "tomorrow"
    ):
        effective_flavour = "tomorrow"

    has_ext260 = any(j.get("use_ext260", False) for j in jobs)
    ext260_url = ""
    if has_ext260:
        fm_dst = eos_tmp_dir / "fieldmap" / "FaserFieldTable_v2_ext260.root"
        if not dry_run:
            if not ext260_root.is_file():
                raise FileNotFoundError(f"Missing ext260 field map: {ext260_root}")
            _copy_atomic(ext260_root, fm_dst)
        ext260_url = to_xrootd_url(str(fm_dst))

    ov_dst = eos_tmp_dir / "overlay" / "env_c_s232_overlay_runtime.tar.zst"
    if not dry_run:
        if not (overlay_tarzst.is_file() and overlay_tarzst.stat().st_size > 0):
            build_env_c_s232_overlay_tarball(overlay_tarzst)
        _copy_atomic(overlay_tarzst, ov_dst)
    overlay_url = to_xrootd_url(str(ov_dst))

    (stage_dir / "logs").mkdir(parents=True, exist_ok=True)
    (eos_tmp_dir / "shards").mkdir(parents=True, exist_ok=True)
    (eos_tmp_dir / "audits").mkdir(parents=True, exist_ok=True)

    need_indexer = any(j.get("input_mode") in ("data_xaod", "mc_rdo") for j in jobs)
    bpath, has_meta = write_wave_bundle(
        stage_dir,
        jobs,
        include_indexer=need_indexer,
        include_timing_calib=(dataset_split != "mc"),
    )
    runner = stage_dir / "run_s232_worker.sh"
    _write_atomic(
        runner,
        render_worker_script(eos_tmp_dir, dataset_split, overlay_url, ext260_url=ext260_url),
        mode=0o755,
    )

    transfer_inputs = f"{bpath}, {stage_dir}/meta/$(JOB_ID).json.gz" if has_meta else str(bpath)

    buckets: dict[str, list[dict[str, Any]]] = {s: [] for s in schedds}
    for idx, j in enumerate(active_jobs):
        buckets[schedds[idx % len(schedds)]].append(j)

    n_events_total = sum(
        len(j.get("target_event_ids") or j.get("target_entry_indices") or [])
        or max(0, int(j.get("nevents", 0)))
        for j in jobs
    )
    info: dict[str, Any] = {
        "wave": wave,
        "dataset_split": dataset_split,
        "n_jobs_total": len(jobs),
        "n_jobs": len(active_jobs),
        "n_events_total": int(n_events_total),
        "job_flavour": effective_flavour,
        "stage_dir": str(stage_dir),
        "eos_tmp_dir": str(eos_tmp_dir),
        "overlay_url": overlay_url,
        "dry_run": dry_run,
        "schedds": {},
    }
    for s_name, s_jobs in buckets.items():
        if not s_jobs:
            continue
        short = s_name.split(".", 1)[0]
        jlist = stage_dir / f"job_ids_{short}.txt"
        _write_atomic(jlist, "\n".join(j["job_id"] for j in s_jobs) + "\n")
        sub_txt = f"""universe = vanilla
initialdir = {stage_dir}
executable = {runner}
arguments = $(JOB_ID)
output = {stage_dir}/logs/$(JOB_ID).out
error = {stage_dir}/logs/$(JOB_ID).err
log = {stage_dir}/logs/condor_{short}.log
should_transfer_files = YES
when_to_transfer_output = ON_EXIT
transfer_input_files = {transfer_inputs}
transfer_output_files = ""
request_cpus = 1
request_memory = 3500
request_disk = 8000000
+JobFlavour = "{effective_flavour}"
requirements = (OpSysAndVer =?= "AlmaLinux9")
MY.SendCredential = True
max_retries = 2
queue JOB_ID from {jlist}
"""
        sub_p = stage_dir / f"submit_{short}.sub"
        _write_atomic(sub_p, sub_txt)
        cmd = build_condor_submit_cmd(sub_p, s_name)
        env = build_condor_submit_env(s_name)
        if dry_run:
            info["schedds"][s_name] = {"n_jobs": len(s_jobs), "sub_file": str(sub_p), "status": "dry_run"}
        else:
            res = subprocess.run(cmd, env=env, cwd=str(stage_dir), capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"condor_submit failed on {s_name}: {res.stderr.strip()}")
            info["schedds"][s_name] = {
                "n_jobs": len(s_jobs),
                "sub_file": str(sub_p),
                "stdout": res.stdout.strip(),
                "condor_q": format_condor_q_hint(s_name),
                "status": "submitted",
            }
    _write_atomic(stage_dir / "submission_receipt.json", json.dumps(info, indent=2) + "\n")
    return info


# ---------------------------------------------------------------------------
# 7. Status, Single-Core ZSTD-9 Merge (with Wafer-Frame Dedup) & Cleanup
# ---------------------------------------------------------------------------

def status_wave(stage_dir: Path, eos_tmp_dir: Path) -> dict[str, Any]:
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
                    and int(a.get("blinding_leaked_data_2526", -1)) == 0
                    and int(a.get("data_2526_sr_rows", -1)) == 0
                    and a.get("zero_xaods_on_eos") is True
                    and a.get("noredq_schema_verified") is True
                )
            except (json.JSONDecodeError, OSError, ValueError, TypeError):
                ok = False
            (done if ok else bad).append(jid)
        else:
            missing.append(jid)
    return {
        "n_total": len(jobs),
        "n_done": len(done),
        "n_missing": len(missing),
        "n_bad": len(bad),
        "missing_ids": missing,
        "bad_ids": bad,
    }


def _deduplicate_wafer_frames_in_place(root_path: Path, *, check_data2526_sr: bool = False) -> tuple[int, int]:
    """Safely deduplicate `s232_wafer_frames` by `(run_iov_id, wafer_hash)` into a fresh temp file.

    Avoids `tf.Delete("s232_wafer_frames;*")` on shared `CloneTree(0)` buffers by writing
    deduplicated `s232_wafer_frames` + fast-copied `s232_rich_ift` (`SetAutoSave(0)`) to a fresh
    ZSTD-9 temp file and atomically replacing `root_path`.
    Also verifies `data_2526_sr_rows == 0` directly on the merged `s232_rich_ift` tree when requested.
    Returns `(n_unique_wafer_frames, data_2526_sr_rows)`.
    """
    import ROOT
    ROOT.ROOT.DisableImplicitMT()

    dedup_tmp = root_path.with_name(f".dedup_{root_path.name}.{os.getpid()}.s232.tmp")
    tf_in = ROOT.TFile.Open(str(root_path), "READ")
    if not tf_in or tf_in.IsZombie():
        raise RuntimeError(f"Cannot open merged ROOT file for wafer-frame dedup: {root_path}")
    n_unique = 0
    n_sr_2526 = 0
    tf_out = None
    try:
        wf_in = tf_in.Get("s232_wafer_frames")
        ev_in = tf_in.Get("s232_rich_ift")
        if not wf_in or not ev_in:
            raise RuntimeError(f"Missing s232_wafer_frames or s232_rich_ift in {root_path}")

        if check_data2526_sr:
            ev_in.SetBranchStatus("*", 0)
            for bn in ("is_mc", "run", "stream_tag", "flags_s232"):
                if ev_in.GetBranch(bn):
                    ev_in.SetBranchStatus(bn, 1)
            ctr_chk = BlindingAuditCountersV31()
            for i in range(int(ev_in.GetEntries())):
                ev_in.GetEntry(i)
                ev_is_mc = (_to_u8(ev_in.is_mc) != 0)
                r = int(ev_in.run)
                fl = int(ev_in.flags_s232)
                stag = _to_u8(ev_in.stream_tag)
                # Hard-fail on ANY MC row, Era-A run <= 17230, stream_tag==1, or v3.1 blinding violation!
                if ev_is_mc or r <= UNBLINDED_MAX_RUN or stag == 1:
                    n_sr_2526 += 1
                    continue
                if not verify_stored_row_safe_v31(False, r, fl, None, ctr_chk):
                    n_sr_2526 += 1
            ev_in.SetBranchStatus("*", 1)
            if n_sr_2526 != 0 or ctr_chk.blinding_leaked_data_2526 != 0:
                raise RuntimeError(
                    f"CRITICAL BLINDING LEAK IN MERGED TREE {root_path}: "
                    f"data_2526_sr_rows={n_sr_2526}, leaked={ctr_chk.blinding_leaked_data_2526} != 0!"
                )

        tf_out = ROOT.TFile.Open(str(dedup_tmp), "RECREATE")
        if not tf_out or tf_out.IsZombie():
            raise RuntimeError(f"Cannot create dedup temp ROOT file: {dedup_tmp}")
        tf_out.SetCompressionAlgorithm(ROOT.RCompressionSetting.EAlgorithm.kZSTD)
        tf_out.SetCompressionLevel(9)

        wf_out = wf_in.CloneTree(0)
        wf_out.SetAutoSave(0)
        seen: set[tuple[int, int]] = set()
        for i in range(int(wf_in.GetEntries())):
            wf_in.GetEntry(i)
            key = (int(wf_in.run_iov_id), int(wf_in.wafer_hash))
            if key in seen:
                continue
            seen.add(key)
            wf_out.Fill()
            n_unique += 1
        wf_out.Write("", ROOT.TObject.kOverwrite)

        ev_out = ev_in.CloneTree(-1, "fast")
        ev_out.SetAutoSave(0)
        ev_out.Write("", ROOT.TObject.kOverwrite)

        tf_out.Close()
        tf_out = None
        tf_in.Close()
        tf_in = None
        os.replace(dedup_tmp, root_path)
    except BaseException:
        if tf_out is not None:
            tf_out.Close()
        if tf_in is not None:
            tf_in.Close()
        if dedup_tmp.exists():
            dedup_tmp.unlink()
        raise
    return n_unique, n_sr_2526


def merge_wave(stage_dir: Path, eos_tmp_dir: Path, eos_vault_dir: Path, wave: str, dataset_split: str) -> dict[str, Any]:
    manifest_p = stage_dir / "jobs_manifest.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Missing jobs_manifest.json in {stage_dir}")
    jobs = json.loads(manifest_p.read_text(encoding="utf-8"))
    seen_df: set[tuple[int, int]] = set()
    for j in jobs:
        assert_job_matches_split(j, dataset_split)
        df_key = (int(j.get("dataset_id", 0)), int(j.get("file_seq", 0)))
        if df_key in seen_df:
            raise RuntimeError(f"UID64 COLLISION in merge_wave {wave}: duplicate (dataset_id, file_seq)={df_key}")
        seen_df.add(df_key)

    stray_xaods = list(eos_tmp_dir.rglob("*-xAOD.root")) if eos_tmp_dir.exists() else []
    if stray_xaods:
        raise RuntimeError(f"ZERO-XAOD VIOLATION: stray xAODs in {eos_tmp_dir}: {stray_xaods[:5]}")

    eos_vault_dir.mkdir(parents=True, exist_ok=True)
    by_group: dict[str, list[Path]] = {}
    missing: list[str] = []
    tot_written = 0
    tot_blocked = 0
    tot_leaked = 0
    tot_sr_2526 = 0

    for j in jobs:
        jid = j["job_id"]
        aud_p = eos_tmp_dir / "audits" / f"{jid}_audit.json"
        shd_p = eos_tmp_dir / "shards" / f"shard_{jid}.root"
        if not aud_p.is_file() or not shd_p.is_file():
            missing.append(jid)
            continue
        if shd_p.stat().st_size <= 0:
            raise RuntimeError(f"Zero-byte shard file detected for {jid}: {shd_p}")
        aud = json.loads(aud_p.read_text(encoding="utf-8"))
        if (
            aud.get("status") != "ok"
            or int(aud.get("blinding_leaked_data_2526", -1)) != 0
            or int(aud.get("data_2526_sr_rows", -1)) != 0
        ):
            raise RuntimeError(f"Audit failure or BLINDING LEAK in shard {jid}: {aud}")
        if aud.get("zero_xaods_on_eos") is not True or aud.get("noredq_schema_verified") is not True:
            raise RuntimeError(f"Safety invariant failed in shard {jid}: {aud}")
        tot_written += int(aud.get("n_written", 0))
        tot_blocked += int(aud.get("n_blocked_data_2526", 0))
        tot_leaked += int(aud.get("blinding_leaked_data_2526", 0))
        tot_sr_2526 += int(aud.get("data_2526_sr_rows", 0))
        by_group.setdefault(str(j["vault_group"]), []).append(shd_p)

    if missing:
        raise RuntimeError(f"Cannot merge {wave}/{dataset_split}: {len(missing)}/{len(jobs)} jobs missing")

    hadd_env = dict(os.environ)
    hadd_env["XRD_PARALLELEVTLOOP"] = "1"
    hadd_env["XRD_SUBSTREAMSPERCHANNEL"] = "1"
    hadd_env["XRD_STREAMTIMEOUT"] = "600"
    hadd_env.pop("XRD_READAHEAD", None)

    merged_outputs: dict[str, dict[str, Any]] = {}
    for vgroup, shard_paths in sorted(by_group.items()):
        out_root = eos_vault_dir / f"{vgroup}.root"
        tmp_root = eos_vault_dir / f".tmp_{vgroup}_{os.getpid()}.s232.tmp"
        list_f = stage_dir / f".tmp_hadd_{vgroup}_{os.getpid()}.txt"
        list_f.write_text("".join(f"{p}\n" for p in sorted(shard_paths)), encoding="utf-8")
        try:
            res = subprocess.run(
                ["hadd", "-f509", "-n", "100", str(tmp_root), f"@{list_f}"],
                env=hadd_env, capture_output=True, text=True,
            )
            if res.returncode != 0:
                raise RuntimeError(f"hadd -f509 failed for {vgroup}: {res.stderr.strip()}")
            n_wf_dedup, tree_sr_2526 = _deduplicate_wafer_frames_in_place(
                tmp_root, check_data2526_sr=(dataset_split == "data2526")
            )
            tot_sr_2526 += tree_sr_2526
            os.replace(tmp_root, out_root)
        except BaseException:
            if tmp_root.exists():
                tmp_root.unlink()
            raise
        finally:
            if list_f.exists():
                list_f.unlink()
        merged_outputs[vgroup] = {
            "path": str(out_root),
            "n_shards": len(shard_paths),
            "n_unique_wafer_frames": n_wf_dedup,
            "data_2526_sr_rows": tree_sr_2526,
            "size_mb": round(out_root.stat().st_size / 1048576.0, 3),
        }

    summary = {
        "status": "merged",
        "schema_version": SCHEMA_VERSION,
        "wave": wave,
        "dataset_split": dataset_split,
        "n_jobs_merged": len(jobs),
        "n_events_written": tot_written,
        "n_blocked_data_2526": tot_blocked,
        "data_2526_sr_rows": tot_sr_2526,
        "blinding_leaked_data_2526": tot_leaked,
        "zero_xaods_on_eos": True,
        "merged_outputs": merged_outputs,
    }
    _write_atomic(stage_dir / "merge_audit.json", json.dumps(summary, indent=2) + "\n")
    return summary


def cleanup_wave(stage_dir: Path, eos_tmp_dir: Path, eos_tmp_root: Path = DEFAULT_EOS_TMP_ROOT) -> dict[str, Any]:
    audit_p = stage_dir / "merge_audit.json"
    if not audit_p.is_file():
        raise RuntimeError(f"Refusing cleanup before merge: missing {audit_p}")
    ma = json.loads(audit_p.read_text(encoding="utf-8"))
    if (
        ma.get("status") != "merged"
        or int(ma.get("blinding_leaked_data_2526", -1)) != 0
        or int(ma.get("data_2526_sr_rows", -1)) != 0
    ):
        raise RuntimeError(f"Refusing cleanup on invalid merge_audit.json: {ma}")
    for vg, info in (ma.get("merged_outputs") or {}).items():
        vp = Path(str(info.get("path", "")))
        if not (vp.is_file() and vp.stat().st_size > 0):
            raise RuntimeError(f"Refusing cleanup: merged output missing for {vg}: {vp}")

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
# 8. CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Stage 232 HTCondor Orchestrator (Schema 23201)")
    ap.add_argument(
        "--wave",
        required=True,
        choices=[
            "wave1_data2224",
            "wave1_data2526",
            "wave1_raw25",
            "wave1b_data2224",
            "wave1b_data2526",
            "wave1b_raw25",
            "wave1_mc_core",
            "wave1_mc_gen",
            "wave1_mc_muongun",
        ],
    )
    ap.add_argument("--dataset-split", required=True, choices=["mc", "data2224", "data2526"])
    ap.add_argument(
        "--action",
        required=True,
        choices=["build_overlay", "plan", "submit", "status", "merge", "cleanup"],
    )
    ap.add_argument("--resume", action="store_true", help="Submit only missing+bad jobs from existing manifest")
    ap.add_argument(
        "--only-job-ids",
        nargs="*",
        default=None,
        help="Optional explicit subset of job_ids to submit (full manifest & metadata written so --resume submits the rest)",
    )
    ap.add_argument(
        "--smoke-first-n",
        type=int,
        default=None,
        help="Optional smoke subset: submit only the first N planned jobs (mutually exclusive with --resume/--only-job-ids)",
    )
    ap.add_argument("--schedds", nargs="*", default=None)
    ap.add_argument("--job-flavour", default="longlunch", choices=["microcentury", "longlunch", "workday", "tomorrow"])
    ap.add_argument("--overlay-tarzst", default=str(DEFAULT_OVERLAY_TARZST))
    ap.add_argument("--ov-s232-run", default=str(DEFAULT_OV_S232_RUN))
    ap.add_argument("--align-db-dir", default=str(DEFAULT_ALIGN_DB_DIR))
    ap.add_argument("--ext260-root", default=str(DEFAULT_EXT260_ROOT))
    ap.add_argument("--s231-vault-dir", default=str(DEFAULT_S231_VAULT_ROOT))
    ap.add_argument("--stage-root", default=str(DEFAULT_STAGE_ROOT))
    ap.add_argument("--eos-tmp-root", default=str(DEFAULT_EOS_TMP_ROOT))
    ap.add_argument("--eos-vault-root", default=str(DEFAULT_EOS_VAULT_ROOT))
    return ap


def _validate_wave_split(wave: str, dataset_split: str) -> None:
    if wave in ("wave1_data2224", "wave1b_data2224") and dataset_split != "data2224":
        print(f"[FATAL BLINDING LOCK] {wave} forbids --dataset-split {dataset_split!r}", file=sys.stderr)
        sys.exit(2)
    if wave in ("wave1_data2526", "wave1_raw25", "wave1b_data2526", "wave1b_raw25") and dataset_split != "data2526":
        print(f"[FATAL BLINDING LOCK] {wave} forbids --dataset-split {dataset_split!r}", file=sys.stderr)
        sys.exit(2)
    if wave.startswith("wave1_mc_") and dataset_split != "mc":
        print(f"[FATAL BLINDING LOCK] {wave} forbids --dataset-split {dataset_split!r}", file=sys.stderr)
        sys.exit(2)


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()
    stage_dir = Path(args.stage_root).expanduser() / args.wave / args.dataset_split
    eos_tmp_dir = Path(args.eos_tmp_root) / args.wave / args.dataset_split
    eos_vault_dir = Path(args.eos_vault_root)

    if args.action == "build_overlay":
        res = build_env_c_s232_overlay_tarball(
            Path(args.overlay_tarzst).expanduser(),
            ov_s232_run=Path(args.ov_s232_run),
            align_db_dir=Path(args.align_db_dir),
            include_align_db=True,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.action == "status":
        print(json.dumps(status_wave(stage_dir, eos_tmp_dir), indent=2))
        return 0
    if args.action == "merge":
        print(json.dumps(merge_wave(stage_dir, eos_tmp_dir, eos_vault_dir, args.wave, args.dataset_split), indent=2))
        return 0
    if args.action == "cleanup":
        print(json.dumps(cleanup_wave(stage_dir, eos_tmp_dir, eos_tmp_root=Path(args.eos_tmp_root)), indent=2))
        return 0

    _validate_wave_split(args.wave, args.dataset_split)

    if sum(bool(x) for x in (args.resume, args.only_job_ids is not None, args.smoke_first_n is not None)) > 1:
        raise ValueError("--resume, --only-job-ids, and --smoke-first-n are mutually exclusive")

    submit_ids: set[str] | None = None
    if args.resume:
        manifest_p = stage_dir / "jobs_manifest.json"
        if not manifest_p.is_file():
            raise FileNotFoundError(f"--resume requires existing {manifest_p}")
        jobs = json.loads(manifest_p.read_text(encoding="utf-8"))
        st = status_wave(stage_dir, eos_tmp_dir)
        submit_ids = set(st["missing_ids"]) | set(st["bad_ids"])
    elif args.wave in ("wave1_data2224", "wave1_data2526", "wave1b_data2224", "wave1b_data2526"):
        jobs = build_data_xaod_jobs(args.dataset_split, Path(args.s231_vault_dir))
    elif args.wave in ("wave1_raw25", "wave1b_raw25"):
        jobs = build_data_raw25_jobs(Path(args.s231_vault_dir))
    elif args.wave in ("wave1_mc_core", "wave1_mc_muongun"):
        jobs = build_mc_rdo_jobs(Path(args.s231_vault_dir), wave=args.wave)
    elif args.wave == "wave1_mc_gen":
        jobs = build_mc_gen_jobs()
    else:
        raise ValueError(args.wave)

    if args.only_job_ids is not None:
        if not args.only_job_ids:
            raise ValueError("--only-job-ids requires at least one job_id")
        valid_ids = {str(j["job_id"]) for j in jobs}
        unknown_ids = sorted(set(args.only_job_ids) - valid_ids)
        if unknown_ids:
            raise ValueError(f"Unknown --only-job-ids not in wave {args.wave}: {unknown_ids}")
        submit_ids = set(args.only_job_ids)
    elif args.smoke_first_n is not None:
        if args.smoke_first_n < 1:
            raise ValueError(f"--smoke-first-n must be >= 1 (got {args.smoke_first_n})")
        submit_ids = {str(j["job_id"]) for j in jobs[: args.smoke_first_n]}

    dry_run = (args.action == "plan")
    schedds = (
        query_healthy_tier1_schedds(args.schedds, live_check=(not dry_run))
        if (args.schedds or not dry_run)
        else list(HEALTHY_TIER1_SCHEDDS)
    )
    res = submit_striped(
        stage_dir, eos_tmp_dir, args.wave, args.dataset_split, jobs,
        schedds=schedds,
        dry_run=dry_run,
        overlay_tarzst=Path(args.overlay_tarzst).expanduser(),
        ext260_root=Path(args.ext260_root).expanduser(),
        submit_job_ids=submit_ids,
        job_flavour=str(args.job_flavour),
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
