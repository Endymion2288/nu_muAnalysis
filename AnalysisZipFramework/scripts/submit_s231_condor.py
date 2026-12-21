#!/usr/bin/env python3
"""
submit_s231_condor.py — Stage 231 Master HTCondor Wave Launcher, Multi-Schedd Striper,
Status/Resume Inspector, Single-Core ZSTD-9 Merger (`hadd -f509`), and Post-Merge Cleaner.

Waves (`--wave`):
  - wave0          : Mandatory Canary & Parity Gate (verified GRL runs from run3_timing_manifest.json:
                     2 GENIE + 1 FLUKA + 1 ext260 MFIS + 1 CaloNu NH; 2022/23/24 xAOD + 2024 locator;
                     blinded 2026 xAOD + 2 2025/p0014 runs via rec + raw_gated + raw_ungated!)
  - wave1a         : Core Unbiased Signal & Alt-G4 MC (nom10 + hs100_w1 + down_w1 + altg4 + flux_chk)
  - wave1b         : Core Bkg MC + Targeted 120k lf>0 ext260 MFIS + 40k CaloNu NH Gun
  - wave1c_loc     : C++ s231_data_unbiased_locator over 2022-2026 PHYS (TAP==16 + W7 + v1_acc_b5 + D1/D2)
  - wave1c_retrack : Grouped event-list single-pass xaod_retrack resolving PHYS -> rec/*-xAOD.root
  - wave1c_raw25   : Direct raw/2025/p0013 cluster-gated single-pass CR pilot (20 manifest-verified runs)
  - wave2          : Optional high-stat extension (remaining 100 ab^-1 Signal/Down + 15 SIM-only GENIE FSI tunes)

Actions (`--action`):
  - build_ext260 : Build FaserFieldTable_v2_ext260.root via Stage 230's verified builder (Env A, 1-core)
  - plan         : Dry-run job plan + bundle generation (no condor_submit)
  - submit       : Live Tier-1 schedd duty check (<0.65) + round-robin striped condor_submit
  - status       : Report completed/missing shards, audits, and blinding counters
  - merge        : Verify 100% audits/locator summaries (blinding_leaked_data_2526==0), merge ROOT via
                   strict 1-core `hadd -f509` & merge/deduplicate locator TSVs/JSONs into EOS vault
  - cleanup      : Verified post-merge removal of `ntuples/stage231_tmp/<wave>/<split>/` + `bundle.tar.gz`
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

# ---------------------------------------------------------------------------
# 1. Locked Constants, Paths, Schedd Policy & Blinding Locks
# ---------------------------------------------------------------------------

SCHEMA_VERSION = 23101
DEFAULT_STAGE_ROOT = DEFAULT_CONDOR_ROOT / "stage231_study"
DEFAULT_EOS_TMP_ROOT = REPO_DIR / "ntuples" / "stage231_tmp"
DEFAULT_EOS_VAULT_ROOT = REPO_DIR / "ntuples" / "s231_noredq_43st_vault_v1"
DEFAULT_BUILD_CPP_DIR = REPO_DIR / "build_s231"
DEFAULT_CACHE_DIR = Path("/tmp/xcheng_s231_cache")
DEFAULT_EXT260_ROOT = DEFAULT_CACHE_DIR / "MagneticFieldMaps" / "FaserFieldTable_v2_ext260.root"
DEFAULT_OVERLAY_TARZST = DEFAULT_CACHE_DIR / "env_c_overlay_runtime.tar.zst"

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
CVMFS_FIELDMAP_V2 = (
    "/cvmfs/faser.cern.ch/repo/sw/software/22.0/faser/offline/ReleaseData/v20/"
    "MagneticFieldMaps/FaserFieldTable_v2.root"
)
TIMING_CALIB_DIR = REPO_DIR / "AnalysisZipFramework" / "config" / "timing_calib"
MANIFEST_RUN3_JSON = TIMING_CALIB_DIR / "run3_timing_manifest.json"
FILE_CONFIG_RUN3_YAML = REPO_DIR / "AnalysisZipFramework" / "config" / "file_config_run3.yaml"

ENV_UNSET_BLOCK = (
    "unset LD_LIBRARY_PATH PYTHONPATH PYTHONHOME CMAKE_PREFIX_PATH ATLAS_LOCAL_ROOT_BASE AtlasSetup "
    "WorkDir_DIR Calypso_DIR Athena_DIR CALIBPATH DATAPATH Calypso_SET_UP Calypso_EXTONLY_SET_UP "
    "Calypso_RELONLY_SET_UP WorkDir_SET_UP WorkDir_EXTONLY_SET_UP WorkDir_RELONLY_SET_UP "
    "FASER_ACTS_MATERIAL_MAP FASER_ACTS_UNROTATED_MATERIAL_MAP JOBOPTSEARCHPATH ROOT_INCLUDE_PATH "
    "XMLPATH ROOTSYS || true"
)

# Strictly ONLY the 8 healthy Tier-1 schedds (arch_plan_stage231.md §2.1 & §5)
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
        "bigbird08.cern.ch",
        "bigbird13.cern.ch",
        "bigbird14.cern.ch",
        "bigbird17.cern.ch",
        "bigbird18.cern.ch",
        "bigbird20.cern.ch",
        "bigbird21.cern.ch",
        "bigbird23.cern.ch",
        "bigbird24.cern.ch",
        "bigbird25.cern.ch",
        "bigbird27.cern.ch",
        "bigbird101.cern.ch",
        "bigbird103.cern.ch",
    }
)
MAX_SCHEDD_DUTY = 0.65

UNBLINDED_MAX_RUN = 17230
EXCLUDED_RUN_8248 = 8248
# CVMFS DBRelease/current/sqlite200/ALLP200.db /WAVE/DAQ/Range has an IOV gap on [18760, 19635)
# causing RawWaveformDecoderTool range_map.at(channel) to throw on data_raw25 runs < 19635.
RAW25_MIN_WAVE_RANGE_RUN = 19635
CALONU_RUN_MIN = 15821
CALONU_RUN_MAX = 16924

FORBIDDEN_DATA_TOKENS: tuple[str, ...] = (
    "/phys/", "/data22", "/data23", "/data24", "/data25", "/data26",
    "physics_main", "/2022/", "/2023/", "/2024/", "/2025/", "/2026/",
    "faser-physics", "/raw/202", "/rec/202",
)

# Sample kind IDs (Schema 23101 §3.2 Block 1)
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

# Strictly disjoint 16-bit dataset_id namespace allocation (0..65535):
#   GENIE W1 (200078..200215) -> 1000 + (dsid - 200000)  [1078..1215]
#   GENIE W2 (HS/Down/FSI)    -> 2000 + (dsid - 200000)  [2078..2315]
#   FLUKA (210010..210025)    -> 3000 + (dsid - 210000)  [3010..3025]
#   NH/MuonGun (100047..131)  -> 4000 + (dsid - 100000)  [4047..4131]
#   Custom MFIS / CaloNu NH   -> 5002 (MC04), 5003 (CaloNu), 5010 (CaloNuNH), 5902/5910 (Wave0)
#   Data (22-24 / 25-26 / raw)-> 6000..6999

# Support-focused lf_ext260 > 0 3D-Yoke MFIS proposal (85% horizontal E in [25,90] GeV + 15% Owen-Zhou defensive)
S231_MFIS_STRATA_SPEC: tuple[dict[str, Any], ...] = (
    {
        "stratum_id": 0, "name": "S0_HL_25_55", "units": 4, "e_band": 0, "zpos_mm": -3200.0,
        "pos_mode": "rect", "ang_mode": "box",
        "x_min_mm": -240.0, "x_max_mm": -130.0, "y_min_mm": -170.0, "y_max_mm": 130.0,
        "tx0_rad": 0.032, "ty0_rad": 0.004, "half_tx_rad": 0.028, "half_ty_rad": 0.040,
        "min_e_gev": 25.0, "max_e_gev": 55.0,
    },
    {
        "stratum_id": 1, "name": "S1_HR_25_55", "units": 4, "e_band": 0, "zpos_mm": -3200.0,
        "pos_mode": "rect", "ang_mode": "box",
        "x_min_mm": 150.0, "x_max_mm": 260.0, "y_min_mm": -170.0, "y_max_mm": 130.0,
        "tx0_rad": -0.036, "ty0_rad": 0.004, "half_tx_rad": 0.028, "half_ty_rad": 0.040,
        "min_e_gev": 25.0, "max_e_gev": 55.0,
    },
    {
        "stratum_id": 2, "name": "S2_HL_55_90", "units": 4, "e_band": 1, "zpos_mm": -3200.0,
        "pos_mode": "rect", "ang_mode": "box",
        "x_min_mm": -240.0, "x_max_mm": -130.0, "y_min_mm": -170.0, "y_max_mm": 130.0,
        "tx0_rad": 0.032, "ty0_rad": 0.004, "half_tx_rad": 0.028, "half_ty_rad": 0.040,
        "min_e_gev": 55.0, "max_e_gev": 90.0,
    },
    {
        "stratum_id": 3, "name": "S3_HR_55_90", "units": 5, "e_band": 1, "zpos_mm": -3200.0,
        "pos_mode": "rect", "ang_mode": "box",
        "x_min_mm": 150.0, "x_max_mm": 260.0, "y_min_mm": -170.0, "y_max_mm": 130.0,
        "tx0_rad": -0.036, "ty0_rad": 0.004, "half_tx_rad": 0.028, "half_ty_rad": 0.040,
        "min_e_gev": 55.0, "max_e_gev": 90.0,
    },
    {
        "stratum_id": 4, "name": "S4_DEF_OWENZHOU", "units": 3, "e_band": 2, "zpos_mm": -3200.0,
        "pos_mode": "annulus", "ang_mode": "iso_gauss",
        "xpos_mm": 10.0, "ypos_mm": -21.0, "r_min_mm": 125.0, "r_max_mm": 260.0,
        "sigma_theta_rad": 0.045, "min_e_gev": 25.0, "max_e_gev": 2000.0,
    },
)

CALONU_NH_SPECIES_SPEC: tuple[tuple[str, int, int], ...] = (
    ("ks", 310, 20),
    ("kl", 130, 20),
    ("n", 2112, 20),
    ("nbar", -2112, 20),
    ("lam", 3122, 10),
    ("lambar", -3122, 10),
)


# ---------------------------------------------------------------------------
# 2. XRootD Helper, Strict Cross-Run Blinding Locks & Tier-1 Schedd Striping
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
    tmp = path.with_name(f".tmp_{path.name}_{os.getpid()}")
    try:
        tmp.write_text(text, encoding="utf-8")
        if mode is not None:
            tmp.chmod(mode)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _extract_runs_from_paths(paths: list[str]) -> list[int]:
    out: list[int] = []
    for p in paths:
        m = re.search(r"Faser-Physics-(\d{6})-", str(p))
        if m:
            out.append(int(m.group(1)))
    return out


def assert_job_matches_split(job: dict[str, Any], dataset_split: str) -> None:
    """Fail-closed cross-run separation lock validating run, runs[], and input-path run numbers (exit 2!)."""
    is_mc = bool(job.get("is_mc", False))
    run_main = int(job.get("run", 0))
    runs_set: set[int] = set()
    if run_main != 0:
        runs_set.add(run_main)
    for r in job.get("runs", []) or []:
        runs_set.add(int(r))
    inp_paths = [str(x) for x in (job.get("inputs", []) or [])]
    for r_in in _extract_runs_from_paths(inp_paths):
        runs_set.add(r_in)

    if dataset_split == "mc":
        if not is_mc:
            print(f"[FATAL BLINDING LOCK] Non-MC job {job.get('job_id')!r} in --dataset-split mc!", file=sys.stderr)
            sys.exit(2)
        for k, v in job.items():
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
                    f"[FATAL BLINDING LOCK] Unblinded Era-A run {r} forbidden in --dataset-split data2526 "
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
    """Return ONLY verified healthy Tier-1 schedds, ALWAYS enforcing blacklist & live duty < 0.65."""
    req_set: list[str] | None = None
    if requested_schedds is not None:
        req_set = []
        seen: set[str] = set()
        for s in requested_schedds:
            fqdn = s.strip().lower()
            if "." not in fqdn:
                fqdn = f"{fqdn}.cern.ch"
            if fqdn in BLACKLISTED_SCHEDDS or fqdn not in HEALTHY_TIER1_SCHEDDS:
                raise RuntimeError(
                    f"FAIL-CLOSED SCHEDD CHECK: {fqdn!r} is blacklisted or outside Tier-1 pool "
                    f"{HEALTHY_TIER1_SCHEDDS}"
                )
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
                raise RuntimeError(f"FAIL-CLOSED SCHEDD CHECK: requested schedd {name!r} not in live condor_status")
            continue
        idle, running, duty = info
        if idle < 0.0 or running < 0.0 or not (0.0 <= duty < max_duty):
            if req_set is not None:
                raise RuntimeError(
                    f"FAIL-CLOSED SCHEDD CHECK: requested schedd {name!r} has duty={duty:.3f} >= {max_duty:.2f}"
                )
            continue
        ranked.append((idle + 0.25 * running, duty, name))

    if not ranked:
        raise RuntimeError(
            f"FAIL-CLOSED SCHEDD CHECK: zero healthy Tier-1 schedds (duty < {max_duty:.2f}) among {pool}"
        )
    ranked.sort()
    return [name for _, _, name in ranked]


def finalize_mfis_strata() -> tuple[list[dict[str, Any]], str]:
    tot = sum(int(s["units"]) for s in S231_MFIS_STRATA_SPEC)
    strata = []
    for raw in S231_MFIS_STRATA_SPEC:
        s = dict(raw)
        s["alpha"] = float(s["units"]) / float(tot)
        strata.append(s)
    shash = hashlib.sha256(json.dumps(strata, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
    return strata, shash


# ---------------------------------------------------------------------------
# 3. Sample Discovery, PHYS -> xAOD Resolution & Wave Job Plan Builders
# ---------------------------------------------------------------------------

def _stratified_sample(paths: list[str], target: int) -> list[str]:
    paths = sorted(paths)
    if target <= 0 or len(paths) <= target:
        return paths
    idxs = [int(round(i * (len(paths) - 1) / float(target - 1))) for i in range(target)] if target > 1 else [0]
    seen: set[int] = set()
    out: list[str] = []
    for ix in idxs:
        while ix in seen and ix + 1 < len(paths):
            ix += 1
        seen.add(ix)
        out.append(paths[ix])
    return out


def _find_rdo_files(base_dir: str, dsid: int, subtags: tuple[str, ...], *, require_nonempty: bool = False) -> list[str]:
    for tag in subtags:
        p = sorted(glob.glob(f"{base_dir}/{dsid}/rdo/{tag}/*.root"))
        if p:
            return p
    if require_nonempty:
        raise FileNotFoundError(f"Expected non-empty RDOs for DSID {dsid} under {base_dir}/{dsid}/rdo/{subtags}")
    return []


def _geom_cond_mat_for_data_run(run: int, mat_map_2022: str = ROTATED_MATERIAL_MAP) -> tuple[str, str, str]:
    """Map real-data run -> (geom, cond_tag, rotated_material_map) aligned with faser_reco.py & S230."""
    if run < 10000:
        return "TI12Data03", "OFLCOND-FASER-04", mat_map_2022
    if run < 14000:
        return "TI12Data04", "OFLCOND-FASER-06", ROTATED_MATERIAL_MAP
    if CALONU_RUN_MIN <= run <= CALONU_RUN_MAX:
        return "TI12DataCaloNu", "OFLCOND-FASER-CALONU", ROTATED_MATERIAL_MAP
    if run <= UNBLINDED_MAX_RUN:
        return "TI12Data04", "OFLCOND-FASER-06", ROTATED_MATERIAL_MAP
    return "TI12Data05", "OFLCOND-FASER-06", ROTATED_MATERIAL_MAP


def resolve_phys_to_xaods(
    run: int,
    phys_or_xaod_path: str,
    manifest_runs: dict[str, Any],
    *,
    rec_dir_cache: dict[str, dict[int, str]] | None = None,
    skipped_corrupt_out: list[str] | None = None,
) -> tuple[list[str], str]:
    """Resolve a locator TSV PHYS path (or xAOD path) -> exact EOS rec/*-xAOD.root list.

    Uses a per-run `os.listdir(rec_dir)` index cache when `rec_dir_cache` is supplied, reducing
    ~250k EOS FUSE directory scans to ~500. Returns `(xaod_paths, status)` where status in
    `{"ok", "skipped_2025_no_xaod"}`. If `skipped_corrupt_out` is provided, appends any
    `KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS` basenames skipped within `[seg_lo, seg_hi]` so
    callers can flag `allow_partial_slice=True`. Fails closed (`FileNotFoundError`) if expected
    2022-24 / p0014 / 2026 xAOD files are missing!
    """
    local_p = _strip_xrootd_prefix(phys_or_xaod_path.strip())
    if local_p.endswith("-xAOD.root"):
        if not os.path.isfile(local_p):
            raise FileNotFoundError(f"Explicit xAOD file missing on EOS: {local_p}")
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
        raise FileNotFoundError(f"Missing expected EOS rec/ directory for run {run}: {rec_dir}")

    m = re.search(rf"Faser-Physics-{run:06d}-(\d{{5}})(?:-(\d{{5}}))?-", Path(local_p).name)
    if not m:
        raise RuntimeError(f"Cannot parse segment range from PHYS path {local_p!r} for run {run}")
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
        raise FileNotFoundError(
            f"Zero xAOD files matched segments {seg_lo:05d}..{seg_hi:05d} in {rec_dir} for {local_p!r}"
        )
    return found, "ok"


# Verified broken/offline official EOS rec/ xAODs (skip explicitly with audit log rather than crashing whole chunk):
#   - Faser-Physics-022311-00082-p0015-xAOD.root: truncated 207 MB file on EOS missing CollectionTree
#   - Faser-Physics-015024-00309-r0022-xAOD.root: EOS FST offline ([3014] Network is unreachable)
KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS: frozenset[str] = frozenset(
    {
        "Faser-Physics-022311-00082-p0015-xAOD.root",
        "Faser-Physics-015024-00309-r0022-xAOD.root",
    }
)


def _pack_mc_rdo_jobs(
    prefix: str,
    dsid: int,
    files: list[str],
    *,
    files_per_job: int,
    geom: str,
    sample_kind: int,
    dataset_id: int,
    vault_group: str,
    use_genie_w: bool = False,
    use_fluka_w: bool = False,
    disable_pre_ckf_gate: bool = False,
    nevents: int = -1,
) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for fseq, start in enumerate(range(0, len(files), max(1, files_per_job))):
        chunk = files[start:start + max(1, files_per_job)]
        jobs.append(
            {
                "job_id": f"{prefix}_{dsid}_j{fseq:03d}",
                "job_type": "athena_dual",
                "input_mode": "mc_rdo",
                "vault_group": vault_group,
                "is_mc": True,
                "run": int(dsid),
                "geom": geom,
                "cond": "",
                "material_map": ROTATED_MATERIAL_MAP,
                "dataset_id": int(dataset_id),
                "file_seq": int(fseq),
                "sample_kind": int(sample_kind),
                "stream_tag": 0,
                "sample_weight": 1.0,
                "inputs": [to_xrootd_url(p) for p in chunk],
                "nevents": int(nevents),
                "skip": 0,
                "use_genie_weights": bool(use_genie_w),
                "use_fluka_weights": bool(use_fluka_w),
                "disable_pre_ckf_gate": bool(disable_pre_ckf_gate),
                "mfis_stratum_id": -1,
                "use_ext260": False,
            }
        )
    return jobs


def build_wave0_jobs(dataset_split: str, *, mat_map_2022: str = ROTATED_MATERIAL_MAP) -> list[dict[str, Any]]:
    """Wave 0 Mandatory Canary & Parity Gate using verified GRL runs from run3_timing_manifest.json."""
    jobs: list[dict[str, Any]] = []
    manifest = json.loads(MANIFEST_RUN3_JSON.read_text(encoding="utf-8"))
    runs_meta = manifest["runs"]

    if dataset_split == "mc":
        f_82 = _find_rdo_files("/eos/experiment/fasernu-data0/faser/sim/mc24/genie", 200082, ("s0014",), require_nonempty=True)[:1]
        f_139 = _find_rdo_files("/eos/experiment/fasernu-data0/faser/sim/mc24/genie", 200139, ("s0015", "s0015b"), require_nonempty=True)[:1]
        f_fl = _find_rdo_files("/eos/experiment/faser/data0/sim/mc24/fluka", 210012, ("s0013",), require_nonempty=True)[:1]
        jobs.extend(_pack_mc_rdo_jobs("w0_genie", 200082, f_82, files_per_job=1, geom="TI12MC04",
                                      sample_kind=SAMPLE_KIND_GENIE_NOM, dataset_id=1082, vault_group="w0_mc", use_genie_w=True, nevents=2000))
        jobs.extend(_pack_mc_rdo_jobs("w0_genie", 200139, f_139, files_per_job=1, geom="TI12MCCaloNu",
                                      sample_kind=SAMPLE_KIND_GENIE_NOM, dataset_id=1139, vault_group="w0_mc", use_genie_w=True, nevents=2000))
        jobs.extend(_pack_mc_rdo_jobs("w0_fluka", 210012, f_fl, files_per_job=1, geom="TI12MC04",
                                      sample_kind=SAMPLE_KIND_FLUKA, dataset_id=3012, vault_group="w0_mc", use_fluka_w=True, nevents=25000))
        strata, _ = finalize_mfis_strata()
        st0 = strata[0]
        jobs.append(
            {
                "job_id": "w0_mfis_mc04_s0",
                "job_type": "mfis_full",
                "input_mode": "mfis_gen",
                "vault_group": "w0_mc_mfis",
                "is_mc": True,
                "run": 294902,
                "segment": 0,
                "short_tag": "S231M4C",
                "geom": "TI12MC04",
                "cond": "",
                "material_map": ROTATED_MATERIAL_MAP,
                "dataset_id": 5902,
                "file_seq": 0,
                "sample_kind": SAMPLE_KIND_MFIS,
                "stream_tag": 0,
                "sample_weight": 1.0,
                "nevents": 200,
                "mfis_stratum_id": int(st0["stratum_id"]),
                "stratum": st0,
                "use_ext260": True,
            }
        )
        jobs.append(
            {
                "job_id": "w0_calonu_nh_ks",
                "job_type": "calonu_nh_full",
                "input_mode": "calonu_nh_gen",
                "vault_group": "w0_mc_nh",
                "is_mc": True,
                "run": 294910,
                "segment": 0,
                "short_tag": "S231NHC",
                "geom": "TI12MCCaloNu",
                "cond": "",
                "material_map": ROTATED_MATERIAL_MAP,
                "dataset_id": 5910,
                "file_seq": 0,
                "sample_kind": SAMPLE_KIND_CALONU_NH,
                "stream_tag": 0,
                "sample_weight": 1.0,
                "nevents": 200,
                "nh_pid": 310,
                "mfis_stratum_id": -1,
                "use_ext260": False,
            }
        )

    elif dataset_split == "data2224":
        # Pick strictly verified GRL runs from run3_timing_manifest.json (zero blind */* glob!)
        year_specs = (
            (2022, "/eos/experiment/faser/rec/2022/r0021", 6022),
            (2023, "/eos/experiment/faser/rec/2023/r0021", 6023),
            (2024, "/eos/experiment/faser/rec/2024/r0022", 6024),
        )
        picked_24_run = 0
        for yr, rec_base, dsid in year_specs:
            cands = sorted(
                int(r) for r, info in runs_meta.items()
                if int(info.get("year", 0)) == yr
                and bool(info.get("timing_valid", False))
                and not bool(info.get("dead_vetonu_hv", False))
                and int(r) != EXCLUDED_RUN_8248
                and int(r) <= UNBLINDED_MAX_RUN
            )
            chosen_fp = ""
            chosen_r = 0
            for r in cands:
                xfs = sorted(glob.glob(f"{rec_base}/{r:06d}/Faser-Physics-{r:06d}-*-xAOD.root"))
                if xfs:
                    chosen_fp, chosen_r = xfs[len(xfs) // 2], r
                    break
            if not chosen_fp:
                raise FileNotFoundError(f"Wave 0 GRL xAOD canary not found for year {yr} under {rec_base}")
            if yr == 2024:
                picked_24_run = chosen_r
            geom, cond, mmap = _geom_cond_mat_for_data_run(chosen_r, mat_map_2022)
            jobs.append(
                {
                    "job_id": f"w0_xaod_{yr}_{chosen_r}",
                    "job_type": "athena_dual",
                    "input_mode": "data_xaod",
                    "vault_group": "w0_data2224",
                    "is_mc": False,
                    "run": chosen_r,
                    "geom": geom,
                    "cond": cond,
                    "material_map": mmap,
                    "dataset_id": dsid,
                    "file_seq": 0,
                    "sample_kind": SAMPLE_KIND_DATA,
                    "stream_tag": 2,
                    "sample_weight": 1.0,
                    "inputs": [to_xrootd_url(chosen_fp)],
                    "nevents": 500,
                    "skip": 0,
                    "disable_pre_ckf_gate": False,
                    "mfis_stratum_id": -1,
                    "use_ext260": False,
                }
            )
        p24 = sorted(glob.glob(f"/eos/experiment/faser/phys/2024_unfilt/r0022-r0023/{picked_24_run:06d}/*-PHYS.root"))
        if not p24:
            raise FileNotFoundError(f"Wave 0 2024_unfilt PHYS canary not found for GRL run {picked_24_run}")
        p24_mid = p24[len(p24) // 2]
        jobs.append(
            {
                "job_id": f"w0_loc_2024_{picked_24_run}",
                "job_type": "cpp_locator",
                "vault_group": "w0_loc_data2224",
                "is_mc": False,
                "run": picked_24_run,
                "runs": [picked_24_run],
                "inputs": [to_xrootd_url(p24_mid)],
                "max_events": 20000,
            }
        )

    elif dataset_split == "data2526":
        # 1 verified GRL 2026 xAOD canary (mid-run stable-beams segment; asserting 0 SR rows written!)
        cands_26 = sorted(
            int(r) for r, info in runs_meta.items()
            if int(info.get("year", 0)) == 2026
            and bool(info.get("timing_valid", False))
            and not bool(info.get("dead_vetonu_hv", False))
            and int(r) > UNBLINDED_MAX_RUN
        )
        chosen_26_fp, chosen_26_r = "", 0
        for r in cands_26:
            xfs = sorted(glob.glob(f"/eos/experiment/faser/rec/2026/p0015/{r:06d}/Faser-Physics-{r:06d}-*-xAOD.root"))
            if xfs:
                chosen_26_fp, chosen_26_r = xfs[len(xfs) // 2], r
                break
        if not chosen_26_fp:
            raise FileNotFoundError("Wave 0 verified GRL 2026 xAOD canary not found")
        jobs.append(
            {
                "job_id": f"w0_blind26_{chosen_26_r}",
                "job_type": "athena_dual",
                "input_mode": "data_xaod",
                "vault_group": "w0_blind26",
                "is_mc": False,
                "run": chosen_26_r,
                "geom": "TI12Data05",
                "cond": "OFLCOND-FASER-06",
                "material_map": ROTATED_MATERIAL_MAP,
                "dataset_id": 6026,
                "file_seq": 0,
                "sample_kind": SAMPLE_KIND_DATA,
                "stream_tag": 2,
                "sample_weight": 1.0,
                "inputs": [to_xrootd_url(chosen_26_fp)],
                "nevents": 1000,
                "skip": 0,
                "disable_pre_ckf_gate": False,
                "mfis_stratum_id": -1,
                "use_ext260": False,
            }
        )
        # 2 verified GRL 2025/p0014 runs (>=19635 w/ full /WAVE/DAQ/Range IOVs, mid-run stable-beams segments!)
        # via matched rec + raw_gated + raw_ungated (exact 0.000% gate loss & bit-exact parity!)
        cands_25 = sorted(
            int(r) for r, info in runs_meta.items()
            if str(info.get("reco_tag", "")) == "2025/p0014"
            and bool(info.get("timing_valid", False))
            and not bool(info.get("dead_vetonu_hv", False))
            and int(r) >= RAW25_MIN_WAVE_RANGE_RUN
        )
        n_paired = 0
        for rnum in cands_25:
            xfs = sorted(glob.glob(f"/eos/experiment/faser/rec/2025/p0014/{rnum:06d}/Faser-Physics-{rnum:06d}-*-xAOD.root"))
            if not xfs:
                continue
            mid_idx = len(xfs) // 2
            xf = ""
            seg = ""
            raw_cand = ""
            for off in range(len(xfs)):
                cand_idx = (mid_idx + off) % len(xfs)
                cand_xf = xfs[cand_idx]
                mseg = re.search(rf"Faser-Physics-{rnum:06d}-(\d{{5}})-", Path(cand_xf).name)
                if not mseg:
                    continue
                cand_seg = mseg.group(1)
                cand_raw = f"/eos/experiment/faser/raw/2025/{rnum:06d}/Faser-Physics-{rnum:06d}-{cand_seg}.raw"
                if os.path.isfile(cand_raw):
                    xf, seg, raw_cand = cand_xf, cand_seg, cand_raw
                    break
            if not raw_cand:
                continue
            for sub_i, (tag, mode, vg, inp_p, dis_g, stg) in enumerate((
                ("rec", "data_xaod", "w0_p25_rec", xf, False, 2),
                ("raw_gated", "data_raw25", "w0_p25_raw_gated", raw_cand, False, 3),
                ("raw_ungated", "data_raw25", "w0_p25_raw_ungated", raw_cand, True, 3),
            )):
                jobs.append(
                    {
                        "job_id": f"w0_p25_{tag}_{rnum}_{seg}",
                        "job_type": "athena_dual",
                        "input_mode": mode,
                        "vault_group": vg,
                        "is_mc": False,
                        "run": rnum,
                        "geom": "TI12Data05",
                        "cond": "OFLCOND-FASER-06",
                        "material_map": ROTATED_MATERIAL_MAP,
                        "dataset_id": 6025,
                        "file_seq": 3 * n_paired + sub_i,
                        "sample_kind": SAMPLE_KIND_DATA,
                        "stream_tag": stg,
                        "sample_weight": 1.0,
                        "inputs": [to_xrootd_url(inp_p)],
                        "nevents": 1000,
                        "skip": 0,
                        "disable_pre_ckf_gate": dis_g,
                        "mfis_stratum_id": -1,
                        "use_ext260": False,
                    }
                )
            n_paired += 1
            if n_paired >= 2:
                break
        if n_paired < 2:
            raise FileNotFoundError(f"Expected 2 verified GRL 2025/p0014 rec+raw pairs, found {n_paired}")

    for j in jobs:
        assert_job_matches_split(j, dataset_split)
    return jobs


def build_wave1a_jobs() -> list[dict[str, Any]]:
    """Wave 1A Core Unbiased Signal & Alt-G4 MC (arch_plan §2.1 manifest)."""
    jobs: list[dict[str, Any]] = []
    gbase = "/eos/experiment/fasernu-data0/faser/sim/mc24/genie"

    nom_specs = (
        ((200082, 200083, 200089), "TI12MC04", ("s0014",)),
        ((200093, 200094, 200100), "TI12MC04", ("s0014",)),
        ((200139, 200140, 200146), "TI12MCCaloNu", ("s0015", "s0015b")),
    )
    for dsids, geom, tags in nom_specs:
        for dsid in dsids:
            files = _find_rdo_files(gbase, dsid, tags, require_nonempty=True)
            jobs.extend(_pack_mc_rdo_jobs("nom10", dsid, files, files_per_job=3, geom=geom,
                                          sample_kind=SAMPLE_KIND_GENIE_NOM, dataset_id=1000 + (dsid - 200000),
                                          vault_group="s231_mc_nom10", use_genie_w=True))

    for grp_tag, dsids in (("hs2223", range(200131, 200137)), ("hs24nc", range(200184, 200190))):
        per_ds = max(1, 250 // 6)
        for dsid in dsids:
            files = _stratified_sample(_find_rdo_files(gbase, dsid, ("s0014",), require_nonempty=True), per_ds)
            jobs.extend(_pack_mc_rdo_jobs(grp_tag, dsid, files, files_per_job=3, geom="TI12MC04",
                                          sample_kind=SAMPLE_KIND_GENIE_HS100, dataset_id=1000 + (dsid - 200000),
                                          vault_group="s231_mc_hs100", use_genie_w=True))

    down_dsids = list(range(200190, 200213)) + [200078, 200079]
    per_down = max(1, 600 // len(down_dsids))
    for dsid in down_dsids:
        files = _stratified_sample(_find_rdo_files(gbase, dsid, ("s0014", "s0015"), require_nonempty=True), per_down)
        geom = "TI12MC04"  # 200079/s0015 magnet-region RDO/xAOD lack CaloNuWaveforms (TI12MC04)
        jobs.extend(_pack_mc_rdo_jobs("down", dsid, files, files_per_job=5, geom=geom,
                                      sample_kind=SAMPLE_KIND_GENIE_DOWN, dataset_id=1000 + (dsid - 200000),
                                      vault_group="s231_mc_down", use_genie_w=True))

    altg4_groups = (
        (range(200104, 200116), "TI12MC04", ("master_dev", "s0014")),
        (range(200160, 200172), "TI12MC04", ("master_dev", "s0014")),
        (range(200172, 200184), "TI12MCCaloNu", ("s0015b", "master_dev", "s0015")),
    )
    for dsids, geom, tags in altg4_groups:
        for dsid in dsids:
            all_f = _find_rdo_files(gbase, dsid, tags, require_nonempty=True)
            n_pick = max(1, int(round(len(all_f) / 3.0)))
            files = _stratified_sample(all_f, n_pick)
            jobs.extend(_pack_mc_rdo_jobs("altg4", dsid, files, files_per_job=3, geom=geom,
                                          sample_kind=SAMPLE_KIND_GENIE_ALTG4, dataset_id=1000 + (dsid - 200000),
                                          vault_group="s231_mc_altg4", use_genie_w=True))

    flux_specs = (
        ((200080, 200081, 200084, 200085, 200086, 200087, 200088, 200090), "TI12MC04", ("s0014",)),
        ((200091, 200092, 200095, 200096, 200097, 200098, 200099, 200101), "TI12MC04", ("s0014",)),
        ((200137, 200138, 200141, 200142, 200143, 200144, 200145, 200147), "TI12MCCaloNu", ("s0015", "s0015b")),
    )
    for dsids, geom, tags in flux_specs:
        for dsid in dsids:
            files = _find_rdo_files(gbase, dsid, tags, require_nonempty=True)[:1]
            jobs.extend(_pack_mc_rdo_jobs("fluxchk", dsid, files, files_per_job=1, geom=geom,
                                          sample_kind=SAMPLE_KIND_GENIE_FLUXCHK, dataset_id=1000 + (dsid - 200000),
                                          vault_group="s231_mc_flux_chk", use_genie_w=True))

    for j in jobs:
        assert_job_matches_split(j, "mc")
    return jobs


def build_wave1b_jobs() -> list[dict[str, Any]]:
    """Wave 1B Core Bkg MC (FLUKA + NH/Muon Guns + 120k lf>0 ext260 MFIS + 40k CaloNu NH Gun)."""
    jobs: list[dict[str, Any]] = []

    fluka_dsids = (210012, 210013, 210016, 210017, 210019, 210021, 210022, 210023, 210024, 210025)
    for dsid in fluka_dsids:
        files = _stratified_sample(_find_rdo_files("/eos/experiment/faser/data0/sim/mc24/fluka", dsid, ("s0013",), require_nonempty=True), 20)
        jobs.extend(_pack_mc_rdo_jobs("fluka", dsid, files, files_per_job=2, geom="TI12MC04",
                                      sample_kind=SAMPLE_KIND_FLUKA, dataset_id=3000 + (dsid - 210000),
                                      vault_group="s231_mc_fluka", use_fluka_w=True))

    for dsid in range(100090, 100102):
        files = _find_rdo_files("/eos/experiment/fasernu-data0/faser/sim/mc22/particle_gun", dsid, ("s0010", "s0013"), require_nonempty=True)
        jobs.extend(_pack_mc_rdo_jobs("nhgun", dsid, files, files_per_job=5, geom="TI12MC04",
                                      sample_kind=SAMPLE_KIND_NH, dataset_id=4000 + (dsid - 100000),
                                      vault_group="s231_mc_nh"))
    for dsid in (100130, 100131):
        files = _find_rdo_files("/eos/experiment/faser/sim/mc24/particle_gun", dsid, ("s0013",), require_nonempty=True)
        jobs.extend(_pack_mc_rdo_jobs("nhgun", dsid, files, files_per_job=5, geom="TI12MC04",
                                      sample_kind=SAMPLE_KIND_NH, dataset_id=4000 + (dsid - 100000),
                                      vault_group="s231_mc_nh"))
    for dsid, geom, tags, fpj in (
        (100047, "TI12MC04", ("s0013",), 1),  # 250k ev/RDO (5x 100049/50) -> 1 file/job = 250k ev/job
        (100048, "TI12MC04", ("s0013",), 1),
        (100049, "TI12MCCaloNu", ("s0015", "s0013"), 5),  # 50k ev/RDO -> 5 files/job = 250k ev/job
        (100050, "TI12MCCaloNu", ("s0015", "s0013"), 5),
    ):
        files = _find_rdo_files("/eos/experiment/faser/sim/mc24/particle_gun", dsid, tags, require_nonempty=True)
        jobs.extend(_pack_mc_rdo_jobs("mugun", dsid, files, files_per_job=fpj, geom=geom,
                                      sample_kind=SAMPLE_KIND_MUONGUN, dataset_id=4000 + (dsid - 100000),
                                      vault_group="s231_mc_muongun"))

    strata, _ = finalize_mfis_strata()
    for glbl, tag, run_id, geom, mult, dsid in (
        ("mc04", "S231M4", 294002, "TI12MC04", 2, 5002),
        ("calonu", "S231CN", 294003, "TI12MCCaloNu", 1, 5003),
    ):
        seg = 0
        for st in strata:
            for _ in range(int(st["units"]) * mult):
                jobs.append(
                    {
                        "job_id": f"mfis_{glbl}_s{int(st['stratum_id'])}_seg{seg:03d}",
                        "job_type": "mfis_full",
                        "input_mode": "mfis_gen",
                        "vault_group": "s231_mc_mfis",
                        "is_mc": True,
                        "run": run_id,
                        "segment": seg,
                        "short_tag": tag,
                        "geom": geom,
                        "cond": "",
                        "material_map": ROTATED_MATERIAL_MAP,
                        "dataset_id": dsid,
                        "file_seq": seg,
                        "sample_kind": SAMPLE_KIND_MFIS,
                        "stream_tag": 0,
                        "sample_weight": 1.0,
                        "nevents": 2000,
                        "mfis_stratum_id": int(st["stratum_id"]),
                        "stratum": st,
                        "use_ext260": True,
                    }
                )
                seg += 1

    seg_nh = 0
    for sp_lbl, pid, nj in CALONU_NH_SPECIES_SPEC:
        for _ in range(nj):
            jobs.append(
                {
                    "job_id": f"calonu_nh_{sp_lbl}_seg{seg_nh:03d}",
                    "job_type": "calonu_nh_full",
                    "input_mode": "calonu_nh_gen",
                    "vault_group": "s231_mc_calonu_nh",
                    "is_mc": True,
                    "run": 294010,
                    "segment": seg_nh,
                    "short_tag": "S231NH",
                    "geom": "TI12MCCaloNu",
                    "cond": "",
                    "material_map": ROTATED_MATERIAL_MAP,
                    "dataset_id": 5010,
                    "file_seq": seg_nh,
                    "sample_kind": SAMPLE_KIND_CALONU_NH,
                    "stream_tag": 0,
                    "sample_weight": 1.0,
                    "nevents": 400,
                    "nh_pid": pid,
                    "mfis_stratum_id": -1,
                    "use_ext260": False,
                }
            )
            seg_nh += 1

    for j in jobs:
        assert_job_matches_split(j, "mc")
    return jobs


def build_wave1c_loc_jobs(dataset_split: str, files_per_job: int = 60) -> list[dict[str, Any]]:
    """Wave 1C-1: C++ s231_data_unbiased_locator over unfiltered PHYS (fail-closed exit 2 on mc!)."""
    if dataset_split not in ("data2224", "data2526"):
        print(f"[FATAL BLINDING LOCK] wave1c_loc forbids --dataset-split {dataset_split!r}", file=sys.stderr)
        sys.exit(2)
    manifest = json.loads(MANIFEST_RUN3_JSON.read_text(encoding="utf-8"))
    runs_meta = manifest["runs"]

    run_files: dict[int, list[str]] = {}
    cur_run = -1
    in_data = False
    for raw_line in FILE_CONFIG_RUN3_YAML.read_text(encoding="utf-8").splitlines():
        s = raw_line.strip()
        if not s or s.startswith("#"):
            continue
        m_run = re.fullmatch(r"(\d+):", s)
        if m_run:
            cur_run = int(m_run.group(1))
            in_data = False
            continue
        if s.startswith("data_paths:"):
            in_data = True
            continue
        if s.startswith("waveform_paths:") or s.endswith(":"):
            in_data = False
            continue
        if in_data and cur_run > 0 and s.startswith("- "):
            fp = s[2:].strip().strip('"').strip("'")
            run_files.setdefault(cur_run, []).append(fp)

    selected_pairs: list[tuple[int, str]] = []
    for r_str in sorted(runs_meta.keys(), key=int):
        r = int(r_str)
        if r == EXCLUDED_RUN_8248:
            continue
        if dataset_split == "data2224" and r > UNBLINDED_MAX_RUN:
            continue
        if dataset_split == "data2526" and r <= UNBLINDED_MAX_RUN:
            continue
        for fp in run_files.get(r, []):
            selected_pairs.append((r, fp))

    jobs: list[dict[str, Any]] = []
    for jidx, start in enumerate(range(0, len(selected_pairs), max(1, files_per_job))):
        chunk = selected_pairs[start:start + max(1, files_per_job)]
        rset = sorted({r for r, _ in chunk})
        jobs.append(
            {
                "job_id": f"loc_{dataset_split}_j{jidx:03d}",
                "job_type": "cpp_locator",
                "vault_group": f"s231_loc_{dataset_split}",
                "is_mc": False,
                "run": rset[0],
                "runs": rset,
                "inputs": [fp for _, fp in chunk],
                "max_events": -1,
            }
        )
    for j in jobs:
        assert_job_matches_split(j, dataset_split)
    return jobs


def build_wave1c_retrack_jobs(
    dataset_split: str,
    locator_tsv_glob: str,
    events_per_job: int = 1200,
    max_xaods_per_job: int = 100,
    *,
    mat_map_2022: str = ROTATED_MATERIAL_MAP,
) -> list[dict[str, Any]]:
    """Wave 1C-2: Grouped event-list single-pass xaod_retrack resolving PHYS -> exact EOS rec/*-xAOD.root!"""
    if dataset_split not in ("data2224", "data2526"):
        print(f"[FATAL BLINDING LOCK] wave1c_retrack forbids --dataset-split {dataset_split!r}", file=sys.stderr)
        sys.exit(2)
    tsvs = sorted(glob.glob(locator_tsv_glob))
    if not tsvs:
        raise FileNotFoundError(f"No locator TSV manifests matched: {locator_tsv_glob}")

    manifest_runs = json.loads(MANIFEST_RUN3_JSON.read_text(encoding="utf-8"))["runs"]
    resolved_cache: dict[tuple[int, str], tuple[list[str], str]] = {}
    resolved_corrupt: dict[tuple[int, str], list[str]] = {}
    rec_dir_cache: dict[str, dict[int, str]] = {}
    by_phys_group: dict[tuple[int, str], dict[int, int]] = {}
    skipped_2025_no_xaod = 0

    for tsv_path in tsvs:
        with open(tsv_path, "r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for row in reader:
                r = int(row["run"])
                # Fail-closed exit(2) on ANY out-of-split row in locator TSV!
                if dataset_split == "data2224" and (r <= 0 or r > UNBLINDED_MAX_RUN or r == EXCLUDED_RUN_8248):
                    print(f"[FATAL BLINDING LOCK] Out-of-split run={r} in {tsv_path} for data2224!", file=sys.stderr)
                    sys.exit(2)
                if dataset_split == "data2526" and r <= UNBLINDED_MAX_RUN:
                    print(f"[FATAL BLINDING LOCK] Out-of-split run={r} in {tsv_path} for data2526!", file=sys.stderr)
                    sys.exit(2)
                ev_id = int(row["event_id"])
                st_tag = int(row.get("stream_tag", 2))
                src_fp = str(row["file_path"]).strip()
                ckey = (r, src_fp)
                if ckey not in resolved_cache:
                    skipped_bad: list[str] = []
                    resolved_cache[ckey] = resolve_phys_to_xaods(
                        r, src_fp, manifest_runs, rec_dir_cache=rec_dir_cache, skipped_corrupt_out=skipped_bad
                    )
                    if skipped_bad:
                        resolved_corrupt[ckey] = skipped_bad
                xaods, status = resolved_cache[ckey]
                if status == "skipped_2025_no_xaod":
                    skipped_2025_no_xaod += 1
                    continue
                ev_map = by_phys_group.setdefault(ckey, {})
                # Preserve stream_tag=1 (D1_UnbCand) if event appears in both D1 and D2 on 2022-24
                if ev_id not in ev_map or st_tag == 1:
                    ev_map[ev_id] = st_tag

    if skipped_2025_no_xaod > 0:
        print(
            f"[s231] wave1c_retrack ({dataset_split}): skipped {skipped_2025_no_xaod} events on "
            "2025/p0013 (or non-xAOD 2025) runs lacking EOS rec/ xAODs (covered by wave1c_raw25).",
            file=sys.stderr,
        )

    jobs: list[dict[str, Any]] = []
    cur_run = -1
    cur_xaods: set[str] = set()
    cur_ev_map: dict[int, int] = {}
    cur_partial_slice = False

    def _flush() -> None:
        if not cur_xaods or not cur_ev_map:
            return
        geom, cond, mmap = _geom_cond_mat_for_data_run(cur_run, mat_map_2022)
        fseq = len(jobs)
        dsid = 6200 if dataset_split == "data2224" else 6500
        job_rec: dict[str, Any] = {
            "job_id": f"retrack_{dataset_split}_r{cur_run}_j{fseq:04d}",
            "job_type": "athena_dual",
            "input_mode": "data_xaod",
            "vault_group": "s231_data_2224" if dataset_split == "data2224" else "s231_data_2526_cr",
            "is_mc": False,
            "run": cur_run,
            "geom": geom,
            "cond": cond,
            "material_map": mmap,
            "dataset_id": dsid,
            "file_seq": fseq,
            "sample_kind": SAMPLE_KIND_DATA,
            "stream_tag": 2,
            "sample_weight": 1.0,
            "inputs": [to_xrootd_url(p) for p in sorted(cur_xaods)],
            "target_event_ids": sorted(cur_ev_map.keys()),
            "target_stream_tags": {str(k): int(v) for k, v in sorted(cur_ev_map.items())},
            "nevents": -1,
            "skip": 0,
            "disable_pre_ckf_gate": False,
            "mfis_stratum_id": -1,
            "use_ext260": False,
        }
        if cur_partial_slice:
            job_rec["allow_partial_slice"] = True
        jobs.append(job_rec)

    for (r, src_fp), ev_map in sorted(by_phys_group.items()):
        xaods, _ = resolved_cache[(r, src_fp)]
        xaods_set = set(xaods)
        if cur_xaods and (
            r != cur_run
            or len(cur_ev_map) + len(ev_map) > events_per_job
            or len(cur_xaods | xaods_set) > max_xaods_per_job
        ):
            _flush()
            cur_xaods, cur_ev_map, cur_partial_slice = set(), {}, False
        cur_run = r
        cur_xaods.update(xaods_set)
        if resolved_corrupt.get((r, src_fp)):
            cur_partial_slice = True
        for ev_id, st in ev_map.items():
            if ev_id not in cur_ev_map or st == 1:
                cur_ev_map[ev_id] = st
    _flush()

    for j in jobs:
        assert_job_matches_split(j, dataset_split)
    return jobs


def build_wave1c_raw25_jobs(n_files: int = 20) -> list[dict[str, Any]]:
    """Wave 1C-3: Direct raw/2025/p0013 cluster-gated CR pilot strictly from manifest-verified p0013 runs."""
    runs_meta = json.loads(MANIFEST_RUN3_JSON.read_text(encoding="utf-8"))["runs"]
    p13_runs = sorted(
        int(r) for r, info in runs_meta.items()
        if str(info.get("reco_tag", "")) == "2025/p0013"
        and bool(info.get("timing_valid", False))
        and not bool(info.get("dead_vetonu_hv", False))
        and int(r) >= RAW25_MIN_WAVE_RANGE_RUN
    )
    chosen_runs = _stratified_sample([f"{r:06d}" for r in p13_runs], n_files)
    jobs: list[dict[str, Any]] = []
    for fseq, rstr in enumerate(chosen_runs):
        rnum = int(rstr)
        rfiles = sorted(glob.glob(f"/eos/experiment/faser/raw/2025/{rstr}/Faser-Physics-{rstr}-*.raw"))
        if not rfiles:
            continue
        fp = rfiles[len(rfiles) // 2]
        m = re.search(rf"Faser-Physics-{rstr}-(\d{{5}})\.raw", Path(fp).name)
        if not m:
            raise RuntimeError(f"Cannot parse segment from raw file {fp!r}")
        seg = m.group(1)
        jobs.append(
            {
                "job_id": f"raw25_{rnum}_{seg}",
                "job_type": "athena_dual",
                "input_mode": "data_raw25",
                "vault_group": "s231_data_raw25_cr",
                "is_mc": False,
                "run": rnum,
                "geom": "TI12Data05",
                "cond": "OFLCOND-FASER-06",
                "material_map": ROTATED_MATERIAL_MAP,
                "dataset_id": 6513,
                "file_seq": fseq,
                "sample_kind": SAMPLE_KIND_DATA,
                "stream_tag": 3,
                "sample_weight": 1.0,
                "inputs": [to_xrootd_url(fp)],
                "nevents": -1,
                "skip": 0,
                "disable_pre_ckf_gate": False,
                "mfis_stratum_id": -1,
                "use_ext260": False,
            }
        )
    if not jobs:
        raise FileNotFoundError("Zero verified raw/2025/p0013 files found for wave1c_raw25")
    for j in jobs:
        assert_job_matches_split(j, "data2526")
    return jobs


def build_wave2_jobs() -> list[dict[str, Any]]:
    """Wave 2 Optional High-Stat Extension: remaining 100 ab^-1 Signal/Down + 15 SIM-only GENIE FSI tunes."""
    jobs: list[dict[str, Any]] = []
    gbase = "/eos/experiment/fasernu-data0/faser/sim/mc24/genie"

    for grp_tag, dsids in (("hs2223_w2", range(200131, 200137)), ("hs24nc_w2", range(200184, 200190))):
        per_w1 = max(1, 250 // 6)
        for dsid in dsids:
            all_f = _find_rdo_files(gbase, dsid, ("s0014",), require_nonempty=True)
            w1_set = set(_stratified_sample(all_f, per_w1))
            rem = [f for f in all_f if f not in w1_set]
            jobs.extend(_pack_mc_rdo_jobs(grp_tag, dsid, rem, files_per_job=4, geom="TI12MC04",
                                          sample_kind=SAMPLE_KIND_GENIE_HS100, dataset_id=2000 + (dsid - 200000),
                                          vault_group="s231_mc_hs100_w2", use_genie_w=True))

    down_dsids = list(range(200190, 200213)) + [200078, 200079]
    per_down_w1 = max(1, 600 // len(down_dsids))
    for dsid in down_dsids:
        all_f = _find_rdo_files(gbase, dsid, ("s0014", "s0015"), require_nonempty=True)
        w1_set = set(_stratified_sample(all_f, per_down_w1))
        rem = [f for f in all_f if f not in w1_set]
        geom = "TI12MC04"  # 200079/s0015 magnet-region RDO/xAOD lack CaloNuWaveforms (TI12MC04)
        jobs.extend(_pack_mc_rdo_jobs("down_w2", dsid, rem, files_per_job=6, geom=geom,
                                      sample_kind=SAMPLE_KIND_GENIE_DOWN, dataset_id=2000 + (dsid - 200000),
                                      vault_group="s231_mc_down_w2", use_genie_w=True))

    # 15 SIM-only GENIE FSI / QGSP_BERT tunes (200213-215, 200300-311: HITS -> digi -> dual 4r16+3r16 reco)
    fsi_dsids = list(range(200213, 200216)) + list(range(200300, 200312))
    for dsid in fsi_dsids:
        hits_files = sorted(glob.glob(f"{gbase}/{dsid}/sim/master_dev/*.root"))
        if not hits_files:
            raise FileNotFoundError(
                f"Zero SIM-only HITS files found for GENIE FSI DSID {dsid} under {gbase}/{dsid}/sim/master_dev/"
            )
        for fseq, start in enumerate(range(0, len(hits_files), 2)):
            chunk = hits_files[start:start + 2]
            jobs.append(
                {
                    "job_id": f"fsi_{dsid}_j{fseq:03d}",
                    "job_type": "sim_digi_reco",
                    "input_mode": "mc_rdo",
                    "vault_group": "s231_mc_fsi_w2",
                    "is_mc": True,
                    "run": dsid,
                    "geom": "TI12MC04",
                    "cond": "",
                    "material_map": ROTATED_MATERIAL_MAP,
                    "dataset_id": 2000 + (dsid - 200000),
                    "file_seq": fseq,
                    "sample_kind": SAMPLE_KIND_GENIE_ALTG4,
                    "stream_tag": 0,
                    "sample_weight": 1.0,
                    "inputs": [to_xrootd_url(p) for p in chunk],
                    "nevents": -1,
                    "skip": 0,
                    "use_genie_weights": True,
                    "use_fluka_weights": False,
                    "disable_pre_ckf_gate": False,
                    "mfis_stratum_id": -1,
                    "use_ext260": False,
                }
            )

    for j in jobs:
        assert_job_matches_split(j, "mc")
    return jobs


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# 4. Design C Overlay Builder, Worker Script Generator & Bundle Builder
# ---------------------------------------------------------------------------

def build_env_c_overlay_tarball(dst_path: Path) -> dict[str, Any]:
    """Build stripped ~78.5 MiB Env C runtime overlay tar.zst (Design C: retains src/ & include/, excludes *.dbg)."""
    t0 = time.monotonic()
    t3_root = Path(TIER3_CALYPSO_RUN)
    s16_root = Path(STAGE16_OVERLAY_RUN)
    asetup_p = Path(ASETUP_FASER)
    for req_p in (t3_root, s16_root, asetup_p):
        if not req_p.exists():
            raise FileNotFoundError(f"Missing required Env C overlay source: {req_p}")

    dst_path = dst_path.expanduser().resolve()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = dst_path.with_name(f".tmp_{dst_path.stem}.{os.getpid()}.tar")
    tmp_zst = dst_path.with_name(f".tmp_{dst_path.name}.{os.getpid()}")

    n_files = 0
    n_symlinks = 0
    n_skipped_dbg = 0

    def _add_tree(tar: tarfile.TarFile, src_root: Path, arc_prefix: str) -> None:
        nonlocal n_files, n_symlinks, n_skipped_dbg
        root_ti = tar.gettarinfo(str(src_root), arcname=arc_prefix)
        tar.addfile(root_ti)
        for dirpath, dirnames, filenames in os.walk(str(src_root), followlinks=False):
            # Prune build object directories in place; RETAIN src/ and include/ (mandatory for Cling JIT!)
            dirnames[:] = sorted(d for d in dirnames if d != "objects-RelWithDebInfo")
            rel_dir = os.path.relpath(dirpath, str(src_root))
            base_arc = arc_prefix if rel_dir == "." else f"{arc_prefix}/{rel_dir}"

            for dname in list(dirnames):
                full_d = os.path.join(dirpath, dname)
                arc_d = f"{base_arc}/{dname}"
                if os.path.islink(full_d):
                    tgt = os.readlink(full_d)
                    res_arc = os.path.normpath(os.path.join(os.path.dirname(arc_d), tgt))
                    if (
                        tgt.startswith("/")
                        or "/eos/" in tgt
                        or res_arc == ".."
                        or res_arc.startswith("../")
                        or os.path.isabs(res_arc)
                    ):
                        raise RuntimeError(f"Forbidden absolute/EOS/escaping symlink in overlay: {full_d} -> {tgt}")
                    ti = tar.gettarinfo(full_d, arcname=arc_d)
                    tar.addfile(ti)
                    n_symlinks += 1
                    dirnames.remove(dname)
                else:
                    ti = tar.gettarinfo(full_d, arcname=arc_d)
                    tar.addfile(ti)

            for fname in sorted(filenames):
                if fname.endswith(".dbg"):
                    n_skipped_dbg += 1
                    continue
                full_f = os.path.join(dirpath, fname)
                arc_f = f"{base_arc}/{fname}"
                if os.path.islink(full_f):
                    tgt = os.readlink(full_f)
                    res_arc = os.path.normpath(os.path.join(os.path.dirname(arc_f), tgt))
                    if (
                        tgt.startswith("/")
                        or "/eos/" in tgt
                        or res_arc == ".."
                        or res_arc.startswith("../")
                        or os.path.isabs(res_arc)
                    ):
                        raise RuntimeError(f"Forbidden absolute/EOS/escaping symlink in overlay: {full_f} -> {tgt}")
                    ti = tar.gettarinfo(full_f, arcname=arc_f)
                    tar.addfile(ti)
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
            if os.path.islink(str(asetup_p)):
                raise RuntimeError(
                    f"Forbidden symlink for root asetup.faser in overlay: {asetup_p} -> {os.readlink(str(asetup_p))}"
                )
            tar.add(str(asetup_p), arcname="asetup.faser", recursive=False)
            n_files += 1

        # Strict 1-core zstd compression (AGENTS.md local 1-core rule)
        res = subprocess.run(
            ["zstd", "-T1", "-3", "-q", "-f", str(tmp_tar), "-o", str(tmp_zst)],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"zstd compression failed for overlay tarball: {res.stderr.strip()}")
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
        "wall_s": round(time.monotonic() - t0, 2),
    }


def _render_overlay_verify_snippet(*, require_zero_eos_home: bool = False) -> str:
    req_flag = "1" if require_zero_eos_home else "0"
    return f"""python3 - "$OV_T3" "$OV_S16" "{req_flag}" <<'PY'
import os, sys
from pathlib import Path
ov_run = sys.argv[2].rstrip("/")
req_zero_eos = (sys.argv[3] == "1")
ov_lib = os.path.realpath(str(Path(ov_run) / "lib")).rstrip("/")
ldp = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p]
pyp = [p for p in os.environ.get("PYTHONPATH", "").split(":") if p]
datp = [p for p in os.environ.get("DATAPATH", "").split(":") if p]
for p in ldp + pyp:
    assert "LCG_109" not in p, f"[s231] Env C contamination: {{p!r}}"
if req_zero_eos:
    for p in ldp + pyp + datp:
        assert "/eos/home-x" not in p, f"[s231] Design C violation — /eos/home-x still in Env C path: {{p!r}}"
for lib in ("libFaserActsGeometry.so", "libFaserActsGeometryLib.so",
            "libFaserActsKalmanFilter.so", "libNtupleDumper.so", "libTrkAlgorithms.so"):
    first = next((os.path.realpath(str(Path(d) / lib)) for d in ldp if (Path(d) / lib).is_file()), "")
    assert first.startswith(ov_lib + "/"), f"[s231] Stage 16B .so precedence FAILED for {{lib}}: {{first!r}}"
print("[s231] Verified all 5 Stage 16B .so libs resolve FIRST under", ov_lib, "(zero_eos_home=", req_zero_eos, ")")
PY"""


def render_worker_script(
    eos_tmp_dir: Path,
    dataset_split: str,
    ext260_url: str = "",
    *,
    bundle_name: str = "bundle.tar.gz",
    overlay_url: str = "",
    use_xaod_indexer: bool = False,
) -> str:
    eos_url = to_xrootd_url(str(eos_tmp_dir)).rstrip("/")
    use_local_ov = bool(overlay_url)
    use_idx_flag = "1" if use_xaod_indexer else "0"
    ov_stage_block = ""
    if use_local_ov:
        ov_stage_block = f"""# Design C: Stage stripped ~78.5 MiB Env C runtime overlay into $SCRATCH/overlay (0 /eos/home-x FUSE hits!)
xrdcp --retry 5 --silent --force "{overlay_url}" "$SCRATCH/env_c_overlay_runtime.tar.zst"
[[ -s "$SCRATCH/env_c_overlay_runtime.tar.zst" ]] || {{ echo "ERROR: overlay tar.zst stage-in failed" >&2; exit 14; }}
mkdir -p "$SCRATCH/overlay"
tar --zstd -xf "$SCRATCH/env_c_overlay_runtime.tar.zst" -C "$SCRATCH/overlay"
rm -f "$SCRATCH/env_c_overlay_runtime.tar.zst"
OV_ASETUP="$SCRATCH/overlay/asetup.faser"
OV_T3="$SCRATCH/overlay/t3"
OV_S16="$SCRATCH/overlay/s16"
if [[ "$MAT_MAP" == "{STAGE16_OVERLAY_RUN}/"* ]]; then
    MAT_MAP="$OV_S16/${{MAT_MAP#{STAGE16_OVERLAY_RUN}/}}"
fi
[[ -f "$MAT_MAP" ]] || {{ echo "ERROR: remapped local material map missing: $MAT_MAP" >&2; exit 14; }}
"""
    else:
        ov_stage_block = f"""OV_ASETUP="{ASETUP_FASER}"
OV_T3="{TIER3_CALYPSO_RUN}"
OV_S16="{STAGE16_OVERLAY_RUN}"
"""
    return f"""#!/usr/bin/env bash
set -euo pipefail
JOB_ID="$1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CCACHE_DISABLE=1
export XrdSecPROTOCOL=krb5,unix XRD_PARALLELEVTLOOP=1 XRD_SUBSTREAMSPERCHANNEL=1 XRD_STREAMTIMEOUT=600
unset XRD_READAHEAD

SCRATCH=$(mktemp -d "${{_CONDOR_SCRATCH_DIR:-/tmp}}/s231_${{JOB_ID}}.XXXXXX")
trap 'cd / 2>/dev/null || true; rm -rf "$SCRATCH"' EXIT
tar -xzf "{bundle_name}" -C "$SCRATCH" && cd "$SCRATCH"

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
for r in j.get("runs", []) or []:
    runs_chk.add(int(r))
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
Path(sys.argv[3]).write_text(json.dumps(j, indent=2) + "\\n")
if j.get("target_event_ids"):
    Path("target_events.json").write_text(
        json.dumps({{"event_ids": j["target_event_ids"], "stream_tags": j.get("target_stream_tags", {{}})}}) + "\\n"
    )
lines = [
    f"JOB_TYPE={{shlex.quote(str(j['job_type']))}}",
    f"INPUT_MODE={{shlex.quote(str(j.get('input_mode', '')))}}",
    f"GEOM={{shlex.quote(str(j.get('geom', 'TI12MC04')))}}",
    f"COND={{shlex.quote(str(j.get('cond', '')))}}",
    f"MAT_MAP={{shlex.quote(str(j.get('material_map', {ROTATED_MATERIAL_MAP!r})))}}",
    f"IS_MC={{1 if is_mc else 0}}",
    f"IS_SUBSHARD={{1 if j.get('is_subshard', False) else 0}}",
    f"ALLOW_PARTIAL_SLICE={{1 if (j.get('is_subshard', False) or j.get('allow_partial_slice', False)) else 0}}",
    f"RUN={{int(j.get('run', 0))}}",
    f"DATASET_ID={{int(j.get('dataset_id', 0))}}",
    f"FILE_SEQ={{int(j.get('file_seq', 0))}}",
    f"SAMPLE_KIND={{int(j.get('sample_kind', 0))}}",
    f"STREAM_TAG={{int(j.get('stream_tag', 0))}}",
    f"SAMPLE_WEIGHT={{float(j.get('sample_weight', 1.0))}}",
    f"NEVENTS={{int(j.get('nevents', -1))}}",
    f"MAX_EVENTS={{int(j.get('max_events', -1))}}",
    f"SKIP={{int(j.get('skip', 0))}}",
    f"MFIS_STRATUM_ID={{int(j.get('mfis_stratum_id', -1))}}",
    f"DISABLE_GATE={{1 if j.get('disable_pre_ckf_gate', False) else 0}}",
    f"USE_GENIE_W={{1 if j.get('use_genie_weights', False) else 0}}",
    f"USE_FLUKA_W={{1 if j.get('use_fluka_weights', False) else 0}}",
    f"USE_EXT260={{1 if j.get('use_ext260', False) else 0}}",
]
Path(sys.argv[4]).write_text("\\n".join(lines) + "\\n")
PY
source "$SCRATCH/job.env"
T0=$(python3 -c 'import time; print(f"{{time.monotonic():.6f}}")')

if [[ "$JOB_TYPE" == "cpp_locator" ]]; then
    (
        set -euo pipefail
        {ENV_UNSET_BLOCK}
        set --; set +eu; source "{LCG_CPU_VIEW_SETUP}"; set -eu
        python3 -c 'import json; j=json.load(open("job.json")); open("inputs.list","w").write("\\n".join(j["inputs"])+"\\n")'
        LOC_BIN="{DEFAULT_BUILD_CPP_DIR}/s231_data_unbiased_locator"
        [[ -x "$LOC_BIN" ]] || {{ echo "ERROR: Missing $LOC_BIN" >&2; exit 31; }}
        LOC_ARGS=(
            --input-list "$SCRATCH/inputs.list"
            --era-mode "{dataset_split}"
            --out-prefix "$SCRATCH/${{JOB_ID}}"
            --calib-dir "$SCRATCH/timing_calib"
            --manifest "{MANIFEST_RUN3_JSON}"
        )
        [[ "$MAX_EVENTS" -gt 0 ]] && LOC_ARGS+=(--max-events "$MAX_EVENTS")
        "$LOC_BIN" "${{LOC_ARGS[@]}}"
        xrdcp --retry 3 --silent --force --posc "$SCRATCH/${{JOB_ID}}_targets.tsv" "{eos_url}/locator/${{JOB_ID}}_targets.tsv"
        xrdcp --retry 3 --silent --force --posc "$SCRATCH/${{JOB_ID}}_summary.json" "{eos_url}/summaries/${{JOB_ID}}_summary.json"
    )
    exit 0
fi

# Stage ext260 field map if requested (mfis_full)
EXT260_DP=""
COMP_FIELDMAP="{CVMFS_FIELDMAP_V2}"
if [[ "$USE_EXT260" == "1" ]]; then
    EXT260_DP="$SCRATCH/ext260_datapath"
    mkdir -p "$EXT260_DP/MagneticFieldMaps"
    xrdcp --retry 3 --silent --force "{ext260_url}" "$EXT260_DP/MagneticFieldMaps/FaserFieldTable_v2.root"
    [[ -s "$EXT260_DP/MagneticFieldMaps/FaserFieldTable_v2.root" ]] || {{ echo "ERROR: ext260 stage-in failed" >&2; exit 15; }}
    COMP_FIELDMAP="$EXT260_DP/MagneticFieldMaps/FaserFieldTable_v2.root"
fi

WORK_DIR="$SCRATCH/work"; ENV_DIR="$SCRATCH/env"; mkdir -p "$WORK_DIR/tmp" "$ENV_DIR"

# Design A1: Env A C++ 3-Tier xAOD Target Indexer -> ExplicitROOT POOLCollectionTree + PoolFileCatalog.xml
USE_EXPLICIT_COLL=0
FIRST_MATCHED_URL=""
INDEXED_TARGET_JSON="$SCRATCH/target_events.json"
if [[ "{use_idx_flag}" == "1" && "$INPUT_MODE" == "data_xaod" && -f "$SCRATCH/target_events.json" ]]; then
    # Trap 4: clear any stale PoolFileCatalog.xml* strictly BEFORE running indexer (NEVER between indexer and Athena!)
    rm -f "$WORK_DIR"/PoolFileCatalog.xml* "$WORK_DIR/s231_targets_coll.root" "$WORK_DIR/indexer_summary.json" "$SCRATCH/target_events_indexed.json"
    python3 - "$SCRATCH/job.json" "$WORK_DIR/xaod_inputs.list" <<'PY'
import json, sys
from pathlib import Path
j = json.loads(Path(sys.argv[1]).read_text())
Path(sys.argv[2]).write_text("\\n".join(j["inputs"]) + "\\n")
PY
    (
        set -euo pipefail
        {ENV_UNSET_BLOCK}
        set --; set +eu; source "{LCG_CPU_VIEW_SETUP}"; set -eu
        IDX_BIN="$SCRATCH/s231_xaod_target_indexer"
        [[ -x "$IDX_BIN" ]] || {{ echo "ERROR: Missing bundled s231_xaod_target_indexer" >&2; exit 32; }}
        IDX_ARGS=(
            --expected-run "$RUN"
            --inputs-list "$WORK_DIR/xaod_inputs.list"
            --target-events-json "$SCRATCH/target_events.json"
            --out-collection "$WORK_DIR/s231_targets_coll.root"
            --out-catalog "$WORK_DIR/PoolFileCatalog.xml"
            --out-enriched-json "$SCRATCH/target_events_indexed.json"
            --out-summary-json "$WORK_DIR/indexer_summary.json"
        )
        [[ "$ALLOW_PARTIAL_SLICE" == "1" ]] && IDX_ARGS+=(--partial-slice)
        "$IDX_BIN" "${{IDX_ARGS[@]}}" > "$WORK_DIR/indexer.log" 2>&1 || {{ tail -n 60 "$WORK_DIR/indexer.log" >&2; exit 33; }}
    )
    python3 - "$WORK_DIR/indexer_summary.json" "$SCRATCH/idx.env" <<'PY'
import json, shlex, sys
from pathlib import Path
s = json.loads(Path(sys.argv[1]).read_text())
lines = [
    f"N_MATCHED={{int(s.get('n_targets_matched', 0))}}",
    f"N_TOTAL_IN={{int(s.get('n_events_total_input', 0))}}",
    f"FIRST_MATCHED_URL={{shlex.quote(str(s.get('first_matched_url', '')))}}",
]
Path(sys.argv[2]).write_text("\\n".join(lines) + "\\n")
PY
    source "$SCRATCH/idx.env"
    if [[ "$N_MATCHED" -eq 0 ]]; then
        # Zero-match Data sub-shard: skip Env C Athena completely and emit valid 0-row Schema 23101 ROOT shard (<1s)!
        rm -rf "$WORK_DIR" "$ENV_DIR"
        T1=$(python3 -c 'import time; print(f"{{time.monotonic():.6f}}")')
        WALL_C=$(python3 -c 'import sys; print(f"{{float(sys.argv[2]) - float(sys.argv[1]):.3f}}")' "$T0" "$T1")
        times > "$SCRATCH/cpu_times.txt"
        CPU_C=$(python3 - "$SCRATCH/cpu_times.txt" <<'PY'
import re, sys
tot = sum(int(a) * 60.0 + float(b) for a, b in re.findall(r"(\\d+)m([\\d.]+)s", open(sys.argv[1]).read()))
print(f"{{tot:.3f}}")
PY
)
        (
            set -euo pipefail
            {ENV_UNSET_BLOCK}
            set --; set +eu; source "{LCG_CPU_VIEW_SETUP}"; set -eu
            OUT_ROOT="$SCRATCH/shard_${{JOB_ID}}.root"
            OUT_JSON="$SCRATCH/${{JOB_ID}}_audit.json"
            python3 "$SCRATCH/s231_worker_compact_shard.py" \
                --job-id "$JOB_ID" \
                --write-empty-shard \
                --n-events-input "$N_TOTAL_IN" \
                --out-root "$OUT_ROOT" \
                --out-json "$OUT_JSON" \
                --run "$RUN" --geom "$GEOM" \
                --dataset-id "$DATASET_ID" --file-seq "$FILE_SEQ" \
                --sample-kind "$SAMPLE_KIND" --stream-tag "$STREAM_TAG" \
                --sample-weight "$SAMPLE_WEIGHT" \
                --wall-s "$WALL_C" --cpu-s "$CPU_C"
            python3 - "$OUT_JSON" <<'PY'
import json, sys
a = json.loads(open(sys.argv[1]).read())
assert a["status"] == "ok" and a["blinding_leaked_data_2526"] == 0 and a["zero_xaods_on_eos"] is True and a["noredq_schema_verified"] is True
PY
            xrdcp --retry 3 --silent --force --posc "$OUT_ROOT" "{eos_url}/shards/shard_${{JOB_ID}}.root"
            xrdcp --retry 3 --silent --force --posc "$OUT_JSON" "{eos_url}/audits/${{JOB_ID}}_audit.json"
        )
        exit 0
    fi
    [[ -n "$FIRST_MATCHED_URL" && -s "$WORK_DIR/s231_targets_coll.root" && -s "$WORK_DIR/PoolFileCatalog.xml" ]] || {{ echo "ERROR: Indexer succeeded with N_MATCHED=$N_MATCHED but missing collection/catalog/url" >&2; exit 34; }}
    USE_EXPLICIT_COLL=1
    INDEXED_TARGET_JSON="$SCRATCH/target_events_indexed.json"
fi

{ov_stage_block}
# Env C Athena Single-Pass Execution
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
    set -eu
    if [[ $ENV_RC -ne 0 ]]; then tail -n 40 "$WORK_DIR/env.log" >&2 || true; exit "$ENV_RC"; fi
    {_render_overlay_verify_snippet(require_zero_eos_home=use_local_ov)}
    if [[ -n "$EXT260_DP" ]]; then
        export DATAPATH="$EXT260_DP:${{DATAPATH:-}}"
    fi
    cd "$WORK_DIR"

    RECO_INPUTS=()
    RECO_MODE="$INPUT_MODE"
    if [[ "$JOB_TYPE" == "mfis_full" || "$JOB_TYPE" == "calonu_nh_full" ]]; then
        rm -f "$WORK_DIR"/PoolFileCatalog.xml*
        python3 - "$SCRATCH/job.json" "$WORK_DIR" "$EXT260_DP" "$WORK_DIR/run_sim_args.txt" <<'PY'
import json, sys
from pathlib import Path
j = json.loads(Path(sys.argv[1]).read_text())
wdir, ext_dp, out_args = sys.argv[2], sys.argv[3], sys.argv[4]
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
Path(out_args).write_text("\\n".join(args) + "\\n")
PY
        mapfile -t SIM_ARGS < "$WORK_DIR/run_sim_args.txt"
        python3 "$SCRATCH/s231_athena_dual_reco.py" "${{SIM_ARGS[@]}}" > "$WORK_DIR/sim.log" 2>&1 || {{ tail -n 50 "$WORK_DIR/sim.log" >&2; exit 16; }}
        if [[ "$USE_EXT260" == "1" ]]; then
            grep -Fq "PathResolver verified ext260 (105x105)" "$WORK_DIR/sim.log" || {{ echo "ERROR: ext260 not verified in sim.log" >&2; tail -n 30 "$WORK_DIR/sim.log" >&2; exit 16; }}
        fi
        HITS=$(ls "$WORK_DIR"/*-HITS.root | head -n 1); [[ -s "$HITS" ]]
        rm -f "$WORK_DIR"/PoolFileCatalog.xml*
        "$OV_T3/bin/faser_digi.py" "$HITS" --geom "$GEOM" > "$WORK_DIR/digi.log" 2>&1 || {{ tail -n 50 "$WORK_DIR/digi.log" >&2; exit 17; }}
        rm -f "$HITS" "$WORK_DIR"/PoolFileCatalog.xml*
        RDO=$(ls "$WORK_DIR"/*-RDO.root | head -n 1); [[ -s "$RDO" ]]
        RECO_INPUTS=("$RDO")
        RECO_MODE="mc_rdo"
    elif [[ "$JOB_TYPE" == "sim_digi_reco" ]]; then
        mapfile -t HITS_IN < <(python3 -c 'import json, sys; [print(x) for x in json.load(open(sys.argv[1]))["inputs"]]' "$SCRATCH/job.json")
        RDO_IDX=0
        for HFILE in "${{HITS_IN[@]}}"; do
            rm -f "$WORK_DIR"/PoolFileCatalog.xml*
            HDIR="$WORK_DIR/digi_${{RDO_IDX}}"; mkdir -p "$HDIR"; cd "$HDIR"
            "$OV_T3/bin/faser_digi.py" "$HFILE" --geom "$GEOM" > "$HDIR/digi.log" 2>&1 || {{ tail -n 40 "$HDIR/digi.log" >&2; exit 17; }}
            RDO_F=$(ls "$HDIR"/*-RDO.root | head -n 1); [[ -s "$RDO_F" ]]
            RECO_INPUTS+=("$RDO_F")
            RDO_IDX=$((RDO_IDX + 1))
        done
        cd "$WORK_DIR"
        RECO_MODE="mc_rdo"
    elif [[ "$USE_EXPLICIT_COLL" == "1" ]]; then
        RECO_INPUTS=("$FIRST_MATCHED_URL")
    else
        mapfile -t RECO_INPUTS < <(python3 -c 'import json, sys; [print(x) for x in json.load(open(sys.argv[1]))["inputs"]]' "$SCRATCH/job.json")
    fi

    # MANDATORY: remove PoolFileCatalog.xml* before non-indexed Athena runs; NEVER delete indexer-generated catalog!
    if [[ "$USE_EXPLICIT_COLL" != "1" ]]; then
        rm -f "$WORK_DIR"/PoolFileCatalog.xml*
    fi
    DUAL_ARGS=(
        --input-mode "$RECO_MODE" --geom "$GEOM" --material-map "$MAT_MAP"
        --skip "$SKIP" --nevents "$NEVENTS"
        --out-phys "$SCRATCH/phys_4st_ephemeral.root"
        --out-cov-npz "$SCRATCH/paired_cov_3st.npz"
        --out-truth-npz "$SCRATCH/truth_denom.npz"
        --out-bcid-json "$SCRATCH/bcid_ledger.json"
        --inputs "${{RECO_INPUTS[@]}}"
    )
    [[ -n "$COND" ]] && DUAL_ARGS+=(--cond "$COND")
    [[ -n "$EXT260_DP" ]] && DUAL_ARGS+=(--fieldmap-datapath "$EXT260_DP")
    [[ "$DISABLE_GATE" == "1" ]] && DUAL_ARGS+=(--disable-pre-ckf-gate)
    [[ "$USE_GENIE_W" == "1" ]] && DUAL_ARGS+=(--use-genie-weights)
    [[ "$USE_FLUKA_W" == "1" ]] && DUAL_ARGS+=(--use-fluka-weights)
    if [[ "$USE_EXPLICIT_COLL" == "1" ]]; then
        DUAL_ARGS+=(--explicit-collection "$WORK_DIR/s231_targets_coll.root")
        DUAL_ARGS+=(--target-events-json "$INDEXED_TARGET_JSON")
    elif [[ -f "$SCRATCH/target_events.json" ]]; then
        DUAL_ARGS+=(--target-events-json "$SCRATCH/target_events.json")
    fi

    python3 "$SCRATCH/s231_athena_dual_reco.py" "${{DUAL_ARGS[@]}}" > "$WORK_DIR/reco.log" 2>&1 || {{ tail -n 60 "$WORK_DIR/reco.log" >&2; exit 18; }}

    # Gate B1 mandatory log assertions (supports custom --material-map-2022 for 2022 FASERNU-03!)
    grep -Fq "GeometryRotation is: true" "$WORK_DIR/reco.log" || {{ echo "ERROR: missing GeometryRotation is: true" >&2; tail -n 40 "$WORK_DIR/reco.log" >&2; exit 21; }}
    MAT_BASENAME=$(basename "$MAT_MAP" .gz)
    grep -Fq "$MAT_BASENAME" "$WORK_DIR/reco.log" || {{ echo "ERROR: missing rotated material map ($MAT_BASENAME)" >&2; tail -n 40 "$WORK_DIR/reco.log" >&2; exit 22; }}
    grep -Eq "MergeTrackAlg_4ST.*finalize" "$WORK_DIR/reco.log" || {{ echo "ERROR: MergeTrackAlg_4ST finalize missing" >&2; tail -n 40 "$WORK_DIR/reco.log" >&2; exit 23; }}
    grep -Eq "MergeTrackAlg_3ST.*finalize" "$WORK_DIR/reco.log" || {{ echo "ERROR: MergeTrackAlg_3ST finalize missing" >&2; tail -n 40 "$WORK_DIR/reco.log" >&2; exit 24; }}
    if [[ "$USE_EXT260" == "1" ]]; then
        grep -Fq "PathResolver verified ext260 (105x105)" "$WORK_DIR/reco.log" || {{ echo "ERROR: ext260 not verified in reco.log" >&2; tail -n 30 "$WORK_DIR/reco.log" >&2; exit 25; }}
    fi
    rm -f "$WORK_DIR/s231_targets_coll.root" "$WORK_DIR"/PoolFileCatalog.xml*
    if find "$WORK_DIR" -maxdepth 2 -name "*xAOD*.root" | grep -q .; then
        echo "ERROR: Unexpected xAOD written despite doWritexAOD=False!" >&2; exit 26
    fi
    rm -rf "$WORK_DIR"/digi_* "$WORK_DIR"/*-RDO.root "$WORK_DIR"/*-HITS.root "$WORK_DIR"/*-xAOD.root "$WORK_DIR"/PoolFileCatalog.xml*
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

# Pristine Env A Compaction + Calibrated NoRedQBlindingGuard v3.0 RAM Firewall + Atomic Stage-Out
(
    set -euo pipefail
    {ENV_UNSET_BLOCK}
    set --; set +eu; source "{LCG_CPU_VIEW_SETUP}"; set -eu
    OUT_ROOT="$SCRATCH/shard_${{JOB_ID}}.root"
    OUT_JSON="$SCRATCH/${{JOB_ID}}_audit.json"
    COMP_ARGS=(
        --job-id "$JOB_ID"
        --phys-4st "$SCRATCH/phys_4st_ephemeral.root"
        --cov-npz "$SCRATCH/paired_cov_3st.npz"
        --truth-npz "$SCRATCH/truth_denom.npz"
        --bcid-json "$SCRATCH/bcid_ledger.json"
        --out-root "$OUT_ROOT"
        --out-json "$OUT_JSON"
        --fieldmap-v2 "$COMP_FIELDMAP"
        --calib-dir "$SCRATCH/timing_calib"
        --run "$RUN" --geom "$GEOM"
        --dataset-id "$DATASET_ID" --file-seq "$FILE_SEQ"
        --sample-kind "$SAMPLE_KIND" --stream-tag "$STREAM_TAG"
        --sample-weight "$SAMPLE_WEIGHT"
        --mfis-stratum-id "$MFIS_STRATUM_ID"
        --strata-json "$SCRATCH/mfis_strata.json"
        --wall-s "$WALL_C" --cpu-s "$CPU_C"
    )
    [[ "$IS_MC" == "1" ]] && COMP_ARGS+=(--is-mc)
    if [[ -f "$INDEXED_TARGET_JSON" ]]; then
        COMP_ARGS+=(--target-events-json "$INDEXED_TARGET_JSON")
    elif [[ -f "$SCRATCH/target_events.json" ]]; then
        COMP_ARGS+=(--target-events-json "$SCRATCH/target_events.json")
    fi
    python3 "$SCRATCH/s231_worker_compact_shard.py" "${{COMP_ARGS[@]}}"
    rm -f "$SCRATCH/phys_4st_ephemeral.root" "$SCRATCH/paired_cov_3st.npz" "$SCRATCH/truth_denom.npz" "$SCRATCH/bcid_ledger.json"

    if find "$SCRATCH" \\( -name "*-HITS.root" -o -name "*-RDO.root" -o -name "*-xAOD.root" -o -name "phys_*.root" \\) | grep -q .; then
        echo "ERROR: Intermediate HITS/RDO/xAOD/PHYS file remained on scratch!" >&2; exit 28
    fi
    python3 - "$OUT_JSON" <<'PY'
import json, sys
a = json.loads(open(sys.argv[1]).read())
assert a["status"] == "ok" and a["blinding_leaked_data_2526"] == 0 and a["zero_xaods_on_eos"] is True and a["noredq_schema_verified"] is True
PY
    # Atomic stage-out: ROOT FIRST, audit JSON SECOND! (Gate B4)
    xrdcp --retry 3 --silent --force --posc "$OUT_ROOT" "{eos_url}/shards/shard_${{JOB_ID}}.root"
    xrdcp --retry 3 --silent --force --posc "$OUT_JSON" "{eos_url}/audits/${{JOB_ID}}_audit.json"
)
"""


def write_wave_bundle(
    stage_dir: Path,
    jobs: list[dict[str, Any]],
    *,
    include_timing_calib: bool,
    include_xaod_indexer: bool = False,
    bundle_name: str = "bundle.tar.gz",
    update_stage_manifest: bool = True,
    plan_manifest_name: str = "",
) -> Path:
    bsrc = stage_dir / f".bundle_src_{os.getpid()}"
    bpath = stage_dir / bundle_name
    tmp_b = stage_dir / f".tmp_{bundle_name}.{os.getpid()}"
    shutil.rmtree(bsrc, ignore_errors=True)
    try:
        bsrc.mkdir(parents=True, exist_ok=True)
        m_txt = json.dumps(jobs, separators=(",", ":")) + "\n"
        (bsrc / "jobs_manifest.json").write_text(m_txt, encoding="utf-8")
        if update_stage_manifest:
            _write_atomic(stage_dir / "jobs_manifest.json", m_txt)
        elif plan_manifest_name:
            _write_atomic(stage_dir / plan_manifest_name, m_txt)
        strata, shash = finalize_mfis_strata()
        st_txt = json.dumps({"strata_hash": shash, "strata": strata}, indent=2) + "\n"
        (bsrc / "mfis_strata.json").write_text(st_txt, encoding="utf-8")
        if update_stage_manifest:
            _write_atomic(stage_dir / "mfis_strata.json", st_txt)
        for fn in ("s231_athena_dual_reco.py", "s231_worker_compact_shard.py"):
            src = SCRIPTS_DIR / fn
            if not src.is_file():
                raise FileNotFoundError(f"Missing required worker script: {src}")
            shutil.copy2(src, bsrc / fn)

        members = ["jobs_manifest.json", "mfis_strata.json", "s231_athena_dual_reco.py", "s231_worker_compact_shard.py", "timing_calib"]
        if include_xaod_indexer:
            idx_bin = DEFAULT_BUILD_CPP_DIR / "s231_xaod_target_indexer"
            if not (idx_bin.is_file() and os.access(idx_bin, os.X_OK)):
                raise FileNotFoundError(
                    f"Missing compiled C++ xAOD target indexer: {idx_bin} (run build_s231_cpp.sh first!)"
                )
            shutil.copy2(idx_bin, bsrc / "s231_xaod_target_indexer")
            os.chmod(bsrc / "s231_xaod_target_indexer", 0o755)
            members.append("s231_xaod_target_indexer")

        tcal_dst = bsrc / "timing_calib"
        tcal_dst.mkdir(parents=True, exist_ok=True)
        if include_timing_calib:
            for fn in ("ref_offsets_run3.json", "tof_maps_run3.json"):
                src = TIMING_CALIB_DIR / fn
                if not src.is_file():
                    raise FileNotFoundError(f"Missing required timing calibration JSON: {src}")
                shutil.copy2(src, tcal_dst / fn)

        with tarfile.open(tmp_b, "w:gz") as tar:
            for fn in members:
                tar.add(bsrc / fn, arcname=fn)
        os.replace(tmp_b, bpath)
    finally:
        shutil.rmtree(bsrc, ignore_errors=True)
        if tmp_b.exists():
            tmp_b.unlink()
    return bpath


def submit_striped(
    stage_dir: Path,
    eos_tmp_dir: Path,
    wave: str,
    dataset_split: str,
    jobs: list[dict[str, Any]],
    *,
    schedds: list[str],
    dry_run: bool,
    ext260_root: Path = DEFAULT_EXT260_ROOT,
    submit_job_ids: set[str] | None = None,
    use_local_overlay: bool = False,
    overlay_tarzst: Path = DEFAULT_OVERLAY_TARZST,
    use_xaod_indexer: bool = False,
    job_flavour_override: str = "",
    subtail_mode: bool = False,
) -> dict[str, Any]:
    if not jobs:
        raise RuntimeError(f"No jobs constructed for wave={wave}, split={dataset_split}")
    for j in jobs:
        assert_job_matches_split(j, dataset_split)

    active_jobs = [j for j in jobs if (submit_job_ids is None or j["job_id"] in submit_job_ids)]
    if not active_jobs:
        return {
            "wave": wave,
            "dataset_split": dataset_split,
            "n_jobs_total": len(jobs),
            "n_jobs": 0,
            "status": "nothing_to_submit",
        }

    has_loc = any(j["job_type"] == "cpp_locator" for j in active_jobs)
    all_loc = all(j["job_type"] == "cpp_locator" for j in active_jobs)
    has_mfis_any = any(j.get("use_ext260", False) for j in jobs)
    has_mfis_active = any(j.get("use_ext260", False) for j in active_jobs)
    has_xaod_targeted = any(
        j.get("input_mode") == "data_xaod" and bool(j.get("target_event_ids")) for j in active_jobs
    )
    if has_loc and not dry_run:
        loc_bin = DEFAULT_BUILD_CPP_DIR / "s231_data_unbiased_locator"
        if not (loc_bin.is_file() and os.access(loc_bin, os.X_OK)):
            raise FileNotFoundError(f"Missing compiled C++ locator binary: {loc_bin} (run build_s231_cpp.sh first!)")

    idx_bin_path = DEFAULT_BUILD_CPP_DIR / "s231_xaod_target_indexer"
    if use_xaod_indexer and has_xaod_targeted and not dry_run:
        if not (idx_bin_path.is_file() and os.access(idx_bin_path, os.X_OK)):
            raise FileNotFoundError(
                f"Missing compiled C++ xAOD target indexer: {idx_bin_path} (run build_s231_cpp.sh first!)"
            )

    # Stage FaserFieldTable_v2_ext260.root whenever ANY job in the wave uses ext260
    # (so non-MFIS-only --resume never overwrites shared run_s231_worker.sh with ext260_url=""!)
    ext260_url = ""
    if has_mfis_any:
        fm_dst = eos_tmp_dir / "fieldmap" / "FaserFieldTable_v2_ext260.root"
        if not dry_run and (has_mfis_active or not fm_dst.is_file()):
            if not ext260_root.is_file():
                raise FileNotFoundError(
                    f"MFIS jobs require ext260 field map at {ext260_root}! Run `--action build_ext260` first."
                )
            fm_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ext260_root, fm_dst)
        ext260_url = to_xrootd_url(str(fm_dst))

    # Design C: Stage stripped ~78.5 MiB Env C runtime overlay into eos_tmp_dir/overlay/
    overlay_url = ""
    if use_local_overlay and not all_loc:
        ov_dst = eos_tmp_dir / "overlay" / "env_c_overlay_runtime.tar.zst"
        if not dry_run:
            if not (overlay_tarzst.is_file() and overlay_tarzst.stat().st_size > 0):
                build_env_c_overlay_tarball(overlay_tarzst)
            if not (overlay_tarzst.is_file() and overlay_tarzst.stat().st_size > 0):
                raise RuntimeError(f"Design C overlay tarball missing or empty: {overlay_tarzst}")
            ov_dst.parent.mkdir(parents=True, exist_ok=True)
            tmp_ov = ov_dst.with_name(f".tmp_{ov_dst.name}.{os.getpid()}")
            try:
                shutil.copy2(overlay_tarzst, tmp_ov)
                os.replace(tmp_ov, ov_dst)
            finally:
                if tmp_ov.exists():
                    tmp_ov.unlink()
        overlay_url = to_xrootd_url(str(ov_dst))

    (stage_dir / "logs").mkdir(parents=True, exist_ok=True)
    (eos_tmp_dir / "shards").mkdir(parents=True, exist_ok=True)
    (eos_tmp_dir / "audits").mkdir(parents=True, exist_ok=True)
    if has_loc:
        (eos_tmp_dir / "locator").mkdir(parents=True, exist_ok=True)
        (eos_tmp_dir / "summaries").mkdir(parents=True, exist_ok=True)

    bundle_name = "bundle_subtail.tar.gz" if subtail_mode else "bundle.tar.gz"
    runner_name = "run_s231_worker_subtail.sh" if subtail_mode else "run_s231_worker.sh"
    receipt_name = "submission_receipt_subtail.json" if subtail_mode else "submission_receipt.json"
    subtail_sfx = "_subtail" if subtail_mode else ""

    include_idx_in_bundle = bool(
        use_xaod_indexer and has_xaod_targeted and (not dry_run or (idx_bin_path.is_file() and os.access(idx_bin_path, os.X_OK)))
    )
    # Preserve FULL jobs list in bundle/manifest so resume never clobbers jobs_manifest.json!
    # On subtail dry-run plan, write to jobs_manifest_subtail_plan.json so live jobs_manifest.json stays untouched!
    bpath = write_wave_bundle(
        stage_dir,
        jobs,
        include_timing_calib=(dataset_split != "mc"),
        include_xaod_indexer=include_idx_in_bundle,
        bundle_name=bundle_name,
        update_stage_manifest=(not (subtail_mode and dry_run)),
        plan_manifest_name="jobs_manifest_subtail_plan.json" if (subtail_mode and dry_run) else "",
    )
    runner = stage_dir / runner_name
    _write_atomic(
        runner,
        render_worker_script(
            eos_tmp_dir,
            dataset_split,
            ext260_url=ext260_url,
            bundle_name=bundle_name,
            overlay_url=overlay_url,
            use_xaod_indexer=bool(use_xaod_indexer and has_xaod_targeted),
        ),
        mode=0o755,
    )

    # Partition active jobs by resource tier so high-memory/long-wall MuonGun shards
    # (4c / 12000 MB / tomorrow) never over-allocate non-MuonGun sibling jobs.
    himem_jobs = [j for j in active_jobs if j.get("vault_group") == "s231_mc_muongun"]
    std_jobs = [j for j in active_jobs if j.get("vault_group") != "s231_mc_muongun"]
    tiers: list[dict[str, Any]] = []
    if std_jobs:
        is_loc_std = all(j["job_type"] == "cpp_locator" for j in std_jobs)
        std_flavour = (
            job_flavour_override
            if job_flavour_override
            else (
                "microcentury"
                if is_loc_std
                else ("tomorrow" if wave == "wave1c_retrack" else "workday")
            )
        )
        tiers.append(
            {
                "name": "standard",
                "suffix": subtail_sfx,
                "jobs": std_jobs,
                "request_cpus": 1,
                "request_memory_mb": 2500 if is_loc_std else 3500,
                "request_disk_kb": 2000000 if is_loc_std else 12000000,
                "job_flavour": std_flavour,
            }
        )
    if himem_jobs:
        tiers.append(
            {
                "name": "himem_muongun",
                "suffix": f"{subtail_sfx}_himem",
                "jobs": himem_jobs,
                "request_cpus": 4,
                "request_memory_mb": 12000,
                "request_disk_kb": 12000000,
                "job_flavour": job_flavour_override if job_flavour_override else "tomorrow",
            }
        )

    submitted_info: dict[str, Any] = {
        "wave": wave,
        "dataset_split": dataset_split,
        "n_jobs_total": len(jobs),
        "n_jobs": len(active_jobs),
        "resume_mode": submit_job_ids is not None,
        "subtail_mode": subtail_mode,
        "use_local_overlay": bool(overlay_url),
        "use_xaod_indexer": bool(use_xaod_indexer and has_xaod_targeted),
        "stage_dir": str(stage_dir),
        "eos_tmp_dir": str(eos_tmp_dir),
        "ext260_url": ext260_url,
        "overlay_url": overlay_url,
        "job_flavour": tiers[0]["job_flavour"] if len(tiers) == 1 else "tiered",
        "request_cpus": max(t["request_cpus"] for t in tiers),
        "request_memory_mb": max(t["request_memory_mb"] for t in tiers),
        "request_disk_kb": max(t["request_disk_kb"] for t in tiers),
        "dry_run": dry_run,
        "tiers": {},
        "schedds": {},
    }

    for tier in tiers:
        t_name = str(tier["name"])
        t_suffix = str(tier["suffix"])
        t_jobs: list[dict[str, Any]] = tier["jobs"]
        req_cpus = int(tier["request_cpus"])
        req_mem = int(tier["request_memory_mb"])
        req_disk = int(tier["request_disk_kb"])
        flavour = str(tier["job_flavour"])

        buckets: dict[str, list[dict[str, Any]]] = {s: [] for s in schedds}
        for idx, j in enumerate(t_jobs):
            buckets[schedds[idx % len(schedds)]].append(j)

        tier_schedds: dict[str, Any] = {}
        for s_name, s_jobs in buckets.items():
            if not s_jobs:
                continue
            short = s_name.split(".", 1)[0]
            jlist_path = stage_dir / f"job_ids_{short}{t_suffix}.txt"
            _write_atomic(jlist_path, "\n".join(j["job_id"] for j in s_jobs) + "\n")

            sub_content = f"""universe = vanilla
initialdir = {stage_dir}
executable = {runner}
arguments = $(JOB_ID)
output = {stage_dir}/logs/$(JOB_ID).out
error = {stage_dir}/logs/$(JOB_ID).err
log = {stage_dir}/logs/condor_{short}{t_suffix}.log
should_transfer_files = YES
when_to_transfer_output = ON_EXIT
transfer_input_files = {bpath}
transfer_output_files = ""
request_cpus = {req_cpus}
request_memory = {req_mem}
request_disk = {req_disk}
+JobFlavour = "{flavour}"
requirements = (OpSysAndVer =?= "AlmaLinux9")
MY.SendCredential = True
max_retries = 2
queue JOB_ID from {jlist_path}
"""
            sub_path = stage_dir / f"submit_{short}{t_suffix}.sub"
            _write_atomic(sub_path, sub_content)

            cmd = build_condor_submit_cmd(sub_path, s_name)
            env = build_condor_submit_env(s_name)
            if dry_run:
                entry = {
                    "n_jobs": len(s_jobs),
                    "tier": t_name,
                    "job_flavour": flavour,
                    "request_cpus": req_cpus,
                    "request_memory_mb": req_mem,
                    "request_disk_kb": req_disk,
                    "sub_file": str(sub_path),
                    "cmd": " ".join(shlex.quote(c) for c in cmd),
                    "status": "dry_run",
                }
            else:
                res = subprocess.run(cmd, env=env, cwd=str(stage_dir), capture_output=True, text=True)
                if res.returncode != 0:
                    raise RuntimeError(f"condor_submit failed on {s_name} ({t_name}): {res.stderr.strip()}")
                entry = {
                    "n_jobs": len(s_jobs),
                    "tier": t_name,
                    "job_flavour": flavour,
                    "request_cpus": req_cpus,
                    "request_memory_mb": req_mem,
                    "request_disk_kb": req_disk,
                    "sub_file": str(sub_path),
                    "stdout": res.stdout.strip(),
                    "condor_q": format_condor_q_hint(s_name),
                    "status": "submitted",
                }
            tier_schedds[s_name] = entry
            rec_key = s_name if (len(tiers) == 1 or t_name == "standard") else f"{s_name}:{t_name}"
            submitted_info["schedds"][rec_key] = entry

        submitted_info["tiers"][t_name] = {
            "n_jobs": len(t_jobs),
            "job_flavour": flavour,
            "request_cpus": req_cpus,
            "request_memory_mb": req_mem,
            "request_disk_kb": req_disk,
            "schedds": tier_schedds,
        }

    _write_atomic(stage_dir / receipt_name, json.dumps(submitted_info, indent=2) + "\n")
    return submitted_info


# ---------------------------------------------------------------------------
# 5. Status Inspector, Strict 1-Core Merger (`hadd -f509` + Additive Locator) & Cleanup
# ---------------------------------------------------------------------------

_LOCATOR_META_KEYS: frozenset[str] = frozenset({"run", "period", "excluded_8248"})
_LOCATOR_TAU_KEYS: frozenset[str] = frozenset(
    {"tau_empty_tap16", "tau_unp_b1_tap16", "tau_unp_b2_tap16", "tau_inb_b1_tap16"}
)


def _merge_additive_json(dst: Any, src: Any, path_ctx: str = "") -> Any:
    """Recursively additively merge numeric counters and fixed-length numeric arrays (fail-closed on mismatch)."""
    if dst is None:
        return json.loads(json.dumps(src))
    if isinstance(dst, dict) and isinstance(src, dict):
        for k, v in src.items():
            if k in _LOCATOR_META_KEYS:
                if k not in dst:
                    dst[k] = v
                continue
            if k in _LOCATOR_TAU_KEYS:
                continue  # Recomputed after full additive aggregation
            if k not in dst:
                dst[k] = json.loads(json.dumps(v))
            else:
                dst[k] = _merge_additive_json(dst[k], v, f"{path_ctx}.{k}")
        return dst
    if isinstance(dst, list) and isinstance(src, list):
        if len(dst) != len(src):
            raise ValueError(f"Additive JSON array length mismatch at {path_ctx}: {len(dst)} vs {len(src)}")
        return [_merge_additive_json(a, b, f"{path_ctx}[{idx}]") for idx, (a, b) in enumerate(zip(dst, src))]
    if isinstance(dst, bool) or isinstance(src, bool):
        return bool(dst) or bool(src)
    if isinstance(dst, int) and isinstance(src, int):
        return dst + src
    if isinstance(dst, (int, float)) and isinstance(src, (int, float)):
        return float(dst) + float(src)
    return dst


def _recompute_bcid_tau_ratios(row: dict[str, Any]) -> None:
    """Recompute exact TAP==16 livetime ratios on a merged BcidLivetimeRow dict."""
    den = float(row.get("n_tap16_coll", 0))
    for tau_k, num_k in (
        ("tau_empty_tap16", "n_tap16_empty"),
        ("tau_unp_b1_tap16", "n_tap16_unp_b1"),
        ("tau_unp_b2_tap16", "n_tap16_unp_b2"),
        ("tau_inb_b1_tap16", "n_tap16_inb_b1"),
    ):
        row[tau_k] = (float(row.get(num_k, 0)) / den) if den > 0.0 else 0.0


def merge_locator_summaries(
    summary_paths: list[Path],
    wave: str,
    dataset_split: str,
    targets_tsv: str,
    n_targets_dedup: int,
) -> dict[str, Any]:
    """Additively merge all per-job C++ locator *_summary.json files into one canonical summary JSON."""
    if not summary_paths:
        raise ValueError("merge_locator_summaries called with empty summary_paths")

    merged_blinding_audit: dict[str, Any] = {}
    merged_stream_counts: dict[str, Any] = {}
    merged_by_run: dict[str, Any] = {}
    merged_by_period: dict[str, Any] = {}
    merged_w7: dict[str, Any] = {}
    merged_b5: dict[str, Any] = {}
    ref_b5_edges: Any = None
    tot_in_files = 0
    tot_targets_raw = 0
    tot_leaked = 0
    tot_wall = 0.0
    guard_ver = ""
    era_mode = dataset_split

    for sp in sorted(summary_paths):
        s = json.loads(sp.read_text(encoding="utf-8"))
        leaked = int(s.get("blinding_leaked_data_2526", -1))
        if leaked != 0:
            raise RuntimeError(f"CRITICAL BLINDING LEAK in locator summary {sp}: {leaked}")
        tot_leaked += leaked
        tot_in_files += int(s.get("n_input_files", 0))
        tot_targets_raw += int(s.get("n_targets_total", 0))
        tot_wall += float(s.get("wall_seconds", 0.0))
        if not guard_ver and s.get("guard_version"):
            guard_ver = str(s["guard_version"])
        if s.get("era_mode"):
            era_mode = str(s["era_mode"])

        b5_edges = s.get("v1_acc_b5_edges")
        if b5_edges is not None:
            if ref_b5_edges is None:
                ref_b5_edges = b5_edges
            elif b5_edges != ref_b5_edges:
                raise ValueError(f"Inconsistent v1_acc_b5_edges in {sp}: {b5_edges} != {ref_b5_edges}")

        merged_blinding_audit = _merge_additive_json(merged_blinding_audit, s.get("blinding_audit") or {}, "blinding_audit")
        merged_stream_counts = _merge_additive_json(merged_stream_counts, s.get("stream_counts") or {}, "stream_counts")
        merged_by_run = _merge_additive_json(merged_by_run, s.get("bcid_livetime_by_run") or {}, "bcid_livetime_by_run")
        merged_by_period = _merge_additive_json(merged_by_period, s.get("bcid_livetime_by_period") or {}, "bcid_livetime_by_period")
        merged_w7 = _merge_additive_json(merged_w7, s.get("w7_ineff_by_period") or {}, "w7_ineff_by_period")
        merged_b5 = _merge_additive_json(merged_b5, s.get("v1_acc_b5_by_period") or {}, "v1_acc_b5_by_period")

    for row in merged_by_run.values():
        if isinstance(row, dict):
            _recompute_bcid_tau_ratios(row)
    for row in merged_by_period.values():
        if isinstance(row, dict):
            _recompute_bcid_tau_ratios(row)

    return {
        "tool": "s231_data_unbiased_locator_merged",
        "schema_version": SCHEMA_VERSION,
        "guard_version": guard_ver or "NoRedQBlindingGuard_v3.0",
        "wave": wave,
        "era_mode": era_mode,
        "dataset_split": dataset_split,
        "n_merged_summaries": len(summary_paths),
        "n_input_files": tot_in_files,
        "n_targets_raw_sum": tot_targets_raw,
        "n_targets_total": n_targets_dedup,
        "targets_tsv": targets_tsv,
        "blinding_leaked_data_2526": tot_leaked,
        "blinding_audit": merged_blinding_audit,
        "stream_counts": merged_stream_counts,
        "bcid_livetime_by_run": merged_by_run,
        "bcid_livetime_by_period": merged_by_period,
        "w7_ineff_by_period": merged_w7,
        "v1_acc_b5_edges": ref_b5_edges,
        "v1_acc_b5_by_period": merged_b5,
        "wall_seconds_sum": round(tot_wall, 3),
    }


def status_wave(stage_dir: Path, eos_tmp_dir: Path) -> dict[str, Any]:
    """Inspect completed vs missing/bad shards/locator outputs for a staged wave (corrupt-JSON safe)."""
    manifest_path = stage_dir / "jobs_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing jobs_manifest.json in {stage_dir}")
    jobs = json.loads(manifest_path.read_text(encoding="utf-8"))
    done, missing, bad = [], [], []
    for j in jobs:
        jid = j["job_id"]
        if j["job_type"] == "cpp_locator":
            p_tsv = eos_tmp_dir / "locator" / f"{jid}_targets.tsv"
            p_sum = eos_tmp_dir / "summaries" / f"{jid}_summary.json"
            if p_tsv.is_file() and p_sum.is_file():
                try:
                    s = json.loads(p_sum.read_text(encoding="utf-8"))
                    ok = (
                        p_tsv.stat().st_size > 0
                        and isinstance(s, dict)
                        and int(s.get("blinding_leaked_data_2526", -1)) == 0
                    )
                except (json.JSONDecodeError, OSError, ValueError, TypeError):
                    ok = False
                (done if ok else bad).append(jid)
            else:
                missing.append(jid)
        else:
            p_shd = eos_tmp_dir / "shards" / f"shard_{jid}.root"
            p_aud = eos_tmp_dir / "audits" / f"{jid}_audit.json"
            if p_shd.is_file() and p_aud.is_file():
                try:
                    a = json.loads(p_aud.read_text(encoding="utf-8"))
                    ok = (
                        p_shd.stat().st_size > 0
                        and isinstance(a, dict)
                        and a.get("status") == "ok"
                        and int(a.get("blinding_leaked_data_2526", -1)) == 0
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
        "missing_sample": missing[:10],
        "bad_sample": bad[:10],
    }


def merge_wave(stage_dir: Path, eos_tmp_dir: Path, eos_vault_dir: Path, wave: str, dataset_split: str) -> dict[str, Any]:
    """Verify 100% shard audits & locator outputs (blinding_leaked_data_2526==0) and merge cleanly."""
    manifest_path = stage_dir / "jobs_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing jobs_manifest.json in {stage_dir}")
    jobs = json.loads(manifest_path.read_text(encoding="utf-8"))
    for j in jobs:
        assert_job_matches_split(j, dataset_split)

    # Guard against uid64 collisions across merged/sub-sharded non-locator jobs
    non_loc = [j for j in jobs if j.get("job_type") != "cpp_locator"]
    ds_fseq_pairs = [(int(j.get("dataset_id", 0)), int(j.get("file_seq", 0))) for j in non_loc]
    if len(set(ds_fseq_pairs)) != len(ds_fseq_pairs):
        raise RuntimeError(
            f"UID64 COLLISION GUARD: duplicate (dataset_id, file_seq) detected in {manifest_path} "
            f"({len(ds_fseq_pairs)} jobs vs {len(set(ds_fseq_pairs))} unique pairs)!"
        )

    # Zero-xAOD EOS hygiene check
    stray_xaods = list(eos_tmp_dir.rglob("*-xAOD.root")) if eos_tmp_dir.exists() else []
    if stray_xaods:
        raise RuntimeError(f"ZERO-XAOD VIOLATION: found stray xAODs in {eos_tmp_dir}: {stray_xaods[:5]}")

    eos_vault_dir.mkdir(parents=True, exist_ok=True)
    by_group: dict[str, list[Path]] = {}
    loc_tsvs: list[Path] = []
    loc_sums: list[Path] = []
    missing: list[str] = []
    tot_written = 0
    tot_blocked_2526 = 0
    tot_leaked_2526 = 0

    for j in jobs:
        jid = j["job_id"]
        if j["job_type"] == "cpp_locator":
            p_tsv = eos_tmp_dir / "locator" / f"{jid}_targets.tsv"
            p_sum = eos_tmp_dir / "summaries" / f"{jid}_summary.json"
            if not p_tsv.is_file() or not p_sum.is_file():
                missing.append(jid)
                continue
            s = json.loads(p_sum.read_text(encoding="utf-8"))
            if int(s.get("blinding_leaked_data_2526", -1)) != 0:
                raise RuntimeError(f"CRITICAL BLINDING LEAK in locator job {jid}: {s}")
            ba = s.get("blinding_audit") or {}
            tot_blocked_2526 += int(ba.get("n_blocked_data_2526", s.get("n_blocked_data_2526", 0)))
            tot_leaked_2526 += int(s.get("blinding_leaked_data_2526", 0))
            loc_tsvs.append(p_tsv)
            loc_sums.append(p_sum)
            continue

        aud_p = eos_tmp_dir / "audits" / f"{jid}_audit.json"
        shd_p = eos_tmp_dir / "shards" / f"shard_{jid}.root"
        if not aud_p.is_file() or not shd_p.is_file():
            missing.append(jid)
            continue
        aud = json.loads(aud_p.read_text(encoding="utf-8"))
        if aud.get("status") != "ok":
            raise RuntimeError(f"Shard {jid} audit status != ok: {aud.get('status')!r}")
        if int(aud.get("blinding_leaked_data_2526", -1)) != 0:
            raise RuntimeError(f"CRITICAL BLINDING LEAK in shard {jid}: {aud}")
        if not aud.get("zero_xaods_on_eos") or not aud.get("noredq_schema_verified"):
            raise RuntimeError(f"Safety invariant failed in shard {jid}: {aud}")
        tot_written += int(aud.get("n_written", 0))
        tot_blocked_2526 += int(aud.get("n_blocked_data_2526", 0))
        tot_leaked_2526 += int(aud.get("blinding_leaked_data_2526", 0))
        by_group.setdefault(str(j["vault_group"]), []).append(shd_p)

    if missing:
        raise RuntimeError(f"Cannot merge {wave}/{dataset_split}: {len(missing)}/{len(jobs)} jobs missing (e.g. {missing[:5]})")

    # 1. Merge & deduplicate C++ locator TSVs (with split + run!=8248 re-validation!) + additive unified summary JSON!
    merged_locator: dict[str, Any] = {}
    if loc_tsvs:
        dedup: dict[tuple[int, int], tuple[str, int]] = {}
        for tp in sorted(loc_tsvs):
            with open(tp, "r", encoding="utf-8") as fh:
                reader = csv.DictReader(fh, delimiter="\t")
                for row in reader:
                    r_i, ev_i = int(row["run"]), int(row["event_id"])
                    if dataset_split == "data2224" and (r_i <= 0 or r_i > UNBLINDED_MAX_RUN or r_i == EXCLUDED_RUN_8248):
                        print(f"[FATAL BLINDING LOCK] Out-of-split run={r_i} in locator TSV {tp}!", file=sys.stderr)
                        sys.exit(2)
                    if dataset_split == "data2526" and r_i <= UNBLINDED_MAX_RUN:
                        print(f"[FATAL BLINDING LOCK] Out-of-split run={r_i} in locator TSV {tp}!", file=sys.stderr)
                        sys.exit(2)
                    fp_s, st_i = str(row["file_path"]).strip(), int(row["stream_tag"])
                    key = (r_i, ev_i)
                    if key not in dedup or st_i == 1:
                        dedup[key] = (fp_s, st_i)
        out_tsv = eos_vault_dir / f"s231_locator_{wave}_{dataset_split}_targets.tsv"
        tmp_tsv = out_tsv.with_name(f".tmp_{out_tsv.name}.{os.getpid()}")
        with open(tmp_tsv, "w", encoding="utf-8", newline="") as fh:
            fh.write("run\tevent_id\tfile_path\tstream_tag\n")
            for (r_i, ev_i), (fp_s, st_i) in sorted(dedup.items()):
                fh.write(f"{r_i}\t{ev_i}\t{fp_s}\t{st_i}\n")
        os.replace(tmp_tsv, out_tsv)

        unified_sum = merge_locator_summaries(loc_sums, wave, dataset_split, str(out_tsv), len(dedup))
        out_sum_json = eos_vault_dir / f"s231_locator_{wave}_{dataset_split}_summary.json"
        _write_atomic(out_sum_json, json.dumps(unified_sum, indent=2) + "\n")

        sum_dst_dir = eos_vault_dir / f"s231_locator_{wave}_{dataset_split}_summaries"
        sum_dst_dir.mkdir(parents=True, exist_ok=True)
        for sp in sorted(loc_sums):
            shutil.copy2(sp, sum_dst_dir / sp.name)
        merged_locator = {
            "targets_tsv": str(out_tsv),
            "n_targets_dedup": len(dedup),
            "merged_summary_json": str(out_sum_json),
            "summaries_dir": str(sum_dst_dir),
            "n_summaries": len(loc_sums),
        }

    # 2. Strict 1-core hadd -f509 with XRootD anti-deadlock env (NEVER -j > 1 locally!)
    hadd_env = dict(os.environ)
    hadd_env["XRD_PARALLELEVTLOOP"] = "1"
    hadd_env["XRD_SUBSTREAMSPERCHANNEL"] = "1"
    hadd_env["XRD_STREAMTIMEOUT"] = "600"
    hadd_env.pop("XRD_READAHEAD", None)

    merged_outputs: dict[str, dict[str, Any]] = {}
    for vgroup, shard_paths in sorted(by_group.items()):
        out_root = eos_vault_dir / f"{vgroup}.root"
        tmp_root = eos_vault_dir / f".tmp_{vgroup}_{os.getpid()}.root"
        list_file = stage_dir / f".tmp_hadd_{vgroup}_{os.getpid()}.txt"
        list_file.write_text("".join(f"{p}\n" for p in sorted(shard_paths)), encoding="utf-8")
        try:
            cmd = ["hadd", "-f509", "-n", "100", str(tmp_root), f"@{list_file}"]
            res = subprocess.run(cmd, env=hadd_env, capture_output=True, text=True)
        finally:
            if list_file.exists():
                list_file.unlink()
        if res.returncode != 0:
            if tmp_root.exists():
                tmp_root.unlink()
            raise RuntimeError(f"hadd -f509 failed for {vgroup}: {res.stderr.strip()}")
        os.replace(tmp_root, out_root)
        merged_outputs[vgroup] = {
            "path": str(out_root),
            "n_shards": len(shard_paths),
            "size_mb": round(out_root.stat().st_size / 1048576.0, 3),
        }

    summary = {
        "status": "merged",
        "schema_version": SCHEMA_VERSION,
        "wave": wave,
        "dataset_split": dataset_split,
        "n_jobs_merged": sum(len(v) for v in by_group.values()) + len(loc_tsvs),
        "n_events_written": tot_written,
        "n_blocked_data_2526": tot_blocked_2526,
        "blinding_leaked_data_2526": tot_leaked_2526,
        "zero_xaods_on_eos": True,
        "merged_outputs": merged_outputs,
        "merged_locator": merged_locator,
    }
    _write_atomic(stage_dir / "merge_audit.json", json.dumps(summary, indent=2) + "\n")
    return summary


def cleanup_wave(stage_dir: Path, eos_tmp_dir: Path, eos_tmp_root: Path = DEFAULT_EOS_TMP_ROOT) -> dict[str, Any]:
    """Delete ntuples/stage231_tmp/<wave>/<split>/ + bundle.tar.gz ONLY after verified merge_audit.json."""
    audit_p = stage_dir / "merge_audit.json"
    if not audit_p.is_file():
        raise RuntimeError(f"Refusing cleanup before merge: missing {audit_p}")
    ma = json.loads(audit_p.read_text(encoding="utf-8"))
    if ma.get("status") != "merged" or int(ma.get("blinding_leaked_data_2526", -1)) != 0:
        raise RuntimeError(f"Refusing cleanup on invalid merge_audit.json: {ma}")

    # Verify every merged vault deliverable recorded in merge_audit.json exists and is non-empty!
    for vg, info in (ma.get("merged_outputs") or {}).items():
        vp = Path(str(info.get("path", "")))
        if not (vp.is_file() and vp.stat().st_size > 0):
            raise RuntimeError(f"Refusing cleanup: merged vault ROOT for {vg} missing or empty: {vp}")
    mloc = ma.get("merged_locator") or {}
    for k in ("targets_tsv", "merged_summary_json"):
        if k in mloc:
            lp = Path(str(mloc[k]))
            if not (lp.is_file() and lp.stat().st_size > 0):
                raise RuntimeError(f"Refusing cleanup: merged locator output {k} missing or empty: {lp}")

    # Strict path-confinement guard
    root_real = Path(os.path.realpath(str(eos_tmp_root)))
    tmp_real = Path(os.path.realpath(str(eos_tmp_dir)))
    if tmp_real == root_real or root_real not in tmp_real.parents:
        raise RuntimeError(f"Refusing cleanup outside confined EOS tmp root: {tmp_real} vs {root_real}")

    removed: list[str] = []
    if eos_tmp_dir.exists():
        shutil.rmtree(eos_tmp_dir)
        removed.append(str(eos_tmp_dir))
    for bname in ("bundle.tar.gz", "bundle_subtail.tar.gz"):
        bundle = stage_dir / bname
        if bundle.is_file():
            bundle.unlink()
            removed.append(str(bundle))
    return {"status": "cleaned", "removed": removed}


# ---------------------------------------------------------------------------
# 6. CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Stage 231 HTCondor Wave Launcher, Merger & Cleaner")
    ap.add_argument(
        "--wave",
        required=True,
        choices=["wave0", "wave1a", "wave1b", "wave1c_loc", "wave1c_retrack", "wave1c_raw25", "wave2"],
    )
    ap.add_argument(
        "--dataset-split",
        required=True,
        choices=["mc", "data2224", "data2526"],
        help="MANDATORY separate invocation lock for mc vs data2224 vs data2526",
    )
    ap.add_argument(
        "--action",
        required=True,
        choices=["build_ext260", "build_overlay", "plan", "submit", "status", "merge", "cleanup"],
    )
    ap.add_argument("--schedds", nargs="*", default=None, help="Explicit subset of Tier-1 schedds")
    ap.add_argument("--locator-tsv-glob", default="", help="Locator TSV glob for wave1c_retrack")
    ap.add_argument("--ext260-root", default=str(DEFAULT_EXT260_ROOT), help="Path to FaserFieldTable_v2_ext260.root")
    ap.add_argument("--overlay-tarzst", default=str(DEFAULT_OVERLAY_TARZST), help="Path to Design C env_c_overlay_runtime.tar.zst")
    ap.add_argument("--use-local-overlay", action="store_true", help="Stage Design C stripped Env C overlay to worker $SCRATCH")
    ap.add_argument("--use-xaod-indexer", action="store_true", help="Enable Design A1 C++ xAOD target indexer + ExplicitROOT on data_xaod")
    ap.add_argument("--subshard-max-xaods", type=int, default=0, help="Design D: split dead wave1c_retrack jobs into <=N xAOD sub-shards on --resume")
    ap.add_argument("--exclude-live-condor", action="store_true", help="Fail-closed: exclude live condor_q jobs across all 8 Tier-1 schedds from --resume")
    ap.add_argument("--exclude-job-ids-file", default="", help="Optional file listing job_ids (1 per line) to exclude from --resume")
    ap.add_argument(
        "--job-flavour-override",
        default="",
        choices=["", "espresso", "microcentury", "longlunch", "workday", "tomorrow", "testmatch"],
        help="Optional HTCondor +JobFlavour override (e.g. longlunch for fast Design A1+C+D sub-shards)",
    )
    ap.add_argument("--material-map-2022", default=ROTATED_MATERIAL_MAP, help="Rotated material map for 2022 FASERNU-03")
    ap.add_argument("--resume", action="store_true", help="Submit ONLY missing+bad jobs from existing jobs_manifest.json")
    ap.add_argument("--skip-wave0-gate", action="store_true", help="Bypass Wave 0 merge_audit.json canary gate on submit")
    ap.add_argument("--stage-root", default=str(DEFAULT_STAGE_ROOT))
    ap.add_argument("--eos-tmp-root", default=str(DEFAULT_EOS_TMP_ROOT))
    ap.add_argument("--eos-vault-root", default=str(DEFAULT_EOS_VAULT_ROOT))
    return ap


def verify_wave0_canary_gate(stage_root: Path, dataset_split: str) -> None:
    """Fail-closed Gate B3: require verified Wave 0 merge_audit.json before submitting Wave 1/2."""
    w0_audit = stage_root / "wave0" / dataset_split / "merge_audit.json"
    if not w0_audit.is_file():
        raise RuntimeError(
            f"WAVE 0 CANARY GATE BLOCKED: missing {w0_audit} (complete & merge wave0/{dataset_split} "
            "first, or pass --skip-wave0-gate explicitly!)"
        )
    ma = json.loads(w0_audit.read_text(encoding="utf-8"))
    if ma.get("status") != "merged" or int(ma.get("blinding_leaked_data_2526", -1)) != 0:
        raise RuntimeError(f"WAVE 0 CANARY GATE BLOCKED: invalid merge_audit.json in {w0_audit}: {ma}")


RESUME_RECONCILE_FIELDS: tuple[str, ...] = (
    "geom",
    "cond",
    "material_map",
    "nevents",
    "disable_pre_ckf_gate",
    "use_genie_weights",
    "use_fluka_weights",
    "use_ext260",
    "stratum",
    "nh_pid",
)


def _validate_wave_dataset_split(wave: str, dataset_split: str) -> None:
    """Fail-closed wave vs dataset_split compatibility lock (runs on both fresh and --resume)."""
    if wave in ("wave1a", "wave1b", "wave2") and dataset_split != "mc":
        print(f"[FATAL BLINDING LOCK] {wave} forbids --dataset-split {dataset_split!r}", file=sys.stderr)
        sys.exit(2)
    if wave in ("wave1c_loc", "wave1c_retrack") and dataset_split not in ("data2224", "data2526"):
        print(f"[FATAL BLINDING LOCK] {wave} forbids --dataset-split {dataset_split!r}", file=sys.stderr)
        sys.exit(2)
    if wave == "wave1c_raw25" and dataset_split != "data2526":
        print(f"[FATAL BLINDING LOCK] {wave} forbids --dataset-split {dataset_split!r}", file=sys.stderr)
        sys.exit(2)


def _reconcile_resume_jobs(
    wave: str,
    dataset_split: str,
    jobs: list[dict[str, Any]],
    submit_job_ids: set[str],
    *,
    mat_map_2022: str = ROTATED_MATERIAL_MAP,
) -> list[dict[str, Any]]:
    """Reconcile mutable config fields on pending (--resume) jobs without altering completed jobs."""
    for j in jobs:
        assert_job_matches_split(j, dataset_split)
    if not submit_job_ids:
        return []

    diffs: list[dict[str, Any]] = []
    if wave == "wave1c_retrack":
        for j in jobs:
            jid = str(j.get("job_id", ""))
            if jid not in submit_job_ids:
                continue
            fg, fc, fm = _geom_cond_mat_for_data_run(int(j["run"]), mat_map_2022=mat_map_2022)
            for field, fval in (("geom", fg), ("cond", fc), ("material_map", fm)):
                if j.get(field) != fval:
                    old_v = j.get(field)
                    j[field] = fval
                    diffs.append({"job_id": jid, "field": field, "old": old_v, "new": fval})
                    print(f"[resume-reconcile] {jid}.{field}: {old_v!r} -> {fval!r}", file=sys.stderr)
            raw_inputs = list(j.get("inputs", []))
            kept_inputs = [
                p for p in raw_inputs if Path(p).name not in KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS
            ]
            skipped_inputs = [
                Path(p).name for p in raw_inputs if Path(p).name in KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS
            ]
            if skipped_inputs:
                if not kept_inputs:
                    raise RuntimeError(
                        f"All xAOD inputs for {jid} are in KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS: {skipped_inputs}"
                    )
                j["inputs"] = kept_inputs
                j["allow_partial_slice"] = True
                diffs.append(
                    {"job_id": jid, "field": "inputs", "skipped_corrupt_official_xaods": skipped_inputs}
                )
                print(
                    f"[resume-reconcile] {jid}.inputs: skipped {len(skipped_inputs)} corrupt/offline official xAOD(s): {skipped_inputs}",
                    file=sys.stderr,
                )
        return diffs

    if wave == "wave0":
        fresh_jobs = build_wave0_jobs(dataset_split, mat_map_2022=mat_map_2022)
    elif wave == "wave1a":
        fresh_jobs = build_wave1a_jobs()
    elif wave == "wave1b":
        fresh_jobs = build_wave1b_jobs()
    elif wave == "wave1c_loc":
        fresh_jobs = build_wave1c_loc_jobs(dataset_split)
    elif wave == "wave1c_raw25":
        fresh_jobs = build_wave1c_raw25_jobs()
    elif wave == "wave2":
        fresh_jobs = build_wave2_jobs()
    else:
        raise ValueError(wave)

    fresh_by_id = {str(fj["job_id"]): fj for fj in fresh_jobs}
    for j in jobs:
        jid = str(j.get("job_id", ""))
        if jid not in submit_job_ids:
            continue
        fj = fresh_by_id.get(jid)
        if fj is None:
            continue
        for field in RESUME_RECONCILE_FIELDS:
            if field in fj and j.get(field) != fj[field]:
                old_v = j.get(field)
                j[field] = fj[field]
                diffs.append({"job_id": jid, "field": field, "old": old_v, "new": fj[field]})
                print(f"[resume-reconcile] {jid}.{field}: {old_v!r} -> {fj[field]!r}", file=sys.stderr)
    return diffs


def query_live_condor_job_ids(schedds: Sequence[str], valid_job_ids: set[str]) -> set[str]:
    """Fail-closed query of active HTCondor jobs (Idle/Running/Held/Transferring/Suspended) across Tier-1 schedds."""
    live: set[str] = set()
    for s_name in schedds:
        res = subprocess.run(
            ["condor_q", "-name", s_name, "-af", "JobStatus", "Args"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"FAIL-CLOSED LIVE-CONDOR CHECK: condor_q failed on {s_name} (rc={res.returncode}): "
                f"{res.stderr.strip()}"
            )
        for line in res.stdout.splitlines():
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            try:
                st = int(parts[0])
            except ValueError:
                continue
            # 1=Idle, 2=Running, 5=Held, 6=TransferringOutput, 7=Suspended (exclude 3=Removed, 4=Completed)
            if st in (1, 2, 5, 6, 7):
                jid = parts[1].strip("\"'")
                if jid in valid_job_ids:
                    live.add(jid)
    return live


def build_collision_free_subshards(
    jobs: list[dict[str, Any]],
    *,
    done_ids: set[str],
    missing_ids: set[str],
    bad_ids: set[str],
    live_ids: set[str],
    subshard_max_xaods: int,
    dataset_split: str,
    mat_map_2022: str = ROTATED_MATERIAL_MAP,
) -> tuple[list[dict[str, Any]], set[str], dict[str, Any], set[str]]:
    """Design D: Replace ONLY dead wave1c_retrack jobs with <=subshard_max_xaods sub-shards; preserve done+live verbatim."""
    if subshard_max_xaods <= 0:
        raise ValueError(f"subshard_max_xaods must be > 0, got {subshard_max_xaods}")
    all_ids = {str(j["job_id"]) for j in jobs}
    if len(all_ids) != len(jobs):
        raise RuntimeError("Duplicate job_id found in existing jobs_manifest.json")

    live_in_wave = set(live_ids) & all_ids
    dead_ids = (set(missing_ids) | set(bad_ids)) - live_in_wave
    preserved_ids = all_ids - dead_ids
    if not dead_ids.isdisjoint(done_ids) or not dead_ids.isdisjoint(live_in_wave):
        raise RuntimeError("INTERNAL ERROR: dead_ids overlaps done_ids or live_ids!")

    next_fseq = max((int(j.get("file_seq", 0)) for j in jobs), default=-1) + 1
    updated_jobs: list[dict[str, Any]] = []
    new_submit_ids: set[str] = set()
    reconciled_diffs: list[dict[str, Any]] = []
    n_split_parents = 0
    n_kept_unsplit_dead = 0

    for j in jobs:
        jid = str(j["job_id"])
        if jid not in dead_ids:
            updated_jobs.append(j)
            continue

        # Reconcile mutable config & filter known corrupt/offline official EOS xAODs on dead jobs
        j_work = dict(j)
        fg, fc, fm = _geom_cond_mat_for_data_run(int(j_work["run"]), mat_map_2022=mat_map_2022)
        for field, fval in (("geom", fg), ("cond", fc), ("material_map", fm)):
            if j_work.get(field) != fval:
                old_v = j_work.get(field)
                j_work[field] = fval
                reconciled_diffs.append({"job_id": jid, "field": field, "old": old_v, "new": fval})
                print(f"[subshard-reconcile] {jid}.{field}: {old_v!r} -> {fval!r}", file=sys.stderr)

        raw_inputs = list(j_work.get("inputs", []))
        kept_inputs = [p for p in raw_inputs if Path(p).name not in KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS]
        skipped_inputs = [Path(p).name for p in raw_inputs if Path(p).name in KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS]
        if skipped_inputs:
            if not kept_inputs:
                raise RuntimeError(f"All xAOD inputs for dead job {jid} are corrupt/offline: {skipped_inputs}")
            j_work["allow_partial_slice"] = True
            reconciled_diffs.append({"job_id": jid, "field": "inputs", "skipped_corrupt_official_xaods": skipped_inputs})
            print(f"[subshard-reconcile] {jid}.inputs: skipped {len(skipped_inputs)} corrupt/offline xAOD(s): {skipped_inputs}", file=sys.stderr)

        if len(kept_inputs) > subshard_max_xaods:
            n_split_parents += 1
            for k, start in enumerate(range(0, len(kept_inputs), subshard_max_xaods)):
                chunk = kept_inputs[start:start + subshard_max_xaods]
                sub_jid = f"{jid}_s{k:02d}"
                if sub_jid in preserved_ids or sub_jid in new_submit_ids:
                    raise RuntimeError(f"Sub-shard job_id collision: {sub_jid}")
                if next_fseq >= (1 << 18):
                    raise RuntimeError(f"file_seq overflow (>= 2^18 = 262144) allocating {sub_jid}: {next_fseq}")
                sub_j = dict(j_work)
                sub_j["job_id"] = sub_jid
                sub_j["file_seq"] = int(next_fseq)
                sub_j["inputs"] = chunk
                sub_j["is_subshard"] = True
                sub_j["parent_job_id"] = jid
                next_fseq += 1
                updated_jobs.append(sub_j)
                new_submit_ids.add(sub_jid)
        else:
            n_kept_unsplit_dead += 1
            j_work["inputs"] = kept_inputs
            j_work["is_subshard"] = bool(j_work.get("is_subshard", False))
            updated_jobs.append(j_work)
            new_submit_ids.add(jid)

    # Hard post-construction uniqueness & blinding invariants
    new_all_ids = [str(j["job_id"]) for j in updated_jobs]
    if len(set(new_all_ids)) != len(new_all_ids):
        raise RuntimeError("SUBSHARD INTEGRITY ERROR: duplicate job_id after sub-sharding!")
    ds_fseq = [(int(j.get("dataset_id", 0)), int(j.get("file_seq", 0))) for j in updated_jobs]
    if len(set(ds_fseq)) != len(ds_fseq):
        raise RuntimeError("SUBSHARD INTEGRITY ERROR: duplicate (dataset_id, file_seq) after sub-sharding!")
    for j in updated_jobs:
        assert_job_matches_split(j, dataset_split)

    report = {
        "n_orig_jobs": len(jobs),
        "n_done_preserved": len(done_ids),
        "n_live_excluded": len(live_in_wave),
        "n_dead_replaced": len(dead_ids),
        "n_dead_split_parents": n_split_parents,
        "n_dead_kept_unsplit": n_kept_unsplit_dead,
        "n_new_subshards_to_submit": len(new_submit_ids),
        "n_updated_jobs_total": len(updated_jobs),
        "max_file_seq": max((int(j.get("file_seq", 0)) for j in updated_jobs), default=-1),
        "reconciled_diffs": reconciled_diffs,
    }
    return updated_jobs, new_submit_ids, report, dead_ids


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()
    stage_root = Path(args.stage_root).expanduser()
    eos_tmp_root = Path(args.eos_tmp_root)
    stage_dir = stage_root / args.wave / args.dataset_split
    eos_tmp_dir = eos_tmp_root / args.wave / args.dataset_split
    eos_vault_dir = Path(args.eos_vault_root)

    if args.action == "build_ext260":
        from submit_s230_condor import build_extended_fieldmap
        target_p = Path(args.ext260_root).expanduser().resolve()
        if target_p.parent.name == "MagneticFieldMaps" and target_p.name == "FaserFieldTable_v2_ext260.root":
            res = build_extended_fieldmap(target_p.parent.parent)
        else:
            res = build_extended_fieldmap(DEFAULT_CACHE_DIR)
            built_p = DEFAULT_CACHE_DIR / "MagneticFieldMaps" / "FaserFieldTable_v2_ext260.root"
            if not built_p.is_file():
                raise FileNotFoundError(f"build_extended_fieldmap did not produce {built_p}")
            target_p.parent.mkdir(parents=True, exist_ok=True)
            tmp_cp = target_p.with_name(f".tmp_{target_p.name}.{os.getpid()}")
            shutil.copy2(built_p, tmp_cp)
            os.replace(tmp_cp, target_p)
            res = dict(res) if isinstance(res, dict) else {"result": res}
            res["copied_to"] = str(target_p)
        if not target_p.is_file():
            raise FileNotFoundError(f"Expected ext260 field map missing after build: {target_p}")
        print(json.dumps(res, indent=2))
        return 0
    if args.action == "build_overlay":
        res = build_env_c_overlay_tarball(Path(args.overlay_tarzst).expanduser())
        print(json.dumps(res, indent=2))
        return 0
    if args.action == "status":
        print(json.dumps(status_wave(stage_dir, eos_tmp_dir), indent=2))
        return 0
    if args.action == "merge":
        res = merge_wave(stage_dir, eos_tmp_dir, eos_vault_dir, args.wave, args.dataset_split)
        print(json.dumps(res, indent=2))
        return 0
    if args.action == "cleanup":
        res = cleanup_wave(stage_dir, eos_tmp_dir, eos_tmp_root=eos_tmp_root)
        print(json.dumps(res, indent=2))
        return 0

    _validate_wave_dataset_split(args.wave, args.dataset_split)

    submit_job_ids: set[str] | None = None
    reconciled_diffs: list[dict[str, Any]] = []
    subshard_report: dict[str, Any] = {}
    subtail_mode = False
    stale_dead_ids: set[str] = set()
    done_ids_snapshot: set[str] = set()
    live_ids_snapshot: set[str] = set()

    if args.subshard_max_xaods < 0:
        raise ValueError(f"--subshard-max-xaods must be >= 0, got {args.subshard_max_xaods}")
    if args.subshard_max_xaods > 0:
        if not args.resume or args.wave != "wave1c_retrack":
            raise ValueError("--subshard-max-xaods is only supported with --wave wave1c_retrack --resume")
        if not args.exclude_live_condor and not str(args.exclude_job_ids_file or "").strip():
            raise ValueError(
                "--subshard-max-xaods > 0 requires --exclude-live-condor or --exclude-job-ids-file "
                "(prevents accidental replacement of live running Condor jobs!)"
            )

    if args.resume:
        manifest_path = stage_dir / "jobs_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"--resume requires existing {manifest_path}")
        jobs = json.loads(manifest_path.read_text(encoding="utf-8"))
        all_manifest_ids = {str(j["job_id"]) for j in jobs}

        # Anti-TOCTOU ordering (MED-1): query live Condor jobs STRICTLY BEFORE status_wave()!
        # If a live job finishes stage-out & exits Condor in between, it is already in live_ids
        # (excluded from dead_ids); if it finished before, status_wave() sees it as done (excluded too).
        live_ids: set[str] = set()
        if args.exclude_live_condor:
            live_ids |= query_live_condor_job_ids(HEALTHY_TIER1_SCHEDDS, all_manifest_ids)
        if args.exclude_job_ids_file:
            ex_p = Path(args.exclude_job_ids_file).expanduser()
            if not ex_p.is_file():
                raise FileNotFoundError(f"Missing --exclude-job-ids-file: {ex_p}")
            for ln in ex_p.read_text(encoding="utf-8").splitlines():
                tok = ln.strip()
                if tok and not tok.startswith("#"):
                    live_ids.add(tok)
        live_ids_snapshot = live_ids & all_manifest_ids

        st_info = status_wave(stage_dir, eos_tmp_dir)
        missing_set = set(st_info["missing_ids"])
        bad_set = set(st_info["bad_ids"])
        done_ids_snapshot = all_manifest_ids - missing_set - bad_set

        if args.subshard_max_xaods > 0:
            subtail_mode = True
            jobs, submit_job_ids, subshard_report, stale_dead_ids = build_collision_free_subshards(
                jobs,
                done_ids=done_ids_snapshot,
                missing_ids=missing_set,
                bad_ids=bad_set,
                live_ids=live_ids_snapshot,
                subshard_max_xaods=int(args.subshard_max_xaods),
                dataset_split=args.dataset_split,
                mat_map_2022=args.material_map_2022,
            )
            reconciled_diffs = list(subshard_report.get("reconciled_diffs", []))
        else:
            submit_job_ids = (missing_set | bad_set) - live_ids_snapshot
            reconciled_diffs = _reconcile_resume_jobs(
                args.wave, args.dataset_split, jobs, submit_job_ids, mat_map_2022=args.material_map_2022
            )
    elif args.wave == "wave0":
        jobs = build_wave0_jobs(args.dataset_split, mat_map_2022=args.material_map_2022)
    elif args.wave == "wave1a":
        jobs = build_wave1a_jobs()
    elif args.wave == "wave1b":
        jobs = build_wave1b_jobs()
    elif args.wave == "wave1c_loc":
        jobs = build_wave1c_loc_jobs(args.dataset_split)
    elif args.wave == "wave1c_retrack":
        jobs = build_wave1c_retrack_jobs(
            args.dataset_split, args.locator_tsv_glob, mat_map_2022=args.material_map_2022
        )
    elif args.wave == "wave1c_raw25":
        jobs = build_wave1c_raw25_jobs()
    elif args.wave == "wave2":
        jobs = build_wave2_jobs()
    else:
        raise ValueError(args.wave)

    ext260_path = Path(args.ext260_root).expanduser()
    overlay_path = Path(args.overlay_tarzst).expanduser()
    # Auto-enable Design A1 + Design C for subtail mode (or when explicitly requested)
    use_local_ov = bool(args.use_local_overlay or subtail_mode)
    use_xaod_idx = bool(args.use_xaod_indexer or subtail_mode)

    if args.action == "plan":
        schedds = query_healthy_tier1_schedds(args.schedds, live_check=False) if args.schedds else list(HEALTHY_TIER1_SCHEDDS)
        res = submit_striped(
            stage_dir, eos_tmp_dir, args.wave, args.dataset_split, jobs,
            schedds=schedds, dry_run=True, ext260_root=ext260_path,
            submit_job_ids=submit_job_ids,
            use_local_overlay=use_local_ov,
            overlay_tarzst=overlay_path,
            use_xaod_indexer=use_xaod_idx,
            job_flavour_override=str(args.job_flavour_override),
            subtail_mode=subtail_mode,
        )
    else:
        if args.wave != "wave0" and not args.skip_wave0_gate:
            verify_wave0_canary_gate(stage_root, args.dataset_split)
        schedds = query_healthy_tier1_schedds(args.schedds, live_check=True)
        if subtail_mode and submit_job_ids:
            # Verify indexer & overlay readiness BEFORE touching manifest backup or stale EOS artifacts (HIGH-1)
            idx_bin_pre = DEFAULT_BUILD_CPP_DIR / "s231_xaod_target_indexer"
            if use_xaod_idx and not (idx_bin_pre.is_file() and os.access(idx_bin_pre, os.X_OK)):
                raise FileNotFoundError(
                    f"Missing compiled C++ xAOD target indexer: {idx_bin_pre} (run build_s231_cpp.sh first!)"
                )
            if use_local_ov and not (overlay_path.is_file() and overlay_path.stat().st_size > 0):
                build_env_c_overlay_tarball(overlay_path)
            # Atomic backup of pre-subshard manifest (never clobbers existing backup)
            orig_m = stage_dir / "jobs_manifest.json"
            bak_m = stage_dir / "jobs_manifest.pre_subshard.json"
            if orig_m.is_file() and not bak_m.is_file():
                tmp_bak = bak_m.with_name(f".tmp_{bak_m.name}.{os.getpid()}")
                try:
                    shutil.copy2(orig_m, tmp_bak)
                    os.replace(tmp_bak, bak_m)
                finally:
                    if tmp_bak.exists():
                        tmp_bak.unlink()
            for djid in sorted(stale_dead_ids):
                if djid in done_ids_snapshot or djid in live_ids_snapshot:
                    raise RuntimeError(f"SAFETY ABORT: refusing to clean done/live job {djid}!")
                for stale_p in (
                    eos_tmp_dir / "shards" / f"shard_{djid}.root",
                    eos_tmp_dir / "audits" / f"{djid}_audit.json",
                ):
                    if stale_p.is_file():
                        stale_p.unlink()
        res = submit_striped(
            stage_dir, eos_tmp_dir, args.wave, args.dataset_split, jobs,
            schedds=schedds, dry_run=False, ext260_root=ext260_path,
            submit_job_ids=submit_job_ids,
            use_local_overlay=use_local_ov,
            overlay_tarzst=overlay_path,
            use_xaod_indexer=use_xaod_idx,
            job_flavour_override=str(args.job_flavour_override),
            subtail_mode=subtail_mode,
        )
    if args.resume:
        res["reconciled_diffs"] = reconciled_diffs
    if subshard_report:
        res["subshard_report"] = subshard_report
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
