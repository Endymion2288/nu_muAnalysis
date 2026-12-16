#!/usr/bin/env python3
"""
submit_s226_4st_pilot_condor.py — Stage 226 WP4 HTCondor Submitter, Single-Core Merger,
and EOS Temp Cleaner for Real Matched-Event 4-Station Geometry Rotation
(`exp_stage16_kf_merge_fix`) vs 3-Station (`WithoutIFT`) Pilot on MC24 GENIE + FLUKA RDOs.

Strict Invariants (Stage 226 Blueprint §1, §2.4, Checklist A-WP4):
  1. MC-Only Blinding Lock:
       - Hard-asserts `--isMC` ONLY across job builder, worker runner, reducer, and merger.
       - ONLY the 6 verified MC24 GENIE `s0014` runs (`200082, 200083, 200089, 200093,
         200094, 200100`) and 3 verified MC24 FLUKA `s0013` runs (`210012, 210013, 210016`)
         are permitted; ZERO real colliding Data RDOs anywhere.
  2. Pristine Env C (Athena 24.0.41 + Stage 16B 5-pkg overlay `742494d5`) &
     Pristine Env A (`LCG_109` gcc15) Worker Isolation:
       - Clears ALL `LD_LIBRARY_PATH / PYTHONPATH / ROOTSYS / WorkDir* / Calypso*` vars
         before `asetup Athena,24.0.41` -> `TIER3_CALYPSO_RUN` -> `exp_stage16_kf_merge_fix`.
       - Hard-asserts `libFaserActsGeometry.so`, `libFaserActsGeometryLib.so`,
         `libFaserActsKalmanFilter.so`, `libNtupleDumper.so`, `libTrkAlgorithms.so` ALL
         resolve FIRST under `exp_stage16_kf_merge_fix/run/lib`.
  3. Exact Athena Flags, PoolSvc UAF Guard & Log Assertions:
       - `faser_reco.py "$LOCAL_RDO" --isMC --geom TI12MC04 --skip "$SKIP" --nevents "$NEV"
         --geometryRotation --materialMap RotatedInput`
         + asserts `"GeometryRotation is: true"` AND
         `"material-maps-fasernu04-complete-rotated-rowmajor.json"`.
       - `rm -f PoolFileCatalog.xml*` BEFORE EVERY `faser_ntuple_maker.py` call
         (`--CKFTrackType merge` AND `--useIFT --CKFTrackType merge`), asserting
         `"MergeTracksAlg::finalize()"` in BOTH logs.
  4. Zero xAODs on EOS & Immediate Scratch/EOS Hygiene:
       - `*-xAOD.root`, staged `$LOCAL_RDO`, `PoolFileCatalog.xml*`, and intermediate
         `phys_{3st,4st}_merge.root` are deleted on worker `$SCRATCH`.
       - ONLY compact Zstd-9 `shard_<job_id>.root` (< 5 MB) + `<job_id>_summary.json`
         stage out atomically (`--posc`, ROOT first, JSON second) to
         `ntuples/stage226_4st_pilot_tmp/`.
       - Explicit `MeV -> GeV` (`* 1e-3`) on `Track_p0/px0/py0/pz0`.
       - Local `--merge` uses strict 1-core `hadd` to
         `/tmp/xcheng_s226_cache/s226_4st_pilot_merged.root` and `--cleanup-eos-tmp`
         immediately deletes `ntuples/stage226_4st_pilot_tmp/`.
  5. HTCondor Hygiene:
       - Staging dir: `~/condor/nu_muAnalysis/stage226_study/georot_4st_pilot/<batch>/`.
       - `request_cpus = 1`, `request_memory = 3800 MB`, `request_disk = 12 GB`,
         `+JobFlavour = "workday"`, `AlmaLinux9`, `MY.SendCredential = True`, `max_retries = 2`.
       - XRootD 5.9.1 anti-deadlock env: `XRD_PARALLELEVTLOOP=1`,
         `XRD_SUBSTREAMSPERCHANNEL=1`, `XRD_STREAMTIMEOUT=600`, `unset XRD_READAHEAD`.
       - `--schedd auto` hard-excludes `bigbird20.cern.ch` and `bigbird21.cern.ch`.
       - FULL `jobs` list always packed into `bundle.tar.gz`.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from condor_schedd_utils import (  # noqa: E402
    DEFAULT_CONDOR_ROOT,
    LCG_CPU_VIEW_SETUP,
    build_condor_submit_cmd,
    build_condor_submit_env,
    format_condor_q_hint,
    resolve_condor_dir,
)

# ---------------------------------------------------------------------------
# 1. Locked Constants, Paths, and Verified MC24 Pilot Table (§2.4.2)
# ---------------------------------------------------------------------------

REPO_DIR = Path("/eos/home-x/xcheng/FASER/nu_muAnalysis")
DEFAULT_CONDOR_DIR = DEFAULT_CONDOR_ROOT / "stage226_study" / "georot_4st_pilot"
DEFAULT_EOS_SUBDIR = "ntuples/stage226_4st_pilot_tmp"
DEFAULT_CACHE_DIR = Path("/tmp/xcheng_s226_cache")
DEFAULT_MERGED_ROOT_NAME = "s226_4st_pilot_merged.root"
DEFAULT_CANARY_MERGED_ROOT_NAME = "s226_4st_pilot_canary_merged.root"

# Frozen Athena 24.0.41 + Stage 16B 5-package overlay paths (§2.4.3)
ASETUP_FASER = "/eos/home-x/xcheng/FASER/calypso/asetup.faser"
TIER3_CALYPSO_RUN = (
    "/eos/home-x/xcheng/FASER/geoRotation_test_results/"
    "sazhang_combined_mr/builds/feat_georotation_tracking_mr/run"
)
STAGE16_OVERLAY_RUN = (
    "/eos/home-x/xcheng/FASER/geoRotation_test_results/"
    "stage16_matrix/builds/exp_stage16_kf_merge_fix/run"
)

# Hard-excluded schedds (Stage 226 §1.3 & Checklist A-WP4)
EXCLUDED_SCHEDDS: frozenset[str] = frozenset(
    {
        "bigbird20.cern.ch",
        "bigbird21.cern.ch",
    }
)

# MC-Only Blinding Lock: ONLY these 6 GENIE s0014 + 3 FLUKA s0013 runs are allowed!
ALLOWED_GENIE_RUNS: frozenset[int] = frozenset({200082, 200083, 200089, 200093, 200094, 200100})
ALLOWED_FLUKA_RUNS: frozenset[int] = frozenset({210012, 210013, 210016})
ALLOWED_MC_RUNS: frozenset[int] = ALLOWED_GENIE_RUNS | ALLOWED_FLUKA_RUNS

FORBIDDEN_DATA_TOKENS: tuple[str, ...] = (
    "/phys/",
    "/data22",
    "/data23",
    "/data24",
    "/data25",
    "/data26",
    "physics_Main",
    "/2022/",
    "/2023/",
    "/2024/",
    "/2025/",
    "/2026/",
    "Faser-Physics",
)

# Exact 44-job pilot table from Blueprint §2.4.2 (34 GENIE + 10 FLUKA)
GENIE_PILOT_SPECS: tuple[dict[str, Any], ...] = (
    {
        "run": 200082,
        "label": "genie_22_23_epos_pi",
        "rdo_glob": "/eos/experiment/fasernu-data0/faser/sim/mc24/genie/200082/rdo/s0014/*.root",
        "n_files": 6,
        "nevents": 10000,
    },
    {
        "run": 200083,
        "label": "genie_22_23_epos_k",
        "rdo_glob": "/eos/experiment/fasernu-data0/faser/sim/mc24/genie/200083/rdo/s0014/*.root",
        "n_files": 8,
        "nevents": 10000,
    },
    {
        "run": 200089,
        "label": "genie_22_23_charm_c",
        "rdo_glob": "/eos/experiment/fasernu-data0/faser/sim/mc24/genie/200089/rdo/s0014/*.root",
        "n_files": 4,
        "nevents": 10000,
    },
    {
        "run": 200093,
        "label": "genie_24x_epos_pi",
        "rdo_glob": "/eos/experiment/fasernu-data0/faser/sim/mc24/genie/200093/rdo/s0014/*.root",
        "n_files": 5,
        "nevents": 10000,
    },
    {
        "run": 200094,
        "label": "genie_24x_epos_k",
        "rdo_glob": "/eos/experiment/fasernu-data0/faser/sim/mc24/genie/200094/rdo/s0014/*.root",
        "n_files": 7,
        "nevents": 10000,
    },
    {
        "run": 200100,
        "label": "genie_24x_charm_c",
        "rdo_glob": "/eos/experiment/fasernu-data0/faser/sim/mc24/genie/200100/rdo/s0014/*.root",
        "n_files": 4,
        "nevents": 10000,
    },
)

FLUKA_PILOT_SPECS: tuple[dict[str, Any], ...] = (
    {
        "run": 210012,
        "label": "fluka_2023_exp001",
        "rdo_glob": "/eos/experiment/faser/data0/sim/mc24/fluka/210012/rdo/s0013/*.root",
        "file_idx": 0,
        "skips": (0, 50000, 100000, 150000),
        "nevents": 50000,
    },
    {
        "run": 210013,
        "label": "fluka_m160urad_rock",
        "rdo_glob": "/eos/experiment/faser/data0/sim/mc24/fluka/210013/rdo/s0013/*.root",
        "file_idx": 0,
        "skips": (0, 50000, 100000, 150000),
        "nevents": 50000,
    },
    {
        "run": 210016,
        "label": "fluka_hilumi_exp001",
        "rdo_glob": "/eos/experiment/faser/data0/sim/mc24/fluka/210016/rdo/s0013/*.root",
        "file_idx": 0,
        "skips": (0, 50000),
        "nevents": 50000,
    },
)

CANARY_JOB_IDS: tuple[str, str] = (
    "genie_200083_f00_s0",
    "fluka_210013_f00_s0",
)

EXPECTED_CANARY_JOBS = 2
EXPECTED_FULL_JOBS = 44


# ---------------------------------------------------------------------------
# 2. XRootD, MC-Only Blinding Lock & Schedd Auto-Selection (Excl. bigbird20/21)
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


def assert_mc_only_job(job: dict[str, Any]) -> None:
    """Fail-closed MC-only blinding lock (Stage 226 §1.1 & Checklist A-WP4)."""
    if job.get("is_mc") is not True:
        raise RuntimeError(f"BLINDING VIOLATION: job {job.get('job_id')!r} has is_mc != True")
    run = int(job["run"])
    is_fluka = int(job["is_fluka"])
    rdo_path = str(job["rdo_path"])

    for tok in FORBIDDEN_DATA_TOKENS:
        if tok in rdo_path:
            raise RuntimeError(
                f"BLINDING VIOLATION: forbidden real-Data token {tok!r} in RDO path {rdo_path!r}"
            )
    if is_fluka == 0:
        if run not in ALLOWED_GENIE_RUNS:
            raise RuntimeError(f"BLINDING VIOLATION: GENIE run {run} not in {sorted(ALLOWED_GENIE_RUNS)}")
        expected_prefix = f"/eos/experiment/fasernu-data0/faser/sim/mc24/genie/{run}/rdo/s0014/"
        if not rdo_path.startswith(expected_prefix):
            raise RuntimeError(
                f"BLINDING VIOLATION: GENIE RDO {rdo_path!r} outside {expected_prefix!r}"
            )
    elif is_fluka == 1:
        if run not in ALLOWED_FLUKA_RUNS:
            raise RuntimeError(f"BLINDING VIOLATION: FLUKA run {run} not in {sorted(ALLOWED_FLUKA_RUNS)}")
        expected_prefix = f"/eos/experiment/faser/data0/sim/mc24/fluka/{run}/rdo/s0013/"
        if not rdo_path.startswith(expected_prefix):
            raise RuntimeError(
                f"BLINDING VIOLATION: FLUKA RDO {rdo_path!r} outside {expected_prefix!r}"
            )
    else:
        raise RuntimeError(f"BLINDING VIOLATION: invalid is_fluka={is_fluka} for {job.get('job_id')!r}")

    if str(job.get("geom", "")) != "TI12MC04":
        raise RuntimeError(f"Invalid geometry tag {job.get('geom')!r}; expected 'TI12MC04'")
    if int(job.get("nevents", 0)) <= 0 or int(job.get("skip", -1)) < 0:
        raise RuntimeError(f"Invalid skip/nevents in job {job.get('job_id')!r}")


def pick_best_schedd_excluding(
    requested: str = "auto",
    excluded: frozenset[str] = EXCLUDED_SCHEDDS,
    max_duty: float = 0.70,
    timeout_sec: int = 10,
) -> str | None:
    """Resolve an HTCondor schedd while hard-excluding `bigbird20.cern.ch` and `bigbird21.cern.ch`."""
    req = (requested or "").strip()
    if not req or req.lower() == "default":
        return None
    if req.lower() != "auto":
        if req in excluded or f"{req}.cern.ch" in excluded:
            raise ValueError(
                f"Refusing excluded schedd {req!r} (excluded: {sorted(excluded)})"
            )
        return req

    cmd = [
        "condor_status",
        "-schedd",
        "-af",
        "Name",
        "TotalIdleJobs",
        "TotalRunningJobs",
        "RecentDaemonCoreDutyCycle",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
    except (OSError, subprocess.SubprocessError) as exc:
        print(
            f"[s226-4st] WARNING: condor_status failed ({exc}); falling back to default schedd.",
            file=sys.stderr,
        )
        return None

    if res.returncode != 0:
        print(
            f"[s226-4st] WARNING: condor_status rc={res.returncode}; falling back to default schedd.",
            file=sys.stderr,
        )
        return None

    candidates: list[tuple[float, float, str]] = []
    for raw_line in res.stdout.splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 4:
            continue
        name = parts[0]
        if not re.fullmatch(r"bigbird\d+\.cern\.ch", name):
            continue
        if name in excluded:
            continue
        try:
            idle = float(parts[1])
            running = float(parts[2])
            duty = float(parts[3])
        except ValueError:
            continue
        if not (math.isfinite(idle) and math.isfinite(running) and math.isfinite(duty)):
            continue
        if idle < 0.0 or running < 0.0 or duty < 0.0 or duty >= max_duty:
            continue
        score = idle + 0.25 * running
        candidates.append((score, duty, name))

    if not candidates:
        print(
            f"[s226-4st] WARNING: no healthy non-excluded bigbird*.cern.ch schedd found "
            f"(excluded={sorted(excluded)}, duty<{max_duty:.2f}); falling back to default.",
            file=sys.stderr,
        )
        return None

    candidates.sort()
    chosen = candidates[0][2]
    assert chosen not in excluded
    return chosen


def build_pilot_jobs(*, canary_only: bool = False) -> list[dict[str, Any]]:
    """Build deterministic 44-job MC24 pilot plan (or 2-job canary subset) from EOS RDOs."""
    all_jobs: list[dict[str, Any]] = []

    for spec in GENIE_PILOT_SPECS:
        run = int(spec["run"])
        matched = sorted(glob.glob(spec["rdo_glob"]))
        n_req = int(spec["n_files"])
        if len(matched) < n_req:
            raise FileNotFoundError(
                f"Expected >= {n_req} GENIE RDOs for run {run} ({spec['rdo_glob']}), found {len(matched)}"
            )
        for fidx, rdo_path in enumerate(matched[:n_req]):
            job = {
                "job_id": f"genie_{run}_f{fidx:02d}_s0",
                "sample": "genie",
                "label": spec["label"],
                "run": run,
                "is_mc": True,
                "is_fluka": 0,
                "geom": "TI12MC04",
                "file_idx": fidx,
                "rdo_path": rdo_path,
                "rdo_url": to_xrootd_url(rdo_path),
                "skip": 0,
                "nevents": int(spec["nevents"]),
                "rdo_bytes": int(os.path.getsize(rdo_path)) if os.path.isfile(rdo_path) else 0,
            }
            assert_mc_only_job(job)
            all_jobs.append(job)

    for spec in FLUKA_PILOT_SPECS:
        run = int(spec["run"])
        matched = sorted(glob.glob(spec["rdo_glob"]))
        fidx = int(spec["file_idx"])
        if len(matched) <= fidx:
            raise FileNotFoundError(
                f"Expected >= {fidx + 1} FLUKA RDOs for run {run} ({spec['rdo_glob']}), found {len(matched)}"
            )
        rdo_path = matched[fidx]
        rdo_bytes = int(os.path.getsize(rdo_path)) if os.path.isfile(rdo_path) else 0
        for skip in spec["skips"]:
            skip_k = int(skip) // 1000
            skip_tag = "s0" if skip == 0 else f"s{skip_k}k"
            job = {
                "job_id": f"fluka_{run}_f{fidx:02d}_{skip_tag}",
                "sample": "fluka",
                "label": spec["label"],
                "run": run,
                "is_mc": True,
                "is_fluka": 1,
                "geom": "TI12MC04",
                "file_idx": fidx,
                "rdo_path": rdo_path,
                "rdo_url": to_xrootd_url(rdo_path),
                "skip": int(skip),
                "nevents": int(spec["nevents"]),
                "rdo_bytes": rdo_bytes,
            }
            assert_mc_only_job(job)
            all_jobs.append(job)

    if len(all_jobs) != EXPECTED_FULL_JOBS:
        raise RuntimeError(f"Expected {EXPECTED_FULL_JOBS} full pilot jobs, built {len(all_jobs)}")

    if canary_only:
        by_id = {j["job_id"]: j for j in all_jobs}
        selected = [by_id[cid] for cid in CANARY_JOB_IDS]
        if len(selected) != EXPECTED_CANARY_JOBS:
            raise RuntimeError(f"Expected {EXPECTED_CANARY_JOBS} canary jobs, got {len(selected)}")
        return selected

    return all_jobs


# ---------------------------------------------------------------------------
# 3. Embedded Compact Shard Reducer (Runs Under Pristine Env A: LCG_109)
# ---------------------------------------------------------------------------

REDUCER_SCRIPT_SRC = r'''#!/usr/bin/env python3
"""
reduce_4st_pilot_shard.py — Single-Core Env A (LCG_109) Compact Zstd-9 Shard Reducer
for Stage 226 WP4 Matched 3ST vs 4ST Geometry Rotation Pilot.

Reads phys_3st_merge.root and phys_4st_merge.root (TTree "nt") generated from the SAME
xAOD, keeps events with (longTracks_3st > 0 || longTracks_4st > 0), selects the leading
long track (argmax_i Track_p0[i] among InStation1>0 && InStation2>0 && InStation3>0),
converts Track_p0/px0/py0/pz0 explicitly from MeV -> GeV (* 1e-3), and writes a compact
Zstd-9 ROOT tree `s226_4st_pilot` (< 5 MB/job) plus completion summary JSON.
"""

from __future__ import annotations

import os

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_k] = "1"

import argparse
from array import array
import json
import math
import statistics
import sys
import time
from pathlib import Path

import ROOT

MEV_TO_GEV = 1.0e-3
EXTRAP_SENTINEL_ABS = 1.0e5
K_MASK_ST1 = 0x03F000
K_MASK_ST2 = 0x000FC0
K_MASK_ST3 = 0x00003F
ALLOWED_GENIE_RUNS = {200082, 200083, 200089, 200093, 200094, 200100}
ALLOWED_FLUKA_RUNS = {210012, 210013, 210016}
ALLOWED_MC_RUNS = ALLOWED_GENIE_RUNS | ALLOWED_FLUKA_RUNS


def _safe_vec_val(vec, idx: int, default: float = float("nan")) -> float:
    if vec is None:
        return default
    try:
        if idx < 0 or idx >= len(vec):
            return default
        val = float(vec[idx])
        return val if math.isfinite(val) else default
    except Exception:
        return default


def _safe_extrap_val(vec, idx: int, default: float = float("nan")) -> float:
    """Read extrapolated coordinate/radius, converting NtupleDumperAlg 999999.0 sentinel to NaN."""
    val = _safe_vec_val(vec, idx, default=default)
    if not math.isfinite(val) or abs(val) >= EXTRAP_SENTINEL_ABS:
        return default
    return val


def _safe_vec_int(vec, idx: int, default: int = 0) -> int:
    if vec is None:
        return default
    try:
        if idx < 0 or idx >= len(vec):
            return default
        return int(vec[idx])
    except Exception:
        return default


def _resolve_hitsets(tree: ROOT.TTree, n_trks: int, present: set[str]) -> tuple[list[int], int]:
    """
    Re-align Track_hitSet to len(Track_p0) matching stage16_official_reduce.cpp:1018-1051:
    NtupleDumperAlg pushes m_hitSet BEFORE the 3-station filter (st1==0 || st2==0 || st3==0),
    so whenever len(Track_hitSet) > n_trks we filter on Station 1, 2, 3 bitmasks.
    Returns (aligned_hitsets, status_code) where status_code: 0=exact, 1=realigned, -1=mismatch/missing.
    """
    if n_trks <= 0 or "Track_hitSet" not in present:
        return [], -1
    hs_vec = tree.Track_hitSet
    if hs_vec is None:
        return [], -1
    n_hs = len(hs_vec)
    if n_hs == n_trks:
        return [int(hs_vec[j]) for j in range(n_hs)], 0
    if n_hs > n_trks:
        filtered = [
            int(hs_vec[j])
            for j in range(n_hs)
            if (int(hs_vec[j]) & K_MASK_ST1)
            and (int(hs_vec[j]) & K_MASK_ST2)
            and (int(hs_vec[j]) & K_MASK_ST3)
        ]
        if len(filtered) == n_trks:
            return filtered, 1
    return [], -1


def _enable_nt_branches(tree: ROOT.TTree) -> set[str]:
    needed = [
        "run",
        "eventID",
        "longTracks",
        "nClusters0",
        "nClusters1",
        "nClusters2",
        "nClusters3",
        "Track_p0",
        "Track_px0",
        "Track_py0",
        "Track_pz0",
        "Track_charge",
        "Track_x0",
        "Track_y0",
        "Track_z0",
        "Track_nLayers",
        "Track_nDoF",
        "Track_Chi2",
        "Track_isForward",
        "Track_hitSet",
        "Track_InStation0",
        "Track_InStation1",
        "Track_InStation2",
        "Track_InStation3",
        "Track_r_atMaxRadius",
        "Track_z_atMaxRadius",
        "Track_X_atVetoNu",
        "Track_Y_atVetoNu",
        "Track_X_atVetoStation1",
        "Track_Y_atVetoStation1",
        "Track_X_atVetoStation2",
        "Track_Y_atVetoStation2",
        "Track_X_atTrig",
        "Track_Y_atTrig",
    ]
    tree.SetBranchStatus("*", 0)
    present: set[str] = set()
    for name in needed:
        if tree.GetBranch(name):
            tree.SetBranchStatus(name, 1)
            present.add(name)
    for req in (
        "eventID",
        "longTracks",
        "Track_p0",
        "Track_px0",
        "Track_py0",
        "Track_pz0",
        "Track_charge",
        "Track_nLayers",
        "Track_nDoF",
        "Track_Chi2",
        "Track_hitSet",
        "Track_InStation0",
        "Track_InStation1",
        "Track_InStation2",
        "Track_InStation3",
        "Track_r_atMaxRadius",
    ):
        if req not in present:
            raise RuntimeError(f"Missing required branch {req!r} in TTree 'nt'")
    return present


def _empty_lead_track() -> dict[str, float | int]:
    return {
        "valid": 0,
        "p0_gev": float("nan"),
        "px0_gev": float("nan"),
        "py0_gev": float("nan"),
        "pz0_gev": float("nan"),
        "charge": 0,
        "x0_mm": float("nan"),
        "y0_mm": float("nan"),
        "z0_mm": float("nan"),
        "nLayers": 0,
        "nDoF": float("nan"),
        "chi2": float("nan"),
        "isForward": -1,
        "nHitsSt0": 0,
        "inSt0": 0,
        "inSt1": 0,
        "inSt2": 0,
        "inSt3": 0,
        "r_max_mm": float("nan"),
        "z_atMaxR_mm": float("nan"),
        "x_vn_mm": float("nan"),
        "y_vn_mm": float("nan"),
        "x_v1_mm": float("nan"),
        "y_v1_mm": float("nan"),
        "x_v2_mm": float("nan"),
        "y_v2_mm": float("nan"),
        "x_trig_mm": float("nan"),
        "y_trig_mm": float("nan"),
    }


def _extract_lead_track(tree: ROOT.TTree, present: set[str]) -> dict[str, float | int]:
    p0_vec = tree.Track_p0
    n_trks = len(p0_vec) if p0_vec is not None else 0
    st1 = tree.Track_InStation1
    st2 = tree.Track_InStation2
    st3 = tree.Track_InStation3

    best_i = -1
    best_p0_mev = -1.0
    for i in range(n_trks):
        if int(st1[i]) > 0 and int(st2[i]) > 0 and int(st3[i]) > 0:
            p_mev = float(p0_vec[i])
            if math.isfinite(p_mev) and p_mev > best_p0_mev:
                best_p0_mev = p_mev
                best_i = i

    if best_i < 0:
        return _empty_lead_track()

    hs_list, _hs_st = _resolve_hitsets(tree, n_trks, present)
    if hs_list and best_i < len(hs_list):
        # IFT Station 0 occupies bits 23..18 (mask 0xFC0000) in Track_hitSet (NtupleDumperAlg.cxx:1755)
        n_hits_st0 = bin((hs_list[best_i] >> 18) & 0x3F).count("1")
    else:
        n_hits_st0 = -1

    # Explicit MeV -> GeV (* 1e-3) unit conversion on Track_p0/px0/py0/pz0!
    # Sanitize NtupleDumperAlg 999999.0 extrapolation failure sentinel (abs >= 1e5 -> NaN)!
    return {
        "valid": 1,
        "p0_gev": _safe_vec_val(tree.Track_p0, best_i) * MEV_TO_GEV,
        "px0_gev": _safe_vec_val(tree.Track_px0, best_i) * MEV_TO_GEV,
        "py0_gev": _safe_vec_val(tree.Track_py0, best_i) * MEV_TO_GEV,
        "pz0_gev": _safe_vec_val(tree.Track_pz0, best_i) * MEV_TO_GEV,
        "charge": _safe_vec_int(tree.Track_charge, best_i, 0),
        "x0_mm": _safe_extrap_val(tree.Track_x0 if "Track_x0" in present else None, best_i),
        "y0_mm": _safe_extrap_val(tree.Track_y0 if "Track_y0" in present else None, best_i),
        "z0_mm": _safe_extrap_val(tree.Track_z0 if "Track_z0" in present else None, best_i),
        "nLayers": _safe_vec_int(tree.Track_nLayers, best_i, 0),
        "nDoF": _safe_vec_val(tree.Track_nDoF, best_i),
        "chi2": _safe_vec_val(tree.Track_Chi2, best_i),
        "isForward": (
            int(bool(tree.Track_isForward[best_i]))
            if ("Track_isForward" in present and best_i < len(tree.Track_isForward))
            else -1
        ),
        "nHitsSt0": int(n_hits_st0),
        "inSt0": _safe_vec_int(tree.Track_InStation0, best_i, 0),
        "inSt1": _safe_vec_int(tree.Track_InStation1, best_i, 0),
        "inSt2": _safe_vec_int(tree.Track_InStation2, best_i, 0),
        "inSt3": _safe_vec_int(tree.Track_InStation3, best_i, 0),
        "r_max_mm": _safe_extrap_val(tree.Track_r_atMaxRadius, best_i),
        "z_atMaxR_mm": _safe_extrap_val(
            tree.Track_z_atMaxRadius if "Track_z_atMaxRadius" in present else None, best_i
        ),
        "x_vn_mm": _safe_extrap_val(
            tree.Track_X_atVetoNu if "Track_X_atVetoNu" in present else None, best_i
        ),
        "y_vn_mm": _safe_extrap_val(
            tree.Track_Y_atVetoNu if "Track_Y_atVetoNu" in present else None, best_i
        ),
        "x_v1_mm": _safe_extrap_val(
            tree.Track_X_atVetoStation1 if "Track_X_atVetoStation1" in present else None, best_i
        ),
        "y_v1_mm": _safe_extrap_val(
            tree.Track_Y_atVetoStation1 if "Track_Y_atVetoStation1" in present else None, best_i
        ),
        "x_v2_mm": _safe_extrap_val(
            tree.Track_X_atVetoStation2 if "Track_X_atVetoStation2" in present else None, best_i
        ),
        "y_v2_mm": _safe_extrap_val(
            tree.Track_Y_atVetoStation2 if "Track_Y_atVetoStation2" in present else None, best_i
        ),
        "x_trig_mm": _safe_extrap_val(
            tree.Track_X_atTrig if "Track_X_atTrig" in present else None, best_i
        ),
        "y_trig_mm": _safe_extrap_val(
            tree.Track_Y_atTrig if "Track_Y_atTrig" in present else None, best_i
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--run", type=int, required=True)
    ap.add_argument("--is-fluka", type=int, required=True, choices=[0, 1])
    ap.add_argument("--skip", type=int, required=True)
    ap.add_argument("--nevents", type=int, required=True)
    ap.add_argument("--phys-3st", required=True)
    ap.add_argument("--phys-4st", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--reco-wall-s", type=float, default=0.0)
    ap.add_argument("--ntup-3st-wall-s", type=float, default=0.0)
    ap.add_argument("--ntup-4st-wall-s", type=float, default=0.0)
    ap.add_argument("--overlay-run", default="")
    args = ap.parse_args()

    t0 = time.monotonic()
    if args.run not in ALLOWED_MC_RUNS:
        raise RuntimeError(f"BLINDING VIOLATION: run={args.run} not in ALLOWED_MC_RUNS")

    f3 = ROOT.TFile.Open(args.phys_3st, "READ")
    f4 = ROOT.TFile.Open(args.phys_4st, "READ")
    if not f3 or f3.IsZombie() or not f4 or f4.IsZombie():
        raise RuntimeError(f"Failed to open phys_3st={args.phys_3st} or phys_4st={args.phys_4st}")

    t3 = f3.Get("nt")
    t4 = f4.Get("nt")
    if not t3 or not t4:
        raise RuntimeError("Missing TTree 'nt' in phys_3st_merge.root or phys_4st_merge.root")

    n3 = int(t3.GetEntries())
    n4 = int(t4.GetEntries())
    if n3 != n4:
        raise RuntimeError(f"Entry count mismatch between 3st ({n3}) and 4st ({n4}) on same xAOD!")

    pres3 = _enable_nt_branches(t3)
    pres4 = _enable_nt_branches(t4)
    br_lt3 = t3.GetBranch("longTracks")
    br_lt4 = t4.GetBranch("longTracks")

    # Zstd-9 compact output ROOT file (509 = kZSTD * 100 + 9)
    comp = int(ROOT.CompressionSettings(ROOT.RCompressionSetting.EAlgorithm.kZSTD, 9))
    fout = ROOT.TFile.Open(args.out_root, "RECREATE", "", comp)
    if not fout or fout.IsZombie():
        raise RuntimeError(f"Failed to create compact shard: {args.out_root}")
    out_tree = ROOT.TTree("s226_4st_pilot", "Stage 226 WP4 Matched 3ST vs 4ST GeoRotation Pilot")

    # Event scalars
    b_run = array("i", [0])
    b_eventID = array("q", [0])
    b_source_entry = array("i", [0])
    b_is_fluka = array("b", [0])
    b_nc = [array("i", [-1]) for _ in range(4)]
    b_lt3 = array("i", [0])
    b_lt4 = array("i", [0])

    out_tree.Branch("run", b_run, "run/I")
    out_tree.Branch("eventID", b_eventID, "eventID/L")
    out_tree.Branch("source_entry", b_source_entry, "source_entry/I")
    out_tree.Branch("is_fluka", b_is_fluka, "is_fluka/B")
    for k in range(4):
        out_tree.Branch(f"nClusters{k}", b_nc[k], f"nClusters{k}/I")
    out_tree.Branch("longTracks_3st", b_lt3, "longTracks_3st/I")
    out_tree.Branch("longTracks_4st", b_lt4, "longTracks_4st/I")

    int_fields = ("valid", "charge", "nLayers", "isForward", "nHitsSt0", "inSt0", "inSt1", "inSt2", "inSt3")
    flt_fields = (
        "p0_gev",
        "px0_gev",
        "py0_gev",
        "pz0_gev",
        "x0_mm",
        "y0_mm",
        "z0_mm",
        "nDoF",
        "chi2",
        "r_max_mm",
        "z_atMaxR_mm",
        "x_vn_mm",
        "y_vn_mm",
        "x_v1_mm",
        "y_v1_mm",
        "x_v2_mm",
        "y_v2_mm",
        "x_trig_mm",
        "y_trig_mm",
    )

    bufs: dict[str, dict[str, array]] = {}
    for sfx in ("_3st", "_4st"):
        bufs[sfx] = {}
        for fn in int_fields:
            arr = array("i", [0])
            bufs[sfx][fn] = arr
            out_tree.Branch(f"{fn}{sfx}", arr, f"{fn}{sfx}/I")
        for fn in flt_fields:
            arr = array("f", [0.0])
            bufs[sfx][fn] = arr
            out_tree.Branch(f"{fn}{sfx}", arr, f"{fn}{sfx}/F")

    n_saved = 0
    n_valid_3st = 0
    n_valid_4st = 0
    n_4st_inst0 = 0
    n_4st_nhits_st0_ge4 = 0
    p0_3st_vals: list[float] = []
    p0_4st_vals: list[float] = []

    for i in range(n3):
        br_lt3.GetEntry(i)
        br_lt4.GetEntry(i)
        lt3 = int(t3.longTracks)
        lt4 = int(t4.longTracks)
        if lt3 <= 0 and lt4 <= 0:
            continue

        t3.GetEntry(i)
        t4.GetEntry(i)

        ev3 = int(t3.eventID)
        ev4 = int(t4.eventID)
        if ev3 != ev4:
            raise RuntimeError(f"eventID mismatch at entry {i}: 3st={ev3} vs 4st={ev4}")

        run_val = int(t3.run) if "run" in pres3 else int(args.run)
        if run_val <= 0:
            run_val = int(args.run)
        if run_val != int(args.run):
            raise RuntimeError(
                f"Run mismatch at entry {i}: tree run={run_val} vs expected MC run={args.run}"
            )

        b_run[0] = run_val
        b_eventID[0] = ev3
        b_source_entry[0] = int(args.skip) + i
        b_is_fluka[0] = int(args.is_fluka)
        b_lt3[0] = lt3
        b_lt4[0] = lt4
        for k in range(4):
            cname = f"nClusters{k}"
            if cname in pres4:
                b_nc[k][0] = int(getattr(t4, cname))
            elif cname in pres3:
                b_nc[k][0] = int(getattr(t3, cname))
            else:
                b_nc[k][0] = -1

        lead3 = _extract_lead_track(t3, pres3) if lt3 > 0 else _empty_lead_track()
        lead4 = _extract_lead_track(t4, pres4) if lt4 > 0 else _empty_lead_track()

        for sfx, lead in (("_3st", lead3), ("_4st", lead4)):
            for fn in int_fields:
                bufs[sfx][fn][0] = int(lead[fn])
            for fn in flt_fields:
                bufs[sfx][fn][0] = float(lead[fn])

        out_tree.Fill()
        n_saved += 1
        if int(lead3["valid"]) == 1:
            n_valid_3st += 1
            if math.isfinite(float(lead3["p0_gev"])) and float(lead3["p0_gev"]) > 0.0:
                p0_3st_vals.append(float(lead3["p0_gev"]))
        if int(lead4["valid"]) == 1:
            n_valid_4st += 1
            if int(lead4["inSt0"]) > 0:
                n_4st_inst0 += 1
            if int(lead4["nHitsSt0"]) >= 4:
                n_4st_nhits_st0_ge4 += 1
            if math.isfinite(float(lead4["p0_gev"])) and float(lead4["p0_gev"]) > 0.0:
                p0_4st_vals.append(float(lead4["p0_gev"]))

    fout.Write("", ROOT.TObject.kOverwrite)
    fout.Close()
    f3.Close()
    f4.Close()

    reduce_wall_s = time.monotonic() - t0
    shard_size_mb = Path(args.out_root).stat().st_size / (1024.0 * 1024.0)

    summary = {
        "status": "ok",
        "job_id": args.job_id,
        "is_mc": True,
        "blinding_leaked_data": 0,
        "zero_xaods_on_eos": True,
        "run": int(args.run),
        "is_fluka": int(args.is_fluka),
        "skip": int(args.skip),
        "nevents": int(args.nevents),
        "n_entries_3st": n3,
        "n_entries_4st": n4,
        "n_saved": n_saved,
        "n_valid_3st": n_valid_3st,
        "n_valid_4st": n_valid_4st,
        "n_4st_with_inst0": n_4st_inst0,
        "n_4st_with_nhits_st0_ge4": n_4st_nhits_st0_ge4,
        "median_p0_3st_gev": round(statistics.median(p0_3st_vals), 4) if p0_3st_vals else None,
        "median_p0_4st_gev": round(statistics.median(p0_4st_vals), 4) if p0_4st_vals else None,
        "shard_size_mb": round(shard_size_mb, 4),
        "reco_wall_s": round(float(args.reco_wall_s), 3),
        "ntup_3st_wall_s": round(float(args.ntup_3st_wall_s), 3),
        "ntup_4st_wall_s": round(float(args.ntup_4st_wall_s), 3),
        "reduce_wall_s": round(reduce_wall_s, 3),
        "total_wall_s": round(
            float(args.reco_wall_s) + float(args.ntup_3st_wall_s) + float(args.ntup_4st_wall_s) + reduce_wall_s,
            3,
        ),
        "overlay_run": args.overlay_run,
    }
    Path(args.out_json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[reduce_4st_pilot_shard] OK job={args.job_id} entries={n3} saved={n_saved} "
        f"v3st={n_valid_3st} v4st={n_valid_4st} inst0={n_4st_inst0} size={shard_size_mb:.3f} MB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


# ---------------------------------------------------------------------------
# 4. Worker Bundle, Isolated Env C -> Env A Runner & HTCondor Submitter
# ---------------------------------------------------------------------------

def write_worker_bundle(
    stage_dir: Path,
    full_jobs: list[dict[str, Any]],
) -> Path:
    """Pack FULL jobs manifest + compact reducer into bundle.tar.gz."""
    if not full_jobs:
        raise ValueError("Cannot write worker bundle with empty full_jobs list")
    for j in full_jobs:
        assert_mc_only_job(j)

    bundle_src = stage_dir / "bundle_src"
    shutil.rmtree(bundle_src, ignore_errors=True)
    bundle_src.mkdir(parents=True, exist_ok=True)

    manifest_path = bundle_src / "jobs_manifest.json"
    manifest_path.write_text(json.dumps(full_jobs, indent=2) + "\n", encoding="utf-8")

    reducer_path = bundle_src / "reduce_4st_pilot_shard.py"
    reducer_path.write_text(REDUCER_SCRIPT_SRC, encoding="utf-8")
    reducer_path.chmod(0o755)

    bundle_path = stage_dir / "bundle.tar.gz"
    with tarfile.open(bundle_path, "w:gz") as tar:
        tar.add(manifest_path, arcname="jobs_manifest.json")
        tar.add(reducer_path, arcname="reduce_4st_pilot_shard.py")
    return bundle_path


def write_runner_script(
    stage_dir: Path,
    eos_tmp_root: Path,
) -> Path:
    """Write worker bash runner enforcing pristine Env C -> Env A isolation and zero xAODs on EOS."""
    tmp_url_base = to_xrootd_url(str(eos_tmp_root)).rstrip("/")
    script = f"""#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <job_id>" >&2
    exit 2
fi
JOB_ID="$1"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export CCACHE_DISABLE=1
export XrdSecPROTOCOL=krb5,unix
export XRD_PARALLELEVTLOOP=1
export XRD_SUBSTREAMSPERCHANNEL=1
export XRD_STREAMTIMEOUT=600
unset XRD_READAHEAD

SCRATCH=$(mktemp -d "${{_CONDOR_SCRATCH_DIR:-/tmp}}/s226_4st_${{JOB_ID}}.XXXXXX")
cleanup() {{
    cd / 2>/dev/null || true
    rm -rf "$SCRATCH"
}}
trap cleanup EXIT

tar -xzf bundle.tar.gz -C "$SCRATCH"
cd "$SCRATCH"

# Parse job specification and enforce MC-Only Blinding Lock on worker
JOB_ENV="$SCRATCH/job_env.sh"
python3 - "$SCRATCH/jobs_manifest.json" "$JOB_ID" "$JOB_ENV" <<'PY'
import json, shlex, sys
from pathlib import Path

jobs = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
by_id = {{j["job_id"]: j for j in jobs}}
jid = sys.argv[2]
if jid not in by_id:
    raise SystemExit(f"ERROR: job_id={{jid!r}} not found in jobs_manifest.json")
j = by_id[jid]

allowed_genie = {{200082, 200083, 200089, 200093, 200094, 200100}}
allowed_fluka = {{210012, 210013, 210016}}
if j.get("is_mc") is not True:
    raise SystemExit(f"BLINDING VIOLATION: is_mc != True for {{jid}}")
run = int(j["run"])
is_fluka = int(j["is_fluka"])
rdo_path = str(j["rdo_path"])
if is_fluka == 0:
    if run not in allowed_genie or f"/sim/mc24/genie/{{run}}/rdo/s0014/" not in rdo_path:
        raise SystemExit(f"BLINDING VIOLATION: invalid GENIE job {{jid}} run={{run}} rdo={{rdo_path}}")
elif is_fluka == 1:
    if run not in allowed_fluka or f"/sim/mc24/fluka/{{run}}/rdo/s0013/" not in rdo_path:
        raise SystemExit(f"BLINDING VIOLATION: invalid FLUKA job {{jid}} run={{run}} rdo={{rdo_path}}")
else:
    raise SystemExit(f"BLINDING VIOLATION: invalid is_fluka={{is_fluka}}")
if str(j.get("geom", "")) != "TI12MC04":
    raise SystemExit(f"ERROR: unexpected geom={{j.get('geom')!r}}")

env_map = {{
    "RUN": str(run),
    "IS_FLUKA": str(is_fluka),
    "RDO_PATH": rdo_path,
    "RDO_URL": str(j["rdo_url"]),
    "RDO_BYTES": str(int(j.get("rdo_bytes", 0))),
    "SKIP": str(int(j["skip"])),
    "NEV": str(int(j["nevents"])),
}}
Path(sys.argv[3]).write_text("\\n".join(f"{{k}}={{shlex.quote(v)}}" for k, v in env_map.items()) + "\\n", encoding="utf-8")
PY
# shellcheck disable=SC1090
source "$JOB_ENV"

echo "[$(date -u +%FT%TZ)] Start WP4 job=${{JOB_ID}} run=${{RUN}} is_fluka=${{IS_FLUKA}} skip=${{SKIP}} nev=${{NEV}} host=$(hostname -f 2>/dev/null || hostname)"

# Step 1: Stage MC24 RDO to local scratch via xrdcp (with POSIX fallback)
LOCAL_RDO="$SCRATCH/input_rdo.root"
STAGED_OK=0
if command -v xrdcp >/dev/null 2>&1; then
    if xrdcp --retry 3 --silent --force "$RDO_URL" "$LOCAL_RDO" && [[ -s "$LOCAL_RDO" ]]; then
        DST_BYTES=$(stat -c%s "$LOCAL_RDO" 2>/dev/null || echo 0)
        if [[ "$RDO_BYTES" -eq 0 || "$DST_BYTES" -eq "$RDO_BYTES" ]]; then
            STAGED_OK=1
        else
            echo "[WARN] xrdcp byte mismatch (got=$DST_BYTES expected=$RDO_BYTES); trying cp" >&2
            rm -f "$LOCAL_RDO"
        fi
    fi
fi
if [[ "$STAGED_OK" -eq 0 ]]; then
    cp -f "$RDO_PATH" "$LOCAL_RDO"
fi
if [[ ! -s "$LOCAL_RDO" ]]; then
    echo "ERROR: Failed to stage RDO: $RDO_PATH" >&2
    exit 10
fi

SUB_DIR="$SCRATCH/athena_work"
ENV_DIR="$SCRATCH/athena_env"
TIMING_FILE="$SCRATCH/athena_wall.env"
mkdir -p "$SUB_DIR/tmp" "$ENV_DIR"

# Step 2: Pristine Env C Subshell (Athena 24.0.41 + Stage 16B 5-pkg Overlay exp_stage16_kf_merge_fix)
(
    set -euo pipefail
    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export NUMEXPR_NUM_THREADS=1
    export VECLIB_MAXIMUM_THREADS=1
    export NUMBA_NUM_THREADS=1
    export TMPDIR="$SUB_DIR/tmp"

    unset LD_LIBRARY_PATH PYTHONPATH CMAKE_PREFIX_PATH ATLAS_LOCAL_ROOT_BASE AtlasSetup \\
          WorkDir_DIR Calypso_DIR Athena_DIR CALIBPATH DATAPATH \\
          Calypso_SET_UP Calypso_EXTONLY_SET_UP Calypso_RELONLY_SET_UP \\
          WorkDir_SET_UP WorkDir_EXTONLY_SET_UP WorkDir_RELONLY_SET_UP \\
          FASER_ACTS_MATERIAL_MAP FASER_ACTS_UNROTATED_MATERIAL_MAP \\
          JOBOPTSEARCHPATH ROOT_INCLUDE_PATH XMLPATH ROOTSYS || true

    set --
    set +eu
    export ATLAS_LOCAL_ROOT_BASE=/cvmfs/atlas.cern.ch/repo/ATLASLocalRootBase
    cd "$ENV_DIR"
    ENV_RC=0
    source "${{ATLAS_LOCAL_ROOT_BASE}}/user/atlasLocalSetup.sh" --quiet > "$SUB_DIR/env.log" 2>&1 || ENV_RC=$?
    if [[ $ENV_RC -eq 0 ]]; then
        source "${{AtlasSetup}}/scripts/asetup.sh" --input="{ASETUP_FASER}" Athena,24.0.41 >> "$SUB_DIR/env.log" 2>&1 || ENV_RC=$?
    fi
    if [[ $ENV_RC -eq 0 ]]; then
        source "{TIER3_CALYPSO_RUN}/setup.sh" >> "$SUB_DIR/env.log" 2>&1 || ENV_RC=$?
    fi
    if [[ $ENV_RC -eq 0 ]]; then
        unset WorkDir_SET_UP WorkDir_EXTONLY_SET_UP WorkDir_RELONLY_SET_UP || true
        source "{STAGE16_OVERLAY_RUN}/setup.sh" >> "$SUB_DIR/env.log" 2>&1 || ENV_RC=$?
    fi
    set -eu
    if [[ $ENV_RC -ne 0 ]]; then
        echo "ERROR: Athena/Stage16B env setup failed rc=$ENV_RC" >&2
        tail -n 40 "$SUB_DIR/env.log" >&2 || true
        exit "$ENV_RC"
    fi

    # Mandatory Pre-Flight Library & PYTHONPATH Precedence Assertion (Checklist A-WP4)
    if ! python3 - "{STAGE16_OVERLAY_RUN}" "{TIER3_CALYPSO_RUN}" <<'PY'
import os, sys
from pathlib import Path

ov_run = sys.argv[1].rstrip("/")
tier3_run = sys.argv[2].rstrip("/")
ov_lib_expected = os.path.realpath(str(Path(ov_run) / "lib")).rstrip("/")
ov_py_expected = os.path.realpath(str(Path(ov_run) / "python")).rstrip("/")
tier3_py_expected = os.path.realpath(str(Path(tier3_run) / "python")).rstrip("/")
ld_paths = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p]
py_paths = [p for p in os.environ.get("PYTHONPATH", "").split(":") if p]

for p in ld_paths + py_paths:
    if "LCG_109" in p or "base_9efc808c" in p:
        raise SystemExit(f"ERROR: Env C contamination detected: {{p!r}}")

req_libs = [
    "libFaserActsGeometry.so",
    "libFaserActsGeometryLib.so",
    "libFaserActsKalmanFilter.so",
    "libNtupleDumper.so",
    "libTrkAlgorithms.so",
]
for lib in req_libs:
    first = ""
    for d in ld_paths:
        cand = Path(d) / lib
        if cand.is_file():
            first = os.path.realpath(str(cand))
            break
    if not first or not first.startswith(ov_lib_expected + "/"):
        raise SystemExit(
            f"ERROR: Overlay lib precedence failed for {{lib}}: first={{first!r}}, expected under {{ov_lib_expected!r}}"
        )

for mod_rel in (
    "FaserActsGeometry/ActsGeometryConfig.py",
    "FaserActsKalmanFilter/CKF2Config.py",
):
    first = ""
    for d in py_paths:
        cand = Path(d) / mod_rel
        if cand.is_file():
            first = os.path.realpath(str(cand))
            break
    ov_mod = Path(ov_run) / "python" / mod_rel
    if ov_mod.is_file():
        if not first or not first.startswith(ov_py_expected + "/"):
            raise SystemExit(
                f"ERROR: Overlay PYTHONPATH precedence failed for {{mod_rel}}: first={{first!r}}, expected under {{ov_py_expected!r}}"
            )
    else:
        if not first or not (first.startswith(ov_py_expected + "/") or first.startswith(tier3_py_expected + "/")):
            raise SystemExit(
                f"ERROR: Tier-3 PYTHONPATH resolution failed for {{mod_rel}}: first={{first!r}}"
            )
print("[pre-flight] All 5 Stage 16B overlay libs & PYTHONPATH modules verified under", ov_run)
PY
    then
        echo "ERROR: Pre-flight Env C assertion failed; tailing env.log:" >&2
        tail -n 40 "$SUB_DIR/env.log" >&2 || true
        exit 15
    fi

    OVERLAY_BIN="{STAGE16_OVERLAY_RUN}/bin"
    cd "$SUB_DIR"

    # Step 2a: faser_reco.py (1 pass produces BOTH 4ST & 3ST track collections, --isMC ONLY!)
    T0=$(python3 -c "import time; print(f'{{time.monotonic():.6f}}')")
    "${{OVERLAY_BIN}}/faser_reco.py" "$LOCAL_RDO" --isMC --geom TI12MC04 \\
        --skip "$SKIP" --nevents "$NEV" --geometryRotation --materialMap RotatedInput \\
        > "$SUB_DIR/reco.log" 2>&1
    T1=$(python3 -c "import time; print(f'{{time.monotonic():.6f}}')")

    grep -Fq "GeometryRotation is: true" "$SUB_DIR/reco.log" || {{
        echo "ERROR: reco.log missing 'GeometryRotation is: true'" >&2
        tail -n 40 "$SUB_DIR/reco.log" >&2 || true
        exit 16
    }}
    grep -Fq "material-maps-fasernu04-complete-rotated-rowmajor.json" "$SUB_DIR/reco.log" || {{
        echo "ERROR: reco.log missing 'material-maps-fasernu04-complete-rotated-rowmajor.json'" >&2
        tail -n 40 "$SUB_DIR/reco.log" >&2 || true
        exit 17
    }}

    shopt -s nullglob
    XAOD_MATCHES=("$SUB_DIR"/*-xAOD.root)
    shopt -u nullglob
    if [[ "${{#XAOD_MATCHES[@]}}" -ne 1 || ! -s "${{XAOD_MATCHES[0]}}" ]]; then
        echo "ERROR: Expected exactly 1 non-empty *-xAOD.root, found ${{#XAOD_MATCHES[@]}}" >&2
        exit 18
    fi
    XAOD_FILE="${{XAOD_MATCHES[0]}}"

    # Step 2b: Matched 3st_merge AND 4st_merge on SAME xAOD (PoolSvc guard BEFORE EVERY call!)
    rm -f "$SUB_DIR"/PoolFileCatalog.xml*
    T2=$(python3 -c "import time; print(f'{{time.monotonic():.6f}}')")
    "${{OVERLAY_BIN}}/faser_ntuple_maker.py" "$XAOD_FILE" --isMC --geom TI12MC04 \\
        --CKFTrackType merge --outfile "$SUB_DIR/phys_3st_merge.root" \\
        --geometryRotation --materialMap RotatedInput \\
        > "$SUB_DIR/ntup_3st_merge.log" 2>&1
    T3=$(python3 -c "import time; print(f'{{time.monotonic():.6f}}')")
    grep -Fq "MergeTracksAlg::finalize()" "$SUB_DIR/ntup_3st_merge.log" || {{
        echo "ERROR: ntup_3st_merge.log missing 'MergeTracksAlg::finalize()'" >&2
        tail -n 40 "$SUB_DIR/ntup_3st_merge.log" >&2 || true
        exit 22
    }}

    rm -f "$SUB_DIR"/PoolFileCatalog.xml*
    T4=$(python3 -c "import time; print(f'{{time.monotonic():.6f}}')")
    "${{OVERLAY_BIN}}/faser_ntuple_maker.py" "$XAOD_FILE" --isMC --geom TI12MC04 \\
        --useIFT --CKFTrackType merge --outfile "$SUB_DIR/phys_4st_merge.root" \\
        --geometryRotation --materialMap RotatedInput \\
        > "$SUB_DIR/ntup_4st_merge.log" 2>&1
    T5=$(python3 -c "import time; print(f'{{time.monotonic():.6f}}')")
    grep -Fq "MergeTracksAlg::finalize()" "$SUB_DIR/ntup_4st_merge.log" || {{
        echo "ERROR: ntup_4st_merge.log missing 'MergeTracksAlg::finalize()'" >&2
        tail -n 40 "$SUB_DIR/ntup_4st_merge.log" >&2 || true
        exit 23
    }}

    # Step 2c: Immediate scratch deletion of xAOD, staged RDO, and PoolFileCatalog
    rm -f "$XAOD_FILE" "$LOCAL_RDO" "$SUB_DIR"/PoolFileCatalog.xml*
    rm -rf "$SUB_DIR/tmp" "$ENV_DIR"

    python3 - "$T0" "$T1" "$T2" "$T3" "$T4" "$T5" "$TIMING_FILE" <<'PY'
import sys
from pathlib import Path
t0, t1, t2, t3, t4, t5 = [float(x) for x in sys.argv[1:7]]
Path(sys.argv[7]).write_text(
    f"RECO_WALL_S={{t1 - t0:.3f}}\\nNTUP_3ST_WALL_S={{t3 - t2:.3f}}\\nNTUP_4ST_WALL_S={{t5 - t4:.3f}}\\n",
    encoding="utf-8",
)
PY
)

# shellcheck disable=SC1090
source "$TIMING_FILE"
echo "[$(date -u +%FT%TZ)] Env C done: reco=${{RECO_WALL_S}}s ntup3=${{NTUP_3ST_WALL_S}}s ntup4=${{NTUP_4ST_WALL_S}}s scratch=$(du -sh "$SCRATCH" | awk '{{print $1}}')"

if [[ ! -s "$SUB_DIR/phys_3st_merge.root" || ! -s "$SUB_DIR/phys_4st_merge.root" ]]; then
    echo "ERROR: Missing phys_3st_merge.root or phys_4st_merge.root after Env C step" >&2
    exit 24
fi

# Step 3: Pristine Env A Subshell (LCG_109 gcc15) for Compact Zstd-9 Shard Reduction + Atomic Stage-Out
(
    set -euo pipefail
    unset LD_LIBRARY_PATH PYTHONPATH CMAKE_PREFIX_PATH ATLAS_LOCAL_ROOT_BASE AtlasSetup \\
          WorkDir_DIR Calypso_DIR Athena_DIR CALIBPATH DATAPATH \\
          Calypso_SET_UP Calypso_EXTONLY_SET_UP Calypso_RELONLY_SET_UP \\
          WorkDir_SET_UP WorkDir_EXTONLY_SET_UP WorkDir_RELONLY_SET_UP \\
          FASER_ACTS_MATERIAL_MAP FASER_ACTS_UNROTATED_MATERIAL_MAP \\
          JOBOPTSEARCHPATH ROOT_INCLUDE_PATH XMLPATH ROOTSYS || true

    set --
    set +eu
    source "{LCG_CPU_VIEW_SETUP}"
    set -eu

    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export NUMEXPR_NUM_THREADS=1
    export VECLIB_MAXIMUM_THREADS=1
    export NUMBA_NUM_THREADS=1
    export XrdSecPROTOCOL=krb5,unix
    export XRD_PARALLELEVTLOOP=1
    export XRD_SUBSTREAMSPERCHANNEL=1
    export XRD_STREAMTIMEOUT=600
    unset XRD_READAHEAD

    OUT_ROOT="$SCRATCH/shard_${{JOB_ID}}.root"
    OUT_JSON="$SCRATCH/${{JOB_ID}}_summary.json"

    python3 "$SCRATCH/reduce_4st_pilot_shard.py" \\
        --job-id "$JOB_ID" \\
        --run "$RUN" \\
        --is-fluka "$IS_FLUKA" \\
        --skip "$SKIP" \\
        --nevents "$NEV" \\
        --phys-3st "$SUB_DIR/phys_3st_merge.root" \\
        --phys-4st "$SUB_DIR/phys_4st_merge.root" \\
        --out-root "$OUT_ROOT" \\
        --out-json "$OUT_JSON" \\
        --reco-wall-s "$RECO_WALL_S" \\
        --ntup-3st-wall-s "$NTUP_3ST_WALL_S" \\
        --ntup-4st-wall-s "$NTUP_4ST_WALL_S" \\
        --overlay-run "{STAGE16_OVERLAY_RUN}"

    # Immediately delete intermediate PHYS files on scratch
    rm -f "$SUB_DIR/phys_3st_merge.root" "$SUB_DIR/phys_4st_merge.root"

    # Hard check: ZERO xAODs remain anywhere in scratch
    if find "$SCRATCH" -name "*-xAOD.root" | grep -q .; then
        echo "ERROR: Unexpected *-xAOD.root found in scratch before stage-out!" >&2
        exit 25
    fi

    # Atomic stage-out: compact ROOT shard FIRST, summary JSON SECOND as completion marker
    xrdcp --retry 3 --silent --force --posc "$OUT_ROOT" "{tmp_url_base}/shards/shard_${{JOB_ID}}.root"
    xrdcp --retry 3 --silent --force --posc "$OUT_JSON" "{tmp_url_base}/summaries/${{JOB_ID}}_summary.json"
)
echo "[$(date -u +%FT%TZ)] Finished WP4 job=${{JOB_ID}} cleanly."
"""
    runner = stage_dir / "run_4st_pilot_worker.sh"
    runner.write_text(script, encoding="utf-8")
    runner.chmod(0o755)
    return runner


def write_condor_submit(
    stage_dir: Path,
    pending_jobs: list[dict[str, Any]],
    *,
    memory_mb: int = 3800,
    disk_gb: int = 12,
    flavour: str = "workday",
) -> Path:
    logs_dir = stage_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    args_file = stage_dir / "jobs.args"
    lines = [str(j["job_id"]) for j in pending_jobs]
    args_file.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    disk_kb = int(disk_gb) * 1024 * 1024
    sub_text = f"""universe = vanilla
initialdir = {stage_dir}
executable = /bin/bash
transfer_executable = False
arguments = run_4st_pilot_worker.sh $(job_id)
should_transfer_files = YES
when_to_transfer_output = ON_EXIT
transfer_input_files = {stage_dir / "run_4st_pilot_worker.sh"},{stage_dir / "bundle.tar.gz"}
transfer_output_files = ""
MY.SendCredential = True
requirements = (OpSysAndVer =?= "AlmaLinux9")
output = {logs_dir}/$(job_id)_$(ClusterId).out
error = {logs_dir}/$(job_id)_$(ClusterId).err
log = {logs_dir}/condor.log
request_cpus = 1
request_memory = {int(memory_mb)} MB
request_disk = {disk_kb}
+JobFlavour = "{flavour}"
max_retries = 2
queue job_id from jobs.args
"""
    sub_path = stage_dir / "condor.sub"
    sub_path.write_text(sub_text, encoding="utf-8")
    return sub_path


def check_completed_jobs(
    eos_tmp_root: Path,
    jobs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    done: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    errors: list[str] = []

    for j in jobs:
        jid = str(j["job_id"])
        sp = eos_tmp_root / "summaries" / f"{jid}_summary.json"
        rp = eos_tmp_root / "shards" / f"shard_{jid}.root"
        if sp.is_file() and sp.stat().st_size > 20 and rp.is_file() and rp.stat().st_size > 200:
            try:
                sj = json.loads(sp.read_text(encoding="utf-8"))
                if sj.get("status") != "ok":
                    pending.append(j)
                    continue
                if sj.get("is_mc") is not True or int(sj.get("blinding_leaked_data", 1)) != 0:
                    errors.append(f"{jid}: blinding/is_mc check failed")
                    pending.append(j)
                    continue
                if int(sj.get("run", -1)) not in ALLOWED_MC_RUNS:
                    errors.append(f"{jid}: unauthorized run {sj.get('run')}")
                    pending.append(j)
                    continue
                done.append(j)
                continue
            except Exception:
                pass
        pending.append(j)
    return done, pending, errors


def merge_pilot_outputs(
    eos_tmp_root: Path,
    cache_dir: Path,
    jobs: list[dict[str, Any]],
    *,
    out_root_name: str = DEFAULT_MERGED_ROOT_NAME,
    mode_label: str = "full",
) -> dict[str, Any]:
    """Verify all expected shards and single-core hadd into /tmp/xcheng_s226_cache/."""
    if not jobs:
        raise RuntimeError("Empty job plan — refusing to merge!")

    # Guard: ZERO *-xAOD.root files may exist anywhere under eos_tmp_root
    if eos_tmp_root.is_dir():
        stray_xaods = list(eos_tmp_root.rglob("*-xAOD.root"))
        if stray_xaods:
            raise RuntimeError(
                f"EOS HYGIENE VIOLATION: found {len(stray_xaods)} stray xAOD files in {eos_tmp_root}: "
                f"{stray_xaods[0]}"
            )

    done, pending, errors = check_completed_jobs(eos_tmp_root, jobs)
    if errors:
        raise RuntimeError("CRITICAL AUDIT FAILURE in WP4 shards: " + "; ".join(errors))
    if pending:
        raise RuntimeError(
            f"Cannot merge WP4 ({mode_label}): {len(pending)}/{len(jobs)} jobs incomplete "
            f"(first missing: {pending[0]['job_id']})"
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    out_root = cache_dir / out_root_name
    tmp_root = cache_dir / f".tmp_{out_root_name}"
    shard_paths = [str(eos_tmp_root / "shards" / f"shard_{j['job_id']}.root") for j in done]

    # Strict 1-core hadd + XRootD anti-deadlock env (NO -j > 1!)
    env = dict(os.environ)
    for k in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        env[k] = "1"
    env["XrdSecPROTOCOL"] = "krb5,unix"
    env["XRD_PARALLELEVTLOOP"] = "1"
    env["XRD_SUBSTREAMSPERCHANNEL"] = "1"
    env["XRD_STREAMTIMEOUT"] = "600"
    env.pop("XRD_READAHEAD", None)

    if len(shard_paths) == 1:
        shutil.copy2(shard_paths[0], tmp_root)
    else:
        hadd_bin = shutil.which("hadd")
        if not hadd_bin:
            raise RuntimeError(
                "Missing 'hadd' in PATH; source LCG_109 (Env A) or LCG_109_cuda (Env B) before --merge."
            )
        cmd = [hadd_bin, "-f509", str(tmp_root)] + shard_paths
        print(f"[merge:{mode_label}] Single-core hadd {len(shard_paths)}/{len(jobs)} shards -> {out_root}")
        subprocess.run(cmd, env=env, check=True)
    os.replace(tmp_root, out_root)

    agg_int_keys = (
        "n_entries_3st",
        "n_entries_4st",
        "n_saved",
        "n_valid_3st",
        "n_valid_4st",
        "n_4st_with_inst0",
        "n_4st_with_nhits_st0_ge4",
    )
    agg_flt_keys = (
        "reco_wall_s",
        "ntup_3st_wall_s",
        "ntup_4st_wall_s",
        "reduce_wall_s",
        "total_wall_s",
        "shard_size_mb",
    )
    totals: dict[str, Any] = {k: 0 for k in agg_int_keys}
    for k in agg_flt_keys:
        totals[k] = 0.0
    per_run: dict[str, dict[str, Any]] = {}
    max_shard_mb = 0.0
    max_job_wall_s = 0.0

    for j in done:
        jid = str(j["job_id"])
        sp = eos_tmp_root / "summaries" / f"{jid}_summary.json"
        sj = json.loads(sp.read_text(encoding="utf-8"))
        if sj.get("is_mc") is not True or int(sj.get("blinding_leaked_data", 1)) != 0:
            raise RuntimeError(f"CRITICAL BLINDING VIOLATION in {sp}")
        for k in agg_int_keys:
            totals[k] += int(sj.get(k, 0))
        for k in agg_flt_keys:
            totals[k] += float(sj.get(k, 0.0))
        max_shard_mb = max(max_shard_mb, float(sj.get("shard_size_mb", 0.0)))
        max_job_wall_s = max(max_job_wall_s, float(sj.get("total_wall_s", 0.0)))
        rkey = str(int(sj["run"]))
        entry = per_run.setdefault(
            rkey,
            {
                "run": int(sj["run"]),
                "is_fluka": int(sj["is_fluka"]),
                "n_jobs": 0,
                "n_entries": 0,
                "n_saved": 0,
                "n_valid_3st": 0,
                "n_valid_4st": 0,
                "n_4st_with_inst0": 0,
                "total_wall_s": 0.0,
            },
        )
        entry["n_jobs"] += 1
        entry["n_entries"] += int(sj.get("n_entries_3st", 0))
        entry["n_saved"] += int(sj.get("n_saved", 0))
        entry["n_valid_3st"] += int(sj.get("n_valid_3st", 0))
        entry["n_valid_4st"] += int(sj.get("n_valid_4st", 0))
        entry["n_4st_with_inst0"] += int(sj.get("n_4st_with_inst0", 0))
        entry["total_wall_s"] = round(entry["total_wall_s"] + float(sj.get("total_wall_s", 0.0)), 3)

    audit = {
        "tool": "submit_s226_4st_pilot_condor_merge_audit",
        "mode": mode_label,
        "is_mc_only": True,
        "blinding_leaked_data": 0,
        "zero_xaods_on_eos": True,
        "overlay_run": STAGE16_OVERLAY_RUN,
        "n_shards_merged": len(done),
        "n_shards_expected": len(jobs),
        "merged_root": str(out_root),
        "merged_size_mb": round(out_root.stat().st_size / (1024.0 * 1024.0), 4),
        "max_shard_size_mb": round(max_shard_mb, 4),
        "max_job_wall_s": round(max_job_wall_s, 3),
        "totals": {
            **{k: int(totals[k]) for k in agg_int_keys},
            **{k: round(float(totals[k]), 3) for k in agg_flt_keys},
        },
        "per_run": per_run,
    }
    audit_name = (
        "s226_4st_pilot_canary_merge_audit.json"
        if mode_label == "canary"
        else "s226_4st_pilot_merge_audit.json"
    )
    audit_path = cache_dir / audit_name
    tmp_audit = cache_dir / f".tmp_{audit_name}"
    tmp_audit.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_audit, audit_path)

    print(
        f"[merge:{mode_label}] OK: {out_root} ({audit['merged_size_mb']:.3f} MB), "
        f"shards={len(done)}/{len(jobs)}, saved={totals['n_saved']}, "
        f"valid_3st={totals['n_valid_3st']}, valid_4st={totals['n_valid_4st']}, "
        f"max_shard={max_shard_mb:.3f} MB, max_wall={max_job_wall_s:.1f} s"
    )
    return audit


def cleanup_eos_tmp(
    eos_tmp_root: Path,
    merged_root: Path,
    *,
    force_cleanup: bool = False,
) -> None:
    """Safely delete temporary EOS shard directory ntuples/stage226_4st_pilot_tmp/ post-merge."""
    resolved = eos_tmp_root.resolve()
    expected_parent = (REPO_DIR / "ntuples").resolve()
    if expected_parent not in resolved.parents or "stage226_4st_pilot_tmp" not in resolved.name:
        raise RuntimeError(
            f"Refusing to delete unexpected path {resolved!r} "
            f"(must be under {expected_parent} and named *stage226_4st_pilot_tmp*)"
        )
    if not force_cleanup:
        if not merged_root.is_file() or merged_root.stat().st_size <= 200:
            raise RuntimeError(
                f"Refusing --cleanup-eos-tmp: verified merged cache missing or empty: {merged_root}"
            )
    if resolved.exists():
        shutil.rmtree(resolved)
        print(f"[cleanup-eos-tmp] Deleted temporary EOS shard directory: {resolved}")
    else:
        print(f"[cleanup-eos-tmp] Already absent: {resolved}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Stage 226 WP4 HTCondor submitter, single-core merger, and EOS temp cleaner "
            "for matched 4-Station GeoRotation (exp_stage16_kf_merge_fix) vs 3-Station MC24 pilot"
        )
    )
    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument(
        "--canary",
        action="store_true",
        help="2-job canary batch (200083 f00 10k GENIE + 210013 f00 skip=0 50k FLUKA)",
    )
    mode_grp.add_argument(
        "--full",
        action="store_true",
        help="Full 44-job MC24 pilot (34 GENIE s0014 + 10 FLUKA s0013)",
    )
    ap.add_argument("--merge", action="store_true", help="Verify shards & single-core hadd to --cache-dir")
    ap.add_argument(
        "--cleanup-eos-tmp",
        action="store_true",
        help="Delete ntuples/stage226_4st_pilot_tmp/ after verifying merged cache exists",
    )
    ap.add_argument(
        "--force-cleanup",
        action="store_true",
        help="Allow --cleanup-eos-tmp even if merged cache is absent",
    )
    ap.add_argument("--condor-dir", type=Path, default=DEFAULT_CONDOR_DIR)
    ap.add_argument("--eos-subdir", default=DEFAULT_EOS_SUBDIR)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--memory-mb", type=int, default=3800)
    ap.add_argument("--disk-gb", type=int, default=12)
    ap.add_argument("--flavour", default="workday")
    ap.add_argument("--schedd", default="auto")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--status-only", action="store_true")
    ap.add_argument("--rebuild-plan", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    eos_tmp_root = REPO_DIR / args.eos_subdir.strip().strip("/")
    is_canary = bool(args.canary)
    mode_label = "canary" if is_canary else "full"
    merged_name = DEFAULT_CANARY_MERGED_ROOT_NAME if is_canary else DEFAULT_MERGED_ROOT_NAME
    merged_root = args.cache_dir / merged_name

    # Pure cleanup mode (if neither --canary, --full, nor --merge was requested)
    if args.cleanup_eos_tmp and not (args.canary or args.full or args.merge or args.status_only or args.dry_run):
        cleanup_eos_tmp(eos_tmp_root, args.cache_dir / DEFAULT_MERGED_ROOT_NAME, force_cleanup=args.force_cleanup)
        return 0

    if not (args.canary or args.full or args.merge or args.status_only or args.dry_run):
        raise SystemExit(
            "Specify one of --canary, --full, --merge, --cleanup-eos-tmp, --status-only, or --dry-run."
        )

    stage_dir = resolve_condor_dir(args.condor_dir) / mode_label
    stage_dir.mkdir(parents=True, exist_ok=True)
    plan_file = stage_dir / "jobs_plan.json"
    meta_file = stage_dir / "jobs_plan.meta.json"
    expected_meta = {
        "mode": mode_label,
        "overlay_run": STAGE16_OVERLAY_RUN,
        "tier3_calypso_run": TIER3_CALYPSO_RUN,
        "expected_jobs": EXPECTED_CANARY_JOBS if is_canary else EXPECTED_FULL_JOBS,
        "is_mc_only": True,
    }

    # Always construct/verify the full 44-job manifest so bundle.tar.gz has FULL job entries
    full_jobs = build_pilot_jobs(canary_only=False)
    reuse_ok = False
    if plan_file.is_file() and meta_file.is_file() and not args.rebuild_plan:
        try:
            if json.loads(meta_file.read_text(encoding="utf-8")) == expected_meta:
                reuse_ok = True
        except Exception:
            reuse_ok = False

    if reuse_ok:
        jobs = json.loads(plan_file.read_text(encoding="utf-8"))
        for j in jobs:
            assert_mc_only_job(j)
    else:
        jobs = build_pilot_jobs(canary_only=is_canary)
        plan_file.write_text(json.dumps(jobs, indent=2) + "\n", encoding="utf-8")
        meta_file.write_text(json.dumps(expected_meta, indent=2) + "\n", encoding="utf-8")

    if args.merge:
        merge_pilot_outputs(
            eos_tmp_root,
            args.cache_dir,
            jobs,
            out_root_name=merged_name,
            mode_label=mode_label,
        )
        if args.cleanup_eos_tmp:
            cleanup_eos_tmp(eos_tmp_root, merged_root, force_cleanup=args.force_cleanup)
        return 0

    done, pending, errors = check_completed_jobs(eos_tmp_root, jobs)
    n_genie = sum(1 for j in jobs if int(j["is_fluka"]) == 0)
    n_fluka = sum(1 for j in jobs if int(j["is_fluka"]) == 1)
    print(
        f"[s226-4st:{mode_label}] total={len(jobs)} jobs (genie={n_genie}, fluka={n_fluka}), "
        f"done={len(done)}, pending={len(pending)}, eos_tmp={eos_tmp_root}"
    )
    if errors:
        print(f"[s226-4st:{mode_label}] CRITICAL AUDIT ERRORS: {errors}", file=sys.stderr)
        return 2

    if args.status_only or not pending:
        if args.cleanup_eos_tmp:
            cleanup_eos_tmp(eos_tmp_root, merged_root, force_cleanup=args.force_cleanup)
        return 0

    # Pre-flight verify frozen Athena/Stage16B overlay paths exist before submitting
    for req_path in (
        Path(ASETUP_FASER),
        Path(TIER3_CALYPSO_RUN) / "setup.sh",
        Path(STAGE16_OVERLAY_RUN) / "setup.sh",
        Path(STAGE16_OVERLAY_RUN) / "bin" / "faser_reco.py",
        Path(STAGE16_OVERLAY_RUN) / "bin" / "faser_ntuple_maker.py",
        Path(STAGE16_OVERLAY_RUN) / "lib" / "libFaserActsGeometry.so",
        Path(STAGE16_OVERLAY_RUN) / "lib" / "libFaserActsKalmanFilter.so",
        Path(STAGE16_OVERLAY_RUN) / "lib" / "libNtupleDumper.so",
        Path(STAGE16_OVERLAY_RUN) / "lib" / "libTrkAlgorithms.so",
    ):
        if not req_path.is_file():
            raise FileNotFoundError(f"Missing required Stage 16B overlay file: {req_path}")

    write_runner_script(stage_dir, eos_tmp_root)
    # Always pack FULL 44-job manifest in bundle.tar.gz so retrying/prior-wave jobs never break
    write_worker_bundle(stage_dir, full_jobs)
    sub_path = write_condor_submit(
        stage_dir,
        pending,
        memory_mb=args.memory_mb,
        disk_gb=args.disk_gb,
        flavour=args.flavour,
    )

    if args.dry_run:
        print(
            f"[dry-run] Prepared {sub_path} ({len(pending)} pending jobs, "
            f"excluded_schedds={sorted(EXCLUDED_SCHEDDS)})"
        )
        return 0

    (eos_tmp_root / "shards").mkdir(parents=True, exist_ok=True)
    (eos_tmp_root / "summaries").mkdir(parents=True, exist_ok=True)

    schedd = pick_best_schedd_excluding(args.schedd, excluded=EXCLUDED_SCHEDDS)
    cmd = build_condor_submit_cmd(sub_path, schedd)
    env = build_condor_submit_env(schedd)
    print(f"[submit:{mode_label}] {' '.join(cmd)}")
    subprocess.run(cmd, cwd=stage_dir, env=env, check=True)
    print(format_condor_q_hint(schedd))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
