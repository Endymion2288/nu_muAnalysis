#!/usr/bin/env python3
"""
Stage 228 WP1 — HTCondor Job Packager, Submitter, Single-Core `--merge`, &
`--cleanup-eos-tmp` Driver for `s228_phys_and_mc_extractor` (Schema 22802).

Batches (`--batch`):
  - `data2224_unblind` : Full 2022–24 `_back` (`4,261` files, `5.95 TB`, `run <= 17230`),
                         tagging `in_ben_3827`, per-run `file_config.yaml` waveform aux map,
                         strictly `<= 25 GiB` & `<= 10` files for large runs, `longlunch`, `2.5 GB` RAM.
  - `mc_phys_s228`     : Official EOS MC (`longTracks == 0` 100% preserved) across 14 sample
                         groups (`bck/` only for 100047/48/49/50/116/117 — zero `bck`+`phy`
                         double-counting; `phy/` for 100084/85/120/123/124; FLUKA 210012/13/17;
                         GENIE 200082/83/89, 200093/94/100, 200139/40/46, 200131),
                         `microcentury`, `2.0 GB` RAM, unique `--shard-index` per job.
  - `all`              : Both batches.

Staging dir  : ~/condor/nu_muAnalysis/stage228_study/{data2224_unblind,mc_phys_s228}/
EOS temp     : ntuples/stage228_tmp/
Merged cache : /tmp/xcheng_s228_cache/{s228_data2224_merged.root,s228_mc_merged.root}
Schedds      : Hard-excludes `bigbird20.cern.ch` & `bigbird21.cern.ch`; defaults to
               `bigbird18.cern.ch` (fallback `bigbird11`/`bigbird27`/`bigbird13`),
               enforcing `RecentDaemonCoreDutyCycle < 0.85` fail-closed.
"""

from __future__ import annotations

import os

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
import glob
import json
import math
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

REPO_DIR = Path("/eos/home-x/xcheng/FASER/nu_muAnalysis")
DEFAULT_CONDOR_DIR = DEFAULT_CONDOR_ROOT / "stage228_study"
DEFAULT_BUILD_DIR = REPO_DIR / "build_s228"
DEFAULT_FILE_CONFIG = REPO_DIR / "AnalysisZipFramework" / "config" / "file_config.yaml"
DEFAULT_CALIB_DIR = REPO_DIR / "AnalysisZipFramework" / "config" / "timing_calib"
DEFAULT_BEN_LIST_DIR = Path("/tmp/xcheng_s228_geobkgsim_ref/analysis/faser_filelists_back")
DEFAULT_EOS_SUBDIR = "ntuples/stage228_tmp"
DEFAULT_CACHE_DIR = Path("/tmp/xcheng_s228_cache")

MAX_UNBLINDED_RUN_2224 = 17230
DATA_MAX_GB_PER_JOB = 25.0
DATA_MAX_FILES_PER_LARGE_RUN_CHUNK = 10
MC_TARGET_GB_PER_JOB = 3.0
MC_MAX_FILES_PER_JOB = 25

GRL_JSON_PATHS: tuple[Path, ...] = (
    Path("/cvmfs/faser.cern.ch/repo/sw/runlist/v10/faser_goodrunlist_2022_physics.json"),
    Path("/cvmfs/faser.cern.ch/repo/sw/runlist/v10/faser_goodrunlist_2023_physics.json"),
    Path("/cvmfs/faser.cern.ch/repo/sw/runlist/v10/faser_goodrunlist_2024_physics.json"),
)

DATA_BACK_DIRS: tuple[Path, ...] = (
    Path("/eos/experiment/faser/data0/phys/2022_back/r0021"),
    Path("/eos/experiment/faser/data0/phys/2023_back/r0021"),
    Path("/eos/experiment/faser/data0/phys/2024_back/r0022"),
)

EXCLUDED_SCHEDDS: frozenset[str] = frozenset({"bigbird20.cern.ch", "bigbird21.cern.ch"})
PREFERRED_SCHEDDS: tuple[str, ...] = (
    "bigbird18.cern.ch",
    "bigbird11.cern.ch",
    "bigbird27.cern.ch",
    "bigbird13.cern.ch",
)

ALL_BATCHES: tuple[str, ...] = ("data2224_unblind", "mc_phys_s228")

CORE_MC_DSIDS: frozenset[str] = frozenset(
    {
        "100047",
        "100049",
        "100084",
        "100120",
        "100123",
        "100124",
        "210012",
        "200082",
        "200093",
        "200139",
    }
)

# P0-4: bck/ ONLY for 100047/48/49/50/116/117 (exact same events as phy/, matches _back data!)
MC_SAMPLE_GROUPS: list[dict[str, Any]] = [
    {
        "sample_group": "pg_100047_48",
        "sample_id": 101,
        "dsid_globs": {
            "100047": ["/eos/experiment/faser/sim/mc24/particle_gun/100047/bck/s0013-r0022/*.root"],
            "100048": ["/eos/experiment/faser/sim/mc24/particle_gun/100048/bck/s0013-r0022/*.root"],
        },
    },
    {
        "sample_group": "pg_100049_50",
        "sample_id": 102,
        "dsid_globs": {
            "100049": ["/eos/experiment/faser/sim/mc24/particle_gun/100049/bck/s0015/*.root"],
            "100050": ["/eos/experiment/faser/sim/mc24/particle_gun/100050/bck/s0015/*.root"],
        },
    },
    {
        "sample_group": "pg_100084_85",
        "sample_id": 103,
        "dsid_globs": {
            "100084": ["/eos/experiment/faser/sim/mc22/particle_gun/100084/phy/s0010-r0017/*.root"],
            "100085": ["/eos/experiment/faser/sim/mc22/particle_gun/100085/phy/s0010-r0017/*.root"],
        },
    },
    {
        "sample_group": "pg_100116_17",
        "sample_id": 104,
        "dsid_globs": {
            "100116": ["/eos/experiment/faser/sim/mc24/particle_gun/100116/bck/s0012-r0019/*.root"],
            "100117": ["/eos/experiment/faser/sim/mc24/particle_gun/100117/bck/s0012-r0019/*.root"],
        },
    },
    {
        "sample_group": "pg_100120",
        "sample_id": 105,
        "dsid_globs": {
            "100120": ["/eos/experiment/faser/sim/mc24/particle_gun/100120/phy/s0013-r0020/*.root"],
        },
    },
    {
        "sample_group": "pg_100123",
        "sample_id": 106,
        "dsid_globs": {
            "100123": ["/eos/experiment/faser/sim/mc24/particle_gun/100123/phy/s0013-r0022/*.root"],
        },
    },
    {
        "sample_group": "pg_100124",
        "sample_id": 107,
        "dsid_globs": {
            "100124": ["/eos/experiment/faser/sim/mc24/particle_gun/100124/phy/s0013-r0022/*.root"],
        },
    },
    {
        "sample_group": "fluka_210012",
        "sample_id": 201,
        "dsid_globs": {
            "210012": ["/eos/experiment/faser/sim/mc24/fluka/210012/bck/s0013-r0019/*.root"],
        },
    },
    {
        "sample_group": "fluka_210013",
        "sample_id": 202,
        "dsid_globs": {
            "210013": ["/eos/experiment/faser/sim/mc24/fluka/210013/bck/s0013-r0019/*.root"],
        },
    },
    {
        "sample_group": "fluka_210017",
        "sample_id": 203,
        "dsid_globs": {
            "210017": ["/eos/experiment/faser/sim/mc24/fluka/210017/bck/s0013-r0019/*.root"],
        },
    },
    {
        "sample_group": "genie_2223",
        "sample_id": 301,
        "dsid_globs": {
            "200082": ["/eos/experiment/fasernu-data0/faser/sim/mc24/genie/200082/bck/s0014/*.root"],
            "200083": ["/eos/experiment/fasernu-data0/faser/sim/mc24/genie/200083/bck/s0014/*.root"],
            "200089": ["/eos/experiment/fasernu-data0/faser/sim/mc24/genie/200089/bck/s0014/*.root"],
        },
    },
    {
        "sample_group": "genie_24nocn",
        "sample_id": 302,
        "dsid_globs": {
            "200093": ["/eos/experiment/fasernu-data0/faser/sim/mc24/genie/200093/bck/s0014/*.root"],
            "200094": ["/eos/experiment/fasernu-data0/faser/sim/mc24/genie/200094/bck/s0014/*.root"],
            "200100": ["/eos/experiment/fasernu-data0/faser/sim/mc24/genie/200100/bck/s0014/*.root"],
        },
    },
    {
        "sample_group": "genie_24cn",
        "sample_id": 303,
        "dsid_globs": {
            "200139": ["/eos/experiment/fasernu-data0/faser/sim/mc24/genie/200139/bck/s0015/*.root"],
            "200140": ["/eos/experiment/fasernu-data0/faser/sim/mc24/genie/200140/bck/s0015/*.root"],
            "200146": ["/eos/experiment/fasernu-data0/faser/sim/mc24/genie/200146/bck/s0015/*.root"],
        },
    },
    {
        "sample_group": "genie_200131",
        "sample_id": 304,
        "dsid_globs": {
            "200131": ["/eos/experiment/fasernu-data0/faser/sim/mc24/genie/200131/bck/s0014/*.root"],
        },
    },
]


# ── Schedd Health, Blinding Validation & XRootD Helpers ──────────────────────
def is_excluded_schedd(name: str) -> bool:
    n = (name or "").strip().lower()
    return (
        n in EXCLUDED_SCHEDDS
        or n in ("bigbird20", "bigbird21")
        or n.startswith("bigbird20.")
        or n.startswith("bigbird21.")
    )


def parse_file_run_token(path: str) -> int:
    m = re.search(r"Faser-Physics-(\d{6})", os.path.basename(path))
    if m:
        return int(m.group(1))
    for seg in reversed(path.split("/")):
        if re.fullmatch(r"\d{6}", seg):
            return int(seg)
    return 0


def assert_data2224_jobs_safe(jobs: list[dict[str, Any]]) -> None:
    """Fail-closed validation of run <= 17230 on every job and file path (incl. cached plans)."""
    for j in jobs:
        for r in j.get("runs", []):
            if int(r) <= 0 or int(r) > MAX_UNBLINDED_RUN_2224:
                raise RuntimeError(f"BLINDING ABORT: job {j.get('job_id')} has forbidden run {r}!")
        for fpath in j.get("files", []):
            r_tok = parse_file_run_token(str(fpath))
            if r_tok <= 0 or r_tok > MAX_UNBLINDED_RUN_2224:
                raise RuntimeError(
                    f"BLINDING ABORT: file '{fpath}' resolves run={r_tok} (must be in [1, {MAX_UNBLINDED_RUN_2224}])!"
                )


def query_schedd_stats(timeout_sec: int = 10) -> dict[str, tuple[float, float, float]]:
    cmd = [
        "condor_status",
        "-schedd",
        "-af",
        "Name",
        "TotalIdleJobs",
        "TotalRunningJobs",
        "RecentDaemonCoreDutyCycle",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
    if res.returncode != 0:
        err = (res.stderr or "").strip().splitlines()
        raise RuntimeError(f"condor_status -schedd failed: {err[0] if err else res.returncode}")
    stats: dict[str, tuple[float, float, float]] = {}
    for line in res.stdout.splitlines():
        parts = line.strip().split()
        if len(parts) < 4:
            continue
        name = parts[0]
        if not re.fullmatch(r"bigbird\d+\.cern\.ch", name):
            continue
        try:
            idle, running, duty = float(parts[1]), float(parts[2]), float(parts[3])
        except ValueError:
            continue
        if all(math.isfinite(x) and x >= 0.0 for x in (idle, running, duty)):
            stats[name] = (idle, running, duty)
    return stats


def pick_s228_schedd(requested: str = "bigbird18.cern.ch", max_duty: float = 0.85) -> str:
    req = (requested or "").strip()
    if req.lower() in ("", "default"):
        req = "bigbird18.cern.ch"
    if req.lower() != "auto" and is_excluded_schedd(req):
        raise ValueError(f"Refusing excluded schedd '{req}' (hard-excluded: {sorted(EXCLUDED_SCHEDDS)})")

    stats = query_schedd_stats()
    if req.lower() != "auto":
        if req not in stats:
            raise RuntimeError(f"Requested schedd '{req}' not found in condor_status!")
        duty = stats[req][2]
        if duty >= max_duty:
            for cand in PREFERRED_SCHEDDS:
                if cand in stats and not is_excluded_schedd(cand) and stats[cand][2] < max_duty:
                    print(
                        f"[submit_s228] WARNING: '{req}' duty={duty:.3f} >= {max_duty:.2f}; "
                        f"falling back to healthy '{cand}' (duty={stats[cand][2]:.3f}).",
                        file=sys.stderr,
                    )
                    return cand
            raise RuntimeError(f"Requested schedd '{req}' overloaded (duty={duty:.3f}) and no healthy fallback!")
        return req

    for cand in PREFERRED_SCHEDDS:
        if cand in stats and not is_excluded_schedd(cand) and stats[cand][2] < max_duty:
            return cand
    cands = [
        (idle + 0.25 * running, duty, name)
        for name, (idle, running, duty) in stats.items()
        if not is_excluded_schedd(name) and duty < max_duty
    ]
    if not cands:
        raise RuntimeError(f"No healthy bigbird* schedd found with duty < {max_duty:.2f}!")
    cands.sort()
    return cands[0][2]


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


def single_core_env() -> dict[str, str]:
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
    return env


# ── Config / Plan Parsers ────────────────────────────────────────────────────
def parse_file_config_waveforms(file_config: Path) -> dict[str, list[str]]:
    """Extract {run_str: [waveform_paths...]} for run <= 17230 from file_config.yaml."""
    if not file_config.is_file():
        raise FileNotFoundError(f"Missing file_config.yaml: {file_config}")
    wf_map: dict[str, list[str]] = {}
    cur_run: int | None = None
    in_wf = False
    for raw in file_config.read_text().splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        m_run = re.match(r"^\s{2}(\d{4,6})\s*:\s*$", line)
        if m_run:
            cur_run = int(m_run.group(1))
            in_wf = False
            continue
        if cur_run is None or cur_run > MAX_UNBLINDED_RUN_2224:
            continue
        if re.match(r"^\s{4}waveform_paths\s*:\s*\[\s*\]\s*$", line):
            wf_map[str(cur_run)] = []
            in_wf = False
            continue
        if re.match(r"^\s{4}waveform_paths\s*:\s*$", line):
            wf_map.setdefault(str(cur_run), [])
            in_wf = True
            continue
        if re.match(r"^\s{4}\w+\s*:", line):
            in_wf = False
            continue
        if in_wf:
            m_item = re.match(r'^\s{6}-\s*"?([^"]+)"?\s*$', line)
            if m_item:
                wf_map.setdefault(str(cur_run), []).append(m_item.group(1).strip())
    return wf_map


def load_ben_3827_basenames(ben_dir: Path) -> set[str]:
    if not ben_dir.is_dir():
        raise FileNotFoundError(f"Missing Ben filelist directory: {ben_dir}")
    names: set[str] = set()
    for fname in ("2022_back_filelist.txt", "2023_back_filelist.txt", "2024_back_filelist.txt"):
        fp = ben_dir / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Missing Ben filelist: {fp}")
        for line in fp.read_text().splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                names.add(os.path.basename(s))
    if not names:
        raise RuntimeError(f"Loaded 0 basenames from {ben_dir}")
    return names


def build_data2224_jobs(ben_basenames: set[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build 2022–24_back jobs strictly <= 25 GiB (and <= 10 files for large runs)."""
    by_run: dict[int, list[tuple[str, float, bool]]] = {}
    total_files = 0
    total_in_ben = 0
    total_gb = 0.0

    for root_dir in DATA_BACK_DIRS:
        if not root_dir.is_dir():
            raise FileNotFoundError(f"Missing EOS 2022-24_back dir: {root_dir}")
        for run_dir in sorted(root_dir.iterdir()):
            if not run_dir.is_dir() or not re.fullmatch(r"\d{6}", run_dir.name):
                continue
            run_num = int(run_dir.name)
            if run_num > MAX_UNBLINDED_RUN_2224:
                raise RuntimeError(
                    f"BLINDING ABORT: found run {run_num} (> {MAX_UNBLINDED_RUN_2224}) under {root_dir}!"
                )
            rfiles = sorted(run_dir.glob("*.root"))
            if not rfiles:
                continue
            entries: list[tuple[str, float, bool]] = []
            for fp in rfiles:
                f_run = parse_file_run_token(str(fp))
                if f_run != run_num or f_run > MAX_UNBLINDED_RUN_2224:
                    raise RuntimeError(f"BLINDING ABORT: file {fp} run token {f_run} != dir {run_num}!")
                sz_gb = fp.stat().st_size / (1024.0**3)
                in_ben = fp.name in ben_basenames
                entries.append((str(fp), sz_gb, in_ben))
                total_files += 1
                total_gb += sz_gb
                if in_ben:
                    total_in_ben += 1
            by_run[run_num] = entries

    if total_files == 0:
        raise RuntimeError("Resolved 0 files across 2022-24_back EOS directories!")

    jobs: list[dict[str, Any]] = []
    cur_files: list[str] = []
    cur_runs: list[int] = []
    cur_gb = 0.0
    cur_ben = 0

    def flush_job() -> None:
        nonlocal cur_files, cur_runs, cur_gb, cur_ben
        if not cur_files:
            return
        idx = len(jobs)
        jobs.append(
            {
                "job_id": f"data2224_{idx:03d}",
                "shard_index": idx,
                "mode": "data2224_unblind",
                "sample_group": "data2224",
                "sample_id": 0,
                "runs": sorted(set(cur_runs)),
                "n_files": len(cur_files),
                "n_in_ben": cur_ben,
                "est_eos_read_gb": round(cur_gb, 3),
                "files": list(cur_files),
            }
        )
        cur_files, cur_runs, cur_gb, cur_ben = [], [], 0.0, 0

    for run_num in sorted(by_run.keys()):
        entries = by_run[run_num]
        run_gb = sum(c[1] for c in entries)
        if len(entries) > DATA_MAX_FILES_PER_LARGE_RUN_CHUNK or run_gb > DATA_MAX_GB_PER_JOB:
            flush_job()
            for fpath, sz_gb, in_ben in entries:
                if cur_files and (
                    cur_gb + sz_gb > DATA_MAX_GB_PER_JOB
                    or len(cur_files) >= DATA_MAX_FILES_PER_LARGE_RUN_CHUNK
                ):
                    flush_job()
                cur_files.append(fpath)
                cur_runs.append(run_num)
                cur_gb += sz_gb
                cur_ben += 1 if in_ben else 0
            flush_job()
            continue

        if cur_files and (cur_gb + run_gb > DATA_MAX_GB_PER_JOB):
            flush_job()
        cur_files.extend(c[0] for c in entries)
        cur_runs.append(run_num)
        cur_gb += run_gb
        cur_ben += sum(1 for c in entries if c[2])
    flush_job()

    assert_data2224_jobs_safe(jobs)
    meta = {
        "n_runs": len(by_run),
        "n_files": total_files,
        "n_in_ben_3827": total_in_ben,
        "total_gb": round(total_gb, 3),
        "n_jobs": len(jobs),
    }
    return jobs, meta


def build_mc_phys_jobs() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Dynamically glob official EOS MC datasets; abort if any core DSID has 0 files."""
    jobs: list[dict[str, Any]] = []
    dsid_counts: dict[str, dict[str, Any]] = {}
    total_files = 0
    total_gb = 0.0

    for grp in MC_SAMPLE_GROUPS:
        sg = str(grp["sample_group"])
        sid = int(grp["sample_id"])
        grp_files: list[tuple[str, float]] = []
        for dsid, patterns in grp["dsid_globs"].items():
            matched: list[str] = []
            for pat in patterns:
                matched.extend(sorted(glob.glob(pat)))
            matched = sorted(set(matched))
            gb = sum(os.path.getsize(p) for p in matched) / (1024.0**3)
            dsid_counts[dsid] = {"sample_group": sg, "n_files": len(matched), "total_gb": round(gb, 3)}
            if dsid in CORE_MC_DSIDS and len(matched) == 0:
                raise RuntimeError(f"FAIL-CLOSED: Core MC DSID {dsid} ({sg}) resolved 0 files! Globs={patterns}")
            for p in matched:
                grp_files.append((p, os.path.getsize(p) / (1024.0**3)))

        if not grp_files:
            continue
        total_files += len(grp_files)
        total_gb += sum(x[1] for x in grp_files)

        cur_f: list[str] = []
        cur_gb = 0.0
        chunk_idx = 0
        for p, sz in grp_files:
            if cur_f and (cur_gb + sz > MC_TARGET_GB_PER_JOB or len(cur_f) >= MC_MAX_FILES_PER_JOB):
                jobs.append(
                    {
                        "job_id": f"mc_{sg}_{chunk_idx:03d}",
                        "shard_index": len(jobs),
                        "mode": "mc_phys_s228",
                        "sample_group": sg,
                        "sample_id": sid,
                        "n_files": len(cur_f),
                        "est_eos_read_gb": round(cur_gb, 3),
                        "files": list(cur_f),
                    }
                )
                cur_f, cur_gb = [], 0.0
                chunk_idx += 1
            cur_f.append(p)
            cur_gb += sz
        if cur_f:
            jobs.append(
                {
                    "job_id": f"mc_{sg}_{chunk_idx:03d}",
                    "shard_index": len(jobs),
                    "mode": "mc_phys_s228",
                    "sample_group": sg,
                    "sample_id": sid,
                    "n_files": len(cur_f),
                    "est_eos_read_gb": round(cur_gb, 3),
                    "files": list(cur_f),
                }
            )

    meta = {
        "n_files": total_files,
        "total_gb": round(total_gb, 3),
        "n_jobs": len(jobs),
        "dsid_counts": dsid_counts,
    }
    return jobs, meta


# ── Worker Bundle, Runner & Condor Submit Generation ─────────────────────────
def write_worker_bundle(
    batch: str,
    stage_dir: Path,
    build_dir: Path,
    calib_dir: Path,
    jobs: list[dict[str, Any]],
    ben_basenames: set[str] | None = None,
    aux_map: dict[str, list[str]] | None = None,
) -> Path:
    bin_path = build_dir / "s228_phys_and_mc_extractor"
    if not bin_path.is_file():
        raise FileNotFoundError(f"Missing compiled binary: {bin_path}")

    lists_dir = stage_dir / "job_lists"
    shutil.rmtree(lists_dir, ignore_errors=True)
    lists_dir.mkdir(parents=True, exist_ok=True)
    for j in jobs:
        (lists_dir / f"{j['job_id']}.files.txt").write_text("\n".join(j["files"]) + "\n")

    bundle_path = stage_dir / "bundle.tar.gz"
    with tarfile.open(bundle_path, "w:gz") as tar:
        tar.add(bin_path, arcname="s228_phys_and_mc_extractor")
        tar.add(lists_dir, arcname="job_lists")
        if batch == "data2224_unblind":
            if calib_dir.is_dir():
                for fp in sorted(calib_dir.glob("*.json")):
                    tar.add(fp, arcname=f"timing_calib/{fp.name}")
            for gp in GRL_JSON_PATHS:
                if gp.is_file():
                    tar.add(gp, arcname=f"grl/{gp.name}")
            if ben_basenames is not None:
                ben_txt = stage_dir / "ben_3827_basenames.txt"
                ben_txt.write_text("\n".join(sorted(ben_basenames)) + "\n")
                tar.add(ben_txt, arcname="ben_3827_basenames.txt")
            if aux_map is not None:
                aux_json = stage_dir / "aux_waveform_map.json"
                aux_json.write_text(json.dumps(aux_map, sort_keys=True) + "\n")
                tar.add(aux_json, arcname="aux_waveform_map.json")
    return bundle_path


def write_runner_script(stage_dir: Path, batch: str, eos_tmp_root: Path) -> Path:
    tmp_url = to_xrootd_url(str(eos_tmp_root)).rstrip("/")
    if batch == "data2224_unblind":
        mode_args = (
            '    --ben-list "ben_3827_basenames.txt" \\\n'
            '    --aux-map "aux_waveform_map.json" \\\n'
            '    --timing-calib "timing_calib" \\\n'
            '    --grl-json "grl/faser_goodrunlist_2022_physics.json" \\\n'
            '    --grl-json "grl/faser_goodrunlist_2023_physics.json" \\\n'
            '    --grl-json "grl/faser_goodrunlist_2024_physics.json" \\'
        )
    else:
        mode_args = (
            '    --sample-group "$sample_group" \\\n'
            '    --sample-id "$sample_id" \\'
        )

    script = f"""#!/usr/bin/env bash
set -eo pipefail
job_id="$1"
mode="$2"
sample_group="$3"
sample_id="$4"
shard_index="$5"

scratch=$(mktemp -d "${{_CONDOR_SCRATCH_DIR:-/tmp}}/s228_{batch}.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
tar -xzf bundle.tar.gz -C "$scratch"
cd "$scratch"

set +u
source "{LCG_CPU_VIEW_SETUP}"
set -u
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

mkdir -p "out_${{job_id}}"
out_root="out_${{job_id}}/${{job_id}}.root"
out_json="out_${{job_id}}/${{job_id}}_summary.json"

/usr/bin/time -v ./s228_phys_and_mc_extractor \\
    --mode "$mode" \\
    --shard-index "$shard_index" \\
    --input-list "job_lists/${{job_id}}.files.txt" \\
{mode_args}
    --output "$out_root" \\
    --summary-json "$out_json"

# Atomic stage-out: ROOT shard FIRST, summary JSON SECOND as completion marker
xrdcp --retry 3 --silent --force --posc "$out_root" "{tmp_url}/{batch}/${{job_id}}.root"
xrdcp --retry 3 --silent --force --posc "$out_json" "{tmp_url}/summaries/{batch}/${{job_id}}_summary.json"
"""
    runner = stage_dir / f"run_s228_{batch}.sh"
    runner.write_text(script)
    runner.chmod(0o755)
    return runner


def write_condor_submit(
    stage_dir: Path,
    batch: str,
    jobs: list[dict[str, Any]],
    memory_mb: int,
    disk_mb: int,
    flavour: str,
) -> Path:
    logs_dir = stage_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    args_file = stage_dir / "jobs.args"
    lines = [
        f"{j['job_id']} {j['mode']} {j['sample_group']} {int(j['sample_id'])} {int(j['shard_index'])}"
        for j in jobs
    ]
    args_file.write_text("\n".join(lines) + ("\n" if lines else ""))

    runner_name = f"run_s228_{batch}.sh"
    sub_text = f"""universe = vanilla
initialdir = {stage_dir}
executable = /bin/bash
transfer_executable = False
arguments = {runner_name} $(job_id) $(mode) $(sample_group) $(sample_id) $(shard_index)
should_transfer_files = YES
when_to_transfer_output = ON_EXIT
transfer_input_files = {stage_dir / runner_name},{stage_dir / "bundle.tar.gz"}
transfer_output_files = ""
MY.SendCredential = True
requirements = (OpSysAndVer =?= "AlmaLinux9")
output = {logs_dir}/$(job_id)_$(ClusterId).out
error = {logs_dir}/$(job_id)_$(ClusterId).err
log = {logs_dir}/condor.log
request_cpus = 1
request_memory = {memory_mb} MB
request_disk = {disk_mb * 1024} KB
+JobFlavour = "{flavour}"
max_retries = 2
queue job_id,mode,sample_group,sample_id,shard_index from jobs.args
"""
    sub_path = stage_dir / "condor.sub"
    sub_path.write_text(sub_text)
    return sub_path


# ── Status, Single-Core Merge & Safe EOS Cleanup ─────────────────────────────
def check_completed_jobs(
    eos_tmp_root: Path,
    batch: str,
    jobs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    done: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    errors: list[str] = []
    for j in jobs:
        jid = j["job_id"]
        sp = eos_tmp_root / "summaries" / batch / f"{jid}_summary.json"
        rp = eos_tmp_root / batch / f"{jid}.root"
        if sp.is_file() and sp.stat().st_size > 20 and rp.is_file() and rp.stat().st_size > 200:
            try:
                sj = json.loads(sp.read_text())
                if batch == "data2224_unblind" and int(sj.get("n_run_gt_17230_seen", 1)) != 0:
                    errors.append(f"{jid}: n_run_gt_17230_seen={sj.get('n_run_gt_17230_seen')}")
                    pending.append(j)
                    continue
                if batch == "mc_phys_s228":
                    n_lt0 = int(sj.get("n_lt0", 0))
                    n_lt0_ok = int(sj.get("n_lt0_truth_ok", 0))
                    if n_lt0 > 0 and n_lt0_ok != n_lt0:
                        errors.append(f"{jid}: lt0_truth_ok={n_lt0_ok}/{n_lt0}")
                done.append(j)
                continue
            except (OSError, json.JSONDecodeError, ValueError, TypeError):
                pass
        pending.append(j)
    return done, pending, errors


def merge_batch(
    eos_tmp_root: Path,
    cache_dir: Path,
    batch: str,
    jobs: list[dict[str, Any]],
) -> dict[str, Any]:
    done, pending, errors = check_completed_jobs(eos_tmp_root, batch, jobs)
    if errors:
        raise RuntimeError(f"[merge:{batch}] Integrity violation: " + "; ".join(errors[:5]))
    if pending:
        raise RuntimeError(
            f"[merge:{batch}] {len(pending)}/{len(jobs)} jobs incomplete (first: {pending[0]['job_id']})"
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    out_name = "s228_data2224_merged.root" if batch == "data2224_unblind" else "s228_mc_merged.root"
    out_root = cache_dir / out_name
    tmp_root = cache_dir / f".tmp_{out_name}"
    shard_roots = [str(eos_tmp_root / batch / f"{j['job_id']}.root") for j in done]

    if len(shard_roots) == 1:
        shutil.copy2(shard_roots[0], tmp_root)
    else:
        hadd_bin = shutil.which("hadd")
        if not hadd_bin:
            raise RuntimeError("Missing 'hadd' in PATH; source Env A (LCG_109 gcc15) before --merge.")
        cmd = [hadd_bin, "-f509", str(tmp_root)] + shard_roots
        print(f"[merge:{batch}] Single-core hadd -f509 ({len(shard_roots)} shards) -> {out_root}")
        subprocess.run(cmd, env=single_core_env(), check=True)
    os.replace(tmp_root, out_root)

    agg: dict[str, Any] = {
        "tool": "submit_s228_condor_merged",
        "schema_version": 22802,
        "batch": batch,
        "n_shards": len(done),
        "merged_root": str(out_root),
        "merged_size_mb": round(out_root.stat().st_size / (1024.0**2), 2),
    }
    int_keys = (
        [
            "n_input_files",
            "n_files_opened",
            "n_zero_entry_files",
            "n_events_read",
            "n_drop_dist_coll_3564",
            "n_run_gt_17230_seen",
            "n_ledger_rows",
            "n_ineff_cand_rows",
        ]
        if batch == "data2224_unblind"
        else [
            "n_input_files",
            "n_files_opened",
            "n_zero_entry_files",
            "n_total",
            "n_lt0",
            "n_lt0_truth_ok",
            "n_ltge1",
            "n_ltge1_truth_ok",
            "n_mc_fake_rows",
        ]
    )
    for k in int_keys:
        agg[k] = 0
    for j in done:
        sj = json.loads((eos_tmp_root / "summaries" / batch / f"{j['job_id']}_summary.json").read_text())
        for k in int_keys:
            agg[k] += int(sj.get(k, 0))
    if batch == "mc_phys_s228":
        agg["frac_truth_ok_given_lt0"] = (
            agg["n_lt0_truth_ok"] / agg["n_lt0"] if agg["n_lt0"] > 0 else 1.0
        )

    out_json = cache_dir / f"{out_root.stem}_summary.json"
    tmp_json = cache_dir / f".tmp_{out_root.stem}_summary.json"
    tmp_json.write_text(json.dumps(agg, indent=2) + "\n")
    os.replace(tmp_json, out_json)
    print(f"[merge:{batch}] OK {out_root} ({agg['merged_size_mb']} MB), summary={out_json}")
    return agg


def cleanup_eos_tmp(eos_tmp_root: Path, cache_dir: Path) -> None:
    ntuples_root = (REPO_DIR / "ntuples").resolve()
    target = eos_tmp_root.resolve()
    if ntuples_root not in target.parents or "stage228" not in target.name or not target.name.endswith("_tmp"):
        raise RuntimeError(f"Refusing unsafe --cleanup-eos-tmp target: {target}")
    audit_path = cache_dir / "s228_merge_audit.json"
    if not audit_path.is_file():
        raise RuntimeError(f"Refusing --cleanup-eos-tmp: missing verified merge audit {audit_path}")
    audit = json.loads(audit_path.read_text())
    n_merged = int(audit.get("n_shards_merged", 0))
    n_exp = int(audit.get("n_shards_expected", -1))
    if n_merged <= 0 or n_merged != n_exp:
        raise RuntimeError(f"Refusing --cleanup-eos-tmp: merge audit incomplete ({n_merged}/{n_exp})!")
    for binfo in audit.get("batches", {}).values():
        rp = Path(binfo["merged_root"])
        if not rp.is_file() or rp.stat().st_size < 200:
            raise RuntimeError(f"Refusing --cleanup-eos-tmp: missing merged file {rp}")
    if target.exists():
        shutil.rmtree(target)
        print(f"[cleanup-eos-tmp] Deleted {target}")
    else:
        print(f"[cleanup-eos-tmp] Already clean: {target}")


# ── CLI Entrypoint ───────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 228 WP1 HTCondor Submitter & Single-Core Merger")
    ap.add_argument("--batch", choices=["data2224_unblind", "mc_phys_s228", "all"], default="all")
    ap.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    ap.add_argument("--file-config", type=Path, default=DEFAULT_FILE_CONFIG)
    ap.add_argument("--calib-dir", type=Path, default=DEFAULT_CALIB_DIR)
    ap.add_argument("--ben-list-dir", type=Path, default=DEFAULT_BEN_LIST_DIR)
    ap.add_argument("--condor-dir", type=Path, default=DEFAULT_CONDOR_DIR)
    ap.add_argument("--eos-subdir", default=DEFAULT_EOS_SUBDIR)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--schedd", default="bigbird18.cern.ch")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--status-only", action="store_true")
    ap.add_argument("--rebuild-plan", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--cleanup-eos-tmp", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    batches = list(ALL_BATCHES) if args.batch == "all" else [args.batch]
    eos_tmp_root = REPO_DIR / args.eos_subdir.strip().strip("/")

    if args.cleanup_eos_tmp and not args.merge:
        cleanup_eos_tmp(eos_tmp_root, args.cache_dir)
        return 0

    ben_basenames: set[str] | None = None
    aux_map: dict[str, list[str]] | None = None
    if "data2224_unblind" in batches and not args.merge and not args.status_only:
        ben_basenames = load_ben_3827_basenames(args.ben_list_dir)
        aux_map = parse_file_config_waveforms(args.file_config)

    planned: list[tuple[str, Path, list[dict[str, Any]]]] = []
    total_expected = 0
    for batch in batches:
        stage_dir = resolve_condor_dir(args.condor_dir) / batch
        stage_dir.mkdir(parents=True, exist_ok=True)
        plan_file = stage_dir / "jobs_plan.json"
        meta_file = stage_dir / "jobs_plan.meta.json"
        if plan_file.is_file() and not args.rebuild_plan:
            jobs = json.loads(plan_file.read_text())
            for idx, j in enumerate(jobs):
                if "shard_index" not in j:
                    j["shard_index"] = idx
            if batch == "data2224_unblind":
                assert_data2224_jobs_safe(jobs)
        else:
            if batch == "data2224_unblind":
                if ben_basenames is None:
                    ben_basenames = load_ben_3827_basenames(args.ben_list_dir)
                jobs, meta = build_data2224_jobs(ben_basenames)
            else:
                jobs, meta = build_mc_phys_jobs()
            plan_file.write_text(json.dumps(jobs, indent=2) + "\n")
            meta_file.write_text(json.dumps(meta, indent=2) + "\n")
        total_expected += len(jobs)
        planned.append((batch, stage_dir, jobs))

    schedd = (
        None
        if (args.dry_run or args.status_only or args.merge)
        else pick_s228_schedd(args.schedd)
    )

    merge_results: dict[str, Any] = {}
    total_merged = 0
    for batch, stage_dir, jobs in planned:
        if args.merge:
            mres = merge_batch(eos_tmp_root, args.cache_dir, batch, jobs)
            merge_results[batch] = mres
            total_merged += int(mres["n_shards"])
            continue

        done, pending, errors = check_completed_jobs(eos_tmp_root, batch, jobs)
        est_gb = sum(float(j.get("est_eos_read_gb", 0.0)) for j in jobs)
        print(
            f"[s228:{batch}] jobs={len(jobs)} (done={len(done)}, pending={len(pending)}), "
            f"est_eos_read={est_gb:.2f} GB"
        )
        if errors:
            print(f"[s228:{batch}] INTEGRITY ERROR: {errors[:5]}", file=sys.stderr)
            return 2
        if args.status_only or not pending:
            continue

        mem_mb = 2500 if batch == "data2224_unblind" else 2000
        flavour = "longlunch" if batch == "data2224_unblind" else "microcentury"
        write_runner_script(stage_dir, batch, eos_tmp_root)
        sub_path = write_condor_submit(stage_dir, batch, pending, mem_mb, 4000, flavour)
        if args.dry_run:
            print(f"[dry-run] Prepared {sub_path} ({len(pending)} pending jobs, flavour={flavour}, ram={mem_mb} MB)")
            continue

        (eos_tmp_root / batch).mkdir(parents=True, exist_ok=True)
        (eos_tmp_root / "summaries" / batch).mkdir(parents=True, exist_ok=True)
        write_worker_bundle(
            batch,
            stage_dir,
            args.build_dir,
            args.calib_dir,
            jobs,
            ben_basenames=ben_basenames,
            aux_map=aux_map,
        )
        cmd = build_condor_submit_cmd(sub_path, schedd)
        env = build_condor_submit_env(schedd)
        print(f"[submit:{batch}] {' '.join(cmd)}")
        subprocess.run(cmd, cwd=stage_dir, env=env, check=True)
        print(format_condor_q_hint(schedd))

    if args.merge:
        audit = {
            "tool": "submit_s228_condor_merge_audit",
            "schema_version": 22802,
            "n_shards_merged": total_merged,
            "n_shards_expected": total_expected,
            "batches": merge_results,
        }
        aname = "s228_merge_audit.json" if args.batch == "all" else f"s228_merge_audit_{args.batch}.json"
        apath = args.cache_dir / aname
        tpath = args.cache_dir / f".tmp_{aname}"
        tpath.write_text(json.dumps(audit, indent=2) + "\n")
        os.replace(tpath, apath)
        print(f"[merge:{args.batch}] VERIFIED {total_merged}/{total_expected} shards, audit={apath}")
        if args.cleanup_eos_tmp and args.batch == "all":
            cleanup_eos_tmp(eos_tmp_root, args.cache_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
