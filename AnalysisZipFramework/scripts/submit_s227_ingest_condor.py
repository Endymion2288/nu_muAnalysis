#!/usr/bin/env python3
"""
Stage 227 WP1 — HTCondor Job Packager, Submitter, Single-Core `--merge`, &
`--cleanup-eos-tmp` Driver for `s227_vault_and_mc_extractor` (Schema 22701).

Sub-batches (`--batch`):
  - `vault`         : 34 jobs (`Run3PhysicsVault` v1: data 30, fluka 1, genie 2, cosmic 1)
  - `mc_muon_nh`    : 16 jobs (unused EOS muon guns, NH FTFP/QGSP/linE/end, wide FLUKA 210007)
  - `mc_genie_down` : 30 jobs (100 ab^-1 downstream GENIE 200078-79, 200190-212)
  - `data_vetogm`   : ~43 jobs (Tier-2A 2025/p0014 `vetogm_active`, default stride 2)
  - `data_wide`     : ~30 jobs (Tier-2B all other eras, default 1.5% stride = 67)
  - `all`           : all 5 sub-batches (~153 jobs total; est. EOS read ~119 GB < 150 GB)

Staging dir  : ~/condor/nu_muAnalysis/stage227_study/ingest/<batch>/
EOS temp     : ntuples/stage227_ingest_tmp/
Merged cache : /tmp/xcheng_s227_cache/
Env A        : LCG_109 gcc15 (`LCG_CPU_VIEW_SETUP`)
Schedds      : `--schedd auto` hard-excluding `bigbird20.cern.ch` & `bigbird21.cern.ch`
               and any schedd with `RecentDaemonCoreDutyCycle >= 0.85` (NO silent default fallback).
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
DEFAULT_CONDOR_DIR = DEFAULT_CONDOR_ROOT / "stage227_study" / "ingest"
DEFAULT_VAULT_DIR = REPO_DIR / "ntuples" / "run3_physics_vault_v1"
DEFAULT_BUILD_DIR = REPO_DIR / "build_s227"
DEFAULT_CALIB_DIR = REPO_DIR / "AnalysisZipFramework" / "config" / "timing_calib"
DEFAULT_MANIFEST = DEFAULT_CALIB_DIR / "run3_timing_manifest.json"
DEFAULT_EOS_SUBDIR = "ntuples/stage227_ingest_tmp"
DEFAULT_CACHE_DIR = Path("/tmp/xcheng_s227_cache")
DEFAULT_PRE_VETOGM_OFFSETS = DEFAULT_CACHE_DIR / "pre_vetogm_offsets.json"
MAX_EOS_READ_GB = 150.0

EXCLUDED_SCHEDDS: frozenset[str] = frozenset(
    {
        "bigbird20.cern.ch",
        "bigbird21.cern.ch",
    }
)

ALL_BATCHES = ("vault", "mc_muon_nh", "mc_genie_down", "data_vetogm", "data_wide")

VAULT_FILES_PER_JOB: dict[str, int] = {
    "data": 10,
    "fluka": 10,
    "genie": 5,
    "cosmic": 12,
}

# Exact §0 Table 12 unused official EOS MC specifications
MC_MUON_NH_GROUPS: list[dict[str, Any]] = [
    {
        "group": "mu_large_r",
        "sample": "mc_muon_eos",
        "source_id": 4,
        "stratum_id": 1,
        "stride": 1,
        "files_per_job": 20,
        "globs": [
            "/eos/experiment/faser/sim/mc22/particle_gun/100084/phy/s0010-r0017/*.root",
            "/eos/experiment/faser/sim/mc22/particle_gun/100085/phy/s0010-r0017/*.root",
        ],
    },
    {
        "group": "mu_2d_fluka",
        "sample": "mc_muon_eos",
        "source_id": 4,
        "stratum_id": 2,
        "stride": 1,
        "files_per_job": 20,
        "globs": [
            "/eos/experiment/faser/sim/mc24/particle_gun/100116/bck/s0012-r0019/*.root",
            "/eos/experiment/faser/sim/mc24/particle_gun/100117/bck/s0012-r0019/*.root",
        ],
    },
    {
        "group": "mu_floor",
        "sample": "mc_muon_eos",
        "source_id": 4,
        "stratum_id": 3,
        "stride": 1,
        "files_per_job": 20,
        "globs": [
            "/eos/experiment/faser/sim/mc24/particle_gun/100120/phy/s0013-r0020/*.root",
        ],
    },
    {
        "group": "mu_2324_datalike",
        "sample": "mc_muon_eos",
        "source_id": 4,
        "stratum_id": 4,
        "stride": 1,
        "files_per_job": 20,
        "globs": [
            "/eos/experiment/faser/sim/mc24/particle_gun/100123/phy/s0013-r0022/*.root",
            "/eos/experiment/faser/sim/mc24/particle_gun/100124/phy/s0013-r0022/*.root",
        ],
    },
    {
        "group": "mu_calonu_5mrad",
        "sample": "mc_muon_eos",
        "source_id": 4,
        "stratum_id": 5,
        "stride": 5,  # 20% deterministic stride (~40 files, weight=5.0)
        "files_per_job": 20,
        "globs": [
            "/eos/experiment/faser/sim/mc24/particle_gun/100049/bck/s0015/*.root",
            "/eos/experiment/faser/sim/mc24/particle_gun/100050/bck/s0015/*.root",
        ],
    },
    {
        "group": "nh_ftfp_bert",
        "sample": "mc_nh_eos",
        "source_id": 5,
        "stratum_id": 10,
        "stride": 1,
        "files_per_job": 40,
        "globs": [
            f"/eos/experiment/fasernu-data0/faser/sim/mc22/particle_gun/{r}/phy/s0010-r0015/*.root"
            for r in range(100090, 100096)
        ],
    },
    {
        "group": "nh_qgsp_bert",
        "sample": "mc_nh_eos",
        "source_id": 5,
        "stratum_id": 11,
        "stride": 1,
        "files_per_job": 40,
        "globs": [
            f"/eos/experiment/fasernu-data0/faser/sim/mc22/particle_gun/{r}/phy/s0010-r0017/*.root"
            for r in range(100096, 100102)
        ],
    },
    {
        "group": "nh_m3m_line",
        "sample": "mc_nh_eos",
        "source_id": 5,
        "stratum_id": 12,
        "stride": 1,
        "files_per_job": 30,
        "globs": [
            f"/eos/experiment/fasernu-data0/faser/sim/mc22/particle_gun/{r}/phy/s0010-r0017/*.root"
            for r in range(100110, 100113)
        ],
    },
    {
        "group": "nh_end_fasernu",
        "sample": "mc_nh_eos",
        "source_id": 5,
        "stratum_id": 13,
        "stride": 1,
        "files_per_job": 20,
        "globs": [
            "/eos/experiment/faser/sim/mc24/particle_gun/100130/phy/s0013-r0020/*.root",
            "/eos/experiment/faser/sim/mc24/particle_gun/100131/phy/s0013-r0020/*.root",
        ],
    },
    {
        "group": "fluka_210007_snd",
        "sample": "fluka_210007",
        "source_id": 3,
        "stratum_id": 20,
        "stride": 1,
        "files_per_job": 15,
        "globs": [
            "/eos/experiment/fasernu-data0/faser/sim/mc22/fluka/210007/bck/s0010-r0019/*.root",
        ],
    },
]

MC_GENIE_DOWN_GROUPS: list[dict[str, Any]] = [
    {
        "group": "genie_mag_s0014",
        "sample": "genie_down100",
        "source_id": 7,
        "stratum_id": 30,
        "stride": 1,
        "files_per_job": 100,
        "globs": [
            "/eos/experiment/fasernu-data0/faser/sim/mc24/genie/200078/bck/s0014/*.root",
        ],
    },
    {
        "group": "genie_mag_s0015",
        "sample": "genie_down100",
        "source_id": 7,
        "stratum_id": 31,
        "stride": 1,
        "files_per_job": 100,
        "globs": [
            "/eos/experiment/fasernu-data0/faser/sim/mc24/genie/200079/bck/s0015/*.root",
        ],
    },
    {
        "group": "genie_down100_2024",
        "sample": "genie_down100",
        "source_id": 7,
        "stratum_id": 32,
        "stride": 1,
        "files_per_job": 100,
        "globs": [
            f"/eos/experiment/fasernu-data0/faser/sim/mc24/genie/{r}/bck/s0014/*.root"
            for r in range(200190, 200205)
        ],
    },
    {
        "group": "genie_down100_2223",
        "sample": "genie_down100",
        "source_id": 7,
        "stratum_id": 33,
        "stride": 1,
        "files_per_job": 100,
        "globs": [
            f"/eos/experiment/fasernu-data0/faser/sim/mc24/genie/{r}/bck/s0014/*.root"
            for r in range(200205, 200213)
        ],
    },
]


def _is_excluded_schedd(name: str) -> bool:
    n = (name or "").strip().lower()
    return (
        n in EXCLUDED_SCHEDDS
        or n in ("bigbird20", "bigbird21")
        or n.startswith("bigbird20.")
        or n.startswith("bigbird21.")
    )


def _assert_default_schedd_safe(
    max_duty: float = 0.85,
    timeout_sec: int = 10,
) -> None:
    env_host = os.environ.get("_condor_SCHEDD_HOST", "").strip()
    if env_host:
        _assert_explicit_schedd_healthy(env_host, max_duty=max_duty, timeout_sec=timeout_sec)
        return
    try:
        res = subprocess.run(
            ["condor_config_val", "SCHEDD_HOST"],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(
            f"Cannot verify local default schedd is not in {sorted(EXCLUDED_SCHEDDS)} ({exc}); "
            "pass an explicit healthy --schedd bigbirdXX.cern.ch."
        ) from exc
    host = (res.stdout or "").strip()
    if res.returncode != 0 or not host:
        raise RuntimeError(
            f"Fail-closed: condor_config_val SCHEDD_HOST returned rc={res.returncode} host='{host}'; "
            "refusing unverified default schedd (pass --schedd auto or explicit healthy bigbirdXX.cern.ch)."
        )
    _assert_explicit_schedd_healthy(host, max_duty=max_duty, timeout_sec=timeout_sec)


def _assert_explicit_schedd_healthy(
    schedd_host: str,
    max_duty: float = 0.85,
    timeout_sec: int = 10,
) -> None:
    if _is_excluded_schedd(schedd_host):
        raise ValueError(
            f"Refusing excluded schedd '{schedd_host}': Stage 227 hard-excludes {sorted(EXCLUDED_SCHEDDS)}!"
        )
    cmd = [
        "condor_status",
        "-schedd",
        schedd_host,
        "-af",
        "Name",
        "RecentDaemonCoreDutyCycle",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(
            f"Cannot verify RecentDaemonCoreDutyCycle for explicit schedd '{schedd_host}' ({exc})."
        ) from exc
    if res.returncode != 0:
        raise RuntimeError(
            f"condor_status failed for explicit schedd '{schedd_host}' (rc={res.returncode})."
        )
    parsed_duty: float | None = None
    for raw_line in res.stdout.splitlines():
        parts = raw_line.strip().split()
        if len(parts) >= 2:
            try:
                val = float(parts[1])
                if math.isfinite(val):
                    parsed_duty = val
                    break
            except ValueError:
                continue
    if parsed_duty is None:
        raise RuntimeError(
            f"Fail-closed: could not read RecentDaemonCoreDutyCycle for explicit schedd '{schedd_host}'."
        )
    if parsed_duty < 0.0 or parsed_duty >= max_duty:
        raise RuntimeError(
            f"Refusing overloaded schedd '{schedd_host}': "
            f"RecentDaemonCoreDutyCycle={parsed_duty:.3f} >= {max_duty:.2f}!"
        )


def pick_s227_schedd(
    requested: str = "auto",
    max_duty: float = 0.85,
    timeout_sec: int = 10,
) -> str | None:
    """Resolve a healthy HTCondor schedd while hard-excluding bigbird20/21 & duty >= 0.85."""
    req = (requested or "").strip()
    if not req or req.lower() == "default":
        _assert_default_schedd_safe(max_duty=max_duty, timeout_sec=timeout_sec)
        return None
    if req.lower() != "auto":
        _assert_explicit_schedd_healthy(req, max_duty=max_duty, timeout_sec=timeout_sec)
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
        raise RuntimeError(
            f"[submit_s227_ingest] condor_status failed ({exc}); "
            f"refusing unverified default schedd (hard-excluding {sorted(EXCLUDED_SCHEDDS)})."
        ) from exc

    if res.returncode != 0:
        err_lines = (res.stderr or "").strip().splitlines()
        detail = err_lines[0] if err_lines else f"rc={res.returncode}"
        raise RuntimeError(
            f"[submit_s227_ingest] condor_status returned {detail}; "
            f"refusing unverified default schedd (hard-excluding {sorted(EXCLUDED_SCHEDDS)})."
        )

    candidates: list[tuple[float, float, str]] = []
    for raw_line in res.stdout.splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 4:
            continue
        name = parts[0]
        if not re.fullmatch(r"bigbird\d+\.cern\.ch", name):
            continue
        if _is_excluded_schedd(name):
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
        raise RuntimeError(
            f"[submit_s227_ingest] No healthy bigbird*.cern.ch schedd available "
            f"(duty < {max_duty:.2f}, hard-excluding {sorted(EXCLUDED_SCHEDDS)})."
        )

    candidates.sort()
    chosen = candidates[0][2]
    assert not _is_excluded_schedd(chosen)
    return chosen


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


def chunk_list(items: list[Any], chunk_size: int) -> list[list[Any]]:
    n = max(1, int(chunk_size))
    return [items[i : i + n] for i in range(0, len(items), n)]


def build_vault_jobs(vault_dir: Path) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    source_map = {"data": 0, "fluka": 3, "genie": 6, "cosmic": 9}
    out_sample_map = {
        "data": "data_vault",
        "fluka": "fluka_v6",
        "genie": "genie_v7",
        "cosmic": "cosmic_vault",
    }
    for samp in ("data", "fluka", "genie", "cosmic"):
        pat = str(vault_dir / samp / f"*vault_{samp}.root")
        matched = sorted(glob.glob(pat))
        fpj = VAULT_FILES_PER_JOB[samp]
        for idx, chunk in enumerate(chunk_list(matched, fpj)):
            gross_bytes = sum(os.path.getsize(p) for p in chunk if os.path.isfile(p))
            gross_gb = gross_bytes / (1024**3)
            jobs.append(
                {
                    "job_id": f"vault_{samp}_{idx:04d}",
                    "batch": "vault",
                    "mode": "vault",
                    "extractor_sample": samp,
                    "merge_stream": out_sample_map[samp],
                    "source_id": source_map[samp],
                    "stratum_id": 0,
                    "stride_weight": 1.0,
                    "files": [to_xrootd_url(p) for p in chunk],
                    "n_files": len(chunk),
                    "gross_gb": round(gross_gb, 4),
                    "est_eos_read_gb": 0.0,  # local Vault (not raw EOS PHYS)
                }
            )
    return jobs


def build_mc_phys_jobs(batch: str, groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for g in groups:
        matched: list[str] = []
        for pat in g["globs"]:
            matched.extend(sorted(glob.glob(pat)))
        matched = sorted(set(matched))
        stride = max(1, int(g.get("stride", 1)))
        if stride > 1:
            matched = [p for idx, p in enumerate(matched) if (idx % stride) == 0]
        fpj = int(g["files_per_job"])
        for idx, chunk in enumerate(chunk_list(matched, fpj)):
            gross_bytes = sum(os.path.getsize(p) for p in chunk if os.path.isfile(p))
            gross_gb = gross_bytes / (1024**3)
            jobs.append(
                {
                    "job_id": f"{g['group']}_{idx:04d}",
                    "batch": batch,
                    "mode": "mc_phys",
                    "extractor_sample": g["sample"],
                    "merge_stream": g["sample"],
                    "source_id": int(g["source_id"]),
                    "stratum_id": int(g["stratum_id"]),
                    "stride_weight": float(stride),
                    "files": [to_xrootd_url(p) for p in chunk],
                    "n_files": len(chunk),
                    "gross_gb": round(gross_gb, 4),
                    "est_eos_read_gb": round(gross_gb * 0.11, 4),
                }
            )
    return jobs


def build_data_phys_jobs(
    manifest_path: Path,
    batch: str,
    stride: int,
    files_per_job: int,
) -> list[dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text())
    runs_dict = manifest.get("runs", {})
    selected_files: list[str] = []

    for run_str in sorted(runs_dict.keys(), key=lambda x: int(x)):
        meta = runs_dict[run_str]
        if not bool(meta.get("timing_valid", True)):
            continue
        if bool(meta.get("dead_vetonu_hv", False)):
            continue
        is_vg_active = bool(meta.get("vetogm_active", False))
        if batch == "data_vetogm" and not is_vg_active:
            continue
        if batch == "data_wide" and is_vg_active:
            continue
        reco_tag = str(meta.get("reco_tag", "")).strip()
        if not reco_tag:
            continue
        run_num = int(run_str)
        run_dir = Path("/eos/experiment/faser/phys") / reco_tag / f"{run_num:06d}"
        run_files = sorted(glob.glob(str(run_dir / "*-PHYS.root")))
        selected_files.extend(run_files)

    stride_i = max(1, int(stride))
    strided = [p for idx, p in enumerate(selected_files) if (idx % stride_i) == 0]
    src_id = 1 if batch == "data_vetogm" else 2
    jobs: list[dict[str, Any]] = []
    for idx, chunk in enumerate(chunk_list(strided, files_per_job)):
        gross_bytes = sum(os.path.getsize(p) for p in chunk if os.path.isfile(p))
        gross_gb = gross_bytes / (1024**3)
        jobs.append(
            {
                "job_id": f"{batch}_{idx:04d}",
                "batch": batch,
                "mode": batch,
                "extractor_sample": batch,
                "merge_stream": batch,
                "source_id": src_id,
                "stratum_id": 0,
                "stride_weight": float(stride_i),
                "files": [to_xrootd_url(p) for p in chunk],
                "n_files": len(chunk),
                "gross_gb": round(gross_gb, 4),
                "est_eos_read_gb": round(gross_gb * 0.095, 4),
            }
        )
    return jobs


def write_worker_bundle(
    stage_dir: Path,
    build_dir: Path,
    calib_dir: Path,
    manifest_path: Path,
    pre_vetogm_path: Path | None,
    jobs: list[dict[str, Any]],
) -> Path:
    bin_path = build_dir / "s227_vault_and_mc_extractor"
    if not bin_path.is_file():
        raise FileNotFoundError(f"Missing compiled binary: {bin_path}")
    bundle_path = stage_dir / "bundle.tar.gz"

    with tarfile.open(bundle_path, "w:gz") as tar:
        tar.add(bin_path, arcname="s227_vault_and_mc_extractor")
        if calib_dir.is_dir():
            for fp in sorted(calib_dir.glob("*.json")):
                tar.add(fp, arcname=f"timing_calib/{fp.name}")
        if manifest_path.is_file():
            tar.add(manifest_path, arcname="run3_timing_manifest.json")
            # Pack local fallback copies of GRL JSONs listed in manifest
            try:
                mdata = json.loads(manifest_path.read_text())
                for gpath in mdata.get("grl_jsons", []):
                    gp = Path(gpath)
                    if gp.is_file():
                        tar.add(gp, arcname=f"grl/{gp.name}")
            except (OSError, json.JSONDecodeError, ValueError, TypeError):
                pass
        if pre_vetogm_path is not None and pre_vetogm_path.is_file():
            tar.add(pre_vetogm_path, arcname="pre_vetogm_offsets.json")

        # Pack FULL jobs.json & file lists (never partial subset!)
        (stage_dir / "jobs_full.json").write_text(json.dumps(jobs, indent=2) + "\n")
        tar.add(stage_dir / "jobs_full.json", arcname="jobs_full.json")

        lists_dir = stage_dir / "job_lists"
        shutil.rmtree(lists_dir, ignore_errors=True)
        lists_dir.mkdir(parents=True, exist_ok=True)
        for j in jobs:
            (lists_dir / f"{j['job_id']}.files.txt").write_text("\n".join(j["files"]) + "\n")
        tar.add(lists_dir, arcname="job_lists")
    return bundle_path


def render_runner_script(
    batch: str,
    eos_tmp_root: Path,
    allow_no_vetogm_offsets: bool = False,
) -> str:
    tmp_url_base = to_xrootd_url(str(eos_tmp_root)).rstrip("/")
    allow_flag_block = (
        '    extra_args+=(--allow-no-vetogm-offsets)\n'
        if allow_no_vetogm_offsets
        else ""
    )
    return f"""#!/usr/bin/env bash
set -eo pipefail
job_id="$1"
mode="$2"
sample="$3"
source_id="$4"
stratum_id="$5"
stride_weight="$6"

scratch=$(mktemp -d "${{_CONDOR_SCRATCH_DIR:-/tmp}}/s227_ingest_{batch}.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
tar -xzf bundle.tar.gz -C "$scratch"
cd "$scratch"

# Env A (LCG_109 gcc15) + strict 1-core CPU + XRootD 5.9.1 anti-deadlock env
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

extra_args=()
if [[ -f "pre_vetogm_offsets.json" ]]; then
    extra_args+=(--pre-vetogm-offsets "pre_vetogm_offsets.json")
elif [[ "$mode" == "data_vetogm" ]]; then
{allow_flag_block}    :
fi

/usr/bin/time -v ./s227_vault_and_mc_extractor \\
    --mode "$mode" \\
    --sample "$sample" \\
    --source-id "$source_id" \\
    --stratum-id "$stratum_id" \\
    --stride-weight "$stride_weight" \\
    --input-list "job_lists/${{job_id}}.files.txt" \\
    --timing-calib timing_calib \\
    --manifest run3_timing_manifest.json \\
    "${{extra_args[@]}}" \\
    --output "$out_root" \\
    --summary-json "$out_json"

# Atomic stage-out: ROOT shard FIRST, summary JSON SECOND as completion marker
xrdcp --retry 3 --silent --force --posc "$out_root" "{tmp_url_base}/{batch}/${{job_id}}.root"
xrdcp --retry 3 --silent --force --posc "$out_json" "{tmp_url_base}/summaries/{batch}/${{job_id}}_summary.json"
"""


def write_runner_script(
    stage_dir: Path,
    batch: str,
    eos_tmp_root: Path,
    allow_no_vetogm_offsets: bool = False,
) -> Path:
    runner = stage_dir / "run_s227_ingest.sh"
    runner.write_text(render_runner_script(batch, eos_tmp_root, allow_no_vetogm_offsets=allow_no_vetogm_offsets))
    runner.chmod(0o755)
    return runner


def write_condor_submit(
    stage_dir: Path,
    jobs: list[dict[str, Any]],
    memory_mb: int,
    disk_mb: int,
    flavour: str,
) -> Path:
    logs_dir = stage_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    args_file = stage_dir / "jobs.args"
    lines = [
        f"{j['job_id']} {j['mode']} {j['extractor_sample']} "
        f"{int(j['source_id'])} {int(j['stratum_id'])} {float(j['stride_weight']):.6f}"
        for j in jobs
    ]
    args_file.write_text("\n".join(lines) + ("\n" if lines else ""))

    sub_text = f"""universe = vanilla
initialdir = {stage_dir}
executable = /bin/bash
transfer_executable = False
arguments = run_s227_ingest.sh $(job_id) $(mode) $(sample) $(source_id) $(stratum_id) $(stride_weight)
should_transfer_files = YES
when_to_transfer_output = ON_EXIT
transfer_input_files = {stage_dir / "run_s227_ingest.sh"},{stage_dir / "bundle.tar.gz"}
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
queue job_id,mode,sample,source_id,stratum_id,stride_weight from jobs.args
"""
    sub_path = stage_dir / "condor.sub"
    sub_path.write_text(sub_text)
    return sub_path


def check_completed_jobs(
    eos_tmp_root: Path,
    batch: str,
    jobs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    done: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    leaked_errors: list[str] = []
    for j in jobs:
        jid = j["job_id"]
        sp = eos_tmp_root / "summaries" / batch / f"{jid}_summary.json"
        rp = eos_tmp_root / batch / f"{jid}.root"
        if sp.is_file() and sp.stat().st_size > 20 and rp.is_file() and rp.stat().st_size > 200:
            try:
                sj = json.loads(sp.read_text())
                leaked = int(sj.get("blinding_leaked_data", 1))
                if leaked != 0:
                    leaked_errors.append(f"{jid}: blinding_leaked_data={leaked}")
                    pending.append(j)
                    continue
                done.append(j)
                continue
            except (OSError, json.JSONDecodeError, ValueError, TypeError, KeyError):
                pass
        pending.append(j)
    return done, pending, leaked_errors


def _single_core_env() -> dict[str, str]:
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


def merge_batch_outputs(
    eos_tmp_root: Path,
    cache_dir: Path,
    batch: str,
    jobs: list[dict[str, Any]],
) -> dict[str, Any]:
    if not jobs:
        raise RuntimeError(f"[merge:{batch}] Empty job plan — refusing to merge!")
    done, pending, leaked_errors = check_completed_jobs(eos_tmp_root, batch, jobs)
    if leaked_errors:
        raise RuntimeError(f"BLINDING VIOLATION in {batch}: " + "; ".join(leaked_errors))
    if pending:
        raise RuntimeError(
            f"Cannot merge {batch}: {len(pending)}/{len(jobs)} jobs incomplete "
            f"(first missing: {pending[0]['job_id']})"
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    hadd_bin = shutil.which("hadd")
    env = _single_core_env()

    # Group shards by merge_stream (e.g. vault -> data_vault, fluka_v6, genie_v7, cosmic_vault)
    by_stream: dict[str, list[dict[str, Any]]] = {}
    for j in done:
        by_stream.setdefault(str(j["merge_stream"]), []).append(j)

    stream_results: dict[str, Any] = {}
    sum_keys = [
        "n_input_files",
        "n_files_opened",
        "n_zero_entry_files",
        "n_events_read",
        "n_events_saved",
        "n_tomo_vn4e_filled",
        "n_drop_l1",
        "n_drop_l2",
        "n_drop_l3",
        "n_drop_l4",
        "n_flag_blind_l2",
        "n_flag_blind_l3",
        "n_flag_blind_l4",
        "blinding_leaked_data",
    ]

    for stream_name, sjobs in sorted(by_stream.items()):
        out_root = cache_dir / f"s227_ingest_{stream_name}.root"
        tmp_root = cache_dir / f".tmp_s227_ingest_{stream_name}.root"
        shard_roots = [str(eos_tmp_root / batch / f"{j['job_id']}.root") for j in sjobs]
        if len(shard_roots) == 1:
            shutil.copy2(shard_roots[0], tmp_root)
        else:
            if not hadd_bin:
                raise RuntimeError("Missing 'hadd' in PATH; source Env A (LCG_109 gcc15) before --merge.")
            # Strict single-core hadd (NO -j > 1!), Zstd-9 (-f509)
            cmd = [hadd_bin, "-f509", str(tmp_root)] + shard_roots
            print(f"[merge:{batch}:{stream_name}] Merging {len(shard_roots)} shards -> {out_root}")
            subprocess.run(cmd, env=env, check=True)
        os.replace(tmp_root, out_root)

        agg: dict[str, Any] = {
            "tool": "s227_vault_and_mc_extractor_merged",
            "schema_version": 22701,
            "batch": batch,
            "stream": stream_name,
            "n_shards": len(sjobs),
            "merged_root": str(out_root),
            "merged_size_mb": round(out_root.stat().st_size / (1024**2), 2),
        }
        for k in sum_keys:
            agg[k] = 0
        for j in sjobs:
            sp = eos_tmp_root / "summaries" / batch / f"{j['job_id']}_summary.json"
            sj = json.loads(sp.read_text())
            if int(sj.get("blinding_leaked_data", 1)) != 0:
                raise RuntimeError(f"BLINDING VIOLATION in {sp}!")
            for k in sum_keys:
                agg[k] += int(sj.get(k, 0))
        if int(agg["blinding_leaked_data"]) != 0:
            raise RuntimeError(f"BLINDING VIOLATION in merged stream {stream_name}!")

        out_json = cache_dir / f"s227_ingest_{stream_name}_summary.json"
        tmp_json = cache_dir / f".tmp_s227_ingest_{stream_name}_summary.json"
        tmp_json.write_text(json.dumps(agg, indent=2) + "\n")
        os.replace(tmp_json, out_json)
        stream_results[stream_name] = agg
        print(
            f"[merge:{batch}:{stream_name}] OK {out_root} ({agg['merged_size_mb']} MB), "
            f"saved={agg['n_events_saved']}, dropL1..4=({agg['n_drop_l1']},{agg['n_drop_l2']},"
            f"{agg['n_drop_l3']},{agg['n_drop_l4']}), leaked=0"
        )

    return {
        "batch": batch,
        "n_shards_merged": len(done),
        "n_shards_expected": len(jobs),
        "blinding_leaked_data": 0,
        "streams": stream_results,
    }


def cleanup_eos_tmp(eos_tmp_root: Path, cache_dir: Path) -> None:
    """Safely delete ntuples/stage227_ingest_tmp/ ONLY after verified merge audit."""
    ntuples_root = (REPO_DIR / "ntuples").resolve()
    target = eos_tmp_root.resolve()
    if ntuples_root not in target.parents or "stage227" not in target.name or not target.name.endswith("_tmp"):
        raise RuntimeError(
            f"Refusing unsafe --cleanup-eos-tmp target '{target}' "
            f"(must be under {ntuples_root} with 'stage227*_tmp' naming)."
        )

    audit_path = cache_dir / "s227_ingest_merge_audit.json"
    if not audit_path.is_file():
        raise RuntimeError(
            f"Refusing --cleanup-eos-tmp: missing verified merge audit '{audit_path}'! "
            "Run --merge --batch all first."
        )
    audit = json.loads(audit_path.read_text())
    n_merged = int(audit.get("n_shards_merged", -1))
    n_exp = int(audit.get("n_shards_expected", -1))
    leaked = int(audit.get("blinding_leaked_data", 1))
    if n_merged <= 0 or n_merged != n_exp or leaked != 0:
        raise RuntimeError(
            f"Refusing --cleanup-eos-tmp: merge audit not verified "
            f"(merged={n_merged}/{n_exp}, leaked={leaked})."
        )
    for binfo in audit.get("batches", {}).values():
        for sinfo in binfo.get("streams", {}).values():
            rp = Path(sinfo["merged_root"])
            if not rp.is_file() or rp.stat().st_size < 200:
                raise RuntimeError(f"Refusing --cleanup-eos-tmp: missing merged file {rp}")

    if target.exists():
        shutil.rmtree(target)
        print(f"[cleanup-eos-tmp] Deleted temporary EOS shard directory: {target}")
    else:
        print(f"[cleanup-eos-tmp] Already clean (not found): {target}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage 227 WP1 HTCondor ingest submitter, single-core --merge & --cleanup-eos-tmp"
    )
    ap.add_argument("--batch", choices=list(ALL_BATCHES) + ["all"], default="all")
    ap.add_argument("--vault-dir", type=Path, default=DEFAULT_VAULT_DIR)
    ap.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    ap.add_argument("--calib-dir", type=Path, default=DEFAULT_CALIB_DIR)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--pre-vetogm-offsets", type=Path, default=DEFAULT_PRE_VETOGM_OFFSETS)
    ap.add_argument("--allow-no-vetogm-offsets", action="store_true")
    ap.add_argument("--condor-dir", type=Path, default=DEFAULT_CONDOR_DIR)
    ap.add_argument("--eos-subdir", default=DEFAULT_EOS_SUBDIR)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--vetogm-stride", type=int, default=2)
    ap.add_argument("--vetogm-files-per-job", type=int, default=10)
    ap.add_argument("--wide-stride", type=int, default=67)
    ap.add_argument("--wide-files-per-job", type=int, default=5)
    ap.add_argument("--memory-mb", type=int, default=3500)
    ap.add_argument("--disk-mb", type=int, default=8000)
    ap.add_argument("--flavour", default="longlunch")
    ap.add_argument("--schedd", default="auto")
    ap.add_argument("--allow-over-budget", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--status-only", action="store_true")
    ap.add_argument("--rebuild-plan", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--cleanup-eos-tmp", action="store_true")
    return ap.parse_args()


def _count_valid_pre_vetogm_runs(path: Path) -> int:
    pj = json.loads(path.read_text())
    runs_node = pj.get("runs")
    if not isinstance(runs_node, dict):
        vc = pj.get("vetogm_calib")
        if isinstance(vc, dict) and isinstance(vc.get("runs"), dict):
            runs_node = vc["runs"]
        else:
            runs_node = {}
    n_valid = 0
    for val in runs_node.values():
        if not isinstance(val, dict):
            continue
        if val.get("valid") is not True:
            continue
        g0 = val.get("gm0_t0_ns")
        g1 = val.get("gm1_t0_ns")
        ok0 = (
            not isinstance(g0, bool)
            and isinstance(g0, (int, float))
            and math.isfinite(float(g0))
            and (val.get("gm0_valid", True) is True)
        )
        ok1 = (
            not isinstance(g1, bool)
            and isinstance(g1, (int, float))
            and math.isfinite(float(g1))
            and (val.get("gm1_valid", True) is True)
        )
        if ok0 or ok1:
            n_valid += 1
    return n_valid


def main() -> int:
    args = parse_args()
    batches = list(ALL_BATCHES) if args.batch == "all" else [args.batch]
    eos_tmp_root = REPO_DIR / args.eos_subdir.strip().strip("/")

    if args.cleanup_eos_tmp and not args.merge:
        cleanup_eos_tmp(eos_tmp_root, args.cache_dir)
        return 0

    # Phase 1: Plan ALL requested batches and validate global budgets + blinding gates BEFORE any submit!
    planned_batches: list[tuple[str, Path, list[dict[str, Any]], float]] = []
    total_planned = 0
    total_est_eos_read_gb = 0.0

    for batch in batches:
        stage_dir = resolve_condor_dir(args.condor_dir) / batch
        stage_dir.mkdir(parents=True, exist_ok=True)
        plan_file = stage_dir / "jobs_plan.json"
        meta_file = stage_dir / "jobs_plan.meta.json"
        expected_meta = {
            "batch": batch,
            "vetogm_stride": int(args.vetogm_stride),
            "vetogm_fpj": int(args.vetogm_files_per_job),
            "wide_stride": int(args.wide_stride),
            "wide_fpj": int(args.wide_files_per_job),
        }

        reuse_ok = False
        if plan_file.is_file() and meta_file.is_file() and not args.rebuild_plan:
            try:
                if json.loads(meta_file.read_text()) == expected_meta:
                    reuse_ok = True
            except (OSError, json.JSONDecodeError, ValueError, TypeError):
                reuse_ok = False

        if reuse_ok:
            jobs = json.loads(plan_file.read_text())
        else:
            if batch == "vault":
                jobs = build_vault_jobs(args.vault_dir)
            elif batch == "mc_muon_nh":
                jobs = build_mc_phys_jobs(batch, MC_MUON_NH_GROUPS)
            elif batch == "mc_genie_down":
                jobs = build_mc_phys_jobs(batch, MC_GENIE_DOWN_GROUPS)
            elif batch == "data_vetogm":
                jobs = build_data_phys_jobs(
                    args.manifest, batch, args.vetogm_stride, args.vetogm_files_per_job
                )
            else:
                jobs = build_data_phys_jobs(
                    args.manifest, batch, args.wide_stride, args.wide_files_per_job
                )
            plan_file.write_text(json.dumps(jobs, indent=2) + "\n")
            meta_file.write_text(json.dumps(expected_meta, indent=2) + "\n")

        total_planned += len(jobs)
        batch_est_read = sum(float(j.get("est_eos_read_gb", 0.0)) for j in jobs)
        total_est_eos_read_gb += batch_est_read
        planned_batches.append((batch, stage_dir, jobs, batch_est_read))

    # Global pre-submit budget gate across ALL planned batches (checked BEFORE submitting any batch!)
    if not args.merge and not args.status_only:
        if total_est_eos_read_gb > MAX_EOS_READ_GB and not args.allow_over_budget:
            raise RuntimeError(
                f"Estimated total EOS read {total_est_eos_read_gb:.2f} GB across {batches} exceeds hard cap "
                f"{MAX_EOS_READ_GB:.1f} GB! Increase stride or pass --allow-over-budget."
            )

    # Global Pass-0 VetoGm offset gate (enforced even on --dry-run unless --allow-no-vetogm-offsets!)
    pre_vg_path: Path | None = None
    if "data_vetogm" in batches and not args.merge and not args.status_only:
        if args.pre_vetogm_offsets.is_file():
            n_valid_runs = _count_valid_pre_vetogm_runs(args.pre_vetogm_offsets)
            if n_valid_runs <= 0 and not args.allow_no_vetogm_offsets:
                raise RuntimeError(
                    f"Refusing data_vetogm submit/dry-run: {args.pre_vetogm_offsets} has 0 valid runs "
                    "(requires valid==True with finite gm0_t0_ns or gm1_t0_ns)!"
                )
            pre_vg_path = args.pre_vetogm_offsets
        elif not args.allow_no_vetogm_offsets:
            raise RuntimeError(
                f"Refusing data_vetogm submit/dry-run: missing Pass-0 VetoGm offset file "
                f"'{args.pre_vetogm_offsets}'. Run s227_hardware_and_flux_calib.py "
                "--mode pre-vetogm-offset first (or pass --allow-no-vetogm-offsets explicitly)!"
            )
    elif args.pre_vetogm_offsets.is_file():
        pre_vg_path = args.pre_vetogm_offsets

    schedd = (
        None
        if (args.dry_run or args.status_only or args.merge)
        else pick_s227_schedd(args.schedd)
    )

    merge_batches: dict[str, Any] = {}
    total_merged = 0

    # Phase 2: Execute merge, status check, dry-run, or submit
    for batch, stage_dir, jobs, batch_est_read in planned_batches:
        if args.merge:
            mres = merge_batch_outputs(eos_tmp_root, args.cache_dir, batch, jobs)
            merge_batches[batch] = mres
            total_merged += int(mres["n_shards_merged"])
            continue

        done, pending, leaked_errors = check_completed_jobs(eos_tmp_root, batch, jobs)
        print(
            f"[s227-ingest:{batch}] jobs={len(jobs)} (done={len(done)}, pending={len(pending)}), "
            f"est_eos_read={batch_est_read:.2f} GB"
        )
        if leaked_errors:
            print(f"[s227-ingest:{batch}] BLINDING VIOLATION: {leaked_errors}", file=sys.stderr)
            return 2

        if args.status_only or not pending:
            continue

        write_runner_script(
            stage_dir,
            batch,
            eos_tmp_root,
            allow_no_vetogm_offsets=bool(args.allow_no_vetogm_offsets),
        )
        sub_path = write_condor_submit(stage_dir, pending, args.memory_mb, args.disk_mb, args.flavour)
        if args.dry_run:
            print(f"[dry-run] Prepared {sub_path} ({len(pending)} pending jobs -> {eos_tmp_root})")
            continue

        (eos_tmp_root / batch).mkdir(parents=True, exist_ok=True)
        (eos_tmp_root / "summaries" / batch).mkdir(parents=True, exist_ok=True)
        write_worker_bundle(stage_dir, args.build_dir, args.calib_dir, args.manifest, pre_vg_path, jobs)

        cmd = build_condor_submit_cmd(sub_path, schedd)
        env = build_condor_submit_env(schedd)
        print(f"[submit:{batch}] {' '.join(cmd)}")
        subprocess.run(cmd, cwd=stage_dir, env=env, check=True)
        print(format_condor_q_hint(schedd))

    if not args.merge:
        print(
            f"[s227-ingest] Planned total={total_planned} jobs, "
            f"est_eos_read={total_est_eos_read_gb:.2f} GB (cap {MAX_EOS_READ_GB:.1f} GB)"
        )

    if args.merge:
        audit = {
            "tool": "submit_s227_ingest_condor_merge_audit",
            "schema_version": 22701,
            "n_shards_merged": total_merged,
            "n_shards_expected": total_planned,
            "blinding_leaked_data": 0,
            "batches": merge_batches,
        }
        audit_name = (
            "s227_ingest_merge_audit.json"
            if args.batch == "all"
            else f"s227_ingest_merge_audit_{args.batch}.json"
        )
        audit_path = args.cache_dir / audit_name
        tmp_audit = args.cache_dir / f".tmp_{audit_name}"
        tmp_audit.write_text(json.dumps(audit, indent=2) + "\n")
        os.replace(tmp_audit, audit_path)
        print(
            f"[merge:{args.batch}] VERIFIED {total_merged}/{total_planned} shards, "
            f"blinding_leaked_data=0, audit={audit_path}"
        )
        if args.cleanup_eos_tmp and args.batch == "all":
            cleanup_eos_tmp(eos_tmp_root, args.cache_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
