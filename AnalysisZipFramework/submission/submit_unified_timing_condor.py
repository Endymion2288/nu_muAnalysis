#!/usr/bin/env python3
"""
HTCondor cluster-aligned job packager and submitter for WP5 Unified Fused
Single-Pass Timing Engine (`unified_timing_engine`) + Run3PhysicsVault builder
and warm replay engine.

Design targets (Stage 222 Perf 100x Blueprint):
  - Data  : ~260 jobs x 8 CPUs (target ~35 GB/job; large single files split on
            cluster-aligned multiples of 75,848 entries so no TBasket is read twice)
  - FLUKA : ~10 jobs x 8 CPUs
  - GENIE : ~10 jobs x 8 CPUs
  - Cosmic: optional compact jobs x 8 CPUs
  - Replay: ultra-fast warm replay directly from Run3PhysicsVault TTree(kZSTD-3)
  - XRootD: XRD_PARALLELEVTLOOP=1, XRD_SUBSTREAMSPERCHANNEL=1, XRD_STREAMTIMEOUT=600
            (prevents upstream XRootD 5.9.1 multi-poller ForceDisconnect AB-BA deadlock;
             XRD_READAHEAD intentionally left unset!)
  - Condor: ~/condor/nu_muAnalysis/stage222_perf_100x/<sample>/ with --schedd auto
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from condor_schedd_utils import (  # noqa: E402
    DEFAULT_CONDOR_ROOT,
    LCG_CPU_VIEW_SETUP,
    build_condor_submit_cmd,
    build_condor_submit_env,
    format_condor_q_hint,
    load_cached_jobs_plan,
    parse_pilot_runs,
    pick_best_schedd,
    resolve_condor_dir,
    save_jobs_plan,
)

REPO_DIR = Path("/eos/home-x/xcheng/FASER/nu_muAnalysis")
DEFAULT_STAGE_ROOT = DEFAULT_CONDOR_ROOT / "stage222_perf_100x"
EOS_HOME_XRD_PREFIX = "root://eoshome-x.cern.ch//eos/user/x/xcheng/FASER/nu_muAnalysis"
DEFAULT_MANIFEST = REPO_DIR / "AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json"
DEFAULT_CALIB_DIR = REPO_DIR / "AnalysisZipFramework/config/timing_calib"
DEFAULT_GRL_CONFIG = REPO_DIR / "AnalysisZipFramework/config/grl_config_run3_full.yaml"
DEFAULT_BUILD_DIR = (
    (REPO_DIR / "build_stage222")
    if (REPO_DIR / "build_stage222" / "unified_timing_engine").is_file()
    else (REPO_DIR / "build")
)
DEFAULT_EOS_TMP_SUBDIR = "ntuples/stage222_unified_tmp"
DEFAULT_EOS_REPLAY_SUBDIR = "ntuples/stage222_unified_replay_tmp"
DEFAULT_VAULT_EOS_SUBDIR = "ntuples/run3_physics_vault_v1"
COSMIC_PHYS_GLOB = "/eos/experiment/faser/data0/phys/2024_cos/r0022-r0023/*/*-PHYS.root"

# Representative FASER PHYS TTree cluster quantum (~75,848 entries/cluster)
DEFAULT_CLUSTER_QUANTUM = 75848


def resolve_sample_consumers(sample: str, mode: str, requested: str) -> str:
    req = requested.strip()
    if req.lower() != "all":
        return req
    if mode == "replay-vault":
        return {
            "data": "t4,t5,t6,s0",
            "fluka": "t2,t4,t5,t6",
            "genie": "t4,t5,t6,s0",
            "cosmic": "t4",
        }.get(sample, "t4,t5,t6,s0")
    return {
        "data": "t1,t4,t5,t6,s0,vault",
        "fluka": "t2,t4,t5,t6,vault",
        "genie": "t4,t5,t6,s0,vault",
        "cosmic": "t4,vault",
    }.get(sample, "t4,vault")


def route_output_relpath(sample: str, job_id: str, basename: str) -> tuple[bool, str]:
    """Return (is_vault, relative_path_under_root) matching submit_timing_postproc_condor.py."""
    if basename == "t1_pass1.root":
        return False, f"t1/pass1/{job_id}_t1_pass1.root"
    if basename == "t1_pass2.root":
        return False, f"t1/pass2/{job_id}_t1_pass2.root"
    if basename.startswith("t2") and basename.endswith(".root"):
        return False, f"t2/{sample}/{job_id}_{basename}"
    if basename == "t4.root":
        return False, f"t4/{sample}/{job_id}_t4.root"
    if basename == "t5.root":
        return False, f"t5/{sample}/{job_id}_t5.root"
    if basename == "t6.root":
        return False, f"t6/{sample}/{job_id}_t6.root"
    if basename.startswith("s0_") and basename.endswith(".root"):
        return False, f"s0/{sample}/{job_id}_{basename}"
    if basename.startswith("vault_") and basename.endswith(".root"):
        return True, f"{sample}/{job_id}_{basename}"
    if basename.startswith("summary_") and basename.endswith(".json"):
        return False, f"summaries/{sample}/{job_id}_summary.json"
    return False, f"misc/{sample}/{job_id}_{basename}"


def ensure_eos_output_dirs(eos_tmp_root: Path, vault_root: Path, sample: str, consumers: str) -> None:
    cons = {c.strip().lower() for c in consumers.split(",") if c.strip()}
    dirs = [eos_tmp_root / "summaries" / sample]
    if "t1" in cons:
        dirs += [eos_tmp_root / "t1" / "pass1", eos_tmp_root / "t1" / "pass2"]
    if "t2" in cons:
        dirs.append(eos_tmp_root / "t2" / sample)
    if "t4" in cons:
        dirs.append(eos_tmp_root / "t4" / sample)
    if "t5" in cons:
        dirs.append(eos_tmp_root / "t5" / sample)
    if "t6" in cons:
        dirs.append(eos_tmp_root / "t6" / sample)
    if "s0" in cons:
        dirs.append(eos_tmp_root / "s0" / sample)
    if "vault" in cons:
        dirs.append(vault_root / sample)
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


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


def _chunk_list(items: list[Any], chunk_size: int) -> list[list[Any]]:
    n = max(1, int(chunk_size))
    return [items[i : i + n] for i in range(0, len(items), n)]


def probe_cluster_slices(file_path: str, n_chunks: int) -> list[tuple[int, int]]:
    """Compute exact cluster-aligned [firstEntry, lastEntry) slices using ROOT if available,
    otherwise fall back to exact multiples of DEFAULT_CLUSTER_QUANTUM."""
    if n_chunks <= 1:
        return [(0, -1)]
    try:
        import ROOT  # type: ignore

        url = to_xrootd_url(file_path)
        tf = ROOT.TFile.Open(url, "READ")
        if not tf or tf.IsZombie():
            return [(0, -1)]
        tree = tf.Get("nt")
        if not tree:
            tf.Close()
            return [(0, -1)]
        n_ent = int(tree.GetEntries())
        if n_ent <= 0:
            tf.Close()
            return [(0, -1)]
        it = tree.GetClusterIterator(0)
        bounds: list[int] = []
        while True:
            pos = int(it.Next())
            if pos < 0 or pos >= n_ent:
                break
            if bounds and pos <= bounds[-1]:
                break
            bounds.append(pos)
        tf.Close()
        if len(bounds) <= 1:
            return align_entry_slices_fallback(n_ent, n_chunks)
        slices: list[tuple[int, int]] = []
        target = max(1, (n_ent + n_chunks - 1) // n_chunks)
        cur_start = bounds[0]
        for b in bounds[1:]:
            if b - cur_start >= target and len(slices) + 1 < n_chunks:
                slices.append((cur_start, b))
                cur_start = b
        if cur_start < n_ent:
            slices.append((cur_start, n_ent))
        return slices if slices else [(0, n_ent)]
    except Exception:
        return [(0, -1)]


def align_entry_slices_fallback(total_entries: int, n_chunks: int, quantum: int = DEFAULT_CLUSTER_QUANTUM) -> list[tuple[int, int]]:
    """Pure-Python deterministic cluster-quantum [firstEntry, lastEntry) splitter."""
    if n_chunks <= 1 or total_entries <= quantum:
        return [(0, total_entries if total_entries > 0 else -1)]
    step = max(quantum, int(math.ceil(total_entries / float(n_chunks) / float(quantum))) * quantum)
    out: list[tuple[int, int]] = []
    cur = 0
    while cur < total_entries:
        nxt = min(total_entries, cur + step)
        out.append((cur, nxt))
        cur = nxt
    return out


def _expand_run_aux_map(runs_needed: set[int], active_runs: dict[str, Any]) -> dict[int, tuple[list[str], int]]:
    rc_prefix = "/eos/user/x/xcheng/FASER/nu_muAnalysis/reduced_charge_2025_2026/"
    xrd_rc_index: dict[str, list[tuple[str, int]]] = defaultdict(list)
    need_xrd_rc = any(
        str(active_runs.get(str(r), {}).get("waveform_glob", "")).startswith(rc_prefix)
        for r in runs_needed
    )
    if need_xrd_rc:
        for yr in (2025, 2026):
            res_ls = subprocess.run(
                ["xrdfs", "eoshome-x.cern.ch", "ls", "-l", "-R", f"{rc_prefix}{yr}"],
                capture_output=True,
                text=True,
            )
            if res_ls.returncode == 0:
                for ln in res_ls.stdout.splitlines():
                    parts = ln.split()
                    if len(parts) >= 6 and not parts[0].startswith("d") and parts[-1].endswith(".root"):
                        fpath = parts[-1]
                        xrd_rc_index[str(Path(fpath).parent)].append((fpath, int(parts[3])))

    out: dict[int, tuple[list[str], int]] = {}
    for r in sorted(runs_needed):
        wg = str(active_runs.get(str(r), {}).get("waveform_glob", ""))
        if not wg:
            out[r] = ([], 0)
            continue
        if wg.startswith(rc_prefix) and wg.endswith("/*.root"):
            parent_dir = wg[: -len("/*.root")]
            xrd_hits = sorted(xrd_rc_index.get(parent_dir, []))
            if xrd_hits:
                urls = [to_xrootd_url(fp) for fp, _sz in xrd_hits]
                total_bytes = sum(sz for _fp, sz in xrd_hits)
                out[r] = (urls, total_bytes)
                continue
        matched = sorted(glob.glob(wg))
        total_bytes = sum(os.path.getsize(fp) for fp in matched) if matched else 0
        out[r] = ([to_xrootd_url(fp) for fp in matched], total_bytes)
    return out


def build_data_jobs(
    manifest_path: Path,
    target_gb: float,
    max_tasks_per_job: int,
    max_aux_mb: float,
    split_single_file_gb: float,
    probe_clusters: bool,
    pilot_runs: set[int] | None = None,
) -> list[dict[str, Any]]:
    m = json.loads(manifest_path.read_text())
    dq = json.loads(Path(m["source_dq_manifest"]).read_text())
    unavail = set((dq.get("config", {}).get("unavailable_inputs") or {}).keys())

    active_runs = m["runs"]
    grouped_tasks: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    runs_needed: set[int] = set()
    for tid, tobj in sorted(dq["tasks"].items()):
        r_num = int(tobj["run"])
        r_str = str(r_num)
        if r_str not in active_runs:
            continue
        if pilot_runs is not None and r_num not in pilot_runs:
            continue
        rmeta = active_runs[r_str]
        files = [fp for fp in tobj.get("files", []) if fp not in unavail]
        if not files:
            continue
        runs_needed.add(r_num)
        grouped_tasks[(int(rmeta["year"]), str(rmeta["reco_tag"]))].append({
            "task_id": tid,
            "run": r_num,
            "bytes": int(tobj.get("bytes", 0)),
            "files": files,
        })

    aux_map = _expand_run_aux_map(runs_needed, active_runs)
    target_bytes = int(target_gb * (1024**3))
    max_aux_bytes = int(max_aux_mb * (1024**2))
    split_bytes = int(split_single_file_gb * (1024**3))

    jobs: list[dict[str, Any]] = []
    job_idx = 0

    for (yr, rtag), tasks in sorted(grouped_tasks.items()):
        cur_tasks: list[str] = []
        cur_files: list[str] = []
        cur_runs: set[int] = set()
        cur_bytes = 0
        cur_aux_bytes = 0

        def flush_bundle() -> None:
            nonlocal job_idx, cur_tasks, cur_files, cur_runs, cur_bytes, cur_aux_bytes
            if not cur_files:
                return
            aux_urls: list[str] = []
            seen_aux: set[str] = set()
            for rr in sorted(cur_runs):
                for u in aux_map.get(rr, ([], 0))[0]:
                    if u not in seen_aux:
                        seen_aux.add(u)
                        aux_urls.append(u)
            jobs.append({
                "job_id": f"data_{job_idx:04d}",
                "sample": "data",
                "year": yr,
                "reco_tag": rtag,
                "runs": sorted(cur_runs),
                "task_ids": list(cur_tasks),
                "files": [to_xrootd_url(fp) for fp in cur_files],
                "aux_files": aux_urls,
                "first_entry": 0,
                "last_entry": -1,
                "est_gb": round(cur_bytes / (1024**3), 3),
            })
            job_idx += 1
            cur_tasks = []
            cur_files = []
            cur_runs = set()
            cur_bytes = 0
            cur_aux_bytes = 0

        for t in tasks:
            t_bytes = int(t["bytes"])
            r_num = int(t["run"])
            t_files: list[str] = t["files"]
            r_aux_urls, r_aux_bytes = aux_map.get(r_num, ([], 0))

            # Large single-file task: emit cluster-aligned [firstEntry, lastEntry) slices
            if len(t_files) == 1 and t_bytes >= split_bytes and split_bytes > 0:
                flush_bundle()
                n_chunks = max(2, int(math.ceil(t_bytes / float(max(target_bytes, 1)))))
                slices = probe_cluster_slices(t_files[0], n_chunks) if probe_clusters else [(0, -1)]
                if len(slices) == 1 and slices[0] == (0, -1):
                    # Estimate entries (~2.2 KB/event compressed PHYS) and align to cluster quantum;
                    # ALWAYS cap final slice at -1 (EOF) so denser files NEVER drop tail events!
                    est_entries = max(DEFAULT_CLUSTER_QUANTUM * n_chunks, int(t_bytes // 2200))
                    slices = align_entry_slices_fallback(est_entries, n_chunks)
                    if slices:
                        slices[-1] = (slices[-1][0], -1)
                for s_idx, (lo, hi) in enumerate(slices):
                    jobs.append({
                        "job_id": f"data_{job_idx:04d}",
                        "sample": "data",
                        "year": yr,
                        "reco_tag": rtag,
                        "runs": [r_num],
                        "task_ids": [t["task_id"]],
                        "files": [to_xrootd_url(t_files[0])],
                        "aux_files": list(r_aux_urls),
                        "first_entry": int(lo),
                        "last_entry": int(hi),
                        "slice_idx": s_idx,
                        "est_gb": round((t_bytes / float(len(slices))) / (1024**3), 3),
                    })
                    job_idx += 1
                continue

            add_aux = 0 if r_num in cur_runs else r_aux_bytes
            if cur_files and (
                (cur_bytes + t_bytes > target_bytes)
                or (len(cur_tasks) >= max_tasks_per_job)
                or (add_aux > 0 and max_aux_bytes > 0 and cur_aux_bytes + add_aux > max_aux_bytes)
            ):
                flush_bundle()
                add_aux = r_aux_bytes

            cur_tasks.append(t["task_id"])
            cur_files.extend(t_files)
            cur_runs.add(r_num)
            cur_bytes += t_bytes
            cur_aux_bytes += add_aux

        flush_bundle()

    return jobs


def build_mc_jobs(
    manifest_path: Path,
    sample: str,
    target_jobs: int,
    pilot_runs: set[int] | None = None,
) -> list[dict[str, Any]]:
    m = json.loads(manifest_path.read_text())
    all_entries: list[tuple[int, str, int]] = []
    if sample == "fluka":
        for k, _ in sorted(m.get("fluka_mc_datasets", {}).items()):
            mc_era, _, rstr = k.split("_")
            r = int(rstr)
            if pilot_runs is not None and r not in pilot_runs:
                continue
            pat = f"/eos/experiment/faser/sim/{mc_era}/fluka/{rstr}/bck/s001*-r0019/*-PHYS.root"
            files = [p for p in sorted(glob.glob(pat)) if os.path.isfile(p) and p.endswith("-PHYS.root")]
            for fp in files:
                all_entries.append((r, to_xrootd_url(fp), os.path.getsize(fp)))
    else:
        for rstr, robj in sorted(m.get("genie_mc_runs", {}).items(), key=lambda kv: int(kv[0])):
            r = int(rstr)
            if pilot_runs is not None and r not in pilot_runs:
                continue
            pat = str(robj["glob"]).replace("root://eospublic.cern.ch/", "")
            files = [p for p in sorted(glob.glob(pat)) if os.path.isfile(p) and p.endswith("-PHYS.root")]
            for fp in files:
                all_entries.append((r, to_xrootd_url(fp), os.path.getsize(fp)))

    if not all_entries:
        return []

    total_bytes = sum(sz for _r, _fp, sz in all_entries)
    n_jobs = max(1, min(target_jobs, len(all_entries)))
    target_bytes = max(1, total_bytes // n_jobs)

    jobs: list[dict[str, Any]] = []
    cur_files: list[str] = []
    cur_runs: set[int] = set()
    cur_bytes = 0
    idx = 0

    for r, fp, sz in all_entries:
        if cur_files and (cur_bytes + sz > target_bytes) and (idx + 1 < n_jobs):
            jobs.append({
                "job_id": f"{sample}_{idx:04d}",
                "sample": sample,
                "runs": sorted(cur_runs),
                "files": list(cur_files),
                "aux_files": [],
                "first_entry": 0,
                "last_entry": -1,
                "est_gb": round(cur_bytes / (1024**3), 3),
            })
            idx += 1
            cur_files = []
            cur_runs = set()
            cur_bytes = 0
        cur_files.append(fp)
        cur_runs.add(r)
        cur_bytes += sz

    if cur_files:
        jobs.append({
            "job_id": f"{sample}_{idx:04d}",
            "sample": sample,
            "runs": sorted(cur_runs),
            "files": list(cur_files),
            "aux_files": [],
            "first_entry": 0,
            "last_entry": -1,
            "est_gb": round(cur_bytes / (1024**3), 3),
        })
    return jobs


def build_cosmic_jobs(
    files_per_job: int = 185,
    pilot_runs: set[int] | None = None,
) -> list[dict[str, Any]]:
    files = [
        p for p in sorted(glob.glob(COSMIC_PHYS_GLOB))
        if os.path.isfile(p) and p.endswith("-PHYS.root")
    ]
    if pilot_runs is not None:
        filtered: list[str] = []
        for fp in files:
            try:
                if int(Path(fp).parent.name) in pilot_runs:
                    filtered.append(fp)
            except ValueError:
                continue
        files = filtered
    if not files:
        return []
    jobs: list[dict[str, Any]] = []
    for idx, chunk in enumerate(_chunk_list(files, max(1, files_per_job))):
        est = sum(os.path.getsize(p) for p in chunk if os.path.isfile(p))
        runs = sorted({
            int(Path(p).parent.name) for p in chunk if Path(p).parent.name.isdigit()
        })
        jobs.append({
            "job_id": f"cosmic_{idx:04d}",
            "sample": "cosmic",
            "runs": runs,
            "files": [to_xrootd_url(p) for p in chunk],
            "aux_files": [],
            "first_entry": 0,
            "last_entry": -1,
            "est_gb": round(est / (1024**3), 3),
        })
    return jobs


def build_replay_jobs(vault_glob: str, sample: str, files_per_job: int) -> list[dict[str, Any]]:
    matched = sorted(glob.glob(vault_glob))
    jobs: list[dict[str, Any]] = []
    for idx, chunk in enumerate(_chunk_list(matched, files_per_job)):
        est = sum(os.path.getsize(p) for p in chunk if os.path.isfile(p))
        jobs.append({
            "job_id": f"{sample}_replay_{idx:04d}",
            "sample": sample,
            "runs": [],
            "files": [to_xrootd_url(p) for p in chunk],
            "aux_files": [],
            "first_entry": 0,
            "last_entry": -1,
            "est_gb": round(est / (1024**3), 3),
        })
    return jobs


def write_worker_bundle(
    stage_dir: Path,
    sample: str,
    mode: str,
    manifest_path: Path,
    calib_dir: Path,
    grl_config: Path,
    build_dir: Path,
    jobs: list[dict[str, Any]],
) -> Path:
    bin_path = build_dir / "unified_timing_engine"
    if not bin_path.is_file():
        raise FileNotFoundError(f"Missing unified_timing_engine binary: {bin_path}")
    bundle_path = stage_dir / "bundle.tar.gz"

    with tarfile.open(bundle_path, "w:gz") as tar:
        tar.add(bin_path, arcname="unified_timing_engine")
        if calib_dir.is_dir():
            for fp in sorted(calib_dir.glob("*.json")):
                tar.add(fp, arcname=f"timing_calib/{fp.name}")
        if manifest_path.is_file():
            m = json.loads(manifest_path.read_text())
            local_m = dict(m)
            local_m["source_dq_manifest"] = "dq_manifest.json"
            tmp_m = stage_dir / "run3_timing_manifest.json"
            tmp_m.write_text(json.dumps(local_m, separators=(",", ":")))
            tar.add(tmp_m, arcname="run3_timing_manifest.json")
            dq_src = Path(m.get("source_dq_manifest", ""))
            if dq_src.is_file():
                tar.add(dq_src, arcname="dq_manifest.json")
        if grl_config.is_file():
            tar.add(grl_config, arcname="grl_config_run3_full.yaml")

        lists_dir = stage_dir / "job_lists"
        shutil.rmtree(lists_dir, ignore_errors=True)
        lists_dir.mkdir(parents=True, exist_ok=True)
        for j in jobs:
            (lists_dir / f"{j['job_id']}.files.txt").write_text("\n".join(j["files"]) + "\n")
            if j.get("aux_files"):
                (lists_dir / f"{j['job_id']}.aux.txt").write_text("\n".join(j["aux_files"]) + "\n")
        tar.add(lists_dir, arcname="job_lists")
    return bundle_path


def write_runner_script(
    stage_dir: Path,
    sample: str,
    mode: str,
    consumers: str,
    eos_tmp_root: str,
    vault_root: str,
    extra_engine_args: list[str],
) -> Path:
    tmp_url_base = to_xrootd_url(eos_tmp_root).rstrip("/")
    vault_url_base = to_xrootd_url(vault_root).rstrip("/")
    extra_clause = ""
    if extra_engine_args:
        extra_clause = " \\\n    " + " ".join(shlex.quote(a) for a in extra_engine_args)
    input_flag = "--vault-input" if mode == "replay-vault" else "--input-list"
    input_val = (
        '"$(paste -sd, "job_lists/${job_id}.files.txt")"'
        if mode == "replay-vault"
        else '"job_lists/${job_id}.files.txt"'
    )

    script = f"""#!/usr/bin/env bash
set -eo pipefail
job_id="$1"
first_entry="$2"
last_entry="$3"
threads="$4"

scratch=$(mktemp -d "${{_CONDOR_SCRATCH_DIR:-/tmp}}/unified_{sample}.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
tar -xzf bundle.tar.gz -C "$scratch"
cd "$scratch"

set +u
source "{LCG_CPU_VIEW_SETUP}"
set -u
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XrdSecPROTOCOL=krb5,unix
# CRITICAL (Stage 222): Single XrdCl poller + 1 substream prevents upstream XRootD 5.9.1
# PostMaster::ForceDisconnect <-> PollE::Exclude AB-BA deadlock across multi-file 2025 jobs!
export XRD_PARALLELEVTLOOP=1
export XRD_SUBSTREAMSPERCHANNEL=1
export XRD_STREAMTIMEOUT=600
# CRITICAL (WP5/Trap C1): Explicitly unset XRD_READAHEAD so inherited worker settings cannot hurt I/O!
unset XRD_READAHEAD

mkdir -p "out_${{job_id}}"
aux_opt=()
if [[ -s "job_lists/${{job_id}}.aux.txt" ]]; then
    aux_opt=(--aux-list "job_lists/${{job_id}}.aux.txt")
fi
slice_opt=()
if [[ "$first_entry" -gt 0 ]]; then
    slice_opt+=(--first-entry "$first_entry")
fi
if [[ "$last_entry" -ge 0 ]]; then
    slice_opt+=(--last-entry "$last_entry")
fi

/usr/bin/time -v ./unified_timing_engine \\
    --mode "{mode}" \\
    --sample "{sample}" \\
    --consumers "{consumers}" \\
    {input_flag} {input_val} \\
    "${{aux_opt[@]}}" \\
    "${{slice_opt[@]}}" \\
    --manifest run3_timing_manifest.json \\
    --grl-config grl_config_run3_full.yaml \\
    --timing-calib timing_calib \\
    --output-dir "out_${{job_id}}" \\
    --summary-json "out_${{job_id}}/summary_${{job_id}}.json" \\
    --threads "$threads"{extra_clause}

# Stage ROOT shards first (so summary JSON acts as atomic completion marker)
for f in "out_${{job_id}}"/*.root; do
    [[ -e "$f" ]] || continue
    bn=$(basename "$f")
    case "$bn" in
        t1_pass1.root) dest="{tmp_url_base}/t1/pass1/${{job_id}}_t1_pass1.root" ;;
        t1_pass2.root) dest="{tmp_url_base}/t1/pass2/${{job_id}}_t1_pass2.root" ;;
        t2*.root)      dest="{tmp_url_base}/t2/{sample}/${{job_id}}_${{bn}}" ;;
        t4.root)       dest="{tmp_url_base}/t4/{sample}/${{job_id}}_t4.root" ;;
        t5.root)       dest="{tmp_url_base}/t5/{sample}/${{job_id}}_t5.root" ;;
        t6.root)       dest="{tmp_url_base}/t6/{sample}/${{job_id}}_t6.root" ;;
        s0_*.root)     dest="{tmp_url_base}/s0/{sample}/${{job_id}}_${{bn}}" ;;
        vault_*.root)  dest="{vault_url_base}/{sample}/${{job_id}}_${{bn}}" ;;
        *)             dest="{tmp_url_base}/misc/{sample}/${{job_id}}_${{bn}}" ;;
    esac
    xrdcp --retry 3 --silent --force --posc "$f" "$dest"
done

for f in "out_${{job_id}}"/summary_*.json; do
    [[ -e "$f" ]] || continue
    xrdcp --retry 3 --silent --force --posc "$f" "{tmp_url_base}/summaries/{sample}/${{job_id}}_summary.json"
done
"""
    runner = stage_dir / "run_unified.sh"
    runner.write_text(script)
    runner.chmod(0o755)
    return runner


def write_condor_submit(
    stage_dir: Path,
    jobs: list[dict[str, Any]],
    cpus: int,
    memory_gb: int,
    disk_gb: int,
    flavour: str,
) -> Path:
    logs_dir = stage_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    args_file = stage_dir / "jobs.args"
    lines = [
        f"{j['job_id']} {int(j.get('first_entry', 0))} {int(j.get('last_entry', -1))} {cpus}"
        for j in jobs
    ]
    args_file.write_text("\n".join(lines) + ("\n" if lines else ""))

    sub_text = f"""universe = vanilla
initialdir = {stage_dir}
executable = /bin/bash
transfer_executable = False
arguments = run_unified.sh $(job_id) $(first_entry) $(last_entry) $(threads)
should_transfer_files = YES
when_to_transfer_output = ON_EXIT
transfer_input_files = {stage_dir / "run_unified.sh"},{stage_dir / "bundle.tar.gz"}
transfer_output_files = ""
MY.SendCredential = True
requirements = (OpSysAndVer =?= "AlmaLinux9")
output = {logs_dir}/$(job_id)_$(ClusterId).out
error = {logs_dir}/$(job_id)_$(ClusterId).err
log = {logs_dir}/condor.log
request_cpus = {cpus}
request_memory = {memory_gb * 1024} MB
request_disk = {disk_gb * 1024 * 1024} KB
+JobFlavour = "{flavour}"
max_retries = 2
queue job_id, first_entry, last_entry, threads from jobs.args
"""
    sub_path = stage_dir / "condor.sub"
    sub_path.write_text(sub_text)
    return sub_path


def check_completed_jobs(
    eos_tmp_root: Path,
    vault_root: Path,
    sample: str,
    consumers: str,
    jobs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    need_vault = "vault" in {c.strip().lower() for c in consumers.split(",") if c.strip()}
    done: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    for j in jobs:
        jid = j["job_id"]
        summary_path = eos_tmp_root / "summaries" / sample / f"{jid}_summary.json"
        if summary_path.is_file() and summary_path.stat().st_size > 20:
            try:
                sj = json.loads(summary_path.read_text())
                vault_ok = True
                if need_vault:
                    vp = vault_root / sample / f"{jid}_vault_{sample}.root"
                    vault_ok = vp.is_file() and vp.stat().st_size > 100
                if sj.get("blinding_leaked_data", 1) == 0 and vault_ok:
                    done.append(j)
                    continue
            except Exception:
                pass
        pending.append(j)
    return done, pending


def run_local_single_core(
    jobs: list[dict[str, Any]],
    stage_dir: Path,
    sample: str,
    mode: str,
    consumers: str,
    eos_tmp_root: Path,
    vault_root: Path,
    extra_engine_args: list[str],
    build_dir: Path,
    manifest_path: Path,
    calib_dir: Path,
    grl_config: Path,
) -> None:
    """Execute remaining jobs locally strictly single-core (--threads 1, OMP_NUM_THREADS=1) per AGENTS.md."""
    bin_path = build_dir / "unified_timing_engine"
    ensure_eos_output_dirs(eos_tmp_root, vault_root, sample, consumers)
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["XRD_PARALLELEVTLOOP"] = "1"
    env["XRD_SUBSTREAMSPERCHANNEL"] = "1"
    env["XRD_STREAMTIMEOUT"] = "600"
    env.pop("XRD_READAHEAD", None)

    for j in jobs:
        jid = j["job_id"]
        flist = stage_dir / "job_lists" / f"{jid}.files.txt"
        flist.parent.mkdir(parents=True, exist_ok=True)
        flist.write_text("\n".join(j["files"]) + "\n")
        tmp_out = eos_tmp_root / f"tmp_{jid}"
        shutil.rmtree(tmp_out, ignore_errors=True)
        tmp_out.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(bin_path),
            "--mode", mode,
            "--sample", sample,
            "--consumers", consumers,
            "--manifest", str(manifest_path),
            "--grl-config", str(grl_config),
            "--timing-calib", str(calib_dir),
            "--output-dir", str(tmp_out),
            "--summary-json", str(tmp_out / f"summary_{jid}.json"),
            "--threads", "1",
        ]
        if mode == "replay-vault":
            cmd += ["--vault-input", ",".join(j["files"])]
        else:
            cmd += ["--input-list", str(flist)]
        if j.get("aux_files"):
            alist = stage_dir / "job_lists" / f"{jid}.aux.txt"
            alist.write_text("\n".join(j["aux_files"]) + "\n")
            cmd += ["--aux-list", str(alist)]
        if int(j.get("first_entry", 0)) > 0:
            cmd += ["--first-entry", str(j["first_entry"])]
        if int(j.get("last_entry", -1)) >= 0:
            cmd += ["--last-entry", str(j["last_entry"])]
        cmd += extra_engine_args
        print(f"[local-1core] Running {jid} (strictly --threads 1)...")
        subprocess.run(cmd, env=env, check=True)
        # Route ROOT outputs first, then summary JSON (matching Condor worker layout)
        for produced in sorted(tmp_out.glob("*.root")) + sorted(tmp_out.glob("*.json")):
            is_vault, rel = route_output_relpath(sample, jid, produced.name)
            dest = (vault_root if is_vault else eos_tmp_root) / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(produced), str(dest))
        shutil.rmtree(tmp_out, ignore_errors=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="HTCondor submitter for WP5 unified_timing_engine")
    ap.add_argument("--mode", choices=["cold-scan", "replay-vault"], default="cold-scan")
    ap.add_argument("--sample", choices=["data", "fluka", "genie", "cosmic", "all"], default="data")
    ap.add_argument("--consumers", default="all", help="Comma-separated consumers or 'all'")
    ap.add_argument("--replay-fluka-all-modes", action="store_true")
    ap.add_argument("--vault-glob", default="", help="Glob for Vault ROOT files in --mode replay-vault")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--calib-dir", type=Path, default=DEFAULT_CALIB_DIR)
    ap.add_argument("--grl-config", type=Path, default=DEFAULT_GRL_CONFIG)
    ap.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    ap.add_argument("--condor-dir", type=Path, default=DEFAULT_STAGE_ROOT)
    ap.add_argument(
        "--eos-subdir",
        default="",
        help="Disposable EOS output subdir (default: ntuples/stage222_unified_tmp for cold-scan, "
             "ntuples/stage222_unified_replay_tmp for replay-vault)",
    )
    ap.add_argument(
        "--vault-eos-subdir",
        default=DEFAULT_VAULT_EOS_SUBDIR,
        help="Persistent EOS subdir for Run3PhysicsVault (default: ntuples/run3_physics_vault_v1)",
    )
    ap.add_argument("--pilot-runs", default="", help="Optional comma-separated run subset")
    ap.add_argument("--target-gb-data", type=float, default=120.0)
    ap.add_argument("--max-tasks-per-job", type=int, default=16)
    ap.add_argument("--max-aux-mb", type=float, default=3000.0)
    ap.add_argument("--split-single-file-gb", type=float, default=160.0)
    ap.add_argument("--no-probe-clusters", dest="probe_clusters", action="store_false",
                    help="Disable live ROOT cluster probing (use cluster-quantum fallback)")
    ap.set_defaults(probe_clusters=True)
    ap.add_argument("--target-mc-jobs", type=int, default=10)
    ap.add_argument("--cosmic-files-per-job", type=int, default=185)
    ap.add_argument("--replay-files-per-job", type=int, default=20)
    ap.add_argument("--cpus", type=int, default=8)
    ap.add_argument("--memory-gb", type=int, default=14)
    ap.add_argument("--disk-gb", type=int, default=10)
    ap.add_argument("--flavour", default="workday")
    ap.add_argument("--schedd", default="auto")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--status-only", action="store_true")
    ap.add_argument("--rebuild-plan", action="store_true", help="Ignore cached jobs_plan.json and rebuild job list")
    ap.add_argument("--run-local-remaining", action="store_true", help="Run remaining jobs locally (--threads 1)")
    ap.add_argument("--extra-args", default="", help="Additional CLI flags forwarded to unified_timing_engine")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    samples = ["data", "fluka", "genie", "cosmic"] if args.sample == "all" else [args.sample]
    pilot_runs = parse_pilot_runs(args.pilot_runs) if args.pilot_runs else None
    extra_engine_args = shlex.split(args.extra_args) if args.extra_args.strip() else []
    if args.replay_fluka_all_modes:
        extra_engine_args.append("--replay-fluka-all-modes")

    eos_subdir_raw = args.eos_subdir.strip().strip("/")
    eos_subdir = eos_subdir_raw or (
        DEFAULT_EOS_REPLAY_SUBDIR if args.mode == "replay-vault" else DEFAULT_EOS_TMP_SUBDIR
    )
    vault_subdir = args.vault_eos_subdir.strip().strip("/") or DEFAULT_VAULT_EOS_SUBDIR
    eos_tmp_root = REPO_DIR / eos_subdir
    vault_root = REPO_DIR / vault_subdir

    schedd = None if (args.dry_run or args.status_only or args.run_local_remaining) else pick_best_schedd(args.schedd)

    for samp in samples:
        if args.replay_fluka_all_modes and samp == "fluka":
            samp_consumers = "t2"
        else:
            samp_consumers = resolve_sample_consumers(samp, args.mode, args.consumers)
        stage_leaf = f"replay_{samp}" if args.mode == "replay-vault" else samp
        stage_dir = resolve_condor_dir(args.condor_dir) / stage_leaf
        stage_dir.mkdir(parents=True, exist_ok=True)
        jobs_plan_file = stage_dir / "jobs_plan.json"

        cached = None if args.rebuild_plan else load_cached_jobs_plan(jobs_plan_file, pilot_runs)
        if cached:
            jobs = cached
        else:
            if args.mode == "replay-vault":
                vglob = args.vault_glob or str(vault_root / samp / f"*vault_{samp}.root")
                jobs = build_replay_jobs(vglob, samp, args.replay_files_per_job)
            elif samp == "data":
                jobs = build_data_jobs(
                    manifest_path=args.manifest,
                    target_gb=args.target_gb_data,
                    max_tasks_per_job=args.max_tasks_per_job,
                    max_aux_mb=args.max_aux_mb,
                    split_single_file_gb=args.split_single_file_gb,
                    probe_clusters=args.probe_clusters,
                    pilot_runs=pilot_runs,
                )
            elif samp in ("fluka", "genie"):
                jobs = build_mc_jobs(args.manifest, samp, args.target_mc_jobs, pilot_runs)
            elif samp == "cosmic":
                jobs = build_cosmic_jobs(args.cosmic_files_per_job, pilot_runs)
            else:
                jobs = []
            if jobs:
                save_jobs_plan(jobs_plan_file, jobs, pilot_runs)
        done, pending = check_completed_jobs(eos_tmp_root, vault_root, samp, samp_consumers, jobs)
        total_gb = sum(float(j.get("est_gb", 0.0)) for j in jobs)
        print(
            f"[WP5 submit:{args.mode}:{samp}] consumers={samp_consumers} total={len(jobs)} jobs "
            f"(~{total_gb:.1f} GB, {args.cpus} CPUs/job), done={len(done)}, pending={len(pending)}"
        )

        if args.status_only or not pending:
            continue

        if args.run_local_remaining:
            run_local_single_core(
                jobs=pending,
                stage_dir=stage_dir,
                sample=samp,
                mode=args.mode,
                consumers=samp_consumers,
                eos_tmp_root=eos_tmp_root,
                vault_root=vault_root,
                extra_engine_args=extra_engine_args,
                build_dir=args.build_dir,
                manifest_path=args.manifest,
                calib_dir=args.calib_dir,
                grl_config=args.grl_config,
            )
            continue

        write_runner_script(
            stage_dir, samp, args.mode, samp_consumers, str(eos_tmp_root), str(vault_root), extra_engine_args
        )
        sub_path = write_condor_submit(stage_dir, pending, args.cpus, args.memory_gb, args.disk_gb, args.flavour)
        if args.dry_run:
            print(
                f"[dry-run] Prepared {sub_path} ({len(pending)} pending jobs -> tmp={eos_tmp_root}, vault={vault_root}); "
                "skipping bundle & condor_submit."
            )
            continue

        ensure_eos_output_dirs(eos_tmp_root, vault_root, samp, samp_consumers)
        write_worker_bundle(
            stage_dir=stage_dir,
            sample=samp,
            mode=args.mode,
            manifest_path=args.manifest,
            calib_dir=args.calib_dir,
            grl_config=args.grl_config,
            build_dir=args.build_dir,
            jobs=pending,
        )
        cmd = build_condor_submit_cmd(sub_path, schedd)
        env = build_condor_submit_env(schedd)
        print(f"[submit] {' '.join(cmd)}")
        subprocess.run(cmd, cwd=stage_dir, env=env, check=True)
        print(format_condor_q_hint(schedd))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
