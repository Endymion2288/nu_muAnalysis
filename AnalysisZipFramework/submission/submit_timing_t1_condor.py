#!/usr/bin/env python3
"""
HTCondor job packager and submitter for Stage T1 timing calibration (Pass 1 & Pass 2).

Groups Run 3 tasks deterministically within the same (year, reco_tag) so each job
runs a single RDataFrame event loop with zero schema mismatches. Stages binaries/configs
under ~/condor/nu_muAnalysis/stage212_timing_t1/<mode>/ and copies outputs via xrdcp
into EOS ntuples/timing_stage212/<mode>/.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import tarfile
import time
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
AFS_CONDOR_BASE = DEFAULT_CONDOR_ROOT / "stage212_timing_t1"
EOS_HOME_XRD_PREFIX = "root://eoshome-x.cern.ch//eos/user/x/xcheng/FASER/nu_muAnalysis"


def build_jobs(
    manifest_path: Path,
    target_gb: float,
    max_tasks_per_job: int,
    pilot_runs: set[int] | None = None,
) -> list[dict[str, Any]]:
    with open(manifest_path) as f:
        m = json.load(f)
    with open(m["source_dq_manifest"]) as f:
        dq = json.load(f)

    active_runs = m["runs"]
    grouped_tasks: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    matched_runs: set[int] = set()

    for tid, tobj in sorted(dq["tasks"].items()):
        r_num = int(tobj["run"])
        r_str = str(r_num)
        if r_str not in active_runs:
            continue
        if pilot_runs is not None and r_num not in pilot_runs:
            continue
        matched_runs.add(r_num)
        rmeta = active_runs[r_str]
        key = (int(rmeta["year"]), str(rmeta["reco_tag"]))
        grouped_tasks[key].append({
            "task_id": tid,
            "run": r_num,
            "bytes": int(tobj.get("bytes", 0)),
            "n_files": len(tobj.get("files", [])),
        })

    if pilot_runs is not None:
        missing = sorted(pilot_runs - matched_runs)
        if missing:
            print(f"[submit] WARNING: {len(missing)} --pilot-runs not in active manifest: {missing[:10]}", file=sys.stderr)
        if not matched_runs:
            raise RuntimeError("No active manifest tasks matched --pilot-runs")

    target_bytes = int(target_gb * 1e9)
    jobs: list[dict[str, Any]] = []
    job_idx = 0

    for (year, reco_tag), tlist in sorted(grouped_tasks.items()):
        # Sort by run, then task_id so a single run stays as contiguous as possible
        tlist.sort(key=lambda x: (x["run"], x["task_id"]))
        cur_tasks: list[dict[str, Any]] = []
        cur_bytes = 0
        for item in tlist:
            would_exceed = cur_tasks and (
                (cur_bytes + item["bytes"] > target_bytes) or
                (len(cur_tasks) >= max_tasks_per_job)
            )
            if would_exceed:
                jobs.append({
                    "job_id": f"job_{job_idx:04d}",
                    "year": year,
                    "reco_tag": reco_tag,
                    "task_ids": [t["task_id"] for t in cur_tasks],
                    "runs": sorted({t["run"] for t in cur_tasks}),
                    "bytes": cur_bytes,
                    "n_files": sum(t["n_files"] for t in cur_tasks),
                })
                job_idx += 1
                cur_tasks = []
                cur_bytes = 0
            cur_tasks.append(item)
            cur_bytes += item["bytes"]

        if cur_tasks:
            jobs.append({
                "job_id": f"job_{job_idx:04d}",
                "year": year,
                "reco_tag": reco_tag,
                "task_ids": [t["task_id"] for t in cur_tasks],
                "runs": sorted({t["run"] for t in cur_tasks}),
                "bytes": cur_bytes,
                "n_files": sum(t["n_files"] for t in cur_tasks),
            })
            job_idx += 1

    return jobs


def check_valid_root_output(args_tuple: tuple[str, str, str]) -> tuple[str, bool]:
    job_id, fpath, expected_tree = args_tuple
    p = Path(fpath)
    for attempt in range(3):
        if p.exists() and p.stat().st_size >= 1024:
            try:
                import uproot
                with uproot.open(fpath) as f:
                    if expected_tree in f and f[expected_tree].num_entries > 0:
                        return job_id, True
                return job_id, False
            except Exception:
                pass
        if attempt < 2:
            time.sleep(0.5 * (attempt + 1))
    return job_id, False


def write_worker_bundle(
    stage_dir: Path,
    mode: str,
    manifest_path: Path,
    ref_offsets_path: str | None,
    build_dir: Path | None = None,
) -> Path:
    with open(manifest_path) as f:
        m = json.load(f)
    local_m = dict(m)
    local_m["source_dq_manifest"] = "dq_manifest.json"

    tmp_m = stage_dir / "run3_timing_manifest.json"
    tmp_m.write_text(json.dumps(local_m, separators=(",", ":")))

    bin_dir = build_dir if build_dir is not None else (REPO_DIR / "build")
    scanner_bin = bin_dir / "timing_calib_scanner"
    if not scanner_bin.is_file():
        raise FileNotFoundError(f"Missing timing_calib_scanner binary: {scanner_bin}")

    bundle_path = stage_dir / "bundle.tar.gz"
    with tarfile.open(bundle_path, "w:gz") as tar:
        tar.add(scanner_bin, arcname="timing_calib_scanner")
        tar.add(m["source_dq_manifest"], arcname="dq_manifest.json")
        tar.add(tmp_m, arcname="run3_timing_manifest.json")
        tar.add(REPO_DIR / "AnalysisZipFramework/config/grl_config_run3_full.yaml", arcname="grl_config_run3_full.yaml")
        if mode == "pass2":
            if not ref_offsets_path:
                raise RuntimeError("--ref-offsets is required for mode=pass2")
            tar.add(ref_offsets_path, arcname="ref_offsets_run3.json")

    return bundle_path


def write_runner_script(stage_dir: Path, mode: str, eos_subdir: str = "ntuples/timing_stage212") -> Path:
    ref_flag = "--ref-offsets ref_offsets_run3.json" if mode == "pass2" else ""
    out_url_dir = f"{EOS_HOME_XRD_PREFIX}/{eos_subdir}/{mode}"
    script = f"""#!/usr/bin/env bash
set -eo pipefail
job_id="$1"
task_ids="${{2//+/,}}"
threads="$3"

scratch=$(mktemp -d "${{_CONDOR_SCRATCH_DIR:-/tmp}}/t1_{mode}.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
tar -xzf bundle.tar.gz -C "$scratch"
cd "$scratch"

set +u
source "{LCG_CPU_VIEW_SETUP}"
set -u
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

/usr/bin/time -v ./timing_calib_scanner \\
    --mode {mode} \\
    --task-ids "$task_ids" \\
    --manifest run3_timing_manifest.json \\
    --grl-config grl_config_run3_full.yaml \\
    {ref_flag} \\
    --threads "$threads" \\
    --output out.root

dest_url="{out_url_dir}/${{job_id}}.root"
xrdcp --retry 3 --silent --force out.root "$dest_url"
echo "[DONE] ${{job_id}} -> ${{dest_url}}"
"""
    runner = stage_dir / f"run_{mode}.sh"
    runner.write_text(script)
    os.chmod(runner, 0o755)
    return runner


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit Stage T1 HTCondor jobs")
    parser.add_argument("--mode", choices=["pass1", "pass2"], required=True)
    parser.add_argument("--manifest", default=str(REPO_DIR / "AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json"))
    parser.add_argument("--ref-offsets", default="", help="Override path to ref_offsets_run3.json (pass2)")
    parser.add_argument("--calib-dir", default="", help="Optional calibration directory containing ref_offsets_run3.json")
    parser.add_argument("--build-dir", default=str(REPO_DIR / "build"), help="Directory containing compiled timing_calib_scanner")
    parser.add_argument("--pilot-runs", default="", help="Optional comma-separated run IDs or file path to restrict runs")
    parser.add_argument("--target-gb", type=float, default=55.0)
    parser.add_argument("--max-tasks-per-job", type=int, default=12)
    parser.add_argument("--cpus", type=int, default=8)
    parser.add_argument("--memory-mb", type=int, default=5000)
    parser.add_argument("--flavour", default="microcentury")
    parser.add_argument(
        "--condor-base",
        "--work-dir",
        "--condor-dir",
        dest="condor_base",
        default=str(AFS_CONDOR_BASE),
        help="Base HTCondor directory under ~/condor/nu_muAnalysis/...",
    )
    parser.add_argument("--eos-subdir", default="ntuples/timing_stage212")
    parser.add_argument(
        "--schedd",
        default="auto",
        help="HTCondor schedd routing: 'auto' (least-loaded healthy bigbird), '<hostname>', or 'default'",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on number of jobs to submit (for canary test)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--workers", type=int, default=1, help="Local output-check workers (default: 1 for lxplus safety)")
    args = parser.parse_args()

    pilot_runs = parse_pilot_runs(args.pilot_runs)
    eos_subdir = args.eos_subdir.strip("/")
    stage_dir = resolve_condor_dir(args.condor_base) / args.mode
    logs_dir = stage_dir / "logs"
    eos_out_dir = REPO_DIR / eos_subdir / args.mode
    logs_dir.mkdir(parents=True, exist_ok=True)
    eos_out_dir.mkdir(parents=True, exist_ok=True)

    if args.ref_offsets:
        ref_offsets_path = str(Path(args.ref_offsets).expanduser())
    else:
        calib_dir = Path(args.calib_dir).expanduser() if args.calib_dir else (REPO_DIR / "AnalysisZipFramework/config/timing_calib")
        ref_offsets_path = str(calib_dir / "ref_offsets_run3.json")

    jobs_file = stage_dir / "jobs_plan.json"
    cached_jobs = load_cached_jobs_plan(jobs_file, pilot_runs)
    if cached_jobs is not None:
        jobs = cached_jobs
        print(f"[submit] Reusing existing {jobs_file} ({len(jobs)} jobs)")
    else:
        if jobs_file.exists():
            print(f"[submit] Cached {jobs_file} does not match current --pilot-runs; rebuilding plan.")
        jobs = build_jobs(Path(args.manifest), args.target_gb, args.max_tasks_per_job, pilot_runs=pilot_runs)
        save_jobs_plan(jobs_file, jobs, pilot_runs)
        print(f"[submit] Planned {len(jobs)} balanced jobs across {sum(len(j['task_ids']) for j in jobs)} tasks "
              f"({sum(j['bytes'] for j in jobs) / 1e12:.2f} TB)")

    expected_tree = "pass1_summary" if args.mode == "pass1" else "pass2_summary"
    check_items = [(j["job_id"], str(eos_out_dir / f"{j['job_id']}.root"), expected_tree) for j in jobs]
    valid_map: dict[str, bool] = {}
    if args.workers <= 1:
        for item in check_items:
            jid, ok = check_valid_root_output(item)
            valid_map[jid] = ok
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for jid, ok in ex.map(check_valid_root_output, check_items, chunksize=16):
                valid_map[jid] = ok

    remaining = [j for j in jobs if not valid_map.get(j["job_id"], False)]
    n_done = len(jobs) - len(remaining)
    print(f"[submit] Status for {args.mode}: {n_done}/{len(jobs)} completed cleanly, {len(remaining)} remaining.")
    if not remaining:
        return

    if args.limit > 0:
        remaining = remaining[: args.limit]
        print(f"[submit] Limiting submission to {len(remaining)} canary job(s).")

    chosen_schedd = pick_best_schedd(args.schedd)
    schedd_label = chosen_schedd if chosen_schedd else "default"
    if args.dry_run:
        preview = ", ".join(j["job_id"] for j in remaining[:5])
        print(
            f"[submit] Dry-run only (bundle/args untouched): {len(remaining)} jobs would be submitted "
            f"to schedd={schedd_label} (first: {preview})"
        )
        return

    build_dir = Path(args.build_dir).expanduser()
    bundle_path = write_worker_bundle(stage_dir, args.mode, Path(args.manifest), ref_offsets_path, build_dir=build_dir)
    runner_path = write_runner_script(stage_dir, args.mode, eos_subdir=eos_subdir)

    arg_lines = []
    for j in remaining:
        tids_plus = "+".join(j["task_ids"])
        arg_lines.append(f"{j['job_id']} {tids_plus} {args.cpus}")
    args_file = stage_dir / "pending_jobs.args"
    args_file.write_text("\n".join(arg_lines) + "\n")

    sub_text = f"""universe = vanilla
initialdir = {stage_dir}
executable = /bin/bash
transfer_executable = False
arguments = {runner_path.name} $(job_id) $(task_ids) $(threads)
should_transfer_files = YES
when_to_transfer_output = ON_EXIT
transfer_input_files = {runner_path},{bundle_path}
transfer_output_files = ""
MY.SendCredential = True
requirements = (OpSysAndVer =?= "AlmaLinux9")
request_cpus = {args.cpus}
request_memory = {args.memory_mb}M
request_disk = 2000M
max_retries = 2
+JobFlavour = "{args.flavour}"
+NuMuStage = "timing-t1-{args.mode}"
output = {logs_dir}/$(job_id)_$(ClusterId).out
error = {logs_dir}/$(job_id)_$(ClusterId).err
log = {logs_dir}/condor_{args.mode}.log
queue job_id, task_ids, threads from {args_file}
"""
    sub_file = stage_dir / f"timing_t1_{args.mode}.sub"
    sub_file.write_text(sub_text)

    print(f"[submit] Schedd: {schedd_label} (monitor: {format_condor_q_hint(chosen_schedd)})")
    sub_env = build_condor_submit_env(chosen_schedd, timeout_sec=120)
    submit_cmd = build_condor_submit_cmd(sub_file, chosen_schedd)
    p = subprocess.run(submit_cmd, cwd=str(stage_dir), env=sub_env, capture_output=True, text=True)
    print(p.stdout.strip())
    if p.returncode != 0:
        print(p.stderr, file=sys.stderr)
        raise SystemExit(p.returncode)
    print(f"[submit] Submitted to {schedd_label}. Query status with: {format_condor_q_hint(chosen_schedd)}")


if __name__ == "__main__":
    main()
