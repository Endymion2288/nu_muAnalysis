#!/usr/bin/env python3
"""
HTCondor job packager and submitter for Stage T2 (Stage 213) MC timing calibration
and Data-vs-FLUKA single-muon closure evaluation.

Modes:
  mc-scan       : Scan all 19 FLUKA bck datasets + representative GENIE runs
                  to measure per-run/family t_mc_ref, Timing/Preshower linear slopes,
                  transverse flatness, MC time-walk, and sigma_MC(Q).
  fluka-closure : Evaluate smeared & aligned TimingCalibrator across all 19 FLUKA runs.
  data-closure  : Evaluate TimingCalibrator (strictly TimingBlindingGuard-enforced CR-Prompt)
                  on high-statistics representative 2022-2024 Run 3 Data runs matching
                  the luminosity eras of FLUKA & GENIE MC.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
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
AFS_CONDOR_BASE = DEFAULT_CONDOR_ROOT / "stage213_timing_t2"
EOS_HOME_XRD_PREFIX = "root://eoshome-x.cern.ch//eos/user/x/xcheng/FASER/nu_muAnalysis"

GENIE_CALIB_RUNS = [
    # 2022-2023 geometry (-160 urad)
    200082, 200083, 200089, 200107, 200108,
    # 2024_noCaloNu geometry (+160 urad)
    200093, 200094, 200100, 200163, 200164,
    # 2024_CaloNu geometry (+160 urad + CaloNu)
    200139, 200140, 200146, 200175, 200176,
]


def _chunk_list(items: list[str], chunk_size: int) -> list[list[str]]:
    return [items[i:i + chunk_size] for i in range(0, len(items), chunk_size)]


def build_mc_jobs(
    manifest_path: Path,
    files_per_job: int,
    record_prob_genie: float,
    pilot_runs: set[int] | None = None,
) -> list[dict[str, Any]]:
    m = json.loads(manifest_path.read_text())
    jobs: list[dict[str, Any]] = []
    idx = 0

    # 1. All 19 bck FLUKA datasets (210001..210004 only have ntp/, zero bck files)
    for k, _ in sorted(m["fluka_mc_datasets"].items()):
        mc_era, _, rstr = k.split("_")
        r_num = int(rstr)
        if pilot_runs is not None and r_num not in pilot_runs:
            continue
        files = [p for p in sorted(glob.glob(f"/eos/experiment/faser/sim/{mc_era}/fluka/{rstr}/bck/s001*-r0019/*-PHYS.root"))
                 if os.path.isfile(p) and p.endswith("-PHYS.root")]
        if not files:
            continue
        # mc22 210005/06/08 have huge entry counts per file (200k-1M) -> split smaller
        csize = 2 if mc_era == "mc22" else files_per_job
        for part_i, chunk in enumerate(_chunk_list(files, csize)):
            jobs.append({
                "job_id": f"mc_{idx:04d}",
                "kind": f"fluka_{mc_era}",
                "run": r_num,
                "part": part_i,
                "record_prob": 1.0,
                "files": chunk,
            })
            idx += 1

    # 2. Representative GENIE runs across 3 geometries & production tags
    for r in GENIE_CALIB_RUNS:
        if pilot_runs is not None and r not in pilot_runs:
            continue
        robj = m["genie_mc_runs"].get(str(r))
        if not robj:
            continue
        pat = robj["glob"].replace("root://eospublic.cern.ch/", "")
        files = [p for p in sorted(glob.glob(pat))
                 if os.path.isfile(p) and p.endswith("-PHYS.root")]
        if not files:
            continue
        for part_i, chunk in enumerate(_chunk_list(files, files_per_job)):
            jobs.append({
                "job_id": f"mc_{idx:04d}",
                "kind": "genie",
                "run": r,
                "part": part_i,
                "record_prob": record_prob_genie,
                "files": chunk,
            })
            idx += 1

    return jobs


def build_data_closure_jobs(
    manifest_path: Path,
    runs_per_period: int = 8,
    pilot_runs: set[int] | None = None,
) -> list[dict[str, Any]]:
    m = json.loads(manifest_path.read_text())
    dq = json.loads(Path(m["source_dq_manifest"]).read_text())
    unavail = set((dq.get("config", {}).get("unavailable_inputs") or {}).keys())

    tasks_by_run: dict[int, list[str]] = {}
    for _, tobj in dq["tasks"].items():
        r = int(tobj["run"])
        for f in tobj.get("files", []):
            if f not in unavail:
                tasks_by_run.setdefault(r, []).append(f)

    if pilot_runs is not None:
        jobs: list[dict[str, Any]] = []
        idx = 0
        matched_runs: set[int] = set()
        for r in sorted(pilot_runs):
            rmeta = m["runs"].get(str(r))
            if not rmeta:
                continue
            flist = sorted(tasks_by_run.get(r, []))
            if not flist:
                continue
            matched_runs.add(r)
            per = str(rmeta.get("period", "unknown"))
            for chunk in _chunk_list(flist, 15):
                jobs.append({
                    "job_id": f"data_{idx:04d}",
                    "kind": f"data_{per}",
                    "period": per,
                    "run": r,
                    "files": chunk,
                })
                idx += 1
        missing = sorted(pilot_runs - matched_runs)
        if missing:
            print(f"[submit] WARNING: {len(missing)} --pilot-runs not in active manifest/tasks: {missing[:10]}", file=sys.stderr)
        if not jobs:
            raise RuntimeError("No active data-closure runs matched --pilot-runs")
        return jobs

    # Pick top-statistics representative runs from each 2022-2024 period
    target_periods = ("2022", "2023", "2024_preCaloNu", "2024_CaloNu", "2024_postCaloNu")
    by_period: dict[str, list[tuple[float, int, list[str]]]] = {p: [] for p in target_periods}

    for r_str, rmeta in m["runs"].items():
        per = rmeta.get("period", "")
        if per not in by_period:
            continue
        r = int(r_str)
        flist = sorted(tasks_by_run.get(r, []))
        if not flist:
            continue
        lumi = float(rmeta.get("lumi_fb_inverse", 0.0))
        by_period[per].append((lumi, r, flist))

    jobs = []
    idx = 0
    for per in target_periods:
        cands = sorted(by_period[per], key=lambda x: (-x[0], x[1]))
        # Choose evenly spaced across sorted high-lumi runs to span period evolution
        chosen = cands[: min(runs_per_period, len(cands))]
        for _, r, flist in chosen:
            # Cap extremely long runs at 15 files per job by chunking cleanly
            for chunk in _chunk_list(flist, 15):
                jobs.append({
                    "job_id": f"data_{idx:04d}",
                    "kind": f"data_{per}",
                    "period": per,
                    "run": r,
                    "files": chunk,
                })
                idx += 1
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
    jobs: list[dict[str, Any]],
    build_dir: Path | None = None,
    calib_dir: Path | None = None,
    emulate_data_hw: bool = False,
) -> Path:
    list_dir = stage_dir / "file_lists"
    shutil.rmtree(list_dir, ignore_errors=True)
    list_dir.mkdir(parents=True, exist_ok=True)
    for j in jobs:
        (list_dir / f"{j['job_id']}.txt").write_text("\n".join(j["files"]) + "\n")

    bin_dir = build_dir if build_dir is not None else (REPO_DIR / "build")
    scanner_bin = bin_dir / "mc_timing_scanner"
    if not scanner_bin.is_file():
        raise FileNotFoundError(f"Missing mc_timing_scanner binary: {scanner_bin}")

    bundle_path = stage_dir / "bundle.tar.gz"
    with tarfile.open(bundle_path, "w:gz") as tar:
        tar.add(scanner_bin, arcname="mc_timing_scanner")
        tar.add(list_dir, arcname="file_lists")
        if mode == "data-closure":
            tar.add(REPO_DIR / "AnalysisZipFramework/config/grl_config_run3_full.yaml", arcname="grl_config_run3_full.yaml")
        if mode in ("fluka-closure", "data-closure") or emulate_data_hw:
            cdir = calib_dir if calib_dir is not None else (REPO_DIR / "AnalysisZipFramework/config/timing_calib")
            if not cdir.is_dir():
                raise FileNotFoundError(f"Missing --calib-dir directory: {cdir}")
            required_calib = {"ref_offsets_run3.json", "tof_maps_run3.json"}
            if mode == "fluka-closure" or emulate_data_hw:
                required_calib.add("mc_timing_calib.json")
            for fn in ("ref_offsets_run3.json", "tof_maps_run3.json", "mc_timing_calib.json"):
                fp = cdir / fn
                if fp.is_file():
                    tar.add(fp, arcname=f"timing_calib/{fn}")
                elif fn in required_calib:
                    raise FileNotFoundError(f"Missing required calibration file in {cdir}: {fp}")
    return bundle_path


def write_runner_script(
    stage_dir: Path,
    mode: str,
    eos_subdir: str,
    emulate_data_hw: bool = False,
    export_dctr_tree: bool = False,
    no_common_mode: bool = False,
) -> Path:
    scanner_mode = "mc-scan" if mode == "mc-scan" else "closure-eval"
    out_url_dir = f"{EOS_HOME_XRD_PREFIX}/{eos_subdir}/{mode}"
    flag_parts: list[str] = []
    if mode == "mc-scan":
        flag_parts.append('--is-mc --record-prob "$rec_prob"')
        if emulate_data_hw:
            flag_parts.append("--timing-calib timing_calib --emulate-data-hw")
    elif mode == "fluka-closure":
        flag_parts.append("--is-mc --timing-calib timing_calib")
        if emulate_data_hw:
            flag_parts.append("--emulate-data-hw")
        if no_common_mode:
            flag_parts.append("--no-common-mode")
    else:
        flag_parts.append("--timing-calib timing_calib --grl-config grl_config_run3_full.yaml")
    if export_dctr_tree:
        flag_parts.append("--export-dctr-tree")
    extra_flags = " ".join(flag_parts)

    script = f"""#!/usr/bin/env bash
set -eo pipefail
job_id="$1"
rec_prob="$2"
threads="$3"

scratch=$(mktemp -d "${{_CONDOR_SCRATCH_DIR:-/tmp}}/t2_{mode}.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
tar -xzf bundle.tar.gz -C "$scratch"
cd "$scratch"

set +u
source "{LCG_CPU_VIEW_SETUP}"
set -u
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

/usr/bin/time -v ./mc_timing_scanner \\
    --mode {scanner_mode} \\
    --input-list "file_lists/${{job_id}}.txt" \\
    {extra_flags} \\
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
    parser = argparse.ArgumentParser(description="Submit Stage T2 HTCondor jobs")
    parser.add_argument("--mode", choices=["mc-scan", "fluka-closure", "data-closure"], required=True)
    parser.add_argument("--manifest", default=str(REPO_DIR / "AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json"))
    parser.add_argument("--files-per-job", type=int, default=40)
    parser.add_argument("--record-prob-genie", type=float, default=0.35)
    parser.add_argument("--runs-per-period", type=int, default=8)
    parser.add_argument("--pilot-runs", default="", help="Optional comma-separated run IDs or file path to restrict runs")
    parser.add_argument("--build-dir", default=str(REPO_DIR / "build"), help="Directory containing compiled mc_timing_scanner")
    parser.add_argument(
        "--calib-dir",
        default=str(REPO_DIR / "AnalysisZipFramework/config/timing_calib"),
        help="Directory containing ref_offsets_run3.json, tof_maps_run3.json, mc_timing_calib.json",
    )
    parser.add_argument("--emulate-data-hw", action="store_true", help="Forward --emulate-data-hw to mc_timing_scanner (MC modes)")
    parser.add_argument("--no-common-mode", action="store_true", help="Forward --no-common-mode to mc_timing_scanner (fluka-closure mode)")
    parser.add_argument("--export-dctr-tree", action="store_true", help="Forward --export-dctr-tree to mc_timing_scanner")
    parser.add_argument("--cpus", type=int, default=4)
    parser.add_argument("--memory-mb", type=int, default=4500)
    parser.add_argument("--flavour", default="microcentury")
    parser.add_argument("--workers", type=int, default=1, help="Local output-check workers (default: 1 for lxplus safety)")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--condor-base",
        "--work-dir",
        "--condor-dir",
        dest="condor_base",
        default=str(AFS_CONDOR_BASE),
        help="Base HTCondor directory under ~/condor/nu_muAnalysis/...",
    )
    parser.add_argument("--eos-subdir", default="ntuples/timing_stage213")
    parser.add_argument(
        "--schedd",
        default="auto",
        help="HTCondor schedd routing: 'auto' (least-loaded healthy bigbird), '<hostname>', or 'default'",
    )
    parser.add_argument("--run-local", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    pilot_runs = parse_pilot_runs(args.pilot_runs)
    emulate_data_hw = bool(args.emulate_data_hw)
    if emulate_data_hw and args.mode == "data-closure":
        print("[submit] Ignoring --emulate-data-hw in data-closure mode (MC-only flag).")
        emulate_data_hw = False
    no_common_mode = bool(args.no_common_mode)
    if no_common_mode and args.mode != "fluka-closure":
        print(f"[submit] Ignoring --no-common-mode in {args.mode} mode (fluka-closure only flag).")
        no_common_mode = False

    eos_subdir = args.eos_subdir.strip("/")
    stage_dir = resolve_condor_dir(args.condor_base) / args.mode
    logs_dir = stage_dir / "logs"
    eos_out_dir = REPO_DIR / eos_subdir / args.mode
    logs_dir.mkdir(parents=True, exist_ok=True)
    eos_out_dir.mkdir(parents=True, exist_ok=True)

    jobs_file = stage_dir / "jobs_plan.json"
    cached_jobs = load_cached_jobs_plan(jobs_file, pilot_runs)
    if cached_jobs is not None:
        jobs = cached_jobs
        print(f"[submit] Reusing {jobs_file} ({len(jobs)} jobs)")
    else:
        if jobs_file.exists():
            print(f"[submit] Cached {jobs_file} does not match current --pilot-runs; rebuilding plan.")
        if args.mode == "mc-scan":
            jobs = build_mc_jobs(Path(args.manifest), args.files_per_job, args.record_prob_genie, pilot_runs=pilot_runs)
        elif args.mode == "fluka-closure":
            mc_jobs = build_mc_jobs(Path(args.manifest), args.files_per_job, args.record_prob_genie, pilot_runs=pilot_runs)
            jobs = [j for j in mc_jobs if j["kind"].startswith("fluka_")]
        else:
            jobs = build_data_closure_jobs(Path(args.manifest), args.runs_per_period, pilot_runs=pilot_runs)
        if pilot_runs is not None and not jobs:
            raise RuntimeError(f"No {args.mode} jobs matched --pilot-runs")
        save_jobs_plan(jobs_file, jobs, pilot_runs)
        print(f"[submit] Planned {len(jobs)} jobs covering {sum(len(j['files']) for j in jobs)} files.")

    expected_tree = "mc_summary" if args.mode == "mc-scan" else "closure_summary"
    check_items = [(j["job_id"], str(eos_out_dir / f"{j['job_id']}.root"), expected_tree) for j in jobs]
    valid_map: dict[str, bool] = {}
    if args.workers <= 1:
        for item in check_items:
            jid, ok = check_valid_root_output(item)
            valid_map[jid] = ok
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for jid, ok in ex.map(check_valid_root_output, check_items, chunksize=8):
                valid_map[jid] = ok

    remaining = [j for j in jobs if not valid_map.get(j["job_id"], False)]
    print(f"[submit] Status for {args.mode}: {len(jobs) - len(remaining)}/{len(jobs)} completed cleanly, {len(remaining)} remaining.")
    if not remaining:
        return

    if args.limit > 0:
        remaining = remaining[: args.limit]

    chosen_schedd = None if args.run_local else pick_best_schedd(args.schedd)
    schedd_label = chosen_schedd if chosen_schedd else "default"
    if args.dry_run:
        print(
            f"[submit] Dry-run only: would submit {len(remaining)} jobs to schedd={schedd_label} "
            f"(first: {[j['job_id'] for j in remaining[:5]]}, emulate_data_hw={emulate_data_hw}, "
            f"no_common_mode={no_common_mode}, export_dctr_tree={args.export_dctr_tree})"
        )
        return

    build_dir = Path(args.build_dir).expanduser()
    calib_dir = Path(args.calib_dir).expanduser()
    bundle_path = write_worker_bundle(
        stage_dir,
        args.mode,
        remaining,
        build_dir=build_dir,
        calib_dir=calib_dir,
        emulate_data_hw=emulate_data_hw,
    )
    runner_path = write_runner_script(
        stage_dir,
        args.mode,
        eos_subdir,
        emulate_data_hw=emulate_data_hw,
        export_dctr_tree=args.export_dctr_tree,
        no_common_mode=no_common_mode,
    )

    if args.run_local:
        local_threads = 1
        if args.cpus > 1:
            print(f"[submit] --run-local forces --threads 1 on interactive lxplus (ignoring --cpus {args.cpus} per AGENTS.md).")
        for j in remaining:
            cmd = ["bash", str(runner_path), j["job_id"], str(j.get("record_prob", 1.0)), str(local_threads)]
            subprocess.run(cmd, cwd=str(stage_dir), check=True)
        return

    arg_lines = [
        f"{j['job_id']} {j.get('record_prob', 1.0)} {args.cpus}"
        for j in remaining
    ]
    args_file = stage_dir / "pending_jobs.args"
    args_file.write_text("\n".join(arg_lines) + "\n")

    sub_text = f"""universe = vanilla
initialdir = {stage_dir}
executable = /bin/bash
transfer_executable = False
arguments = {runner_path.name} $(job_id) $(rec_prob) $(threads)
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
output = logs/{args.mode}_$(ClusterId)_$(Process).out
error = logs/{args.mode}_$(ClusterId)_$(Process).err
log = logs/condor_{args.mode}.log
queue job_id,rec_prob,threads from {args_file}
"""
    sub_file = stage_dir / f"submit_{args.mode}.sub"
    sub_file.write_text(sub_text)

    print(f"[submit] Schedd: {schedd_label} (monitor: {format_condor_q_hint(chosen_schedd)})")
    sub_env = build_condor_submit_env(chosen_schedd, timeout_sec=120)
    submit_cmd = build_condor_submit_cmd(sub_file, chosen_schedd)
    res = subprocess.run(submit_cmd, cwd=str(stage_dir), env=sub_env, capture_output=True, text=True)
    print(res.stdout.strip())
    if res.returncode != 0:
        print(res.stderr, file=sys.stderr)
        raise SystemExit(res.returncode)
    print(f"[submit] Submitted to {schedd_label}. Query status with: {format_condor_q_hint(chosen_schedd)}")


if __name__ == "__main__":
    main()
