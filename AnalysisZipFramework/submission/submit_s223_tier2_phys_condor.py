#!/usr/bin/env python3
"""
HTCondor job packager, submitter, and --merge driver for Stage 223 Component BDT-2
(`s223_tier2_phys_pilot`): Stratified Full-PHYS Ntuple Pilot Extractor.

Stratified pilot sample composition (Stage 223 Blueprint §3.2):
  1. GENIE MC  : 12 canonical T4 runs (200082, 200083, 200089, 200093, 200094,
                 200100, 200139, 200140, 200146, 200172, 200173, 200174) -> 12 jobs x 1 CPU
  2. FLUKA MC  : All active datasets in manifest["fluka_mc_datasets"]     -> 20 jobs x 1 CPU
  3. Cosmic    : All 2024_cos PHYS files                                  ->  1 job  x 1 CPU
  4. Data CRs  : 20 stratified high-stat GRL-valid runs spanning all 6 eras:
                 2022: 8834, 8948, 9166
                 2023: 10955, 11208, 11595
                 2024_preCaloNu : 14799, 15024, 15422, 15785
                 2024_CaloNu    : 16023, 16564, 16660, 16850
                 2024_postCaloNu: 16939, 17127
                 2025_p0014     : 19878, 20412
                 2026_p0015     : 22325, 22909
                 -> packed at ~25 GiB/job (~38 jobs x 1 CPU)

Staging dir : ~/condor/nu_muAnalysis/stage223_study/tier2_phys/<sample>/
EOS temp    : ntuples/stage223_tier2_phys_tmp/
Merged cache: --cache-dir (default /tmp/xcheng_s223_cache) ->
              s223_tier2_phys_pilot.root (combined across all selected samples,
              verifying blinding_leaked_data == 0 and n_kin_sr_data_saved == 0!)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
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
    parse_pilot_runs,
    pick_best_schedd,
    resolve_condor_dir,
)

REPO_DIR = Path("/eos/home-x/xcheng/FASER/nu_muAnalysis")
DEFAULT_CONDOR_DIR = DEFAULT_CONDOR_ROOT / "stage223_study" / "tier2_phys"
DEFAULT_BUILD_DIR = REPO_DIR / "build_s223"
DEFAULT_CALIB_DIR = REPO_DIR / "AnalysisZipFramework" / "config" / "timing_calib"
DEFAULT_MANIFEST = DEFAULT_CALIB_DIR / "run3_timing_manifest.json"
DEFAULT_GRL_CONFIG = REPO_DIR / "AnalysisZipFramework" / "config" / "grl_config_run3_full.yaml"
DEFAULT_EOS_SUBDIR = "ntuples/stage223_tier2_phys_tmp"
DEFAULT_CACHE_DIR = Path("/tmp/xcheng_s223_cache")
COSMIC_PHYS_GLOB = "/eos/experiment/faser/data0/phys/2024_cos/r0022-r0023/*/*-PHYS.root"

CANONICAL_GENIE_PILOT_RUNS: list[int] = [
    200082, 200083, 200089,
    200093, 200094, 200100,
    200139, 200140, 200146,
    200172, 200173, 200174,
]

CANONICAL_DATA_PILOT_RUNS: list[int] = [
    8834, 8948, 9166,
    10955, 11208, 11595,
    14799, 15024, 15422, 15785,
    16023, 16564, 16660, 16850,
    16939, 17127,
    19878, 20412,
    22325, 22909,
]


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


def build_data_pilot_jobs(
    manifest_path: Path,
    pilot_runs: set[int],
    target_gb: float,
) -> list[dict[str, Any]]:
    m = json.loads(manifest_path.read_text())
    dq = json.loads(Path(m["source_dq_manifest"]).read_text())
    unavail = set((dq.get("config", {}).get("unavailable_inputs") or {}).keys())
    active_runs = m["runs"]

    # Collect per-file entries grouped by (year, reco_tag, run) so huge runs split cleanly
    grouped_files: dict[tuple[int, str], list[tuple[int, str, int]]] = defaultdict(list)
    for _tid, tobj in sorted(dq["tasks"].items()):
        r_num = int(tobj["run"])
        if r_num not in pilot_runs or str(r_num) not in active_runs:
            continue
        rmeta = active_runs[str(r_num)]
        files = [fp for fp in tobj.get("files", []) if fp not in unavail]
        if not files:
            continue
        task_bytes = int(tobj.get("bytes", 0))
        avg_file_bytes = max(1, task_bytes // len(files)) if task_bytes > 0 else 0
        key = (int(rmeta["year"]), str(rmeta["reco_tag"]))
        for fp in files:
            sz = os.path.getsize(fp) if os.path.isfile(fp) else avg_file_bytes
            grouped_files[key].append((r_num, fp, sz))

    target_bytes = max(1, int(target_gb * (1024**3)))
    jobs: list[dict[str, Any]] = []
    idx = 0

    for (yr, rtag), entries in sorted(grouped_files.items()):
        cur_files: list[str] = []
        cur_runs: set[int] = set()
        cur_bytes = 0

        def flush() -> None:
            nonlocal idx, cur_files, cur_runs, cur_bytes
            if not cur_files:
                return
            jobs.append(
                {
                    "job_id": f"data_{idx:04d}",
                    "sample": "data",
                    "year": yr,
                    "reco_tag": rtag,
                    "runs": sorted(cur_runs),
                    "files": [to_xrootd_url(fp) for fp in cur_files],
                    "n_files": len(cur_files),
                    "est_gb": round(cur_bytes / (1024**3), 3),
                }
            )
            idx += 1
            cur_files = []
            cur_runs = set()
            cur_bytes = 0

        for r_num, fp, sz in entries:
            if cur_files and (cur_bytes + sz > target_bytes):
                flush()
            cur_files.append(fp)
            cur_runs.add(r_num)
            cur_bytes += sz
        flush()

    return jobs


def build_genie_pilot_jobs(
    manifest_path: Path,
    pilot_runs: set[int],
    target_jobs: int,
) -> list[dict[str, Any]]:
    m = json.loads(manifest_path.read_text())
    gruns = m.get("genie_mc_runs", {})
    # Default: 1 job per canonical run when target_jobs == len(pilot_runs), else balanced by bytes
    all_entries: list[tuple[int, str, int]] = []
    for r in sorted(pilot_runs):
        robj = gruns.get(str(r))
        if not robj:
            continue
        pat = str(robj["glob"]).replace("root://eospublic.cern.ch/", "")
        files = [p for p in sorted(glob.glob(pat)) if os.path.isfile(p) and p.endswith("-PHYS.root")]
        for fp in files:
            all_entries.append((r, to_xrootd_url(fp), os.path.getsize(fp)))

    if not all_entries:
        return []

    if target_jobs == len(pilot_runs):
        by_run: dict[int, list[tuple[str, int]]] = defaultdict(list)
        for r, fp, sz in all_entries:
            by_run[r].append((fp, sz))
        jobs: list[dict[str, Any]] = []
        for idx, r in enumerate(sorted(by_run)):
            flist = [fp for fp, _sz in by_run[r]]
            tot_b = sum(sz for _fp, sz in by_run[r])
            jobs.append(
                {
                    "job_id": f"genie_{idx:04d}",
                    "sample": "genie",
                    "runs": [r],
                    "files": flist,
                    "n_files": len(flist),
                    "est_gb": round(tot_b / (1024**3), 3),
                }
            )
        return jobs

    return _pack_mc_entries("genie", all_entries, target_jobs)


def build_fluka_pilot_jobs(
    manifest_path: Path,
    target_jobs: int,
) -> list[dict[str, Any]]:
    m = json.loads(manifest_path.read_text())
    all_entries: list[tuple[int, str, int]] = []
    for k, _ in sorted(m.get("fluka_mc_datasets", {}).items()):
        parts = k.split("_")
        if len(parts) < 3:
            continue
        mc_era, rstr = parts[0], parts[-1]
        r = int(rstr)
        pat = f"/eos/experiment/faser/sim/{mc_era}/fluka/{rstr}/bck/s001*-r0019/*-PHYS.root"
        files = [p for p in sorted(glob.glob(pat)) if os.path.isfile(p) and p.endswith("-PHYS.root")]
        for fp in files:
            all_entries.append((r, to_xrootd_url(fp), os.path.getsize(fp)))
    return _pack_mc_entries("fluka", all_entries, target_jobs)


def _pack_mc_entries(
    sample: str,
    entries: list[tuple[int, str, int]],
    target_jobs: int,
) -> list[dict[str, Any]]:
    if not entries:
        return []
    total_bytes = sum(sz for _r, _fp, sz in entries)
    n_jobs = max(1, min(target_jobs, len(entries)))
    target_bytes = max(1, total_bytes // n_jobs)

    jobs: list[dict[str, Any]] = []
    cur_files: list[str] = []
    cur_runs: set[int] = set()
    cur_bytes = 0
    idx = 0

    for r, fp, sz in entries:
        if cur_files and (cur_bytes + sz > target_bytes) and (idx + 1 < n_jobs):
            jobs.append(
                {
                    "job_id": f"{sample}_{idx:04d}",
                    "sample": sample,
                    "runs": sorted(cur_runs),
                    "files": list(cur_files),
                    "n_files": len(cur_files),
                    "est_gb": round(cur_bytes / (1024**3), 3),
                }
            )
            idx += 1
            cur_files = []
            cur_runs = set()
            cur_bytes = 0
        cur_files.append(fp)
        cur_runs.add(r)
        cur_bytes += sz

    if cur_files:
        jobs.append(
            {
                "job_id": f"{sample}_{idx:04d}",
                "sample": sample,
                "runs": sorted(cur_runs),
                "files": list(cur_files),
                "n_files": len(cur_files),
                "est_gb": round(cur_bytes / (1024**3), 3),
            }
        )
    return jobs


def build_cosmic_pilot_jobs() -> list[dict[str, Any]]:
    files = [
        p for p in sorted(glob.glob(COSMIC_PHYS_GLOB))
        if os.path.isfile(p) and p.endswith("-PHYS.root")
    ]
    if not files:
        return []
    est_bytes = sum(os.path.getsize(p) for p in files)
    runs = sorted({int(Path(p).parent.name) for p in files if Path(p).parent.name.isdigit()})
    return [
        {
            "job_id": "cosmic_0000",
            "sample": "cosmic",
            "runs": runs,
            "files": [to_xrootd_url(p) for p in files],
            "n_files": len(files),
            "est_gb": round(est_bytes / (1024**3), 4),
        }
    ]


def write_worker_bundle(
    stage_dir: Path,
    build_dir: Path,
    calib_dir: Path,
    manifest_path: Path,
    grl_config: Path,
    jobs: list[dict[str, Any]],
) -> Path:
    bin_path = build_dir / "s223_tier2_phys_pilot"
    if not bin_path.is_file():
        raise FileNotFoundError(f"Missing s223_tier2_phys_pilot binary: {bin_path}")
    bundle_path = stage_dir / "bundle.tar.gz"

    with tarfile.open(bundle_path, "w:gz") as tar:
        tar.add(bin_path, arcname="s223_tier2_phys_pilot")
        if calib_dir.is_dir():
            for fp in sorted(calib_dir.glob("*.json")):
                tar.add(fp, arcname=f"timing_calib/{fp.name}")
        if manifest_path.is_file():
            tar.add(manifest_path, arcname="run3_timing_manifest.json")
        if grl_config.is_file():
            tar.add(grl_config, arcname="grl_config_run3_full.yaml")

        lists_dir = stage_dir / "job_lists"
        shutil.rmtree(lists_dir, ignore_errors=True)
        lists_dir.mkdir(parents=True, exist_ok=True)
        for j in jobs:
            (lists_dir / f"{j['job_id']}.files.txt").write_text("\n".join(j["files"]) + "\n")
        tar.add(lists_dir, arcname="job_lists")
    return bundle_path


def write_runner_script(
    stage_dir: Path,
    sample: str,
    eos_tmp_root: Path,
) -> Path:
    tmp_url_base = to_xrootd_url(str(eos_tmp_root)).rstrip("/")
    script = f"""#!/usr/bin/env bash
set -eo pipefail
job_id="$1"

scratch=$(mktemp -d "${{_CONDOR_SCRATCH_DIR:-/tmp}}/s223_t2_{sample}.XXXXXX")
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
export XrdSecPROTOCOL=krb5,unix
# Prevent upstream XRootD 5.9.1 multi-poller ForceDisconnect AB-BA deadlock;
# leave XRD_READAHEAD explicitly unset!
export XRD_PARALLELEVTLOOP=1
export XRD_SUBSTREAMSPERCHANNEL=1
export XRD_STREAMTIMEOUT=600
unset XRD_READAHEAD

mkdir -p "out_${{job_id}}"
out_root="out_${{job_id}}/${{job_id}}.root"
out_json="out_${{job_id}}/${{job_id}}_summary.json"

/usr/bin/time -v ./s223_tier2_phys_pilot \\
    --sample "{sample}" \\
    --input-list "job_lists/${{job_id}}.files.txt" \\
    --timing-calib timing_calib \\
    --manifest run3_timing_manifest.json \\
    --grl-config grl_config_run3_full.yaml \\
    --output "$out_root" \\
    --summary-json "$out_json"

# Atomic stage-out: ROOT first, summary JSON second as completion marker
xrdcp --retry 3 --silent --force --posc "$out_root" "{tmp_url_base}/{sample}/${{job_id}}.root"
xrdcp --retry 3 --silent --force --posc "$out_json" "{tmp_url_base}/summaries/{sample}/${{job_id}}_summary.json"
"""
    runner = stage_dir / "run_tier2_pilot.sh"
    runner.write_text(script)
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
    lines = [f"{j['job_id']}" for j in jobs]
    args_file.write_text("\n".join(lines) + ("\n" if lines else ""))

    sub_text = f"""universe = vanilla
initialdir = {stage_dir}
executable = /bin/bash
transfer_executable = False
arguments = run_tier2_pilot.sh $(job_id)
should_transfer_files = YES
when_to_transfer_output = ON_EXIT
transfer_input_files = {stage_dir / "run_tier2_pilot.sh"},{stage_dir / "bundle.tar.gz"}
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
queue job_id from jobs.args
"""
    sub_path = stage_dir / "condor.sub"
    sub_path.write_text(sub_text)
    return sub_path


def check_completed_jobs(
    eos_tmp_root: Path,
    sample: str,
    jobs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    done: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    leaked_errors: list[str] = []
    for j in jobs:
        jid = j["job_id"]
        sp = eos_tmp_root / "summaries" / sample / f"{jid}_summary.json"
        rp = eos_tmp_root / sample / f"{jid}.root"
        if sp.is_file() and sp.stat().st_size > 20 and rp.is_file() and rp.stat().st_size > 200:
            try:
                sj = json.loads(sp.read_text())
                leaked = int(sj.get("blinding_leaked_data", 1))
                kin_sr_saved = int(sj.get("n_kin_sr_data_saved", 0))
                if leaked != 0 or (sample == "data" and kin_sr_saved != 0):
                    leaked_errors.append(
                        f"{jid}: blinding_leaked_data={leaked}, n_kin_sr_data_saved={kin_sr_saved}"
                    )
                    pending.append(j)
                    continue
                done.append(j)
                continue
            except Exception:
                pass
        pending.append(j)
    return done, pending, leaked_errors


def merge_tier2_outputs(
    eos_tmp_root: Path,
    cache_dir: Path,
    samples_jobs: dict[str, list[dict[str, Any]]],
    requested_sample: str,
) -> None:
    all_shard_roots: list[str] = []
    per_sample_stats: dict[str, Any] = {}
    total_leaked = 0
    total_kin_sr_data_saved = 0

    for samp, jobs in samples_jobs.items():
        if not jobs:
            continue
        done, pending, leaked_errors = check_completed_jobs(eos_tmp_root, samp, jobs)
        if leaked_errors:
            raise RuntimeError(
                f"CRITICAL BLINDING AUDIT FAILURE in Tier-2 {samp}: " + "; ".join(leaked_errors)
            )
        if pending:
            raise RuntimeError(
                f"Cannot merge Tier-2 {samp}: {len(pending)}/{len(jobs)} jobs incomplete "
                f"(first missing: {pending[0]['job_id']})"
            )

        s_agg: dict[str, int] = {
            "n_shards": len(done),
            "n_entries_read": 0,
            "n_long_trk_pass": 0,
            "n_blinded_skipped": 0,
            "n_kin_sr_data_skipped": 0,
            "n_kin_sr_data_saved": 0,
            "blinding_leaked_data": 0,
            "n_tier2_saved": 0,
            "n_mc_sr_saved": 0,
            "n_cr_geom_saved": 0,
            "n_cr_lowpz_saved": 0,
            "n_cr_edge_saved": 0,
            "n_noncoll_saved": 0,
            "n_finite_inputBitsNext": 0,
            "n_finite_calo": 0,
            "n_finite_nClusters0": 0,
            "n_finite_vertex": 0,
            "n_finite_sp_rms_x": 0,
        }
        for j in done:
            jid = j["job_id"]
            all_shard_roots.append(str(eos_tmp_root / samp / f"{jid}.root"))
            sj = json.loads((eos_tmp_root / "summaries" / samp / f"{jid}_summary.json").read_text())
            if int(sj.get("blinding_leaked_data", 1)) != 0:
                raise RuntimeError(f"CRITICAL BLINDING VIOLATION in {samp}/{jid}!")
            if samp == "data" and int(sj.get("n_kin_sr_data_saved", 0)) != 0:
                raise RuntimeError(f"CRITICAL BLINDING VIOLATION: n_kin_sr_data_saved!=0 in {samp}/{jid}!")
            for k in list(s_agg.keys()):
                if k == "n_shards":
                    continue
                s_agg[k] += int(sj.get(k, 0))
        total_leaked += s_agg["blinding_leaked_data"]
        total_kin_sr_data_saved += s_agg["n_kin_sr_data_saved"]
        per_sample_stats[samp] = s_agg

    if not all_shard_roots:
        raise RuntimeError("No Tier-2 shards found to merge.")

    cache_dir.mkdir(parents=True, exist_ok=True)
    # Reserve s223_tier2_phys_pilot.root for combined --sample all merges; isolate single-sample merges!
    out_stem = (
        "s223_tier2_phys_pilot"
        if requested_sample == "all"
        else f"s223_tier2_phys_pilot_{requested_sample}"
    )
    out_root = cache_dir / f"{out_stem}.root"
    tmp_merged = cache_dir / f".tmp_{out_stem}.root"

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["XRD_PARALLELEVTLOOP"] = "1"
    env["XRD_SUBSTREAMSPERCHANNEL"] = "1"
    env["XRD_STREAMTIMEOUT"] = "600"
    env.pop("XRD_READAHEAD", None)

    if len(all_shard_roots) == 1:
        shutil.copy2(all_shard_roots[0], tmp_merged)
    else:
        hadd_bin = shutil.which("hadd")
        if not hadd_bin:
            raise RuntimeError(
                "Missing 'hadd' in PATH; source LCG_109 (or AnalysisZipFramework/setup.sh) before --merge."
            )
        # Single-core hadd with ZSTD-3 (-f503) matching Stage 223 compression
        cmd = [hadd_bin, "-f503", str(tmp_merged)] + all_shard_roots
        print(f"[merge:tier2] Merging {len(all_shard_roots)} shards -> {out_root}")
        subprocess.run(cmd, env=env, check=True)
    os.replace(tmp_merged, out_root)

    summary = {
        "tool": "s223_tier2_phys_pilot_merged",
        "requested_sample": requested_sample,
        "merged_root": str(out_root),
        "merged_size_mb": round(out_root.stat().st_size / (1024**2), 2),
        "n_total_shards": len(all_shard_roots),
        "blinding_leaked_data": total_leaked,
        "n_kin_sr_data_saved": total_kin_sr_data_saved,
        "samples": per_sample_stats,
    }
    out_json = cache_dir / f"{out_stem}_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"[merge:tier2] OK: {out_root} ({summary['merged_size_mb']} MB, "
        f"{summary['n_total_shards']} shards), "
        f"n_kin_sr_data_saved={total_kin_sr_data_saved}, "
        f"blinding_leaked_data={total_leaked}"
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="HTCondor submitter & merger for Stage 223 Tier-2 full-PHYS pilot"
    )
    ap.add_argument(
        "--sample",
        choices=["data", "fluka", "genie", "cosmic", "all"],
        default="all",
    )
    ap.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    ap.add_argument("--calib-dir", type=Path, default=DEFAULT_CALIB_DIR)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--grl-config", type=Path, default=DEFAULT_GRL_CONFIG)
    ap.add_argument("--condor-dir", type=Path, default=DEFAULT_CONDOR_DIR)
    ap.add_argument("--eos-subdir", default=DEFAULT_EOS_SUBDIR)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--data-pilot-runs", default="", help="Override 20 canonical Data pilot runs")
    ap.add_argument("--genie-pilot-runs", default="", help="Override 12 canonical GENIE pilot runs")
    ap.add_argument("--target-gb-data", type=float, default=25.0)
    ap.add_argument("--target-fluka-jobs", type=int, default=20)
    ap.add_argument("--target-genie-jobs", type=int, default=12)
    ap.add_argument("--memory-mb", type=int, default=2500)
    ap.add_argument("--disk-mb", type=int, default=2000)
    ap.add_argument("--flavour", default="microcentury")
    ap.add_argument("--schedd", default="auto")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--status-only", action="store_true")
    ap.add_argument("--rebuild-plan", action="store_true")
    ap.add_argument("--merge", action="store_true", help="Verify all shards & hadd into --cache-dir")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    samples = ["genie", "fluka", "cosmic", "data"] if args.sample == "all" else [args.sample]
    eos_tmp_root = REPO_DIR / args.eos_subdir.strip().strip("/")

    data_runs = parse_pilot_runs(args.data_pilot_runs) if args.data_pilot_runs else set(CANONICAL_DATA_PILOT_RUNS)
    genie_runs = parse_pilot_runs(args.genie_pilot_runs) if args.genie_pilot_runs else set(CANONICAL_GENIE_PILOT_RUNS)

    schedd = (
        None
        if (args.dry_run or args.status_only or args.merge)
        else pick_best_schedd(args.schedd)
    )

    samples_jobs: dict[str, list[dict[str, Any]]] = {}

    for samp in samples:
        stage_dir = resolve_condor_dir(args.condor_dir) / samp
        stage_dir.mkdir(parents=True, exist_ok=True)
        plan_file = stage_dir / "jobs_plan.json"
        meta_file = stage_dir / "jobs_plan.meta.json"
        expected_meta: dict[str, Any] = {
            "sample": samp,
            "manifest": str(args.manifest.resolve()),
        }
        if samp == "data":
            expected_meta["pilot_runs"] = sorted(data_runs)
            expected_meta["target_gb_data"] = float(args.target_gb_data)
        elif samp == "genie":
            expected_meta["pilot_runs"] = sorted(genie_runs)
            expected_meta["target_genie_jobs"] = int(args.target_genie_jobs)
        elif samp == "fluka":
            expected_meta["target_fluka_jobs"] = int(args.target_fluka_jobs)

        reuse_ok = False
        if plan_file.is_file() and meta_file.is_file() and not args.rebuild_plan:
            try:
                if json.loads(meta_file.read_text()) == expected_meta:
                    reuse_ok = True
            except Exception:
                reuse_ok = False

        if reuse_ok:
            jobs = json.loads(plan_file.read_text())
        else:
            if samp == "data":
                jobs = build_data_pilot_jobs(args.manifest, data_runs, args.target_gb_data)
            elif samp == "genie":
                jobs = build_genie_pilot_jobs(args.manifest, genie_runs, args.target_genie_jobs)
            elif samp == "fluka":
                jobs = build_fluka_pilot_jobs(args.manifest, args.target_fluka_jobs)
            elif samp == "cosmic":
                jobs = build_cosmic_pilot_jobs()
            else:
                jobs = []
            plan_file.write_text(json.dumps(jobs, indent=2) + "\n")
            meta_file.write_text(json.dumps(expected_meta, indent=2) + "\n")

        samples_jobs[samp] = jobs
        if args.merge:
            continue

        done, pending, leaked_errors = check_completed_jobs(eos_tmp_root, samp, jobs)
        total_gb = sum(float(j.get("est_gb", 0.0)) for j in jobs)
        print(
            f"[s223-tier2:{samp}] total={len(jobs)} jobs (~{total_gb:.1f} GiB), "
            f"done={len(done)}, pending={len(pending)}"
        )
        if leaked_errors:
            print(f"[s223-tier2:{samp}] CRITICAL BLINDING ERRORS: {leaked_errors}", file=sys.stderr)
            return 2

        if args.status_only or not pending:
            continue

        write_runner_script(stage_dir, samp, eos_tmp_root)
        sub_path = write_condor_submit(stage_dir, pending, args.memory_mb, args.disk_mb, args.flavour)
        if args.dry_run:
            print(f"[dry-run] Prepared {sub_path} ({len(pending)} pending jobs -> {eos_tmp_root})")
            continue

        (eos_tmp_root / samp).mkdir(parents=True, exist_ok=True)
        (eos_tmp_root / "summaries" / samp).mkdir(parents=True, exist_ok=True)
        # Always pack FULL jobs list into bundle.tar.gz so any prior-wave/retrying jobs retain their file lists!
        write_worker_bundle(
            stage_dir, args.build_dir, args.calib_dir, args.manifest, args.grl_config, jobs
        )

        cmd = build_condor_submit_cmd(sub_path, schedd)
        env = build_condor_submit_env(schedd)
        print(f"[submit] {' '.join(cmd)}")
        subprocess.run(cmd, cwd=stage_dir, env=env, check=True)
        print(format_condor_q_hint(schedd))

    if args.merge:
        merge_tier2_outputs(eos_tmp_root, args.cache_dir, samples_jobs, args.sample)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
