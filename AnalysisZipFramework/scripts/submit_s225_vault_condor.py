#!/usr/bin/env python3
"""
HTCondor job packager, submitter, and --merge driver for Stage 225 WP1
(`s225_vault_fullgeom_extractor`): Full-Geometry Run3PhysicsVault extractor.

Packing targets (Stage 225 Blueprint §2.1C):
  - Data   : 10 Vault files/job (30 jobs x 1 CPU over 295 files)
  - FLUKA  : 10 Vault files/job ( 1 job  x 1 CPU over  10 files)
  - GENIE  :  5 Vault files/job ( 2 jobs x 1 CPU over  10 files)
  - Cosmic : 12 Vault files/job ( 1 job  x 1 CPU over  12 files)
  Total    : 34 jobs x 1 CPU (327 Vault files; ZERO raw EOS PHYS scans!)

Staging dir : ~/condor/nu_muAnalysis/stage225_study/vault_extract/<sample>/
EOS temp    : ntuples/stage225_vault_tmp/
Merged cache: --cache-dir (default /tmp/xcheng_s225_cache) ->
              s225_vault_tier1_{data,fluka,genie,cosmic}.root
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
    pick_best_schedd,
    resolve_condor_dir,
)

REPO_DIR = Path("/eos/home-x/xcheng/FASER/nu_muAnalysis")
DEFAULT_CONDOR_DIR = DEFAULT_CONDOR_ROOT / "stage225_study" / "vault_extract"
DEFAULT_VAULT_DIR = REPO_DIR / "ntuples" / "run3_physics_vault_v1"
DEFAULT_BUILD_DIR = REPO_DIR / "build_s225"
DEFAULT_CALIB_DIR = REPO_DIR / "AnalysisZipFramework" / "config" / "timing_calib"
DEFAULT_MANIFEST = DEFAULT_CALIB_DIR / "run3_timing_manifest.json"
DEFAULT_EOS_SUBDIR = "ntuples/stage225_vault_tmp"
DEFAULT_CACHE_DIR = Path("/tmp/xcheng_s225_cache")
EXPECTED_TOTAL_JOBS = 34

DEFAULT_FILES_PER_JOB: dict[str, int] = {
    "data": 10,
    "fluka": 10,
    "genie": 5,
    "cosmic": 12,
}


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


def build_vault_jobs(
    vault_dir: Path,
    sample: str,
    files_per_job: int,
) -> list[dict[str, Any]]:
    pat = str(vault_dir / sample / f"*vault_{sample}.root")
    matched = sorted(glob.glob(pat))
    jobs: list[dict[str, Any]] = []
    for idx, chunk in enumerate(chunk_list(matched, files_per_job)):
        est_bytes = sum(os.path.getsize(p) for p in chunk if os.path.isfile(p))
        jobs.append(
            {
                "job_id": f"{sample}_{idx:04d}",
                "sample": sample,
                "files": [to_xrootd_url(p) for p in chunk],
                "n_files": len(chunk),
                "est_gb": round(est_bytes / (1024**3), 4),
            }
        )
    return jobs


def write_worker_bundle(
    stage_dir: Path,
    build_dir: Path,
    calib_dir: Path,
    manifest_path: Path,
    jobs: list[dict[str, Any]],
) -> Path:
    bin_path = build_dir / "s225_vault_fullgeom_extractor"
    if not bin_path.is_file():
        raise FileNotFoundError(f"Missing s225_vault_fullgeom_extractor binary: {bin_path}")
    bundle_path = stage_dir / "bundle.tar.gz"

    with tarfile.open(bundle_path, "w:gz") as tar:
        tar.add(bin_path, arcname="s225_vault_fullgeom_extractor")
        if calib_dir.is_dir():
            for fp in sorted(calib_dir.glob("*.json")):
                tar.add(fp, arcname=f"timing_calib/{fp.name}")
        if manifest_path.is_file():
            tar.add(manifest_path, arcname="run3_timing_manifest.json")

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

scratch=$(mktemp -d "${{_CONDOR_SCRATCH_DIR:-/tmp}}/s225_vault_{sample}.XXXXXX")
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
# Prevent upstream XRootD 5.9.1 multi-poller ForceDisconnect AB-BA deadlock;
# leave XRD_READAHEAD explicitly unset!
export XRD_PARALLELEVTLOOP=1
export XRD_SUBSTREAMSPERCHANNEL=1
export XRD_STREAMTIMEOUT=600
unset XRD_READAHEAD

mkdir -p "out_${{job_id}}"
out_root="out_${{job_id}}/${{job_id}}.root"
out_json="out_${{job_id}}/${{job_id}}_summary.json"

/usr/bin/time -v ./s225_vault_fullgeom_extractor \\
    --sample "{sample}" \\
    --input-list "job_lists/${{job_id}}.files.txt" \\
    --timing-calib timing_calib \\
    --manifest run3_timing_manifest.json \\
    --output "$out_root" \\
    --summary-json "$out_json"

# Atomic stage-out: ROOT first, summary JSON second as completion marker
xrdcp --retry 3 --silent --force --posc "$out_root" "{tmp_url_base}/{sample}/${{job_id}}.root"
xrdcp --retry 3 --silent --force --posc "$out_json" "{tmp_url_base}/summaries/{sample}/${{job_id}}_summary.json"
"""
    runner = stage_dir / "run_vault_extract.sh"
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
arguments = run_vault_extract.sh $(job_id)
should_transfer_files = YES
when_to_transfer_output = ON_EXIT
transfer_input_files = {stage_dir / "run_vault_extract.sh"},{stage_dir / "bundle.tar.gz"}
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
                if leaked != 0:
                    leaked_errors.append(f"{jid}: blinding_leaked_data={leaked}")
                    pending.append(j)
                    continue
                done.append(j)
                continue
            except Exception:
                pass
        pending.append(j)
    return done, pending, leaked_errors


def merge_sample_outputs(
    eos_tmp_root: Path,
    cache_dir: Path,
    sample: str,
    jobs: list[dict[str, Any]],
) -> dict[str, Any]:
    if not jobs:
        raise RuntimeError(f"[merge:{sample}] Empty job plan — refusing to merge!")
    done, pending, leaked_errors = check_completed_jobs(eos_tmp_root, sample, jobs)
    if leaked_errors:
        raise RuntimeError(
            f"CRITICAL BLINDING AUDIT FAILURE in {sample}: " + "; ".join(leaked_errors)
        )
    if pending:
        raise RuntimeError(
            f"Cannot merge {sample}: {len(pending)}/{len(jobs)} jobs incomplete "
            f"(first missing: {pending[0]['job_id']})"
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    out_root = cache_dir / f"s225_vault_tier1_{sample}.root"
    shard_roots = [str(eos_tmp_root / sample / f"{j['job_id']}.root") for j in done]

    # Single-core hadd (NO -j > 1 per AGENTS.md local discipline!)
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    env["NUMBA_NUM_THREADS"] = "1"
    env["XRD_PARALLELEVTLOOP"] = "1"
    env["XRD_SUBSTREAMSPERCHANNEL"] = "1"
    env["XRD_STREAMTIMEOUT"] = "600"
    env.pop("XRD_READAHEAD", None)

    tmp_merged = cache_dir / f".tmp_s225_vault_tier1_{sample}.root"
    if len(shard_roots) == 1:
        shutil.copy2(shard_roots[0], tmp_merged)
    else:
        hadd_bin = shutil.which("hadd")
        if not hadd_bin:
            raise RuntimeError(
                "Missing 'hadd' in PATH; source LCG_109 (or LCG_109_cuda) before --merge."
            )
        # Single-core hadd with ZSTD-3 (-f503) matching Vault/Stage 225 compression
        cmd = [hadd_bin, "-f503", str(tmp_merged)] + shard_roots
        print(f"[merge:{sample}] Merging {len(shard_roots)}/{len(jobs)} shards -> {out_root}")
        subprocess.run(cmd, env=env, check=True)
    os.replace(tmp_merged, out_root)

    agg: dict[str, Any] = {
        "tool": "s225_vault_fullgeom_extractor_merged",
        "sample": sample,
        "n_shards": len(done),
        "n_shards_expected": len(jobs),
        "merged_root": str(out_root),
        "merged_size_mb": round(out_root.stat().st_size / (1024**2), 2),
        "blinding_leaked_data": 0,
    }
    sum_keys = [
        "n_input_files",
        "n_v1_rows_read",
        "n_v3_read",
        "n_v4_read",
        "n_v5_read",
        "n_v6_read",
        "n_v7_read",
        "n_v3_saved",
        "n_v4_saved",
        "n_v5_saved",
        "n_v6_saved",
        "n_v7_saved",
        "n_events_saved",
        "n_sr_zonea_saved",
        "n_cr_geom_saved",
        "n_cr_lowpz_saved",
        "n_cr_lowpz_outer_saved",
        "n_cr_edge_saved",
        "n_cr_halo_vn_saved",
        "n_relaxed_sr_saved",
        "n_noncoll_saved",
        "n_tomo_prompt_filled",
        "n_blinded_skipped",
        "blinding_leaked_data",
        "n_finite_dq_pileup_v20",
        "n_finite_t_tw0_no2d",
    ]
    for k in sum_keys:
        agg[k] = 0
    for j in done:
        sp = eos_tmp_root / "summaries" / sample / f"{j['job_id']}_summary.json"
        sj = json.loads(sp.read_text())
        if int(sj.get("blinding_leaked_data", 1)) != 0:
            raise RuntimeError(f"CRITICAL BLINDING VIOLATION in {sp}!")
        for k in sum_keys:
            agg[k] += int(sj.get(k, 0))

    if int(agg["blinding_leaked_data"]) != 0:
        raise RuntimeError(f"CRITICAL BLINDING VIOLATION: aggregate blinding_leaked_data={agg['blinding_leaked_data']}!")

    out_json = cache_dir / f"s225_vault_tier1_{sample}_summary.json"
    tmp_json = cache_dir / f".tmp_s225_vault_tier1_{sample}_summary.json"
    tmp_json.write_text(json.dumps(agg, indent=2) + "\n")
    os.replace(tmp_json, out_json)
    print(
        f"[merge:{sample}] OK: {out_root} ({agg['merged_size_mb']} MB), "
        f"shards={agg['n_shards']}/{agg['n_shards_expected']}, "
        f"saved={agg['n_events_saved']}, tomo_prompt={agg['n_tomo_prompt_filled']}, "
        f"blinded_skipped={agg['n_blinded_skipped']}, "
        f"blinding_leaked_data={agg['blinding_leaked_data']}"
    )
    return agg


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="HTCondor 34-job submitter & merger for Stage 225 Full-Geometry Vault extractor"
    )
    ap.add_argument(
        "--sample",
        choices=["data", "fluka", "genie", "cosmic", "all"],
        default="all",
    )
    ap.add_argument("--vault-dir", type=Path, default=DEFAULT_VAULT_DIR)
    ap.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    ap.add_argument("--calib-dir", type=Path, default=DEFAULT_CALIB_DIR)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--condor-dir", type=Path, default=DEFAULT_CONDOR_DIR)
    ap.add_argument("--eos-subdir", default=DEFAULT_EOS_SUBDIR)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--data-files-per-job", type=int, default=DEFAULT_FILES_PER_JOB["data"])
    ap.add_argument("--fluka-files-per-job", type=int, default=DEFAULT_FILES_PER_JOB["fluka"])
    ap.add_argument("--genie-files-per-job", type=int, default=DEFAULT_FILES_PER_JOB["genie"])
    ap.add_argument("--cosmic-files-per-job", type=int, default=DEFAULT_FILES_PER_JOB["cosmic"])
    ap.add_argument("--memory-mb", type=int, default=2500)
    ap.add_argument("--disk-mb", type=int, default=2000)
    ap.add_argument("--flavour", default="microcentury")
    ap.add_argument("--schedd", default="auto")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--status-only", action="store_true")
    ap.add_argument("--rebuild-plan", action="store_true")
    ap.add_argument("--merge", action="store_true", help="Verify all 34/34 shards & hadd into --cache-dir")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    samples = ["data", "fluka", "genie", "cosmic"] if args.sample == "all" else [args.sample]
    eos_tmp_root = REPO_DIR / args.eos_subdir.strip().strip("/")
    fpj_map = {
        "data": args.data_files_per_job,
        "fluka": args.fluka_files_per_job,
        "genie": args.genie_files_per_job,
        "cosmic": args.cosmic_files_per_job,
    }

    schedd = (
        None
        if (args.dry_run or args.status_only or args.merge)
        else pick_best_schedd(args.schedd)
    )

    merge_results: dict[str, dict[str, Any]] = {}
    total_planned_jobs = 0
    total_done_jobs = 0

    for samp in samples:
        stage_dir = resolve_condor_dir(args.condor_dir) / samp
        stage_dir.mkdir(parents=True, exist_ok=True)
        plan_file = stage_dir / "jobs_plan.json"
        meta_file = stage_dir / "jobs_plan.meta.json"
        expected_meta = {
            "sample": samp,
            "vault_dir": str(args.vault_dir.resolve()),
            "files_per_job": int(fpj_map[samp]),
        }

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
            jobs = build_vault_jobs(args.vault_dir, samp, fpj_map[samp])
            plan_file.write_text(json.dumps(jobs, indent=2) + "\n")
            meta_file.write_text(json.dumps(expected_meta, indent=2) + "\n")

        total_planned_jobs += len(jobs)

        if args.merge:
            agg = merge_sample_outputs(eos_tmp_root, args.cache_dir, samp, jobs)
            merge_results[samp] = agg
            total_done_jobs += int(agg["n_shards"])
            continue

        done, pending, leaked_errors = check_completed_jobs(eos_tmp_root, samp, jobs)
        total_done_jobs += len(done)
        total_gb = sum(float(j.get("est_gb", 0.0)) for j in jobs)
        print(
            f"[s225-vault:{samp}] total={len(jobs)} jobs (~{total_gb:.2f} GiB), "
            f"done={len(done)}, pending={len(pending)}"
        )
        if leaked_errors:
            print(f"[s225-vault:{samp}] CRITICAL BLINDING ERRORS: {leaked_errors}", file=sys.stderr)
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
        write_worker_bundle(stage_dir, args.build_dir, args.calib_dir, args.manifest, jobs)

        cmd = build_condor_submit_cmd(sub_path, schedd)
        env = build_condor_submit_env(schedd)
        print(f"[submit] {' '.join(cmd)}")
        subprocess.run(cmd, cwd=stage_dir, env=env, check=True)
        print(format_condor_q_hint(schedd))

    if args.merge and args.sample == "all":
        total_leaked = sum(int(v.get("blinding_leaked_data", 1)) for v in merge_results.values())
        if total_leaked != 0:
            raise RuntimeError(f"CRITICAL BLINDING VIOLATION: total_leaked={total_leaked}")
        if total_done_jobs != total_planned_jobs or total_planned_jobs != EXPECTED_TOTAL_JOBS:
            raise RuntimeError(
                f"Merge shard count mismatch: merged={total_done_jobs}/{total_planned_jobs} "
                f"(expected {EXPECTED_TOTAL_JOBS}/{EXPECTED_TOTAL_JOBS})"
            )
        audit = {
            "tool": "submit_s225_vault_condor_merge_audit",
            "n_shards_merged": total_done_jobs,
            "n_shards_expected": EXPECTED_TOTAL_JOBS,
            "blinding_leaked_data": total_leaked,
            "samples": merge_results,
        }
        audit_path = args.cache_dir / "s225_vault_tier1_merge_audit.json"
        tmp_audit = args.cache_dir / ".tmp_s225_vault_tier1_merge_audit.json"
        tmp_audit.write_text(json.dumps(audit, indent=2) + "\n")
        os.replace(tmp_audit, audit_path)
        print(
            f"[merge:all] VERIFIED {total_done_jobs}/{EXPECTED_TOTAL_JOBS} shards, "
            f"blinding_leaked_data={total_leaked}, audit={audit_path}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
