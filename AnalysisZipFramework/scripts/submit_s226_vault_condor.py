#!/usr/bin/env python3
"""
HTCondor job packager, submitter, --merge, and --cleanup-eos-tmp driver for
Stage 226 WP1 (`s226_vault_extractor`, Schema 22601).

Packing targets (Stage 226 Blueprint §1.3 & §2.1):
  - Data   : 10 Vault files/job (30 jobs x 1 CPU over 295 files)
  - FLUKA  : 10 Vault files/job ( 1 job  x 1 CPU over  10 files)
  - GENIE  :  5 Vault files/job ( 2 jobs x 1 CPU over  10 files)
  - Cosmic : 12 Vault files/job ( 1 job  x 1 CPU over  12 files)
  Total    : 34 jobs x 1 CPU (327 Vault files; ZERO raw EOS PHYS scans!)

Staging dir : ~/condor/nu_muAnalysis/stage226_study/vault_extract/<sample>/
EOS temp    : ntuples/stage226_vault_tmp/
Merged cache: --cache-dir (default /tmp/xcheng_s226_cache) ->
              s226_vault_tier1_{data,fluka,genie,cosmic}.root
Env A       : LCG_109 gcc15 (`LCG_CPU_VIEW_SETUP`)
Schedds     : `--schedd auto` hard-excluding `bigbird20.cern.ch` and `bigbird21.cern.ch`.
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

REPO_DIR = Path("/eos/home-x/xcheng/FASER/nu_muAnalysis")
DEFAULT_CONDOR_DIR = DEFAULT_CONDOR_ROOT / "stage226_study" / "vault_extract"
DEFAULT_VAULT_DIR = REPO_DIR / "ntuples" / "run3_physics_vault_v1"
DEFAULT_BUILD_DIR = REPO_DIR / "build_s226"
DEFAULT_CALIB_DIR = REPO_DIR / "AnalysisZipFramework" / "config" / "timing_calib"
DEFAULT_MANIFEST = DEFAULT_CALIB_DIR / "run3_timing_manifest.json"
DEFAULT_EOS_SUBDIR = "ntuples/stage226_vault_tmp"
DEFAULT_CACHE_DIR = Path("/tmp/xcheng_s226_cache")
EXPECTED_TOTAL_JOBS = 34

EXCLUDED_SCHEDDS: frozenset[str] = frozenset(
    {
        "bigbird20.cern.ch",
        "bigbird21.cern.ch",
    }
)

DEFAULT_FILES_PER_JOB: dict[str, int] = {
    "data": 10,
    "fluka": 10,
    "genie": 5,
    "cosmic": 12,
}


def _is_excluded_schedd(name: str) -> bool:
    n = (name or "").strip().lower()
    return (
        n in EXCLUDED_SCHEDDS
        or n in ("bigbird20", "bigbird21")
        or n.startswith("bigbird20.")
        or n.startswith("bigbird21.")
    )


def _assert_default_schedd_safe(timeout_sec: int = 10) -> None:
    """Verify the local default HTCondor schedd is NOT in EXCLUDED_SCHEDDS."""
    env_host = os.environ.get("_condor_SCHEDD_HOST", "").strip()
    if env_host and _is_excluded_schedd(env_host):
        raise RuntimeError(
            f"Refusing default schedd '{env_host}': Stage 226 hard-excludes {sorted(EXCLUDED_SCHEDDS)}!"
        )
    try:
        res = subprocess.run(
            ["condor_config_val", "SCHEDD_HOST"],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        host = (res.stdout or "").strip()
        if res.returncode == 0 and host and _is_excluded_schedd(host):
            raise RuntimeError(
                f"Refusing local default schedd '{host}': Stage 226 hard-excludes {sorted(EXCLUDED_SCHEDDS)}!"
            )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(
            f"Cannot verify local default schedd is not in {sorted(EXCLUDED_SCHEDDS)} ({exc}); "
            "pass an explicit healthy --schedd bigbirdXX.cern.ch."
        ) from exc


def pick_s226_schedd(
    requested: str = "auto",
    max_duty: float = 0.70,
    timeout_sec: int = 10,
) -> str | None:
    """Resolve a healthy HTCondor schedd while hard-excluding bigbird20/21."""
    req = (requested or "").strip()
    if not req or req.lower() == "default":
        _assert_default_schedd_safe(timeout_sec=timeout_sec)
        return None
    if req.lower() != "auto":
        if _is_excluded_schedd(req):
            raise ValueError(
                f"Refusing excluded schedd '{req}': Stage 226 hard-excludes {sorted(EXCLUDED_SCHEDDS)}!"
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
        raise RuntimeError(
            f"[submit_s226_vault_condor] condor_status query failed ({exc}); "
            f"refusing unverified default schedd (hard-excluding {sorted(EXCLUDED_SCHEDDS)}). "
            "Pass an explicit healthy --schedd."
        ) from exc

    if res.returncode != 0:
        err_msg = (res.stderr or "").strip().splitlines()
        detail = err_msg[0] if err_msg else f"rc={res.returncode}"
        raise RuntimeError(
            f"[submit_s226_vault_condor] condor_status returned {detail}; "
            f"refusing unverified default schedd (hard-excluding {sorted(EXCLUDED_SCHEDDS)}). "
            "Pass an explicit healthy --schedd."
        )

    healthy_candidates: list[tuple[float, float, str]] = []
    fallback_candidates: list[tuple[float, float, str]] = []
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
        if idle < 0.0 or running < 0.0 or duty < 0.0:
            continue
        score = idle + 0.25 * running
        if duty < max_duty:
            healthy_candidates.append((score, duty, name))
        else:
            fallback_candidates.append((score, duty, name))

    if healthy_candidates:
        healthy_candidates.sort()
        chosen = healthy_candidates[0][2]
    elif fallback_candidates:
        fallback_candidates.sort()
        chosen = fallback_candidates[0][2]
        print(
            f"[submit_s226_vault_condor] WARNING: no bigbird*.cern.ch schedd had duty < {max_duty:.2f}; "
            f"selecting lowest-load non-excluded schedd '{chosen}'.",
            file=sys.stderr,
        )
    else:
        raise RuntimeError(
            f"[submit_s226_vault_condor] No non-excluded bigbird*.cern.ch schedd available "
            f"(hard-excluding {sorted(EXCLUDED_SCHEDDS)})."
        )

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
    bin_path = build_dir / "s226_vault_extractor"
    if not bin_path.is_file():
        raise FileNotFoundError(f"Missing s226_vault_extractor binary: {bin_path}")
    bundle_path = stage_dir / "bundle.tar.gz"

    with tarfile.open(bundle_path, "w:gz") as tar:
        tar.add(bin_path, arcname="s226_vault_extractor")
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

scratch=$(mktemp -d "${{_CONDOR_SCRATCH_DIR:-/tmp}}/s226_vault_{sample}.XXXXXX")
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

/usr/bin/time -v ./s226_vault_extractor \\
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
            f"BLINDING VIOLATION in {sample}: " + "; ".join(leaked_errors)
        )
    if pending:
        raise RuntimeError(
            f"Cannot merge {sample}: {len(pending)}/{len(jobs)} jobs incomplete "
            f"(first missing: {pending[0]['job_id']})"
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    out_root = cache_dir / f"s226_vault_tier1_{sample}.root"
    shard_roots = [str(eos_tmp_root / sample / f"{j['job_id']}.root") for j in done]

    # Single-core hadd (NO -j > 1 per AGENTS.md local discipline!)
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    env["NUMBA_NUM_THREADS"] = "1"
    env["XrdSecPROTOCOL"] = "krb5,unix"
    env["XRD_PARALLELEVTLOOP"] = "1"
    env["XRD_SUBSTREAMSPERCHANNEL"] = "1"
    env["XRD_STREAMTIMEOUT"] = "600"
    env.pop("XRD_READAHEAD", None)

    tmp_merged = cache_dir / f".tmp_s226_vault_tier1_{sample}.root"
    if len(shard_roots) == 1:
        shutil.copy2(shard_roots[0], tmp_merged)
    else:
        hadd_bin = shutil.which("hadd")
        if not hadd_bin:
            raise RuntimeError(
                "Missing 'hadd' in PATH; source Env A (LCG_109 gcc15) before --merge."
            )
        # Single-core hadd with ZSTD-3 (-f503) matching Vault/Stage 226 compression
        cmd = [hadd_bin, "-f503", str(tmp_merged)] + shard_roots
        print(f"[merge:{sample}] Merging {len(shard_roots)}/{len(jobs)} shards -> {out_root}")
        subprocess.run(cmd, env=env, check=True)
    os.replace(tmp_merged, out_root)

    agg: dict[str, Any] = {
        "tool": "s226_vault_extractor_merged",
        "schema_version": 22601,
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
        "n_cr_lowpz_edge_saved",
        "n_cr_edge_saved",
        "n_cr_halo_vn_saved",
        "n_relaxed_sr_saved",
        "n_noncoll_saved",
        "n_tomo_prompt_filled",
        "n_tomo_tim_2d_filled",
        "n_tomo_vn_cart_filled",
        "n_tomo_p0013_v5_filled",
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
            raise RuntimeError(f"BLINDING VIOLATION in {sp}!")
        for k in sum_keys:
            agg[k] += int(sj.get(k, 0))

    if int(agg["blinding_leaked_data"]) != 0:
        raise RuntimeError(
            f"BLINDING VIOLATION: aggregate blinding_leaked_data={agg['blinding_leaked_data']}!"
        )

    out_json = cache_dir / f"s226_vault_tier1_{sample}_summary.json"
    tmp_json = cache_dir / f".tmp_s226_vault_tier1_{sample}_summary.json"
    tmp_json.write_text(json.dumps(agg, indent=2) + "\n")
    os.replace(tmp_json, out_json)
    print(
        f"[merge:{sample}] OK: {out_root} ({agg['merged_size_mb']} MB), "
        f"shards={agg['n_shards']}/{agg['n_shards_expected']}, "
        f"saved={agg['n_events_saved']}, tim2d={agg['n_tomo_tim_2d_filled']}, "
        f"vncart={agg['n_tomo_vn_cart_filled']}, p0013v5={agg['n_tomo_p0013_v5_filled']}, "
        f"blinded_skipped={agg['n_blinded_skipped']}, "
        f"blinding_leaked_data={agg['blinding_leaked_data']}"
    )
    return agg


def cleanup_eos_tmp(eos_tmp_root: Path, cache_dir: Path) -> None:
    """Safely delete ntuples/stage226_vault_tmp/ ONLY after verified 34/34 merge."""
    ntuples_root = (REPO_DIR / "ntuples").resolve()
    target = eos_tmp_root.resolve()
    if ntuples_root not in target.parents or "stage226" not in target.name or not target.name.endswith("_tmp"):
        raise RuntimeError(
            f"Refusing unsafe --cleanup-eos-tmp target '{target}' "
            f"(must be under {ntuples_root} with 'stage226*_tmp' naming)."
        )

    audit_path = cache_dir / "s226_vault_tier1_merge_audit.json"
    if not audit_path.is_file():
        raise RuntimeError(
            f"Refusing --cleanup-eos-tmp: missing verified merge audit '{audit_path}'! "
            "Run --merge --sample all first."
        )
    audit = json.loads(audit_path.read_text())
    n_merged = int(audit.get("n_shards_merged", -1))
    n_exp = int(audit.get("n_shards_expected", -1))
    leaked = int(audit.get("blinding_leaked_data", 1))
    if n_merged != EXPECTED_TOTAL_JOBS or n_exp != EXPECTED_TOTAL_JOBS or leaked != 0:
        raise RuntimeError(
            f"Refusing --cleanup-eos-tmp: merge audit not verified "
            f"(merged={n_merged}/{n_exp}, expected={EXPECTED_TOTAL_JOBS}, leaked={leaked})."
        )
    for samp in ("data", "fluka", "genie", "cosmic"):
        rp = cache_dir / f"s226_vault_tier1_{samp}.root"
        if not rp.is_file() or rp.stat().st_size < 1000:
            raise RuntimeError(
                f"Refusing --cleanup-eos-tmp: merged cache file missing or empty: {rp}"
            )

    if target.exists():
        shutil.rmtree(target)
        print(f"[cleanup-eos-tmp] Deleted temporary EOS shard directory: {target}")
    else:
        print(f"[cleanup-eos-tmp] Already clean (not found): {target}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="HTCondor 34-job submitter, --merge, & --cleanup-eos-tmp for Stage 226 Vault extractor"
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
    ap.add_argument("--merge", action="store_true", help="Verify all 34/34 shards & single-core hadd into --cache-dir")
    ap.add_argument(
        "--cleanup-eos-tmp",
        action="store_true",
        help="Delete ntuples/stage226_vault_tmp/ after verified 34/34 merge",
    )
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

    # Standalone --cleanup-eos-tmp (without --merge)
    if args.cleanup_eos_tmp and not args.merge:
        cleanup_eos_tmp(eos_tmp_root, args.cache_dir)
        return 0

    schedd = (
        None
        if (args.dry_run or args.status_only or args.merge)
        else pick_s226_schedd(args.schedd)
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
            f"[s226-vault:{samp}] total={len(jobs)} jobs (~{total_gb:.2f} GiB), "
            f"done={len(done)}, pending={len(pending)}"
        )
        if leaked_errors:
            print(f"[s226-vault:{samp}] BLINDING VIOLATION: {leaked_errors}", file=sys.stderr)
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
            raise RuntimeError(f"BLINDING VIOLATION: total_leaked={total_leaked}")
        if total_done_jobs != total_planned_jobs or total_planned_jobs != EXPECTED_TOTAL_JOBS:
            raise RuntimeError(
                f"Merge shard count mismatch: merged={total_done_jobs}/{total_planned_jobs} "
                f"(expected {EXPECTED_TOTAL_JOBS}/{EXPECTED_TOTAL_JOBS})"
            )
        audit = {
            "tool": "submit_s226_vault_condor_merge_audit",
            "schema_version": 22601,
            "n_shards_merged": total_done_jobs,
            "n_shards_expected": EXPECTED_TOTAL_JOBS,
            "blinding_leaked_data": total_leaked,
            "samples": merge_results,
        }
        audit_path = args.cache_dir / "s226_vault_tier1_merge_audit.json"
        tmp_audit = args.cache_dir / ".tmp_s226_vault_tier1_merge_audit.json"
        tmp_audit.write_text(json.dumps(audit, indent=2) + "\n")
        os.replace(tmp_audit, audit_path)
        print(
            f"[merge:all] VERIFIED {total_done_jobs}/{EXPECTED_TOTAL_JOBS} shards, "
            f"blinding_leaked_data={total_leaked}, audit={audit_path}"
        )
        if args.cleanup_eos_tmp:
            cleanup_eos_tmp(eos_tmp_root, args.cache_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
