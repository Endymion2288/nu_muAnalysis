#!/usr/bin/env python3
"""
HTCondor batch submitter for multi-core Stage T3/T4/T5/T6 Python post-processing.

Avoids multi-core CPU burn on interactive lxplus nodes by executing
  - t3: analyze_t3_backward_hadrons.py
  - t4: estimate_timing_bkg_abcd.py
  - t5: optimize_freeze_t5.py
  - t6: analyze_timing_t6.py
  - t5_t6: optimize_freeze_t5.py followed by analyze_timing_t6.py
on HTCondor worker nodes and returning compact TSV/JSON/PNG/NPZ/UBJ outputs via
HTCondor file transfer (`postproc_out.tar.gz`) into `--out-base`.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

REPO_DIR = Path("/eos/home-x/xcheng/FASER/nu_muAnalysis")
DEFAULT_CONDOR_BASE = Path("/afs/cern.ch/user/x/xcheng/condor/nu_muAnalysis/stage219_timing_remediation/postproc")
EOS_HOME_XRD_PREFIX = "root://eoshome-x.cern.ch//eos/user/x/xcheng/FASER/nu_muAnalysis"


def _build_bundle(stage_dir: Path, out_base: Path) -> Path:
    bundle_path = stage_dir / "bundle.tar.gz"
    scripts_dir = REPO_DIR / "AnalysisZipFramework/scripts"
    manifest_path = REPO_DIR / "AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json"
    t5_summary_path = out_base / "t5/t5_summary.json"
    with tarfile.open(bundle_path, "w:gz") as tar:
        for pyf in sorted(scripts_dir.glob("*.py")):
            tar.add(pyf, arcname=f"AnalysisZipFramework/scripts/{pyf.name}")
        tar.add(manifest_path, arcname="AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json")
        if t5_summary_path.exists():
            tar.add(t5_summary_path, arcname="input_t5_summary.json")
    return bundle_path


def _stage_commands(stage: str, eos_tmp_subdir: str, out_base: Path, cpus: int, ul90_budget: float) -> str:
    eos_tmp_root = f"/eos/user/x/xcheng/FASER/nu_muAnalysis/{eos_tmp_subdir.strip('/')}"
    out_base_str = str(out_base)
    sync_fn = f"""sync_stage_to_eos() {{
  local st="$1"
  if [[ -d "{out_base_str}" || -w "$(dirname "{out_base_str}")" ]]; then
    mkdir -p "{out_base_str}/$st"
    cp -af "out/$st/." "{out_base_str}/$st/" || true
  fi
}}"""
    cmds: list[str] = [sync_fn]
    if stage in ("t3", "all"):
        cmds.append(
            f"""mkdir -p out/t3
python3 AnalysisZipFramework/scripts/analyze_t3_backward_hadrons.py \\
  --eos-dir "{eos_tmp_root}/t3" \\
  --out-dir "out/t3" \\
  --workers "{cpus}"
sync_stage_to_eos t3"""
        )
    if stage in ("t4", "all"):
        cmds.append(
            f"""mkdir -p out/t4
python3 AnalysisZipFramework/scripts/estimate_timing_bkg_abcd.py \\
  --eos-base "{eos_tmp_root}/t4" \\
  --out-dir "out/t4" \\
  --workers "{cpus}"
sync_stage_to_eos t4"""
        )
    if stage in ("t5", "t5_t6", "all"):
        cmds.append(
            f"""mkdir -p out/t5
if [[ ! -f ntuples/energy_ml_stage199/split.npz ]]; then
  if [[ -f /eos/home-x/xcheng/FASER/nu_muAnalysis/ntuples/energy_ml_stage199/split.npz ]]; then
    mkdir -p ntuples
    ln -sfn /eos/home-x/xcheng/FASER/nu_muAnalysis/ntuples/energy_ml_stage199 ntuples/energy_ml_stage199
  else
    mkdir -p ntuples/energy_ml_stage199
    xrdcp -s "{EOS_HOME_XRD_PREFIX}/ntuples/energy_ml_stage199/split.npz" ntuples/energy_ml_stage199/split.npz
    xrdcp -s "{EOS_HOME_XRD_PREFIX}/ntuples/energy_ml_stage199/input.npz" ntuples/energy_ml_stage199/input.npz
  fi
fi
python3 AnalysisZipFramework/scripts/optimize_freeze_t5.py \\
  --eos-base "{eos_tmp_root}/t5" \\
  --out-dir "out/t5" \\
  --ul90-budget "{ul90_budget}" \\
  --workers "{cpus}"
sync_stage_to_eos t5"""
        )
    if stage in ("t6", "t5_t6", "all"):
        if stage in ("t5_t6", "all"):
            t5_sum_expr = "out/t5/t5_summary.json"
        else:
            t5_sum_expr = f"$([[ -f input_t5_summary.json ]] && echo input_t5_summary.json || echo '{out_base_str}/t5/t5_summary.json')"
        cmds.append(
            f"""mkdir -p out/t6
T6_SHARD_DIR="{eos_tmp_root}/t6"
if [[ ! -d "$T6_SHARD_DIR/data" ]]; then
  mkdir -p scratch_t6_shards/{{data,fluka,genie}}
  for m in data fluka genie; do
    for fp in $(xrdfs eoshome-x.cern.ch ls "/eos/user/x/xcheng/FASER/nu_muAnalysis/{eos_tmp_subdir.strip('/')}/t6/$m" | grep '\\.root$' || true); do
      xrdcp -s "root://eoshome-x.cern.ch/$fp" "scratch_t6_shards/$m/"
    done
  done
  T6_SHARD_DIR="scratch_t6_shards"
fi
python3 AnalysisZipFramework/scripts/analyze_timing_t6.py \\
  --shard-dir "$T6_SHARD_DIR" \\
  --manifest "AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json" \\
  --t5-summary "{t5_sum_expr}" \\
  --out-dir "out/t6" \\
  --workers "{cpus}"
sync_stage_to_eos t6"""
        )
    return "\n\n".join(cmds)


def _write_runner(stage_dir: Path, stage: str, eos_tmp_subdir: str, out_base: Path, cpus: int, ul90_budget: float) -> Path:
    cmd_block = _stage_commands(stage, eos_tmp_subdir, out_base, cpus, ul90_budget)
    script = f"""#!/usr/bin/env bash
set -eo pipefail
top_dir="$(pwd)"
scratch=$(mktemp -d "${{_CONDOR_SCRATCH_DIR:-/tmp}}/postproc_{stage}.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
tar -xzf bundle.tar.gz -C "$scratch"
cd "$scratch"
mkdir -p out

set +u
source /cvmfs/sft.cern.ch/lcg/views/LCG_109/x86_64-el9-gcc15-opt/setup.sh
set -u
export XrdSecPROTOCOL=krb5,unix
export MPLBACKEND=Agg
export OMP_NUM_THREADS="{cpus}"

set +e
/usr/bin/time -v bash -eo pipefail <<'INNER_EOF'
{cmd_block}
INNER_EOF
rc=$?
set -e

rm -rf scratch_t6_shards
echo "{{\\"stage\\":\\"{stage}\\",\\"exit_code\\":$rc}}" > out/postproc_status.json
tar -czf "$top_dir/postproc_out.tar.gz" -C out .
echo "[DONE] stage={stage} rc=$rc -> $top_dir/postproc_out.tar.gz"
exit "$rc"
"""
    runner = stage_dir / f"run_postproc_{stage}.sh"
    runner.write_text(script)
    os.chmod(runner, 0o755)
    return runner


def unpack_outputs(tar_path: Path, out_base: Path) -> None:
    if not tar_path.exists():
        raise FileNotFoundError(f"Missing HTCondor output archive: {tar_path}")
    out_base.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(out_base)
    print(f"[postproc] Unpacked {tar_path} ({tar_path.stat().st_size / (1024*1024):.2f} MB) -> {out_base}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit Stage T3-T6 multi-core Python post-processing to HTCondor")
    parser.add_argument("--stage", choices=["t3", "t4", "t5", "t6", "t5_t6", "all"], required=True)
    parser.add_argument("--eos-tmp-subdir", default="ntuples/timing_stage219_tmp")
    parser.add_argument("--out-base", default=str(REPO_DIR / "workbook/stage219_timing_audit_remediation"))
    parser.add_argument("--condor-base", default=str(DEFAULT_CONDOR_BASE))
    parser.add_argument("--cpus", type=int, default=16)
    parser.add_argument("--memory-mb", type=int, default=24000)
    parser.add_argument("--disk-mb", type=int, default=12000)
    parser.add_argument("--flavour", default="longlunch")
    parser.add_argument("--ul90-budget", type=float, default=0.50)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--wait", action="store_true", help="Wait via condor_wait and unpack outputs into --out-base")
    parser.add_argument("--unpack-only", action="store_true", help="Unpack existing postproc_out.tar.gz into --out-base")
    args = parser.parse_args()

    stage_dir = Path(args.condor_base).expanduser() / args.stage
    logs_dir = stage_dir / "logs"
    out_tar = stage_dir / "postproc_out.tar.gz"
    out_base = Path(args.out_base)
    if args.unpack_only:
        unpack_outputs(out_tar, out_base)
        return

    stage_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = _build_bundle(stage_dir, out_base)
    runner_path = _write_runner(stage_dir, args.stage, args.eos_tmp_subdir, out_base, args.cpus, args.ul90_budget)

    log_path = logs_dir / f"condor_postproc_{args.stage}.log"
    if log_path.exists():
        log_path.unlink()
    if out_tar.exists():
        out_tar.unlink()

    sub_text = f"""universe = vanilla
initialdir = {stage_dir}
executable = /bin/bash
transfer_executable = False
arguments = {runner_path.name}
should_transfer_files = YES
when_to_transfer_output = ON_EXIT
transfer_input_files = {runner_path},{bundle_path}
transfer_output_files = postproc_out.tar.gz
MY.SendCredential = True
requirements = (OpSysAndVer =?= "AlmaLinux9")
request_cpus = {args.cpus}
request_memory = {args.memory_mb}M
request_disk = {args.disk_mb}M
max_retries = 1
+JobFlavour = "{args.flavour}"
+NuMuStage = "timing-postproc-{args.stage}"
output = {logs_dir}/postproc_{args.stage}_$(ClusterId).out
error = {logs_dir}/postproc_{args.stage}_$(ClusterId).err
log = {log_path}
queue
"""
    sub_file = stage_dir / f"timing_postproc_{args.stage}.sub"
    sub_file.write_text(sub_text)
    print(f"[postproc] Bundle: {bundle_path} ({bundle_path.stat().st_size / 1024.0:.1f} KB)")
    print(f"[postproc] Submit file: {sub_file}")

    if args.dry_run:
        print("[postproc] Dry-run only; not submitting.")
        return

    sub_env = dict(os.environ)
    sub_env["_condor_TOOL_TIMEOUT"] = "120"
    res = subprocess.run(["condor_submit", str(sub_file)], cwd=str(stage_dir), env=sub_env, capture_output=True, text=True)
    print(res.stdout.strip())
    if res.returncode != 0:
        print(res.stderr, file=sys.stderr)
        raise SystemExit(res.returncode)

    if args.wait:
        import json
        import time
        deadline = time.monotonic() + 7200.0
        while not (log_path.exists() and "000 (" in log_path.read_text(errors="replace")):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for submit event in {log_path}")
            time.sleep(0.5)
        while True:
            rem = max(1, int(min(60.0, deadline - time.monotonic())))
            cw = subprocess.run(["condor_wait", "-wait", str(rem), str(log_path)], capture_output=True, text=True)
            log_txt = log_path.read_text(errors="replace") if log_path.exists() else ""
            if "012 (" in log_txt or "Job was held" in log_txt:
                raise RuntimeError(f"HTCondor job HELD; inspect {log_path} and logs under {logs_dir}")
            if cw.returncode == 0 and ("005 (" in log_txt or "009 (" in log_txt):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for {log_path}")
        unpack_outputs(out_tar, out_base)
        status_file = out_base / "postproc_status.json"
        if status_file.exists():
            st = json.loads(status_file.read_text())
            if int(st.get("exit_code", 0)) != 0:
                raise RuntimeError(f"HTCondor postproc exited with rc={st.get('exit_code')}; check {logs_dir}")


if __name__ == "__main__":
    main()
