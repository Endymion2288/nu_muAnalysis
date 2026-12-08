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
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from condor_schedd_utils import (  # noqa: E402
    DEFAULT_CONDOR_ROOT,
    LCG_CPU_VIEW_SETUP,
    LCG_GPU_SETUP,
    build_condor_submit_cmd,
    build_condor_submit_env,
    format_condor_q_hint,
    merge_requirements,
    pick_best_schedd,
    resolve_condor_dir,
)

REPO_DIR = Path("/eos/home-x/xcheng/FASER/nu_muAnalysis")
DEFAULT_CONDOR_BASE = DEFAULT_CONDOR_ROOT / "stage220_timing_quirk_upgrade" / "postproc"
EOS_HOME_XRD_PREFIX = "root://eoshome-x.cern.ch//eos/user/x/xcheng/FASER/nu_muAnalysis"
STAGE220_SCRIPTS = (
    "timing_bkg_likelihood_fast.py",
    "timing_bkg_likelihood_gpu.py",
    "test_timing_bkg_likelihood_gpu.py",
    "audit_dctr_timing_closure_gpu.py",
    "condor_schedd_utils.py",
)
NATIVE_SO_LIBS = (
    "libtiming_bkg_likelihood.so",
    "libtiming_calib_fit.so",
)
NATIVE_JIT_SOURCES = (
    "AnalysisZipFramework/include/TimingBkgLikelihoodCore.hpp",
    "AnalysisZipFramework/source/timing_bkg_likelihood_native.cxx",
    "AnalysisZipFramework/source/timing_calib_fit_native.cxx",
)


def _format_gpu_capability(cap: float) -> str:
    if round(cap, 1) == cap:
        return f"{cap:.1f}"
    return f"{cap:g}"


def _resolve_build_dirs(build_dir: str = "") -> list[Path]:
    dirs: list[Path] = []
    if build_dir.strip():
        p = Path(build_dir.strip()).expanduser()
        if not p.is_absolute():
            p = REPO_DIR / p
        dirs.append(p)
    for cand in ("build_stage222", "build", "build_stage220"):
        cp = REPO_DIR / cand
        if cp not in dirs:
            dirs.append(cp)
    return dirs


def _build_bundle(
    stage_dir: Path,
    out_base: Path,
    extra_inputs: list[str] | None = None,
    build_dir: str = "",
) -> tuple[Path, list[str], list[str], list[str]]:
    bundle_path = stage_dir / "bundle.tar.gz"
    scripts_dir = REPO_DIR / "AnalysisZipFramework/scripts"
    manifest_path = REPO_DIR / "AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json"
    t5_summary_path = out_base / "t5/t5_summary.json"
    added_scripts: set[str] = set()
    bundled_stage220: list[str] = []
    bundled_native_libs: list[str] = []
    bundled_jit_sources: list[str] = []
    search_build_dirs = _resolve_build_dirs(build_dir)
    with tarfile.open(bundle_path, "w:gz") as tar:
        for pyf in sorted(scripts_dir.glob("*.py")):
            tar.add(pyf, arcname=f"AnalysisZipFramework/scripts/{pyf.name}")
            added_scripts.add(pyf.name)
        for s220_name in STAGE220_SCRIPTS:
            s220_path = scripts_dir / s220_name
            if s220_path.is_file():
                if s220_name not in added_scripts:
                    tar.add(s220_path, arcname=f"AnalysisZipFramework/scripts/{s220_name}")
                    added_scripts.add(s220_name)
                bundled_stage220.append(s220_name)
        for lib_name in NATIVE_SO_LIBS:
            for bdir in search_build_dirs:
                lib_path = bdir / lib_name
                if lib_path.is_file():
                    tar.add(lib_path, arcname=f"build/{lib_name}")
                    bundled_native_libs.append(f"{bdir.name}/{lib_name}")
                    break
        for rel_src in NATIVE_JIT_SOURCES:
            src_path = REPO_DIR / rel_src
            if src_path.is_file():
                tar.add(src_path, arcname=rel_src)
                bundled_jit_sources.append(src_path.name)
        tar.add(manifest_path, arcname="AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json")
        if t5_summary_path.exists():
            tar.add(t5_summary_path, arcname="input_t5_summary.json")
        seen_extra_names: set[str] = set()
        for extra in extra_inputs or []:
            ep = Path(extra).expanduser()
            if not ep.exists():
                raise FileNotFoundError(f"Missing --extra-input path: {ep}")
            if ep.name in seen_extra_names:
                raise ValueError(f"Duplicate --extra-input basename '{ep.name}' would overwrite in extra_inputs/")
            seen_extra_names.add(ep.name)
            tar.add(ep, arcname=f"extra_inputs/{ep.name}")
    return bundle_path, bundled_stage220, bundled_native_libs, bundled_jit_sources


def _stage_commands(
    stage: str,
    stage_label: str,
    eos_tmp_subdir: str,
    out_base: Path,
    cpus: int,
    ul90_budget: float,
    custom_cmd: str = "",
    t3_allow_missing_hits_runs: bool = False,
    holdout_fraction: float = 0.25,
    holdout_seed: int = 20261120,
    t1_input_merged: str = "",
    t1_ref_offsets: str = "",
    t1_pass1_tsv: str = "",
) -> str:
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
    if stage == "custom":
        cmds.append(
            f"""mkdir -p "out/{stage_label}"
(
{custom_cmd}
)
sync_stage_to_eos "{stage_label}" """.rstrip()
        )
        return "\n\n".join(cmds)
    if stage == "t1_pass2_fit":
        input_arg = (
            f'  --input-merged "{t1_input_merged.strip()}" \\'
            if t1_input_merged.strip()
            else f'  --input-dir "{eos_tmp_root}/t1/pass2" \\'
        )
        ref_expr = (
            f'REF_OFFSETS="{t1_ref_offsets.strip()}"'
            if t1_ref_offsets.strip()
            else (
                f'if [[ -f extra_inputs/ref_offsets_run3.json ]]; then\n'
                f'  REF_OFFSETS="extra_inputs/ref_offsets_run3.json"\n'
                f'elif [[ -f "{out_base_str}/t1_pass1_fit/ref_offsets_run3.json" ]]; then\n'
                f'  REF_OFFSETS="{out_base_str}/t1_pass1_fit/ref_offsets_run3.json"\n'
                f'else\n'
                f'  REF_OFFSETS="{REPO_DIR}/AnalysisZipFramework/config/timing_calib/ref_offsets_run3.json"\n'
                f'fi'
            )
        )
        p1_expr = (
            f'PASS1_TSV="{t1_pass1_tsv.strip()}"'
            if t1_pass1_tsv.strip()
            else (
                f'if [[ -f extra_inputs/pass1_run_offsets_summary.tsv ]]; then\n'
                f'  PASS1_TSV="extra_inputs/pass1_run_offsets_summary.tsv"\n'
                f'elif [[ -f "{out_base_str}/t1_pass1_fit/pass1_run_offsets_summary.tsv" ]]; then\n'
                f'  PASS1_TSV="{out_base_str}/t1_pass1_fit/pass1_run_offsets_summary.tsv"\n'
                f'else\n'
                f'  PASS1_TSV="{REPO_DIR}/workbook/stage212_timing_t1/pass1_run_offsets_summary.tsv"\n'
                f'fi'
            )
        )
        cmds.append(
            f"""mkdir -p out/t1_pass2_fit scratch_p2
{ref_expr}
{p1_expr}
# WP3 single-pass ingestion: fits full 100% tof_maps_run3.json AND 75/25 holdout tof_maps_run3_holdout75.json together!
python3 AnalysisZipFramework/scripts/calibrate_scint_timing.py fit-pass2 \\
{input_arg}
  --manifest "AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json" \\
  --ref-offsets "$REF_OFFSETS" \\
  --output "out/t1_pass2_fit/tof_maps_run3.json" \\
  --also-fit-holdout "{holdout_fraction}" \\
  --holdout-seed "{holdout_seed}" \\
  --holdout-output "out/t1_pass2_fit/tof_maps_run3_holdout75.json" \\
  --merged-calib-events "scratch_p2/merged_calib_events.root" \\
  --unwrap-tsv "out/t1_pass2_fit/pass2_unwrap_summary.tsv" \\
  --workers "{cpus}"
# WP3 zero-redundant-refit holdout closure audit (fail-closed verified against holdout_split metadata)
python3 AnalysisZipFramework/scripts/validate_timing_closure.py \\
  --merged-calib "scratch_p2/merged_calib_events.root" \\
  --ref-offsets "$REF_OFFSETS" \\
  --tof-maps "out/t1_pass2_fit/tof_maps_run3.json" \\
  --holdout-tof-maps "out/t1_pass2_fit/tof_maps_run3_holdout75.json" \\
  --manifest "AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json" \\
  --pass1-tsv "$PASS1_TSV" \\
  --unwrap-tsv "out/t1_pass2_fit/pass2_unwrap_summary.tsv" \\
  --out-dir "out/t1_pass2_fit/closure_holdout25" \\
  --holdout-fraction "{holdout_fraction}" \\
  --holdout-seed "{holdout_seed}" \\
  --workers "{cpus}"
rm -rf scratch_p2
sync_stage_to_eos t1_pass2_fit"""
        )
        return "\n\n".join(cmds)
    if stage in ("t3", "all"):
        t3_extra = " \\\n  --allow-missing-hits-runs" if t3_allow_missing_hits_runs else ""
        cmds.append(
            f"""mkdir -p out/t3
python3 AnalysisZipFramework/scripts/analyze_t3_backward_hadrons.py \\
  --eos-dir "{eos_tmp_root}/t3" \\
  --out-dir "out/t3" \\
  --workers "{cpus}"{t3_extra}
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


def _write_runner(
    stage_dir: Path,
    stage: str,
    stage_label: str,
    eos_tmp_subdir: str,
    out_base: Path,
    cpus: int,
    ul90_budget: float,
    gpus: int = 0,
    custom_cmd: str = "",
    t3_allow_missing_hits_runs: bool = False,
    holdout_fraction: float = 0.25,
    holdout_seed: int = 20261120,
    t1_input_merged: str = "",
    t1_ref_offsets: str = "",
    t1_pass1_tsv: str = "",
) -> Path:
    cmd_block = _stage_commands(
        stage=stage,
        stage_label=stage_label,
        eos_tmp_subdir=eos_tmp_subdir,
        out_base=out_base,
        cpus=cpus,
        ul90_budget=ul90_budget,
        custom_cmd=custom_cmd,
        t3_allow_missing_hits_runs=t3_allow_missing_hits_runs,
        holdout_fraction=holdout_fraction,
        holdout_seed=holdout_seed,
        t1_input_merged=t1_input_merged,
        t1_ref_offsets=t1_ref_offsets,
        t1_pass1_tsv=t1_pass1_tsv,
    )
    if "INNER_EOF" in cmd_block:
        raise ValueError("--custom-cmd must not contain the reserved token 'INNER_EOF'")

    if gpus > 0:
        env_setup = LCG_GPU_SETUP
        gpu_diag = """echo "[GPU] Host=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total,compute_cap,driver_version --format=csv,noheader || true
else
  echo "[GPU] WARNING: nvidia-smi not found in PATH" >&2
fi"""
    else:
        env_setup = LCG_CPU_VIEW_SETUP
        gpu_diag = ""

    gpu_diag_block = f"\n{gpu_diag}\n" if gpu_diag else "\n"
    native_jit_block = """# Ensure staged native .so libraries are fresh & loadable under active LCG ABI; scratch-JIT compile if missing/stale/ABI-mismatched
mkdir -p build
if [[ -f AnalysisZipFramework/source/timing_calib_fit_native.cxx ]]; then
  if [[ ! -f build/libtiming_calib_fit.so ]] \\
     || [[ AnalysisZipFramework/source/timing_calib_fit_native.cxx -nt build/libtiming_calib_fit.so ]] \\
     || ! python3 -c 'import ctypes; ctypes.CDLL("build/libtiming_calib_fit.so")' >/dev/null 2>&1; then
    g++ -O3 -DNDEBUG -std=c++17 -fPIC -shared -fopenmp -march=x86-64-v3 -fno-math-errno -fno-trapping-math \\
      AnalysisZipFramework/source/timing_calib_fit_native.cxx -o build/libtiming_calib_fit.so 2>/dev/null || \\
    g++ -O3 -DNDEBUG -std=c++17 -fPIC -shared -fopenmp -fno-math-errno -fno-trapping-math \\
      AnalysisZipFramework/source/timing_calib_fit_native.cxx -o build/libtiming_calib_fit.so || true
  fi
fi
if [[ -f build/libtiming_calib_fit.so ]] && python3 -c 'import ctypes; ctypes.CDLL("build/libtiming_calib_fit.so")' >/dev/null 2>&1; then
  export TIMING_CALIB_FIT_LIB="$scratch/build/libtiming_calib_fit.so"
fi
if [[ -f AnalysisZipFramework/source/timing_bkg_likelihood_native.cxx ]] && [[ -f AnalysisZipFramework/include/TimingBkgLikelihoodCore.hpp ]]; then
  if [[ ! -f build/libtiming_bkg_likelihood.so ]] \\
     || [[ AnalysisZipFramework/source/timing_bkg_likelihood_native.cxx -nt build/libtiming_bkg_likelihood.so ]] \\
     || [[ AnalysisZipFramework/include/TimingBkgLikelihoodCore.hpp -nt build/libtiming_bkg_likelihood.so ]] \\
     || ! python3 -c 'import ctypes; ctypes.CDLL("build/libtiming_bkg_likelihood.so")' >/dev/null 2>&1; then
    g++ -O3 -DNDEBUG -std=c++17 -fPIC -shared -fopenmp -march=x86-64-v3 -fno-math-errno -fno-trapping-math \\
      -IAnalysisZipFramework/include AnalysisZipFramework/source/timing_bkg_likelihood_native.cxx \\
      -o build/libtiming_bkg_likelihood.so 2>/dev/null || \\
    g++ -O3 -DNDEBUG -std=c++17 -fPIC -shared -fopenmp -fno-math-errno -fno-trapping-math \\
      -IAnalysisZipFramework/include AnalysisZipFramework/source/timing_bkg_likelihood_native.cxx \\
      -o build/libtiming_bkg_likelihood.so || true
  fi
fi
if [[ -f build/libtiming_bkg_likelihood.so ]] && python3 -c 'import ctypes; ctypes.CDLL("build/libtiming_bkg_likelihood.so")' >/dev/null 2>&1; then
  export TBL_NATIVE_LIB="$scratch/build/libtiming_bkg_likelihood.so"
fi
"""
    script = f"""#!/usr/bin/env bash
set -eo pipefail
top_dir="$(pwd)"
scratch=$(mktemp -d "${{_CONDOR_SCRATCH_DIR:-/tmp}}/postproc_{stage_label}.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
tar -xzf bundle.tar.gz -C "$scratch"
cd "$scratch"
mkdir -p out

set +u
source "{env_setup}"
set -u
export XrdSecPROTOCOL=krb5,unix
export XRD_PARALLELEVTLOOP=1
export XRD_SUBSTREAMSPERCHANNEL=1
export XRD_STREAMTIMEOUT=600
unset XRD_READAHEAD
export MPLBACKEND=Agg
export OMP_NUM_THREADS="{cpus}"
export NUMBA_NUM_THREADS=1
{native_jit_block}{gpu_diag_block}set +e
/usr/bin/time -v bash -eo pipefail <<'INNER_EOF'
{cmd_block}
INNER_EOF
rc=$?
set -e

rm -rf scratch_t6_shards scratch_p2
echo "{{\\"stage\\":\\"{stage_label}\\",\\"exit_code\\":$rc}}" > out/postproc_status.json
tar -czf "$top_dir/postproc_out.tar.gz" -C out .
echo "[DONE] stage={stage_label} rc=$rc -> $top_dir/postproc_out.tar.gz"
exit "$rc"
"""
    runner = stage_dir / f"run_postproc_{stage_label}.sh"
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
    parser = argparse.ArgumentParser(description="Submit Stage T1/T3-T6 / Stage 222 CPU or GPU Python post-processing to HTCondor")
    parser.add_argument("--stage", choices=["t1_pass2_fit", "t3", "t4", "t5", "t6", "t5_t6", "all", "custom"], required=True)
    parser.add_argument("--stage-name", default="", help="Optional stage/task label (defaults to --stage)")
    parser.add_argument(
        "--stage-dir",
        default="",
        help="Optional explicit Condor working directory (defaults to <condor-base>/<stage-name or stage>)",
    )
    parser.add_argument(
        "--build-dir",
        default="",
        help="Active CMake build directory containing libtiming_bkg_likelihood.so / libtiming_calib_fit.so (auto-discovers build_stage222, build).",
    )
    parser.add_argument("--eos-tmp-subdir", default="ntuples/timing_stage219_tmp")
    parser.add_argument("--out-base", default=str(REPO_DIR / "workbook/stage219_timing_audit_remediation"))
    parser.add_argument(
        "--condor-base",
        "--work-dir",
        "--condor-dir",
        dest="condor_base",
        default=str(DEFAULT_CONDOR_BASE),
        help="Base HTCondor directory under ~/condor/nu_muAnalysis/...",
    )
    parser.add_argument("--cpus", type=int, default=16)
    parser.add_argument("--gpus", type=int, default=0, help="Number of GPUs to request (0=CPU, >=1=CUDA LCG_109_cuda)")
    parser.add_argument(
        "--gpu-min-capability",
        type=float,
        default=7.5,
        help="Minimum CUDA compute capability when --gpus > 0 (default: 7.5; prevents PyTorch 2.10 sm_70 V100 crash)",
    )
    parser.add_argument(
        "--schedd",
        default="auto",
        help="HTCondor schedd routing: 'auto' (least-loaded healthy bigbird), '<hostname>', or 'default'",
    )
    parser.add_argument("--memory-mb", type=int, default=24000)
    parser.add_argument("--disk-mb", type=int, default=12000)
    parser.add_argument("--flavour", default="longlunch")
    parser.add_argument("--ul90-budget", type=float, default=0.50)
    parser.add_argument(
        "--holdout-fraction",
        type=float,
        default=0.25,
        help="Run-level holdout fraction for --stage t1_pass2_fit single-pass fit & closure validation (default: 0.25)",
    )
    parser.add_argument(
        "--holdout-seed",
        type=int,
        default=20261120,
        help="Deterministic holdout split seed for --stage t1_pass2_fit (default: 20261120)",
    )
    parser.add_argument(
        "--t1-input-merged",
        default="",
        help="Optional pre-merged calib_events ROOT file / Vault V2 path for --stage t1_pass2_fit (overrides --input-dir)",
    )
    parser.add_argument(
        "--t1-ref-offsets",
        default="",
        help="Optional explicit ref_offsets_run3.json path for --stage t1_pass2_fit",
    )
    parser.add_argument(
        "--t1-pass1-tsv",
        default="",
        help="Optional explicit pass1_run_offsets_summary.tsv path for --stage t1_pass2_fit",
    )
    parser.add_argument(
        "--t3-allow-missing-hits-runs",
        action="store_true",
        default=False,
        help="Forward --allow-missing-hits-runs to analyze_t3_backward_hadrons.py when --stage is t3 or all",
    )
    parser.add_argument(
        "--custom-cmd",
        default="",
        help="Shell command to run inside staged scratch dir when --stage custom",
    )
    parser.add_argument(
        "--extra-input",
        action="append",
        default=[],
        help="Optional extra local file or directory to stage into bundle.tar.gz under extra_inputs/",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--wait", action="store_true", help="Wait via condor_wait and unpack outputs into --out-base")
    parser.add_argument("--unpack-only", action="store_true", help="Unpack existing postproc_out.tar.gz into --out-base")
    args = parser.parse_args()

    if args.cpus <= 0:
        parser.error("--cpus must be > 0")
    if args.gpus < 0:
        parser.error("--gpus must be >= 0")
    if not math.isfinite(args.gpu_min_capability) or args.gpu_min_capability <= 0.0:
        parser.error("--gpu-min-capability must be a finite number > 0")
    if not (0.0 < args.holdout_fraction < 1.0):
        parser.error("--holdout-fraction must be strictly between 0 and 1")
    if args.stage == "custom" and not args.custom_cmd.strip():
        parser.error("--custom-cmd is required when --stage custom")
    if args.stage != "custom" and args.custom_cmd.strip():
        parser.error("--custom-cmd can only be used with --stage custom")

    stage_label = (args.stage_name or args.stage).strip()
    if stage_label in {".", ".."} or not re.fullmatch(r"[A-Za-z0-9._-]+", stage_label):
        parser.error(f"Invalid --stage-name '{stage_label}'; use only [A-Za-z0-9._-]+ (not '.' or '..')")

    if args.stage_dir.strip():
        stage_dir = resolve_condor_dir(args.stage_dir.strip())
    else:
        stage_dir = resolve_condor_dir(args.condor_base) / stage_label

    logs_dir = stage_dir / "logs"
    out_tar = stage_dir / "postproc_out.tar.gz"
    out_base = Path(args.out_base).expanduser()
    if args.unpack_only:
        unpack_outputs(out_tar, out_base)
        return

    stage_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    bundle_path, bundled_stage220, bundled_native_libs, bundled_jit_sources = _build_bundle(
        stage_dir, out_base, extra_inputs=args.extra_input, build_dir=args.build_dir,
    )
    runner_path = _write_runner(
        stage_dir=stage_dir,
        stage=args.stage,
        stage_label=stage_label,
        eos_tmp_subdir=args.eos_tmp_subdir,
        out_base=out_base,
        cpus=args.cpus,
        ul90_budget=args.ul90_budget,
        gpus=args.gpus,
        custom_cmd=args.custom_cmd,
        t3_allow_missing_hits_runs=args.t3_allow_missing_hits_runs,
        holdout_fraction=args.holdout_fraction,
        holdout_seed=args.holdout_seed,
        t1_input_merged=args.t1_input_merged,
        t1_ref_offsets=args.t1_ref_offsets,
        t1_pass1_tsv=args.t1_pass1_tsv,
    )

    log_path = logs_dir / f"condor_postproc_{stage_label}.log"

    base_req = '(OpSysAndVer =?= "AlmaLinux9")'
    gpu_req_clause = f"(TARGET.GPUs_Capability >= {_format_gpu_capability(args.gpu_min_capability)})" if args.gpus > 0 else None
    requirements_expr = merge_requirements(base_req, gpu_req_clause)
    gpu_lines = f"request_GPUs = {args.gpus}\n" if args.gpus > 0 else ""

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
requirements = {requirements_expr}
request_cpus = {args.cpus}
{gpu_lines}request_memory = {args.memory_mb}M
request_disk = {args.disk_mb}M
max_retries = 1
+JobFlavour = "{args.flavour}"
+NuMuStage = "timing-postproc-{stage_label}"
output = {logs_dir}/postproc_{stage_label}_$(ClusterId).out
error = {logs_dir}/postproc_{stage_label}_$(ClusterId).err
log = {log_path}
queue
"""
    sub_file = stage_dir / f"timing_postproc_{stage_label}.sub"
    sub_file.write_text(sub_text)

    chosen_schedd = pick_best_schedd(args.schedd)
    schedd_label = chosen_schedd if chosen_schedd else "default"
    print(
        f"[postproc] Bundle: {bundle_path} ({bundle_path.stat().st_size / 1024.0:.1f} KB, "
        f"stage220={bundled_stage220}, native_libs={bundled_native_libs}, jit_sources={bundled_jit_sources})"
    )
    print(f"[postproc] Submit file: {sub_file} (gpus={args.gpus}, cpus={args.cpus})")
    print(f"[postproc] Schedd: {schedd_label} (monitor: {format_condor_q_hint(chosen_schedd)})")

    if args.dry_run:
        print("[postproc] Dry-run only; not submitting.")
        return

    if log_path.exists():
        log_path.unlink()
    if out_tar.exists():
        out_tar.unlink()

    sub_env = build_condor_submit_env(chosen_schedd, timeout_sec=120)
    submit_cmd = build_condor_submit_cmd(sub_file, chosen_schedd)
    res = subprocess.run(submit_cmd, cwd=str(stage_dir), env=sub_env, capture_output=True, text=True)
    print(res.stdout.strip())
    if res.returncode != 0:
        print(res.stderr, file=sys.stderr)
        raise SystemExit(res.returncode)
    print(f"[postproc] Submitted to {schedd_label}. Query status with: {format_condor_q_hint(chosen_schedd)}")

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
