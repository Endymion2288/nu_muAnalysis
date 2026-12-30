#!/usr/bin/env python3
"""
s235_p4_postproc_condor.py — Stage 235 Pillar 4 Multi-CPU/GPU HTCondor Post-Processing Dispatcher.

Strictly complies with `AGENTS.md` and `arch_plan_stage235.md` (§2 [File 3.6], §4, §5.2 [E-T3]):
  - NEVER calls raw `condor_submit` directly!
  - Dispatches ALL 5 Pillar 4 post-processing sub-waves exclusively through
    `AnalysisZipFramework/scripts/submit_timing_postproc_condor.py --stage custom` with submit
    directories strictly under `~/condor/nu_muAnalysis/stage235_w4b_p4_postproc/` and
    `~/condor/nu_muAnalysis/stage235_w4c_p4_xsec/`.
  - Keeps `out/<stage_label>/` compact (< 5 MB JSONs / compact templates) by staging multi-GiB
    `.npz` files in `$TMPDIR` and copying them atomically directly to EOS (never blowing AFS
    `postproc_out.tar.gz` quota!).
  - Waves supported (`--wave`):
      1. `m8_full_13vaults`    : 3 concurrent 8-CPU jobs running `s235_m8_gsf_spa_engine --mode full`
                                 + `--export-ml-ctx --ml-export-rho-info` over all 13 vaults in
                                 `s235_13vault_manifest.json` + Pillar 3 `3B-TargetExit` & `3B-GenieCC`.
      2. `level_b_syst_shifts` : 8-CPU job running exact Level-B shifted systematic sweeps on
                                 `mc_nom10` (joined to S231 SoA Run-3 weights, `pass_3st_base`,
                                 `is_pb_sideband`, and `t3_los_meta`), assembling weighted 35b & 30b
                                 `s235_syst_templates.npz` and FAIL-CLOSED asserting
                                 `sum(y_nom) > 0` and `max|J_n / max(nu_0, 1.0)| < 1.0` on BOTH 35b & 30b!
      3. `ml_train_gpu`        : 1 T4 GPU job (`--gpus 1 --gpu-min-capability 7.5 --cpus 4`, default
                                 `workday` flavour) running `s235_ml_ift_hit_discriminator.py` with
                                 CR-only pre-filtered `data_2224` for `--coral-data-ctx`/`--cr-data-ctx`.
      4. `m9_hybrid_rescore`   : 2 concurrent 8-CPU jobs re-running `s235_m8_gsf_spa_engine` with
                                 strict-OOF verified `--ml-score-npz` + `--gamma` on all 13 vaults +
                                 `3B-GenieCC`, plus computing weighted `35/30__ML_Domain_Shift` and
                                 atomically merging it into `s235_syst_templates.npz`!
      5. `xsec_reintegration`  : 1 T4 GPU job (`--gpus 1 --gpu-min-capability 7.5 --cpus 4`) staging
                                 CSR-safe concatenated + `build_s233_splice_overlay` spliced overlays
                                 and running `s235_xsec_reintegration.py` (35b & 30b, 6 schemes,
                                 1000 KKT toys, 500-toy null-G4 test) + `s235_p4_plots.py`.
"""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
    "ROOT_MAX_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_env_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPTS_DIR.parent.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from condor_schedd_utils import DEFAULT_CONDOR_ROOT  # noqa: E402

# ---------------------------------------------------------------------------
# 1. Locked Stage 235 Pillar 4 Post-Processing Paths & Defaults
# ---------------------------------------------------------------------------

SUBMIT_TIMING_POSTPROC = SCRIPTS_DIR / "submit_timing_postproc_condor.py"
DEFAULT_ENGINE_BIN = REPO_DIR / "build_s235" / "s235_m8_gsf_spa_engine"
DEFAULT_MANIFEST_JSON = REPO_DIR / "ntuples" / "s235_rich_ift_vault_v1" / "s235_13vault_manifest.json"
DEFAULT_ALIGN_PARAMS_JSON = (
    REPO_DIR / "workbook" / "stage235_study" / "geom_align" / "s235_rigid5_align_params.json"
)
DEFAULT_GATE_P1_JSON = (
    REPO_DIR / "workbook" / "stage235_study" / "analysis" / "s235_gate_p1_decision.json"
)
DEFAULT_SOA_DIR = REPO_DIR / "ntuples" / "s231_soa_cache"
DEFAULT_CALIB_JSON = REPO_DIR / "workbook" / "stage231_study" / "calib_disc" / "calib_summary.json"
DEFAULT_OUT_STUDY = REPO_DIR / "workbook" / "stage235_study"
DEFAULT_CONDOR_W4B = DEFAULT_CONDOR_ROOT / "stage235_w4b_p4_postproc"
DEFAULT_CONDOR_W4C = DEFAULT_CONDOR_ROOT / "stage235_w4c_p4_xsec"

# Canonical Pillar 3B M8 NPZ filename stems matching Track 2 s235_p123_analysis.py:1126
P3_M8_STEM_MAP: dict[str, str] = {
    "p3_target_exit_nom0": "3B_TargetExit_Nom0",
    "p3_target_exit_coshift_m27": "3B_TargetExit_CoShiftM27",
    "p3_genie_cc_nom0": "3B_GenieCC_Nom0",
    "p3_genie_cc_coshift_m27": "3B_GenieCC_CoShiftM27",
}

# Balanced 3-chunk partition of the 13 production vaults + Pillar 3 validation vaults
M8_VAULT_CHUNKS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("chunk0_data_and_g4", ("data_2224", "data_2526_cr", "data_raw25_cr", "mc_mfis", "mc_calonu_nh")),
    ("chunk1_mc_heavy", ("mc_nom10", "mc_hs100", "mc_down", "mc_fluka")),
    ("chunk2_mc_alt_and_p3", (
        "mc_altg4", "mc_flux_chk", "mc_nh", "mc_muongun_slice",
        "p3_target_exit_nom0", "p3_target_exit_coshift_m27",
        "p3_genie_cc_nom0", "p3_genie_cc_coshift_m27",
    )),
)

M9_VAULT_CHUNKS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("chunk0_data_and_nom", ("data_2224", "data_2526_cr", "data_raw25_cr", "mc_nom10", "mc_hs100", "mc_fluka", "mc_mfis")),
    ("chunk1_mc_rest_p3", (
        "mc_down", "mc_altg4", "mc_flux_chk", "mc_nh", "mc_muongun_slice", "mc_calonu_nh",
        "p3_genie_cc_nom0", "p3_genie_cc_coshift_m27",
    )),
)

# Exact Level-B systematic variations on mc_nom10 (arch_plan §2 File 3.6)
LEVEL_B_SYST_SPECS: tuple[dict[str, Any], ...] = (
    {"name": "CleanAlign_S235_e0_up", "extra_flags": ["--align-mode-idx", "0", "--align-mode-sigma", "+1.0"]},
    {"name": "CleanAlign_S235_e0_dn", "extra_flags": ["--align-mode-idx", "0", "--align-mode-sigma", "-1.0"]},
    {"name": "CleanAlign_S235_e1_up", "extra_flags": ["--align-mode-idx", "1", "--align-mode-sigma", "+1.0"]},
    {"name": "CleanAlign_S235_e1_dn", "extra_flags": ["--align-mode-idx", "1", "--align-mode-sigma", "-1.0"]},
    {"name": "CleanAlign_S235_e2_up", "extra_flags": ["--align-mode-idx", "2", "--align-mode-sigma", "+1.0"]},
    {"name": "CleanAlign_S235_e2_dn", "extra_flags": ["--align-mode-idx", "2", "--align-mode-sigma", "-1.0"]},
    {"name": "CleanAlign_S235_e3_up", "extra_flags": ["--align-mode-idx", "3", "--align-mode-sigma", "+1.0"]},
    {"name": "CleanAlign_S235_e3_dn", "extra_flags": ["--align-mode-idx", "3", "--align-mode-sigma", "-1.0"]},
    {"name": "CleanAlign_S235_e4_up", "extra_flags": ["--align-mode-idx", "4", "--align-mode-sigma", "+1.0"]},
    {"name": "CleanAlign_S235_e4_dn", "extra_flags": ["--align-mode-idx", "4", "--align-mode-sigma", "-1.0"]},
    {"name": "CleanAlign_S235_e5_up", "extra_flags": ["--align-mode-idx", "5", "--align-mode-sigma", "+1.0"]},
    {"name": "CleanAlign_S235_e5_dn", "extra_flags": ["--align-mode-idx", "5", "--align-mode-sigma", "-1.0"]},
    {"name": "CleanAlign_24Mod_OOF", "extra_flags": ["--sigma-floor", "0.015"]},
    {"name": "Align_S123_RotY_up", "extra_flags": ["--align-delta", "0,0,0,0,0.00015,0"]},
    {"name": "Align_S123_RotY_dn", "extra_flags": ["--align-delta", "0,0,0,0,-0.00015,0"]},
    {"name": "IFT_LayerEff_DM_up", "extra_flags": ["--eff-shift", "+0.015"]},
    {"name": "IFT_LayerEff_DM_dn", "extra_flags": ["--eff-shift", "-0.015"]},
    {"name": "Pb_MS_Tail_up", "extra_flags": ["--pb-x0-scale", "1.05"]},
    {"name": "Pb_MS_Tail_dn", "extra_flags": ["--pb-x0-scale", "0.95"]},
    {"name": "GSF_Moliere_Shape", "extra_flags": ["--gsf-mode", "2comp"]},
    {"name": "GSF_Moliere_Shape_t6", "extra_flags": ["--gsf-mode", "student_t6"]},
    {"name": "DAF_Clutter_Sens_up", "extra_flags": ["--rho-scale", "1.25"]},
    {"name": "DAF_Clutter_Sens_dn", "extra_flags": ["--rho-scale", "0.80"]},
)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp_{path.name}.{os.getpid()}.s235.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _sanitize_extra_cli_args(raw: str) -> str:
    tokens = shlex.split(raw or "")
    return shlex.join(tokens) if tokens else ""


def _resolve_align_cov_key(
    gate_p1_json: Path,
    override_scheme: str,
    *,
    dry_run: bool = False,
) -> tuple[str, str, float]:
    """Fail-closed Gate-P1 resolver returning (winning_scheme, scoped_align_cov_key, apply_yets_sigma_mm)."""
    if override_scheme:
        scheme = override_scheme.strip().upper()
        if scheme not in ("B", "C", "D"):
            raise ValueError(f"--override-scheme must be B, C, or D (got {scheme!r})")
        yets_sigma = 0.75 if scheme == "B" else 0.0
    elif gate_p1_json.is_file():
        p1 = json.loads(gate_p1_json.read_text(encoding="utf-8"))
        if not isinstance(p1, dict):
            raise RuntimeError(f"FAIL-CLOSED GATE-P1: {gate_p1_json} is not a JSON object!")
        for ck in ("blinding_leaked_data_2526", "data_2526_sr_rows"):
            v = p1.get(ck)
            if isinstance(v, bool) or not isinstance(v, int) or v != 0:
                raise RuntimeError(f"FAIL-CLOSED GATE-P1 BLINDING: {ck}={v!r} != 0 in {gate_p1_json}")
        if not dry_run:
            if p1.get("gate_p1_passed") is not True:
                raise RuntimeError(
                    f"FAIL-CLOSED GATE-P1: gate_p1_passed={p1.get('gate_p1_passed')!r} != True in {gate_p1_json}"
                )
            if p1.get("all_5yr_measured") is not True:
                raise RuntimeError(
                    f"FAIL-CLOSED GATE-P1: all_5yr_measured={p1.get('all_5yr_measured')!r} != True in {gate_p1_json}"
                )
            gates = p1.get("gates")
            p10 = gates.get("P1_0_baseline_cure") if isinstance(gates, dict) else None
            if not (isinstance(p10, dict) and p10.get("pass") is True):
                raise RuntimeError(
                    f"FAIL-CLOSED GATE-P1: missing or failed gates.P1_0_baseline_cure={p10!r} in {gate_p1_json}!"
                )
        scheme = str(p1.get("winning_scheme", "")).strip().upper()
        if scheme not in ("B", "C", "D"):
            raise RuntimeError(f"FAIL-CLOSED GATE-P1: invalid winning_scheme={scheme!r} in {gate_p1_json}")
        raw_yets = p1.get("apply_yets_sigma_mm")
        if raw_yets is None:
            yets_sigma = 0.75 if scheme == "B" else 0.0
        else:
            if isinstance(raw_yets, bool) or not isinstance(raw_yets, (int, float)) or not math.isfinite(float(raw_yets)):
                raise RuntimeError(f"FAIL-CLOSED GATE-P1: non-finite apply_yets_sigma_mm={raw_yets!r}")
            yets_sigma = float(raw_yets)
    else:
        if not dry_run:
            raise FileNotFoundError(
                f"FAIL-CLOSED GATE-P1: missing {gate_p1_json} (run Pillar 1 analysis first or pass --override-scheme)"
            )
        scheme = "B"
        yets_sigma = 0.75

    leaf = "cov_6x6_rigid_plus_yets" if yets_sigma > 0.0 else "cov_6x6_rigid"
    # Explicitly scope to canonical Era-A 2024 ("24CN") inside era_fits so covariance & eigenmodes match 1:1!
    cov_key = f"era_fits.24CN.{leaf}"
    return scheme, cov_key, yets_sigma


def _invoke_submit_timing_postproc(
    *,
    stage_name: str,
    stage_dir: Path,
    out_base: Path,
    cpus: int,
    gpus: int,
    memory_mb: int,
    disk_mb: int,
    flavour: str,
    schedd: str,
    extra_inputs: list[Path],
    custom_cmd: str,
    dry_run: bool,
    wait: bool,
) -> dict[str, Any]:
    """Dispatch a single custom job strictly via submit_timing_postproc_condor.py --stage custom."""
    if not SUBMIT_TIMING_POSTPROC.is_file():
        raise FileNotFoundError(f"Missing mandatory Condor wrapper: {SUBMIT_TIMING_POSTPROC}")
    cmd = [
        sys.executable,
        str(SUBMIT_TIMING_POSTPROC),
        "--stage", "custom",
        "--stage-name", stage_name,
        "--stage-dir", str(stage_dir),
        "--out-base", str(out_base),
        "--cpus", str(int(cpus)),
        "--gpus", str(int(gpus)),
        "--gpu-min-capability", "7.5",
        "--memory-mb", str(int(memory_mb)),
        "--disk-mb", str(int(disk_mb)),
        "--flavour", str(flavour),
        "--schedd", str(schedd),
        "--custom-cmd", custom_cmd,
    ]
    for ei in extra_inputs:
        cmd.extend(["--extra-input", str(ei)])
    if dry_run:
        cmd.append("--dry-run")
    if wait and not dry_run:
        cmd.append("--wait")

    res = subprocess.run(cmd, cwd=str(REPO_DIR), capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"submit_timing_postproc_condor.py failed for {stage_name} (rc={res.returncode}):\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    stdout_s = res.stdout.strip()
    log_path = stage_dir / "logs" / f"condor_postproc_{stage_name}.log"
    m_cid = re.search(r"submitted to cluster\s+(\d+)", stdout_s, re.IGNORECASE)
    return {
        "stage_name": stage_name,
        "stage_dir": str(stage_dir),
        "out_base": str(out_base),
        "condor_log": str(log_path),
        "cluster_id": int(m_cid.group(1)) if m_cid else None,
        "cpus": int(cpus),
        "gpus": int(gpus),
        "memory_mb": int(memory_mb),
        "flavour": flavour,
        "dry_run": dry_run,
        "stdout": stdout_s,
    }


def _wait_for_condor_receipts(
    receipts: list[dict[str, Any]],
    *,
    timeout_sec: float = 28800.0,
) -> None:
    """Wait concurrently for all submitted chunk jobs, detect holds/aborts, unpack outputs, and verify stage & exit_code."""
    deadline = time.monotonic() + float(timeout_sec)
    for rec in receipts:
        log_p = Path(rec["condor_log"])
        stage_name = str(rec["stage_name"])
        while not (log_p.is_file() and "000 (" in log_p.read_text(encoding="utf-8", errors="replace")):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for submit event '000 (' in {log_p} for {stage_name}")
            time.sleep(0.5)
        while True:
            rem = max(1, int(min(60.0, max(1.0, deadline - time.monotonic()))))
            cw = subprocess.run(["condor_wait", "-wait", str(rem), str(log_p)], capture_output=True, text=True)
            log_txt = log_p.read_text(encoding="utf-8", errors="replace") if log_p.is_file() else ""
            if "012 (" in log_txt or "Job was held" in log_txt:
                raise RuntimeError(f"FAIL-CLOSED CONDOR HOLD DETECTED in {log_p} for {stage_name}!")
            if cw.returncode == 0 and ("005 (" in log_txt or "009 (" in log_txt):
                if "009 (" in log_txt and "005 (" not in log_txt:
                    raise RuntimeError(f"FAIL-CLOSED CONDOR ABORT DETECTED ('009 (') in {log_p} for {stage_name}!")
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for completion of {stage_name} in {log_p}")
        unpack_cmd = [
            sys.executable,
            str(SUBMIT_TIMING_POSTPROC),
            "--stage", "custom",
            "--custom-cmd", "true",
            "--stage-name", stage_name,
            "--stage-dir", str(rec["stage_dir"]),
            "--out-base", str(rec["out_base"]),
            "--unpack-only",
        ]
        ures = subprocess.run(unpack_cmd, cwd=str(REPO_DIR), capture_output=True, text=True)
        if ures.returncode != 0:
            raise RuntimeError(
                f"submit_timing_postproc_condor.py --unpack-only failed for {stage_name} (rc={ures.returncode}):\n"
                f"{ures.stdout}\n{ures.stderr}"
            )
        status_p = Path(rec["out_base"]) / "postproc_status.json"
        if not status_p.is_file():
            raise FileNotFoundError(f"Missing unpacked postproc_status.json at {status_p}")
        st_obj = json.loads(status_p.read_text(encoding="utf-8"))
        if st_obj.get("stage") != stage_name:
            raise RuntimeError(
                f"FAIL-CLOSED WORKER STAGE MISMATCH: expected stage={stage_name!r}, got {st_obj.get('stage')!r} "
                f"in {status_p}!"
            )
        rc_val = st_obj.get("exit_code")
        if isinstance(rc_val, bool) or not isinstance(rc_val, int) or rc_val != 0:
            raise RuntimeError(
                f"FAIL-CLOSED WORKER EXIT CODE for {stage_name}: postproc_status.json={st_obj}"
            )


# ---------------------------------------------------------------------------
# 2. Custom-Command Builders for All 5 Pillar 4 Post-Processing Sub-Waves
# ---------------------------------------------------------------------------

def _build_m8_chunk_cmd(
    stage_label: str,
    vault_keys: tuple[str, ...],
    cov_key: str,
    out_base: Path,
    cpus: int,
    *,
    engine_name: str = "s235_m8_gsf_spa_engine",
    manifest_name: str = "s235_13vault_manifest.json",
    align_name: str = "s235_rigid5_align_params.json",
) -> str:
    keys_csv = ",".join(vault_keys)
    out_base_s = str(out_base)
    p3_map_json = json.dumps(P3_M8_STEM_MAP, separators=(",", ":"))
    return f"""set -euo pipefail
ENGINE="./extra_inputs/{engine_name}"
MANIFEST="./extra_inputs/{manifest_name}"
ALIGN_JSON="./extra_inputs/{align_name}"
chmod +x "$ENGINE"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1 ROOT_MAX_THREADS=1 BLIS_NUM_THREADS=1
WORK_TMP="$(mktemp -d "${{TMPDIR:-/tmp}}/s235_m8_{stage_label}_XXXXXX")"
trap 'rm -rf "$WORK_TMP"' EXIT

python3 - "$ENGINE" "$MANIFEST" "$ALIGN_JSON" "{keys_csv}" "{cov_key}" "$WORK_TMP" "out/{stage_label}" "{out_base_s}" "{int(cpus)}" {shlex.quote(p3_map_json)} <<'PY'
import concurrent.futures, json, os, shutil, subprocess, sys
from pathlib import Path

engine, manifest_p, align_p, keys_csv, cov_key, work_s, out_dir_s, eos_base_s, max_workers_s, p3_map_raw = sys.argv[1:11]
work_dir = Path(work_s)
out_dir = Path(out_dir_s)
eos_base = Path(eos_base_s)
out_dir.mkdir(parents=True, exist_ok=True)
eos_base.mkdir(parents=True, exist_ok=True)
p3_map = json.loads(p3_map_raw)
man = json.loads(Path(manifest_p).read_text(encoding="utf-8"))
all_v = {{}}
all_v.update(man.get("vaults") or {{}})
all_v.update(man.get("p3_validation_vaults") or {{}})
keys = [k.strip() for k in keys_csv.split(",") if k.strip()]

def _write_json_atomic_w(p: Path, obj: dict) -> None:
    tmp = p.with_name(f".tmp_{{p.name}}.{{os.getpid()}}.s235.tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\\n", encoding="utf-8")
    os.replace(tmp, p)

def _copy_atomic_eos(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".tmp_{{dst.name}}.{{os.getpid()}}.s235.tmp")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink()

def _run_one(vk: str) -> dict:
    info = all_v.get(vk)
    if not info:
        return {{"vault_key": vk, "status": "skipped_not_in_manifest"}}
    in_root = str(info["path"])
    if not Path(in_root).is_file():
        if vk.startswith("p3_"):
            return {{"vault_key": vk, "status": "skipped_optional_p3_missing", "path": in_root}}
        raise FileNotFoundError(f"Missing required production vault {{vk}}: {{in_root}}")
    stem = str(info.get("m8_stem") or p3_map.get(vk) or vk)
    out_npz = work_dir / f"s235_m8_{{stem}}.npz"
    out_ctx = work_dir / f"s235_mlctx_{{vk}}.npz"
    out_sum = out_dir / f"s235_m8_{{stem}}_summary.json"
    cmd = [
        engine,
        "--input", in_root,
        "--output", str(out_npz),
        "--export-ml-ctx", str(out_ctx),
        "--ml-export-rho-info",
        "--mode", "full",
        "--align-cov-json", align_p,
        "--align-cov-key", cov_key,
        "--workers", "1",
        "--summary-json", str(out_sum),
    ]
    env = dict(os.environ)
    for ek in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS", "ROOT_MAX_THREADS", "BLIS_NUM_THREADS"):
        env[ek] = "1"
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"s235_m8_gsf_spa_engine failed on {{vk}} (rc={{res.returncode}}):\\n{{res.stderr}}")
    s_obj = json.loads(out_sum.read_text(encoding="utf-8"))
    if int(s_obj.get("blinding_leaked_data_2526", -1)) != 0 or int(s_obj.get("data_2526_sr_rows", -1)) != 0:
        raise RuntimeError(f"BLINDING ABORT on {{vk}}: {{s_obj}}")
    _copy_atomic_eos(out_npz, eos_base / out_npz.name)
    _copy_atomic_eos(out_ctx, eos_base / out_ctx.name)
    out_npz.unlink()
    out_ctx.unlink()
    return {{
        "vault_key": vk,
        "m8_stem": stem,
        "status": "ok",
        "n_events": s_obj["n_events"],
        "mean_z_st0_actual_mm": s_obj["mean_z_st0_actual_mm"],
    }}

results = []
with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(max_workers_s))) as ex:
    futs = [ex.submit(_run_one, vk) for vk in keys]
    for fut in futs:
        results.append(fut.result())
_write_json_atomic_w(out_dir / "chunk_summary.json", {{"status": "ok", "blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0, "results": results}})
print(json.dumps(results, indent=2, allow_nan=False))
PY"""


def _build_level_b_syst_cmd(
    stage_label: str,
    scheme: str,
    cov_key: str,
    yets_sigma: float,
    soa_dir: Path,
    calib_json: Path,
    scores_npz: Path | None,
    out_base: Path,
    cpus: int,
    *,
    engine_name: str = "s235_m8_gsf_spa_engine",
    manifest_name: str = "s235_13vault_manifest.json",
    align_name: str = "s235_rigid5_align_params.json",
) -> str:
    specs_json = json.dumps(list(LEVEL_B_SYST_SPECS), separators=(",", ":"))
    out_base_s = str(out_base)
    scores_s = str(scores_npz) if scores_npz is not None else ""
    return f"""set -euo pipefail
ENGINE="./extra_inputs/{engine_name}"
MANIFEST="./extra_inputs/{manifest_name}"
ALIGN_JSON="./extra_inputs/{align_name}"
chmod +x "$ENGINE"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1 ROOT_MAX_THREADS=1 BLIS_NUM_THREADS=1
WORK_TMP="$(mktemp -d "${{TMPDIR:-/tmp}}/s235_syst_{stage_label}_XXXXXX")"
trap 'rm -rf "$WORK_TMP"' EXIT

python3 - "$ENGINE" "$MANIFEST" "$ALIGN_JSON" "{scheme}" "{cov_key}" "{yets_sigma:.6f}" "{soa_dir}" "{calib_json}" "{scores_s}" "$WORK_TMP" "out/{stage_label}" "{out_base_s}" "{int(cpus)}" {shlex.quote(specs_json)} <<'PY'
import concurrent.futures, json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path("AnalysisZipFramework/scripts").resolve()))
import s231_unified_43st_bkg_engine as s231_bkg
import s233_benchmark_and_closure as s233_bc
import s233_xsec_reintegration as s233_xsec

(
    engine, manifest_p, align_p, scheme, cov_key, yets_s,
    soa_dir_s, calib_s, scores_s, work_s, out_dir_s, eos_base_s, max_workers_s, specs_raw
) = sys.argv[1:15]
work_dir = Path(work_s)
out_dir = Path(out_dir_s)
eos_base = Path(eos_base_s)
out_dir.mkdir(parents=True, exist_ok=True)
eos_base.mkdir(parents=True, exist_ok=True)
specs = json.loads(specs_raw)
man = json.loads(Path(manifest_p).read_text(encoding="utf-8"))
in_root = str(man["vaults"]["mc_nom10"]["path"])
if not Path(in_root).is_file():
    raise FileNotFoundError(f"Missing mc_nom10 vault: {{in_root}}")

def _write_json_atomic_w(p: Path, obj: dict) -> None:
    tmp = p.with_name(f".tmp_{{p.name}}.{{os.getpid()}}.s235.tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\\n", encoding="utf-8")
    os.replace(tmp, p)

def _copy_atomic_eos(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".tmp_{{dst.name}}.{{os.getpid()}}.s235.tmp")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink()

tasks = [("Nominal", [])] + [(sp["name"], list(sp["extra_flags"])) for sp in specs]

def _run_task(t):
    sname, flags = t
    out_npz = work_dir / f"syst_mc_nom10__{{sname}}.npz"
    out_sum = work_dir / f"syst_mc_nom10__{{sname}}_summary.json"
    cmd = [
        engine, "--input", in_root, "--output", str(out_npz),
        "--mode", "syst_shift",
        "--align-cov-json", align_p, "--align-cov-key", cov_key,
        "--workers", "1", "--summary-json", str(out_sum),
    ] + flags
    env = dict(os.environ)
    for ek in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS", "ROOT_MAX_THREADS", "BLIS_NUM_THREADS"):
        env[ek] = "1"
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Level-B syst failed (mc_nom10, {{sname}}):\\n{{res.stderr}}")
    s_obj = json.loads(out_sum.read_text(encoding="utf-8"))
    if int(s_obj.get("blinding_leaked_data_2526", -1)) != 0 or int(s_obj.get("data_2526_sr_rows", -1)) != 0:
        raise RuntimeError(f"BLINDING ABORT on syst {{sname}}: {{s_obj}}")
    return sname, str(out_npz)

done = {{}}
with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(max_workers_s))) as ex:
    for sname, p in ex.map(_run_task, tasks):
        done[sname] = p

# Join exact S231 SoA Run-3 weights (with P0013_ERA_B_SCALE), pass_3st_base, is_pb_sideband & t3_los_meta!
bundle = s231_bkg.load_s231_soa_and_scores(
    Path(soa_dir_s),
    Path(scores_s) if scores_s else None,
    Path(calib_s),
)
gn = bundle["samples"]["genie"]
gn_uid = np.asarray(gn["uid64"], dtype=np.uint64)
gn_order = np.argsort(gn_uid, kind="mergesort")
gn_uid_s = gn_uid[gn_order]
rule_c2 = s231_bkg.S231SchemeRule(scheme="C2")
sc_g = (bundle.get("scores") or {{}}).get("genie")
masks_gn = s231_bkg.eval_scheme_masks(gn, rule_c2, sc_g, is_data=False)
w_gn = np.where(np.isfinite(gn["sample_weight"]), np.asarray(gn["sample_weight"], dtype=np.float64), 0.0)
era_gn = np.asarray(gn["era_id"], dtype=np.int32) if "era_id" in gn else np.zeros(gn_uid.size, dtype=np.int32)
l_24no = s233_xsec.ERA_A_SUBERA_LUMI_FB_EXACT["24pre"] + s233_xsec.ERA_A_SUBERA_LUMI_FB_EXACT["24post"]
if np.any(era_gn == 3):
    w_gn_scaled = np.where(era_gn == 3, w_gn * s231_bkg.P0013_ERA_B_SCALE, w_gn)
else:
    f_e1 = (l_24no + float(s231_bkg.RUN25_26_TOTAL_FB) * s231_bkg.P0013_ERA_B_SCALE) / (l_24no + float(s231_bkg.RUN25_26_TOTAL_FB))
    w_gn_scaled = np.where(era_gn == 1, w_gn * f_e1, w_gn)
sk_gn = np.asarray(gn["sample_kind"], dtype=np.int32)
gcls_gn = np.asarray(gn["genie_class_2comp"], dtype=np.int32)
is_fid_sig_gn = (sk_gn == s231_bkg.SAMPLE_GENIE_NOM) & (gcls_gn == s231_bkg.GENIE_FID_SIG) & (w_gn_scaled > 0.0)
pass_3st_gn = np.asarray(masks_gn["any_sr"], dtype=bool)
pbsb_gn = np.asarray(masks_gn["cat_b2"], dtype=bool)

ov_nom = dict(np.load(done["Nominal"], allow_pickle=False))
ref_uid = np.asarray(ov_nom["uid64"], dtype=np.uint64)
pos = np.searchsorted(gn_uid_s, ref_uid)
in_b = pos < gn_uid_s.size
matched = in_b & (gn_uid_s[np.minimum(pos, gn_uid_s.size - 1)] == ref_uid)
if not bool(np.all(matched)):
    raise RuntimeError(f"S231 SoA uid64 join mismatch on mc_nom10: {{int(np.sum(~matched))}}/{{ref_uid.size}} missing!")
g_idx = gn_order[pos]

w_ev = np.where(is_fid_sig_gn[g_idx], w_gn_scaled[g_idx], 0.0)
pass_3st_ev = pass_3st_gn[g_idx]
pbsb_ev = pbsb_gn[g_idx]
t3_los_meta = {{}}
for mk in ("t3_x_vn", "t3_y_vn", "t3_x_v1", "t3_y_v1", "t3_p0", "t3_charge", "crossing_angle"):
    if mk in gn:
        t3_los_meta[mk] = np.asarray(gn[mk])[g_idx]

wp = s233_bc.S233WorkingPoint()

def _yield_35_30(ov: dict) -> tuple:
    n_ev = ref_uid.size
    if not np.array_equal(np.asarray(ov["uid64"], dtype=np.uint64), ref_uid):
        raise RuntimeError("uid64 order mismatch between shifted and nominal mc_nom10 overlays!")
    if "t3_p0" in ov:
        t3_p = np.asarray(ov["t3_p0"], dtype=np.float64)
    elif "t3_s1_kappa" in ov:
        k3 = np.asarray(ov["t3_s1_kappa"], dtype=np.float64)
        ok = np.isfinite(k3) & (np.abs(k3) > 1.0e-12)
        t3_p = np.where(ok, 1.0 / np.where(ok, np.abs(k3), 1.0), np.nan)
    else:
        raise RuntimeError("FAIL-CLOSED: neither t3_p0 nor t3_s1_kappa present in mc_nom10 overlay!")
    v = np.asarray(ov.get("daf_valid", np.zeros(n_ev)), dtype=np.int64) != 0
    ne_arr = np.asarray(ov.get("n_eff", np.zeros(n_ev)), dtype=np.float64)
    base = pass_3st_ev & np.isfinite(t3_p) & (t3_p > 0.0)
    tax = s233_bc.classify_4class_lossless_taxonomy(
        base, v, np.zeros(n_ev, dtype=np.int64), np.where(v, 1.0, 0.0),
        ne_arr >= 0.5,
        s233_bc.evaluate_s233_cat_a_mask(ov, wp, apply_kinematics=True, model_mode="gsf"),
        pbsb_ev, w_ev,
    )
    y35 = s233_bc._reco_category_yield_vector(ov, tax["cat_id"], w_ev, 35, t3_los_meta=t3_los_meta, mode="gsf")
    y30 = s233_bc._reco_category_yield_vector(ov, tax["cat_id"], w_ev, 30, t3_los_meta=t3_los_meta, mode="gsf")
    return y35, y30

y_nom_35, y_nom_30 = _yield_35_30(ov_nom)
if float(np.sum(y_nom_35)) <= 0.0 or float(np.sum(y_nom_30)) <= 0.0:
    raise RuntimeError(
        f"FAIL-CLOSED ZERO-YIELD ABORT: sum(y_nom_35)={{float(np.sum(y_nom_35))}}, sum(y_nom_30)={{float(np.sum(y_nom_30))}}!"
    )

y_shift_35 = {{}}
y_shift_30 = {{}}
for sp in specs:
    sn = sp["name"]
    with np.load(done[sn], allow_pickle=False) as d_sh:
        y_shift_35[sn], y_shift_30[sn] = _yield_35_30(dict(d_sh))

tmpl_dict = {{
    "schema_version": np.uint32(23501),
    "blinding_leaked_data_2526": np.uint64(0),
    "data_2526_sr_rows": np.uint64(0),
    "35__Nominal": y_nom_35,
    "30__Nominal": y_nom_30,
}}

align_key = "CleanAlign_S235_plus_yets" if float(yets_s) > 0.0 else "CleanAlign_S235"
mat35 = np.zeros((y_nom_35.size, 6), dtype=np.float64)
mat30 = np.zeros((y_nom_30.size, 6), dtype=np.float64)
audit_ratios_35 = {{}}
audit_ratios_30 = {{}}
max_ratio_global = 0.0
offenders = []

def _check_ratio(name: str, diff35: np.ndarray, diff30: np.ndarray) -> None:
    global max_ratio_global
    r35 = float(np.max(np.abs(diff35) / np.maximum(y_nom_35, 1.0)))
    r30 = float(np.max(np.abs(diff30) / np.maximum(y_nom_30, 1.0)))
    audit_ratios_35[name] = r35
    audit_ratios_30[name] = r30
    rm = max(r35, r30)
    if rm > max_ratio_global:
        max_ratio_global = rm
    if r35 >= 1.0 or r30 >= 1.0:
        offenders.append({{"name": name, "ratio_35": r35, "ratio_30": r30}})

for ei in range(6):
    d35 = 0.5 * (y_shift_35[f"CleanAlign_S235_e{{ei}}_up"] - y_shift_35[f"CleanAlign_S235_e{{ei}}_dn"])
    d30 = 0.5 * (y_shift_30[f"CleanAlign_S235_e{{ei}}_up"] - y_shift_30[f"CleanAlign_S235_e{{ei}}_dn"])
    mat35[:, ei] = d35
    mat30[:, ei] = d30
    _check_ratio(f"{{align_key}}_e{{ei}}", d35, d30)
tmpl_dict[f"35__{{align_key}}"] = mat35
tmpl_dict[f"30__{{align_key}}"] = mat30

for base_nm in ("Align_S123_RotY", "IFT_LayerEff_DM", "Pb_MS_Tail", "DAF_Clutter_Sens"):
    d35 = 0.5 * (y_shift_35[f"{{base_nm}}_up"] - y_shift_35[f"{{base_nm}}_dn"])
    d30 = 0.5 * (y_shift_30[f"{{base_nm}}_up"] - y_shift_30[f"{{base_nm}}_dn"])
    tmpl_dict[f"35__{{base_nm}}"] = d35
    tmpl_dict[f"30__{{base_nm}}"] = d30
    _check_ratio(base_nm, d35, d30)

for one_nm in ("CleanAlign_24Mod_OOF", "GSF_Moliere_Shape", "GSF_Moliere_Shape_t6"):
    d35 = y_shift_35[one_nm] - y_nom_35
    d30 = y_shift_30[one_nm] - y_nom_30
    tmpl_dict[f"35__{{one_nm}}"] = d35
    tmpl_dict[f"30__{{one_nm}}"] = d30
    _check_ratio(one_nm, d35, d30)

tmpl_tmp = work_dir / "s235_syst_templates.npz"
np.savez_compressed(tmpl_tmp, **tmpl_dict)
shutil.copy2(tmpl_tmp, out_dir / "s235_syst_templates.npz")
_copy_atomic_eos(tmpl_tmp, eos_base / "s235_syst_templates.npz")

audit_obj = {{
    "status": "FAIL_RATIO_GE_1" if offenders else "ok",
    "blinding_leaked_data_2526": 0,
    "data_2526_sr_rows": 0,
    "winning_scheme": scheme,
    "align_template_key": align_key,
    "cov_key_used": cov_key,
    "sum_y_nom_35": float(np.sum(y_nom_35)),
    "sum_y_nom_30": float(np.sum(y_nom_30)),
    "max_rel_template_ratio": max_ratio_global,
    "per_nuisance_max_rel_ratio_35": audit_ratios_35,
    "per_nuisance_max_rel_ratio_30": audit_ratios_30,
    "offenders": offenders,
    "n_syst_shifts": len(specs),
}}
_write_json_atomic_w(out_dir / "s235_syst_template_audit.json", audit_obj)
_copy_atomic_eos(out_dir / "s235_syst_template_audit.json", eos_base / "s235_syst_template_audit.json")
if offenders:
    print(f"[FATAL][LEVEL-B GUARD] Template(s) violated max|J_n / max(nu_0,1)| < 1.0: {{offenders}}", file=sys.stderr)
    sys.exit(3)
print(f"[OK] All {{len(specs)}} weighted mc_nom10 Level-B shifts passed max|J_n/nu_0| = {{max_ratio_global:.4f}} < 1.0")
PY"""


def _build_ml_train_gpu_cmd(
    stage_label: str,
    m8_dir: Path,
    out_base: Path,
    extra_args: str,
    *,
    engine_name: str = "s235_m8_gsf_spa_engine",
) -> str:
    m8_s = str(m8_dir)
    out_base_s = str(out_base)
    extra_clean = _sanitize_extra_cli_args(extra_args)
    pass_engine_flag = "--gamma-scan-root" in shlex.split(extra_clean)
    engine_setup = f'ENGINE="./extra_inputs/{engine_name}"\nchmod +x "$ENGINE"' if pass_engine_flag else ""
    engine_append = 'ML_ARGS+=(--engine-bin "$ENGINE")' if pass_engine_flag else ""
    return f"""set -euo pipefail
{engine_setup}
WORK_TMP="$(mktemp -d "${{TMPDIR:-/tmp}}/s235_ml_{stage_label}_XXXXXX")"
trap 'rm -rf "$WORK_TMP"' EXIT
find_ctx() {{
  local name="$1"
  if [[ -f "{m8_s}/$name" ]]; then echo "{m8_s}/$name"; return 0; fi
  local hit
  hit=$(find "{m8_s}" -maxdepth 2 -type f -name "$name" 2>/dev/null | head -n 1 || true)
  if [[ -n "$hit" ]]; then echo "$hit"; return 0; fi
  return 1
}}
# Pre-filter data_2224 ML context strictly to CR-only (stream_tag in {{2,3}}, 0 < run <= 17230, run != 8248,
# and zero SR-flag violations matching s235_ml_ift_hit_discriminator.assert_ctx_blind_and_sr_free bit-for-bit)
# for CORAL & CR eval!
DATA2224_FULL="$(find_ctx s235_mlctx_data_2224.npz)"
DATA2224_CR="$WORK_TMP/s235_mlctx_data_2224_cr_only.npz"
python3 - "$DATA2224_FULL" "$DATA2224_CR" <<'PY'
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path("AnalysisZipFramework/scripts").resolve()))
import s235_ml_ift_hit_discriminator as s235_ml

src_p, dst_p = Path(sys.argv[1]), Path(sys.argv[2])
with np.load(src_p, allow_pickle=False) as z:
    d = {{k: np.asarray(z[k]) for k in z.files}}
ev_run = np.asarray(d["ev_run"], dtype=np.int64)
ev_mc = np.asarray(d["ev_is_mc"], dtype=np.int64)
ev_st = np.asarray(d["ev_stream_tag"], dtype=np.int64)
n_ev = int(ev_run.size)
keep_base = (
    (ev_mc == 0)
    & (ev_run > 0)
    & (ev_run <= s235_ml.UNBLINDED_MAX_RUN)
    & (ev_run != s235_ml.EXCLUDED_RUN_8248)
    & np.isin(ev_st, (2, 3))
)
if "ev_is_sr" in d:
    keep_base &= (np.asarray(d["ev_is_sr"], dtype=np.int64) == 0)

fl_k = next((k for k in ("ev_flags_s233", "flags_s233", "ev_flags_s232", "flags_s232", "flags_s231") if k in d), None)
sr_flag_bad = np.zeros(n_ev, dtype=bool)
if fl_k is not None:
    fl = np.asarray(d[fl_k], dtype=np.uint32)
    bad_bcid = (fl & np.uint32(s235_ml.FLAG_BAD_BCID_3564)) != 0
    adj_bcid = np.zeros(n_ev, dtype=bool)
    dc_conflict = np.zeros(n_ev, dtype=bool)
    is_coll = (fl & np.uint32(s235_ml.FLAG_IS_COLL)) != 0
    is_noncoll = (fl & np.uint32(s235_ml.FLAG_IS_NONCOLL_VALID)) != 0
    dc_k = "ev_dist_coll" if "ev_dist_coll" in d else ("dist_coll" if "dist_coll" in d else None)
    if dc_k is not None:
        dc = np.asarray(d[dc_k], dtype=np.int64)
        bad_bcid |= (np.abs(dc) >= 3564)
        adj_bcid = (np.abs(dc) == 1)
        dc_conflict = (is_coll & (dc != 0)) | (is_noncoll & (np.abs(dc) <= 1)) | ((dc == 0) & (~is_coll))
    illegal_clean_align = (ev_run > s235_ml.UNBLINDED_MAX_RUN) & ((fl & np.uint32(s235_ml.FLAG_S233_CLEAN_ALIGN_RAW)) != 0)
    leak_bit = (fl & np.uint32(s235_ml.FLAG_S233_BLINDING_LEAK)) != 0
    flag_mc = (fl & np.uint32(s235_ml.FLAG_IS_MC)) != 0
    in_emax = (fl & np.uint32(s235_ml.FLAG_IN_UNION_EMAX)) != 0
    is_w12 = (fl & np.uint32(s235_ml.FLAG_IS_W1_PROMPT_2H | s235_ml.FLAG_IS_W2_NEG_MIRROR)) != 0
    dead_hv = ((fl & np.uint32(s235_ml.FLAG_DEAD_VN_HV)) != 0) | np.isin(ev_run, s235_ml.DEAD_VN_HV_RUNS)

    has_t3_or_orig = any(
        (f"{{p}}pz0" in d or f"{{p}}valid" in d or f"{{p}}long_tracks" in d)
        for p in ("orig_", "t3_")
    )
    any_view_emax = np.zeros(n_ev, dtype=bool)
    any_trk_valid = np.zeros(n_ev, dtype=bool)
    has_any_view = False
    for pfx in s235_ml.SEVEN_VIEW_PREFIXES:
        act, in_em, has_v = s235_ml._view_in_emax_mask(d, pfx, n_ev)
        if not has_v:
            continue
        has_any_view = True
        any_trk_valid |= act
        any_view_emax |= in_em
    if has_any_view:
        if has_t3_or_orig:
            any_view_emax |= (~any_trk_valid)
        else:
            any_view_emax |= (~any_trk_valid) & ((fl & np.uint32(s235_ml.FLAG_ANY_TRACK_VIEW_MASK)) == 0)

    sr_flag_bad = (
        bad_bcid | adj_bcid | dc_conflict | illegal_clean_align | leak_bit | flag_mc
        | (is_coll == is_noncoll) | (dead_hv & is_w12)
        | (is_coll & (in_emax | any_view_emax) & (~is_w12))
    )

keep_ev = keep_base & (~sr_flag_bad)
n_cr_pre_flag = int(np.count_nonzero(keep_base))
n_sr_flag_dropped = int(np.count_nonzero(keep_base & sr_flag_bad))
ev_off = np.asarray(d["ev_cl_off"], dtype=np.int64)
n_cl = int(ev_off[-1])
keep_idx = np.flatnonzero(keep_ev)
new_off = np.zeros(keep_idx.size + 1, dtype=np.int64)
cl_slices = []
cur = 0
for j, ei in enumerate(keep_idx):
    lo, hi = int(ev_off[ei]), int(ev_off[ei + 1])
    if hi > lo:
        cl_slices.append(np.arange(lo, hi, dtype=np.int64))
        cur += (hi - lo)
    new_off[j + 1] = cur
cl_keep = np.concatenate(cl_slices) if cl_slices else np.zeros(0, dtype=np.int64)
out = {{}}
for k, arr in d.items():
    if k == "ev_cl_off":
        out[k] = new_off
    elif arr.ndim == 0:
        out[k] = arr
    elif k.startswith("ev_") and arr.shape[0] == n_ev:
        out[k] = arr[keep_idx]
    elif k.startswith("cl_") and arr.shape[0] == n_cl:
        out[k] = arr[cl_keep]
    else:
        out[k] = arr
if "n_events" in out:
    out["n_events"] = np.uint64(keep_idx.size)
if "n_clusters" in out:
    out["n_clusters"] = np.uint64(cl_keep.size)
out["blinding_leaked_data_2526"] = np.uint64(0)
out["data_2526_sr_rows"] = np.uint64(0)
assert int(np.sum(out["ev_stream_tag"] == 1)) == 0, "Era-A SR leaked into CR-only pre-filter!"
assert int(np.sum(out["ev_run"] == s235_ml.EXCLUDED_RUN_8248)) == 0, "Run 8248 leaked into CR-only pre-filter!"
s235_ml.assert_ctx_blind_and_sr_free(out, label="data_2224_cr_only", role="coral_unlabeled_data")
np.savez_compressed(dst_p, **out)
print(
    f"[ml_pre_filter] data_2224 CR-only: kept {{keep_idx.size}}/{{n_ev}} events "
    f"(dropped {{n_sr_flag_dropped}} SR-flag rows from {{n_cr_pre_flag}} Era-A CR candidates), "
    f"{{cl_keep.size}}/{{n_cl}} clusters"
)
PY
SCORE_ARGS=()
for vk in data_2224 data_2526_cr data_raw25_cr mc_nom10 mc_hs100 mc_down mc_altg4 mc_flux_chk mc_fluka mc_nh mc_muongun_slice mc_mfis mc_calonu_nh; do
  SCORE_ARGS+=("${{vk}}=$(find_ctx "s235_mlctx_${{vk}}.npz")")
done
for p3k in p3_genie_cc_nom0 p3_genie_cc_coshift_m27; do
  if p3p=$(find_ctx "s235_mlctx_${{p3k}}.npz" 2>/dev/null); then
    SCORE_ARGS+=("${{p3k}}=${{p3p}}")
  fi
done
ML_WORK_OUT="$WORK_TMP/ml_out"
mkdir -p "$ML_WORK_OUT" "out/{stage_label}"
ML_ARGS=(
  --mc-train-ctx "$(find_ctx s235_mlctx_mc_nom10.npz)" "$(find_ctx s235_mlctx_mc_altg4.npz)"
  --coral-data-ctx "$DATA2224_CR" "$(find_ctx s235_mlctx_data_2526_cr.npz)" "$(find_ctx s235_mlctx_data_raw25_cr.npz)"
  --cr-data-ctx "$DATA2224_CR" "$(find_ctx s235_mlctx_data_2526_cr.npz)"
  --cr-fluka-ctx "$(find_ctx s235_mlctx_mc_fluka.npz)"
  --score-ctx "${{SCORE_ARGS[@]}}"
  --device cuda
  --out-dir "$ML_WORK_OUT"
)
{engine_append}
python3 AnalysisZipFramework/scripts/s235_ml_ift_hit_discriminator.py "${{ML_ARGS[@]}}" {extra_clean}
mkdir -p "{out_base_s}"
# Fail-closed atomic copy of large log-odds & weights to EOS; keep ONLY compact JSONs in out/ for AFS!
for f in "$ML_WORK_OUT"/*_ml_logodds.npz "$ML_WORK_OUT"/s235_seedformer_*.npz "$ML_WORK_OUT"/s235_ml_*.json; do
  [[ -f "$f" ]] || continue
  bn="$(basename "$f")"
  tmp_dst="{out_base_s}/.tmp_${{bn}}.$$.s235.tmp"
  cp -f "$f" "$tmp_dst"
  mv -f "$tmp_dst" "{out_base_s}/$bn"
done
cp -f "$ML_WORK_OUT"/s235_ml_*.json "out/{stage_label}/" """


def _build_m9_rescore_chunk_cmd(
    stage_label: str,
    vault_keys: tuple[str, ...],
    ml_dir: Path,
    m8_dir: Path,
    bench_dir: Path,
    soa_dir: Path,
    calib_json: Path,
    scores_npz: Path | None,
    cov_key: str,
    gamma: float,
    out_base: Path,
    cpus: int,
    *,
    engine_name: str = "s235_m8_gsf_spa_engine",
    manifest_name: str = "s235_13vault_manifest.json",
    align_name: str = "s235_rigid5_align_params.json",
) -> str:
    keys_csv = ",".join(vault_keys)
    out_base_s = str(out_base)
    scores_s = str(scores_npz) if scores_npz is not None else ""
    p3_map_json = json.dumps(P3_M8_STEM_MAP, separators=(",", ":"))
    return f"""set -euo pipefail
ENGINE="./extra_inputs/{engine_name}"
MANIFEST="./extra_inputs/{manifest_name}"
ALIGN_JSON="./extra_inputs/{align_name}"
chmod +x "$ENGINE"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1 ROOT_MAX_THREADS=1 BLIS_NUM_THREADS=1
WORK_TMP="$(mktemp -d "${{TMPDIR:-/tmp}}/s235_m9_{stage_label}_XXXXXX")"
trap 'rm -rf "$WORK_TMP"' EXIT

python3 - "$ENGINE" "$MANIFEST" "$ALIGN_JSON" "{ml_dir}" "{m8_dir}" "{bench_dir}" "{soa_dir}" "{calib_json}" "{scores_s}" "{keys_csv}" "{cov_key}" "{gamma:.4f}" "$WORK_TMP" "out/{stage_label}" "{out_base_s}" "{int(cpus)}" {shlex.quote(p3_map_json)} <<'PY'
import concurrent.futures, json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path("AnalysisZipFramework/scripts").resolve()))
import s231_unified_43st_bkg_engine as s231_bkg
import s233_benchmark_and_closure as s233_bc
import s233_xsec_reintegration as s233_xsec

(
    engine, manifest_p, align_p, ml_dir_s, m8_dir_s, bench_dir_s, soa_dir_s, calib_s, scores_s,
    keys_csv, cov_key, gamma_s, work_s, out_dir_s, eos_base_s, max_workers_s, p3_map_raw
) = sys.argv[1:18]
ml_dir = Path(ml_dir_s)
m8_dir = Path(m8_dir_s)
bench_dir = Path(bench_dir_s)
work_dir = Path(work_s)
out_dir = Path(out_dir_s)
eos_base = Path(eos_base_s)
out_dir.mkdir(parents=True, exist_ok=True)
eos_base.mkdir(parents=True, exist_ok=True)
p3_map = json.loads(p3_map_raw)
man = json.loads(Path(manifest_p).read_text(encoding="utf-8"))
all_v = {{}}
all_v.update(man.get("vaults") or {{}})
all_v.update(man.get("p3_validation_vaults") or {{}})
keys = [k.strip() for k in keys_csv.split(",") if k.strip()]

def _write_json_atomic_w(p: Path, obj: dict) -> None:
    tmp = p.with_name(f".tmp_{{p.name}}.{{os.getpid()}}.s235.tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\\n", encoding="utf-8")
    os.replace(tmp, p)

def _copy_atomic_eos(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".tmp_{{dst.name}}.{{os.getpid()}}.s235.tmp")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink()

# Fail-closed strict OOF & ML Gate-2 check on s235_ml_hit_metrics.json!
metrics_p = None
for cand_m in (ml_dir / "s235_ml_hit_metrics.json", ml_dir / "s235_ml_train_gpu" / "s235_ml_hit_metrics.json"):
    if cand_m.is_file():
        metrics_p = cand_m
        break
if metrics_p is None:
    raise FileNotFoundError(f"FAIL-CLOSED ML OOF GUARD: missing s235_ml_hit_metrics.json in {{ml_dir}}")
ml_metrics = json.loads(metrics_p.read_text(encoding="utf-8"))
if int(ml_metrics.get("blinding_leaked_data_2526", -1)) != 0 or int(ml_metrics.get("data_2526_sr_rows", -1)) != 0:
    raise RuntimeError(f"BLINDING ABORT on {{metrics_p}}!")
sc_modes = ml_metrics.get("score_ctx_modes") or {{}}
TRAIN_OR_CORAL_VKS = {{"mc_nom10", "mc_altg4", "data_2224", "data_2526_cr", "data_raw25_cr", "mc_fluka"}}
ALLOWED_OOF_MODES = {{"oof_mc_train", "oof_coral_cr", "mixed_oof_and_ensemble"}}
for vk in keys:
    if vk in TRAIN_OR_CORAL_VKS:
        if vk not in sc_modes or not isinstance(sc_modes[vk], dict):
            raise RuntimeError(
                f"FAIL-CLOSED OOF LEAKAGE GUARD: training/CORAL vault {{vk}} missing from score_ctx_modes in {{metrics_p}}!"
            )
        sm = str(sc_modes[vk].get("scoring_mode", ""))
        if sm not in ALLOWED_OOF_MODES:
            raise RuntimeError(
                f"FAIL-CLOSED OOF LEAKAGE GUARD: vault {{vk}} has forbidden scoring_mode={{sm!r}} (expected one of {{sorted(ALLOWED_OOF_MODES)}})!"
            )
g2_aud = ml_metrics.get("gate2_and_gate2b_cr_audit") or {{}}
gamma_cap = float(g2_aud.get("recommended_gamma_cap", 1.0))
gamma_eff = min(float(gamma_s), gamma_cap)

def _find_score_npz(vk: str) -> Path:
    search_dirs = [ml_dir, ml_dir / "s235_ml_train_gpu"]
    names = [f"{{vk}}_ml_logodds.npz", f"s235_ml_scores_{{vk}}.npz", f"scores_{{vk}}.npz"]
    for sd in search_dirs:
        for nm in names:
            cand = sd / nm
            if cand.is_file():
                return cand
    raise FileNotFoundError(f"Missing ML log-odds NPZ for {{vk}} in {{search_dirs}} (tried {{names}})")

def _run_one(vk: str) -> dict:
    info = all_v.get(vk)
    if not info or not Path(str(info["path"])).is_file():
        if vk.startswith("p3_"):
            return {{"vault_key": vk, "status": "skipped_optional_p3"}}
        raise FileNotFoundError(f"Missing vault {{vk}}")
    score_cand = _find_score_npz(vk)
    stem = str(info.get("m8_stem") or p3_map.get(vk) or vk)
    out_npz = work_dir / f"s235_m9_{{stem}}.npz"
    out_sum = out_dir / f"s235_m9_{{stem}}_summary.json"
    cmd = [
        engine, "--input", str(info["path"]), "--output", str(out_npz),
        "--mode", "full",
        "--ml-score-npz", str(score_cand), "--gamma", f"{{gamma_eff:.6f}}",
        "--align-cov-json", align_p, "--align-cov-key", cov_key,
        "--workers", "1", "--summary-json", str(out_sum),
    ]
    env = dict(os.environ)
    for ek in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS", "ROOT_MAX_THREADS", "BLIS_NUM_THREADS"):
        env[ek] = "1"
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"M9 rescore failed on {{vk}}:\\n{{res.stderr}}")
    s_obj = json.loads(out_sum.read_text(encoding="utf-8"))
    if int(s_obj.get("blinding_leaked_data_2526", -1)) != 0 or int(s_obj.get("data_2526_sr_rows", -1)) != 0:
        raise RuntimeError(f"BLINDING ABORT on M9 {{vk}}: {{s_obj}}")
    _copy_atomic_eos(out_npz, eos_base / out_npz.name)
    if vk != "mc_nom10":
        out_npz.unlink()
    return {{
        "vault_key": vk,
        "m9_stem": stem,
        "status": "ok",
        "gamma_used": gamma_eff,
        "n_events": s_obj["n_events"],
        "n_ml_scores_matched": s_obj["n_ml_scores_matched"],
    }}

results = []
with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(max_workers_s))) as ex:
    for r in ex.map(_run_one, keys):
        results.append(r)

# When this chunk processed mc_nom10, compute weighted 35/30__ML_Domain_Shift & atomically merge into s235_syst_templates.npz!
ml_dom_audit = None
if "mc_nom10" in keys:
    m9_nom_p = work_dir / "s235_m9_mc_nom10.npz"
    m8_nom_p = m8_dir / "s235_m8_mc_nom10.npz"
    if not m8_nom_p.is_file():
        hits = sorted(m8_dir.glob("s235_m8_*/s235_m8_mc_nom10.npz"))
        if hits:
            m8_nom_p = hits[0]
    if not m8_nom_p.is_file():
        raise FileNotFoundError(f"Missing pure-M8 mc_nom10 overlay for ML_Domain_Shift: {{m8_nom_p}}")
    bundle = s231_bkg.load_s231_soa_and_scores(
        Path(soa_dir_s), Path(scores_s) if scores_s else None, Path(calib_s),
    )
    gn = bundle["samples"]["genie"]
    gn_uid = np.asarray(gn["uid64"], dtype=np.uint64)
    gn_order = np.argsort(gn_uid, kind="mergesort")
    gn_uid_s = gn_uid[gn_order]
    masks_gn = s231_bkg.eval_scheme_masks(gn, s231_bkg.S231SchemeRule(scheme="C2"), (bundle.get("scores") or {{}}).get("genie"), is_data=False)
    w_gn = np.where(np.isfinite(gn["sample_weight"]), np.asarray(gn["sample_weight"], dtype=np.float64), 0.0)
    era_gn = np.asarray(gn["era_id"], dtype=np.int32) if "era_id" in gn else np.zeros(gn_uid.size, dtype=np.int32)
    l_24no = s233_xsec.ERA_A_SUBERA_LUMI_FB_EXACT["24pre"] + s233_xsec.ERA_A_SUBERA_LUMI_FB_EXACT["24post"]
    if np.any(era_gn == 3):
        w_gn_scaled = np.where(era_gn == 3, w_gn * s231_bkg.P0013_ERA_B_SCALE, w_gn)
    else:
        f_e1 = (l_24no + float(s231_bkg.RUN25_26_TOTAL_FB) * s231_bkg.P0013_ERA_B_SCALE) / (l_24no + float(s231_bkg.RUN25_26_TOTAL_FB))
        w_gn_scaled = np.where(era_gn == 1, w_gn * f_e1, w_gn)
    sk_gn = np.asarray(gn["sample_kind"], dtype=np.int32)
    gcls_gn = np.asarray(gn["genie_class_2comp"], dtype=np.int32)
    is_fid = (sk_gn == s231_bkg.SAMPLE_GENIE_NOM) & (gcls_gn == s231_bkg.GENIE_FID_SIG) & (w_gn_scaled > 0.0)
    pass_3st_gn = np.asarray(masks_gn["any_sr"], dtype=bool)
    pbsb_gn = np.asarray(masks_gn["cat_b2"], dtype=bool)

    with np.load(m9_nom_p, allow_pickle=False) as zm9, np.load(m8_nom_p, allow_pickle=False) as zm8:
        ov_m9 = {{k: np.asarray(zm9[k]) for k in zm9.files}}
        ov_m8 = {{k: np.asarray(zm8[k]) for k in zm8.files}}
    ref_uid = np.asarray(ov_m9["uid64"], dtype=np.uint64)
    if not np.array_equal(ref_uid, np.asarray(ov_m8["uid64"], dtype=np.uint64)):
        raise RuntimeError("uid64 mismatch between s235_m9_mc_nom10 and s235_m8_mc_nom10!")
    pos = np.searchsorted(gn_uid_s, ref_uid)
    matched = (pos < gn_uid_s.size) & (gn_uid_s[np.minimum(pos, gn_uid_s.size - 1)] == ref_uid)
    if not bool(np.all(matched)):
        raise RuntimeError(f"S231 SoA uid64 mismatch in ML_Domain_Shift: {{int(np.sum(~matched))}} missing!")
    g_idx = gn_order[pos]
    w_ev = np.where(is_fid[g_idx], w_gn_scaled[g_idx], 0.0)
    pass_3st_ev = pass_3st_gn[g_idx]
    pbsb_ev = pbsb_gn[g_idx]
    t3_los_meta = {{mk: np.asarray(gn[mk])[g_idx] for mk in ("t3_x_vn", "t3_y_vn", "t3_x_v1", "t3_y_v1", "t3_p0", "t3_charge", "crossing_angle") if mk in gn}}
    wp_m9 = s233_bc.S233WorkingPoint(ml_gamma=gamma_eff)
    wp_m8 = s233_bc.S233WorkingPoint(ml_gamma=0.0)

    def _y_vec(ov_x, wp_x, mode_x):
        v = np.asarray(ov_x.get("daf_valid", np.zeros(ref_uid.size)), dtype=np.int64) != 0
        ne_arr = np.asarray(ov_x.get("n_eff", np.zeros(ref_uid.size)), dtype=np.float64)
        tax = s233_bc.classify_4class_lossless_taxonomy(
            pass_3st_ev, v, np.zeros(ref_uid.size, dtype=np.int64), np.where(v, 1.0, 0.0),
            ne_arr >= 0.5, s233_bc.evaluate_s233_cat_a_mask(ov_x, wp_x, apply_kinematics=True, model_mode=mode_x),
            pbsb_ev, w_ev,
        )
        return (
            s233_bc._reco_category_yield_vector(ov_x, tax["cat_id"], w_ev, 35, t3_los_meta=t3_los_meta, mode=mode_x),
            s233_bc._reco_category_yield_vector(ov_x, tax["cat_id"], w_ev, 30, t3_los_meta=t3_los_meta, mode=mode_x),
        )

    ym9_35, ym9_30 = _y_vec(ov_m9, wp_m9, "m9")
    ym8_35, ym8_30 = _y_vec(ov_m8, wp_m8, "gsf")
    if float(np.sum(ym9_35)) <= 0.0 or float(np.sum(ym9_30)) <= 0.0:
        raise RuntimeError("FAIL-CLOSED ML_Domain_Shift: zero nominal yield!")
    dml_35 = ym8_35 - ym9_35
    dml_30 = ym8_30 - ym9_30
    r35 = float(np.max(np.abs(dml_35) / np.maximum(ym9_35, 1.0)))
    r30 = float(np.max(np.abs(dml_30) / np.maximum(ym9_30, 1.0)))
    if r35 >= 1.0 or r30 >= 1.0:
        raise RuntimeError(f"FAIL-CLOSED ML_Domain_Shift GUARD: ratio_35={{r35:.4f}}, ratio_30={{r30:.4f}} >= 1.0!")

    ml_dom_tmp = work_dir / "s235_syst_ml_domain_shift.npz"
    np.savez_compressed(
        ml_dom_tmp,
        schema_version=np.uint32(23501),
        blinding_leaked_data_2526=np.uint64(0),
        data_2526_sr_rows=np.uint64(0),
        **{{"35__ML_Domain_Shift": dml_35, "30__ML_Domain_Shift": dml_30}},
    )
    _copy_atomic_eos(ml_dom_tmp, bench_dir / "s235_syst_ml_domain_shift.npz")

    # Atomically merge into s235_syst_templates.npz if already present on EOS!
    syst_eos = bench_dir / "s235_syst_templates.npz"
    if syst_eos.is_file():
        with np.load(syst_eos, allow_pickle=False) as zs:
            merged_syst = {{k: np.asarray(zs[k]) for k in zs.files}}
        merged_syst["35__ML_Domain_Shift"] = dml_35
        merged_syst["30__ML_Domain_Shift"] = dml_30
        merged_syst["blinding_leaked_data_2526"] = np.uint64(0)
        merged_syst["data_2526_sr_rows"] = np.uint64(0)
        merged_tmp = work_dir / "s235_syst_templates_merged.npz"
        np.savez_compressed(merged_tmp, **merged_syst)
        _copy_atomic_eos(merged_tmp, syst_eos)
    m9_nom_p.unlink()
    ml_dom_audit = {{"ratio_35": r35, "ratio_30": r30, "merged_into_syst_templates": syst_eos.is_file()}}

_write_json_atomic_w(
    out_dir / "m9_chunk_summary.json",
    {{"status": "ok", "blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0, "ml_domain_shift_audit": ml_dom_audit, "results": results}},
)
print(json.dumps({{"results": results, "ml_domain_shift_audit": ml_dom_audit}}, indent=2, allow_nan=False))
PY"""


def _build_xsec_reintegration_cmd(
    stage_label: str,
    study_root: Path,
    soa_dir: Path,
    calib_json: Path,
    scores_npz: Path | None,
    field_npz: Path | None,
    s232_overlay_dir: Path | None,
    gate_p1_json: Path,
    ml_gamma: float,
    extra_args: str,
    *,
    align_name: str = "s235_rigid5_align_params.json",
) -> str:
    m8_dir = study_root / "m8"
    bench_dir = study_root / "bench"
    xsec_eos = study_root / "xsec"
    plots_eos = study_root / "plots"
    extra_clean = _sanitize_extra_cli_args(extra_args)
    scores_s = str(scores_npz) if scores_npz is not None else ""
    field_s = str(field_npz) if field_npz is not None else ""
    s232_s = str(s232_overlay_dir) if s232_overlay_dir is not None else ""
    return f"""set -euo pipefail
WORK_TMP="$(mktemp -d "${{TMPDIR:-/tmp}}/s235_xsec_{stage_label}_XXXXXX")"
trap 'rm -rf "$WORK_TMP"' EXIT

SYST_NPZ="{bench_dir}/s235_syst_templates.npz"
if [[ ! -f "$SYST_NPZ" && -f "{bench_dir}/s235_level_b_syst/s235_syst_templates.npz" ]]; then
  SYST_NPZ="{bench_dir}/s235_level_b_syst/s235_syst_templates.npz"
fi
if [[ ! -f "$SYST_NPZ" ]]; then
  echo "FATAL: missing s235_syst_templates.npz in {bench_dir}" >&2
  exit 21
fi

STAGED_OV="$WORK_TMP/staged_s235_overlays"
STAGED_SYST="$WORK_TMP/s235_syst_templates_full.npz"
mkdir -p "$STAGED_OV"

python3 - "{m8_dir}" "$STAGED_OV" "$SYST_NPZ" "{bench_dir}/s235_syst_ml_domain_shift.npz" "$STAGED_SYST" "{soa_dir}" "{calib_json}" "{scores_s}" "{ml_gamma:.6f}" "{s232_s}" <<'PY'
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path("AnalysisZipFramework/scripts").resolve()))
import s231_unified_43st_bkg_engine as s231_bkg
import s233_benchmark_and_closure as s233_bc

m8_dir, staged_dir_s, syst_src_s, ml_dom_s, syst_dst_s, soa_dir_s, calib_s, scores_s, gamma_s, s232_dir_s = sys.argv[1:11]
m8_dir_p = Path(m8_dir)
staged_dir = Path(staged_dir_s)
stage_s232_from_m7 = not (bool(s232_dir_s) and Path(s232_dir_s).is_dir())

# 1. Ensure 35__ML_Domain_Shift & 30__ML_Domain_Shift are present in staged syst templates!
with np.load(syst_src_s, allow_pickle=False) as zs:
    syst_d = {{k: np.asarray(zs[k]) for k in zs.files}}
ml_dom_p = Path(ml_dom_s)
if ("35__ML_Domain_Shift" not in syst_d or "30__ML_Domain_Shift" not in syst_d) and ml_dom_p.is_file():
    with np.load(ml_dom_p, allow_pickle=False) as zm:
        for k in ("35__ML_Domain_Shift", "30__ML_Domain_Shift"):
            if k in zm.files:
                syst_d[k] = np.asarray(zm[k])
if "35__ML_Domain_Shift" not in syst_d or "30__ML_Domain_Shift" not in syst_d:
    raise RuntimeError("FAIL-CLOSED: 35/30__ML_Domain_Shift missing from s235_syst_templates.npz! Run Wave 4B-4 first.")
syst_d["blinding_leaked_data_2526"] = np.uint64(0)
syst_d["data_2526_sr_rows"] = np.uint64(0)
np.savez_compressed(syst_dst_s, **syst_d)

# 2. Load S231 SoA bundle for any_sr / is_pb_sideband / flags_s231 / dist_coll metadata join!
bundle = s231_bkg.load_s231_soa_and_scores(
    Path(soa_dir_s), Path(scores_s) if scores_s else None, Path(calib_s),
)
rule_c2 = s231_bkg.S231SchemeRule(scheme="C2")
wp_m8 = s233_bc.S233WorkingPoint(ml_gamma=0.0)
wp_m9 = s233_bc.S233WorkingPoint(ml_gamma=float(gamma_s))

SAMPLE_VAULT_GROUPS = {{
    "data": ("data_2224", "data_2526_cr", "data_raw25_cr"),
    "genie": ("mc_nom10", "mc_hs100", "mc_down", "mc_altg4", "mc_flux_chk"),
    "fluka": ("mc_fluka",),
    "nh": ("mc_nh",),
    "muongun": ("mc_muongun_slice",),
    "mfis": ("mc_mfis",),
    "calonu_nh": ("mc_calonu_nh",),
}}
S235_EXTRA_FIELDS = ("z_st0_actual_mm", "f_info_ideal", "rho_info", "f_info_m27_equiv", "sigma_kappa_ideal")
STANDALONE_SAMPLES = {{"mfis", "calonu_nh"}}

def _find_ov(prefix: str, vk: str):
    fname = f"s235_{{prefix}}_{{vk}}.npz"
    p_flat = m8_dir_p / fname
    if p_flat.is_file():
        return p_flat
    hits = sorted(m8_dir_p.glob(f"s235_{{prefix}}_*/{{fname}}"))
    return hits[0] if hits else None

def _slice_overlay_events_csr2(ov: dict, keep_ev_idx: np.ndarray) -> dict:
    \"\"\"Exact 2-level CSR event slicer preserving mt_evt_off (N_ev+1), per-track mt_* (N_trk),
    per-track mt_s123_off (N_trk, NO trailing sentinel), mt_s123_len (N_trk), & mt_s123_ids!\"\"\"
    keep_ev = np.asarray(keep_ev_idx, dtype=np.int64)
    n_ev = int(np.asarray(ov["uid64"]).size)
    out = {{}}
    has_mt = "mt_evt_off" in ov
    n_trk = 0
    trk_keep = np.zeros(0, dtype=np.int64)
    new_evt_off = None
    has_s123 = False
    new_s123_off = None
    new_s123_len = None
    new_s123_ids = None
    if has_mt:
        evt_off = np.asarray(ov["mt_evt_off"], dtype=np.int64)
        n_trk = int(evt_off[-1])
        new_evt_off = np.zeros(keep_ev.size + 1, dtype=evt_off.dtype)
        trk_slices = []
        cur_t = 0
        for j, ei in enumerate(keep_ev):
            lo, hi = int(evt_off[ei]), int(evt_off[ei + 1])
            if hi > lo:
                trk_slices.append(np.arange(lo, hi, dtype=np.int64))
                cur_t += (hi - lo)
            new_evt_off[j + 1] = cur_t
        trk_keep = np.concatenate(trk_slices) if trk_slices else np.zeros(0, dtype=np.int64)
        if all(k in ov for k in ("mt_s123_off", "mt_s123_len", "mt_s123_ids")):
            has_s123 = True
            s123_off = np.asarray(ov["mt_s123_off"], dtype=np.int64)
            s123_len = np.asarray(ov["mt_s123_len"], dtype=np.int64)
            s123_ids = np.asarray(ov["mt_s123_ids"])
            new_s123_off = np.zeros(trk_keep.size, dtype=ov["mt_s123_off"].dtype)
            new_s123_len = ov["mt_s123_len"][trk_keep]
            hit_slices = []
            cur_h = 0
            for j, ti in enumerate(trk_keep):
                h_lo = int(s123_off[ti])
                h_ln = int(s123_len[ti])
                new_s123_off[j] = cur_h
                if h_ln > 0:
                    hit_slices.append(np.arange(h_lo, h_lo + h_ln, dtype=np.int64))
                    cur_h += h_ln
            hit_keep = np.concatenate(hit_slices) if hit_slices else np.zeros(0, dtype=np.int64)
            new_s123_ids = s123_ids[hit_keep]

    for k, raw in ov.items():
        arr = np.asarray(raw)
        if k == "mt_evt_off" and has_mt:
            out[k] = new_evt_off
        elif k == "mt_s123_off" and has_s123:
            out[k] = new_s123_off
        elif k == "mt_s123_len" and has_s123:
            out[k] = new_s123_len
        elif k == "mt_s123_ids" and has_s123:
            out[k] = new_s123_ids
        elif arr.ndim == 0:
            out[k] = arr
        elif k.startswith("mt_") and has_mt and arr.shape[0] == n_trk:
            out[k] = arr[trk_keep]
        elif (not k.startswith("mt_")) and arr.shape[0] == n_ev:
            out[k] = arr[keep_ev]
        else:
            out[k] = arr
    out["blinding_leaked_data_2526"] = np.uint64(0)
    out["data_2526_sr_rows"] = np.uint64(0)
    return out

def _concat_overlays_csr_safe(paths: list) -> dict:
    parts = []
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            d = {{k: np.asarray(z[k]) for k in z.files}}
        for ck in ("blinding_leaked_data_2526", "data_2526_sr_rows"):
            if ck in d and int(np.asarray(d[ck]).reshape(-1)[0]) != 0:
                raise RuntimeError(f"BLINDING ABORT staging {{p}}: {{ck}} != 0")
        parts.append(d)
    if len(parts) == 1:
        parts[0]["blinding_leaked_data_2526"] = np.uint64(0)
        parts[0]["data_2526_sr_rows"] = np.uint64(0)
        return parts[0]

    common_keys = set(parts[0].keys())
    for d in parts[1:]:
        common_keys &= set(d.keys())

    full = {{}}
    # Level 1 CSR: mt_evt_off (length N_ev + 1 with trailing sentinel N_trk)
    if "mt_evt_off" in common_keys:
        offs = []
        base_trk = 0
        for d in parts:
            o = np.asarray(d["mt_evt_off"], dtype=np.int64)
            offs.append(o[:-1] + base_trk)
            base_trk += int(o[-1])
        full["mt_evt_off"] = np.concatenate(offs + [np.array([base_trk], dtype=np.int64)]).astype(parts[0]["mt_evt_off"].dtype)

    # Level 2 CSR: mt_s123_off (length N_trk, NO trailing sentinel!), shifted by cumulative len(mt_s123_ids)
    if all(k in common_keys for k in ("mt_s123_off", "mt_s123_len", "mt_s123_ids")):
        s_offs = []
        base_hits = 0
        for d in parts:
            so = np.asarray(d["mt_s123_off"], dtype=np.int64)
            s_offs.append(so + base_hits)
            base_hits += int(np.asarray(d["mt_s123_ids"]).size)
        full["mt_s123_off"] = np.concatenate(s_offs, axis=0).astype(parts[0]["mt_s123_off"].dtype)
        full["mt_s123_len"] = np.concatenate([np.asarray(d["mt_s123_len"]) for d in parts], axis=0)
        full["mt_s123_ids"] = np.concatenate([np.asarray(d["mt_s123_ids"]) for d in parts], axis=0)

    for k in sorted(common_keys):
        if k in full:
            continue
        a0 = np.asarray(parts[0][k])
        if a0.ndim == 0:
            if k in ("n_view7_blinded_dropped", "n_view67_blinded_dropped", "n_view6_blinded_dropped"):
                full[k] = np.uint64(sum(int(np.asarray(d[k]).item()) for d in parts))
            else:
                full[k] = a0
        else:
            full[k] = np.concatenate([np.asarray(d[k]) for d in parts], axis=0)

    uid_all = np.asarray(full["uid64"], dtype=np.uint64)
    _, uniq_idx = np.unique(uid_all, return_index=True)
    uniq_idx = np.sort(uniq_idx)
    if uniq_idx.size == uid_all.size:
        full["blinding_leaked_data_2526"] = np.uint64(0)
        full["data_2526_sr_rows"] = np.uint64(0)
        return full
    return _slice_overlay_events_csr2(full, uniq_idx)

for sname, vks in SAMPLE_VAULT_GROUPS.items():
    p_m8 = [p for vk in vks if (p := _find_ov("m8", vk)) is not None]
    p_m9 = [p for vk in vks if (p := _find_ov("m9", vk)) is not None]
    if not p_m8:
        continue
    ov_m8 = _concat_overlays_csr_safe(p_m8)
    ov_m9 = _concat_overlays_csr_safe(p_m9) if p_m9 else ov_m8

    if sname in STANDALONE_SAMPLES:
        np.savez_compressed(staged_dir / f"s235_m8_{{sname}}.npz", **ov_m8)
        np.savez_compressed(staged_dir / f"s235_m9_{{sname}}.npz", **ov_m9)
        continue

    soa_s = bundle["samples"].get(sname)
    if soa_s is None:
        np.savez_compressed(staged_dir / f"s235_m8_{{sname}}.npz", **ov_m8)
        np.savez_compressed(staged_dir / f"s235_m9_{{sname}}.npz", **ov_m9)
        continue
    soa_uid = np.asarray(soa_s["uid64"], dtype=np.uint64)
    soa_ord = np.argsort(soa_uid, kind="mergesort")
    soa_uid_s = soa_uid[soa_ord]

    def _align_to_soa(ov_in: dict):
        u = np.asarray(ov_in["uid64"], dtype=np.uint64)
        pos = np.searchsorted(soa_uid_s, u)
        ok = (pos < soa_uid_s.size) & (soa_uid_s[np.minimum(pos, soa_uid_s.size - 1)] == u)
        if not bool(np.all(ok)):
            keep = np.flatnonzero(ok)
            ov_in = _slice_overlay_events_csr2(ov_in, keep)
            u = np.asarray(ov_in["uid64"], dtype=np.uint64)
            pos = np.searchsorted(soa_uid_s, u)
        idx = soa_ord[pos]
        return ov_in, idx

    ov_m8, idx8 = _align_to_soa(ov_m8)
    ov_m9, idx9 = _align_to_soa(ov_m9)

    def _reconcile_data_blinding_conservative(ov_in: dict, idx_in: np.ndarray, tag: str):
        \"\"\"Fail-closed conservative real-data blinding reconciliation before build_s233_splice_overlay:
        1. Assert 0 invariant-flag mismatches between flags_s233 and paired flags_s231.
        2. Fail-closed assert 2025-2026 w12_0to1 rows have in_emax=0 on both flags, stream_tag in (2,3),
           and overall w12_0to1 fraction < 0.001; then conservatively clear ONLY 0->1 W1/W2 bits on flags_s233.
        3. Evaluate exact Guard v3.2 7-view check (incl. union Emax + bipartite t4_fwd/bwd/bi + t4_m8/m9/daf)
           on run > UNBLINDED_MAX_RUN and conservatively blind-drop any failing 25-26 CR rows via CSR slicer
           (asserting 0 Era-A rows, stream_tag in (2,3), and n_drop/n_2526 < 0.001), updating n_view7_blinded_dropped.
        \"\"\"
        if "flags_s233" not in ov_in or "flags_s231" not in soa_s:
            raise RuntimeError(f"FAIL-CLOSED BLINDING ABORT [{{tag}}]: missing flags_s233 or flags_s231")
        u32_all = np.uint32(0xFFFFFFFF)
        inv_mask = np.uint32(s233_bc.BLINDING_INVARIANT_FLAG_MASK)
        unlock_mask = np.uint32(s233_bc.BLINDING_UNLOCK_FLAG_MASK)
        emax_mask = np.uint32(s233_bc.FLAG_IN_UNION_EMAX)
        coll_mask = np.uint32(s233_bc.FLAG_IS_COLL)
        any_trk_mask = np.uint32(s233_bc.FLAG_ANY_TRACK_VIEW_MASK)

        f3 = np.array(ov_in["flags_s233"], dtype=np.uint32, copy=True)
        f1 = np.asarray(soa_s["flags_s231"], dtype=np.uint32)[idx_in]
        run_a = np.asarray(ov_in["run"], dtype=np.int64)
        st_a = np.asarray(ov_in["stream_tag"], dtype=np.int64)
        is_mc_a = np.asarray(ov_in["is_mc"], dtype=np.int64) != 0
        if bool(np.any(is_mc_a)):
            raise RuntimeError(f"FAIL-CLOSED BLINDING ABORT [{{tag}}]: is_mc != 0 row found in real data overlay")

        # 1. Zero invariant-flag mismatches on 100% of rows
        inv_diff = ((f3 ^ f1) & inv_mask) != 0
        if bool(np.any(inv_diff)):
            raise RuntimeError(
                f"FAIL-CLOSED BLINDING ABORT [{{tag}}]: {{int(np.count_nonzero(inv_diff))}} invariant flag mismatches"
            )

        # 2. Fail-closed assertions on 0->1 W1/W2 flips BEFORE touching a single bit
        not_f1 = u32_all ^ f1
        w12_0to1 = ((f3 & not_f1) & unlock_mask) != 0
        is_2526 = run_a > int(s233_bc.UNBLINDED_MAX_RUN)
        m_2526_0to1 = is_2526 & w12_0to1
        if bool(np.any(m_2526_0to1)):
            if bool(np.any((f1[m_2526_0to1] & emax_mask) != 0)):
                raise RuntimeError(f"FAIL-CLOSED BLINDING ABORT [{{tag}}]: 25-26 w12_0to1 row has f1 FLAG_IN_UNION_EMAX set")
            if bool(np.any((f3[m_2526_0to1] & emax_mask) != 0)):
                raise RuntimeError(f"FAIL-CLOSED BLINDING ABORT [{{tag}}]: 25-26 w12_0to1 row has f3 FLAG_IN_UNION_EMAX set")
            if not bool(np.all(np.isin(st_a[m_2526_0to1], (2, 3)))):
                raise RuntimeError(f"FAIL-CLOSED BLINDING ABORT [{{tag}}]: 25-26 w12_0to1 row outside CR stream_tag (2, 3)")
        n_tot = max(int(f3.size), 1)
        n_w12_0to1 = int(np.count_nonzero(w12_0to1))
        frac_w12 = n_w12_0to1 / n_tot
        if frac_w12 >= 0.001:
            raise RuntimeError(
                f"FAIL-CLOSED BLINDING ABORT [{{tag}}]: w12_0to1 fraction {{frac_w12:.6f}} >= 0.001 ({{n_w12_0to1}}/{{n_tot}})"
            )

        # 3. Conservatively clear ONLY 0->1 W1/W2 bits on flags_s233 (NO NEP-50 ~int!)
        clear_mask = unlock_mask & not_f1
        f3_clean = (f3 & (u32_all ^ clear_mask)).astype(np.uint32, copy=False)
        if bool(np.any(((f3_clean & unlock_mask) & not_f1) != 0)):
            raise RuntimeError(f"FAIL-CLOSED BLINDING ABORT [{{tag}}]: residual forged W1/W2 bit after clear")
        ov_out = dict(ov_in)
        ov_out["flags_s233"] = f3_clean
        n_era_a = int(np.count_nonzero(w12_0to1 & (~is_2526)))
        n_2526_cr = int(np.count_nonzero(m_2526_0to1))

        # 4. Exact Guard v3.2 7-view check on run > UNBLINDED_MAX_RUN (incl. union Emax, mt_* fwd/bwd/bi views,
        #    and newly-active 4ST views on orig-only rows lacking calibrated 4ST/3ST timing!)
        is_coll_a = (f3_clean & coll_mask) != 0
        is_w12_clean = (f3_clean & unlock_mask) != 0
        dt0_4_s = np.asarray(soa_s["dt0_4st"], dtype=np.float64)[idx_in] if "dt0_4st" in soa_s else np.full(f3.size, np.nan)
        dt1_4_s = np.asarray(soa_s["dt1_4st"], dtype=np.float64)[idx_in] if "dt1_4st" in soa_s else np.full(f3.size, np.nan)
        dt0_3_s = np.asarray(soa_s["dt0_3st"], dtype=np.float64)[idx_in] if "dt0_3st" in soa_s else np.full(f3.size, np.nan)
        dt1_3_s = np.asarray(soa_s["dt1_3st"], dtype=np.float64)[idx_in] if "dt1_3st" in soa_s else np.full(f3.size, np.nan)
        t3_v_s = (np.asarray(soa_s["t3_valid"], dtype=np.int64)[idx_in] != 0) if "t3_valid" in soa_s else np.zeros(f3.size, dtype=bool)
        has_4st_cal = (
            ((f1 & np.uint32(s231_bkg.FLAG_DOWN_VALID_4ST)) != 0)
            & ((f1 & np.uint32(s231_bkg.FLAG_VN0_CAL_VALID_4ST)) != 0)
            & ((f1 & np.uint32(s231_bkg.FLAG_VN1_CAL_VALID_4ST)) != 0)
            & np.isfinite(dt0_4_s) & np.isfinite(dt1_4_s)
        )
        has_3st_rec_cal = (
            t3_v_s & ((f1 & np.uint32(s231_bkg.FLAG_DOWN_VALID_3ST)) != 0)
            & np.isfinite(dt0_3_s) & np.isfinite(dt1_3_s)
        )
        no_cal_4st = (~has_4st_cal) & (~has_3st_rec_cal)
        cand_mask = is_2526 & is_coll_a & ((~is_w12_clean) | no_cal_4st)
        drop_mask = np.zeros(f3.size, dtype=bool)
        if bool(np.any(cand_mask)):
            cand_idx = np.flatnonzero(cand_mask)
            ov_c = _slice_overlay_events_csr2(ov_out, cand_idx)
            n_c = int(cand_idx.size)
            f1_c = f1[cand_idx]
            f3_c = f3_clean[cand_idx]
            v_dict = {{}}
            for vk_pfx, v_cands in (
                ("t4_daf_", ("daf_",)),
                ("t4_m8_", ("m8_", "daf_")),
                ("t4_m9_", ("m9_", "m8_", "daf_")),
            ):
                v_u8 = (s233_bc._col(ov_c, *(f"{{p}}valid" for p in v_cands), dtype=np.int64, default_val=0) != 0).astype(np.uint8)
                n3_c = np.maximum(s233_bc._col(ov_c, "n_3st", dtype=np.int32, default_val=1), np.int32(1))
                rm_s123 = s233_bc._col(ov_c, *(f"{{p}}r_max_s123" for p in v_cands), "t4_r_max_s123", "t3_r_max_s123", dtype=np.float32)
                r_ift_f = s233_bc._col(ov_c, *(f"{{p}}r_ift" for p in v_cands), dtype=np.float32)
                rm_all = s233_bc._col(ov_c, *(f"{{p}}r_max_all" for p in v_cands), "t4_r_max_all", dtype=np.float32)
                rm_all = np.where(np.isfinite(rm_all), rm_all, np.maximum(rm_s123, r_ift_f)).astype(np.float32)
                v_dict[f"{{vk_pfx}}valid"] = v_u8
                v_dict[f"{{vk_pfx}}long_tracks"] = np.where(v_u8 != 0, n3_c, np.int32(0))
                v_dict[f"{{vk_pfx}}r_max_s123"] = rm_s123
                v_dict[f"{{vk_pfx}}r_max_all"] = rm_all
                for suf in ("px0", "py0", "pz0", "x0", "y0", "z0", "x_vn", "y_vn", "x_v2", "y_v2"):
                    v_dict[f"{{vk_pfx}}{{suf}}"] = s233_bc._col(ov_c, *(f"{{p}}{{suf}}" for p in v_cands), dtype=np.float32)
            if "mt_evt_off" in ov_c:
                for pfx_m, cid_coll in (
                    ("t4_fwd_", s233_bc.COLL_CKF_4ST_FWD),
                    ("t4_bwd_", s233_bc.COLL_CKF_4ST_BWD),
                    ("t4_bi_", s233_bc.COLL_CKF_4ST_BI),
                ):
                    pr_c = s233_bc.pair_collection_across_events(ov_c, cid_coll)
                    mi_c = pr_c["matched4_mt_idx"]
                    v_ok_c = mi_c >= 0
                    px_c = s233_bc._safe_gather(np.asarray(ov_c["mt_px0"], dtype=np.float32), mi_c, np.float32(np.nan))
                    py_c = s233_bc._safe_gather(np.asarray(ov_c["mt_py0"], dtype=np.float32), mi_c, np.float32(np.nan))
                    pz_c = s233_bc._safe_gather(np.asarray(ov_c["mt_pz0"], dtype=np.float32), mi_c, np.float32(np.nan))
                    x0_c = s233_bc._safe_gather(np.asarray(ov_c["mt_x0"], dtype=np.float32), mi_c, np.float32(np.nan))
                    y0_c = s233_bc._safe_gather(np.asarray(ov_c["mt_y0"], dtype=np.float32), mi_c, np.float32(np.nan))
                    z0_c = s233_bc._safe_gather(np.asarray(ov_c["mt_z0"], dtype=np.float32), mi_c, np.float32(np.nan))
                    v_dict[f"{{pfx_m}}valid"] = v_ok_c.astype(np.uint8)
                    v_dict[f"{{pfx_m}}px0"], v_dict[f"{{pfx_m}}py0"], v_dict[f"{{pfx_m}}pz0"] = px_c, py_c, pz_c
                    v_dict[f"{{pfx_m}}x0"], v_dict[f"{{pfx_m}}y0"], v_dict[f"{{pfx_m}}z0"] = x0_c, y0_c, z0_c
                    x0_64, y0_64, z0_64 = x0_c.astype(np.float64), y0_c.astype(np.float64), z0_c.astype(np.float64)
                    px_64, py_64, pz_64 = px_c.astype(np.float64), py_c.astype(np.float64), pz_c.astype(np.float64)
                    ok_ext = (
                        v_ok_c & np.isfinite(x0_64) & np.isfinite(y0_64) & np.isfinite(z0_64)
                        & np.isfinite(px_64) & np.isfinite(py_64) & np.isfinite(pz_64)
                        & (pz_64 > 1.0e-6) & (z0_64 < -1500.0)
                    )
                    tx_64 = np.where(ok_ext, px_64 / np.where(ok_ext, pz_64, 1.0), np.nan)
                    ty_64 = np.where(ok_ext, py_64 / np.where(ok_ext, pz_64, 1.0), np.nan)
                    for p_tag, z_pl in (("vn", s233_bc.Z_VN_MM), ("v2", s233_bc.Z_V2_MM)):
                        dz_pl = z_pl - z0_64
                        v_dict[f"{{pfx_m}}x_{{p_tag}}"] = np.where(ok_ext, x0_64 + tx_64 * dz_pl, np.nan).astype(np.float32)
                        v_dict[f"{{pfx_m}}y_{{p_tag}}"] = np.where(ok_ext, y0_64 + ty_64 * dz_pl, np.nan).astype(np.float32)
                    v_dict[f"{{pfx_m}}r_max_s123"] = s233_bc._safe_gather(np.asarray(ov_c["mt_r_max_s123"], dtype=np.float32), mi_c, np.float32(np.nan))
                    v_dict[f"{{pfx_m}}r_max_all"] = s233_bc._safe_gather(np.asarray(ov_c["mt_r_max_all"], dtype=np.float32), mi_c, np.float32(np.nan))
                    v_dict[f"{{pfx_m}}long_tracks"] = np.where(v_ok_c, np.maximum(pr_c["n_4st_evt"].astype(np.int32), np.int32(1)), np.int32(0))
            in_emax_c = ((f3_c | f1_c) & emax_mask) != 0
            any_active_v_emax_c = np.zeros(n_c, dtype=bool)
            any_trk_c = np.zeros(n_c, dtype=bool)
            for pfx_v in s233_bc.SEVEN_VIEW_PREFIXES:
                act_v, in_em_v, has_v = s233_bc._view_in_emax_mask_v32(v_dict, pfx_v, n_c)
                if not has_v:
                    continue
                any_trk_c |= act_v
                any_active_v_emax_c |= in_em_v
            any_v_emax_c = any_active_v_emax_c | ((~any_trk_c) & ((f3_c & any_trk_mask) == 0))
            drop_mask[cand_idx] = np.where(~is_w12_clean[cand_idx], in_emax_c | any_v_emax_c, any_active_v_emax_c)

        if bool(np.any(drop_mask & (~is_2526))):
            raise RuntimeError(f"FAIL-CLOSED BLINDING ABORT [{{tag}}]: attempted to blind-drop Era-A row!")
        n_2526 = int(np.count_nonzero(is_2526))
        n_drop = int(np.count_nonzero(drop_mask))
        if n_drop > 0:
            if not bool(np.all(np.isin(st_a[drop_mask], (2, 3)))):
                raise RuntimeError(f"FAIL-CLOSED BLINDING ABORT [{{tag}}]: 25-26 blind-drop row outside CR stream_tag (2, 3)!")
            frac_drop = n_drop / max(n_2526, 1)
            if frac_drop >= 0.001:
                raise RuntimeError(
                    f"FAIL-CLOSED BLINDING ABORT [{{tag}}]: 25-26 blind-drop fraction {{frac_drop:.6f}} >= 0.001 ({{n_drop}}/{{n_2526}})"
                )
            keep_idx = np.flatnonzero(~drop_mask)
            prev_drop = int(np.asarray(ov_out.get("n_view7_blinded_dropped", 0)).item())
            ov_out = _slice_overlay_events_csr2(ov_out, keep_idx)
            ov_out["n_view7_blinded_dropped"] = np.uint64(prev_drop + n_drop)
            idx_out = idx_in[keep_idx]
        else:
            idx_out = idx_in
        tot_drop = int(np.asarray(ov_out.get("n_view7_blinded_dropped", 0)).item())
        print(
            f"[stage_xsec][blinding_reconcile][{{tag}}] w12_0to1_cleared={{n_w12_0to1}} "
            f"(n_era_a={{n_era_a}}, n_2526_cr={{n_2526_cr}}, frac={{frac_w12:.6f}}); "
            f"view7_2526_blind_dropped={{n_drop}}/{{n_2526}} (total_n_view7_blinded_dropped={{tot_drop}})"
        )
        return ov_out, idx_out

    if sname == "data":
        ov_m8, idx8 = _reconcile_data_blinding_conservative(ov_m8, idx8, "data_m8")
        ov_m9, idx9 = _reconcile_data_blinding_conservative(ov_m9, idx9, "data_m9")
    sc_s = (bundle.get("scores") or {{}}).get(sname)
    masks_s = s231_bkg.eval_scheme_masks(soa_s, rule_c2, sc_s, is_data=(sname == "data"))
    p3_all = np.asarray(masks_s["any_sr"], dtype=bool)
    pb_all = np.asarray(masks_s["cat_b2"], dtype=bool)
    meta8 = {{k: np.asarray(soa_s[k])[idx8] for k in ("flags_s231", "dist_coll") if k in soa_s}}
    meta9 = {{k: np.asarray(soa_s[k])[idx9] for k in ("flags_s231", "dist_coll") if k in soa_s}}

    def _cat_id_for(ov_x, wp_x, mode_x, p3_m, pb_m):
        n_x = int(np.asarray(ov_x["uid64"]).size)
        v = np.asarray(ov_x.get("daf_valid", np.zeros(n_x)), dtype=np.int64) != 0
        ne_arr = np.asarray(ov_x.get("m7_n_eff" if mode_x == "m7" else "n_eff", ov_x.get("n_eff", np.zeros(n_x))), dtype=np.float64)
        tax = s233_bc.classify_4class_lossless_taxonomy(
            p3_m, v, np.zeros(n_x, dtype=np.int64), np.where(v, 1.0, 0.0),
            ne_arr >= 0.5, s233_bc.evaluate_s233_cat_a_mask(ov_x, wp_x, apply_kinematics=True, model_mode=mode_x),
            pb_m, np.ones(n_x, dtype=np.float64),
        )
        return tax["cat_id"]

    cid_m8 = _cat_id_for(ov_m8, wp_m8, "gsf", p3_all[idx8], pb_all[idx8])
    cid_m9 = _cat_id_for(ov_m9, wp_m9, "m9", p3_all[idx9], pb_all[idx9])

    sp_m8 = s233_bc.build_s233_splice_overlay(
        ov_m8, cid_m8, scheme_tag="M8-Math", s231_meta=meta8, wp=wp_m8,
        pass_3st_base=p3_all[idx8], is_pb_sideband=pb_all[idx8], sample_name=sname,
    )
    if "92edaf0d-Bi__cat_id" not in sp_m8:
        raise RuntimeError(f"FAIL-CLOSED SPLICE AUDIT: missing 92edaf0d-Bi__cat_id on {{sname}} (CSR mt_* lost?)")
    sp_m9 = s233_bc.build_s233_splice_overlay(
        ov_m9, cid_m9, scheme_tag="M9-Hybrid", s231_meta=meta9, wp=wp_m9,
        pass_3st_base=p3_all[idx9], is_pb_sideband=pb_all[idx9], sample_name=sname,
    )
    # Preserve all 5 new Stage 235 fields on spliced overlays (Cure 1 rho_info!)
    for fk in S235_EXTRA_FIELDS:
        if fk in ov_m8:
            sp_m8[fk] = ov_m8[fk]
            sp_m8[f"M8-Math__{{fk}}"] = ov_m8[fk]
        if fk in ov_m9:
            sp_m9[fk] = ov_m9[fk]
            sp_m9[f"M9-Hybrid__{{fk}}"] = ov_m9[fk]
            sp_m9[f"M10-Opt__{{fk}}"] = ov_m9[fk]
    np.savez_compressed(staged_dir / f"s235_splice_M8_Math_{{sname}}.npz", **sp_m8)
    np.savez_compressed(staged_dir / f"s235_splice_M9_Hybrid_{{sname}}.npz", **sp_m9)
    np.savez_compressed(staged_dir / f"s235_splice_M10_Opt_{{sname}}.npz", **sp_m9)
    np.savez_compressed(staged_dir / f"s235_splice_92edaf0d_Bi_{{sname}}.npz", **sp_m8)
    if stage_s232_from_m7:
        cid_m7 = _cat_id_for(ov_m8, wp_m8, "m7", p3_all[idx8], pb_all[idx8])
        sp_m7 = s233_bc.build_s233_splice_overlay(
            ov_m8, cid_m7, scheme_tag="S232-Opt", s231_meta=meta8, wp=wp_m8,
            pass_3st_base=p3_all[idx8], is_pb_sideband=pb_all[idx8], sample_name=sname,
        )
        np.savez_compressed(staged_dir / f"s235_splice_S232_Opt_{{sname}}.npz", **sp_m7)
    print(f"[stage_xsec] Spliced {{sname}}: M8={{len(idx8)}}, M9={{len(idx9)}} events (s232_from_m7={{stage_s232_from_m7}})")
PY

EXTRA_XSEC_ARGS=(
  --soa-dir "{soa_dir}"
  --calib-json "{calib_json}"
  --overlay-dir "$STAGED_OV"
  --syst-templates-npz "$STAGED_SYST"
  --align-params-json "./extra_inputs/{align_name}"
  --cat-id-encoding s232_0_3
)
if [[ -n "{scores_s}" && -f "{scores_s}" ]]; then
  EXTRA_XSEC_ARGS+=(--scores-npz "{scores_s}")
fi
if [[ -n "{field_s}" && -f "{field_s}" ]]; then
  EXTRA_XSEC_ARGS+=(--field-npz "{field_s}")
fi
if [[ -n "{s232_s}" && -d "{s232_s}" ]]; then
  EXTRA_XSEC_ARGS+=(--s232-overlay-dir "{s232_s}")
fi
if [[ -f "{gate_p1_json}" ]]; then
  EXTRA_XSEC_ARGS+=(--gate-p1-json "{gate_p1_json}")
fi

mkdir -p "out/{stage_label}" "out/{stage_label}/plots"
python3 AnalysisZipFramework/scripts/s235_xsec_reintegration.py \\
  "${{EXTRA_XSEC_ARGS[@]}}" \\
  --n-toys 1000 \\
  --run-null-g4-test \\
  --device cuda_strict \\
  --out-dir "out/{stage_label}" {extra_clean}
python3 AnalysisZipFramework/scripts/s235_p4_plots.py \\
  --xsec-dir "out/{stage_label}" \\
  --out-dir "out/{stage_label}/plots"

# Fail-closed direct EOS copy to canonical workbook/stage235_study/{{xsec,plots}}/ (NO || true!)
mkdir -p "{xsec_eos}" "{plots_eos}"
for f in "out/{stage_label}"/*.json "out/{stage_label}"/*.tsv; do
  [[ -f "$f" ]] || continue
  bn="$(basename "$f")"
  tmp_dst="{xsec_eos}/.tmp_${{bn}}.$$.s235.tmp"
  cp -f "$f" "$tmp_dst"
  mv -f "$tmp_dst" "{xsec_eos}/$bn"
done
for f in "out/{stage_label}/plots"/*.pdf "out/{stage_label}/plots"/*.png "out/{stage_label}/plots"/*.json; do
  [[ -f "$f" ]] || continue
  bn="$(basename "$f")"
  tmp_dst="{plots_eos}/.tmp_${{bn}}.$$.s235.tmp"
  cp -f "$f" "$tmp_dst"
  mv -f "$tmp_dst" "{plots_eos}/$bn"
done"""


# ---------------------------------------------------------------------------
# 3. CLI Orchestrator
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Stage 235 Pillar 4 Post-Processing Condor Dispatcher (strictly via submit_timing_postproc_condor.py)"
    )
    ap.add_argument(
        "--wave",
        required=True,
        choices=[
            "m8_full_13vaults",
            "level_b_syst_shifts",
            "ml_train_gpu",
            "m9_hybrid_rescore",
            "xsec_reintegration",
        ],
    )
    ap.add_argument("--engine-bin", type=Path, default=DEFAULT_ENGINE_BIN)
    ap.add_argument("--manifest-json", type=Path, default=DEFAULT_MANIFEST_JSON)
    ap.add_argument("--align-params-json", type=Path, default=DEFAULT_ALIGN_PARAMS_JSON)
    ap.add_argument("--gate-p1-json", type=Path, default=DEFAULT_GATE_P1_JSON)
    ap.add_argument("--soa-dir", type=Path, default=DEFAULT_SOA_DIR)
    ap.add_argument("--calib-json", type=Path, default=DEFAULT_CALIB_JSON)
    ap.add_argument("--scores-npz", type=Path, default=None)
    ap.add_argument("--field-npz", type=Path, default=None)
    ap.add_argument("--s232-overlay-dir", type=Path, default=None)
    ap.add_argument("--override-scheme", default="", choices=["", "B", "C", "D"])
    ap.add_argument("--study-root", type=Path, default=DEFAULT_OUT_STUDY)
    ap.add_argument("--condor-w4b-dir", type=Path, default=DEFAULT_CONDOR_W4B)
    ap.add_argument("--condor-w4c-dir", type=Path, default=DEFAULT_CONDOR_W4C)
    ap.add_argument("--ml-gamma", type=float, default=0.50)
    ap.add_argument("--ml-extra-args", default="")
    ap.add_argument("--xsec-extra-args", default="")
    ap.add_argument("--schedd", default="auto")
    ap.add_argument("--flavour", default="", choices=["", "microcentury", "longlunch", "workday"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--wait", action="store_true")
    return ap


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()

    engine_bin = args.engine_bin.expanduser()
    manifest_json = args.manifest_json.expanduser()
    align_params_json = args.align_params_json.expanduser()
    gate_p1_json = args.gate_p1_json.expanduser()
    soa_dir = args.soa_dir.expanduser()
    calib_json = args.calib_json.expanduser()
    scores_npz = args.scores_npz.expanduser() if args.scores_npz is not None else None
    field_npz = args.field_npz.expanduser() if args.field_npz is not None else None
    s232_overlay_dir = args.s232_overlay_dir.expanduser() if args.s232_overlay_dir is not None else None
    study_root = args.study_root.expanduser()
    condor_w4b_dir = args.condor_w4b_dir.expanduser()
    condor_w4c_dir = args.condor_w4c_dir.expanduser()

    flavour = args.flavour if args.flavour else ("workday" if args.wave == "ml_train_gpu" else "longlunch")
    scheme, cov_key, yets_sigma = _resolve_align_cov_key(
        gate_p1_json, args.override_scheme, dry_run=bool(args.dry_run)
    )
    receipts: list[dict[str, Any]] = []

    if args.wave in ("m8_full_13vaults", "level_b_syst_shifts", "m9_hybrid_rescore"):
        req_files = [engine_bin, manifest_json, align_params_json]
        if args.wave in ("level_b_syst_shifts", "m9_hybrid_rescore"):
            req_files.extend([soa_dir / "s231_soa_manifest.json", calib_json])
        if not args.dry_run:
            for req_f in req_files:
                if not req_f.is_file():
                    raise FileNotFoundError(f"Missing required input for {args.wave}: {req_f}")
        extra_inputs = [p for p in (engine_bin, manifest_json, align_params_json) if p.exists()]
    elif args.wave == "ml_train_gpu":
        need_eng = "--gamma-scan-root" in shlex.split(args.ml_extra_args or "")
        if need_eng and not args.dry_run and not engine_bin.is_file():
            raise FileNotFoundError(f"Missing required engine binary for ml_train_gpu gamma scan: {engine_bin}")
        extra_inputs = [engine_bin] if (need_eng and engine_bin.exists()) else []
    else:  # xsec_reintegration
        if not args.dry_run:
            for req_f in (align_params_json, soa_dir / "s231_soa_manifest.json", calib_json):
                if not req_f.is_file():
                    raise FileNotFoundError(f"Missing required input for xsec_reintegration: {req_f}")
            syst_cands = (
                study_root / "bench" / "s235_syst_templates.npz",
                study_root / "bench" / "s235_level_b_syst" / "s235_syst_templates.npz",
            )
            if not any(p.is_file() for p in syst_cands):
                raise FileNotFoundError(f"Missing required s235_syst_templates.npz in {[str(p) for p in syst_cands]}")
            if scores_npz is not None and not scores_npz.is_file():
                raise FileNotFoundError(f"Missing --scores-npz: {scores_npz}")
            if field_npz is not None and not field_npz.is_file():
                raise FileNotFoundError(f"Missing --field-npz: {field_npz}")
            if s232_overlay_dir is not None and not s232_overlay_dir.is_dir():
                raise FileNotFoundError(f"Missing --s232-overlay-dir: {s232_overlay_dir}")
        extra_inputs = [align_params_json] if align_params_json.exists() else []

    if args.wave == "m8_full_13vaults":
        for label, vkeys in M8_VAULT_CHUNKS:
            st_name = f"s235_m8_{label}"
            cmd_str = _build_m8_chunk_cmd(
                st_name, vkeys, cov_key, study_root / "m8", cpus=8,
                engine_name=engine_bin.name, manifest_name=manifest_json.name, align_name=align_params_json.name,
            )
            receipts.append(
                _invoke_submit_timing_postproc(
                    stage_name=st_name,
                    stage_dir=condor_w4b_dir / st_name,
                    out_base=study_root / "m8",
                    cpus=8,
                    gpus=0,
                    memory_mb=16384,
                    disk_mb=12288,
                    flavour=flavour,
                    schedd=args.schedd,
                    extra_inputs=extra_inputs,
                    custom_cmd=cmd_str,
                    dry_run=bool(args.dry_run),
                    wait=False,
                )
            )
        if args.wait and not args.dry_run:
            _wait_for_condor_receipts(receipts)
    elif args.wave == "level_b_syst_shifts":
        st_name = "s235_level_b_syst"
        cmd_str = _build_level_b_syst_cmd(
            st_name, scheme, cov_key, yets_sigma, soa_dir, calib_json, scores_npz, study_root / "bench", cpus=8,
            engine_name=engine_bin.name, manifest_name=manifest_json.name, align_name=align_params_json.name,
        )
        receipts.append(
            _invoke_submit_timing_postproc(
                stage_name=st_name,
                stage_dir=condor_w4b_dir / st_name,
                out_base=study_root / "bench",
                cpus=8,
                gpus=0,
                memory_mb=16384,
                disk_mb=12288,
                flavour=flavour,
                schedd=args.schedd,
                extra_inputs=extra_inputs,
                custom_cmd=cmd_str,
                dry_run=bool(args.dry_run),
                wait=bool(args.wait),
            )
        )
    elif args.wave == "ml_train_gpu":
        st_name = "s235_ml_train_gpu"
        cmd_str = _build_ml_train_gpu_cmd(
            st_name, study_root / "m8", study_root / "ml", args.ml_extra_args,
            engine_name=engine_bin.name,
        )
        receipts.append(
            _invoke_submit_timing_postproc(
                stage_name=st_name,
                stage_dir=condor_w4b_dir / st_name,
                out_base=study_root / "ml",
                cpus=4,
                gpus=1,
                memory_mb=16384,
                disk_mb=12288,
                flavour=flavour,
                schedd=args.schedd,
                extra_inputs=extra_inputs,
                custom_cmd=cmd_str,
                dry_run=bool(args.dry_run),
                wait=bool(args.wait),
            )
        )
    elif args.wave == "m9_hybrid_rescore":
        for label, vkeys in M9_VAULT_CHUNKS:
            st_name = f"s235_m9_{label}"
            cmd_str = _build_m9_rescore_chunk_cmd(
                st_name, vkeys, study_root / "ml", study_root / "m8", study_root / "bench",
                soa_dir, calib_json, scores_npz, cov_key, float(args.ml_gamma), study_root / "m8", cpus=8,
                engine_name=engine_bin.name, manifest_name=manifest_json.name, align_name=align_params_json.name,
            )
            receipts.append(
                _invoke_submit_timing_postproc(
                    stage_name=st_name,
                    stage_dir=condor_w4b_dir / st_name,
                    out_base=study_root / "m8",
                    cpus=8,
                    gpus=0,
                    memory_mb=16384,
                    disk_mb=12288,
                    flavour=flavour,
                    schedd=args.schedd,
                    extra_inputs=extra_inputs,
                    custom_cmd=cmd_str,
                    dry_run=bool(args.dry_run),
                    wait=False,
                )
            )
        if args.wait and not args.dry_run:
            _wait_for_condor_receipts(receipts)
    elif args.wave == "xsec_reintegration":
        st_name = "s235_xsec_reintegration"
        cmd_str = _build_xsec_reintegration_cmd(
            st_name, study_root, soa_dir, calib_json, scores_npz, field_npz,
            s232_overlay_dir, gate_p1_json, float(args.ml_gamma), args.xsec_extra_args,
            align_name=align_params_json.name,
        )
        receipts.append(
            _invoke_submit_timing_postproc(
                stage_name=st_name,
                stage_dir=condor_w4c_dir / st_name,
                out_base=study_root / "xsec",
                cpus=4,
                gpus=1,
                memory_mb=16384,
                disk_mb=12288,
                flavour=flavour,
                schedd=args.schedd,
                extra_inputs=extra_inputs,
                custom_cmd=cmd_str,
                dry_run=bool(args.dry_run),
                wait=bool(args.wait),
            )
        )

    out_receipt = {
        "wave": args.wave,
        "winning_scheme": scheme,
        "apply_yets_sigma_mm": yets_sigma,
        "align_cov_key": cov_key,
        "flavour": flavour,
        "dispatched_via": str(SUBMIT_TIMING_POSTPROC),
        "n_jobs": len(receipts),
        "dry_run": bool(args.dry_run),
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "jobs": receipts,
    }
    receipt_dir = condor_w4c_dir if args.wave == "xsec_reintegration" else condor_w4b_dir
    _write_json_atomic(receipt_dir / f"receipt_{args.wave}.json", out_receipt)
    print(json.dumps(out_receipt, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
