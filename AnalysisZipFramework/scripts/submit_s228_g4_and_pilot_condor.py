#!/usr/bin/env python3
"""
submit_s228_g4_and_pilot_condor.py — Stage 228 WP1b HTCondor Submitter,
Single-Core Merger (`hadd -f509`), and EOS Temp Cleaner (Strictly MC-Only).

Modes (`--mode`):
  1. g4_slab    : Standalone Geant4 11.4.0 slab kernel (Env A LCG_109, bigbird18,
                  microcentury, 1.5 GB RAM, 50 jobs x 500k = 25M muons across 4 variants).
  2. mfis_pilot : Targeted MFIS Calypso pilot (Env C -> Env A, bigbird11, workday,
                  3.8 GB RAM, 48 jobs x 2k = 96k: 24 TI12MC04 run 291001 +
                  24 TI12MCCaloNu run 291002; canary 2 x 200 gate required).
  3. e4st       : Dual 3ST + Stage 16B 4ST edge-muon mini-batch (Env C +
                  exp_stage16_kf_merge_fix overlay -> Env A, bigbird11, workday,
                  3.8 GB RAM, 10 jobs x 2k = 20k TI12MC04 run 291003; canary 1 x 200 gate).
"""

from __future__ import annotations

import os

for _k in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import hashlib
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
    DEFAULT_CONDOR_ROOT, LCG_CPU_VIEW_SETUP, build_condor_submit_cmd,
    build_condor_submit_env, format_condor_q_hint, resolve_condor_dir,
)

# ---------------------------------------------------------------------------
# 1. Locked Constants, MC-Only Lock & Fail-Closed Schedd Resolver
# ---------------------------------------------------------------------------

REPO_DIR = Path("/eos/home-x/xcheng/FASER/nu_muAnalysis")
DEFAULT_CACHE_DIR = Path("/tmp/xcheng_s228_cache")
DEFAULT_G4_BIN = REPO_DIR / "build_s228" / "s228_g4_slab_kernel"
DEFAULT_PROPOSAL_NPZ = DEFAULT_CACHE_DIR / "mfis_proposal.npz"

ASETUP_FASER = "/eos/home-x/xcheng/FASER/calypso/asetup.faser"
TIER3_CALYPSO_RUN = (
    "/eos/home-x/xcheng/FASER/geoRotation_test_results/"
    "sazhang_combined_mr/builds/feat_georotation_tracking_mr/run"
)
STAGE16_OVERLAY_RUN = (
    "/eos/home-x/xcheng/FASER/geoRotation_test_results/"
    "stage16_matrix/builds/exp_stage16_kf_merge_fix/run"
)

EXCLUDED_SCHEDDS: frozenset[str] = frozenset({"bigbird20.cern.ch", "bigbird21.cern.ch"})
MAX_SCHEDD_DUTY = 0.85
ALLOWED_GEOMS: frozenset[str] = frozenset({"G4_SLAB", "TI12MC04", "TI12MCCaloNu"})
ALLOWED_RUNS: frozenset[int] = frozenset({0, 291001, 291002, 291003, 291901, 291902, 291903})

FORBIDDEN_DATA_TOKENS: tuple[str, ...] = (
    "data0/phys", "run3_physics_vault", "run3physicsvault", "/phys/",
    "/data22", "/data23", "/data24", "/data25", "/data26", "physics_main",
    "/2022/", "/2023/", "/2024/", "/2025/", "/2026/",
    "2022_", "2023_", "2024_", "2025_", "2026_", "faser-physics",
)

MODE_DEFAULTS: dict[str, dict[str, Any]] = {
    "g4_slab": {
        "condor_dir": DEFAULT_CONDOR_ROOT / "stage228_study" / "g4_slab",
        "eos_subdir": "ntuples/stage228_g4_tmp",
        "merged_full": "s228_g4_kernels.root", "merged_canary": "s228_g4_kernels_canary.root",
        "schedd_pref": "bigbird18.cern.ch", "memory_mb": 1500, "disk_gb": 2,
        "flavour": "microcentury", "needs_canary_gate": False,
    },
    "mfis_pilot": {
        "condor_dir": DEFAULT_CONDOR_ROOT / "stage228_study" / "mfis_pilot",
        "eos_subdir": "ntuples/stage228_pilot_tmp",
        "merged_full": "s228_mfis_pilot_merged.root", "merged_canary": "s228_mfis_pilot_canary_merged.root",
        "schedd_pref": "bigbird11.cern.ch", "memory_mb": 3800, "disk_gb": 12,
        "flavour": "workday", "needs_canary_gate": True,
    },
    "e4st": {
        "condor_dir": DEFAULT_CONDOR_ROOT / "stage228_study" / "e4st",
        "eos_subdir": "ntuples/stage228_e4st_tmp",
        "merged_full": "s228_e4st_merged.root", "merged_canary": "s228_e4st_canary_merged.root",
        "schedd_pref": "bigbird11.cern.ch", "memory_mb": 3800, "disk_gb": 12,
        "flavour": "workday", "needs_canary_gate": True,
    },
}

G4_VARIANTS: tuple[tuple[str, int, int], ...] = (
    ("ben_1052mm_W_muminus", 0, 20),
    ("fasernu_793p5mm_W_muminus", 1, 10),
    ("fasernu_793p5mm_W_muplus", 2, 10),
    ("calonu_400mm_muminus", 3, 10),
)

# Default defensive-mixture MFIS strata at z=-3200 mm (20/24 grazing + 4/24 uniform perimeter)
DEFAULT_MFIS_STRATA: tuple[dict[str, Any], ...] = (
    {"stratum_id": 0, "name": "grazing_left", "ang_mode": "box", "n_jobs_per_geom": 6,
     "xpos_mm": -155.0, "ypos_mm": -15.0, "zpos_mm": -3200.0, "r_min_mm": 0.0, "r_max_mm": 45.0,
     "tx0_rad": 0.042, "ty0_rad": 0.004, "half_tx_rad": 0.032, "half_ty_rad": 0.035,
     "sigma_theta_rad": 0.0, "min_e_gev": 25.0, "max_e_gev": 2000.0},
    {"stratum_id": 1, "name": "grazing_right", "ang_mode": "box", "n_jobs_per_geom": 6,
     "xpos_mm": 175.0, "ypos_mm": -15.0, "zpos_mm": -3200.0, "r_min_mm": 0.0, "r_max_mm": 45.0,
     "tx0_rad": -0.048, "ty0_rad": 0.004, "half_tx_rad": 0.032, "half_ty_rad": 0.035,
     "sigma_theta_rad": 0.0, "min_e_gev": 25.0, "max_e_gev": 2000.0},
    {"stratum_id": 2, "name": "grazing_top", "ang_mode": "box", "n_jobs_per_geom": 4,
     "xpos_mm": 5.0, "ypos_mm": 169.0, "zpos_mm": -3200.0, "r_min_mm": 0.0, "r_max_mm": 45.0,
     "tx0_rad": -0.002, "ty0_rad": -0.046, "half_tx_rad": 0.035, "half_ty_rad": 0.032,
     "sigma_theta_rad": 0.0, "min_e_gev": 25.0, "max_e_gev": 2000.0},
    {"stratum_id": 3, "name": "grazing_bottom", "ang_mode": "box", "n_jobs_per_geom": 4,
     "xpos_mm": 5.0, "ypos_mm": -211.0, "zpos_mm": -3200.0, "r_min_mm": 0.0, "r_max_mm": 45.0,
     "tx0_rad": -0.002, "ty0_rad": 0.056, "half_tx_rad": 0.035, "half_ty_rad": 0.032,
     "sigma_theta_rad": 0.0, "min_e_gev": 25.0, "max_e_gev": 2000.0},
    {"stratum_id": 4, "name": "defensive_unif_perim", "ang_mode": "iso_gauss", "n_jobs_per_geom": 4,
     "xpos_mm": 10.0, "ypos_mm": -21.0, "zpos_mm": -3200.0, "r_min_mm": 100.0, "r_max_mm": 260.0,
     "tx0_rad": 0.0, "ty0_rad": 0.0, "half_tx_rad": 0.0, "half_ty_rad": 0.0,
     "sigma_theta_rad": 0.065, "min_e_gev": 25.0, "max_e_gev": 2000.0},
)


def to_xrootd_url(path: str) -> str:
    if path.startswith("root://"):
        return path
    if path.startswith("/eos/home-") and len(path) > 12 and path[11] == "/":
        return f"root://eoshome-{path[10]}.cern.ch//eos/user/{path[10]}/{path[12:]}"
    if path.startswith("/eos/user/x/"):
        return f"root://eoshome-x.cern.ch/{path}"
    if path.startswith("/eos/user/"):
        return f"root://eosuser.cern.ch/{path}"
    if path.startswith("/eos/experiment/"):
        return f"root://eospublic.cern.ch/{path}"
    return path


def assert_no_forbidden_tokens(text: str, label: str) -> None:
    low = text.lower()
    for tok in FORBIDDEN_DATA_TOKENS:
        if tok in low:
            raise RuntimeError(f"BLINDING VIOLATION: forbidden token {tok!r} in {label}={text!r}")


def compute_job_config_hash(job: dict[str, Any]) -> str:
    keep = {k: v for k, v in job.items() if k != "config_hash"}
    return hashlib.sha256(json.dumps(keep, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def assert_mc_only_job(job: dict[str, Any]) -> None:
    mode = str(job.get("mode", ""))
    run = int(job["run"])
    if job.get("is_mc") is not True or run not in ALLOWED_RUNS:
        raise RuntimeError(f"BLINDING VIOLATION in job {job.get('job_id')!r}: is_mc={job.get('is_mc')} run={run}")
    if (mode == "g4_slab" and run != 0) or (mode != "g4_slab" and run == 0):
        raise RuntimeError(f"BLINDING VIOLATION: run={run} invalid for mode={mode!r} ({job.get('job_id')!r})")
    if str(job.get("geom", "")) not in ALLOWED_GEOMS or int(job.get("nevents", 0)) <= 0 or int(job.get("segment", -1)) < 0:
        raise RuntimeError(f"Invalid job spec in {job.get('job_id')!r}")
    for k, v in job.items():
        if isinstance(v, str):
            assert_no_forbidden_tokens(v, f"{job.get('job_id')}.{k}")


def assert_unique_seeds(jobs: list[dict[str, Any]]) -> None:
    ids, keys = set(), set()
    for j in jobs:
        jid, skey = str(j["job_id"]), str(j["rng_seed_key"])
        if jid in ids or skey in keys:
            raise RuntimeError(f"Duplicate job_id or rng_seed_key: {jid!r} / {skey!r}")
        ids.add(jid)
        keys.add(skey)


def _query_schedd_table(timeout_sec: int = 10) -> dict[str, tuple[float, float, float]]:
    cmd = ["condor_status", "-schedd", "-af", "Name", "TotalIdleJobs", "TotalRunningJobs", "RecentDaemonCoreDutyCycle"]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"FAIL-CLOSED SCHEDD CHECK: condor_status failed ({exc})") from exc
    if res.returncode != 0:
        raise RuntimeError(f"FAIL-CLOSED SCHEDD CHECK: condor_status rc={res.returncode}: {res.stderr.strip()}")
    table: dict[str, tuple[float, float, float]] = {}
    for line in res.stdout.splitlines():
        p = line.strip().split()
        if len(p) >= 4:
            try:
                idle, run, duty = float(p[1]), float(p[2]), float(p[3])
            except ValueError:
                continue
            if math.isfinite(idle) and math.isfinite(run) and math.isfinite(duty):
                table[p[0].lower()] = (idle, run, duty)
    if not table:
        raise RuntimeError("FAIL-CLOSED SCHEDD CHECK: empty condor_status table")
    return table


def pick_best_schedd_for_mode(requested: str, preferred: str, max_duty: float = MAX_SCHEDD_DUTY) -> str:
    excl_low = {s.lower() for s in EXCLUDED_SCHEDDS}
    excl_short = {s.split(".", 1)[0] for s in excl_low}
    table = _query_schedd_table()
    req = (requested or "auto").strip().lower()

    if req != "auto":
        if req == "default":
            try:
                r = subprocess.run(["condor_config_val", "SCHEDD_HOST"], capture_output=True, text=True, timeout=10)
            except (OSError, subprocess.SubprocessError) as exc:
                raise RuntimeError(f"FAIL-CLOSED SCHEDD CHECK: condor_config_val failed ({exc})") from exc
            req = r.stdout.strip().splitlines()[0].strip().lower() if r.returncode == 0 and r.stdout.strip() else ""
        fqdn = req if "." in req else f"{req}.cern.ch"
        if req in excl_low or fqdn in excl_low or req.split(".", 1)[0] in excl_short:
            raise RuntimeError(f"FAIL-CLOSED SCHEDD CHECK: refusing excluded schedd {req!r}")
        key = req if req in table else (fqdn if fqdn in table else "")
        if not key or not (0.0 <= table[key][2] < max_duty):
            raise RuntimeError(f"FAIL-CLOSED SCHEDD CHECK: {req!r} unavailable or duty >= {max_duty:.2f}")
        return key

    pref_low = preferred.lower()
    if pref_low in table and pref_low not in excl_low:
        idle, run, duty = table[pref_low]
        if idle >= 0.0 and run >= 0.0 and 0.0 <= duty < max_duty:
            return pref_low

    cands = sorted(
        (idle + 0.25 * run, duty, name)
        for name, (idle, run, duty) in table.items()
        if re.fullmatch(r"bigbird\d+\.cern\.ch", name)
        and name not in excl_low and name.split(".", 1)[0] not in excl_short
        and idle >= 0.0 and run >= 0.0 and 0.0 <= duty < max_duty
    )
    if not cands:
        raise RuntimeError(f"FAIL-CLOSED SCHEDD CHECK: no healthy non-excluded schedd (duty < {max_duty:.2f})")
    return cands[0][2]


# ---------------------------------------------------------------------------
# 2. Job Builders (g4_slab, mfis_pilot, e4st)
# ---------------------------------------------------------------------------

def _validate_and_finalize_strata(strata: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fail-closed validation of all MFIS proposal strata bounds, normalization, and sampler domain."""
    if not strata:
        raise ValueError("MFIS proposal strata list must be non-empty")
    seen_ids: set[int] = set()
    tot_jobs = 0
    out: list[dict[str, Any]] = []
    for raw in strata:
        s = dict(raw)
        sid = int(s["stratum_id"])
        if sid in seen_ids:
            raise ValueError(f"Duplicate MFIS stratum_id={sid}")
        seen_ids.add(sid)
        ang_mode = str(s.get("ang_mode", ""))
        if ang_mode not in ("box", "iso_gauss"):
            raise ValueError(f"Stratum {sid}: invalid ang_mode={ang_mode!r}")
        nj = int(s.get("n_jobs_per_geom", 0))
        if nj < 1:
            raise ValueError(f"Stratum {sid}: n_jobs_per_geom must be >= 1, got {nj}")
        tot_jobs += nj
        rmin, rmax = float(s["r_min_mm"]), float(s["r_max_mm"])
        emin, emax = float(s["min_e_gev"]), float(s["max_e_gev"])
        xpos, ypos, zpos = float(s["xpos_mm"]), float(s["ypos_mm"]), float(s["zpos_mm"])
        if not all(math.isfinite(x) for x in (rmin, rmax, emin, emax, xpos, ypos, zpos)):
            raise ValueError(f"Stratum {sid}: non-finite spatial/energy bound")
        if not (0.0 <= rmin < rmax):
            raise ValueError(f"Stratum {sid}: require 0 <= r_min < r_max, got [{rmin}, {rmax}]")
        if not (0.0 < emin < emax):
            raise ValueError(f"Stratum {sid}: require 0 < min_e < max_e, got [{emin}, {emax}]")
        if ang_mode == "box":
            tx0, ty0 = float(s["tx0_rad"]), float(s["ty0_rad"])
            htx, hty = float(s["half_tx_rad"]), float(s["half_ty_rad"])
            if not all(math.isfinite(x) for x in (tx0, ty0, htx, hty)) or htx <= 0.0 or hty <= 0.0:
                raise ValueError(f"Stratum {sid}: box requires finite half_tx/half_ty > 0")
            max_tx, max_ty = abs(tx0) + htx, abs(ty0) + hty
            if max_tx >= 0.5 * math.pi or max_ty >= 0.5 * math.pi or (math.sin(max_tx) ** 2 + math.sin(max_ty) ** 2) >= 1.0 - 1.0e-9:
                raise ValueError(f"Stratum {sid}: box exceeds unit-sphere domain (max_tx={max_tx}, max_ty={max_ty})")
            s.update({"tx0_rad": tx0, "ty0_rad": ty0, "half_tx_rad": htx, "half_ty_rad": hty, "sigma_theta_rad": 0.0})
        else:
            sig = float(s.get("sigma_theta_rad", 0.0))
            if not math.isfinite(sig) or not (0.0 < sig <= 0.3):
                raise ValueError(f"Stratum {sid}: iso_gauss requires 0 < sigma_theta_rad <= 0.3, got {sig}")
            s.update({"tx0_rad": 0.0, "ty0_rad": 0.0, "half_tx_rad": 0.0, "half_ty_rad": 0.0, "sigma_theta_rad": sig})
        s.update({"stratum_id": sid, "name": str(s.get("name", f"s{sid}")), "ang_mode": ang_mode,
                  "n_jobs_per_geom": nj, "xpos_mm": xpos, "ypos_mm": ypos, "zpos_mm": zpos,
                  "r_min_mm": rmin, "r_max_mm": rmax, "min_e_gev": emin, "max_e_gev": emax})
        out.append(s)
    if tot_jobs <= 0:
        raise ValueError("MFIS proposal sum(n_jobs_per_geom) must be > 0")
    for s in out:
        s["alpha"] = float(s["n_jobs_per_geom"]) / float(tot_jobs)
    return out


def compute_strata_hash(strata: list[dict[str, Any]]) -> str:
    return hashlib.sha256(json.dumps(strata, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def load_mfis_strata(proposal_npz: Path | None) -> list[dict[str, Any]]:
    strata = [dict(s) for s in DEFAULT_MFIS_STRATA]
    if proposal_npz is not None and proposal_npz.is_file():
        import numpy as np

        with np.load(proposal_npz, allow_pickle=False) as npz:
            if "strata_json" in npz:
                raw_obj = npz["strata_json"]
                loaded = json.loads(str(raw_obj.item()) if getattr(raw_obj, "ndim", 0) == 0 else str(raw_obj[0]))
                if not isinstance(loaded, list) or not loaded:
                    raise ValueError(f"Invalid strata_json in {proposal_npz}: expected non-empty list")
                strata = [dict(x) for x in loaded]
            elif "n_jobs_per_geom" in npz:
                alloc = [int(x) for x in npz["n_jobs_per_geom"]]
                if len(alloc) != len(strata) or sum(alloc) <= 0 or any(x < 1 for x in alloc):
                    raise ValueError(f"Invalid n_jobs_per_geom={alloc!r} in {proposal_npz} (expected len={len(strata)}, all >= 1)")
                for s, nj in zip(strata, alloc):
                    s["n_jobs_per_geom"] = nj
                if "ang_mode" in npz:
                    if len(npz["ang_mode"]) != len(strata):
                        raise ValueError(f"Invalid ang_mode length in {proposal_npz}")
                    for s, am in zip(strata, npz["ang_mode"]):
                        s["ang_mode"] = str(am)
                for key in ("xpos_mm", "ypos_mm", "zpos_mm", "r_min_mm", "r_max_mm",
                            "tx0_rad", "ty0_rad", "half_tx_rad", "half_ty_rad",
                            "sigma_theta_rad", "min_e_gev", "max_e_gev"):
                    if key in npz:
                        if len(npz[key]) != len(strata):
                            raise ValueError(f"Invalid {key} length in {proposal_npz}: {len(npz[key])} != {len(strata)}")
                        for s, val in zip(strata, npz[key]):
                            s[key] = float(val)
            else:
                raise ValueError(f"Unsupported proposal NPZ schema in {proposal_npz}: missing 'strata_json' or 'n_jobs_per_geom'")
    return _validate_and_finalize_strata(strata)


def _make_calypso_gun_job(
    job_id: str, mode: str, tag: str, run_id: int, seg: int, geom: str, nev: int,
    is_canary: bool, st: dict[str, Any], strata_hash: str, expected_overlay: str = "none",
) -> dict[str, Any]:
    job: dict[str, Any] = {
        "job_id": job_id, "mode": mode, "short_tag": tag, "run": run_id, "segment": seg,
        "geom": geom, "rng_seed_key": f"FaserMC-{tag}-{run_id:06d}-{seg:05d}-HITS.root",
        "nevents": nev, "is_mc": True, "is_canary": is_canary,
        "strata_hash": strata_hash, "expected_overlay": expected_overlay,
        "stratum_id": int(st["stratum_id"]), "stratum_name": str(st["name"]), "ang_mode": str(st["ang_mode"]),
        "xpos_mm": float(st["xpos_mm"]), "ypos_mm": float(st["ypos_mm"]), "zpos_mm": float(st["zpos_mm"]),
        "r_min_mm": float(st["r_min_mm"]), "r_max_mm": float(st["r_max_mm"]),
        "tx0_rad": float(st.get("tx0_rad", 0.0)), "ty0_rad": float(st.get("ty0_rad", 0.0)),
        "half_tx_rad": float(st.get("half_tx_rad", 0.0)), "half_ty_rad": float(st.get("half_ty_rad", 0.0)),
        "sigma_theta_rad": float(st.get("sigma_theta_rad", 0.045)),
        "min_e_gev": float(st["min_e_gev"]), "max_e_gev": float(st["max_e_gev"]),
    }
    job["config_hash"] = compute_job_config_hash(job)
    assert_mc_only_job(job)
    return job


def build_g4_jobs(*, is_canary: bool) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for var_name, v_idx, n_full in G4_VARIANTS:
        n_jobs, nev = (1, 5000) if is_canary else (n_full, 500_000)
        for seg in range(n_jobs):
            seed = (2289000 + v_idx * 100 + seg) if is_canary else (2280000 + v_idx * 1000 + seg)
            job: dict[str, Any] = {
                "job_id": f"{'canary_' if is_canary else ''}g4_{var_name}_j{seg:02d}",
                "mode": "g4_slab", "variant": var_name, "variant_idx": v_idx, "run": 0, "segment": seg,
                "geom": "G4_SLAB", "seed": seed, "rng_seed_key": f"g4_{var_name}_{seed}",
                "nevents": nev, "emin_gev": 1.0, "emax_gev": 4500.0, "is_mc": True, "is_canary": is_canary,
            }
            job["config_hash"] = compute_job_config_hash(job)
            assert_mc_only_job(job)
            jobs.append(job)
    assert_unique_seeds(jobs)
    return jobs


def build_mfis_jobs(
    *, is_canary: bool, proposal_npz: Path | None, calonu_fallback_mc04: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    strata = load_mfis_strata(proposal_npz)
    shash = compute_strata_hash(strata)
    cn_geom = "TI12MC04" if calonu_fallback_mc04 else "TI12MCCaloNu"
    jobs: list[dict[str, Any]] = []
    if is_canary:
        jobs.append(_make_calypso_gun_job("canary_mfis_mc04", "mfis_pilot", "S228MC", 291901, 0, "TI12MC04", 200, True, strata[0], shash))
        jobs.append(_make_calypso_gun_job("canary_mfis_calonu", "mfis_pilot", "S228CN", 291902, 0, cn_geom, 200, True, strata[min(1, len(strata) - 1)], shash))
    else:
        for glbl, tag, run_id, geom in (("mc04", "S228M4", 291001, "TI12MC04"), ("calonu", "S228CN", 291002, cn_geom)):
            seg = 0
            for st in strata:
                for _ in range(int(st["n_jobs_per_geom"])):
                    jobs.append(_make_calypso_gun_job(f"mfis_{glbl}_s{int(st['stratum_id'])}_seg{seg:02d}",
                                                      "mfis_pilot", tag, run_id, seg, geom, 2000, False, st, shash))
                    seg += 1
    assert_unique_seeds(jobs)
    return jobs, strata


def build_e4st_jobs(*, is_canary: bool, allow_tier3_fallback: bool = False) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    strata = _validate_and_finalize_strata([{
        "stratum_id": 0, "name": "e4st_edge_muon", "ang_mode": "iso_gauss", "n_jobs_per_geom": 10,
        "xpos_mm": 0.0, "ypos_mm": 0.0, "zpos_mm": -3200.0, "r_min_mm": 85.0, "r_max_mm": 135.0,
        "sigma_theta_rad": 0.045, "min_e_gev": 25.0, "max_e_gev": 1500.0,
    }])
    shash = compute_strata_hash(strata)
    exp_ov = "tier3_fallback" if allow_tier3_fallback else STAGE16_OVERLAY_RUN
    n_jobs, nev, run_id, tag = (1, 200, 291903, "S228E4C") if is_canary else (10, 2000, 291003, "S228E4")
    jobs = [_make_calypso_gun_job(f"{'canary_' if is_canary else ''}e4st_seg{s:02d}", "e4st", tag, run_id, s,
                                  "TI12MC04", nev, is_canary, strata[0], shash, expected_overlay=exp_ov)
            for s in range(n_jobs)]
    assert_unique_seeds(jobs)
    return jobs, strata


# ---------------------------------------------------------------------------
# 3. Embedded Compact Zstd-9 Reducer (Env A LCG_109; handles mfis_pilot & e4st)
# ---------------------------------------------------------------------------

REDUCER_SCRIPT_SRC = r'''#!/usr/bin/env python3
"""Env A (LCG_109) single-core compact Zstd-9 reducer for S228 mfis_pilot & e4st."""
from __future__ import annotations
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"
import argparse, json, math, time
from array import array
from pathlib import Path
import ROOT

MEV_TO_GEV, MU_MASS, SENTINEL = 1.0e-3, 0.1056583755, 1.0e5
ALLOWED_RUNS = {291001, 291002, 291003, 291901, 291902, 291903}
K_ST1, K_ST2, K_ST3 = 0x03F000, 0x000FC0, 0x00003F
NAN = float("nan")


def _sf(t, b, pres, d=NAN):
    if b not in pres: return d
    try:
        v = float(getattr(t, b))
        return v if math.isfinite(v) else d
    except Exception: return d


def _si(t, b, pres, d=0):
    if b not in pres: return d
    try: return int(getattr(t, b))
    except Exception: return d


def _vf(vec, i, d=NAN, extrap=False):
    if vec is None or i < 0 or i >= len(vec): return d
    try:
        v = float(vec[i])
        return d if (not math.isfinite(v) or (extrap and abs(v) >= SENTINEL)) else v
    except Exception: return d


def _vi(vec, i, d=0):
    if vec is None or i < 0 or i >= len(vec): return d
    try: return int(vec[i])
    except Exception: return d


def _pack_vn_status(s0: int, s1: int) -> int:
    out, fatal = 0, (1 << 3) | (1 << 6) | (1 << 7) | (1 << 8)
    for bit, st in ((0, s0), (1, s1)):
        if st in (0, 512): out |= 1 << bit
        if st >= 0 and (st & (1 << 2)): out |= 1 << (2 + bit)
        if st >= 0 and (st & (1 << 4)): out |= 1 << (4 + bit)
        if st >= 0 and (st & ~0x3FF) == 0 and (st & fatal) == 0: out |= 1 << (6 + bit)
    return out


def _enable_branches(t):
    has = lambda b: bool(t.GetBranch(b))
    if has("Veto10_raw_charge") or has("Veto20_charge") or has("Veto20_raw_charge"):
        vm = {"v10": "Veto10_raw_charge" if has("Veto10_raw_charge") else "Veto10_charge",
              "v11": "Veto11_raw_charge" if has("Veto11_raw_charge") else "",
              "v20": "Veto20_charge" if has("Veto20_charge") else "Veto20_raw_charge",
              "v21": "Veto21_charge" if has("Veto21_charge") else "Veto21_raw_charge",
              "v20t": "Veto20_localtime" if has("Veto20_localtime") else "Veto20_time",
              "v21t": "Veto21_localtime" if has("Veto21_localtime") else "Veto21_time"}
    elif has("VetoSt10_raw_charge") or has("VetoSt20_charge"):
        vm = {"v10": "VetoSt10_raw_charge", "v11": "VetoSt11_raw_charge" if has("VetoSt11_raw_charge") else "",
              "v20": "VetoSt20_charge" if has("VetoSt20_charge") else "VetoSt20_raw_charge",
              "v21": "VetoSt21_charge" if has("VetoSt21_charge") else "VetoSt21_raw_charge",
              "v20t": "VetoSt20_localtime", "v21t": "VetoSt21_localtime"}
    else:
        vm = {k: "" for k in ("v10", "v11", "v20", "v21", "v20t", "v21t")}
    needed = [
        "eventID", "longTracks", "nClusters0", "nClusters1", "nClusters2", "nClusters3",
        "Track_p0", "Track_px0", "Track_py0", "Track_pz0", "Track_p1", "Track_pz1",
        "Track_charge", "Track_nLayers", "Track_nDoF", "Track_Chi2", "Track_hitSet",
        "Track_InStation0", "Track_InStation1", "Track_InStation2", "Track_InStation3",
        "Track_r_atMaxRadius", "Track_X_atVetoNu", "Track_Y_atVetoNu", "Track_X_atVetoStation2",
        "Track_Y_atVetoStation2", "Track_X_atTrig", "Track_Y_atTrig", "Track_X_atStation1",
        "Track_Y_atStation1", "Track_X_atStation2", "Track_Y_atStation2", "Track_X_atStation3",
        "Track_Y_atStation3", "t_truthHitRatio", "t_pdg", "Track_t_pdg", "Track_truth_pdg",
        "truth_pdg", "truth_px", "truth_py", "truth_pz", "truth_E", "truth_prod_x", "truth_prod_y",
        "truth_prod_z", "truth_st1_x", "truth_st1_y", "truth_st2_x", "truth_st2_y", "truth_st3_x",
        "truth_st3_y", "VetoNu0_raw_charge", "VetoNu1_raw_charge", "VetoNu0_reduced_charge",
        "VetoNu1_reduced_charge", "VetoNu0_localtime", "VetoNu1_localtime", "VetoNu0_status",
        "VetoNu1_status", "VetoGm0_raw_charge", "VetoGm1_raw_charge", "VetoGm0_localtime",
        "VetoGm1_localtime", "Timing0_charge", "Timing1_charge", "Timing2_charge", "Timing3_charge",
        "Timing0_raw_charge", "Timing1_raw_charge", "Timing2_raw_charge", "Timing3_raw_charge",
        "Preshower0_charge", "Preshower1_charge", "Preshower0_raw_charge", "Preshower1_raw_charge",
        "Preshower0_localtime", "Preshower1_localtime", "Calo_total_E_EM", "CaloHi0_raw_charge",
        "CaloHi1_raw_charge", "CaloHi2_raw_charge", "CaloHi3_raw_charge", "Calo0_raw_charge",
        "Calo1_raw_charge", "Calo2_raw_charge", "Calo3_raw_charge",
    ] + [b for b in vm.values() if b]
    t.SetBranchStatus("*", 0)
    pres = {b for b in needed if has(b)}
    for b in pres: t.SetBranchStatus(b, 1)
    return pres, vm


def _lead_track(t, pres):
    p0v = t.Track_p0 if "Track_p0" in pres else None
    pz0v = t.Track_pz0 if "Track_pz0" in pres else p0v
    n = len(p0v) if p0v is not None else 0
    if n <= 0: return None
    has_st = all(f"Track_InStation{k}" in pres for k in (1, 2, 3))
    bi, best_pz = -1, -1.0e30
    for i in range(n):
        if has_st and not (int(t.Track_InStation1[i]) > 0 and int(t.Track_InStation2[i]) > 0 and int(t.Track_InStation3[i]) > 0):
            continue
        pz = float(pz0v[i]) if pz0v is not None else float(p0v[i])
        if math.isfinite(pz) and pz > best_pz:
            best_pz, bi = pz, i
    if bi < 0: return None
    hs, nh0 = 0, -1
    if "Track_hitSet" in pres and t.Track_hitSet is not None:
        raw = [int(t.Track_hitSet[j]) for j in range(len(t.Track_hitSet))]
        if len(raw) > n: raw = [h for h in raw if (h & K_ST1) and (h & K_ST2) and (h & K_ST3)]
        if len(raw) == n:
            hs, nh0 = raw[bi], bin((raw[bi] >> 18) & 0x3F).count("1")
    g = lambda b, ex=False: _vf(getattr(t, b) if b in pres else None, bi, extrap=ex)
    p0, px0, py0, pz0 = g("Track_p0") * MEV_TO_GEV, g("Track_px0") * MEV_TO_GEV, g("Track_py0") * MEV_TO_GEV, g("Track_pz0") * MEV_TO_GEV
    ndof, chi2 = g("Track_nDoF"), g("Track_Chi2")
    xvn, yvn, xift, yift = g("Track_X_atVetoNu", True), g("Track_Y_atVetoNu", True), g("Track_X_atVetoStation2", True), g("Track_Y_atVetoStation2", True)
    rmax = g("Track_r_atMaxRadius", True)
    rs = [math.hypot(g(f"Track_X_atStation{k}", True), g(f"Track_Y_atStation{k}", True)) for k in (1, 2, 3)]
    rmax_s123 = max(rs) if all(math.isfinite(x) for x in rs) else rmax
    tpdg = next((_vi(getattr(t, b), bi, 0) for b in ("t_pdg", "Track_t_pdg", "Track_truth_pdg") if b in pres), 0)
    return {
        "charge": _vi(t.Track_charge if "Track_charge" in pres else None, bi, 0),
        "n_layers": _vi(t.Track_nLayers if "Track_nLayers" in pres else None, bi, 0),
        "n_hits_st0": nh0, "in_st0": 1 if _vi(t.Track_InStation0 if "Track_InStation0" in pres else None, bi, 0) > 0 else 0,
        "hit_set": hs & 0xFFFFFFFF, "tpdg": tpdg, "thr": g("t_truthHitRatio"),
        "p0": p0, "pz0": pz0, "px0": px0, "py0": py0, "p1": g("Track_p1") * MEV_TO_GEV, "pz1": g("Track_pz1") * MEV_TO_GEV,
        "ndof": ndof, "chi2": chi2, "c2n": (chi2 / ndof) if (math.isfinite(chi2) and ndof > 0) else NAN,
        "theta": (1000.0 * math.atan2(math.hypot(px0, py0), pz0)) if (math.isfinite(px0) and math.isfinite(py0) and pz0 > 0) else NAN,
        "phi": math.atan2(py0, px0) if (math.isfinite(px0) and math.isfinite(py0)) else NAN,
        "rmax": rmax, "rmax_s123": rmax_s123,
        "rift": math.hypot(xift, yift) if (math.isfinite(xift) and math.isfinite(yift)) else NAN,
        "xift": xift, "yift": yift,
        "rvn": math.hypot(xvn, yvn) if (math.isfinite(xvn) and math.isfinite(yvn)) else NAN,
        "xvn": xvn, "yvn": yvn, "xtr": g("Track_X_atTrig", True), "ytr": g("Track_Y_atTrig", True),
    }


def _eval_density(st, vx, vy, tx, ty, th, e_gev):
    rmin, rmax = float(st["r_min_mm"]), float(st["r_max_mm"])
    r2 = (vx - float(st["xpos_mm"])) ** 2 + (vy - float(st["ypos_mm"])) ** 2
    if r2 < rmin * rmin - 1.0e-5 or r2 > rmax * rmax + 1.0e-5: return 0.0
    emin, emax = float(st["min_e_gev"]), float(st["max_e_gev"])
    if not (emin * (1.0 - 1.0e-6) <= e_gev <= emax * (1.0 + 1.0e-6)): return 0.0
    base = 0.5 / (math.pi * (rmax * rmax - rmin * rmin) * e_gev * math.log(emax / emin))
    if st["ang_mode"] == "box":
        htx, hty = float(st["half_tx_rad"]), float(st["half_ty_rad"])
        if abs(tx - float(st["tx0_rad"])) > htx + 1.0e-9 or abs(ty - float(st["ty0_rad"])) > hty + 1.0e-9: return 0.0
        return base / (4.0 * htx * hty)
    sig = float(st["sigma_theta_rad"])
    p_th = math.sqrt(2.0 / math.pi) / sig * math.exp(-0.5 * (th / sig) ** 2)
    return base * (p_th / (2.0 * math.pi)) * (math.cos(tx) * math.cos(ty)) / (max(math.sin(th), 1.0e-12) * max(math.cos(th), 1.0e-12))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["mfis_pilot", "e4st"])
    ap.add_argument("--job-json", required=True)
    ap.add_argument("--strata-json", required=True)
    ap.add_argument("--phys-3st", required=True)
    ap.add_argument("--phys-4st", default="")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--wall-s", type=float, default=0.0)
    ap.add_argument("--overlay-used", default="none")
    args = ap.parse_args()

    t0 = time.monotonic()
    job = json.loads(Path(args.job_json).read_text(encoding="utf-8"))
    strata = json.loads(Path(args.strata_json).read_text(encoding="utf-8"))
    if int(job["run"]) not in ALLOWED_RUNS or job.get("is_mc") is not True:
        raise RuntimeError("BLINDING VIOLATION in reducer")

    f3 = ROOT.TFile.Open(args.phys_3st, "READ")
    if not f3 or f3.IsZombie(): raise RuntimeError(f"Cannot open {args.phys_3st}")
    nt3 = f3.Get("nt")
    if not nt3: raise RuntimeError(f"Missing TTree 'nt' in {args.phys_3st}")
    pres3, vm3 = _enable_branches(nt3)
    n_ent = int(nt3.GetEntries())
    f4, nt4, pres4 = None, None, set()
    if args.mode == "e4st":
        f4 = ROOT.TFile.Open(args.phys_4st, "READ")
        if not f4 or f4.IsZombie(): raise RuntimeError(f"Cannot open {args.phys_4st}")
        nt4 = f4.Get("nt")
        if not nt4 or int(nt4.GetEntries()) != n_ent: raise RuntimeError("3ST/4ST entry mismatch")
        pres4, _ = _enable_branches(nt4)

    comp = int(ROOT.CompressionSettings(ROOT.RCompressionSetting.EAlgorithm.kZSTD, 9))
    fout = ROOT.TFile.Open(args.out_root, "RECREATE", "", comp)
    if not fout or fout.IsZombie(): raise RuntimeError(f"Cannot create {args.out_root}")
    ot = ROOT.TTree("s228_pilot" if args.mode == "mfis_pilot" else "s228_e4st", f"S228 {args.mode}")
    ib_n = ["run", "stratum_id", "is_calonu_geom", "is_canary", "segment", "truth_pdg", "has_truth_st",
            "longTracks", "has_lead_track", "charge", "n_layers", "n_hits_st0", "in_station0",
            "lead_trk_truth_pdg", "vn_status", "n_clusters0", "n_clusters1", "n_clusters2", "n_clusters3"]
    fb_n = ["truth_st1_x", "truth_st1_y", "truth_st2_x", "truth_st2_y", "truth_st3_x", "truth_st3_y",
            "truth_hit_ratio", "p0_gev", "pz0_gev", "px0_gev", "py0_gev", "p1_gev", "pz1_gev", "ndof",
            "chi2", "chi2_ndf", "theta_mrad", "phi_rad", "r_max", "r_ift", "x_ift", "y_ift", "r_vn",
            "x_vn", "y_vn", "x_trig", "y_trig", "q0_raw", "q1_raw", "q0_red", "q1_red", "dt0", "dt1",
            "gm0_q_raw", "gm1_q_raw", "gm0_dt_raw", "gm1_dt_raw", "v10_q_raw", "v11_q_raw", "v20_q",
            "v21_q", "tim_q_match", "ps0_q", "ps1_q", "calo_q_sum", "calo_e_em_gev", "dt_tof_ps_v2"]
    ub_n = ["hit_set"]
    if args.mode == "e4st":
        ib_n += ["longTracks_4st", "has_lead_4st", "charge_4st", "n_layers_4st", "n_hits_st0_4st", "in_st0_4st", "truth_pdg_4st"]
        fb_n += ["truth_hit_ratio_4st", "p0_4st", "pz0_4st", "ndof_4st", "chi2_ndf_4st", "theta_4st", "r_max_4st", "r_max_s123_4st", "r_ift_4st"]
        ub_n += ["hit_set_4st"]
    db_n = ["log_q_stratum", "log_q_mfis", "log_q_stratum_slope", "log_q_mfis_slope",
            "log_q_stratum_asin", "log_q_mfis_asin", "truth_e_gev", "truth_px_gev", "truth_py_gev",
            "truth_pz_gev", "truth_vx_mm", "truth_vy_mm", "truth_vz_mm",
            "truth_tx", "truth_ty", "truth_sx", "truth_sy"]
    ib, ub, lb, db, fb = ({k: array("i", [0]) for k in ib_n}, {k: array("I", [0]) for k in ub_n},
                          {"event_id": array("q", [0])}, {k: array("d", [0.0]) for k in db_n},
                          {k: array("f", [0.0]) for k in fb_n})
    for m, tc in ((ib, "I"), (ub, "i"), (lb, "L"), (db, "D"), (fb, "F")):
        for k, a in m.items(): ot.Branch(k, a, f"{k}/{tc}")

    L3_MAP = (("truth_hit_ratio", "thr"), ("p0_gev", "p0"), ("pz0_gev", "pz0"), ("px0_gev", "px0"),
              ("py0_gev", "py0"), ("p1_gev", "p1"), ("pz1_gev", "pz1"), ("ndof", "ndof"), ("chi2", "chi2"),
              ("chi2_ndf", "c2n"), ("theta_mrad", "theta"), ("phi_rad", "phi"), ("r_max", "rmax"),
              ("r_ift", "rift"), ("x_ift", "xift"), ("y_ift", "yift"), ("r_vn", "rvn"), ("x_vn", "xvn"),
              ("y_vn", "yvn"), ("x_trig", "xtr"), ("y_trig", "ytr"))
    L4_MAP = (("truth_hit_ratio_4st", "thr"), ("p0_4st", "p0"), ("pz0_4st", "pz0"), ("ndof_4st", "ndof"),
              ("chi2_ndf_4st", "c2n"), ("theta_4st", "theta"), ("r_max_4st", "rmax"),
              ("r_max_s123_4st", "rmax_s123"), ("r_ift_4st", "rift"))
    own_st = next((s for s in strata if int(s["stratum_id"]) == int(job["stratum_id"])), job)
    is_cn = 1 if job["geom"] == "TI12MCCaloNu" else 0
    n_l3 = n_l4 = n_qvn = n_tok0 = n_lt0 = n_nan_logq = 0

    for i in range(n_ent):
        nt3.GetEntry(i)
        ev_id = _si(nt3, "eventID", pres3, i)
        if nt4 is not None:
            nt4.GetEntry(i)
            ev_id4 = _si(nt4, "eventID", pres4, -1)
            if ev_id4 != ev_id:
                raise RuntimeError(f"3ST/4ST eventID mismatch at entry {i}: {ev_id} vs {ev_id4}")
        ib["run"][0], lb["event_id"][0], ib["stratum_id"][0] = int(job["run"]), ev_id, int(job["stratum_id"])
        ib["is_calonu_geom"][0], ib["is_canary"][0], ib["segment"][0] = is_cn, int(bool(job["is_canary"])), int(job["segment"])
        lt3 = _si(nt3, "longTracks", pres3, 0)
        ib["longTracks"][0] = lt3
        for k in range(4): ib[f"n_clusters{k}"][0] = _si(nt3, f"nClusters{k}", pres3, -1)

        pdgv = nt3.truth_pdg if "truth_pdg" in pres3 else None
        pidx = next((k for k in range(len(pdgv)) if abs(int(pdgv[k])) == 13), 0) if (pdgv is not None and len(pdgv) > 0) else 0
        tpdg = _vi(pdgv, pidx, 0)
        tpx, tpy, tpz = (_vf(getattr(nt3, b) if b in pres3 else None, pidx) * MEV_TO_GEV for b in ("truth_px", "truth_py", "truth_pz"))
        tp = math.sqrt(tpx * tpx + tpy * tpy + tpz * tpz) if all(math.isfinite(x) for x in (tpx, tpy, tpz)) else NAN
        te = _vf(nt3.truth_E if "truth_E" in pres3 else None, pidx) * MEV_TO_GEV
        if not math.isfinite(te) and math.isfinite(tp): te = math.hypot(tp, MU_MASS)
        tvx, tvy, tvz = (_vf(getattr(nt3, b) if b in pres3 else None, pidx, extrap=True) for b in ("truth_prod_x", "truth_prod_y", "truth_prod_z"))
        if lt3 == 0:
            n_lt0 += 1
            if abs(tpdg) == 13 and math.isfinite(tpz): n_tok0 += 1
        ttx = math.asin(max(-1.0, min(1.0, tpx / tp))) if (math.isfinite(tp) and tp > 0) else NAN
        tty = math.asin(max(-1.0, min(1.0, tpy / tp))) if (math.isfinite(tp) and tp > 0) else NAN
        tsx = (tpx / tpz) if (math.isfinite(tpx) and math.isfinite(tpz) and tpz > 0) else NAN
        tsy = (tpy / tpz) if (math.isfinite(tpy) and math.isfinite(tpz) and tpz > 0) else NAN
        tth = math.atan2(math.hypot(tpx, tpy), tpz) if (math.isfinite(tpz) and tpz > 0) else NAN
        ib["truth_pdg"][0] = tpdg
        for k, v in (("truth_e_gev", te), ("truth_px_gev", tpx), ("truth_py_gev", tpy), ("truth_pz_gev", tpz),
                     ("truth_vx_mm", tvx), ("truth_vy_mm", tvy), ("truth_vz_mm", tvz),
                     ("truth_tx", ttx), ("truth_ty", tty), ("truth_sx", tsx), ("truth_sy", tsy)):
            db[k][0] = v
        # Exact Jacobian |d(tx,ty)/d(sx,sy)| = cos^4(theta) / (cos(tx)*cos(ty)) converting asin-coords -> slope-coords (px/pz, py/pz)
        lqs_a = lqm_a = lqs_s = lqm_s = NAN
        if all(math.isfinite(x) for x in (tvx, tvy, ttx, tty, tth, te)):
            qs = _eval_density(own_st, tvx, tvy, ttx, tty, tth, te)
            qm = sum(float(s.get("alpha", 1.0 / len(strata))) * _eval_density(s, tvx, tvy, ttx, tty, tth, te) for s in strata)
            cos_th, cos_tx, cos_ty = math.cos(tth), math.cos(ttx), math.cos(tty)
            jac_a2s = (cos_th ** 4) / (cos_tx * cos_ty) if (cos_th > 0.0 and cos_tx > 0.0 and cos_ty > 0.0) else NAN
            if qs > 0.0 and qm > 0.0 and math.isfinite(jac_a2s) and jac_a2s > 0.0:
                log_jac = math.log(jac_a2s)
                lqs_a, lqm_a = math.log(qs), math.log(qm)
                lqs_s, lqm_s = lqs_a + log_jac, lqm_a + log_jac
        if not all(math.isfinite(x) for x in (lqs_a, lqm_a, lqs_s, lqm_s)):
            n_nan_logq += 1
        db["log_q_stratum_asin"][0], db["log_q_mfis_asin"][0] = lqs_a, lqm_a
        db["log_q_stratum_slope"][0], db["log_q_mfis_slope"][0] = lqs_s, lqm_s
        db["log_q_stratum"][0], db["log_q_mfis"][0] = lqs_s, lqm_s
        has_tst = all(f"truth_st{k}_x" in pres3 for k in (1, 2, 3))
        ib["has_truth_st"][0] = int(has_tst)
        for k in (1, 2, 3):
            fb[f"truth_st{k}_x"][0] = _vf(getattr(nt3, f"truth_st{k}_x") if has_tst else None, pidx, extrap=True)
            fb[f"truth_st{k}_y"][0] = _vf(getattr(nt3, f"truth_st{k}_y") if has_tst else None, pidx, extrap=True)

        l3 = _lead_track(nt3, pres3) if lt3 > 0 else None
        ib["has_lead_track"][0] = 1 if l3 else 0
        if l3:
            n_l3 += 1
            ib["charge"][0], ib["n_layers"][0], ib["n_hits_st0"][0], ib["in_station0"][0], ib["lead_trk_truth_pdg"][0] = l3["charge"], l3["n_layers"], l3["n_hits_st0"], l3["in_st0"], l3["tpdg"]
            ub["hit_set"][0] = l3["hit_set"]
            for d, s in L3_MAP: fb[d][0] = l3[s]
            y_trig = l3["ytr"]
        else:
            ib["charge"][0] = ib["n_layers"][0] = ib["n_hits_st0"][0] = ib["in_station0"][0] = ib["lead_trk_truth_pdg"][0] = ub["hit_set"][0] = 0
            for d, _ in L3_MAP: fb[d][0] = NAN
            y_trig = NAN

        q0r, q1r = _sf(nt3, "VetoNu0_raw_charge", pres3), _sf(nt3, "VetoNu1_raw_charge", pres3)
        fb["q0_raw"][0], fb["q1_raw"][0] = q0r, q1r
        fb["q0_red"][0], fb["q1_red"][0] = _sf(nt3, "VetoNu0_reduced_charge", pres3), _sf(nt3, "VetoNu1_reduced_charge", pres3)
        ib["vn_status"][0] = _pack_vn_status(_si(nt3, "VetoNu0_status", pres3, -1), _si(nt3, "VetoNu1_status", pres3, -1))
        v2ts = [x for x in (_sf(nt3, vm3["v20t"], pres3) if vm3["v20t"] else NAN, _sf(nt3, vm3["v21t"], pres3) if vm3["v21t"] else NAN) if math.isfinite(x)]
        v2tm = (sum(v2ts) / len(v2ts)) if v2ts else NAN
        for dk, bk in (("dt0", "VetoNu0_localtime"), ("dt1", "VetoNu1_localtime"), ("gm0_dt_raw", "VetoGm0_localtime"), ("gm1_dt_raw", "VetoGm1_localtime")):
            tv = _sf(nt3, bk, pres3)
            fb[dk][0] = (tv - v2tm) if (math.isfinite(tv) and math.isfinite(v2tm)) else NAN
        fb["gm0_q_raw"][0], fb["gm1_q_raw"][0] = _sf(nt3, "VetoGm0_raw_charge", pres3), _sf(nt3, "VetoGm1_raw_charge", pres3)
        fb["v10_q_raw"][0], fb["v11_q_raw"][0] = (_sf(nt3, vm3[k], pres3) if vm3[k] else NAN for k in ("v10", "v11"))
        v20q, v21q = (_sf(nt3, vm3[k], pres3) if vm3[k] else NAN for k in ("v20", "v21"))
        fb["v20_q"][0], fb["v21_q"][0] = v20q, v21q
        tqs = [_sf(nt3, f"Timing{k}_charge" if f"Timing{k}_charge" in pres3 else f"Timing{k}_raw_charge", pres3) for k in range(4)]
        tbot, ttop = tqs[0] + tqs[1], tqs[2] + tqs[3]
        tim_q = (ttop if y_trig > 20.0 else (tbot if y_trig < -20.0 else (ttop + tbot))) if math.isfinite(y_trig) else NAN
        fb["tim_q_match"][0] = tim_q
        ps0q = _sf(nt3, "Preshower0_charge" if "Preshower0_charge" in pres3 else "Preshower0_raw_charge", pres3)
        ps1q = _sf(nt3, "Preshower1_charge" if "Preshower1_charge" in pres3 else "Preshower1_raw_charge", pres3)
        fb["ps0_q"][0], fb["ps1_q"][0] = ps0q, ps1q
        psts = [x for x in (_sf(nt3, "Preshower0_localtime", pres3), _sf(nt3, "Preshower1_localtime", pres3)) if math.isfinite(x)]
        fb["dt_tof_ps_v2"][0] = ((sum(psts) / len(psts)) - v2tm) if (psts and math.isfinite(v2tm)) else NAN
        cp = "CaloHi" if "CaloHi0_raw_charge" in pres3 else "Calo"
        cv = [_sf(nt3, f"{cp}{k}_raw_charge", pres3) for k in range(4)]
        fb["calo_q_sum"][0] = sum(v for v in cv if math.isfinite(v)) if any(math.isfinite(v) for v in cv) else NAN
        ce = _sf(nt3, "Calo_total_E_EM", pres3)
        fb["calo_e_em_gev"][0] = (ce * MEV_TO_GEV) if math.isfinite(ce) else NAN
        if l3 and v20q > 40 and v21q > 40 and tim_q > 20 and ps0q > 2.5 and ps1q > 2.5 and q0r < 30 and q1r < 30: n_qvn += 1

        if nt4 is not None:
            lt4 = _si(nt4, "longTracks", pres4, 0)
            ib["longTracks_4st"][0] = lt4
            l4 = _lead_track(nt4, pres4) if lt4 > 0 else None
            ib["has_lead_4st"][0] = 1 if l4 else 0
            if l4:
                n_l4 += 1
                ib["charge_4st"][0], ib["n_layers_4st"][0], ib["n_hits_st0_4st"][0], ib["in_st0_4st"][0], ib["truth_pdg_4st"][0] = l4["charge"], l4["n_layers"], l4["n_hits_st0"], l4["in_st0"], l4["tpdg"]
                ub["hit_set_4st"][0] = l4["hit_set"]
                for d, s in L4_MAP: fb[d][0] = l4[s]
            else:
                ib["charge_4st"][0] = ib["n_layers_4st"][0] = ib["n_hits_st0_4st"][0] = ib["in_st0_4st"][0] = ib["truth_pdg_4st"][0] = ub["hit_set_4st"][0] = 0
                for d, _ in L4_MAP: fb[d][0] = NAN
        ot.Fill()

    fout.Write("", ROOT.TObject.kOverwrite)
    fout.Close(); f3.Close()
    if f4 is not None: f4.Close()

    summary = {
        "status": "ok", "mode": args.mode, "job_id": job["job_id"], "run": int(job["run"]),
        "geom": job["geom"], "stratum_id": int(job["stratum_id"]), "is_canary": bool(job["is_canary"]),
        "config_hash": job["config_hash"], "strata_hash": job.get("strata_hash", ""),
        "is_mc": True, "blinding_leaked_data": 0, "zero_xaods_on_eos": True,
        "overlay_used": args.overlay_used, "ang_coord_basis": "both_slope_and_arcsin",
        "log_q_mfis_alias_basis": "slope", "nevents": int(job["nevents"]),
        "n_gen": n_ent, "n_lead_3st": n_l3, "n_lead_4st": n_l4, "n_quiet_vn_raw30": n_qvn,
        "n_nan_logq": n_nan_logq,
        "frac_truth_ok_lt0": round(float(n_tok0) / float(n_lt0), 6) if n_lt0 > 0 else 1.0,
        "shard_size_mb": round(Path(args.out_root).stat().st_size / 1048576.0, 4),
        "wall_s": round(float(args.wall_s) + (time.monotonic() - t0), 3),
    }
    tmp = Path(args.out_json).with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, args.out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


# ---------------------------------------------------------------------------
# 4. Bundle, Worker Runners & HTCondor Submit Writer
# ---------------------------------------------------------------------------

def write_bundle(
    stage_dir: Path, mode: str, jobs: list[dict[str, Any]], *, g4_bin: Path | None = None, strata: list[dict[str, Any]] | None = None,
) -> Path:
    bsrc = stage_dir / "bundle_src"
    shutil.rmtree(bsrc, ignore_errors=True)
    bsrc.mkdir(parents=True, exist_ok=True)
    mpath = bsrc / "jobs_manifest.json"
    mpath.write_text(json.dumps(jobs, indent=2) + "\n", encoding="utf-8")
    bpath = stage_dir / "bundle.tar.gz"
    with tarfile.open(bpath, "w:gz") as tar:
        tar.add(mpath, arcname="jobs_manifest.json")
        if mode == "g4_slab":
            if g4_bin is None or not g4_bin.is_file():
                raise RuntimeError(f"Missing compiled Geant4 binary: {g4_bin}")
            tar.add(g4_bin, arcname="s228_g4_slab_kernel")
        else:
            rpath = bsrc / "reduce_s228_pilot_shard.py"
            rpath.write_text(REDUCER_SCRIPT_SRC, encoding="utf-8")
            rpath.chmod(0o755)
            tar.add(rpath, arcname="reduce_s228_pilot_shard.py")
            spath = bsrc / "strata.json"
            spath.write_text(json.dumps(strata or [], indent=2) + "\n", encoding="utf-8")
            tar.add(spath, arcname="strata.json")
    return bpath


def render_g4_runner(eos_tmp_root: Path) -> str:
    url = to_xrootd_url(str(eos_tmp_root)).rstrip("/")
    return f"""#!/usr/bin/env bash
set -euo pipefail
JOB_ID="$1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 XrdSecPROTOCOL=krb5,unix XRD_PARALLELEVTLOOP=1 XRD_SUBSTREAMSPERCHANNEL=1 XRD_STREAMTIMEOUT=600
unset XRD_READAHEAD
SCRATCH=$(mktemp -d "${{_CONDOR_SCRATCH_DIR:-/tmp}}/s228_g4_${{JOB_ID}}.XXXXXX")
trap 'cd / 2>/dev/null || true; rm -rf "$SCRATCH"' EXIT
tar -xzf bundle.tar.gz -C "$SCRATCH" && cd "$SCRATCH" && chmod +x ./s228_g4_slab_kernel
set --; set +eu; source "{LCG_CPU_VIEW_SETUP}"; set -eu
python3 - "$SCRATCH/jobs_manifest.json" "$JOB_ID" "$SCRATCH/job.env" <<'PY'
import json, shlex, sys
from pathlib import Path
j = {{x["job_id"]: x for x in json.loads(Path(sys.argv[1]).read_text())}}[sys.argv[2]]
assert j.get("is_mc") is True and j.get("mode") == "g4_slab"
lines = [f"{{k}}={{shlex.quote(str(v))}}" for k, v in (
    ("VARIANT", j["variant"]), ("NEV", j["nevents"]), ("SEG", j["segment"]), ("SEED", j["seed"]),
    ("EMIN", j["emin_gev"]), ("EMAX", j["emax_gev"]), ("CFG_HASH", j["config_hash"]), ("IS_CANARY", int(j["is_canary"])),
)]
Path(sys.argv[3]).write_text("\\n".join(lines) + "\\n")
PY
source "$SCRATCH/job.env"
OUT_ROOT="$SCRATCH/shard_${{JOB_ID}}.root"
OUT_JSON="$SCRATCH/${{JOB_ID}}_summary.json"
./s228_g4_slab_kernel --variant "$VARIANT" --nevents "$NEV" --job-id "$SEG" --seed "$SEED" \\
    --emin-gev "$EMIN" --emax-gev "$EMAX" --output "$OUT_ROOT" --summary-json "$OUT_JSON"
python3 - "$OUT_JSON" "$JOB_ID" "$CFG_HASH" "$IS_CANARY" "$OUT_ROOT" <<'PY'
import json, os, sys
from pathlib import Path
p = Path(sys.argv[1])
d = json.loads(p.read_text())
d.update({{"job_id": sys.argv[2], "config_hash": sys.argv[3], "is_canary": bool(int(sys.argv[4])),
           "geom": "G4_SLAB", "run": 0, "shard_size_mb": round(Path(sys.argv[5]).stat().st_size / 1048576.0, 4)}})
t = p.with_suffix(".json.tmp"); t.write_text(json.dumps(d, indent=2) + "\\n"); os.replace(t, p)
PY
xrdcp --retry 3 --silent --force --posc "$OUT_ROOT" "{url}/shards/shard_${{JOB_ID}}.root"
xrdcp --retry 3 --silent --force --posc "$OUT_JSON" "{url}/summaries/${{JOB_ID}}_summary.json"
"""


def render_calypso_runner(eos_tmp_root: Path, mode: str, *, allow_tier3_fallback: bool = False) -> str:
    url = to_xrootd_url(str(eos_tmp_root)).rstrip("/")
    allowed_csv = ",".join(str(r) for r in sorted(ALLOWED_RUNS - {0}))
    use_ov = "1" if mode == "e4st" else "0"
    allow_fb = "1" if allow_tier3_fallback else "0"
    mat_args = "--materialMap RotatedInput" if mode == "e4st" else ""
    return f"""#!/usr/bin/env bash
set -euo pipefail
JOB_ID="$1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CCACHE_DISABLE=1 XrdSecPROTOCOL=krb5,unix XRD_PARALLELEVTLOOP=1 XRD_SUBSTREAMSPERCHANNEL=1 XRD_STREAMTIMEOUT=600
unset XRD_READAHEAD
SCRATCH=$(mktemp -d "${{_CONDOR_SCRATCH_DIR:-/tmp}}/s228_{mode}_${{JOB_ID}}.XXXXXX")
trap 'cd / 2>/dev/null || true; rm -rf "$SCRATCH"' EXIT
tar -xzf bundle.tar.gz -C "$SCRATCH" && cd "$SCRATCH"

python3 - "$SCRATCH/jobs_manifest.json" "$JOB_ID" "$SCRATCH/job.json" "$SCRATCH/job.env" <<'PY'
import json, shlex, sys
from pathlib import Path
j = {{x["job_id"]: x for x in json.loads(Path(sys.argv[1]).read_text())}}[sys.argv[2]]
forbidden = {FORBIDDEN_DATA_TOKENS!r}
assert j.get("is_mc") is True and int(j["run"]) in {{{allowed_csv}}}
for k, v in j.items():
    if isinstance(v, str): assert not any(tok in v.lower() for tok in forbidden), f"BLINDING: {{k}}={{v}}"
Path(sys.argv[3]).write_text(json.dumps(j, indent=2) + "\\n")
keys = ("mode", "short_tag", "run", "segment", "geom", "nevents", "ang_mode", "xpos_mm", "ypos_mm",
        "zpos_mm", "r_min_mm", "r_max_mm", "tx0_rad", "ty0_rad", "half_tx_rad", "half_ty_rad",
        "sigma_theta_rad", "min_e_gev", "max_e_gev")
Path(sys.argv[4]).write_text("\\n".join(f"{{k.upper()}}={{shlex.quote(str(j[k]))}}" for k in keys) + "\\n")
PY
source "$SCRATCH/job.env"
SUB_DIR="$SCRATCH/work"; ENV_DIR="$SCRATCH/env"; mkdir -p "$SUB_DIR/tmp" "$ENV_DIR"

T0=$(python3 -c 'import time; print(f"{{time.monotonic():.6f}}")')
(
    set -euo pipefail
    export TMPDIR="$SUB_DIR/tmp"
    unset LD_LIBRARY_PATH PYTHONPATH PYTHONHOME CMAKE_PREFIX_PATH ATLAS_LOCAL_ROOT_BASE AtlasSetup WorkDir_DIR \\
          Calypso_DIR Athena_DIR CALIBPATH DATAPATH Calypso_SET_UP Calypso_EXTONLY_SET_UP Calypso_RELONLY_SET_UP \\
          WorkDir_SET_UP WorkDir_EXTONLY_SET_UP WorkDir_RELONLY_SET_UP \\
          FASER_ACTS_MATERIAL_MAP FASER_ACTS_UNROTATED_MATERIAL_MAP JOBOPTSEARCHPATH ROOT_INCLUDE_PATH XMLPATH ROOTSYS || true
    set --; set +eu
    export ATLAS_LOCAL_ROOT_BASE=/cvmfs/atlas.cern.ch/repo/ATLASLocalRootBase
    cd "$ENV_DIR"; ENV_RC=0
    source "${{ATLAS_LOCAL_ROOT_BASE}}/user/atlasLocalSetup.sh" --quiet > "$SUB_DIR/env.log" 2>&1 || ENV_RC=$?
    [[ $ENV_RC -eq 0 ]] && {{ source "${{AtlasSetup}}/scripts/asetup.sh" --input="{ASETUP_FASER}" Athena,24.0.41 >> "$SUB_DIR/env.log" 2>&1 || ENV_RC=$?; }}
    [[ $ENV_RC -eq 0 ]] && {{ source "{TIER3_CALYPSO_RUN}/setup.sh" >> "$SUB_DIR/env.log" 2>&1 || ENV_RC=$?; }}
    if [[ $ENV_RC -ne 0 ]]; then set -eu; tail -n 40 "$SUB_DIR/env.log" >&2 || true; exit "$ENV_RC"; fi
    RECO_BIN="{TIER3_CALYPSO_RUN}/bin"
    OV_ACTIVE="0"
    if [[ "{use_ov}" == "1" ]]; then
        if [[ "{allow_fb}" == "1" ]]; then
            echo "tier3_fallback" > "$SCRATCH/overlay.txt"
        elif [[ -f "{STAGE16_OVERLAY_RUN}/setup.sh" ]]; then
            unset WorkDir_SET_UP WorkDir_EXTONLY_SET_UP WorkDir_RELONLY_SET_UP || true
            source "{STAGE16_OVERLAY_RUN}/setup.sh" >> "$SUB_DIR/env.log" 2>&1 || ENV_RC=$?
            RECO_BIN="{STAGE16_OVERLAY_RUN}/bin"
            OV_ACTIVE="1"
            echo "{STAGE16_OVERLAY_RUN}" > "$SCRATCH/overlay.txt"
        else
            set -eu
            echo "ERROR: Stage 16B overlay missing: {STAGE16_OVERLAY_RUN}/setup.sh (pass --allow-tier3-fallback to override)" >&2
            exit 15
        fi
    else
        echo "none" > "$SCRATCH/overlay.txt"
    fi
    set -eu
    if [[ $ENV_RC -ne 0 ]]; then tail -n 40 "$SUB_DIR/env.log" >&2 || true; exit "$ENV_RC"; fi
    python3 - "{TIER3_CALYPSO_RUN}" "{STAGE16_OVERLAY_RUN}" "$OV_ACTIVE" <<'PY'
import os, sys, ParticleGun
from pathlib import Path
tpy = os.path.realpath(str(Path(sys.argv[1]) / "python")).rstrip("/")
ov_run, ov_active = sys.argv[2].rstrip("/"), sys.argv[3] == "1"
assert os.path.realpath(ParticleGun.__file__).startswith(tpy + "/"), f"Bad ParticleGun: {{ParticleGun.__file__}}"
ldp = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p]
pyp = [p for p in os.environ.get("PYTHONPATH", "").split(":") if p]
for p in ldp + pyp:
    assert "LCG_109" not in p and "base_9efc808c" not in p, f"Env C contamination: {{p!r}}"
if ov_active:
    ov_lib = os.path.realpath(str(Path(ov_run) / "lib")).rstrip("/")
    ov_py = os.path.realpath(str(Path(ov_run) / "python")).rstrip("/")
    for lib in ("libFaserActsGeometry.so", "libFaserActsGeometryLib.so", "libFaserActsKalmanFilter.so",
                "libNtupleDumper.so", "libTrkAlgorithms.so"):
        first = next((os.path.realpath(str(Path(d) / lib)) for d in ldp if (Path(d) / lib).is_file()), "")
        assert first.startswith(ov_lib + "/"), f"Overlay lib precedence failed for {{lib}}: {{first!r}}"
    for mod in ("FaserActsGeometry/ActsGeometryConfig.py", "FaserActsKalmanFilter/CKF2Config.py"):
        first = next((os.path.realpath(str(Path(d) / mod)) for d in pyp if (Path(d) / mod).is_file()), "")
        if (Path(ov_run) / "python" / mod).is_file():
            assert first.startswith(ov_py + "/"), f"Overlay PYTHONPATH failed for {{mod}}: {{first!r}}"
PY
    CALYPSO_BIN="{TIER3_CALYPSO_RUN}/bin"; cd "$SUB_DIR"
    ANG_ARGS=(--angle "$SIGMA_THETA_RAD")
    if [[ "$ANG_MODE" == "box" ]]; then
        python3 - "$SUB_DIR/ang_unit_box.root" <<'PY'
import sys, ROOT
f = ROOT.TFile.Open(sys.argv[1], "RECREATE")
h = ROOT.TH2D("h2_unit_box", "unit box", 1, -1.0, 1.0, 1, -1.0, 1.0)
h.SetBinContent(1, 1, 1.0); h.SetEntries(1); h.Write(); f.Close()
PY
        ANG_ARGS=(--ang_distr "$SUB_DIR/ang_unit_box.root:h2_unit_box:${{HALF_TX_RAD}}:${{HALF_TY_RAD}}:${{TX0_RAD}}:${{TY0_RAD}}")
    fi

    "${{CALYPSO_BIN}}/faser_particlegun.py" --geom "$GEOM" --run "$RUN" --segment "$SEGMENT" \\
        --file_length "$NEVENTS" --pid -13 13 --xpos "$XPOS_MM" --ypos "$YPOS_MM" --zpos "$ZPOS_MM" \\
        --radius "$R_MIN_MM" "$R_MAX_MM" "${{ANG_ARGS[@]}}" --sampler log --minE "$MIN_E_GEV" \\
        --maxE "$MAX_E_GEV" --short "$SHORT_TAG" > "$SUB_DIR/sim.log" 2>&1 || {{ tail -n 40 "$SUB_DIR/sim.log" >&2; exit 16; }}
    HITS_FILE=$(ls "$SUB_DIR"/*-HITS.root | head -n 1); [[ -s "$HITS_FILE" ]]

    rm -f "$SUB_DIR"/PoolFileCatalog.xml*
    "${{CALYPSO_BIN}}/faser_digi.py" "$HITS_FILE" --geom "$GEOM" > "$SUB_DIR/digi.log" 2>&1 || {{ tail -n 40 "$SUB_DIR/digi.log" >&2; exit 17; }}
    rm -f "$HITS_FILE"; RDO_FILE=$(ls "$SUB_DIR"/*-RDO.root | head -n 1); [[ -s "$RDO_FILE" ]]

    rm -f "$SUB_DIR"/PoolFileCatalog.xml*
    "${{RECO_BIN}}/faser_reco.py" "$RDO_FILE" --isMC --geom "$GEOM" --geometryRotation {mat_args} > "$SUB_DIR/reco.log" 2>&1 || {{ tail -n 40 "$SUB_DIR/reco.log" >&2; exit 18; }}
    if [[ "$MODE" == "e4st" ]]; then
        grep -Fq "GeometryRotation is: true" "$SUB_DIR/reco.log" || {{ tail -n 40 "$SUB_DIR/reco.log" >&2; exit 18; }}
    fi
    rm -f "$RDO_FILE"; XAOD_FILE=$(ls "$SUB_DIR"/*-xAOD.root | head -n 1); [[ -s "$XAOD_FILE" ]]

    rm -f "$SUB_DIR"/PoolFileCatalog.xml*
    "${{RECO_BIN}}/faser_ntuple_maker.py" "$XAOD_FILE" --isMC --geom "$GEOM" --geometryRotation {mat_args} \\
        --CKFTrackType backward --NoTrackFilt --outfile "$SUB_DIR/phys_3st.root" > "$SUB_DIR/ntup3.log" 2>&1 || {{ tail -n 40 "$SUB_DIR/ntup3.log" >&2; exit 19; }}
    [[ -s "$SUB_DIR/phys_3st.root" ]]
    if [[ "$MODE" == "e4st" ]]; then
        rm -f "$SUB_DIR"/PoolFileCatalog.xml*
        "${{RECO_BIN}}/faser_ntuple_maker.py" "$XAOD_FILE" --isMC --geom "$GEOM" --geometryRotation {mat_args} \\
            --CKFTrackType merge --useIFT --NoTrackFilt --outfile "$SUB_DIR/phys_4st.root" > "$SUB_DIR/ntup4.log" 2>&1 || {{ tail -n 40 "$SUB_DIR/ntup4.log" >&2; exit 20; }}
        grep -Fq "MergeTracksAlg::finalize()" "$SUB_DIR/ntup4.log" || {{ tail -n 40 "$SUB_DIR/ntup4.log" >&2; exit 20; }}
        [[ -s "$SUB_DIR/phys_4st.root" ]]
    fi
    rm -f "$XAOD_FILE" "$SUB_DIR"/PoolFileCatalog.xml* "$SUB_DIR/ang_unit_box.root"
    rm -rf "$SUB_DIR/tmp" "$ENV_DIR"
)
T1=$(python3 -c 'import time; print(f"{{time.monotonic():.6f}}")')
WALL_C=$(python3 -c 'import sys; print(f"{{float(sys.argv[2]) - float(sys.argv[1]):.3f}}")' "$T0" "$T1")
OVERLAY_USED=$(cat "$SCRATCH/overlay.txt" 2>/dev/null || echo "none")

(
    set -euo pipefail
    unset LD_LIBRARY_PATH PYTHONPATH PYTHONHOME CMAKE_PREFIX_PATH ATLAS_LOCAL_ROOT_BASE AtlasSetup WorkDir_DIR \\
          Calypso_DIR Athena_DIR CALIBPATH DATAPATH Calypso_SET_UP Calypso_EXTONLY_SET_UP Calypso_RELONLY_SET_UP \\
          WorkDir_SET_UP WorkDir_EXTONLY_SET_UP WorkDir_RELONLY_SET_UP \\
          FASER_ACTS_MATERIAL_MAP FASER_ACTS_UNROTATED_MATERIAL_MAP JOBOPTSEARCHPATH ROOT_INCLUDE_PATH XMLPATH ROOTSYS || true
    set --; set +eu; source "{LCG_CPU_VIEW_SETUP}"; set -eu
    OUT_ROOT="$SCRATCH/shard_${{JOB_ID}}.root"; OUT_JSON="$SCRATCH/${{JOB_ID}}_summary.json"
    EXTRA_4ST=(); [[ "$MODE" == "e4st" ]] && EXTRA_4ST=(--phys-4st "$SUB_DIR/phys_4st.root")
    python3 "$SCRATCH/reduce_s228_pilot_shard.py" --mode "$MODE" --job-json "$SCRATCH/job.json" \\
        --strata-json "$SCRATCH/strata.json" --phys-3st "$SUB_DIR/phys_3st.root" "${{EXTRA_4ST[@]}}" \\
        --out-root "$OUT_ROOT" --out-json "$OUT_JSON" --wall-s "$WALL_C" --overlay-used "$OVERLAY_USED"
    rm -f "$SUB_DIR/phys_3st.root" "$SUB_DIR/phys_4st.root"
    if find "$SCRATCH" \\( -name "*-HITS.root" -o -name "*-RDO.root" -o -name "*-xAOD.root" -o -name "phys_*.root" \\) | grep -q .; then
        echo "ERROR: Intermediate HITS/RDO/xAOD/PHYS file remained on scratch!" >&2; exit 25
    fi
    xrdcp --retry 3 --silent --force --posc "$OUT_ROOT" "{url}/shards/shard_${{JOB_ID}}.root"
    xrdcp --retry 3 --silent --force --posc "$OUT_JSON" "{url}/summaries/${{JOB_ID}}_summary.json"
)
"""


def write_condor_submit(
    stage_dir: Path, runner_name: str, pending: list[dict[str, Any]], *, memory_mb: int, disk_gb: int, flavour: str,
) -> Path:
    logs_dir = stage_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    args_file = stage_dir / "jobs.args"
    args_file.write_text("\n".join(str(j["job_id"]) for j in pending) + ("\n" if pending else ""), encoding="utf-8")
    sub_path = stage_dir / "condor.sub"
    sub_path.write_text(
        f"""universe = vanilla
initialdir = {stage_dir}
executable = /bin/bash
transfer_executable = False
arguments = {runner_name} $(job_id)
should_transfer_files = YES
when_to_transfer_output = ON_EXIT
transfer_input_files = {stage_dir / runner_name},{stage_dir / "bundle.tar.gz"}
transfer_output_files = ""
MY.SendCredential = True
requirements = (OpSysAndVer =?= "AlmaLinux9")
output = {logs_dir}/$(job_id)_$(ClusterId).out
error = {logs_dir}/$(job_id)_$(ClusterId).err
log = {logs_dir}/condor.log
request_cpus = 1
request_memory = {int(memory_mb)} MB
request_disk = {int(disk_gb) * 1024 * 1024}
+JobFlavour = "{flavour}"
max_retries = 2
queue job_id from {args_file}
""",
        encoding="utf-8",
    )
    return sub_path


# ---------------------------------------------------------------------------
# 5. Status, Canary Gate, Single-Core Merge (`hadd -f509`), Cleanup & CLI
# ---------------------------------------------------------------------------

def assert_zero_intermediates_on_eos(eos_tmp_root: Path) -> None:
    if not eos_tmp_root.is_dir():
        return
    for pat in ("*-HITS.root", "*-RDO.root", "*-xAOD.root", "*.HITS.*", "*.RDO.*", "*.xAOD.*"):
        hits = list(eos_tmp_root.rglob(pat))
        if hits:
            raise RuntimeError(f"EOS HYGIENE VIOLATION: forbidden file {hits[0]} under {eos_tmp_root}")


def check_completed(eos_tmp_root: Path, jobs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    done, pending, errors = [], [], []
    for j in jobs:
        jid = str(j["job_id"])
        sp, rp = eos_tmp_root / "summaries" / f"{jid}_summary.json", eos_tmp_root / "shards" / f"shard_{jid}.root"
        if sp.is_file() and sp.stat().st_size > 20 and rp.is_file() and rp.stat().st_size > 200:
            try:
                sj = json.loads(sp.read_text(encoding="utf-8"))
                if sj.get("status") != "ok":
                    pending.append(j)
                    continue
                if sj.get("is_mc") is not True or int(sj.get("blinding_leaked_data", 1)) != 0 or sj.get("zero_xaods_on_eos") is not True:
                    errors.append(f"{jid}: MC/blinding/EOS hygiene audit failed")
                    pending.append(j)
                    continue
                n_obs = int(sj.get("n_generated", sj.get("n_gen", -1)))
                mode_ok = (
                    (str(sj.get("variant", "")) == str(j["variant"]) and int(sj.get("seed", -1)) == int(j["seed"]) and int(sj.get("n_nan_guard", 1)) == 0)
                    if j["mode"] == "g4_slab"
                    else (
                        abs(float(sj.get("frac_truth_ok_lt0", 0.0)) - 1.0) < 1.0e-6
                        and int(sj.get("n_nan_logq", 1)) == 0
                        and str(sj.get("strata_hash", "")) == str(j.get("strata_hash", ""))
                        and str(sj.get("overlay_used", "")) == str(j.get("expected_overlay", "none"))
                    )
                )
                if (mode_ok and str(sj.get("config_hash", "")) == str(j["config_hash"]) and n_obs == int(j["nevents"])
                        and str(sj.get("geom", "")) == str(j["geom"]) and bool(sj.get("is_canary", False)) == bool(j["is_canary"])
                        and int(sj.get("run", -1)) == int(j["run"])):
                    done.append(j)
                    continue
            except Exception:
                pass
        pending.append(j)
    return done, pending, errors


def check_canary_gate(
    condor_root: Path, mode: str, *, calonu_fallback_mc04: bool, allow_tier3_fallback: bool = False,
) -> tuple[bool, Path]:
    gate = condor_root / "canary_verified.json"
    if not gate.is_file():
        return False, gate
    try:
        d = json.loads(gate.read_text(encoding="utf-8"))
        ok = (d.get("passed") is True and d.get("mode") == mode and d.get("is_mc_only") is True
              and d.get("zero_xaods_on_eos") is True and int(d.get("blinding_leaked_data", 1)) == 0)
        if mode == "mfis_pilot":
            ok = ok and str(d.get("calonu_status", "")) == ("TI12MC04_fallback" if calonu_fallback_mc04 else "TI12MCCaloNu_verified")
        if mode == "e4st":
            exp_ov = "tier3_fallback" if allow_tier3_fallback else STAGE16_OVERLAY_RUN
            ok = ok and str(d.get("overlay_used", "")) == exp_ov
        return ok, gate
    except Exception:
        return False, gate


def merge_outputs(
    eos_tmp_root: Path, cache_dir: Path, condor_root: Path, mode: str, jobs: list[dict[str, Any]],
    *, out_name: str, is_canary: bool, calonu_fallback_mc04: bool,
) -> dict[str, Any]:
    assert_zero_intermediates_on_eos(eos_tmp_root)
    done, pending, errors = check_completed(eos_tmp_root, jobs)
    if errors:
        raise RuntimeError("AUDIT FAILURE in shards: " + "; ".join(errors))
    if pending:
        raise RuntimeError(f"Cannot merge {mode}: {len(pending)}/{len(jobs)} incomplete (first: {pending[0]['job_id']})")

    cache_dir.mkdir(parents=True, exist_ok=True)
    out_root, tmp_root = cache_dir / out_name, cache_dir / f".tmp_{out_name}"
    shards = [str(eos_tmp_root / "shards" / f"shard_{j['job_id']}.root") for j in done]
    env = {**os.environ, "XrdSecPROTOCOL": "krb5,unix", "XRD_PARALLELEVTLOOP": "1",
           "XRD_SUBSTREAMSPERCHANNEL": "1", "XRD_STREAMTIMEOUT": "600"}
    env.pop("XRD_READAHEAD", None)
    if len(shards) == 1:
        shutil.copy2(shards[0], tmp_root)
    else:
        hadd = shutil.which("hadd")
        if not hadd:
            raise RuntimeError("Missing 'hadd' in PATH; source Env A (LCG_109) before --merge.")
        subprocess.run([hadd, "-f509", str(tmp_root)] + shards, env=env, check=True)
    os.replace(tmp_root, out_root)

    sjs = [json.loads((eos_tmp_root / "summaries" / f"{j['job_id']}_summary.json").read_text(encoding="utf-8")) for j in done]
    tot_gen = sum(int(s.get("n_generated", s.get("n_gen", 0))) for s in sjs)
    audit: dict[str, Any] = {
        "mode": mode, "is_canary": is_canary, "is_mc_only": True, "blinding_leaked_data": 0,
        "zero_xaods_on_eos": True, "n_shards": len(done), "tot_gen": tot_gen,
        "merged_root": str(out_root), "merged_size_mb": round(out_root.stat().st_size / 1048576.0, 4),
        "total_wall_s": round(sum(float(s.get("wall_s", 0.0)) for s in sjs), 3),
        "max_wall_s": round(max(float(s.get("wall_s", 0.0)) for s in sjs), 3),
    }
    if mode == "mfis_pilot":
        audit["calonu_status"] = "TI12MC04_fallback" if calonu_fallback_mc04 else "TI12MCCaloNu_verified"
    if mode == "e4st" and sjs:
        audit["overlay_used"] = str(sjs[0].get("overlay_used", ""))
    audit_path = cache_dir / f"s228_{mode}_{'canary_' if is_canary else ''}merge_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    if is_canary and MODE_DEFAULTS[mode]["needs_canary_gate"]:
        condor_root.mkdir(parents=True, exist_ok=True)
        tmp_g = condor_root / ".tmp_canary_verified.json"
        tmp_g.write_text(json.dumps({**audit, "passed": True, "audit_path": str(audit_path)}, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_g, condor_root / "canary_verified.json")
        print(f"[canary-gate:{mode}] Verified -> {condor_root / 'canary_verified.json'}")
    print(f"[merge:{mode}] OK {out_root} ({audit['merged_size_mb']:.3f} MB), shards={len(done)}, gen={tot_gen}")
    return audit


def cleanup_eos_tmp(eos_tmp_root: Path, merged_root: Path, *, is_canary: bool, force: bool) -> None:
    resolved, ntuples = eos_tmp_root.resolve(), (REPO_DIR / "ntuples").resolve()
    if ntuples not in resolved.parents or not resolved.name.startswith("stage228_") or not resolved.name.endswith("_tmp"):
        raise RuntimeError(f"Refusing to delete unexpected path: {resolved}")
    if not force and (not merged_root.is_file() or merged_root.stat().st_size <= 200):
        raise RuntimeError(f"Refusing --cleanup-eos-tmp: merged output missing/empty: {merged_root}")
    if not resolved.exists():
        print(f"[cleanup-eos-tmp] Already absent: {resolved}")
        return
    if is_canary:
        targets = list((resolved / "shards").glob("shard_canary_*.root")) + list((resolved / "summaries").glob("canary_*_summary.json"))
        for p in targets:
            p.unlink(missing_ok=True)
        print(f"[cleanup-eos-tmp:canary] Deleted {len(targets)} canary file(s) under {resolved}")
    else:
        shutil.rmtree(resolved)
        print(f"[cleanup-eos-tmp:full] Deleted {resolved}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 228 WP1b HTCondor submitter & single-core merger (MC-Only)")
    ap.add_argument("--mode", required=True, choices=["g4_slab", "mfis_pilot", "e4st"])
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--canary", action="store_true")
    grp.add_argument("--full", action="store_true")
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--status-only", "--status", dest="status_only", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--cleanup-eos-tmp", action="store_true")
    ap.add_argument("--force-cleanup", action="store_true")
    ap.add_argument("--force-after-canary", action="store_true")
    ap.add_argument("--calonu-fallback-mc04", action="store_true")
    ap.add_argument("--allow-tier3-fallback", action="store_true")
    ap.add_argument("--proposal-npz", type=str, default=str(DEFAULT_PROPOSAL_NPZ))
    ap.add_argument("--g4-bin", type=str, default=str(DEFAULT_G4_BIN))
    ap.add_argument("--condor-dir", type=str, default="")
    ap.add_argument("--eos-subdir", type=str, default="")
    ap.add_argument("--cache-dir", type=str, default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--schedd", type=str, default="auto")
    ap.add_argument("--memory-mb", type=int, default=0)
    ap.add_argument("--disk-gb", type=int, default=0)
    ap.add_argument("--flavour", type=str, default="")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    cfg = MODE_DEFAULTS[args.mode]
    is_canary = bool(args.canary) if (args.canary or args.full) else bool(cfg["needs_canary_gate"])
    batch_tag = "canary" if is_canary else "full"

    condor_root = resolve_condor_dir(args.condor_dir or cfg["condor_dir"])
    stage_dir = condor_root / batch_tag
    eos_subdir = args.eos_subdir or cfg["eos_subdir"]
    for lbl, val in (("eos_subdir", eos_subdir), ("proposal_npz", args.proposal_npz),
                     ("g4_bin", args.g4_bin), ("cache_dir", args.cache_dir), ("condor_dir", str(condor_root))):
        if val:
            assert_no_forbidden_tokens(val, lbl)
    eos_tmp_root, cache_dir = REPO_DIR / eos_subdir, Path(args.cache_dir)
    out_name = cfg["merged_canary"] if is_canary else cfg["merged_full"]
    merged_root = cache_dir / out_name

    if args.cleanup_eos_tmp and not (args.prepare or args.submit or args.status_only or args.merge):
        cleanup_eos_tmp(eos_tmp_root, merged_root, is_canary=is_canary, force=args.force_cleanup)
        return 0

    strata: list[dict[str, Any]] | None = None
    if args.mode == "g4_slab":
        jobs = build_g4_jobs(is_canary=is_canary)
    elif args.mode == "mfis_pilot":
        jobs, strata = build_mfis_jobs(
            is_canary=is_canary, proposal_npz=Path(args.proposal_npz) if args.proposal_npz else None,
            calonu_fallback_mc04=args.calonu_fallback_mc04,
        )
    else:
        jobs, strata = build_e4st_jobs(is_canary=is_canary, allow_tier3_fallback=args.allow_tier3_fallback)

    if args.status_only:
        done, pending, errors = check_completed(eos_tmp_root, jobs)
        print(f"[status:{args.mode}:{batch_tag}] done={len(done)}/{len(jobs)} pending={len(pending)} errors={len(errors)} eos={eos_tmp_root}")
        for err in errors:
            print(f"  ERROR: {err}", file=sys.stderr)
        return 1 if errors else 0

    if args.merge:
        merge_outputs(eos_tmp_root, cache_dir, condor_root, args.mode, jobs,
                      out_name=out_name, is_canary=is_canary, calonu_fallback_mc04=args.calonu_fallback_mc04)
        if args.cleanup_eos_tmp:
            cleanup_eos_tmp(eos_tmp_root, merged_root, is_canary=is_canary, force=args.force_cleanup)
        return 0

    if args.prepare or args.submit or args.dry_run:
        if not is_canary and args.submit and cfg["needs_canary_gate"] and not args.force_after_canary:
            ok, gate_p = check_canary_gate(
                condor_root, args.mode, calonu_fallback_mc04=args.calonu_fallback_mc04,
                allow_tier3_fallback=args.allow_tier3_fallback,
            )
            if not ok:
                raise RuntimeError(f"CANARY GATE BLOCKED for {args.mode}: verified {gate_p} missing/failed.")
        done, pending, errors = check_completed(eos_tmp_root, jobs)
        if errors:
            raise RuntimeError("Existing shard audit errors: " + "; ".join(errors))
        if args.dry_run and not (args.prepare or args.submit):
            print(f"[dry-run:{args.mode}:{batch_tag}] jobs={len(jobs)} done={len(done)} pending={len(pending)} eos={eos_tmp_root}")
            return 0

        (eos_tmp_root / "shards").mkdir(parents=True, exist_ok=True)
        (eos_tmp_root / "summaries").mkdir(parents=True, exist_ok=True)
        stage_dir.mkdir(parents=True, exist_ok=True)
        write_bundle(stage_dir, args.mode, jobs, g4_bin=Path(args.g4_bin), strata=strata)
        runner_name = f"run_s228_{args.mode}_worker.sh"
        rpath = stage_dir / runner_name
        rpath.write_text(
            render_g4_runner(eos_tmp_root)
            if args.mode == "g4_slab"
            else render_calypso_runner(eos_tmp_root, args.mode, allow_tier3_fallback=args.allow_tier3_fallback),
            encoding="utf-8",
        )
        rpath.chmod(0o755)
        sub_path = write_condor_submit(
            stage_dir, runner_name, pending,
            memory_mb=args.memory_mb or int(cfg["memory_mb"]),
            disk_gb=args.disk_gb or int(cfg["disk_gb"]),
            flavour=args.flavour or str(cfg["flavour"]),
        )
        print(f"[prepare:{args.mode}:{batch_tag}] stage_dir={stage_dir} total={len(jobs)} done={len(done)} pending={len(pending)}")
        if args.submit:
            if not pending:
                print(f"[submit:{args.mode}:{batch_tag}] All {len(jobs)} jobs already complete.")
                return 0
            schedd = pick_best_schedd_for_mode(args.schedd, str(cfg["schedd_pref"]))
            cmd, env = build_condor_submit_cmd(sub_path, schedd), build_condor_submit_env(schedd)
            print(f"[submit:{args.mode}:{batch_tag}] schedd={schedd} cmd={' '.join(cmd)}")
            if args.dry_run:
                print("[dry-run] Skipping condor_submit.")
                return 0
            subprocess.run(cmd, env=env, cwd=stage_dir, check=True)
            print(f"[submit:{args.mode}:{batch_tag}] Submitted {len(pending)} jobs. Monitor: {format_condor_q_hint(schedd)}")
        return 0

    print("Specify one of --prepare, --submit, --dry-run, --status-only, --merge, or --cleanup-eos-tmp.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
