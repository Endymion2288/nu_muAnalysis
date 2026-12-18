#!/usr/bin/env python3
"""
submit_s227_custom_mc_condor.py — Stage 227 WP2 HTCondor Submitter, Single-Core Merger,
and EOS Temp Cleaner for the 2-Pronged Custom Calypso/Geant4 Pilot (MC-Only).

Strict Invariants (Stage 227 Blueprint §0, §1, §3.1, §3.4 Contract 3, §5 WP2, §9 A-WP2):
  1. Strict MC-Only Lock:
       - Hard-asserts FORBIDDEN_DATA_TOKENS absent and `--isMC` hardcoded on BOTH
         `faser_reco.py` and `faser_ntuple_maker.py`.
       - Zero real colliding Data paths anywhere; only custom particle-gun strata
         (A0..A3, runs 290000..290003, canary C1 run 290901) and the verified 2025-optics
         FLUKA EVNT `.pool.root` (B2025 run 290010, canary C2 run 290902, 4,956,815 entries).
  2. Pristine Env C -> Env A Worker Isolation:
       - Subshell A (Env C): full `unset` of LCG/ROOT/Athena/Calypso env vars ->
         `asetup --input=/eos/home-x/xcheng/FASER/calypso/asetup.faser Athena,24.0.41` ->
         `TIER3_CALYPSO_RUN/setup.sh` (`feat_georotation_tracking_mr/run`, gcc 13.1.0).
       - Runs exact `TI12MC04` / `TI12MCCaloNu` geometry tags, native `--radius rmin rmax`
         uniform-area annulus (`RadialPosSampler.py`), `--CKFTrackType backward`,
         `--NoTrackFilt` (retaining ALL truth primaries even when `longTracks == 0`),
         and `rm -f PoolFileCatalog.xml*` BEFORE EVERY `faser_ntuple_maker.py` call.
       - Subshell B (Env A): full `unset` -> `LCG_109` (`x86_64-el9-gcc15-opt`) -> compact
         Zstd-9 (`509 = CompressionSettings(kZSTD, 9)`) shard reduction + atomic `--posc`
         stage-out (`.root` first, `_summary.json` second).
  3. Zero HITS / RDO / xAOD on EOS:
       - Worker deletes HITS immediately after digi, RDO immediately after reco, xAOD and
         PoolFileCatalog immediately after ntuple_maker, and `phys_bck.root` immediately
         after reduction, then hard-asserts zero intermediate files remain on scratch.
       - `--merge` hard-asserts zero HITS/RDO/xAOD files anywhere in
         `ntuples/stage227_custom_mc_tmp/`, runs strict 1-core `hadd -f509` to
         `/tmp/xcheng_s227_cache/s227_custom_mc_merged.root`, and `--cleanup-eos-tmp`
         deletes `ntuples/stage227_custom_mc_tmp/` post-merge.
  4. Canary Gate & Non-Mixing Guard:
       - `--canary` runs 2 jobs: C1 (`TI12MCCaloNu` A3, 200 evts) + C2 (`B2025` EVNT, 500 evts).
       - `--full` runs 72 production jobs (`4 A0 + 20 A1 + 12 A2 + 20 A3 + 16 B2025 = 284,000 evts`).
       - `--full --submit` refuses launch unless `canary_verified.json` passes (or
         `--force-after-canary`). Exact config fingerprint (`config_hash` + `nevents` +
         `geom` + `is_canary`) prevents mixing 200/500-evt canary shards into 1.5k/12.5k prod.
  5. HTCondor & Local 1-Core Hygiene:
       - Staging dir: `~/condor/nu_muAnalysis/stage227_study/custom_mc/<batch>/`.
       - Hard-excludes `bigbird20.cern.ch`, `bigbird21.cern.ch`, and `duty >= 0.85`.
       - `request_cpus = 1`, `request_memory = 3800 MB`, `request_disk = 12 GB`,
         `+JobFlavour = "workday"`, `AlmaLinux9`, `MY.SendCredential = True`, `max_retries = 2`.
       - XRootD 5.9.1 anti-deadlock env in every worker and local merge.
       - Packs FULL `jobs_manifest.json` list into `bundle.tar.gz`.
"""

from __future__ import annotations

import os

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_k] = "1"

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
    DEFAULT_CONDOR_ROOT,
    LCG_CPU_VIEW_SETUP,
    build_condor_submit_cmd,
    build_condor_submit_env,
    format_condor_q_hint,
    resolve_condor_dir,
)

# ---------------------------------------------------------------------------
# 1. Locked Constants, Paths, and Stage 227 WP2 Stratum Table (§0, §5 WP2)
# ---------------------------------------------------------------------------

REPO_DIR = Path("/eos/home-x/xcheng/FASER/nu_muAnalysis")
DEFAULT_CONDOR_DIR = DEFAULT_CONDOR_ROOT / "stage227_study" / "custom_mc"
DEFAULT_EOS_SUBDIR = "ntuples/stage227_custom_mc_tmp"
DEFAULT_CACHE_DIR = Path("/tmp/xcheng_s227_cache")
DEFAULT_MERGED_ROOT_NAME = "s227_custom_mc_merged.root"
DEFAULT_CANARY_MERGED_ROOT_NAME = "s227_custom_mc_canary_merged.root"
DEFAULT_PILOT_WORKBOOK_DIR = REPO_DIR / "workbook" / "stage227_study" / "pilot"

# Verified Calypso Env C paths (§0.9, §3.1)
ASETUP_FASER = "/eos/home-x/xcheng/FASER/calypso/asetup.faser"
TIER3_CALYPSO_RUN = (
    "/eos/home-x/xcheng/FASER/geoRotation_test_results/"
    "sazhang_combined_mr/builds/feat_georotation_tracking_mr/run"
)

# Live-verified 2025-optics FLUKA EVNT .pool.root (§0.10, exact 4,956,815 entries)
FLUKA_2025_EVNT_PATH = (
    "/eos/experiment/faser/gen/MC22/Fluka/"
    "fluka_ALL_lhc_ir1_coll_2025_1p6mm_xrp_exp001_z448p6_d31p4_zsim3p99_xflip.pool.root"
)
FLUKA_2025_EVNT_ENTRIES = 4_956_815

# Hard-excluded schedds & duty-cycle cap (§1.5)
EXCLUDED_SCHEDDS: frozenset[str] = frozenset(
    {
        "bigbird20.cern.ch",
        "bigbird21.cern.ch",
    }
)
MAX_SCHEDD_DUTY = 0.85

# Exact geometry tags supported by TIER3_CALYPSO_RUN
ALLOWED_GEOMS: frozenset[str] = frozenset({"TI12MC04", "TI12MCCaloNu"})

# MC-Only Blinding Lock: authorized synthetic/MC run IDs and forbidden real-Data tokens
ALLOWED_PILOT_RUNS: frozenset[int] = frozenset(
    {
        290000,  # A0 Core fill (TI12MC04)
        290001,  # A1 VetoNu perimeter (TI12MC04)
        290002,  # A2 Halbach wide (TI12MC04)
        290003,  # A3 CaloNu perimeter (TI12MCCaloNu / fallback TI12MC04)
        290010,  # B2025 FLUKA EVNT (TI12MC04)
        290901,  # Canary C1 (TI12MCCaloNu A3, 200 evts)
        290902,  # Canary C2 (B2025 EVNT, 500 evts)
    }
)

FORBIDDEN_DATA_TOKENS: tuple[str, ...] = (
    "/phys/",
    "/data22",
    "/data23",
    "/data24",
    "/data25",
    "/data26",
    "physics_Main",
    "/2022/",
    "/2023/",
    "/2024/",
    "/2025/",
    "/2026/",
    "Faser-Physics",
    "Run3PhysicsVault/data",
)

# Exact Prong-A shooting plane & energy bounds (§5 WP2)
GUN_XPOS_MM = 10.0
GUN_YPOS_MM = -21.0
GUN_ZPOS_MM = -3200.0
GUN_MIN_E_GEV = 25.0
GUN_MAX_E_GEV = 2000.0
GUN_PIDS: tuple[int, int] = (-13, 13)

# Exact 5-stratum production table (Blueprint §5 WP2: 72 prod jobs, 284,000 events)
PRONG_A_STRATA: tuple[dict[str, Any], ...] = (
    {
        "stratum": "A0",
        "stratum_id": 0,
        "label": "core_fill_mc04",
        "short_tag": "S227A0",
        "run": 290000,
        "geom": "TI12MC04",
        "r_min_mm": 0.0,
        "r_max_mm": 130.0,
        "sigma_theta_mrad": 30.0,
        "default_jobs": 4,
        "default_evts_per_job": 1500,
    },
    {
        "stratum": "A1",
        "stratum_id": 1,
        "label": "vn_perim_mc04",
        "short_tag": "S227A1",
        "run": 290001,
        "geom": "TI12MC04",
        "r_min_mm": 120.0,
        "r_max_mm": 260.0,
        "sigma_theta_mrad": 45.0,
        "default_jobs": 20,
        "default_evts_per_job": 1500,
    },
    {
        "stratum": "A2",
        "stratum_id": 2,
        "label": "halbach_wide_mc04",
        "short_tag": "S227A2",
        "run": 290002,
        "geom": "TI12MC04",
        "r_min_mm": 150.0,
        "r_max_mm": 340.0,
        "sigma_theta_mrad": 85.0,
        "default_jobs": 12,
        "default_evts_per_job": 1500,
    },
    {
        "stratum": "A3",
        "stratum_id": 3,
        "label": "calonu_perim",
        "short_tag": "S227A3",
        "run": 290003,
        "geom": "TI12MCCaloNu",
        "r_min_mm": 120.0,
        "r_max_mm": 280.0,
        "sigma_theta_mrad": 55.0,
        "default_jobs": 20,
        "default_evts_per_job": 1500,
    },
)

PRONG_B_SPEC: dict[str, Any] = {
    "stratum": "B2025",
    "stratum_id": 4,
    "label": "fluka_2025_evnt",
    "short_tag": "S227B25",
    "run": 290010,
    "geom": "TI12MC04",
    "default_jobs": 16,
    "default_evts_per_job": 12500,
    "skip_stride": 300000,
    "evnt_path": FLUKA_2025_EVNT_PATH,
}

EXPECTED_CANARY_JOBS = 2
EXPECTED_DEFAULT_FULL_JOBS = 72
EXPECTED_DEFAULT_FULL_EVENTS = 284_000


# ---------------------------------------------------------------------------
# 2. XRootD, Config Fingerprint, MC-Only Lock & Schedd Auto-Selection
# ---------------------------------------------------------------------------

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


def compute_job_config_hash(job: dict[str, Any]) -> str:
    """Deterministic fingerprint preventing canary (200/500 evts) from mixing into prod."""
    payload = {
        "job_id": str(job["job_id"]),
        "prong": str(job["prong"]),
        "stratum": str(job["stratum"]),
        "stratum_id": int(job["stratum_id"]),
        "run": int(job["run"]),
        "segment": int(job["segment"]),
        "geom": str(job["geom"]),
        "is_canary": bool(job["is_canary"]),
        "nevents": int(job["nevents"]),
        "skip": int(job["skip"]),
        "xpos_mm": float(job.get("xpos_mm", GUN_XPOS_MM)),
        "ypos_mm": float(job.get("ypos_mm", GUN_YPOS_MM)),
        "zpos_mm": float(job.get("zpos_mm", GUN_ZPOS_MM)),
        "r_min_mm": float(job.get("r_min_mm", -1.0)),
        "r_max_mm": float(job.get("r_max_mm", -1.0)),
        "sigma_theta_mrad": float(job.get("sigma_theta_mrad", -1.0)),
        "min_e_gev": float(job.get("min_e_gev", -1.0)),
        "max_e_gev": float(job.get("max_e_gev", -1.0)),
        "evnt_path": str(job.get("evnt_path", "")),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def assert_mc_only_job(job: dict[str, Any]) -> None:
    """Fail-closed MC-only lock (Stage 227 §1, §5 WP2, Checklist A-WP2)."""
    if job.get("is_mc") is not True:
        raise RuntimeError(f"BLINDING VIOLATION: job {job.get('job_id')!r} has is_mc != True")

    run = int(job["run"])
    if run not in ALLOWED_PILOT_RUNS:
        raise RuntimeError(
            f"BLINDING VIOLATION: run {run} not in ALLOWED_PILOT_RUNS={sorted(ALLOWED_PILOT_RUNS)}"
        )

    geom = str(job.get("geom", ""))
    if geom not in ALLOWED_GEOMS:
        raise RuntimeError(f"Invalid geometry tag {geom!r}; allowed={sorted(ALLOWED_GEOMS)}")

    prong = str(job.get("prong", ""))
    if prong not in ("A", "B"):
        raise RuntimeError(f"Invalid prong {prong!r} for job {job.get('job_id')!r}")

    nev = int(job.get("nevents", 0))
    skip = int(job.get("skip", -1))
    seg = int(job.get("segment", -1))
    if nev <= 0 or skip < 0 or seg < 0:
        raise RuntimeError(
            f"Invalid nevents={nev}, skip={skip}, segment={seg} in job {job.get('job_id')!r}"
        )

    short_tag = str(job.get("short_tag", ""))
    if not short_tag or "-" in short_tag or "/" in short_tag:
        raise RuntimeError(
            f"Invalid short_tag {short_tag!r} (must be non-empty and contain no '-' or '/')"
        )

    # Scan all string fields for forbidden real-Data tokens (case-insensitive)
    for key, val in job.items():
        if isinstance(val, str):
            val_low = val.lower()
            for tok in FORBIDDEN_DATA_TOKENS:
                if tok.lower() in val_low:
                    raise RuntimeError(
                        f"BLINDING VIOLATION: forbidden real-Data token {tok!r} in "
                        f"job[{key!r}]={val!r} ({job.get('job_id')!r})"
                    )

    if prong == "A":
        r_min = float(job["r_min_mm"])
        r_max = float(job["r_max_mm"])
        sig_mrad = float(job["sigma_theta_mrad"])
        e_min = float(job["min_e_gev"])
        e_max = float(job["max_e_gev"])
        if not (0.0 <= r_min < r_max <= 600.0):
            raise RuntimeError(f"Invalid annulus radii [{r_min}, {r_max}] mm in {job['job_id']}")
        if not (0.0 < sig_mrad <= 500.0):
            raise RuntimeError(f"Invalid sigma_theta_mrad={sig_mrad} in {job['job_id']}")
        if not (0.0 < e_min < e_max <= 10000.0):
            raise RuntimeError(f"Invalid energy range [{e_min}, {e_max}] GeV in {job['job_id']}")
    else:
        evnt_path = str(job.get("evnt_path", ""))
        if evnt_path != FLUKA_2025_EVNT_PATH:
            raise RuntimeError(
                f"BLINDING VIOLATION: unauthorized EVNT path {evnt_path!r}; "
                f"expected {FLUKA_2025_EVNT_PATH!r}"
            )
        if geom != "TI12MC04":
            raise RuntimeError(
                f"Prong B faser_simulate.py requires geom='TI12MC04', got {geom!r}"
            )
        if skip + nev > FLUKA_2025_EVNT_ENTRIES:
            raise RuntimeError(
                f"Prong B slice [{skip}, {skip + nev}) exceeds EVNT entries ({FLUKA_2025_EVNT_ENTRIES})"
            )


def _resolve_default_schedd_host(timeout_sec: int = 10) -> str:
    """Resolve the host's default HTCondor SCHEDD_HOST via condor_config_val (fail-closed)."""
    try:
        res = subprocess.run(
            ["condor_config_val", "SCHEDD_HOST"],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(
            f"FAIL-CLOSED SCHEDD CHECK: condor_config_val SCHEDD_HOST failed ({exc})"
        ) from exc
    host = (res.stdout or "").strip().splitlines()[0].strip() if res.stdout.strip() else ""
    if res.returncode != 0 or not host:
        raise RuntimeError(
            f"FAIL-CLOSED SCHEDD CHECK: could not resolve default SCHEDD_HOST "
            f"(rc={res.returncode}, stderr={(res.stderr or '').strip()!r})"
        )
    return host


def _query_schedd_table(timeout_sec: int = 10) -> dict[str, tuple[float, float, float]]:
    """Query all HTCondor schedds -> {name_lower: (idle, running, duty)} (fail-closed)."""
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
            f"FAIL-CLOSED SCHEDD CHECK: condor_status -schedd failed ({exc})"
        ) from exc
    if res.returncode != 0:
        raise RuntimeError(
            f"FAIL-CLOSED SCHEDD CHECK: condor_status -schedd returned rc={res.returncode}: "
            f"{(res.stderr or '').strip()}"
        )
    table: dict[str, tuple[float, float, float]] = {}
    for raw_line in res.stdout.splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 4:
            continue
        name = parts[0].strip().lower()
        try:
            idle = float(parts[1])
            running = float(parts[2])
            duty = float(parts[3])
        except ValueError:
            continue
        if not (math.isfinite(idle) and math.isfinite(running) and math.isfinite(duty)):
            continue
        table[name] = (idle, running, duty)
    if not table:
        raise RuntimeError("FAIL-CLOSED SCHEDD CHECK: condor_status returned zero schedd entries")
    return table


def pick_best_schedd_excluding(
    requested: str = "auto",
    excluded: frozenset[str] = EXCLUDED_SCHEDDS,
    max_duty: float = MAX_SCHEDD_DUTY,
    timeout_sec: int = 10,
) -> str:
    """
    Fail-closed HTCondor schedd resolver enforcing lowercase exclusion of bigbird20/21
    AND RecentDaemonCoreDutyCycle < max_duty on ALL paths (auto, default, explicit).
    NEVER silently returns None!
    """
    excl_low = {e.strip().lower() for e in excluded}
    excl_short = {e.split(".", 1)[0] for e in excl_low}

    req = (requested or "").strip()
    req_low = req.lower()
    table = _query_schedd_table(timeout_sec=timeout_sec)

    if req_low != "auto":
        target = _resolve_default_schedd_host(timeout_sec=timeout_sec) if (not req_low or req_low == "default") else req
        t_low = target.strip().lower()
        t_fqdn = t_low if "." in t_low else f"{t_low}.cern.ch"
        if t_low in excl_low or t_fqdn in excl_low or t_low.split(".", 1)[0] in excl_short:
            raise RuntimeError(
                f"FAIL-CLOSED SCHEDD CHECK: refusing excluded schedd {target!r} (excluded: {sorted(excl_low)})"
            )
        lookup_key = t_low if t_low in table else (t_fqdn if t_fqdn in table else "")
        if not lookup_key:
            raise RuntimeError(
                f"FAIL-CLOSED SCHEDD CHECK: schedd {target!r} not found in live condor_status table"
            )
        _idle, _running, duty = table[lookup_key]
        if duty < 0.0 or duty >= max_duty:
            raise RuntimeError(
                f"FAIL-CLOSED SCHEDD CHECK: schedd {lookup_key!r} has duty={duty:.3f} outside [0.0, {max_duty:.2f})"
            )
        return lookup_key

    candidates: list[tuple[float, float, str]] = []
    for name, (idle, running, duty) in table.items():
        if not re.fullmatch(r"bigbird\d+\.cern\.ch", name):
            continue
        if name in excl_low or name.split(".", 1)[0] in excl_short:
            continue
        if idle < 0.0 or running < 0.0 or duty < 0.0 or duty >= max_duty:
            continue
        score = idle + 0.25 * running
        candidates.append((score, duty, name))

    if not candidates:
        raise RuntimeError(
            f"FAIL-CLOSED SCHEDD CHECK: no healthy non-excluded bigbird*.cern.ch schedd found "
            f"(excluded={sorted(excl_low)}, duty<{max_duty:.2f})"
        )

    candidates.sort()
    chosen = candidates[0][2]
    assert chosen not in excl_low
    return chosen


def assert_unique_rng_seeds(jobs: list[dict[str, Any]]) -> None:
    """
    Guarantee every job has a unique deterministic RNG seed key strictly derived from
    (short_tag, run, segment) -> FaserMC-<short>-<run:06d>-<seg:05d>-HITS.root
    (NEVER time(NULL), fixing Ben GeoBkgSim GPSGenerator.cc:25-30 Condor collision!),
    and verify Prong-B EVNT [skip, skip+nevents) intervals are strictly disjoint within
    each batch group (canary vs production).
    """
    seen_job_ids: set[str] = set()
    seen_seed_keys: set[str] = set()
    b_intervals_by_group: dict[bool, list[tuple[int, int, str]]] = {False: [], True: []}
    for j in jobs:
        jid = str(j["job_id"])
        if jid in seen_job_ids:
            raise RuntimeError(f"Duplicate job_id detected: {jid!r}")
        seen_job_ids.add(jid)
        seed_key = str(j.get("rng_seed_key", ""))
        expected_key = f"FaserMC-{j['short_tag']}-{int(j['run']):06d}-{int(j['segment']):05d}-HITS.root"
        if seed_key != expected_key:
            raise RuntimeError(f"RNG seed key mismatch for {jid}: got {seed_key!r}, expected {expected_key!r}")
        if seed_key in seen_seed_keys:
            raise RuntimeError(f"Duplicate deterministic RNG seed key {seed_key!r} on job {jid!r}")
        seen_seed_keys.add(seed_key)
        if str(j["prong"]) == "B":
            lo = int(j["skip"])
            hi = lo + int(j["nevents"])
            b_intervals_by_group[bool(j.get("is_canary", False))].append((lo, hi, jid))
    for grp, intervals in b_intervals_by_group.items():
        intervals.sort()
        for idx in range(1, len(intervals)):
            prev_lo, prev_hi, prev_id = intervals[idx - 1]
            cur_lo, cur_hi, cur_id = intervals[idx]
            if cur_lo < prev_hi:
                raise RuntimeError(
                    f"Overlapping Prong-B EVNT slices (is_canary={grp}): "
                    f"{prev_id}=[{prev_lo},{prev_hi}) vs {cur_id}=[{cur_lo},{cur_hi})"
                )


def build_canary_jobs(*, calonu_fallback_mc04: bool = False) -> list[dict[str, Any]]:
    """Build exact 2-job WP2 canary plan: C1 (TI12MCCaloNu A3, 200 evts) + C2 (B2025 EVNT, 500 evts)."""
    c1_geom = "TI12MC04" if calonu_fallback_mc04 else "TI12MCCaloNu"
    c1: dict[str, Any] = {
        "job_id": "canary_c1_a3_calonu",
        "prong": "A",
        "stratum": "A3",
        "stratum_id": 3,
        "label": "canary_c1_calonu_perim",
        "short_tag": "S227C1",
        "run": 290901,
        "segment": 0,
        "rng_seed_key": "FaserMC-S227C1-290901-00000-HITS.root",
        "is_mc": True,
        "is_canary": True,
        "geom": c1_geom,
        "nevents": 200,
        "skip": 0,
        "xpos_mm": GUN_XPOS_MM,
        "ypos_mm": GUN_YPOS_MM,
        "zpos_mm": GUN_ZPOS_MM,
        "r_min_mm": 120.0,
        "r_max_mm": 280.0,
        "sigma_theta_mrad": 55.0,
        "sigma_theta_rad": 0.055,
        "min_e_gev": GUN_MIN_E_GEV,
        "max_e_gev": GUN_MAX_E_GEV,
        "evnt_path": "",
        "evnt_url": "",
    }
    c1["config_hash"] = compute_job_config_hash(c1)

    c2: dict[str, Any] = {
        "job_id": "canary_c2_b2025",
        "prong": "B",
        "stratum": "B2025",
        "stratum_id": 4,
        "label": "canary_c2_fluka_2025_evnt",
        "short_tag": "S227C2",
        "run": 290902,
        "segment": 0,
        "rng_seed_key": "FaserMC-S227C2-290902-00000-HITS.root",
        "is_mc": True,
        "is_canary": True,
        "geom": "TI12MC04",
        "nevents": 500,
        "skip": 0,
        "xpos_mm": 0.0,
        "ypos_mm": 0.0,
        "zpos_mm": -3990.0,
        "r_min_mm": -1.0,
        "r_max_mm": -1.0,
        "sigma_theta_mrad": -1.0,
        "sigma_theta_rad": -1.0,
        "min_e_gev": -1.0,
        "max_e_gev": -1.0,
        "evnt_path": FLUKA_2025_EVNT_PATH,
        "evnt_url": to_xrootd_url(FLUKA_2025_EVNT_PATH),
    }
    c2["config_hash"] = compute_job_config_hash(c2)

    jobs = [c1, c2]
    for j in jobs:
        assert_mc_only_job(j)
    assert_unique_rng_seeds(jobs)
    if len(jobs) != EXPECTED_CANARY_JOBS:
        raise RuntimeError(f"Expected {EXPECTED_CANARY_JOBS} canary jobs, built {len(jobs)}")
    return jobs


def build_full_jobs(
    *,
    calonu_fallback_mc04: bool = False,
    prong_a_evts_per_job: int = 1500,
) -> list[dict[str, Any]]:
    """Build deterministic WP2 full production plan (default: 72 jobs, 284,000 events)."""
    if prong_a_evts_per_job <= 0:
        raise ValueError(f"prong_a_evts_per_job must be positive, got {prong_a_evts_per_job}")

    all_jobs: list[dict[str, Any]] = []
    for spec in PRONG_A_STRATA:
        stratum = str(spec["stratum"])
        geom = "TI12MC04" if (stratum == "A3" and calonu_fallback_mc04) else str(spec["geom"])
        target_evts = int(spec["default_jobs"]) * int(spec["default_evts_per_job"])
        n_jobs = int(math.ceil(target_evts / float(prong_a_evts_per_job)))
        for seg in range(n_jobs):
            evts_this = min(int(prong_a_evts_per_job), target_evts - seg * int(prong_a_evts_per_job))
            if evts_this <= 0:
                continue
            run_id = int(spec["run"])
            short_tag = str(spec["short_tag"])
            job: dict[str, Any] = {
                "job_id": f"{stratum.lower()}_seg{seg:02d}",
                "prong": "A",
                "stratum": stratum,
                "stratum_id": int(spec["stratum_id"]),
                "label": str(spec["label"]),
                "short_tag": short_tag,
                "run": run_id,
                "segment": seg,
                "rng_seed_key": f"FaserMC-{short_tag}-{run_id:06d}-{seg:05d}-HITS.root",
                "is_mc": True,
                "is_canary": False,
                "geom": geom,
                "nevents": evts_this,
                "skip": 0,
                "xpos_mm": GUN_XPOS_MM,
                "ypos_mm": GUN_YPOS_MM,
                "zpos_mm": GUN_ZPOS_MM,
                "r_min_mm": float(spec["r_min_mm"]),
                "r_max_mm": float(spec["r_max_mm"]),
                "sigma_theta_mrad": float(spec["sigma_theta_mrad"]),
                "sigma_theta_rad": round(float(spec["sigma_theta_mrad"]) * 1.0e-3, 6),
                "min_e_gev": GUN_MIN_E_GEV,
                "max_e_gev": GUN_MAX_E_GEV,
                "evnt_path": "",
                "evnt_url": "",
            }
            job["config_hash"] = compute_job_config_hash(job)
            assert_mc_only_job(job)
            all_jobs.append(job)

    n_b_jobs = int(PRONG_B_SPEC["default_jobs"])
    b_evts = int(PRONG_B_SPEC["default_evts_per_job"])
    b_stride = int(PRONG_B_SPEC["skip_stride"])
    b_run = int(PRONG_B_SPEC["run"])
    b_tag = str(PRONG_B_SPEC["short_tag"])
    for seg in range(n_b_jobs):
        skip = seg * b_stride
        job = {
            "job_id": f"b2025_seg{seg:02d}",
            "prong": "B",
            "stratum": "B2025",
            "stratum_id": int(PRONG_B_SPEC["stratum_id"]),
            "label": str(PRONG_B_SPEC["label"]),
            "short_tag": b_tag,
            "run": b_run,
            "segment": seg,
            "rng_seed_key": f"FaserMC-{b_tag}-{b_run:06d}-{seg:05d}-HITS.root",
            "is_mc": True,
            "is_canary": False,
            "geom": str(PRONG_B_SPEC["geom"]),
            "nevents": b_evts,
            "skip": skip,
            "xpos_mm": 0.0,
            "ypos_mm": 0.0,
            "zpos_mm": -3990.0,
            "r_min_mm": -1.0,
            "r_max_mm": -1.0,
            "sigma_theta_mrad": -1.0,
            "sigma_theta_rad": -1.0,
            "min_e_gev": -1.0,
            "max_e_gev": -1.0,
            "evnt_path": FLUKA_2025_EVNT_PATH,
            "evnt_url": to_xrootd_url(FLUKA_2025_EVNT_PATH),
        }
        job["config_hash"] = compute_job_config_hash(job)
        assert_mc_only_job(job)
        all_jobs.append(job)

    assert_unique_rng_seeds(all_jobs)

    if prong_a_evts_per_job == 1500:
        if len(all_jobs) != EXPECTED_DEFAULT_FULL_JOBS:
            raise RuntimeError(
                f"Expected {EXPECTED_DEFAULT_FULL_JOBS} full jobs, built {len(all_jobs)}"
            )
        tot_evts = sum(int(j["nevents"]) for j in all_jobs)
        if tot_evts != EXPECTED_DEFAULT_FULL_EVENTS:
            raise RuntimeError(
                f"Expected {EXPECTED_DEFAULT_FULL_EVENTS} full events, built {tot_evts}"
            )
    return all_jobs


# ---------------------------------------------------------------------------
# 3. Embedded Compact Zstd-9 Shard Reducer (Runs Under Pristine Env A: LCG_109)
# ---------------------------------------------------------------------------

REDUCER_SCRIPT_SRC = r'''#!/usr/bin/env python3
"""
reduce_s227_custom_mc_shard.py — Single-Core Env A (LCG_109) Compact Zstd-9 Shard Reducer
for Stage 227 WP2 2-Pronged Custom Calypso/Geant4 Pilot (MC-Only).

Reads phys_bck.root (TTree "nt") generated with `--isMC --CKFTrackType backward --NoTrackFilt`.
Retains ALL generated events (including `longTracks == 0`!) so exact N_gen and 1D KS proposal
validation work without acceptance bias. Normalizes ALL 3 Veto branch schemas, converts
Track_p0/px0/py0/pz0 and truth_px/py/pz from MeV -> GeV (* 1e-3), sanitizes NtupleDumperAlg
999999.0 extrapolation sentinels to NaN, computes `n_hits_st0` via `Track_hitSet` bitmask
(NEVER boolean `Track_InStation0`), defines `r_ift = hypot(Track_X/Y_atVetoStation2)`, and
writes compact Zstd-9 (509) ROOT tree `s227_pilot` + completion summary JSON.
"""

from __future__ import annotations

import os

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_k] = "1"

import argparse
from array import array
import json
import math
import statistics
import time
from pathlib import Path

import ROOT

MEV_TO_GEV = 1.0e-3
MUON_MASS_GEV = 0.1056583755
EXTRAP_SENTINEL_ABS = 1.0e5
K_MASK_ST1 = 0x03F000
K_MASK_ST2 = 0x000FC0
K_MASK_ST3 = 0x00003F
ALLOWED_PILOT_RUNS = {290000, 290001, 290002, 290003, 290010, 290901, 290902}


def _nan() -> float:
    return float("nan")


def _safe_scalar(tree: ROOT.TTree, name: str, present: set[str], default: float = float("nan")) -> float:
    if name not in present:
        return default
    try:
        val = float(getattr(tree, name))
        return val if math.isfinite(val) else default
    except Exception:
        return default


def _safe_scalar_int(tree: ROOT.TTree, name: str, present: set[str], default: int = 0) -> int:
    if name not in present:
        return default
    try:
        return int(getattr(tree, name))
    except Exception:
        return default


def _safe_vec_val(vec, idx: int, default: float = float("nan")) -> float:
    if vec is None:
        return default
    try:
        if idx < 0 or idx >= len(vec):
            return default
        val = float(vec[idx])
        return val if math.isfinite(val) else default
    except Exception:
        return default


def _safe_extrap_val(vec, idx: int, default: float = float("nan")) -> float:
    """Read extrapolated coordinate/radius, converting 999999.0 sentinel (abs >= 1e5) to NaN."""
    val = _safe_vec_val(vec, idx, default=default)
    if not math.isfinite(val) or abs(val) >= EXTRAP_SENTINEL_ABS:
        return default
    return val


def _safe_vec_int(vec, idx: int, default: int = 0) -> int:
    if vec is None:
        return default
    try:
        if idx < 0 or idx >= len(vec):
            return default
        return int(vec[idx])
    except Exception:
        return default


def _resolve_hitsets(tree: ROOT.TTree, n_trks: int, present: set[str]) -> tuple[list[int], int]:
    """
    Re-align Track_hitSet to len(Track_p0):
    NtupleDumperAlg pushes m_hitSet BEFORE the 3-station filter (st1==0 || st2==0 || st3==0),
    so whenever len(Track_hitSet) > n_trks we filter on Station 1, 2, 3 bitmasks.
    """
    if n_trks <= 0 or "Track_hitSet" not in present:
        return [], -1
    hs_vec = tree.Track_hitSet
    if hs_vec is None:
        return [], -1
    n_hs = len(hs_vec)
    if n_hs == n_trks:
        return [int(hs_vec[j]) for j in range(n_hs)], 0
    if n_hs > n_trks:
        filtered = [
            int(hs_vec[j])
            for j in range(n_hs)
            if (int(hs_vec[j]) & K_MASK_ST1)
            and (int(hs_vec[j]) & K_MASK_ST2)
            and (int(hs_vec[j]) & K_MASK_ST3)
        ]
        if len(filtered) == n_trks:
            return filtered, 1
    return [], -1


def _detect_veto_schema(tree: ROOT.TTree) -> tuple[str, dict[str, str]]:
    """Handle ALL 3 FASER Veto naming schemas (r0022+, r0015/17/19 VetoSt*, r0020 Veto0/1/2)."""
    has = lambda b: bool(tree.GetBranch(b))
    if has("Veto10_raw_charge") or has("Veto20_charge") or has("Veto20_raw_charge"):
        return (
            "r0022_veto10_20_21",
            {
                "v10_raw": "Veto10_raw_charge" if has("Veto10_raw_charge") else "Veto10_charge",
                "v11_raw": "Veto11_raw_charge" if has("Veto11_raw_charge") else "",
                "v20_q": "Veto20_charge" if has("Veto20_charge") else "Veto20_raw_charge",
                "v21_q": "Veto21_charge" if has("Veto21_charge") else "Veto21_raw_charge",
                "v20_t": "Veto20_localtime" if has("Veto20_localtime") else "Veto20_time",
                "v21_t": "Veto21_localtime" if has("Veto21_localtime") else "Veto21_time",
            },
        )
    if has("VetoSt10_raw_charge") or has("VetoSt20_charge") or has("VetoSt20_raw_charge"):
        return (
            "r0015_vetost",
            {
                "v10_raw": "VetoSt10_raw_charge" if has("VetoSt10_raw_charge") else "VetoSt10_charge",
                "v11_raw": "VetoSt11_raw_charge" if has("VetoSt11_raw_charge") else "",
                "v20_q": "VetoSt20_charge" if has("VetoSt20_charge") else "VetoSt20_raw_charge",
                "v21_q": "VetoSt21_charge" if has("VetoSt21_charge") else "VetoSt21_raw_charge",
                "v20_t": "VetoSt20_localtime" if has("VetoSt20_localtime") else "VetoSt20_time",
                "v21_t": "VetoSt21_localtime" if has("VetoSt21_localtime") else "VetoSt21_time",
            },
        )
    if has("Veto0_raw_charge") or has("Veto1_charge") or has("Veto2_charge") or has("Veto2_raw_charge"):
        # Live-verified r0020 cyclic mapping (100120, Canonical Contract Lock #959):
        # Veto2 -> Veto10 (z=-1780), Veto0 -> Veto20 (z=-1620), Veto1 -> Veto21 (z=-1599)
        return (
            "r0020_veto012",
            {
                "v10_raw": "Veto2_raw_charge" if has("Veto2_raw_charge") else "Veto2_charge",
                "v11_raw": "",
                "v20_q": "Veto0_charge" if has("Veto0_charge") else "Veto0_raw_charge",
                "v21_q": "Veto1_charge" if has("Veto1_charge") else "Veto1_raw_charge",
                "v20_t": "Veto0_localtime" if has("Veto0_localtime") else "Veto0_time",
                "v21_t": "Veto1_localtime" if has("Veto1_localtime") else "Veto1_time",
            },
        )
    return (
        "none_detected",
        {"v10_raw": "", "v11_raw": "", "v20_q": "", "v21_q": "", "v20_t": "", "v21_t": ""},
    )


def _enable_nt_branches(tree: ROOT.TTree, veto_map: dict[str, str]) -> set[str]:
    needed = [
        "run",
        "eventID",
        "longTracks",
        "nClusters0",
        "nClusters1",
        "nClusters2",
        "nClusters3",
        # Track vectors (NEVER SpacePoint_*)
        "Track_p0",
        "Track_px0",
        "Track_py0",
        "Track_pz0",
        "Track_charge",
        "Track_nLayers",
        "Track_nDoF",
        "Track_Chi2",
        "Track_hitSet",
        "Track_InStation0",
        "Track_InStation1",
        "Track_InStation2",
        "Track_InStation3",
        "Track_r_atMaxRadius",
        "Track_X_atVetoNu",
        "Track_Y_atVetoNu",
        "Track_X_atVetoStation1",
        "Track_Y_atVetoStation1",
        "Track_X_atVetoStation2",
        "Track_Y_atVetoStation2",
        "Track_X_atTrig",
        "Track_Y_atTrig",
        # Truth primaries & track-truth links (full secondary showers preserved)
        "truth_pdg",
        "truth_px",
        "truth_py",
        "truth_pz",
        "truth_m",
        "truth_P",
        "truth_E",
        "truth_prod_x",
        "truth_prod_y",
        "truth_prod_z",
        "truth_dec_x",
        "truth_dec_y",
        "truth_dec_z",
        "t_pdg",
        "t_pdg_parent",
        "Track_t_pdg",
        "Track_truth_pdg",
        # Generator weights (FLUKA --fluka / CrossSection)
        "GenWeights",
        "CrossSection",
        "Weight",
        # VetoNu
        "VetoNu0_raw_charge",
        "VetoNu1_raw_charge",
        "VetoNu0_charge",
        "VetoNu1_charge",
        "VetoNu0_reduced_charge",
        "VetoNu1_reduced_charge",
        "VetoNu0_localtime",
        "VetoNu1_localtime",
        "VetoNu0_time",
        "VetoNu1_time",
        "VetoNu0_status",
        "VetoNu1_status",
        # VetoGm (optional)
        "VetoGm0_raw_charge",
        "VetoGm1_raw_charge",
        "VetoGm0_localtime",
        "VetoGm1_localtime",
        # Timing
        "Timing0_charge",
        "Timing1_charge",
        "Timing2_charge",
        "Timing3_charge",
        "Timing0_raw_charge",
        "Timing1_raw_charge",
        "Timing2_raw_charge",
        "Timing3_raw_charge",
        "Timing0_localtime",
        "Timing1_localtime",
        "Timing2_localtime",
        "Timing3_localtime",
        # Preshower
        "Preshower0_charge",
        "Preshower1_charge",
        "Preshower0_raw_charge",
        "Preshower1_raw_charge",
        "Preshower2_raw_charge",
        "Preshower3_raw_charge",
        "Preshower0_localtime",
        "Preshower1_localtime",
        "Preshower0_time",
        "Preshower1_time",
        # Calo (all naming variants)
        "Calo_total_E_EM",
        "Calo0_E_EM",
        "Calo1_E_EM",
        "Calo2_E_EM",
        "Calo3_E_EM",
        "CaloHi0_raw_charge",
        "CaloHi1_raw_charge",
        "CaloHi2_raw_charge",
        "CaloHi3_raw_charge",
        "CaloLo0_raw_charge",
        "CaloLo1_raw_charge",
        "CaloLo2_raw_charge",
        "CaloLo3_raw_charge",
        "Calo0_raw_charge",
        "Calo1_raw_charge",
        "Calo2_raw_charge",
        "Calo3_raw_charge",
        # Muon scintillator (if present)
        "Muon0_raw_charge",
        "Muon1_raw_charge",
    ]
    for bname in veto_map.values():
        if bname:
            needed.append(bname)

    tree.SetBranchStatus("*", 0)
    present: set[str] = set()
    for name in needed:
        if tree.GetBranch(name):
            tree.SetBranchStatus(name, 1)
            present.add(name)

    for req in ("eventID", "longTracks", "Track_p0", "Track_pz0", "Track_Chi2", "truth_pdg"):
        if req not in present:
            raise RuntimeError(f"Missing required branch {req!r} in TTree 'nt'")
    return present


def _extract_primary_truth(tree: ROOT.TTree, present: set[str]) -> dict[str, float | int]:
    pdg_vec = tree.truth_pdg if "truth_pdg" in present else None
    n_t = len(pdg_vec) if pdg_vec is not None else 0
    if n_t <= 0:
        return {
            "truth_pdg": 0,
            "truth_e_gev": _nan(),
            "truth_px_gev": _nan(),
            "truth_py_gev": _nan(),
            "truth_pz_gev": _nan(),
            "truth_vx_mm": _nan(),
            "truth_vy_mm": _nan(),
            "truth_vz_mm": _nan(),
            "truth_mu_p_gev": _nan(),
        }

    # Pick primary muon (index 0 if |pdg|==13, else first |pdg|==13, else index 0)
    pidx = 0
    if abs(int(pdg_vec[0])) != 13:
        for k in range(n_t):
            if abs(int(pdg_vec[k])) == 13:
                pidx = k
                break

    pdg = int(pdg_vec[pidx])
    px = _safe_vec_val(tree.truth_px if "truth_px" in present else None, pidx) * MEV_TO_GEV
    py = _safe_vec_val(tree.truth_py if "truth_py" in present else None, pidx) * MEV_TO_GEV
    pz = _safe_vec_val(tree.truth_pz if "truth_pz" in present else None, pidx) * MEV_TO_GEV

    if math.isfinite(px) and math.isfinite(py) and math.isfinite(pz):
        p_gev = math.sqrt(px * px + py * py + pz * pz)
    elif "truth_P" in present:
        p_gev = _safe_vec_val(tree.truth_P, pidx) * MEV_TO_GEV
    else:
        p_gev = _nan()

    m_gev = _safe_vec_val(tree.truth_m if "truth_m" in present else None, pidx) * MEV_TO_GEV
    if not math.isfinite(m_gev) or m_gev < 0.0:
        m_gev = MUON_MASS_GEV if abs(pdg) == 13 else 0.0

    if "truth_E" in present:
        e_gev = _safe_vec_val(tree.truth_E, pidx) * MEV_TO_GEV
    elif math.isfinite(p_gev):
        e_gev = math.sqrt(p_gev * p_gev + m_gev * m_gev)
    else:
        e_gev = _nan()

    vx = _safe_extrap_val(tree.truth_prod_x if "truth_prod_x" in present else None, pidx)
    vy = _safe_extrap_val(tree.truth_prod_y if "truth_prod_y" in present else None, pidx)
    vz = _safe_extrap_val(tree.truth_prod_z if "truth_prod_z" in present else None, pidx)
    if not math.isfinite(vz) and "truth_dec_z" in present:
        vx = _safe_extrap_val(tree.truth_dec_x if "truth_dec_x" in present else None, pidx)
        vy = _safe_extrap_val(tree.truth_dec_y if "truth_dec_y" in present else None, pidx)
        vz = _safe_extrap_val(tree.truth_dec_z, pidx)

    return {
        "truth_pdg": pdg,
        "truth_e_gev": e_gev,
        "truth_px_gev": px,
        "truth_py_gev": py,
        "truth_pz_gev": pz,
        "truth_vx_mm": vx,
        "truth_vy_mm": vy,
        "truth_vz_mm": vz,
        "truth_mu_p_gev": p_gev if abs(pdg) == 13 else _nan(),
    }


def _extract_lead_track(tree: ROOT.TTree, present: set[str]) -> dict[str, float | int]:
    p0_vec = tree.Track_p0
    pz0_vec = tree.Track_pz0 if "Track_pz0" in present else p0_vec
    n_trks = len(p0_vec) if p0_vec is not None else 0
    if n_trks <= 0:
        return {"valid": 0}

    has_st = (
        "Track_InStation1" in present
        and "Track_InStation2" in present
        and "Track_InStation3" in present
    )
    st1 = tree.Track_InStation1 if has_st else None
    st2 = tree.Track_InStation2 if has_st else None
    st3 = tree.Track_InStation3 if has_st else None

    # Official definitions.yaml:109 selects ArgMax(Track_pz0) among 3-station tracks
    best_i = -1
    best_pz0_mev = -1.0e30
    for i in range(n_trks):
        if has_st:
            if not (int(st1[i]) > 0 and int(st2[i]) > 0 and int(st3[i]) > 0):
                continue
        pz_mev = float(pz0_vec[i]) if (pz0_vec is not None and i < len(pz0_vec)) else float(p0_vec[i])
        if math.isfinite(pz_mev) and pz_mev > best_pz0_mev:
            best_pz0_mev = pz_mev
            best_i = i

    if best_i < 0:
        return {"valid": 0}

    hs_list, _hs_st = _resolve_hitsets(tree, n_trks, present)
    if hs_list and best_i < len(hs_list):
        # IFT Station 0 occupies bits 23..18 (mask 0xFC0000) in Track_hitSet
        n_hits_st0 = bin((hs_list[best_i] >> 18) & 0x3F).count("1")
    else:
        n_hits_st0 = -1

    p0_gev = _safe_vec_val(tree.Track_p0, best_i) * MEV_TO_GEV
    px0_gev = _safe_vec_val(tree.Track_px0 if "Track_px0" in present else None, best_i) * MEV_TO_GEV
    py0_gev = _safe_vec_val(tree.Track_py0 if "Track_py0" in present else None, best_i) * MEV_TO_GEV
    pz0_gev = _safe_vec_val(tree.Track_pz0, best_i) * MEV_TO_GEV
    ndof = _safe_vec_val(tree.Track_nDoF if "Track_nDoF" in present else None, best_i)
    chi2 = _safe_vec_val(tree.Track_Chi2, best_i)
    chi2_ndf = (chi2 / ndof) if (math.isfinite(chi2) and math.isfinite(ndof) and ndof > 0.0) else _nan()

    if math.isfinite(px0_gev) and math.isfinite(py0_gev) and math.isfinite(pz0_gev) and pz0_gev > 0.0:
        theta_mrad = 1000.0 * math.atan2(math.hypot(px0_gev, py0_gev), pz0_gev)
    else:
        theta_mrad = _nan()

    x_vn = _safe_extrap_val(tree.Track_X_atVetoNu if "Track_X_atVetoNu" in present else None, best_i)
    y_vn = _safe_extrap_val(tree.Track_Y_atVetoNu if "Track_Y_atVetoNu" in present else None, best_i)
    r_vn = math.hypot(x_vn, y_vn) if (math.isfinite(x_vn) and math.isfinite(y_vn)) else _nan()

    x_v1 = _safe_extrap_val(
        tree.Track_X_atVetoStation1 if "Track_X_atVetoStation1" in present else None, best_i
    )
    y_v1 = _safe_extrap_val(
        tree.Track_Y_atVetoStation1 if "Track_Y_atVetoStation1" in present else None, best_i
    )

    # Exact parity with definitions.yaml:130-131 & Blueprint §0.5: r_ift = hypot(X/Y_atVetoStation2)
    x_v2 = _safe_extrap_val(
        tree.Track_X_atVetoStation2 if "Track_X_atVetoStation2" in present else None, best_i
    )
    y_v2 = _safe_extrap_val(
        tree.Track_Y_atVetoStation2 if "Track_Y_atVetoStation2" in present else None, best_i
    )
    r_ift = math.hypot(x_v2, y_v2) if (math.isfinite(x_v2) and math.isfinite(y_v2)) else _nan()

    x_trig = _safe_extrap_val(tree.Track_X_atTrig if "Track_X_atTrig" in present else None, best_i)
    y_trig = _safe_extrap_val(tree.Track_Y_atTrig if "Track_Y_atTrig" in present else None, best_i)
    r_max = _safe_extrap_val(
        tree.Track_r_atMaxRadius if "Track_r_atMaxRadius" in present else None, best_i
    )

    in_st0 = _safe_vec_int(tree.Track_InStation0 if "Track_InStation0" in present else None, best_i, 0)

    # Track-truth PDG link for secondary non-muon lead-track auditing (GeoBkgSim addendum #942)
    trk_t_pdg = 0
    for b_tpdg in ("t_pdg", "Track_t_pdg", "Track_truth_pdg"):
        if b_tpdg in present:
            trk_t_pdg = _safe_vec_int(getattr(tree, b_tpdg), best_i, 0)
            break
    trk_t_par_pdg = _safe_vec_int(
        tree.t_pdg_parent if "t_pdg_parent" in present else None, best_i, 0
    )

    return {
        "valid": 1,
        "p0_gev": p0_gev,
        "px0_gev": px0_gev,
        "py0_gev": py0_gev,
        "pz0_gev": pz0_gev,
        "charge": _safe_vec_int(tree.Track_charge if "Track_charge" in present else None, best_i, 0),
        "n_layers": _safe_vec_int(tree.Track_nLayers if "Track_nLayers" in present else None, best_i, 0),
        "ndof": ndof,
        "chi2": chi2,
        "chi2_ndf": chi2_ndf,
        "theta_mrad": theta_mrad,
        "r_max": r_max,
        "r_ift": r_ift,
        "x_ift": x_v2,
        "y_ift": y_v2,
        "r_vn": r_vn,
        "x_vn": x_vn,
        "y_vn": y_vn,
        "x_v1": x_v1,
        "y_v1": y_v1,
        "x_trig": x_trig,
        "y_trig": y_trig,
        "n_hits_st0": int(n_hits_st0),
        "in_station0": 1 if in_st0 > 0 else 0,
        "lead_trk_truth_pdg": int(trk_t_pdg),
        "lead_trk_truth_parent_pdg": int(trk_t_par_pdg),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--prong", required=True, choices=["A", "B"])
    ap.add_argument("--stratum", required=True)
    ap.add_argument("--stratum-id", type=int, required=True)
    ap.add_argument("--geom", required=True)
    ap.add_argument("--run", type=int, required=True)
    ap.add_argument("--segment", type=int, required=True)
    ap.add_argument("--skip", type=int, required=True)
    ap.add_argument("--nevents", type=int, required=True)
    ap.add_argument("--is-canary", type=int, required=True, choices=[0, 1])
    ap.add_argument("--config-hash", required=True)
    ap.add_argument("--phys-bck", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--sim-wall-s", type=float, default=0.0)
    ap.add_argument("--digi-wall-s", type=float, default=0.0)
    ap.add_argument("--reco-wall-s", type=float, default=0.0)
    ap.add_argument("--ntup-wall-s", type=float, default=0.0)
    args = ap.parse_args()

    t0 = time.monotonic()
    if args.run not in ALLOWED_PILOT_RUNS:
        raise RuntimeError(f"BLINDING VIOLATION: run={args.run} not in ALLOWED_PILOT_RUNS")

    fin = ROOT.TFile.Open(args.phys_bck, "READ")
    if not fin or fin.IsZombie():
        raise RuntimeError(f"Failed to open phys_bck={args.phys_bck}")
    nt = fin.Get("nt")
    if not nt:
        raise RuntimeError("Missing TTree 'nt' in phys_bck.root")

    n_entries = int(nt.GetEntries())
    veto_schema, veto_map = _detect_veto_schema(nt)
    present = _enable_nt_branches(nt, veto_map)

    # Zstd-9 compact output ROOT file (509 = CompressionSettings(kZSTD, 9))
    comp = int(ROOT.CompressionSettings(ROOT.RCompressionSetting.EAlgorithm.kZSTD, 9))
    fout = ROOT.TFile.Open(args.out_root, "RECREATE", "", comp)
    if not fout or fout.IsZombie():
        raise RuntimeError(f"Failed to create compact shard: {args.out_root}")
    out_tree = ROOT.TTree("s227_pilot", "Stage 227 WP2 Custom Calypso/Geant4 Pilot (MC-Only)")

    int_branches = (
        "run",
        "stratum_id",
        "is_calonu_geom",
        "is_canary",
        "is_prong_b",
        "segment",
        "source_entry",
        "longTracks",
        "has_lead_track",
        "charge",
        "n_layers",
        "n_hits_st0",
        "in_station0",
        "n_clusters0",
        "n_clusters1",
        "n_clusters2",
        "n_clusters3",
        "vn_status",
        "truth_pdg",
        "lead_trk_truth_pdg",
        "lead_trk_truth_parent_pdg",
    )
    long_branches = ("event_id",)
    dbl_branches = (
        "truth_e_gev",
        "truth_px_gev",
        "truth_py_gev",
        "truth_pz_gev",
        "truth_vx_mm",
        "truth_vy_mm",
        "truth_vz_mm",
        "truth_mu_p_gev",
        "gen_weight",
    )
    flt_branches = (
        "q0_raw",
        "q1_raw",
        "q0_red",
        "q1_red",
        "dt0",
        "dt1",
        "raw_delay_max",
        "gm0_q_raw",
        "gm1_q_raw",
        "gm0_dt_raw",
        "gm1_dt_raw",
        "v10_q_raw",
        "v11_q_raw",
        "v20_q",
        "v21_q",
        "tim_q_match",
        "dy_tim_mm",
        "ps0_q",
        "ps1_q",
        "ps0_q_maxraw",
        "ps1_q_maxraw",
        "ps2_q_raw",
        "ps3_q_raw",
        "calo_q_sum",
        "mu0_q_raw",
        "mu1_q_raw",
        "calo_e_em_gev",
        "dt_tof_ps_v2",
        "p0_gev",
        "pz0_gev",
        "px0_gev",
        "py0_gev",
        "ndof",
        "chi2",
        "chi2_ndf",
        "theta_mrad",
        "r_max",
        "r_ift",
        "x_ift",
        "y_ift",
        "r_vn",
        "x_vn",
        "y_vn",
        "x_v1",
        "y_v1",
        "x_trig",
        "y_trig",
    )

    ibuf = {k: array("i", [0]) for k in int_branches}
    lbuf = {k: array("q", [0]) for k in long_branches}
    dbuf = {k: array("d", [0.0]) for k in dbl_branches}
    fbuf = {k: array("f", [0.0]) for k in flt_branches}

    for k, arr in ibuf.items():
        out_tree.Branch(k, arr, f"{k}/I")
    for k, arr in lbuf.items():
        out_tree.Branch(k, arr, f"{k}/L")
    for k, arr in dbuf.items():
        out_tree.Branch(k, arr, f"{k}/D")
    for k, arr in fbuf.items():
        out_tree.Branch(k, arr, f"{k}/F")

    # Exact WP1 packVnStatus(st0, st1) matching s227_vault_and_mc_extractor.cxx:195-261
    # bit0=Vn0GoodTiming, bit1=Vn1GoodTiming, bit2/3=Overflow, bit4/5=GFitFailed, bit6/7=GoodCharge
    def _pack_vn_status(st0: int, st1: int) -> int:
        out = 0
        fatal_mask = (1 << 3) | (1 << 6) | (1 << 7) | (1 << 8)
        if st0 in (0, 512):
            out |= 1 << 0
        if st1 in (0, 512):
            out |= 1 << 1
        if st0 >= 0 and (st0 & (1 << 2)) != 0:
            out |= 1 << 2
        if st1 >= 0 and (st1 & (1 << 2)) != 0:
            out |= 1 << 3
        if st0 >= 0 and (st0 & (1 << 4)) != 0:
            out |= 1 << 4
        if st1 >= 0 and (st1 & (1 << 4)) != 0:
            out |= 1 << 5
        if st0 >= 0 and (st0 & ~0x3FF) == 0 and (st0 & fatal_mask) == 0:
            out |= 1 << 6
        if st1 >= 0 and (st1 & ~0x3FF) == 0 and (st1 & fatal_mask) == 0:
            out |= 1 << 7
        return out

    gen_weight_source = "unit_default"
    sum_gen_weight = 0.0
    min_gen_weight = float("inf")
    max_gen_weight = float("-inf")

    is_calonu_geom = 1 if args.geom == "TI12MCCaloNu" else 0
    is_prong_b = 1 if args.prong == "B" else 0

    # Determine Calo charge prefix once
    calo_hi_ok = any(f"CaloHi{k}_raw_charge" in present for k in range(4))
    calo_lo_ok = any(f"CaloLo{k}_raw_charge" in present for k in range(4))
    calo_std_ok = any(f"Calo{k}_raw_charge" in present for k in range(4))

    vn0_t_br = "VetoNu0_localtime" if "VetoNu0_localtime" in present else "VetoNu0_time"
    vn1_t_br = "VetoNu1_localtime" if "VetoNu1_localtime" in present else "VetoNu1_time"
    ps0_t_br = "Preshower0_localtime" if "Preshower0_localtime" in present else "Preshower0_time"
    ps1_t_br = "Preshower1_localtime" if "Preshower1_localtime" in present else "Preshower1_time"

    n_long_trk = 0
    n_pass_down_scint = 0
    n_quiet_vn_raw30 = 0
    n_lead_trk_with_truth_pdg = 0
    n_secondary_non_mu_lead_trk = 0
    lead_trk_truth_branch_present = any(
        b in present for b in ("t_pdg", "Track_t_pdg", "Track_truth_pdg")
    )
    p0_vals: list[float] = []
    vz_vals: list[float] = []

    for i in range(n_entries):
        nt.GetEntry(i)

        ibuf["run"][0] = int(args.run)
        lbuf["event_id"][0] = _safe_scalar_int(nt, "eventID", present, i)
        ibuf["stratum_id"][0] = int(args.stratum_id)
        ibuf["is_calonu_geom"][0] = is_calonu_geom
        ibuf["is_canary"][0] = int(args.is_canary)
        ibuf["is_prong_b"][0] = is_prong_b
        ibuf["segment"][0] = int(args.segment)
        ibuf["source_entry"][0] = int(args.skip) + i

        lt = _safe_scalar_int(nt, "longTracks", present, 0)
        ibuf["longTracks"][0] = lt
        for k in range(4):
            ibuf[f"n_clusters{k}"][0] = _safe_scalar_int(nt, f"nClusters{k}", present, -1)

        # VetoNu
        q0_raw = _safe_scalar(
            nt,
            "VetoNu0_raw_charge" if "VetoNu0_raw_charge" in present else "VetoNu0_charge",
            present,
        )
        q1_raw = _safe_scalar(
            nt,
            "VetoNu1_raw_charge" if "VetoNu1_raw_charge" in present else "VetoNu1_charge",
            present,
        )
        q0_red = _safe_scalar(nt, "VetoNu0_reduced_charge", present)
        q1_red = _safe_scalar(nt, "VetoNu1_reduced_charge", present)
        s0 = _safe_scalar_int(nt, "VetoNu0_status", present, -1)
        s1 = _safe_scalar_int(nt, "VetoNu1_status", present, -1)
        vn_status = _pack_vn_status(s0, s1)
        fbuf["q0_raw"][0] = q0_raw
        fbuf["q1_raw"][0] = q1_raw
        fbuf["q0_red"][0] = q0_red
        fbuf["q1_red"][0] = q1_red
        ibuf["vn_status"][0] = vn_status

        # VetoGm (optional)
        fbuf["gm0_q_raw"][0] = _safe_scalar(nt, "VetoGm0_raw_charge", present)
        fbuf["gm1_q_raw"][0] = _safe_scalar(nt, "VetoGm1_raw_charge", present)
        gm0_t = _safe_scalar(nt, "VetoGm0_localtime", present)
        gm1_t = _safe_scalar(nt, "VetoGm1_localtime", present)

        # Normalized 3-era Veto
        v10_raw = _safe_scalar(nt, veto_map["v10_raw"], present) if veto_map["v10_raw"] else _nan()
        v11_raw = _safe_scalar(nt, veto_map["v11_raw"], present) if veto_map["v11_raw"] else _nan()
        v20_q = _safe_scalar(nt, veto_map["v20_q"], present) if veto_map["v20_q"] else _nan()
        v21_q = _safe_scalar(nt, veto_map["v21_q"], present) if veto_map["v21_q"] else _nan()
        fbuf["v10_q_raw"][0] = v10_raw
        fbuf["v11_q_raw"][0] = v11_raw
        fbuf["v20_q"][0] = v20_q
        fbuf["v21_q"][0] = v21_q

        # Preshower
        ps0_q = _safe_scalar(
            nt, "Preshower0_charge" if "Preshower0_charge" in present else "Preshower0_raw_charge", present
        )
        ps1_q = _safe_scalar(
            nt, "Preshower1_charge" if "Preshower1_charge" in present else "Preshower1_raw_charge", present
        )
        ps0_raw = _safe_scalar(nt, "Preshower0_raw_charge", present)
        ps1_raw = _safe_scalar(nt, "Preshower1_raw_charge", present)
        ps0_max = max(ps0_q, ps0_raw) if (math.isfinite(ps0_q) and math.isfinite(ps0_raw)) else (
            ps0_q if math.isfinite(ps0_q) else ps0_raw
        )
        ps1_max = max(ps1_q, ps1_raw) if (math.isfinite(ps1_q) and math.isfinite(ps1_raw)) else (
            ps1_q if math.isfinite(ps1_q) else ps1_raw
        )
        fbuf["ps0_q"][0] = ps0_q
        fbuf["ps1_q"][0] = ps1_q
        fbuf["ps0_q_maxraw"][0] = ps0_max
        fbuf["ps1_q_maxraw"][0] = ps1_max
        fbuf["ps2_q_raw"][0] = _safe_scalar(nt, "Preshower2_raw_charge", present)
        fbuf["ps3_q_raw"][0] = _safe_scalar(nt, "Preshower3_raw_charge", present)

        # Calo
        if calo_hi_ok:
            calo_q_sum = sum(
                val
                for k in range(4)
                for val in (_safe_scalar(nt, f"CaloHi{k}_raw_charge", present, 0.0),)
                if math.isfinite(val)
            )
        elif calo_lo_ok:
            calo_q_sum = sum(
                val
                for k in range(4)
                for val in (_safe_scalar(nt, f"CaloLo{k}_raw_charge", present, 0.0),)
                if math.isfinite(val)
            )
        elif calo_std_ok:
            calo_q_sum = sum(
                val
                for k in range(4)
                for val in (_safe_scalar(nt, f"Calo{k}_raw_charge", present, 0.0),)
                if math.isfinite(val)
            )
        else:
            calo_q_sum = _nan()
        fbuf["calo_q_sum"][0] = calo_q_sum

        # Calo_total_E_EM is unconditionally in MeV (NtupleDumperAlg.cxx:1543, Canonical Lock #959)
        if "Calo_total_E_EM" in present:
            ce = _safe_scalar(nt, "Calo_total_E_EM", present)
            fbuf["calo_e_em_gev"][0] = (ce * MEV_TO_GEV) if math.isfinite(ce) else _nan()
        elif any(f"Calo{k}_E_EM" in present for k in range(4)):
            vals = [_safe_scalar(nt, f"Calo{k}_E_EM", present) for k in range(4)]
            fin_vals = [v for v in vals if math.isfinite(v)]
            fbuf["calo_e_em_gev"][0] = (sum(fin_vals) * MEV_TO_GEV) if fin_vals else _nan()
        else:
            fbuf["calo_e_em_gev"][0] = _nan()

        fbuf["mu0_q_raw"][0] = _safe_scalar(nt, "Muon0_raw_charge", present)
        fbuf["mu1_q_raw"][0] = _safe_scalar(nt, "Muon1_raw_charge", present)

        # Lead track
        lead = _extract_lead_track(nt, present) if lt > 0 else {"valid": 0}
        has_lead = int(lead["valid"])
        ibuf["has_lead_track"][0] = has_lead

        if has_lead == 1:
            n_long_trk += 1
            ibuf["charge"][0] = int(lead["charge"])
            ibuf["n_layers"][0] = int(lead["n_layers"])
            ibuf["n_hits_st0"][0] = int(lead["n_hits_st0"])
            ibuf["in_station0"][0] = int(lead["in_station0"])
            trk_t_pdg = int(lead["lead_trk_truth_pdg"])
            ibuf["lead_trk_truth_pdg"][0] = trk_t_pdg
            ibuf["lead_trk_truth_parent_pdg"][0] = int(lead["lead_trk_truth_parent_pdg"])
            if trk_t_pdg != 0:
                n_lead_trk_with_truth_pdg += 1
                if abs(trk_t_pdg) != 13:
                    n_secondary_non_mu_lead_trk += 1
            for k in (
                "p0_gev",
                "pz0_gev",
                "px0_gev",
                "py0_gev",
                "ndof",
                "chi2",
                "chi2_ndf",
                "theta_mrad",
                "r_max",
                "r_ift",
                "x_ift",
                "y_ift",
                "r_vn",
                "x_vn",
                "y_vn",
                "x_v1",
                "y_v1",
                "x_trig",
                "y_trig",
            ):
                fbuf[k][0] = float(lead[k])
            if math.isfinite(float(lead["p0_gev"])) and float(lead["p0_gev"]) > 0.0:
                p0_vals.append(float(lead["p0_gev"]))
            y_trig = float(lead["y_trig"])
        else:
            ibuf["charge"][0] = 0
            ibuf["n_layers"][0] = 0
            ibuf["n_hits_st0"][0] = 0
            ibuf["in_station0"][0] = 0
            ibuf["lead_trk_truth_pdg"][0] = 0
            ibuf["lead_trk_truth_parent_pdg"][0] = 0
            for k in (
                "p0_gev",
                "pz0_gev",
                "px0_gev",
                "py0_gev",
                "ndof",
                "chi2",
                "chi2_ndf",
                "theta_mrad",
                "r_max",
                "r_ift",
                "x_ift",
                "y_ift",
                "r_vn",
                "x_vn",
                "y_vn",
                "x_v1",
                "y_v1",
                "x_trig",
                "y_trig",
            ):
                fbuf[k][0] = _nan()
            y_trig = _nan()

        # Timing station matched charge (definitions.yaml:120-122)
        t0_q = _safe_scalar(
            nt, "Timing0_charge" if "Timing0_charge" in present else "Timing0_raw_charge", present
        )
        t1_q = _safe_scalar(
            nt, "Timing1_charge" if "Timing1_charge" in present else "Timing1_raw_charge", present
        )
        t2_q = _safe_scalar(
            nt, "Timing2_charge" if "Timing2_charge" in present else "Timing2_raw_charge", present
        )
        t3_q = _safe_scalar(
            nt, "Timing3_charge" if "Timing3_charge" in present else "Timing3_raw_charge", present
        )
        t_bot = (t0_q + t1_q) if (math.isfinite(t0_q) and math.isfinite(t1_q)) else _nan()
        t_top = (t2_q + t3_q) if (math.isfinite(t2_q) and math.isfinite(t3_q)) else _nan()
        if math.isfinite(y_trig):
            if y_trig > 20.0:
                tim_q_match = t_top
            elif y_trig < -20.0:
                tim_q_match = t_bot
            else:
                tim_q_match = (t_top + t_bot) if (math.isfinite(t_top) and math.isfinite(t_bot)) else _nan()
        else:
            # Fail-closed matching definitions.yaml:119 (std::isfinite(Lead_Track_Y_atTrig))
            tim_q_match = _nan()
        fbuf["tim_q_match"][0] = tim_q_match
        # Trigger station vertical center is y = -5.0 mm (Blueprint §0.5, WP1 extractor:3104)
        fbuf["dy_tim_mm"][0] = (y_trig - (-5.0)) if math.isfinite(y_trig) else _nan()

        # Raw timing differences & PS-Veto2 TOF
        vn0_t = _safe_scalar(nt, vn0_t_br, present)
        vn1_t = _safe_scalar(nt, vn1_t_br, present)
        v20_t = _safe_scalar(nt, veto_map["v20_t"], present) if veto_map["v20_t"] else _nan()
        v21_t = _safe_scalar(nt, veto_map["v21_t"], present) if veto_map["v21_t"] else _nan()
        ps0_t = _safe_scalar(nt, ps0_t_br, present)
        ps1_t = _safe_scalar(nt, ps1_t_br, present)

        v2_ts = [t for t in (v20_t, v21_t) if math.isfinite(t)]
        ps_ts = [t for t in (ps0_t, ps1_t) if math.isfinite(t)]
        v2_t_mean = (sum(v2_ts) / len(v2_ts)) if v2_ts else _nan()
        ps_t_mean = (sum(ps_ts) / len(ps_ts)) if ps_ts else _nan()
        fbuf["dt_tof_ps_v2"][0] = (
            (ps_t_mean - v2_t_mean) if (math.isfinite(ps_t_mean) and math.isfinite(v2_t_mean)) else _nan()
        )
        dt0_val = (vn0_t - v2_t_mean) if (math.isfinite(vn0_t) and math.isfinite(v2_t_mean)) else _nan()
        dt1_val = (vn1_t - v2_t_mean) if (math.isfinite(vn1_t) and math.isfinite(v2_t_mean)) else _nan()
        fbuf["dt0"][0] = dt0_val
        fbuf["dt1"][0] = dt1_val
        dts = [x for x in (dt0_val, dt1_val) if math.isfinite(x)]
        fbuf["raw_delay_max"][0] = max(dts) if dts else _nan()
        fbuf["gm0_dt_raw"][0] = (
            (gm0_t - v2_t_mean) if (math.isfinite(gm0_t) and math.isfinite(v2_t_mean)) else _nan()
        )
        fbuf["gm1_dt_raw"][0] = (
            (gm1_t - v2_t_mean) if (math.isfinite(gm1_t) and math.isfinite(v2_t_mean)) else _nan()
        )

        # Truth primary (stored in IEEE-754 float64 /D to avoid float32 boundary clipping)
        tr = _extract_primary_truth(nt, present)
        ibuf["truth_pdg"][0] = int(tr["truth_pdg"])
        for k in (
            "truth_e_gev",
            "truth_px_gev",
            "truth_py_gev",
            "truth_pz_gev",
            "truth_vx_mm",
            "truth_vy_mm",
            "truth_vz_mm",
            "truth_mu_p_gev",
        ):
            dbuf[k][0] = float(tr[k])
        if math.isfinite(tr["truth_vz_mm"]):
            vz_vals.append(float(tr["truth_vz_mm"]))

        # Per-event generator weight (FLUKA GenWeights[0] / CrossSection / Weight; 1.0 for particle gun)
        gw = 1.0
        if is_prong_b == 1:
            gw_found = False
            if "GenWeights" in present:
                gw0 = _safe_vec_val(nt.GenWeights, 0)
                if math.isfinite(gw0) and gw0 > 0.0:
                    gw = gw0
                    gw_found = True
                    gen_weight_source = "GenWeights[0]"
            if not gw_found and "CrossSection" in present:
                cs = _safe_scalar(nt, "CrossSection", present)
                if math.isfinite(cs) and cs > 0.0:
                    gw = cs
                    gw_found = True
                    gen_weight_source = "CrossSection"
            if not gw_found and "Weight" in present:
                wt = _safe_scalar(nt, "Weight", present)
                if math.isfinite(wt) and wt > 0.0:
                    gw = wt
                    gw_found = True
                    gen_weight_source = "Weight"
        dbuf["gen_weight"][0] = float(gw)
        sum_gen_weight += float(gw)
        if gw < min_gen_weight:
            min_gen_weight = float(gw)
        if gw > max_gen_weight:
            max_gen_weight = float(gw)

        # Diagnostics counters
        pass_down = (
            has_lead == 1
            and math.isfinite(v20_q)
            and v20_q > 40.0
            and math.isfinite(v21_q)
            and v21_q > 40.0
            and math.isfinite(tim_q_match)
            and tim_q_match > 20.0
            and math.isfinite(ps0_q)
            and ps0_q > 2.5
            and math.isfinite(ps1_q)
            and ps1_q > 2.5
        )
        if pass_down:
            n_pass_down_scint += 1
            if (
                math.isfinite(q0_raw)
                and q0_raw < 30.0
                and math.isfinite(q1_raw)
                and q1_raw < 30.0
            ):
                n_quiet_vn_raw30 += 1

        out_tree.Fill()

    fout.Write("", ROOT.TObject.kOverwrite)
    fout.Close()
    fin.Close()

    median_truth_vz_mm = round(statistics.median(vz_vals), 3) if vz_vals else None
    if is_prong_b == 1:
        if median_truth_vz_mm is None or not (median_truth_vz_mm < -3500.0):
            raise RuntimeError(
                f"Prong-B vertex z sign check FAILED for {args.job_id}: "
                f"median_truth_vz_mm={median_truth_vz_mm} "
                "(expected < -3500.0 mm upstream of VetoNu, NOT +3990 mm behind calorimeter!)"
            )

    reduce_wall_s = time.monotonic() - t0
    shard_size_mb = Path(args.out_root).stat().st_size / (1024.0 * 1024.0)
    total_wall_s = (
        float(args.sim_wall_s)
        + float(args.digi_wall_s)
        + float(args.reco_wall_s)
        + float(args.ntup_wall_s)
        + reduce_wall_s
    )

    summary = {
        "status": "ok",
        "job_id": args.job_id,
        "prong": args.prong,
        "stratum": args.stratum,
        "stratum_id": int(args.stratum_id),
        "geom": args.geom,
        "run": int(args.run),
        "segment": int(args.segment),
        "skip": int(args.skip),
        "nevents": int(args.nevents),
        "is_canary": bool(args.is_canary),
        "config_hash": args.config_hash,
        "is_mc": True,
        "blinding_leaked_data": 0,
        "zero_xaods_on_eos": True,
        "veto_schema_detected": veto_schema,
        "n_entries_nt": n_entries,
        "n_gen": n_entries,
        "n_long_trk": n_long_trk,
        "n_pass_down_scint": n_pass_down_scint,
        "n_quiet_vn_raw30": n_quiet_vn_raw30,
        "full_secondary_showers_preserved": True,
        "lead_trk_truth_branch_present": bool(lead_trk_truth_branch_present),
        "n_lead_trk_with_truth_pdg": n_lead_trk_with_truth_pdg,
        "n_secondary_non_mu_lead_trk": n_secondary_non_mu_lead_trk,
        "secondary_non_mu_lead_trk_frac": (
            round(float(n_secondary_non_mu_lead_trk) / float(n_lead_trk_with_truth_pdg), 6)
            if n_lead_trk_with_truth_pdg > 0
            else None
        ),
        "gen_weight_source": gen_weight_source,
        "sum_gen_weight": round(sum_gen_weight, 6),
        "min_gen_weight": round(min_gen_weight, 6) if math.isfinite(min_gen_weight) else None,
        "max_gen_weight": round(max_gen_weight, 6) if math.isfinite(max_gen_weight) else None,
        "median_p0_gev": round(statistics.median(p0_vals), 4) if p0_vals else None,
        "median_truth_vz_mm": median_truth_vz_mm,
        "shard_size_mb": round(shard_size_mb, 4),
        "sim_wall_s": round(float(args.sim_wall_s), 3),
        "digi_wall_s": round(float(args.digi_wall_s), 3),
        "reco_wall_s": round(float(args.reco_wall_s), 3),
        "ntup_wall_s": round(float(args.ntup_wall_s), 3),
        "reduce_wall_s": round(reduce_wall_s, 3),
        "total_wall_s": round(total_wall_s, 3),
    }
    out_json_path = Path(args.out_json)
    tmp_json_path = out_json_path.with_suffix(".json.tmp")
    tmp_json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_json_path, out_json_path)
    print(
        f"[reduce_s227_custom_mc_shard] OK job={args.job_id} geom={args.geom} "
        f"n_gen={n_entries} longTrk={n_long_trk} downScint={n_pass_down_scint} "
        f"quietVN={n_quiet_vn_raw30} size={shard_size_mb:.3f} MB wall={total_wall_s:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


# ---------------------------------------------------------------------------
# 4. Worker Bundle, Isolated Env C -> Env A Runner & HTCondor Submitter
# ---------------------------------------------------------------------------

def write_worker_bundle(
    stage_dir: Path,
    full_jobs: list[dict[str, Any]],
) -> Path:
    """Pack FULL jobs_manifest.json + compact Zstd-9 reducer into bundle.tar.gz."""
    if not full_jobs:
        raise ValueError("Cannot write worker bundle with empty full_jobs list")
    for j in full_jobs:
        assert_mc_only_job(j)

    bundle_src = stage_dir / "bundle_src"
    shutil.rmtree(bundle_src, ignore_errors=True)
    bundle_src.mkdir(parents=True, exist_ok=True)

    manifest_path = bundle_src / "jobs_manifest.json"
    manifest_path.write_text(json.dumps(full_jobs, indent=2) + "\n", encoding="utf-8")

    reducer_path = bundle_src / "reduce_s227_custom_mc_shard.py"
    reducer_path.write_text(REDUCER_SCRIPT_SRC, encoding="utf-8")
    reducer_path.chmod(0o755)

    bundle_path = stage_dir / "bundle.tar.gz"
    with tarfile.open(bundle_path, "w:gz") as tar:
        tar.add(manifest_path, arcname="jobs_manifest.json")
        tar.add(reducer_path, arcname="reduce_s227_custom_mc_shard.py")
    return bundle_path


def render_runner_script(eos_tmp_root: Path) -> str:
    """Render worker bash runner enforcing pristine Env C -> Env A isolation and zero xAODs on EOS."""
    tmp_url_base = to_xrootd_url(str(eos_tmp_root)).rstrip("/")
    allowed_runs_csv = ",".join(str(r) for r in sorted(ALLOWED_PILOT_RUNS))
    return f"""#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <job_id>" >&2
    exit 2
fi
JOB_ID="$1"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export CCACHE_DISABLE=1
export XrdSecPROTOCOL=krb5,unix
export XRD_PARALLELEVTLOOP=1
export XRD_SUBSTREAMSPERCHANNEL=1
export XRD_STREAMTIMEOUT=600
unset XRD_READAHEAD

SCRATCH=$(mktemp -d "${{_CONDOR_SCRATCH_DIR:-/tmp}}/s227_cmc_${{JOB_ID}}.XXXXXX")
cleanup() {{
    cd / 2>/dev/null || true
    rm -rf "$SCRATCH"
}}
trap cleanup EXIT

tar -xzf bundle.tar.gz -C "$SCRATCH"
cd "$SCRATCH"

# Parse job spec and enforce MC-Only Blinding Lock on worker
JOB_ENV="$SCRATCH/job_env.sh"
python3 - "$SCRATCH/jobs_manifest.json" "$JOB_ID" "$JOB_ENV" <<'PY'
import json, shlex, sys
from pathlib import Path

jobs = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
by_id = {{j["job_id"]: j for j in jobs}}
jid = sys.argv[2]
if jid not in by_id:
    raise SystemExit(f"ERROR: job_id={{jid!r}} not found in jobs_manifest.json")
j = by_id[jid]

allowed_runs = {{{allowed_runs_csv}}}
allowed_geoms = {{"TI12MC04", "TI12MCCaloNu"}}
forbidden = (
    "/phys/", "/data22", "/data23", "/data24", "/data25", "/data26",
    "physics_Main", "/2022/", "/2023/", "/2024/", "/2025/", "/2026/",
    "Faser-Physics", "Run3PhysicsVault/data",
)

if j.get("is_mc") is not True:
    raise SystemExit(f"BLINDING VIOLATION: is_mc != True for {{jid}}")
run = int(j["run"])
if run not in allowed_runs:
    raise SystemExit(f"BLINDING VIOLATION: unauthorized run={{run}} for {{jid}}")
geom = str(j.get("geom", ""))
if geom not in allowed_geoms:
    raise SystemExit(f"ERROR: unauthorized geom={{geom!r}} for {{jid}}")
for k, v in j.items():
    if isinstance(v, str):
        v_low = v.lower()
        for tok in forbidden:
            if tok.lower() in v_low:
                raise SystemExit(f"BLINDING VIOLATION: forbidden token {{tok!r}} in {{k}}={{v!r}}")

prong = str(j["prong"])
if prong not in ("A", "B"):
    raise SystemExit(f"ERROR: invalid prong={{prong!r}}")

env_map = {{
    "PRONG": prong,
    "STRATUM": str(j["stratum"]),
    "STRATUM_ID": str(int(j["stratum_id"])),
    "SHORT_TAG": str(j["short_tag"]),
    "RUN": str(run),
    "RUN_PAD": f"{{run:06d}}",
    "SEGMENT": str(int(j["segment"])),
    "SEG_PAD": f"{{int(j['segment']):05d}}",
    "GEOM": geom,
    "NEV": str(int(j["nevents"])),
    "SKIP": str(int(j["skip"])),
    "IS_CANARY": "1" if j.get("is_canary") else "0",
    "CONFIG_HASH": str(j["config_hash"]),
    "XPOS_MM": str(j.get("xpos_mm", 10.0)),
    "YPOS_MM": str(j.get("ypos_mm", -21.0)),
    "ZPOS_MM": str(j.get("zpos_mm", -3200.0)),
    "R_MIN_MM": str(j.get("r_min_mm", 0.0)),
    "R_MAX_MM": str(j.get("r_max_mm", 130.0)),
    "SIGMA_THETA_RAD": str(j.get("sigma_theta_rad", 0.03)),
    "MIN_E_GEV": str(j.get("min_e_gev", 25.0)),
    "MAX_E_GEV": str(j.get("max_e_gev", 2000.0)),
    "EVNT_PATH": str(j.get("evnt_path", "")),
    "EVNT_URL": str(j.get("evnt_url", "")),
}}
Path(sys.argv[3]).write_text(
    "\\n".join(f"{{k}}={{shlex.quote(v)}}" for k, v in env_map.items()) + "\\n",
    encoding="utf-8",
)
PY
# shellcheck disable=SC1090
source "$JOB_ENV"

echo "[$(date -u +%FT%TZ)] Start WP2 job=${{JOB_ID}} prong=${{PRONG}} stratum=${{STRATUM}} geom=${{GEOM}} run=${{RUN}} seg=${{SEGMENT}} skip=${{SKIP}} nev=${{NEV}} host=$(hostname -f 2>/dev/null || hostname)"

SUB_DIR="$SCRATCH/calypso_work"
ENV_DIR="$SCRATCH/calypso_env"
TIMING_FILE="$SCRATCH/calypso_wall.env"
mkdir -p "$SUB_DIR/tmp" "$ENV_DIR"

# Step 1: Pristine Env C Subshell (Athena,24.0.41 + TIER3_CALYPSO_RUN gcc13.1.0)
(
    set -euo pipefail
    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export NUMEXPR_NUM_THREADS=1
    export VECLIB_MAXIMUM_THREADS=1
    export NUMBA_NUM_THREADS=1
    export TMPDIR="$SUB_DIR/tmp"
    export XrdSecPROTOCOL=krb5,unix
    export XRD_PARALLELEVTLOOP=1
    export XRD_SUBSTREAMSPERCHANNEL=1
    export XRD_STREAMTIMEOUT=600
    unset XRD_READAHEAD

    unset LD_LIBRARY_PATH PYTHONPATH CMAKE_PREFIX_PATH ATLAS_LOCAL_ROOT_BASE AtlasSetup \\
          WorkDir_DIR Calypso_DIR Athena_DIR CALIBPATH DATAPATH \\
          Calypso_SET_UP Calypso_EXTONLY_SET_UP Calypso_RELONLY_SET_UP \\
          WorkDir_SET_UP WorkDir_EXTONLY_SET_UP WorkDir_RELONLY_SET_UP \\
          FASER_ACTS_MATERIAL_MAP FASER_ACTS_UNROTATED_MATERIAL_MAP \\
          JOBOPTSEARCHPATH ROOT_INCLUDE_PATH XMLPATH ROOTSYS || true

    set --
    set +eu
    export ATLAS_LOCAL_ROOT_BASE=/cvmfs/atlas.cern.ch/repo/ATLASLocalRootBase
    cd "$ENV_DIR"
    ENV_RC=0
    source "${{ATLAS_LOCAL_ROOT_BASE}}/user/atlasLocalSetup.sh" --quiet > "$SUB_DIR/env.log" 2>&1 || ENV_RC=$?
    if [[ $ENV_RC -eq 0 ]]; then
        source "${{AtlasSetup}}/scripts/asetup.sh" --input="{ASETUP_FASER}" Athena,24.0.41 >> "$SUB_DIR/env.log" 2>&1 || ENV_RC=$?
    fi
    if [[ $ENV_RC -eq 0 ]]; then
        source "{TIER3_CALYPSO_RUN}/setup.sh" >> "$SUB_DIR/env.log" 2>&1 || ENV_RC=$?
    fi
    set -eu
    if [[ $ENV_RC -ne 0 ]]; then
        echo "ERROR: Athena/Calypso Env C setup failed rc=$ENV_RC" >&2
        tail -n 40 "$SUB_DIR/env.log" >&2 || true
        exit "$ENV_RC"
    fi

    # Pre-flight Env C cleanliness & Calypso ParticleGun precedence assertion
    python3 - "{TIER3_CALYPSO_RUN}" <<'PY'
import os, sys
from pathlib import Path
import ParticleGun

tier3_run = sys.argv[1].rstrip("/")
tier3_py = os.path.realpath(str(Path(tier3_run) / "python")).rstrip("/")
pg_file = os.path.realpath(getattr(ParticleGun, "__file__", ""))
if not pg_file.startswith(tier3_py + "/"):
    raise SystemExit(
        f"ERROR: ParticleGun resolved to {{pg_file!r}}, expected under {{tier3_py!r}}"
    )
for var in ("LD_LIBRARY_PATH", "PYTHONPATH"):
    for p in os.environ.get(var, "").split(":"):
        if "LCG_109" in p:
            raise SystemExit(f"ERROR: Env C contamination from LCG_109 in {{var}}: {{p!r}}")
for tool in (
    "faser_particlegun.py",
    "faser_simulate.py",
    "faser_digi.py",
    "faser_reco.py",
    "faser_ntuple_maker.py",
):
    tp = Path(tier3_run) / "bin" / tool
    if not tp.is_file():
        raise SystemExit(f"ERROR: Missing Calypso tool {{tp}}")
print("[pre-flight] Env C Athena,24.0.41 + TIER3_CALYPSO_RUN + ParticleGun verified:", pg_file)
PY

    CURRENT_LOG=""
    on_env_c_err() {{
        local rc=$?
        echo "ERROR: Env C step failed rc=$rc (log=${{CURRENT_LOG:-none}})" >&2
        if [[ -n "$CURRENT_LOG" && -f "$CURRENT_LOG" ]]; then
            tail -n 50 "$CURRENT_LOG" >&2 || true
        fi
        exit "$rc"
    }}
    trap on_env_c_err ERR

    CALYPSO_BIN="{TIER3_CALYPSO_RUN}/bin"
    cd "$SUB_DIR"

    # Step 1a: Simulation -> HITS.root
    T0=$(python3 -c "import time; print(f'{{time.monotonic():.6f}}')")
    if [[ "$PRONG" == "A" ]]; then
        CURRENT_LOG="$SUB_DIR/sim.log"
        "${{CALYPSO_BIN}}/faser_particlegun.py" \\
            --geom "$GEOM" \\
            --run "$RUN" \\
            --segment "$SEGMENT" \\
            --file_length "$NEV" \\
            --pid -13 13 \\
            --xpos "$XPOS_MM" \\
            --ypos "$YPOS_MM" \\
            --zpos "$ZPOS_MM" \\
            --radius "$R_MIN_MM" "$R_MAX_MM" \\
            --angle "$SIGMA_THETA_RAD" \\
            --sampler log \\
            --minE "$MIN_E_GEV" \\
            --maxE "$MAX_E_GEV" \\
            --short "$SHORT_TAG" \\
            > "$CURRENT_LOG" 2>&1
    else
        # Prong B: Athena-24 non-peeking + vertex-z-sign-fixing scratch wrapper around
        # TIER3_CALYPSO_RUN/bin/faser_simulate.py (ZERO edits to TIER3_CALYPSO_RUN!):
        #   1) Sets Input.Format=Format.POOL, Input.ProcessingTags=[], Input.ProjectName='mc22',
        #      and EventSelector.ProcessMetadata=False so Athena 24 reads legacy EVNT .pool.root
        #      without a MetaData TTree.
        #   2) Remaps BeamTruthEvent -> BeamTruthEvent_RawZ and runs inline FixFlukaZSign PyAthena.Alg
        #      in AthAlgSeq before G4FaserAlg to fix the known 2025 FLUKA EVNT sign bug
        #      (m_z = +3990 mm, m_t = +3990 mm -> -3990 mm, -3990 mm upstream of VetoNu, matching 2023).
        SIM_WRAPPER="$SCRATCH/faser_simulate_a24.py"
        python3 - "${{CALYPSO_BIN}}/faser_simulate.py" "$SIM_WRAPPER" <<'PY'
import sys
from pathlib import Path

src = Path(sys.argv[1]).read_text(encoding="utf-8")
anchor1 = "    configFlags.Input.MetadataItems = []"
patch1 = (
    "    configFlags.Input.MetadataItems = []\\n"
    "    from AthenaConfiguration.Enums import Format\\n"
    "    configFlags.Input.Format = Format.POOL\\n"
    "    configFlags.Input.ProcessingTags = []\\n"
    "    configFlags.Input.ProjectName = 'mc22'"
)
anchor2 = "        cfg.merge(PoolReadCfg(configFlags))"
patch2 = (
    "        cfg.merge(PoolReadCfg(configFlags))\\n"
    "        cfg.getService('EventSelector').ProcessMetadata = False\\n"
    "        if doShiftLOS:\\n"
    "            raise RuntimeError('FixFlukaZSign scratch wrapper expects doShiftLOS=False')\\n"
    "        from SGComps.AddressRemappingConfig import InputOverwriteCfg\\n"
    "        cfg.merge(InputOverwriteCfg('McEventCollection', 'BeamTruthEvent', 'McEventCollection', 'BeamTruthEvent_RawZ'))\\n"
    "        from AthenaConfiguration.ComponentAccumulator import ComponentAccumulator as _FixZCA\\n"
    "        from AthenaPython import PyAthena as _PyAth\\n"
    "        from AthenaPython.PyAthena import StatusCode as _SC, McEventCollection as _McEC\\n"
    "        import ROOT as _R\\n"
    "        try:\\n"
    "            from AthenaPython.PyAthena import HepMC3 as _HepMC\\n"
    "        except ImportError:\\n"
    "            from AthenaPython.PyAthena import HepMC as _HepMC\\n"
    "        class _FixFlukaZSign(_PyAth.Alg):\\n"
    "            def __init__(self, name='FixFlukaZSign'):\\n"
    "                super(_FixFlukaZSign, self).__init__(name=name)\\n"
    "                self.InputMCEventKey = 'BeamTruthEvent_RawZ'\\n"
    "                self.OutputMCEventKey = 'BeamTruthEvent'\\n"
    "                self._n_flipped = 0\\n"
    "            def execute(self):\\n"
    "                incoll = self.evtStore[self.InputMCEventKey]\\n"
    "                outcoll = _McEC()\\n"
    "                _R.SetOwnership(outcoll, False)\\n"
    "                for _i in range(len(incoll)):\\n"
    "                    inevt = incoll[_i]\\n"
    "                    raw_evt = inevt.__follow__() if hasattr(inevt, '__follow__') else inevt\\n"
    "                    outevt = _HepMC.GenEvent(raw_evt)\\n"
    "                    if len(outevt.weights()) == 0 and len(raw_evt.weights()) > 0:\\n"
    "                        for _w in raw_evt.weights():\\n"
    "                            outevt.weights().push_back(_w)\\n"
    "                    for _v in outevt.vertices():\\n"
    "                        pos = _v.position()\\n"
    "                        if float(pos.z()) > 0.0:\\n"
    "                            z_new = -abs(float(pos.z()))\\n"
    "                            t_val = float(pos.t())\\n"
    "                            t_new = -abs(t_val) if t_val != 0.0 else z_new\\n"
    "                            _v.set_position(_HepMC.FourVector(float(pos.x()), float(pos.y()), z_new, t_new))\\n"
    "                            self._n_flipped += 1\\n"
    "                    outcoll.push_back(outevt)\\n"
    "                    _R.SetOwnership(outevt, False)\\n"
    "                self.evtStore.record(outcoll, self.OutputMCEventKey, True, False)\\n"
    "                return _SC.Success\\n"
    "            def finalize(self):\\n"
    "                self.msg.info('FixFlukaZSign: flipped %d positive-z vertices -> upstream z < 0' % self._n_flipped)\\n"
    "                return _SC.Success\\n"
    "        _acc_fixz = _FixZCA()\\n"
    "        _acc_fixz.addEventAlgo(_FixFlukaZSign('FixFlukaZSign'), primary=True)\\n"
    "        cfg.merge(_acc_fixz, sequenceName='AthAlgSeq')"
)
if anchor1 not in src or anchor2 not in src:
    raise SystemExit("ERROR: faser_simulate.py missing expected Athena-24 patch anchors!")
patched = src.replace(anchor1, patch1, 1).replace(anchor2, patch2, 1)
out_p = Path(sys.argv[2])
out_p.write_text(patched, encoding="utf-8")
out_p.chmod(0o755)
PY
        # faser_simulate.py parses run/seg from spl[2]/spl[3] of relative outfile name
        HITS_OUT="FaserMC-${{SHORT_TAG}}-${{RUN_PAD}}-${{SEG_PAD}}-HITS.root"
        EVNT_SRC="$EVNT_URL"
        CURRENT_LOG="$SUB_DIR/sim_xrd.log"
        if ! python3 "$SIM_WRAPPER" "$EVNT_SRC" "$HITS_OUT" \\
            --geom "$GEOM" --skip "$SKIP" --nevents "$NEV" \\
            > "$CURRENT_LOG" 2>&1; then
            echo "[WARN] XRootD EVNT read failed (last 20 lines of sim_xrd.log below); retrying POSIX $EVNT_PATH" >&2
            tail -n 20 "$CURRENT_LOG" >&2 || true
            rm -f "$SUB_DIR/$HITS_OUT" "$SUB_DIR"/PoolFileCatalog.xml*
            CURRENT_LOG="$SUB_DIR/sim_posix.log"
            python3 "$SIM_WRAPPER" "$EVNT_PATH" "$HITS_OUT" \\
                --geom "$GEOM" --skip "$SKIP" --nevents "$NEV" \\
                > "$CURRENT_LOG" 2>&1
        fi
    fi
    T1=$(python3 -c "import time; print(f'{{time.monotonic():.6f}}')")

    shopt -s nullglob
    HITS_MATCHES=("$SUB_DIR"/*-HITS.root)
    shopt -u nullglob
    if [[ "${{#HITS_MATCHES[@]}}" -ne 1 || ! -s "${{HITS_MATCHES[0]}}" ]]; then
        echo "ERROR: Expected exactly 1 non-empty *-HITS.root, found ${{#HITS_MATCHES[@]}}" >&2
        tail -n 40 "$CURRENT_LOG" >&2 || true
        exit 16
    fi
    HITS_FILE="${{HITS_MATCHES[0]}}"

    # Step 1b: Digitization -> RDO.root (delete HITS immediately!)
    rm -f "$SUB_DIR"/PoolFileCatalog.xml*
    CURRENT_LOG="$SUB_DIR/digi.log"
    T2=$(python3 -c "import time; print(f'{{time.monotonic():.6f}}')")
    "${{CALYPSO_BIN}}/faser_digi.py" "$HITS_FILE" --geom "$GEOM" > "$CURRENT_LOG" 2>&1
    T3=$(python3 -c "import time; print(f'{{time.monotonic():.6f}}')")
    rm -f "$HITS_FILE"

    shopt -s nullglob
    RDO_MATCHES=("$SUB_DIR"/*-RDO.root)
    shopt -u nullglob
    if [[ "${{#RDO_MATCHES[@]}}" -ne 1 || ! -s "${{RDO_MATCHES[0]}}" ]]; then
        echo "ERROR: Expected exactly 1 non-empty *-RDO.root, found ${{#RDO_MATCHES[@]}}" >&2
        tail -n 40 "$CURRENT_LOG" >&2 || true
        exit 17
    fi
    RDO_FILE="${{RDO_MATCHES[0]}}"

    # Step 1c: Reconstruction -> xAOD.root (--isMC & explicit --geometryRotation; delete RDO immediately!)
    rm -f "$SUB_DIR"/PoolFileCatalog.xml*
    CURRENT_LOG="$SUB_DIR/reco.log"
    T4=$(python3 -c "import time; print(f'{{time.monotonic():.6f}}')")
    "${{CALYPSO_BIN}}/faser_reco.py" "$RDO_FILE" --isMC --geom "$GEOM" --geometryRotation > "$CURRENT_LOG" 2>&1
    T5=$(python3 -c "import time; print(f'{{time.monotonic():.6f}}')")
    rm -f "$RDO_FILE"

    shopt -s nullglob
    XAOD_MATCHES=("$SUB_DIR"/*-xAOD.root)
    shopt -u nullglob
    if [[ "${{#XAOD_MATCHES[@]}}" -ne 1 || ! -s "${{XAOD_MATCHES[0]}}" ]]; then
        echo "ERROR: Expected exactly 1 non-empty *-xAOD.root, found ${{#XAOD_MATCHES[@]}}" >&2
        tail -n 40 "$CURRENT_LOG" >&2 || true
        exit 18
    fi
    XAOD_FILE="${{XAOD_MATCHES[0]}}"

    # Step 1d: Backward Ntuple Maker (PoolSvc UAF guard BEFORE call; --isMC --CKFTrackType backward --NoTrackFilt; --fluka on Prong B)
    rm -f "$SUB_DIR"/PoolFileCatalog.xml*
    CURRENT_LOG="$SUB_DIR/ntup.log"
    NTUP_EXTRA_ARGS=()
    if [[ "$PRONG" == "B" ]]; then
        NTUP_EXTRA_ARGS+=(--fluka)
    fi
    T6=$(python3 -c "import time; print(f'{{time.monotonic():.6f}}')")
    "${{CALYPSO_BIN}}/faser_ntuple_maker.py" "$XAOD_FILE" --isMC --geom "$GEOM" \\
        --geometryRotation --CKFTrackType backward --NoTrackFilt \\
        "${{NTUP_EXTRA_ARGS[@]}}" \\
        --outfile "$SUB_DIR/phys_bck.root" \\
        > "$CURRENT_LOG" 2>&1
    T7=$(python3 -c "import time; print(f'{{time.monotonic():.6f}}')")
    trap - ERR

    # Immediate scratch deletion of xAOD, PoolFileCatalog, and Athena tmp
    rm -f "$XAOD_FILE" "$SUB_DIR"/PoolFileCatalog.xml*
    rm -rf "$SUB_DIR/tmp" "$ENV_DIR"

    python3 - "$T0" "$T1" "$T2" "$T3" "$T4" "$T5" "$T6" "$T7" "$TIMING_FILE" <<'PY'
import sys
from pathlib import Path
t0, t1, t2, t3, t4, t5, t6, t7 = [float(x) for x in sys.argv[1:9]]
Path(sys.argv[9]).write_text(
    f"SIM_WALL_S={{t1 - t0:.3f}}\\n"
    f"DIGI_WALL_S={{t3 - t2:.3f}}\\n"
    f"RECO_WALL_S={{t5 - t4:.3f}}\\n"
    f"NTUP_WALL_S={{t7 - t6:.3f}}\\n",
    encoding="utf-8",
)
PY
)

# shellcheck disable=SC1090
source "$TIMING_FILE"
echo "[$(date -u +%FT%TZ)] Env C done: sim=${{SIM_WALL_S}}s digi=${{DIGI_WALL_S}}s reco=${{RECO_WALL_S}}s ntup=${{NTUP_WALL_S}}s scratch=$(du -sh "$SCRATCH" | awk '{{print $1}}')"

if [[ ! -s "$SUB_DIR/phys_bck.root" ]]; then
    echo "ERROR: Missing phys_bck.root after Env C step" >&2
    exit 24
fi

# Step 2: Pristine Env A Subshell (LCG_109 gcc15) for Compact Zstd-9 Shard Reduction + Atomic Stage-Out
(
    set -euo pipefail
    unset LD_LIBRARY_PATH PYTHONPATH CMAKE_PREFIX_PATH ATLAS_LOCAL_ROOT_BASE AtlasSetup \\
          WorkDir_DIR Calypso_DIR Athena_DIR CALIBPATH DATAPATH \\
          Calypso_SET_UP Calypso_EXTONLY_SET_UP Calypso_RELONLY_SET_UP \\
          WorkDir_SET_UP WorkDir_EXTONLY_SET_UP WorkDir_RELONLY_SET_UP \\
          FASER_ACTS_MATERIAL_MAP FASER_ACTS_UNROTATED_MATERIAL_MAP \\
          JOBOPTSEARCHPATH ROOT_INCLUDE_PATH XMLPATH ROOTSYS || true

    set --
    set +eu
    source "{LCG_CPU_VIEW_SETUP}"
    set -eu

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

    OUT_ROOT="$SCRATCH/shard_${{JOB_ID}}.root"
    OUT_JSON="$SCRATCH/${{JOB_ID}}_summary.json"

    python3 "$SCRATCH/reduce_s227_custom_mc_shard.py" \\
        --job-id "$JOB_ID" \\
        --prong "$PRONG" \\
        --stratum "$STRATUM" \\
        --stratum-id "$STRATUM_ID" \\
        --geom "$GEOM" \\
        --run "$RUN" \\
        --segment "$SEGMENT" \\
        --skip "$SKIP" \\
        --nevents "$NEV" \\
        --is-canary "$IS_CANARY" \\
        --config-hash "$CONFIG_HASH" \\
        --phys-bck "$SUB_DIR/phys_bck.root" \\
        --out-root "$OUT_ROOT" \\
        --out-json "$OUT_JSON" \\
        --sim-wall-s "$SIM_WALL_S" \\
        --digi-wall-s "$DIGI_WALL_S" \\
        --reco-wall-s "$RECO_WALL_S" \\
        --ntup-wall-s "$NTUP_WALL_S"

    # Immediately delete intermediate PHYS file on scratch
    rm -f "$SUB_DIR/phys_bck.root"

    # Hard check: ZERO HITS / RDO / xAOD / intermediate PHYS remain on scratch before stage-out
    if find "$SCRATCH" \\( -name "*-HITS.root" -o -name "*-RDO.root" -o -name "*-xAOD.root" \\
        -o -name "*.HITS.*" -o -name "*.RDO.*" -o -name "*.xAOD.*" -o -name "phys_bck.root" \\) | grep -q .; then
        echo "ERROR: Intermediate HITS/RDO/xAOD/PHYS file remained in scratch before stage-out!" >&2
        exit 25
    fi

    # Atomic stage-out: compact Zstd-9 ROOT shard FIRST, summary JSON SECOND as completion marker
    xrdcp --retry 3 --silent --force --posc "$OUT_ROOT" "{tmp_url_base}/shards/shard_${{JOB_ID}}.root"
    xrdcp --retry 3 --silent --force --posc "$OUT_JSON" "{tmp_url_base}/summaries/${{JOB_ID}}_summary.json"
)
echo "[$(date -u +%FT%TZ)] Finished WP2 job=${{JOB_ID}} cleanly."
"""


def write_runner_script(stage_dir: Path, eos_tmp_root: Path) -> Path:
    runner = stage_dir / "run_s227_custom_mc_worker.sh"
    runner.write_text(render_runner_script(eos_tmp_root), encoding="utf-8")
    runner.chmod(0o755)
    return runner


def write_condor_submit(
    stage_dir: Path,
    pending_jobs: list[dict[str, Any]],
    *,
    memory_mb: int = 3800,
    disk_gb: int = 12,
    flavour: str = "workday",
) -> Path:
    logs_dir = stage_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    args_file = stage_dir / "jobs.args"
    lines = [str(j["job_id"]) for j in pending_jobs]
    args_file.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    disk_kb = int(disk_gb) * 1024 * 1024
    sub_text = f"""universe = vanilla
initialdir = {stage_dir}
executable = /bin/bash
transfer_executable = False
arguments = run_s227_custom_mc_worker.sh $(job_id)
should_transfer_files = YES
when_to_transfer_output = ON_EXIT
transfer_input_files = {stage_dir / "run_s227_custom_mc_worker.sh"},{stage_dir / "bundle.tar.gz"}
transfer_output_files = ""
MY.SendCredential = True
requirements = (OpSysAndVer =?= "AlmaLinux9")
output = {logs_dir}/$(job_id)_$(ClusterId).out
error = {logs_dir}/$(job_id)_$(ClusterId).err
log = {logs_dir}/condor.log
request_cpus = 1
request_memory = {int(memory_mb)} MB
request_disk = {disk_kb}
+JobFlavour = "{flavour}"
max_retries = 2
queue job_id from {args_file}
"""
    sub_path = stage_dir / "condor.sub"
    sub_path.write_text(sub_text, encoding="utf-8")
    return sub_path


# ---------------------------------------------------------------------------
# 5. Completion Verification, Canary Gate, Single-Core Merge & EOS Cleanup
# ---------------------------------------------------------------------------

def assert_zero_intermediate_files_on_eos(eos_tmp_root: Path) -> None:
    """Hard-assert ZERO HITS / RDO / xAOD files exist anywhere under eos_tmp_root."""
    if not eos_tmp_root.is_dir():
        return
    forbidden_patterns = (
        "*-HITS.root",
        "*-RDO.root",
        "*-xAOD.root",
        "*.HITS.*",
        "*.RDO.*",
        "*.xAOD.*",
    )
    for pat in forbidden_patterns:
        hits = list(eos_tmp_root.rglob(pat))
        if hits:
            raise RuntimeError(
                f"EOS HYGIENE VIOLATION: found {len(hits)} forbidden intermediate file(s) "
                f"matching {pat!r} under {eos_tmp_root}: {hits[0]}"
            )


def check_completed_jobs(
    eos_tmp_root: Path,
    jobs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """
    Verify completed shards strictly matching exact config_hash, nevents, geom, and is_canary.
    Never mixes 200/500-evt canary shards into 1,500/12,500-evt production jobs!
    """
    done: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    errors: list[str] = []

    for j in jobs:
        jid = str(j["job_id"])
        sp = eos_tmp_root / "summaries" / f"{jid}_summary.json"
        rp = eos_tmp_root / "shards" / f"shard_{jid}.root"
        if sp.is_file() and sp.stat().st_size > 20 and rp.is_file() and rp.stat().st_size > 200:
            try:
                sj = json.loads(sp.read_text(encoding="utf-8"))
                if sj.get("status") != "ok":
                    pending.append(j)
                    continue
                if sj.get("is_mc") is not True or int(sj.get("blinding_leaked_data", 1)) != 0:
                    errors.append(f"{jid}: blinding/is_mc check failed")
                    pending.append(j)
                    continue
                if sj.get("zero_xaods_on_eos") is not True:
                    errors.append(f"{jid}: zero_xaods_on_eos != True")
                    pending.append(j)
                    continue
                if int(sj.get("run", -1)) not in ALLOWED_PILOT_RUNS:
                    errors.append(f"{jid}: unauthorized run {sj.get('run')}")
                    pending.append(j)
                    continue
                # Strict config-match & exact n_gen == nevents guard (never reuse truncated/mismatched shards!)
                if (
                    str(sj.get("config_hash", "")) != str(j["config_hash"])
                    or int(sj.get("nevents", -1)) != int(j["nevents"])
                    or int(sj.get("n_gen", -1)) != int(j["nevents"])
                    or int(sj.get("n_entries_nt", -1)) != int(j["nevents"])
                    or str(sj.get("geom", "")) != str(j["geom"])
                    or bool(sj.get("is_canary", False)) != bool(j["is_canary"])
                    or int(sj.get("run", -1)) != int(j["run"])
                ):
                    pending.append(j)
                    continue
                # Prong-B vertex z sign check: require upstream z < -3500 mm (never accept +3990 mm shards!)
                if str(j["prong"]) == "B":
                    med_vz = sj.get("median_truth_vz_mm")
                    if med_vz is None or not math.isfinite(float(med_vz)) or not (float(med_vz) < -3500.0):
                        pending.append(j)
                        continue
                done.append(j)
                continue
            except Exception:
                pass
        pending.append(j)
    return done, pending, errors


def check_canary_gate(
    condor_root: Path,
    *,
    calonu_fallback_mc04: bool = False,
) -> tuple[bool, Path | None, dict[str, Any] | None]:
    """Check whether canary_verified.json exists, passed exact 200/500 counts, and matches calonu mode."""
    expected_calonu = "TI12MC04_fallback" if calonu_fallback_mc04 else "TI12MCCaloNu_verified"
    candidates: list[Path] = [condor_root / "canary_verified.json"]
    if condor_root.resolve() == DEFAULT_CONDOR_DIR.resolve():
        candidates.append(DEFAULT_PILOT_WORKBOOK_DIR / "canary_verified.json")
    for path in candidates:
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if (
                    isinstance(data, dict)
                    and data.get("passed") is True
                    and data.get("is_mc_only") is True
                    and data.get("zero_xaods_on_eos") is True
                    and int(data.get("blinding_leaked_data", 1)) == 0
                    and int(data.get("c1_n_gen", -1)) == 200
                    and int(data.get("c2_n_gen", -1)) == 500
                    and data.get("c2_median_truth_vz_mm") is not None
                    and math.isfinite(float(data["c2_median_truth_vz_mm"]))
                    and float(data["c2_median_truth_vz_mm"]) < -3500.0
                    and str(data.get("calonu_status", "")) == expected_calonu
                ):
                    return True, path, data
            except Exception:
                continue
    return False, None, None


def merge_pilot_outputs(
    eos_tmp_root: Path,
    cache_dir: Path,
    condor_root: Path,
    jobs: list[dict[str, Any]],
    *,
    out_root_name: str = DEFAULT_MERGED_ROOT_NAME,
    mode_label: str = "full",
) -> dict[str, Any]:
    """Verify all expected shards and run strict 1-core `hadd -f509` into local cache."""
    if not jobs:
        raise RuntimeError("Empty job plan — refusing to merge!")

    assert_zero_intermediate_files_on_eos(eos_tmp_root)

    done, pending, errors = check_completed_jobs(eos_tmp_root, jobs)
    if errors:
        raise RuntimeError("CRITICAL AUDIT FAILURE in WP2 shards: " + "; ".join(errors))
    if pending:
        raise RuntimeError(
            f"Cannot merge WP2 ({mode_label}): {len(pending)}/{len(jobs)} jobs incomplete "
            f"(first missing: {pending[0]['job_id']})"
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    out_root = cache_dir / out_root_name
    tmp_root = cache_dir / f".tmp_{out_root_name}"
    shard_paths = [str(eos_tmp_root / "shards" / f"shard_{j['job_id']}.root") for j in done]

    # Strict 1-core hadd -f509 + XRootD 5.9.1 anti-deadlock env (NEVER -j > 1!)
    env = dict(os.environ)
    for k in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        env[k] = "1"
    env["XrdSecPROTOCOL"] = "krb5,unix"
    env["XRD_PARALLELEVTLOOP"] = "1"
    env["XRD_SUBSTREAMSPERCHANNEL"] = "1"
    env["XRD_STREAMTIMEOUT"] = "600"
    env.pop("XRD_READAHEAD", None)

    if len(shard_paths) == 1:
        shutil.copy2(shard_paths[0], tmp_root)
    else:
        hadd_bin = shutil.which("hadd")
        if not hadd_bin:
            raise RuntimeError(
                "Missing 'hadd' in PATH; source LCG_109 (Env A) before running --merge."
            )
        cmd = [hadd_bin, "-f509", str(tmp_root)] + shard_paths
        print(f"[merge:{mode_label}] Single-core hadd -f509 {len(shard_paths)}/{len(jobs)} shards -> {out_root}")
        subprocess.run(cmd, env=env, check=True)
    os.replace(tmp_root, out_root)

    agg_int_keys = ("n_entries_nt", "n_gen", "n_long_trk", "n_pass_down_scint", "n_quiet_vn_raw30")
    agg_flt_keys = (
        "sim_wall_s",
        "digi_wall_s",
        "reco_wall_s",
        "ntup_wall_s",
        "reduce_wall_s",
        "total_wall_s",
        "shard_size_mb",
    )
    totals: dict[str, Any] = {k: 0 for k in agg_int_keys}
    for k in agg_flt_keys:
        totals[k] = 0.0
    per_stratum: dict[str, dict[str, Any]] = {}
    per_job_summaries: dict[str, dict[str, Any]] = {}
    max_shard_mb = 0.0
    max_job_wall_s = 0.0

    for j in done:
        jid = str(j["job_id"])
        sp = eos_tmp_root / "summaries" / f"{jid}_summary.json"
        sj = json.loads(sp.read_text(encoding="utf-8"))
        if sj.get("is_mc") is not True or int(sj.get("blinding_leaked_data", 1)) != 0:
            raise RuntimeError(f"CRITICAL BLINDING VIOLATION in {sp}")
        per_job_summaries[jid] = sj
        for k in agg_int_keys:
            totals[k] += int(sj.get(k, 0))
        for k in agg_flt_keys:
            totals[k] += float(sj.get(k, 0.0))
        max_shard_mb = max(max_shard_mb, float(sj.get("shard_size_mb", 0.0)))
        max_job_wall_s = max(max_job_wall_s, float(sj.get("total_wall_s", 0.0)))

        skey = str(sj["stratum"])
        entry = per_stratum.setdefault(
            skey,
            {
                "stratum": skey,
                "stratum_id": int(sj["stratum_id"]),
                "geom": str(sj["geom"]),
                "n_jobs": 0,
                "n_gen": 0,
                "n_long_trk": 0,
                "n_pass_down_scint": 0,
                "n_quiet_vn_raw30": 0,
                "total_wall_s": 0.0,
                "wall_cpu_h": 0.0,
            },
        )
        entry["n_jobs"] += 1
        entry["n_gen"] += int(sj.get("n_gen", 0))
        entry["n_long_trk"] += int(sj.get("n_long_trk", 0))
        entry["n_pass_down_scint"] += int(sj.get("n_pass_down_scint", 0))
        entry["n_quiet_vn_raw30"] += int(sj.get("n_quiet_vn_raw30", 0))
        entry["total_wall_s"] = round(entry["total_wall_s"] + float(sj.get("total_wall_s", 0.0)), 3)
        entry["wall_cpu_h"] = round(entry["total_wall_s"] / 3600.0, 4)

    a3_geom = per_stratum.get("A3", {}).get("geom", "TI12MCCaloNu")
    calonu_status = "TI12MCCaloNu_verified" if a3_geom == "TI12MCCaloNu" else "TI12MC04_fallback"

    audit = {
        "tool": "submit_s227_custom_mc_condor_merge_audit",
        "mode": mode_label,
        "is_mc_only": True,
        "blinding_leaked_data": 0,
        "zero_xaods_on_eos": True,
        "calypso_run": TIER3_CALYPSO_RUN,
        "calonu_status": calonu_status,
        "n_shards_merged": len(done),
        "n_shards_expected": len(jobs),
        "merged_root": str(out_root),
        "merged_size_mb": round(out_root.stat().st_size / (1024.0 * 1024.0), 4),
        "max_shard_size_mb": round(max_shard_mb, 4),
        "max_job_wall_s": round(max_job_wall_s, 3),
        "totals": {
            **{k: int(totals[k]) for k in agg_int_keys},
            **{k: round(float(totals[k]), 3) for k in agg_flt_keys},
        },
        "per_stratum": per_stratum,
    }

    audit_name = (
        "s227_custom_mc_canary_merge_audit.json"
        if mode_label == "canary"
        else "s227_custom_mc_merge_audit.json"
    )
    audit_path = cache_dir / audit_name
    tmp_audit = cache_dir / f".tmp_{audit_name}"
    tmp_audit.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_audit, audit_path)

    # For canary merge, emit canary_verified.json gate artifact
    if mode_label == "canary":
        c1_sj = per_job_summaries.get("canary_c1_a3_calonu", {})
        c2_sj = per_job_summaries.get("canary_c2_b2025", {})
        c1_ngen = max(int(c1_sj.get("n_gen", 0)), 1)
        c2_ngen = max(int(c2_sj.get("n_gen", 0)), 1)
        c1_s_per_1k = round(float(c1_sj.get("total_wall_s", 0.0)) * 1000.0 / c1_ngen, 2)
        c2_s_per_1k = round(float(c2_sj.get("total_wall_s", 0.0)) * 1000.0 / c2_ngen, 2)
        rec_evts = 1000 if c1_s_per_1k > 1200.0 else 1500
        c2_med_vz = c2_sj.get("median_truth_vz_mm")
        c2_vz_ok = (
            c2_med_vz is not None
            and math.isfinite(float(c2_med_vz))
            and float(c2_med_vz) < -3500.0
        )
        if not c2_vz_ok:
            raise RuntimeError(
                f"CANARY C2 GATE FAILED: median_truth_vz_mm={c2_med_vz} "
                "(expected < -3500.0 mm upstream of VetoNu!)"
            )
        canary_gate = {
            "passed": bool(
                int(c1_sj.get("n_gen", 0)) == 200
                and int(c2_sj.get("n_gen", 0)) == 500
                and c2_vz_ok
                and audit["zero_xaods_on_eos"]
                and audit["blinding_leaked_data"] == 0
            ),
            "is_mc_only": True,
            "blinding_leaked_data": 0,
            "zero_xaods_on_eos": True,
            "calonu_status": calonu_status,
            "c1_geom": str(c1_sj.get("geom", "")),
            "c1_n_gen": int(c1_sj.get("n_gen", 0)),
            "c1_n_long_trk": int(c1_sj.get("n_long_trk", 0)),
            "c1_s_per_1k": c1_s_per_1k,
            "c2_n_gen": int(c2_sj.get("n_gen", 0)),
            "c2_n_long_trk": int(c2_sj.get("n_long_trk", 0)),
            "c2_s_per_1k": c2_s_per_1k,
            "c2_median_truth_vz_mm": float(c2_med_vz),
            "c2_gen_weight_source": str(c2_sj.get("gen_weight_source", "unit_default")),
            "c2_sum_gen_weight": c2_sj.get("sum_gen_weight"),
            "recommended_prong_a_evts_per_job": rec_evts,
            "canary_merged_root": str(out_root),
            "audit_path": str(audit_path),
        }
        gate_text = json.dumps(canary_gate, indent=2) + "\n"
        condor_root.mkdir(parents=True, exist_ok=True)
        tmp_cgate = condor_root / ".tmp_canary_verified.json"
        tmp_cgate.write_text(gate_text, encoding="utf-8")
        os.replace(tmp_cgate, condor_root / "canary_verified.json")

        if condor_root.resolve() == DEFAULT_CONDOR_DIR.resolve():
            DEFAULT_PILOT_WORKBOOK_DIR.mkdir(parents=True, exist_ok=True)
            tmp_wgate = DEFAULT_PILOT_WORKBOOK_DIR / ".tmp_canary_verified.json"
            tmp_wgate.write_text(gate_text, encoding="utf-8")
            os.replace(tmp_wgate, DEFAULT_PILOT_WORKBOOK_DIR / "canary_verified.json")
        print(
            f"[canary-gate] Wrote canary_verified.json: passed={canary_gate['passed']} "
            f"calonu={calonu_status} c1={c1_s_per_1k:.1f}s/1k c2={c2_s_per_1k:.1f}s/1k "
            f"rec_evts={rec_evts}"
        )

    print(
        f"[merge:{mode_label}] OK: {out_root} ({audit['merged_size_mb']:.3f} MB), "
        f"shards={len(done)}/{len(jobs)}, n_gen={totals['n_gen']}, "
        f"longTrk={totals['n_long_trk']}, max_shard={max_shard_mb:.3f} MB, "
        f"max_wall={max_job_wall_s:.1f} s"
    )
    return audit


def cleanup_eos_tmp(
    eos_tmp_root: Path,
    merged_root: Path,
    *,
    mode_label: str = "full",
    force_cleanup: bool = False,
) -> None:
    """
    Safely delete temporary EOS shards post-merge.
    For mode_label=='canary', deletes ONLY canary shard/summary files (preserving any
    shared production shards). For mode_label=='full', deletes the entire
    ntuples/stage227_custom_mc_tmp/ directory.
    """
    resolved = eos_tmp_root.resolve()
    expected_parent = (REPO_DIR / "ntuples").resolve()
    if expected_parent not in resolved.parents or "stage227_custom_mc_tmp" not in resolved.name:
        raise RuntimeError(
            f"Refusing to delete unexpected path {resolved!r} "
            f"(must be under {expected_parent} and named *stage227_custom_mc_tmp*)"
        )
    if not force_cleanup:
        if not merged_root.is_file() or merged_root.stat().st_size <= 200:
            raise RuntimeError(
                f"Refusing --cleanup-eos-tmp: verified merged cache missing or empty: {merged_root}"
            )
    if not resolved.exists():
        print(f"[cleanup-eos-tmp] Already absent: {resolved}")
        return
    if mode_label == "canary":
        n_del = 0
        for p in list((resolved / "shards").glob("shard_canary_*.root")) + list(
            (resolved / "summaries").glob("canary_*_summary.json")
        ):
            p.unlink(missing_ok=True)
            n_del += 1
        print(f"[cleanup-eos-tmp:canary] Deleted {n_del} canary file(s) under {resolved} (production shards untouched)")
    else:
        shutil.rmtree(resolved)
        print(f"[cleanup-eos-tmp:full] Deleted temporary EOS shard directory: {resolved}")


# ---------------------------------------------------------------------------
# 6. CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Stage 227 WP2 HTCondor submitter, single-core merger, and EOS temp cleaner "
            "for the 2-pronged custom Calypso/Geant4 pilot (MC-Only)"
        )
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--canary",
        action="store_true",
        help="Operate on 2-job canary batch (C1 TI12MCCaloNu 200 evts + C2 B2025 EVNT 500 evts).",
    )
    mode.add_argument(
        "--full",
        action="store_true",
        help="Operate on full 72-job production batch (A0..A3 + B2025, 284,000 evts).",
    )

    ap.add_argument("--prepare", action="store_true", help="Prepare Condor staging dir & bundle only.")
    ap.add_argument("--submit", action="store_true", help="Prepare and submit pending jobs to HTCondor.")
    ap.add_argument("--status", action="store_true", help="Report shard completion status.")
    ap.add_argument("--merge", action="store_true", help="Run strict 1-core hadd -f509 into local cache.")
    ap.add_argument(
        "--cleanup-eos-tmp",
        action="store_true",
        help="Delete ntuples/stage227_custom_mc_tmp/ after verifying merged cache.",
    )
    ap.add_argument(
        "--force-cleanup",
        action="store_true",
        help="Allow --cleanup-eos-tmp even if merged cache does not exist.",
    )
    ap.add_argument(
        "--force-after-canary",
        action="store_true",
        help="Bypass canary_verified.json gate for --full --submit.",
    )
    ap.add_argument(
        "--calonu-fallback-mc04",
        action="store_true",
        help="Fallback A3/C1 from TI12MCCaloNu to TI12MC04 if CaloNu geometry fails in canary.",
    )
    ap.add_argument(
        "--prong",
        type=str,
        choices=["all", "a", "b"],
        default="all",
        help="Optional prong filter for prepare/submit/status (default: all; bundle always packs FULL jobs list).",
    )
    ap.add_argument(
        "--prong-a-evts-per-job",
        type=int,
        default=1500,
        help="Events per Prong-A production job (default: 1500; use 1000 if canary > 20 min/1k).",
    )
    ap.add_argument("--condor-dir", type=str, default=str(DEFAULT_CONDOR_DIR))
    ap.add_argument("--eos-subdir", type=str, default=DEFAULT_EOS_SUBDIR)
    ap.add_argument("--cache-dir", type=str, default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--schedd", type=str, default="auto")
    ap.add_argument("--memory-mb", type=int, default=3800)
    ap.add_argument("--disk-gb", type=int, default=12)
    ap.add_argument("--flavour", type=str, default="workday")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()

    is_canary = bool(args.canary)
    if not args.canary and not args.full and not args.cleanup_eos_tmp:
        # Default safely to --canary if neither specified
        is_canary = True
    mode_label = "canary" if is_canary else "full"

    condor_root = resolve_condor_dir(args.condor_dir)
    stage_subdir = mode_label if args.prong == "all" else f"{mode_label}_{args.prong}"
    stage_dir = condor_root / stage_subdir
    eos_tmp_root = REPO_DIR / args.eos_subdir
    cache_dir = Path(args.cache_dir)
    merged_name = (
        DEFAULT_CANARY_MERGED_ROOT_NAME if is_canary else DEFAULT_MERGED_ROOT_NAME
    )
    merged_root = cache_dir / merged_name

    if args.cleanup_eos_tmp and not (args.prepare or args.submit or args.status or args.merge):
        cleanup_eos_tmp(
            eos_tmp_root,
            merged_root,
            mode_label=mode_label,
            force_cleanup=args.force_cleanup,
        )
        return 0

    jobs = (
        build_canary_jobs(calonu_fallback_mc04=args.calonu_fallback_mc04)
        if is_canary
        else build_full_jobs(
            calonu_fallback_mc04=args.calonu_fallback_mc04,
            prong_a_evts_per_job=args.prong_a_evts_per_job,
        )
    )
    selected_jobs = (
        jobs
        if args.prong == "all"
        else [j for j in jobs if str(j["prong"]).lower() == args.prong]
    )

    if args.status:
        done, pending, errors = check_completed_jobs(eos_tmp_root, selected_jobs)
        print(
            f"[status:{mode_label}:{args.prong}] done={len(done)}/{len(selected_jobs)} "
            f"pending={len(pending)} errors={len(errors)} eos_tmp={eos_tmp_root}"
        )
        for err in errors:
            print(f"  ERROR: {err}", file=sys.stderr)
        return 1 if errors else 0

    if args.merge:
        if args.prong != "all":
            raise RuntimeError("--merge requires --prong all so the full batch is merged consistently.")
        merge_pilot_outputs(
            eos_tmp_root=eos_tmp_root,
            cache_dir=cache_dir,
            condor_root=condor_root,
            jobs=jobs,
            out_root_name=merged_name,
            mode_label=mode_label,
        )
        if args.cleanup_eos_tmp:
            cleanup_eos_tmp(
                eos_tmp_root,
                merged_root,
                mode_label=mode_label,
                force_cleanup=args.force_cleanup,
            )
        return 0

    if args.prepare or args.submit:
        if not is_canary and args.submit and not args.force_after_canary:
            ok, gate_path, gate_data = check_canary_gate(
                condor_root,
                calonu_fallback_mc04=args.calonu_fallback_mc04,
            )
            if not ok:
                raise RuntimeError(
                    "CANARY GATE BLOCKED: refusing --full --submit because verified "
                    "canary_verified.json was not found or did not pass. "
                    "Run --canary first, or pass --force-after-canary."
                )
            print(
                f"[canary-gate] Verified via {gate_path} "
                f"(calonu_status={gate_data.get('calonu_status')}, "
                f"c1={gate_data.get('c1_s_per_1k')}s/1k, c2={gate_data.get('c2_s_per_1k')}s/1k)"
            )

        (eos_tmp_root / "shards").mkdir(parents=True, exist_ok=True)
        (eos_tmp_root / "summaries").mkdir(parents=True, exist_ok=True)
        stage_dir.mkdir(parents=True, exist_ok=True)

        done, pending, errors = check_completed_jobs(eos_tmp_root, selected_jobs)
        if errors:
            raise RuntimeError("Found corrupt/unauthorized existing shards: " + "; ".join(errors))

        # Always pack FULL batch job list into bundle.tar.gz (Blueprint §1.5)
        write_worker_bundle(stage_dir, jobs)
        write_runner_script(stage_dir, eos_tmp_root)
        sub_path = write_condor_submit(
            stage_dir,
            pending,
            memory_mb=args.memory_mb,
            disk_gb=args.disk_gb,
            flavour=args.flavour,
        )
        print(
            f"[prepare:{mode_label}:{args.prong}] stage_dir={stage_dir} total_selected={len(selected_jobs)} "
            f"reusable_done={len(done)} pending={len(pending)} sub={sub_path}"
        )

        if args.submit:
            if not pending:
                print(
                    f"[submit:{mode_label}:{args.prong}] All {len(selected_jobs)} selected jobs "
                    "already completed; nothing to submit."
                )
                return 0
            schedd = pick_best_schedd_excluding(args.schedd, excluded=EXCLUDED_SCHEDDS)
            cmd = build_condor_submit_cmd(sub_path, schedd)
            env = build_condor_submit_env(schedd)
            print(f"[submit:{mode_label}] schedd={schedd or 'default'} cmd={' '.join(cmd)}")
            if args.dry_run:
                print("[dry-run] Skipping condor_submit execution.")
                return 0
            subprocess.run(cmd, env=env, cwd=stage_dir, check=True)
            print(f"[submit:{mode_label}] Submitted {len(pending)} jobs. Monitor with: {format_condor_q_hint(schedd)}")
        return 0

    print("Specify one of --prepare, --submit, --status, --merge, or --cleanup-eos-tmp.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
