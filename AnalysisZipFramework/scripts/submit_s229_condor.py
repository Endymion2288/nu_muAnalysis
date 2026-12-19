#!/usr/bin/env python3
"""
submit_s229_condor.py — Stage 229 WP1 Unified MC-Only HTCondor Launcher,
Single-Core Merger (`hadd -f509`), and EOS Temp Cleaner.

Modes (`--mode`):
  1. p1_5way : Paired 1xSim/Digi + 3xReco + 7xNtup (TI12MC04, run 292001 full /
               292901 canary; 30x1,200 = 36,000 full, 1x200 canary). Configs:
               3u15, 4u15, 3r15, 4r15 (Stage 15 overlay) and 3r16, 4r16b, 4r16
               (Stage 16B overlay). Output TTree `s229_p1_5way` (GeV, mm, dimless).
  2. p2_mfis : Gapless 10-stratum rectangular-frame + defensive-annulus MFIS
               pilot (TI12MC04 run 292002: 100x2,000; TI12MCCaloNu run 292003:
               60x2,000; 320,000 full; 2x200 canary 292902/292903). Dual 3ST-bwd
               + 4ST-merge under Stage 16B overlay (`--p2-no-s16-calonu` fallback
               to Tier-3 3ST-only for TI12MCCaloNu). Output TTree `s229_pilot`.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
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
from submit_s228_g4_and_pilot_condor import (  # noqa: E402
    ASETUP_FASER, FORBIDDEN_DATA_TOKENS, STAGE16_OVERLAY_RUN, TIER3_CALYPSO_RUN,
    _query_schedd_table, assert_no_forbidden_tokens, assert_unique_seeds,
    assert_zero_intermediates_on_eos, compute_job_config_hash, to_xrootd_url,
)

# ---------------------------------------------------------------------------
# 1. Locked Constants, Schedd Policy & Strata Specs
# ---------------------------------------------------------------------------

REPO_DIR = Path("/eos/home-x/xcheng/FASER/nu_muAnalysis")
DEFAULT_CACHE_DIR = Path("/tmp/xcheng_s229_cache")
CONFIG_VERSION = "s229_v1"
STAGE15_OVERLAY_RUN = (
    "/eos/home-x/xcheng/FASER/geoRotation_test_results/"
    "stage15_fasernu04_material/builds/exp_stage15_fasernu04_material/run"
)
EXCLUDED_SCHEDDS: frozenset[str] = frozenset({
    "bigbird14.cern.ch", "bigbird18.cern.ch", "bigbird20.cern.ch", "bigbird21.cern.ch", "bigbird101.cern.ch",
})
DEFAULT_SCHEDD_POOL: tuple[str, ...] = (
    "bigbird13.cern.ch", "bigbird27.cern.ch", "bigbird25.cern.ch", "bigbird26.cern.ch", "bigbird11.cern.ch",
)
MAX_SCHEDD_DUTY = 0.85
ALLOWED_RUNS: frozenset[int] = frozenset({292001, 292002, 292003, 292901, 292902, 292903})
ALLOWED_GEOMS: frozenset[str] = frozenset({"TI12MC04", "TI12MCCaloNu"})
P1_CONFIGS: tuple[str, ...] = ("3u15", "4u15", "3r15", "4r15", "3r16", "4r16b", "4r16")

ENV_UNSET_BLOCK = (
    "unset LD_LIBRARY_PATH PYTHONPATH PYTHONHOME CMAKE_PREFIX_PATH ATLAS_LOCAL_ROOT_BASE AtlasSetup "
    "WorkDir_DIR Calypso_DIR Athena_DIR CALIBPATH DATAPATH Calypso_SET_UP Calypso_EXTONLY_SET_UP "
    "Calypso_RELONLY_SET_UP WorkDir_SET_UP WorkDir_EXTONLY_SET_UP WorkDir_RELONLY_SET_UP "
    "FASER_ACTS_MATERIAL_MAP FASER_ACTS_UNROTATED_MATERIAL_MAP JOBOPTSEARCHPATH ROOT_INCLUDE_PATH XMLPATH ROOTSYS || true"
)

MODE_DEFAULTS: dict[str, dict[str, Any]] = {
    "p1_5way": {
        "condor_dir": DEFAULT_CONDOR_ROOT / "stage229_study" / "p1_5way", "eos_subdir": "ntuples/stage229_p1_tmp",
        "merged_full": "s229_p1_5way_merged.root", "merged_canary": "s229_p1_5way_canary_merged.root",
        "audit_prefix": "s229_p1_5way", "schedd_pref": "bigbird11.cern.ch",
        "memory_mb": 2500, "disk_kb": 12000000, "flavour": "workday",
    },
    "p2_mfis": {
        "condor_dir": DEFAULT_CONDOR_ROOT / "stage229_study" / "p2_mfis", "eos_subdir": "ntuples/stage229_p2_tmp",
        "merged_full": "s229_mfis_pilot_merged.root", "merged_canary": "s229_mfis_pilot_canary_merged.root",
        "audit_prefix": "s229_mfis_pilot", "schedd_pref": "bigbird27.cern.ch",
        "memory_mb": 2500, "disk_kb": 12000000, "flavour": "workday",
    },
}

E_BANDS: tuple[tuple[int, str, float, float], ...] = ((0, "L", 25.0, 100.0), (1, "H", 100.0, 2000.0))

# P1: 2 radial tiers x 2 energy bands = 30 jobs x 1,200 = 36,000 events
P1_STRATA_SPEC: tuple[dict[str, Any], ...] = tuple(
    {"stratum_id": sid, "name": f"T{tid}_{lbl}_{elbl}", "tier_id": tid, "e_band": eb, "n_jobs": nj,
     "pos_mode": "annulus", "ang_mode": "iso_gauss", "xpos_mm": 0.0, "ypos_mm": 0.0, "zpos_mm": -3200.0,
     "r_min_mm": r1, "r_max_mm": r2, "sigma_theta_rad": sig, "min_e_gev": emin, "max_e_gev": emax}
    for sid, (tid, lbl, r1, r2, sig, nj, eb, elbl, emin, emax) in enumerate((
        (1, "SHELL", 92.0, 114.0, 0.012, 10, 0, "L", 25.0, 100.0),
        (1, "SHELL", 92.0, 114.0, 0.012, 10, 1, "H", 100.0, 2000.0),
        (2, "GRAZE", 75.0, 140.0, 0.028, 6, 0, "L", 25.0, 100.0),
        (2, "GRAZE", 75.0, 140.0, 0.028, 4, 1, "H", 100.0, 2000.0),
    ))
)

# P2: 10 gapless strata (20 units; x5=100 MC04, x3=60 CaloNu; 30% defensive)
_P2_BASES: tuple[dict[str, Any], ...] = (
    {"lbl": "L", "u": (2, 2), "pos_mode": "rect", "ang_mode": "box", "x_min_mm": -240.0, "x_max_mm": -130.0,
     "y_min_mm": -186.0, "y_max_mm": 144.0, "tx0_rad": 0.032, "ty0_rad": 0.005, "half_tx_rad": 0.034, "half_ty_rad": 0.048},
    {"lbl": "R", "u": (2, 2), "pos_mode": "rect", "ang_mode": "box", "x_min_mm": 150.0, "x_max_mm": 260.0,
     "y_min_mm": -186.0, "y_max_mm": 144.0, "tx0_rad": -0.036, "ty0_rad": 0.005, "half_tx_rad": 0.034, "half_ty_rad": 0.048},
    {"lbl": "T", "u": (2, 1), "pos_mode": "rect", "ang_mode": "box", "x_min_mm": -240.0, "x_max_mm": 260.0,
     "y_min_mm": 144.0, "y_max_mm": 250.0, "tx0_rad": -0.003, "ty0_rad": -0.035, "half_tx_rad": 0.055, "half_ty_rad": 0.034},
    {"lbl": "B", "u": (2, 1), "pos_mode": "rect", "ang_mode": "box", "x_min_mm": -240.0, "x_max_mm": 260.0,
     "y_min_mm": -296.0, "y_max_mm": -186.0, "tx0_rad": -0.003, "ty0_rad": 0.046, "half_tx_rad": 0.055, "half_ty_rad": 0.034},
    {"lbl": "DEF", "u": (3, 3), "pos_mode": "annulus", "ang_mode": "iso_gauss",
     "xpos_mm": 10.0, "ypos_mm": -21.0, "r_min_mm": 125.0, "r_max_mm": 380.0, "sigma_theta_rad": 0.055},
)
P2_MFIS_STRATA_SPEC: tuple[dict[str, Any], ...] = tuple(
    {**{k: v for k, v in b.items() if k not in ("lbl", "u")}, "stratum_id": 2 * i + eb,
     "name": f"S{2 * i + eb}_{b['lbl']}_{elbl}", "units": b["u"][eb], "e_band": eb,
     "zpos_mm": -3200.0, "min_e_gev": emin, "max_e_gev": emax}
    for i, b in enumerate(_P2_BASES) for eb, elbl, emin, emax in E_BANDS
)


def compute_strata_hash(strata: list[dict[str, Any]]) -> str:
    return hashlib.sha256(json.dumps(strata, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def assert_mc_only_s229_job(job: dict[str, Any]) -> None:
    run = int(job["run"])
    if job.get("is_mc") is not True or run not in ALLOWED_RUNS:
        raise RuntimeError(f"BLINDING VIOLATION in {job.get('job_id')!r}: is_mc={job.get('is_mc')} run={run}")
    if str(job.get("geom", "")) not in ALLOWED_GEOMS or int(job.get("nevents", 0)) <= 0 or int(job.get("segment", -1)) < 0:
        raise RuntimeError(f"Invalid S229 job spec: {job.get('job_id')!r}")
    for k, v in job.items():
        if isinstance(v, str):
            assert_no_forbidden_tokens(v, f"{job.get('job_id')}.{k}")


def pick_s229_schedd(requested: str, preferred: str, max_duty: float = MAX_SCHEDD_DUTY) -> str:
    excl_low = {s.lower() for s in EXCLUDED_SCHEDDS}
    excl_short = {s.split(".", 1)[0] for s in excl_low}
    table = _query_schedd_table()
    req = (requested or "auto").strip().lower()
    if req != "auto":
        if req == "default":
            r = subprocess.run(["condor_config_val", "SCHEDD_HOST"], capture_output=True, text=True, timeout=10)
            req = r.stdout.strip().splitlines()[0].strip().lower() if r.returncode == 0 and r.stdout.strip() else ""
        fqdn = req if "." in req else f"{req}.cern.ch"
        if req in excl_low or fqdn in excl_low or req.split(".", 1)[0] in excl_short:
            raise RuntimeError(f"FAIL-CLOSED SCHEDD CHECK: refusing excluded schedd {req!r}")
        key = req if req in table else (fqdn if fqdn in table else "")
        if not key or not (0.0 <= table[key][2] < max_duty):
            raise RuntimeError(f"FAIL-CLOSED SCHEDD CHECK: {req!r} unavailable or duty >= {max_duty:.2f}")
        return key
    for cand in (preferred.lower(), *(s.lower() for s in DEFAULT_SCHEDD_POOL)):
        if cand in table and cand not in excl_low and table[cand][0] >= 0 and table[cand][1] >= 0 and 0.0 <= table[cand][2] < max_duty:
            return cand
    cands = sorted(
        (idle + 0.25 * run, duty, name) for name, (idle, run, duty) in table.items()
        if re.fullmatch(r"bigbird\d+\.cern\.ch", name) and name not in excl_low and name.split(".", 1)[0] not in excl_short
        and idle >= 0.0 and run >= 0.0 and 0.0 <= duty < max_duty
    )
    if not cands:
        raise RuntimeError(f"FAIL-CLOSED SCHEDD CHECK: no healthy non-excluded schedd (duty < {max_duty:.2f})")
    return cands[0][2]


def get_expected_overlay_matrix(mode: str, *, p2_no_s16_calonu: bool) -> dict[str, str]:
    if mode == "p1_5way":
        return {"s15": STAGE15_OVERLAY_RUN, "s16": STAGE16_OVERLAY_RUN}
    return {"TI12MC04": STAGE16_OVERLAY_RUN, "TI12MCCaloNu": "tier3_3st_only" if p2_no_s16_calonu else STAGE16_OVERLAY_RUN}


def get_expected_calonu_status(mode: str, *, p2_no_s16_calonu: bool) -> str:
    return "not_applicable" if mode == "p1_5way" else ("TI12MCCaloNu_tier3_3st_only" if p2_no_s16_calonu else "TI12MCCaloNu_s16kf_dual")


# ---------------------------------------------------------------------------
# 2. Strata Finalization & Job Builders
# ---------------------------------------------------------------------------

def finalize_strata(raw_specs: tuple[dict[str, Any], ...], *, weight_key: str) -> list[dict[str, Any]]:
    tot = sum(int(s[weight_key]) for s in raw_specs)
    if tot <= 0:
        raise ValueError("Total strata weight must be > 0")
    out, seen = [], set()
    for raw in raw_specs:
        s, sid = dict(raw), int(raw["stratum_id"])
        if sid in seen:
            raise ValueError(f"Duplicate stratum_id={sid}")
        seen.add(sid)
        pm, am, emin, emax = str(s["pos_mode"]), str(s["ang_mode"]), float(s["min_e_gev"]), float(s["max_e_gev"])
        if pm not in ("rect", "annulus") or am not in ("box", "iso_gauss") or not (0.0 < emin < emax):
            raise ValueError(f"Stratum {sid}: invalid mode/energy")
        if pm == "rect":
            x1, x2, y1, y2 = float(s["x_min_mm"]), float(s["x_max_mm"]), float(s["y_min_mm"]), float(s["y_max_mm"])
            if not (x1 < x2 and y1 < y2): raise ValueError(f"Stratum {sid}: invalid rect")
            s.update({"x_min_mm": x1, "x_max_mm": x2, "y_min_mm": y1, "y_max_mm": y2,
                      "xpos_mm": 0.5 * (x1 + x2), "ypos_mm": 0.5 * (y1 + y2), "r_min_mm": 0.0, "r_max_mm": 0.0})
        else:
            r1, r2 = float(s["r_min_mm"]), float(s["r_max_mm"])
            if not (0.0 <= r1 < r2): raise ValueError(f"Stratum {sid}: invalid annulus")
            s.update({"x_min_mm": 0.0, "x_max_mm": 0.0, "y_min_mm": 0.0, "y_max_mm": 0.0,
                      "xpos_mm": float(s["xpos_mm"]), "ypos_mm": float(s["ypos_mm"]), "r_min_mm": r1, "r_max_mm": r2})
        if am == "box":
            tx0, ty0, htx, hty = float(s["tx0_rad"]), float(s["ty0_rad"]), float(s["half_tx_rad"]), float(s["half_ty_rad"])
            if htx <= 0.0 or hty <= 0.0 or (math.sin(abs(tx0) + htx) ** 2 + math.sin(abs(ty0) + hty) ** 2) >= 1.0 - 1.0e-9:
                raise ValueError(f"Stratum {sid}: invalid angular box")
            s.update({"tx0_rad": tx0, "ty0_rad": ty0, "half_tx_rad": htx, "half_ty_rad": hty, "sigma_theta_rad": 0.0})
        else:
            sig = float(s["sigma_theta_rad"])
            if not (0.0 < sig <= 0.3): raise ValueError(f"Stratum {sid}: invalid sigma_theta_rad={sig}")
            s.update({"tx0_rad": 0.0, "ty0_rad": 0.0, "half_tx_rad": 0.0, "half_ty_rad": 0.0, "sigma_theta_rad": sig})
        s["alpha"] = float(s[weight_key]) / float(tot)
        out.append(s)
    return out


def _make_job(
    job_id: str, mode: str, tag: str, run_id: int, seg: int, geom: str, nev: int,
    is_canary: bool, st: dict[str, Any], strata_hash: str, *, use_s16: bool, do_4st: bool,
) -> dict[str, Any]:
    job: dict[str, Any] = {
        "job_id": job_id, "mode": mode, "config_version": CONFIG_VERSION, "short_tag": tag,
        "run": run_id, "segment": seg, "geom": geom, "nevents": nev, "is_mc": True, "is_canary": is_canary,
        "rng_seed_key": f"FaserMC-{tag}-{run_id:06d}-{seg:05d}-HITS.root",
        "strata_hash": strata_hash, "stratum_id": int(st["stratum_id"]), "stratum_name": str(st["name"]),
        "tier_id": int(st.get("tier_id", 0)), "e_band": int(st["e_band"]),
        "pos_mode": str(st["pos_mode"]), "ang_mode": str(st["ang_mode"]),
        "use_s16": bool(use_s16), "do_4st": bool(do_4st),
        **{k: float(st[k]) for k in ("x_min_mm", "x_max_mm", "y_min_mm", "y_max_mm", "xpos_mm", "ypos_mm", "zpos_mm",
                                     "r_min_mm", "r_max_mm", "tx0_rad", "ty0_rad", "half_tx_rad", "half_ty_rad",
                                     "sigma_theta_rad", "min_e_gev", "max_e_gev")},
    }
    job["config_hash"] = compute_job_config_hash(job)
    assert_mc_only_s229_job(job)
    return job


def build_p1_jobs(*, is_canary: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    strata = finalize_strata(P1_STRATA_SPEC, weight_key="n_jobs")
    shash = compute_strata_hash(strata)
    if is_canary:
        jobs = [_make_job("canary_p1_t1l_seg00", "p1_5way", "S229P1C", 292901, 0, "TI12MC04", 200, True, strata[0], shash, use_s16=True, do_4st=True)]
    else:
        jobs, seg = [], 0
        for st in strata:
            for _ in range(int(st["n_jobs"])):
                jobs.append(_make_job(f"p1_s{int(st['stratum_id'])}_seg{seg:02d}", "p1_5way", "S229P1", 292001, seg, "TI12MC04", 1200, False, st, shash, use_s16=True, do_4st=True))
                seg += 1
    assert_unique_seeds(jobs)
    return jobs, strata, shash


def build_p2_jobs(*, is_canary: bool, p2_no_s16_calonu: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    strata = finalize_strata(P2_MFIS_STRATA_SPEC, weight_key="units")
    shash, cn_s16 = compute_strata_hash(strata), not p2_no_s16_calonu
    if is_canary:
        jobs = [
            _make_job("canary_p2_mc04_s0", "p2_mfis", "S229M4C", 292902, 0, "TI12MC04", 200, True, strata[0], shash, use_s16=True, do_4st=True),
            _make_job("canary_p2_calonu_s2", "p2_mfis", "S229CNC", 292903, 0, "TI12MCCaloNu", 200, True, strata[2], shash, use_s16=cn_s16, do_4st=cn_s16),
        ]
    else:
        jobs = []
        for glbl, tag, run_id, geom, mult, use_s16 in (("mc04", "S229M4", 292002, "TI12MC04", 5, True), ("calonu", "S229CN", 292003, "TI12MCCaloNu", 3, cn_s16)):
            seg = 0
            for st in strata:
                for _ in range(int(st["units"]) * mult):
                    jobs.append(_make_job(f"p2_{glbl}_s{int(st['stratum_id'])}_seg{seg:03d}", "p2_mfis", tag, run_id, seg, geom, 2000, False, st, shash, use_s16=use_s16, do_4st=use_s16))
                    seg += 1
    assert_unique_seeds(jobs)
    return jobs, strata, shash


# ---------------------------------------------------------------------------
# 3. Embedded Rectangular/Annulus ParticleGun Wrapper (`run_rect_gun.py`)
# ---------------------------------------------------------------------------

RUN_RECT_GUN_SRC = r'''#!/usr/bin/env python3
"""Stage 229 ParticleGun wrapper supporting native PG.PosSampler rectangles."""
from __future__ import annotations
import argparse, time


def main() -> int:
    ap = argparse.ArgumentParser(description="S229 FASER ParticleGun (rect + annulus)")
    ap.add_argument("--geom", required=True, choices=["TI12MC04", "TI12MCCaloNu"])
    ap.add_argument("--run", required=True, type=int); ap.add_argument("--segment", required=True, type=int)
    ap.add_argument("--file_length", required=True, type=int); ap.add_argument("--short", required=True, type=str)
    ap.add_argument("--pos_mode", required=True, choices=["rect", "annulus"])
    ap.add_argument("--xrange", type=float, nargs=2, default=[0.0, 0.0]); ap.add_argument("--yrange", type=float, nargs=2, default=[0.0, 0.0])
    ap.add_argument("--xpos", type=float, default=0.0); ap.add_argument("--ypos", type=float, default=0.0); ap.add_argument("--zpos", type=float, default=-3200.0)
    ap.add_argument("--radius", type=float, nargs=2, default=[0.0, 0.0])
    ap.add_argument("--ang_mode", required=True, choices=["box", "iso_gauss"])
    ap.add_argument("--ang_distr", type=str, default=""); ap.add_argument("--angle", type=float, default=0.055)
    ap.add_argument("--minE", required=True, type=float); ap.add_argument("--maxE", required=True, type=float)
    args = ap.parse_args()
    t0 = time.time()
    outfile = f"FaserMC-{args.short}-{args.run:06d}-{args.segment:05d}-HITS.root"
    print(f"[run_rect_gun] Generating {args.file_length} evts -> {outfile} ({args.pos_mode}/{args.ang_mode})")

    from AthenaCommon.Configurable import Configurable
    from AthenaCommon.Logging import log
    from AthenaCommon.PhysicalConstants import pi
    from AthenaCommon.SystemOfUnits import GeV
    from AthenaConfiguration.Enums import BeamType, ProductionStep
    from Campaigns.Utils import Campaign
    from CalypsoConfiguration.AllConfigFlags import initConfigFlags
    from CalypsoConfiguration.DetectorConfigFlags import setupDetectorsFromList
    from CalypsoConfiguration.MainServicesConfig import MainServicesCfg
    from FaserParticleGun.FaserParticleGunConfig import FaserParticleGunCfg
    from G4FaserAlg.G4FaserAlgConfig import G4FaserAlgCfg, getG4FaserAlgItemList
    from McEventSelector.McEventSelectorConfig import McEventSelectorCfg
    from OutputStreamAthenaPool.OutputStreamConfig import OutputStreamCfg
    from xAODEventInfoCnv.xAODEventInfoCnvConfig import EventInfoCnvAlgCfg
    from xAODMetaDataCnv.InfileMetaDataConfig import SetupMetaDataForStreamCfg
    import ParticleGun as PG

    Configurable.configurableRun3Behavior = 1
    cf = initConfigFlags()
    cf.Exec.MaxEvents, cf.Exec.SkipEvents = args.file_length, args.segment * args.file_length
    cf.Common.ProductionStep, cf.Common.MsgSourceLength = ProductionStep.Simulation, 30
    cf.Input.RunNumbers, cf.Input.OverrideRunNumber, cf.Input.LumiBlockNumbers = [args.run], True, [args.segment + 1]
    cf.Input.isMC, cf.Input.MCCampaign, cf.Input.TypedCollections, cf.Input.MetadataItems = True, Campaign.Unknown, [], []
    cf.IOVDb.DatabaseInstance, cf.Output.HITSFileName, cf.Beam.Type = "OFLP200", outfile, BeamType.Collisions
    cf.GeoModel.Layout, cf.Sim.PhysicsList, cf.Sim.ReleaseGeoModel, cf.Sim.IncludeParentsInG4Event = "FASER", "FTFP_BERT", False, True
    cf.addFlag("Input.InitialTimeStamp", 0); cf.addFlag("Sim.Gun", {"Generator": "SingleParticle"})
    if args.geom == "TI12MC04":
        cf.GeoModel.FaserVersion, cf.IOVDb.GlobalTag = "FASERNU-04", "OFLCOND-FASER-06"
        detectors = ["Veto", "VetoNu", "Preshower", "FaserSCT", "Ecal", "Trigger", "Dipole", "Emulsion", "Trench"]
    else:
        cf.GeoModel.FaserVersion, cf.IOVDb.GlobalTag = "FASERNU-CALONU", "OFLCOND-FASER-CALONU"
        detectors = ["Veto", "VetoNu", "Preshower", "FaserSCT", "Ecal", "CaloNu", "Trigger", "Dipole", "Trench"]

    sg_dict = {"Generator": "SingleParticle", "pid": {-13, 13}, "mass": 105.66, "randomSeed": outfile,
               "z": args.zpos, "energy": PG.LogSampler(args.minE * GeV, args.maxE * GeV)}
    if args.pos_mode == "rect":
        # Omit "radius" so FaserParticleGunSingleParticleCfg:61 uses native PG.PosSampler
        sg_dict["x"], sg_dict["y"] = [args.xrange[0], args.xrange[1]], [args.yrange[0], args.yrange[1]]
    else:
        sg_dict["radius"], sg_dict["x"], sg_dict["y"] = [args.radius[0], args.radius[1]], args.xpos, args.ypos
    if args.ang_mode == "box":
        parts = args.ang_distr.split(":")
        if len(parts) != 6: raise ValueError(f"Expected 6-part --ang_distr, got {args.ang_distr!r}")
        sg_dict["ang_distr"], sg_dict["theta_x"], sg_dict["theta_y"] = args.ang_distr, PG.TH2Sampler(*parts), None
    else:
        sg_dict["theta"], sg_dict["phi"] = PG.GaussianSampler(0, args.angle, oneside=True), [0, 2 * pi]

    cf.Sim.Gun = sg_dict
    setupDetectorsFromList(cf, detectors, toggle_geometry=True)
    cf.lock()
    cfg = MainServicesCfg(cf)
    for sub in (FaserParticleGunCfg(cf), McEventSelectorCfg(cf), EventInfoCnvAlgCfg(cf, disableBeamSpot=True),
                G4FaserAlgCfg(cf, RandomStreamName=outfile),
                OutputStreamCfg(cf, "HITS", ItemList=getG4FaserAlgItemList(cf), disableEventTag=True, AcceptAlgs=["G4FaserAlg"]),
                SetupMetaDataForStreamCfg(cf, "HITS", AcceptAlgs=["G4FaserAlg"])):
        cfg.merge(sub)
    sc = cfg.run()
    log.info("Run G4FaserAlg in %.2f s", time.time() - t0)
    return 0 if sc.isSuccess() else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


# ---------------------------------------------------------------------------
# 4. Embedded Compact Zstd-9 Reducer (Env A LCG_109; handles p1_5way & p2_mfis)
# ---------------------------------------------------------------------------

REDUCER_SCRIPT_SRC = r'''#!/usr/bin/env python3
"""Env A (LCG_109) single-core compact Zstd-9 reducer for S229 p1_5way & p2_mfis."""
from __future__ import annotations
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"
import argparse, json, math, time
from array import array
from pathlib import Path
import ROOT

MEV_TO_GEV, MU_MASS, SENTINEL, NAN = 1.0e-3, 0.1056583755, 1.0e5, float("nan")
ALLOWED_RUNS = {292001, 292002, 292003, 292901, 292902, 292903}
# NtupleDumperAlg.cxx:1755: bit = 23-(station*6+layer*2+side) -> S0=18..23, S1=12..17, S2=6..11, S3=0..5
K_ST1, K_ST2, K_ST3 = 0x03F000, 0x000FC0, 0x00003F
SEG_Z_WINDOWS = ((-2100.0, -1700.0), (-150.0, 250.0), (1050.0, 1450.0), (2250.0, 2650.0))
P1_CONFIGS = ("3u15", "4u15", "3r15", "4r15", "3r16", "4r16b", "4r16")
P1_IS_4ST = {"3u15": False, "4u15": True, "3r15": False, "4r15": True, "3r16": False, "4r16b": True, "4r16": True}
P1_TRK_F = ("p0", "px0", "py0", "pz0", "x0", "y0", "z0", "p1", "px1", "py1", "pz1", "x1", "y1", "z1",
            "chi2", "ndof", "chi2_ndf", "r_max", "x_ift", "y_ift", "r_ift", "x_vn", "y_vn", "r_vn", "x_trig", "y_trig", "thr")
P1_SCINT = ("q0_raw", "q1_raw", "q0_red", "q1_red", "dt0", "dt1", "v10_q_raw", "v11_q_raw",
            "v20_q", "v21_q", "tim_q_match", "ps0_q", "ps1_q", "gm0_q_raw", "gm1_q_raw", "calo_e_em_gev", "calo_q_sum")
P2_SCINT = P1_SCINT + ("gm0_dt_raw", "gm1_dt_raw", "dt_tof_ps_v2")
P2_L3_MAP = (("truth_hit_ratio", "thr"), ("p0_gev", "p0"), ("pz0_gev", "pz0"), ("px0_gev", "px0"), ("py0_gev", "py0"),
             ("x0", "x0"), ("y0", "y0"), ("z0", "z0"), ("p1_gev", "p1"), ("pz1_gev", "pz1"), ("px1_gev", "px1"),
             ("py1_gev", "py1"), ("x1", "x1"), ("y1", "y1"), ("z1", "z1"), ("ndof", "ndof"), ("chi2", "chi2"),
             ("chi2_ndf", "chi2_ndf"), ("theta_mrad", "theta"), ("phi_rad", "phi"), ("r_max", "r_max"),
             ("r_ift", "r_ift"), ("x_ift", "x_ift"), ("y_ift", "y_ift"), ("r_vn", "r_vn"), ("x_vn", "x_vn"),
             ("y_vn", "y_vn"), ("x_trig", "x_trig"), ("y_trig", "y_trig"))
P2_L4_MAP = (("p0_4st", "p0"), ("pz0_4st", "pz0"), ("px0_4st", "px0"), ("py0_4st", "py0"),
             ("ndof_4st", "ndof"), ("chi2_ndf_4st", "chi2_ndf"), ("r_max_4st", "r_max"),
             ("r_ift_4st", "r_ift"), ("x_ift_4st", "x_ift"), ("y_ift_4st", "y_ift"),
             ("r_vn_4st", "r_vn"), ("x_vn_4st", "x_vn"), ("y_vn_4st", "y_vn"),
             ("px1_4st", "px1"), ("py1_4st", "py1"), ("pz1_4st", "pz1"), ("thr_4st", "thr"))


def _sf(t, b, pres, d=NAN):
    try: v = float(getattr(t, b)) if b in pres else d; return v if math.isfinite(v) else d
    except Exception: return d


def _si(t, b, pres, d=0):
    try: return int(getattr(t, b)) if b in pres else d
    except Exception: return d


def _vf(vec, i, d=NAN, extrap=False):
    if vec is None or i < 0 or i >= len(vec): return d
    try: v = float(vec[i]); return d if (not math.isfinite(v) or (extrap and abs(v) >= SENTINEL)) else v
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


def _open_nt(path: str, *, need_truth: bool):
    f = ROOT.TFile.Open(str(path), "READ")
    if not f or f.IsZombie(): raise RuntimeError(f"Cannot open {path}")
    t = f.Get("nt")
    if not t: raise RuntimeError(f"Missing TTree 'nt' in {path}")
    has = lambda b: bool(t.GetBranch(b))
    pick = lambda *bs: next((b for b in bs if has(b)), "")
    vm = ({k: "" for k in ("v10", "v11", "v20", "v21", "v20t", "v21t")} if not need_truth else {
        "v10": pick("Veto10_raw_charge", "Veto10_charge", "VetoSt10_raw_charge"),
        "v11": pick("Veto11_raw_charge", "VetoSt11_raw_charge"),
        "v20": pick("Veto20_charge", "Veto20_raw_charge", "VetoSt20_charge", "VetoSt20_raw_charge"),
        "v21": pick("Veto21_charge", "Veto21_raw_charge", "VetoSt21_charge", "VetoSt21_raw_charge"),
        "v20t": pick("Veto20_localtime", "Veto20_time", "VetoSt20_localtime"),
        "v21t": pick("Veto21_localtime", "Veto21_time", "VetoSt21_localtime"),
    })
    needed = [
        "eventID", "longTracks", "Track_PropagationError", "Track_isForward", "Track_charge", "Track_nLayers",
        "Track_nMeasurements", "Track_nDoF", "Track_Chi2", "Track_hitSet", "Track_r_atMaxRadius",
        "Track_X_atVetoNu", "Track_Y_atVetoNu", "Track_X_atVetoStation2", "Track_Y_atVetoStation2",
        "Track_X_atTrig", "Track_Y_atTrig", "t_truthHitRatio", "t_pdg", "Track_t_pdg", "Track_truth_pdg",
    ] + [f"Track_{q}{s}" for s in (0, 1) for q in ("p", "px", "py", "pz", "x", "y", "z")] + [f"Track_InStation{k}" for k in range(4)]
    if need_truth:
        needed += [
            "truth_pdg", "truth_px", "truth_py", "truth_pz", "truth_E", "truth_m", "truth_prod_x", "truth_prod_y", "truth_prod_z", "truth_isFiducial",
            "VetoNu0_raw_charge", "VetoNu1_raw_charge", "VetoNu0_reduced_charge", "VetoNu1_reduced_charge",
            "VetoNu0_localtime", "VetoNu1_localtime", "VetoNu0_status", "VetoNu1_status",
            "VetoGm0_raw_charge", "VetoGm1_raw_charge", "VetoGm0_localtime", "VetoGm1_localtime",
            "Preshower0_charge", "Preshower1_charge", "Preshower0_raw_charge", "Preshower1_raw_charge",
            "Preshower0_localtime", "Preshower1_localtime", "Calo_total_E_EM", "CaloHi_total_E_EM", "CaloLo_total_E_EM",
        ] + [f"nClusters{k}" for k in range(4)] + [f"GhostBustedTrackSegment_{q}" for q in ("x", "y", "z", "px", "py", "pz", "Chi2", "nDoF")] \
          + [f"Timing{k}_{q}" for k in range(4) for q in ("charge", "raw_charge")] + [f"{cp}{k}_raw_charge" for cp in ("CaloHi", "Calo") for k in range(4)] \
          + [f"truth_st{k}_{q}" for k in range(4) for q in ("x", "y", "z", "px", "py", "pz")] + [b for b in vm.values() if b]
    t.SetBranchStatus("*", 0)
    pres = {b for b in needed if has(b)}
    for b in pres: t.SetBranchStatus(b, 1)
    return f, t, pres, vm


def _extract_segments(t, pres, truth_st_xy):
    xs = t.GhostBustedTrackSegment_x if "GhostBustedTrackSegment_x" in pres else None
    out = [{"n": 0, "x": NAN, "y": NAN, "z": NAN, "tx": NAN, "ty": NAN, "c2n": NAN} for _ in range(4)]
    if xs is None or len(xs) <= 0: return out
    ys, zs, pxs, pys, pzs = t.GhostBustedTrackSegment_y, t.GhostBustedTrackSegment_z, t.GhostBustedTrackSegment_px, t.GhostBustedTrackSegment_py, t.GhostBustedTrackSegment_pz
    c2s = t.GhostBustedTrackSegment_Chi2 if "GhostBustedTrackSegment_Chi2" in pres else None
    nds = t.GhostBustedTrackSegment_nDoF if "GhostBustedTrackSegment_nDoF" in pres else None
    by_st = [[], [], [], []]
    for i in range(len(xs)):
        x, y, z = _vf(xs, i), _vf(ys, i), _vf(zs, i)
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)): continue
        for k, (zlo, zhi) in enumerate(SEG_Z_WINDOWS):
            if zlo <= z <= zhi:
                px, py, pz, c2, nd = _vf(pxs, i), _vf(pys, i), _vf(pzs, i), _vf(c2s, i), _vf(nds, i)
                by_st[k].append((x, y, z, px / pz if (math.isfinite(px) and math.isfinite(pz) and abs(pz) > 1e-9) else NAN,
                                 py / pz if (math.isfinite(py) and math.isfinite(pz) and abs(pz) > 1e-9) else NAN,
                                 c2 / nd if (math.isfinite(c2) and math.isfinite(nd) and nd > 0.0) else NAN))
                break
    for k, cands in enumerate(by_st):
        out[k]["n"] = len(cands)
        if not cands: continue
        txr, tyr = truth_st_xy[k]
        best = min(cands, key=(lambda c: (c[0] - txr) ** 2 + (c[1] - tyr) ** 2) if (math.isfinite(txr) and math.isfinite(tyr))
                   else (lambda c: c[5] if math.isfinite(c[5]) else 1.0e30))
        out[k].update(zip(("x", "y", "z", "tx", "ty", "c2n"), best))
    return out


def _lead_track(t, pres, *, is_4st: bool):
    p0v = t.Track_p0 if "Track_p0" in pres else None
    pz0v = t.Track_pz0 if "Track_pz0" in pres else p0v
    n = len(p0v) if p0v is not None else 0
    if n <= 0: return None
    has_st = all(f"Track_InStation{k}" in pres for k in (1, 2, 3))
    bi, best_pz = -1, -1.0e30
    for i in range(n):
        if has_st and not (int(t.Track_InStation1[i]) > 0 and int(t.Track_InStation2[i]) > 0 and int(t.Track_InStation3[i]) > 0): continue
        pz = float(pz0v[i]) if pz0v is not None else float(p0v[i])
        if math.isfinite(pz) and pz > best_pz: best_pz, bi = pz, i
    if bi < 0: return None
    hs, nh0, nholes, nmeas = 0, -1, -1, -1
    if "Track_hitSet" in pres and t.Track_hitSet is not None:
        raw_hs = [int(t.Track_hitSet[j]) for j in range(len(t.Track_hitSet))]
        n_raw_hs = len(raw_hs)
        raw_nm = [int(t.Track_nMeasurements[j]) for j in range(len(t.Track_nMeasurements))] if ("Track_nMeasurements" in pres and t.Track_nMeasurements is not None) else []
        if n_raw_hs > n:
            keep = [j for j, h in enumerate(raw_hs) if (h & K_ST1) and (h & K_ST2) and (h & K_ST3)]
            raw_hs = [raw_hs[j] for j in keep]
            if len(raw_nm) == n_raw_hs: raw_nm = [raw_nm[j] for j in keep]
        if len(raw_hs) == n:
            hs, nh0 = raw_hs[bi], bin((raw_hs[bi] >> 18) & 0x3F).count("1")
            nholes = (24 - bin(hs & 0xFFFFFF).count("1")) if is_4st else (18 - bin(hs & 0x3FFFF).count("1"))
            if len(raw_nm) == n: nmeas = raw_nm[bi]
    elif "Track_nMeasurements" in pres and t.Track_nMeasurements is not None and len(t.Track_nMeasurements) == n:
        nmeas = int(t.Track_nMeasurements[bi])
    g = lambda b, ex=False: _vf(getattr(t, b) if b in pres else None, bi, extrap=ex)
    p0, px0, py0, pz0 = g("Track_p0") * MEV_TO_GEV, g("Track_px0") * MEV_TO_GEV, g("Track_py0") * MEV_TO_GEV, g("Track_pz0") * MEV_TO_GEV
    ndof, chi2 = g("Track_nDoF"), g("Track_Chi2")
    xvn, yvn, xift, yift = g("Track_X_atVetoNu", True), g("Track_Y_atVetoNu", True), g("Track_X_atVetoStation2", True), g("Track_Y_atVetoStation2", True)
    return {
        "charge": _vi(t.Track_charge if "Track_charge" in pres else None, bi, 0),
        "n_meas": nmeas, "n_layers": _vi(t.Track_nLayers if "Track_nLayers" in pres else None, bi, 0),
        "n_holes_proxy": nholes, "n_s0_sides": nh0, "hit_set": hs & 0xFFFFFFFF,
        "t_pdg": next((_vi(getattr(t, b), bi, 0) for b in ("t_pdg", "Track_t_pdg", "Track_truth_pdg") if b in pres), 0),
        "thr": g("t_truthHitRatio"), "in_st0": 1 if _vi(t.Track_InStation0 if "Track_InStation0" in pres else None, bi, 0) > 0 else 0,
        "is_fwd": _vi(t.Track_isForward if "Track_isForward" in pres else None, bi, -1),
        "p0": p0, "px0": px0, "py0": py0, "pz0": pz0, "x0": g("Track_x0", True), "y0": g("Track_y0", True), "z0": g("Track_z0", True),
        "p1": g("Track_p1") * MEV_TO_GEV, "px1": g("Track_px1") * MEV_TO_GEV, "py1": g("Track_py1") * MEV_TO_GEV, "pz1": g("Track_pz1") * MEV_TO_GEV,
        "x1": g("Track_x1", True), "y1": g("Track_y1", True), "z1": g("Track_z1", True),
        "chi2": chi2, "ndof": ndof, "chi2_ndf": (chi2 / ndof) if (math.isfinite(chi2) and ndof > 0.0) else NAN,
        "theta": (1000.0 * math.atan2(math.hypot(px0, py0), pz0)) if (math.isfinite(px0) and math.isfinite(py0) and pz0 > 0.0) else NAN,
        "phi": math.atan2(py0, px0) if (math.isfinite(px0) and math.isfinite(py0)) else NAN, "r_max": g("Track_r_atMaxRadius", True),
        "x_ift": xift, "y_ift": yift, "r_ift": math.hypot(xift, yift) if (math.isfinite(xift) and math.isfinite(yift)) else NAN,
        "x_vn": xvn, "y_vn": yvn, "r_vn": math.hypot(xvn, yvn) if (math.isfinite(xvn) and math.isfinite(yvn)) else NAN,
        "x_trig": g("Track_X_atTrig", True), "y_trig": g("Track_Y_atTrig", True),
    }


def _eval_density(st, vx, vy, tx, ty, th, e_gev, *, is_own: bool):
    if st["pos_mode"] == "rect":
        x1, x2, y1, y2, tol = float(st["x_min_mm"]), float(st["x_max_mm"]), float(st["y_min_mm"]), float(st["y_max_mm"]), (1e-4 if is_own else 0.0)
        if not (x1 - tol <= vx <= x2 + tol and y1 - tol <= vy <= y2 + tol): return 0.0
        area = (x2 - x1) * (y2 - y1)
    else:
        rmin, rmax, tol = float(st["r_min_mm"]), float(st["r_max_mm"]), (1e-4 if is_own else 0.0)
        r = math.hypot(vx - float(st["xpos_mm"]), vy - float(st["ypos_mm"]))
        if not (math.isfinite(r) and rmin - tol <= r <= rmax + tol): return 0.0
        area = math.pi * (rmax * rmax - rmin * rmin)
    emin, emax, eb = float(st["min_e_gev"]), float(st["max_e_gev"]), int(st.get("e_band", -1))
    if is_own or eb not in (0, 1):
        if not (emin * (1.0 - 1e-6) <= e_gev <= emax * (1.0 + 1e-6)): return 0.0
    elif (eb == 0 and not (emin * (1.0 - 1e-6) <= e_gev < emax)) or (eb == 1 and not (emin <= e_gev <= emax * (1.0 + 1e-6))):
        return 0.0
    base = 0.5 / (area * e_gev * math.log(emax / emin))
    if st["ang_mode"] == "box":
        htx, hty, atol = float(st["half_tx_rad"]), float(st["half_ty_rad"]), (1e-7 if is_own else 0.0)
        return 0.0 if (abs(tx - float(st["tx0_rad"])) > htx + atol or abs(ty - float(st["ty0_rad"])) > hty + atol) else base / (4.0 * htx * hty)
    sig = float(st["sigma_theta_rad"])
    p_th = math.sqrt(2.0 / math.pi) / sig * math.exp(-0.5 * (th / sig) ** 2)
    return base * (p_th / (2.0 * math.pi)) * (math.cos(tx) * math.cos(ty)) / (max(math.sin(th), 1e-12) * max(math.cos(th), 1e-12))


def _read_scint_calo(nt, pres, vm, y_trig):
    v2ts = [x for x in (_sf(nt, vm["v20t"], pres) if vm["v20t"] else NAN, _sf(nt, vm["v21t"], pres) if vm["v21t"] else NAN) if math.isfinite(x)]
    v2tm = (sum(v2ts) / len(v2ts)) if v2ts else NAN
    tqs = [_sf(nt, f"Timing{k}_charge" if f"Timing{k}_charge" in pres else f"Timing{k}_raw_charge", pres) for k in range(4)]
    tbot, ttop = tqs[0] + tqs[1], tqs[2] + tqs[3]
    psts = [x for x in (_sf(nt, "Preshower0_localtime", pres), _sf(nt, "Preshower1_localtime", pres)) if math.isfinite(x)]
    cp = "CaloHi" if "CaloHi0_raw_charge" in pres else "Calo"
    cv = [_sf(nt, f"{cp}{k}_raw_charge", pres) for k in range(4)]
    ce_b = next((b for b in (f"{cp}_total_E_EM", "Calo_total_E_EM", "CaloLo_total_E_EM") if b in pres), "")
    ce = _sf(nt, ce_b, pres) if ce_b else NAN
    dt = lambda bk: (tv - v2tm if (math.isfinite(tv := _sf(nt, bk, pres)) and math.isfinite(v2tm)) else NAN)
    return {
        "q0_raw": _sf(nt, "VetoNu0_raw_charge", pres), "q1_raw": _sf(nt, "VetoNu1_raw_charge", pres),
        "q0_red": _sf(nt, "VetoNu0_reduced_charge", pres), "q1_red": _sf(nt, "VetoNu1_reduced_charge", pres),
        "vn_status": _pack_vn_status(_si(nt, "VetoNu0_status", pres, -1), _si(nt, "VetoNu1_status", pres, -1)),
        "dt0": dt("VetoNu0_localtime"), "dt1": dt("VetoNu1_localtime"), "gm0_dt_raw": dt("VetoGm0_localtime"), "gm1_dt_raw": dt("VetoGm1_localtime"),
        "gm0_q_raw": _sf(nt, "VetoGm0_raw_charge", pres), "gm1_q_raw": _sf(nt, "VetoGm1_raw_charge", pres),
        "v10_q_raw": _sf(nt, vm["v10"], pres) if vm["v10"] else NAN, "v11_q_raw": _sf(nt, vm["v11"], pres) if vm["v11"] else NAN,
        "v20_q": _sf(nt, vm["v20"], pres) if vm["v20"] else NAN, "v21_q": _sf(nt, vm["v21"], pres) if vm["v21"] else NAN,
        "tim_q_match": (ttop if y_trig > 20.0 else (tbot if y_trig < -20.0 else (ttop + tbot))) if math.isfinite(y_trig) else NAN,
        "ps0_q": _sf(nt, "Preshower0_charge" if "Preshower0_charge" in pres else "Preshower0_raw_charge", pres),
        "ps1_q": _sf(nt, "Preshower1_charge" if "Preshower1_charge" in pres else "Preshower1_raw_charge", pres),
        "dt_tof_ps_v2": ((sum(psts) / len(psts)) - v2tm) if (psts and math.isfinite(v2tm)) else NAN,
        "calo_q_sum": sum(v for v in cv if math.isfinite(v)) if any(math.isfinite(v) for v in cv) else NAN,
        "calo_e_em_gev": (ce * MEV_TO_GEV) if math.isfinite(ce) else NAN,
    }


def _read_truth(nt, pres):
    pdgv = nt.truth_pdg if "truth_pdg" in pres else None
    pidx = next((k for k in range(len(pdgv)) if abs(int(pdgv[k])) == 13), 0) if (pdgv is not None and len(pdgv) > 0) else 0
    tpx, tpy, tpz = (_vf(getattr(nt, b) if b in pres else None, pidx) * MEV_TO_GEV for b in ("truth_px", "truth_py", "truth_pz"))
    tp = math.sqrt(tpx * tpx + tpy * tpy + tpz * tpz) if all(math.isfinite(x) for x in (tpx, tpy, tpz)) else NAN
    tm = _vf(nt.truth_m if "truth_m" in pres else None, pidx) * MEV_TO_GEV
    mass_gev = tm if (math.isfinite(tm) and tm > 0.0) else MU_MASS
    te = _vf(nt.truth_E if "truth_E" in pres else None, pidx) * MEV_TO_GEV
    if not math.isfinite(te) and math.isfinite(tp): te = math.hypot(tp, mass_gev)
    tvx, tvy, tvz = (_vf(getattr(nt, b) if b in pres else None, pidx, extrap=True) for b in ("truth_prod_x", "truth_prod_y", "truth_prod_z"))
    st, r_s123, r_all = {}, [], []
    for k in range(4):
        sx, sy, sz = (_vf(getattr(nt, f"truth_st{k}_{c}") if f"truth_st{k}_{c}" in pres else None, pidx, extrap=True) for c in ("x", "y", "z"))
        spx, spy, spz = (_vf(getattr(nt, f"truth_st{k}_{c}") if f"truth_st{k}_{c}" in pres else None, pidx) * MEV_TO_GEV for c in ("px", "py", "pz"))
        st[k] = (sx, sy, sz, spx, spy, spz)
        if math.isfinite(sx) and math.isfinite(sy):
            rk = math.hypot(sx, sy); r_all.append(rk)
            if k >= 1: r_s123.append(rk)
    return {"pdg": _vi(pdgv, pidx, 0), "p": tp, "px": tpx, "py": tpy, "pz": tpz, "e": te, "vx": tvx, "vy": tvy, "vz": tvz,
            "is_fid": _vi(nt.truth_isFiducial if "truth_isFiducial" in pres else None, pidx, -1), "st": st,
            "has_st": int(all(f"truth_st{k}_x" in pres for k in (1, 2, 3))),
            "r_max_s123": max(r_s123) if r_s123 else NAN, "r_max_wall": max(r_all) if r_all else NAN}


def _open_out_tree(path: str, tname: str, title: str, ib_n, ub_n, db_n, fb_n):
    fout = ROOT.TFile.Open(path, "RECREATE", "", int(ROOT.CompressionSettings(ROOT.RCompressionSetting.EAlgorithm.kZSTD, 9)))
    if not fout or fout.IsZombie(): raise RuntimeError(f"Cannot create {path}")
    ot = ROOT.TTree(tname, title)
    ib, ub, lb, db, fb = ({k: array("i", [0]) for k in ib_n}, {k: array("I", [0]) for k in ub_n},
                          {"event_id": array("q", [0])}, {k: array("d", [0.0]) for k in db_n}, {k: array("f", [0.0]) for k in fb_n})
    for m, tc in ((ib, "I"), (ub, "i"), (lb, "L"), (db, "D"), (fb, "F")):
        for k, a in m.items(): ot.Branch(k, a, f"{k}/{tc}")
    return fout, ot, ib, ub, lb, db, fb


def _reduce_p1(args, job, t0):
    opened = {c: _open_nt(str(Path(args.phys_dir) / f"phys_{c}.root"), need_truth=(c == "3r16")) for c in P1_CONFIGS}
    n_ent = int(opened["3r16"][1].GetEntries())
    if n_ent != int(job["nevents"]) or any(int(opened[c][1].GetEntries()) != n_ent for c in P1_CONFIGS):
        raise RuntimeError(f"Entry mismatch across P1 configs (expected {job['nevents']}, 3r16={n_ent})")
    ib_n = ["run", "segment", "tier_id", "e_band", "truth_pdg", "truth_is_fiducial", "has_truth_st", "vn_status",
            "n_clusters0", "n_clusters1", "n_clusters2", "n_clusters3", "seg0_n", "seg1_n", "seg2_n", "seg3_n"] \
         + [f"{q}_{c}" for c in P1_CONFIGS for q in ("longTracks", "has_lead", "charge", "n_meas", "n_layers", "n_holes_proxy", "in_st0", "n_s0_sides", "t_pdg", "prop_err", "is_fwd")]
    ub_n = [f"hit_set_{c}" for c in P1_CONFIGS]
    db_n = ["truth_p_gev", "truth_px_gev", "truth_py_gev", "truth_pz_gev", "truth_e_gev", "truth_vx_mm", "truth_vy_mm", "truth_vz_mm"]
    fb_n = ([f"truth_st{k}_{q}" for k in range(4) for q in ("x", "y", "z", "px", "py", "pz")] + ["truth_r_max_s123", "truth_r_max_wall"]
            + list(P1_SCINT) + [f"seg{k}_{q}" for k in range(4) for q in ("x", "y", "z", "tx", "ty", "chi2_ndf")]
            + [f"{q}_{c}" for c in P1_CONFIGS for q in P1_TRK_F])
    fout, ot, ib, ub, lb, db, fb = _open_out_tree(args.out_root, "s229_p1_5way", "S229 P1 5-way + 2 ablation", ib_n, ub_n, db_n, fb_n)
    _, nt_ref, pres_ref, vm_ref = opened["3r16"]
    n_lead, n_lt0, n_tok0 = {c: 0 for c in P1_CONFIGS}, 0, 0
    for i in range(n_ent):
        for c in P1_CONFIGS: opened[c][1].GetEntry(i)
        ev_id = _si(nt_ref, "eventID", pres_ref, i)
        if any(_si(opened[c][1], "eventID", opened[c][2], -1) != ev_id for c in P1_CONFIGS):
            raise RuntimeError(f"eventID mismatch across P1 configs at entry {i}")
        ib["run"][0], lb["event_id"][0], ib["segment"][0], ib["tier_id"][0], ib["e_band"][0] = int(job["run"]), ev_id, int(job["segment"]), int(job["tier_id"]), int(job["e_band"])
        for k in range(4): ib[f"n_clusters{k}"][0] = _si(nt_ref, f"nClusters{k}", pres_ref, -1)
        tr = _read_truth(nt_ref, pres_ref)
        ib["truth_pdg"][0], ib["truth_is_fiducial"][0], ib["has_truth_st"][0] = tr["pdg"], tr["is_fid"], tr["has_st"]
        for k, s in (("truth_p_gev", "p"), ("truth_px_gev", "px"), ("truth_py_gev", "py"), ("truth_pz_gev", "pz"), ("truth_e_gev", "e"), ("truth_vx_mm", "vx"), ("truth_vy_mm", "vy"), ("truth_vz_mm", "vz")): db[k][0] = tr[s]
        for k in range(4):
            for q, v in zip(("x", "y", "z", "px", "py", "pz"), tr["st"][k]): fb[f"truth_st{k}_{q}"][0] = v
        fb["truth_r_max_s123"][0], fb["truth_r_max_wall"][0] = tr["r_max_s123"], tr["r_max_wall"]
        segs = _extract_segments(nt_ref, pres_ref, [(tr["st"][k][0], tr["st"][k][1]) for k in range(4)])
        for k in range(4):
            ib[f"seg{k}_n"][0] = segs[k]["n"]
            for q, s in (("x", "x"), ("y", "y"), ("z", "z"), ("tx", "tx"), ("ty", "ty"), ("chi2_ndf", "c2n")): fb[f"seg{k}_{q}"][0] = segs[k][s]
        y_trig_ref = NAN
        for c in P1_CONFIGS:
            _, ntc, presc, _ = opened[c]
            lt = _si(ntc, "longTracks", presc, 0)
            ib[f"longTracks_{c}"][0], ib[f"prop_err_{c}"][0] = lt, _si(ntc, "Track_PropagationError", presc, 0)
            if c == "3r16" and lt == 0:
                n_lt0 += 1
                if abs(tr["pdg"]) == 13 and math.isfinite(tr["pz"]): n_tok0 += 1
            ld = _lead_track(ntc, presc, is_4st=P1_IS_4ST[c]) if lt > 0 else None
            ib[f"has_lead_{c}"][0] = 1 if ld else 0
            if ld:
                n_lead[c] += 1
                if c == "3r16": y_trig_ref = ld["y_trig"]
                for q in ("charge", "n_meas", "n_layers", "n_holes_proxy", "in_st0", "n_s0_sides", "t_pdg", "is_fwd"): ib[f"{q}_{c}"][0] = ld[q]
                ub[f"hit_set_{c}"][0] = ld["hit_set"]
                for q in P1_TRK_F: fb[f"{q}_{c}"][0] = ld[q]
            else:
                for q in ("charge", "n_layers", "in_st0", "t_pdg"): ib[f"{q}_{c}"][0] = 0
                for q in ("n_meas", "n_holes_proxy", "n_s0_sides", "is_fwd"): ib[f"{q}_{c}"][0] = -1
                ub[f"hit_set_{c}"][0] = 0
                for q in P1_TRK_F: fb[f"{q}_{c}"][0] = NAN
        sc = _read_scint_calo(nt_ref, pres_ref, vm_ref, y_trig_ref)
        ib["vn_status"][0] = sc["vn_status"]
        for k in P1_SCINT: fb[k][0] = sc[k]
        ot.Fill()
    fout.Write("", ROOT.TObject.kOverwrite); fout.Close()
    for f, _, _, _ in opened.values(): f.Close()
    return {
        "status": "ok", "mode": "p1_5way", "config_version": job["config_version"], "job_id": job["job_id"],
        "run": int(job["run"]), "geom": job["geom"], "stratum_id": int(job["stratum_id"]), "is_canary": bool(job["is_canary"]),
        "config_hash": job["config_hash"], "strata_hash": job["strata_hash"], "is_mc": True, "blinding_leaked_data": 0,
        "zero_xaods_on_eos": True, "overlay_matrix": json.loads(args.overlay_matrix_json), "nevents": int(job["nevents"]),
        "n_gen": n_ent, "n_lead_by_cfg": n_lead, "n_nan_logq": 0, "rect_bounds_ok": True,
        "frac_truth_ok_lt0": round(float(n_tok0) / float(n_lt0), 6) if n_lt0 > 0 else 1.0,
        "shard_size_mb": round(Path(args.out_root).stat().st_size / 1048576.0, 4),
        "wall_s": round(float(args.wall_s) + (time.monotonic() - t0), 3), "cpu_s": round(float(args.cpu_s), 3),
    }


def _reduce_p2(args, job, strata, t0):
    f3, nt3, pres3, vm3 = _open_nt(args.phys_3st, need_truth=True)
    n_ent = int(nt3.GetEntries())
    if n_ent != int(job["nevents"]): raise RuntimeError(f"Expected {job['nevents']} entries, got {n_ent}")
    f4 = nt4 = None; pres4 = set()
    if args.phys_4st:
        f4, nt4, pres4, _ = _open_nt(args.phys_4st, need_truth=False)
        if int(nt4.GetEntries()) != n_ent: raise RuntimeError("3ST/4ST entry mismatch")
    ib_n = ["run", "stratum_id", "is_calonu_geom", "is_canary", "segment", "e_band", "pos_mode_id", "truth_pdg", "has_truth_st",
            "longTracks", "has_lead_track", "charge", "n_meas", "n_layers", "n_hits_st0", "in_station0", "lead_trk_truth_pdg", "vn_status",
            "n_clusters0", "n_clusters1", "n_clusters2", "n_clusters3",
            "longTracks_4st", "has_lead_4st", "charge_4st", "n_meas_4st", "n_layers_4st", "in_st0_4st", "n_s0_sides_4st", "truth_pdg_4st"]
    db_n = ["log_q_stratum", "log_q_mfis", "log_q_stratum_slope", "log_q_mfis_slope", "log_q_stratum_asin", "log_q_mfis_asin",
            "truth_e_gev", "truth_px_gev", "truth_py_gev", "truth_pz_gev", "truth_vx_mm", "truth_vy_mm", "truth_vz_mm", "truth_tx", "truth_ty", "truth_sx", "truth_sy"]
    fb_n = ([f"truth_st{k}_{c}" for k in range(4) for c in ("x", "y")] + ["truth_r_max_wall", "truth_r_max_s123"]
            + [d for d, _ in P2_L3_MAP] + list(P2_SCINT) + [d for d, _ in P2_L4_MAP] + [f"seg{k}_{q}" for k in range(4) for q in ("x", "y", "tx", "ty")])
    fout, ot, ib, ub, lb, db, fb = _open_out_tree(args.out_root, "s229_pilot", "S229 P2 MFIS pilot", ib_n, ["hit_set", "hit_set_4st"], db_n, fb_n)
    own_st = next(s for s in strata if int(s["stratum_id"]) == int(job["stratum_id"]))
    is_cn, pm_id = (1 if job["geom"] == "TI12MCCaloNu" else 0), (0 if own_st["pos_mode"] == "rect" else 1)
    n_l3 = n_l4 = n_qvn = n_lt0 = n_tok0 = n_nan_logq = n_bounds_bad = 0
    for i in range(n_ent):
        nt3.GetEntry(i); ev_id = _si(nt3, "eventID", pres3, i)
        if nt4 is not None:
            nt4.GetEntry(i)
            if _si(nt4, "eventID", pres4, -1) != ev_id: raise RuntimeError(f"3ST/4ST eventID mismatch at entry {i}")
        ib["run"][0], lb["event_id"][0], ib["stratum_id"][0] = int(job["run"]), ev_id, int(job["stratum_id"])
        ib["is_calonu_geom"][0], ib["is_canary"][0], ib["segment"][0], ib["e_band"][0], ib["pos_mode_id"][0] = is_cn, int(bool(job["is_canary"])), int(job["segment"]), int(job["e_band"]), pm_id
        lt3 = _si(nt3, "longTracks", pres3, 0); ib["longTracks"][0] = lt3
        for k in range(4): ib[f"n_clusters{k}"][0] = _si(nt3, f"nClusters{k}", pres3, -1)
        tr = _read_truth(nt3, pres3)
        tpx, tpy, tpz, tp, te, tvx, tvy, tvz = tr["px"], tr["py"], tr["pz"], tr["p"], tr["e"], tr["vx"], tr["vy"], tr["vz"]
        if lt3 == 0:
            n_lt0 += 1
            if abs(tr["pdg"]) == 13 and math.isfinite(tpz): n_tok0 += 1
        if own_st["pos_mode"] == "rect":
            if not (math.isfinite(tvx) and math.isfinite(tvy) and own_st["x_min_mm"] - 1e-4 <= tvx <= own_st["x_max_mm"] + 1e-4 and own_st["y_min_mm"] - 1e-4 <= tvy <= own_st["y_max_mm"] + 1e-4): n_bounds_bad += 1
        else:
            r = math.hypot(tvx - own_st["xpos_mm"], tvy - own_st["ypos_mm"]) if (math.isfinite(tvx) and math.isfinite(tvy)) else NAN
            if not (math.isfinite(r) and own_st["r_min_mm"] - 1e-4 <= r <= own_st["r_max_mm"] + 1e-4): n_bounds_bad += 1
        ttx = math.asin(max(-1.0, min(1.0, tpx / tp))) if (math.isfinite(tp) and tp > 0.0) else NAN
        tty = math.asin(max(-1.0, min(1.0, tpy / tp))) if (math.isfinite(tp) and tp > 0.0) else NAN
        tsx = (tpx / tpz) if (math.isfinite(tpx) and math.isfinite(tpz) and tpz > 0.0) else NAN
        tsy = (tpy / tpz) if (math.isfinite(tpy) and math.isfinite(tpz) and tpz > 0.0) else NAN
        tth = math.atan2(math.hypot(tpx, tpy), tpz) if (math.isfinite(tpz) and tpz > 0.0) else NAN
        ib["truth_pdg"][0], ib["has_truth_st"][0] = tr["pdg"], tr["has_st"]
        for k, v in (("truth_e_gev", te), ("truth_px_gev", tpx), ("truth_py_gev", tpy), ("truth_pz_gev", tpz), ("truth_vx_mm", tvx), ("truth_vy_mm", tvy), ("truth_vz_mm", tvz), ("truth_tx", ttx), ("truth_ty", tty), ("truth_sx", tsx), ("truth_sy", tsy)): db[k][0] = v
        for k in range(4): fb[f"truth_st{k}_x"][0], fb[f"truth_st{k}_y"][0] = tr["st"][k][0], tr["st"][k][1]
        fb["truth_r_max_wall"][0], fb["truth_r_max_s123"][0] = tr["r_max_wall"], tr["r_max_s123"]
        lqs_a = lqm_a = lqs_s = lqm_s = NAN
        if all(math.isfinite(x) for x in (tvx, tvy, ttx, tty, tth, te)):
            qs = _eval_density(own_st, tvx, tvy, ttx, tty, tth, te, is_own=True)
            own_eb = int(own_st["e_band"])
            e_hi = math.nextafter(float(own_st["max_e_gev"]), 0.0) if own_eb == 0 else float(own_st["max_e_gev"])
            e_m = min(max(te, float(own_st["min_e_gev"])), e_hi)
            qm = (sum(float(s["alpha"]) * (qs if s is own_st else _eval_density(s, tvx, tvy, ttx, tty, tth, e_m, is_own=False))
                      for s in strata if int(s["e_band"]) == own_eb) if qs > 0.0 else 0.0)
            cos_th, cos_tx, cos_ty = math.cos(tth), math.cos(ttx), math.cos(tty)
            if qs > 0.0 and qm > 0.0 and cos_th > 0.0 and cos_tx > 0.0 and cos_ty > 0.0:
                log_jac = 4.0 * math.log(cos_th) - math.log(cos_tx) - math.log(cos_ty)
                lqs_a, lqm_a = math.log(qs), math.log(qm); lqs_s, lqm_s = lqs_a + log_jac, lqm_a + log_jac
        if not all(math.isfinite(x) for x in (lqs_a, lqm_a, lqs_s, lqm_s)): n_nan_logq += 1
        db["log_q_stratum_asin"][0], db["log_q_mfis_asin"][0], db["log_q_stratum_slope"][0], db["log_q_mfis_slope"][0], db["log_q_stratum"][0], db["log_q_mfis"][0] = lqs_a, lqm_a, lqs_s, lqm_s, lqs_s, lqm_s
        segs = _extract_segments(nt3, pres3, [(tr["st"][k][0], tr["st"][k][1]) for k in range(4)])
        for k in range(4):
            for q in ("x", "y", "tx", "ty"): fb[f"seg{k}_{q}"][0] = segs[k][q]
        l3 = _lead_track(nt3, pres3, is_4st=False) if lt3 > 0 else None
        ib["has_lead_track"][0] = 1 if l3 else 0
        if l3:
            n_l3 += 1; y_trig = l3["y_trig"]
            ib["charge"][0], ib["n_meas"][0], ib["n_layers"][0], ib["n_hits_st0"][0], ib["in_station0"][0], ib["lead_trk_truth_pdg"][0], ub["hit_set"][0] = l3["charge"], l3["n_meas"], l3["n_layers"], l3["n_s0_sides"], l3["in_st0"], l3["t_pdg"], l3["hit_set"]
            for d, s in P2_L3_MAP: fb[d][0] = l3[s]
        else:
            y_trig = NAN; ib["charge"][0] = ib["n_layers"][0] = ib["in_station0"][0] = ib["lead_trk_truth_pdg"][0] = ub["hit_set"][0] = 0; ib["n_meas"][0] = ib["n_hits_st0"][0] = -1
            for d, _ in P2_L3_MAP: fb[d][0] = NAN
        sc = _read_scint_calo(nt3, pres3, vm3, y_trig); ib["vn_status"][0] = sc["vn_status"]
        for k in P2_SCINT: fb[k][0] = sc[k]
        if l3 and sc["v20_q"] > 40 and sc["v21_q"] > 40 and sc["tim_q_match"] > 20 and sc["ps0_q"] > 2.5 and sc["ps1_q"] > 2.5 and sc["q0_raw"] < 30 and sc["q1_raw"] < 30: n_qvn += 1
        lt4 = _si(nt4, "longTracks", pres4, 0) if nt4 is not None else 0; ib["longTracks_4st"][0] = lt4
        l4 = _lead_track(nt4, pres4, is_4st=True) if (nt4 is not None and lt4 > 0) else None
        ib["has_lead_4st"][0] = 1 if l4 else 0
        if l4:
            n_l4 += 1
            ib["charge_4st"][0], ib["n_meas_4st"][0], ib["n_layers_4st"][0], ib["in_st0_4st"][0], ib["n_s0_sides_4st"][0], ib["truth_pdg_4st"][0], ub["hit_set_4st"][0] = l4["charge"], l4["n_meas"], l4["n_layers"], l4["in_st0"], l4["n_s0_sides"], l4["t_pdg"], l4["hit_set"]
            for d, s in P2_L4_MAP: fb[d][0] = l4[s]
        else:
            ib["charge_4st"][0] = ib["n_layers_4st"][0] = ib["in_st0_4st"][0] = ib["truth_pdg_4st"][0] = ub["hit_set_4st"][0] = 0; ib["n_meas_4st"][0] = ib["n_s0_sides_4st"][0] = -1
            for d, _ in P2_L4_MAP: fb[d][0] = NAN
        ot.Fill()
    fout.Write("", ROOT.TObject.kOverwrite); fout.Close(); f3.Close()
    if f4 is not None: f4.Close()
    if n_bounds_bad > 0: raise RuntimeError(f"rect_bounds_ok FAILED: {n_bounds_bad}/{n_ent} outside spatial bounds")
    if n_nan_logq > 0: raise RuntimeError(f"n_nan_logq FAILED: {n_nan_logq}/{n_ent} non-finite log_q")
    return {
        "status": "ok", "mode": "p2_mfis", "config_version": job["config_version"], "job_id": job["job_id"],
        "run": int(job["run"]), "geom": job["geom"], "stratum_id": int(job["stratum_id"]), "is_canary": bool(job["is_canary"]),
        "config_hash": job["config_hash"], "strata_hash": job["strata_hash"], "is_mc": True, "blinding_leaked_data": 0,
        "zero_xaods_on_eos": True, "overlay_used": args.overlay_used, "do_4st": bool(args.phys_4st),
        "ang_coord_basis": "both_slope_and_arcsin", "log_q_mfis_alias_basis": "slope", "nevents": int(job["nevents"]),
        "n_gen": n_ent, "n_lead_3st": n_l3, "n_lead_4st": n_l4, "n_quiet_vn_raw30": n_qvn,
        "n_nan_logq": n_nan_logq, "n_bounds_bad": n_bounds_bad, "rect_bounds_ok": (n_bounds_bad == 0),
        "frac_truth_ok_lt0": round(float(n_tok0) / float(n_lt0), 6) if n_lt0 > 0 else 1.0,
        "shard_size_mb": round(Path(args.out_root).stat().st_size / 1048576.0, 4),
        "wall_s": round(float(args.wall_s) + (time.monotonic() - t0), 3), "cpu_s": round(float(args.cpu_s), 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["p1_5way", "p2_mfis"])
    ap.add_argument("--job-json", required=True); ap.add_argument("--strata-json", required=True)
    ap.add_argument("--phys-dir", default=""); ap.add_argument("--phys-3st", default=""); ap.add_argument("--phys-4st", default="")
    ap.add_argument("--out-root", required=True); ap.add_argument("--out-json", required=True)
    ap.add_argument("--wall-s", type=float, default=0.0); ap.add_argument("--cpu-s", type=float, default=0.0)
    ap.add_argument("--overlay-used", default="none"); ap.add_argument("--overlay-matrix-json", default="{}")
    args = ap.parse_args(); t0 = time.monotonic()
    job = json.loads(Path(args.job_json).read_text(encoding="utf-8"))
    strata = json.loads(Path(args.strata_json).read_text(encoding="utf-8"))
    if int(job["run"]) not in ALLOWED_RUNS or job.get("is_mc") is not True: raise RuntimeError("BLINDING VIOLATION in reducer")
    summary = _reduce_p1(args, job, t0) if args.mode == "p1_5way" else _reduce_p2(args, job, strata, t0)
    tmp = Path(args.out_json).with_suffix(".json.tmp"); tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, args.out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


# ---------------------------------------------------------------------------
# 5. Bundle, Shared Worker Snippets & HTCondor Submit Writer
# ---------------------------------------------------------------------------

def _write_atomic(path: Path, text: str, *, mode: int | None = None) -> None:
    tmp = path.with_name(f".tmp_{path.name}_{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    if mode is not None:
        tmp.chmod(mode)
    os.replace(tmp, path)


def write_bundle(
    stage_dir: Path, mode: str, jobs: list[dict[str, Any]], strata: list[dict[str, Any]], strata_hash: str,
) -> Path:
    bsrc = stage_dir / f".bundle_src_{os.getpid()}"
    shutil.rmtree(bsrc, ignore_errors=True); bsrc.mkdir(parents=True, exist_ok=True)
    m_txt, s_txt = json.dumps(jobs, indent=2) + "\n", json.dumps(strata, indent=2) + "\n"
    (bsrc / "jobs_manifest.json").write_text(m_txt, encoding="utf-8")
    (bsrc / "strata.json").write_text(s_txt, encoding="utf-8")
    rpath = bsrc / "reduce_s229_shard.py"; rpath.write_text(REDUCER_SCRIPT_SRC, encoding="utf-8"); rpath.chmod(0o755)
    gpath = bsrc / "run_rect_gun.py"
    if mode == "p2_mfis":
        gpath.write_text(RUN_RECT_GUN_SRC, encoding="utf-8"); gpath.chmod(0o755)
    _write_atomic(stage_dir / "jobs_manifest.json", m_txt)
    _write_atomic(stage_dir / "strata.json", json.dumps({"config_version": CONFIG_VERSION, "mode": mode, "strata_hash": strata_hash, "strata": strata}, indent=2) + "\n")
    bpath, tmp_b = stage_dir / "bundle.tar.gz", stage_dir / f".tmp_bundle_{os.getpid()}.tar.gz"
    with tarfile.open(tmp_b, "w:gz") as tar:
        for fn in ("jobs_manifest.json", "strata.json", "reduce_s229_shard.py"):
            tar.add(bsrc / fn, arcname=fn)
        if mode == "p2_mfis":
            tar.add(gpath, arcname="run_rect_gun.py")
    os.replace(tmp_b, bpath); shutil.rmtree(bsrc, ignore_errors=True)
    return bpath


def _worker_header(mode: str, env_keys: tuple[str, ...], extra_py: str = "") -> str:
    allowed_csv = ",".join(str(r) for r in sorted(ALLOWED_RUNS))
    return f"""#!/usr/bin/env bash
set -euo pipefail
JOB_ID="$1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CCACHE_DISABLE=1 XrdSecPROTOCOL=krb5,unix XRD_PARALLELEVTLOOP=1 XRD_SUBSTREAMSPERCHANNEL=1 XRD_STREAMTIMEOUT=600
unset XRD_READAHEAD
SCRATCH=$(mktemp -d "${{_CONDOR_SCRATCH_DIR:-/tmp}}/s229_{mode}_${{JOB_ID}}.XXXXXX")
trap 'cd / 2>/dev/null || true; rm -rf "$SCRATCH"' EXIT
tar -xzf bundle.tar.gz -C "$SCRATCH" && cd "$SCRATCH"
python3 - "$SCRATCH/jobs_manifest.json" "$JOB_ID" "$SCRATCH/job.json" "$SCRATCH/job.env" <<'PY'
import json, shlex, sys
from pathlib import Path
j = {{x["job_id"]: x for x in json.loads(Path(sys.argv[1]).read_text())}}[sys.argv[2]]
forbidden = {FORBIDDEN_DATA_TOKENS!r}
assert j.get("is_mc") is True and int(j["run"]) in {{{allowed_csv}}} and j.get("mode") == {mode!r}
for k, v in j.items():
    if isinstance(v, str): assert not any(tok in v.lower() for tok in forbidden), f"BLINDING: {{k}}={{v}}"
Path(sys.argv[3]).write_text(json.dumps(j, indent=2) + "\\n")
lines = [f"{{k.upper()}}={{shlex.quote(str(j[k]))}}" for k in {env_keys!r}]
{extra_py}
Path(sys.argv[4]).write_text("\\n".join(lines) + "\\n")
PY
source "$SCRATCH/job.env"
T0=$(python3 -c 'import time; print(f"{{time.monotonic():.6f}}")')"""


def _overlay_verify_py_snippet(mode_tag: str) -> str:
    return f"""python3 - "{TIER3_CALYPSO_RUN}" "$OV_RUN" "$OV_KIND" <<'PY'
import os, sys, ParticleGun
from pathlib import Path
tpy = os.path.realpath(str(Path(sys.argv[1]) / "python")).rstrip("/")
ov_run, ov_kind = sys.argv[2].rstrip("/"), sys.argv[3]
assert os.path.realpath(ParticleGun.__file__).startswith(tpy + "/"), f"[{mode_tag}] Bad ParticleGun: {{ParticleGun.__file__}}"
ldp = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p]
pyp = [p for p in os.environ.get("PYTHONPATH", "").split(":") if p]
dtp = [p for p in os.environ.get("DATAPATH", "").split(":") if p]
cbp = [p for p in os.environ.get("CALIBPATH", "").split(":") if p]
for p in ldp + pyp:
    assert "LCG_109" not in p and "base_9efc808c" not in p, f"[{mode_tag}] Env C contamination: {{p!r}}"
if ov_kind in ("s15", "s16"):
    ov_lib, ov_py, ov_data = (os.path.realpath(str(Path(ov_run) / s)).rstrip("/") for s in ("lib", "python", "data"))
    other = "exp_stage16_kf_merge_fix" if ov_kind == "s15" else "exp_stage15_fasernu04_material"
    assert all(other not in p for p in ldp + pyp), f"[{mode_tag}] Cross-overlay leak ({{other}})"
    libs = ["libFaserActsGeometry.so", "libFaserActsGeometryLib.so", "libFaserActsKalmanFilter.so", "libNtupleDumper.so"] + (["libTrkAlgorithms.so"] if ov_kind == "s16" else [])
    for lib in libs:
        first = next((os.path.realpath(str(Path(d) / lib)) for d in ldp if (Path(d) / lib).is_file()), "")
        assert first.startswith(ov_lib + "/"), f"[{mode_tag}] Overlay .so precedence failed for {{lib}}: {{first!r}}"
    for mod in ("FaserActsGeometry/ActsGeometryConfig.py", "FaserActsGeometry/RotatedMaterialMap.py", "FaserActsKalmanFilter/CKF2Config.py"):
        if (Path(ov_run) / "python" / mod).is_file():
            assert next((os.path.realpath(str(Path(d) / mod)) for d in pyp if (Path(d) / mod).is_file()), "").startswith(ov_py + "/"), f"[{mode_tag}] PYTHONPATH failed: {{mod}}"
    for dat in ("FaserActsGeometry/material-maps-fasernu04-complete.json.gz", "FaserActsGeometry/material-maps-fasernu04-complete-rotated-rowmajor.json.gz"):
        assert next((os.path.realpath(str(Path(d) / dat)) for d in dtp if (Path(d) / dat).is_file()), "").startswith(ov_data + "/"), f"[{mode_tag}] DATAPATH failed: {{dat}}"
        assert next((os.path.realpath(str(Path(d) / dat)) for d in cbp if (Path(d) / dat).is_file()), "").startswith(ov_data + "/"), f"[{mode_tag}] CALIBPATH failed: {{dat}}"
PY"""


def _worker_env_a_footer(eos_tmp_root: Path, reduce_cmd: str, cleanup_cmd: str) -> str:
    url = to_xrootd_url(str(eos_tmp_root)).rstrip("/")
    return f"""
T1=$(python3 -c 'import time; print(f"{{time.monotonic():.6f}}")')
WALL_C=$(python3 -c 'import sys; print(f"{{float(sys.argv[2]) - float(sys.argv[1]):.3f}}")' "$T0" "$T1")
times > "$SCRATCH/cpu_times.txt"
CPU_C=$(python3 - "$SCRATCH/cpu_times.txt" <<'PY'
import re, sys
s = open(sys.argv[1]).read()
pat = r"(\\d+)m([\\d.]+)s"
tot = sum(int(a) * 60.0 + float(b) for a, b in re.findall(pat, s))
print("%.3f" % tot)
PY
)
(
    set -euo pipefail
    {ENV_UNSET_BLOCK}
    set --; set +eu; source "{LCG_CPU_VIEW_SETUP}"; set -eu
    OUT_ROOT="$SCRATCH/shard_${{JOB_ID}}.root"; OUT_JSON="$SCRATCH/${{JOB_ID}}_summary.json"
    {reduce_cmd}
    {cleanup_cmd}
    if find "$SCRATCH" \\( -name "*-HITS.root" -o -name "*-RDO.root" -o -name "*-xAOD.root" -o -name "phys_*.root" \\) | grep -q .; then
        echo "ERROR: Intermediate HITS/RDO/xAOD/PHYS file remained on scratch!" >&2; exit 28
    fi
    xrdcp --retry 3 --silent --force --posc "$OUT_ROOT" "{url}/shards/shard_${{JOB_ID}}.root"
    xrdcp --retry 3 --silent --force --posc "$OUT_JSON" "{url}/summaries/${{JOB_ID}}_summary.json"
)
"""


def render_p1_runner(eos_tmp_root: Path) -> str:
    hdr = _worker_header("p1_5way", ("short_tag", "run", "segment", "geom", "nevents", "xpos_mm",
                                     "ypos_mm", "zpos_mm", "r_min_mm", "r_max_mm", "sigma_theta_rad", "min_e_gev", "max_e_gev"))
    ov_mat = json.dumps({"s15": STAGE15_OVERLAY_RUN, "s16": STAGE16_OVERLAY_RUN})
    body = f"""
SUB_DIR="$SCRATCH/work"; PHYS_DIR="$SCRATCH/phys"; mkdir -p "$SUB_DIR" "$PHYS_DIR"
run_env_c_step() {{
    local STEP="$1" OV_KIND="$2" OV_RUN="$3"
    local SDIR="$SUB_DIR/$STEP" EDIR="$SCRATCH/env_$STEP"
    mkdir -p "$SDIR/tmp" "$EDIR"
    (
        set -euo pipefail; export TMPDIR="$SDIR/tmp"
        {ENV_UNSET_BLOCK}
        set --; set +eu; export ATLAS_LOCAL_ROOT_BASE=/cvmfs/atlas.cern.ch/repo/ATLASLocalRootBase
        cd "$EDIR"; ENV_RC=0
        source "${{ATLAS_LOCAL_ROOT_BASE}}/user/atlasLocalSetup.sh" --quiet > "$SDIR/env.log" 2>&1 || ENV_RC=$?
        [[ $ENV_RC -eq 0 ]] && {{ source "${{AtlasSetup}}/scripts/asetup.sh" --input="{ASETUP_FASER}" Athena,24.0.41 >> "$SDIR/env.log" 2>&1 || ENV_RC=$?; }}
        [[ $ENV_RC -eq 0 ]] && {{ source "{TIER3_CALYPSO_RUN}/setup.sh" >> "$SDIR/env.log" 2>&1 || ENV_RC=$?; }}
        if [[ $ENV_RC -eq 0 && "$OV_KIND" != "base" ]]; then
            unset WorkDir_SET_UP WorkDir_EXTONLY_SET_UP WorkDir_RELONLY_SET_UP || true
            source "$OV_RUN/setup.sh" >> "$SDIR/env.log" 2>&1 || ENV_RC=$?
        fi
        set -eu
        if [[ $ENV_RC -ne 0 ]]; then tail -n 40 "$SDIR/env.log" >&2 || true; exit "$ENV_RC"; fi
        {_overlay_verify_py_snippet("p1_5way")}
        cd "$SDIR"
        run_nt() {{ local X="$1" OUT="$2" LOG="$3"; shift 3; rm -f "$SDIR"/PoolFileCatalog.xml*
            "$OV_RUN/bin/faser_ntuple_maker.py" "$X" --isMC --geom "$GEOM" --NoTrackFilt --outfile "$OUT" "$@" > "$LOG" 2>&1 || {{ tail -n 40 "$LOG" >&2; exit 19; }}; [[ -s "$OUT" ]]; }}
        if [[ "$STEP" == "sim_digi" ]]; then
            "{TIER3_CALYPSO_RUN}/bin/faser_particlegun.py" --geom "$GEOM" --run "$RUN" --segment "$SEGMENT" \\
                --file_length "$NEVENTS" --pid -13 13 --xpos "$XPOS_MM" --ypos "$YPOS_MM" --zpos "$ZPOS_MM" \\
                --radius "$R_MIN_MM" "$R_MAX_MM" --angle "$SIGMA_THETA_RAD" --sampler log --minE "$MIN_E_GEV" --maxE "$MAX_E_GEV" --short "$SHORT_TAG" > "$SDIR/sim.log" 2>&1 || {{ tail -n 40 "$SDIR/sim.log" >&2; exit 16; }}
            HITS=$(ls "$SDIR"/*-HITS.root | head -n 1); [[ -s "$HITS" ]]; rm -f "$SDIR"/PoolFileCatalog.xml*
            "{TIER3_CALYPSO_RUN}/bin/faser_digi.py" "$HITS" --geom "$GEOM" > "$SDIR/digi.log" 2>&1 || {{ tail -n 40 "$SDIR/digi.log" >&2; exit 17; }}
            rm -f "$HITS" "$SDIR"/PoolFileCatalog.xml*; RDO=$(ls "$SDIR"/*-RDO.root | head -n 1); [[ -s "$RDO" ]]; mv "$RDO" "$SUB_DIR/shared-RDO.root"
        elif [[ "$STEP" == "r1_unrot_s15" ]]; then
            rm -f "$SDIR"/PoolFileCatalog.xml*
            "$OV_RUN/bin/faser_reco.py" "$SUB_DIR/shared-RDO.root" --isMC --geom "$GEOM" --no-geometryRotation --materialMap UnrotatedInput > "$SDIR/reco.log" 2>&1 || {{ tail -n 40 "$SDIR/reco.log" >&2; exit 18; }}
            grep -Fq "GeometryRotation is: false" "$SDIR/reco.log" && grep -Fq "material-maps-fasernu04-complete.json" "$SDIR/reco.log" || {{ tail -n 40 "$SDIR/reco.log" >&2; exit 18; }}
            XAOD=$(ls "$SDIR"/*-xAOD.root | head -n 1); [[ -s "$XAOD" ]]
            run_nt "$XAOD" "$PHYS_DIR/phys_3u15.root" "$SDIR/nt3.log" --no-geometryRotation --materialMap UnrotatedInput --CKFTrackType backward
            run_nt "$XAOD" "$PHYS_DIR/phys_4u15.root" "$SDIR/nt4.log" --no-geometryRotation --materialMap UnrotatedInput --CKFTrackType backward --useIFT
            rm -f "$XAOD" "$SDIR"/PoolFileCatalog.xml*
        elif [[ "$STEP" == "r2_rot_s15" ]]; then
            rm -f "$SDIR"/PoolFileCatalog.xml*
            "$OV_RUN/bin/faser_reco.py" "$SUB_DIR/shared-RDO.root" --isMC --geom "$GEOM" --geometryRotation --materialMap RotatedInput > "$SDIR/reco.log" 2>&1 || {{ tail -n 40 "$SDIR/reco.log" >&2; exit 21; }}
            grep -Fq "GeometryRotation is: true" "$SDIR/reco.log" && grep -Fq "material-maps-fasernu04-complete-rotated-rowmajor.json" "$SDIR/reco.log" || {{ tail -n 40 "$SDIR/reco.log" >&2; exit 21; }}
            XAOD=$(ls "$SDIR"/*-xAOD.root | head -n 1); [[ -s "$XAOD" ]]
            run_nt "$XAOD" "$PHYS_DIR/phys_3r15.root" "$SDIR/nt3.log" --geometryRotation --materialMap RotatedInput --CKFTrackType backward
            run_nt "$XAOD" "$PHYS_DIR/phys_4r15.root" "$SDIR/nt4.log" --geometryRotation --materialMap RotatedInput --CKFTrackType backward --useIFT
            rm -f "$XAOD" "$SDIR"/PoolFileCatalog.xml*
        elif [[ "$STEP" == "r3_rot_s16" ]]; then
            rm -f "$SDIR"/PoolFileCatalog.xml*
            "$OV_RUN/bin/faser_reco.py" "$SUB_DIR/shared-RDO.root" --isMC --geom "$GEOM" --geometryRotation --materialMap RotatedInput > "$SDIR/reco.log" 2>&1 || {{ tail -n 40 "$SDIR/reco.log" >&2; exit 24; }}
            grep -Fq "GeometryRotation is: true" "$SDIR/reco.log" && grep -Fq "material-maps-fasernu04-complete-rotated-rowmajor.json" "$SDIR/reco.log" || {{ tail -n 40 "$SDIR/reco.log" >&2; exit 24; }}
            rm -f "$SUB_DIR/shared-RDO.root"; XAOD=$(ls "$SDIR"/*-xAOD.root | head -n 1); [[ -s "$XAOD" ]]
            run_nt "$XAOD" "$PHYS_DIR/phys_3r16.root" "$SDIR/nt3.log" --geometryRotation --materialMap RotatedInput --CKFTrackType backward
            run_nt "$XAOD" "$PHYS_DIR/phys_4r16b.root" "$SDIR/nt4b.log" --geometryRotation --materialMap RotatedInput --CKFTrackType backward --useIFT
            run_nt "$XAOD" "$PHYS_DIR/phys_4r16.root" "$SDIR/nt4m.log" --geometryRotation --materialMap RotatedInput --CKFTrackType merge --useIFT
            grep -Fq "MergeTracksAlg::finalize()" "$SDIR/nt4m.log" || {{ tail -n 40 "$SDIR/nt4m.log" >&2; exit 27; }}
            rm -f "$XAOD" "$SDIR"/PoolFileCatalog.xml*
        fi
    )
    rm -rf "$SDIR" "$EDIR"
}}
run_env_c_step sim_digi base "{TIER3_CALYPSO_RUN}"
run_env_c_step r1_unrot_s15 s15 "{STAGE15_OVERLAY_RUN}"
run_env_c_step r2_rot_s15 s15 "{STAGE15_OVERLAY_RUN}"
run_env_c_step r3_rot_s16 s16 "{STAGE16_OVERLAY_RUN}" """
    red = (f'python3 "$SCRATCH/reduce_s229_shard.py" --mode p1_5way --job-json "$SCRATCH/job.json" '
           f'--strata-json "$SCRATCH/strata.json" --phys-dir "$PHYS_DIR" --out-root "$OUT_ROOT" '
           f'--out-json "$OUT_JSON" --wall-s "$WALL_C" --cpu-s "$CPU_C" --overlay-matrix-json \'{ov_mat}\'')
    return hdr + body + _worker_env_a_footer(eos_tmp_root, red, 'rm -rf "$PHYS_DIR" "$SUB_DIR"')


def render_p2_runner(eos_tmp_root: Path) -> str:
    hdr = _worker_header(
        "p2_mfis",
        ("short_tag", "run", "segment", "geom", "nevents", "pos_mode", "ang_mode", "x_min_mm", "x_max_mm",
         "y_min_mm", "y_max_mm", "xpos_mm", "ypos_mm", "zpos_mm", "r_min_mm", "r_max_mm",
         "tx0_rad", "ty0_rad", "half_tx_rad", "half_ty_rad", "sigma_theta_rad", "min_e_gev", "max_e_gev"),
        'lines += [f"USE_S16={int(bool(j[\'use_s16\']))}", f"DO_4ST={int(bool(j[\'do_4st\']))}"]',
    )
    body = f"""
SUB_DIR="$SCRATCH/work"; ENV_DIR="$SCRATCH/env"; mkdir -p "$SUB_DIR/tmp" "$ENV_DIR"
(
    set -euo pipefail; export TMPDIR="$SUB_DIR/tmp"
    {ENV_UNSET_BLOCK}
    set --; set +eu; export ATLAS_LOCAL_ROOT_BASE=/cvmfs/atlas.cern.ch/repo/ATLASLocalRootBase
    cd "$ENV_DIR"; ENV_RC=0
    source "${{ATLAS_LOCAL_ROOT_BASE}}/user/atlasLocalSetup.sh" --quiet > "$SUB_DIR/env.log" 2>&1 || ENV_RC=$?
    [[ $ENV_RC -eq 0 ]] && {{ source "${{AtlasSetup}}/scripts/asetup.sh" --input="{ASETUP_FASER}" Athena,24.0.41 >> "$SUB_DIR/env.log" 2>&1 || ENV_RC=$?; }}
    [[ $ENV_RC -eq 0 ]] && {{ source "{TIER3_CALYPSO_RUN}/setup.sh" >> "$SUB_DIR/env.log" 2>&1 || ENV_RC=$?; }}
    OV_KIND="base"; OV_RUN="{TIER3_CALYPSO_RUN}"; RECO_BIN="{TIER3_CALYPSO_RUN}/bin"; MAT_ARGS=()
    if [[ "$USE_S16" == "1" ]]; then
        unset WorkDir_SET_UP WorkDir_EXTONLY_SET_UP WorkDir_RELONLY_SET_UP || true
        [[ $ENV_RC -eq 0 ]] && {{ source "{STAGE16_OVERLAY_RUN}/setup.sh" >> "$SUB_DIR/env.log" 2>&1 || ENV_RC=$?; }}
        OV_KIND="s16"; OV_RUN="{STAGE16_OVERLAY_RUN}"; RECO_BIN="{STAGE16_OVERLAY_RUN}/bin"; MAT_ARGS=(--materialMap RotatedInput)
        echo "{STAGE16_OVERLAY_RUN}" > "$SCRATCH/overlay.txt"
    else
        echo "tier3_3st_only" > "$SCRATCH/overlay.txt"
    fi
    set -eu
    if [[ $ENV_RC -ne 0 ]]; then tail -n 40 "$SUB_DIR/env.log" >&2 || true; exit "$ENV_RC"; fi
    {_overlay_verify_py_snippet("p2_mfis")}
    cd "$SUB_DIR"
    GUN_ARGS=(--geom "$GEOM" --run "$RUN" --segment "$SEGMENT" --file_length "$NEVENTS" --short "$SHORT_TAG"
              --pos_mode "$POS_MODE" --zpos "$ZPOS_MM" --ang_mode "$ANG_MODE" --minE "$MIN_E_GEV" --maxE "$MAX_E_GEV")
    if [[ "$POS_MODE" == "rect" ]]; then GUN_ARGS+=(--xrange "$X_MIN_MM" "$X_MAX_MM" --yrange "$Y_MIN_MM" "$Y_MAX_MM")
    else GUN_ARGS+=(--xpos "$XPOS_MM" --ypos "$YPOS_MM" --radius "$R_MIN_MM" "$R_MAX_MM"); fi
    if [[ "$ANG_MODE" == "box" ]]; then
        python3 - "$SUB_DIR/ang_unit_box.root" <<'PY'
import sys, ROOT
f = ROOT.TFile.Open(sys.argv[1], "RECREATE")
h = ROOT.TH2D("h2_unit_box", "unit box", 1, -1.0, 1.0, 1, -1.0, 1.0)
h.SetBinContent(1, 1, 1.0); h.SetEntries(1); h.Write(); f.Close()
PY
        GUN_ARGS+=(--ang_distr "$SUB_DIR/ang_unit_box.root:h2_unit_box:${{HALF_TX_RAD}}:${{HALF_TY_RAD}}:${{TX0_RAD}}:${{TY0_RAD}}")
    else GUN_ARGS+=(--angle "$SIGMA_THETA_RAD"); fi
    python3 "$SCRATCH/run_rect_gun.py" "${{GUN_ARGS[@]}}" > "$SUB_DIR/sim.log" 2>&1 || {{ tail -n 40 "$SUB_DIR/sim.log" >&2; exit 16; }}
    HITS=$(ls "$SUB_DIR"/*-HITS.root | head -n 1); [[ -s "$HITS" ]]; rm -f "$SUB_DIR"/PoolFileCatalog.xml*
    "{TIER3_CALYPSO_RUN}/bin/faser_digi.py" "$HITS" --geom "$GEOM" > "$SUB_DIR/digi.log" 2>&1 || {{ tail -n 40 "$SUB_DIR/digi.log" >&2; exit 17; }}
    rm -f "$HITS" "$SUB_DIR"/PoolFileCatalog.xml*; RDO=$(ls "$SUB_DIR"/*-RDO.root | head -n 1); [[ -s "$RDO" ]]
    "$RECO_BIN/faser_reco.py" "$RDO" --isMC --geom "$GEOM" --geometryRotation ${{MAT_ARGS[@]+"${{MAT_ARGS[@]}}"}} > "$SUB_DIR/reco.log" 2>&1 || {{ tail -n 40 "$SUB_DIR/reco.log" >&2; exit 18; }}
    grep -Fq "GeometryRotation is: true" "$SUB_DIR/reco.log" || {{ tail -n 40 "$SUB_DIR/reco.log" >&2; exit 18; }}
    if [[ "$USE_S16" == "1" && "$GEOM" == "TI12MC04" ]]; then grep -Fq "material-maps-fasernu04-complete-rotated-rowmajor.json" "$SUB_DIR/reco.log" || {{ tail -n 40 "$SUB_DIR/reco.log" >&2; exit 18; }}; fi
    rm -f "$RDO" "$SUB_DIR"/PoolFileCatalog.xml*; XAOD=$(ls "$SUB_DIR"/*-xAOD.root | head -n 1); [[ -s "$XAOD" ]]
    "$RECO_BIN/faser_ntuple_maker.py" "$XAOD" --isMC --geom "$GEOM" --geometryRotation ${{MAT_ARGS[@]+"${{MAT_ARGS[@]}}"}} \\
        --CKFTrackType backward --NoTrackFilt --outfile "$SUB_DIR/phys_3st.root" > "$SUB_DIR/nt3.log" 2>&1 || {{ tail -n 40 "$SUB_DIR/nt3.log" >&2; exit 19; }}
    [[ -s "$SUB_DIR/phys_3st.root" ]]
    if [[ "$DO_4ST" == "1" ]]; then
        rm -f "$SUB_DIR"/PoolFileCatalog.xml*
        "$RECO_BIN/faser_ntuple_maker.py" "$XAOD" --isMC --geom "$GEOM" --geometryRotation ${{MAT_ARGS[@]+"${{MAT_ARGS[@]}}"}} \\
            --CKFTrackType merge --useIFT --NoTrackFilt --outfile "$SUB_DIR/phys_4st.root" > "$SUB_DIR/nt4.log" 2>&1 || {{ tail -n 40 "$SUB_DIR/nt4.log" >&2; exit 20; }}
        grep -Fq "MergeTracksAlg::finalize()" "$SUB_DIR/nt4.log" || {{ tail -n 40 "$SUB_DIR/nt4.log" >&2; exit 20; }}
        [[ -s "$SUB_DIR/phys_4st.root" ]]
    fi
    rm -f "$XAOD" "$SUB_DIR"/PoolFileCatalog.xml* "$SUB_DIR/ang_unit_box.root"; rm -rf "$SUB_DIR/tmp" "$ENV_DIR"
)
OVERLAY_USED=$(cat "$SCRATCH/overlay.txt" 2>/dev/null || echo "none")"""
    red = ('EXTRA_4ST=(); [[ "$DO_4ST" == "1" ]] && EXTRA_4ST=(--phys-4st "$SUB_DIR/phys_4st.root")\n'
           '    python3 "$SCRATCH/reduce_s229_shard.py" --mode p2_mfis --job-json "$SCRATCH/job.json" '
           '--strata-json "$SCRATCH/strata.json" --phys-3st "$SUB_DIR/phys_3st.root" ${EXTRA_4ST[@]+"${EXTRA_4ST[@]}"} '
           '--out-root "$OUT_ROOT" --out-json "$OUT_JSON" --wall-s "$WALL_C" --cpu-s "$CPU_C" --overlay-used "$OVERLAY_USED"')
    return hdr + body + _worker_env_a_footer(eos_tmp_root, red, 'rm -f "$SUB_DIR/phys_3st.root" "$SUB_DIR/phys_4st.root"')


def write_condor_submit(
    stage_dir: Path, runner_name: str, pending: list[dict[str, Any]], *,
    slice_tag: str, memory_mb: int, disk_kb: int, flavour: str,
) -> Path:
    logs_dir = stage_dir / "logs"; logs_dir.mkdir(parents=True, exist_ok=True)
    args_file, sub_path = stage_dir / f"jobs_{slice_tag}.args", stage_dir / f"condor_{slice_tag}.sub"
    _write_atomic(args_file, "\n".join(str(j["job_id"]) for j in pending) + ("\n" if pending else ""))
    _write_atomic(sub_path, (
        f"universe = vanilla\ninitialdir = {stage_dir}\nexecutable = /bin/bash\ntransfer_executable = False\n"
        f"arguments = {runner_name} $(job_id)\nshould_transfer_files = YES\nwhen_to_transfer_output = ON_EXIT\n"
        f"transfer_input_files = {stage_dir / runner_name},{stage_dir / 'bundle.tar.gz'}\ntransfer_output_files = \"\"\n"
        f"MY.SendCredential = True\nrequirements = (OpSysAndVer =?= \"AlmaLinux9\")\n"
        f"output = {logs_dir}/$(job_id)_$(ClusterId).out\nerror = {logs_dir}/$(job_id)_$(ClusterId).err\n"
        f"log = {logs_dir}/condor_{slice_tag}.log\nrequest_cpus = 1\nrequest_memory = {int(memory_mb)}\n"
        f"request_disk = {int(disk_kb)}\n+JobFlavour = \"{flavour}\"\nmax_retries = 2\nqueue job_id from {args_file}\n"
    ))
    return sub_path


# ---------------------------------------------------------------------------
# 6. Status, Canary Gate, Single-Core Merge (`hadd -f509`), Cleanup & CLI
# ---------------------------------------------------------------------------

def check_completed(
    eos_tmp_root: Path, jobs: list[dict[str, Any]], *, expected_overlay_matrix: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    done, pending, errors = [], [], []
    for j in jobs:
        jid = str(j["job_id"])
        sp, rp = eos_tmp_root / "summaries" / f"{jid}_summary.json", eos_tmp_root / "shards" / f"shard_{jid}.root"
        if sp.is_file() and sp.stat().st_size > 20 and rp.is_file() and rp.stat().st_size > 200:
            try:
                sj = json.loads(sp.read_text(encoding="utf-8"))
                if sj.get("status") != "ok":
                    pending.append(j); continue
                if sj.get("is_mc") is not True or int(sj.get("blinding_leaked_data", 1)) != 0 or sj.get("zero_xaods_on_eos") is not True:
                    errors.append(f"{jid}: MC/blinding/EOS hygiene audit failed"); pending.append(j); continue
                if int(sj.get("n_nan_logq", 1)) != 0 or sj.get("rect_bounds_ok") is not True:
                    errors.append(f"{jid}: n_nan_logq={sj.get('n_nan_logq')} rect_bounds_ok={sj.get('rect_bounds_ok')}"); pending.append(j); continue
                ov_ok = (sj.get("overlay_matrix") == expected_overlay_matrix if j["mode"] == "p1_5way"
                         else str(sj.get("overlay_used", "")) == str(expected_overlay_matrix.get(str(j["geom"]), "")))
                if (ov_ok and str(sj.get("config_version", "")) == CONFIG_VERSION and str(sj.get("config_hash", "")) == str(j["config_hash"])
                        and str(sj.get("strata_hash", "")) == str(j["strata_hash"]) and int(sj.get("n_gen", -1)) == int(j["nevents"])
                        and abs(float(sj.get("frac_truth_ok_lt0", 0.0)) - 1.0) < 1e-6 and str(sj.get("geom", "")) == str(j["geom"])
                        and bool(sj.get("is_canary", False)) == bool(j["is_canary"]) and int(sj.get("run", -1)) == int(j["run"])):
                    done.append(j); continue
            except Exception:
                pass
        pending.append(j)
    return done, pending, errors


def check_canary_gate(
    condor_root: Path, mode: str, *, strata_hash: str, overlay_matrix: dict[str, str], calonu_status: str,
) -> tuple[bool, Path]:
    gate = condor_root / "canary_verified.json"
    if not gate.is_file():
        return False, gate
    try:
        d = json.loads(gate.read_text(encoding="utf-8"))
        return (d.get("passed") is True and d.get("mode") == mode and d.get("config_version") == CONFIG_VERSION
                and d.get("strata_hash") == strata_hash and d.get("overlay_matrix") == overlay_matrix
                and d.get("calonu_status") == calonu_status and int(d.get("n_nan_logq", 1)) == 0
                and d.get("rect_bounds_ok") is True and d.get("zero_xaods_on_eos") is True
                and d.get("is_mc_only") is True and int(d.get("blinding_leaked_data", 1)) == 0), gate
    except Exception:
        return False, gate


def merge_outputs(
    eos_tmp_root: Path, cache_dir: Path, condor_root: Path, mode: str,
    jobs: list[dict[str, Any]], strata: list[dict[str, Any]], strata_hash: str, *,
    out_name: str, is_canary: bool, p2_no_s16_calonu: bool,
) -> dict[str, Any]:
    assert_zero_intermediates_on_eos(eos_tmp_root)
    ov_matrix, cn_status = get_expected_overlay_matrix(mode, p2_no_s16_calonu=p2_no_s16_calonu), get_expected_calonu_status(mode, p2_no_s16_calonu=p2_no_s16_calonu)
    done, pending, errors = check_completed(eos_tmp_root, jobs, expected_overlay_matrix=ov_matrix)
    if errors: raise RuntimeError("AUDIT FAILURE in shards: " + "; ".join(errors))
    if pending: raise RuntimeError(f"Cannot merge {mode}: {len(pending)}/{len(jobs)} incomplete (first: {pending[0]['job_id']})")
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_root, tmp_root = cache_dir / out_name, cache_dir / f".tmp_{out_name}"
    shards = [str(eos_tmp_root / "shards" / f"shard_{j['job_id']}.root") for j in done]
    env = {**os.environ, "XrdSecPROTOCOL": "krb5,unix", "XRD_PARALLELEVTLOOP": "1", "XRD_SUBSTREAMSPERCHANNEL": "1", "XRD_STREAMTIMEOUT": "600"}
    env.pop("XRD_READAHEAD", None)
    if len(shards) == 1:
        shutil.copy2(shards[0], tmp_root)
    else:
        hadd = shutil.which("hadd")
        if not hadd: raise RuntimeError("Missing 'hadd' in PATH; source Env A (LCG_109) before --merge.")
        subprocess.run([hadd, "-f509", str(tmp_root)] + shards, env=env, check=True)
    os.replace(tmp_root, out_root)
    sjs = [json.loads((eos_tmp_root / "summaries" / f"{j['job_id']}_summary.json").read_text(encoding="utf-8")) for j in done]
    audit: dict[str, Any] = {
        "mode": mode, "config_version": CONFIG_VERSION, "is_canary": is_canary, "is_mc_only": True,
        "blinding_leaked_data": 0, "zero_xaods_on_eos": True, "n_shards": len(done),
        "tot_gen": sum(int(s["n_gen"]) for s in sjs), "n_nan_logq": sum(int(s.get("n_nan_logq", 0)) for s in sjs),
        "frac_truth_ok_lt0": round(min((float(s.get("frac_truth_ok_lt0", 1.0)) for s in sjs), default=1.0), 6),
        "rect_bounds_ok": all(bool(s.get("rect_bounds_ok", False)) for s in sjs),
        "strata_hash": strata_hash, "overlay_matrix": ov_matrix, "calonu_status": cn_status,
        "cpu_h": round(sum(float(s.get("cpu_s", 0.0)) for s in sjs) / 3600.0, 4),
        "wall_max_s": round(max((float(s.get("wall_s", 0.0)) for s in sjs), default=0.0), 3),
        "total_wall_s": round(sum(float(s.get("wall_s", 0.0)) for s in sjs), 3),
        "merged_root": str(out_root), "merged_size_mb": round(out_root.stat().st_size / 1048576.0, 4),
    }
    audit_path = cache_dir / f"{MODE_DEFAULTS[mode]['audit_prefix']}_{'canary_' if is_canary else ''}merge_audit.json"
    _write_atomic(audit_path, json.dumps(audit, indent=2) + "\n")
    if mode == "p2_mfis":
        _write_atomic(cache_dir / "s229_mfis_strata.json", json.dumps({"config_version": CONFIG_VERSION, "strata_hash": strata_hash, "strata": strata}, indent=2) + "\n")
    if is_canary:
        condor_root.mkdir(parents=True, exist_ok=True)
        _write_atomic(condor_root / "canary_verified.json", json.dumps({**audit, "passed": True, "audit_path": str(audit_path)}, indent=2) + "\n")
        print(f"[canary-gate:{mode}] Verified -> {condor_root / 'canary_verified.json'}")
    print(f"[merge:{mode}] OK {out_root} ({audit['merged_size_mb']:.3f} MB), shards={len(done)}, gen={audit['tot_gen']}, cpu_h={audit['cpu_h']:.3f}")
    return audit


def cleanup_eos_tmp(eos_tmp_root: Path, merged_root: Path, *, is_canary: bool, force: bool) -> None:
    resolved, ntuples = eos_tmp_root.resolve(), (REPO_DIR / "ntuples").resolve()
    if ntuples not in resolved.parents or not resolved.name.startswith("stage229") or not resolved.name.endswith("_tmp"):
        raise RuntimeError(f"Refusing to delete unexpected path: {resolved} (requires ntuples/stage229*_tmp)")
    if not force and (not merged_root.is_file() or merged_root.stat().st_size <= 200):
        raise RuntimeError(f"Refusing --cleanup-eos-tmp: merged output missing/empty: {merged_root}")
    if not resolved.exists():
        print(f"[cleanup-eos-tmp] Already absent: {resolved}"); return
    if is_canary:
        targets = list((resolved / "shards").glob("shard_canary_*.root")) + list((resolved / "summaries").glob("canary_*_summary.json"))
        for p in targets: p.unlink(missing_ok=True)
        print(f"[cleanup-eos-tmp:canary] Deleted {len(targets)} canary file(s) under {resolved}")
    else:
        shutil.rmtree(resolved); print(f"[cleanup-eos-tmp:full] Deleted {resolved}")


def _filter_jobs(jobs: list[dict[str, Any]], geom_opt: str, slice_opt: str) -> tuple[list[dict[str, Any]], str]:
    sel = jobs if geom_opt == "all" else [j for j in jobs if str(j["geom"]) == geom_opt]
    if not sel: raise ValueError(f"No jobs match --geom {geom_opt!r}")
    if not slice_opt: return sel, ("all" if geom_opt == "all" else geom_opt)
    m = re.fullmatch(r"(\d+):(\d+)", slice_opt.strip())
    if not m: raise ValueError(f"Invalid --job-slice {slice_opt!r}: expected START:END")
    start, end = int(m.group(1)), int(m.group(2))
    if not (0 <= start < end <= len(sel)): raise ValueError(f"Invalid --job-slice {start}:{end} for {len(sel)} matching jobs")
    return sel[start:end], f"{geom_opt}_{start}_{end}"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 229 WP1 MC-Only HTCondor Submitter & Single-Core Merger")
    ap.add_argument("--mode", required=True, choices=["p1_5way", "p2_mfis"])
    grp = ap.add_mutually_exclusive_group(); grp.add_argument("--canary", action="store_true"); grp.add_argument("--full", action="store_true")
    ap.add_argument("--prepare", action="store_true"); ap.add_argument("--submit", action="store_true")
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--status-only", "--status", dest="status_only", action="store_true")
    ap.add_argument("--merge", action="store_true"); ap.add_argument("--cleanup-eos-tmp", action="store_true")
    ap.add_argument("--force-cleanup", action="store_true"); ap.add_argument("--force-after-canary", action="store_true")
    ap.add_argument("--geom", choices=["all", "TI12MC04", "TI12MCCaloNu"], default="all")
    ap.add_argument("--job-slice", type=str, default=""); ap.add_argument("--schedd", type=str, default="auto")
    ap.add_argument("--p2-no-s16-calonu", action="store_true")
    ap.add_argument("--cache-dir", type=str, default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--condor-dir", type=str, default=""); ap.add_argument("--eos-subdir", type=str, default="")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    cfg = MODE_DEFAULTS[args.mode]
    is_canary = bool(args.canary) if (args.canary or args.full) else True
    batch_tag, condor_root = ("canary" if is_canary else "full"), resolve_condor_dir(args.condor_dir or cfg["condor_dir"])
    stage_dir, eos_subdir = condor_root / batch_tag, (args.eos_subdir or cfg["eos_subdir"])
    for lbl, val in (("eos_subdir", eos_subdir), ("cache_dir", args.cache_dir), ("condor_dir", str(condor_root))):
        if val: assert_no_forbidden_tokens(val, lbl)
    eos_tmp_root, cache_dir = REPO_DIR / eos_subdir, Path(args.cache_dir)
    out_name = cfg["merged_canary"] if is_canary else cfg["merged_full"]
    merged_root = cache_dir / out_name

    if args.cleanup_eos_tmp and not (args.prepare or args.submit or args.status_only or args.merge):
        cleanup_eos_tmp(eos_tmp_root, merged_root, is_canary=is_canary, force=args.force_cleanup); return 0

    all_jobs, strata, shash = (build_p1_jobs(is_canary=is_canary) if args.mode == "p1_5way"
                               else build_p2_jobs(is_canary=is_canary, p2_no_s16_calonu=args.p2_no_s16_calonu))
    ov_matrix = get_expected_overlay_matrix(args.mode, p2_no_s16_calonu=args.p2_no_s16_calonu)
    cn_status = get_expected_calonu_status(args.mode, p2_no_s16_calonu=args.p2_no_s16_calonu)
    sel_jobs, slice_tag = _filter_jobs(all_jobs, args.geom, args.job_slice)

    if args.status_only:
        done, pending, errors = check_completed(eos_tmp_root, sel_jobs, expected_overlay_matrix=ov_matrix)
        print(f"[status:{args.mode}:{batch_tag}:{slice_tag}] done={len(done)}/{len(sel_jobs)} pending={len(pending)} errors={len(errors)} strata_hash={shash} eos={eos_tmp_root}")
        for err in errors: print(f"  ERROR: {err}", file=sys.stderr)
        return 1 if errors else 0

    if args.merge:
        if args.geom != "all" or args.job_slice:
            raise RuntimeError("Refusing --merge on partial --geom/--job-slice; merge the full batch.")
        merge_outputs(eos_tmp_root, cache_dir, condor_root, args.mode, all_jobs, strata, shash,
                      out_name=out_name, is_canary=is_canary, p2_no_s16_calonu=args.p2_no_s16_calonu)
        if args.cleanup_eos_tmp: cleanup_eos_tmp(eos_tmp_root, merged_root, is_canary=is_canary, force=args.force_cleanup)
        return 0

    if args.prepare or args.submit or args.dry_run:
        if not is_canary and args.submit and not args.force_after_canary:
            ok, gate_p = check_canary_gate(condor_root, args.mode, strata_hash=shash, overlay_matrix=ov_matrix, calonu_status=cn_status)
            if not ok: raise RuntimeError(f"CANARY GATE BLOCKED for {args.mode}: verified {gate_p} missing or mismatched.")
        done, pending, errors = check_completed(eos_tmp_root, sel_jobs, expected_overlay_matrix=ov_matrix)
        if errors: raise RuntimeError("Existing shard audit errors: " + "; ".join(errors))
        if args.dry_run and not (args.prepare or args.submit):
            print(f"[dry-run:{args.mode}:{batch_tag}:{slice_tag}] total={len(all_jobs)} selected={len(sel_jobs)} done={len(done)} pending={len(pending)} strata_hash={shash} eos={eos_tmp_root}")
            return 0
        (eos_tmp_root / "shards").mkdir(parents=True, exist_ok=True); (eos_tmp_root / "summaries").mkdir(parents=True, exist_ok=True)
        stage_dir.mkdir(parents=True, exist_ok=True); write_bundle(stage_dir, args.mode, all_jobs, strata, shash)
        if args.mode == "p2_mfis":
            cache_dir.mkdir(parents=True, exist_ok=True)
            _write_atomic(cache_dir / "s229_mfis_strata.json", json.dumps({"config_version": CONFIG_VERSION, "strata_hash": shash, "strata": strata}, indent=2) + "\n")
        runner_name = f"run_s229_{args.mode}_worker.sh"
        _write_atomic(stage_dir / runner_name, render_p1_runner(eos_tmp_root) if args.mode == "p1_5way" else render_p2_runner(eos_tmp_root), mode=0o755)
        sub_path = write_condor_submit(stage_dir, runner_name, pending, slice_tag=slice_tag,
                                       memory_mb=int(cfg["memory_mb"]), disk_kb=int(cfg["disk_kb"]), flavour=str(cfg["flavour"]))
        print(f"[prepare:{args.mode}:{batch_tag}:{slice_tag}] stage_dir={stage_dir} sub={sub_path.name} selected={len(sel_jobs)} done={len(done)} pending={len(pending)} strata_hash={shash}")
        if args.submit:
            if not pending:
                print(f"[submit:{args.mode}:{batch_tag}:{slice_tag}] All {len(sel_jobs)} selected jobs already complete."); return 0
            schedd = pick_s229_schedd(args.schedd, str(cfg["schedd_pref"]))
            cmd, env = build_condor_submit_cmd(sub_path, schedd), build_condor_submit_env(schedd)
            print(f"[submit:{args.mode}:{batch_tag}:{slice_tag}] schedd={schedd} cmd={' '.join(cmd)}")
            if args.dry_run:
                print("[dry-run] Skipping condor_submit."); return 0
            subprocess.run(cmd, env=env, cwd=stage_dir, check=True)
            print(f"[submit:{args.mode}:{batch_tag}:{slice_tag}] Submitted {len(pending)} jobs. Monitor: {format_condor_q_hint(schedd)}")
        return 0
    print("Specify one of --prepare, --submit, --dry-run, --status-only, --merge, or --cleanup-eos-tmp.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
