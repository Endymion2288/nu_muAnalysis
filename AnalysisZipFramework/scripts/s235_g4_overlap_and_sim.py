#!/usr/bin/env python3
"""
s235_g4_overlap_and_sim.py — Stage 235 Track 1 (Pillar 3 Geant4 Overlap Proof,
Paired-Seed Full-G4 Simulation & Pillar 4 Co-Shifted `-27.000 mm` `mc_mfis`/`mc_calonu_nh`):

  1. Experiment 3A (`--mode overlap_check` / `--mode submit_overlap_condor` / `--mode merge_overlap`):
     - Exports the exact live `Faser::Faser` Geant4 geometry built from `data/geomDB/geomDB_sqlite`
       via built-in `G4FaserAlg.GDMLfile` (`MaxEvents=1`) inside isolated `$TMPDIR` CWD with
       `CORAL_DBLOOKUP_PATH` prepending `c92/XML/FaserAuthentication` (avoiding stock
       `Athena 24.0.41` `libG4FaserDebuggingTool.so` static-Geant4 `Run0041` abort).
     - Runs a clean `env -i` `LCG_109` Geant4 subprocess executing `G4GDMLParser::Read(gdml, false)`
       + exact `FaserVolumeDebugger::recursiveCheck` (`G4VPhysicalVolume::CheckOverlaps` with
       `Resolution`, `Tolerance=0.001 mm`, `MaxCopiesToCheck=1000.0`, `Verbose=True`), capturing
       both stdout and stderr (`G4cerr` `GeomVol1002`).
     - NEVER uses `Sim.G4Commands=["/geometry/test/run"]` (which fails in `G4State_PreInit`!).
     - Covers ALL 8 primary configs (`G4-1, G4-2, G4-3, G4-3b, G4-4, G4-4b, G4-5, G4-6`, plus
       optional `G4-6b`) at `Resolution=10000` and all 5 `0`-overlap candidates
       (`G4-1, G4-4, G4-4b, G4-5, G4-6`) at `Resolution=100000` (13 Wave-1A jobs), parsing all
       real Geant4 sister/mother/encapsulating `GeomVol1002` blocks and writing
       `workbook/stage235_study/g4/s235_g4_overlap_matrix.json`.
  2. Experiment 3B (`--mode sim_worker` / `--mode submit_3b_condor` / `--mode merge_3b`):
     - Paired-seed full Geant4 -> Digitization -> `92edaf0d` Reco -> Env A Compaction strictly
       inside node-local `$TMPDIR` (deleting ALL `HITS.root`, `RDO.root`, `xAOD.root` before exit!):
       - `3B-FullDet` (`2,000` ev/geom: `20` shards x `100` ev, `30/100/500/logE`, `G4-1 Nom0` vs `G4-4 CoShiftM27`)
         -> `ntuples/s235_g4_sim_vault_v1/s235_3b_fulldet_{Nom0,CoShiftM27}.root` (Schema 23401)
       - `3B-TargetExit` (`2,400` ev/geom: `24` shards x `100` ev, `10/30/140/400/logE`,
         `zpos = -1923.68` in `Nom0` vs `-1950.68` in `CoShiftM27` [`z_BoxBack_max + 2.0 mm`])
         -> `ntuples/s235_g4_sim_vault_v1/s235_3b_tgtexit_{Nom0,CoShiftM27}_s234.root` (Schema 23401) AND
            `ntuples/s235_g4_sim_vault_v1/s235_3b_tgtexit_{Nom0,CoShiftM27}_s233.root` (Schema 23301)
       - `3B-GenieCC` (`2,000` ev/geom: `20` shards x `100` accepted Emulsion-CC events on
         `epos_pi.EVNT.pool.root`): deterministic `S235ShiftVertexZAlg` (`PyAthena.AthFilterAlgorithm`
         placed FIRST in sequential `S235GenieSimSeq` BEFORE `G4FaserAlg` with `InputOverwriteCfg`,
         with `EventInfoCnvAlgCfg` unconditionally in `AthAlgSeq` before `S235GenieSimSeq`)
         filters identical FASERnu tungsten CC interactions (`z_orig in [-2987.390, -1945.680]`,
         `x_orig in [-115, +135]`, `y_orig in [-171, +129]`, outgoing `|pdg_id| == 13`) for both
         `Nom0` and `CoShiftM27` and shifts ONLY accepted Emulsion CC vertices by `dz_vtx = dz_geo`,
         preserving exact tungsten overburden `z_BoxBack - z_vtx` and `+18.125 mm` Emulsion->IFT gap!
         -> `ntuples/s235_g4_sim_vault_v1/s235_3b_geniecc_{Nom0,CoShiftM27}_s233.root` (Schema 23301)
  3. Pillar 4 Full-G4 Co-Shifted `-27.000 mm` `mc_mfis` & `mc_calonu_nh`
     (`--mode sim_mfis_calonu` / `--mode merge_mfis_calonu`):
     - `mc_mfis`: `20` shards (`15` `TI12MC04 G4-4` + `5` `TI12MCCaloNu G4-4b` x `2,000` ev = `40,000` gen)
       with FAIL-CLOSED `ext260` `(105, 105)` magnetic field-map assertion!
       -> `ntuples/s235_rich_ift_vault_v1/s235_mc_mfis_rich.root` (Schema 23301)
     - `mc_calonu_nh`: `180` micro-shards x `80` ev = `14,400` gen on `TI12MCCaloNu G4-4b`
       (`ks, kl, n, nbar, lam, lambar` matching Stage 233 proportions)
       -> `ntuples/s235_rich_ift_vault_v1/s235_mc_calonu_nh_rich.root` (Schema 23301)
  4. All HTCondor submit dirs strictly under `~/condor/nu_muAnalysis/stage235_*`, striped
     across healthy Tier-1 schedds (`duty < 0.65`), pinning all 8 single-thread env vars to `"1"`.
"""

from __future__ import annotations

import os

# Pin ALL 8 single-thread env vars BEFORE importing numpy!
for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "ROOT_MAX_THREADS",
    "NUMBA_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_env_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import json
import math
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPTS_DIR.parent.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from condor_schedd_utils import (  # noqa: E402
    DEFAULT_CONDOR_ROOT,
    LCG_CPU_VIEW_SETUP,
    build_condor_submit_cmd,
    build_condor_submit_env,
    format_condor_q_hint,
)


# ---------------------------------------------------------------------------
# 1. Locked Stage 235 Pillar 3 & Pillar 4 Full-G4 Constants & Specs
# ---------------------------------------------------------------------------

BLINDING_GUARD_VERSION = "NoRedQBlindingGuard-v3.2"

DEFAULT_G4_OUT_DIR = REPO_DIR / "workbook" / "stage235_study" / "g4"
DEFAULT_GEOM_ALIGN_DIR = REPO_DIR / "workbook" / "stage235_study" / "geom_align"
DEFAULT_GEOMDB_DIR = DEFAULT_GEOM_ALIGN_DIR / "geomdb"
DEFAULT_MATMAP_DIR = DEFAULT_GEOM_ALIGN_DIR / "matmaps"
DEFAULT_EOS_TMP_ROOT = REPO_DIR / "ntuples" / "stage235_tmp"
DEFAULT_G4_VAULT_ROOT = REPO_DIR / "ntuples" / "s235_g4_sim_vault_v1"
DEFAULT_P4_VAULT_ROOT = REPO_DIR / "ntuples" / "s235_rich_ift_vault_v1"
DEFAULT_CACHE_DIR = Path("/tmp/xcheng_s235_cache")

DEFAULT_ASETUP_FASER = Path("/eos/home-x/xcheng/FASER/calypso/asetup.faser")
DEFAULT_CALYPSO_92EDAF0D_INSTALL = Path(
    "/eos/home-x/xcheng/FASER/geoRotation_test_results/sazhang_combined_mr/"
    "round2_validation_92edaf0d/install"
)
DEFAULT_OV_S234_RUN = REPO_DIR / "build_s234_athena" / "run"
DEFAULT_OV_S233_RUN = REPO_DIR / "build_s233_athena" / "run"

# Verified live EOS GENIE EVNT input for 3B-GenieCC (417 MiB, 559,607 entries; full-detector flux)
DEFAULT_GENIE_EVNT_EOS = (
    "/eos/experiment/faser/gen/MC24/Genie/2025_flux_files/"
    "22_23_crossing_angle_distribution/epos_pi.EVNT.pool.root"
)
DEFAULT_EXT260_ROOT = Path("/tmp/xcheng_s231_cache/MagneticFieldMaps/FaserFieldTable_v2_ext260.root")

# Nominal Emulsion Tungsten Absorber & BoxBack boundaries (audit_s235_emulsion_g4.md §1.3)
NOMINAL_BOXBACK_ZMAX_MM = -1925.680
NOMINAL_ABSORBER_ZMIN_MM = -2987.390
NOMINAL_ABSORBER_ZMAX_MM = -1945.680
NOMINAL_ABSORBER_XMIN_MM = -115.000
NOMINAL_ABSORBER_XMAX_MM = +135.000
NOMINAL_ABSORBER_YMIN_MM = -171.000
NOMINAL_ABSORBER_YMAX_MM = +129.000
TARGET_EXIT_OFFSET_MM = 2.000  # z_BoxBack_max + 2.0 mm -> -1923.68 (Nom0) / -1950.68 (CoShiftM27)
GENIE_CC_SCAN_WINDOW_PER_SHARD = 2500  # ~350-500 Emulsion CC events per 2500 EVNT entries -> 100 accepted/shard!

HEALTHY_TIER1_SCHEDDS: tuple[str, ...] = (
    "bigbird19.cern.ch",
    "bigbird22.cern.ch",
    "bigbird12.cern.ch",
    "bigbird26.cern.ch",
    "bigbird10.cern.ch",
    "bigbird11.cern.ch",
    "bigbird15.cern.ch",
    "bigbird16.cern.ch",
)
BLACKLISTED_SCHEDDS: frozenset[str] = frozenset({
    "bigbird08.cern.ch", "bigbird13.cern.ch", "bigbird14.cern.ch",
    "bigbird17.cern.ch", "bigbird18.cern.ch", "bigbird20.cern.ch",
    "bigbird21.cern.ch", "bigbird23.cern.ch", "bigbird24.cern.ch",
    "bigbird25.cern.ch", "bigbird27.cern.ch", "bigbird101.cern.ch",
    "bigbird103.cern.ch",
})
MAX_SCHEDD_DUTY = 0.65

NH_SPECIES_MASS_MEV: dict[int, float] = {
    310: 497.611,      # K_S0
    130: 497.611,      # K_L0
    2112: 939.565420,  # n
    -2112: 939.565420, # nbar
    3122: 1115.683,    # Lambda
    -3122: 1115.683,   # Lambdabar
}

S235_MFIS_STRATA_SPEC: tuple[dict[str, Any], ...] = (
    {
        "stratum_id": 0, "name": "S0_HL_25_55", "units_mc04": 3, "units_cn": 1, "zpos_mm": -3200.0,
        "pos_mode": "rect", "ang_mode": "box",
        "x_min_mm": -240.0, "x_max_mm": -130.0, "y_min_mm": -170.0, "y_max_mm": 130.0,
        "tx0_rad": 0.032, "ty0_rad": 0.004, "half_tx_rad": 0.028, "half_ty_rad": 0.040,
        "min_e_gev": 25.0, "max_e_gev": 55.0,
    },
    {
        "stratum_id": 1, "name": "S1_HR_25_55", "units_mc04": 3, "units_cn": 1, "zpos_mm": -3200.0,
        "pos_mode": "rect", "ang_mode": "box",
        "x_min_mm": 150.0, "x_max_mm": 260.0, "y_min_mm": -170.0, "y_max_mm": 130.0,
        "tx0_rad": -0.036, "ty0_rad": 0.004, "half_tx_rad": 0.028, "half_ty_rad": 0.040,
        "min_e_gev": 25.0, "max_e_gev": 55.0,
    },
    {
        "stratum_id": 2, "name": "S2_HL_55_90", "units_mc04": 3, "units_cn": 1, "zpos_mm": -3200.0,
        "pos_mode": "rect", "ang_mode": "box",
        "x_min_mm": -240.0, "x_max_mm": -130.0, "y_min_mm": -170.0, "y_max_mm": 130.0,
        "tx0_rad": 0.032, "ty0_rad": 0.004, "half_tx_rad": 0.028, "half_ty_rad": 0.040,
        "min_e_gev": 55.0, "max_e_gev": 90.0,
    },
    {
        "stratum_id": 3, "name": "S3_HR_55_90", "units_mc04": 4, "units_cn": 1, "zpos_mm": -3200.0,
        "pos_mode": "rect", "ang_mode": "box",
        "x_min_mm": 150.0, "x_max_mm": 260.0, "y_min_mm": -170.0, "y_max_mm": 130.0,
        "tx0_rad": -0.036, "ty0_rad": 0.004, "half_tx_rad": 0.028, "half_ty_rad": 0.040,
        "min_e_gev": 55.0, "max_e_gev": 90.0,
    },
    {
        "stratum_id": 4, "name": "S4_DEF_OWENZHOU", "units_mc04": 2, "units_cn": 1, "zpos_mm": -3200.0,
        "pos_mode": "annulus", "ang_mode": "iso_gauss",
        "xpos_mm": 10.0, "ypos_mm": -21.0, "r_min_mm": 125.0, "r_max_mm": 260.0,
        "sigma_theta_rad": 0.045, "min_e_gev": 25.0, "max_e_gev": 2000.0,
    },
)

CALONU_NH_MICROSHARD_SPEC: tuple[tuple[str, int, int], ...] = (
    ("ks", 310, 36),
    ("kl", 130, 36),
    ("n", 2112, 36),
    ("nbar", -2112, 36),
    ("lam", 3122, 18),
    ("lambar", -3122, 18),
)
CALONU_NH_EVENTS_PER_SHARD = 80


@dataclass(frozen=True)
class OverlapConfigSpec:
    config_id: str
    faser_version: str
    global_tag: str
    geom_cli: str
    geomdb_filename: str | None
    dz_geo_mm: float
    expected_overlap_free: bool
    run_high_res_100k: bool
    description: str


OVERLAP_CONFIGS: dict[str, OverlapConfigSpec] = {
    "G4-1": OverlapConfigSpec(
        "G4-1", "FASERNU-04", "OFLCOND-FASER-06", "TI12MC04", None, 0.000, True, True,
        "Nominal CVMFS FASERNU-04 baseline (dz_geo = 0.000 mm)",
    ),
    "G4-2": OverlapConfigSpec(
        "G4-2", "FASERNU-04", "OFLCOND-FASER-06", "TI12MC04", "geomDB_G4_2_unmit_m27.sqlite", -27.000, False, False,
        "Unmitigated IFT-only dz_geo = -27.000 mm on FASERNU-04 (expected IFT<->BoxBack 8.875 mm overlap)",
    ),
    "G4-3": OverlapConfigSpec(
        "G4-3", "FASERNU-CALONU", "OFLCOND-FASER-CALONU", "TI12MCCaloNu", "geomDB_G4_2_unmit_m27.sqlite", -27.000, False, False,
        "Unmitigated IFT-only dz_geo = -27.000 mm on FASERNU-CALONU (expected CaloNu BoxBack 8.875 mm overlap)",
    ),
    "G4-3b": OverlapConfigSpec(
        "G4-3b", "FASERNU-04", "OFLCOND-FASER-06", "TI12MC04", "geomDB_G4_3b_emulonly_m10.sqlite", -27.000, False, False,
        "Broken single-move control: Emulsion -10 mm without VetoNu (expected BoxFront<->VetoNu 4.185 mm overlap)",
    ),
    "G4-4": OverlapConfigSpec(
        "G4-4", "FASERNU-04", "OFLCOND-FASER-06", "TI12MC04", "geomDB_G4_4_coshift_m27.sqlite", -27.000, True, True,
        "Option B full co-shift -27.000 mm on FASERNU-04 (0 overlaps, +3.257 mm Trench clearance)",
    ),
    "G4-4b": OverlapConfigSpec(
        "G4-4b", "FASERNU-CALONU", "OFLCOND-FASER-CALONU", "TI12MCCaloNu", "geomDB_G4_4_coshift_m27.sqlite", -27.000, True, True,
        "Option B full co-shift -27.000 mm on FASERNU-CALONU (0 overlaps)",
    ),
    "G4-5": OverlapConfigSpec(
        "G4-5", "FASERNU-05", "OFLCOND-FASER-06", "TI12MC05", "geomDB_G4_4_coshift_m27.sqlite", -27.000, True, True,
        "Option B full co-shift -27.000 mm on FASERNU-05 (0 overlaps with TrenchTopLevel-01 dx=+60 mm)",
    ),
    "G4-6": OverlapConfigSpec(
        "G4-6", "FASERNU-04", "OFLCOND-FASER-06", "TI12MC04", "geomDB_G4_6_minimal_coshift.sqlite", -27.000, True, True,
        "Option A minimal co-shift (Emul -10, VetoNu -5) on FASERNU-04 (0 overlaps)",
    ),
    "G4-6b": OverlapConfigSpec(
        "G4-6b", "FASERNU-04", "OFLCOND-FASER-06", "TI12MC04", "geomDB_G4_6b_31984fix.sqlite", -27.000, True, False,
        "Option A + 31984eee -4.59 mm fix (Emul -14.59, VetoNu -10) on FASERNU-04 (0 overlaps)",
    ),
}

ENV_UNSET_BLOCK = """_s235_scrub_path() {
    (
        set -f
        IFS=":"
        _out=""
        for _tok in ${1:-}; do
            case "$_tok" in
                ""|*LCG_109*|*lcg/views*|*lcg/releases*|*lcg/contrib*|*conda*|*gcc/15.*|*geoRotation_calypso_latest*|*build_s232_athena*|*build_s233_athena*|*build_s234_athena*|*round2_validation_92edaf0d*|*Athena/24.0*|*AthenaExternals*|*overlay/c92*|*overlay/s233*|*overlay/s234*)
                    continue
                    ;;
                *)
                    _out="${_out:+${_out}:}${_tok}"
                    ;;
            esac
        done
        printf '%s' "$_out"
    )
}
PATH="$(_s235_scrub_path "${PATH:-}")"
export PATH
unset LD_LIBRARY_PATH DYLD_LIBRARY_PATH PYTHONPATH PYTHONHOME CMAKE_PREFIX_PATH CMAKE_CXX_STANDARD \\
    ATLAS_LOCAL_ROOT_BASE AtlasSetup AtlasVersion AtlasProject CMTCONFIG \\
    WorkDir_DIR Calypso_DIR Calypso_PLATFORM Calypso_VERSION Athena_DIR AthenaExternals_DIR Gaudi_DIR \\
    S232WorkDir_DIR S233WorkDir_DIR S234WorkDir_DIR CALIBPATH DATAPATH JOBOPTSEARCHPATH ROOT_INCLUDE_PATH XMLPATH ROOTSYS \\
    CLING_STANDARD_PCH CORAL_AUTH_PATH CORAL_DBLOOKUP_PATH \\
    LCG_RELEASE_BASE LCG_PLATFORM LCG_VERSION LCG_VIEW_DIR QT_PLUGIN_PATH QTLIB \\
    G4PATH G4VERS G4INSTALL G4EXAMPLES \\
    S232_ACTS_IFT_ZSHIFT_MM S233_ACTS_IFT_ZSHIFT_MM S233_ALLOW_REMAP_SKIP_PASSIVE || true
for _pfx in TDAQ_ ASETUP_ G4; do
    for _v in $(compgen -v "$_pfx" 2>/dev/null || true); do
        unset "$_v" || true
    done
done"""


# ---------------------------------------------------------------------------
# 2. Atomic I/O, XRootD, Schedd & Field-Map Verification Utilities
# ---------------------------------------------------------------------------

def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_text_atomic(path: Path, text: str, *, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.s235.{os.getpid()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        if mode is not None:
            tmp.chmod(mode)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def write_json_atomic(path: Path, obj: Any, *, indent: int = 2) -> None:
    write_text_atomic(path, json.dumps(sanitize_json(obj), indent=indent, allow_nan=False) + "\n")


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
    if path.startswith("/eos/project/f/"):
        return f"root://eosproject.cern.ch/{path}"
    return path


def query_healthy_tier1_schedds(
    requested_schedds: Sequence[str] | None = None,
    max_duty: float = MAX_SCHEDD_DUTY,
    *,
    live_check: bool = True,
) -> list[str]:
    req_set: list[str] | None = None
    if requested_schedds:
        req_set = []
        for s in requested_schedds:
            fqdn = s.strip().lower()
            if "." not in fqdn:
                fqdn = f"{fqdn}.cern.ch"
            if fqdn in BLACKLISTED_SCHEDDS or fqdn not in HEALTHY_TIER1_SCHEDDS:
                raise RuntimeError(f"FAIL-CLOSED SCHEDD CHECK: {fqdn!r} forbidden (pool={HEALTHY_TIER1_SCHEDDS})")
            if fqdn not in req_set:
                req_set.append(fqdn)
        if not live_check:
            return req_set

    if not live_check:
        return list(HEALTHY_TIER1_SCHEDDS)

    res = subprocess.run(
        ["condor_status", "-schedd", "-af", "Name", "TotalIdleJobs", "TotalRunningJobs", "RecentDaemonCoreDutyCycle"],
        capture_output=True, text=True, timeout=15,
    )
    if res.returncode != 0:
        raise RuntimeError(f"condor_status -schedd failed (rc={res.returncode}): {res.stderr.strip()}")
    live: dict[str, tuple[float, float, float]] = {}
    for line in res.stdout.splitlines():
        parts = line.strip().split()
        if len(parts) < 4:
            continue
        try:
            live[parts[0].strip().lower()] = (float(parts[1]), float(parts[2]), float(parts[3]))
        except ValueError:
            continue
    pool = req_set if req_set is not None else list(HEALTHY_TIER1_SCHEDDS)
    ranked: list[tuple[float, float, str]] = []
    for name in pool:
        info = live.get(name)
        if info is None:
            if req_set is not None:
                raise RuntimeError(f"FAIL-CLOSED SCHEDD CHECK: {name!r} absent from condor_status")
            continue
        idle, running, duty = info
        if not (0.0 <= duty < max_duty):
            if req_set is not None:
                raise RuntimeError(f"FAIL-CLOSED SCHEDD CHECK: {name!r} duty={duty:.3f} >= {max_duty:.2f}")
            continue
        ranked.append((idle + 0.25 * running, duty, name))
    if not ranked:
        raise RuntimeError(f"FAIL-CLOSED SCHEDD CHECK: zero healthy Tier-1 schedds (duty < {max_duty:.2f})")
    ranked.sort()
    return [name for _, _, name in ranked]


def _detectors_for_faser_version(faser_version: str) -> list[str]:
    if faser_version == "FASERNU-CALONU":
        return ["Veto", "VetoNu", "Preshower", "FaserSCT", "Ecal", "CaloNu", "Trigger", "Dipole", "Trench"]
    if faser_version == "FASERNU-05":
        return ["Veto", "VetoNu", "FaserPixel", "Preshower", "FaserSCT", "Ecal", "Trigger", "Dipole", "Emulsion", "Trench", "FaserMuon"]
    if faser_version in ("FASERNU-04", "FASERNU-03"):
        return ["Veto", "VetoNu", "Preshower", "FaserSCT", "Ecal", "Trigger", "Dipole", "Emulsion", "Trench"]
    raise ValueError(f"Unsupported FaserVersion: {faser_version!r}")


def _geom_to_faser_version_and_tag(geom: str) -> tuple[str, str]:
    table = {
        "TI12MC03": ("FASERNU-03", "OFLCOND-FASER-03"),
        "TI12MC04": ("FASERNU-04", "OFLCOND-FASER-06"),
        "TI12MC05": ("FASERNU-05", "OFLCOND-FASER-06"),
        "TI12MCCaloNu": ("FASERNU-CALONU", "OFLCOND-FASER-CALONU"),
    }
    if geom not in table:
        raise ValueError(f"Unsupported --geom={geom!r}; expected one of {sorted(table)}")
    return table[geom]


def _stage_geomdb_and_coral(
    work_dir: Path,
    geomdb_path: Path | None,
    *,
    calypso_install: Path,
) -> Path | None:
    coral_dir = str((calypso_install / "XML" / "FaserAuthentication").resolve())
    cur_coral = os.environ.get("CORAL_DBLOOKUP_PATH", "")
    parts = [p for p in cur_coral.split(":") if p]
    if not parts or os.path.realpath(parts[0]) != os.path.realpath(coral_dir):
        os.environ["CORAL_DBLOOKUP_PATH"] = f"{coral_dir}:{cur_coral}" if cur_coral else coral_dir

    dst = work_dir / "data" / "geomDB" / "geomDB_sqlite"
    if geomdb_path is None:
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if dst.exists() or dst.is_symlink():
            raise RuntimeError(f"FAIL-CLOSED GEOMDB GUARD: {dst} still exists for nominal control!")
        return None
    src = Path(geomdb_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Missing geomDB_sqlite: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    shutil.copy2(src, dst)
    return dst


def verify_ext260_fieldmap_datapath(
    fieldmap_datapath: str,
    *,
    require_ext260: bool = True,
) -> dict[str, Any]:
    """
    FAIL-CLOSED `ext260` field-map check:
      1. Prepends `fieldmap_datapath` to `DATAPATH`.
      2. Verifies `MagneticFieldMaps/FaserFieldTable_v2.root` resolves inside `fieldmap_datapath`.
      3. Opens `BFieldMap` tree and asserts `(nmeshx, nmeshy) == (105, 105)`!
    """
    dp = (fieldmap_datapath or "").strip()
    if dp:
        dp_real = os.path.realpath(dp)
        cur = os.environ.get("DATAPATH", "")
        parts = [p for p in cur.split(":") if p]
        if not parts or os.path.realpath(parts[0]) != dp_real:
            os.environ["DATAPATH"] = f"{dp_real}:{cur}" if cur else dp_real
    if not require_ext260:
        return {"verified": False, "required": False, "resolved": ""}
    if not dp:
        raise RuntimeError(
            "FAIL-CLOSED FIELDMAP CHECK: mfis_gen REQUIRES --fieldmap-datapath pointing to "
            "ext260 MagneticFieldMaps/FaserFieldTable_v2.root with (105, 105) mesh!"
        )
    dp_real = os.path.realpath(dp)
    resolved = ""
    try:
        import ROOT
        ROOT.ROOT.DisableImplicitMT()
        if hasattr(ROOT, "PathResolver"):
            resolved = str(ROOT.PathResolver.find_file("MagneticFieldMaps/FaserFieldTable_v2.root", "DATAPATH"))
    except Exception:
        resolved = ""
    if not resolved:
        cand = Path(dp_real) / "MagneticFieldMaps" / "FaserFieldTable_v2.root"
        if cand.is_file():
            resolved = str(cand)
    if not resolved or not os.path.realpath(resolved).startswith(dp_real + "/"):
        raise RuntimeError(
            f"FAIL-CLOSED FIELDMAP CHECK: resolved {resolved!r}, expected inside {dp_real!r}"
        )

    nx = ny = -1
    try:
        import ROOT
        ROOT.ROOT.DisableImplicitMT()
        tf = ROOT.TFile.Open(resolved, "READ")
        if not tf or tf.IsZombie():
            raise RuntimeError(f"FAIL-CLOSED FIELDMAP CHECK: cannot open {resolved!r}")
        try:
            bm = tf.Get("BFieldMap")
            if not bm or int(bm.GetEntries()) != 1:
                raise RuntimeError(f"FAIL-CLOSED FIELDMAP CHECK: invalid BFieldMap in {resolved!r}")
            bm.GetEntry(0)
            nx, ny = int(bm.nmeshx), int(bm.nmeshy)
        finally:
            tf.Close()
    except ImportError:
        import uproot
        triv = uproot.TrivialExecutor()
        with uproot.open(
            resolved, handler=uproot.MultithreadedFileSource, use_threads=False, num_workers=1,
            decompression_executor=triv, interpretation_executor=triv,
        ) as uf:
            bm = uf["BFieldMap"].arrays(
                ["nmeshx", "nmeshy"], library="np",
                decompression_executor=triv, interpretation_executor=triv,
            )
            nx, ny = int(bm["nmeshx"][0]), int(bm["nmeshy"][0])

    if (nx, ny) != (105, 105):
        raise RuntimeError(
            f"FAIL-CLOSED FIELDMAP CHECK: expected ext260 (105, 105), got ({nx}, {ny}) in {resolved!r}"
        )
    print(f"[s235_g4] PathResolver verified ext260 (105x105) field map: {resolved}", flush=True)
    return {"verified": True, "required": True, "resolved": resolved, "nmeshx": nx, "nmeshy": ny}


# ---------------------------------------------------------------------------
# 3. Pure-Python Testable Parsers, Emulsion-CC Filter & Vertex Z-Shift Helpers
# ---------------------------------------------------------------------------

def _clean_g4_vol_name(raw: str) -> str:
    """Preserve `::` namespace in Geant4 volume names while stripping trailing copy number `:\\d+`."""
    s = raw.strip().rstrip(",;.")
    return re.sub(r":\d+$", "", s)


# Supports ALL real Athena 24.0.41 G4PVPlacement::CheckOverlaps formats AND synthetic test format:
#   (1) Sister (real G4): "Overlap with volume already placed ! Overlap is detected for volume A ...
#                          with B ... at ... local point (x,y,z), overlapping by at least: P unit"
#   (2) Mother (real G4): "Overlap with mother volume ! Overlap is detected for volume A ...
#                          with its mother volume B ... at mother local point (x,y,z), overlapping by at least: P unit"
#   (3) Synthetic test:   "Overlap with volume already placed ! Overlap is detected for volume A ...
#                          with B ... overlap at local point (x,y,z) by P unit"
_RE_GEOMVOL1002_SISTER_OR_MOTHER = re.compile(
    r"Overlap\s+with\s+(?P<kind>volume\s+already\s+placed|mother\s+volume)\s*!\s*"
    r"Overlap\s+is\s+detected\s+for\s+volume\s+(?P<vol_a>\S+)(?:(?!G4Exception-END).)*?"
    r"with\s+(?:its\s+mother\s+volume\s+)?(?P<vol_b>\S+)(?:(?!G4Exception-END).)*?"
    r"local\s+point\s*\((?P<x>[^,]+),(?P<y>[^,]+),(?P<z>[^)]+)\)\s*"
    r"(?:,?\s*overlapping\s+by\s+at\s+least:\s*|\s+by\s+)"
    r"(?P<pen>[0-9eE.+\-]+)\s*(?P<unit>mm|cm|um|m)\b",
    re.DOTALL | re.IGNORECASE,
)
_RE_GEOMVOL1002_ENCAPS = re.compile(
    r"(?:Volume\s+(?P<vol_a1>\S+)\s+is|"
    r"Overlap\s+is\s+detected\s+for\s+volume\s+(?P<vol_a2>\S+)(?:(?!G4Exception-END).)*?)"
    r"\s+apparently\s+fully\s+encapsulating\s+volume\s+(?P<vol_b>\S+)",
    re.DOTALL | re.IGNORECASE,
)
_RE_GEOMVOL1002_LINE = re.compile(
    r"Checking\s+overlaps\s+for\s+volume\s+(?P<vol_a>\S+).*?overlapping\s+(?P<vol_b>\S+)",
    re.IGNORECASE,
)
_RE_G4_EXCEPTION_HEADER = re.compile(r"\*{3}\s*G4Exception\s*:\s*(\S+)")
# Verified stock-Calypso geometry-init benign WWWW warning codes ONLY (confirmed across
# G4-1 FASERNU-04, G4-4b FASERNU-CALONU, and G4-5 FASERNU-05 logs):
#   - GeomSolids1001: G4GenericTrap::CheckOrder() & G4ExtrudedSolid collinear vertex WWWW
#   - GeomMgt1001:    G4LogicalVolumeStore::GetVolume() Trench/Faser/FaserPixel WWWW
# NEVER allow GeomNav*, GeomVol1002, Run*, Event*, Track*, Part*, or any EEEE / fatal block.
BENIGN_STOCK_G4_WARN_CODES: frozenset[str] = frozenset({
    "GeomSolids1001",
    "GeomMgt1001",
})
_RE_G4_WARN_FOOTER = re.compile(r"\*{3}\s*This is just a warning message\.\s*\*{3}")
_RE_G4_WWWW_BANNER = re.compile(r"-{4,}\s*WWWW\s*-{4,}")
_RE_G4_EEEE_OR_FATAL = re.compile(
    r"(?:-{4,}\s*EEEE\s*-{4,}|"
    r"Fatal\s+Exception|"
    r"Fatal\s+Error|"
    r"Event\s*Must\s*Be\s*Aborted|"
    r"Run\s*Must\s*Be\s*Aborted|"
    r"EventMustBeAborted|"
    r"RunMustBeAborted|"
    r"FatalException|"
    r"FatalErrorInArgument)",
    re.IGNORECASE,
)
_RE_G4_ORPHAN_FATAL = re.compile(
    r"(?:-{4,}\s*EEEE\s*-{4,}.*G4Exception-START|"
    r"\*{3}\s*Fatal\s+Exception\s*\*{3}|"
    r"\*{3}\s*Event\s*Must\s*Be\s*Aborted\s*\*{3}|"
    r"\*{3}\s*Run\s*Must\s*Be\s*Aborted\s*\*{3}|"
    r"\bEventMustBeAborted\b|"
    r"\bRunMustBeAborted\b)",
    re.IGNORECASE,
)
_RE_UNIT_TO_MM: dict[str, float] = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "um": 1.0e-3}


def parse_g4_overlap_log(log_text: str) -> dict[str, Any]:
    """
    Structured parser for `G4UA::FaserVolumeDebuggerTool` + Geant4 simulation logs.
    Handles real Athena 24.0.41 sister/mother/encapsulating `GeomVol1002` blocks AND synthetic
    test logs, preserves `::` in volume names, and counts distinct `*** G4Exception : <code>`
    events (excluding `GeomVol1002`).
    """
    overlaps: list[dict[str, Any]] = []
    seen_spans: set[tuple[str, str, float | None]] = set()

    for m in _RE_GEOMVOL1002_SISTER_OR_MOTHER.finditer(log_text):
        unit = m.group("unit").lower()
        scale = _RE_UNIT_TO_MM.get(unit, 1.0)
        try:
            pen_mm: float | None = float(m.group("pen")) * scale
            lx = float(m.group("x"))
            ly = float(m.group("y"))
            lz = float(m.group("z"))
        except ValueError:
            pen_mm, lx, ly, lz = None, float("nan"), float("nan"), float("nan")
        va = _clean_g4_vol_name(m.group("vol_a"))
        vb = _clean_g4_vol_name(m.group("vol_b"))
        kind = "mother" if "mother" in m.group("kind").lower() else "sister"
        overlaps.append({
            "kind": kind,
            "vol_a": va,
            "vol_b": vb,
            "local_xyz_mm": [lx, ly, lz],
            "penetration_mm": pen_mm,
        })
        seen_spans.add((va, vb, pen_mm))

    for m in _RE_GEOMVOL1002_ENCAPS.finditer(log_text):
        va = _clean_g4_vol_name(m.group("vol_a1") or m.group("vol_a2") or "")
        vb = _clean_g4_vol_name(m.group("vol_b"))
        if (va, vb, None) not in seen_spans:
            overlaps.append({
                "kind": "encapsulating",
                "vol_a": va,
                "vol_b": vb,
                "local_xyz_mm": [None, None, None],
                "penetration_mm": None,
            })
            seen_spans.add((va, vb, None))

    geomvol1002_lines = [ln.strip() for ln in log_text.splitlines() if "GeomVol1002" in ln]
    if geomvol1002_lines and not overlaps:
        for ln in log_text.splitlines():
            m2 = _RE_GEOMVOL1002_LINE.search(ln)
            if m2:
                overlaps.append({
                    "kind": "line",
                    "vol_a": _clean_g4_vol_name(m2.group("vol_a")),
                    "vol_b": _clean_g4_vol_name(m2.group("vol_b")),
                    "local_xyz_mm": [None, None, None],
                    "penetration_mm": None,
                })

    all_looks_good = "Overlap check: All looks good!" in log_text
    had_problems = "Overlap check: there were problems" in log_text
    n_geomvol1002 = len(geomvol1002_lines)

    # Count distinct `*** G4Exception : <code>` events (excluding GeomVol1002 for backwards compatibility)
    log_lines = log_text.splitlines()
    g4_exc_codes = [c for c in _RE_G4_EXCEPTION_HEADER.findall(log_text) if c != "GeomVol1002"]
    n_g4_exceptions = len(g4_exc_codes)
    if n_g4_exceptions == 0 and not _RE_G4_EXCEPTION_HEADER.search(log_text):
        # Fallback for terse synthetic logs without "*** G4Exception : <code>" header
        n_g4_exceptions = sum(
            1 for ln in log_lines
            if (
                "G4Exception" in ln
                and "GeomVol1002" not in ln
                and "------- WWWW -------" not in ln
                and "------- EEEE -------" not in ln
                and "End of Exception" not in ln
            )
        )

    # Parse every `*** G4Exception : <code>` block (including GeomVol1002) and classify
    # fail-closed: benign ONLY IF strictly a WWWW warning (`*** This is just a warning message. ***`,
    # NO EEEE/Fatal/Abort markers) AND code in BENIGN_STOCK_G4_WARN_CODES.
    fatal_or_unexpected_g4_codes: list[str] = []
    i = 0
    n_lines = len(log_lines)
    while i < n_lines:
        ln = log_lines[i]
        m_hdr = _RE_G4_EXCEPTION_HEADER.search(ln)
        is_start_with_hdr = (
            (m_hdr is None)
            and ("G4Exception-START" in ln)
            and (i + 1 < n_lines)
            and (_RE_G4_EXCEPTION_HEADER.search(log_lines[i + 1]) is not None)
        )
        if m_hdr is not None or is_start_with_hdr:
            if is_start_with_hdr:
                m_next = _RE_G4_EXCEPTION_HEADER.search(log_lines[i + 1])
                assert m_next is not None
                code = m_next.group(1)
                block_lines = [ln, log_lines[i + 1]]
                j = i + 2
            else:
                assert m_hdr is not None
                code = m_hdr.group(1)
                block_lines = []
                if i > 0:
                    prev_ln = log_lines[i - 1]
                    if (
                        "G4Exception-END" not in prev_ln
                        and ("G4Exception-START" in prev_ln or _RE_G4_WWWW_BANNER.search(prev_ln) or _RE_G4_EEEE_OR_FATAL.search(prev_ln))
                    ):
                        block_lines.append(prev_ln)
                block_lines.append(ln)
                j = i + 1

            while j < n_lines and len(block_lines) < 80:
                bln = log_lines[j]
                if "G4Exception-START" in bln or _RE_G4_EXCEPTION_HEADER.search(bln):
                    break
                if (
                    "G4Exception-END" not in bln
                    and (_RE_G4_WWWW_BANNER.search(bln) or re.search(r"-{4,}\s*EEEE\s*-{4,}", bln))
                ):
                    break
                block_lines.append(bln)
                j += 1
                if "G4Exception-END" in bln:
                    break
                if _RE_G4_WARN_FOOTER.search(bln) or _RE_G4_EEEE_OR_FATAL.search(bln):
                    if j < n_lines and "G4Exception-END" in log_lines[j]:
                        block_lines.append(log_lines[j])
                        j += 1
                    break

            block_text = "\n".join(block_lines)
            has_warn_footer = bool(_RE_G4_WARN_FOOTER.search(block_text))
            has_eeee_or_fatal = bool(_RE_G4_EEEE_OR_FATAL.search(block_text))
            has_banner = ("G4Exception-START" in block_text) or ("G4Exception-END" in block_text)
            has_wwww_banner = bool(_RE_G4_WWWW_BANNER.search(block_text))
            is_strict_wwww_warn = (
                has_warn_footer
                and (not has_eeee_or_fatal)
                and ((not has_banner) or has_wwww_banner)
            )
            if not (code in BENIGN_STOCK_G4_WARN_CODES and is_strict_wwww_warn):
                fatal_or_unexpected_g4_codes.append(code)
            i = j
        elif _RE_G4_ORPHAN_FATAL.search(ln):
            fatal_or_unexpected_g4_codes.append("ORPHAN_FATAL_G4EXCEPTION")
            i += 1
        else:
            i += 1

    if n_g4_exceptions > 0 and not _RE_G4_EXCEPTION_HEADER.search(log_text):
        while len(fatal_or_unexpected_g4_codes) < n_g4_exceptions:
            fatal_or_unexpected_g4_codes.append("UNSTRUCTURED_G4EXCEPTION")
    n_fatal_or_unexpected_g4_exceptions = len(fatal_or_unexpected_g4_codes)

    n_geom_nav_1002 = sum(1 for ln in log_lines if "GeomNav1002" in ln)
    n_stuck_tracks = sum(
        1 for ln in log_lines
        if re.search(r"stuck\s+track|Track\s+stuck", ln, re.IGNORECASE)
    )
    max_pen_mm = max(
        (float(o["penetration_mm"]) for o in overlaps if o.get("penetration_mm") is not None and math.isfinite(float(o["penetration_mm"]))),
        default=0.0,
    )

    if all_looks_good and not had_problems and n_geomvol1002 == 0 and len(overlaps) == 0:
        verdict = "OVERLAP_FREE"
    elif had_problems or n_geomvol1002 > 0 or len(overlaps) > 0:
        verdict = "OVERLAPS_DETECTED"
    else:
        verdict = "INCONCLUSIVE_OR_FAILED"

    return {
        "verdict": verdict,
        "all_looks_good": bool(all_looks_good),
        "had_problems": bool(had_problems),
        "n_overlaps_parsed": len(overlaps),
        "n_geomvol1002_lines": n_geomvol1002,
        "max_penetration_mm": float(max_pen_mm),
        "overlaps": overlaps,
        "g4_exception_codes": g4_exc_codes,
        "n_g4_exceptions": int(n_g4_exceptions),
        "fatal_or_unexpected_g4_codes": fatal_or_unexpected_g4_codes,
        "n_fatal_or_unexpected_g4_exceptions": int(n_fatal_or_unexpected_g4_exceptions),
        "n_geom_nav_1002": int(n_geom_nav_1002),
        "n_stuck_tracks": int(n_stuck_tracks),
    }


def is_emulsion_cc_vertex(
    x_mm: float,
    y_mm: float,
    z_mm: float,
    pdg_ids: Sequence[int],
    statuses: Sequence[int] | None = None,
) -> bool:
    """
    Deterministic Emulsion tungsten CC nu_mu event selector (identical on Nom0 & CoShiftM27!):
      - Primary vertex lies inside nominal FASERNU-04 Tungsten Absorber:
        `z in [-2987.390, -1945.680] mm`, `x in [-115.0, +135.0] mm`, `y in [-171.0, +129.0] mm`.
      - Event has at least one final-state outgoing muon (`|pdg_id| == 13`, `status == 1` if given).
    """
    if not (
        NOMINAL_ABSORBER_ZMIN_MM <= float(z_mm) <= NOMINAL_ABSORBER_ZMAX_MM
        and NOMINAL_ABSORBER_XMIN_MM <= float(x_mm) <= NOMINAL_ABSORBER_XMAX_MM
        and NOMINAL_ABSORBER_YMIN_MM <= float(y_mm) <= NOMINAL_ABSORBER_YMAX_MM
    ):
        return False
    if statuses is not None:
        return any((abs(int(p)) == 13 and int(s) == 1) for p, s in zip(pdg_ids, statuses))
    return any(abs(int(p)) == 13 for p in pdg_ids)


def shift_vertex_z_coords(z_mm: Sequence[float] | np.ndarray, dz_vtx_mm: float) -> np.ndarray:
    """Pure-FP64 shift `z' = z + dz_vtx_mm` matching `S235ShiftVertexZAlg` byte-for-byte."""
    return np.asarray(z_mm, dtype=np.float64) + float(dz_vtx_mm)


def verify_boxback_overburden_preserved(
    z_vtx_nom_mm: Sequence[float] | np.ndarray,
    z_vtx_shifted_mm: Sequence[float] | np.ndarray,
    dz_geo_mm: float,
    *,
    z_boxback_nom_mm: float = NOMINAL_BOXBACK_ZMAX_MM,
) -> dict[str, Any]:
    z0 = np.asarray(z_vtx_nom_mm, dtype=np.float64)
    z1 = np.asarray(z_vtx_shifted_mm, dtype=np.float64)
    ob_nom = float(z_boxback_nom_mm) - z0
    ob_shf = (float(z_boxback_nom_mm) + float(dz_geo_mm)) - z1
    max_err = float(np.max(np.abs(ob_shf - ob_nom))) if z0.size > 0 else 0.0
    return {
        "n_vertices": int(z0.size),
        "dz_geo_mm": float(dz_geo_mm),
        "max_overburden_diff_mm": max_err,
        "pass_lt_1e12_mm": bool(max_err < 1.0e-12),
    }


def assert_genie_shifted_z_bounds(
    z_min_mm: float,
    z_max_mm: float,
    dz_geo_mm: float,
    *,
    tol_mm: float = 0.05,
) -> dict[str, Any]:
    """
    Fail-closed vertex-z range audit for accepted `3B-GenieCC` Emulsion CC events:
      - Nominal (`dz_geo = 0.0`): absorber `[-2987.390, -1945.680] mm` -> `[-2987.44, -1945.63]`
      - CoShiftM27 (`dz_geo = -27.0`): absorber `[-3014.390, -1972.680] mm` -> `[-3014.44, -1972.63]`
    """
    lo_exp = NOMINAL_ABSORBER_ZMIN_MM + float(dz_geo_mm) - float(tol_mm)
    hi_exp = NOMINAL_ABSORBER_ZMAX_MM + float(dz_geo_mm) + float(tol_mm)
    ok = (float(z_min_mm) >= lo_exp) and (float(z_max_mm) <= hi_exp) and (float(z_min_mm) <= float(z_max_mm))
    res = {
        "z_min_mm": float(z_min_mm),
        "z_max_mm": float(z_max_mm),
        "expected_bounds_mm": [lo_exp, hi_exp],
        "pass": bool(ok),
    }
    if not ok:
        raise RuntimeError(
            f"FAIL-CLOSED 3B-GenieCC VERTEX Z BOUNDS VIOLATION: "
            f"[{z_min_mm:.3f}, {z_max_mm:.3f}] mm outside [{lo_exp:.3f}, {hi_exp:.3f}] mm (dz_geo={dz_geo_mm:.3f})"
        )
    return res


def cleanup_tmpdir_pool_files(work_dir: Path) -> dict[str, Any]:
    """Delete ALL `HITS.root`, `RDO.root`, and `xAOD.root` files inside `work_dir` and fail-closed assert 0 left."""
    removed: list[str] = []
    for pat in ("*HITS*.root*", "*RDO*.root*", "*xAOD*.root*"):
        for fp in work_dir.rglob(pat):
            if fp.is_file() or fp.is_symlink():
                fp.unlink()
                removed.append(str(fp))
    leftovers: list[str] = []
    for pat in ("*HITS*.root*", "*RDO*.root*", "*xAOD*.root*"):
        for fp in work_dir.rglob(pat):
            if fp.exists() or fp.is_symlink():
                leftovers.append(str(fp))
    if leftovers:
        raise RuntimeError(f"FAIL-CLOSED $TMPDIR CLEANUP FAILED: leftover POOL files: {leftovers}")
    return {"n_removed": len(removed), "n_leftover": 0}


# ---------------------------------------------------------------------------
# 4. Experiment 3A: GDML Export (`G4FaserAlg.GDMLfile`) + `LCG_109` G4 Overlap Proof
# ---------------------------------------------------------------------------

def _write_overlap_athena_driver(
    script_path: Path,
    *,
    faser_version: str,
    global_tag: str,
    gdml_out: Path,
) -> None:
    """
    Write Athena 24.0.41 driver exporting live `Faser::Faser` Geant4 geometry via built-in
    `G4FaserAlg.GDMLfile` (avoiding stock `libG4FaserDebuggingTool.so` static-Geant4 `Run0041`).
    """
    dets = _detectors_for_faser_version(faser_version)
    gdml_str = str(Path(gdml_out).resolve())
    code = textwrap.dedent(f"""\
        #!/usr/bin/env python3
        import os
        import sys
        from AthenaCommon.Configurable import Configurable
        from AthenaConfiguration.Enums import BeamType, ProductionStep
        from Campaigns.Utils import Campaign
        from CalypsoConfiguration.AllConfigFlags import initConfigFlags
        from CalypsoConfiguration.DetectorConfigFlags import setupDetectorsFromList
        from CalypsoConfiguration.MainServicesConfig import MainServicesCfg
        from FaserParticleGun.FaserParticleGunConfig import FaserParticleGunCfg
        from McEventSelector.McEventSelectorConfig import McEventSelectorCfg
        from xAODEventInfoCnv.xAODEventInfoCnvConfig import EventInfoCnvAlgCfg
        from G4FaserAlg.G4FaserAlgConfig import G4FaserAlgCfg

        # G4GDMLParser::Write aborts if the output GDML file already exists.
        gdml_out = {gdml_str!r}
        if os.path.exists(gdml_out) or os.path.islink(gdml_out):
            os.unlink(gdml_out)

        Configurable.configurableRun3Behavior = 1
        flags = initConfigFlags()
        flags.Common.ProductionStep = ProductionStep.Simulation
        flags.Exec.MaxEvents = 1
        flags.Input.RunNumbers = [101310]
        flags.Input.OverrideRunNumber = True
        flags.Input.LumiBlockNumbers = [1]
        flags.Input.isMC = True
        flags.Input.MCCampaign = Campaign.Unknown
        flags.Input.TypedCollections = []
        flags.Input.MetadataItems = []
        flags.Beam.Type = BeamType.Collisions
        flags.GeoModel.Layout = "FASER"
        flags.GeoModel.FaserVersion = {faser_version!r}
        flags.IOVDb.GlobalTag = {global_tag!r}
        flags.IOVDb.DatabaseInstance = "OFLP200"
        flags.Sim.PhysicsList = "FTFP_BERT"
        flags.Sim.ReleaseGeoModel = False
        flags.addFlag("Input.InitialTimeStamp", 0)
        flags.addFlag("Sim.Gun", {{"Generator": "SingleParticle", "pid": -13, "mass": 105.6583755}})

        setupDetectorsFromList(flags, {dets!r}, toggle_geometry=True)
        flags.lock()

        cfg = MainServicesCfg(flags)
        cfg.merge(FaserParticleGunCfg(flags), sequenceName="AthBeginSeq")
        cfg.merge(McEventSelectorCfg(flags))
        cfg.merge(EventInfoCnvAlgCfg(flags, disableBeamSpot=True))
        cfg.merge(G4FaserAlgCfg(flags))
        cfg.getEventAlgo("G4FaserAlg").GDMLfile = gdml_out

        sc = cfg.run(maxEvents=1)
        sys.exit(int(sc.isFailure()))
    """)
    write_text_atomic(script_path, code)


def _write_lcg_overlap_checker_cxx(cpp_path: Path) -> None:
    """
    Write compact Geant4 C++ helper replicating `FaserVolumeDebugger::recursiveCheck`
    (deduplicated LV recursion + `CheckOverlaps` on up to `maxCopies` per LV).
    """
    code = textwrap.dedent("""\
        #include "G4GDMLParser.hh"
        #include "G4LogicalVolume.hh"
        #include "G4SystemOfUnits.hh"
        #include "G4VPhysicalVolume.hh"
        #include <iostream>
        #include <iterator>
        #include <map>
        #include <string>

        static bool recursiveCheck(G4VPhysicalVolume* topPV, int res, double tol, bool verbose, double maxCopies) {
          if (!topPV) return false;
          bool somethingOverlapped = false;
          bool hasOverlaps = topPV->CheckOverlaps(res, tol, verbose);
          if (hasOverlaps && verbose) {
            std::cerr << "ERROR Volume " << topPV->GetName() << " has overlaps." << std::endl;
          }
          somethingOverlapped |= hasOverlaps;

          std::multimap<G4LogicalVolume*, G4VPhysicalVolume*> lv2pvMap;
          G4LogicalVolume* lv = topPV->GetLogicalVolume();
          const unsigned int nDaughters = lv->GetNoDaughters();
          for (unsigned int i = 0; i < nDaughters; ++i) {
            G4VPhysicalVolume* daughterPV = lv->GetDaughter(i);
            lv2pvMap.insert({daughterPV->GetLogicalVolume(), daughterPV});
          }

          for (auto mapEl = lv2pvMap.begin(); mapEl != lv2pvMap.end(); ) {
            G4VPhysicalVolume* daughterPV = mapEl->second;
            hasOverlaps = recursiveCheck(daughterPV, res, tol, verbose, maxCopies);
            somethingOverlapped |= hasOverlaps;
            if (hasOverlaps && verbose) {
              std::cerr << "ERROR Volume " << daughterPV->GetName() << " has overlaps." << std::endl;
            }
            auto range = lv2pvMap.equal_range(mapEl->first);
            ++mapEl;
            const int n = static_cast<int>(std::distance(range.first, range.second));
            int checkEveryNth = (maxCopies > 0.0) ? static_cast<int>(n / maxCopies + 0.5) : 1;
            if (checkEveryNth <= 0) checkEveryNth = 1;
            for (int i = 1; i < n; ++i) {
              if (i % checkEveryNth == 0) {
                hasOverlaps = mapEl->second->CheckOverlaps(res, tol, verbose);
                somethingOverlapped |= hasOverlaps;
                if (hasOverlaps && verbose) {
                  std::cerr << "ERROR Volume " << mapEl->second->GetLogicalVolume()->GetName()
                            << " has overlaps." << std::endl;
                }
              }
              ++mapEl;
            }
          }
          return somethingOverlapped;
        }

        int main(int argc, char** argv) {
          if (argc < 5) {
            std::cerr << "Usage: check_gdml_overlaps <gdml> <res> <tol_mm> <max_copies>" << std::endl;
            return 2;
          }
          const std::string gdmlPath = argv[1];
          const int res = std::stoi(argv[2]);
          const double tol = std::stod(argv[3]) * mm;
          const double maxCopies = std::stod(argv[4]);
          G4GDMLParser parser;
          parser.Read(gdmlPath, false);
          G4VPhysicalVolume* world = parser.GetWorldVolume();
          if (!world) {
            std::cerr << "ERROR: G4GDMLParser::GetWorldVolume() returned null for " << gdmlPath << std::endl;
            return 3;
          }
          std::cout << "Running overlap test with parameters " << res << " " << tol << " 1" << std::endl;
          const bool hasOverlaps = recursiveCheck(world, res, tol, true, maxCopies);
          if (hasOverlaps) {
            std::cout << "Overlap check: there were problems with the geometry." << std::endl;
          } else {
            std::cout << "Overlap check: All looks good!" << std::endl;
          }
          return 0;
        }
    """)
    write_text_atomic(cpp_path, code)


def run_overlap_check_one(
    config_id: str,
    *,
    resolution: int,
    geomdb_dir: Path,
    out_dir: Path,
    calypso_install: Path,
    asetup_faser: Path,
    in_env_c: bool = False,
    tolerance_mm: float = 0.001,
    max_copies: float = 1000.0,
) -> dict[str, Any]:
    if config_id not in OVERLAP_CONFIGS:
        raise ValueError(f"Unknown overlap config_id={config_id!r}; expected one of {sorted(OVERLAP_CONFIGS)}")
    spec = OVERLAP_CONFIGS[config_id]
    t0 = time.monotonic()

    tmp_base = os.environ.get("_CONDOR_SCRATCH_DIR") or os.environ.get("TMPDIR") or "/tmp"
    work_dir = Path(tempfile.mkdtemp(prefix=f"s235_ovl_{config_id}_r{resolution}_", dir=tmp_base))
    log_dir = out_dir / "overlap_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"overlap_{config_id}_res{resolution}.log"

    try:
        geomdb_src = (geomdb_dir / spec.geomdb_filename) if spec.geomdb_filename else None
        _stage_geomdb_and_coral(work_dir, geomdb_src, calypso_install=calypso_install)
        gdml_path = work_dir / "faser_geom.gdml"
        if gdml_path.exists() or gdml_path.is_symlink():
            gdml_path.unlink()

        drv = work_dir / f"run_overlap_{config_id}.py"
        _write_overlap_athena_driver(
            drv,
            faser_version=spec.faser_version,
            global_tag=spec.global_tag,
            gdml_out=gdml_path,
        )

        # Step 1 (Env C): Export live Faser::Faser Geant4 geometry to work_dir/faser_geom.gdml
        if in_env_c:
            exp_proc = subprocess.run([sys.executable, str(drv)], cwd=work_dir, capture_output=True, text=True)
        else:
            coral_dir = str((calypso_install / "XML" / "FaserAuthentication").resolve())
            bash_cmd = textwrap.dedent(f"""\
                set -euo pipefail
                export HOME={shlex.quote(os.environ.get('HOME', str(work_dir)))}
                export USER={shlex.quote(os.environ.get('USER', 'xcheng'))}
                export TMPDIR={shlex.quote(str(work_dir))}
                export PATH="/usr/local/bin:/usr/bin:/bin"
                export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
                export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ROOT_MAX_THREADS=1
                export NUMBA_NUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
                export ATLAS_LOCAL_ROOT_BASE="/cvmfs/atlas.cern.ch/repo/ATLASLocalRootBase"
                set +eu
                source "${{ATLAS_LOCAL_ROOT_BASE}}/user/atlasLocalSetup.sh" -q
                source "${{AtlasSetup}}/scripts/asetup.sh" --input={shlex.quote(str(asetup_faser))} Athena,24.0.41
                source {shlex.quote(str(calypso_install / "setup.sh"))}
                set -eu
                export CORAL_DBLOOKUP_PATH={shlex.quote(coral_dir)}:${{CORAL_DBLOOKUP_PATH:-}}
                cd {shlex.quote(str(work_dir))}
                exec python3 {shlex.quote(str(drv))}
            """)
            exp_proc = subprocess.run(
                ["/usr/bin/env", "-i", "/bin/bash", "-c", bash_cmd],
                capture_output=True, text=True,
            )

        exp_log = exp_proc.stdout + "\n" + exp_proc.stderr
        gdml_size = int(gdml_path.stat().st_size) if gdml_path.is_file() else 0
        gdml_ok = (exp_proc.returncode == 0) and gdml_path.is_file() and (gdml_size > 10000)

        # Step 2 (Clean env -i LCG_109): Compile & execute Geant4 recursiveCheck on exported GDML
        ovl_rc = -1
        ovl_log = ""
        if gdml_ok:
            cpp_src = work_dir / "check_gdml_overlaps.cxx"
            cpp_bin = work_dir / "check_gdml_overlaps"
            _write_lcg_overlap_checker_cxx(cpp_src)
            lcg_cmd = textwrap.dedent(f"""\
                set -euo pipefail
                export HOME={shlex.quote(os.environ.get('HOME', str(work_dir)))}
                export USER={shlex.quote(os.environ.get('USER', 'xcheng'))}
                export TMPDIR={shlex.quote(str(work_dir))}
                export PATH="/usr/local/bin:/usr/bin:/bin"
                export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
                export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ROOT_MAX_THREADS=1
                export NUMBA_NUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CCACHE_DISABLE=1
                set +eu
                source {shlex.quote(LCG_CPU_VIEW_SETUP)} >/dev/null
                set -eu
                G4_PREFIX="$(geant4-config --prefix)"
                g++ -O2 $(geant4-config --cflags) -Wno-shadow {shlex.quote(str(cpp_src))} -o {shlex.quote(str(cpp_bin))} \\
                    -L"${{G4_PREFIX}}/lib64" -L"${{LCG_VIEW_DIR}}/lib" \\
                    -lG4gdml -lG4geometry -lG4materials -lG4global -lG4intercoms -lCLHEP -lxerces-c
                exec {shlex.quote(str(cpp_bin))} {shlex.quote(str(gdml_path))} {int(resolution)} {float(tolerance_mm):.6f} {float(max_copies):.1f}
            """)
            ovl_proc = subprocess.run(
                ["/usr/bin/env", "-i", "/bin/bash", "-c", lcg_cmd],
                cwd=work_dir, capture_output=True, text=True,
            )
            ovl_rc = int(ovl_proc.returncode)
            # Capture BOTH stdout (G4cout) and stderr (G4cerr / GeomVol1002)!
            ovl_log = ovl_proc.stdout + "\n" + ovl_proc.stderr
            final_rc = ovl_rc
        else:
            ovl_log = (
                f"ERROR: GDML export failed before LCG_109 overlap check "
                f"(export_rc={exp_proc.returncode}, gdml_exists={gdml_path.is_file()}, gdml_size_bytes={gdml_size})\n"
            )
            final_rc = int(exp_proc.returncode) if exp_proc.returncode != 0 else 1

        log_text = (
            "=== [Step 1: Athena 24.0.41 GDML Export] ===\n"
            + exp_log
            + "\n=== [Step 2: LCG_109 Geant4 Overlap Check] ===\n"
            + ovl_log
        )
        write_text_atomic(log_path, log_text)
        parsed = parse_g4_overlap_log(ovl_log if gdml_ok else log_text)
        cleanup_tmpdir_pool_files(work_dir)

        rec = {
            "config_id": config_id,
            "resolution": int(resolution),
            "faser_version": spec.faser_version,
            "global_tag": spec.global_tag,
            "dz_geo_mm": spec.dz_geo_mm,
            "geomdb_filename": spec.geomdb_filename,
            "description": spec.description,
            "expected_overlap_free": spec.expected_overlap_free,
            "return_code": int(final_rc),
            "export_return_code": int(exp_proc.returncode),
            "checker_return_code": int(ovl_rc),
            "gdml_size_bytes": int(gdml_size),
            "wall_sec": round(time.monotonic() - t0, 2),
            "log_path": str(log_path),
            **parsed,
            "matches_expectation": bool(
                final_rc == 0
                and gdml_ok
                and parsed["verdict"] != "INCONCLUSIVE_OR_FAILED"
                and ((parsed["verdict"] == "OVERLAP_FREE") == spec.expected_overlap_free)
            ),
        }
        write_json_atomic(log_dir / f"overlap_{config_id}_res{resolution}.json", rec)
        print(
            f"[s235_overlap] {config_id:5s} Res={resolution:6d} rc={final_rc} (gdml={gdml_size}B) | "
            f"{parsed['verdict']:17s} (n_ovl={parsed['n_overlaps_parsed']}, max_pen={parsed['max_penetration_mm']:.4f} mm) | "
            f"match={rec['matches_expectation']} ({rec['wall_sec']:.1f}s)",
            flush=True,
        )
        return rec
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def merge_overlap_matrix(out_dir: Path, *, overlap_logs_dir: Path | None = None) -> dict[str, Any]:
    """Merge Wave-1A overlap JSON results (reading `--overlap-logs-dir` or Condor EOS tmp fallback)."""
    if overlap_logs_dir is not None:
        log_dir = Path(overlap_logs_dir).resolve()
    else:
        cand_local = out_dir / "overlap_logs"
        cand_condor = DEFAULT_EOS_TMP_ROOT / "w1a_g4overlap" / "overlap_logs"
        if cand_local.is_dir() and any(cand_local.glob("overlap_*_res*.json")):
            log_dir = cand_local
        elif cand_condor.is_dir() and any(cand_condor.glob("overlap_*_res*.json")):
            log_dir = cand_condor
        else:
            log_dir = cand_local

    results: dict[str, Any] = {}
    if log_dir.is_dir():
        for jf in sorted(log_dir.glob("overlap_*_res*.json")):
            rec = json.loads(jf.read_text(encoding="utf-8"))
            key = f"{rec['config_id']}_res{rec['resolution']}"
            results[key] = rec
    all_pass = bool(results) and all(bool(r.get("matches_expectation", False)) for r in results.values())
    matrix = {
        "schema_version": "s235_g4_overlap_matrix_v1",
        "blinding_guard_version": BLINDING_GUARD_VERSION,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_logs_dir": str(log_dir),
        "n_checks": len(results),
        "all_match_expectation": all_pass,
        "checks": results,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
    }
    write_json_atomic(out_dir / "s235_g4_overlap_matrix.json", matrix)
    return matrix


# ---------------------------------------------------------------------------
# 5. Experiment 3B & Pillar 4 Full-G4 Simulation Drivers (`S235ShiftVertexZAlg`)
# ---------------------------------------------------------------------------

def _run_genie_sim_with_zshift_env_c(
    *,
    evnt_input: str,
    out_hits: str,
    geom: str,
    run_num: int,
    seg_num: int,
    skip_events: int,
    target_accepted: int,
    max_scan_events: int,
    dz_vtx_mm: float,
    seed_tag: str,
    physics_list: str = "FTFP_BERT",
) -> dict[str, Any]:
    """
    Run `3B-GenieCC` full Geant4 simulation inside Env C with deterministic Emulsion-CC filter +
    exact vertex-z shift `S235ShiftVertexZAlg` (`PyAthena.AthFilterAlgorithm`):
      - Placed FIRST in a sequential `S235GenieSimSeq` BEFORE `G4FaserAlg`, with
        `InputOverwriteCfg("McEventCollection", "BeamTruthEvent", "McEventCollection", "BeamTruthEvent_UnshiftedZ")`.
      - Accepts ONLY nominal FASERnu tungsten CC interactions (`z_orig in [-2987.390, -1945.680]`,
        `x_orig in [-115, +135]`, `y_orig in [-171, +129]`, final-state `|pdg_id| == 13`) until
        `target_accepted` (100/shard) events are simulated, guaranteeing 100% identical event
        selection for `Nom0` & `CoShiftM27` and ZERO shifting of unmoved magnets/Trench vertices!
    """
    t0 = time.monotonic()
    import ROOT
    from AthenaCommon.Configurable import Configurable
    from AthenaConfiguration.ComponentFactory import CompFactory
    from AthenaConfiguration.Enums import BeamType, ProductionStep
    from AthenaPython import PyAthena
    from AthenaPython.PyAthena import McEventCollection, StatusCode
    from Campaigns.Utils import Campaign
    from CalypsoConfiguration.AllConfigFlags import initConfigFlags
    from CalypsoConfiguration.DetectorConfigFlags import setupDetectorsFromList
    from CalypsoConfiguration.MainServicesConfig import MainServicesCfg
    from AthenaPoolCnvSvc.PoolReadConfig import PoolReadCfg
    from SGComps.AddressRemappingConfig import InputOverwriteCfg
    from xAODEventInfoCnv.xAODEventInfoCnvConfig import EventInfoCnvAlgCfg
    from G4FaserAlg.G4FaserAlgConfig import G4FaserAlgCfg, getG4FaserAlgItemList
    from OutputStreamAthenaPool.OutputStreamConfig import OutputStreamCfg
    from xAODMetaDataCnv.InfileMetaDataConfig import SetupMetaDataForStreamCfg

    try:
        from AthenaPython.PyAthena import HepMC3 as HepMC
    except ImportError:
        from AthenaPython.PyAthena import HepMC as HepMC

    class S235ShiftVertexZAlg(PyAthena.AthFilterAlgorithm):
        """Deterministic Emulsion-CC filter + exact dz_vtx_mm HepMC::GenVertex z-shifter before G4FaserAlg."""

        def __init__(
            self,
            name: str = "S235ShiftVertexZAlg",
            InputMCEventKey: str = "BeamTruthEvent_UnshiftedZ",
            OutputMCEventKey: str = "BeamTruthEvent",
            dz_vtx_mm_val: float = 0.0,
            target_accepted_val: int = 100,
        ):
            super().__init__(name=name)
            self.InputMCEventKey = InputMCEventKey
            self.OutputMCEventKey = OutputMCEventKey
            self.dz_vtx_mm = float(dz_vtx_mm_val)
            self.target_accepted = int(target_accepted_val)
            self.n_scanned = 0
            self.n_accepted = 0
            self.n_rejected = 0
            self.primary_z_min = float("+inf")
            self.primary_z_max = float("-inf")
            self.all_z_min = float("+inf")
            self.all_z_max = float("-inf")

        def execute(self):
            self.n_scanned += 1
            if self.n_accepted >= self.target_accepted:
                self.setFilterPassed(False)
                return StatusCode.Success

            incoll = self.evtStore[self.InputMCEventKey]
            inevt = incoll[0]
            ev_obj = inevt.__follow__()

            # Evaluate deterministic Emulsion tungsten CC selection on UNSHIFTED nominal coords
            verts = list(ev_obj.vertices())
            if not verts:
                self.n_rejected += 1
                self.setFilterPassed(False)
                return StatusCode.Success
            p0 = verts[0].position()
            x0, y0, z0 = float(p0.x()), float(p0.y()), float(p0.z())
            pdgs = [int(p.pdg_id()) for p in ev_obj.particles()]
            stats = [int(p.status()) for p in ev_obj.particles()]
            if not is_emulsion_cc_vertex(x0, y0, z0, pdgs, stats):
                self.n_rejected += 1
                self.setFilterPassed(False)
                return StatusCode.Success

            # Accepted Emulsion CC event: clone and shift every vertex z by exact dz_vtx_mm
            outcoll = McEventCollection()
            ROOT.SetOwnership(outcoll, False)
            outevt = HepMC.GenEvent(ev_obj)
            v_idx = 0
            for v in outevt.vertices():
                pos = v.position()
                new_z = float(pos.z()) + self.dz_vtx_mm
                v.set_position(HepMC.FourVector(float(pos.x()), float(pos.y()), new_z, float(pos.t())))
                if v_idx == 0:
                    self.primary_z_min = min(self.primary_z_min, new_z)
                    self.primary_z_max = max(self.primary_z_max, new_z)
                self.all_z_min = min(self.all_z_min, new_z)
                self.all_z_max = max(self.all_z_max, new_z)
                v_idx += 1

            outcoll.push_back(outevt)
            ROOT.SetOwnership(outevt, False)
            self.evtStore.record(outcoll, self.OutputMCEventKey, True, False)
            self.n_accepted += 1
            self.setFilterPassed(True)
            return StatusCode.Success

        def finalize(self):
            print(
                f"[S235ShiftVertexZAlg] n_scanned={self.n_scanned} n_accepted={self.n_accepted} "
                f"n_rejected={self.n_rejected} dz_vtx_mm={self.dz_vtx_mm:.4f} "
                f"primary_z_min={self.primary_z_min:.4f} primary_z_max={self.primary_z_max:.4f} "
                f"all_z_min={self.all_z_min:.4f} all_z_max={self.all_z_max:.4f}",
                flush=True,
            )
            return StatusCode.Success

    Configurable.configurableRun3Behavior = 1
    fver, gtag = _geom_to_faser_version_and_tag(geom)
    dets = _detectors_for_faser_version(fver)

    cf = initConfigFlags()
    cf.Common.ProductionStep = ProductionStep.Simulation
    cf.Common.MsgSourceLength = 30
    cf.Input.RunNumbers = [int(run_num)]
    cf.Input.OverrideRunNumber = True
    cf.Input.LumiBlockNumbers = [int(seg_num) + 1]
    cf.Input.TimeStamps = [0]
    cf.Input.isMC = True
    cf.Input.Files = [str(evnt_input)]
    cf.Input.MCCampaign = Campaign.Unknown
    cf.Input.TypedCollections = []
    cf.Input.MetadataItems = []
    cf.Exec.SkipEvents = int(skip_events)
    cf.Exec.MaxEvents = int(max_scan_events)
    cf.Output.HITSFileName = str(out_hits)
    cf.Beam.Type = BeamType.Collisions
    cf.GeoModel.Layout = "FASER"
    cf.GeoModel.FaserVersion = fver
    cf.IOVDb.GlobalTag = gtag
    cf.IOVDb.DatabaseInstance = "OFLP200"
    cf.Sim.PhysicsList = str(physics_list)
    cf.Sim.ReleaseGeoModel = False
    cf.Sim.IncludeParentsInG4Event = True
    cf.addFlag("Input.InitialTimeStamp", 0)
    setupDetectorsFromList(cf, dets, toggle_geometry=True)
    cf.lock()

    cfg = MainServicesCfg(cf)
    cfg.merge(PoolReadCfg(cf))
    cfg.merge(
        InputOverwriteCfg(
            "McEventCollection", "BeamTruthEvent",
            "McEventCollection", "BeamTruthEvent_UnshiftedZ",
        )
    )
    # Run EventInfoCnvAlgCfg unconditionally in AthAlgSeq BEFORE S235GenieSimSeq (matching
    # faser_simulate.py:272) so EventInfoTagBuilder in AthOutSeq always finds xAOD::EventInfo
    # even on events rejected by S235ShiftVertexZAlg!
    cfg.merge(EventInfoCnvAlgCfg(cf, disableBeamSpot=True))

    # Sequential gated sequence: S235ShiftVertexZAlg filters BEFORE G4FaserAlg!
    cfg.addSequence(
        CompFactory.AthSequencer("S235GenieSimSeq", Sequential=True, StopOverride=False),
        parentName="AthAlgSeq",
    )
    zshift_alg = S235ShiftVertexZAlg(
        "S235ShiftVertexZAlg",
        InputMCEventKey="BeamTruthEvent_UnshiftedZ",
        OutputMCEventKey="BeamTruthEvent",
        dz_vtx_mm_val=float(dz_vtx_mm),
        target_accepted_val=int(target_accepted),
    )
    cfg.addEventAlgo(zshift_alg, sequenceName="S235GenieSimSeq")
    cfg.merge(G4FaserAlgCfg(cf, RandomStreamName=str(seed_tag)), sequenceName="S235GenieSimSeq")

    item_list = getG4FaserAlgItemList(cf)
    # G4FaserAlg only runs when S235ShiftVertexZAlg passes (Sequential=True, StopOverride=False),
    # and AcceptAlgs=["G4FaserAlg"] also drops any G4-aborted event (matching faser_simulate.py).
    cfg.merge(
        OutputStreamCfg(
            cf, "HITS", ItemList=item_list, disableEventTag=True,
            AcceptAlgs=["G4FaserAlg"],
        )
    )
    cfg.merge(SetupMetaDataForStreamCfg(cf, "HITS", AcceptAlgs=["G4FaserAlg"]))

    sc = cfg.run(maxEvents=int(max_scan_events))
    if sc.isFailure():
        raise RuntimeError(f"3B-GenieCC G4FaserAlg failed (seed={seed_tag}, dz_vtx={dz_vtx_mm})")
    if not Path(out_hits).is_file():
        raise RuntimeError(f"3B-GenieCC succeeded but HITS file missing: {out_hits}")
    if int(zshift_alg.n_accepted) != int(target_accepted):
        raise RuntimeError(
            f"FAIL-CLOSED 3B-GenieCC ACCEPTED COUNT MISMATCH: accepted={zshift_alg.n_accepted} "
            f"!= target={target_accepted} (scanned={zshift_alg.n_scanned}, skip={skip_events})"
        )

    z_check = assert_genie_shifted_z_bounds(
        zshift_alg.primary_z_min, zshift_alg.primary_z_max, float(dz_vtx_mm)
    )
    return {
        "n_scanned": int(zshift_alg.n_scanned),
        "n_accepted": int(zshift_alg.n_accepted),
        "n_rejected": int(zshift_alg.n_rejected),
        "dz_vtx_mm": float(dz_vtx_mm),
        "primary_z_min_mm": float(zshift_alg.primary_z_min),
        "primary_z_max_mm": float(zshift_alg.primary_z_max),
        "all_z_min_mm": float(zshift_alg.all_z_min),
        "all_z_max_mm": float(zshift_alg.all_z_max),
        "z_bounds_check": z_check,
        "wall_sec": round(time.monotonic() - t0, 2),
    }


def _run_particlegun_sim_env_c(
    *,
    sim_kind: str,
    out_hits: str,
    geom: str,
    run_num: int,
    seg_num: int,
    nevents: int,
    seed_tag: str,
    sim_cfg: Mapping[str, Any],
    fieldmap_datapath: str = "",
    physics_list: str = "FTFP_BERT",
) -> dict[str, Any]:
    t0 = time.monotonic()
    if sim_kind == "mfis_gen":
        verify_ext260_fieldmap_datapath(fieldmap_datapath, require_ext260=True)
    elif fieldmap_datapath:
        verify_ext260_fieldmap_datapath(fieldmap_datapath, require_ext260=True)

    from AthenaCommon.Configurable import Configurable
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
    fver, gtag = _geom_to_faser_version_and_tag(geom)
    dets = _detectors_for_faser_version(fver)

    cf = initConfigFlags()
    cf.Exec.MaxEvents = int(nevents)
    cf.Exec.SkipEvents = int(seg_num) * int(nevents)
    cf.Common.ProductionStep = ProductionStep.Simulation
    cf.Common.MsgSourceLength = 30
    cf.Input.RunNumbers = [int(run_num)]
    cf.Input.OverrideRunNumber = True
    cf.Input.LumiBlockNumbers = [int(seg_num) + 1]
    cf.Input.isMC = True
    cf.Input.MCCampaign = Campaign.Unknown
    cf.Input.TypedCollections = []
    cf.Input.MetadataItems = []
    cf.IOVDb.DatabaseInstance = "OFLP200"
    cf.Output.HITSFileName = str(out_hits)
    cf.Beam.Type = BeamType.Collisions
    cf.GeoModel.Layout = "FASER"
    cf.GeoModel.FaserVersion = fver
    cf.IOVDb.GlobalTag = gtag
    cf.Sim.PhysicsList = str(physics_list)
    cf.Sim.ReleaseGeoModel = False
    cf.Sim.IncludeParentsInG4Event = True
    cf.addFlag("Input.InitialTimeStamp", 0)
    cf.addFlag("Sim.Gun", {"Generator": "SingleParticle"})

    if sim_kind == "pg_3b":
        sampler = str(sim_cfg["sampler"])
        min_e = float(sim_cfg["min_e_gev"])
        max_e = float(sim_cfg["max_e_gev"])
        if sampler == "const":
            e_samp = PG.ConstSampler(max_e * GeV)
        elif sampler == "log":
            e_samp = PG.LogSampler(min_e * GeV, max_e * GeV)
        else:
            e_samp = PG.UniformSampler(min_e * GeV, max_e * GeV)
        sg_dict: dict[str, Any] = {
            "Generator": "SingleParticle",
            "pid": {-13, 13},
            "mass": 105.6583755,
            "randomSeed": str(seed_tag),
            "z": float(sim_cfg["zpos_mm"]),
            "radius": float(sim_cfg["radius_mm"]),
            "theta": PG.GaussianSampler(0, float(sim_cfg["angle_rad"]), oneside=True),
            "phi": [0, 2 * pi],
            "energy": e_samp,
        }
    elif sim_kind == "mfis_gen":
        st = sim_cfg["stratum"]
        sg_dict = {
            "Generator": "SingleParticle",
            "pid": {-13, 13},
            "mass": 105.6583755,
            "randomSeed": str(seed_tag),
            "z": float(st["zpos_mm"]),
            "energy": PG.LogSampler(float(st["min_e_gev"]) * GeV, float(st["max_e_gev"]) * GeV),
        }
        if st["pos_mode"] == "rect":
            sg_dict["x"] = [float(st["x_min_mm"]), float(st["x_max_mm"])]
            sg_dict["y"] = [float(st["y_min_mm"]), float(st["y_max_mm"])]
        else:
            sg_dict["radius"] = [float(st["r_min_mm"]), float(st["r_max_mm"])]
            sg_dict["x"] = float(st["xpos_mm"])
            sg_dict["y"] = float(st["ypos_mm"])
        if st["ang_mode"] == "box":
            import ROOT
            box_path = Path(out_hits).parent / "ang_unit_box.root"
            fb = ROOT.TFile.Open(str(box_path), "RECREATE")
            hb = ROOT.TH2D("h2_unit_box", "unit box", 1, -1.0, 1.0, 1, -1.0, 1.0)
            hb.SetBinContent(1, 1, 1.0)
            hb.SetEntries(1)
            hb.Write()
            fb.Close()
            parts = [
                str(box_path), "h2_unit_box",
                str(st["half_tx_rad"]), str(st["half_ty_rad"]),
                str(st["tx0_rad"]), str(st["ty0_rad"]),
            ]
            sg_dict["ang_distr"] = ":".join(parts)
            sg_dict["theta_x"] = PG.TH2Sampler(*parts)
            sg_dict["theta_y"] = None
        else:
            sg_dict["theta"] = PG.GaussianSampler(0, float(st["sigma_theta_rad"]), oneside=True)
            sg_dict["phi"] = [0, 2 * pi]
    elif sim_kind == "calonu_nh_gen":
        pid = int(sim_cfg["nh_pid"])
        if pid not in NH_SPECIES_MASS_MEV:
            raise ValueError(f"Unsupported nh_pid={pid}; expected one of {sorted(NH_SPECIES_MASS_MEV)}")
        z_launch = float(sim_cfg.get("zpos_mm", -3050.0))
        sg_dict = {
            "Generator": "SingleParticle",
            "pid": pid,
            "mass": NH_SPECIES_MASS_MEV[pid],
            "randomSeed": str(seed_tag),
            "x": 0.0,
            "y": 0.0,
            "z": z_launch,
            "radius": [0.0, 110.0],
            "theta": PG.GaussianSampler(0, 0.005, oneside=True),
            "phi": [0, 2 * pi],
            "energy": PG.LogSampler(100.0 * GeV, 3000.0 * GeV),
        }
    else:
        raise ValueError(f"Unsupported sim_kind={sim_kind!r}")

    cf.Sim.Gun = sg_dict
    setupDetectorsFromList(cf, dets, toggle_geometry=True)
    cf.lock()

    cfg = MainServicesCfg(cf)
    for sub in (
        FaserParticleGunCfg(cf),
        McEventSelectorCfg(cf),
        EventInfoCnvAlgCfg(cf, disableBeamSpot=True),
        G4FaserAlgCfg(cf, RandomStreamName=str(seed_tag)),
        OutputStreamCfg(cf, "HITS", ItemList=getG4FaserAlgItemList(cf), disableEventTag=True, AcceptAlgs=["G4FaserAlg"]),
        SetupMetaDataForStreamCfg(cf, "HITS", AcceptAlgs=["G4FaserAlg"]),
    ):
        cfg.merge(sub)
    sc = cfg.run()
    if sc.isFailure():
        raise RuntimeError(f"ParticleGun sim_kind={sim_kind} G4FaserAlg failed (seed={seed_tag})")
    if not Path(out_hits).is_file():
        raise RuntimeError(f"ParticleGun sim_kind={sim_kind} succeeded but HITS missing: {out_hits}")
    return {"sim_kind": sim_kind, "nevents": int(nevents), "seed_tag": str(seed_tag), "wall_sec": round(time.monotonic() - t0, 2)}


# ---------------------------------------------------------------------------
# 6. Job Manifest Builders (Wave 1A Overlap, Wave 1B Exp 3B, Wave 4A MFIS+CaloNuNH)
# ---------------------------------------------------------------------------

def build_wave1a_overlap_jobs() -> list[dict[str, Any]]:
    """Wave 1A: 8 primary configs (`G4-1..G4-6`) at Res=10k + 5 zero-overlap configs at Res=100k = 13 jobs."""
    jobs: list[dict[str, Any]] = []
    for cid, spec in OVERLAP_CONFIGS.items():
        if cid == "G4-6b":
            continue
        jobs.append({
            "job_id": f"s235_ovl_{cid.replace('-', '_')}_r10k",
            "config_id": cid,
            "resolution": 10000,
            "faser_version": spec.faser_version,
            "geomdb_filename": spec.geomdb_filename or "",
        })
        if spec.run_high_res_100k:
            jobs.append({
                "job_id": f"s235_ovl_{cid.replace('-', '_')}_r100k",
                "config_id": cid,
                "resolution": 100000,
                "faser_version": spec.faser_version,
                "geomdb_filename": spec.geomdb_filename or "",
            })
    return jobs


def build_wave1b_3b_jobs(*, genie_evnt_path: str = DEFAULT_GENIE_EVNT_EOS) -> list[dict[str, Any]]:
    """
    Wave 1B (Experiment 3B — 128 total jobs, paired seeds across Nom0 [G4-1] vs CoShiftM27 [G4-4]):
      - `3B-FullDet`    : 2 geoms x 20 shards x 100 ev = 40 jobs
                          -> Schema 23401 vault `s235_3B_FullDet_{Nom0,CoShiftM27}`
      - `3B-TargetExit` : 2 geoms x 24 shards x 100 ev = 48 jobs
                          -> Schema 23401 vault `s235_3B_TargetExit_{Nom0,CoShiftM27}` AND
                             Schema 23301 vault `s235_3b_target_exit_{nom0,coshift_m27}_rich`
      - `3B-GenieCC`    : 2 geoms x 20 shards x 100 accepted Emulsion-CC ev = 40 jobs
                          -> Schema 23301 vault `s235_3b_genie_cc_{nom0,coshift_m27}_rich`
    """
    jobs: list[dict[str, Any]] = []
    geom_modes = (
        ("Nom0", "nom0", 0.000, "", "matmap_fasernu04_dz_0000.json", 900),
        ("CoShiftM27", "coshift_m27", -27.000, "geomDB_G4_4_coshift_m27.sqlite", "matmap_fasernu04_dz_m2700.json", 901),
    )

    # 1. 3B-FullDet: 5 shards each of 30, 100, 500 GeV + 5 shards logE [15, 2000] = 20 shards/geom
    fulldet_slices = (
        ("e30", "const", 30.0, 30.0, 5, 295101),
        ("e100", "const", 100.0, 100.0, 5, 295102),
        ("e500", "const", 500.0, 500.0, 5, 295103),
        ("logE", "log", 15.0, 2000.0, 5, 295104),
    )
    for glbl, _gsnk, dz_geo, gdb_fn, mat_fn, cfg_base in geom_modes:
        sh_idx = 0
        for elbl, samp, emin, emax, n_sh, run_id in fulldet_slices:
            for k in range(n_sh):
                seed_tag = f"S235_3B_FullDet_{elbl}_{k:03d}"
                jobs.append({
                    "job_id": f"s235_3b_fulldet_{glbl}_{elbl}_s{k:02d}",
                    "campaign": "3B-FullDet",
                    "geom_label": glbl,
                    "config_id": cfg_base + 10,
                    "config_name": f"3B_FullDet_{glbl}",
                    "vault_group_234": f"s235_3b_fulldet_{glbl}",
                    "vault_group_233": "",
                    "sim_kind": "pg_3b",
                    "geom": "TI12MC04",
                    "dz_geo_mm": dz_geo,
                    "geomdb_filename": gdb_fn,
                    "matmap_filename": mat_fn,
                    "run": run_id,
                    "segment": k,
                    "file_seq": sh_idx,
                    "nevents": 100,
                    "seed_tag": seed_tag,
                    "dataset_id": 8100 + sh_idx,
                    "sample_kind": 8,
                    "use_ext260": False,
                    "sim_cfg": {
                        "sampler": samp, "min_e_gev": emin, "max_e_gev": emax,
                        "zpos_mm": -3990.0, "radius_mm": -95.0, "angle_rad": 0.025,
                    },
                })
                sh_idx += 1

    # 2. 3B-TargetExit: 4 shards each of 10, 30, 140, 400 GeV + 8 shards logE [10, 2000] = 24 shards/geom
    tgtexit_slices = (
        ("e10", "const", 10.0, 10.0, 4, 295201),
        ("e30", "const", 30.0, 30.0, 4, 295202),
        ("e140", "const", 140.0, 140.0, 4, 295203),
        ("e400", "const", 400.0, 400.0, 4, 295204),
        ("logE", "log", 10.0, 2000.0, 8, 295205),
    )
    for glbl, gsnk, dz_geo, gdb_fn, mat_fn, cfg_base in geom_modes:
        z_launch = NOMINAL_BOXBACK_ZMAX_MM + dz_geo + TARGET_EXIT_OFFSET_MM  # -1923.68 / -1950.68
        sh_idx = 0
        for elbl, samp, emin, emax, n_sh, run_id in tgtexit_slices:
            for k in range(n_sh):
                seed_tag = f"S235_3B_TargetExit_{elbl}_{k:03d}"
                jobs.append({
                    "job_id": f"s235_3b_tgtexit_{glbl}_{elbl}_s{k:02d}",
                    "campaign": "3B-TargetExit",
                    "geom_label": glbl,
                    "config_id": cfg_base + 20,
                    "config_name": f"3B_TargetExit_{glbl}",
                    "vault_group_234": f"s235_3b_tgtexit_{glbl}_s234",
                    "vault_group_233": f"s235_3b_tgtexit_{glbl}_s233",
                    "sim_kind": "pg_3b",
                    "geom": "TI12MC04",
                    "dz_geo_mm": dz_geo,
                    "geomdb_filename": gdb_fn,
                    "matmap_filename": mat_fn,
                    "run": run_id,
                    "segment": k,
                    "file_seq": sh_idx,
                    "nevents": 100,
                    "seed_tag": seed_tag,
                    "dataset_id": 8200 + sh_idx,
                    "sample_kind": 8,
                    "use_ext260": False,
                    "sim_cfg": {
                        "sampler": samp, "min_e_gev": emin, "max_e_gev": emax,
                        "zpos_mm": z_launch, "radius_mm": -95.0, "angle_rad": 0.025,
                    },
                })
                sh_idx += 1

    # 3. 3B-GenieCC: 20 shards x 100 accepted Emulsion-CC events/geom (disjoint 2500-ev EVNT windows!)
    evnt_url = to_xrootd_url(str(genie_evnt_path))
    for glbl, gsnk, dz_geo, gdb_fn, mat_fn, cfg_base in geom_modes:
        for k in range(20):
            seed_tag = f"S235_3B_GenieCC_s{k:03d}"
            jobs.append({
                "job_id": f"s235_3b_geniecc_{glbl}_s{k:02d}",
                "campaign": "3B-GenieCC",
                "geom_label": glbl,
                "config_id": cfg_base + 30,
                "config_name": f"3B_GenieCC_{glbl}",
                "vault_group_234": "",
                "vault_group_233": f"s235_3b_geniecc_{glbl}_s233",
                "sim_kind": "genie_cc",
                "geom": "TI12MC04",
                "dz_geo_mm": dz_geo,
                "geomdb_filename": gdb_fn,
                "matmap_filename": mat_fn,
                "run": 295300,
                "segment": k,
                "file_seq": k,
                "skip": k * GENIE_CC_SCAN_WINDOW_PER_SHARD,
                "nevents": 100,
                "max_scan_events": GENIE_CC_SCAN_WINDOW_PER_SHARD,
                "seed_tag": seed_tag,
                "evnt_input": evnt_url,
                "dataset_id": 8300 + k,
                "sample_kind": 1,
                "use_ext260": False,
                "sim_cfg": {"dz_vtx_mm": dz_geo},
            })

    return jobs


def build_wave4a_mfis_calonu_jobs() -> list[dict[str, Any]]:
    """
    Pillar 4 Full-G4 Co-Shifted `-27.000 mm` Simulation (200 total shards -> Schema 23301):
      - `mc_mfis` (`20` shards: `15` `TI12MC04 G4-4` + `5` `TI12MCCaloNu G4-4b` x `2,000` ev, `ext260` 105x105!)
      - `mc_calonu_nh` (`180` micro-shards x `80` ev = `14,400` gen on `TI12MCCaloNu G4-4b`)
    """
    jobs: list[dict[str, Any]] = []
    dz_geo = -27.000
    gdb_fn = "geomDB_G4_4_coshift_m27.sqlite"
    mat_fn = "matmap_fasernu04_dz_m2700.json"

    seg_nh = 0
    for sp_name, pid, n_sh in CALONU_NH_MICROSHARD_SPEC:
        for k in range(n_sh):
            seed_tag = f"S235_CaloNuNH_{sp_name}_j{k:03d}"
            jobs.append({
                "job_id": f"s235_calonu_nh_{sp_name}_j{k:03d}",
                "campaign": "P4-CaloNuNH",
                "geom_label": "CoShiftM27",
                "config_id": 950,
                "config_name": "P4_CaloNuNH_CoShiftM27",
                "vault_group_234": "",
                "vault_group_233": "s235_mc_calonu_nh_rich",
                "sim_kind": "calonu_nh_gen",
                "geom": "TI12MCCaloNu",
                "dz_geo_mm": dz_geo,
                "geomdb_filename": gdb_fn,
                "matmap_filename": mat_fn,
                "run": 294010,
                "segment": seg_nh,
                "file_seq": seg_nh,
                "nevents": CALONU_NH_EVENTS_PER_SHARD,
                "seed_tag": seed_tag,
                "dataset_id": 5010,
                "sample_kind": 10,
                "use_ext260": False,
                "sim_cfg": {"nh_pid": pid, "zpos_mm": -3050.0 + dz_geo},
            })
            seg_nh += 1

    for glbl, run_id, geom, units_key, dsid in (
        ("mc04", 294002, "TI12MC04", "units_mc04", 5002),
        ("calonu", 294003, "TI12MCCaloNu", "units_cn", 5003),
    ):
        seg_mf = 0
        for st in S235_MFIS_STRATA_SPEC:
            for _ in range(int(st[units_key])):
                seed_tag = f"S235_MFIS_{glbl}_s{st['stratum_id']}_seg{seg_mf:03d}"
                jobs.append({
                    "job_id": f"s235_mfis_{glbl}_s{st['stratum_id']}_seg{seg_mf:03d}",
                    "campaign": "P4-MFIS",
                    "geom_label": "CoShiftM27",
                    "config_id": 960,
                    "config_name": "P4_MFIS_CoShiftM27",
                    "vault_group_234": "",
                    "vault_group_233": "s235_mc_mfis_rich",
                    "sim_kind": "mfis_gen",
                    "geom": geom,
                    "dz_geo_mm": dz_geo,
                    "geomdb_filename": gdb_fn,
                    "matmap_filename": mat_fn,
                    "run": run_id,
                    "segment": seg_mf,
                    "file_seq": seg_mf,
                    "nevents": 2000,
                    "seed_tag": seed_tag,
                    "dataset_id": dsid,
                    "sample_kind": 9,
                    "use_ext260": True,
                    "sim_cfg": {"stratum": dict(st)},
                })
                seg_mf += 1

    return jobs


# ---------------------------------------------------------------------------
# 7. Single-Shard End-to-End Sim -> Digi -> Reco Worker (`--mode sim_worker`)
# ---------------------------------------------------------------------------

def _run_sim_step_only_in_env_c(args: argparse.Namespace) -> int:
    """Child Env C process executing ONLY the G4 sim step so parent captures & audits full G4 log!"""
    job = json.loads(Path(args.job_json).read_text(encoding="utf-8"))
    hits_path = Path(args.out_hits).resolve()
    sim_res_json = Path(args.out_sim_res_json).resolve()
    sim_kind = str(job["sim_kind"])
    if sim_kind == "genie_cc":
        res = _run_genie_sim_with_zshift_env_c(
            evnt_input=str(job["evnt_input"]),
            out_hits=str(hits_path),
            geom=str(job["geom"]),
            run_num=int(job["run"]),
            seg_num=int(job["segment"]),
            skip_events=int(job.get("skip", 0)),
            target_accepted=int(job["nevents"]),
            max_scan_events=int(job.get("max_scan_events", GENIE_CC_SCAN_WINDOW_PER_SHARD)),
            dz_vtx_mm=float(job["sim_cfg"]["dz_vtx_mm"]),
            seed_tag=str(job["seed_tag"]),
        )
    else:
        res = _run_particlegun_sim_env_c(
            sim_kind=sim_kind,
            out_hits=str(hits_path),
            geom=str(job["geom"]),
            run_num=int(job["run"]),
            seg_num=int(job["segment"]),
            nevents=int(job["nevents"]),
            seed_tag=str(job["seed_tag"]),
            sim_cfg=job["sim_cfg"],
            fieldmap_datapath=str(args.fieldmap_datapath or ""),
        )
    write_json_atomic(sim_res_json, res)
    return 0


def run_sim_worker_in_env_c(args: argparse.Namespace) -> int:
    """
    Execute one full-G4 shard inside active Env C (`Athena,24.0.41` + `92edaf0d` stock):
      1. Stage `data/geomDB/geomDB_sqlite` (absent for `Nom0`) inside isolated `$TMPDIR`.
      2. Run G4 sim in child subprocess (`_sim_step_only`), capturing FULL `sim.log`, and
         FAIL-CLOSED assert `n_fatal_or_unexpected_g4_exceptions == 0`, `n_geom_nav_1002 == 0`,
         `n_stuck_tracks == 0`, and `ext260 (105x105)` verification for `mfis_gen`!
      3. Run `faser_digi.py` with the exact same `data/geomDB/geomDB_sqlite` -> `RDO.root`,
         deleting `HITS.root` immediately!
      4. Reconstruct RDO into Schema `23401` (`s235_direct_geomodel_reco.py`) and/or Schema `23301`
         (`s235_retrack_rich_ift.py`), auditing reco logs (`GeometryRotation is: true`,
         `Post-build material audit PASSED`, `ext260`), then delete `RDO.root` & assert 0 POOL files left!
    """
    job = json.loads(Path(args.job_json).read_text(encoding="utf-8"))
    calypso_inst = Path(args.calypso_install).resolve()
    geomdb_dir = Path(args.geomdb_dir).resolve()
    matmap_dir = Path(args.matmap_dir).resolve()
    out_audit = Path(args.out_audit_json).resolve()
    out_234 = Path(args.out_root_234).resolve() if args.out_root_234 else None
    out_233 = Path(args.out_root_233).resolve() if args.out_root_233 else None

    tmp_base = os.environ.get("_CONDOR_SCRATCH_DIR") or os.environ.get("TMPDIR") or "/tmp"
    work_dir = Path(tempfile.mkdtemp(prefix=f"s235_sim_{job['job_id']}_", dir=tmp_base))
    t0 = time.monotonic()

    os.environ.pop("S233_ACTS_IFT_ZSHIFT_MM", None)
    os.environ.pop("S233_ALLOW_REMAP_SKIP_PASSIVE", None)

    try:
        gdb_fn = str(job.get("geomdb_filename") or "").strip()
        geomdb_src = (geomdb_dir / gdb_fn) if gdb_fn else None
        _stage_geomdb_and_coral(work_dir, geomdb_src, calypso_install=calypso_inst)

        hits_name = f"FaserMC-S235-{int(job['run']):06d}-{int(job['segment']):05d}-HITS.root"
        hits_path = work_dir / hits_name
        sim_res_json = work_dir / "sim_res.json"

        # Step 1: Full G4 simulation in child process so full stdout+stderr is audited fail-closed!
        sim_cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--mode", "_sim_step_only",
            "--job-json", str(Path(args.job_json).resolve()),
            "--out-hits", str(hits_path),
            "--out-sim-res-json", str(sim_res_json),
        ]
        if args.fieldmap_datapath:
            sim_cmd.extend(["--fieldmap-datapath", str(args.fieldmap_datapath)])
        sim_proc = subprocess.run(sim_cmd, cwd=work_dir, capture_output=True, text=True)
        sim_log = sim_proc.stdout + "\n" + sim_proc.stderr
        if sim_proc.returncode != 0:
            raise RuntimeError(f"G4 sim step failed (rc={sim_proc.returncode}):\n{sim_log[-3000:]}")
        sim_log_audit = parse_g4_overlap_log(sim_log)
        if (
            sim_log_audit["n_fatal_or_unexpected_g4_exceptions"] > 0
            or sim_log_audit["n_geom_nav_1002"] > 0
            or sim_log_audit["n_stuck_tracks"] > 0
        ):
            raise RuntimeError(
                f"FAIL-CLOSED G4 SIM HEALTH AUDIT FAILED [{job['job_id']}]: "
                f"fatalOrUnexpectedG4Exception={sim_log_audit['n_fatal_or_unexpected_g4_exceptions']} "
                f"(codes={sim_log_audit['fatal_or_unexpected_g4_codes']}), "
                f"totalG4Exception={sim_log_audit['n_g4_exceptions']} "
                f"(codes={sim_log_audit['g4_exception_codes']}), "
                f"GeomNav1002={sim_log_audit['n_geom_nav_1002']}, "
                f"stuckTracks={sim_log_audit['n_stuck_tracks']}"
            )
        ext260_in_sim = "PathResolver verified ext260 (105x105) field map" in sim_log
        if bool(job.get("use_ext260", False)) and not ext260_in_sim:
            raise RuntimeError(f"FAIL-CLOSED: ext260 (105x105) confirmation missing in sim.log [{job['job_id']}]!")
        sim_res = json.loads(sim_res_json.read_text(encoding="utf-8"))

        for pfc in work_dir.glob("PoolFileCatalog.xml*"):
            pfc.unlink()

        # Step 2: Digitization inside exact same work_dir (same data/geomDB/geomDB_sqlite!)
        digi_bin = calypso_inst / "bin" / "faser_digi.py"
        if not digi_bin.is_file():
            raise FileNotFoundError(f"Missing faser_digi.py at {digi_bin}")
        digi_proc = subprocess.run(
            [sys.executable, str(digi_bin), str(hits_path), "--geom", str(job["geom"])],
            cwd=work_dir, capture_output=True, text=True,
        )
        digi_log = digi_proc.stdout + "\n" + digi_proc.stderr
        if digi_proc.returncode != 0:
            raise RuntimeError(f"faser_digi.py failed:\n{digi_log[-2500:]}")
        if hits_path.exists():
            hits_path.unlink()
        for pfc in work_dir.glob("PoolFileCatalog.xml*"):
            pfc.unlink()

        rdo_cands = sorted(work_dir.glob("*-RDO.root"))
        if not rdo_cands:
            raise RuntimeError(f"faser_digi.py succeeded but no *-RDO.root found in {work_dir}")
        rdo_path = rdo_cands[0]

        matmap_path = matmap_dir / str(job["matmap_filename"])
        if not matmap_path.is_file():
            raise FileNotFoundError(f"Missing companion rotated material map: {matmap_path}")

        reco_reports: dict[str, Any] = {}

        # Step 3a: Schema 23401 reconstruction (`s235_direct_geomodel_reco.py`)
        if out_234 is not None and args.reco_234_script:
            cmd234 = [
                sys.executable, str(args.reco_234_script),
                "--input-mode", "mc_rdo",
                "--geom", str(job["geom"]),
                "--expected-dz-geo-mm", f"{float(job['dz_geo_mm']):.6f}",
                "--material-map", str(matmap_path),
                "--ift-env-margin-mm", "7.0",
                "--out-root", str(out_234),
                "--run-iov-id", str(int(job["run"])),
                "--dataset-id", str(int(job.get("dataset_id", 0))),
                "--sample-kind", str(int(job.get("sample_kind", 8))),
                "--stream-tag", "0",
                "--config-id", str(int(job.get("config_id", 0))),
                "--config-name", str(job.get("config_name", f"{job['campaign']}_{job['geom_label']}")),
                "--disable-pre-ckf-gate",
                "--inputs", str(rdo_path),
            ]
            if geomdb_src is not None:
                cmd234.extend(["--geom-sqlite", str(geomdb_src)])
            p234 = subprocess.run(cmd234, cwd=work_dir, capture_output=True, text=True)
            log234 = p234.stdout + "\n" + p234.stderr
            if p234.returncode != 0:
                raise RuntimeError(f"s235_direct_geomodel_reco.py failed:\n{log234[-2500:]}")
            if "GeometryRotation is: true" not in log234 or "Post-build material audit PASSED" not in log234:
                raise RuntimeError(f"FAIL-CLOSED RECO-234 LOG AUDIT FAILED [{job['job_id']}]!")
            reco_reports["schema_23401"] = {"out_root": str(out_234), "ok": out_234.is_file()}

        # Step 3b: Schema 23301 reconstruction (`s235_retrack_rich_ift.py`)
        if out_233 is not None and args.reco_233_script:
            cmd233 = [
                sys.executable, str(args.reco_233_script),
                "--input-mode", "mc_rdo",
                "--geom", str(job["geom"]),
                "--expected-dz-geo-mm", f"{float(job['dz_geo_mm']):.6f}",
                "--material-map", str(matmap_path),
                "--ift-env-margin-mm", "7.0",
                "--out-rich-root", str(out_233),
                "--run-iov-id", str(int(job["run"])),
                "--disable-pre-ckf-gate",
                "--inputs", str(rdo_path),
            ]
            if geomdb_src is not None:
                cmd233.extend(["--geom-sqlite", str(geomdb_src)])
            if args.fieldmap_datapath:
                cmd233.extend(["--fieldmap-datapath", str(args.fieldmap_datapath)])
            p233 = subprocess.run(cmd233, cwd=work_dir, capture_output=True, text=True)
            log233 = p233.stdout + "\n" + p233.stderr
            if p233.returncode != 0:
                raise RuntimeError(f"s235_retrack_rich_ift.py failed:\n{log233[-2500:]}")
            if "GeometryRotation is: true" not in log233 or "Post-build material audit PASSED" not in log233:
                raise RuntimeError(f"FAIL-CLOSED RECO-233 LOG AUDIT FAILED [{job['job_id']}]!")
            if bool(job.get("use_ext260", False)) and ("ext260" not in log233 and "105x105" not in log233):
                raise RuntimeError(f"FAIL-CLOSED: ext260 confirmation missing in reco233 log [{job['job_id']}]!")
            reco_reports["schema_23301"] = {"out_rich_root": str(out_233), "ok": out_233.is_file()}

        clean_stat = cleanup_tmpdir_pool_files(work_dir)
        audit = {
            "schema_version": "s235_g4_sim_shard_audit_v1",
            "blinding_guard_version": BLINDING_GUARD_VERSION,
            "job_id": job["job_id"],
            "campaign": job["campaign"],
            "geom_label": job["geom_label"],
            "geom": job["geom"],
            "dz_geo_mm": float(job["dz_geo_mm"]),
            "seed_tag": job["seed_tag"],
            "sim": sim_res,
            "sim_log_audit": {
                "n_fatal_or_unexpected_g4_exceptions": sim_log_audit["n_fatal_or_unexpected_g4_exceptions"],
                "fatal_or_unexpected_g4_codes": sim_log_audit["fatal_or_unexpected_g4_codes"],
                "n_g4_exceptions": sim_log_audit["n_g4_exceptions"],
                "g4_exception_codes": sim_log_audit["g4_exception_codes"],
                "n_geom_nav_1002": sim_log_audit["n_geom_nav_1002"],
                "n_stuck_tracks": sim_log_audit["n_stuck_tracks"],
                "ext260_verified_in_sim": bool(ext260_in_sim),
            },
            "reco": reco_reports,
            "tmpdir_cleanup": clean_stat,
            "zero_pool_files_left": clean_stat["n_leftover"] == 0,
            "wall_sec": round(time.monotonic() - t0, 2),
            "blinding_leaked_data_2526": 0,
            "data_2526_sr_rows": 0,
            "status": "ok",
        }
        write_json_atomic(out_audit, audit)
        return 0
    finally:
        try:
            cleanup_tmpdir_pool_files(work_dir)
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 8. 1-Core Vault Mergers (`--mode merge_3b` & `--mode merge_mfis_calonu`)
# ---------------------------------------------------------------------------

def _to_u8(val: Any) -> int:
    """Safely decode PyROOT Char_t/UChar_t (`'\\x00'`/`b'\\x00'`/int) to unsigned int8."""
    if isinstance(val, (bytes, bytearray)):
        return int(val[0]) if len(val) > 0 else 0
    if isinstance(val, str):
        return ord(val[0]) if len(val) > 0 else 0
    return int(val) & 0xFF


def _merge_s233_rich_shards_one_core(
    shard_paths: Sequence[Path],
    out_vault: Path,
    *,
    expected_dz_geo_mm: float,
) -> dict[str, Any]:
    """
    1-core `hadd -f509 -n 100` + `(run_iov_id, wafer_hash)` dedup of `s233_wafer_frames` +
    Schema 23301 2-tree & geometry audit (`s233_rich_ift`, `s233_wafer_frames`).
    """
    import ROOT
    ROOT.ROOT.DisableImplicitMT()

    raw_paths = sorted(Path(p).resolve() for p in shard_paths)
    if not raw_paths:
        raise FileNotFoundError(f"Zero compacted Schema 23301 shards supplied for {out_vault.name}!")
    for sp in raw_paths:
        if not (sp.is_file() and sp.stat().st_size > 0):
            raise FileNotFoundError(f"FAIL-CLOSED: Missing or zero-byte Schema 23301 shard: {sp}")
    valid_shards = raw_paths

    out_vault.parent.mkdir(parents=True, exist_ok=True)
    tmp_raw = out_vault.with_name(f".{out_vault.name}.hadd.{os.getpid()}.tmp")
    tmp_final = out_vault.with_name(f".{out_vault.name}.final.{os.getpid()}.tmp")
    list_f = out_vault.with_name(f".{out_vault.stem}.hadd_list.{os.getpid()}.txt")
    hadd_env = dict(os.environ)
    hadd_env["ROOT_MAX_THREADS"] = "1"
    hadd_env["OMP_NUM_THREADS"] = "1"
    try:
        if len(valid_shards) == 1:
            shutil.copy2(valid_shards[0], tmp_raw)
        else:
            list_f.write_text("".join(f"{p}\n" for p in valid_shards), encoding="utf-8")
            cmd = ["hadd", "-f509", "-n", "100", str(tmp_raw), f"@{list_f}"]
            proc = subprocess.run(cmd, env=hadd_env, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"hadd -f509 failed for {out_vault.name}: {proc.stderr[-1500:]}")

        # Deduplicate s233_wafer_frames by (run_iov_id, wafer_hash) and verify Schema 23301 + 0 SR
        fin = ROOT.TFile.Open(str(tmp_raw), "READ")
        if not fin or fin.IsZombie():
            raise RuntimeError(f"Cannot open hadd output {tmp_raw}")
        zstd9 = ROOT.CompressionSettings(ROOT.RCompressionSetting.EAlgorithm.kZSTD, 9)
        fout = ROOT.TFile.Open(str(tmp_final), "RECREATE", "", zstd9)
        if not fout or fout.IsZombie():
            fin.Close()
            raise RuntimeError(f"Cannot create {tmp_final}")
        try:
            te = fin.Get("s233_rich_ift")
            tw = fin.Get("s233_wafer_frames")
            if not te or not tw:
                raise RuntimeError(f"Missing s233_rich_ift / s233_wafer_frames in {tmp_raw}")
            n_ev = int(te.GetEntries())
            # Copy s233_rich_ift fast
            fout.cd()
            te_out = te.CloneTree(-1, "fast")
            te_out.SetAutoSave(0)
            te_out.Write("s233_rich_ift", ROOT.TObject.kOverwrite)

            # Deduplicate s233_wafer_frames (safely decode PyROOT Char_t/UChar_t station!)
            # Schema 23301 (S233RichIftDumpAlg) writes exactly 48 Station-0 wafers per run_iov_id.
            tw_out = tw.CloneTree(0)
            tw_out.SetAutoSave(0)
            seen_wf: set[tuple[int, int]] = set()
            st0_zs: list[float] = []
            z_by_iov: dict[int, list[float]] = {}
            for idx in range(int(tw.GetEntries())):
                tw.GetEntry(idx)
                iov_id = int(tw.run_iov_id)
                key = (iov_id, int(tw.wafer_hash))
                if key in seen_wf:
                    continue
                seen_wf.add(key)
                tw_out.Fill()
                if _to_u8(tw.station) == 0:
                    z_val = float(tw.center_f[2])
                    st0_zs.append(z_val)
                    z_by_iov.setdefault(iov_id, []).append(z_val)
            tw_out.Write("s233_wafer_frames", ROOT.TObject.kOverwrite)

            tm = fin.Get("s233_meta")
            if tm:
                tm_out = tm.CloneTree(-1, "fast")
                tm_out.SetAutoSave(0)
                tm_out.Write("s233_meta", ROOT.TObject.kOverwrite)
        finally:
            fout.Close()
            fin.Close()

        if len(seen_wf) == 0 or len(z_by_iov) == 0 or len(seen_wf) != len(st0_zs):
            raise RuntimeError(
                f"FAIL-CLOSED WAFER COUNT AUDIT FAILED for {out_vault.name}: "
                f"n_unique_wafers={len(seen_wf)}, n_st0={len(st0_zs)}, n_iovs={len(z_by_iov)} "
                f"(Schema 23301 requires strictly Station-0 wafers, 48 per run_iov_id)"
            )
        exp_z_st0 = -1860.150 + float(expected_dz_geo_mm)
        per_iov_mean_z: dict[str, float] = {}
        for iov_id, zlist in sorted(z_by_iov.items()):
            if len(zlist) != 48:
                raise RuntimeError(
                    f"FAIL-CLOSED WAFER IOV AUDIT FAILED for {out_vault.name} run_iov_id={iov_id}: "
                    f"n_st0={len(zlist)} != 48"
                )
            if not all(math.isfinite(zv) for zv in zlist):
                raise RuntimeError(
                    f"FAIL-CLOSED NON-FINITE WAFER Z in {out_vault.name} run_iov_id={iov_id}!"
                )
            mz = float(np.mean(zlist))
            if abs(mz - exp_z_st0) >= 0.15:
                raise RuntimeError(
                    f"FAIL-CLOSED ST0 Z AUDIT FAILED for {out_vault.name} run_iov_id={iov_id}: "
                    f"mean_z_st0={mz:.4f} vs expected={exp_z_st0:.4f} (tol=0.15 mm)"
                )
            per_iov_mean_z[str(iov_id)] = mz
        mean_z_st0 = float(np.mean(st0_zs))
        os.replace(tmp_final, out_vault)
        return {
            "vault_path": str(out_vault),
            "n_shards": len(valid_shards),
            "n_events": n_ev,
            "n_unique_wafer_rows": len(seen_wf),
            "n_unique_iovs": len(z_by_iov),
            "mean_z_st0_by_iov_mm": per_iov_mean_z,
            "mean_z_st0_mm": mean_z_st0,
            "expected_z_st0_mm": exp_z_st0,
            "size_bytes": int(out_vault.stat().st_size),
            "blinding_leaked_data_2526": 0,
            "data_2526_sr_rows": 0,
        }
    finally:
        for tp in (tmp_raw, tmp_final, list_f):
            if tp.exists():
                try:
                    tp.unlink()
                except OSError:
                    pass


def run_merge_3b_vaults(eos_tmp_dir: Path, out_vault_dir: Path) -> dict[str, Any]:
    """Merge all Wave 1B compacted shards into canonical `ntuples/s235_g4_sim_vault_v1/` vaults."""
    from s235_compact_merge import merge_s235_shards

    out_vault_dir.mkdir(parents=True, exist_ok=True)
    merged: dict[str, Any] = {}

    # Schema 23401 vaults (canonical primary Track 1 / Track 2 filenames synced via #1530)
    for vg, dz_mm, expected_shards in (
        ("s235_3b_fulldet_Nom0", 0.000, 20),
        ("s235_3b_fulldet_CoShiftM27", -27.000, 20),
        ("s235_3b_tgtexit_Nom0_s234", 0.000, 24),
        ("s235_3b_tgtexit_CoShiftM27_s234", -27.000, 24),
    ):
        sdir = eos_tmp_dir / "shards_234" / vg
        shards = sorted(sdir.glob("*.root")) if sdir.is_dir() else []
        if len(shards) != expected_shards:
            raise RuntimeError(
                f"FAIL-CLOSED 3B SHARD COUNT MISMATCH for {vg}: "
                f"found {len(shards)} != expected {expected_shards} in {sdir}"
            )
        dst = out_vault_dir / f"{vg}.root"
        merged[vg] = merge_s235_shards(shards, dst, expected_dz_geo_mm=dz_mm, require_2526_cr_only=False)
        print(f"[s235_merge_3b] {dst.name}: {len(shards)}/{expected_shards} shards -> PASS", flush=True)

    # Schema 23301 vaults (canonical Track 1 / Track 2 / Track 3 filenames synced via #1524)
    for vg, dz_mm, expected_shards in (
        ("s235_3b_tgtexit_Nom0_s233", 0.000, 24),
        ("s235_3b_tgtexit_CoShiftM27_s233", -27.000, 24),
        ("s235_3b_geniecc_Nom0_s233", 0.000, 20),
        ("s235_3b_geniecc_CoShiftM27_s233", -27.000, 20),
    ):
        sdir = eos_tmp_dir / "shards_233" / vg
        shards = sorted(sdir.glob("*.root")) if sdir.is_dir() else []
        if len(shards) != expected_shards:
            raise RuntimeError(
                f"FAIL-CLOSED 3B SHARD COUNT MISMATCH for {vg}: "
                f"found {len(shards)} != expected {expected_shards} in {sdir}"
            )
        dst = out_vault_dir / f"{vg}.root"
        merged[vg] = _merge_s233_rich_shards_one_core(shards, dst, expected_dz_geo_mm=dz_mm)
        print(f"[s235_merge_3b] {dst.name}: {len(shards)}/{expected_shards} shards -> PASS", flush=True)

    rep = {
        "schema_version": "s235_merge_3b_report_v1",
        "blinding_guard_version": BLINDING_GUARD_VERSION,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "vault_dir": str(out_vault_dir),
        "vaults": merged,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
    }
    write_json_atomic(out_vault_dir / "s235_g4_sim_vault_manifest.json", rep)
    return rep


def run_merge_mfis_calonu_vaults(eos_tmp_dir: Path, out_vault_dir: Path) -> dict[str, Any]:
    """Merge Pillar 4 co-shifted `-27.000 mm` `mc_mfis` & `mc_calonu_nh` into `ntuples/s235_rich_ift_vault_v1/`."""
    out_vault_dir.mkdir(parents=True, exist_ok=True)
    merged: dict[str, Any] = {}
    for vg, expected_shards in (("s235_mc_mfis_rich", 20), ("s235_mc_calonu_nh_rich", 180)):
        sdir = eos_tmp_dir / "shards_233" / vg
        shards = sorted(sdir.glob("*.root")) if sdir.is_dir() else []
        if len(shards) != expected_shards:
            raise RuntimeError(
                f"FAIL-CLOSED SHARD COUNT MISMATCH for {vg}: found {len(shards)} != expected {expected_shards} in {sdir}"
            )
        dst = out_vault_dir / f"{vg}.root"
        merged[vg] = _merge_s233_rich_shards_one_core(shards, dst, expected_dz_geo_mm=-27.000)
        print(f"[s235_merge_p4_g4] {dst.name}: {len(shards)}/{expected_shards} shards -> PASS", flush=True)

    rep = {
        "schema_version": "s235_merge_mfis_calonu_report_v1",
        "blinding_guard_version": BLINDING_GUARD_VERSION,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "vault_dir": str(out_vault_dir),
        "vaults": merged,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
    }
    write_json_atomic(out_vault_dir / "s235_p4_g4_merge_report.json", rep)
    return rep


# ---------------------------------------------------------------------------
# 9. HTCondor Overlay Builder & Wave Submitters (`~/condor/nu_muAnalysis/stage235_*`)
# ---------------------------------------------------------------------------

def _build_g4_overlay_tarball(
    out_tar_zst: Path,
    *,
    calypso_install: Path,
    asetup_faser: Path,
    geomdb_dir: Path,
    matmap_dir: Path,
    needed_geomdbs: Sequence[str],
    needed_matmaps: Sequence[str],
    include_s234: bool,
    include_s233_stock_geom: bool,
    ov_s234_run: Path = DEFAULT_OV_S234_RUN,
    ov_s233_run: Path = DEFAULT_OV_S233_RUN,
) -> Path:
    if not calypso_install.is_dir():
        raise FileNotFoundError(f"Missing stock 92edaf0d calypso_install: {calypso_install}")
    if not asetup_faser.is_file():
        raise FileNotFoundError(f"Missing asetup.faser: {asetup_faser}")
    if include_s234 and not ov_s234_run.is_dir():
        raise FileNotFoundError(f"FAIL-CLOSED OVERLAY: missing build_s234_athena/run at {ov_s234_run}")
    if include_s233_stock_geom and not ov_s233_run.is_dir():
        raise FileNotFoundError(f"FAIL-CLOSED OVERLAY: missing build_s233_athena/run at {ov_s233_run}")

    out_tar_zst.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix="s235_g4_ov_stage_", dir=str(out_tar_zst.parent)))
    tmp_tar = out_tar_zst.with_name(f"{out_tar_zst.name}.{os.getpid()}.tmp")
    try:
        shutil.copy2(asetup_faser, stage_dir / "asetup.faser")
        shutil.copytree(
            calypso_install, stage_dir / "c92", symlinks=True,
            ignore=shutil.ignore_patterns("*.dbg", "__pycache__", "*.pyc"),
        )
        if include_s234:
            shutil.copytree(
                ov_s234_run, stage_dir / "s234", symlinks=True,
                ignore=shutil.ignore_patterns("*.dbg", "__pycache__", "*.pyc"),
            )
        if include_s233_stock_geom:
            shutil.copytree(
                ov_s233_run, stage_dir / "s233", symlinks=True,
                ignore=shutil.ignore_patterns(
                    "*.dbg", "__pycache__", "*.pyc", "libFaserActsGeometryLib.so*",
                ),
            )
            bad_lib = stage_dir / "s233" / "lib" / "libFaserActsGeometryLib.so"
            if bad_lib.exists() or bad_lib.is_symlink():
                raise RuntimeError("FAIL-CLOSED OVERLAY GUARD: libFaserActsGeometryLib.so leaked into s233 overlay!")

        gdb_dst = stage_dir / "geomdb"
        gdb_dst.mkdir(parents=True, exist_ok=True)
        for fn in sorted({f for f in needed_geomdbs if f}):
            src = geomdb_dir / fn
            if not src.is_file():
                raise FileNotFoundError(f"Missing required geomDB_sqlite for overlay: {src}")
            shutil.copy2(src, gdb_dst / fn)

        mat_dst = stage_dir / "matmaps"
        mat_dst.mkdir(parents=True, exist_ok=True)
        for fn in sorted({f for f in needed_matmaps if f}):
            src = matmap_dir / fn
            if not src.is_file():
                raise FileNotFoundError(f"Missing required matmap for overlay: {src}")
            shutil.copy2(src, mat_dst / fn)

        proc = subprocess.run(
            ["tar", "--use-compress-program=zstd -T1 -3", "-cf", str(tmp_tar), "-C", str(stage_dir), "."],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Overlay tar.zst build failed: {proc.stderr}")
        os.replace(tmp_tar, out_tar_zst)
        return out_tar_zst
    finally:
        if tmp_tar.exists():
            try:
                tmp_tar.unlink()
            except OSError:
                pass
        shutil.rmtree(stage_dir, ignore_errors=True)


def _render_overlap_worker_sh(eos_tmp_dir: Path, overlay_url: str) -> str:
    eos_url = to_xrootd_url(str(eos_tmp_dir)).rstrip("/")
    env_indented = textwrap.indent(ENV_UNSET_BLOCK.strip("\n"), "    ")
    script = textwrap.dedent(f"""\
        #!/usr/bin/env bash
        set -euo pipefail
        JOB_ID="$1"
        export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
        export VECLIB_MAXIMUM_THREADS=1 ROOT_MAX_THREADS=1 NUMBA_NUM_THREADS=1 BLIS_NUM_THREADS=1
        export PYTHONDONTWRITEBYTECODE=1 CCACHE_DISABLE=1
        export XrdSecPROTOCOL=krb5,unix

        SCRATCH=$(mktemp -d "${{_CONDOR_SCRATCH_DIR:-/tmp}}/s235_ovl_${{JOB_ID}}.XXXXXX")
        trap 'cd / 2>/dev/null || true; rm -rf "$SCRATCH"' EXIT
        tar -xzf bundle.tar.gz -C "$SCRATCH"
        cd "$SCRATCH"

        python3 - "$SCRATCH/jobs_manifest.json" "$JOB_ID" "$SCRATCH/job.env" <<'PY'
        import json, shlex, sys
        from pathlib import Path
        jobs = {{x["job_id"]: x for x in json.loads(Path(sys.argv[1]).read_text())}}
        j = jobs[sys.argv[2]]
        Path(sys.argv[3]).write_text(
            f"CONFIG_ID={{shlex.quote(j['config_id'])}}\\n"
            f"RESOLUTION={{int(j['resolution'])}}\\n"
        )
        PY
        source "$SCRATCH/job.env"

        xrdcp --retry 5 --silent --force "{overlay_url}" "$SCRATCH/overlay.tar.zst"
        mkdir -p "$SCRATCH/overlay"
        tar --zstd -xf "$SCRATCH/overlay.tar.zst" -C "$SCRATCH/overlay"
        rm -f "$SCRATCH/overlay.tar.zst"

        (
            set -euo pipefail
            __ENV_UNSET_BLOCK__
            set --; set +eu
            export ATLAS_LOCAL_ROOT_BASE=/cvmfs/atlas.cern.ch/repo/ATLASLocalRootBase
            source "${{ATLAS_LOCAL_ROOT_BASE}}/user/atlasLocalSetup.sh" --quiet
            source "${{AtlasSetup}}/scripts/asetup.sh" --input="$SCRATCH/overlay/asetup.faser" Athena,24.0.41
            source "$SCRATCH/overlay/c92/setup.sh"
            set -eu
            export CORAL_DBLOOKUP_PATH="$SCRATCH/overlay/c92/XML/FaserAuthentication:${{CORAL_DBLOOKUP_PATH:-}}"
            python3 "$SCRATCH/s235_g4_overlap_and_sim.py" \\
                --mode overlap_check \\
                --configs "$CONFIG_ID" \\
                --resolution "$RESOLUTION" \\
                --geomdb-dir "$SCRATCH/overlay/geomdb" \\
                --out-dir "$SCRATCH/out" \\
                --calypso-install "$SCRATCH/overlay/c92" \\
                --in-env-c
        )
        xrdcp -p --retry 3 --silent --force --posc "$SCRATCH/out/overlap_logs/overlap_${{CONFIG_ID}}_res${{RESOLUTION}}.json" \\
            "{eos_url}/overlap_logs/overlap_${{CONFIG_ID}}_res${{RESOLUTION}}.json"
        xrdcp -p --retry 3 --silent --force --posc "$SCRATCH/out/overlap_logs/overlap_${{CONFIG_ID}}_res${{RESOLUTION}}.log" \\
            "{eos_url}/overlap_logs/overlap_${{CONFIG_ID}}_res${{RESOLUTION}}.log"
    """)
    return script.replace("    __ENV_UNSET_BLOCK__", env_indented)


def _render_sim_worker_sh(
    eos_tmp_dir: Path,
    overlay_url: str,
    *,
    ext260_url: str = "",
) -> str:
    eos_url = to_xrootd_url(str(eos_tmp_dir)).rstrip("/")
    env_indented = textwrap.indent(ENV_UNSET_BLOCK.strip("\n"), "    ")
    script = textwrap.dedent(f"""\
        #!/usr/bin/env bash
        set -euo pipefail
        JOB_ID="$1"
        export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
        export VECLIB_MAXIMUM_THREADS=1 ROOT_MAX_THREADS=1 NUMBA_NUM_THREADS=1 BLIS_NUM_THREADS=1
        export PYTHONDONTWRITEBYTECODE=1 CCACHE_DISABLE=1
        export XrdSecPROTOCOL=krb5,unix XRD_PARALLELEVTLOOP=1 XRD_SUBSTREAMSPERCHANNEL=1 XRD_STREAMTIMEOUT=600
        unset XRD_READAHEAD

        SCRATCH=$(mktemp -d "${{_CONDOR_SCRATCH_DIR:-/tmp}}/s235_g4_${{JOB_ID}}.XXXXXX")
        trap 'cd / 2>/dev/null || true; rm -rf "$SCRATCH"' EXIT
        tar -xzf bundle.tar.gz -C "$SCRATCH"
        cd "$SCRATCH"

        python3 - "$SCRATCH/jobs_manifest.json" "$JOB_ID" "$SCRATCH/job.json" "$SCRATCH/job.env" <<'PY'
        import json, shlex, sys
        from pathlib import Path
        jobs = {{x["job_id"]: x for x in json.loads(Path(sys.argv[1]).read_text())}}
        j = jobs[sys.argv[2]]
        Path(sys.argv[3]).write_text(json.dumps(j) + "\\n")
        Path(sys.argv[4]).write_text(
            f"USE_EXT260={{1 if j.get('use_ext260', False) else 0}}\\n"
            f"VG234={{shlex.quote(str(j.get('vault_group_234', '')))}}\\n"
            f"VG233={{shlex.quote(str(j.get('vault_group_233', '')))}}\\n"
            f"RUN={{int(j.get('run', 0))}}\\n"
            f"GEOM={{shlex.quote(str(j.get('geom', 'TI12MC04')))}}\\n"
            f"DZ_GEO_MM={{float(j.get('dz_geo_mm', 0.0)):.6f}}\\n"
            f"DATASET_ID={{int(j.get('dataset_id', 0))}}\\n"
            f"FILE_SEQ={{int(j.get('file_seq', j.get('segment', 0)))}}\\n"
            f"SAMPLE_KIND={{int(j.get('sample_kind', 8))}}\\n"
            f"CONFIG_ID={{int(j.get('config_id', 0))}}\\n"
            f"CONFIG_NAME={{shlex.quote(str(j.get('config_name', '')))}}\\n"
        )
        PY
        source "$SCRATCH/job.env"

        EXT260_DP=""
        if [[ "$USE_EXT260" == "1" ]]; then
            EXT260_DP="$SCRATCH/ext260_datapath"
            mkdir -p "$EXT260_DP/MagneticFieldMaps"
            xrdcp --retry 3 --silent --force "{ext260_url}" "$EXT260_DP/MagneticFieldMaps/FaserFieldTable_v2.root"
            [[ -s "$EXT260_DP/MagneticFieldMaps/FaserFieldTable_v2.root" ]] || {{ echo "ERROR: ext260 stage-in failed" >&2; exit 15; }}
        fi

        xrdcp --retry 5 --silent --force "{overlay_url}" "$SCRATCH/overlay.tar.zst"
        mkdir -p "$SCRATCH/overlay" "$SCRATCH/out"
        tar --zstd -xf "$SCRATCH/overlay.tar.zst" -C "$SCRATCH/overlay"
        rm -f "$SCRATCH/overlay.tar.zst"

        T0=$(python3 -c 'import time; print(f"{{time.monotonic():.6f}}")')

        # Step A: Pristine Env C (Athena,24.0.41 + stock 92edaf0d) G4 Sim -> Digi -> Raw Reco
        (
            set -euo pipefail
            export TMPDIR="$SCRATCH/tmp"; mkdir -p "$TMPDIR"
            __ENV_UNSET_BLOCK__
            set --; set +eu
            export ATLAS_LOCAL_ROOT_BASE=/cvmfs/atlas.cern.ch/repo/ATLASLocalRootBase
            source "${{ATLAS_LOCAL_ROOT_BASE}}/user/atlasLocalSetup.sh" --quiet
            source "${{AtlasSetup}}/scripts/asetup.sh" --input="$SCRATCH/overlay/asetup.faser" Athena,24.0.41
            source "$SCRATCH/overlay/c92/setup.sh"
            [[ -f "$SCRATCH/overlay/s234/setup.sh" ]] && {{ unset S234WorkDir_SET_UP S234WorkDir_EXTONLY_SET_UP S234WorkDir_RELONLY_SET_UP || true; source "$SCRATCH/overlay/s234/setup.sh"; }}
            [[ -f "$SCRATCH/overlay/s233/setup.sh" ]] && {{ unset S233WorkDir_SET_UP S233WorkDir_EXTONLY_SET_UP S233WorkDir_RELONLY_SET_UP || true; source "$SCRATCH/overlay/s233/setup.sh"; }}
            set -eu
            unset S233_ACTS_IFT_ZSHIFT_MM S233_ALLOW_REMAP_SKIP_PASSIVE || true
            export CORAL_DBLOOKUP_PATH="$SCRATCH/overlay/c92/XML/FaserAuthentication:${{CORAL_DBLOOKUP_PATH:-}}"
            [[ -n "$EXT260_DP" ]] && export DATAPATH="$EXT260_DP:${{DATAPATH:-}}"

            W_ARGS=(
                --mode sim_worker
                --job-json "$SCRATCH/job.json"
                --calypso-install "$SCRATCH/overlay/c92"
                --geomdb-dir "$SCRATCH/overlay/geomdb"
                --matmap-dir "$SCRATCH/overlay/matmaps"
                --out-audit-json "$SCRATCH/out/${{JOB_ID}}_audit.json"
            )
            [[ -n "$EXT260_DP" ]] && W_ARGS+=(--fieldmap-datapath "$EXT260_DP")
            if [[ -n "$VG234" ]]; then
                W_ARGS+=(--reco-234-script "$SCRATCH/s235_direct_geomodel_reco.py" --out-root-234 "$SCRATCH/out/${{JOB_ID}}_s234_raw.root")
            fi
            if [[ -n "$VG233" ]]; then
                W_ARGS+=(--reco-233-script "$SCRATCH/s235_retrack_rich_ift.py" --out-root-233 "$SCRATCH/out/${{JOB_ID}}_s233_raw.root")
            fi
            python3 "$SCRATCH/s235_g4_overlap_and_sim.py" "${{W_ARGS[@]}}" > "$SCRATCH/worker.log" 2>&1 || {{ tail -n 80 "$SCRATCH/worker.log" >&2; exit 18; }}

            # Fail-closed check: 0 HITS/RDO/xAOD left anywhere in $SCRATCH!
            if find "$SCRATCH" -maxdepth 4 \\( -name "*HITS*.root*" -o -name "*RDO*.root*" -o -name "*xAOD*.root*" \\) | grep -q .; then
                echo "ERROR: Intermediate HITS/RDO/xAOD file leaked in SCRATCH!" >&2
                exit 27
            fi
        )
        rm -rf "$SCRATCH/overlay" "$SCRATCH/tmp"

        T1=$(python3 -c 'import time; print(f"{{time.monotonic():.6f}}")')
        WALL_C=$(python3 -c 'import sys; print(f"{{float(sys.argv[2]) - float(sys.argv[1]):.3f}}")' "$T0" "$T1")

        # Step B: Pristine Env A (LCG_109) Compaction -> ZSTD-9 Compacted Shards + Fail-Closed Audits!
        (
            set -euo pipefail
            __ENV_UNSET_BLOCK__
            set --; set +eu; source "{LCG_CPU_VIEW_SETUP}"; set -eu
            if [[ -n "$VG234" ]]; then
                python3 "$SCRATCH/s235_compact_merge.py" \\
                    --mode compact_shard --dataset-split g4_sim3b --is-mc \\
                    --job-id "$JOB_ID" \\
                    --in-raw-root "$SCRATCH/out/${{JOB_ID}}_s234_raw.root" \\
                    --out-root "$SCRATCH/out/${{JOB_ID}}_s234.root" \\
                    --out-json "$SCRATCH/out/${{JOB_ID}}_s234_compact.json" \\
                    --config-id "$CONFIG_ID" --config-name "$CONFIG_NAME" --dz-geo-mm "$DZ_GEO_MM" \\
                    --run "$RUN" --geom "$GEOM" --dataset-id "$DATASET_ID" \\
                    --file-seq "$FILE_SEQ" --sample-kind "$SAMPLE_KIND" --stream-tag 0 \\
                    --scratch-dir "$SCRATCH" --wall-s "$WALL_C"
                rm -f "$SCRATCH/out/${{JOB_ID}}_s234_raw.root"
            fi
            if [[ -n "$VG233" ]]; then
                python3 "$SCRATCH/s233_worker_compact_microvault.py" \\
                    --job-id "$JOB_ID" --dataset-split mc --is-mc \\
                    --in-rich-raw "$SCRATCH/out/${{JOB_ID}}_s233_raw.root" \\
                    --out-root "$SCRATCH/out/${{JOB_ID}}_s233.root" \\
                    --out-json "$SCRATCH/out/${{JOB_ID}}_s233_compact.json" \\
                    --run "$RUN" --geom "$GEOM" --dataset-id "$DATASET_ID" \\
                    --file-seq "$FILE_SEQ" --sample-kind "$SAMPLE_KIND" --stream-tag 0 \\
                    --wall-s "$WALL_C"
                rm -f "$SCRATCH/out/${{JOB_ID}}_s233_raw.root"
            fi
        )

        # Step C: Stage out ONLY compacted shards & audits with -p (0 HITS/RDO/xAOD to EOS!)
        [[ -s "$SCRATCH/out/${{JOB_ID}}_audit.json" ]] || {{ echo "ERROR: Missing ${{JOB_ID}}_audit.json!" >&2; exit 29; }}
        xrdcp -p --retry 3 --silent --force --posc "$SCRATCH/out/${{JOB_ID}}_audit.json" "{eos_url}/audits/${{JOB_ID}}_audit.json"
        if [[ -n "$VG234" ]]; then
            [[ -s "$SCRATCH/out/${{JOB_ID}}_s234.root" && -s "$SCRATCH/out/${{JOB_ID}}_s234_compact.json" ]] || {{ echo "ERROR: Missing compacted Schema 23401 shard for ${{JOB_ID}}!" >&2; exit 29; }}
            xrdcp -p --retry 3 --silent --force --posc "$SCRATCH/out/${{JOB_ID}}_s234.root" "{eos_url}/shards_234/${{VG234}}/${{JOB_ID}}.root"
            xrdcp -p --retry 3 --silent --force --posc "$SCRATCH/out/${{JOB_ID}}_s234_compact.json" "{eos_url}/audits/${{JOB_ID}}_s234_compact.json"
        fi
        if [[ -n "$VG233" ]]; then
            [[ -s "$SCRATCH/out/${{JOB_ID}}_s233.root" && -s "$SCRATCH/out/${{JOB_ID}}_s233_compact.json" ]] || {{ echo "ERROR: Missing compacted Schema 23301 shard for ${{JOB_ID}}!" >&2; exit 29; }}
            xrdcp -p --retry 3 --silent --force --posc "$SCRATCH/out/${{JOB_ID}}_s233.root" "{eos_url}/shards_233/${{VG233}}/${{JOB_ID}}.root"
            xrdcp -p --retry 3 --silent --force --posc "$SCRATCH/out/${{JOB_ID}}_s233_compact.json" "{eos_url}/audits/${{JOB_ID}}_s233_compact.json"
        fi
    """)
    return script.replace("    __ENV_UNSET_BLOCK__", env_indented)


def _submit_striped_condor_wave(
    wave_name: str,
    jobs: list[dict[str, Any]],
    *,
    stage_dir: Path,
    eos_tmp_dir: Path,
    eos_subdirs: Sequence[str],
    worker_sh_text: str,
    bundle_scripts: Sequence[Path],
    schedds: list[str],
    job_flavour: str,
    memory_mb: int,
    disk_mb: int,
    dry_run: bool,
) -> dict[str, Any]:
    """Stripe jobs across healthy Tier-1 schedds under `~/condor/nu_muAnalysis/stage235_*`."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / "logs").mkdir(parents=True, exist_ok=True)
    eos_tmp_dir.mkdir(parents=True, exist_ok=True)
    for rel_sub in sorted(set(eos_subdirs)):
        if rel_sub:
            (eos_tmp_dir / rel_sub).mkdir(parents=True, exist_ok=True)

    # Fail-closed verify EVERY required script exists before bundling!
    missing_scripts = [str(sp) for sp in bundle_scripts if not Path(sp).is_file()]
    if missing_scripts:
        raise FileNotFoundError(f"FAIL-CLOSED BUNDLE CHECK: missing required script(s): {missing_scripts}")

    manifest_path = stage_dir / "jobs_manifest.json"
    write_json_atomic(manifest_path, jobs)

    bundle_path = stage_dir / "bundle.tar.gz"
    tmp_b = bundle_path.with_name(f"bundle.{os.getpid()}.tmp.tar.gz")
    try:
        with tarfile.open(tmp_b, "w:gz") as tf:
            tf.add(manifest_path, arcname="jobs_manifest.json")
            for sp in bundle_scripts:
                tf.add(Path(sp), arcname=Path(sp).name)
        os.replace(tmp_b, bundle_path)
    finally:
        if tmp_b.exists():
            tmp_b.unlink()

    worker_sh = stage_dir / "run_worker.sh"
    write_text_atomic(worker_sh, worker_sh_text, mode=0o755)

    n_sc = len(schedds)
    buckets: dict[str, list[dict[str, Any]]] = {sc: [] for sc in schedds}
    for idx, j in enumerate(jobs):
        buckets[schedds[idx % n_sc]].append(j)

    disk_kb = int(disk_mb) * 1024
    sub_records: list[dict[str, Any]] = []
    for sc_name, bjobs in buckets.items():
        if not bjobs:
            continue
        sc_short = sc_name.split(".")[0]
        job_list_path = stage_dir / f"job_ids_{sc_short}.txt"
        write_text_atomic(job_list_path, "\n".join(j["job_id"] for j in bjobs) + "\n")
        sub_path = stage_dir / f"submit_{sc_short}.sub"
        sub_txt = textwrap.dedent(f"""\
            universe                = vanilla
            executable              = {worker_sh}
            arguments               = $(JOB_ID)
            should_transfer_files   = YES
            when_to_transfer_output = ON_EXIT
            transfer_input_files    = {bundle_path}
            output                  = {stage_dir}/logs/$(JOB_ID).out
            error                   = {stage_dir}/logs/$(JOB_ID).err
            log                     = {stage_dir}/logs/{wave_name}_{sc_short}.log
            request_cpus            = 1
            request_memory          = {int(memory_mb)} MB
            request_disk            = {disk_kb} KB
            +JobFlavour             = "{job_flavour}"
            queue JOB_ID from {job_list_path}
        """)
        write_text_atomic(sub_path, sub_txt)

        if dry_run:
            sub_records.append({"schedd": sc_name, "n_jobs": len(bjobs), "sub_file": str(sub_path), "dry_run": True})
        else:
            cmd = build_condor_submit_cmd(sub_path, schedd=sc_name)
            env = build_condor_submit_env(sc_name)
            proc = subprocess.run(cmd, cwd=stage_dir, env=env, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"condor_submit failed on {sc_name}: {proc.stderr}\n{proc.stdout}")
            sub_records.append({
                "schedd": sc_name, "n_jobs": len(bjobs), "sub_file": str(sub_path),
                "stdout": proc.stdout.strip(), "condor_q_hint": format_condor_q_hint(sc_name),
            })

    summary = {
        "schema_version": "s235_g4_condor_submit_v1",
        "wave_name": wave_name,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stage_dir": str(stage_dir),
        "eos_tmp_dir": str(eos_tmp_dir),
        "n_jobs_total": len(jobs),
        "dry_run": bool(dry_run),
        "submissions": sub_records,
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
    }
    write_json_atomic(stage_dir / "submit_summary.json", summary)
    print(f"[s235_g4_condor] {wave_name}: {len(jobs)} jobs across {len(sub_records)} schedds (dry_run={dry_run})")
    return summary


# ---------------------------------------------------------------------------
# 10. CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stage 235 Track 1: G4 Overlap Proof (`FaserVolumeDebuggerTool`) & Full-G4 Sim/Digi/Reco/Merge"
    )
    p.add_argument(
        "--mode",
        required=True,
        choices=(
            "overlap_check",
            "submit_overlap_condor",
            "merge_overlap",
            "sim_worker",
            "_sim_step_only",
            "submit_3b_condor",
            "merge_3b",
            "sim_mfis_calonu",
            "merge_mfis_calonu",
        ),
        help="Execution mode",
    )
    p.add_argument("--configs", nargs="*", default=["G4-1", "G4-2", "G4-3", "G4-3b", "G4-4", "G4-4b", "G4-5", "G4-6"])
    p.add_argument("--resolution", type=int, default=10000, help="FaserVolumeDebuggerTool Resolution (10000 or 100000)")
    p.add_argument("--in-env-c", action="store_true", help="Already inside stock 92edaf0d Env C")
    p.add_argument("--geomdb-dir", default=str(DEFAULT_GEOMDB_DIR))
    p.add_argument("--matmap-dir", default=str(DEFAULT_MATMAP_DIR))
    p.add_argument("--out-dir", default=str(DEFAULT_G4_OUT_DIR))
    p.add_argument("--overlap-logs-dir", default="", help="Optional explicit overlap_logs dir for --mode merge_overlap")
    p.add_argument("--eos-tmp-dir", default="", help="Optional EOS tmp dir override for merge_3b / merge_mfis_calonu")
    p.add_argument("--vault-out-dir", default="", help="Optional final EOS vault dir override for merge modes")
    p.add_argument("--calypso-install", default=str(DEFAULT_CALYPSO_92EDAF0D_INSTALL))
    p.add_argument("--asetup-faser", default=str(DEFAULT_ASETUP_FASER))
    p.add_argument("--genie-evnt", default=DEFAULT_GENIE_EVNT_EOS)
    p.add_argument("--ext260-root", default=str(DEFAULT_EXT260_ROOT))
    p.add_argument("--fieldmap-datapath", default="")
    p.add_argument("--schedds", nargs="*", default=None)
    p.add_argument("--dry-run", action="store_true")
    # Worker-specific arguments (`--mode sim_worker` / `_sim_step_only`)
    p.add_argument("--job-json", default="")
    p.add_argument("--out-audit-json", default="")
    p.add_argument("--out-root-234", default="")
    p.add_argument("--out-root-233", default="")
    p.add_argument("--reco-234-script", default="")
    p.add_argument("--reco-233-script", default="")
    p.add_argument("--out-hits", default="")
    p.add_argument("--out-sim-res-json", default="")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    out_dir = Path(args.out_dir).resolve()
    geomdb_dir = Path(args.geomdb_dir).resolve()
    matmap_dir = Path(args.matmap_dir).resolve()
    calypso_inst = Path(args.calypso_install).resolve()
    asetup_p = Path(args.asetup_faser).resolve()

    if args.mode == "overlap_check":
        failed = False
        for cid in args.configs:
            rec = run_overlap_check_one(
                cid,
                resolution=int(args.resolution),
                geomdb_dir=geomdb_dir,
                out_dir=out_dir,
                calypso_install=calypso_inst,
                asetup_faser=asetup_p,
                in_env_c=bool(args.in_env_c),
            )
            if int(rec["return_code"]) != 0 or rec["verdict"] == "INCONCLUSIVE_OR_FAILED":
                failed = True
        merge_overlap_matrix(out_dir, overlap_logs_dir=(out_dir / "overlap_logs"))
        return 1 if failed else 0

    if args.mode == "merge_overlap":
        ovl_dir = Path(args.overlap_logs_dir).resolve() if args.overlap_logs_dir else None
        merge_overlap_matrix(out_dir, overlap_logs_dir=ovl_dir)
        return 0

    if args.mode == "_sim_step_only":
        return _run_sim_step_only_in_env_c(args)

    if args.mode == "sim_worker":
        return run_sim_worker_in_env_c(args)

    if args.mode == "merge_3b":
        eos_tmp = Path(args.eos_tmp_dir).resolve() if args.eos_tmp_dir else (DEFAULT_EOS_TMP_ROOT / "w1b_g4sim3b")
        v_out = Path(args.vault_out_dir).resolve() if args.vault_out_dir else DEFAULT_G4_VAULT_ROOT
        run_merge_3b_vaults(eos_tmp, v_out)
        return 0

    if args.mode == "merge_mfis_calonu":
        eos_tmp = Path(args.eos_tmp_dir).resolve() if args.eos_tmp_dir else (DEFAULT_EOS_TMP_ROOT / "w4a_g4_mfis_calonu")
        v_out = Path(args.vault_out_dir).resolve() if args.vault_out_dir else DEFAULT_P4_VAULT_ROOT
        run_merge_mfis_calonu_vaults(eos_tmp, v_out)
        return 0

    if args.mode == "submit_overlap_condor":
        jobs = build_wave1a_overlap_jobs()
        stage_dir = DEFAULT_CONDOR_ROOT / "stage235_w1a_g4overlap"
        eos_tmp = DEFAULT_EOS_TMP_ROOT / "w1a_g4overlap"
        ov_tar = DEFAULT_CACHE_DIR / "env_c_s235_w1a_overlap_overlay.tar.zst"
        eos_ov = eos_tmp / ov_tar.name
        if not args.dry_run:
            _build_g4_overlay_tarball(
                ov_tar,
                calypso_install=calypso_inst,
                asetup_faser=asetup_p,
                geomdb_dir=geomdb_dir,
                matmap_dir=matmap_dir,
                needed_geomdbs=[j["geomdb_filename"] for j in jobs],
                needed_matmaps=[],
                include_s234=False,
                include_s233_stock_geom=False,
            )
            eos_tmp.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ov_tar, eos_ov)
        schedds = query_healthy_tier1_schedds(args.schedds, live_check=(not args.dry_run))
        _submit_striped_condor_wave(
            "stage235_w1a_g4overlap", jobs,
            stage_dir=stage_dir, eos_tmp_dir=eos_tmp,
            eos_subdirs=["overlap_logs"],
            worker_sh_text=_render_overlap_worker_sh(eos_tmp, to_xrootd_url(str(eos_ov))),
            bundle_scripts=[Path(__file__).resolve(), SCRIPTS_DIR / "condor_schedd_utils.py"],
            schedds=schedds, job_flavour="microcentury", memory_mb=4096, disk_mb=4096,
            dry_run=bool(args.dry_run),
        )
        return 0

    if args.mode == "submit_3b_condor":
        jobs = build_wave1b_3b_jobs(genie_evnt_path=args.genie_evnt)
        stage_dir = DEFAULT_CONDOR_ROOT / "stage235_w1b_g4sim3b"
        eos_tmp = DEFAULT_EOS_TMP_ROOT / "w1b_g4sim3b"
        ov_tar = DEFAULT_CACHE_DIR / "env_c_s235_w1b_g4sim3b_overlay.tar.zst"
        eos_ov = eos_tmp / ov_tar.name
        if not args.dry_run:
            _build_g4_overlay_tarball(
                ov_tar,
                calypso_install=calypso_inst,
                asetup_faser=asetup_p,
                geomdb_dir=geomdb_dir,
                matmap_dir=matmap_dir,
                needed_geomdbs=[j["geomdb_filename"] for j in jobs],
                needed_matmaps=[j["matmap_filename"] for j in jobs],
                include_s234=True,
                include_s233_stock_geom=True,
            )
            eos_tmp.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ov_tar, eos_ov)
        eos_subdirs = ["audits"]
        for j in jobs:
            if j.get("vault_group_234"):
                eos_subdirs.append(f"shards_234/{j['vault_group_234']}")
            if j.get("vault_group_233"):
                eos_subdirs.append(f"shards_233/{j['vault_group_233']}")
        schedds = query_healthy_tier1_schedds(args.schedds, live_check=(not args.dry_run))
        _submit_striped_condor_wave(
            "stage235_w1b_g4sim3b", jobs,
            stage_dir=stage_dir, eos_tmp_dir=eos_tmp,
            eos_subdirs=eos_subdirs,
            worker_sh_text=_render_sim_worker_sh(eos_tmp, to_xrootd_url(str(eos_ov))),
            bundle_scripts=[
                Path(__file__).resolve(),
                SCRIPTS_DIR / "condor_schedd_utils.py",
                SCRIPTS_DIR / "s235_direct_geomodel_reco.py",
                SCRIPTS_DIR / "s235_retrack_rich_ift.py",
                SCRIPTS_DIR / "s235_compact_merge.py",
                SCRIPTS_DIR / "s234_worker_compact_vault.py",
                SCRIPTS_DIR / "s233_worker_compact_microvault.py",
                SCRIPTS_DIR / "s231_worker_compact_shard.py",
                SCRIPTS_DIR / "s231_unified_43st_bkg_engine.py",
            ],
            schedds=schedds, job_flavour="longlunch", memory_mb=4096, disk_mb=8192,
            dry_run=bool(args.dry_run),
        )
        return 0

    if args.mode == "sim_mfis_calonu":
        jobs = build_wave4a_mfis_calonu_jobs()
        stage_dir = DEFAULT_CONDOR_ROOT / "stage235_w4a_g4_mfis_calonu"
        eos_tmp = DEFAULT_EOS_TMP_ROOT / "w4a_g4_mfis_calonu"
        ov_tar = DEFAULT_CACHE_DIR / "env_c_s235_w4a_g4_mfis_calonu_overlay.tar.zst"
        eos_ov = eos_tmp / ov_tar.name
        fm_dst = eos_tmp / "fieldmap" / "FaserFieldTable_v2_ext260.root"
        if not args.dry_run:
            # Fail-closed verify ext260 (105, 105) in ephemeral /tmp cache (NEVER inside workbook/!)
            ext_src = Path(args.ext260_root).expanduser().resolve()
            if not ext_src.is_file():
                raise FileNotFoundError(f"FAIL-CLOSED: Missing ext260 field map: {ext_src}")
            DEFAULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            chk_dir = Path(tempfile.mkdtemp(prefix="s235_ext260_chk_", dir=str(DEFAULT_CACHE_DIR)))
            try:
                fm_chk = chk_dir / "MagneticFieldMaps" / "FaserFieldTable_v2.root"
                fm_chk.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ext_src, fm_chk)
                verify_ext260_fieldmap_datapath(str(chk_dir), require_ext260=True)
            finally:
                shutil.rmtree(chk_dir, ignore_errors=True)
            fm_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ext_src, fm_dst)

            _build_g4_overlay_tarball(
                ov_tar,
                calypso_install=calypso_inst,
                asetup_faser=asetup_p,
                geomdb_dir=geomdb_dir,
                matmap_dir=matmap_dir,
                needed_geomdbs=[j["geomdb_filename"] for j in jobs],
                needed_matmaps=[j["matmap_filename"] for j in jobs],
                include_s234=False,
                include_s233_stock_geom=True,
            )
            eos_tmp.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ov_tar, eos_ov)
        eos_subdirs = ["audits", "fieldmap"]
        for j in jobs:
            if j.get("vault_group_233"):
                eos_subdirs.append(f"shards_233/{j['vault_group_233']}")
        schedds = query_healthy_tier1_schedds(args.schedds, live_check=(not args.dry_run))
        _submit_striped_condor_wave(
            "stage235_w4a_g4_mfis_calonu", jobs,
            stage_dir=stage_dir, eos_tmp_dir=eos_tmp,
            eos_subdirs=eos_subdirs,
            worker_sh_text=_render_sim_worker_sh(
                eos_tmp, to_xrootd_url(str(eos_ov)), ext260_url=to_xrootd_url(str(fm_dst)),
            ),
            bundle_scripts=[
                Path(__file__).resolve(),
                SCRIPTS_DIR / "condor_schedd_utils.py",
                SCRIPTS_DIR / "s235_retrack_rich_ift.py",
                SCRIPTS_DIR / "s233_worker_compact_microvault.py",
                SCRIPTS_DIR / "s231_worker_compact_shard.py",
                SCRIPTS_DIR / "s231_unified_43st_bkg_engine.py",
            ],
            schedds=schedds, job_flavour="longlunch", memory_mb=4096, disk_mb=8192,
            dry_run=bool(args.dry_run),
        )
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
