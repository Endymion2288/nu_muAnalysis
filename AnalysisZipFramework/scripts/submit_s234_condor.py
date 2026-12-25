#!/usr/bin/env python3
"""
submit_s234_condor.py — Stage 234 Master HTCondor Orchestrator (`92edaf0d` Stock + 2-Target
`S234WorkDir` + `Schema 23401` + Direct GeoModel Station-0 z-Shift + Mode-1 `FASERNU-04/05`).

Hard Stage 234 Invariants (`arch_plan_stage234.md` §3, Gate Sets A–F):
  1. Condor root strictly under `~/condor/nu_muAnalysis/stage234_study/<wave>/<dataset_split>/`;
     EOS tmp strictly under `ntuples/stage234_tmp/`; final merged vaults strictly under
     `ntuples/s234_geomodel_vault_v1/`.
  2. `< 120 MiB` runtime overlay tarball (`overlay_format_version=3`, `.meta.json` sidecar,
     **0 symlinks!**): stripped `c92/lib` + dereferenced `c92/include` headers + 2-target
     `S234WorkDir` (`TrkAlgorithms` + `S234GeoModelStudy`, ZERO `FaserActsGeometryLib`!) +
     frozen `s233` `libFaserActsGeometryLib.so` under `c8b_preload/` for `C8b` + all 7
     `geomDB_sqlite` + all 14 Mode-1 `FASERNU-04/05` matmaps + all 11 Stage 234 COOL DB
     bundles & `PoolFileCatalog.xml` + `asetup.faser`.
  3. Waves 0–4 (`656` total 1-core `microcentury` jobs) striped across `HEALTHY_TIER1_SCHEDDS`
     (`duty < 0.65`), normalizing `/eos/project-f/` -> `/eos/project/f/` for XRootD:
       - `wave0_canary`   (`canary`)  : `17` shards (`C8a` 3, `C2` 4, `C8b` 3, `C6_ERA_RES` 3, `bias_proof` 4)
       - `wave1_clean3st` (`clean3st`): `333` shards (`45` unbiased 3ST slices x `7` configs + `6`x`3` scan)
       - `wave2_raw25_cr` (`raw25_cr`): `110` shards (`20` runs x `4` configs + `10`x`3` scan, `100% stream_tag==3`, `0` SR, `FASERNU-05` Mode-1 25-surf!)
       - `wave3_mc_lowp`  (`mc_lowp`) : `96` shards (`32` sliced MC truth RDOs x `3` configs)
       - `wave4_data2224` (`data2224`): micro-sharded Era-A ExplicitROOT shards x `2` configs (`<=250` xAODs & `<=1500` events/shard)
  4. CLI `--action {build_overlay,plan,submit,status,merge,cleanup}` with `--resume`,
     `--only-job-ids`, `--smoke-first-n`, fail-closed cross-split lock (`sys.exit(2)`),
     and 1-core duplicate-free ZSTD-9 merge into `ntuples/s234_geomodel_vault_v1/`.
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
):
    os.environ[_env_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import csv
import glob
import gzip
import json
import math
from pathlib import Path
import posixpath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Sequence
import xml.etree.ElementTree as ET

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
from s234_worker_compact_vault import (  # noqa: E402
    BlindingAuditCountersV32,
    CLEAN_ALIGN_ALLOWED_RUNS,
    DATASET_SPLITS_S234,
    DEAD_VETONU_HV_RUNS,
    RUN_8248_EXCLUDED,
    SAMPLE_KIND_CLEAN_ALIGN,
    SCHEMA_VERSION,
    STREAM_TAG_CLEAN_ALIGN,
    UNBLINDED_MAX_RUN,
    _to_u8,
    assert_192_wafer_frames_complete,
    assert_schema_23401_trees_exact,
    verify_stored_row_safe_v32,
)

# ---------------------------------------------------------------------------
# 1. Locked Stage 234 Constants, Paths, Config Matrix & Schedd Policy
# ---------------------------------------------------------------------------

OVERLAY_FORMAT_VERSION = 3
DEFAULT_STAGE_ROOT = DEFAULT_CONDOR_ROOT / "stage234_study"
DEFAULT_EOS_TMP_ROOT = REPO_DIR / "ntuples" / "stage234_tmp"
DEFAULT_EOS_VAULT_ROOT = REPO_DIR / "ntuples" / "s234_geomodel_vault_v1"
DEFAULT_S231_VAULT_ROOT = REPO_DIR / "ntuples" / "s231_noredq_43st_vault_v1"
DEFAULT_BUILD_S231_CPP_DIR = REPO_DIR / "build_s231"
DEFAULT_OV_S234_RUN = REPO_DIR / "build_s234_athena" / "run"
DEFAULT_FROZEN_S233_GEOM_LIB = REPO_DIR / "build_s233_athena" / "run" / "lib" / "libFaserActsGeometryLib.so"
DEFAULT_S234_GEOM_ALIGN_DIR = REPO_DIR / "workbook" / "stage234_study" / "geom_align"
DEFAULT_S233_ALIGN_DIR = REPO_DIR / "workbook" / "stage233_study" / "align"
DEFAULT_CACHE_DIR = Path("/tmp/xcheng_s234_cache")
DEFAULT_OVERLAY_TARZST = DEFAULT_CACHE_DIR / "env_c_s234_overlay_runtime.tar.zst"

ASETUP_FASER = "/eos/home-x/xcheng/FASER/calypso/asetup.faser"
CALYPSO_92EDAF0D_INSTALL = (
    "/eos/home-x/xcheng/FASER/geoRotation_test_results/"
    "sazhang_combined_mr/round2_validation_92edaf0d/install"
)

TIMING_CALIB_DIR = REPO_DIR / "AnalysisZipFramework" / "config" / "timing_calib"
MANIFEST_RUN3_JSON = TIMING_CALIB_DIR / "run3_timing_manifest.json"
MAX_OVERLAY_TARZST_BYTES = 120 * 1024 * 1024  # Fail-closed 120 MiB ceiling

CLEAN_ALIGN_ALLOWED_PREFIXES: tuple[str, ...] = (
    "/eos/project/f/faser-commissioning/Tracking/CleanAlignment/",
    "/eos/project/f/faser-commissioning/Tracking/CleanAlignment3ST/",
)

FORBIDDEN_DATA_TOKENS: tuple[str, ...] = (
    "/phys/", "/data22", "/data23", "/data24", "/data25", "/data26",
    "physics_main", "/2022/", "/2023/", "/2024/", "/2025/", "/2026/",
    "faser-physics", "/raw/202", "/rec/202", "cleanalignment",
)

KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS: frozenset[str] = frozenset(
    {
        "Faser-Physics-022311-00082-p0015-xAOD.root",
        "Faser-Physics-015024-00309-r0022-xAOD.root",
    }
)

CALONU_RUN_MIN = 15821
CALONU_RUN_MAX = 16924
RAW25_MIN_WAVE_RANGE_RUN = 19635

SAMPLE_KIND_DATA = 0
SAMPLE_KIND_FLUKA = 6
SAMPLE_KIND_MUONGUN = 8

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
BLACKLISTED_SCHEDDS: frozenset[str] = frozenset(
    {
        "bigbird08.cern.ch", "bigbird13.cern.ch", "bigbird14.cern.ch",
        "bigbird17.cern.ch", "bigbird18.cern.ch", "bigbird20.cern.ch",
        "bigbird21.cern.ch", "bigbird23.cern.ch", "bigbird24.cern.ch",
        "bigbird25.cern.ch", "bigbird27.cern.ch", "bigbird101.cern.ch",
        "bigbird103.cern.ch",
    }
)
MAX_SCHEDD_DUTY = 0.65

# 7 GeoModel dz_geo grid points (arch_plan_stage234.md §2.1 A)
DZ_GEO_GRID: tuple[tuple[str, float], ...] = (
    ("0000", 0.000),
    ("m1500", -15.000),
    ("m2200", -22.000),
    ("m2522", -25.220),
    ("m2700", -27.000),
    ("m2777", -27.772),
    ("m3000", -30.000),
)

# All 11 COOL DB bundle keys required by Stage 234 (arch_plan_stage234.md §2.1 C)
COOL_BUNDLE_KEYS: tuple[str, ...] = (
    "oscar_ref",
    "s233_orig",
    "off_reconj_dz27",
    "s234_fixedpose_dz_m1500",
    "s234_fixedpose_dz_m2200",
    "s234_fixedpose_dz_m2522",
    "s234_fixedpose_dz_m2700",
    "s234_fixedpose_dz_m2777",
    "s234_fixedpose_dz_m3000",
    "s234_erares_dz2700",
    "mc_cancel_p27",
)

# Locked 17-entry Configuration Matrix (arch_plan_stage234.md §3.1)
CONFIG_SPECS: dict[int, dict[str, Any]] = {
    0: {
        "config_id": 0, "config_name": "C0_BEFORE_OFF",
        "dz_geo_mm": 0.000, "dz_tag": "0000", "ift_env_margin_mm": 7.0,
        "align_bundle": "none", "use_c8b_preload": False,
        "expect_stock_geom_lib": True, "s233_acts_ift_zshift_mm": 0.0,
    },
    1: {
        "config_id": 1, "config_name": "C1_BEFORE_OSC",
        "dz_geo_mm": 0.000, "dz_tag": "0000", "ift_env_margin_mm": 7.0,
        "align_bundle": "oscar_ref", "use_c8b_preload": False,
        "expect_stock_geom_lib": True, "s233_acts_ift_zshift_mm": 0.0,
    },
    2: {
        "config_id": 2, "config_name": "C2_GEO27_OFF_NAIVE",
        "dz_geo_mm": -27.000, "dz_tag": "m2700", "ift_env_margin_mm": 7.0,
        "align_bundle": "none", "use_c8b_preload": False,
        "expect_stock_geom_lib": True, "s233_acts_ift_zshift_mm": 0.0,
    },
    3: {
        "config_id": 3, "config_name": "C3_GEO27_OFF_RECONJ",
        "dz_geo_mm": -27.000, "dz_tag": "m2700", "ift_env_margin_mm": 7.0,
        "align_bundle": "off_reconj_dz27", "use_c8b_preload": False,
        "expect_stock_geom_lib": True, "s233_acts_ift_zshift_mm": 0.0,
    },
    4: {
        "config_id": 4, "config_name": "C4_GEO27_OSCAR",
        "dz_geo_mm": -27.000, "dz_tag": "m2700", "ift_env_margin_mm": 7.0,
        "align_bundle": "oscar_ref", "use_c8b_preload": False,
        "expect_stock_geom_lib": True, "s233_acts_ift_zshift_mm": 0.0,
    },
    5: {
        "config_id": 5, "config_name": "C5_SWEEP_2522",
        "dz_geo_mm": -25.220, "dz_tag": "m2522", "ift_env_margin_mm": 2.0,
        "align_bundle": "s234_fixedpose_dz_m2522", "use_c8b_preload": False,
        "expect_stock_geom_lib": True, "s233_acts_ift_zshift_mm": 0.0,
    },
    6: {
        "config_id": 6, "config_name": "C6_SWEEP_2700",
        "dz_geo_mm": -27.000, "dz_tag": "m2700", "ift_env_margin_mm": 2.0,
        "align_bundle": "s234_fixedpose_dz_m2700", "use_c8b_preload": False,
        "expect_stock_geom_lib": True, "s233_acts_ift_zshift_mm": 0.0,
    },
    7: {
        "config_id": 7, "config_name": "C7_SWEEP_2777",
        "dz_geo_mm": -27.772, "dz_tag": "m2777", "ift_env_margin_mm": 2.0,
        "align_bundle": "s234_fixedpose_dz_m2777", "use_c8b_preload": False,
        "expect_stock_geom_lib": True, "s233_acts_ift_zshift_mm": 0.0,
    },
    8: {
        "config_id": 8, "config_name": "C8a_STOCK_COOL_ONLY",
        "dz_geo_mm": 0.000, "dz_tag": "0000", "ift_env_margin_mm": 7.0,
        "align_bundle": "s233_orig", "use_c8b_preload": False,
        "expect_stock_geom_lib": True, "s233_acts_ift_zshift_mm": 0.0,
    },
    9: {
        "config_id": 9, "config_name": "C8b_S233_PATCH_EQUIV",
        "dz_geo_mm": 0.000, "dz_tag": "0000", "ift_env_margin_mm": 7.5,
        "align_bundle": "s233_orig", "use_c8b_preload": True,
        "expect_stock_geom_lib": False, "s233_acts_ift_zshift_mm": -25.0,
    },
    10: {
        "config_id": 10, "config_name": "C6_ERA_RES_DZ27",
        "dz_geo_mm": -27.000, "dz_tag": "m2700", "ift_env_margin_mm": 2.0,
        "align_bundle": "s234_erares_dz2700", "use_c8b_preload": False,
        "expect_stock_geom_lib": True, "s233_acts_ift_zshift_mm": 0.0,
    },
    11: {
        "config_id": 11, "config_name": "SCAN_M1500",
        "dz_geo_mm": -15.000, "dz_tag": "m1500", "ift_env_margin_mm": 2.0,
        "align_bundle": "s234_fixedpose_dz_m1500", "use_c8b_preload": False,
        "expect_stock_geom_lib": True, "s233_acts_ift_zshift_mm": 0.0,
    },
    12: {
        "config_id": 12, "config_name": "SCAN_M2200",
        "dz_geo_mm": -22.000, "dz_tag": "m2200", "ift_env_margin_mm": 2.0,
        "align_bundle": "s234_fixedpose_dz_m2200", "use_c8b_preload": False,
        "expect_stock_geom_lib": True, "s233_acts_ift_zshift_mm": 0.0,
    },
    13: {
        "config_id": 13, "config_name": "SCAN_M3000",
        "dz_geo_mm": -30.000, "dz_tag": "m3000", "ift_env_margin_mm": 2.0,
        "align_bundle": "s234_fixedpose_dz_m3000", "use_c8b_preload": False,
        "expect_stock_geom_lib": True, "s233_acts_ift_zshift_mm": 0.0,
    },
    14: {
        "config_id": 14, "config_name": "MC_MATCHED",
        "dz_geo_mm": 0.000, "dz_tag": "0000", "ift_env_margin_mm": 2.0,
        "align_bundle": "none", "use_c8b_preload": False,
        "expect_stock_geom_lib": True, "s233_acts_ift_zshift_mm": 0.0,
    },
    15: {
        "config_id": 15, "config_name": "MC_MISMATCH_M27",
        "dz_geo_mm": -27.000, "dz_tag": "m2700", "ift_env_margin_mm": 2.0,
        "align_bundle": "none", "use_c8b_preload": False,
        "expect_stock_geom_lib": True, "s233_acts_ift_zshift_mm": 0.0,
    },
    16: {
        "config_id": 16, "config_name": "MC_CANCEL_P27",
        "dz_geo_mm": -27.000, "dz_tag": "m2700", "ift_env_margin_mm": 2.0,
        "align_bundle": "mc_cancel_p27", "use_c8b_preload": False,
        "expect_stock_geom_lib": True, "s233_acts_ift_zshift_mm": 0.0,
    },
}

CLEAN3ST_ERA_SPECS: tuple[dict[str, Any], ...] = (
    {
        "era_tag": "008294",
        "run": 8294,
        "geom": "TI12Data03",
        "cond": "OFLCOND-FASER-04",
        "glob": "/eos/project/f/faser-commissioning/Tracking/CleanAlignment3ST/008294/filtered-raw/Faser-Physics-008294-*-qop-symmetric.raw",
        "base_dataset_id": 8100,
    },
    {
        "era_tag": "011705",
        "run": 11705,
        "geom": "TI12Data04",
        "cond": "OFLCOND-FASER-06",
        "glob": "/eos/project/f/faser-commissioning/Tracking/CleanAlignment3ST/011705/filtered-raw/Faser-Physics-011705-*-qop-symmetric.raw",
        "base_dataset_id": 8200,
    },
    {
        "era_tag": "016661",
        "run": 16661,
        "geom": "TI12Data04",
        "cond": "OFLCOND-FASER-06",
        "glob": "/eos/project/f/faser-commissioning/Tracking/CleanAlignment3ST/016661/filtered-raw/Faser-Physics-016661-*-qop-symmetric.raw",
        "base_dataset_id": 8300,
    },
)

CLEAN_BIASED_ERA_SPECS: tuple[dict[str, Any], ...] = (
    {
        "era_tag": "011705",
        "run": 11705,
        "geom": "TI12Data04",
        "cond": "OFLCOND-FASER-06",
        "glob": "/eos/project/f/faser-commissioning/Tracking/CleanAlignment/011705/filtered-raw/Faser-Physics-011705-*-filtered.raw",
        "base_dataset_id": 8050,
    },
    {
        "era_tag": "016661",
        "run": 16661,
        "geom": "TI12Data04",
        "cond": "OFLCOND-FASER-06",
        "glob": "/eos/project/f/faser-commissioning/Tracking/CleanAlignment/016661/filtered-raw/Faser-Physics-016661-*-filtered.raw",
        "base_dataset_id": 8070,
    },
)

ENV_UNSET_BLOCK = """_s234_scrub_path() {
    (
        set -f
        IFS=":"
        _out=""
        for _tok in ${1:-}; do
            case "$_tok" in
                ""|*LCG_109*|*lcg/views*|*lcg/releases*|*lcg/contrib*|*conda*|*gcc/15.*|*feat_georotation_tracking_mr*|*exp_stage16_kf_merge_fix*|*geoRotation_calypso_latest*|*build_s232_athena*|*build_s233_athena*|*build_s234_athena*|*round2_validation_92edaf0d*|*Athena/24.0*|*AthenaExternals*|*overlay/c92*|*overlay/s233*|*overlay/s234*)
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
PATH="$(_s234_scrub_path "${PATH:-}")"
export PATH
unset LD_LIBRARY_PATH DYLD_LIBRARY_PATH LD_PRELOAD PYTHONPATH PYTHONHOME CMAKE_PREFIX_PATH CMAKE_CXX_STANDARD \\
    ATLAS_LOCAL_ROOT_BASE AtlasSetup AtlasVersion AtlasProject CMTCONFIG \\
    WorkDir_DIR Calypso_DIR Calypso_PLATFORM Calypso_VERSION Athena_DIR AthenaExternals_DIR Gaudi_DIR \\
    S232WorkDir_DIR S233WorkDir_DIR S234WorkDir_DIR CALIBPATH DATAPATH JOBOPTSEARCHPATH ROOT_INCLUDE_PATH XMLPATH ROOTSYS \\
    CLING_STANDARD_PCH CORAL_AUTH_PATH CORAL_DBLOOKUP_PATH \\
    LCG_RELEASE_BASE LCG_PLATFORM LCG_VERSION LCG_VIEW_DIR QT_PLUGIN_PATH QTLIB \\
    G4PATH G4VERS G4INSTALL G4EXAMPLES \\
    CC CXX FC COMPILER COMPILER_PATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH CPATH LIBRARY_PATH PKG_CONFIG_PATH \\
    CFLAGS CXXFLAGS LDFLAGS CPPFLAGS MAKEFLAGS GNUMAKEFLAGS \\
    CUDA_HOME CUDA_PATH CUDA_ROOT CUDAHOSTCXX \\
    Calypso_SET_UP Calypso_EXTONLY_SET_UP Calypso_RELONLY_SET_UP \\
    Athena_SET_UP Athena_EXTONLY_SET_UP Athena_RELONLY_SET_UP \\
    AthenaExternals_SET_UP AthenaExternals_EXTONLY_SET_UP AthenaExternals_RELONLY_SET_UP \\
    WorkDir_SET_UP WorkDir_EXTONLY_SET_UP WorkDir_RELONLY_SET_UP \\
    S232WorkDir_SET_UP S232WorkDir_EXTONLY_SET_UP S232WorkDir_RELONLY_SET_UP \\
    S233WorkDir_SET_UP S233WorkDir_EXTONLY_SET_UP S233WorkDir_RELONLY_SET_UP \\
    S234WorkDir_SET_UP S234WorkDir_EXTONLY_SET_UP S234WorkDir_RELONLY_SET_UP \\
    FASER_ACTS_MATERIAL_MAP FASER_ACTS_UNROTATED_MATERIAL_MAP \\
    S232_ACTS_IFT_ZSHIFT_MM S233_ACTS_IFT_ZSHIFT_MM S233_ALLOW_REMAP_SKIP_PASSIVE || true
for _pfx in TDAQ_ ASETUP_ G4; do
    for _v in $(compgen -v "$_pfx" 2>/dev/null || true); do
        unset "$_v" || true
    done
done"""


# ---------------------------------------------------------------------------
# 2. XRootD Normalization, Split Locks, Catalog Rewriter & Schedd Query
# ---------------------------------------------------------------------------

def normalize_eos_path(path: str) -> str:
    """Normalize `/eos/project-f/` -> `/eos/project/f/` (and strip trailing whitespace)."""
    p = str(path).strip()
    if p.startswith("/eos/project-f/"):
        return "/eos/project/f/" + p[len("/eos/project-f/"):]
    if p.startswith("root://eosproject.cern.ch//eos/project-f/"):
        return "root://eosproject.cern.ch//eos/project/f/" + p[len("root://eosproject.cern.ch//eos/project-f/"):]
    if p.startswith("root://eosproject.cern.ch/eos/project-f/"):
        return "root://eosproject.cern.ch//eos/project/f/" + p[len("root://eosproject.cern.ch/eos/project-f/"):]
    return p


def to_xrootd_url(path: str) -> str:
    p = normalize_eos_path(path)
    if p.startswith("root://"):
        return p
    if p.startswith("/eos/home-") and len(p) > 12 and p[11] == "/":
        letter = p[10]
        return f"root://eoshome-{letter}.cern.ch//eos/user/{letter}/{p[12:]}"
    if p.startswith("/eos/user/x/"):
        return f"root://eoshome-x.cern.ch/{p}"
    if p.startswith("/eos/user/"):
        return f"root://eosuser.cern.ch/{p}"
    if p.startswith("/eos/experiment/"):
        return f"root://eospublic.cern.ch/{p}"
    if p.startswith("/eos/project/f/"):
        return f"root://eosproject.cern.ch/{p}"
    return p


def _strip_xrootd_prefix(path: str) -> str:
    p = normalize_eos_path(path)
    if p.startswith("root://"):
        idx = p.find("//eos/")
        if idx >= 0:
            return normalize_eos_path(p[idx + 1:])
        idx2 = p.find("/eos/")
        if idx2 >= 0:
            return normalize_eos_path(p[idx2:])
    return p


def matmap_rel_for_geom_and_tag(geom: str, dz_tag: str) -> str:
    """Return overlay-relative Mode-1 rotated material map path for `geom` and `dz_tag`."""
    g = str(geom).strip()
    if g in ("TI12Data05", "TI12MC05"):
        return f"matmaps/matmap_fasernu05_dz_{dz_tag}.json"
    return f"matmaps/matmap_fasernu04_dz_{dz_tag}.json"


def geomdb_rel_for_cfg(cfg: dict[str, Any]) -> str:
    """Return overlay-relative patched geomDB_sqlite path, or empty string when dz_geo == 0.0 (pure CVMFS)."""
    if abs(float(cfg["dz_geo_mm"])) <= 1.0e-6:
        return ""
    return f"geomdb/geomDB_dz_{cfg['dz_tag']}.sqlite"


def _write_atomic(path: Path, text: str, *, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp_{path.name}.{os.getpid()}.s234.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        if mode is not None:
            tmp.chmod(mode)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _copy_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".tmp_{dst.name}.{os.getpid()}.s234.tmp")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink()


def _stratified_sample(paths: list[str], target: int) -> list[str]:
    paths = sorted(paths)
    if target <= 0 or len(paths) <= target:
        return paths
    idxs = (
        [int(round(i * (len(paths) - 1) / float(target - 1))) for i in range(target)]
        if target > 1
        else [0]
    )
    seen: set[int] = set()
    out: list[str] = []
    for ix in idxs:
        while ix in seen and ix + 1 < len(paths):
            ix += 1
        seen.add(ix)
        out.append(paths[ix])
    return out


def rewrite_align_catalog_pfns(
    catalog_xml: str,
    new_dir: str,
    *,
    verify_exists: bool = False,
) -> str:
    clean_dir = new_dir.rstrip("/")
    rewritten_paths: list[str] = []

    def _repl(match: re.Match[str]) -> str:
        prefix, old_pfn, suffix = match.group(1), match.group(2), match.group(3)
        bname = os.path.basename(old_pfn.split(":", 1)[-1] if "://" not in old_pfn else old_pfn)
        new_pfn = f"{clean_dir}/{bname}"
        rewritten_paths.append(new_pfn)
        return f"{prefix}{new_pfn}{suffix}"

    out_xml, n_replaced = re.subn(r'(<pfn\b[^>]*\bname=")([^"]+)(")', _repl, catalog_xml)
    if n_replaced <= 0:
        raise RuntimeError("FAIL-CLOSED CATALOG REWRITE: zero <pfn name=...> entries matched in align catalog!")
    if "/eos/" in out_xml:
        raise RuntimeError("FAIL-CLOSED CATALOG REWRITE: residual /eos/ path remains in rewritten align catalog!")
    if verify_exists:
        missing = [p for p in rewritten_paths if not Path(p).is_file()]
        if missing:
            raise FileNotFoundError(f"FAIL-CLOSED CATALOG REWRITE: missing rewritten align POOL file(s): {missing}")
    return out_xml


def _extract_runs_from_paths(paths: Sequence[str]) -> list[int]:
    out: list[int] = []
    for p in paths:
        m = re.search(r"Faser-Physics-(\d{6})-", str(p))
        if m:
            out.append(int(m.group(1)))
    return out


def assert_job_matches_split(job: dict[str, Any], dataset_split: str) -> None:
    """Fail-closed cross-split separation lock (exits with status code 2 on ANY violation!)."""
    is_mc = bool(job.get("is_mc", False))
    run_main = int(job.get("run", 0))
    runs_set: set[int] = set()
    if run_main != 0:
        runs_set.add(run_main)
    for r in job.get("runs", []) or []:
        runs_set.add(int(r))
    for r_in in _extract_runs_from_paths(job.get("inputs", []) or []):
        runs_set.add(r_in)

    if dataset_split == "mc_lowp":
        if not is_mc:
            print(f"[FATAL BLINDING LOCK] Non-MC job {job.get('job_id')!r} in mc_lowp!", file=sys.stderr)
            sys.exit(2)
        for v in job.values():
            vals = v if isinstance(v, list) else [v]
            for elem in vals:
                if isinstance(elem, str) and any(tok in elem.lower() for tok in FORBIDDEN_DATA_TOKENS):
                    print(f"[FATAL BLINDING LOCK] Real-data path {elem!r} in MC job {job.get('job_id')!r}!", file=sys.stderr)
                    sys.exit(2)
    elif dataset_split == "data2224":
        if is_mc or not runs_set:
            print(f"[FATAL BLINDING LOCK] Invalid MC/empty-run job {job.get('job_id')!r} in data2224!", file=sys.stderr)
            sys.exit(2)
        for r in sorted(runs_set):
            if r <= 0 or r > UNBLINDED_MAX_RUN or r == RUN_8248_EXCLUDED:
                print(
                    f"[FATAL BLINDING LOCK] Run {r} forbidden in data2224 "
                    f"(allowed 1..{UNBLINDED_MAX_RUN}, != {RUN_8248_EXCLUDED})!",
                    file=sys.stderr,
                )
                sys.exit(2)
    elif dataset_split == "raw25_cr":
        if is_mc or not runs_set:
            print(f"[FATAL BLINDING LOCK] Invalid MC/empty-run job {job.get('job_id')!r} in raw25_cr!", file=sys.stderr)
            sys.exit(2)
        if int(job.get("stream_tag", -1)) not in (2, 3):
            print(
                f"[FATAL BLINDING LOCK] Forbidden stream_tag={job.get('stream_tag')!r} on raw25_cr job "
                f"{job.get('job_id')!r} (requires stream_tag in (2, 3))!",
                file=sys.stderr,
            )
            sys.exit(2)
        for r in sorted(runs_set):
            if r <= UNBLINDED_MAX_RUN:
                print(
                    f"[FATAL BLINDING LOCK] Era-A run {r} forbidden in raw25_cr (requires run > {UNBLINDED_MAX_RUN})!",
                    file=sys.stderr,
                )
                sys.exit(2)
    elif dataset_split in ("canary", "clean3st"):
        if is_mc or not runs_set:
            print(f"[FATAL BLINDING LOCK] Invalid MC/empty-run job {job.get('job_id')!r} in {dataset_split}!", file=sys.stderr)
            sys.exit(2)
        if int(job.get("stream_tag", -1)) != STREAM_TAG_CLEAN_ALIGN or int(job.get("sample_kind", -1)) != SAMPLE_KIND_CLEAN_ALIGN:
            print(
                f"[FATAL BLINDING LOCK] {dataset_split} job {job.get('job_id')!r} requires "
                f"stream_tag={STREAM_TAG_CLEAN_ALIGN} and sample_kind={SAMPLE_KIND_CLEAN_ALIGN}!",
                file=sys.stderr,
            )
            sys.exit(2)
        for r in sorted(runs_set):
            if r not in CLEAN_ALIGN_ALLOWED_RUNS:
                print(
                    f"[FATAL BLINDING LOCK] Run {r} forbidden in {dataset_split} "
                    f"(requires {sorted(CLEAN_ALIGN_ALLOWED_RUNS)})!",
                    file=sys.stderr,
                )
                sys.exit(2)
        job_inputs = job.get("inputs") or []
        if not job_inputs:
            print(f"[FATAL BLINDING LOCK] Empty inputs list on {dataset_split} job {job.get('job_id')!r}!", file=sys.stderr)
            sys.exit(2)
        for p in job_inputs:
            lp = _strip_xrootd_prefix(str(p)).split("?", 1)[0]
            if "\x00" in lp or not lp.startswith("/") or ".." in lp.split("/"):
                print(f"[FATAL BLINDING LOCK] Unsafe path {p!r} in {dataset_split}!", file=sys.stderr)
                sys.exit(2)
            np_lp = posixpath.normpath(lp)
            if not np_lp.startswith(CLEAN_ALIGN_ALLOWED_PREFIXES):
                print(
                    f"[FATAL BLINDING LOCK] Input {p!r} (norm={np_lp!r}) outside {CLEAN_ALIGN_ALLOWED_PREFIXES!r}!",
                    file=sys.stderr,
                )
                sys.exit(2)
    else:
        print(f"[FATAL BLINDING LOCK] Unknown --dataset-split {dataset_split!r}", file=sys.stderr)
        sys.exit(2)


def query_healthy_tier1_schedds(
    requested_schedds: list[str] | None = None,
    max_duty: float = MAX_SCHEDD_DUTY,
    timeout_sec: int = 12,
    *,
    live_check: bool = True,
) -> list[str]:
    req_set: list[str] | None = None
    if requested_schedds is not None:
        req_set = []
        seen: set[str] = set()
        for s in requested_schedds:
            fqdn = s.strip().lower()
            if "." not in fqdn:
                fqdn = f"{fqdn}.cern.ch"
            if fqdn in BLACKLISTED_SCHEDDS or fqdn not in HEALTHY_TIER1_SCHEDDS:
                raise RuntimeError(f"FAIL-CLOSED SCHEDD CHECK: {fqdn!r} forbidden (pool={HEALTHY_TIER1_SCHEDDS})")
            if fqdn not in seen:
                seen.add(fqdn)
                req_set.append(fqdn)
        if not req_set:
            raise RuntimeError("FAIL-CLOSED SCHEDD CHECK: empty --schedds list")
        if not live_check:
            return req_set

    cmd = [
        "condor_status", "-schedd", "-af",
        "Name", "TotalIdleJobs", "TotalRunningJobs", "RecentDaemonCoreDutyCycle",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
    if res.returncode != 0:
        raise RuntimeError(f"condor_status -schedd failed (rc={res.returncode}): {res.stderr.strip()}")

    live_table: dict[str, tuple[float, float, float]] = {}
    for line in res.stdout.splitlines():
        parts = line.strip().split()
        if len(parts) < 4:
            continue
        name = parts[0].strip().lower()
        try:
            idle, running, duty = float(parts[1]), float(parts[2]), float(parts[3])
        except ValueError:
            continue
        if math.isfinite(idle) and math.isfinite(running) and math.isfinite(duty):
            live_table[name] = (idle, running, duty)

    pool = req_set if req_set is not None else list(HEALTHY_TIER1_SCHEDDS)
    ranked: list[tuple[float, float, str]] = []
    for name in pool:
        if name in BLACKLISTED_SCHEDDS or name not in HEALTHY_TIER1_SCHEDDS:
            continue
        info = live_table.get(name)
        if info is None:
            if req_set is not None:
                raise RuntimeError(f"FAIL-CLOSED SCHEDD CHECK: {name!r} absent from condor_status")
            continue
        idle, running, duty = info
        if idle < 0.0 or running < 0.0 or not (0.0 <= duty < max_duty):
            if req_set is not None:
                raise RuntimeError(f"FAIL-CLOSED SCHEDD CHECK: {name!r} duty={duty:.3f} >= {max_duty:.2f}")
            continue
        ranked.append((idle + 0.25 * running, duty, name))

    if not ranked:
        raise RuntimeError(f"FAIL-CLOSED SCHEDD CHECK: zero healthy Tier-1 schedds (duty < {max_duty:.2f})")
    ranked.sort()
    return [name for _, _, name in ranked]


def _geom_cond_for_data_run(run: int) -> tuple[str, str]:
    if run < 10000:
        return "TI12Data03", "OFLCOND-FASER-04"
    if run < 14000:
        return "TI12Data04", "OFLCOND-FASER-06"
    if CALONU_RUN_MIN <= run <= CALONU_RUN_MAX:
        return "TI12DataCaloNu", "OFLCOND-FASER-CALONU"
    if run <= UNBLINDED_MAX_RUN:
        return "TI12Data04", "OFLCOND-FASER-06"
    return "TI12Data05", "OFLCOND-FASER-06"


def resolve_phys_to_xaods(
    run: int,
    phys_or_xaod_path: str,
    manifest_runs: dict[str, Any],
    *,
    rec_dir_cache: dict[str, dict[int, str]] | None = None,
    skipped_corrupt_out: list[str] | None = None,
) -> tuple[list[str], str]:
    local_p = _strip_xrootd_prefix(phys_or_xaod_path.strip())
    if local_p.endswith("-xAOD.root"):
        if Path(local_p).name in KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS:
            if skipped_corrupt_out is not None:
                skipped_corrupt_out.append(Path(local_p).name)
            return [], "skipped_corrupt_xaod"
        if not os.path.isfile(local_p):
            raise FileNotFoundError(f"Explicit xAOD missing on EOS: {local_p}")
        return [local_p], "ok"

    r_info = manifest_runs.get(str(run), {})
    reco_tag = str(r_info.get("reco_tag", ""))
    if run < 10000:
        rec_dir = Path(f"/eos/experiment/faser/rec/2022/r0021/{run:06d}")
    elif run < 14000:
        rec_dir = Path(f"/eos/experiment/faser/rec/2023/r0021/{run:06d}")
    elif run <= UNBLINDED_MAX_RUN:
        rec_dir = Path(f"/eos/experiment/faser/rec/2024/r0022/{run:06d}")
    else:
        return [], "blocked_post_eraA"

    if not rec_dir.is_dir():
        raise FileNotFoundError(f"Missing EOS rec/ directory for run {run}: {rec_dir}")

    m = re.search(rf"Faser-Physics-{run:06d}-(\d{{5}})(?:-(\d{{5}}))?-", Path(local_p).name)
    if not m:
        raise RuntimeError(f"Cannot parse segment range from {local_p!r} for run {run} (reco_tag={reco_tag})")
    seg_lo = int(m.group(1))
    seg_hi = int(m.group(2)) if m.group(2) is not None else seg_lo

    rec_key = str(rec_dir)
    if rec_dir_cache is not None and rec_key in rec_dir_cache:
        seg_index = rec_dir_cache[rec_key]
    else:
        seg_index = {}
        pat = re.compile(rf"^Faser-Physics-{run:06d}-(\d{{5}}).*-xAOD\.root$")
        for fname in sorted(os.listdir(rec_dir)):
            if fname in KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS:
                continue
            mm = pat.match(fname)
            if mm:
                s_i = int(mm.group(1))
                if s_i not in seg_index:
                    seg_index[s_i] = str(rec_dir / fname)
        if rec_dir_cache is not None:
            rec_dir_cache[rec_key] = seg_index

    found = [seg_index[seg] for seg in range(seg_lo, seg_hi + 1) if seg in seg_index]
    if skipped_corrupt_out is not None:
        pat_bad = re.compile(rf"^Faser-Physics-{run:06d}-(\d{{5}}).*-xAOD\.root$")
        for bad_fn in sorted(KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS):
            mm_bad = pat_bad.match(bad_fn)
            if mm_bad:
                s_bad = int(mm_bad.group(1))
                if seg_lo <= s_bad <= seg_hi and s_bad not in seg_index:
                    skipped_corrupt_out.append(bad_fn)
    if not found:
        raise FileNotFoundError(f"Zero xAOD files matched {seg_lo:05d}..{seg_hi:05d} in {rec_dir}")
    return found, "ok"


# ---------------------------------------------------------------------------
# 3. Runtime Overlay Tarball Builder (< 120 MiB, overlay_format_version=3, 0 symlinks!)
# ---------------------------------------------------------------------------

def _overlay_meta_path(tar_zst: Path) -> Path:
    return tar_zst.with_name(f"{tar_zst.name}.meta.json")


def _parse_catalog_pool_basenames(cat_path: Path) -> list[str]:
    tree = ET.parse(str(cat_path))
    root = tree.getroot()
    basenames: list[str] = []
    seen: set[str] = set()
    for pfn in root.iter("pfn"):
        name = str(pfn.attrib.get("name", "")).strip()
        if not name:
            continue
        bn = os.path.basename(name.split(":", 1)[-1] if "://" not in name else name)
        if bn and bn not in seen:
            seen.add(bn)
            basenames.append(bn)
    if not basenames:
        raise RuntimeError(f"Zero <pfn> POOL files parsed from catalog: {cat_path}")
    return basenames


def _resolve_cool_bundle(
    bundle_key: str,
    geom_align_dir: Path,
    s233_align_dir: Path,
) -> tuple[Path, Path, list[Path]]:
    """Locate (sqlite_db, catalog_xml, pool_files) for a Stage 234 COOL bundle key."""
    if bundle_key == "oscar_ref":
        cand_dirs = [s233_align_dir / "oscar_ref", s233_align_dir]
        db_name, cat_name = "oscar_inputforalign_4.db", "oscar_align_PoolFileCatalog.xml"
        for d in cand_dirs:
            db_p, cat_p = d / db_name, d / cat_name
            if db_p.is_file() and cat_p.is_file():
                pools = [d / bn for bn in _parse_catalog_pool_basenames(cat_p)]
                for pp in pools:
                    if not (pp.is_file() and pp.stat().st_size > 0):
                        raise FileNotFoundError(f"Missing POOL file for oscar_ref: {pp}")
                return db_p, cat_p, pools
        raise FileNotFoundError(f"Missing frozen oscar_ref COOL bundle under {cand_dirs}")

    if bundle_key == "s233_orig":
        db_p = s233_align_dir / "s233_tracker_align.db"
        cat_p = s233_align_dir / "s233_align_PoolFileCatalog.xml"
        if not (db_p.is_file() and cat_p.is_file()):
            raise FileNotFoundError(f"Missing frozen s233_orig COOL bundle in {s233_align_dir}")
        pools = [s233_align_dir / bn for bn in _parse_catalog_pool_basenames(cat_p)]
        for pp in pools:
            if not (pp.is_file() and pp.stat().st_size > 0):
                raise FileNotFoundError(f"Missing POOL file for s233_orig: {pp}")
        return db_p, cat_p, pools

    cand_dirs = [
        geom_align_dir / "cool" / bundle_key,
        geom_align_dir / "align" / bundle_key,
        geom_align_dir / bundle_key,
    ]
    for d in cand_dirs:
        if not d.is_dir():
            continue
        dbs = sorted(d.glob("*.db"))
        cats = sorted(d.glob("*PoolFileCatalog.xml"))
        if dbs and cats:
            db_p = dbs[0]
            cat_p = cats[0]
            pools = [d / bn for bn in _parse_catalog_pool_basenames(cat_p)]
            for pp in pools:
                if not (pp.is_file() and pp.stat().st_size > 0):
                    raise FileNotFoundError(f"Missing POOL file for {bundle_key}: {pp}")
            return db_p, cat_p, pools

    raise FileNotFoundError(
        f"Missing Stage 234 COOL bundle {bundle_key!r}; checked {[str(c) for c in cand_dirs]}"
    )


def _collect_s234_overlay_sources(
    ov_s234_run: Path,
    c8b_geom_lib: Path,
    geom_align_dir: Path,
    s233_align_dir: Path,
) -> tuple[
    list[tuple[str, Path]],
    list[tuple[str, Path]],
    dict[str, tuple[Path, Path, list[Path]]],
    list[list[Any]],
]:
    """Collect and fingerprint all Stage 234 overlay sources (geomDB, matmaps, COOL bundles, C92, S234, C8b)."""
    c92_root = Path(CALYPSO_92EDAF0D_INSTALL)
    asetup_p = Path(ASETUP_FASER)

    geomdb_files: list[tuple[str, Path]] = []
    matmap_files: list[tuple[str, Path]] = []
    for dz_tag, _dz_val in DZ_GEO_GRID:
        gdb = geom_align_dir / "geomdb" / f"geomDB_dz_{dz_tag}.sqlite"
        if not (gdb.is_file() and gdb.stat().st_size > 0):
            raise FileNotFoundError(f"Missing patched geomDB_sqlite: {gdb}")
        geomdb_files.append((f"geomdb/geomDB_dz_{dz_tag}.sqlite", gdb))

        for det_tag in ("fasernu04", "fasernu05"):
            mp = geom_align_dir / "matmaps" / f"matmap_{det_tag}_dz_{dz_tag}.json"
            if not (mp.is_file() and mp.stat().st_size > 0):
                raise FileNotFoundError(f"Missing Mode-1 rotated matmap JSON: {mp}")
            with mp.open("rb") as fh:
                head = fh.read(64)
            if head[:2] == b"\x1f\x8b" or head.lstrip(b"\xef\xbb\xbf \t\r\n")[:1] != b"{":
                raise RuntimeError(f"Material map is not uncompressed JSON: {mp}")
            matmap_files.append((f"matmaps/matmap_{det_tag}_dz_{dz_tag}.json", mp))

    cool_bundles: dict[str, tuple[Path, Path, list[Path]]] = {}
    for bkey in COOL_BUNDLE_KEYS:
        cool_bundles[bkey] = _resolve_cool_bundle(bkey, geom_align_dir, s233_align_dir)

    fp_paths: list[Path] = [
        asetup_p,
        c92_root / "setup.sh",
        c92_root / "lib" / "libFaserActsGeometryLib.so",
        c92_root / "lib" / "libFaserActsGeometry.so",
        c92_root / "lib" / "libFaserActsKalmanFilter.so",
        c92_root / "lib" / "Calypso.rootmap",
        c92_root / "include" / "FaserDetDescr" / "FaserDetectorID.h",
        c92_root / "include" / "FaserDetDescr" / "FaserRegion.h",
        ov_s234_run / "setup.sh",
        ov_s234_run / "lib" / "libTrkAlgorithms.so",
        ov_s234_run / "lib" / "libS234GeoModelStudy.so",
        ov_s234_run / "lib" / "S234WorkDir.components",
        ov_s234_run / "lib" / "S234WorkDir.confdb2",
        c8b_geom_lib,
    ]
    fp_paths.extend(p for _, p in geomdb_files)
    fp_paths.extend(p for _, p in matmap_files)
    for db_p, cat_p, pools in cool_bundles.values():
        fp_paths.extend([db_p, cat_p])
        fp_paths.extend(pools)

    fingerprints: list[list[Any]] = []
    for p in fp_paths:
        if not p.is_file():
            raise FileNotFoundError(f"Missing overlay source file for fingerprint: {p}")
        st = p.stat()
        fingerprints.append([os.path.realpath(str(p)), int(st.st_size), int(st.st_mtime_ns)])
    fingerprints.sort(key=lambda x: x[0])
    return geomdb_files, matmap_files, cool_bundles, fingerprints


def _verify_s234_overlay_members(tar_zst: Path) -> None:
    """Fail-closed archive verification: size < 120 MiB, ZERO symlinks, all core + DB + matmap members present."""
    if not (tar_zst.is_file() and tar_zst.stat().st_size > 0):
        raise FileNotFoundError(f"Missing or empty overlay tarball: {tar_zst}")
    if tar_zst.stat().st_size >= MAX_OVERLAY_TARZST_BYTES:
        raise RuntimeError(
            f"Overlay tarball {tar_zst} exceeds {MAX_OVERLAY_TARZST_BYTES // (1024 * 1024)} MiB ceiling: "
            f"{tar_zst.stat().st_size / 1048576.0:.2f} MiB"
        )
    res_v = subprocess.run(["tar", "--zstd", "-tvf", str(tar_zst)], capture_output=True, text=True)
    if res_v.returncode != 0:
        raise RuntimeError(f"Failed to verify overlay tarball {tar_zst}: {res_v.stderr.strip()}")
    symlinks: list[str] = []
    members: set[str] = set()
    for ln in res_v.stdout.splitlines():
        if not ln.strip():
            continue
        if ln.startswith("l"):
            symlinks.append(ln)
            continue
        parts = ln.split(None, 5)
        if len(parts) >= 6:
            members.add(parts[5].lstrip("./").rstrip("/"))
    if symlinks:
        raise RuntimeError(
            f"FAIL-CLOSED ZERO-SYMLINK OVERLAY VIOLATION: found {len(symlinks)} symlink(s) in {tar_zst}: "
            f"{symlinks[:5]}"
        )

    req = [
        "asetup.faser",
        "c92/setup.sh",
        "c92/lib/libFaserActsGeometryLib.so",
        "c92/lib/libFaserActsGeometry.so",
        "c92/lib/libFaserActsKalmanFilter.so",
        "c92/include/FaserDetDescr/FaserDetectorID.h",
        "c92/include/FaserDetDescr/FaserRegion.h",
        "s234/setup.sh",
        "s234/lib/libTrkAlgorithms.so",
        "s234/lib/libS234GeoModelStudy.so",
        "s234/lib/S234WorkDir.components",
        "s234/lib/S234WorkDir.confdb2",
        "c8b_preload/libFaserActsGeometryLib.so",
        "cool_dbs/cool_manifest.json",
    ]
    for dz_tag, _ in DZ_GEO_GRID:
        req.append(f"geomdb/geomDB_dz_{dz_tag}.sqlite")
        req.append(f"matmaps/matmap_fasernu04_dz_{dz_tag}.json")
        req.append(f"matmaps/matmap_fasernu05_dz_{dz_tag}.json")

    missing = [m for m in req if m not in members]
    if missing:
        raise RuntimeError(f"FAIL-CLOSED OVERLAY VERIFICATION: missing required members: {missing[:15]}")

    for forbidden in (
        "s234/lib/libFaserActsGeometryLib.so",
        "s234/lib/libFaserActsGeometry.so",
        "s234/lib/libFaserActsKalmanFilter.so",
        "s234/python/FaserActsGeometry",
        "s234/python/TrkAlgorithms",
        "s234/python/FaserActsKalmanFilter",
    ):
        if forbidden in members or any(m.startswith(forbidden + "/") for m in members):
            raise RuntimeError(f"FAIL-CLOSED 2-TARGET/SHADOWING VIOLATION: forbidden member {forbidden!r} in overlay!")

    for bkey in COOL_BUNDLE_KEYS:
        b_pfx = f"cool_dbs/{bkey}/"
        b_mems = [m for m in members if m.startswith(b_pfx)]
        has_db = any(m.endswith(".db") for m in b_mems)
        has_cat = any(m.endswith("PoolFileCatalog.xml") for m in b_mems)
        has_pool = any(m.endswith(".pool.root") for m in b_mems)
        if not (has_db and has_cat and has_pool):
            raise RuntimeError(
                f"FAIL-CLOSED COOL BUNDLE VERIFICATION for {bkey!r}: "
                f"has_db={has_db}, has_cat={has_cat}, has_pool={has_pool}"
            )


def build_env_c_s234_overlay_tarball(
    dst_path: Path,
    *,
    ov_s234_run: Path = DEFAULT_OV_S234_RUN,
    c8b_geom_lib: Path = DEFAULT_FROZEN_S233_GEOM_LIB,
    geom_align_dir: Path = DEFAULT_S234_GEOM_ALIGN_DIR,
    s233_align_dir: Path = DEFAULT_S233_ALIGN_DIR,
) -> dict[str, Any]:
    """Build `< 120 MiB` Stage 234 Env C runtime overlay tar.zst (`overlay_format_version=3`, **0 symlinks**)."""
    t0 = time.monotonic()
    c92_root = Path(CALYPSO_92EDAF0D_INSTALL)
    asetup_p = Path(ASETUP_FASER)
    for req_p in (c92_root, ov_s234_run, c8b_geom_lib, asetup_p):
        if not req_p.exists():
            raise FileNotFoundError(f"Missing required Env C Stage 234 overlay source: {req_p}")

    strip_bin = shutil.which("strip") or "/usr/bin/strip"
    if not Path(strip_bin).is_file():
        raise FileNotFoundError(f"Missing strip binary required for debug-stripping *.so copies: {strip_bin}")

    for req_s234 in (
        "setup.sh",
        "lib/libTrkAlgorithms.so",
        "lib/libS234GeoModelStudy.so",
        "lib/S234WorkDir.components",
        "lib/S234WorkDir.confdb2",
    ):
        lp = ov_s234_run / req_s234
        if not (lp.is_file() and lp.stat().st_size > 0):
            raise FileNotFoundError(
                f"Missing or empty compiled 2-target S234WorkDir artifact: {lp} (run build_s234_athena.sh first!)"
            )

    # Strict 2-target hygiene: ZERO FaserActsGeometry/KalmanFilter libs & ZERO PYTHONPATH shadowing!
    for forbidden_s234 in (
        "lib/libFaserActsGeometryLib.so",
        "lib/libFaserActsGeometry.so",
        "lib/libFaserActsKalmanFilter.so",
        "python/FaserActsGeometry",
        "python/TrkAlgorithms",
        "python/FaserActsKalmanFilter",
    ):
        fp_bad = ov_s234_run / forbidden_s234
        if fp_bad.exists():
            raise RuntimeError(f"Forbidden duplicate/shadowing artifact in S234WorkDir: {fp_bad}")

    comp_txt = (ov_s234_run / "lib" / "S234WorkDir.components").read_text(encoding="utf-8")
    for req_comp in ("S234GeoModelStudyAlg", "MergeTracksAlg"):
        if req_comp not in comp_txt:
            raise RuntimeError(f"Missing required Gaudi component {req_comp!r} in S234WorkDir.components!")

    geomdb_files, matmap_files, cool_bundles, fingerprints = _collect_s234_overlay_sources(
        ov_s234_run, c8b_geom_lib, geom_align_dir, s233_align_dir
    )

    dst_path = dst_path.expanduser().resolve()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = dst_path.with_name(f".tmp_{dst_path.stem}.{os.getpid()}.tar")
    tmp_zst = dst_path.with_name(f".tmp_{dst_path.name}.{os.getpid()}.s234.tmp")

    n_files = 0
    n_symlinks = 0
    n_deref_symlinks = 0
    n_skipped_dbg = 0
    n_stripped_so = 0
    bytes_saved_strip = 0
    skip_dirs = {"objects-RelWithDebInfo", "objects-Release", "src", "include", "test", "tests", "__pycache__"}

    with tempfile.TemporaryDirectory(prefix=f"s234_strip_{os.getpid()}_") as strip_tmpdir:
        strip_dir_p = Path(strip_tmpdir)

        def _add_stripped_so(tar: tarfile.TarFile, real_so_path: str, arc_name: str, mode: int = 0o755) -> None:
            nonlocal n_files, n_stripped_so, bytes_saved_strip
            tmp_so = strip_dir_p / f"lib_{n_stripped_so}_{os.path.basename(real_so_path)}"
            shutil.copy2(real_so_path, tmp_so)
            orig_size = tmp_so.stat().st_size
            os.chmod(tmp_so, 0o755)
            sres = subprocess.run([strip_bin, "--strip-debug", str(tmp_so)], capture_output=True, text=True)
            if sres.returncode != 0:
                raise RuntimeError(f"strip --strip-debug failed on {real_so_path}: {sres.stderr.strip()}")
            new_size = tmp_so.stat().st_size
            ti = tarfile.TarInfo(name=arc_name)
            ti.type = tarfile.REGTYPE
            ti.mode = mode
            ti.size = new_size
            ti.mtime = int(os.path.getmtime(real_so_path))
            with tmp_so.open("rb") as fh:
                tar.addfile(ti, fileobj=fh)
            tmp_so.unlink()
            n_stripped_so += 1
            bytes_saved_strip += max(0, orig_size - new_size)
            n_files += 1

        def _add_reg_file(tar: tarfile.TarFile, real_file_path: str, arc_name: str) -> None:
            nonlocal n_files
            st = os.stat(real_file_path)
            ti = tarfile.TarInfo(name=arc_name)
            ti.type = tarfile.REGTYPE
            ti.mode = st.st_mode & 0o777
            ti.size = st.st_size
            ti.mtime = int(st.st_mtime)
            with open(real_file_path, "rb") as fh:
                tar.addfile(ti, fileobj=fh)
            n_files += 1

        def _add_tree_zero_symlinks(tar: tarfile.TarFile, src_root: Path, arc_prefix: str) -> None:
            nonlocal n_deref_symlinks, n_skipped_dbg
            allowed_real = os.path.realpath(str(src_root)).rstrip("/")
            ti_root = tarfile.TarInfo(name=arc_prefix)
            ti_root.type = tarfile.DIRTYPE
            ti_root.mode = 0o755
            tar.addfile(ti_root)

            for dirpath, dirnames, filenames in os.walk(str(src_root), followlinks=False):
                dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
                rel_dir = os.path.relpath(dirpath, str(src_root))
                base_arc = arc_prefix if rel_dir == "." else f"{arc_prefix}/{rel_dir}"

                for dname in list(dirnames):
                    full_d = os.path.join(dirpath, dname)
                    arc_d = f"{base_arc}/{dname}"
                    if os.path.islink(full_d):
                        tgt = os.readlink(full_d)
                        real_d = os.path.realpath(full_d)
                        if (
                            tgt.startswith("/")
                            or "/eos/" in tgt
                            or not (real_d == allowed_real or real_d.startswith(allowed_real + "/"))
                        ):
                            raise RuntimeError(f"Forbidden escaping dir symlink in overlay: {full_d} -> {tgt}")
                        # Dereference safe internal dir symlink by pruning from raw walk & walking its target
                        dirnames.remove(dname)
                        n_deref_symlinks += 1
                        _add_tree_zero_symlinks(tar, Path(real_d), arc_d)
                    else:
                        ti_d = tarfile.TarInfo(name=arc_d)
                        ti_d.type = tarfile.DIRTYPE
                        ti_d.mode = 0o755
                        tar.addfile(ti_d)

                for fname in sorted(filenames):
                    if (
                        fname.endswith(".dbg")
                        or fname.endswith(".pyc")
                        or fname.endswith("_test.py")
                        or (fname.startswith("test_") and fname.endswith(".py"))
                    ):
                        n_skipped_dbg += 1
                        continue
                    full_f = os.path.join(dirpath, fname)
                    arc_f = f"{base_arc}/{fname}"
                    real_f = full_f
                    if os.path.islink(full_f):
                        tgt = os.readlink(full_f)
                        real_f = os.path.realpath(full_f)
                        if (
                            tgt.startswith("/")
                            or "/eos/" in tgt
                            or not real_f.startswith(allowed_real + "/")
                            or not os.path.isfile(real_f)
                        ):
                            raise RuntimeError(f"Forbidden escaping/broken file symlink in overlay: {full_f} -> {tgt}")
                        n_deref_symlinks += 1
                    if fname.endswith(".so") or ".so." in fname:
                        _add_stripped_so(tar, real_f, arc_f)
                    else:
                        _add_reg_file(tar, real_f, arc_f)

        def _add_dereferenced_headers(
            tar: tarfile.TarFile, inc_root: Path, arc_prefix: str, allowed_root: Path
        ) -> None:
            if not inc_root.is_dir():
                raise FileNotFoundError(f"Missing required include directory: {inc_root}")
            allowed_real = os.path.realpath(str(allowed_root)).rstrip("/")
            header_exts = (".h", ".hh", ".hpp", ".icc", ".ipp", ".tcc", ".def")
            seen_real_dirs: set[str] = set()
            ti_root = tarfile.TarInfo(name=arc_prefix)
            ti_root.type = tarfile.DIRTYPE
            ti_root.mode = 0o755
            tar.addfile(ti_root)
            for dirpath, dirnames, filenames in os.walk(str(inc_root), followlinks=True):
                real_dir = os.path.realpath(dirpath)
                if not (real_dir == allowed_real or real_dir.startswith(allowed_real + "/")):
                    raise RuntimeError(f"Forbidden escaping symlink under {inc_root}: {dirpath} -> {real_dir}")
                if real_dir in seen_real_dirs:
                    dirnames[:] = []
                    continue
                seen_real_dirs.add(real_dir)
                dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
                rel_dir = os.path.relpath(dirpath, str(inc_root))
                base_arc = arc_prefix if rel_dir == "." else f"{arc_prefix}/{rel_dir}"
                if rel_dir != ".":
                    ti_d = tarfile.TarInfo(name=base_arc)
                    ti_d.type = tarfile.DIRTYPE
                    ti_d.mode = 0o755
                    tar.addfile(ti_d)
                for fname in sorted(filenames):
                    if not fname.endswith(header_exts):
                        continue
                    full_f = os.path.join(dirpath, fname)
                    real_f = os.path.realpath(full_f)
                    if not real_f.startswith(allowed_real + "/"):
                        raise RuntimeError(f"Forbidden escaping header symlink under {inc_root}: {full_f} -> {real_f}")
                    if not os.path.isfile(real_f):
                        continue
                    _add_reg_file(tar, real_f, f"{base_arc}/{fname}")

        try:
            with tarfile.open(tmp_tar, "w") as tar:
                _add_tree_zero_symlinks(tar, c92_root, "c92")
                _add_dereferenced_headers(tar, c92_root / "include", "c92/include", c92_root)
                _add_tree_zero_symlinks(tar, ov_s234_run, "s234")

                # Frozen S233 libFaserActsGeometryLib.so strictly for C8b LD_PRELOAD control
                _add_stripped_so(
                    tar,
                    os.path.realpath(str(c8b_geom_lib)),
                    "c8b_preload/libFaserActsGeometryLib.so",
                )

                # All 7 patched geomDB_sqlite files
                for arc_rel, gdb_p in geomdb_files:
                    _add_reg_file(tar, os.path.realpath(str(gdb_p)), arc_rel)

                # All 14 Mode-1 rotated material map JSONs (FASERNU-04 + FASERNU-05)
                for arc_rel, mp_p in matmap_files:
                    _add_reg_file(tar, os.path.realpath(str(mp_p)), arc_rel)

                # All 11 COOL DB bundles (PFNs sanitized to basenames, ZERO /eos/ paths in tarball!) + cool_manifest.json
                cool_manifest: dict[str, dict[str, Any]] = {}
                for bkey, (db_p, cat_p, pools) in sorted(cool_bundles.items()):
                    b_arc = f"cool_dbs/{bkey}"
                    _add_reg_file(tar, os.path.realpath(str(db_p)), f"{b_arc}/{db_p.name}")
                    raw_cat_txt = cat_p.read_text(encoding="utf-8")
                    sanitized_cat = rewrite_align_catalog_pfns(raw_cat_txt, ".")
                    tmp_cat = strip_dir_p / f"sanitized_{bkey}_{cat_p.name}"
                    tmp_cat.write_text(sanitized_cat, encoding="utf-8")
                    _add_reg_file(tar, str(tmp_cat), f"{b_arc}/{cat_p.name}")
                    for pp in pools:
                        _add_reg_file(tar, os.path.realpath(str(pp)), f"{b_arc}/{pp.name}")
                    cool_manifest[bkey] = {
                        "dir": b_arc,
                        "db": f"{b_arc}/{db_p.name}",
                        "catalog": f"{b_arc}/{cat_p.name}",
                        "n_pools": len(pools),
                    }
                cm_path = strip_dir_p / "cool_manifest.json"
                cm_path.write_text(json.dumps(cool_manifest, indent=2) + "\n", encoding="utf-8")
                _add_reg_file(tar, str(cm_path), "cool_dbs/cool_manifest.json")

                # asetup.faser
                _add_reg_file(tar, os.path.realpath(str(asetup_p)), "asetup.faser")

            res = subprocess.run(
                ["zstd", "-T1", "-3", "-q", "-f", str(tmp_tar), "-o", str(tmp_zst)],
                capture_output=True, text=True,
            )
            if res.returncode != 0:
                raise RuntimeError(f"zstd compression failed: {res.stderr.strip()}")
            zst_size = tmp_zst.stat().st_size
            if zst_size >= MAX_OVERLAY_TARZST_BYTES:
                raise RuntimeError(
                    f"FAIL-CLOSED OVERLAY SIZE CHECK: {tmp_zst} is {zst_size / 1048576.0:.2f} MiB "
                    f"(>= {MAX_OVERLAY_TARZST_BYTES // (1024 * 1024)} MiB ceiling)!"
                )
            _verify_s234_overlay_members(tmp_zst)
            os.replace(tmp_zst, dst_path)
            meta_payload = {
                "schema_version": SCHEMA_VERSION,
                "overlay_format_version": OVERLAY_FORMAT_VERSION,
                "ov_s234_run": os.path.realpath(str(ov_s234_run)),
                "c8b_geom_lib": os.path.realpath(str(c8b_geom_lib)),
                "geom_align_dir": os.path.realpath(str(geom_align_dir)),
                "s233_align_dir": os.path.realpath(str(s233_align_dir)),
                "size_bytes": int(zst_size),
                "n_files": n_files,
                "n_symlinks": n_symlinks,
                "n_deref_symlinks": n_deref_symlinks,
                "n_stripped_so": n_stripped_so,
                "mb_saved_strip": round(bytes_saved_strip / 1048576.0, 3),
                "cool_bundles": list(COOL_BUNDLE_KEYS),
                "dz_geo_tags": [t for t, _ in DZ_GEO_GRID],
                "fingerprints": fingerprints,
            }
            _write_atomic(_overlay_meta_path(dst_path), json.dumps(meta_payload, indent=2) + "\n")
        finally:
            if tmp_tar.exists():
                tmp_tar.unlink()
            if tmp_zst.exists():
                tmp_zst.unlink()

    return {
        "status": "built",
        "overlay_format_version": OVERLAY_FORMAT_VERSION,
        "path": str(dst_path),
        "meta_path": str(_overlay_meta_path(dst_path)),
        "size_mb": round(dst_path.stat().st_size / 1048576.0, 3),
        "n_files": n_files,
        "n_symlinks": n_symlinks,
        "n_deref_symlinks": n_deref_symlinks,
        "n_skipped_dbg": n_skipped_dbg,
        "n_stripped_so": n_stripped_so,
        "mb_saved_strip": round(bytes_saved_strip / 1048576.0, 3),
        "wall_s": round(time.monotonic() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 4. Frozen Stage 231 Metadata Extractors (0-Thread uproot!)
# ---------------------------------------------------------------------------

def _extract_s231_data_meta_by_run(
    s231_vault_path: Path,
    *,
    dataset_split: str,
) -> dict[int, dict[int, dict[str, Any]]]:
    """Extract per-run metadata (uid64, BCID, raw PMT/timing) from frozen S231 vaults via 0-thread uproot."""
    import uproot

    if not s231_vault_path.is_file():
        raise FileNotFoundError(f"Missing frozen Stage 231 vault: {s231_vault_path}")

    by_run: dict[int, dict[int, dict[str, Any]]] = {}
    keep_branches = [
        "uid64", "event_id", "run", "dataset_id", "is_mc", "sample_kind",
        "stream_tag", "era_id", "dist_coll", "tap", "input_bits",
        "pmt_q_raw", "pmt_status", "pmt_bcid", "pmt_trig", "pmt_loc",
        "gm_q_raw", "gm_status", "gm_loc", "gm_trig",
    ]
    _triv_exec = uproot.TrivialExecutor()
    with uproot.open(
        str(s231_vault_path),
        handler=uproot.MultithreadedFileSource,
        use_threads=False,
        num_workers=1,
        array_cache=None,
        decompression_executor=_triv_exec,
        interpretation_executor=_triv_exec,
    ) as tf:
        if "s231_events" not in tf:
            raise RuntimeError(f"Missing s231_events tree in {s231_vault_path}")
        tr = tf["s231_events"]
        avail = set(tr.keys())
        missing = sorted(set(keep_branches) - avail)
        if missing:
            raise RuntimeError(f"Missing required metadata branches in {s231_vault_path}: {missing}")

        for arr in tr.iterate(
            keep_branches,
            step_size=250_000,
            library="np",
            decompression_executor=_triv_exec,
            interpretation_executor=_triv_exec,
        ):
            run_a = np.asarray(arr["run"], dtype=np.int64)
            n = int(run_a.size)
            if n == 0:
                continue
            ev_is_mc = np.asarray(arr["is_mc"], dtype=np.uint8) != 0
            stag_a = np.asarray(arr["stream_tag"], dtype=np.uint8)

            if dataset_split == "data2224":
                bad = ev_is_mc | (run_a <= 0) | (run_a > UNBLINDED_MAX_RUN) | (run_a == RUN_8248_EXCLUDED)
                if np.any(bad):
                    i0 = int(np.flatnonzero(bad)[0])
                    print(f"[FATAL BLINDING LOCK] Out-of-split row run={int(run_a[i0])} in {s231_vault_path}", file=sys.stderr)
                    sys.exit(2)
            elif dataset_split == "raw25_cr":
                bad = ev_is_mc | (run_a <= UNBLINDED_MAX_RUN) | (stag_a != 3)
                if np.any(bad):
                    i0 = int(np.flatnonzero(bad)[0])
                    print(
                        f"[FATAL BLINDING LOCK] Out-of-split or non-CR row run={int(run_a[i0])} "
                        f"stream_tag={int(stag_a[i0])} in {s231_vault_path}!",
                        file=sys.stderr,
                    )
                    sys.exit(2)
            else:
                print(f"[FATAL BLINDING LOCK] Unsupported split {dataset_split!r} for S231 data vault!", file=sys.stderr)
                sys.exit(2)

            uid_a = np.asarray(arr["uid64"], dtype=np.uint64)
            evid_a = np.asarray(arr["event_id"], dtype=np.int64)
            dsid_a = np.asarray(arr["dataset_id"], dtype=np.int64)
            sk_a = np.asarray(arr["sample_kind"], dtype=np.uint8)
            era_a = np.asarray(arr["era_id"], dtype=np.uint8)
            dc_a = np.asarray(arr["dist_coll"], dtype=np.int32)
            tap_a = np.asarray(arr["tap"], dtype=np.int32)
            ib_a = np.asarray(arr["input_bits"], dtype=np.int32)
            pq_a = np.asarray(arr["pmt_q_raw"], dtype=np.float64)
            ps_a = np.asarray(arr["pmt_status"], dtype=np.int64)
            pb_a = np.asarray(arr["pmt_bcid"], dtype=np.float64)
            pt_a = np.asarray(arr["pmt_trig"], dtype=np.float64)
            pl_a = np.asarray(arr["pmt_loc"], dtype=np.float64)
            gq_a = np.asarray(arr["gm_q_raw"], dtype=np.float64)
            gs_a = np.asarray(arr["gm_status"], dtype=np.int64)
            gl_a = np.asarray(arr["gm_loc"], dtype=np.float64)
            gt_a = np.asarray(arr["gm_trig"], dtype=np.float64)

            for i in range(n):
                r_i = int(run_a[i])
                ev_i = int(evid_a[i])
                rmap = by_run.setdefault(r_i, {})
                rmap[ev_i] = {
                    "uid64": int(uid_a[i]),
                    "run": r_i,
                    "event_id": ev_i,
                    "dataset_id": int(dsid_a[i]),
                    "sample_kind": int(sk_a[i]),
                    "stream_tag": int(stag_a[i]),
                    "era_id": int(era_a[i]),
                    "dist_coll": int(dc_a[i]),
                    "tap": int(tap_a[i]),
                    "input_bits": int(ib_a[i]),
                    "dead_vetonu_hv": bool(r_i in DEAD_VETONU_HV_RUNS),
                    "pmt_q_raw": [float(x) for x in pq_a[i]],
                    "pmt_status": [int(x) for x in ps_a[i]],
                    "pmt_bcid": [float(x) for x in pb_a[i]],
                    "pmt_trig": [float(x) for x in pt_a[i]],
                    "pmt_loc": [float(x) for x in pl_a[i]],
                    "has_vetogm": bool(gq_a.shape[1] >= 2 and np.any(np.isfinite(gq_a[i, :2]))),
                    "gm_q_raw": [float(x) for x in gq_a[i]],
                    "gm_status": [int(x) for x in gs_a[i]],
                    "gm_loc": [float(x) for x in gl_a[i]],
                    "gm_trig": [float(x) for x in gt_a[i]],
                }
    return by_run


# ---------------------------------------------------------------------------
# 5. Wave 0–4 Job Plan Builders (656 Total Shards!)
# ---------------------------------------------------------------------------

def _make_cfg_fields(cfg_id: int, geom: str) -> dict[str, Any]:
    cfg = CONFIG_SPECS[int(cfg_id)]
    return {
        "config_id": int(cfg["config_id"]),
        "config_name": str(cfg["config_name"]),
        "dz_geo_mm": float(cfg["dz_geo_mm"]),
        "dz_tag": str(cfg["dz_tag"]),
        "ift_env_margin_mm": float(cfg["ift_env_margin_mm"]),
        "align_bundle": str(cfg["align_bundle"]),
        "use_c8b_preload": bool(cfg["use_c8b_preload"]),
        "expect_stock_geom_lib": bool(cfg["expect_stock_geom_lib"]),
        "s233_acts_ift_zshift_mm": float(cfg["s233_acts_ift_zshift_mm"]),
        "geomdb_rel": geomdb_rel_for_cfg(cfg),
        "matmap_rel": matmap_rel_for_geom_and_tag(geom, str(cfg["dz_tag"])),
    }


def build_wave0_canary_jobs() -> list[dict[str, Any]]:
    """Wave 0 (`canary`): exactly 17 shards (C8a 3, C2 4, C8b 3, C6_ERA_RES 3, bias_proof 4).

    All 4 unbiased canary configs (C8a, C2, C8b, C6_ERA_RES_DZ27) use IDENTICAL physical input slices,
    `nevents`, and config-independent `(dataset_id, file_seq)` per era for 1:1 paired comparisons.
    Biased `CleanAlignment` shards emit to `s234_biasproof_*` (never mixing into `*canary*` vaults).
    """
    jobs: list[dict[str, Any]] = []
    era_files_3st: dict[str, list[str]] = {}
    for spec in CLEAN3ST_ERA_SPECS:
        files = sorted(glob.glob(str(spec["glob"])))
        if not files:
            raise FileNotFoundError(f"Missing CleanAlignment3ST raw files: {spec['glob']}")
        era_files_3st[str(spec["era_tag"])] = files

    # Canonical primary slice per era (shared identically across C8a, C2, C8b, C6_ERA_RES_DZ27!)
    primary_slice_by_era: dict[str, dict[str, Any]] = {}
    for spec in CLEAN3ST_ERA_SPECS:
        etag = str(spec["era_tag"])
        sampled = _stratified_sample(era_files_3st[etag], 4)
        primary_slice_by_era[etag] = {
            "inputs": [to_xrootd_url(sampled[0])],
            "nevents": 4600 if etag == "016661" else -1,
            "dataset_id": int(spec["base_dataset_id"]),
            "file_seq": 0,
            "extra_16661_input": to_xrootd_url(sampled[1]) if len(sampled) > 1 else to_xrootd_url(sampled[0]),
        }

    # 1, 2, 3, 4: C8a (3), C2 (3 primary + 1 extra 016661_s1 = 4), C8b (3), C6_ERA_RES (3)
    for cfg_id, short_cfg in ((8, "c8a"), (2, "c2"), (9, "c8b"), (10, "c6era")):
        cfg_name = CONFIG_SPECS[cfg_id]["config_name"]
        for spec in CLEAN3ST_ERA_SPECS:
            etag = str(spec["era_tag"])
            psl = primary_slice_by_era[etag]
            jrec = {
                "job_id": f"s234_w0_{short_cfg}_{etag}" + ("_s0" if (cfg_id == 2 and etag == "016661") else ""),
                "vault_group": f"s234_canary_{cfg_name}_{etag}",
                "input_mode": "clean_align_raw",
                "is_mc": False,
                "run": int(spec["run"]),
                "geom": str(spec["geom"]),
                "cond": str(spec["cond"]),
                "dataset_id": int(psl["dataset_id"]),
                "file_seq": int(psl["file_seq"]),
                "sample_kind": SAMPLE_KIND_CLEAN_ALIGN,
                "stream_tag": STREAM_TAG_CLEAN_ALIGN,
                "inputs": list(psl["inputs"]),
                "skip": 0,
                "nevents": int(psl["nevents"]),
                **_make_cfg_fields(cfg_id, str(spec["geom"])),
            }
            assert_job_matches_split(jrec, "canary")
            jobs.append(jrec)
            if cfg_id == 2 and etag == "016661":
                jrec_s1 = {
                    "job_id": "s234_w0_c2_016661_s1",
                    "vault_group": f"s234_canary_{cfg_name}_{etag}",
                    "input_mode": "clean_align_raw",
                    "is_mc": False,
                    "run": int(spec["run"]),
                    "geom": str(spec["geom"]),
                    "cond": str(spec["cond"]),
                    "dataset_id": int(psl["dataset_id"]),
                    "file_seq": 1,
                    "sample_kind": SAMPLE_KIND_CLEAN_ALIGN,
                    "stream_tag": STREAM_TAG_CLEAN_ALIGN,
                    "inputs": [str(psl["extra_16661_input"])],
                    "skip": 0,
                    "nevents": 4600,
                    **_make_cfg_fields(cfg_id, str(spec["geom"])),
                }
                assert_job_matches_split(jrec_s1, "canary")
                jobs.append(jrec_s1)

    # 5. bias_proof (4 shards: CleanAlignment/{011705, 016661} x {C0_BEFORE_OFF, C6_SWEEP_2700})
    # Distinct vault_group prefix `s234_biasproof_` (NEVER `s234_canary_`)!
    for spec in CLEAN_BIASED_ERA_SPECS:
        files_b = sorted(glob.glob(str(spec["glob"])))
        if not files_b:
            raise FileNotFoundError(f"Missing CleanAlignment biased raw files: {spec['glob']}")
        picked = _stratified_sample(files_b, 1)
        etag = str(spec["era_tag"])
        for cfg_id, short_cfg in ((0, "c0"), (6, "c6")):
            jrec = {
                "job_id": f"s234_w0_bias_{short_cfg}_{etag}",
                "vault_group": f"s234_biasproof_{CONFIG_SPECS[cfg_id]['config_name']}_{etag}",
                "input_mode": "clean_align_raw",
                "is_mc": False,
                "run": int(spec["run"]),
                "geom": str(spec["geom"]),
                "cond": str(spec["cond"]),
                "dataset_id": int(spec["base_dataset_id"]),
                "file_seq": 0,
                "sample_kind": SAMPLE_KIND_CLEAN_ALIGN,
                "stream_tag": STREAM_TAG_CLEAN_ALIGN,
                "inputs": [to_xrootd_url(fp) for fp in picked],
                "skip": 0,
                "nevents": 4600 if etag == "016661" else -1,
                **_make_cfg_fields(cfg_id, str(spec["geom"])),
            }
            assert_job_matches_split(jrec, "canary")
            jobs.append(jrec)

    assert len(jobs) == 17, f"Expected exactly 17 Wave-0 canary jobs, got {len(jobs)}"
    return jobs


def build_wave1_clean3st_jobs() -> list[dict[str, Any]]:
    """Wave 1 (`clean3st`): exactly 333 shards (45 unbiased 3ST slices x 7 configs + 6x3 scan on 016661)."""
    slices: list[dict[str, Any]] = []
    # 008294: 15 slices x 2 files
    f_8294 = _stratified_sample(sorted(glob.glob(str(CLEAN3ST_ERA_SPECS[0]["glob"]))), 30)
    if len(f_8294) < 30:
        raise FileNotFoundError(f"Expected >= 30 CleanAlignment3ST 008294 files, found {len(f_8294)}")
    for s_i in range(15):
        slices.append({
            "spec": CLEAN3ST_ERA_SPECS[0],
            "slice_idx": s_i,
            "inputs": [to_xrootd_url(f_8294[2 * s_i]), to_xrootd_url(f_8294[2 * s_i + 1])],
            "skip": 0,
            "nevents": -1,
        })

    # 011705: 15 slices x 1 file
    f_11705 = _stratified_sample(sorted(glob.glob(str(CLEAN3ST_ERA_SPECS[1]["glob"]))), 15)
    if len(f_11705) < 15:
        raise FileNotFoundError(f"Expected >= 15 CleanAlignment3ST 011705 files, found {len(f_11705)}")
    for s_i in range(15):
        slices.append({
            "spec": CLEAN3ST_ERA_SPECS[1],
            "slice_idx": s_i,
            "inputs": [to_xrootd_url(f_11705[s_i])],
            "skip": 0,
            "nevents": -1,
        })

    # 016661: 15 half-file slices (~4,600 ev each across 8 stratified files)
    f_16661 = _stratified_sample(sorted(glob.glob(str(CLEAN3ST_ERA_SPECS[2]["glob"]))), 8)
    if len(f_16661) < 8:
        raise FileNotFoundError(f"Expected >= 8 CleanAlignment3ST 016661 files, found {len(f_16661)}")
    for s_i in range(15):
        f_idx = s_i // 2
        half = s_i % 2
        slices.append({
            "spec": CLEAN3ST_ERA_SPECS[2],
            "slice_idx": s_i,
            "inputs": [to_xrootd_url(f_16661[f_idx])],
            "skip": 4600 * half,
            "nevents": 4600,
        })

    assert len(slices) == 45
    jobs: list[dict[str, Any]] = []
    main_cfgs = (0, 1, 3, 4, 5, 6, 7)
    for cfg_id in main_cfgs:
        cfg_name = CONFIG_SPECS[cfg_id]["config_name"]
        for sl in slices:
            spec = sl["spec"]
            etag = str(spec["era_tag"])
            s_i = int(sl["slice_idx"])
            jrec = {
                "job_id": f"s234_w1_c{cfg_id:02d}_{etag}_s{s_i:02d}",
                "vault_group": f"s234_clean3st_{cfg_name}_{etag}",
                "input_mode": "clean_align_raw",
                "is_mc": False,
                "run": int(spec["run"]),
                "geom": str(spec["geom"]),
                "cond": str(spec["cond"]),
                "dataset_id": int(spec["base_dataset_id"]),
                "file_seq": s_i,
                "sample_kind": SAMPLE_KIND_CLEAN_ALIGN,
                "stream_tag": STREAM_TAG_CLEAN_ALIGN,
                "inputs": list(sl["inputs"]),
                "skip": int(sl["skip"]),
                "nevents": int(sl["nevents"]),
                **_make_cfg_fields(cfg_id, str(spec["geom"])),
            }
            assert_job_matches_split(jrec, "clean3st")
            jobs.append(jrec)

    # 7-point scan anchors (11, 12, 13) on first 6 slices of 016661 (6 x 3 = 18 shards)
    slices_16661 = [sl for sl in slices if sl["spec"]["era_tag"] == "016661"][:6]
    for cfg_id in (11, 12, 13):
        cfg_name = CONFIG_SPECS[cfg_id]["config_name"]
        for sl in slices_16661:
            spec = sl["spec"]
            etag = str(spec["era_tag"])
            s_i = int(sl["slice_idx"])
            jrec = {
                "job_id": f"s234_w1_c{cfg_id:02d}_{etag}_s{s_i:02d}",
                "vault_group": f"s234_clean3st_{cfg_name}_{etag}",
                "input_mode": "clean_align_raw",
                "is_mc": False,
                "run": int(spec["run"]),
                "geom": str(spec["geom"]),
                "cond": str(spec["cond"]),
                "dataset_id": int(spec["base_dataset_id"]),
                "file_seq": s_i,
                "sample_kind": SAMPLE_KIND_CLEAN_ALIGN,
                "stream_tag": STREAM_TAG_CLEAN_ALIGN,
                "inputs": list(sl["inputs"]),
                "skip": int(sl["skip"]),
                "nevents": int(sl["nevents"]),
                **_make_cfg_fields(cfg_id, str(spec["geom"])),
            }
            assert_job_matches_split(jrec, "clean3st")
            jobs.append(jrec)

    assert len(jobs) == 333, f"Expected exactly 333 Wave-1 clean3st jobs, got {len(jobs)}"
    return jobs


def build_wave2_raw25_cr_jobs(s231_vault_dir: Path) -> list[dict[str, Any]]:
    """Wave 2 (`raw25_cr`): 110 shards (20 runs x 4 configs + 10 runs x 3 scan, 100% stream_tag==3, 0 SR, FASERNU-05 Mode-1)."""
    active_by_run = _extract_s231_data_meta_by_run(
        s231_vault_dir / "s231_data_raw25_cr.root", dataset_split="raw25_cr"
    )
    run_entries: list[tuple[int, str, dict[int, dict[str, Any]]]] = []
    for rnum in sorted(active_by_run.keys()):
        if rnum < RAW25_MIN_WAVE_RANGE_RUN:
            continue
        rstr = f"{rnum:06d}"
        rfiles = sorted(glob.glob(f"/eos/experiment/faser/raw/2025/{rstr}/Faser-Physics-{rstr}-*.raw"))
        if not rfiles:
            continue
        run_entries.append((rnum, rfiles[len(rfiles) // 2], active_by_run[rnum]))

    if not run_entries:
        raise FileNotFoundError("Zero 2025 raw25 CR runs resolved from s231_data_raw25_cr.root")

    jobs: list[dict[str, Any]] = []
    # Main 4 configs (C0, C5, C6, C7) across all 20 runs -> 80 shards
    for cfg_id in (0, 5, 6, 7):
        cfg_name = CONFIG_SPECS[cfg_id]["config_name"]
        for r_idx, (rnum, fp, ev_map) in enumerate(run_entries):
            jrec = {
                "job_id": f"s234_w2_c{cfg_id:02d}_r{rnum}_j{r_idx:02d}",
                "vault_group": f"s234_raw25_cr_{cfg_name}",
                "input_mode": "data_raw25",
                "is_mc": False,
                "run": int(rnum),
                "geom": "TI12Data05",
                "cond": "OFLCOND-FASER-06",
                "dataset_id": 8500,
                "file_seq": r_idx,
                "sample_kind": SAMPLE_KIND_DATA,
                "stream_tag": 3,
                "inputs": [to_xrootd_url(fp)],
                "target_event_ids": sorted(ev_map.keys()),
                "target_meta": {str(k): v for k, v in sorted(ev_map.items())},
                "skip": 0,
                "nevents": -1,
                **_make_cfg_fields(cfg_id, "TI12Data05"),
            }
            assert_job_matches_split(jrec, "raw25_cr")
            jobs.append(jrec)

    # 7-point scan anchors (11, 12, 13) across 10 evenly stratified runs -> 30 shards
    n_scan = min(10, len(run_entries))
    scan_idxs = (
        [int(round(i * (len(run_entries) - 1) / float(n_scan - 1))) for i in range(n_scan)]
        if n_scan > 1
        else [0]
    )
    for cfg_id in (11, 12, 13):
        cfg_name = CONFIG_SPECS[cfg_id]["config_name"]
        for s_ord, r_idx in enumerate(scan_idxs):
            rnum, fp, ev_map = run_entries[r_idx]
            jrec = {
                "job_id": f"s234_w2_c{cfg_id:02d}_r{rnum}_j{s_ord:02d}",
                "vault_group": f"s234_raw25_cr_{cfg_name}",
                "input_mode": "data_raw25",
                "is_mc": False,
                "run": int(rnum),
                "geom": "TI12Data05",
                "cond": "OFLCOND-FASER-06",
                "dataset_id": 8500,
                "file_seq": r_idx,
                "sample_kind": SAMPLE_KIND_DATA,
                "stream_tag": 3,
                "inputs": [to_xrootd_url(fp)],
                "target_event_ids": sorted(ev_map.keys()),
                "target_meta": {str(k): v for k, v in sorted(ev_map.items())},
                "skip": 0,
                "nevents": -1,
                **_make_cfg_fields(cfg_id, "TI12Data05"),
            }
            assert_job_matches_split(jrec, "raw25_cr")
            jobs.append(jrec)

    return jobs


def build_wave3_mc_lowp_jobs() -> list[dict[str, Any]]:
    """Wave 3 (`mc_lowp`): exactly 96 shards (32 sliced MC truth RDO slices x 3 configs {14, 15, 16})."""
    mc_slices: list[dict[str, Any]] = []

    def _glob_mc(pattern: str) -> list[str]:
        files = sorted(glob.glob(pattern))
        if not files:
            raise FileNotFoundError(f"Missing Wave-3 MC RDO files matching: {pattern}")
        return files

    # 1. mc22/100010 (10 GeV, 1 file x 25k -> 2 x 12.5k)
    f_10 = _glob_mc("/eos/experiment/faser/sim/mc22/particle_gun/100010/rdo/s0008/*.root")
    for k in range(2):
        mc_slices.append({
            "tag": f"pg10_s{k}", "dsid": 100010, "geom": "TI12MC03",
            "sample_kind": SAMPLE_KIND_MUONGUN, "input": f_10[0], "skip": 12500 * k, "nevents": 12500,
        })

    # 2. mc22/100011 (30 GeV, 1 file x 25k -> 2 x 12.5k)
    f_30 = _glob_mc("/eos/experiment/faser/sim/mc22/particle_gun/100011/rdo/s0008/*.root")
    for k in range(2):
        mc_slices.append({
            "tag": f"pg30_s{k}", "dsid": 100011, "geom": "TI12MC03",
            "sample_kind": SAMPLE_KIND_MUONGUN, "input": f_30[0], "skip": 12500 * k, "nevents": 12500,
        })

    # 3. mc22/100015 (logE, 4 files x 25k -> 8 x 12.5k)
    f_log = _glob_mc("/eos/experiment/faser/sim/mc22/particle_gun/100015/rdo/s0008/*.root")[:4]
    if len(f_log) < 4:
        raise FileNotFoundError(f"Expected 4 mc22/100015 RDO files, found {len(f_log)}")
    for fi, fp in enumerate(f_log):
        for k in range(2):
            mc_slices.append({
                "tag": f"pglog_f{fi}s{k}", "dsid": 100015, "geom": "TI12MC03",
                "sample_kind": SAMPLE_KIND_MUONGUN, "input": fp, "skip": 12500 * k, "nevents": 12500,
            })

    # 4. mc24/100043 (5mrad_flukaE mu-, 5 stratified files x 10k)
    f_43 = _stratified_sample(_glob_mc("/eos/experiment/faser/sim/mc24/particle_gun/100043/rdo/s0013/*.root"), 5)
    for fi, fp in enumerate(f_43):
        mc_slices.append({
            "tag": f"pg5m_m_f{fi}", "dsid": 100043, "geom": "TI12MC04",
            "sample_kind": SAMPLE_KIND_MUONGUN, "input": fp, "skip": 0, "nevents": 10000,
        })

    # 5. mc24/100044 (5mrad_flukaE mu+, 5 stratified files x 10k)
    f_44 = _stratified_sample(_glob_mc("/eos/experiment/faser/sim/mc24/particle_gun/100044/rdo/s0013/*.root"), 5)
    for fi, fp in enumerate(f_44):
        mc_slices.append({
            "tag": f"pg5m_p_f{fi}", "dsid": 100044, "geom": "TI12MC04",
            "sample_kind": SAMPLE_KIND_MUONGUN, "input": fp, "skip": 0, "nevents": 10000,
        })

    # 6. mc24/fluka/{210012, 210020} (uncut rock muons, 5 + 5 = 10 stratified files x 10k)
    for fl_dsid, fl_pfx in ((210012, "fl12"), (210020, "fl20")):
        f_fl = _stratified_sample(_glob_mc(f"/eos/experiment/faser/data0/sim/mc24/fluka/{fl_dsid}/rdo/s0013/*.root"), 5)
        for fi, fp in enumerate(f_fl):
            mc_slices.append({
                "tag": f"{fl_pfx}_f{fi}", "dsid": fl_dsid, "geom": "TI12MC04",
                "sample_kind": SAMPLE_KIND_FLUKA, "input": fp, "skip": 0, "nevents": 10000,
            })

    assert len(mc_slices) == 32, f"Expected 32 MC slices, got {len(mc_slices)}"
    jobs: list[dict[str, Any]] = []
    for cfg_id in (14, 15, 16):
        cfg_name = CONFIG_SPECS[cfg_id]["config_name"]
        for sl_i, sl in enumerate(mc_slices):
            jrec = {
                "job_id": f"s234_w3_c{cfg_id:02d}_{sl['tag']}",
                "vault_group": f"s234_mc_lowp_{cfg_name}",
                "input_mode": "mc_rdo",
                "is_mc": True,
                "run": int(sl["dsid"]),
                "geom": str(sl["geom"]),
                "cond": "",
                "dataset_id": 8600,
                "file_seq": sl_i,
                "sample_kind": int(sl["sample_kind"]),
                "stream_tag": 0,
                "inputs": [to_xrootd_url(str(sl["input"]))],
                "skip": int(sl["skip"]),
                "nevents": int(sl["nevents"]),
                **_make_cfg_fields(cfg_id, str(sl["geom"])),
            }
            assert_job_matches_split(jrec, "mc_lowp")
            jobs.append(jrec)

    assert len(jobs) == 96, f"Expected exactly 96 Wave-3 mc_lowp jobs, got {len(jobs)}"
    return jobs


def build_wave4_data2224_jobs(
    s231_vault_dir: Path,
    *,
    max_xaods_per_shard: int = 250,
    max_events_per_shard: int = 1500,
) -> list[dict[str, Any]]:
    """Wave 4 (`data2224`): micro-sharded Era-A ExplicitROOT shards x 2 configs {C0, C6_ERA_RES}.

    Groups resolved Era-A targets within each `(geom, cond, year_bucket)` by atomic xAOD file-set
    units (never splitting a single xAOD file or overlapping events across shards), capped at
    `max_xaods_per_shard` and `max_events_per_shard`, preserving 100% event conservation and
    config-independent `(dataset_id, file_seq)` pairing between `C0` and `C6_ERA_RES_DZ27`.
    """
    if int(max_xaods_per_shard) < 1:
        raise ValueError(f"max_xaods_per_shard must be >= 1 (got {max_xaods_per_shard})")
    if int(max_events_per_shard) < 1:
        raise ValueError(f"max_events_per_shard must be >= 1 (got {max_events_per_shard})")

    loc_tsv = s231_vault_dir / "s231_locator_wave1c_loc_data2224_targets.tsv"
    if not loc_tsv.is_file():
        raise FileNotFoundError(f"Missing frozen Stage 231 Era-A locator TSV: {loc_tsv}")
    active_by_run = _extract_s231_data_meta_by_run(
        s231_vault_dir / "s231_data_2224.root", dataset_split="data2224"
    )
    manifest_runs = json.loads(MANIFEST_RUN3_JSON.read_text(encoding="utf-8"))["runs"]

    rec_cache: dict[str, dict[int, str]] = {}
    fp_resolve_cache: dict[tuple[int, str], tuple[list[str], str, bool]] = {}
    units_by_rf: dict[tuple[int, str], dict[str, Any]] = {}
    assigned_events: dict[tuple[int, int], str] = {}
    by_run_meta: dict[int, dict[int, dict[str, Any]]] = {}

    with open(loc_tsv, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            r = int(row["run"])
            if r <= 0 or r > UNBLINDED_MAX_RUN or r == RUN_8248_EXCLUDED:
                print(f"[FATAL BLINDING LOCK] Out-of-split run={r} in {loc_tsv} for data2224!", file=sys.stderr)
                sys.exit(2)
            ev_id = int(row["event_id"])
            rmap = active_by_run.get(r)
            if not rmap or ev_id not in rmap:
                continue
            fp_str = str(row["file_path"]).strip()
            rk = (r, fp_str)
            if rk not in fp_resolve_cache:
                skipped_bad: list[str] = []
                xaods, status = resolve_phys_to_xaods(
                    r, fp_str, manifest_runs,
                    rec_dir_cache=rec_cache, skipped_corrupt_out=skipped_bad,
                )
                fp_resolve_cache[rk] = (sorted(set(xaods)), status, bool(skipped_bad))
            xaods, status, has_skipped = fp_resolve_cache[rk]
            if status != "ok" or not xaods:
                continue
            ev_key = (r, ev_id)
            prev_fp = assigned_events.get(ev_key)
            if prev_fp is not None:
                if prev_fp != fp_str:
                    raise RuntimeError(
                        f"Locator conflict for (run={r}, event_id={ev_id}): {prev_fp!r} vs {fp_str!r}"
                    )
                continue
            assigned_events[ev_key] = fp_str
            by_run_meta.setdefault(r, {})[ev_id] = rmap[ev_id]
            u = units_by_rf.get(rk)
            if u is None:
                u = {
                    "run": r,
                    "xaods": xaods,
                    "event_ids": set(),
                    "partial": has_skipped,
                }
                units_by_rf[rk] = u
            u["event_ids"].add(ev_id)

    # Merge any units within the same run that share an xAOD path so no xAOD file is ever split across shards.
    units_by_run: dict[int, list[dict[str, Any]]] = {}
    for (r, _fp), u in sorted(units_by_rf.items(), key=lambda kv: (kv[0][0], kv[1]["xaods"][0], kv[0][1])):
        units_by_run.setdefault(r, []).append(u)

    atomic_units_by_gcy: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for r in sorted(units_by_run.keys()):
        raw_u = units_by_run[r]
        parent = list(range(len(raw_u)))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        xaod_owner: dict[str, int] = {}
        for idx_u, u in enumerate(raw_u):
            for xp in u["xaods"]:
                prev = xaod_owner.get(xp)
                if prev is None:
                    xaod_owner[xp] = idx_u
                else:
                    ra, rb = _find(prev), _find(idx_u)
                    if ra != rb:
                        parent[rb] = ra

        comps: dict[int, dict[str, Any]] = {}
        for idx_u, u in enumerate(raw_u):
            root = _find(idx_u)
            comp = comps.get(root)
            if comp is None:
                comps[root] = {
                    "run": r,
                    "xaods": set(u["xaods"]),
                    "event_ids": set(u["event_ids"]),
                    "partial": bool(u["partial"]),
                }
            else:
                comp["xaods"].update(u["xaods"])
                comp["event_ids"].update(u["event_ids"])
                comp["partial"] = comp["partial"] or bool(u["partial"])

        g, c = _geom_cond_for_data_run(r)
        yr_bkt = 2022 if r < 10000 else (2023 if r < 14000 else 2024)
        gcy = (g, c, yr_bkt)
        for comp in comps.values():
            xaods_sorted = sorted(comp["xaods"])
            eids_sorted = sorted(comp["event_ids"])
            atomic_units_by_gcy.setdefault(gcy, []).append({
                "run": r,
                "xaods": xaods_sorted,
                "event_ids": eids_sorted,
                "partial": bool(comp["partial"]),
            })

    # Pack contiguous atomic units within each (geom, cond, year_bucket) into micro-shards.
    buckets: list[dict[str, Any]] = []
    for gcy in sorted(atomic_units_by_gcy.keys()):
        g_units = sorted(
            atomic_units_by_gcy[gcy],
            key=lambda u: (int(u["run"]), u["xaods"][0], len(u["xaods"])),
        )
        cur_units: list[dict[str, Any]] = []
        cur_xaods: set[str] = set()
        cur_ev = 0
        for u in g_units:
            next_xaod_n = len(cur_xaods | set(u["xaods"]))
            next_ev_n = cur_ev + len(u["event_ids"])
            if cur_units and (
                next_xaod_n > int(max_xaods_per_shard)
                or next_ev_n > int(max_events_per_shard)
            ):
                buckets.append({"gc": (gcy[0], gcy[1]), "units": cur_units})
                cur_units = []
                cur_xaods = set()
                cur_ev = 0
            cur_units.append(u)
            cur_xaods.update(u["xaods"])
            cur_ev += len(u["event_ids"])
        if cur_units:
            buckets.append({"gc": (gcy[0], gcy[1]), "units": cur_units})

    # Fail-closed conservation & non-overlap audit across all micro-shards before emitting jobs.
    seen_ev_global: set[tuple[int, int]] = set()
    seen_xaod_global: set[str] = set()
    shard_specs: list[dict[str, Any]] = []
    for b_idx, b in enumerate(buckets):
        by_r_xaods: dict[int, set[str]] = {}
        by_r_eids: dict[int, set[int]] = {}
        by_r_partial: dict[int, bool] = {}
        for u in b["units"]:
            r = int(u["run"])
            by_r_xaods.setdefault(r, set()).update(u["xaods"])
            by_r_eids.setdefault(r, set()).update(u["event_ids"])
            by_r_partial[r] = by_r_partial.get(r, False) or bool(u["partial"])

        runs_b = sorted(by_r_eids.keys())
        run_groups: list[dict[str, Any]] = []
        merged_meta: dict[str, dict[str, Any]] = {}
        all_inputs: list[str] = []
        for r in runs_b:
            xaods_r = sorted(by_r_xaods[r])
            for xp in xaods_r:
                if xp in seen_xaod_global:
                    raise RuntimeError(f"Wave-4 micro-shard overlap: duplicate xAOD {xp!r} in shard b{b_idx:04d}")
                seen_xaod_global.add(xp)
            eids_r = sorted(by_r_eids[r])
            for ev_id in eids_r:
                ek = (r, ev_id)
                if ek in seen_ev_global:
                    raise RuntimeError(f"Wave-4 micro-shard overlap: duplicate event {ek} in shard b{b_idx:04d}")
                seen_ev_global.add(ek)
                merged_meta[f"{r}:{ev_id}"] = by_run_meta[r][ev_id]
            inps_r = [to_xrootd_url(p) for p in xaods_r]
            run_groups.append({
                "run": int(r),
                "inputs": inps_r,
                "event_ids": eids_r,
                "allow_partial_slice": bool(by_r_partial.get(r, False)),
            })
            all_inputs.extend(inps_r)

        shard_specs.append({
            "b_idx": b_idx,
            "geom": b["gc"][0],
            "cond": b["gc"][1],
            "runs": runs_b,
            "inputs": all_inputs,
            "run_groups": run_groups,
            "target_meta": merged_meta,
        })

    if len(seen_ev_global) != len(assigned_events):
        raise RuntimeError(
            f"Wave-4 micro-shard conservation mismatch: emitted {len(seen_ev_global)} vs expected {len(assigned_events)}"
        )

    jobs: list[dict[str, Any]] = []
    for cfg_id in (0, 10):
        cfg_name = CONFIG_SPECS[cfg_id]["config_name"]
        for sp in shard_specs:
            b_idx = int(sp["b_idx"])
            geom = str(sp["geom"])
            cond = str(sp["cond"])
            runs_b = list(sp["runs"])
            jrec = {
                "job_id": f"s234_w4_c{cfg_id:02d}_b{b_idx:04d}",
                "vault_group": f"s234_data2224_{cfg_name}",
                "input_mode": "data_xaod",
                "is_mc": False,
                "run": int(runs_b[0]),
                "runs": runs_b,
                "geom": geom,
                "cond": cond,
                "dataset_id": 8700,
                "file_seq": b_idx,
                "sample_kind": SAMPLE_KIND_DATA,
                "stream_tag": 2,
                "inputs": list(sp["inputs"]),
                "run_groups": sp["run_groups"],
                "target_meta": sp["target_meta"],
                "skip": 0,
                "nevents": -1,
                **_make_cfg_fields(cfg_id, geom),
            }
            assert_job_matches_split(jrec, "data2224")
            jobs.append(jrec)

    return jobs


# ---------------------------------------------------------------------------
# 6. Worker Script Renderer, Bundle Builder & Striped Submission
# ---------------------------------------------------------------------------

def render_worker_script(
    eos_tmp_dir: Path,
    dataset_split: str,
    overlay_url: str,
    *,
    bundle_name: str = "bundle.tar.gz",
) -> str:
    eos_url = to_xrootd_url(str(eos_tmp_dir)).rstrip("/")
    clean_runs_repr = repr(sorted(CLEAN_ALIGN_ALLOWED_RUNS))
    clean_prefixes_repr = repr(CLEAN_ALIGN_ALLOWED_PREFIXES)
    return f"""#!/usr/bin/env bash
set -euo pipefail
JOB_ID="$1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1 ROOT_MAX_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CCACHE_DISABLE=1
export XrdSecPROTOCOL=krb5,unix XRD_PARALLELEVTLOOP=1 XRD_SUBSTREAMSPERCHANNEL=1 XRD_STREAMTIMEOUT=600
unset XRD_READAHEAD

SCRATCH=$(mktemp -d "${{_CONDOR_SCRATCH_DIR:-/tmp}}/s234_${{JOB_ID}}.XXXXXX")
ORIG_PWD="$(pwd)"
trap 'cd / 2>/dev/null || true; rm -rf "$SCRATCH"' EXIT
tar -xzf "{bundle_name}" -C "$SCRATCH"
if [[ -f "$ORIG_PWD/${{JOB_ID}}.json.gz" ]]; then
    cp -f "$ORIG_PWD/${{JOB_ID}}.json.gz" "$SCRATCH/target_meta.json.gz"
fi
cd "$SCRATCH"

python3 - "$SCRATCH/jobs_manifest.json" "$JOB_ID" "$SCRATCH/job.json" "$SCRATCH/job.env" <<'PY'
import json, posixpath, re, shlex, sys
from pathlib import Path
jobs = {{x["job_id"]: x for x in json.loads(Path(sys.argv[1]).read_text())}}
j = jobs[sys.argv[2]]
split = {dataset_split!r}
is_mc = bool(j.get("is_mc", False))
runs_chk = set()
if int(j.get("run", 0)) != 0:
    runs_chk.add(int(j["run"]))
for r in j.get("runs", []) or []:
    runs_chk.add(int(r))
for p in j.get("inputs", []) or []:
    m = re.search(r"Faser-Physics-(\\d{{6}})-", str(p))
    if m:
        runs_chk.add(int(m.group(1)))
if split == "mc_lowp":
    assert is_mc, "BLINDING: non-MC job in mc_lowp split"
elif split == "data2224":
    assert (not is_mc) and runs_chk and all((1 <= r <= {UNBLINDED_MAX_RUN} and r != {RUN_8248_EXCLUDED}) for r in runs_chk), f"BLINDING: runs={{runs_chk}}"
elif split == "raw25_cr":
    assert (not is_mc) and runs_chk and all(r > {UNBLINDED_MAX_RUN} for r in runs_chk), f"BLINDING: runs={{runs_chk}}"
    assert int(j.get("stream_tag", -1)) in (2, 3), f"BLINDING: raw25_cr stream_tag={{j.get('stream_tag')!r}}"
elif split in ("canary", "clean3st"):
    assert (not is_mc) and runs_chk and all(r in {clean_runs_repr} for r in runs_chk), f"BLINDING: clean runs={{runs_chk}}"
    assert int(j.get("stream_tag", -1)) == {STREAM_TAG_CLEAN_ALIGN}, f"BLINDING: clean stream_tag={{j.get('stream_tag')!r}}"
    assert int(j.get("sample_kind", -1)) == {SAMPLE_KIND_CLEAN_ALIGN}, f"BLINDING: clean sample_kind={{j.get('sample_kind')!r}}"
    _inps = j.get("inputs") or []
    assert len(_inps) > 0, "BLINDING: clean empty inputs"
    for _p in _inps:
        _s = str(_p).strip().split("?", 1)[0]
        if _s.startswith("root://"):
            _i = _s.find("//eos/")
            _s = _s[_i + 1:] if _i >= 0 else (_s[_s.find("/eos/"):] if "/eos/" in _s else _s)
        assert "\\x00" not in _s and _s.startswith("/") and ".." not in _s.split("/"), f"BLINDING: unsafe path={{_p!r}}"
        assert posixpath.normpath(_s).startswith({clean_prefixes_repr}), f"BLINDING: non-clean input={{_p!r}}"
else:
    raise AssertionError(f"BLINDING: unknown split={{split!r}}")
Path(sys.argv[3]).write_text(json.dumps(j) + "\\n")
if j.get("target_event_ids"):
    Path("target_events.json").write_text(json.dumps({{"event_ids": j["target_event_ids"]}}) + "\\n")
zshift_s = f"{{float(j.get('s233_acts_ift_zshift_mm', 0.0)):.3f}}"
lines = [
    f"INPUT_MODE={{shlex.quote(str(j.get('input_mode', '')))}}",
    f"CONFIG_ID={{int(j.get('config_id', 0))}}",
    f"CONFIG_NAME={{shlex.quote(str(j.get('config_name', '')))}}",
    f"DZ_GEO_MM={{shlex.quote(str(j.get('dz_geo_mm', 0.0)))}}",
    f"IFT_ENV_MARGIN_MM={{shlex.quote(str(j.get('ift_env_margin_mm', 7.0)))}}",
    f"ALIGN_BUNDLE={{shlex.quote(str(j.get('align_bundle', 'none')))}}",
    f"USE_C8B_PRELOAD={{1 if j.get('use_c8b_preload', False) else 0}}",
    f"EXPECT_STOCK_LIB={{1 if j.get('expect_stock_geom_lib', True) else 0}}",
    f"S233_ZSHIFT_MM={{shlex.quote(zshift_s)}}",
    f"GEOMDB_REL={{shlex.quote(str(j.get('geomdb_rel', '')))}}",
    f"MATMAP_REL={{shlex.quote(str(j.get('matmap_rel', '')))}}",
    f"GEOM={{shlex.quote(str(j.get('geom', 'TI12MC04')))}}",
    f"COND={{shlex.quote(str(j.get('cond', '')))}}",
    f"IS_MC={{1 if is_mc else 0}}",
    f"RUN={{int(j.get('run', 0))}}",
    f"DATASET_ID={{int(j.get('dataset_id', 0))}}",
    f"FILE_SEQ={{int(j.get('file_seq', 0))}}",
    f"SAMPLE_KIND={{int(j.get('sample_kind', 0))}}",
    f"STREAM_TAG={{int(j.get('stream_tag', 0))}}",
    f"NEVENTS={{int(j.get('nevents', -1))}}",
    f"SKIP={{int(j.get('skip', 0))}}",
]
Path(sys.argv[4]).write_text("\\n".join(lines) + "\\n")
PY
source "$SCRATCH/job.env"
T0=$(python3 -c 'import time; print(f"{{time.monotonic():.6f}}")')

WORK_DIR="$SCRATCH/work"; ENV_DIR="$SCRATCH/env"; mkdir -p "$WORK_DIR/tmp" "$ENV_DIR"

# Stage 1: Multi-run ExplicitROOT indexing for Wave-4 data_xaod
USE_EXPLICIT_COLL=0
FIRST_MATCHED_URL=""
if [[ "$INPUT_MODE" == "data_xaod" && -x "$SCRATCH/s231_xaod_target_indexer" ]]; then
    rm -f "$WORK_DIR"/PoolFileCatalog.xml* "$WORK_DIR/s234_targets_coll.root"
    (
        set -euo pipefail
        {ENV_UNSET_BLOCK}
        set --; set +eu; source "{LCG_CPU_VIEW_SETUP}"; set -eu
        python3 - "$SCRATCH/job.json" "$SCRATCH/s231_xaod_target_indexer" "$WORK_DIR" "$SCRATCH/idx.env" <<'PY'
import json, shlex, subprocess, sys
from pathlib import Path
import xml.etree.ElementTree as ET

j = json.loads(Path(sys.argv[1]).read_text())
idx_bin = sys.argv[2]
wdir = Path(sys.argv[3])
rgs = j.get("run_groups") or [{{"run": int(j["run"]), "inputs": j["inputs"], "event_ids": j.get("target_event_ids", []), "allow_partial_slice": False}}]

coll_parts = []
cat_files_by_id = {{}}
all_matched_events = []
first_url = ""
total_matched = 0

for k, rg in enumerate(rgs):
    rnum = int(rg["run"])
    inp_f = wdir / f"inputs_r{{rnum}}_{{k}}.list"
    tgt_f = wdir / f"targets_r{{rnum}}_{{k}}.json"
    col_f = wdir / f"coll_r{{rnum}}_{{k}}.root"
    cat_f = wdir / f"cat_r{{rnum}}_{{k}}.xml"
    enr_f = wdir / f"enr_r{{rnum}}_{{k}}.json"
    sum_f = wdir / f"sum_r{{rnum}}_{{k}}.json"
    inp_f.write_text("\\n".join(rg["inputs"]) + "\\n", encoding="utf-8")
    tgt_f.write_text(json.dumps({{"event_ids": rg["event_ids"]}}) + "\\n", encoding="utf-8")
    cmd = [
        idx_bin,
        "--expected-run", str(rnum),
        "--inputs-list", str(inp_f),
        "--target-events-json", str(tgt_f),
        "--out-collection", str(col_f),
        "--out-catalog", str(cat_f),
        "--out-enriched-json", str(enr_f),
        "--out-summary-json", str(sum_f),
    ]
    if rg.get("allow_partial_slice", False):
        cmd.append("--partial-slice")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"s231_xaod_target_indexer failed for run {{rnum}}: {{res.stderr[-400:]}}")
    s = json.loads(sum_f.read_text(encoding="utf-8"))
    n_m = int(s.get("n_targets_matched", 0))
    if n_m <= 0:
        continue
    total_matched += n_m
    if not first_url:
        first_url = str(s.get("first_matched_url", ""))
    coll_parts.append(str(col_f))
    for elem in ET.parse(str(cat_f)).getroot().findall("File"):
        fid = elem.attrib.get("ID", "")
        if fid and fid not in cat_files_by_id:
            cat_files_by_id[fid] = ET.tostring(elem, encoding="unicode")
    all_matched_events.extend(int(x) for x in rg["event_ids"])

if total_matched > 0:
    out_coll = wdir / "s234_targets_coll.root"
    if len(coll_parts) == 1:
        Path(coll_parts[0]).rename(out_coll)
    else:
        hres = subprocess.run(["hadd", "-f101", str(out_coll)] + coll_parts, capture_output=True, text=True)
        if hres.returncode != 0:
            raise RuntimeError(f"hadd -f101 POOLCollectionTree failed: {{hres.stderr}}")
    cat_lines = [
        '<?xml version="1.0" encoding="UTF-8" standalone="no" ?>',
        '<!-- Edited By POOL -->',
        '<!DOCTYPE POOLFILECATALOG SYSTEM "InMemory">',
        '<POOLFILECATALOG>',
    ]
    for fid in sorted(cat_files_by_id.keys()):
        cat_lines.append("  " + cat_files_by_id[fid].strip())
    cat_lines.append("</POOLFILECATALOG>")
    (wdir / "PoolFileCatalog.xml").write_text("\\n".join(cat_lines) + "\\n", encoding="utf-8")

Path(sys.argv[4]).write_text(
    f"N_MATCHED={{total_matched}}\\nFIRST_MATCHED_URL={{shlex.quote(first_url)}}\\n",
    encoding="utf-8",
)
PY
    )
    source "$SCRATCH/idx.env"
    if [[ "$N_MATCHED" -eq 0 ]]; then
        (
            set -euo pipefail
            {ENV_UNSET_BLOCK}
            set --; set +eu; source "{LCG_CPU_VIEW_SETUP}"; set -eu
            OUT_ROOT="$SCRATCH/shard_${{JOB_ID}}.root"
            OUT_JSON="$SCRATCH/${{JOB_ID}}_audit.json"
            EMP_ARGS=(
                --job-id "$JOB_ID" --dataset-split "{dataset_split}" --write-empty-shard
                --out-root "$OUT_ROOT" --out-json "$OUT_JSON"
                --config-id "$CONFIG_ID" --config-name "$CONFIG_NAME" --dz-geo-mm "$DZ_GEO_MM"
                --run "$RUN" --geom "$GEOM" --dataset-id "$DATASET_ID"
                --file-seq "$FILE_SEQ" --sample-kind "$SAMPLE_KIND" --stream-tag "$STREAM_TAG"
                --scratch-dir "$SCRATCH"
            )
            [[ "$IS_MC" == "1" ]] && EMP_ARGS+=(--is-mc)
            python3 "$SCRATCH/s234_worker_compact_vault.py" "${{EMP_ARGS[@]}}"
            python3 - "$OUT_JSON" <<'PY'
import json, sys
a = json.loads(open(sys.argv[1]).read())
assert (
    a.get("status") == "ok"
    and int(a.get("schema_version", 0)) == {SCHEMA_VERSION}
    and int(a.get("blinding_leaked_data_2526", -1)) == 0
    and int(a.get("data_2526_sr_rows", -1)) == 0
    and a.get("zero_xaods_on_eos") is True
    and a.get("noredq_schema_verified") is True
    and a.get("five_way_conservation_verified") is True
    and a.get("wafer_192_verified") is True
), f"Empty-shard audit failed: {{a}}"
PY
            xrdcp --retry 3 --silent --force --posc "$OUT_ROOT" "{eos_url}/shards/shard_${{JOB_ID}}.root"
            xrdcp --retry 3 --silent --force --posc "$OUT_JSON" "{eos_url}/audits/${{JOB_ID}}_audit.json"
        )
        exit 0
    fi
    USE_EXPLICIT_COLL=1
fi

# Stage 2: Unpack $SCRATCH overlay (stock 92edaf0d + 2-target S234WorkDir + geomDB + matmaps + COOL DBs)
xrdcp --retry 5 --silent --force "{overlay_url}" "$SCRATCH/env_c_s234_overlay_runtime.tar.zst"
[[ -s "$SCRATCH/env_c_s234_overlay_runtime.tar.zst" ]] || {{ echo "ERROR: overlay stage-in failed" >&2; exit 14; }}
mkdir -p "$SCRATCH/overlay"
tar --zstd -xf "$SCRATCH/env_c_s234_overlay_runtime.tar.zst" -C "$SCRATCH/overlay"
rm -f "$SCRATCH/env_c_s234_overlay_runtime.tar.zst"

OV_ASETUP="$SCRATCH/overlay/asetup.faser"
OV_C92="$SCRATCH/overlay/c92"
OV_S234="$SCRATCH/overlay/s234"
MAT_MAP="$SCRATCH/overlay/$MATMAP_REL"
GEOMDB_PATH=""
[[ -n "$GEOMDB_REL" ]] && GEOMDB_PATH="$SCRATCH/overlay/$GEOMDB_REL"

ALIGN_SQLITE=""
ALIGN_CATALOG=""
if [[ "$ALIGN_BUNDLE" != "none" && -n "$ALIGN_BUNDLE" ]]; then
    python3 - "$SCRATCH/overlay/cool_dbs/cool_manifest.json" "$SCRATCH/overlay" "$ALIGN_BUNDLE" "$SCRATCH/align_PoolFileCatalog.xml" "$SCRATCH/cool.env" <<'PY'
import json, os, re, shlex, sys
from pathlib import Path
cm = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
ov = Path(sys.argv[2])
bkey = sys.argv[3]
out_cat = Path(sys.argv[4])
entry = cm[bkey]
adir = (ov / entry["dir"]).resolve()
db_p = (ov / entry["db"]).resolve()
cat_p = (ov / entry["catalog"]).resolve()
txt = cat_p.read_text(encoding="utf-8")
rewritten = []
def _r(m):
    bn = os.path.basename(m.group(2).split(":", 1)[-1] if "://" not in m.group(2) else m.group(2))
    npfn = f"{{adir}}/{{bn}}"
    rewritten.append(npfn)
    return f"{{m.group(1)}}{{npfn}}{{m.group(3)}}"
new_txt, n_rep = re.subn(r'(<pfn\\b[^>]*\\bname=")([^"]+)(")', _r, txt)
assert n_rep > 0, "COOL catalog rewrite replaced 0 PFNs!"
assert "/eos/" not in new_txt, "Residual /eos/ path in rewritten COOL catalog!"
missing = [p for p in rewritten if not Path(p).is_file()]
assert not missing, f"Missing rewritten COOL POOL files: {{missing}}"
out_cat.write_text(new_txt, encoding="utf-8")
Path(sys.argv[5]).write_text(
    f"ALIGN_SQLITE={{shlex.quote(str(db_p))}}\\nALIGN_CATALOG={{shlex.quote(str(out_cat))}}\\n",
    encoding="utf-8",
)
PY
    source "$SCRATCH/cool.env"
fi

# Stage 3: Pristine Env C Athena Single-Pass Study Reco on stock 92edaf0d + 2-target S234WorkDir
(
    set -euo pipefail
    export TMPDIR="$WORK_DIR/tmp"
    {ENV_UNSET_BLOCK}
    set --; set +eu
    export ATLAS_LOCAL_ROOT_BASE=/cvmfs/atlas.cern.ch/repo/ATLASLocalRootBase
    cd "$ENV_DIR"; ENV_RC=0
    source "${{ATLAS_LOCAL_ROOT_BASE}}/user/atlasLocalSetup.sh" --quiet > "$WORK_DIR/env.log" 2>&1 || ENV_RC=$?
    [[ $ENV_RC -eq 0 ]] && {{ source "${{AtlasSetup}}/scripts/asetup.sh" --input="$OV_ASETUP" Athena,24.0.41 >> "$WORK_DIR/env.log" 2>&1 || ENV_RC=$?; }}
    [[ $ENV_RC -eq 0 ]] && {{ source "$OV_C92/setup.sh" >> "$WORK_DIR/env.log" 2>&1 || ENV_RC=$?; }}
    if [[ $ENV_RC -eq 0 ]]; then
        unset S234WorkDir_SET_UP S234WorkDir_EXTONLY_SET_UP S234WorkDir_RELONLY_SET_UP || true
        source "$OV_S234/setup.sh" >> "$WORK_DIR/env.log" 2>&1 || ENV_RC=$?
    fi
    set -eu
    if [[ $ENV_RC -ne 0 ]]; then tail -n 40 "$WORK_DIR/env.log" >&2 || true; exit "$ENV_RC"; fi

    # Fail-closed 2-target library & PYTHONPATH precedence check (stock 92edaf0d libFaserActsGeometryLib.so!)
    python3 - "$OV_C92" "$OV_S234" "$MAT_MAP" <<'PY'
import importlib.util, os, sys
from pathlib import Path
c92_root = os.path.realpath(sys.argv[1]).rstrip("/")
c92_lib = os.path.realpath(str(Path(sys.argv[1]) / "lib")).rstrip("/")
s234_lib = os.path.realpath(str(Path(sys.argv[2]) / "lib")).rstrip("/")
mat_map = sys.argv[3]
assert "/eos/home-x" not in mat_map and Path(mat_map).is_file(), f"Invalid MAT_MAP: {{mat_map!r}}"
with open(mat_map, "rb") as _mfh:
    assert _mfh.read(1) == b"{{", f"Material map must be uncompressed JSON: {{mat_map!r}}"
for env_k in ("PATH", "LD_LIBRARY_PATH", "PYTHONPATH", "DATAPATH", "CALIBPATH", "JOBOPTSEARCHPATH", "ROOTSYS"):
    for p in [x for x in os.environ.get(env_k, "").split(":") if x]:
        for bad_tok in ("LCG_109", "/eos/home-x", "geoRotation_calypso_latest", "build_s232_athena", "build_s233_athena"):
            assert bad_tok not in p, f"Env C violation in {{env_k}}: {{p!r}} contains {{bad_tok!r}}"
ldp = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p]
for lib, root in (
    ("libFaserActsGeometryLib.so", c92_lib),
    ("libFaserActsGeometry.so", c92_lib),
    ("libFaserActsKalmanFilter.so", c92_lib),
    ("libTrkAlgorithms.so", s234_lib),
    ("libS234GeoModelStudy.so", s234_lib),
):
    first = next((os.path.realpath(str(Path(d) / lib)) for d in ldp if (Path(d) / lib).is_file()), "")
    assert first.startswith(root + "/"), f"Precedence FAILED for {{lib}}: {{first!r}} expected under {{root}}"
for mod_name in (
    "FaserActsGeometry.ActsGeometryConfig",
    "FaserActsKalmanFilter.CKF2Config",
    "FaserActsKalmanFilter.FaserActsConfigFlags",
    "TrkAlgorithms.MergeTracksConfig",
):
    spec = importlib.util.find_spec(mod_name)
    assert spec is not None and spec.origin, f"Python import FAILED for {{mod_name}}"
    assert os.path.realpath(spec.origin).startswith(c92_root + "/"), f"PYTHONPATH shadowing for {{mod_name}}!"
PY
    cd "$WORK_DIR"

    RECO_INPUTS=()
    if [[ "$USE_EXPLICIT_COLL" == "1" ]]; then
        RECO_INPUTS=("$FIRST_MATCHED_URL")
    else
        rm -f "$WORK_DIR"/PoolFileCatalog.xml*
        mapfile -t RECO_INPUTS < <(python3 -c 'import json, sys; [print(x) for x in json.load(open(sys.argv[1]))["inputs"]]' "$SCRATCH/job.json")
    fi

    STUDY_RUN_IOV="$RUN"
    [[ "$INPUT_MODE" == "data_xaod" ]] && STUDY_RUN_IOV="0"
    STUDY_ARGS=(
        --input-mode "$INPUT_MODE"
        --config-id "$CONFIG_ID"
        --config-name "$CONFIG_NAME"
        --geom "$GEOM"
        --expected-dz-geo-mm "$DZ_GEO_MM"
        --material-map "$MAT_MAP"
        --ift-env-margin-mm "$IFT_ENV_MARGIN_MM"
        --enable-preref-shadow
        --skip "$SKIP"
        --nevents "$NEVENTS"
        --out-root "$SCRATCH/s234_raw.root"
        --run-iov-id "$STUDY_RUN_IOV"
        --dataset-id "$DATASET_ID"
        --sample-kind "$SAMPLE_KIND"
        --stream-tag "$STREAM_TAG"
        --inputs "${{RECO_INPUTS[@]}}"
    )
    [[ -n "$COND" ]] && STUDY_ARGS+=(--cond "$COND")
    [[ -n "$GEOMDB_PATH" ]] && STUDY_ARGS+=(--geomdb-sqlite "$GEOMDB_PATH")
    if [[ -n "$ALIGN_SQLITE" && -n "$ALIGN_CATALOG" ]]; then
        STUDY_ARGS+=(--align-sqlite "$ALIGN_SQLITE" --align-catalog "$ALIGN_CATALOG")
    fi
    if [[ "$USE_EXPLICIT_COLL" == "1" ]]; then
        STUDY_ARGS+=(--explicit-collection "$WORK_DIR/s234_targets_coll.root")
    elif [[ -f "$SCRATCH/target_events.json" ]]; then
        STUDY_ARGS+=(--target-events-json "$SCRATCH/target_events.json")
    fi

    if [[ "$USE_C8B_PRELOAD" == "1" ]]; then
        C8B_LIB="$SCRATCH/overlay/c8b_preload/libFaserActsGeometryLib.so"
        [[ -s "$C8B_LIB" ]] || {{ echo "ERROR: missing C8b preload lib $C8B_LIB" >&2; exit 31; }}
        STUDY_ARGS+=(--no-expect-stock-geom-lib --c8b-s233-zshift-preload "$C8B_LIB" --c8b-zshift-mm "$S233_ZSHIFT_MM")
        export S233_ACTS_IFT_ZSHIFT_MM="$S233_ZSHIFT_MM"
        LD_PRELOAD="$C8B_LIB" python3 "$SCRATCH/s234_athena_study_reco.py" "${{STUDY_ARGS[@]}}" > "$WORK_DIR/reco.log" 2>&1 || {{ tail -n 60 "$WORK_DIR/reco.log" >&2; exit 18; }}
    else
        STUDY_ARGS+=(--expect-stock-geom-lib)
        unset LD_PRELOAD S233_ACTS_IFT_ZSHIFT_MM || true
        python3 "$SCRATCH/s234_athena_study_reco.py" "${{STUDY_ARGS[@]}}" > "$WORK_DIR/reco.log" 2>&1 || {{ tail -n 60 "$WORK_DIR/reco.log" >&2; exit 18; }}
    fi

    grep -Fq "GeometryRotation is: true" "$WORK_DIR/reco.log" || {{ echo "ERROR: missing GeometryRotation is: true" >&2; exit 21; }}
    grep -Fq "Post-build material audit PASSED" "$WORK_DIR/reco.log" || {{ echo "ERROR: missing Post-build material audit PASSED" >&2; exit 22; }}
    MAT_BASE="$(basename "$MAT_MAP")"
    grep -Fq "$MAT_BASE" "$WORK_DIR/reco.log" || {{ echo "ERROR: expected material map $MAT_BASE not confirmed in reco.log" >&2; exit 22; }}
    grep -Eq "MergeTrackAlg_4ST.*finalize" "$WORK_DIR/reco.log" || {{ echo "ERROR: MergeTrackAlg_4ST finalize missing" >&2; exit 23; }}
    grep -Eq "MergeTrackAlg_3ST.*finalize" "$WORK_DIR/reco.log" || {{ echo "ERROR: MergeTrackAlg_3ST finalize missing" >&2; exit 24; }}
    grep -Eq "S234GeoModelStudyAlg.*finalize" "$WORK_DIR/reco.log" || {{ echo "ERROR: S234GeoModelStudyAlg finalize missing" >&2; exit 25; }}
    if [[ "$USE_C8B_PRELOAD" == "1" ]]; then
        grep -Fq "S233_ACTS_IFT_ZSHIFT_MM=" "$WORK_DIR/reco.log" || {{ echo "ERROR: S233_ACTS_IFT_ZSHIFT_MM did not fire on C8b!" >&2; exit 29; }}
    else
        if grep -Fq "S233_ACTS_IFT_ZSHIFT_MM=" "$WORK_DIR/reco.log"; then
            echo "ERROR: Unexpected S233_ACTS_IFT_ZSHIFT_MM fired on stock 92edaf0d config!" >&2; exit 29
        fi
    fi
    if [[ -n "$ALIGN_SQLITE" ]]; then
        grep -Fq "Reading folder /Tracker/Align from sqlite" "$WORK_DIR/reco.log" || {{ echo "ERROR: /Tracker/Align NOT loaded from sqlite" >&2; exit 26; }}
    fi
    if find "$WORK_DIR" -maxdepth 3 -name "*xAOD*.root" | grep -q .; then
        echo "ERROR: Unexpected xAOD written despite doWritexAOD=False!" >&2; exit 27
    fi
)
rm -rf "$WORK_DIR" "$ENV_DIR" "$SCRATCH/overlay"

T1=$(python3 -c 'import time; print(f"{{time.monotonic():.6f}}")')
WALL_C=$(python3 -c 'import sys; print(f"{{float(sys.argv[2]) - float(sys.argv[1]):.3f}}")' "$T0" "$T1")
times > "$SCRATCH/cpu_times.txt"
CPU_C=$(python3 - "$SCRATCH/cpu_times.txt" <<'PY'
import re, sys
tot = sum(int(a) * 60.0 + float(b) for a, b in re.findall(r"(\\d+)m([\\d.]+)s", open(sys.argv[1]).read()))
print(f"{{tot:.3f}}")
PY
)

# Stage 4: Pristine Env A Compaction + Schema 23401 + 5-Way Conservation + NoRedQBlindingGuard-v3.2 + Stage-Out
(
    set -euo pipefail
    {ENV_UNSET_BLOCK}
    set --; set +eu; source "{LCG_CPU_VIEW_SETUP}"; set -eu
    OUT_ROOT="$SCRATCH/shard_${{JOB_ID}}.root"
    OUT_JSON="$SCRATCH/${{JOB_ID}}_audit.json"
    COMP_ARGS=(
        --job-id "$JOB_ID"
        --dataset-split "{dataset_split}"
        --in-raw-root "$SCRATCH/s234_raw.root"
        --out-root "$OUT_ROOT"
        --out-json "$OUT_JSON"
        --config-id "$CONFIG_ID"
        --config-name "$CONFIG_NAME"
        --dz-geo-mm "$DZ_GEO_MM"
        --expect-stock-geom-lib "$EXPECT_STOCK_LIB"
        --run "$RUN" --geom "$GEOM"
        --dataset-id "$DATASET_ID" --file-seq "$FILE_SEQ"
        --sample-kind "$SAMPLE_KIND" --stream-tag "$STREAM_TAG"
        --scratch-dir "$SCRATCH"
        --wall-s "$WALL_C" --cpu-s "$CPU_C"
    )
    [[ "$IS_MC" == "1" ]] && COMP_ARGS+=(--is-mc)
    if [[ -f "$SCRATCH/target_meta.json.gz" ]]; then
        COMP_ARGS+=(--target-meta-json "$SCRATCH/target_meta.json.gz")
    elif [[ -f "$SCRATCH/target_meta.json" ]]; then
        COMP_ARGS+=(--target-meta-json "$SCRATCH/target_meta.json")
    fi
    [[ -d "$SCRATCH/timing_calib" ]] && COMP_ARGS+=(--calib-dir "$SCRATCH/timing_calib")

    python3 "$SCRATCH/s234_worker_compact_vault.py" "${{COMP_ARGS[@]}}"
    rm -f "$SCRATCH/s234_raw.root"

    python3 - "$OUT_JSON" <<'PY'
import json, sys
a = json.loads(open(sys.argv[1]).read())
assert (
    a.get("status") == "ok"
    and int(a.get("schema_version", 0)) == {SCHEMA_VERSION}
    and int(a.get("blinding_leaked_data_2526", -1)) == 0
    and int(a.get("data_2526_sr_rows", -1)) == 0
    and a.get("zero_xaods_on_eos") is True
    and a.get("noredq_schema_verified") is True
    and a.get("five_way_conservation_verified") is True
    and a.get("wafer_192_verified") is True
), f"Worker audit failed: {{a}}"
PY
    xrdcp --retry 3 --silent --force --posc "$OUT_ROOT" "{eos_url}/shards/shard_${{JOB_ID}}.root"
    xrdcp --retry 3 --silent --force --posc "$OUT_JSON" "{eos_url}/audits/${{JOB_ID}}_audit.json"
)
"""


def write_wave_bundle(
    stage_dir: Path,
    jobs: list[dict[str, Any]],
    *,
    include_indexer: bool = False,
    include_timing_calib: bool = False,
) -> tuple[Path, bool]:
    bsrc = stage_dir / f".bundle_src_{os.getpid()}"
    bpath = stage_dir / "bundle.tar.gz"
    tmp_b = stage_dir / f".tmp_bundle_{os.getpid()}.tar.gz"
    shutil.rmtree(bsrc, ignore_errors=True)
    try:
        bsrc.mkdir(parents=True, exist_ok=True)
        stage_meta_dir = stage_dir / "meta"
        stage_meta_dir.mkdir(parents=True, exist_ok=True)
        slim_jobs: list[dict[str, Any]] = []
        has_meta = False
        for j in jobs:
            jc = dict(j)
            jid = str(jc["job_id"])
            tmeta = jc.pop("target_meta", None)
            m_persist = stage_meta_dir / f"{jid}.json.gz"
            if tmeta:
                has_meta = True
                tmp_gz = stage_meta_dir / f".tmp_{jid}.{os.getpid()}.json.gz"
                try:
                    with gzip.open(tmp_gz, "wt", encoding="utf-8") as gz_fh:
                        json.dump({"run": int(jc.get("run", 0)), "events": tmeta}, gz_fh, separators=(",", ":"))
                    os.replace(tmp_gz, m_persist)
                finally:
                    if tmp_gz.exists():
                        tmp_gz.unlink()
            elif jc.get("target_event_ids") or jc.get("run_groups"):
                if not m_persist.is_file():
                    raise FileNotFoundError(
                        f"FAIL-CLOSED RESUME METADATA CHECK: missing persisted per-job metadata {m_persist} for {jid}!"
                    )
                has_meta = True
            slim_jobs.append(jc)

        m_txt = json.dumps(slim_jobs, separators=(",", ":")) + "\n"
        (bsrc / "jobs_manifest.json").write_text(m_txt, encoding="utf-8")
        _write_atomic(stage_dir / "jobs_manifest.json", m_txt)

        members = ["jobs_manifest.json"]
        worker_scripts = ["s234_athena_study_reco.py", "s234_worker_compact_vault.py"]
        if include_timing_calib:
            worker_scripts.append("s231_worker_compact_shard.py")
        for fn in worker_scripts:
            src = SCRIPTS_DIR / fn
            if not src.is_file():
                raise FileNotFoundError(f"Missing required worker script: {src}")
            shutil.copy2(src, bsrc / fn)
            members.append(fn)

        if include_timing_calib:
            tcal_dst = bsrc / "timing_calib"
            tcal_dst.mkdir(parents=True, exist_ok=True)
            for fn in ("ref_offsets_run3.json", "tof_maps_run3.json"):
                src = TIMING_CALIB_DIR / fn
                if not src.is_file():
                    raise FileNotFoundError(f"Missing required timing calibration JSON: {src}")
                shutil.copy2(src, tcal_dst / fn)
            members.append("timing_calib")

        if include_indexer:
            idx_bin = DEFAULT_BUILD_S231_CPP_DIR / "s231_xaod_target_indexer"
            if not (idx_bin.is_file() and os.access(idx_bin, os.X_OK)):
                raise FileNotFoundError(
                    f"FAIL-CLOSED INDEXER CHECK: missing executable {idx_bin} required for ExplicitROOT!"
                )
            shutil.copy2(idx_bin, bsrc / "s231_xaod_target_indexer")
            os.chmod(bsrc / "s231_xaod_target_indexer", 0o755)
            members.append("s231_xaod_target_indexer")

        with tarfile.open(tmp_b, "w:gz") as tar:
            for fn in members:
                tar.add(bsrc / fn, arcname=fn)
        os.replace(tmp_b, bpath)
    finally:
        shutil.rmtree(bsrc, ignore_errors=True)
        if tmp_b.exists():
            tmp_b.unlink()
    return bpath, has_meta


def submit_striped(
    stage_dir: Path,
    eos_tmp_dir: Path,
    wave: str,
    dataset_split: str,
    jobs: list[dict[str, Any]],
    *,
    schedds: list[str],
    dry_run: bool,
    overlay_tarzst: Path = DEFAULT_OVERLAY_TARZST,
    overlay_explicit: bool = False,
    ov_s234_run: Path = DEFAULT_OV_S234_RUN,
    c8b_geom_lib: Path = DEFAULT_FROZEN_S233_GEOM_LIB,
    geom_align_dir: Path = DEFAULT_S234_GEOM_ALIGN_DIR,
    s233_align_dir: Path = DEFAULT_S233_ALIGN_DIR,
    submit_job_ids: set[str] | None = None,
    job_flavour: str = "auto",
) -> dict[str, Any]:
    if not jobs:
        raise RuntimeError(f"Zero jobs constructed for wave={wave}, split={dataset_split}")
    seen_df: set[tuple[int, int, int]] = set()
    for j in jobs:
        assert_job_matches_split(j, dataset_split)
        df_key = (int(j.get("config_id", 0)), int(j.get("dataset_id", 0)), int(j.get("file_seq", 0)))
        if df_key in seen_df:
            raise RuntimeError(f"UID64 COLLISION in wave {wave}: duplicate (config_id, dataset_id, file_seq)={df_key}")
        seen_df.add(df_key)

    active_jobs = [j for j in jobs if (submit_job_ids is None or j["job_id"] in submit_job_ids)]
    if not active_jobs:
        return {"wave": wave, "dataset_split": dataset_split, "n_jobs": 0, "status": "nothing_to_submit"}

    if str(job_flavour) == "auto":
        if wave in ("wave0_canary", "wave1_clean3st"):
            effective_flavour = "microcentury"
        elif wave == "wave4_data2224":
            effective_flavour = "workday"
        else:
            effective_flavour = "longlunch"
    else:
        effective_flavour = str(job_flavour)

    ov_dst = eos_tmp_dir / "overlay" / "env_c_s234_overlay_runtime.tar.zst"
    if not dry_run:
        overlay_resolved = overlay_tarzst.expanduser().resolve()
        meta_p = _overlay_meta_path(overlay_resolved)
        need_rebuild = True
        if overlay_resolved.is_file() and overlay_resolved.stat().st_size > 0:
            _, _, _, cur_fps = _collect_s234_overlay_sources(
                ov_s234_run, c8b_geom_lib, geom_align_dir, s233_align_dir
            )
            if meta_p.is_file():
                try:
                    raw_meta = json.loads(meta_p.read_text(encoding="utf-8"))
                    meta_obj = raw_meta if isinstance(raw_meta, dict) else {}
                except (json.JSONDecodeError, OSError):
                    meta_obj = {}
                if (
                    meta_obj.get("overlay_format_version") == OVERLAY_FORMAT_VERSION
                    and int(meta_obj.get("n_symlinks", -1)) == 0
                    and meta_obj.get("fingerprints") == cur_fps
                ):
                    need_rebuild = False
                elif overlay_explicit:
                    raise RuntimeError(
                        f"FAIL-CLOSED OVERLAY CACHE MISMATCH on explicit --overlay-tarzst {overlay_resolved}: "
                        f"version={meta_obj.get('overlay_format_version')!r} (exp {OVERLAY_FORMAT_VERSION}) "
                        f"or stale source fingerprints! Rebuild explicitly with --action build_overlay."
                    )
            elif overlay_explicit:
                raise RuntimeError(
                    f"FAIL-CLOSED OVERLAY CACHE CHECK: explicit --overlay-tarzst {overlay_resolved} "
                    f"is missing sidecar metadata {meta_p}!"
                )
        if need_rebuild:
            build_env_c_s234_overlay_tarball(
                overlay_resolved,
                ov_s234_run=ov_s234_run,
                c8b_geom_lib=c8b_geom_lib,
                geom_align_dir=geom_align_dir,
                s233_align_dir=s233_align_dir,
            )
        _verify_s234_overlay_members(overlay_resolved)
        _copy_atomic(overlay_resolved, ov_dst)
    overlay_url = to_xrootd_url(str(ov_dst))

    (stage_dir / "logs").mkdir(parents=True, exist_ok=True)
    (eos_tmp_dir / "shards").mkdir(parents=True, exist_ok=True)
    (eos_tmp_dir / "audits").mkdir(parents=True, exist_ok=True)

    need_indexer = any(j.get("input_mode") == "data_xaod" for j in jobs)
    need_timing = dataset_split in ("raw25_cr", "data2224")
    bpath, has_meta = write_wave_bundle(
        stage_dir,
        jobs,
        include_indexer=need_indexer,
        include_timing_calib=need_timing,
    )
    runner = stage_dir / "run_s234_worker.sh"
    _write_atomic(
        runner,
        render_worker_script(eos_tmp_dir, dataset_split, overlay_url),
        mode=0o755,
    )

    transfer_inputs = f"{bpath}, {stage_dir}/meta/$(JOB_ID).json.gz" if has_meta else str(bpath)

    buckets: dict[str, list[dict[str, Any]]] = {s: [] for s in schedds}
    for idx, j in enumerate(active_jobs):
        buckets[schedds[idx % len(schedds)]].append(j)

    info: dict[str, Any] = {
        "wave": wave,
        "dataset_split": dataset_split,
        "schema_version": SCHEMA_VERSION,
        "overlay_format_version": OVERLAY_FORMAT_VERSION,
        "n_jobs_total": len(jobs),
        "n_jobs": len(active_jobs),
        "job_flavour": effective_flavour,
        "stage_dir": str(stage_dir),
        "eos_tmp_dir": str(eos_tmp_dir),
        "overlay_url": overlay_url,
        "dry_run": dry_run,
        "schedds": {},
    }
    for s_name, s_jobs in buckets.items():
        if not s_jobs:
            continue
        short = s_name.split(".", 1)[0]
        jlist = stage_dir / f"job_ids_{short}.txt"
        _write_atomic(jlist, "\n".join(j["job_id"] for j in s_jobs) + "\n")
        sub_txt = f"""universe = vanilla
initialdir = {stage_dir}
executable = {runner}
arguments = $(JOB_ID)
output = {stage_dir}/logs/$(JOB_ID).out
error = {stage_dir}/logs/$(JOB_ID).err
log = {stage_dir}/logs/condor_{short}.log
should_transfer_files = YES
when_to_transfer_output = ON_EXIT
transfer_input_files = {transfer_inputs}
transfer_output_files = ""
request_cpus = 1
request_memory = 3500
request_disk = 8000000
+JobFlavour = "{effective_flavour}"
requirements = (OpSysAndVer =?= "AlmaLinux9")
MY.SendCredential = True
max_retries = 2
queue JOB_ID from {jlist}
"""
        sub_p = stage_dir / f"submit_{short}.sub"
        _write_atomic(sub_p, sub_txt)
        cmd = build_condor_submit_cmd(sub_p, s_name)
        env = build_condor_submit_env(s_name)
        if dry_run:
            info["schedds"][s_name] = {"n_jobs": len(s_jobs), "sub_file": str(sub_p), "status": "dry_run"}
        else:
            res = subprocess.run(cmd, env=env, cwd=str(stage_dir), capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"condor_submit failed on {s_name}: {res.stderr.strip()}")
            info["schedds"][s_name] = {
                "n_jobs": len(s_jobs),
                "sub_file": str(sub_p),
                "stdout": res.stdout.strip(),
                "condor_q": format_condor_q_hint(s_name),
                "status": "submitted",
            }
    _write_atomic(stage_dir / "submission_receipt.json", json.dumps(info, indent=2) + "\n")
    return info


# ---------------------------------------------------------------------------
# 7. Status, 1-Core Duplicate-Free ZSTD-9 Merge & Cleanup
# ---------------------------------------------------------------------------

def status_wave(stage_dir: Path, eos_tmp_dir: Path) -> dict[str, Any]:
    manifest_p = stage_dir / "jobs_manifest.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Missing jobs_manifest.json in {stage_dir}")
    jobs = json.loads(manifest_p.read_text(encoding="utf-8"))
    done, missing, bad = [], [], []
    for j in jobs:
        jid = j["job_id"]
        shd = eos_tmp_dir / "shards" / f"shard_{jid}.root"
        aud = eos_tmp_dir / "audits" / f"{jid}_audit.json"
        if shd.is_file() and aud.is_file():
            try:
                a = json.loads(aud.read_text(encoding="utf-8"))
                ok = (
                    shd.stat().st_size > 0
                    and isinstance(a, dict)
                    and a.get("status") == "ok"
                    and int(a.get("schema_version", 0)) == SCHEMA_VERSION
                    and int(a.get("blinding_leaked_data_2526", -1)) == 0
                    and int(a.get("data_2526_sr_rows", -1)) == 0
                    and a.get("zero_xaods_on_eos") is True
                    and a.get("noredq_schema_verified") is True
                    and a.get("five_way_conservation_verified") is True
                    and a.get("wafer_192_verified") is True
                )
            except (json.JSONDecodeError, OSError, ValueError, TypeError):
                ok = False
            (done if ok else bad).append(jid)
        else:
            missing.append(jid)
    return {
        "n_total": len(jobs),
        "n_done": len(done),
        "n_missing": len(missing),
        "n_bad": len(bad),
        "missing_ids": missing,
        "bad_ids": bad,
    }


def _deduplicate_and_audit_merged_vault(
    root_path: Path,
    *,
    check_data2526_sr: bool = False,
) -> tuple[int, int, int, int]:
    """1-core duplicate-free ZSTD-9 post-hadd pass:
      - Deduplicates `s234_wafer_frames` by `(config_id, run_iov_id, wafer_hash)` & asserts 192 wafers/IOV.
      - Verifies zero duplicate `(config_id, uid64)` rows in `s234_events`.
      - Enforces Schema 23401 exactness + `data_2526_sr_rows == 0`.
    Returns `(n_unique_wafers, n_events_unique, n_dup_events_dropped, n_sr_2526)`.
    """
    import ROOT
    ROOT.ROOT.DisableImplicitMT()

    dedup_tmp = root_path.with_name(f".dedup_{root_path.name}.{os.getpid()}.s234.tmp")
    tf_in = ROOT.TFile.Open(str(root_path), "READ")
    if not tf_in or tf_in.IsZombie():
        raise RuntimeError(f"Cannot open merged ROOT file: {root_path}")
    n_wf_unique = 0
    n_ev_unique = 0
    n_ev_dup = 0
    n_sr_2526 = 0
    tf_out = None
    try:
        for req_tree in ("s234_run_audit", "s234_wafer_frames", "s234_events"):
            if not tf_in.GetKey(req_tree):
                raise RuntimeError(f"Missing {req_tree!r} in merged ROOT file {root_path}")
        au_in = tf_in.Get("s234_run_audit")
        wf_in = tf_in.Get("s234_wafer_frames")
        ev_in = tf_in.Get("s234_events")

        assert_schema_23401_trees_exact(
            [b.GetName() for b in au_in.GetListOfBranches()],
            [b.GetName() for b in wf_in.GetListOfBranches()],
            [b.GetName() for b in ev_in.GetListOfBranches()],
            context=f"merged:{root_path.name}",
        )

        tf_out = ROOT.TFile.Open(str(dedup_tmp), "RECREATE")
        if not tf_out or tf_out.IsZombie():
            raise RuntimeError(f"Cannot create dedup temp ROOT file: {dedup_tmp}")
        tf_out.SetCompressionAlgorithm(ROOT.RCompressionSetting.EAlgorithm.kZSTD)
        tf_out.SetCompressionLevel(9)

        # 1. Copy s234_run_audit verbatim
        au_out = au_in.CloneTree(-1, "fast")
        au_out.SetAutoSave(0)
        au_out.Write("", ROOT.TObject.kOverwrite)

        # 2. Deduplicate s234_wafer_frames by (config_id, run_iov_id, wafer_hash) + 192-wafer assertion
        wf_out = wf_in.CloneTree(0)
        wf_out.SetAutoSave(0)
        seen_wf: set[tuple[int, int, int]] = set()
        wafers_by_key: dict[tuple[int, int], set[int]] = {}
        st_counts_by_key: dict[tuple[int, int], dict[int, int]] = {}
        for i in range(int(wf_in.GetEntries())):
            wf_in.GetEntry(i)
            cfg_id = int(wf_in.config_id)
            iov_id = int(wf_in.run_iov_id)
            wh = int(wf_in.wafer_hash)
            k3 = (cfg_id, iov_id, wh)
            if k3 in seen_wf:
                continue
            seen_wf.add(k3)
            k2 = (cfg_id, iov_id)
            wafers_by_key.setdefault(k2, set()).add(wh)
            st_i = _to_u8(wf_in.station)
            sc = st_counts_by_key.setdefault(k2, {})
            sc[st_i] = sc.get(st_i, 0) + 1
            wf_out.Fill()
            n_wf_unique += 1
        assert_192_wafer_frames_complete(
            wafers_by_key, st_counts_by_key, allow_empty=(int(ev_in.GetEntries()) == 0), context=root_path.name
        )
        wf_out.Write("", ROOT.TObject.kOverwrite)

        # 3. Branch-restricted pre-scan for blinding + duplicate (config_id, uid64) check; zero-copy fast clone if 0 dups!
        ev_in.SetBranchStatus("*", 0)
        for bn in ("is_mc", "run", "stream_tag", "flags_s234", "config_id", "uid64"):
            if ev_in.GetBranch(bn):
                ev_in.SetBranchStatus(bn, 1)

        seen_ev: set[tuple[int, int]] = set()
        keep_indices: list[int] = []
        ctr_chk = BlindingAuditCountersV32()
        n_ev_in = int(ev_in.GetEntries())
        for i in range(n_ev_in):
            ev_in.GetEntry(i)
            ev_is_mc = (_to_u8(ev_in.is_mc) != 0)
            r = int(ev_in.run)
            stag = _to_u8(ev_in.stream_tag)
            fl = int(ev_in.flags_s234)
            if (not ev_is_mc) and (r > UNBLINDED_MAX_RUN):
                if stag not in (2, 3) or not verify_stored_row_safe_v32(False, r, stag, fl, None, ctr_chk):
                    n_sr_2526 += 1
                    continue
            elif check_data2526_sr:
                n_sr_2526 += 1
                continue
            ek = (int(ev_in.config_id), int(ev_in.uid64))
            if ek in seen_ev:
                n_ev_dup += 1
                continue
            seen_ev.add(ek)
            keep_indices.append(i)

        ev_in.SetBranchStatus("*", 1)
        if n_sr_2526 != 0 or ctr_chk.blinding_leaked_data_2526 != 0:
            raise RuntimeError(
                f"CRITICAL BLINDING LEAK IN MERGED TREE {root_path}: "
                f"data_2526_sr_rows={n_sr_2526}, leaked={ctr_chk.blinding_leaked_data_2526} != 0!"
            )

        if n_ev_dup == 0:
            ev_out = ev_in.CloneTree(-1, "fast")
            ev_out.SetAutoSave(0)
            n_ev_unique = n_ev_in
        else:
            ev_out = ev_in.CloneTree(0)
            ev_out.SetAutoSave(0)
            for idx_keep in keep_indices:
                ev_in.GetEntry(idx_keep)
                ev_out.Fill()
                n_ev_unique += 1

        ev_out.Write("", ROOT.TObject.kOverwrite)
        tf_out.Close()
        tf_out = None
        tf_in.Close()
        tf_in = None
        os.replace(dedup_tmp, root_path)
    except BaseException:
        if tf_out is not None:
            tf_out.Close()
        if tf_in is not None:
            tf_in.Close()
        if dedup_tmp.exists():
            dedup_tmp.unlink()
        raise
    return n_wf_unique, n_ev_unique, n_ev_dup, n_sr_2526


def merge_wave(
    stage_dir: Path,
    eos_tmp_dir: Path,
    eos_vault_dir: Path,
    wave: str,
    dataset_split: str,
) -> dict[str, Any]:
    manifest_p = stage_dir / "jobs_manifest.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Missing jobs_manifest.json in {stage_dir}")
    jobs = json.loads(manifest_p.read_text(encoding="utf-8"))
    seen_df: set[tuple[int, int, int]] = set()
    for j in jobs:
        assert_job_matches_split(j, dataset_split)
        df_key = (int(j.get("config_id", 0)), int(j.get("dataset_id", 0)), int(j.get("file_seq", 0)))
        if df_key in seen_df:
            raise RuntimeError(f"UID64 COLLISION in merge_wave {wave}: duplicate (config_id, dataset_id, file_seq)={df_key}")
        seen_df.add(df_key)

    stray_xaods = list(eos_tmp_dir.rglob("*xAOD*.root")) if eos_tmp_dir.exists() else []
    if stray_xaods:
        raise RuntimeError(f"ZERO-XAOD VIOLATION: stray xAODs in {eos_tmp_dir}: {stray_xaods[:5]}")

    eos_vault_dir.mkdir(parents=True, exist_ok=True)
    by_group: dict[str, list[Path]] = {}
    missing: list[str] = []
    tot_written = 0
    tot_blocked = 0
    tot_leaked = 0
    tot_sr_2526 = 0

    for j in jobs:
        jid = j["job_id"]
        aud_p = eos_tmp_dir / "audits" / f"{jid}_audit.json"
        shd_p = eos_tmp_dir / "shards" / f"shard_{jid}.root"
        if not aud_p.is_file() or not shd_p.is_file():
            missing.append(jid)
            continue
        if shd_p.stat().st_size <= 0:
            raise RuntimeError(f"Zero-byte shard file detected for {jid}: {shd_p}")
        aud = json.loads(aud_p.read_text(encoding="utf-8"))
        if (
            aud.get("status") != "ok"
            or int(aud.get("schema_version", 0)) != SCHEMA_VERSION
            or int(aud.get("blinding_leaked_data_2526", -1)) != 0
            or int(aud.get("data_2526_sr_rows", -1)) != 0
        ):
            raise RuntimeError(f"Audit failure or BLINDING LEAK in shard {jid}: {aud}")
        if (
            aud.get("zero_xaods_on_eos") is not True
            or aud.get("noredq_schema_verified") is not True
            or aud.get("five_way_conservation_verified") is not True
            or aud.get("wafer_192_verified") is not True
        ):
            raise RuntimeError(f"Safety invariant failed in shard {jid}: {aud}")
        tot_written += int(aud.get("n_written", 0))
        tot_blocked += int(aud.get("n_blocked_data_2526", 0))
        tot_leaked += int(aud.get("blinding_leaked_data_2526", 0))
        tot_sr_2526 += int(aud.get("data_2526_sr_rows", 0))
        by_group.setdefault(str(j["vault_group"]), []).append(shd_p)

    if missing:
        raise RuntimeError(f"Cannot merge {wave}/{dataset_split}: {len(missing)}/{len(jobs)} jobs missing")

    hadd_env = dict(os.environ)
    hadd_env["ROOT_MAX_THREADS"] = "1"
    hadd_env["XRD_PARALLELEVTLOOP"] = "1"
    hadd_env["XRD_SUBSTREAMSPERCHANNEL"] = "1"
    hadd_env["XRD_STREAMTIMEOUT"] = "600"
    hadd_env.pop("XRD_READAHEAD", None)

    merged_outputs: dict[str, dict[str, Any]] = {}
    for vgroup, shard_paths in sorted(by_group.items()):
        out_root = eos_vault_dir / f"{vgroup}.root"
        tmp_root = eos_vault_dir / f".tmp_{vgroup}_{os.getpid()}.s234.tmp"
        list_f = stage_dir / f".tmp_hadd_{vgroup}_{os.getpid()}.txt"
        list_f.write_text("".join(f"{p}\n" for p in sorted(shard_paths)), encoding="utf-8")
        try:
            res = subprocess.run(
                ["hadd", "-f509", "-n", "100", str(tmp_root), f"@{list_f}"],
                env=hadd_env, capture_output=True, text=True,
            )
            if res.returncode != 0:
                raise RuntimeError(f"hadd -f509 failed for {vgroup}: {res.stderr.strip()}")
            n_wf, n_ev, n_dup, tree_sr = _deduplicate_and_audit_merged_vault(
                tmp_root, check_data2526_sr=(dataset_split == "raw25_cr")
            )
            tot_sr_2526 += tree_sr
            os.replace(tmp_root, out_root)
        except BaseException:
            if tmp_root.exists():
                tmp_root.unlink()
            raise
        finally:
            if list_f.exists():
                list_f.unlink()
        merged_outputs[vgroup] = {
            "path": str(out_root),
            "n_shards": len(shard_paths),
            "n_unique_wafer_frames": n_wf,
            "n_unique_events": n_ev,
            "n_duplicate_events_dropped": n_dup,
            "data_2526_sr_rows": tree_sr,
            "size_mb": round(out_root.stat().st_size / 1048576.0, 3),
        }

    summary = {
        "status": "merged",
        "schema_version": SCHEMA_VERSION,
        "wave": wave,
        "dataset_split": dataset_split,
        "n_jobs_merged": len(jobs),
        "n_events_written": tot_written,
        "n_blocked_data_2526": tot_blocked,
        "data_2526_sr_rows": tot_sr_2526,
        "blinding_leaked_data_2526": tot_leaked,
        "zero_xaods_on_eos": True,
        "merged_outputs": merged_outputs,
    }
    _write_atomic(stage_dir / "merge_audit.json", json.dumps(summary, indent=2) + "\n")
    return summary


def cleanup_wave(stage_dir: Path, eos_tmp_dir: Path, eos_tmp_root: Path = DEFAULT_EOS_TMP_ROOT) -> dict[str, Any]:
    audit_p = stage_dir / "merge_audit.json"
    if not audit_p.is_file():
        raise RuntimeError(f"Refusing cleanup before merge: missing {audit_p}")
    ma = json.loads(audit_p.read_text(encoding="utf-8"))
    if (
        ma.get("status") != "merged"
        or int(ma.get("blinding_leaked_data_2526", -1)) != 0
        or int(ma.get("data_2526_sr_rows", -1)) != 0
    ):
        raise RuntimeError(f"Refusing cleanup on invalid merge_audit.json: {ma}")
    for vg, info in (ma.get("merged_outputs") or {}).items():
        vp = Path(str(info.get("path", "")))
        if not (vp.is_file() and vp.stat().st_size > 0):
            raise RuntimeError(f"Refusing cleanup: merged output missing for {vg}: {vp}")

    root_real = Path(os.path.realpath(str(eos_tmp_root)))
    tmp_real = Path(os.path.realpath(str(eos_tmp_dir)))
    if tmp_real == root_real or root_real not in tmp_real.parents:
        raise RuntimeError(f"Refusing cleanup outside confined EOS tmp root: {tmp_real}")

    removed: list[str] = []
    if eos_tmp_dir.exists():
        shutil.rmtree(eos_tmp_dir)
        removed.append(str(eos_tmp_dir))
    bundle = stage_dir / "bundle.tar.gz"
    if bundle.is_file():
        bundle.unlink()
        removed.append(str(bundle))
    return {"status": "cleaned", "removed": removed}


# ---------------------------------------------------------------------------
# 8. CLI Entry Point
# ---------------------------------------------------------------------------

WAVE_TO_SPLIT: dict[str, str] = {
    "wave0_canary": "canary",
    "wave1_clean3st": "clean3st",
    "wave2_raw25_cr": "raw25_cr",
    "wave3_mc_lowp": "mc_lowp",
    "wave4_data2224": "data2224",
}


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Stage 234 HTCondor Orchestrator (Stock 92edaf0d + 2-Target S234WorkDir + Schema 23401)"
    )
    ap.add_argument("--wave", default="wave0_canary", choices=list(WAVE_TO_SPLIT.keys()))
    ap.add_argument("--dataset-split", default="", choices=[""] + list(DATASET_SPLITS_S234))
    ap.add_argument(
        "--action",
        required=True,
        choices=["build_overlay", "plan", "submit", "status", "merge", "cleanup"],
    )
    ap.add_argument("--resume", action="store_true", help="Submit only missing+bad jobs from existing manifest")
    ap.add_argument("--only-job-ids", nargs="*", default=None)
    ap.add_argument("--smoke-first-n", type=int, default=None)
    ap.add_argument("--schedds", nargs="*", default=None)
    ap.add_argument("--job-flavour", default="auto", choices=["auto", "microcentury", "longlunch", "workday", "tomorrow"])
    ap.add_argument("--wave4-max-xaods-per-shard", type=int, default=250)
    ap.add_argument("--wave4-max-events-per-shard", type=int, default=1500)
    ap.add_argument("--overlay-tarzst", default=str(DEFAULT_OVERLAY_TARZST))
    ap.add_argument("--ov-s234-run", default=str(DEFAULT_OV_S234_RUN))
    ap.add_argument("--c8b-geom-lib", default=str(DEFAULT_FROZEN_S233_GEOM_LIB))
    ap.add_argument("--geom-align-dir", default=str(DEFAULT_S234_GEOM_ALIGN_DIR))
    ap.add_argument("--s233-align-dir", default=str(DEFAULT_S233_ALIGN_DIR))
    ap.add_argument("--s231-vault-dir", default=str(DEFAULT_S231_VAULT_ROOT))
    ap.add_argument("--stage-root", default=str(DEFAULT_STAGE_ROOT))
    ap.add_argument("--eos-tmp-root", default=str(DEFAULT_EOS_TMP_ROOT))
    ap.add_argument("--eos-vault-root", default=str(DEFAULT_EOS_VAULT_ROOT))
    return ap


def _validate_wave_split(wave: str, dataset_split: str) -> str:
    expected = WAVE_TO_SPLIT[wave]
    if not dataset_split:
        return expected
    if dataset_split != expected:
        print(
            f"[FATAL BLINDING LOCK] Wave {wave!r} requires --dataset-split {expected!r}, got {dataset_split!r}!",
            file=sys.stderr,
        )
        sys.exit(2)
    return dataset_split


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()

    if args.action == "build_overlay":
        res = build_env_c_s234_overlay_tarball(
            Path(args.overlay_tarzst).expanduser(),
            ov_s234_run=Path(args.ov_s234_run),
            c8b_geom_lib=Path(args.c8b_geom_lib),
            geom_align_dir=Path(args.geom_align_dir),
            s233_align_dir=Path(args.s233_align_dir),
        )
        print(json.dumps(res, indent=2))
        return 0

    dataset_split = _validate_wave_split(args.wave, str(args.dataset_split or ""))
    stage_dir = Path(args.stage_root).expanduser() / args.wave / dataset_split
    eos_tmp_dir = Path(args.eos_tmp_root) / args.wave / dataset_split
    eos_vault_dir = Path(args.eos_vault_root)

    if args.action == "status":
        print(json.dumps(status_wave(stage_dir, eos_tmp_dir), indent=2))
        return 0
    if args.action == "merge":
        print(json.dumps(merge_wave(stage_dir, eos_tmp_dir, eos_vault_dir, args.wave, dataset_split), indent=2))
        return 0
    if args.action == "cleanup":
        print(json.dumps(cleanup_wave(stage_dir, eos_tmp_dir, eos_tmp_root=Path(args.eos_tmp_root)), indent=2))
        return 0

    if sum(bool(x) for x in (args.resume, args.only_job_ids is not None, args.smoke_first_n is not None)) > 1:
        raise ValueError("--resume, --only-job-ids, and --smoke-first-n are mutually exclusive")

    submit_ids: set[str] | None = None
    if args.resume:
        manifest_p = stage_dir / "jobs_manifest.json"
        if not manifest_p.is_file():
            raise FileNotFoundError(f"--resume requires existing {manifest_p}")
        jobs = json.loads(manifest_p.read_text(encoding="utf-8"))
        st = status_wave(stage_dir, eos_tmp_dir)
        submit_ids = set(st["missing_ids"]) | set(st["bad_ids"])
    elif args.wave == "wave0_canary":
        jobs = build_wave0_canary_jobs()
    elif args.wave == "wave1_clean3st":
        jobs = build_wave1_clean3st_jobs()
    elif args.wave == "wave2_raw25_cr":
        jobs = build_wave2_raw25_cr_jobs(Path(args.s231_vault_dir))
    elif args.wave == "wave3_mc_lowp":
        jobs = build_wave3_mc_lowp_jobs()
    elif args.wave == "wave4_data2224":
        jobs = build_wave4_data2224_jobs(
            Path(args.s231_vault_dir),
            max_xaods_per_shard=int(args.wave4_max_xaods_per_shard),
            max_events_per_shard=int(args.wave4_max_events_per_shard),
        )
    else:
        raise ValueError(args.wave)

    if args.only_job_ids is not None:
        if not args.only_job_ids:
            raise ValueError("--only-job-ids requires at least one job_id")
        valid_ids = {str(j["job_id"]) for j in jobs}
        unknown_ids = sorted(set(args.only_job_ids) - valid_ids)
        if unknown_ids:
            raise ValueError(f"Unknown --only-job-ids not in wave {args.wave}: {unknown_ids}")
        submit_ids = set(args.only_job_ids)
    elif args.smoke_first_n is not None:
        if args.smoke_first_n < 1:
            raise ValueError(f"--smoke-first-n must be >= 1 (got {args.smoke_first_n})")
        submit_ids = {str(j["job_id"]) for j in jobs[: args.smoke_first_n]}

    dry_run = (args.action == "plan")
    schedds = (
        query_healthy_tier1_schedds(args.schedds, live_check=(not dry_run))
        if (args.schedds or not dry_run)
        else list(HEALTHY_TIER1_SCHEDDS)
    )
    ov_tar_path = Path(args.overlay_tarzst).expanduser()
    overlay_explicit = ov_tar_path.resolve() != DEFAULT_OVERLAY_TARZST.expanduser().resolve()
    res = submit_striped(
        stage_dir, eos_tmp_dir, args.wave, dataset_split, jobs,
        schedds=schedds,
        dry_run=dry_run,
        overlay_tarzst=ov_tar_path,
        overlay_explicit=overlay_explicit,
        ov_s234_run=Path(args.ov_s234_run),
        c8b_geom_lib=Path(args.c8b_geom_lib),
        geom_align_dir=Path(args.geom_align_dir),
        s233_align_dir=Path(args.s233_align_dir),
        submit_job_ids=submit_ids,
        job_flavour=str(args.job_flavour),
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
