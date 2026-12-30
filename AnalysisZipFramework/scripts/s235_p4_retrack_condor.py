#!/usr/bin/env python3
"""
s235_p4_retrack_condor.py — Stage 235 Pillar 4 Data Re-Tracking HTCondor Orchestrator,
Single-Core Compact Merger & Unified 13-Vault Manifest Builder.

Hard Stage 235 Invariants (`arch_plan_stage235.md` §1.2, §2 [File 3.2], §4, §5.2 [E-T3]):
  1. Reads Gate-P1 decision JSON (`workbook/stage235_study/analysis/s235_gate_p1_decision.json`,
     with `--override-scheme {B,C,D}` for dry-run/testing) and re-tracks **ONLY the 3 Data vaults**
     (`data_2224`, `data_2526_cr [0 SR]`, `data_raw25_cr [0 SR]`) onto HTCondor under
     `~/condor/nu_muAnalysis/stage235_w4a_p4_retrack/<wave>/<dataset_split>/`!
  2. Keeps ALL 8 nominal-RDO EOS MC vaults (`1,495,563` events) in `ntuples/s233_rich_ift_vault_v1/`
     strictly READ-ONLY at `dz_geo = 0.000 mm` (ZERO Athena jobs, ZERO 27 mm RDO mismatch!).
  3. Worker overlay tarball (`env_c_s235_p4_overlay_runtime.tar.zst`) EXPLICITLY EXCLUDES
     `build_s233_athena/run/lib/libFaserActsGeometryLib.so` (and all `*.dbg`), guaranteeing every
     Pillar 4 job loads **100% PURE STOCK `c92/lib/libFaserActsGeometryLib.so`** alongside
     `libS233RichIftDump.so` & `libTrkAlgorithms.so` (`S233RichIftDumpAlg`, Schema `23301`).
  4. Enforces `NoRedQBlindingGuard-v3.2` (`blinding_leaked_data_2526 == 0`, `data_2526_sr_rows == 0`)
     at planning, worker execution, compaction, AND single-core ZSTD-9 merge!
  5. Post-merge fail-closed verification checks:
       (a) `data2224` (unblinded Era-A): strict `100.0%` event-count & exact `uid64` set identity
           (`missing == 0, extra == 0`) against frozen `s233_data_2224_rich.root`;
           `data2526` (blinded 2025-2026 CR): `100.0%` manifest input conservation
           (`sum(n_in) == sum(expected_targets)`, `n_blocked + n_allowed_cr == n_in`,
           `sum(n_allowed_cr) == n_ev_merged`), `100.0%` subset of manifest allowed-CR `uid64`
           universe, and `<= 0.2%` 7-view blinding-boundary drift vs frozen `s233_data_*_cr_rich.root`!
       (b) `blinding_leaked_data_2526 == 0` and `data_2526_sr_rows == 0` row-by-row on merged tree!
       (c) `abs(mean_z_st0_wafers - (-1860.15 + expected_dz_geo_mm)) < 1.5 mm` across all IOVs!
  6. Writes unified 13-vault manifest `ntuples/s235_rich_ift_vault_v1/s235_13vault_manifest.json`
     atomically (`allow_nan=False`), combining the 5 Stage 235 `-27.0 mm`/winning-scheme vaults
     (`data_2224`, `data_2526_cr`, `data_raw25_cr`, `mc_mfis`, `mc_calonu_nh`) with the 8 read-only
     `0.000 mm` Stage 233 MC vaults.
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
from typing import Any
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
from s233_worker_compact_microvault import (  # noqa: E402
    BlindingAuditCountersV32,
    _to_u8,
    assert_schema_23301_trees_exact,
    verify_stored_row_safe_v32,
)
from submit_s233_condor import (  # noqa: E402
    ASETUP_FASER,
    CALYPSO_92EDAF0D_INSTALL,
    DEFAULT_BUILD_S231_CPP_DIR,
    DEFAULT_OV_S233_RUN,
    DEFAULT_S231_VAULT_ROOT,
    ENV_UNSET_BLOCK,
    EXCLUDED_RUN_8248,
    HEALTHY_TIER1_SCHEDDS,
    MANIFEST_RUN3_JSON,
    MAX_OVERLAY_TARZST_BYTES,
    RAW25_MIN_WAVE_RANGE_RUN,
    SAMPLE_KIND_DATA,
    TIMING_CALIB_DIR,
    UNBLINDED_MAX_RUN,
    _geom_cond_for_data_run,
    assert_job_matches_split,
    extract_active_superset_from_s231_vault,
    query_healthy_tier1_schedds,
    resolve_phys_to_xaods,
    to_xrootd_url,
)

# ---------------------------------------------------------------------------
# 1. Locked Stage 235 Pillar 4 Constants & Paths
# ---------------------------------------------------------------------------

SCHEMA_VERSION = 23301
GUARD_VERSION = "NoRedQBlindingGuard-v3.2"
NOMINAL_Z_ST0_MM = -1860.15
BLINDED_2526_UID64_MAX_DRIFT_FRAC = 0.002

DEFAULT_STAGE_ROOT = DEFAULT_CONDOR_ROOT / "stage235_w4a_p4_retrack"
DEFAULT_EOS_TMP_ROOT = REPO_DIR / "ntuples" / "stage235_p4_tmp"
DEFAULT_S235_VAULT_ROOT = REPO_DIR / "ntuples" / "s235_rich_ift_vault_v1"
DEFAULT_S233_VAULT_ROOT = REPO_DIR / "ntuples" / "s233_rich_ift_vault_v1"
DEFAULT_S235_G4_VAULT_ROOT = REPO_DIR / "ntuples" / "s235_g4_sim_vault_v1"
DEFAULT_GEOM_ALIGN_ROOT = REPO_DIR / "workbook" / "stage235_study" / "geom_align"
DEFAULT_GATE_P1_JSON = REPO_DIR / "workbook" / "stage235_study" / "analysis" / "s235_gate_p1_decision.json"
DEFAULT_CACHE_DIR = Path("/tmp/xcheng_s235_p4_cache")
DEFAULT_OVERLAY_TARZST = DEFAULT_CACHE_DIR / "env_c_s235_p4_overlay_runtime.tar.zst"

# Per-year optimal dz_geo [mm] and residual dz_cool [mm] (arch_plan_stage235.md §2 File 1.1)
YEAR_DZ_OPT_MM: dict[int, float] = {
    2022: -26.479,
    2023: -27.773,
    2024: -25.986,
    2025: -26.935,
    2026: -27.460,
}
YEAR_DZ_COOL_SCHEME_C_MM: dict[int, float] = {
    2022: +0.521,
    2023: -0.773,
    2024: +1.014,
    2025: +0.065,
    2026: -0.460,
}
YEAR_TAG_MAP: dict[int, str] = {
    2022: "opt22",
    2023: "opt23",
    2024: "opt24",
    2025: "opt25",
    2026: "opt26",
}

# All 8 nominal-RDO MC vaults kept STRICTLY READ-ONLY at dz_geo = 0.000 mm (1,495,563 ev, ZERO re-tracking!)
READONLY_S233_MC_VAULTS: tuple[tuple[str, str], ...] = (
    ("mc_nom10", "s233_mc_nom10_rich.root"),
    ("mc_hs100", "s233_mc_hs100_rich.root"),
    ("mc_down", "s233_mc_down_rich.root"),
    ("mc_altg4", "s233_mc_altg4_rich.root"),
    ("mc_flux_chk", "s233_mc_flux_chk_rich.root"),
    ("mc_fluka", "s233_mc_fluka_rich.root"),
    ("mc_nh", "s233_mc_nh_rich.root"),
    ("mc_muongun_slice", "s233_mc_muongun_slice_rich.root"),
)

# 5 Stage 235 vaults living in ntuples/s235_rich_ift_vault_v1/
S235_OWNED_VAULTS: tuple[tuple[str, str, bool], ...] = (
    ("data_2224", "s235_data_2224_rich.root", False),
    ("data_2526_cr", "s235_data_2526_cr_rich.root", False),
    ("data_raw25_cr", "s235_data_raw25_cr_rich.root", False),
    ("mc_mfis", "s235_mc_mfis_rich.root", True),
    ("mc_calonu_nh", "s235_mc_calonu_nh_rich.root", True),
)

FROZEN_S233_DATA_REF_MAP: dict[str, str] = {
    "s235_data_2224_rich": "s233_data_2224_rich.root",
    "s235_data_2526_cr_rich": "s233_data_2526_cr_rich.root",
    "s235_data_raw25_cr_rich": "s233_data_raw25_cr_rich.root",
}


def _write_atomic(path: Path, text: str, *, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp_{path.name}.{os.getpid()}.s235.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        if mode is not None:
            tmp.chmod(mode)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    _write_atomic(path, json.dumps(payload, indent=2, allow_nan=False) + "\n")


def _copy_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".tmp_{dst.name}.{os.getpid()}.s235.tmp")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink()


def infer_data_year_from_run(run: int) -> int:
    if run < 10000:
        return 2022
    if run < 14000:
        return 2023
    if run <= UNBLINDED_MAX_RUN:
        return 2024
    if run < 21500:
        return 2025
    return 2026


# ---------------------------------------------------------------------------
# 2. Gate-P1 Scheme Resolver (Scheme B / C / D)
# ---------------------------------------------------------------------------

def _require_exact_zero_int_p4(val: Any, name: str, context: str) -> None:
    if isinstance(val, bool) or not isinstance(val, int) or val != 0:
        raise RuntimeError(
            f"FAIL-CLOSED GATE-P1 BLINDING CHECK [{context}]: {name}={val!r} must be exact integer 0!"
        )


def _require_nonneg_int_p4(val: Any, name: str, context: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise RuntimeError(
            f"FAIL-CLOSED SHARD AUDIT CHECK [{context}]: {name}={val!r} must be a non-negative integer!"
        )
    return int(val)


def resolve_gate_p1_scheme(
    gate_p1_json: Path,
    override_scheme: str = "",
    geom_align_root: Path = DEFAULT_GEOM_ALIGN_ROOT,
) -> dict[str, Any]:
    """Load Gate-P1 winning scheme (or explicit --override-scheme {B,C,D}) and resolve exact assets."""
    if override_scheme:
        scheme = str(override_scheme).strip().upper()
        if scheme not in ("B", "C", "D"):
            raise ValueError(f"--override-scheme must be B, C, or D (got {scheme!r})")
        p1_meta: dict[str, Any] = {"source": "override", "winning_scheme": scheme}
    else:
        if not gate_p1_json.is_file():
            raise FileNotFoundError(
                f"Missing Gate-P1 decision JSON {gate_p1_json} (run Pillar 1 analysis first or pass --override-scheme)"
            )
        p1_meta = json.loads(gate_p1_json.read_text(encoding="utf-8"))
        if not isinstance(p1_meta, dict):
            raise RuntimeError(f"FAIL-CLOSED GATE-P1 CHECK: {gate_p1_json} is not a JSON object!")
        _require_exact_zero_int_p4(
            p1_meta.get("blinding_leaked_data_2526"), "blinding_leaked_data_2526", str(gate_p1_json)
        )
        _require_exact_zero_int_p4(
            p1_meta.get("data_2526_sr_rows"), "data_2526_sr_rows", str(gate_p1_json)
        )
        if p1_meta.get("gate_p1_passed") is not True:
            raise RuntimeError(
                f"FAIL-CLOSED GATE-P1 CHECK: gate_p1_passed={p1_meta.get('gate_p1_passed')!r} != True in {gate_p1_json}!"
            )
        if p1_meta.get("all_5yr_measured") is not True:
            raise RuntimeError(
                f"FAIL-CLOSED GATE-P1 CHECK: all_5yr_measured={p1_meta.get('all_5yr_measured')!r} != True in {gate_p1_json}!"
            )
        gates = p1_meta.get("gates")
        p10 = gates.get("P1_0_baseline_cure") if isinstance(gates, dict) else None
        if not (isinstance(p10, dict) and p10.get("pass") is True):
            raise RuntimeError(
                f"FAIL-CLOSED GATE-P1 CHECK: missing or failed gates.P1_0_baseline_cure.pass={p10!r} in {gate_p1_json}!"
            )
        scheme = str(p1_meta.get("winning_scheme", "")).strip().upper()
        if scheme not in ("B", "C", "D"):
            raise RuntimeError(
                f"FAIL-CLOSED GATE-P1 CHECK: invalid winning_scheme={scheme!r} in {gate_p1_json}!"
            )

    geomdb_dir = geom_align_root / "geomdb"
    matmap_dir = geom_align_root / "matmaps"
    cool_dir = geom_align_root / "cool"

    raw_yets = p1_meta.get("apply_yets_sigma_mm")
    if raw_yets is None:
        apply_yets_sigma_mm = 0.75 if scheme == "B" else 0.0
    else:
        if isinstance(raw_yets, bool) or not isinstance(raw_yets, (int, float)) or not math.isfinite(float(raw_yets)):
            raise RuntimeError(f"FAIL-CLOSED GATE-P1 CHECK: non-finite apply_yets_sigma_mm={raw_yets!r}")
        apply_yets_sigma_mm = float(raw_yets)

    win_cool_raw = p1_meta.get("winning_cool_bundle")
    per_year: dict[int, dict[str, Any]] = {}
    for yr in (2022, 2023, 2024, 2025, 2026):
        if scheme == "B":
            tag = "m2700"
            dz_geo = -27.000
            dz_cool = 0.000
            cool_bundle = "s235_rigid5_schemeB_geom27_cool0"
            cool_dir_src = cool_dir / cool_bundle
        elif scheme == "C":
            tag = "m2700"
            dz_geo = -27.000
            cool_bundle = "s235_rigid5_schemeC_geom27_coolyr"
            cool_dir_src = cool_dir / cool_bundle
            if isinstance(win_cool_raw, str) and win_cool_raw.strip():
                wcp = Path(win_cool_raw.strip())
                cool_dir_src = wcp if wcp.is_absolute() else (cool_dir / wcp.name)
                cool_bundle = cool_dir_src.name
            eb_map = p1_meta.get("dz_cool_eb_mm")
            if isinstance(eb_map, dict) and str(yr) in eb_map and eb_map[str(yr)] is not None:
                raw_eb = eb_map[str(yr)]
                if isinstance(raw_eb, bool) or not isinstance(raw_eb, (int, float)) or not math.isfinite(float(raw_eb)):
                    raise RuntimeError(f"FAIL-CLOSED GATE-P1 CHECK: invalid dz_cool_eb_mm[{yr}]={raw_eb!r}")
                eb_val = float(raw_eb)
                if cool_bundle == "s235_rigid5_schemeC_geom27_coolyr":
                    if abs(eb_val - YEAR_DZ_COOL_SCHEME_C_MM[yr]) > 0.05:
                        raise RuntimeError(
                            f"FAIL-CLOSED SCHEME-C CONSISTENCY: dz_cool_eb_mm[{yr}]={eb_val:+.3f} mm "
                            f"deviates > 0.05 mm from unshrunk bundle {cool_bundle} "
                            f"({YEAR_DZ_COOL_SCHEME_C_MM[yr]:+.3f} mm); rebuild EB COOL bundle first!"
                        )
                    dz_cool = YEAR_DZ_COOL_SCHEME_C_MM[yr]
                else:
                    dz_cool = eb_val
            else:
                dz_cool = YEAR_DZ_COOL_SCHEME_C_MM[yr]
        else:  # Scheme D
            tag = YEAR_TAG_MAP[yr]
            dz_geo = YEAR_DZ_OPT_MM[yr]
            dz_cool = 0.000
            cool_bundle = f"s235_rigid5_schemeD_geoyr_cool0_{str(yr)[-2:]}"
            cool_dir_src = cool_dir / cool_bundle
            if isinstance(win_cool_raw, dict) and str(yr) in win_cool_raw and str(win_cool_raw[str(yr)]).strip():
                wcp = Path(str(win_cool_raw[str(yr)]).strip())
                cool_dir_src = wcp if wcp.is_absolute() else (cool_dir / wcp.name)
                cool_bundle = cool_dir_src.name

        per_year[yr] = {
            "year": yr,
            "tag": tag,
            "dz_geo_mm": dz_geo,
            "dz_cool_mm": dz_cool,
            "geomdb_name": f"geomDB_dz_{tag}.sqlite",
            "geomdb_src": str(geomdb_dir / f"geomDB_dz_{tag}.sqlite"),
            "matmap_fnu04_name": f"matmap_fasernu04_dz_{tag}.json",
            "matmap_fnu04_src": str(matmap_dir / f"matmap_fasernu04_dz_{tag}.json"),
            "matmap_fnu05_name": f"matmap_fasernu05_dz_{tag}.json",
            "matmap_fnu05_src": str(matmap_dir / f"matmap_fasernu05_dz_{tag}.json"),
            "cool_bundle": cool_bundle,
            "cool_dir_src": str(cool_dir_src),
        }

    return {
        "winning_scheme": scheme,
        "apply_yets_sigma_mm": apply_yets_sigma_mm,
        "per_year": per_year,
        "gate_p1_source": str(gate_p1_json) if not override_scheme else f"override:{scheme}",
    }


def _resolve_cool_bundle_files(bundle_dir: Path) -> tuple[Path, Path, list[Path]]:
    """Find the single .db SQLite, PoolFileCatalog .xml, and all referenced .pool.root files in bundle_dir."""
    if not bundle_dir.is_dir():
        raise FileNotFoundError(f"Missing Stage 235 COOL align bundle directory: {bundle_dir}")
    dbs = sorted(bundle_dir.glob("*.db"))
    cats = sorted(bundle_dir.glob("*PoolFileCatalog*.xml")) or sorted(bundle_dir.glob("*.xml"))
    if len(dbs) != 1 or len(cats) != 1:
        raise RuntimeError(
            f"Expected exactly 1 .db and 1 catalog .xml in {bundle_dir}, got dbs={dbs}, cats={cats}"
        )
    db_p, cat_p = dbs[0], cats[0]
    tree = ET.parse(str(cat_p))
    root = tree.getroot()
    pools: list[Path] = []
    seen: set[str] = set()
    for pfn in root.iter("pfn"):
        raw_name = (pfn.attrib.get("name") or "").strip()
        if not raw_name:
            continue
        bn = posixpath.basename(
            raw_name.split("?", 1)[0].split(":", 1)[-1] if "://" not in raw_name else raw_name.split("?", 1)[0]
        )
        if bn and bn not in seen:
            seen.add(bn)
            pp = bundle_dir / bn
            if not (pp.is_file() and pp.stat().st_size > 0):
                raise FileNotFoundError(f"Missing COOL POOL file referenced by {cat_p}: {pp}")
            pools.append(pp)
    if not pools:
        raise RuntimeError(f"Zero POOL files referenced in COOL catalog {cat_p}")
    return db_p, cat_p, pools


# ---------------------------------------------------------------------------
# 3. Pure-Stock Worker Overlay Builder (EXCLUDES s233/lib/libFaserActsGeometryLib.so!)
# ---------------------------------------------------------------------------

S235_MAX_OVERLAY_TARZST_BYTES = max(int(MAX_OVERLAY_TARZST_BYTES), 250 * 1024 * 1024)


def _overlay_meta_path(tar_zst: Path) -> Path:
    return tar_zst.with_name(f"{tar_zst.name}.meta.json")


def _compute_overlay_source_fingerprints(
    scheme_cfg: dict[str, Any],
    *,
    ov_s233_run: Path,
) -> dict[str, Any]:
    def _fp(p: Path) -> dict[str, Any]:
        rp = os.path.realpath(str(p))
        st = os.stat(rp)
        return {"realpath": rp, "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}

    srcs: dict[str, Any] = {
        "winning_scheme": str(scheme_cfg["winning_scheme"]),
        "c92_geom_lib": _fp(Path(CALYPSO_92EDAF0D_INSTALL) / "lib" / "libFaserActsGeometryLib.so"),
        "s233_dump_lib": _fp(ov_s233_run / "lib" / "libS233RichIftDump.so"),
        "asetup": _fp(Path(ASETUP_FASER)),
        "geomdb": {},
        "matmaps": {},
        "align_db": {},
    }
    for ycfg in scheme_cfg["per_year"].values():
        gd_p = Path(ycfg["geomdb_src"])
        srcs["geomdb"][ycfg["geomdb_name"]] = _fp(gd_p)
        for mk_name, mk_src in (
            (ycfg["matmap_fnu04_name"], ycfg["matmap_fnu04_src"]),
            (ycfg["matmap_fnu05_name"], ycfg["matmap_fnu05_src"]),
        ):
            srcs["matmaps"][mk_name] = _fp(Path(mk_src))
        cb = str(ycfg["cool_bundle"])
        if cb not in srcs["align_db"]:
            db_p, cat_p, pools = _resolve_cool_bundle_files(Path(ycfg["cool_dir_src"]))
            srcs["align_db"][cb] = {f.name: _fp(f) for f in ([db_p, cat_p] + pools)}
    return srcs


def _verify_s235_p4_overlay_members(tar_zst: Path, scheme_cfg: dict[str, Any]) -> None:
    """Fail-closed verification: MUST exclude s233/*libFaserActsGeometryLib* & include stock c92 + align_db!"""
    if not (tar_zst.is_file() and tar_zst.stat().st_size > 0):
        raise FileNotFoundError(f"Missing or empty overlay tarball: {tar_zst}")
    if tar_zst.stat().st_size >= S235_MAX_OVERLAY_TARZST_BYTES:
        raise RuntimeError(
            f"Overlay tarball {tar_zst} exceeds {S235_MAX_OVERLAY_TARZST_BYTES // (1024 * 1024)} MiB ceiling"
        )
    res = subprocess.run(["tar", "--zstd", "-tf", str(tar_zst)], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to list overlay tarball {tar_zst}: {res.stderr.strip()}")
    members = {ln.lstrip("./") for ln in res.stdout.splitlines() if ln.strip()}

    # HARD INVARIANT: ANY libFaserActsGeometryLib* under s233/ MUST BE ABSENT!
    leaked_s233_geom = sorted(m for m in members if m.startswith("s233/") and "libFaserActsGeometryLib" in m)
    if leaked_s233_geom:
        raise RuntimeError(
            f"FAIL-CLOSED STOCK LIB VIOLATION: {leaked_s233_geom} leaked into "
            f"Stage 235 Pillar 4 overlay tarball {tar_zst}!"
        )
    req = [
        "asetup.faser",
        "c92/setup.sh",
        "c92/lib/libFaserActsGeometryLib.so",
        "c92/lib/libFaserActsGeometry.so",
        "c92/lib/libFaserActsKalmanFilter.so",
        "c92/XML/FaserAuthentication/dblookup.xml",
        "s233/setup.sh",
        "s233/lib/libS233RichIftDump.so",
        "s233/lib/libTrkAlgorithms.so",
        "s233/lib/S233WorkDir.components",
        "s233/lib/S233WorkDir.confdb2",
    ]
    seen_cb: set[str] = set()
    for ycfg in scheme_cfg["per_year"].values():
        req.append(f"geomdb/{ycfg['geomdb_name']}")
        req.append(f"matmaps/{ycfg['matmap_fnu04_name']}")
        req.append(f"matmaps/{ycfg['matmap_fnu05_name']}")
        cb = str(ycfg["cool_bundle"])
        if cb not in seen_cb:
            seen_cb.add(cb)
            db_p, cat_p, pools = _resolve_cool_bundle_files(Path(ycfg["cool_dir_src"]))
            for af in [db_p, cat_p] + pools:
                req.append(f"align_db/{cb}/{af.name}")
    missing = [m for m in sorted(set(req)) if m not in members]
    if missing:
        raise RuntimeError(f"FAIL-CLOSED OVERLAY VERIFICATION: {tar_zst} missing required members: {missing}")


def build_env_c_s235_p4_overlay_tarball(
    dst_path: Path,
    scheme_cfg: dict[str, Any],
    *,
    ov_s233_run: Path = DEFAULT_OV_S233_RUN,
) -> dict[str, Any]:
    """Build Stage 235 Pillar 4 Env C worker overlay tar.zst EXCLUDING s233/lib/libFaserActsGeometryLib.so!"""
    t0 = time.monotonic()
    c92_root = Path(CALYPSO_92EDAF0D_INSTALL)
    asetup_p = Path(ASETUP_FASER)
    for req_p in (c92_root, ov_s233_run, asetup_p):
        if not req_p.exists():
            raise FileNotFoundError(f"Missing required overlay source: {req_p}")

    strip_bin = shutil.which("strip") or "/usr/bin/strip"
    if not Path(strip_bin).is_file():
        raise FileNotFoundError(f"Missing strip binary: {strip_bin}")

    for req_s233 in (
        "lib/libS233RichIftDump.so",
        "lib/libTrkAlgorithms.so",
        "lib/S233WorkDir.components",
        "lib/S233WorkDir.confdb2",
    ):
        lp = ov_s233_run / req_s233
        if not (lp.is_file() and lp.stat().st_size > 0):
            raise FileNotFoundError(f"Missing compiled S233WorkDir artifact: {lp}")

    # Collect unique geomDBs, matmaps, and COOL bundles required by the Gate-P1 scheme
    geomdb_files: dict[str, Path] = {}
    matmap_files: dict[str, Path] = {}
    cool_bundles: dict[str, tuple[Path, Path, list[Path]]] = {}
    for ycfg in scheme_cfg["per_year"].values():
        gd = Path(ycfg["geomdb_src"])
        if not gd.is_file():
            raise FileNotFoundError(f"Missing Stage 235 geomDB SQLite: {gd}")
        geomdb_files[ycfg["geomdb_name"]] = gd
        for mk_name, mk_src in (
            (ycfg["matmap_fnu04_name"], ycfg["matmap_fnu04_src"]),
            (ycfg["matmap_fnu05_name"], ycfg["matmap_fnu05_src"]),
        ):
            mp = Path(mk_src)
            if not mp.is_file():
                raise FileNotFoundError(f"Missing Stage 235 rotated matmap JSON: {mp}")
            with mp.open("rb") as mfh:
                if mfh.read(2) == b"\x1f\x8b":
                    raise RuntimeError(f"Material map must be uncompressed JSON: {mp}")
            matmap_files[mk_name] = mp
        cb = str(ycfg["cool_bundle"])
        if cb not in cool_bundles:
            cool_bundles[cb] = _resolve_cool_bundle_files(Path(ycfg["cool_dir_src"]))

    dst_path = dst_path.expanduser().resolve()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = dst_path.with_name(f".tmp_{dst_path.stem}.{os.getpid()}.tar")
    tmp_zst = dst_path.with_name(f".tmp_{dst_path.name}.{os.getpid()}.s235.tmp")

    n_files = 0
    n_stripped_so = 0
    skip_dirs = {"objects-RelWithDebInfo", "objects-Release", "src", "include", "test", "tests", "__pycache__"}

    with tempfile.TemporaryDirectory(prefix=f"s235_p4_strip_{os.getpid()}_") as strip_tmpdir:
        strip_dir_p = Path(strip_tmpdir)

        def _add_tree(
            tar: tarfile.TarFile,
            src_root: Path,
            arc_prefix: str,
            *,
            exclude_basenames: frozenset[str] = frozenset(),
            skip_subdirs: frozenset[str] = frozenset(),
        ) -> None:
            nonlocal n_files, n_stripped_so
            tar.addfile(tar.gettarinfo(str(src_root), arcname=arc_prefix))
            for dirpath, dirnames, filenames in os.walk(str(src_root), followlinks=False):
                dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs and d not in skip_subdirs)
                rel_dir = os.path.relpath(dirpath, str(src_root))
                base_arc = arc_prefix if rel_dir == "." else f"{arc_prefix}/{rel_dir}"

                for dname in list(dirnames):
                    full_d = os.path.join(dirpath, dname)
                    arc_d = f"{base_arc}/{dname}"
                    if os.path.islink(full_d):
                        tgt = os.readlink(full_d)
                        if tgt.startswith("/") or "/eos/" in tgt:
                            raise RuntimeError(f"Forbidden absolute/EOS symlink in overlay: {full_d} -> {tgt}")
                        tar.addfile(tar.gettarinfo(full_d, arcname=arc_d))
                        dirnames.remove(dname)
                    else:
                        tar.addfile(tar.gettarinfo(full_d, arcname=arc_d))

                for fname in sorted(filenames):
                    if (
                        fname in exclude_basenames
                        or any(fname.startswith(ep) for ep in exclude_basenames)
                        or fname.endswith(".dbg")
                        or fname.endswith(".pyc")
                        or fname.endswith("_test.py")
                        or (fname.startswith("test_") and fname.endswith(".py"))
                    ):
                        continue
                    full_f = os.path.join(dirpath, fname)
                    arc_f = f"{base_arc}/{fname}"
                    if os.path.islink(full_f):
                        tgt = os.readlink(full_f)
                        if tgt.startswith("/") or "/eos/" in tgt:
                            raise RuntimeError(f"Forbidden absolute/EOS symlink in overlay: {full_f} -> {tgt}")
                        tar.addfile(tar.gettarinfo(full_f, arcname=arc_f))
                    elif fname.endswith(".so") or ".so." in fname:
                        tmp_so = strip_dir_p / f"lib_{n_stripped_so}_{fname}"
                        shutil.copy2(full_f, tmp_so)
                        os.chmod(tmp_so, 0o755)
                        sres = subprocess.run([strip_bin, "--strip-debug", str(tmp_so)], capture_output=True, text=True)
                        if sres.returncode != 0:
                            raise RuntimeError(f"strip --strip-debug failed on {full_f}: {sres.stderr.strip()}")
                        ti = tar.gettarinfo(full_f, arcname=arc_f)
                        ti.size = tmp_so.stat().st_size
                        with tmp_so.open("rb") as fh:
                            tar.addfile(ti, fileobj=fh)
                        tmp_so.unlink()
                        n_stripped_so += 1
                        n_files += 1
                    else:
                        ti = tar.gettarinfo(full_f, arcname=arc_f)
                        with open(full_f, "rb") as fh:
                            tar.addfile(ti, fileobj=fh)
                        n_files += 1

        def _add_dereferenced_headers(
            tar: tarfile.TarFile, inc_root: Path, arc_prefix: str, allowed_root: Path
        ) -> None:
            nonlocal n_files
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
                    raise RuntimeError(f"Escaping header symlink: {dirpath} -> {real_dir}")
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
                    real_f = os.path.realpath(os.path.join(dirpath, fname))
                    if not real_f.startswith(allowed_real + "/") or not os.path.isfile(real_f):
                        continue
                    ti = tar.gettarinfo(real_f, arcname=f"{base_arc}/{fname}")
                    ti.type = tarfile.REGTYPE
                    ti.linkname = ""
                    ti.mode = 0o644
                    ti.size = os.path.getsize(real_f)
                    with open(real_f, "rb") as fh:
                        tar.addfile(ti, fileobj=fh)
                    n_files += 1

        try:
            with tarfile.open(tmp_tar, "w") as tar:
                _add_tree(tar, c92_root, "c92")
                _add_dereferenced_headers(tar, c92_root / "include", "c92/include", c92_root)
                # CRITICAL: EXCLUDE libFaserActsGeometryLib.so from s233/ so stock c92 lib is 100% active!
                _add_tree(
                    tar,
                    ov_s233_run,
                    "s233",
                    exclude_basenames=frozenset({"libFaserActsGeometryLib.so"}),
                    skip_subdirs=frozenset({"data"}),
                )
                for gd_name, gd_p in sorted(geomdb_files.items()):
                    tar.add(str(gd_p), arcname=f"geomdb/{gd_name}", recursive=False)
                    n_files += 1
                for mm_name, mm_p in sorted(matmap_files.items()):
                    tar.add(str(mm_p), arcname=f"matmaps/{mm_name}", recursive=False)
                    n_files += 1
                for cb_name, (db_p, cat_p, pools) in sorted(cool_bundles.items()):
                    for af in [db_p, cat_p] + pools:
                        tar.add(str(af), arcname=f"align_db/{cb_name}/{af.name}", recursive=False)
                        n_files += 1
                tar.add(str(asetup_p), arcname="asetup.faser", recursive=False)
                n_files += 1

            res = subprocess.run(
                ["zstd", "-T1", "-3", "-q", "-f", str(tmp_tar), "-o", str(tmp_zst)],
                capture_output=True, text=True,
            )
            if res.returncode != 0:
                raise RuntimeError(f"zstd compression failed: {res.stderr.strip()}")
            _verify_s235_p4_overlay_members(tmp_zst, scheme_cfg)
            os.replace(tmp_zst, dst_path)
            _write_json_atomic(
                _overlay_meta_path(dst_path),
                {
                    "schema_version": SCHEMA_VERSION,
                    "winning_scheme": scheme_cfg["winning_scheme"],
                    "fingerprints": _compute_overlay_source_fingerprints(scheme_cfg, ov_s233_run=ov_s233_run),
                },
            )
        finally:
            if tmp_tar.exists():
                tmp_tar.unlink()
            if tmp_zst.exists():
                tmp_zst.unlink()

    return {
        "status": "built",
        "path": str(dst_path),
        "winning_scheme": scheme_cfg["winning_scheme"],
        "excluded_s233_geom_lib": True,
        "size_mb": round(dst_path.stat().st_size / 1048576.0, 3),
        "n_files": n_files,
        "n_stripped_so": n_stripped_so,
        "wall_s": round(time.monotonic() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 4. Pillar 4 Data-Only Job Plan Builders (3 Data Vaults ONLY; ZERO MC!)
# ---------------------------------------------------------------------------

def build_p4_data_xaod_jobs(
    dataset_split: str,
    s231_vault_dir: Path,
    scheme_cfg: dict[str, Any],
    *,
    events_per_job: int = 500,
    max_xaods_per_job: int = 200,
) -> list[dict[str, Any]]:
    if dataset_split not in ("data2224", "data2526"):
        print(f"[FATAL BLINDING LOCK] build_p4_data_xaod_jobs forbids split={dataset_split!r}", file=sys.stderr)
        sys.exit(2)

    vault_name = "s231_data_2224.root" if dataset_split == "data2224" else "s231_data_2526_cr.root"
    loc_tsv = s231_vault_dir / f"s231_locator_wave1c_loc_{dataset_split}_targets.tsv"
    if not loc_tsv.is_file():
        raise FileNotFoundError(f"Missing frozen Stage 231 locator TSV: {loc_tsv}")

    active_by_run = extract_active_superset_from_s231_vault(
        s231_vault_dir / vault_name, is_mc=False, dataset_split=dataset_split
    )
    manifest_runs = json.loads(MANIFEST_RUN3_JSON.read_text(encoding="utf-8"))["runs"]

    by_phys: dict[tuple[int, str], dict[int, dict[str, Any]]] = {}
    with open(loc_tsv, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            r = int(row["run"])
            if dataset_split == "data2224" and (r <= 0 or r > UNBLINDED_MAX_RUN or r == EXCLUDED_RUN_8248):
                print(f"[FATAL BLINDING LOCK] Out-of-split run={r} in {loc_tsv}!", file=sys.stderr)
                sys.exit(2)
            if dataset_split == "data2526":
                if r <= UNBLINDED_MAX_RUN or int(row.get("stream_tag", 2)) == 1:
                    print(f"[FATAL BLINDING LOCK] Forbidden row run={r} in {loc_tsv}!", file=sys.stderr)
                    sys.exit(2)
            ev_id = int(row["event_id"])
            rmap = active_by_run.get(r)
            if not rmap or ev_id not in rmap:
                continue
            by_phys.setdefault((r, str(row["file_path"]).strip()), {})[ev_id] = rmap[ev_id]

    rec_cache: dict[str, dict[int, str]] = {}
    jobs: list[dict[str, Any]] = []
    vgroup = "s235_data_2224_rich" if dataset_split == "data2224" else "s235_data_2526_cr_rich"
    input_mode = "data_xaod_2224" if dataset_split == "data2224" else "data_xaod_2526_cr"
    dsid = 6200 if dataset_split == "data2224" else 6500

    cur_run = -1
    cur_xaods: set[str] = set()
    cur_meta: dict[int, dict[str, Any]] = {}
    cur_partial = False

    def _flush() -> None:
        if not cur_xaods or not cur_meta:
            return
        geom, cond = _geom_cond_for_data_run(cur_run)
        yr = infer_data_year_from_run(cur_run)
        ycfg = scheme_cfg["per_year"][yr]
        mat_name = ycfg["matmap_fnu05_name"] if geom == "TI12Data05" else ycfg["matmap_fnu04_name"]
        fseq = len(jobs)
        jrec: dict[str, Any] = {
            "job_id": f"s235_{dataset_split}_r{cur_run}_j{fseq:04d}",
            "input_mode": input_mode,
            "vault_group": vgroup,
            "is_mc": False,
            "run": cur_run,
            "year": yr,
            "winning_scheme": scheme_cfg["winning_scheme"],
            "expected_dz_geo_mm": float(ycfg["dz_geo_mm"]),
            "expected_dz_cool_mm": float(ycfg["dz_cool_mm"]),
            "geomdb_name": str(ycfg["geomdb_name"]),
            "matmap_name": mat_name,
            "cool_bundle": str(ycfg["cool_bundle"]),
            "ift_env_margin_mm": 7.0,
            "geom": geom,
            "cond": cond,
            "dataset_id": dsid,
            "file_seq": fseq,
            "sample_kind": SAMPLE_KIND_DATA,
            "stream_tag": 2,
            "inputs": [to_xrootd_url(p) for p in sorted(cur_xaods)],
            "target_event_ids": sorted(cur_meta.keys()),
            "target_meta": {str(k): v for k, v in sorted(cur_meta.items())},
            "nevents": -1,
            "skip": 0,
            "allow_partial_slice": cur_partial,
        }
        assert_job_matches_split(jrec, dataset_split)
        jobs.append(jrec)

    for (r, src_fp), ev_map in sorted(by_phys.items()):
        skipped_bad: list[str] = []
        xaods, status = resolve_phys_to_xaods(
            r, src_fp, manifest_runs, rec_dir_cache=rec_cache, skipped_corrupt_out=skipped_bad
        )
        if status != "ok" or not xaods:
            continue
        xset = set(xaods)
        if cur_xaods and (
            r != cur_run
            or len(cur_meta) + len(ev_map) > events_per_job
            or len(cur_xaods | xset) > max_xaods_per_job
        ):
            _flush()
            cur_xaods, cur_meta, cur_partial = set(), {}, False
        cur_run = r
        cur_xaods.update(xset)
        if skipped_bad:
            cur_partial = True
        cur_meta.update(ev_map)
    _flush()
    return jobs


def build_p4_data_raw25_jobs(
    s231_vault_dir: Path,
    scheme_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    active_by_run = extract_active_superset_from_s231_vault(
        s231_vault_dir / "s231_data_raw25_cr.root", is_mc=False, dataset_split="data2526"
    )
    ycfg = scheme_cfg["per_year"][2025]
    jobs: list[dict[str, Any]] = []
    for fseq, rnum in enumerate(sorted(active_by_run.keys())):
        if rnum < RAW25_MIN_WAVE_RANGE_RUN:
            continue
        rstr = f"{rnum:06d}"
        rfiles = sorted(glob.glob(f"/eos/experiment/faser/raw/2025/{rstr}/Faser-Physics-{rstr}-*.raw"))
        if not rfiles:
            continue
        fp = rfiles[len(rfiles) // 2]
        ev_map = active_by_run[rnum]
        jrec: dict[str, Any] = {
            "job_id": f"s235_raw25_{rnum}_j{fseq:03d}",
            "input_mode": "data_raw25_cr",
            "vault_group": "s235_data_raw25_cr_rich",
            "is_mc": False,
            "run": rnum,
            "year": 2025,
            "winning_scheme": scheme_cfg["winning_scheme"],
            "expected_dz_geo_mm": float(ycfg["dz_geo_mm"]),
            "expected_dz_cool_mm": float(ycfg["dz_cool_mm"]),
            "geomdb_name": str(ycfg["geomdb_name"]),
            "matmap_name": str(ycfg["matmap_fnu05_name"]),
            "cool_bundle": str(ycfg["cool_bundle"]),
            "ift_env_margin_mm": 7.0,
            "geom": "TI12Data05",
            "cond": "OFLCOND-FASER-06",
            "dataset_id": 6513,
            "file_seq": fseq,
            "sample_kind": SAMPLE_KIND_DATA,
            "stream_tag": 3,
            "inputs": [to_xrootd_url(fp)],
            "target_event_ids": sorted(ev_map.keys()),
            "target_meta": {str(k): v for k, v in sorted(ev_map.items())},
            "nevents": -1,
            "skip": 0,
            "allow_partial_slice": False,
        }
        assert_job_matches_split(jrec, "data2526")
        jobs.append(jrec)
    return jobs


# ---------------------------------------------------------------------------
# 5. Worker Script Renderer, Bundle Builder & Striped Submission
# ---------------------------------------------------------------------------

def render_p4_worker_script(
    eos_tmp_dir: Path,
    dataset_split: str,
    overlay_url: str,
    *,
    bundle_name: str = "bundle.tar.gz",
) -> str:
    eos_url = to_xrootd_url(str(eos_tmp_dir)).rstrip("/")
    return f"""#!/usr/bin/env bash
set -euo pipefail
JOB_ID="$1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1 ROOT_MAX_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CCACHE_DISABLE=1
export XrdSecPROTOCOL=krb5,unix XRD_PARALLELEVTLOOP=1 XRD_SUBSTREAMSPERCHANNEL=1 XRD_STREAMTIMEOUT=600
unset XRD_READAHEAD S233_ACTS_IFT_ZSHIFT_MM S233_ALLOW_REMAP_SKIP_PASSIVE

SCRATCH=$(mktemp -d "${{_CONDOR_SCRATCH_DIR:-/tmp}}/s235p4_${{JOB_ID}}.XXXXXX")
ORIG_PWD="$(pwd)"
trap 'cd / 2>/dev/null || true; rm -rf "$SCRATCH"' EXIT
tar -xzf "{bundle_name}" -C "$SCRATCH"
if [[ -f "$ORIG_PWD/${{JOB_ID}}.json.gz" ]]; then
    cp -f "$ORIG_PWD/${{JOB_ID}}.json.gz" "$SCRATCH/target_meta.json.gz"
fi
cd "$SCRATCH"

python3 - "$SCRATCH/jobs_manifest.json" "$JOB_ID" "$SCRATCH/job.json" "$SCRATCH/job.env" <<'PY'
import json, re, shlex, sys
from pathlib import Path
jobs = {{x["job_id"]: x for x in json.loads(Path(sys.argv[1]).read_text())}}
j = jobs[sys.argv[2]]
split = {dataset_split!r}
is_mc = bool(j.get("is_mc", False))
assert not is_mc, "Pillar 4 retrack worker ONLY processes real Data vaults!"
runs_chk = {{int(j["run"])}}
for p in j.get("inputs", []) or []:
    m = re.search(r"Faser-Physics-(\\d{{6}})-", str(p))
    if m:
        runs_chk.add(int(m.group(1)))
if split == "data2224":
    assert all((1 <= r <= {UNBLINDED_MAX_RUN} and r != {EXCLUDED_RUN_8248}) for r in runs_chk), f"BLINDING: {{runs_chk}}"
elif split == "data2526":
    assert all(r > {UNBLINDED_MAX_RUN} for r in runs_chk), f"BLINDING: {{runs_chk}}"
    assert int(j.get("stream_tag", -1)) in (2, 3), f"BLINDING: stream_tag={{j.get('stream_tag')!r}}"
else:
    raise AssertionError(f"Unsupported Pillar 4 split={{split!r}}")

Path(sys.argv[3]).write_text(json.dumps(j, allow_nan=False) + "\\n")
if j.get("target_event_ids"):
    te_payload = {{
        "blinding_guard_version": {GUARD_VERSION!r},
        "data_2526_sr_rows": 0,
        "allowed_stream_tags": [2, 3] if split == "data2526" else [1, 2, 3],
        "event_ids": j["target_event_ids"],
    }}
    Path("target_events.json").write_text(json.dumps(te_payload, allow_nan=False) + "\\n")
lines = [
    f"INPUT_MODE={{shlex.quote(str(j['input_mode']))}}",
    f"GEOM={{shlex.quote(str(j['geom']))}}",
    f"COND={{shlex.quote(str(j.get('cond', '')))}}",
    f"GEOMDB_NAME={{shlex.quote(str(j['geomdb_name']))}}",
    f"MATMAP_NAME={{shlex.quote(str(j['matmap_name']))}}",
    f"COOL_BUNDLE={{shlex.quote(str(j['cool_bundle']))}}",
    f"DZ_GEO_MM={{float(j['expected_dz_geo_mm']):.6f}}",
    f"DZ_COOL_MM={{float(j['expected_dz_cool_mm']):.6f}}",
    f"IFT_ENV_MM={{float(j.get('ift_env_margin_mm', 7.0)):.3f}}",
    f"ALLOW_PARTIAL_SLICE={{1 if j.get('allow_partial_slice', False) else 0}}",
    f"RUN={{int(j['run'])}}",
    f"DATASET_ID={{int(j['dataset_id'])}}",
    f"FILE_SEQ={{int(j['file_seq'])}}",
    f"SAMPLE_KIND={{int(j['sample_kind'])}}",
    f"STREAM_TAG={{int(j['stream_tag'])}}",
    f"NEVENTS={{int(j.get('nevents', -1))}}",
    f"SKIP={{int(j.get('skip', 0))}}",
]
Path(sys.argv[4]).write_text("\\n".join(lines) + "\\n")
PY
source "$SCRATCH/job.env"
T0=$(python3 -c 'import time; print(f"{{time.monotonic():.6f}}")')

WORK_DIR="$SCRATCH/work"; ENV_DIR="$SCRATCH/env"; mkdir -p "$WORK_DIR/tmp" "$ENV_DIR"

# Stage 1: ExplicitROOT indexing for xAOD modes (data_xaod_2224 & data_xaod_2526_cr)
USE_EXPLICIT_COLL=0
FIRST_MATCHED_URL=""
if [[ "$INPUT_MODE" == data_xaod_* && -f "$SCRATCH/target_events.json" && -x "$SCRATCH/s231_xaod_target_indexer" ]]; then
    rm -f "$WORK_DIR"/PoolFileCatalog.xml* "$WORK_DIR/s235_targets_coll.root" "$WORK_DIR/indexer_summary.json"
    python3 -c 'import json; j=json.load(open("job.json")); open("work/inputs.list","w").write("\\n".join(j["inputs"])+"\\n")'
    (
        set -euo pipefail
        {ENV_UNSET_BLOCK}
        set --; set +eu; source "{LCG_CPU_VIEW_SETUP}"; set -eu
        IDX_ARGS=(
            --expected-run "$RUN"
            --inputs-list "$WORK_DIR/inputs.list"
            --target-events-json "$SCRATCH/target_events.json"
            --out-collection "$WORK_DIR/s235_targets_coll.root"
            --out-catalog "$WORK_DIR/PoolFileCatalog.xml"
            --out-enriched-json "$SCRATCH/target_events_indexed_raw.json"
            --out-summary-json "$WORK_DIR/indexer_summary.json"
        )
        [[ "$ALLOW_PARTIAL_SLICE" == "1" ]] && IDX_ARGS+=(--partial-slice)
        if ! "$SCRATCH/s231_xaod_target_indexer" "${{IDX_ARGS[@]}}" > "$WORK_DIR/indexer.log" 2>&1; then
            echo "ERROR: s231_xaod_target_indexer failed; tail of indexer.log:" >&2
            tail -n 60 "$WORK_DIR/indexer.log" >&2 || true
            exit 33
        fi
    )
    python3 - "$WORK_DIR/indexer_summary.json" "$SCRATCH/target_events_indexed_raw.json" "$SCRATCH/target_events.json" "$SCRATCH/target_events_indexed.json" "$SCRATCH/idx.env" <<'PY'
import json, shlex, sys
from pathlib import Path
s = json.loads(Path(sys.argv[1]).read_text())
orig_te = json.loads(Path(sys.argv[3]).read_text())
raw_ix = json.loads(Path(sys.argv[2]).read_text()) if Path(sys.argv[2]).is_file() else []
ev_ids = [int(x["event_id"]) if isinstance(x, dict) else int(x) for x in (raw_ix.get("event_ids", []) if isinstance(raw_ix, dict) else raw_ix)]
enriched = {{
    "blinding_guard_version": orig_te["blinding_guard_version"],
    "data_2526_sr_rows": int(orig_te["data_2526_sr_rows"]),
    "allowed_stream_tags": list(orig_te["allowed_stream_tags"]),
    "event_ids": ev_ids,
}}
Path(sys.argv[4]).write_text(json.dumps(enriched, allow_nan=False) + "\\n")
Path(sys.argv[5]).write_text(
    f"N_MATCHED={{int(s.get('n_targets_matched', 0))}}\\n"
    f"FIRST_MATCHED_URL={{shlex.quote(str(s.get('first_matched_url', ''))) }}\\n"
)
PY
    source "$SCRATCH/idx.env"
    if [[ "$N_MATCHED" -eq 0 ]]; then
        (
            set -euo pipefail
            {ENV_UNSET_BLOCK}
            set --; set +eu; source "{LCG_CPU_VIEW_SETUP}"; set -eu
            OUT_ROOT="$SCRATCH/shard_${{JOB_ID}}.root"
            OUT_JSON="$SCRATCH/${{JOB_ID}}_audit.json"
            python3 "$SCRATCH/s233_worker_compact_microvault.py" \
                --job-id "$JOB_ID" --dataset-split "{dataset_split}" --write-empty-shard \
                --out-root "$OUT_ROOT" --out-json "$OUT_JSON" \
                --run "$RUN" --geom "$GEOM" --dataset-id "$DATASET_ID" \
                --file-seq "$FILE_SEQ" --sample-kind "$SAMPLE_KIND" --stream-tag "$STREAM_TAG"
            python3 - "$OUT_JSON" <<'PY'
import json, sys
a = json.load(open(sys.argv[1]))
assert a.get("status") == "ok", a
assert int(a.get("blinding_leaked_data_2526", -1)) == 0, a
assert int(a.get("data_2526_sr_rows", -1)) == 0, a
assert a.get("zero_xaods_on_eos") is True, a
assert a.get("noredq_schema_verified") is True, a
PY
            xrdcp --retry 3 --silent --force --posc "$OUT_ROOT" "{eos_url}/shards/shard_${{JOB_ID}}.root"
            xrdcp --retry 3 --silent --force --posc "$OUT_JSON" "{eos_url}/audits/${{JOB_ID}}_audit.json"
        )
        exit 0
    fi
    [[ -n "$FIRST_MATCHED_URL" && -s "$WORK_DIR/s235_targets_coll.root" && -s "$WORK_DIR/PoolFileCatalog.xml" ]] || {{ echo "ERROR: ExplicitROOT build failed" >&2; exit 34; }}
    USE_EXPLICIT_COLL=1
fi

# Stage 2: Unpack pure-stock overlay & rewrite COOL align catalog PFNs!
xrdcp --retry 5 --silent --force "{overlay_url}" "$SCRATCH/env_c_s235_p4_overlay_runtime.tar.zst"
[[ -s "$SCRATCH/env_c_s235_p4_overlay_runtime.tar.zst" ]] || {{ echo "ERROR: overlay stage-in failed" >&2; exit 14; }}
mkdir -p "$SCRATCH/overlay"
tar --zstd -xf "$SCRATCH/env_c_s235_p4_overlay_runtime.tar.zst" -C "$SCRATCH/overlay"
rm -f "$SCRATCH/env_c_s235_p4_overlay_runtime.tar.zst"

OV_ASETUP="$SCRATCH/overlay/asetup.faser"
OV_C92="$SCRATCH/overlay/c92"
OV_S233="$SCRATCH/overlay/s233"
GEOMDB_PATH="$SCRATCH/overlay/geomdb/$GEOMDB_NAME"
MATMAP_PATH="$SCRATCH/overlay/matmaps/$MATMAP_NAME"
ALIGN_DIR="$SCRATCH/overlay/align_db/$COOL_BUNDLE"
ALIGN_SQLITE=$(ls "$ALIGN_DIR"/*.db | head -n 1)
ALIGN_CATALOG=$(ls "$ALIGN_DIR"/*.xml | head -n 1)

python3 - "$ALIGN_CATALOG" "$ALIGN_DIR" <<'PY'
import os, re, sys
from pathlib import Path
cat_p, adir = Path(sys.argv[1]), sys.argv[2].rstrip("/")
txt = cat_p.read_text(encoding="utf-8")
rewritten = []
def _r(m):
    bn = os.path.basename(m.group(2).split(":", 1)[-1] if "://" not in m.group(2) else m.group(2))
    npfn = f"{{adir}}/{{bn}}"
    rewritten.append(npfn)
    return f"{{m.group(1)}}{{npfn}}{{m.group(3)}}"
new_txt, n_rep = re.subn(r'(<pfn\\b[^>]*\\bname=")([^"]+)(")', _r, txt)
assert n_rep > 0 and "/eos/" not in new_txt
missing = [p for p in rewritten if not Path(p).is_file()]
assert not missing, f"Missing rewritten COOL POOL files: {{missing}}"
cat_p.write_text(new_txt, encoding="utf-8")
PY

# Stage 3: Pristine Env C Athena Re-Tracking on 100% Pure Stock c92/lib/libFaserActsGeometryLib.so!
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
        unset S233WorkDir_SET_UP S233WorkDir_EXTONLY_SET_UP S233WorkDir_RELONLY_SET_UP || true
        source "$OV_S233/setup.sh" >> "$WORK_DIR/env.log" 2>&1 || ENV_RC=$?
    fi
    set -eu
    if [[ $ENV_RC -ne 0 ]]; then tail -n 40 "$WORK_DIR/env.log" >&2 || true; exit "$ENV_RC"; fi

    export CORAL_DBLOOKUP_PATH="$OV_C92/XML/FaserAuthentication:${{CORAL_DBLOOKUP_PATH:-}}"
    unset S233_ACTS_IFT_ZSHIFT_MM S233_ALLOW_REMAP_SKIP_PASSIVE || true

    # Fail-closed check: stock c92/lib/libFaserActsGeometryLib.so ONLY (NEVER s233/lib/)!
    python3 - "$OV_C92" "$OV_S233" <<'PY'
import os, sys
from pathlib import Path
c92_lib = os.path.realpath(str(Path(sys.argv[1]) / "lib")).rstrip("/")
s233_lib = os.path.realpath(str(Path(sys.argv[2]) / "lib")).rstrip("/")
assert not (Path(s233_lib) / "libFaserActsGeometryLib.so").exists(), "s233 libFaserActsGeometryLib.so MUST NOT exist!"
ldp = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p]
for lib, root in (
    ("libFaserActsGeometryLib.so", c92_lib),
    ("libFaserActsGeometry.so", c92_lib),
    ("libFaserActsKalmanFilter.so", c92_lib),
    ("libTrkAlgorithms.so", s233_lib),
    ("libS233RichIftDump.so", s233_lib),
):
    first = next((os.path.realpath(str(Path(d) / lib)) for d in ldp if (Path(d) / lib).is_file()), "")
    assert first.startswith(root + "/"), f"Precedence FAILED for {{lib}}: {{first!r}} expected under {{root}}"
PY

    cd "$WORK_DIR"
    if [[ "$USE_EXPLICIT_COLL" == "1" ]]; then
        RECO_INPUTS=("$FIRST_MATCHED_URL")
    else
        rm -f "$WORK_DIR"/PoolFileCatalog.xml*
        mapfile -t RECO_INPUTS < <(python3 -c 'import json, sys; [print(x) for x in json.load(open(sys.argv[1]))["inputs"]]' "$SCRATCH/job.json")
    fi

    RETRACK_ARGS=(
        --input-mode "$INPUT_MODE"
        --geom "$GEOM"
        --geom-sqlite "$GEOMDB_PATH"
        --expected-dz-geo-mm "$DZ_GEO_MM"
        --expected-dz-cool-mm "$DZ_COOL_MM"
        --material-map "$MATMAP_PATH"
        --ift-env-margin-mm "$IFT_ENV_MM"
        --align-sqlite "$ALIGN_SQLITE"
        --align-catalog "$ALIGN_CATALOG"
        --skip "$SKIP"
        --nevents "$NEVENTS"
        --out-rich-root "$SCRATCH/s235_rich_ift_raw.root"
        --audit-json "$SCRATCH/retrack_audit.json"
        --inputs "${{RECO_INPUTS[@]}}"
    )
    [[ -n "$COND" ]] && RETRACK_ARGS+=(--cond "$COND")
    if [[ "$USE_EXPLICIT_COLL" == "1" ]]; then
        RETRACK_ARGS+=(--explicit-collection "$WORK_DIR/s235_targets_coll.root" --target-events-json "$SCRATCH/target_events_indexed.json")
    elif [[ -f "$SCRATCH/target_events.json" ]]; then
        RETRACK_ARGS+=(--target-events-json "$SCRATCH/target_events.json")
    fi

    python3 "$SCRATCH/s235_retrack_rich_ift.py" "${{RETRACK_ARGS[@]}}" > "$WORK_DIR/reco.log" 2>&1 || {{ tail -n 60 "$WORK_DIR/reco.log" >&2; exit 18; }}

    # Fail-closed stock-92edaf0d log assertions
    grep -Fq "GeometryRotation is: true" "$WORK_DIR/reco.log" || {{ echo "ERROR: missing GeometryRotation is: true" >&2; exit 21; }}
    grep -Fq "Post-build material audit PASSED" "$WORK_DIR/reco.log" || {{ echo "ERROR: missing Post-build material audit PASSED" >&2; exit 22; }}
    grep -Eq "S233RichIftDumpAlg.*finalize" "$WORK_DIR/reco.log" || {{ echo "ERROR: S233RichIftDumpAlg finalize missing" >&2; exit 25; }}
    grep -Fq "Reading folder /Tracker/Align from sqlite" "$WORK_DIR/reco.log" || {{ echo "ERROR: /Tracker/Align NOT loaded from sqlite" >&2; exit 26; }}
    if grep -Fq "S233_ACTS_IFT_ZSHIFT_MM=" "$WORK_DIR/reco.log"; then
        echo "ERROR: Unexpected S233_ACTS_IFT_ZSHIFT_MM fired in pure-stock Stage 235 job!" >&2; exit 29
    fi
    if find "$WORK_DIR" -maxdepth 2 -name "*xAOD*.root" | grep -q .; then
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

# Stage 4: Pristine Env A Compaction + NoRedQBlindingGuard-v3.2 (7-View) RAM Firewall
(
    set -euo pipefail
    {ENV_UNSET_BLOCK}
    set --; set +eu; source "{LCG_CPU_VIEW_SETUP}"; set -eu
    if [[ "${{LD_LIBRARY_PATH:-}}" == *"Athena/24.0"* || "${{LD_LIBRARY_PATH:-}}" == *"92edaf0d"* || "${{LD_LIBRARY_PATH:-}}" == *"S233WorkDir"* ]]; then
        echo "FATAL: Env C leak into Stage 4 Env A LD_LIBRARY_PATH=${{LD_LIBRARY_PATH:-}}" >&2
        exit 41
    fi
    OUT_ROOT="$SCRATCH/shard_${{JOB_ID}}.root"
    OUT_JSON="$SCRATCH/${{JOB_ID}}_audit.json"
    COMP_ARGS=(
        --job-id "$JOB_ID"
        --dataset-split "{dataset_split}"
        --in-rich-raw "$SCRATCH/s235_rich_ift_raw.root"
        --out-root "$OUT_ROOT"
        --out-json "$OUT_JSON"
        --run "$RUN" --geom "$GEOM"
        --dataset-id "$DATASET_ID" --file-seq "$FILE_SEQ"
        --sample-kind "$SAMPLE_KIND" --stream-tag "$STREAM_TAG"
        --wall-s "$WALL_C" --cpu-s "$CPU_C"
    )
    if [[ -f "$SCRATCH/target_meta.json.gz" ]]; then
        COMP_ARGS+=(--target-meta-json "$SCRATCH/target_meta.json.gz")
    fi
    [[ -d "$SCRATCH/timing_calib" ]] && COMP_ARGS+=(--calib-dir "$SCRATCH/timing_calib")

    python3 "$SCRATCH/s233_worker_compact_microvault.py" "${{COMP_ARGS[@]}}"
    rm -f "$SCRATCH/s235_rich_ift_raw.root"

    python3 - "$OUT_JSON" <<'PY'
import json, sys
a = json.loads(open(sys.argv[1]).read())
assert (
    a.get("status") == "ok"
    and int(a.get("blinding_leaked_data_2526", -1)) == 0
    and int(a.get("data_2526_sr_rows", -1)) == 0
    and a.get("zero_xaods_on_eos") is True
    and a.get("noredq_schema_verified") is True
), f"Worker audit failed: {{a}}"
PY
    xrdcp --retry 3 --silent --force --posc "$OUT_ROOT" "{eos_url}/shards/shard_${{JOB_ID}}.root"
    xrdcp --retry 3 --silent --force --posc "$OUT_JSON" "{eos_url}/audits/${{JOB_ID}}_audit.json"
)
"""


def write_p4_wave_bundle(stage_dir: Path, jobs: list[dict[str, Any]], *, include_indexer: bool) -> tuple[Path, bool]:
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
                        json.dump({"run": int(jc["run"]), "events": tmeta}, gz_fh, separators=(",", ":"))
                    os.replace(tmp_gz, m_persist)
                finally:
                    if tmp_gz.exists():
                        tmp_gz.unlink()
            elif jc.get("target_event_ids"):
                if not m_persist.is_file():
                    raise FileNotFoundError(f"Missing persisted per-job metadata {m_persist} for {jid}")
                has_meta = True
            slim_jobs.append(jc)

        m_txt = json.dumps(slim_jobs, separators=(",", ":"), allow_nan=False) + "\n"
        (bsrc / "jobs_manifest.json").write_text(m_txt, encoding="utf-8")
        _write_atomic(stage_dir / "jobs_manifest.json", m_txt)

        members = ["jobs_manifest.json"]
        for fn in ("s235_retrack_rich_ift.py", "s233_worker_compact_microvault.py", "s231_worker_compact_shard.py"):
            src = SCRIPTS_DIR / fn
            if not src.is_file():
                raise FileNotFoundError(f"Missing required worker script: {src}")
            shutil.copy2(src, bsrc / fn)
            members.append(fn)

        tcal_dst = bsrc / "timing_calib"
        tcal_dst.mkdir(parents=True, exist_ok=True)
        for fn in ("ref_offsets_run3.json", "tof_maps_run3.json"):
            src = TIMING_CALIB_DIR / fn
            if not src.is_file():
                raise FileNotFoundError(f"Missing timing calib JSON: {src}")
            shutil.copy2(src, tcal_dst / fn)
        members.append("timing_calib")

        if include_indexer:
            idx_bin = DEFAULT_BUILD_S231_CPP_DIR / "s231_xaod_target_indexer"
            if not (idx_bin.is_file() and os.access(idx_bin, os.X_OK)):
                raise FileNotFoundError(f"Missing executable ExplicitROOT indexer: {idx_bin}")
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


def submit_p4_wave(
    stage_dir: Path,
    eos_tmp_dir: Path,
    wave: str,
    dataset_split: str,
    jobs: list[dict[str, Any]],
    scheme_cfg: dict[str, Any],
    *,
    schedds: list[str],
    dry_run: bool,
    overlay_tarzst: Path = DEFAULT_OVERLAY_TARZST,
    ov_s233_run: Path = DEFAULT_OV_S233_RUN,
    submit_job_ids: set[str] | None = None,
    job_flavour: str = "longlunch",
) -> dict[str, Any]:
    if not jobs:
        raise RuntimeError(f"Zero jobs constructed for wave={wave}, split={dataset_split}")
    seen_ds_seq: set[tuple[int, int]] = set()
    for j in jobs:
        assert_job_matches_split(j, dataset_split)
        ds_seq = (int(j["dataset_id"]), int(j["file_seq"]))
        if ds_seq in seen_ds_seq:
            raise RuntimeError(
                f"FAIL-CLOSED JOB-ID COLLISION: duplicate (dataset_id, file_seq)={ds_seq} in {wave}/{dataset_split}!"
            )
        seen_ds_seq.add(ds_seq)

    active_jobs = [j for j in jobs if (submit_job_ids is None or j["job_id"] in submit_job_ids)]
    if not active_jobs:
        return {"wave": wave, "dataset_split": dataset_split, "n_jobs": 0, "status": "nothing_to_submit"}

    ov_dst = eos_tmp_dir / "overlay" / "env_c_s235_p4_overlay_runtime.tar.zst"
    if not dry_run:
        overlay_resolved = overlay_tarzst.expanduser().resolve()
        meta_p = _overlay_meta_path(overlay_resolved)
        cur_fps = _compute_overlay_source_fingerprints(scheme_cfg, ov_s233_run=ov_s233_run)
        need_rebuild = not (overlay_resolved.is_file() and overlay_resolved.stat().st_size > 0 and meta_p.is_file())
        if not need_rebuild:
            try:
                old_meta = json.loads(meta_p.read_text(encoding="utf-8"))
                if (
                    old_meta.get("winning_scheme") != scheme_cfg["winning_scheme"]
                    or old_meta.get("fingerprints") != cur_fps
                ):
                    need_rebuild = True
            except Exception:
                need_rebuild = True
        if need_rebuild:
            build_env_c_s235_p4_overlay_tarball(overlay_resolved, scheme_cfg, ov_s233_run=ov_s233_run)
        _verify_s235_p4_overlay_members(overlay_resolved, scheme_cfg)
        _copy_atomic(overlay_resolved, ov_dst)
    overlay_url = to_xrootd_url(str(ov_dst))

    (stage_dir / "logs").mkdir(parents=True, exist_ok=True)
    (eos_tmp_dir / "shards").mkdir(parents=True, exist_ok=True)
    (eos_tmp_dir / "audits").mkdir(parents=True, exist_ok=True)

    need_indexer = any(str(j.get("input_mode", "")).startswith("data_xaod_") for j in jobs)
    bpath, has_meta = write_p4_wave_bundle(stage_dir, jobs, include_indexer=need_indexer)
    runner = stage_dir / "run_s235_p4_worker.sh"
    _write_atomic(
        runner,
        render_p4_worker_script(eos_tmp_dir, dataset_split, overlay_url),
        mode=0o755,
    )
    transfer_inputs = f"{bpath}, {stage_dir}/meta/$(JOB_ID).json.gz" if has_meta else str(bpath)

    buckets: dict[str, list[dict[str, Any]]] = {s: [] for s in schedds}
    for idx, j in enumerate(active_jobs):
        buckets[schedds[idx % len(schedds)]].append(j)

    info: dict[str, Any] = {
        "wave": wave,
        "dataset_split": dataset_split,
        "winning_scheme": scheme_cfg["winning_scheme"],
        "n_jobs_total": len(jobs),
        "n_jobs": len(active_jobs),
        "job_flavour": job_flavour,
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
request_memory = 4000
request_disk = 8000000
+JobFlavour = "{job_flavour}"
+NuMuStage = "stage235-p4-retrack-{wave}"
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
    _write_json_atomic(stage_dir / "submission_receipt.json", info)
    return info


# ---------------------------------------------------------------------------
# 6. Status, Inlined Single-Core Compact Merger & Fail-Closed Post-Merge Audits
# ---------------------------------------------------------------------------

def status_p4_wave(stage_dir: Path, eos_tmp_dir: Path) -> dict[str, Any]:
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
                    and int(a.get("blinding_leaked_data_2526", -1)) == 0
                    and int(a.get("data_2526_sr_rows", -1)) == 0
                    and a.get("zero_xaods_on_eos") is True
                    and a.get("noredq_schema_verified") is True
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


def _read_uid64_set_0thread(root_path: Path) -> np.ndarray:
    """Read sorted unique uid64 array from `s233_rich_ift` strictly 1-core / 0-thread."""
    import uproot
    triv = uproot.TrivialExecutor()
    with uproot.open(
        str(root_path),
        handler=uproot.MultithreadedFileSource,
        use_threads=False,
        num_workers=1,
        array_cache=None,
        decompression_executor=triv,
        interpretation_executor=triv,
    ) as tf:
        tr = tf["s233_rich_ift"]
        arr = tr["uid64"].array(library="np", decompression_executor=triv, interpretation_executor=triv)
    return np.asarray(arr, dtype=np.uint64)


def _load_manifest_uids_for_group(
    stage_dir: Path,
    group_jobs: list[dict[str, Any]],
    dataset_split: str,
) -> set[int]:
    """Load and verify the full manifest allowed-CR input uid64 universe from stage_dir/meta/*.json.gz."""
    meta_dir = stage_dir / "meta"
    uids: set[int] = set()
    expected_total = 0
    for j in group_jobs:
        jid = str(j["job_id"])
        run_j = int(j["run"])
        tids = j.get("target_event_ids")
        if not isinstance(tids, list) or len(tids) == 0:
            raise RuntimeError(
                f"FAIL-CLOSED MANIFEST TARGET CHECK: job {jid} has missing/empty target_event_ids!"
            )
        expected_total += len(tids)
        meta_p = meta_dir / f"{jid}.json.gz"
        if not meta_p.is_file():
            raise FileNotFoundError(
                f"FAIL-CLOSED MANIFEST UID64 CHECK: missing per-job metadata {meta_p} for {jid}!"
            )
        with gzip.open(meta_p, "rt", encoding="utf-8") as fh:
            meta_doc = json.load(fh)
        if not isinstance(meta_doc, dict) or not isinstance(meta_doc.get("events"), dict):
            raise RuntimeError(f"FAIL-CLOSED MANIFEST UID64 CHECK: malformed metadata in {meta_p}!")
        evs = meta_doc["events"]
        if len(evs) != len(tids):
            raise RuntimeError(
                f"FAIL-CLOSED MANIFEST UID64 CHECK: {meta_p} has {len(evs)} events != "
                f"len(target_event_ids)={len(tids)} for {jid}!"
            )
        for ev_key, ev_meta in evs.items():
            if not isinstance(ev_meta, dict):
                raise RuntimeError(f"FAIL-CLOSED MANIFEST UID64 CHECK: non-dict event {ev_key} in {meta_p}!")
            uid = _require_nonneg_int_p4(ev_meta.get("uid64"), "uid64", f"{jid}:{ev_key}")
            if dataset_split == "data2526":
                ev_run = _require_nonneg_int_p4(ev_meta.get("run"), "run", f"{jid}:{ev_key}")
                ev_stag = _require_nonneg_int_p4(ev_meta.get("stream_tag"), "stream_tag", f"{jid}:{ev_key}")
                if ev_run != run_j or ev_run <= UNBLINDED_MAX_RUN or ev_stag not in (2, 3):
                    raise RuntimeError(
                        f"FAIL-CLOSED MANIFEST BLINDING CHECK: {jid}:{ev_key} has "
                        f"run={ev_run} (job run={run_j}), stream_tag={ev_stag}!"
                    )
            if uid in uids:
                raise RuntimeError(
                    f"FAIL-CLOSED MANIFEST UID64 CHECK: duplicate uid64={uid} in manifest group at {jid}:{ev_key}!"
                )
            uids.add(uid)
    if len(uids) != expected_total:
        raise RuntimeError(
            f"FAIL-CLOSED MANIFEST UID64 CHECK: unique uid64 count {len(uids)} != expected_targets {expected_total}!"
        )
    return uids


def _dedup_and_audit_merged_vault(
    root_path: Path,
    *,
    dataset_split: str,
    scheme_cfg: dict[str, Any],
    ref_s233_root: Path | None,
    manifest_n_in_total: int | None = None,
    manifest_n_blocked_2526: int | None = None,
    manifest_n_allowed_cr_2526: int | None = None,
    manifest_uids: set[int] | None = None,
) -> dict[str, Any]:
    """Deduplicate `s233_wafer_frames` into ZSTD-9, enforce NoRedQ + v3.2 0-SR, wafer z_St0, & uid64 parity!"""
    import ROOT
    ROOT.ROOT.DisableImplicitMT()

    dedup_tmp = root_path.with_name(f".dedup_{root_path.name}.{os.getpid()}.s235.tmp")
    tf_in = ROOT.TFile.Open(str(root_path), "READ")
    if not tf_in or tf_in.IsZombie():
        raise RuntimeError(f"Cannot open merged ROOT file: {root_path}")
    tf_out = None
    n_unique_wf = 0
    n_sr_2526 = 0
    n_ev_merged = 0
    iov_z_means: dict[int, float] = {}
    max_z_err_mm = 0.0
    try:
        wf_in = tf_in.Get("s233_wafer_frames")
        ev_in = tf_in.Get("s233_rich_ift")
        if not wf_in or not ev_in:
            raise RuntimeError(f"Missing s233_wafer_frames or s233_rich_ift in {root_path}")

        assert_schema_23301_trees_exact(
            [b.GetName() for b in wf_in.GetListOfBranches()],
            [b.GetName() for b in ev_in.GetListOfBranches()],
            context=f"s235_merged:{root_path.name}",
        )

        n_ev_merged = int(ev_in.GetEntries())
        if dataset_split == "data2526":
            ev_in.SetBranchStatus("*", 0)
            for bn in ("is_mc", "run", "stream_tag", "flags_s233"):
                ev_in.SetBranchStatus(bn, 1)
            ctr_chk = BlindingAuditCountersV32()
            for i in range(n_ev_merged):
                ev_in.GetEntry(i)
                if _to_u8(ev_in.is_mc) != 0 or int(ev_in.run) <= UNBLINDED_MAX_RUN or _to_u8(ev_in.stream_tag) not in (2, 3):
                    n_sr_2526 += 1
                    continue
                if not verify_stored_row_safe_v32(False, int(ev_in.run), int(ev_in.flags_s233), None, ctr_chk):
                    n_sr_2526 += 1
            ev_in.SetBranchStatus("*", 1)
            if n_sr_2526 != 0 or ctr_chk.blinding_leaked_data_2526 != 0:
                raise RuntimeError(
                    f"CRITICAL BLINDING LEAK IN MERGED TREE {root_path}: "
                    f"data_2526_sr_rows={n_sr_2526}, leaked={ctr_chk.blinding_leaked_data_2526}!"
                )
        elif dataset_split == "data2224":
            ev_in.SetBranchStatus("*", 0)
            for bn in ("is_mc", "run"):
                ev_in.SetBranchStatus(bn, 1)
            bad_era_a = 0
            for i in range(n_ev_merged):
                ev_in.GetEntry(i)
                r_i = int(ev_in.run)
                if _to_u8(ev_in.is_mc) != 0 or r_i < 1 or r_i > UNBLINDED_MAX_RUN or r_i == EXCLUDED_RUN_8248:
                    bad_era_a += 1
            ev_in.SetBranchStatus("*", 1)
            if bad_era_a != 0:
                raise RuntimeError(
                    f"CRITICAL ERA-A ROW VIOLATION IN MERGED TREE {root_path}: "
                    f"{bad_era_a} rows violated (is_mc==0, 1<=run<={UNBLINDED_MAX_RUN}, run!={EXCLUDED_RUN_8248})!"
                )

        tf_out = ROOT.TFile.Open(str(dedup_tmp), "RECREATE")
        if not tf_out or tf_out.IsZombie():
            raise RuntimeError(f"Cannot create dedup temp ROOT file: {dedup_tmp}")
        tf_out.SetCompressionAlgorithm(ROOT.RCompressionSetting.EAlgorithm.kZSTD)
        tf_out.SetCompressionLevel(9)

        wf_out = wf_in.CloneTree(0)
        wf_out.SetAutoSave(0)
        seen: set[tuple[int, int]] = set()
        z_by_iov: dict[int, list[float]] = {}
        for i in range(int(wf_in.GetEntries())):
            wf_in.GetEntry(i)
            iov = int(wf_in.run_iov_id)
            key = (iov, int(wf_in.wafer_hash))
            if key in seen:
                continue
            seen.add(key)
            wf_out.Fill()
            n_unique_wf += 1
            if _to_u8(wf_in.station) == 0:
                zv = float(wf_in.center_f[2])
                if not math.isfinite(zv):
                    raise RuntimeError(f"FAIL-CLOSED MERGE WAFER-Z AUDIT: non-finite center_f[2] in {root_path} iov={iov}")
                z_by_iov.setdefault(iov, []).append(zv)
        wf_out.Write("", ROOT.TObject.kOverwrite)

        # Fail-closed wafer-z audit across every IOV!
        if n_ev_merged > 0 and not z_by_iov:
            raise RuntimeError(
                f"FAIL-CLOSED MERGE WAFER-Z AUDIT: {root_path} has {n_ev_merged} events but 0 Station-0 wafer frames!"
            )
        for iov, zlist in sorted(z_by_iov.items()):
            if len(zlist) != 48:
                raise RuntimeError(
                    f"FAIL-CLOSED MERGE WAFER-Z AUDIT: run_iov_id={iov} has {len(zlist)} Station-0 wafers (expected 48)!"
                )
            yr = infer_data_year_from_run(iov)
            ycfg = scheme_cfg["per_year"][yr]
            exp_z = NOMINAL_Z_ST0_MM + float(ycfg["dz_geo_mm"]) + float(ycfg["dz_cool_mm"])
            mz = sum(zlist) / float(len(zlist))
            iov_z_means[iov] = round(mz, 4)
            err = abs(mz - exp_z)
            if err > max_z_err_mm:
                max_z_err_mm = err
            if err >= 1.5:
                raise RuntimeError(
                    f"FAIL-CLOSED MERGE WAFER-Z AUDIT: run_iov_id={iov} (yr={yr}) "
                    f"mean_z_st0={mz:.4f} mm vs expected {exp_z:.4f} mm "
                    f"(dz_geo={ycfg['dz_geo_mm']:+.3f}, dz_cool={ycfg['dz_cool_mm']:+.3f}, err={err:.4f} >= 1.5 mm)!"
                )

        ev_out = ev_in.CloneTree(-1, "fast")
        ev_out.SetAutoSave(0)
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

    # Post-merge fail-closed manifest conservation & uid64 parity audit
    if dataset_split not in ("data2224", "data2526"):
        raise RuntimeError(
            f"FAIL-CLOSED MERGE AUDIT: unsupported dataset_split={dataset_split!r} for {root_path.name}!"
        )

    if dataset_split == "data2526":
        if (
            manifest_n_in_total is None
            or manifest_n_blocked_2526 is None
            or manifest_n_allowed_cr_2526 is None
        ):
            raise RuntimeError(
                f"FAIL-CLOSED 2526 CONSERVATION AUDIT: manifest counts required for {root_path.name} "
                f"(got n_in={manifest_n_in_total}, n_blocked={manifest_n_blocked_2526}, "
                f"n_allowed={manifest_n_allowed_cr_2526})!"
            )
        if manifest_n_blocked_2526 + manifest_n_allowed_cr_2526 != manifest_n_in_total:
            raise RuntimeError(
                f"FAIL-CLOSED 2526 CONSERVATION AUDIT for {root_path.name}: "
                f"n_blocked({manifest_n_blocked_2526}) + n_allowed({manifest_n_allowed_cr_2526}) "
                f"!= n_in({manifest_n_in_total})!"
            )
        if manifest_n_allowed_cr_2526 != n_ev_merged:
            raise RuntimeError(
                f"FAIL-CLOSED 2526 CONSERVATION AUDIT for {root_path.name}: "
                f"sum(n_allowed_cr_data_2526)={manifest_n_allowed_cr_2526} != n_ev_merged={n_ev_merged}!"
            )

    parity_mode = "exact_100pct" if dataset_split == "data2224" else "blinded_7view_boundary_tol"
    n_missing = 0
    n_extra = 0
    drift_frac = 0.0
    manifest_subset_verified = False
    uid_parity: dict[str, Any] = {"checked": False, "uid64_parity_mode": parity_mode}
    if ref_s233_root is not None:
        if not ref_s233_root.is_file():
            raise FileNotFoundError(
                f"FAIL-CLOSED UID64 PARITY GUARD: configured frozen reference vault missing: {ref_s233_root}"
            )
        u_new = _read_uid64_set_0thread(root_path)
        u_ref = _read_uid64_set_0thread(ref_s233_root)
        if int(u_new.size) != n_ev_merged:
            raise RuntimeError(
                f"FAIL-CLOSED UID64 PARITY AUDIT for {root_path.name}: "
                f"uid64 array len={u_new.size} != n_ev_merged={n_ev_merged}!"
            )
        set_new = set(u_new.tolist())
        set_ref = set(u_ref.tolist())
        if len(set_new) != int(u_new.size):
            raise RuntimeError(
                f"FAIL-CLOSED UID64 PARITY AUDIT for {root_path.name}: "
                f"duplicate uid64 rows detected (n_rows={u_new.size}, n_unique={len(set_new)})!"
            )
        n_missing = len(set_ref - set_new)
        n_extra = len(set_new - set_ref)
        drift_frac = float(n_missing + n_extra) / float(max(len(set_ref), 1))

        if dataset_split == "data2224":
            if (
                u_new.size != u_ref.size
                or n_missing != 0
                or n_extra != 0
                or not np.array_equal(np.sort(u_new), np.sort(u_ref))
            ):
                raise RuntimeError(
                    f"FAIL-CLOSED UID64 PARITY AUDIT FAILED for {root_path.name} vs {ref_s233_root.name}: "
                    f"n_new={u_new.size}, n_ref={u_ref.size}, "
                    f"missing={n_missing}, extra={n_extra}!"
                )
        else:
            if drift_frac > BLINDED_2526_UID64_MAX_DRIFT_FRAC:
                raise RuntimeError(
                    f"FAIL-CLOSED BLINDED UID64 PARITY AUDIT FAILED for {root_path.name} vs {ref_s233_root.name}: "
                    f"n_new={u_new.size}, n_ref={u_ref.size}, missing={n_missing}, extra={n_extra}, "
                    f"drift_frac={drift_frac:.6f} > max_tol={BLINDED_2526_UID64_MAX_DRIFT_FRAC:.6f}!"
                )
            if manifest_uids is not None:
                if len(manifest_uids) != manifest_n_in_total:
                    raise RuntimeError(
                        f"FAIL-CLOSED MANIFEST UID64 AUDIT for {root_path.name}: "
                        f"len(manifest_uids)={len(manifest_uids)} != manifest_n_in_total={manifest_n_in_total}!"
                    )
                outside_manifest = len(set_new - manifest_uids)
                if outside_manifest != 0:
                    raise RuntimeError(
                        f"FAIL-CLOSED MANIFEST UID64 SUBSET AUDIT FAILED for {root_path.name}: "
                        f"{outside_manifest} merged uid64(s) are outside the {len(manifest_uids)}-event "
                        f"manifest allowed-CR input universe!"
                    )
                manifest_subset_verified = True

        uid_parity = {
            "checked": True,
            "ref_path": str(ref_s233_root),
            "uid64_parity_mode": parity_mode,
            "n_new": int(u_new.size),
            "n_ref": int(u_ref.size),
            "n_events_matched": int(len(set_new & set_ref)),
            "uid64_missing_vs_s233": int(n_missing),
            "uid64_extra_vs_s233": int(n_extra),
            "uid64_drift_frac": round(drift_frac, 8),
            "max_allowed_drift_frac": 0.0 if parity_mode == "exact_100pct" else BLINDED_2526_UID64_MAX_DRIFT_FRAC,
            "exact_100pct_match": bool(n_missing == 0 and n_extra == 0 and u_new.size == u_ref.size),
            "manifest_uid64_subset_verified": manifest_subset_verified,
        }

    return {
        "n_events": n_ev_merged,
        "n_unique_wafer_frames": n_unique_wf,
        "n_iovs_checked": len(iov_z_means),
        "max_z_st0_err_mm": round(max_z_err_mm, 6),
        "data_2526_sr_rows": n_sr_2526,
        "blinding_leaked_data_2526": 0,
        "uid64_parity_mode": parity_mode,
        "uid64_missing_vs_s233": int(n_missing),
        "uid64_extra_vs_s233": int(n_extra),
        "uid64_drift_frac": round(drift_frac, 8),
        "manifest_n_in_total": int(manifest_n_in_total) if manifest_n_in_total is not None else int(n_ev_merged),
        "manifest_n_blocked_2526": int(manifest_n_blocked_2526) if manifest_n_blocked_2526 is not None else 0,
        "manifest_n_allowed_cr_2526": int(manifest_n_allowed_cr_2526) if manifest_n_allowed_cr_2526 is not None else 0,
        "uid64_parity": uid_parity,
    }


def merge_p4_wave(
    stage_dir: Path,
    eos_tmp_dir: Path,
    s235_vault_dir: Path,
    s233_vault_dir: Path,
    wave: str,
    dataset_split: str,
    scheme_cfg: dict[str, Any],
) -> dict[str, Any]:
    manifest_p = stage_dir / "jobs_manifest.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Missing jobs_manifest.json in {stage_dir}")
    jobs = json.loads(manifest_p.read_text(encoding="utf-8"))
    seen_ds_seq: set[tuple[int, int]] = set()
    for j in jobs:
        assert_job_matches_split(j, dataset_split)
        ds_seq = (int(j["dataset_id"]), int(j["file_seq"]))
        if ds_seq in seen_ds_seq:
            raise RuntimeError(f"Duplicate (dataset_id, file_seq)={ds_seq} in {manifest_p}!")
        seen_ds_seq.add(ds_seq)

    stray_xaods = list(eos_tmp_dir.rglob("*-xAOD.root")) if eos_tmp_dir.exists() else []
    if stray_xaods:
        raise RuntimeError(f"ZERO-XAOD VIOLATION: stray xAODs in {eos_tmp_dir}: {stray_xaods[:5]}")

    s235_vault_dir.mkdir(parents=True, exist_ok=True)
    by_group: dict[str, list[Path]] = {}
    by_group_jobs: dict[str, list[dict[str, Any]]] = {}
    by_group_stats: dict[str, dict[str, int]] = {}
    missing: list[str] = []
    tot_written = 0
    tot_n_in = 0
    tot_n_blocked_2526 = 0
    tot_n_allowed_cr_2526 = 0
    for j in jobs:
        jid = j["job_id"]
        aud_p = eos_tmp_dir / "audits" / f"{jid}_audit.json"
        shd_p = eos_tmp_dir / "shards" / f"shard_{jid}.root"
        if not aud_p.is_file() or not shd_p.is_file() or shd_p.stat().st_size <= 0:
            missing.append(jid)
            continue
        aud = json.loads(aud_p.read_text(encoding="utf-8"))
        if (
            not isinstance(aud, dict)
            or aud.get("status") != "ok"
            or aud.get("zero_xaods_on_eos") is not True
            or aud.get("noredq_schema_verified") is not True
        ):
            raise RuntimeError(f"Audit failure or BLINDING LEAK in shard {jid}: {aud}")
        _require_exact_zero_int_p4(aud.get("blinding_leaked_data_2526"), "blinding_leaked_data_2526", jid)
        _require_exact_zero_int_p4(aud.get("data_2526_sr_rows"), "data_2526_sr_rows", jid)

        n_in = _require_nonneg_int_p4(aud.get("n_in"), "n_in", jid)
        n_written = _require_nonneg_int_p4(aud.get("n_written"), "n_written", jid)
        n_blocked = _require_nonneg_int_p4(aud.get("n_blocked_data_2526"), "n_blocked_data_2526", jid)
        n_allowed = _require_nonneg_int_p4(aud.get("n_allowed_cr_data_2526"), "n_allowed_cr_data_2526", jid)
        tids = j.get("target_event_ids")
        n_expected = len(tids) if isinstance(tids, list) else 0

        if dataset_split == "data2526":
            if not isinstance(tids, list) or n_expected <= 0:
                raise RuntimeError(f"FAIL-CLOSED MANIFEST CHECK: data2526 job {jid} missing target_event_ids!")
            if n_blocked + n_allowed != n_in:
                raise RuntimeError(
                    f"FAIL-CLOSED SHARD 2526 CONSERVATION FAILURE [{jid}]: "
                    f"n_blocked({n_blocked}) + n_allowed({n_allowed}) != n_in({n_in})!"
                )
            if n_allowed != n_written:
                raise RuntimeError(
                    f"FAIL-CLOSED SHARD 2526 CONSERVATION FAILURE [{jid}]: "
                    f"n_allowed({n_allowed}) != n_written({n_written})!"
                )
            if n_in != n_expected:
                raise RuntimeError(
                    f"FAIL-CLOSED SHARD 2526 TARGET COVERAGE FAILURE [{jid}]: "
                    f"n_in({n_in}) != expected_targets({n_expected})!"
                )
        elif dataset_split == "data2224":
            if n_blocked != 0 or n_allowed != 0 or n_written != n_in:
                raise RuntimeError(
                    f"FAIL-CLOSED SHARD ERA-A AUDIT FAILURE [{jid}]: "
                    f"n_in={n_in}, n_written={n_written}, n_blocked={n_blocked}, n_allowed={n_allowed}!"
                )

        vgroup = str(j["vault_group"])
        tot_written += n_written
        tot_n_in += n_in
        tot_n_blocked_2526 += n_blocked
        tot_n_allowed_cr_2526 += n_allowed
        by_group.setdefault(vgroup, []).append(shd_p)
        by_group_jobs.setdefault(vgroup, []).append(j)
        gstat = by_group_stats.setdefault(
            vgroup,
            {"expected_targets": 0, "n_in": 0, "n_written": 0, "n_blocked_2526": 0, "n_allowed_cr_2526": 0},
        )
        gstat["expected_targets"] += n_expected
        gstat["n_in"] += n_in
        gstat["n_written"] += n_written
        gstat["n_blocked_2526"] += n_blocked
        gstat["n_allowed_cr_2526"] += n_allowed

    if missing:
        raise RuntimeError(f"Cannot merge {wave}/{dataset_split}: {len(missing)}/{len(jobs)} jobs missing")

    hadd_env = dict(os.environ)
    hadd_env["ROOT_MAX_THREADS"] = "1"
    hadd_env["XRD_PARALLELEVTLOOP"] = "1"
    hadd_env["XRD_SUBSTREAMSPERCHANNEL"] = "1"
    hadd_env["XRD_STREAMTIMEOUT"] = "600"
    hadd_env.pop("XRD_READAHEAD", None)

    merged_outputs: dict[str, Any] = {}
    for vgroup, shard_paths in sorted(by_group.items()):
        gstat = by_group_stats[vgroup]
        manifest_uids: set[int] | None = None
        if dataset_split == "data2526":
            if gstat["n_in"] != gstat["expected_targets"]:
                raise RuntimeError(
                    f"FAIL-CLOSED VAULT 2526 TARGET COVERAGE FAILURE [{vgroup}]: "
                    f"sum(n_in)={gstat['n_in']} != sum(expected_targets)={gstat['expected_targets']}!"
                )
            if gstat["n_blocked_2526"] + gstat["n_allowed_cr_2526"] != gstat["n_in"]:
                raise RuntimeError(
                    f"FAIL-CLOSED VAULT 2526 CONSERVATION FAILURE [{vgroup}]: "
                    f"n_blocked({gstat['n_blocked_2526']}) + n_allowed({gstat['n_allowed_cr_2526']}) "
                    f"!= n_in({gstat['n_in']})!"
                )
            if gstat["n_allowed_cr_2526"] != gstat["n_written"]:
                raise RuntimeError(
                    f"FAIL-CLOSED VAULT 2526 CONSERVATION FAILURE [{vgroup}]: "
                    f"n_allowed({gstat['n_allowed_cr_2526']}) != n_written({gstat['n_written']})!"
                )
            manifest_uids = _load_manifest_uids_for_group(stage_dir, by_group_jobs[vgroup], dataset_split)

        ref_name = FROZEN_S233_DATA_REF_MAP.get(vgroup, "")
        if not ref_name:
            raise RuntimeError(
                f"FAIL-CLOSED UID64 PARITY GUARD: vault_group={vgroup!r} has no frozen s233 reference mapping!"
            )
        ref_p = s233_vault_dir / ref_name

        out_root = s235_vault_dir / f"{vgroup}.root"
        tmp_root = s235_vault_dir / f".tmp_{vgroup}_{os.getpid()}.s235.tmp"
        list_f = stage_dir / f".tmp_hadd_{vgroup}_{os.getpid()}.txt"
        list_f.write_text("".join(f"{p}\n" for p in sorted(shard_paths)), encoding="utf-8")
        try:
            res = subprocess.run(
                ["hadd", "-f509", "-n", "100", str(tmp_root), f"@{list_f}"],
                env=hadd_env, capture_output=True, text=True,
            )
            if res.returncode != 0:
                raise RuntimeError(f"hadd -f509 failed for {vgroup}: {res.stderr.strip()}")
            audit_info = _dedup_and_audit_merged_vault(
                tmp_root,
                dataset_split=dataset_split,
                scheme_cfg=scheme_cfg,
                ref_s233_root=ref_p,
                manifest_n_in_total=gstat["n_in"],
                manifest_n_blocked_2526=gstat["n_blocked_2526"],
                manifest_n_allowed_cr_2526=gstat["n_allowed_cr_2526"],
                manifest_uids=manifest_uids,
            )
            if audit_info["n_events"] != gstat["n_written"]:
                raise RuntimeError(
                    f"FAIL-CLOSED MERGE ROW COUNT MISMATCH [{vgroup}]: "
                    f"n_ev_merged={audit_info['n_events']} != sum(n_written)={gstat['n_written']}!"
                )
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
            "size_mb": round(out_root.stat().st_size / 1048576.0, 3),
            **audit_info,
        }

    summary = {
        "status": "merged",
        "schema_version": SCHEMA_VERSION,
        "guard_version": GUARD_VERSION,
        "wave": wave,
        "dataset_split": dataset_split,
        "winning_scheme": scheme_cfg["winning_scheme"],
        "n_jobs_merged": len(jobs),
        "n_events_written": tot_written,
        "manifest_n_in_total": tot_n_in,
        "manifest_n_blocked_2526": tot_n_blocked_2526,
        "manifest_n_allowed_cr_2526": tot_n_allowed_cr_2526,
        "data_2526_sr_rows": 0,
        "blinding_leaked_data_2526": 0,
        "zero_xaods_on_eos": True,
        "merged_outputs": merged_outputs,
    }
    _write_json_atomic(stage_dir / "merge_audit.json", summary)
    return summary


# ---------------------------------------------------------------------------
# 7. Unified 13-Vault Manifest Writer (`s235_13vault_manifest.json`)
# ---------------------------------------------------------------------------

def write_13vault_manifest(
    s235_vault_dir: Path,
    s233_vault_dir: Path,
    s235_g4_vault_dir: Path,
    scheme_cfg: dict[str, Any],
    *,
    require_s235_files_exist: bool = False,
) -> dict[str, Any]:
    """Write unified 13-vault manifest mapping 5 S235 vaults + 8 strictly read-only 0.000 mm S233 MC vaults!"""
    vaults: dict[str, dict[str, Any]] = {}
    scheme = scheme_cfg["winning_scheme"]

    for vkey, fname, is_mc in S235_OWNED_VAULTS:
        vp = s235_vault_dir / fname
        exists = vp.is_file() and vp.stat().st_size > 0
        if require_s235_files_exist and not exists:
            raise FileNotFoundError(f"Missing required Stage 235 vault for manifest: {vp}")
        entry_v: dict[str, Any] = {
            "vault_key": vkey,
            "path": str(vp),
            "exists": exists,
            "read_only": False,
            "source_stage": 235,
            "is_mc": is_mc,
            "dz_geo_mm": -27.000 if (is_mc or scheme in ("B", "C")) else None,
            "scheme": "G4-4/4b_coshift_m27" if is_mc else f"Scheme_{scheme}",
            "expected_z_st0_mm": -1887.150 if (is_mc or scheme in ("B", "C")) else None,
            "blinding_guard_version": GUARD_VERSION,
            "data_2526_sr_rows": 0,
        }
        if (not is_mc) and scheme == "D":
            entry_v["dz_geo_by_year_mm"] = {str(yr): float(ycfg["dz_geo_mm"]) for yr, ycfg in sorted(scheme_cfg["per_year"].items())}
            entry_v["expected_z_st0_by_year_mm"] = {
                str(yr): round(NOMINAL_Z_ST0_MM + float(ycfg["dz_geo_mm"]), 4)
                for yr, ycfg in sorted(scheme_cfg["per_year"].items())
            }
        vaults[vkey] = entry_v

    for vkey, fname in READONLY_S233_MC_VAULTS:
        vp = s233_vault_dir / fname
        exists = vp.is_file() and vp.stat().st_size > 0
        if not exists:
            raise FileNotFoundError(
                f"FAIL-CLOSED READ-ONLY MC VAULT CHECK: missing frozen Stage 233 MC vault {vp}!"
            )
        vaults[vkey] = {
            "vault_key": vkey,
            "path": str(vp),
            "exists": True,
            "read_only": True,
            "source_stage": 233,
            "is_mc": True,
            "dz_geo_mm": 0.000,
            "scheme": "nominal_rdo_readonly_dz0",
            "expected_z_st0_mm": NOMINAL_Z_ST0_MM,
            "blinding_guard_version": GUARD_VERSION,
            "data_2526_sr_rows": 0,
        }

    p3_val_vaults: dict[str, dict[str, Any]] = {}
    for p3_key, fname, alt_fname, m8_stem, dz_mm in (
        ("p3_target_exit_nom0", "s235_3b_tgtexit_Nom0_s233.root", "s235_3b_target_exit_nom0_rich.root", "3B_TargetExit_Nom0", 0.000),
        ("p3_target_exit_coshift_m27", "s235_3b_tgtexit_CoShiftM27_s233.root", "s235_3b_target_exit_coshift_m27_rich.root", "3B_TargetExit_CoShiftM27", -27.000),
        ("p3_genie_cc_nom0", "s235_3b_geniecc_Nom0_s233.root", "s235_3b_genie_cc_nom0_rich.root", "3B_GenieCC_Nom0", 0.000),
        ("p3_genie_cc_coshift_m27", "s235_3b_geniecc_CoShiftM27_s233.root", "s235_3b_genie_cc_coshift_m27_rich.root", "3B_GenieCC_CoShiftM27", -27.000),
    ):
        vp = s235_g4_vault_dir / fname
        if not (vp.is_file() and vp.stat().st_size > 0):
            alt_vp = s235_g4_vault_dir / alt_fname
            if alt_vp.is_file() and alt_vp.stat().st_size > 0:
                vp = alt_vp
        p3_val_vaults[p3_key] = {
            "vault_key": p3_key,
            "m8_stem": m8_stem,
            "path": str(vp),
            "exists": vp.is_file() and vp.stat().st_size > 0,
            "is_mc": True,
            "dz_geo_mm": dz_mm,
            "expected_z_st0_mm": NOMINAL_Z_ST0_MM + dz_mm,
        }

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "guard_version": GUARD_VERSION,
        "winning_scheme": scheme,
        "apply_yets_sigma_mm": float(scheme_cfg["apply_yets_sigma_mm"]),
        "gate_p1_source": scheme_cfg["gate_p1_source"],
        "n_vaults_total": len(vaults),
        "n_s235_vaults": len(S235_OWNED_VAULTS),
        "n_readonly_s233_mc_vaults": len(READONLY_S233_MC_VAULTS),
        "blinding_leaked_data_2526": 0,
        "data_2526_sr_rows": 0,
        "vaults": vaults,
        "p3_validation_vaults": p3_val_vaults,
    }
    out_manifest = s235_vault_dir / "s235_13vault_manifest.json"
    _write_json_atomic(out_manifest, manifest)
    return {"manifest_path": str(out_manifest), **manifest}


# ---------------------------------------------------------------------------
# 8. CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Stage 235 Pillar 4 Data Re-Tracking Condor Orchestrator & 13-Vault Manifest Builder"
    )
    ap.add_argument(
        "--wave",
        default="wave4a_data2224",
        choices=["wave4a_data2224", "wave4a_data2526", "wave4a_raw25", "wave4a_g4_mc_merge", "all_manifest"],
    )
    ap.add_argument(
        "--dataset-split",
        default="data2224",
        choices=["data2224", "data2526", "mc_g4", "manifest"],
    )
    ap.add_argument(
        "--action",
        default="",
        choices=["", "build_overlay", "plan", "submit", "status", "merge", "write_manifest"],
    )
    ap.add_argument("--merge-only", action="store_true", help="Alias for --action merge")
    ap.add_argument("--gate-p1-json", type=Path, default=DEFAULT_GATE_P1_JSON)
    ap.add_argument("--override-scheme", default="", choices=["", "B", "C", "D"])
    ap.add_argument("--geom-align-root", type=Path, default=DEFAULT_GEOM_ALIGN_ROOT)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke-first-n", type=int, default=None)
    ap.add_argument("--schedds", nargs="*", default=None)
    ap.add_argument("--job-flavour", default="longlunch", choices=["microcentury", "longlunch", "workday"])
    ap.add_argument("--overlay-tarzst", type=Path, default=DEFAULT_OVERLAY_TARZST)
    ap.add_argument("--ov-s233-run", type=Path, default=DEFAULT_OV_S233_RUN)
    ap.add_argument("--s231-vault-dir", type=Path, default=DEFAULT_S231_VAULT_ROOT)
    ap.add_argument("--s233-vault-dir", type=Path, default=DEFAULT_S233_VAULT_ROOT)
    ap.add_argument("--s235-vault-dir", type=Path, default=DEFAULT_S235_VAULT_ROOT)
    ap.add_argument("--s235-g4-vault-dir", type=Path, default=DEFAULT_S235_G4_VAULT_ROOT)
    ap.add_argument("--stage-root", type=Path, default=DEFAULT_STAGE_ROOT)
    ap.add_argument("--eos-tmp-root", type=Path, default=DEFAULT_EOS_TMP_ROOT)
    ap.add_argument("--g4-eos-tmp-dir", type=Path, default=REPO_DIR / "ntuples" / "stage235_tmp" / "w4a_g4_mfis_calonu")
    ap.add_argument("--g4-3b-eos-tmp-dir", type=Path, default=REPO_DIR / "ntuples" / "stage235_tmp" / "w1b_g4sim3b")
    ap.add_argument("--require-s235-files-exist", action="store_true")
    return ap


def _validate_p4_wave_split(wave: str, dataset_split: str, action: str) -> None:
    if action in ("build_overlay", "write_manifest"):
        return
    if wave == "all_manifest" or dataset_split == "manifest":
        print(
            f"[FATAL CLI GUARD] --wave={wave!r} / --dataset-split={dataset_split!r} is only valid "
            f"for --action build_overlay or write_manifest (got action={action!r})",
            file=sys.stderr,
        )
        sys.exit(2)
    if wave == "wave4a_g4_mc_merge":
        if action != "merge" or dataset_split != "mc_g4":
            print(
                f"[FATAL CLI GUARD] wave4a_g4_mc_merge requires --action merge --dataset-split mc_g4 "
                f"(got action={action!r}, split={dataset_split!r})",
                file=sys.stderr,
            )
            sys.exit(2)
        return
    if dataset_split == "mc_g4":
        print(f"[FATAL CLI GUARD] --dataset-split mc_g4 is only valid with --wave wave4a_g4_mc_merge", file=sys.stderr)
        sys.exit(2)
    if wave == "wave4a_data2224" and dataset_split != "data2224":
        print(f"[FATAL BLINDING LOCK] {wave} forbids --dataset-split {dataset_split!r}", file=sys.stderr)
        sys.exit(2)
    if wave in ("wave4a_data2526", "wave4a_raw25") and dataset_split != "data2526":
        print(f"[FATAL BLINDING LOCK] {wave} forbids --dataset-split {dataset_split!r}", file=sys.stderr)
        sys.exit(2)


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()
    if args.merge_only:
        if args.action and args.action != "merge":
            ap.error(f"Conflicting flags: --merge-only cannot be combined with --action {args.action}")
        action = "merge"
    else:
        if not args.action:
            ap.error("One of --action or --merge-only is required")
        action = args.action
    if args.resume and args.smoke_first_n is not None:
        ap.error("--resume and --smoke-first-n are mutually exclusive")
    _validate_p4_wave_split(args.wave, args.dataset_split, action)

    scheme_cfg = resolve_gate_p1_scheme(
        args.gate_p1_json,
        override_scheme=args.override_scheme,
        geom_align_root=args.geom_align_root,
    )

    if action == "build_overlay":
        res = build_env_c_s235_p4_overlay_tarball(
            args.overlay_tarzst, scheme_cfg, ov_s233_run=args.ov_s233_run
        )
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0

    if action == "write_manifest":
        res = write_13vault_manifest(
            args.s235_vault_dir,
            args.s233_vault_dir,
            args.s235_g4_vault_dir,
            scheme_cfg,
            require_s235_files_exist=bool(args.require_s235_files_exist),
        )
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0

    if args.wave == "wave4a_g4_mc_merge":
        from s235_g4_overlap_and_sim import run_merge_3b_vaults, run_merge_mfis_calonu_vaults
        g4_mc_rep = run_merge_mfis_calonu_vaults(args.g4_eos_tmp_dir, args.s235_vault_dir)
        g4_3b_rep = (
            run_merge_3b_vaults(args.g4_3b_eos_tmp_dir, args.s235_g4_vault_dir)
            if args.g4_3b_eos_tmp_dir.is_dir()
            else {"skipped": True, "reason": f"{args.g4_3b_eos_tmp_dir} not present"}
        )
        man_rep = write_13vault_manifest(
            args.s235_vault_dir, args.s233_vault_dir, args.s235_g4_vault_dir,
            scheme_cfg, require_s235_files_exist=False,
        )
        print(json.dumps({"g4_mc_merge": g4_mc_rep, "g4_3b_merge": g4_3b_rep, "manifest": man_rep["manifest_path"]}, indent=2, allow_nan=False))
        return 0

    stage_dir = args.stage_root.expanduser() / args.wave / args.dataset_split
    eos_tmp_dir = args.eos_tmp_root / args.wave / args.dataset_split

    if action == "status":
        print(json.dumps(status_p4_wave(stage_dir, eos_tmp_dir), indent=2, allow_nan=False))
        return 0

    if action == "merge":
        res = merge_p4_wave(
            stage_dir, eos_tmp_dir, args.s235_vault_dir, args.s233_vault_dir,
            args.wave, args.dataset_split, scheme_cfg,
        )
        write_13vault_manifest(
            args.s235_vault_dir, args.s233_vault_dir, args.s235_g4_vault_dir,
            scheme_cfg, require_s235_files_exist=False,
        )
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0

    submit_ids: set[str] | None = None
    if args.resume:
        manifest_p = stage_dir / "jobs_manifest.json"
        if not manifest_p.is_file():
            raise FileNotFoundError(f"--resume requires existing {manifest_p}")
        jobs = json.loads(manifest_p.read_text(encoding="utf-8"))
        for j in jobs:
            if str(j.get("winning_scheme", "")) != str(scheme_cfg["winning_scheme"]):
                raise RuntimeError(
                    f"FAIL-CLOSED RESUME SCHEME DRIFT: manifest job {j.get('job_id')} has "
                    f"winning_scheme={j.get('winning_scheme')!r} != current {scheme_cfg['winning_scheme']!r}!"
                )
        st = status_p4_wave(stage_dir, eos_tmp_dir)
        submit_ids = set(st["missing_ids"]) | set(st["bad_ids"])
    elif args.wave in ("wave4a_data2224", "wave4a_data2526"):
        jobs = build_p4_data_xaod_jobs(args.dataset_split, args.s231_vault_dir, scheme_cfg)
    elif args.wave == "wave4a_raw25":
        jobs = build_p4_data_raw25_jobs(args.s231_vault_dir, scheme_cfg)
    else:
        raise ValueError(f"Unsupported wave for {action}: {args.wave}")

    if args.smoke_first_n is not None:
        if args.smoke_first_n < 1:
            raise ValueError("--smoke-first-n must be >= 1")
        submit_ids = {str(j["job_id"]) for j in jobs[: args.smoke_first_n]}

    dry_run = (action == "plan")
    schedds = (
        query_healthy_tier1_schedds(args.schedds, live_check=(not dry_run))
        if (args.schedds or not dry_run)
        else list(HEALTHY_TIER1_SCHEDDS)
    )
    res = submit_p4_wave(
        stage_dir, eos_tmp_dir, args.wave, args.dataset_split, jobs, scheme_cfg,
        schedds=schedds,
        dry_run=dry_run,
        overlay_tarzst=args.overlay_tarzst,
        ov_s233_run=args.ov_s233_run,
        submit_job_ids=submit_ids,
        job_flavour=str(args.job_flavour),
    )
    print(json.dumps(res, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
