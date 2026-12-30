#!/usr/bin/env python3
"""
s235_retrack_rich_ift.py — Stage 235 Pillar 4 Native Stock-92edaf0d Env C Rich-IFT Driver.

Reuses compiled `build_s233_athena/run` (`S233RichIftDumpAlg`, Schema `23301`) on **100% PURE
STOCK `round2_validation_92edaf0d/install/lib/libFaserActsGeometryLib.so`** (ZERO Athena C++
rebuild, ZERO `S233_ACTS_IFT_ZSHIFT_MM` override!).

Supported `--input-mode` values:
  - data_xaod_2224    : Era-A `2022-2024` (`run <= 17230`, `!= 8248`) grouped target-event
                        ExplicitROOT xAOD -> quad-reco + `S233RichIftDumpAlg`
  - data_xaod_2526_cr : `2025-2026` CR-only (`run > 17230`, `stream_tag in {2, 3}`, `0` SR!)
                        ExplicitROOT xAOD (`TI12Data05` + 25-surf `FASERNU-05` matmap)
  - data_raw25_cr     : `2025` raw ByteStream (`run >= 19635`, `stream_tag == 3`, `0` SR!)
                        (`TI12Data05` + 25-surf `FASERNU-05` matmap + `S235ByteStreamSkipFilter`)
  - mc_rdo            : Digitized MC RDO (`3B-TargetExit`, `3B-GenieCC`, `mc_mfis`, `mc_calonu_nh`)

Hard Stage 235 Invariants (`arch_plan_stage235.md` §1.2, §2 [File 3.1], §5.2 [E-T3]):
  1. Fail-closed unsets `S233_ACTS_IFT_ZSHIFT_MM` & `S233_ALLOW_REMAP_SKIP_PASSIVE`, rejects
     ambient `LD_PRELOAD` overrides, and verifies `libFaserActsGeometryLib.so` resolves strictly
     to stock `round2_validation_92edaf0d/install/lib/libFaserActsGeometryLib.so` (or worker
     `c92/lib/libFaserActsGeometryLib.so`), NEVER `build_s233_athena` or `s233/lib/`!
  2. Stages `--geom-sqlite` into isolated `$TMPDIR/data/geomDB/geomDB_sqlite` ONLY when
     `abs(expected_dz_geo_mm) > 1e-6`, and guarantees its ABSENCE when `expected_dz_geo_mm == 0.0`.
  3. Sets `FaserActsTrackingGeometrySvc.IFTLayerEnvelopeMarginMm` (`[0.0, 9.0]`, default `7.0 mm`)
     STRICTLY AFTER all `ActsTrackingGeometryToolCfg` merges, and calls
     `acc.foreach_component("*").OutputLevel` STRICTLY BEFORE adding any `PyAthena.AthFilterAlgorithm`.
  4. Enforces `NoRedQBlindingGuard-v3.2` fail-closed firewall on `data_xaod_2526_cr` & `data_raw25_cr`:
     refuses any `run > 17230` job without a `--target-events-json` attesting
     `blinding_guard_version == "NoRedQBlindingGuard-v3.2"`, `data_2526_sr_rows == 0`,
     and `allowed_stream_tags <= {2, 3}`!
  5. Post-run fail-closed wafer-frame `z_St0` audit on output `s233_wafer_frames` (`station == 0`).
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
import posixpath
import re
import shutil
import sys
import tempfile
import time
from typing import Any
import xml.etree.ElementTree as ET

# ---------------------------------------------------------------------------
# 1. Locked Stage 235 Constants & Fail-Closed Guards
# ---------------------------------------------------------------------------

_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else _THIS_FILE.parent

DEFAULT_MATERIAL_MAP_FNU04 = str(
    _REPO_ROOT / "workbook" / "stage235_study" / "geom_align" / "matmaps" / "matmap_fasernu04_dz_m2700.json"
)
DEFAULT_MATERIAL_MAP_FNU05 = str(
    _REPO_ROOT / "workbook" / "stage235_study" / "geom_align" / "matmaps" / "matmap_fasernu05_dz_m2700.json"
)

CALYPSO_92EDAF0D_INSTALL = (
    "/eos/home-x/xcheng/FASER/geoRotation_test_results/"
    "sazhang_combined_mr/round2_validation_92edaf0d/install"
)

# Hashable 1-tuple required by Athena 24.0.41 IOVDbSvcConfig.getSqliteContent (@functools.cache)
ALIGN_SQLITE_FOLDERS: tuple[str, ...] = ("/Tracker/Align",)

NOMINAL_Z_ST0_MM = -1860.15
UNBLINDED_MAX_RUN = 17230
EXCLUDED_RUN_8248 = 8248
RAW25_MIN_WAVE_RANGE_RUN = 19635
REQUIRED_GUARD_VERSION = "NoRedQBlindingGuard-v3.2"

KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS: frozenset[str] = frozenset(
    {
        "Faser-Physics-022311-00082-p0015-xAOD.root",
        "Faser-Physics-015024-00309-r0022-xAOD.root",
    }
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


def _strip_xrootd_prefix(path: str) -> str:
    s = str(path).strip().split("?", 1)[0]
    if s.startswith("root://"):
        slash = s.find("/", 7)
        if slash >= 0:
            return "/" + s[slash:].lstrip("/")
    return s


def normalize_eos_input_url(path: str) -> str:
    """Normalize `/eos/project-f/...` -> `/eos/project/f/...` (both local and XRootD URLs)."""
    s = str(path).strip()
    if not s:
        return s
    if s.startswith("root://"):
        head_sep = s.find("/", 7)
        if head_sep < 0:
            return s
        prefix = s[:head_sep]
        rest = s[head_sep:]
        q_part = ""
        if "?" in rest:
            rest, q_part = rest.split("?", 1)
            q_part = "?" + q_part
        lead_slashes = len(rest) - len(rest.lstrip("/"))
        norm_path = "/" + rest.lstrip("/")
        if norm_path.startswith("/eos/project-f/"):
            norm_path = "/eos/project/f/" + norm_path[len("/eos/project-f/"):]
        slash_prefix = "//" if (lead_slashes >= 2 or norm_path.startswith("/eos/")) else "/"
        return prefix + slash_prefix + norm_path.lstrip("/") + q_part
    if s.startswith("/eos/project-f/"):
        return "/eos/project/f/" + s[len("/eos/project-f/"):]
    return s


def enforce_pure_stock_geom_lib_env(*, require_on_ld_path: bool = True) -> str:
    """Fail-closed enforcement of pure stock 92edaf0d `libFaserActsGeometryLib.so`!

    1. Unsets `S233_ACTS_IFT_ZSHIFT_MM` and `S233_ALLOW_REMAP_SKIP_PASSIVE`.
    2. Rejects any ambient `LD_PRELOAD` mentioning `FaserActsGeometryLib` or `s233` or `c8b_preload`.
    3. Walks `LD_LIBRARY_PATH` and verifies the FIRST `libFaserActsGeometryLib.so` found does NOT
       come from `build_s233_athena` or `s233/lib` and DOES come from stock `round2_validation_92edaf0d`
       or worker `<overlay>/c92/lib`!
    """
    os.environ.pop("S233_ACTS_IFT_ZSHIFT_MM", None)
    os.environ.pop("S233_ALLOW_REMAP_SKIP_PASSIVE", None)

    amb_preload = os.environ.get("LD_PRELOAD", "")
    amb_low = amb_preload.lower()
    if ("faseractsgeometrylib" in amb_low) or ("s233" in amb_low) or ("c8b_preload" in amb_low):
        raise RuntimeError(
            f"FAIL-CLOSED STOCK GEOM LIB GUARD: ambient LD_PRELOAD={amb_preload!r} would override "
            f"stock 92edaf0d libFaserActsGeometryLib.so!"
        )

    ld_dirs = [d for d in os.environ.get("LD_LIBRARY_PATH", "").split(":") if d]
    first_lib = ""
    for d in ld_dirs:
        cand = Path(d) / "libFaserActsGeometryLib.so"
        if cand.is_file():
            first_lib = os.path.realpath(str(cand))
            break

    if not first_lib:
        if require_on_ld_path:
            raise RuntimeError(
                "FAIL-CLOSED STOCK GEOM LIB GUARD: libFaserActsGeometryLib.so not found on LD_LIBRARY_PATH "
                "(must run inside Env C with stock round2_validation_92edaf0d/install sourced!)"
            )
        return ""

    low_path = first_lib.lower()
    if ("build_s233_athena" in low_path) or ("/s233/lib/" in low_path) or ("s233workdir" in low_path):
        raise RuntimeError(
            f"FAIL-CLOSED STOCK GEOM LIB GUARD: LD_LIBRARY_PATH resolves libFaserActsGeometryLib.so to "
            f"patched Stage 233 binary {first_lib!r}! Exclude libFaserActsGeometryLib.so from worker overlay!"
        )
    if ("round2_validation_92edaf0d" not in low_path) and ("/c92/lib/" not in low_path):
        raise RuntimeError(
            f"FAIL-CLOSED STOCK GEOM LIB GUARD: unexpected libFaserActsGeometryLib.so provenance "
            f"{first_lib!r} (expected stock round2_validation_92edaf0d/install/lib or overlay c92/lib)!"
        )
    return first_lib


def _validate_uncompressed_json_material_map(mat_map_path: str) -> str:
    """Fail-closed check: stock 92edaf0d rejects .json.gz with ATH_MSG_FATAL."""
    p = Path(mat_map_path)
    if p.name.lower().endswith(".gz"):
        raise ValueError(
            f"FAIL-CLOSED MATERIAL MAP CHECK: {mat_map_path!r} has .gz suffix; "
            f"stock 92edaf0d requires an uncompressed .json file!"
        )
    if not p.is_file():
        raise FileNotFoundError(f"Missing uncompressed rotated material map: {mat_map_path}")
    with p.open("rb") as fh:
        head = fh.read(64)
    if len(head) >= 2 and head[:2] == b"\x1f\x8b":
        raise ValueError(
            f"FAIL-CLOSED MATERIAL MAP CHECK: {mat_map_path!r} is gzip-compressed; "
            f"stock 92edaf0d requires uncompressed JSON!"
        )
    trimmed = head
    if trimmed.startswith(b"\xef\xbb\xbf"):
        trimmed = trimmed[3:]
    trimmed = trimmed.lstrip(b" \t\r\n")
    if not trimmed or trimmed[:1] not in (b"{", b"["):
        raise ValueError(f"FAIL-CLOSED MATERIAL MAP CHECK: {mat_map_path!r} is not valid JSON")
    return os.path.abspath(str(p))


def _resolve_geom_and_cond(geom: str, is_mc: bool, cond_override: str) -> tuple[str, str]:
    table = {
        "TI12MC03": ("FASERNU-03", "OFLCOND-FASER-03"),
        "TI12MC04": ("FASERNU-04", "OFLCOND-FASER-06"),
        "TI12MC05": ("FASERNU-05", "OFLCOND-FASER-06"),
        "TI12MCCaloNu": ("FASERNU-CALONU", "OFLCOND-FASER-CALONU"),
        "TI12Data03": ("FASERNU-03", "OFLCOND-FASER-04"),
        "TI12Data04": ("FASERNU-04", "OFLCOND-FASER-06"),
        "TI12Data05": ("FASERNU-05", "OFLCOND-FASER-06"),
        "TI12DataCaloNu": ("FASERNU-CALONU", "OFLCOND-FASER-CALONU"),
    }
    if geom not in table:
        raise ValueError(f"Unsupported --geom {geom!r}; expected one of {sorted(table)}")
    if is_mc and not geom.startswith("TI12MC"):
        raise ValueError(f"FAIL-CLOSED GEOM GUARD: mc_rdo requires TI12MC* geom, got {geom!r}")
    if (not is_mc) and not geom.startswith("TI12Data"):
        raise ValueError(f"FAIL-CLOSED GEOM GUARD: real Data requires TI12Data* geom, got {geom!r}")
    fver, gtag = table[geom]
    if cond_override:
        gtag = cond_override
    return fver, gtag


def _require_exact_zero_int(val: Any, name: str, context: str) -> None:
    if isinstance(val, bool) or not isinstance(val, int) or val != 0:
        raise ValueError(
            f"FAIL-CLOSED BLINDING GUARD [{context}]: {name}={val!r} must be exact integer 0!"
        )


def _require_exact_int(val: Any, name: str, context: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(
            f"FAIL-CLOSED BLINDING GUARD [{context}]: {name}={val!r} must be exact integer!"
        )
    return int(val)


def validate_and_load_target_events_json(
    target_events_json: str,
    *,
    require_2526_cr_attestation: bool,
) -> tuple[set[int] | None, set[tuple[int, int]] | None]:
    """Canonical pair-preserving loader enforcing fail-closed NoRedQBlindingGuard-v3.2 checks!"""
    if not target_events_json:
        if require_2526_cr_attestation:
            raise ValueError(
                "FAIL-CLOSED BLINDING GUARD: run > 17230 real Data REQUIRES --target-events-json "
                "with NoRedQBlindingGuard-v3.2 attestation (data_2526_sr_rows == 0, allowed_stream_tags <= {2, 3})!"
            )
        return None, None
    raw_t = json.loads(Path(target_events_json).read_text(encoding="utf-8"))
    if require_2526_cr_attestation:
        if not isinstance(raw_t, dict):
            raise ValueError(
                f"FAIL-CLOSED BLINDING GUARD: 2025-2026 CR --target-events-json ({target_events_json}) "
                f"must be a JSON object carrying NoRedQBlindingGuard-v3.2 attestation!"
            )
        gv = str(raw_t.get("blinding_guard_version", "")).strip()
        if gv != REQUIRED_GUARD_VERSION:
            raise ValueError(
                f"FAIL-CLOSED BLINDING GUARD: target JSON missing blinding_guard_version="
                f"{REQUIRED_GUARD_VERSION!r} (got {gv!r})!"
            )
        if "data_2526_sr_rows" not in raw_t:
            raise ValueError(
                f"FAIL-CLOSED BLINDING GUARD: target JSON {target_events_json} missing data_2526_sr_rows!"
            )
        _require_exact_zero_int(raw_t["data_2526_sr_rows"], "data_2526_sr_rows", target_events_json)
        if "blinding_leaked_data_2526" in raw_t:
            _require_exact_zero_int(
                raw_t["blinding_leaked_data_2526"], "blinding_leaked_data_2526", target_events_json
            )
        tags_raw = raw_t.get("allowed_stream_tags")
        if not isinstance(tags_raw, list) or not tags_raw:
            raise ValueError(
                f"FAIL-CLOSED BLINDING GUARD: target JSON missing non-empty allowed_stream_tags!"
            )
        tags_set = {_require_exact_int(x, "allowed_stream_tags[]", target_events_json) for x in tags_raw}
        if not tags_set.issubset({2, 3}):
            raise ValueError(
                f"FAIL-CLOSED BLINDING GUARD: forbidden allowed_stream_tags={sorted(tags_set)} "
                f"(must be subset of [2, 3]; stream_tag=1 SR is strictly forbidden)!"
            )
        ev_ids: set[int] = set()
        ev_pairs: set[tuple[int, int]] = set()
        pairs = raw_t.get("run_event_pairs")
        if pairs is not None and not isinstance(pairs, list):
            raise ValueError(
                f"FAIL-CLOSED BLINDING GUARD: run_event_pairs must be a list in {target_events_json}!"
            )
        if isinstance(pairs, list) and len(pairs) > 0:
            for item in pairs:
                if isinstance(item, dict):
                    r_v = _require_exact_int(item.get("run"), "run_event_pairs[].run", target_events_json)
                    e_v = _require_exact_int(item.get("event_id"), "run_event_pairs[].event_id", target_events_json)
                    if "stream_tag" in item:
                        st_v = _require_exact_int(item["stream_tag"], "run_event_pairs[].stream_tag", target_events_json)
                        if st_v not in tags_set:
                            raise ValueError(
                                f"FAIL-CLOSED BLINDING GUARD: per-row stream_tag={st_v} not in allowed_stream_tags={sorted(tags_set)} in {target_events_json}!"
                            )
                elif isinstance(item, (list, tuple)) and len(item) >= 2:
                    r_v = _require_exact_int(item[0], "run_event_pairs[][0]", target_events_json)
                    e_v = _require_exact_int(item[1], "run_event_pairs[][1]", target_events_json)
                    if len(item) >= 3:
                        st_v = _require_exact_int(item[2], "run_event_pairs[][2]", target_events_json)
                        if st_v not in tags_set:
                            raise ValueError(
                                f"FAIL-CLOSED BLINDING GUARD: per-row stream_tag={st_v} not in allowed_stream_tags={sorted(tags_set)} in {target_events_json}!"
                            )
                else:
                    raise ValueError(f"Malformed run_event_pairs entry {item!r} in {target_events_json}")
                if r_v <= UNBLINDED_MAX_RUN:
                    raise ValueError(
                        f"FAIL-CLOSED BLINDING GUARD: Era-A run {r_v} <= {UNBLINDED_MAX_RUN} in 25-26 CR target JSON!"
                    )
                ev_pairs.add((r_v, e_v))
                ev_ids.add(e_v)
            return ev_ids, ev_pairs

        ev_list = raw_t.get("event_ids")
        if ev_list is not None and not isinstance(ev_list, list):
            raise ValueError(
                f"FAIL-CLOSED BLINDING GUARD: event_ids must be a list in {target_events_json}!"
            )
        if isinstance(ev_list, list) and len(ev_list) > 0:
            has_run = False
            no_run = False
            for item in ev_list:
                if isinstance(item, dict):
                    e_v = _require_exact_int(item.get("event_id"), "event_ids[].event_id", target_events_json)
                    if "stream_tag" in item:
                        st_v = _require_exact_int(item["stream_tag"], "event_ids[].stream_tag", target_events_json)
                        if st_v not in tags_set:
                            raise ValueError(
                                f"FAIL-CLOSED BLINDING GUARD: per-row stream_tag={st_v} not in allowed_stream_tags={sorted(tags_set)} in {target_events_json}!"
                            )
                    if "run" in item:
                        has_run = True
                        r_v = _require_exact_int(item["run"], "event_ids[].run", target_events_json)
                        if r_v <= UNBLINDED_MAX_RUN:
                            raise ValueError(
                                f"FAIL-CLOSED BLINDING GUARD: Era-A run {r_v} <= {UNBLINDED_MAX_RUN} in 25-26 CR target JSON!"
                            )
                        ev_pairs.add((r_v, e_v))
                    else:
                        no_run = True
                    ev_ids.add(e_v)
                else:
                    no_run = True
                    ev_ids.add(_require_exact_int(item, "event_ids[]", target_events_json))
            if has_run and no_run:
                raise ValueError(
                    f"FAIL-CLOSED BLINDING GUARD: mixed entries with/without 'run' in event_ids ({target_events_json})!"
                )
            return ev_ids, (ev_pairs if has_run else None)
        raise ValueError(
            f"FAIL-CLOSED BLINDING GUARD: target JSON {target_events_json} has empty event_ids / run_event_pairs!"
        )

    if isinstance(raw_t, dict):
        pairs = raw_t.get("run_event_pairs")
        if pairs is not None and not isinstance(pairs, list):
            raise ValueError(f"run_event_pairs must be a list in {target_events_json}")
        if isinstance(pairs, list) and len(pairs) > 0:
            ev_ids = set()
            ev_pairs = set()
            for item in pairs:
                if isinstance(item, dict):
                    r_v = _require_exact_int(item.get("run"), "run", target_events_json)
                    e_v = _require_exact_int(item.get("event_id"), "event_id", target_events_json)
                elif isinstance(item, (list, tuple)) and len(item) >= 2:
                    r_v = _require_exact_int(item[0], "run", target_events_json)
                    e_v = _require_exact_int(item[1], "event_id", target_events_json)
                else:
                    raise ValueError(f"Malformed run_event_pairs entry {item!r} in {target_events_json}")
                ev_pairs.add((r_v, e_v))
                ev_ids.add(e_v)
            return ev_ids, ev_pairs
        ev_list = raw_t.get("event_ids")
        if ev_list is not None and not isinstance(ev_list, list):
            raise ValueError(f"event_ids must be a list in {target_events_json}")
        if isinstance(ev_list, list):
            ev_ids = {
                _require_exact_int(x["event_id"], "event_id", target_events_json)
                if isinstance(x, dict)
                else _require_exact_int(x, "event_id", target_events_json)
                for x in ev_list
            }
            return ev_ids, None
    if isinstance(raw_t, list):
        ev_ids = {
            _require_exact_int(x["event_id"], "event_id", target_events_json)
            if isinstance(x, dict)
            else _require_exact_int(x, "event_id", target_events_json)
            for x in raw_t
        }
        return ev_ids, None
    raise ValueError(f"Unrecognized target-events JSON structure in {target_events_json}")


def load_and_verify_target_events_json(
    target_events_json: str,
    *,
    require_2526_cr_attestation: bool,
) -> set[int] | None:
    """Thin backward-compatible wrapper returning `set[int] | None` (matching test_s235_all_engines.py)."""
    ev_ids, _ = validate_and_load_target_events_json(
        target_events_json,
        require_2526_cr_attestation=require_2526_cr_attestation,
    )
    return ev_ids


def _validate_reco_inputs(mode: str, input_files: list[str], run_hint: int = 0) -> None:
    """Fail-closed input & blinding guard across all 4 modes."""
    if not input_files:
        raise ValueError("At least one input file (--inputs) is required")

    if mode == "data_xaod_2224":
        if int(run_hint) > 0:
            if int(run_hint) > UNBLINDED_MAX_RUN:
                raise ValueError(
                    f"FAIL-CLOSED ERA-A BLINDING GUARD: --run-iov-id {run_hint} > {UNBLINDED_MAX_RUN}!"
                )
            if int(run_hint) == EXCLUDED_RUN_8248:
                raise ValueError(f"FAIL-CLOSED ERA-A GUARD: run {EXCLUDED_RUN_8248} is excluded!")
        for fp in input_files:
            bn = posixpath.basename(_strip_xrootd_prefix(fp))
            if bn in KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS:
                raise ValueError(f"FAIL-CLOSED CORRUPT XAOD GUARD: refusing {bn!r}")
            m = re.search(r"Faser-Physics-(\d{6})-", bn)
            if not m:
                raise ValueError(f"FAIL-CLOSED ERA-A GUARD: cannot parse run from {bn!r}")
            r_num = int(m.group(1))
            if r_num > UNBLINDED_MAX_RUN or r_num == EXCLUDED_RUN_8248:
                raise ValueError(
                    f"FAIL-CLOSED ERA-A BLINDING GUARD: forbidden run {r_num} in data_xaod_2224 ({bn!r})!"
                )
    elif mode == "data_xaod_2526_cr":
        if int(run_hint) > 0 and int(run_hint) <= UNBLINDED_MAX_RUN:
            raise ValueError(
                f"FAIL-CLOSED 2526-CR GUARD: --run-iov-id {run_hint} <= {UNBLINDED_MAX_RUN}!"
            )
        for fp in input_files:
            bn = posixpath.basename(_strip_xrootd_prefix(fp))
            if bn in KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS:
                raise ValueError(f"FAIL-CLOSED CORRUPT XAOD GUARD: refusing {bn!r}")
            m = re.search(r"Faser-Physics-(\d{6})-", bn)
            if not m:
                raise ValueError(f"FAIL-CLOSED 2526-CR GUARD: cannot parse run from {bn!r}")
            r_num = int(m.group(1))
            if r_num <= UNBLINDED_MAX_RUN:
                raise ValueError(
                    f"FAIL-CLOSED 2526-CR GUARD: Era-A run {r_num} forbidden in data_xaod_2526_cr ({bn!r})!"
                )
    elif mode == "data_raw25_cr":
        found_runs: list[int] = []
        if int(run_hint) > 0:
            found_runs.append(int(run_hint))
        for fp in input_files:
            bn = posixpath.basename(_strip_xrootd_prefix(fp))
            m = re.search(r"Faser-Physics-(\d{6})-", bn)
            if not m:
                raise ValueError(f"FAIL-CLOSED RAW25 GUARD: cannot parse run from {bn!r}")
            found_runs.append(int(m.group(1)))
        bad_runs = sorted({r for r in found_runs if r < RAW25_MIN_WAVE_RANGE_RUN})
        if not found_runs or bad_runs:
            raise ValueError(
                f"FAIL-CLOSED RAW25 RANGE GUARD: run(s) {bad_runs or found_runs} < {RAW25_MIN_WAVE_RANGE_RUN}!"
            )
    elif mode == "mc_rdo":
        forbidden_real_tokens = ("Faser-Physics-", "/raw/202", "/rec/202", "CleanAlignment")
        for fp in input_files:
            local_p = _strip_xrootd_prefix(fp)
            for tok in forbidden_real_tokens:
                if tok in local_p:
                    raise ValueError(
                        f"FAIL-CLOSED MC GUARD: mc_rdo input {fp!r} contains real-data token {tok!r}!"
                    )
    else:
        raise ValueError(f"Unknown --input-mode {mode!r}")


def _audit_explicit_pool_catalog(pfc_path: Path, mode: str) -> None:
    """Fail-closed audit of every <pfn> inside PoolFileCatalog.xml for ExplicitROOT xAOD runs."""
    tree = ET.parse(str(pfc_path))
    root = tree.getroot()
    pfns = [el.attrib.get("name", "") for el in root.iter("pfn") if el.attrib.get("name", "").strip()]
    if not pfns:
        raise ValueError(f"FAIL-CLOSED POOL CATALOG GUARD: no <pfn> entries in {pfc_path}")
    for pfn in pfns:
        bn = posixpath.basename(_strip_xrootd_prefix(pfn))
        if bn in KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS:
            raise ValueError(f"FAIL-CLOSED CORRUPT XAOD GUARD: PoolFileCatalog references {bn!r}")
        if mode in ("data_xaod_2224", "data_xaod_2526_cr"):
            m = re.search(r"Faser-Physics-(\d{6})-", bn)
            if not m:
                raise ValueError(f"FAIL-CLOSED POOL CATALOG GUARD: cannot parse run from {pfn!r}")
            r_num = int(m.group(1))
            if mode == "data_xaod_2224" and (r_num > UNBLINDED_MAX_RUN or r_num == EXCLUDED_RUN_8248):
                raise ValueError(
                    f"FAIL-CLOSED ERA-A POOL CATALOG GUARD: forbidden run {r_num} in {bn!r}"
                )
            if mode == "data_xaod_2526_cr" and r_num <= UNBLINDED_MAX_RUN:
                raise ValueError(
                    f"FAIL-CLOSED 2526-CR POOL CATALOG GUARD: Era-A run {r_num} in {bn!r}"
                )


def _verify_ext260_fieldmap_datapath(fieldmap_datapath: str) -> None:
    """Fail-closed verification via Athena PathResolver that MagneticFieldMaps/FaserFieldTable_v2.root is 105x105."""
    dp = (fieldmap_datapath or "").strip()
    if not dp:
        return
    dp_real = os.path.realpath(dp)
    cur = os.environ.get("DATAPATH", "")
    parts = [p for p in cur.split(":") if p]
    if not parts or os.path.realpath(parts[0]) != dp_real:
        os.environ["DATAPATH"] = f"{dp_real}:{cur}" if cur else dp_real
    cand = Path(dp_real) / "MagneticFieldMaps" / "FaserFieldTable_v2.root"
    if not cand.is_file():
        raise FileNotFoundError(f"FAIL-CLOSED FIELDMAP CHECK: missing {cand}")
    import ROOT
    ROOT.ROOT.DisableImplicitMT()
    resolved = str(ROOT.PathResolver.find_file("MagneticFieldMaps/FaserFieldTable_v2.root", "DATAPATH") or "")
    if not resolved:
        raise RuntimeError(
            "FAIL-CLOSED FIELDMAP CHECK: ROOT.PathResolver.find_file('MagneticFieldMaps/FaserFieldTable_v2.root', "
            "'DATAPATH') returned empty!"
        )
    if os.path.realpath(resolved) != os.path.realpath(str(cand)):
        raise RuntimeError(
            f"FAIL-CLOSED FIELDMAP CHECK: PathResolver resolved {os.path.realpath(resolved)!r} "
            f"instead of staged ext260 {os.path.realpath(str(cand))!r}!"
        )
    tf = ROOT.TFile.Open(resolved, "READ")
    if not tf or tf.IsZombie():
        raise RuntimeError(f"FAIL-CLOSED FIELDMAP CHECK: cannot open {resolved}")
    try:
        bm = tf.Get("BFieldMap")
        if not bm or int(bm.GetEntries()) != 1:
            raise RuntimeError(f"FAIL-CLOSED FIELDMAP CHECK: invalid BFieldMap in {resolved}")
        bm.GetEntry(0)
        nx, ny = int(bm.nmeshx), int(bm.nmeshy)
        if (nx, ny) != (105, 105):
            raise RuntimeError(f"FAIL-CLOSED FIELDMAP CHECK: expected (105x105), got ({nx}x{ny})")
    finally:
        tf.Close()
    print(f"[s235_retrack] Verified ext260 (105x105) field map via PathResolver: {resolved}", flush=True)


def _verify_first_coral_dblookup_maps_local_geomdb() -> bool:
    """Ensure FIRST dblookup.xml on CORAL_DBLOOKUP_PATH maps FASERDD -> local data/geomDB/geomDB_sqlite."""
    def _first_xml_maps_local() -> bool:
        dblookup_dirs = [d for d in os.environ.get("CORAL_DBLOOKUP_PATH", "").split(":") if d]
        first_xml: Path | None = None
        for d in dblookup_dirs:
            cand = Path(d) / "dblookup.xml"
            if cand.is_file():
                first_xml = cand
                break
        if first_xml is None:
            return False
        tree = ET.parse(str(first_xml))
        root = tree.getroot()
        for ls in root.findall("logicalservice"):
            if ls.attrib.get("name", "") == "FASERDD":
                svcs = ls.findall("service")
                return bool(
                    svcs and svcs[0].attrib.get("name", "").strip() == "sqlite_file:data/geomDB/geomDB_sqlite"
                )
        return False

    if _first_xml_maps_local():
        return True

    for base_cand in (os.environ.get("Calypso_DIR", ""), CALYPSO_92EDAF0D_INSTALL):
        if not base_cand:
            continue
        cand_dir = Path(base_cand) / "XML" / "FaserAuthentication"
        cand = cand_dir / "dblookup.xml"
        if cand.is_file():
            os.environ["CORAL_DBLOOKUP_PATH"] = (
                f"{cand_dir}:{os.environ['CORAL_DBLOOKUP_PATH']}"
                if os.environ.get("CORAL_DBLOOKUP_PATH")
                else str(cand_dir)
            )
            if _first_xml_maps_local():
                return True
    return False


def _stage_isolated_geomdb_cwd(
    *,
    geom_sqlite: str,
    expected_dz_geo_mm: float,
    explicit_collection: str,
    orig_cwd: str,
    mode: str,
) -> str:
    """Stage per-job isolated $TMPDIR CWD with data/geomDB/geomDB_sqlite iff dz_geo != 0."""
    tmp_base = os.environ.get("TMPDIR") or "/tmp"
    if not os.path.isdir(tmp_base):
        tmp_base = "/tmp"
    work_dir = tempfile.mkdtemp(prefix=f"s235_retrack_{os.getpid()}_", dir=tmp_base)

    dz_nonzero = abs(float(expected_dz_geo_mm)) > 1e-6
    geomdb_clean = str(geom_sqlite or "").strip()

    if dz_nonzero:
        if not geomdb_clean:
            shutil.rmtree(work_dir, ignore_errors=True)
            raise ValueError(
                f"FAIL-CLOSED GEOMDB GUARD: --expected-dz-geo-mm={expected_dz_geo_mm:.3f} != 0 "
                f"requires --geom-sqlite <patched_geomDB_sqlite>!"
            )
        src_db = os.path.abspath(geomdb_clean)
        if not os.path.isfile(src_db):
            shutil.rmtree(work_dir, ignore_errors=True)
            raise FileNotFoundError(f"Missing --geom-sqlite file: {src_db}")
        dst_dir = Path(work_dir) / "data" / "geomDB"
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_db, dst_dir / "geomDB_sqlite")
    else:
        if geomdb_clean:
            bn_low = Path(geomdb_clean).name.lower()
            shifted_toks = (
                "dz_m", "dz_p", "coshift", "opt",
                "g4_2", "g4_3", "g4_4", "g4_5", "g4_6", "unmit", "emulonly", "31984",
            )
            if any(tok in bn_low for tok in shifted_toks):
                shutil.rmtree(work_dir, ignore_errors=True)
                raise ValueError(
                    f"FAIL-CLOSED GEOMDB GUARD: --expected-dz-geo-mm=0.0 combined with shifted "
                    f"--geom-sqlite={geomdb_clean!r}!"
                )
        if (Path(work_dir) / "data" / "geomDB" / "geomDB_sqlite").exists():
            shutil.rmtree(work_dir, ignore_errors=True)
            raise RuntimeError("Isolated dz=0 work_dir unexpectedly contains data/geomDB/geomDB_sqlite!")

    try:
        first_dblookup_ok = _verify_first_coral_dblookup_maps_local_geomdb()
    except Exception:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise
    if dz_nonzero and not first_dblookup_ok:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise RuntimeError(
            "FAIL-CLOSED CORAL_DBLOOKUP_PATH GUARD: first dblookup.xml on CORAL_DBLOOKUP_PATH "
            "missing or does not map FASERDD first to sqlite_file:data/geomDB/geomDB_sqlite!"
        )

    if explicit_collection:
        orig_pfc = Path(orig_cwd) / "PoolFileCatalog.xml"
        if not orig_pfc.is_file():
            shutil.rmtree(work_dir, ignore_errors=True)
            raise FileNotFoundError(
                f"Missing PoolFileCatalog.xml in {orig_cwd!r} (required by --explicit-collection)"
            )
        try:
            _audit_explicit_pool_catalog(orig_pfc, mode)
        except Exception:
            shutil.rmtree(work_dir, ignore_errors=True)
            raise
        shutil.copy2(orig_pfc, Path(work_dir) / "PoolFileCatalog.xml")

    return work_dir


def verify_output_wafer_frames_z_st0(
    out_rich_root: str,
    *,
    expected_dz_geo_mm: float,
    expected_dz_cool_mm: float,
    tol_mm: float,
) -> dict[str, Any]:
    """Fail-closed post-run audit of `s233_wafer_frames` Station-0 mean z [mm]."""
    import ROOT
    ROOT.ROOT.DisableImplicitMT()
    tf = ROOT.TFile.Open(out_rich_root, "READ")
    if not tf or tf.IsZombie():
        raise RuntimeError(f"Cannot open output Schema 23301 ROOT file for wafer audit: {out_rich_root}")
    try:
        wf_tr = tf.Get("s233_wafer_frames")
        ev_tr = tf.Get("s233_rich_ift")
        if not wf_tr or not ev_tr:
            raise RuntimeError(f"Output ROOT file missing s233_wafer_frames or s233_rich_ift: {out_rich_root}")
        n_ev = int(ev_tr.GetEntries())
        n_wf = int(wf_tr.GetEntries())
        z_by_iov: dict[int, list[float]] = {}
        for i in range(n_wf):
            wf_tr.GetEntry(i)
            st_raw = wf_tr.station
            st_i = st_raw[0] if isinstance(st_raw, (bytes, bytearray)) else (ord(st_raw) if isinstance(st_raw, str) else int(st_raw))
            if st_i != 0:
                continue
            iov = int(wf_tr.run_iov_id)
            z_val = float(wf_tr.center_f[2])
            if not math.isfinite(z_val):
                raise RuntimeError(f"Non-finite wafer center_f[2] in {out_rich_root} entry {i}")
            z_by_iov.setdefault(iov, []).append(z_val)

        expected_z = NOMINAL_Z_ST0_MM + float(expected_dz_geo_mm) + float(expected_dz_cool_mm)
        iov_means: dict[str, float] = {}
        max_abs_err = 0.0
        for iov, zlist in sorted(z_by_iov.items()):
            if len(zlist) != 48:
                raise RuntimeError(
                    f"FAIL-CLOSED WAFER-Z AUDIT: run_iov_id={iov} has {len(zlist)} Station-0 wafers (expected 48)!"
                )
            mz = sum(zlist) / float(len(zlist))
            err = abs(mz - expected_z)
            iov_means[str(iov)] = round(mz, 6)
            if err > max_abs_err:
                max_abs_err = err
            if err > tol_mm:
                raise RuntimeError(
                    f"FAIL-CLOSED WAFER-Z AUDIT: run_iov_id={iov} mean_z_st0={mz:.6f} mm "
                    f"deviates from expected {expected_z:.6f} mm by {err:.6f} mm > tol={tol_mm:.6f} mm!"
                )
        if n_ev > 0 and not z_by_iov:
            raise RuntimeError(
                f"FAIL-CLOSED WAFER-Z AUDIT: output has {n_ev} events but 0 Station-0 wafer frames!"
            )
        return {
            "n_events": n_ev,
            "n_wafer_rows": n_wf,
            "expected_z_st0_mm": expected_z,
            "tol_mm": tol_mm,
            "max_abs_err_mm": max_abs_err,
            "iov_mean_z_st0_mm": iov_means,
        }
    finally:
        tf.Close()


# ---------------------------------------------------------------------------
# 2. Main Stage 235 Stock-92edaf0d Rich-IFT Reco Driver
# ---------------------------------------------------------------------------

def run_retrack_rich_ift(args: argparse.Namespace) -> int:
    stock_geom_lib = enforce_pure_stock_geom_lib_env(require_on_ld_path=True)
    if args.fieldmap_datapath:
        _verify_ext260_fieldmap_datapath(args.fieldmap_datapath)

    t0 = time.monotonic()
    orig_cwd = os.getcwd()
    mode = str(args.input_mode)
    is_mc = (mode == "mc_rdo")
    is_xaod = mode in ("data_xaod_2224", "data_xaod_2526_cr")
    is_raw25 = (mode == "data_raw25_cr")
    is_2526_data = mode in ("data_xaod_2526_cr", "data_raw25_cr")

    if int(args.skip) < 0:
        raise ValueError(f"--skip must be >= 0, got {args.skip}")
    if not (0 <= int(args.run_iov_id) <= 0xFFFFFFFF):
        raise ValueError(f"--run-iov-id must be in [0, 0xFFFFFFFF], got {args.run_iov_id}")
    if int(args.max_tracks_per_coll) <= 0:
        raise ValueError(f"--max-tracks-per-coll must be > 0, got {args.max_tracks_per_coll}")

    expected_dz_geo = float(args.expected_dz_geo_mm)
    expected_dz_cool = float(args.expected_dz_cool_mm)
    if not math.isfinite(expected_dz_geo) or not (-100.0 <= expected_dz_geo <= 100.0):
        raise ValueError(f"Invalid --expected-dz-geo-mm={expected_dz_geo!r}")
    if not math.isfinite(expected_dz_cool) or not (-30.0 <= expected_dz_cool <= 30.0):
        raise ValueError(f"Invalid --expected-dz-cool-mm={expected_dz_cool!r}")

    ift_env_margin = float(args.ift_env_margin_mm)
    if not math.isfinite(ift_env_margin) or not (0.0 <= ift_env_margin <= 9.0):
        raise ValueError(
            f"--ift-env-margin-mm must be in [0.0, 9.0] mm (92edaf0d constraint), got {ift_env_margin}"
        )

    if mode == "data_xaod_2224" and args.geom == "TI12Data05":
        raise ValueError("FAIL-CLOSED ERA-A GUARD: --geom TI12Data05 forbidden in data_xaod_2224!")
    if is_2526_data and args.geom != "TI12Data05":
        raise ValueError(
            f"FAIL-CLOSED 2526-CR GEOM GUARD: {mode} requires --geom TI12Data05, got {args.geom!r}!"
        )

    input_files: list[str] = []
    for raw_fp in args.inputs:
        if not raw_fp:
            continue
        norm_fp = normalize_eos_input_url(raw_fp)
        if not norm_fp.startswith("root://"):
            norm_fp = os.path.abspath(norm_fp)
        input_files.append(norm_fp)

    _validate_reco_inputs(mode, input_files, run_hint=int(args.run_iov_id or 0))
    fver, gtag = _resolve_geom_and_cond(args.geom, is_mc, args.cond)

    raw_mat_map = str(args.material_map or "").strip()
    if not raw_mat_map:
        raw_mat_map = DEFAULT_MATERIAL_MAP_FNU05 if fver == "FASERNU-05" else DEFAULT_MATERIAL_MAP_FNU04
    mat_map = _validate_uncompressed_json_material_map(raw_mat_map)

    align_sqlite = os.path.abspath(str(args.align_sqlite).strip()) if str(args.align_sqlite or "").strip() else ""
    align_catalog = os.path.abspath(str(args.align_catalog).strip()) if str(args.align_catalog or "").strip() else ""
    if bool(align_sqlite) != bool(align_catalog):
        raise ValueError("--align-sqlite and --align-catalog must be provided together (or both omitted)")
    if align_sqlite:
        if is_mc and not bool(args.allow_mc_align_sqlite):
            raise ValueError(
                "FAIL-CLOSED MC ALIGN GUARD: mc_rdo forbids --align-sqlite unless --allow-mc-align-sqlite is set!"
            )
        if not Path(align_sqlite).is_file():
            raise FileNotFoundError(f"Missing --align-sqlite file: {align_sqlite}")
        if not Path(align_catalog).is_file():
            raise FileNotFoundError(f"Missing --align-catalog file: {align_catalog}")

    explicit_coll = (
        os.path.abspath(str(args.explicit_collection).strip())
        if str(args.explicit_collection or "").strip()
        else ""
    )
    if explicit_coll:
        if is_raw25:
            raise ValueError("--explicit-collection is not supported in ByteStream mode data_raw25_cr")
        if not Path(explicit_coll).is_file():
            raise FileNotFoundError(f"Missing --explicit-collection file: {explicit_coll}")

    target_json_path = (
        os.path.abspath(str(args.target_events_json).strip())
        if str(args.target_events_json or "").strip()
        else ""
    )
    target_event_ids, target_run_event_pairs = validate_and_load_target_events_json(
        target_json_path, require_2526_cr_attestation=is_2526_data
    )
    if is_2526_data and target_run_event_pairs is None:
        # Bare event_ids without run_event_pairs on 25-26 CR: enforce strict single-run homogeneity!
        seen_runs_in: set[int] = set()
        for fp in input_files:
            m_r = re.search(r"Faser-Physics-(\d{6})-", posixpath.basename(_strip_xrootd_prefix(fp)))
            if m_r:
                seen_runs_in.add(int(m_r.group(1)))
        if explicit_coll:
            orig_pfc = Path(orig_cwd) / "PoolFileCatalog.xml"
            if orig_pfc.is_file():
                pfc_root = ET.parse(str(orig_pfc)).getroot()
                for pfn in pfc_root.iter("pfn"):
                    m_r = re.search(r"Faser-Physics-(\d{6})-", posixpath.basename(pfn.attrib.get("name", "")))
                    if m_r:
                        seen_runs_in.add(int(m_r.group(1)))
        if len(seen_runs_in) != 1:
            raise ValueError(
                f"FAIL-CLOSED 2526-CR MULTI-RUN GUARD: bare event_ids without run_event_pairs "
                f"requires exactly 1 input run, got runs={sorted(seen_runs_in)}!"
            )

    out_rich_abs = os.path.abspath(str(args.out_rich_root))
    Path(out_rich_abs).parent.mkdir(parents=True, exist_ok=True)
    audit_json_abs = os.path.abspath(str(args.audit_json)) if str(args.audit_json or "").strip() else ""

    work_dir = _stage_isolated_geomdb_cwd(
        geom_sqlite=str(args.geom_sqlite or ""),
        expected_dz_geo_mm=expected_dz_geo,
        explicit_collection=explicit_coll,
        orig_cwd=orig_cwd,
        mode=mode,
    )

    try:
        os.chdir(work_dir)

        from AthenaCommon.Configurable import Configurable
        Configurable.configurableRun3Behavior = True
        from AthenaCommon.Constants import INFO, VERBOSE
        from AthenaCommon.Logging import log
        from AthenaConfiguration.ComponentFactory import CompFactory
        from AthenaPython import PyAthena
        from CalypsoConfiguration.AllConfigFlags import initConfigFlags
        from CalypsoConfiguration.MainServicesConfig import MainServicesCfg
        from FaserActsGeometry.ActsGeometryConfig import ActsTrackingGeometryToolCfg
        from FaserActsGeometry.RotatedMaterialMap import verifyMaterialMapFrame
        from FaserActsKalmanFilter.CKF2Config import CKF2Cfg
        from FaserGeoModel.FaserGeoModelConfig import FaserGeometryCfg
        from MagFieldServices.MagFieldServicesConfig import MagneticFieldSvcCfg
        from TrackerSegmentFit.GhostBustersConfig import GhostBustersCfg
        from TrackerSegmentFit.TrackerSegmentFitConfig import SegmentFitAlgCfg

        verifyMaterialMapFrame(mat_map, geometry_rotation=True)

        log.info(
            "S235 stock-92edaf0d rich-ift driver: mode=%s geom=%s (%s, %s) dz_geo=%.3f mm "
            "dz_cool=%.3f mm ift_env=%.2f mm stock_lib=%s mat_map=%s",
            mode, args.geom, fver, gtag, expected_dz_geo, expected_dz_cool,
            ift_env_margin, stock_geom_lib, mat_map,
        )

        cf = initConfigFlags()
        cf.Input.Files = input_files
        cf.Input.isMC = is_mc
        cf.IOVDb.DatabaseInstance = "OFLP200" if is_mc else "CONDBR3"
        cf.Input.ProjectName = "data21" if is_xaod else "data20"
        cf.Common.isOnline = False
        cf.Beam.NumberOfCollisions = 0.0
        cf.GeoModel.FaserVersion = fver
        cf.IOVDb.GlobalTag = gtag
        cf.Detector.GeometryFaserSCT = True
        if fver == "FASERNU-05":
            cf.Detector.GeometryFaserPixel = True

        # ByteStream SkipEvents > 1 bug workaround: Selector SkipEvents=0 + S235ByteStreamSkipFilter!
        bs_skip_events = int(args.skip) if is_raw25 else 0
        if is_raw25:
            cf.Exec.SkipEvents = 0
            cf.Exec.MaxEvents = (bs_skip_events + int(args.nevents)) if int(args.nevents) >= 0 else -1
        else:
            cf.Exec.SkipEvents = int(args.skip)
            cf.Exec.MaxEvents = int(args.nevents)

        # Exact verified 92edaf0d Gaudi/Athena wiring
        cf.TrackingGeometry.GeometryRotation = True
        cf.FaserActs.TrackingPreset = "tuned"
        cf.TrackingGeometry.MaterialSource = mat_map

        if align_sqlite:
            cf.IOVDb.SqliteInput = align_sqlite
            cf.IOVDb.SqliteFolders = ALIGN_SQLITE_FOLDERS

        cf.Output.doWriteESD = False
        cf.addFlag("Output.doWritexAOD", False)
        if not is_mc:
            cf.Input.TypedCollections = []
            cf.Input.MetadataItems = []
        cf.lock()

        acc = MainServicesCfg(cf)
        if is_raw25:
            from FaserByteStreamCnvSvc.FaserByteStreamCnvSvcConfig import FaserByteStreamCnvSvcCfg
            acc.merge(FaserByteStreamCnvSvcCfg(cf))
            acc.getService("FaserEventSelector").SkipEvents = 0
        else:
            from AthenaPoolCnvSvc.PoolReadConfig import PoolReadCfg
            acc.merge(PoolReadCfg(cf))
            if explicit_coll:
                ev_sel = acc.getService("EventSelector")
                ev_sel.CollectionType = "ExplicitROOT"
                ev_sel.InputCollections = [f"PFN:{explicit_coll}"]
                acc.getService("AthenaPoolCnvSvc").InputPoolAttributes = [
                    "DatabaseName = '*'; ContainerName = 'CollectionTree'; TREE_CACHE = '0'"
                ]

        acc.merge(FaserGeometryCfg(cf))
        acc.merge(MagneticFieldSvcCfg(cf))

        if align_catalog:
            pool_svc = acc.getService("PoolSvc")
            align_cat_uri = f"xmlcatalog_file:{align_catalog}"
            cur_cats = list(pool_svc.ReadCatalog) if pool_svc.ReadCatalog else []
            if align_cat_uri not in cur_cats:
                pool_svc.ReadCatalog = cur_cats + [align_cat_uri]

        # Sequencer hierarchy: S235GatedSeq [ S235SkipSeq -> S235PreClusterSeq -> S235FilterSeq -> S235RecoSeq ]
        acc.addSequence(CompFactory.AthSequencer("S235GatedSeq", StopOverride=False), parentName="AthAlgSeq")
        acc.addSequence(CompFactory.AthSequencer("S235SkipSeq", StopOverride=False), parentName="S235GatedSeq")
        acc.addSequence(CompFactory.AthSequencer("S235PreClusterSeq", StopOverride=False), parentName="S235GatedSeq")
        acc.addSequence(CompFactory.AthSequencer("S235FilterSeq", StopOverride=False), parentName="S235GatedSeq")
        acc.addSequence(CompFactory.AthSequencer("S235RecoSeq", StopOverride=False), parentName="S235GatedSeq")

        if is_mc:
            truth_cnv = CompFactory.xAODMaker.xAODTruthCnvAlg(
                "xAODTruthCnvAlg",
                WriteTruthMetaData=False,
                AODContainerName="TruthEvent",
                EventInfo="McEventInfo",
            )
            acc.addEventAlgo(truth_cnv, sequenceName="S235PreClusterSeq")

        if is_mc or is_raw25:
            from TrackerPrepRawDataFormation.TrackerPrepRawDataFormationConfig import (
                FaserSCT_ClusterizationCfg,
            )
            clust_seq = "S235RecoSeq" if (is_raw25 and target_event_ids is not None) else "S235PreClusterSeq"
            acc.merge(
                FaserSCT_ClusterizationCfg(cf, DataObjectName="SCT_RDOs", checkBadChannels=True),
                sequenceName=clust_seq,
            )
            from TrackerSpacePointFormation.TrackerSpacePointFormationConfig import (
                TrackerSpacePointFinderCfg,
            )
            acc.merge(TrackerSpacePointFinderCfg(cf), sequenceName="S235RecoSeq")

        # Lean Quad-Reco inside S235RecoSeq
        k_segfit = "S235_SegmentFit"
        k_segs   = "S235_Segments"
        k_4f     = "S235_CKFTrackCollection"
        k_4b     = "S235_CKFTrackCollectionBackward"
        k_3f     = "S235_CKFTrackCollectionWithoutIFT"
        k_3b     = "S235_CKFTrackCollectionBackwardWithoutIFT"
        k_4m     = "S235_CKFTrackCollectionMerge"
        k_3m     = "S235_CKFTrackCollectionMergeWithoutIFT"

        acc.merge(
            SegmentFitAlgCfg(
                cf,
                ClustersName="SCT_ClusterContainer",
                OutputCollection=k_segfit,
                ReducedChi2Cut=25.0,
                SharedHitFraction=0.61,
                MinClustersPerFit=5,
                TanThetaXZCut=0.083,
            ),
            sequenceName="S235RecoSeq",
        )
        acc.merge(
            GhostBustersCfg(cf, TrackCollection=k_segfit, OutputCollection=k_segs),
            sequenceName="S235RecoSeq",
        )

        seed_kw = {"seedToolKwargs": {"TrackCollection": k_segs}}
        acc.merge(
            CKF2Cfg(
                cf, actsOutputTag="s235_4st_fwd", OutputCollection=k_4f,
                BackwardPropagation=False, noDiagnostics=True, **seed_kw,
            ),
            sequenceName="S235RecoSeq",
        )
        acc.merge(
            CKF2Cfg(
                cf, name="CKF_Back", actsOutputTag="s235_4st_bwd", OutputCollection=k_4b,
                BackwardPropagation=True, noDiagnostics=True, **seed_kw,
            ),
            sequenceName="S235RecoSeq",
        )
        acc.merge(
            CKF2Cfg(
                cf, name="CKF_woIFT", maskedLayers=[0, 1, 2, 3, 4, 5],
                actsOutputTag="s235_3st_fwd", OutputCollection=k_3f,
                BackwardPropagation=False, noDiagnostics=True, **seed_kw,
            ),
            sequenceName="S235RecoSeq",
        )
        acc.merge(
            CKF2Cfg(
                cf, name="CKF_Back_woIFT", maskedLayers=[0, 1, 2, 3, 4, 5],
                actsOutputTag="s235_3st_bwd", OutputCollection=k_3b,
                BackwardPropagation=True, noDiagnostics=True, **seed_kw,
            ),
            sequenceName="S235RecoSeq",
        )

        acc.addEventAlgo(
            CompFactory.MergeTracksAlg(
                "MergeTrackAlg_4ST",
                TrackCollectionForward=k_4f,
                TrackCollectionBackward=k_4b,
                MergeTrackCollection=k_4m,
            ),
            sequenceName="S235RecoSeq",
        )
        acc.addEventAlgo(
            CompFactory.MergeTracksAlg(
                "MergeTrackAlg_3ST",
                TrackCollectionForward=k_3f,
                TrackCollectionBackward=k_3b,
                MergeTrackCollection=k_3m,
            ),
            sequenceName="S235RecoSeq",
        )

        # Native C++ S233RichIftDumpAlg (Schema 23301) — ZERO Athena C++ rebuild!
        tg_acc, acts_tg_tool = ActsTrackingGeometryToolCfg(cf)
        acc.merge(tg_acc)

        # MUST be set AFTER all ActsTrackingGeometryToolCfg merges!
        tg_svc = acc.getService("FaserActsTrackingGeometrySvc")
        tg_svc.IFTLayerEnvelopeMarginMm = ift_env_margin

        # NOTE: FaserActsExtrapolationTool property spelling is InteractionMultiScatering (single 't')!
        extrap_mat = CompFactory.FaserActsExtrapolationTool(
            "S235ExtrapMatTool",
            FieldMode="FASER",
            MaxSteps=10000,
            TrackingGeometryTool=acts_tg_tool,
            InteractionMultiScatering=True,
            InteractionEloss=True,
            InteractionRecord=False,
        )
        extrap_nomat = CompFactory.FaserActsExtrapolationTool(
            "S235ExtrapNoMatTool",
            FieldMode="FASER",
            MaxSteps=10000,
            TrackingGeometryTool=acts_tg_tool,
            InteractionMultiScatering=False,
            InteractionEloss=False,
            InteractionRecord=False,
        )

        rich_alg = CompFactory.S233RichIftDumpAlg(
            "S233RichIftDumpAlg",
            OutputFile=out_rich_abs,
            IsMC=bool(is_mc),
            GeometryRotation=True,
            AlignedS233=bool((not is_mc) and bool(align_sqlite)),
            IsCleanAlignmentRaw=False,
            MaxTracksPerCollection=int(args.max_tracks_per_coll),
            RunIovId=int(args.run_iov_id),
            TrackCollectionKeys=[
                k_3m,
                "CKFTrackCollectionBackwardWithoutIFT",
                k_4f,
                k_4b,
                k_4m,
            ],
            OrigFallbackKey="CKFTrackCollectionWithoutIFT",
            TrackCollectionRotated=[0, 0, 0, 0, 0],
            ExtrapolationTool=extrap_mat,
            ExtrapolationToolNoMat=extrap_nomat,
        )
        acc.addEventAlgo(rich_alg, sequenceName="S235RecoSeq")

        # Register DBReplicaSvc SQLite mode for BOTH Data and MC!
        if any(svc.getName() == "DBReplicaSvc" for svc in acc.getServices()):
            replica_svc = acc.getService("DBReplicaSvc")
            replica_svc.COOLSQLiteVetoPattern = ""
            replica_svc.UseCOOLSQLite = True
            replica_svc.UseCOOLFrontier = False
            replica_svc.UseGeomSQLite = True
        else:
            acc.addService(
                CompFactory.DBReplicaSvc(
                    "DBReplicaSvc",
                    COOLSQLiteVetoPattern="",
                    UseCOOLSQLite=True,
                    UseCOOLFrontier=False,
                    UseGeomSQLite=True,
                )
            )

        event_loop = CompFactory.AthenaEventLoopMgr()
        event_loop.EventPrintoutInterval = 500
        acc.addService(event_loop)

        # CRITICAL: Call foreach_component("*") STRICTLY BEFORE adding any PyAthena.AthFilterAlgorithm!
        acc.foreach_component("*").OutputLevel = VERBOSE if args.verbose else INFO
        acc.foreach_component("*ClassID*").OutputLevel = INFO
        acc.getService("MessageSvc").Format = "% F%40W%S%7W%R%T %0W%M"

        class S235ByteStreamSkipFilter(PyAthena.AthFilterAlgorithm):
            def __init__(self, name: str = "S235ByteStreamSkipFilter", skip_events: int = 0):
                super(S235ByteStreamSkipFilter, self).__init__(name=name)
                self.skip_events = int(skip_events)
                self.n_seen = 0
                self.n_pass = 0

            def initialize(self):
                self.msg.info(f"S235ByteStreamSkipFilter initialized (skip_events={self.skip_events})")
                return PyAthena.StatusCode.Success

            def execute(self):
                self.n_seen += 1
                passed = self.n_seen > self.skip_events
                if passed:
                    self.n_pass += 1
                self.setFilterPassed(passed)
                return PyAthena.StatusCode.Success

            def finalize(self):
                self.msg.info(
                    f"S235ByteStreamSkipFilter: skipped {min(self.n_seen, self.skip_events)}, "
                    f"passed {self.n_pass}/{self.n_seen}"
                )
                return PyAthena.StatusCode.Success

        class S235TargetEventFilter(PyAthena.AthFilterAlgorithm):
            def __init__(
                self,
                name: str = "S235TargetEventFilter",
                targets: set[int] | None = None,
                target_pairs: set[tuple[int, int]] | None = None,
                max_run_inclusive: int | None = None,
                min_run_inclusive: int | None = None,
                excluded_runs: frozenset[int] = frozenset(),
            ):
                super(S235TargetEventFilter, self).__init__(name=name)
                self.targets = targets
                self.target_pairs = target_pairs
                self.max_run_inclusive = max_run_inclusive
                self.min_run_inclusive = min_run_inclusive
                self.excluded_runs = excluded_runs
                self.sg = None
                self.n_proc = 0
                self.n_pass = 0

            def initialize(self):
                self.sg = PyAthena.py_svc("StoreGateSvc")
                if self.sg is None:
                    return PyAthena.StatusCode.Failure
                nt = (
                    len(self.target_pairs)
                    if self.target_pairs is not None
                    else (len(self.targets) if self.targets is not None else -1)
                )
                self.msg.info(
                    f"S235TargetEventFilter initialized (n_targets={nt}, pair_mode={self.target_pairs is not None}, "
                    f"min_run={self.min_run_inclusive}, max_run={self.max_run_inclusive})"
                )
                return PyAthena.StatusCode.Success

            def execute(self):
                self.n_proc += 1
                ei = self.sg["EventInfo"]
                ev_run = int(ei.runNumber())
                if self.max_run_inclusive is not None and ev_run > self.max_run_inclusive:
                    self.msg.error(
                        f"FAIL-CLOSED RUNTIME BLINDING GUARD: run={ev_run} > max_run={self.max_run_inclusive}!"
                    )
                    self.setFilterPassed(False)
                    return PyAthena.StatusCode.Failure
                if self.min_run_inclusive is not None and ev_run < self.min_run_inclusive:
                    self.msg.error(
                        f"FAIL-CLOSED RUNTIME RUN GUARD: run={ev_run} < min_run={self.min_run_inclusive}!"
                    )
                    self.setFilterPassed(False)
                    return PyAthena.StatusCode.Failure
                if ev_run in self.excluded_runs:
                    self.msg.error(f"FAIL-CLOSED EXCLUDED RUN GUARD: run={ev_run}!")
                    self.setFilterPassed(False)
                    return PyAthena.StatusCode.Failure
                ev_num = int(ei.eventNumber())
                if self.target_pairs is not None:
                    passed = (ev_run, ev_num) in self.target_pairs
                elif self.targets is not None:
                    passed = ev_num in self.targets
                else:
                    passed = True
                if passed:
                    self.n_pass += 1
                self.setFilterPassed(passed)
                return PyAthena.StatusCode.Success

            def finalize(self):
                self.msg.info(f"S235TargetEventFilter: passed {self.n_pass}/{self.n_proc}")
                return PyAthena.StatusCode.Success

        class S235PreCkfGateFilter(PyAthena.AthFilterAlgorithm):
            def __init__(self, name: str = "S235PreCkfGateFilter", disable_gate: bool = False):
                super(S235PreCkfGateFilter, self).__init__(name=name)
                self.disable_gate = bool(disable_gate)
                self.sg = None
                self.sct_id = None
                self.n_proc = 0
                self.n_pass = 0

            def initialize(self):
                self.sg = PyAthena.py_svc("StoreGateSvc")
                det = PyAthena.py_svc("StoreGateSvc/DetectorStore")
                if self.sg is None or det is None:
                    return PyAthena.StatusCode.Failure
                self.sct_id = det["FaserSCT_ID"]
                if self.sct_id is None:
                    return PyAthena.StatusCode.Failure
                return PyAthena.StatusCode.Success

            def execute(self):
                self.n_proc += 1
                if self.disable_gate:
                    passed = True
                else:
                    n_st = [0, 0, 0, 0]
                    try:
                        cont = self.sg["SCT_ClusterContainer"]
                        if cont is not None:
                            for coll in cont:
                                if coll is None:
                                    continue
                                st = int(self.sct_id.station(coll.identify()))
                                if 0 <= st < 4:
                                    n_st[st] += int(coll.size())
                    except Exception as exc:
                        self.msg.warning(f"S235PreCkfGateFilter: lookup error ({exc}); fail-open")
                        passed = True
                    else:
                        passed = (
                            n_st[1] >= 1 and n_st[2] >= 1 and n_st[3] >= 1
                            and (n_st[1] + n_st[2] + n_st[3]) >= 6
                        )
                if passed:
                    self.n_pass += 1
                self.setFilterPassed(passed)
                return PyAthena.StatusCode.Success

            def finalize(self):
                frac = (100.0 * self.n_pass / self.n_proc) if self.n_proc > 0 else 0.0
                self.msg.info(f"S235PreCkfGateFilter: passed {self.n_pass}/{self.n_proc} ({frac:.2f}%)")
                return PyAthena.StatusCode.Success

        if bs_skip_events > 0:
            acc.addEventAlgo(
                S235ByteStreamSkipFilter("S235ByteStreamSkipFilter", skip_events=bs_skip_events),
                sequenceName="S235SkipSeq",
            )

        target_filter = None
        if target_event_ids is not None or target_run_event_pairs is not None or is_xaod:
            min_r = RAW25_MIN_WAVE_RANGE_RUN if is_raw25 else (UNBLINDED_MAX_RUN + 1 if mode == "data_xaod_2526_cr" else None)
            max_r = UNBLINDED_MAX_RUN if mode == "data_xaod_2224" else None
            excl_r = frozenset({EXCLUDED_RUN_8248}) if mode == "data_xaod_2224" else frozenset()
            target_filter = S235TargetEventFilter(
                "S235TargetEventFilter",
                targets=target_event_ids,
                target_pairs=target_run_event_pairs,
                max_run_inclusive=max_r,
                min_run_inclusive=min_r,
                excluded_runs=excl_r,
            )
            acc.addEventAlgo(target_filter, sequenceName="S235FilterSeq")
        else:
            acc.addEventAlgo(
                S235PreCkfGateFilter("S235PreCkfGateFilter", disable_gate=bool(args.disable_pre_ckf_gate)),
                sequenceName="S235FilterSeq",
            )

        sc = acc.run()
        wall_s = time.monotonic() - t0
        log.info("S235 rich-ift (%s) finished in %.2f s (success=%s)", mode, wall_s, sc.isSuccess())
        if not sc.isSuccess():
            return 1
        n_target_expected = (
            len(target_run_event_pairs)
            if target_run_event_pairs is not None
            else (len(target_event_ids) if target_event_ids is not None else None)
        )
        if explicit_coll and n_target_expected is not None and target_filter is not None:
            max_ev_i = int(args.nevents)
            avail = max(0, n_target_expected - max(0, int(args.skip)))
            expected_pass = avail if max_ev_i < 0 else min(avail, max_ev_i)
            if int(target_filter.n_pass) != expected_pass:
                raise RuntimeError(
                    f"EXPLICIT_COLLECTION RECALL MISMATCH: passed={target_filter.n_pass} "
                    f"!= expected={expected_pass} (len_targets={n_target_expected}, skip={args.skip})"
                )
        if not Path(out_rich_abs).is_file():
            log.error("S235 rich-ift succeeded but output file missing: %s", out_rich_abs)
            return 2

        # Post-run fail-closed wafer-frame z_St0 audit!
        wafer_tol = (
            float(args.wafer_z_tol_mm)
            if args.wafer_z_tol_mm is not None
            else (0.15 if align_sqlite else 1.0e-3)
        )
        wf_audit = verify_output_wafer_frames_z_st0(
            out_rich_abs,
            expected_dz_geo_mm=expected_dz_geo,
            expected_dz_cool_mm=expected_dz_cool,
            tol_mm=wafer_tol,
        )
        log.info(
            "S235 wafer-frame z_St0 audit PASSED: expected=%.4f mm, max_abs_err=%.6f mm (tol=%.4f mm), n_ev=%d",
            wf_audit["expected_z_st0_mm"], wf_audit["max_abs_err_mm"], wafer_tol, wf_audit["n_events"],
        )
        if audit_json_abs:
            _write_json_atomic(
                Path(audit_json_abs),
                {
                    "status": "ok",
                    "input_mode": mode,
                    "geom": args.geom,
                    "faser_version": fver,
                    "global_tag": gtag,
                    "stock_geom_lib": stock_geom_lib,
                    "expected_dz_geo_mm": expected_dz_geo,
                    "expected_dz_cool_mm": expected_dz_cool,
                    "ift_env_margin_mm": ift_env_margin,
                    "material_map": mat_map,
                    "blinding_guard_version": REQUIRED_GUARD_VERSION,
                    "data_2526_sr_rows": 0,
                    "wall_s": round(wall_s, 3),
                    "wafer_audit": wf_audit,
                },
            )
        return 0
    finally:
        try:
            os.chdir(orig_cwd)
        except OSError:
            pass
        shutil.rmtree(work_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 3. CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Stage 235 Pure Stock-92edaf0d Env C Rich-IFT Reco Driver (Schema 23301)"
    )
    ap.add_argument(
        "--input-mode",
        required=True,
        choices=["data_xaod_2224", "data_xaod_2526_cr", "data_raw25_cr", "mc_rdo"],
    )
    ap.add_argument("--geom", required=True, help="TI12{Data,MC}{03,04,05,CaloNu}")
    ap.add_argument("--cond", default="", help="Optional GlobalTag override")
    ap.add_argument(
        "--geom-sqlite",
        "--geomdb-sqlite",
        dest="geom_sqlite",
        default="",
        help="Patched geomDB_sqlite staged in isolated $TMPDIR/data/geomDB/geomDB_sqlite iff dz_geo != 0",
    )
    ap.add_argument("--expected-dz-geo-mm", type=float, default=-27.0)
    ap.add_argument("--expected-dz-cool-mm", type=float, default=0.0)
    ap.add_argument(
        "--wafer-z-tol-mm",
        type=float,
        default=None,
        help="Override post-run wafer z_St0 audit tolerance [mm] (default: 1e-3 unaligned, 0.15 aligned)",
    )
    ap.add_argument(
        "--material-map",
        default="",
        help="Uncompressed Mode-1 rotated JSON material map (24-surf FASERNU-04 or 25-surf FASERNU-05)",
    )
    ap.add_argument("--ift-env-margin-mm", type=float, default=7.0)
    ap.add_argument("--align-sqlite", default="", help="Optional COOL /Tracker/Align SQLite DB")
    ap.add_argument("--align-catalog", default="", help="Optional POOL XML catalog for align-sqlite")
    ap.add_argument("--allow-mc-align-sqlite", action="store_true")
    ap.add_argument("--fieldmap-datapath", default="", help="Optional ext260 (105x105) DATAPATH")
    ap.add_argument("--explicit-collection", default="", help="ExplicitROOT POOLCollectionTree ROOT file")
    ap.add_argument("--target-events-json", default="", help="Target event-ID JSON (MANDATORY with v3.2 0-SR attestation for 25-26 CR)")
    ap.add_argument("--inputs", nargs="*", default=[], help="Input xAOD / RDO / raw ByteStream files")
    ap.add_argument("--out-rich-root", default="s235_rich_ift_raw.root", help="Output Schema 23301 raw ROOT file")
    ap.add_argument("--audit-json", default="", help="Optional atomic post-run audit JSON")
    ap.add_argument("--run-iov-id", type=int, default=0)
    ap.add_argument("--max-tracks-per-coll", type=int, default=12)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--nevents", type=int, default=-1)
    ap.add_argument("--disable-pre-ckf-gate", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    return ap


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()
    return run_retrack_rich_ift(args)


if __name__ == "__main__":
    raise SystemExit(main())
