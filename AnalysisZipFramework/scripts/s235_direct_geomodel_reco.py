#!/usr/bin/env python3
"""
s235_direct_geomodel_reco.py — Stage 235 Track 2 Native Stock Calypso 92edaf0d Env C
Athena Direct-GeoModel Reconstruction Driver (Reusing Compiled `build_s234_athena/run`,
`S234GeoModelStudyAlg`, Schema 23401 — ZERO Athena C++ Rebuild!).

Supported `--input-mode` values:
  - clean_align_raw  : Official Commissioning `CleanAlignment3ST/{008294,011705,016661}`
                       ByteStream (0 SR) -> clusterization + gate + quad-reco + pre-refit
                       shadow + `S234GeoModelStudyAlg`.
  - data_raw25       : 2025 raw ByteStream (`run >= 19635`, CR-only `stream_tag in {2, 3}`,
                       0 SR) -> `TI12Data05` + Mode-1 25-surf `FASERNU-05` rotated matmap
                       + `NoRedQBlindingGuard-v3.2` fail-closed target JSON -> quad-reco +
                       `S234GeoModelStudyAlg`.
  - data_xaod_2526_cr: 2026 CR (`run >= 21500`, `stream_tag in {2, 3}`, 0 SR) official
                       xAOD (`/eos/experiment/faser/rec/2026/p0015/...`) -> mandatory
                       `NoRedQBlindingGuard-v3.2` attested `--target-events-json`
                       (`data_2526_sr_rows == 0`, `allowed_stream_tags <= {2, 3}`),
                       blocklist for corrupt `Faser-Physics-022311-00082-p0015-xAOD.root`
                       & `Faser-Physics-015024-00309-r0022-xAOD.root`, `TI12Data05` +
                       25-surf `FASERNU-05` rotated matmap + `/SCT/DAQ/NoisyStrips` +
                       `S235TargetEventFilter` + quad-reco + `S234GeoModelStudyAlg`.
  - mc_rdo           : Digitized MC RDO (`mc_lowp` 10/30/logE, `3B-FullDet`, `3B-TargetExit`)
                       -> truth conversion + clusterization + gate + quad-reco +
                       `S234GeoModelStudyAlg`.

Hard Stage 235 Invariants (`arch_plan_stage235.md` §§1.2, 2 [Track 2], 5.2 E-T2):
  1. All 8 single-thread CPU env vars pinned to `"1"` BEFORE importing any numerical module.
  2. 100% pure stock `round2_validation_92edaf0d/install/lib/libFaserActsGeometryLib.so`
     (`ExpectStockGeomLib = True`, `S233_ACTS_IFT_ZSHIFT_MM` unset, `LD_PRELOAD` clean).
  3. Direct GeoModel `dz_geo` injected via isolated `$TMPDIR/data/geomDB/geomDB_sqlite`
     ONLY when `abs(expected_dz_geo_mm) > 1e-6`, and guaranteed ABSENT when `<= 1e-6`.
  4. `FaserActsTrackingGeometrySvc.IFTLayerEnvelopeMarginMm` set STRICTLY AFTER all
     `ActsTrackingGeometryToolCfg` & `CKF2Cfg` merges; valid range `[0.0, 9.0]` mm, default `7.0`.
  5. `acc.foreach_component("*").OutputLevel` set STRICTLY BEFORE adding any
     `PyAthena.AthFilterAlgorithm`.
  6. `cf.IOVDb.SqliteFolders = ("/Tracker/Align",)` hashable 1-tuple; `DBReplicaSvc` in SQLite
     mode for BOTH Data and MC; `SkipEvents = 0` + `S235ByteStreamSkipFilter` for ByteStream.
  7. `TrackCollectionRotated = [0, 0, 0, 0, 0]` (`92edaf0d` Option A physical `Trk::Track`),
     `Output.doWritexAOD = False`, and fail-closed `NoRedQBlindingGuard-v3.2` attestation.
"""

from __future__ import annotations

import os

# Pin ALL 8 single-thread CPU env vars BEFORE importing numpy/scipy/ROOT/Athena!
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
from pathlib import Path
import posixpath
import re
import shutil
import tempfile
import time
import xml.etree.ElementTree as ET


# ---------------------------------------------------------------------------
# 1. Locked Stage 235 Constants & Fail-Closed Guards
# ---------------------------------------------------------------------------

_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else _THIS_FILE.parent

BLINDING_GUARD_VERSION = "NoRedQBlindingGuard-v3.2"
ALLOWED_2526_CR_STREAM_TAGS: frozenset[int] = frozenset({2, 3})

DEFAULT_MATERIAL_MAP_FNU04 = str(
    _REPO_ROOT / "workbook" / "stage235_study" / "geom_align" / "matmaps" / "matmap_fasernu04_dz_0000.json"
)
FALLBACK_MATERIAL_MAP_FNU04 = str(
    _REPO_ROOT / "workbook" / "stage234_study" / "geom_align" / "matmaps" / "matmap_fasernu04_dz_0000.json"
)
DEFAULT_MATERIAL_MAP_FNU05 = str(
    _REPO_ROOT / "workbook" / "stage235_study" / "geom_align" / "matmaps" / "matmap_fasernu05_dz_0000.json"
)
FALLBACK_MATERIAL_MAP_FNU05 = str(
    _REPO_ROOT / "workbook" / "stage234_study" / "geom_align" / "matmaps" / "matmap_fasernu05_dz_0000.json"
)

# Hashable 1-tuple required by Athena 24.0.41 IOVDbSvcConfig.getSqliteContent (@functools.cache)
ALIGN_SQLITE_FOLDERS: tuple[str, ...] = ("/Tracker/Align",)

# Run boundaries
UNBLINDED_MAX_RUN = 17230
EXCLUDED_RUN_8248 = 8248
RAW25_MIN_WAVE_RANGE_RUN = 19635
DATA26_CR_DEFAULT_MIN_RUN = 21500

# Strictly whitelisted Commissioning CleanAlignment3ST runs (<= 17230, 0 SR)
CLEAN_ALIGN_ALLOWED_RUNS: frozenset[int] = frozenset({8294, 11705, 16661})
CLEAN_ALIGN_EXPECTED_GEOM_COND: dict[int, tuple[str, str]] = {
    8294: ("TI12Data03", "OFLCOND-FASER-04"),
    11705: ("TI12Data04", "OFLCOND-FASER-06"),
    16661: ("TI12Data04", "OFLCOND-FASER-06"),
}
CLEAN_ALIGN_ALLOWED_PREFIXES: tuple[str, ...] = (
    "/eos/project/f/faser-commissioning/Tracking/CleanAlignment3ST/",
)

# Verified corrupt / offline official EOS rec/ xAODs (hard blocklist!)
KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS: frozenset[str] = frozenset(
    {
        "Faser-Physics-022311-00082-p0015-xAOD.root",
        "Faser-Physics-015024-00309-r0022-xAOD.root",
    }
)

# Stock 92edaf0d default authentication directory for CORAL dblookup.xml
DEFAULT_CALYPSO_92EDAF0D_INSTALL = Path(
    "/eos/home-x/xcheng/FASER/geoRotation_test_results/"
    "sazhang_combined_mr/round2_validation_92edaf0d/install"
)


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
    trimmed = head[3:] if head.startswith(b"\xef\xbb\xbf") else head
    trimmed = trimmed.lstrip(b" \t\r\n")
    if not trimmed or trimmed[:1] not in (b"{", b"["):
        raise ValueError(f"FAIL-CLOSED MATERIAL MAP CHECK: {mat_map_path!r} is not valid JSON")
    return os.path.abspath(str(p))


def _assert_exact_zero_int(val: object, key: str, source: str) -> None:
    if isinstance(val, bool) or not isinstance(val, int) or val != 0:
        raise ValueError(
            f"FAIL-CLOSED BLINDING GUARD [{source}]: {key}={val!r} MUST be exact integer 0!"
        )


def validate_and_load_target_events_json(
    target_events_json: str,
    *,
    require_2526_cr_attestation: bool,
) -> tuple[set[int] | None, set[tuple[int, int]] | None, dict[str, object]]:
    """Load and validate `--target-events-json`.

    When `require_2526_cr_attestation=True` (mandatory for `data_xaod_2526_cr` and `data_raw25`),
    enforces fail-closed `NoRedQBlindingGuard-v3.2` attestation:
      - JSON root MUST be a dict
      - `"blinding_guard_version" == "NoRedQBlindingGuard-v3.2"`
      - `"data_2526_sr_rows" == 0` (exact int 0)
      - `"blinding_leaked_data_2526"` (if present) == 0 (exact int 0)
      - `"allowed_stream_tags"` non-empty list, strict subset of `{2, 3}` (exact ints)
      - Non-empty `"event_ids"` and/or `"run_event_pairs"` (`[[run, event_id], ...]`),
        and if per-event stream_tag metadata is embedded, every row MUST have `stream_tag in {2, 3}`!
    """
    if not target_events_json:
        if require_2526_cr_attestation:
            raise ValueError(
                "FAIL-CLOSED NoRedQBlindingGuard-v3.2: 2025-2026 CR modes REQUIRE "
                "--target-events-json with 0-SR attestation!"
            )
        return None, None, {}

    p = Path(target_events_json)
    if not p.is_file():
        raise FileNotFoundError(f"Missing --target-events-json file: {target_events_json}")

    raw_t = json.loads(p.read_text(encoding="utf-8"))
    meta: dict[str, object] = {}

    if require_2526_cr_attestation:
        if not isinstance(raw_t, dict):
            raise ValueError(
                f"FAIL-CLOSED NoRedQBlindingGuard-v3.2 [{p}]: 2025-2026 CR target JSON MUST be a "
                f"JSON object carrying attestation metadata, got {type(raw_t).__name__}!"
            )
        gv = raw_t.get("blinding_guard_version")
        if gv != BLINDING_GUARD_VERSION:
            raise ValueError(
                f"FAIL-CLOSED NoRedQBlindingGuard-v3.2 [{p}]: blinding_guard_version={gv!r} "
                f"!= {BLINDING_GUARD_VERSION!r}!"
            )
        _assert_exact_zero_int(raw_t.get("data_2526_sr_rows"), "data_2526_sr_rows", str(p))
        if "blinding_leaked_data_2526" in raw_t:
            _assert_exact_zero_int(
                raw_t.get("blinding_leaked_data_2526"), "blinding_leaked_data_2526", str(p)
            )
        allowed_tags = raw_t.get("allowed_stream_tags")
        if not isinstance(allowed_tags, list) or len(allowed_tags) == 0:
            raise ValueError(
                f"FAIL-CLOSED NoRedQBlindingGuard-v3.2 [{p}]: allowed_stream_tags MUST be a "
                f"non-empty list subset of {{2, 3}}, got {allowed_tags!r}!"
            )
        tag_set: set[int] = set()
        for t_item in allowed_tags:
            if isinstance(t_item, bool) or not isinstance(t_item, int) or t_item not in ALLOWED_2526_CR_STREAM_TAGS:
                raise ValueError(
                    f"FAIL-CLOSED NoRedQBlindingGuard-v3.2 [{p}]: forbidden stream_tag {t_item!r} "
                    f"in allowed_stream_tags (must be subset of {{2, 3}})!"
                )
            tag_set.add(t_item)
        meta = {
            "blinding_guard_version": gv,
            "data_2526_sr_rows": 0,
            "allowed_stream_tags": sorted(tag_set),
        }

    event_ids: set[int] | None = None
    run_event_pairs: set[tuple[int, int]] | None = None

    if isinstance(raw_t, dict):
        if "run_event_pairs" in raw_t and raw_t["run_event_pairs"] is not None:
            pairs_raw = raw_t["run_event_pairs"]
            if not isinstance(pairs_raw, list):
                raise ValueError(f"Malformed run_event_pairs in {p}")
            if len(pairs_raw) > 0:
                run_event_pairs = set()
                for item in pairs_raw:
                    if isinstance(item, dict):
                        if require_2526_cr_attestation and "stream_tag" in item:
                            st_v = item["stream_tag"]
                            if isinstance(st_v, bool) or not isinstance(st_v, int) or st_v not in tag_set:
                                raise ValueError(
                                    f"FAIL-CLOSED NoRedQBlindingGuard-v3.2 [{p}]: row stream_tag={st_v!r} "
                                    f"not in attested allowed_stream_tags {sorted(tag_set)}!"
                                )
                        r_v, e_v = int(item["run"]), int(item["event_id"])
                    elif isinstance(item, (list, tuple)) and len(item) >= 2:
                        if require_2526_cr_attestation and len(item) >= 3:
                            st_v = item[2]
                            if isinstance(st_v, bool) or not isinstance(st_v, int) or st_v not in tag_set:
                                raise ValueError(
                                    f"FAIL-CLOSED NoRedQBlindingGuard-v3.2 [{p}]: tuple stream_tag={st_v!r} "
                                    f"not in attested allowed_stream_tags {sorted(tag_set)}!"
                                )
                        r_v, e_v = int(item[0]), int(item[1])
                    else:
                        raise ValueError(f"Malformed run_event_pairs entry {item!r} in {p}")
                    if require_2526_cr_attestation and r_v <= UNBLINDED_MAX_RUN:
                        raise ValueError(
                            f"FAIL-CLOSED NoRedQBlindingGuard-v3.2 [{p}]: run={r_v} <= {UNBLINDED_MAX_RUN} in 2526 CR pairs!"
                        )
                    run_event_pairs.add((r_v, e_v))

        if "event_ids" in raw_t and raw_t["event_ids"] is not None:
            eids_raw = raw_t["event_ids"]
            if not isinstance(eids_raw, list):
                raise ValueError(f"Malformed event_ids in {p}")
            if len(eids_raw) > 0:
                event_ids = set()
                for item in eids_raw:
                    if isinstance(item, dict):
                        if require_2526_cr_attestation:
                            if "stream_tag" in item:
                                st_v = item["stream_tag"]
                                if isinstance(st_v, bool) or not isinstance(st_v, int) or st_v not in tag_set:
                                    raise ValueError(
                                        f"FAIL-CLOSED NoRedQBlindingGuard-v3.2 [{p}]: event_ids row stream_tag={st_v!r} "
                                        f"not in attested allowed_stream_tags {sorted(tag_set)}!"
                                    )
                            if "run" in item and int(item["run"]) <= UNBLINDED_MAX_RUN:
                                raise ValueError(
                                    f"FAIL-CLOSED NoRedQBlindingGuard-v3.2 [{p}]: event_ids row run={item['run']} "
                                    f"<= {UNBLINDED_MAX_RUN}!"
                                )
                        event_ids.add(int(item["event_id"]))
                    else:
                        event_ids.add(int(item))
    elif isinstance(raw_t, list):
        if len(raw_t) > 0:
            event_ids = {int(x["event_id"]) if isinstance(x, dict) else int(x) for x in raw_t}
    else:
        raise ValueError(f"Unrecognized target-events JSON structure in {p}")

    if require_2526_cr_attestation:
        n_total = (len(run_event_pairs) if run_event_pairs else 0) + (len(event_ids) if event_ids else 0)
        if n_total == 0:
            raise ValueError(
                f"FAIL-CLOSED NoRedQBlindingGuard-v3.2 [{p}]: empty event_ids / run_event_pairs on 2526 CR!"
            )

    return event_ids, run_event_pairs, meta


def _validate_reco_inputs(
    mode: str,
    input_files: list[str],
    *,
    run_hint: int = 0,
    min_run_2526: int = DATA26_CR_DEFAULT_MIN_RUN,
) -> int | None:
    """Fail-closed input guard for clean_align_raw, data_raw25, data_xaod_2526_cr, and mc_rdo."""
    if not input_files:
        raise ValueError("At least one input file (--inputs) is required")

    if mode == "data_raw25":
        found_runs: list[int] = []
        if int(run_hint) > 0:
            found_runs.append(int(run_hint))
        for fp in input_files:
            local_p = _strip_xrootd_prefix(fp)
            m = re.search(r"Faser-Physics-(\d{6})-", posixpath.basename(local_p))
            if not m:
                raise ValueError(
                    f"FAIL-CLOSED RAW25 RANGE GUARD: input {fp!r} does not match "
                    f"'Faser-Physics-(\\d{{6}})-' (cannot verify run >= {RAW25_MIN_WAVE_RANGE_RUN})"
                )
            found_runs.append(int(m.group(1)))
        bad_runs = sorted({r for r in found_runs if r < RAW25_MIN_WAVE_RANGE_RUN})
        if not found_runs or bad_runs:
            raise ValueError(
                f"FAIL-CLOSED RAW25 RANGE GUARD: run(s) {bad_runs or found_runs} < "
                f"RAW25_MIN_WAVE_RANGE_RUN ({RAW25_MIN_WAVE_RANGE_RUN})!"
            )
        return None

    if mode == "data_xaod_2526_cr":
        eff_min_run = max(UNBLINDED_MAX_RUN + 1, int(min_run_2526))
        if int(run_hint) > 0 and int(run_hint) < eff_min_run:
            raise ValueError(
                f"FAIL-CLOSED 2026 CR XAOD GUARD: --run-iov-id {int(run_hint)} < min_run {eff_min_run}!"
            )
        bad_xaods: list[str] = []
        for fp in input_files:
            local_p = _strip_xrootd_prefix(fp)
            bn = posixpath.basename(local_p)
            if bn in KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS:
                bad_xaods.append(bn)
            m = re.search(r"Faser-Physics-(\d{6})-", bn)
            if not m:
                raise ValueError(
                    f"FAIL-CLOSED 2026 CR XAOD GUARD: input {bn!r} does not match "
                    f"'Faser-Physics-(\\d{{6}})-'!"
                )
            r_num = int(m.group(1))
            if r_num <= UNBLINDED_MAX_RUN or r_num < eff_min_run:
                raise ValueError(
                    f"FAIL-CLOSED 2026 CR XAOD GUARD: input {bn!r} has run {r_num} < {eff_min_run}!"
                )
        if bad_xaods:
            raise ValueError(
                f"FAIL-CLOSED CORRUPT XAOD BLOCKLIST: refusing known corrupt/offline xAOD(s): "
                f"{sorted(set(bad_xaods))}"
            )
        return None

    if mode == "clean_align_raw":
        found_runs = []
        if int(run_hint) > 0:
            found_runs.append(int(run_hint))
        allowed_real_prefixes = tuple(
            dict.fromkeys(
                list(CLEAN_ALIGN_ALLOWED_PREFIXES)
                + [
                    os.path.realpath(p.rstrip("/")) + "/"
                    for p in CLEAN_ALIGN_ALLOWED_PREFIXES
                    if os.path.exists(p.rstrip("/"))
                ]
            )
        )
        for fp in input_files:
            local_p = _strip_xrootd_prefix(fp)
            if "\x00" in local_p or not local_p.startswith("/") or ".." in local_p.split("/"):
                raise ValueError(f"FAIL-CLOSED CLEAN_ALIGNMENT GUARD: unsafe path {fp!r}")
            norm_p = posixpath.normpath(local_p)
            if not norm_p.startswith(CLEAN_ALIGN_ALLOWED_PREFIXES):
                raise ValueError(
                    f"FAIL-CLOSED CLEAN_ALIGNMENT GUARD: normalized input {norm_p!r} is outside "
                    f"{CLEAN_ALIGN_ALLOWED_PREFIXES!r}!"
                )
            if os.path.exists(norm_p):
                real_p = os.path.realpath(norm_p)
                if not real_p.startswith(allowed_real_prefixes):
                    raise ValueError(
                        f"FAIL-CLOSED CLEAN_ALIGNMENT GUARD: realpath {real_p!r} escapes "
                        f"{allowed_real_prefixes!r}!"
                    )
            m = re.search(r"Faser-Physics-(\d{6})-", posixpath.basename(norm_p))
            if not m:
                raise ValueError(f"FAIL-CLOSED CLEAN_ALIGNMENT GUARD: cannot parse 6-digit run from {fp!r}")
            r_num = int(m.group(1))
            if r_num > UNBLINDED_MAX_RUN:
                raise ValueError(
                    f"FAIL-CLOSED CLEAN_ALIGNMENT GUARD: run {r_num} > UNBLINDED_MAX_RUN ({UNBLINDED_MAX_RUN})!"
                )
            found_runs.append(r_num)
        uniq_runs = sorted(set(found_runs))
        bad_runs = [r for r in uniq_runs if (r > UNBLINDED_MAX_RUN or r not in CLEAN_ALIGN_ALLOWED_RUNS)]
        if not uniq_runs or bad_runs:
            raise ValueError(
                f"FAIL-CLOSED CLEAN_ALIGNMENT GUARD: run(s) {bad_runs or uniq_runs} not in "
                f"whitelisted CleanAlignment3ST runs {sorted(CLEAN_ALIGN_ALLOWED_RUNS)}!"
            )
        if len(uniq_runs) != 1:
            raise ValueError(
                f"FAIL-CLOSED CLEAN_ALIGNMENT GUARD: mixed runs {uniq_runs} across --inputs / --run-iov-id!"
            )
        return uniq_runs[0]

    if mode == "mc_rdo":
        forbidden_real_tokens = ("Faser-Physics-", "/raw/202", "/rec/202", "CleanAlignment")
        for fp in input_files:
            local_p = _strip_xrootd_prefix(fp)
            for tok in forbidden_real_tokens:
                if tok in local_p:
                    raise ValueError(
                        f"FAIL-CLOSED MC INPUT GUARD: mc_rdo input {fp!r} contains real-data token {tok!r}!"
                    )
    return None


def _audit_explicit_pool_catalog_2526_cr(pfc_path: Path, *, min_run: int) -> set[int]:
    """Fail-closed audit of every `<pfn>` inside PoolFileCatalog.xml for `data_xaod_2526_cr`.

    Returns the set of unique run numbers referenced by all `<pfn>` entries.
    """
    eff_min_run = max(UNBLINDED_MAX_RUN + 1, int(min_run))
    tree = ET.parse(str(pfc_path))
    root = tree.getroot()
    pfns = [el.attrib.get("name", "") for el in root.iter("pfn") if el.attrib.get("name", "").strip()]
    if not pfns:
        raise ValueError(f"FAIL-CLOSED 2026 CR POOL CATALOG GUARD: no <pfn> entries in {pfc_path}")
    runs_found: set[int] = set()
    for pfn in pfns:
        bn = posixpath.basename(_strip_xrootd_prefix(pfn))
        if bn in KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS:
            raise ValueError(
                f"FAIL-CLOSED CORRUPT XAOD BLOCKLIST: PoolFileCatalog.xml references corrupt xAOD {bn!r}"
            )
        m = re.search(r"Faser-Physics-(\d{6})-", bn)
        if not m:
            raise ValueError(
                f"FAIL-CLOSED 2026 CR POOL CATALOG GUARD: <pfn> {pfn!r} does not match 'Faser-Physics-(\\d{{6}})-'!"
            )
        r_num = int(m.group(1))
        if r_num < eff_min_run:
            raise ValueError(
                f"FAIL-CLOSED 2026 CR POOL CATALOG GUARD: <pfn> {bn!r} has run {r_num} < {eff_min_run}!"
            )
        runs_found.add(r_num)
    return runs_found


def _resolve_geom_and_cond(geom: str, is_mc: bool, cond_override: str) -> tuple[str, str]:
    """Map FASER geom tag -> (FaserVersion, GlobalTag) with fail-closed is_mc parity check."""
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


def _verify_clean_stock_92edaf0d_env() -> None:
    """Fail-closed guard guaranteeing 100% pure stock 92edaf0d libFaserActsGeometryLib.so."""
    amb_preload = os.environ.get("LD_PRELOAD", "")
    amb_low = amb_preload.lower()
    if ("faseractsgeometrylib" in amb_low) or ("c8b_preload" in amb_low) or ("s233" in amb_low):
        raise RuntimeError(
            f"FAIL-CLOSED STOCK GEOM LIB GUARD: ambient LD_PRELOAD={amb_preload!r} would override "
            f"stock 92edaf0d libFaserActsGeometryLib.so!"
        )
    os.environ.pop("S233_ACTS_IFT_ZSHIFT_MM", None)
    os.environ.pop("S233_ALLOW_REMAP_SKIP_PASSIVE", None)


def _ensure_first_coral_dblookup_maps_local_geomdb() -> bool:
    """Ensure the FIRST existing dblookup.xml on CORAL_DBLOOKUP_PATH maps FASERDD -> local geomDB_sqlite."""
    cand_auth_dirs: list[Path] = []
    cal_dir = os.environ.get("Calypso_DIR", "").strip()
    if cal_dir:
        cand_auth_dirs.append(Path(cal_dir) / "XML" / "FaserAuthentication")
    cand_auth_dirs.append(DEFAULT_CALYPSO_92EDAF0D_INSTALL / "XML" / "FaserAuthentication")

    def _first_xml_maps_local() -> tuple[Path | None, bool]:
        for d in [x for x in os.environ.get("CORAL_DBLOOKUP_PATH", "").split(":") if x]:
            cand = Path(d) / "dblookup.xml"
            if cand.is_file():
                tree = ET.parse(str(cand))
                root = tree.getroot()
                for ls in root.findall("logicalservice"):
                    if ls.attrib.get("name", "") == "FASERDD":
                        svcs = ls.findall("service")
                        if svcs and svcs[0].attrib.get("name", "").strip() == "sqlite_file:data/geomDB/geomDB_sqlite":
                            return cand, True
                        return cand, False
                return cand, False
        return None, False

    first_xml, ok = _first_xml_maps_local()
    if ok:
        return True

    # Prepend stock 92edaf0d XML/FaserAuthentication so local sqlite_file:data/geomDB/geomDB_sqlite is first
    for auth_dir in cand_auth_dirs:
        if (auth_dir / "dblookup.xml").is_file():
            cur = os.environ.get("CORAL_DBLOOKUP_PATH", "")
            os.environ["CORAL_DBLOOKUP_PATH"] = f"{auth_dir}:{cur}" if cur else str(auth_dir)
            _, ok2 = _first_xml_maps_local()
            if ok2:
                return True
    return False


def _stage_isolated_geomdb_cwd(
    *,
    geom_sqlite: str,
    expected_dz_geo_mm: float,
    explicit_collection: str,
    orig_cwd: str,
    is_xaod_2526_cr: bool,
    min_run_2526: int,
) -> str:
    """Create isolated per-job `$TMPDIR` CWD and stage `data/geomDB/geomDB_sqlite` fail-closed.

    - `abs(expected_dz_geo_mm) > 1e-6`: requires `--geom-sqlite`, ensures `CORAL_DBLOOKUP_PATH`
      resolves local `data/geomDB/geomDB_sqlite` first, and stages the SQLite into `$TMPDIR`.
    - `abs(expected_dz_geo_mm) <= 1e-6`: guarantees `<work_dir>/data/geomDB/geomDB_sqlite`
      DOES NOT EXIST so CORAL falls through cleanly to CVMFS `geomDB_sqlite`.
    """
    tmp_base = os.environ.get("TMPDIR") or "/tmp"
    if not os.path.isdir(tmp_base):
        tmp_base = "/tmp"
    work_dir = tempfile.mkdtemp(prefix=f"s235_reco_{os.getpid()}_", dir=tmp_base)

    dz_nonzero = abs(float(expected_dz_geo_mm)) > 1.0e-6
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
        dst_db = dst_dir / "geomDB_sqlite"
        shutil.copy2(src_db, dst_db)
        if not dst_db.is_file():
            shutil.rmtree(work_dir, ignore_errors=True)
            raise RuntimeError(f"Failed to stage isolated geomDB_sqlite at {dst_db}")
    else:
        if geomdb_clean:
            bn = Path(geomdb_clean).name
            if any(tok in bn for tok in ("dz_m", "dz_p", "dz_opt", "G4_2", "G4_3", "G4_4", "G4_5", "G4_6")):
                shutil.rmtree(work_dir, ignore_errors=True)
                raise ValueError(
                    f"FAIL-CLOSED GEOMDB GUARD: --expected-dz-geo-mm=0.0 combined with shifted "
                    f"--geom-sqlite={geomdb_clean!r}!"
                )
        if (Path(work_dir) / "data" / "geomDB" / "geomDB_sqlite").exists():
            shutil.rmtree(work_dir, ignore_errors=True)
            raise RuntimeError("Isolated dz=0 work_dir unexpectedly contains data/geomDB/geomDB_sqlite!")

    try:
        first_dblookup_ok = _ensure_first_coral_dblookup_maps_local_geomdb()
    except Exception:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise
    if dz_nonzero and not first_dblookup_ok:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise RuntimeError(
            "FAIL-CLOSED CORAL_DBLOOKUP_PATH GUARD: first dblookup.xml along CORAL_DBLOOKUP_PATH "
            "missing or does not map FASERDD first to sqlite_file:data/geomDB/geomDB_sqlite!"
        )

    if explicit_collection:
        orig_pfc = Path(orig_cwd) / "PoolFileCatalog.xml"
        if not orig_pfc.is_file():
            shutil.rmtree(work_dir, ignore_errors=True)
            raise FileNotFoundError(
                f"Missing PoolFileCatalog.xml in {orig_cwd!r} (required by --explicit-collection)"
            )
        if is_xaod_2526_cr:
            try:
                _audit_explicit_pool_catalog_2526_cr(orig_pfc, min_run=min_run_2526)
            except Exception:
                shutil.rmtree(work_dir, ignore_errors=True)
                raise
        shutil.copy2(orig_pfc, Path(work_dir) / "PoolFileCatalog.xml")

    return work_dir


# ---------------------------------------------------------------------------
# 2. Main Stage 235 Athena ComponentAccumulator Driver
# ---------------------------------------------------------------------------

def run_direct_geomodel_reco(args: argparse.Namespace) -> int:
    """Run Stage 235 single-pass quad-reco (+ optional pre-refit shadow) + S234GeoModelStudyAlg."""
    _verify_clean_stock_92edaf0d_env()

    t0 = time.monotonic()
    orig_cwd = os.getcwd()
    mode = str(args.input_mode)
    is_mc = (mode == "mc_rdo")
    is_xaod_2526_cr = (mode == "data_xaod_2526_cr")
    is_raw25 = (mode == "data_raw25")
    is_clean_align = (mode == "clean_align_raw")
    is_bytestream = is_raw25 or is_clean_align
    is_2526_cr = is_raw25 or is_xaod_2526_cr

    if int(args.skip) < 0:
        raise ValueError(f"--skip must be >= 0, got {args.skip}")
    if not (0 <= int(args.run_iov_id) <= 0xFFFFFFFF):
        raise ValueError(f"--run-iov-id must be in [0, 0xFFFFFFFF], got {args.run_iov_id}")
    expected_dz_geo = float(args.expected_dz_geo_mm)
    if not math.isfinite(expected_dz_geo) or expected_dz_geo < -100.0 or expected_dz_geo > 100.0:
        raise ValueError(
            f"--expected-dz-geo-mm must be finite in [-100.0, +100.0] mm, got {args.expected_dz_geo_mm!r}"
        )
    if not (0 <= int(args.config_id) <= 65535):
        raise ValueError(f"--config-id must be in [0, 65535], got {args.config_id}")
    if not (0 <= int(args.dataset_id) <= 65535):
        raise ValueError(f"--dataset-id must be in [0, 65535], got {args.dataset_id}")
    if not (0 <= int(args.sample_kind) <= 255):
        raise ValueError(f"--sample-kind must be in [0, 255], got {args.sample_kind}")
    if not (0 <= int(args.stream_tag) <= 255):
        raise ValueError(f"--stream-tag must be in [0, 255], got {args.stream_tag}")
    if not (0 <= int(args.era_id) <= 255):
        raise ValueError(f"--era-id must be in [0, 255], got {args.era_id}")
    if int(args.max_tracks_per_coll) <= 0:
        raise ValueError(f"--max-tracks-per-coll must be > 0, got {args.max_tracks_per_coll}")
    ift_env_margin = float(args.ift_env_margin_mm)
    if not math.isfinite(ift_env_margin) or ift_env_margin < 0.0 or ift_env_margin > 9.0:
        raise ValueError(
            f"--ift-env-margin-mm must be finite in [0.0, 9.0] mm (92edaf0d constraint), got {ift_env_margin}"
        )

    if is_2526_cr:
        if args.geom != "TI12Data05":
            raise ValueError(
                f"FAIL-CLOSED 2526 CR GEOM GUARD: {mode} requires --geom TI12Data05, got {args.geom!r}!"
            )
        if int(args.stream_tag) not in ALLOWED_2526_CR_STREAM_TAGS:
            raise ValueError(
                f"FAIL-CLOSED NoRedQBlindingGuard-v3.2: --stream-tag {int(args.stream_tag)} forbidden "
                f"on {mode} (ONLY CR tags {{2, 3}} allowed; SR=1 and CleanAlign=4 forbidden)!"
            )

    # Normalize `/eos/project-f/` -> `/eos/project/f/` and resolve local paths BEFORE chdir!
    input_files: list[str] = []
    for raw_fp in args.inputs:
        if not raw_fp:
            continue
        norm_fp = normalize_eos_input_url(raw_fp)
        if not norm_fp.startswith("root://"):
            norm_fp = os.path.abspath(norm_fp)
        input_files.append(norm_fp)

    min_run_2526 = max(UNBLINDED_MAX_RUN + 1, int(args.min_run_2526))
    clean_align_run = _validate_reco_inputs(
        mode,
        input_files,
        run_hint=int(args.run_iov_id or 0),
        min_run_2526=min_run_2526,
    )
    fver, gtag = _resolve_geom_and_cond(args.geom, is_mc, args.cond)

    if is_clean_align:
        if clean_align_run is None or clean_align_run not in CLEAN_ALIGN_EXPECTED_GEOM_COND:
            raise ValueError(f"FAIL-CLOSED CLEAN_ALIGNMENT GUARD: unexpected run {clean_align_run!r}")
        exp_geom, exp_gtag = CLEAN_ALIGN_EXPECTED_GEOM_COND[clean_align_run]
        if (args.geom, gtag) != (exp_geom, exp_gtag):
            raise ValueError(
                f"FAIL-CLOSED CLEAN_ALIGNMENT GUARD: run {clean_align_run:06d} requires "
                f"(geom={exp_geom!r}, cond={exp_gtag!r}), got (geom={args.geom!r}, cond={gtag!r})!"
            )

    # Resolve uncompressed rotated material map before chdir
    raw_mat_map = str(args.material_map or "").strip()
    if not raw_mat_map:
        if fver == "FASERNU-05":
            raw_mat_map = (
                DEFAULT_MATERIAL_MAP_FNU05
                if Path(DEFAULT_MATERIAL_MAP_FNU05).is_file()
                else FALLBACK_MATERIAL_MAP_FNU05
            )
        else:
            raw_mat_map = (
                DEFAULT_MATERIAL_MAP_FNU04
                if Path(DEFAULT_MATERIAL_MAP_FNU04).is_file()
                else FALLBACK_MATERIAL_MAP_FNU04
            )
    mat_map = _validate_uncompressed_json_material_map(raw_mat_map)

    # Resolve COOL /Tracker/Align SQLite + PoolFileCatalog pair before chdir
    align_sqlite = os.path.abspath(str(args.align_sqlite).strip()) if str(args.align_sqlite or "").strip() else ""
    align_catalog = os.path.abspath(str(args.align_catalog).strip()) if str(args.align_catalog or "").strip() else ""
    if bool(align_sqlite) != bool(align_catalog):
        raise ValueError("--align-sqlite and --align-catalog must be provided together (or both omitted)")
    if align_sqlite:
        if not Path(align_sqlite).is_file():
            raise FileNotFoundError(f"Missing --align-sqlite file: {align_sqlite}")
        if not Path(align_catalog).is_file():
            raise FileNotFoundError(f"Missing --align-catalog file: {align_catalog}")

    # Resolve ExplicitROOT collection and target-events JSON before chdir
    explicit_coll = (
        os.path.abspath(str(args.explicit_collection).strip())
        if str(args.explicit_collection or "").strip()
        else ""
    )
    if explicit_coll:
        if is_bytestream:
            raise ValueError(f"--explicit-collection is not supported in ByteStream mode {mode!r}")
        if not Path(explicit_coll).is_file():
            raise FileNotFoundError(f"Missing --explicit-collection file: {explicit_coll}")

    target_json_path = (
        os.path.abspath(str(args.target_events_json).strip())
        if str(args.target_events_json or "").strip()
        else ""
    )
    target_event_ids, target_run_event_pairs, target_meta = validate_and_load_target_events_json(
        target_json_path,
        require_2526_cr_attestation=is_2526_cr,
    )

    if is_2526_cr:
        allowed_tags_meta = target_meta.get("allowed_stream_tags", [])
        if not isinstance(allowed_tags_meta, list) or int(args.stream_tag) not in allowed_tags_meta:
            raise ValueError(
                f"FAIL-CLOSED NoRedQBlindingGuard-v3.2: CLI --stream-tag {int(args.stream_tag)} "
                f"is not in target JSON allowed_stream_tags={allowed_tags_meta!r}!"
            )
        unique_2526_runs: set[int] = set()
        for fp in input_files:
            m_r = re.search(r"Faser-Physics-(\d{6})-", posixpath.basename(_strip_xrootd_prefix(fp)))
            if m_r:
                unique_2526_runs.add(int(m_r.group(1)))
        if explicit_coll:
            orig_pfc_chk = Path(orig_cwd) / "PoolFileCatalog.xml"
            if not orig_pfc_chk.is_file():
                raise FileNotFoundError(
                    f"Missing PoolFileCatalog.xml in {orig_cwd!r} (required by --explicit-collection)"
                )
            unique_2526_runs.update(
                _audit_explicit_pool_catalog_2526_cr(orig_pfc_chk, min_run=min_run_2526)
            )
        if len(unique_2526_runs) > 1 and target_run_event_pairs is None:
            raise ValueError(
                f"FAIL-CLOSED NoRedQBlindingGuard-v3.2: multi-run 2526 CR job (runs={sorted(unique_2526_runs)}) "
                f"REQUIRES 'run_event_pairs' in --target-events-json (flat 'event_ids' forbidden to prevent "
                f"cross-run event-ID collisions)!"
            )

    out_root_abs = os.path.abspath(str(args.out_root))
    Path(out_root_abs).parent.mkdir(parents=True, exist_ok=True)

    work_dir = _stage_isolated_geomdb_cwd(
        geom_sqlite=str(args.geom_sqlite or ""),
        expected_dz_geo_mm=expected_dz_geo,
        explicit_collection=explicit_coll,
        orig_cwd=orig_cwd,
        is_xaod_2526_cr=is_xaod_2526_cr,
        min_run_2526=min_run_2526,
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
        from FaserSCT_ConditionsTools.FaserSCT_ConditionsSummaryToolConfig import (
            FaserSCT_ConditionsSummaryToolCfg,
        )
        from MagFieldServices.MagFieldServicesConfig import MagneticFieldSvcCfg
        from TrackerSegmentFit.GhostBustersConfig import GhostBustersCfg
        from TrackerSegmentFit.TrackerSegmentFitConfig import SegmentFitAlgCfg

        # Fail-closed rotated material map frame verification before startup
        verifyMaterialMapFrame(mat_map, geometry_rotation=True)

        log.info(
            "S235 stock-92edaf0d driver: mode=%s config=%d (%s) geom=%s (%s, %s) "
            "dz_geo=%.3f mm ift_env=%.2f mm preref=%s work_dir=%s mat_map=%s",
            mode, int(args.config_id), str(args.config_name), args.geom, fver, gtag,
            expected_dz_geo, ift_env_margin, bool(args.enable_preref_shadow),
            work_dir, mat_map,
        )

        cf = initConfigFlags()
        cf.Input.Files = input_files
        cf.Input.isMC = is_mc
        cf.IOVDb.DatabaseInstance = "OFLP200" if is_mc else "CONDBR3"
        cf.Input.ProjectName = "data21" if is_xaod_2526_cr else "data20"
        cf.Common.isOnline = False
        cf.Beam.NumberOfCollisions = 0.0
        cf.GeoModel.FaserVersion = fver
        cf.IOVDb.GlobalTag = gtag
        cf.Detector.GeometryFaserSCT = True
        if fver == "FASERNU-05":
            cf.Detector.GeometryFaserPixel = True

        # Workaround for stock 92edaf0d FaserEventSelectorByteStream nev=1 SkipEvents bug:
        # keep Selector SkipEvents = 0, set MaxEvents = skip + nevents, and skip inside S235ByteStreamSkipFilter!
        bs_skip_events = int(args.skip) if is_bytestream else 0
        if is_bytestream:
            cf.Exec.SkipEvents = 0
            cf.Exec.MaxEvents = (bs_skip_events + int(args.nevents)) if int(args.nevents) >= 0 else -1
        else:
            cf.Exec.SkipEvents = int(args.skip)
            cf.Exec.MaxEvents = int(args.nevents)

        # Mandatory native stock 92edaf0d flags
        cf.TrackingGeometry.GeometryRotation = True
        cf.FaserActs.TrackingPreset = "tuned"
        cf.TrackingGeometry.MaterialSource = mat_map

        # Collision-free COOL /Tracker/Align injection BEFORE cf.lock() (hashable 1-tuple!)
        if align_sqlite:
            cf.IOVDb.SqliteInput = align_sqlite
            cf.IOVDb.SqliteFolders = ALIGN_SQLITE_FOLDERS

        # Hard zero-xAOD output lock
        cf.Output.doWriteESD = False
        cf.addFlag("Output.doWritexAOD", False)
        if not is_mc:
            cf.Input.TypedCollections = []
            cf.Input.MetadataItems = []
        cf.lock()

        acc = MainServicesCfg(cf)
        if is_bytestream:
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

        # Append alignment POOL catalog AFTER PoolReadCfg & FaserGeometryCfg
        if align_catalog:
            pool_svc = acc.getService("PoolSvc")
            align_cat_uri = f"xmlcatalog_file:{align_catalog}"
            cur_cats = list(pool_svc.ReadCatalog) if pool_svc.ReadCatalog else []
            if align_cat_uri not in cur_cats:
                pool_svc.ReadCatalog = cur_cats + [align_cat_uri]

        # Explicit sequencer hierarchy: S235GatedSeq [ S235SkipSeq -> S235PreClusterSeq -> S235FilterSeq -> S235RecoSeq ]
        acc.addSequence(CompFactory.AthSequencer("S235GatedSeq", StopOverride=False), parentName="AthAlgSeq")
        acc.addSequence(CompFactory.AthSequencer("S235SkipSeq", StopOverride=False), parentName="S235GatedSeq")
        acc.addSequence(CompFactory.AthSequencer("S235PreClusterSeq", StopOverride=False), parentName="S235GatedSeq")
        acc.addSequence(CompFactory.AthSequencer("S235FilterSeq", StopOverride=False), parentName="S235GatedSeq")
        acc.addSequence(CompFactory.AthSequencer("S235RecoSeq", StopOverride=False), parentName="S235GatedSeq")

        # 1. Pre-Filter TruthCnv & Clusterization (ZERO scintillator/Calo reconstruction!)
        if is_mc:
            truth_cnv = CompFactory.xAODMaker.xAODTruthCnvAlg(
                "xAODTruthCnvAlg",
                WriteTruthMetaData=False,
                AODContainerName="TruthEvent",
                EventInfo="McEventInfo",
            )
            acc.addEventAlgo(truth_cnv, sequenceName="S235PreClusterSeq")

        if is_mc or is_bytestream:
            from TrackerPrepRawDataFormation.TrackerPrepRawDataFormationConfig import (
                FaserSCT_ClusterizationCfg,
            )
            # On data_raw25 with target event filter, defer clusterization into S235RecoSeq so non-CR events skip it
            has_targets = (target_event_ids is not None) or (target_run_event_pairs is not None)
            clust_seq = "S235RecoSeq" if (is_raw25 and has_targets) else "S235PreClusterSeq"
            acc.merge(
                FaserSCT_ClusterizationCfg(cf, DataObjectName="SCT_RDOs", checkBadChannels=True),
                sequenceName=clust_seq,
            )
            from TrackerSpacePointFormation.TrackerSpacePointFormationConfig import (
                TrackerSpacePointFinderCfg,
            )
            acc.merge(TrackerSpacePointFinderCfg(cf), sequenceName="S235RecoSeq")

        # 2. Production Quad-Reco inside S235RecoSeq with distinct S235_* StoreGate keys
        k_segfit = "S235_SegmentFit"
        k_segs = "S235_Segments"
        k_4f = "S235_CKFTrackCollection"
        k_4b = "S235_CKFTrackCollectionBackward"
        k_3f = "S235_CKFTrackCollectionWithoutIFT"
        k_3b = "S235_CKFTrackCollectionBackwardWithoutIFT"
        k_4m = "S235_CKFTrackCollectionMerge"
        k_3m = "S235_CKFTrackCollectionMergeWithoutIFT"
        k_4f_pre = "S235_CKFTrackCollection_PreRefit"
        k_4b_pre = "S235_CKFTrackCollectionBackward_PreRefit"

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

        # Shadow Pre-Refit CKF2 capture (stock 92edaf0d property-driven: MinMeasurements=999,
        # addFittedParamsToTrack=False -> 0-ULP perturbation to production CKF_4ST_{Fwd,Bwd,Bi}!)
        if bool(args.enable_preref_shadow):
            acc.merge(
                CKF2Cfg(
                    cf,
                    name="CKF_PreRefit_Fwd",
                    actsOutputTag="s235_preref_fwd",
                    OutputCollection=k_4f_pre,
                    BackwardPropagation=False,
                    addFittedParamsToTrack=False,
                    noDiagnostics=True,
                    **seed_kw,
                ),
                sequenceName="S235RecoSeq",
            )
            acc.getEventAlgo("CKF_PreRefit_Fwd").KalmanFitterTool1.MinMeasurements = 999

            acc.merge(
                CKF2Cfg(
                    cf,
                    name="CKF_PreRefit_Bwd",
                    actsOutputTag="s235_preref_bwd",
                    OutputCollection=k_4b_pre,
                    BackwardPropagation=True,
                    addFittedParamsToTrack=False,
                    noDiagnostics=True,
                    **seed_kw,
                ),
                sequenceName="S235RecoSeq",
            )
            acc.getEventAlgo("CKF_PreRefit_Bwd").KalmanFitterTool1.MinMeasurements = 999

            for prod_name in ("CKF2", "CKF_Back", "CKF_woIFT", "CKF_Back_woIFT"):
                prod_mm = int(acc.getEventAlgo(prod_name).KalmanFitterTool1.MinMeasurements)
                if prod_mm != 12:
                    raise RuntimeError(
                        f"FAIL-CLOSED SHADOW ISOLATION GUARD: production {prod_name}.KalmanFitterTool1."
                        f"MinMeasurements mutated to {prod_mm} (expected 12)!"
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

        # Native compiled S234GeoModelStudyAlg (build_s234_athena/run, Schema 23401, ZERO C++ rebuild!)
        tg_acc, acts_tg_tool = ActsTrackingGeometryToolCfg(cf)
        acc.merge(tg_acc)

        # CRITICAL ORDERING (Gate E-T2): Set IFTLayerEnvelopeMarginMm STRICTLY AFTER all
        # ActsTrackingGeometryToolCfg & CKF2Cfg merges!
        tg_svc = acc.getService("FaserActsTrackingGeometrySvc")
        tg_svc.IFTLayerEnvelopeMarginMm = ift_env_margin

        # Wire ISCT_ConditionsSummaryTool (/SCT/DAQ/NoisyStrips) for ALL modes including data_xaod_2526_cr!
        cond_tool = acc.popToolsAndMerge(
            FaserSCT_ConditionsSummaryToolCfg(cf, name="S235SCTCondSummaryTool")
        )

        # NOTE: FaserActsExtrapolationTool property spelling is `InteractionMultiScatering` (single 't')!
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

        study_alg = CompFactory.S234GeoModelStudyAlg(
            "S234GeoModelStudyAlg",
            OutputFile=out_root_abs,
            IsMC=bool(is_mc),
            GeometryRotation=True,
            ConfigId=int(args.config_id),
            ConfigName=str(args.config_name),
            ExpectedDzGeoMm=expected_dz_geo,
            IftEnvMarginMm=ift_env_margin,
            ExpectStockGeomLib=True,
            EnablePreRefitShadow=bool(args.enable_preref_shadow),
            IsCleanAlignmentRaw=bool(is_clean_align),
            RunIovId=int(args.run_iov_id),
            DatasetId=int(args.dataset_id),
            SampleKind=int(args.sample_kind),
            StreamTag=int(args.stream_tag),
            EraId=int(args.era_id),
            MaxTracksPerCollection=int(args.max_tracks_per_coll),
            TrackCollectionKeys=[
                k_3m,                  # coll 0: CKF_3ST
                k_4f,                  # coll 1: CKF_4ST_Fwd
                k_4b,                  # coll 2: CKF_4ST_Bwd
                k_4m,                  # coll 3: CKF_4ST_Bi
                "CKFTrackCollection",  # coll 4: Orig_4ST_Input (optional on data_xaod_2526_cr)
            ],
            # 92edaf0d Option A: ALL persisted Trk::Track collections are physical FASER!
            TrackCollectionRotated=[0, 0, 0, 0, 0],
            PreRefitFwdKey=k_4f_pre,
            PreRefitBwdKey=k_4b_pre,
            ExtrapolationTool=extrap_mat,
            ExtrapolationToolNoMat=extrap_nomat,
            ConditionsSummaryTool=cond_tool,
        )
        acc.addEventAlgo(study_alg, sequenceName="S235RecoSeq")

        # DBReplicaSvc SQLite mode for BOTH Data and MC SQLite overrides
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

        # CRITICAL ORDERING (Gate E-T2): Call foreach_component("*") STRICTLY BEFORE adding
        # ANY PyAthena.AthFilterAlgorithm!
        acc.foreach_component("*").OutputLevel = VERBOSE if args.verbose else INFO
        acc.foreach_component("*ClassID*").OutputLevel = INFO
        acc.getService("MessageSvc").Format = "% F%40W%S%7W%R%T %0W%M"

        # 3. Lightweight Filters (S235ByteStreamSkipFilter + S235TargetEventFilter / S235PreCkfGateFilter)
        class S235ByteStreamSkipFilter(PyAthena.AthFilterAlgorithm):
            """Workaround for stock 92edaf0d FaserEventSelectorByteStream nev=1 SkipEvents bug."""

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
            """Fail-closed event-ID / (run, event_id) & run-range blinding filter."""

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
                nt = len(self.targets) if self.targets is not None else -1
                np_cnt = len(self.target_pairs) if self.target_pairs is not None else -1
                self.msg.info(
                    f"S235TargetEventFilter initialized (n_targets={nt}, n_pairs={np_cnt}, "
                    f"min_run={self.min_run_inclusive}, max_run={self.max_run_inclusive})"
                )
                return PyAthena.StatusCode.Success

            def execute(self):
                self.n_proc += 1
                ei = self.sg["EventInfo"]
                ev_run = int(ei.runNumber())
                ev_num = int(ei.eventNumber())
                if self.max_run_inclusive is not None and ev_run > self.max_run_inclusive:
                    self.msg.error(
                        f"FAIL-CLOSED RUNTIME BLINDING GUARD: EventInfo.runNumber()={ev_run} > "
                        f"max_run_inclusive={self.max_run_inclusive}!"
                    )
                    self.setFilterPassed(False)
                    return PyAthena.StatusCode.Failure
                if self.min_run_inclusive is not None and ev_run < self.min_run_inclusive:
                    self.msg.error(
                        f"FAIL-CLOSED RUNTIME RUN GUARD: EventInfo.runNumber()={ev_run} < "
                        f"min_run_inclusive={self.min_run_inclusive}!"
                    )
                    self.setFilterPassed(False)
                    return PyAthena.StatusCode.Failure
                if ev_run in self.excluded_runs:
                    self.msg.error(
                        f"FAIL-CLOSED RUNTIME EXCLUDED RUN GUARD: EventInfo.runNumber()={ev_run} is excluded!"
                    )
                    self.setFilterPassed(False)
                    return PyAthena.StatusCode.Failure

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
            """Lossless pre-CKF SCT_ClusterContainer gate: nS1>=1 && nS2>=1 && nS3>=1 && sum>=6."""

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
                self.msg.info(f"S235PreCkfGateFilter initialized (disable_gate={self.disable_gate})")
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
                            n_st[1] >= 1
                            and n_st[2] >= 1
                            and n_st[3] >= 1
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

        # Add PyAthena filters STRICTLY AFTER foreach_component("*")
        if bs_skip_events > 0:
            acc.addEventAlgo(
                S235ByteStreamSkipFilter("S235ByteStreamSkipFilter", skip_events=bs_skip_events),
                sequenceName="S235SkipSeq",
            )

        target_filter = None
        if (target_event_ids is not None) or (target_run_event_pairs is not None) or is_xaod_2526_cr:
            min_r = None
            max_r = None
            if is_raw25:
                min_r = RAW25_MIN_WAVE_RANGE_RUN
            elif is_xaod_2526_cr:
                min_r = min_run_2526
            elif is_clean_align:
                max_r = UNBLINDED_MAX_RUN
            target_filter = S235TargetEventFilter(
                "S235TargetEventFilter",
                targets=target_event_ids,
                target_pairs=target_run_event_pairs,
                max_run_inclusive=max_r,
                min_run_inclusive=min_r,
                excluded_runs=frozenset({EXCLUDED_RUN_8248}) if not is_mc else frozenset(),
            )
            acc.addEventAlgo(target_filter, sequenceName="S235FilterSeq")
        else:
            acc.addEventAlgo(
                S235PreCkfGateFilter("S235PreCkfGateFilter", disable_gate=bool(args.disable_pre_ckf_gate)),
                sequenceName="S235FilterSeq",
            )

        sc = acc.run()
        wall_s = time.monotonic() - t0
        log.info(
            "S235 direct-geomodel-reco (%s, %s) finished in %.2f s (success=%s)",
            mode, str(args.config_name), wall_s, sc.isSuccess(),
        )
        if not sc.isSuccess():
            return 1
        if explicit_coll and target_filter is not None:
            n_req = (
                len(target_run_event_pairs)
                if target_run_event_pairs is not None
                else (len(target_event_ids) if target_event_ids is not None else 0)
            )
            if n_req > 0:
                max_ev_i = int(args.nevents)
                avail = max(0, n_req - max(0, int(args.skip)))
                expected_pass = avail if max_ev_i < 0 else min(avail, max_ev_i)
                if bool(args.allow_partial_slice):
                    if not (
                        0 < int(target_filter.n_pass) == int(target_filter.n_proc) <= expected_pass
                    ):
                        raise RuntimeError(
                            f"EXPLICIT_COLLECTION PARTIAL-SLICE RECALL MISMATCH: "
                            f"passed={target_filter.n_pass}, n_proc={target_filter.n_proc}, "
                            f"expected_pass_max={expected_pass} (n_req={n_req}, skip={args.skip})"
                        )
                elif int(target_filter.n_pass) != expected_pass:
                    raise RuntimeError(
                        f"EXPLICIT_COLLECTION RECALL MISMATCH: passed={target_filter.n_pass} "
                        f"!= expected={expected_pass} (n_req={n_req}, skip={args.skip}, n_proc={target_filter.n_proc})"
                    )
        if not Path(out_root_abs).is_file():
            log.error("S235 direct-geomodel-reco succeeded but output file missing: %s", out_root_abs)
            return 2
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
        description="Stage 235 Stock-92edaf0d Env C Direct GeoModel Reco Driver (Reuses S234GeoModelStudyAlg)"
    )
    ap.add_argument(
        "--input-mode",
        required=True,
        choices=["clean_align_raw", "data_raw25", "data_xaod_2526_cr", "mc_rdo"],
    )
    ap.add_argument("--config-id", type=int, default=0, help="Stage 235 config_id (0..65535)")
    ap.add_argument("--config-name", default="S235_SCHEME_B", help="Stage 235 config_name")
    ap.add_argument("--geom", required=True, help="TI12{Data,MC}{03,04,05,CaloNu}")
    ap.add_argument("--cond", default="", help="Optional GlobalTag override")
    ap.add_argument(
        "--geom-sqlite",
        "--geomdb-sqlite",
        dest="geom_sqlite",
        default="",
        help="Patched geomDB_sqlite path (staged in isolated $TMPDIR/data/geomDB/geomDB_sqlite ONLY when expected-dz-geo-mm != 0)",
    )
    ap.add_argument(
        "--expected-dz-geo-mm",
        type=float,
        default=0.0,
        help="Expected GeoModel Station-0 dz shift [mm] verified fail-closed in S234GeoModelStudyAlg::initialize()",
    )
    ap.add_argument(
        "--material-map",
        default="",
        help="Uncompressed Mode-1 rotated JSON material map (24-surf FASERNU-04 or 25-surf FASERNU-05)",
    )
    ap.add_argument(
        "--ift-env-margin-mm",
        type=float,
        default=7.0,
        help="FaserActsTrackingGeometrySvc.IFTLayerEnvelopeMarginMm [mm] in [0.0, 9.0] (default: 7.0)",
    )
    ap.add_argument("--align-sqlite", default="", help="Optional COOL /Tracker/Align SQLite DB")
    ap.add_argument("--align-catalog", default="", help="Optional POOL XML catalog for align-sqlite")
    ap.add_argument(
        "--enable-preref-shadow",
        dest="enable_preref_shadow",
        action="store_true",
        default=True,
        help="Enable shadow CKF_PreRefit_{Fwd,Bwd} (MinMeasurements=999, addFittedParamsToTrack=False)",
    )
    ap.add_argument(
        "--no-preref-shadow",
        dest="enable_preref_shadow",
        action="store_false",
        help="Disable shadow CKF_PreRefit_{Fwd,Bwd}",
    )
    ap.add_argument("--explicit-collection", default="", help="ExplicitROOT POOLCollectionTree ROOT file")
    ap.add_argument(
        "--allow-partial-slice",
        action="store_true",
        help="Allow ExplicitROOT partial slice recall (0 < n_pass == n_proc <= expected_pass) when corrupt segments were excluded",
    )
    ap.add_argument(
        "--target-events-json",
        default="",
        help="Target event-ID JSON (mandatory with NoRedQBlindingGuard-v3.2 0-SR attestation for data_raw25 & data_xaod_2526_cr)",
    )
    ap.add_argument(
        "--min-run-2526",
        type=int,
        default=DATA26_CR_DEFAULT_MIN_RUN,
        help="Minimum run number enforced on data_xaod_2526_cr (clamped >= 17231; default: 21500)",
    )
    ap.add_argument("--inputs", nargs="*", default=[], help="Input xAOD / RDO / ByteStream .raw files")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--nevents", type=int, default=-1)
    ap.add_argument("--out-root", default="s235_geomodel_study_raw.root", help="Output Schema 23401 ROOT file")
    ap.add_argument("--run-iov-id", type=int, default=0, help="Explicit run_iov_id (0 = EventInfo::runNumber())")
    ap.add_argument("--dataset-id", type=int, default=0, help="Dataset ID metadata")
    ap.add_argument("--sample-kind", type=int, default=0, help="Sample kind metadata")
    ap.add_argument("--stream-tag", type=int, default=0, help="Stream tag metadata (2/3 for 2526 CR, 4 for CleanAlign3ST)")
    ap.add_argument("--era-id", type=int, default=0, help="Era ID metadata")
    ap.add_argument("--max-tracks-per-coll", type=int, default=6, help="Max long S1&S2&S3 tracks per collection")
    ap.add_argument("--disable-pre-ckf-gate", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    return ap


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()
    return run_direct_geomodel_reco(args)


if __name__ == "__main__":
    raise SystemExit(main())
