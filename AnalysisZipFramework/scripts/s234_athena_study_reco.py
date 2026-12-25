#!/usr/bin/env python3
"""
s234_athena_study_reco.py — Stage 234 Native Stock Calypso 92edaf0d Env C Athena Driver.

Supports four reconstruction modes (`--input-mode`):
  - clean_align_raw : Official Commissioning `CleanAlignment3ST/{008294,011705,016661}` (unbiased)
                      & `CleanAlignment/{011705,016661}` (Wave-0 bias-proof) ByteStream ->
                      clusterization + gate + quad-reco + optional pre-refit shadow + `S234GeoModelStudyAlg`
  - data_raw25      : 2025 raw ByteStream (`run >= 19635`, CR-only `stream_tag == 3`, `0` SR) ->
                      TI12Data05 + FASERNU-05 Mode-1 25-surface JSON + quad-reco + `S234GeoModelStudyAlg`
  - data_xaod       : Era-A `data_2224` (`run <= 17230`) grouped target-event ExplicitROOT xAOD ->
                      quad-reco + `S234GeoModelStudyAlg` (with explicit `/SCT/DAQ/NoisyStrips` tool!)
  - mc_rdo          : Digitized low-p / wide-angle MC RDO -> clusterization + gate + quad-reco +
                      `S234GeoModelStudyAlg`

Hard Stage 234 Invariants (`arch_plan_stage234.md` §0, §2.2):
  1. Runs 100% on **stock unpatched `round2_validation_92edaf0d/install`** (`S234WorkDir` 2 targets ONLY:
     `TrkAlgorithms` + `S234GeoModelStudy`). ZERO `FaserActsGeometryLib` patch, ZERO `FaserActsKalmanFilter` patch!
  2. Direct GeoModel Station-0 `dz_geo` is injected via per-job isolated CWD `data/geomDB/geomDB_sqlite`
     (resolved first by `CORAL_DBLOOKUP_PATH/dblookup.xml`) ONLY when `abs(expected_dz_geo_mm) > 1e-6`,
     and guaranteed ABSENT when `expected_dz_geo_mm == 0.0` (forcing pure CVMFS `geomDB_sqlite`).
  3. Zero-rebuild `C8b` control reuses frozen ABI-identical `build_s233_athena/run/lib/libFaserActsGeometryLib.so`
     strictly via `--c8b-s233-zshift-preload` (`LD_PRELOAD` self-re-exec + `S233_ACTS_IFT_ZSHIFT_MM`) and is
     verified fail-closed by `S234GeoModelStudyAlg`'s C++ `dladdr` provenance audit (`is_stock_92edaf0d_geom_lib`).
  4. Shadow pre-refit CKF capture (`--enable-preref-shadow`, default True) instantiates `CKF_PreRefit_{Fwd,Bwd}`
     with `addFittedParamsToTrack=False` and `KalmanFitterTool1.MinMeasurements=999` (0-ULP impact on production!).
  5. Option A physical `Trk::Track` separation: `TrackCollectionRotated = [0, 0, 0, 0, 0]` passed to
     `S234GeoModelStudyAlg`, strictly separated from `GeometryRotation = True` active ACTS frame.
  6. XRootD URL normalization (`/eos/project-f/` -> `/eos/project/f/`), zero xAOD output (`Output.doWritexAOD=False`),
     strictly single-core (`OMP_NUM_THREADS=1`), and fail-closed `run <= 17230` guards on `clean_align_raw` & `data_xaod`.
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
import json
import math
from pathlib import Path
import posixpath
import re
import shutil
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

# ---------------------------------------------------------------------------
# 1. Locked Stage 234 Constants & Fail-Closed Guards
# ---------------------------------------------------------------------------

_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else _THIS_FILE.parent

DEFAULT_MATERIAL_MAP_FNU04 = str(
    _REPO_ROOT / "workbook" / "stage234_study" / "geom_align" / "matmaps" / "matmap_fasernu04_dz_0000.json"
)
FALLBACK_MATERIAL_MAP_FNU04 = str(
    _REPO_ROOT / "build_s233_athena" / "run" / "data"
    / "material-maps-fasernu04-complete-rotated-rowmajor.json"
)
DEFAULT_MATERIAL_MAP_FNU05 = str(
    _REPO_ROOT / "workbook" / "stage234_study" / "geom_align" / "matmaps" / "matmap_fasernu05_dz_0000.json"
)

# Hashable 1-tuple required by Athena 24.0.41 IOVDbSvcConfig.getSqliteContent (@functools.cache)
ALIGN_SQLITE_FOLDERS: tuple[str, ...] = ("/Tracker/Align",)

# Verified CVMFS /WAVE/DAQ/Range lower bound for 2025 raw ByteStream decoding & Era-A unblinded ceiling
RAW25_MIN_WAVE_RANGE_RUN = 19635
UNBLINDED_MAX_RUN = 17230
EXCLUDED_RUN_8248 = 8248

# Strictly whitelisted Commissioning CleanAlignment3ST & CleanAlignment runs (<= 17230, ZERO 2025-2026!)
CLEAN_ALIGN_ALLOWED_RUNS: frozenset[int] = frozenset({8294, 11705, 16661})
CLEAN_ALIGN_EXPECTED_GEOM_COND: dict[int, tuple[str, str]] = {
    8294: ("TI12Data03", "OFLCOND-FASER-04"),
    11705: ("TI12Data04", "OFLCOND-FASER-06"),
    16661: ("TI12Data04", "OFLCOND-FASER-06"),
}
CLEAN_ALIGN_ALLOWED_PREFIXES: tuple[str, ...] = (
    "/eos/project/f/faser-commissioning/Tracking/CleanAlignment3ST/",
    "/eos/project/f/faser-commissioning/Tracking/CleanAlignment/",
)

# Verified broken/offline official EOS rec/ xAODs
KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS: frozenset[str] = frozenset(
    {
        "Faser-Physics-022311-00082-p0015-xAOD.root",
        "Faser-Physics-015024-00309-r0022-xAOD.root",
    }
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
        # Canonical `root://<host>//eos/...` double-slash form for EOS paths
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
    """Fail-closed check: 92edaf0d FaserActsTrackingGeometrySvc rejects .json.gz with ATH_MSG_FATAL."""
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


def _validate_reco_inputs(mode: str, input_files: list[str], run_hint: int = 0) -> int | None:
    """Fail-closed input guard for clean_align_raw, data_raw25, data_xaod, and mc_rdo."""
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
                f"FAIL-CLOSED RAW25 RANGE GUARD: run(s) {bad_runs or found_runs} < RAW25_MIN_WAVE_RANGE_RUN "
                f"({RAW25_MIN_WAVE_RANGE_RUN}); CVMFS /WAVE/DAQ/Range has an IOV gap below 19635!"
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
                raise ValueError(
                    f"FAIL-CLOSED CLEAN_ALIGNMENT GUARD: unsafe/traversal input path {fp!r}"
                )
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
                raise ValueError(
                    f"FAIL-CLOSED CLEAN_ALIGNMENT GUARD: cannot parse 6-digit run from {fp!r}"
                )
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
                f"whitelisted Commissioning runs {sorted(CLEAN_ALIGN_ALLOWED_RUNS)}!"
            )
        if len(uniq_runs) != 1:
            raise ValueError(
                f"FAIL-CLOSED CLEAN_ALIGNMENT GUARD: single-run homogeneity violated; "
                f"got mixed runs {uniq_runs} across --inputs / --run-iov-id!"
            )
        return uniq_runs[0]

    if mode == "data_xaod":
        if int(run_hint) > 0:
            if int(run_hint) > UNBLINDED_MAX_RUN:
                raise ValueError(
                    f"FAIL-CLOSED ERA-A XAOD BLINDING GUARD: --run-iov-id {int(run_hint)} > "
                    f"UNBLINDED_MAX_RUN ({UNBLINDED_MAX_RUN})!"
                )
            if int(run_hint) == EXCLUDED_RUN_8248:
                raise ValueError(
                    f"FAIL-CLOSED ERA-A XAOD GUARD: --run-iov-id {EXCLUDED_RUN_8248} is excluded!"
                )
        bad_xaods = []
        for fp in input_files:
            local_p = _strip_xrootd_prefix(fp)
            bn = posixpath.basename(local_p)
            if bn in KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS:
                bad_xaods.append(bn)
            m = re.search(r"Faser-Physics-(\d{6})-", bn)
            if not m:
                raise ValueError(
                    f"FAIL-CLOSED ERA-A XAOD BLINDING GUARD: input {bn!r} does not match "
                    f"'Faser-Physics-(\\d{{6}})-' (cannot verify run <= {UNBLINDED_MAX_RUN})!"
                )
            r_num = int(m.group(1))
            if r_num > UNBLINDED_MAX_RUN:
                raise ValueError(
                    f"FAIL-CLOSED ERA-A XAOD BLINDING GUARD: input {bn!r} has run "
                    f"{r_num} > UNBLINDED_MAX_RUN ({UNBLINDED_MAX_RUN})!"
                )
            if r_num == EXCLUDED_RUN_8248:
                raise ValueError(
                    f"FAIL-CLOSED ERA-A XAOD GUARD: refusing excluded run {EXCLUDED_RUN_8248} input {bn!r}!"
                )
        if bad_xaods:
            raise ValueError(
                f"FAIL-CLOSED CORRUPT XAOD GUARD: refusing known corrupt/offline official xAOD(s): "
                f"{sorted(set(bad_xaods))}"
            )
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


def _audit_explicit_pool_catalog_xaod(pfc_path: Path) -> None:
    """Fail-closed audit of every <pfn> inside PoolFileCatalog.xml for data_xaod ExplicitROOT."""
    tree = ET.parse(str(pfc_path))
    root = tree.getroot()
    pfns = [el.attrib.get("name", "") for el in root.iter("pfn") if el.attrib.get("name", "").strip()]
    if not pfns:
        raise ValueError(f"FAIL-CLOSED ERA-A POOL CATALOG GUARD: no <pfn> entries in {pfc_path}")
    for pfn in pfns:
        bn = posixpath.basename(_strip_xrootd_prefix(pfn))
        if bn in KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS:
            raise ValueError(
                f"FAIL-CLOSED CORRUPT XAOD GUARD: PoolFileCatalog.xml references corrupt xAOD {bn!r}"
            )
        m = re.search(r"Faser-Physics-(\d{6})-", bn)
        if not m:
            raise ValueError(
                f"FAIL-CLOSED ERA-A POOL CATALOG GUARD: <pfn> {pfn!r} does not match "
                f"'Faser-Physics-(\\d{{6}})-' (cannot verify run <= {UNBLINDED_MAX_RUN})!"
            )
        r_num = int(m.group(1))
        if r_num > UNBLINDED_MAX_RUN:
            raise ValueError(
                f"FAIL-CLOSED ERA-A POOL CATALOG GUARD: <pfn> {bn!r} has run {r_num} > "
                f"UNBLINDED_MAX_RUN ({UNBLINDED_MAX_RUN})!"
            )
        if r_num == EXCLUDED_RUN_8248:
            raise ValueError(
                f"FAIL-CLOSED ERA-A POOL CATALOG GUARD: <pfn> {bn!r} references excluded run {EXCLUDED_RUN_8248}!"
            )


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


def _load_target_event_ids(target_events_json: str) -> set[int] | None:
    """Parse optional target event-ID JSON (list or dict with `event_ids`)."""
    if not target_events_json:
        return None
    raw_t = json.loads(Path(target_events_json).read_text(encoding="utf-8"))
    if isinstance(raw_t, dict) and "event_ids" in raw_t:
        return {int(x) for x in raw_t["event_ids"]}
    if isinstance(raw_t, list):
        return {int(x["event_id"]) if isinstance(x, dict) else int(x) for x in raw_t}
    raise ValueError(f"Unrecognized target-events JSON structure in {target_events_json}")


def _ensure_c8b_preload_or_clean_stock(args: argparse.Namespace) -> bool:
    """Handle C8b LD_PRELOAD self-re-exec or fail-closed stock 92edaf0d environment verification.

    Returns `expect_stock_geom_lib` (True for stock 92edaf0d; False strictly for C8b preload).
    """
    c8b_preload = str(args.c8b_s233_zshift_preload or "").strip()
    if c8b_preload:
        preload_real = os.path.realpath(c8b_preload)
        if not os.path.isfile(preload_real):
            raise FileNotFoundError(
                f"FAIL-CLOSED C8B PRELOAD GUARD: missing preloaded library {c8b_preload!r}"
            )
        if args.expect_stock_geom_lib is True:
            raise ValueError(
                "FAIL-CLOSED C8B GUARD: --c8b-s233-zshift-preload cannot be combined with --expect-stock-geom-lib!"
            )
        if abs(float(args.expected_dz_geo_mm)) > 1e-6:
            raise ValueError(
                f"FAIL-CLOSED C8B GUARD: C8b COOL-only control requires --expected-dz-geo-mm 0.0, "
                f"got {args.expected_dz_geo_mm}"
            )
        zshift_val = float(args.c8b_zshift_mm)
        if not math.isfinite(zshift_val) or zshift_val < -60.0 or zshift_val > 5.0:
            raise ValueError(f"Invalid --c8b-zshift-mm={zshift_val!r} (expected finite in [-60, +5] mm)")

        cur_preload = [p for p in re.split(r"[:\s]+", os.environ.get("LD_PRELOAD", "").strip()) if p]
        cur_real = [os.path.realpath(p) for p in cur_preload]
        desired_zshift_str = f"{zshift_val:.3f}"
        os.environ["S233_ACTS_IFT_ZSHIFT_MM"] = desired_zshift_str
        os.environ.pop("S233_ALLOW_REMAP_SKIP_PASSIVE", None)
        if not (cur_real and cur_real[0] == preload_real):
            new_preload = ":".join([preload_real] + [p for p in cur_preload if os.path.realpath(p) != preload_real])
            os.environ["LD_PRELOAD"] = new_preload
            os.execv(sys.executable, [sys.executable, *sys.argv])
        return False

    # Stock 92edaf0d path: fail-closed check against ambient S233 LD_PRELOAD contamination!
    expect_stock = True if args.expect_stock_geom_lib is None else bool(args.expect_stock_geom_lib)
    if expect_stock:
        amb_preload = os.environ.get("LD_PRELOAD", "")
        amb_low = amb_preload.lower()
        if ("faseractsgeometrylib" in amb_low) or ("c8b_preload" in amb_low) or ("s233" in amb_low):
            raise RuntimeError(
                f"FAIL-CLOSED STOCK GEOM LIB GUARD: ambient LD_PRELOAD={amb_preload!r} would override "
                f"stock 92edaf0d libFaserActsGeometryLib.so!"
            )
        os.environ.pop("S233_ACTS_IFT_ZSHIFT_MM", None)
        os.environ.pop("S233_ALLOW_REMAP_SKIP_PASSIVE", None)
    return expect_stock


def _verify_first_coral_dblookup_maps_local_geomdb() -> bool:
    """Verify the FIRST existing dblookup.xml on CORAL_DBLOOKUP_PATH maps FASERDD -> local geomDB_sqlite."""
    dblookup_dirs = [d for d in os.environ.get("CORAL_DBLOOKUP_PATH", "").split(":") if d]
    first_xml: Path | None = None
    for d in dblookup_dirs:
        cand = Path(d) / "dblookup.xml"
        if cand.is_file():
            first_xml = cand
            break
    if first_xml is None:
        cal_dir = os.environ.get("Calypso_DIR", "")
        if cal_dir:
            cand_dir = Path(cal_dir) / "XML" / "FaserAuthentication"
            cand = cand_dir / "dblookup.xml"
            if cand.is_file():
                os.environ["CORAL_DBLOOKUP_PATH"] = (
                    f"{cand_dir}:{os.environ['CORAL_DBLOOKUP_PATH']}"
                    if os.environ.get("CORAL_DBLOOKUP_PATH")
                    else str(cand_dir)
                )
                first_xml = cand
    if first_xml is None:
        return False
    tree = ET.parse(str(first_xml))
    root = tree.getroot()
    for ls in root.findall("logicalservice"):
        if ls.attrib.get("name", "") == "FASERDD":
            svcs = ls.findall("service")
            if svcs and svcs[0].attrib.get("name", "").strip() == "sqlite_file:data/geomDB/geomDB_sqlite":
                return True
            return False
    return False


def _stage_isolated_geomdb_cwd(
    *,
    geomdb_sqlite: str,
    expected_dz_geo_mm: float,
    explicit_collection: str,
    orig_cwd: str,
    is_xaod: bool,
) -> str:
    """Create an isolated per-job working directory and stage `data/geomDB/geomDB_sqlite` cleanly.

    - When `abs(expected_dz_geo_mm) > 1e-6`: requires `--geomdb-sqlite`, verifies CORAL_DBLOOKUP_PATH
      resolves `dblookup.xml`, and copies/symlinks the patched SQLite into `<work_dir>/data/geomDB/geomDB_sqlite`.
    - When `abs(expected_dz_geo_mm) <= 1e-6`: strictly guarantees `<work_dir>/data/geomDB/geomDB_sqlite`
      does NOT exist so CORAL falls back cleanly to CVMFS `geomDB_sqlite`.
    - Preserves `PoolFileCatalog.xml` in `<work_dir>` if `--explicit-collection` is active.
    """
    tmp_base = os.environ.get("TMPDIR") or "/tmp"
    if not os.path.isdir(tmp_base):
        tmp_base = "/tmp"
    work_dir = tempfile.mkdtemp(prefix=f"s234_run_{os.getpid()}_", dir=tmp_base)

    dz_nonzero = abs(float(expected_dz_geo_mm)) > 1e-6
    geomdb_clean = str(geomdb_sqlite or "").strip()

    if dz_nonzero:
        if not geomdb_clean:
            shutil.rmtree(work_dir, ignore_errors=True)
            raise ValueError(
                f"FAIL-CLOSED GEOMDB GUARD: --expected-dz-geo-mm={expected_dz_geo_mm:.3f} != 0 "
                f"requires --geomdb-sqlite <patched_geomDB_sqlite>!"
            )
        src_db = os.path.abspath(geomdb_clean)
        if not os.path.isfile(src_db):
            shutil.rmtree(work_dir, ignore_errors=True)
            raise FileNotFoundError(f"Missing --geomdb-sqlite file: {src_db}")
        dst_dir = Path(work_dir) / "data" / "geomDB"
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_db = dst_dir / "geomDB_sqlite"
        shutil.copy2(src_db, dst_db)
        if not dst_db.is_file():
            shutil.rmtree(work_dir, ignore_errors=True)
            raise RuntimeError(f"Failed to stage isolated geomDB_sqlite at {dst_db}")
    else:
        if geomdb_clean:
            # Verify caller did not accidentally point a dz=0 job at a non-zero geomDB file
            bn = Path(geomdb_clean).name
            if "dz_m" in bn or "dz_p" in bn:
                shutil.rmtree(work_dir, ignore_errors=True)
                raise ValueError(
                    f"FAIL-CLOSED GEOMDB GUARD: --expected-dz-geo-mm=0.0 combined with shifted "
                    f"--geomdb-sqlite={geomdb_clean!r}!"
                )
        # Guarantee zero local geomDB_sqlite in work_dir so CVMFS geomDB_sqlite is used
        if (Path(work_dir) / "data" / "geomDB" / "geomDB_sqlite").exists():
            shutil.rmtree(work_dir, ignore_errors=True)
            raise RuntimeError("Isolated dz=0 work_dir unexpectedly contains data/geomDB/geomDB_sqlite!")

    # Verify FIRST existing dblookup.xml on CORAL_DBLOOKUP_PATH maps FASERDD -> sqlite_file:data/geomDB/geomDB_sqlite
    try:
        first_dblookup_ok = _verify_first_coral_dblookup_maps_local_geomdb()
    except Exception:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise
    if dz_nonzero and not first_dblookup_ok:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise RuntimeError(
            "FAIL-CLOSED CORAL_DBLOOKUP_PATH GUARD: first dblookup.xml along CORAL_DBLOOKUP_PATH "
            "missing or does not map FASERDD first to sqlite_file:data/geomDB/geomDB_sqlite!"
        )

    # Preserve caller's PoolFileCatalog.xml for ExplicitROOT when moving into isolated work_dir
    if explicit_collection:
        orig_pfc = Path(orig_cwd) / "PoolFileCatalog.xml"
        if not orig_pfc.is_file():
            shutil.rmtree(work_dir, ignore_errors=True)
            raise FileNotFoundError(
                f"Missing PoolFileCatalog.xml in {orig_cwd!r} (required by --explicit-collection)"
            )
        if is_xaod:
            try:
                _audit_explicit_pool_catalog_xaod(orig_pfc)
            except Exception:
                shutil.rmtree(work_dir, ignore_errors=True)
                raise
        shutil.copy2(orig_pfc, Path(work_dir) / "PoolFileCatalog.xml")

    return work_dir


# ---------------------------------------------------------------------------
# 2. Main Stage 234 Athena ComponentAccumulator Driver
# ---------------------------------------------------------------------------

def run_study_reco(args: argparse.Namespace) -> int:
    """Run Stage 234 single-pass quad-reco (+ optional pre-refit shadow) + S234GeoModelStudyAlg."""
    expect_stock_geom_lib = _ensure_c8b_preload_or_clean_stock(args)

    t0 = time.monotonic()
    orig_cwd = os.getcwd()
    mode = str(args.input_mode)
    is_mc = (mode == "mc_rdo")
    is_xaod = (mode == "data_xaod")
    is_raw25 = (mode == "data_raw25")
    is_clean_align = (mode == "clean_align_raw")
    is_bytestream = is_raw25 or is_clean_align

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
            f"--ift-env-margin-mm must be in [0.0, 9.0] mm (92edaf0d constraint), got {ift_env_margin}"
        )

    if is_raw25:
        if args.geom != "TI12Data05":
            raise ValueError(
                f"FAIL-CLOSED RAW25 GEOM GUARD: data_raw25 requires --geom TI12Data05, got {args.geom!r}!"
            )
        if int(args.stream_tag) not in (0, 2, 3):
            raise ValueError(
                f"FAIL-CLOSED RAW25 BLINDING GUARD: --stream-tag {int(args.stream_tag)} forbidden on "
                f"data_raw25 (only CR tags {{0, 2, 3}} allowed; SR=1 and CleanAlign=4 forbidden)!"
            )
    if is_xaod and args.geom == "TI12Data05":
        raise ValueError(
            "FAIL-CLOSED ERA-A XAOD BLINDING GUARD: --geom TI12Data05 is forbidden in Era-A data_xaod mode!"
        )

    # Normalize `/eos/project-f/` -> `/eos/project/f/` and resolve non-XRootD local paths BEFORE chdir!
    input_files: list[str] = []
    for raw_fp in args.inputs:
        if not raw_fp:
            continue
        norm_fp = normalize_eos_input_url(raw_fp)
        if not norm_fp.startswith("root://"):
            norm_fp = os.path.abspath(norm_fp)
        input_files.append(norm_fp)

    clean_align_run = _validate_reco_inputs(mode, input_files, run_hint=int(args.run_iov_id or 0))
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

    # Resolve material map path before chdir
    raw_mat_map = str(args.material_map or "").strip()
    if not raw_mat_map:
        if fver == "FASERNU-05":
            raw_mat_map = DEFAULT_MATERIAL_MAP_FNU05
        elif Path(DEFAULT_MATERIAL_MAP_FNU04).is_file():
            raw_mat_map = DEFAULT_MATERIAL_MAP_FNU04
        else:
            raw_mat_map = FALLBACK_MATERIAL_MAP_FNU04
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

    # Resolve ExplicitROOT collection, target-events JSON, and output ROOT path before chdir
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
    target_event_ids = _load_target_event_ids(target_json_path)
    if is_raw25 and (target_event_ids is None or len(target_event_ids) == 0):
        raise ValueError(
            "FAIL-CLOSED RAW25 BLINDING GUARD: --input-mode data_raw25 REQUIRES a non-empty "
            "--target-events-json containing strictly verified CR (stream_tag == 3) event IDs!"
        )

    out_root_abs = os.path.abspath(str(args.out_root))
    Path(out_root_abs).parent.mkdir(parents=True, exist_ok=True)

    # Stage isolated per-job CWD with data/geomDB/geomDB_sqlite (ONLY if expected_dz_geo_mm != 0)
    work_dir = _stage_isolated_geomdb_cwd(
        geomdb_sqlite=str(args.geomdb_sqlite or ""),
        expected_dz_geo_mm=float(args.expected_dz_geo_mm),
        explicit_collection=explicit_coll,
        orig_cwd=orig_cwd,
        is_xaod=is_xaod,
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

        # Fail-closed rotated material map validation before startup
        verifyMaterialMapFrame(mat_map, geometry_rotation=True)

        log.info(
            "S234 stock-92edaf0d driver: mode=%s config=%d (%s) geom=%s (%s, %s) "
            "dz_geo=%.3f mm ift_env=%.2f mm preref=%s stock_geom_lib=%s work_dir=%s mat_map=%s",
            mode, int(args.config_id), str(args.config_name), args.geom, fver, gtag,
            float(args.expected_dz_geo_mm), ift_env_margin, bool(args.enable_preref_shadow),
            expect_stock_geom_lib, work_dir, mat_map,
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
        # Stock 92edaf0d FaserEventSelectorByteStream::openNewRun() checks `m_SkipEvents > nev` where
        # FaserByteStreamInputSvc::getBlockIterator() always returns nev=1, aborting ANY ByteStream job
        # with SkipEvents > 1! Therefore on ByteStream we keep Selector SkipEvents=0, set
        # MaxEvents = skip + nevents (if nevents >= 0), and skip the first `skip` events in
        # S234ByteStreamSkipFilter placed in S234SkipSeq BEFORE S234PreClusterSeq!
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
            # Keep FaserEventSelector.SkipEvents=0 (see S234ByteStreamSkipFilter above!)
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

        # Explicit sequencer hierarchy: S234GatedSeq [ S234SkipSeq -> S234PreClusterSeq -> S234FilterSeq -> S234RecoSeq ]
        acc.addSequence(CompFactory.AthSequencer("S234GatedSeq", StopOverride=False), parentName="AthAlgSeq")
        acc.addSequence(CompFactory.AthSequencer("S234SkipSeq", StopOverride=False), parentName="S234GatedSeq")
        acc.addSequence(CompFactory.AthSequencer("S234PreClusterSeq", StopOverride=False), parentName="S234GatedSeq")
        acc.addSequence(CompFactory.AthSequencer("S234FilterSeq", StopOverride=False), parentName="S234GatedSeq")
        acc.addSequence(CompFactory.AthSequencer("S234RecoSeq", StopOverride=False), parentName="S234GatedSeq")

        # 1. Pre-Filter TruthCnv & Clusterization (ZERO scintillator/Calo reconstruction!)
        if is_mc:
            # Direct CompFactory instantiation (NEVER xAODTruthCnvAlgCfg which merges OutputStreamCfg("xAOD")!)
            truth_cnv = CompFactory.xAODMaker.xAODTruthCnvAlg(
                "xAODTruthCnvAlg",
                WriteTruthMetaData=False,
                AODContainerName="TruthEvent",
                EventInfo="McEventInfo",
            )
            acc.addEventAlgo(truth_cnv, sequenceName="S234PreClusterSeq")

        if is_mc or is_bytestream:
            from TrackerPrepRawDataFormation.TrackerPrepRawDataFormationConfig import (
                FaserSCT_ClusterizationCfg,
            )
            # When filtering by target_event_ids on data_raw25 (no PreCkfGateFilter cluster lookup),
            # run clusterization inside S234RecoSeq so non-CR events are never even clusterized!
            clust_seq = "S234RecoSeq" if (is_raw25 and target_event_ids is not None) else "S234PreClusterSeq"
            acc.merge(
                FaserSCT_ClusterizationCfg(cf, DataObjectName="SCT_RDOs", checkBadChannels=True),
                sequenceName=clust_seq,
            )
            from TrackerSpacePointFormation.TrackerSpacePointFormationConfig import (
                TrackerSpacePointFinderCfg,
            )
            acc.merge(TrackerSpacePointFinderCfg(cf), sequenceName="S234RecoSeq")

        # 2. Production Quad-Reco inside S234RecoSeq with distinct S234_* StoreGate keys
        k_segfit = "S234_SegmentFit"
        k_segs   = "S234_Segments"
        k_4f     = "S234_CKFTrackCollection"
        k_4b     = "S234_CKFTrackCollectionBackward"
        k_3f     = "S234_CKFTrackCollectionWithoutIFT"
        k_3b     = "S234_CKFTrackCollectionBackwardWithoutIFT"
        k_4m     = "S234_CKFTrackCollectionMerge"
        k_3m     = "S234_CKFTrackCollectionMergeWithoutIFT"
        k_4f_pre = "S234_CKFTrackCollection_PreRefit"
        k_4b_pre = "S234_CKFTrackCollectionBackward_PreRefit"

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
            sequenceName="S234RecoSeq",
        )
        acc.merge(
            GhostBustersCfg(cf, TrackCollection=k_segfit, OutputCollection=k_segs),
            sequenceName="S234RecoSeq",
        )

        seed_kw = {"seedToolKwargs": {"TrackCollection": k_segs}}
        acc.merge(
            CKF2Cfg(
                cf, actsOutputTag="s234_4st_fwd", OutputCollection=k_4f,
                BackwardPropagation=False, noDiagnostics=True, **seed_kw,
            ),
            sequenceName="S234RecoSeq",
        )
        acc.merge(
            CKF2Cfg(
                cf, name="CKF_Back", actsOutputTag="s234_4st_bwd", OutputCollection=k_4b,
                BackwardPropagation=True, noDiagnostics=True, **seed_kw,
            ),
            sequenceName="S234RecoSeq",
        )
        acc.merge(
            CKF2Cfg(
                cf, name="CKF_woIFT", maskedLayers=[0, 1, 2, 3, 4, 5],
                actsOutputTag="s234_3st_fwd", OutputCollection=k_3f,
                BackwardPropagation=False, noDiagnostics=True, **seed_kw,
            ),
            sequenceName="S234RecoSeq",
        )
        acc.merge(
            CKF2Cfg(
                cf, name="CKF_Back_woIFT", maskedLayers=[0, 1, 2, 3, 4, 5],
                actsOutputTag="s234_3st_bwd", OutputCollection=k_3b,
                BackwardPropagation=True, noDiagnostics=True, **seed_kw,
            ),
            sequenceName="S234RecoSeq",
        )

        # Shadow Pre-Refit CKF2 capture (stock 92edaf0d property-driven: MinMeasurements=999,
        # addFittedParamsToTrack=False -> ZERO perturbation to production CKF_4ST_{Fwd,Bwd,Bi}!)
        if bool(args.enable_preref_shadow):
            acc.merge(
                CKF2Cfg(
                    cf,
                    name="CKF_PreRefit_Fwd",
                    actsOutputTag="s234_preref_fwd",
                    OutputCollection=k_4f_pre,
                    BackwardPropagation=False,
                    addFittedParamsToTrack=False,
                    noDiagnostics=True,
                    **seed_kw,
                ),
                sequenceName="S234RecoSeq",
            )
            acc.getEventAlgo("CKF_PreRefit_Fwd").KalmanFitterTool1.MinMeasurements = 999

            acc.merge(
                CKF2Cfg(
                    cf,
                    name="CKF_PreRefit_Bwd",
                    actsOutputTag="s234_preref_bwd",
                    OutputCollection=k_4b_pre,
                    BackwardPropagation=True,
                    addFittedParamsToTrack=False,
                    noDiagnostics=True,
                    **seed_kw,
                ),
                sequenceName="S234RecoSeq",
            )
            acc.getEventAlgo("CKF_PreRefit_Bwd").KalmanFitterTool1.MinMeasurements = 999

            # Fail-closed check: verify private KalmanFitterTool1 mutation did NOT touch production CKF2!
            for prod_name in ("CKF2", "CKF_Back", "CKF_woIFT", "CKF_Back_woIFT"):
                prod_mm = int(acc.getEventAlgo(prod_name).KalmanFitterTool1.MinMeasurements)
                if prod_mm != 12:
                    raise RuntimeError(
                        f"FAIL-CLOSED SHADOW ISOLATION GUARD: production {prod_name}.KalmanFitterTool1."
                        f"MinMeasurements mutated to {prod_mm} (expected 12)!"
                    )

        # Two explicitly named CompFactory.MergeTracksAlg (Stage 16b BUG-M2..M5 fixed C++ MODULE!)
        acc.addEventAlgo(
            CompFactory.MergeTracksAlg(
                "MergeTrackAlg_4ST",
                TrackCollectionForward=k_4f,
                TrackCollectionBackward=k_4b,
                MergeTrackCollection=k_4m,
            ),
            sequenceName="S234RecoSeq",
        )
        acc.addEventAlgo(
            CompFactory.MergeTracksAlg(
                "MergeTrackAlg_3ST",
                TrackCollectionForward=k_3f,
                TrackCollectionBackward=k_3b,
                MergeTrackCollection=k_3m,
            ),
            sequenceName="S234RecoSeq",
        )

        # Native C++ S234GeoModelStudyAlg (Schema 23401) with distinct Mat/NoMat tools + SCT Conditions tool
        tg_acc, acts_tg_tool = ActsTrackingGeometryToolCfg(cf)
        acc.merge(tg_acc)

        # Set IFTLayerEnvelopeMarginMm explicitly AFTER all ActsTrackingGeometrySvcCfg merges
        # (ActsGeometryConfig.py names the service "FaserActsTrackingGeometrySvc"!).
        tg_svc = acc.getService("FaserActsTrackingGeometrySvc")
        tg_svc.IFTLayerEnvelopeMarginMm = ift_env_margin

        # Wire ISCT_ConditionsSummaryTool (/SCT/DAQ/NoisyStrips) for ALL 4 modes including data_xaod!
        cond_tool = acc.popToolsAndMerge(
            FaserSCT_ConditionsSummaryToolCfg(cf, name="S234SCTCondSummaryTool")
        )

        # NOTE: FaserActsExtrapolationTool property is spelled `InteractionMultiScatering` (single 't')!
        extrap_mat = CompFactory.FaserActsExtrapolationTool(
            "S234ExtrapMatTool",
            FieldMode="FASER",
            MaxSteps=10000,
            TrackingGeometryTool=acts_tg_tool,
            InteractionMultiScatering=True,
            InteractionEloss=True,
            InteractionRecord=False,
        )
        extrap_nomat = CompFactory.FaserActsExtrapolationTool(
            "S234ExtrapNoMatTool",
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
            ExpectedDzGeoMm=float(args.expected_dz_geo_mm),
            IftEnvMarginMm=ift_env_margin,
            ExpectStockGeomLib=bool(expect_stock_geom_lib),
            EnablePreRefitShadow=bool(args.enable_preref_shadow),
            IsCleanAlignmentRaw=bool(is_clean_align),
            RunIovId=int(args.run_iov_id),
            DatasetId=int(args.dataset_id),
            SampleKind=int(args.sample_kind),
            StreamTag=int(args.stream_tag),
            EraId=int(args.era_id),
            MaxTracksPerCollection=int(args.max_tracks_per_coll),
            TrackCollectionKeys=[
                k_3m,                 # coll 0: CKF_3ST
                k_4f,                 # coll 1: CKF_4ST_Fwd
                k_4b,                 # coll 2: CKF_4ST_Bwd
                k_4m,                 # coll 3: CKF_4ST_Bi
                "CKFTrackCollection", # coll 4: Orig_4ST_Input (optional on data_xaod)
            ],
            # 92edaf0d Option A: ALL persisted Trk::Track collections are physical FASER!
            TrackCollectionRotated=[0, 0, 0, 0, 0],
            PreRefitFwdKey=k_4f_pre,
            PreRefitBwdKey=k_4b_pre,
            ExtrapolationTool=extrap_mat,
            ExtrapolationToolNoMat=extrap_nomat,
            ConditionsSummaryTool=cond_tool,
        )
        acc.addEventAlgo(study_alg, sequenceName="S234RecoSeq")

        # DBReplicaSvc SQLite mode for Data AND MC SQLite overrides:
        # IOVDbSvcCfg only registers DBReplicaSvc when `not flags.Input.isMC`, so register cleanly for MC!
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

        # CRITICAL: Call foreach_component("*") STRICTLY BEFORE adding any PyAthena.Alg!
        acc.foreach_component("*").OutputLevel = VERBOSE if args.verbose else INFO
        acc.foreach_component("*ClassID*").OutputLevel = INFO
        acc.getService("MessageSvc").Format = "% F%40W%S%7W%R%T %0W%M"

        # 3. Lightweight Filters (S234ByteStreamSkipFilter + TargetEventFilter / PreCkfGateFilter)
        class S234ByteStreamSkipFilter(PyAthena.AthFilterAlgorithm):
            """Workaround for stock 92edaf0d FaserEventSelectorByteStream nev=1 SkipEvents bug."""

            def __init__(self, name: str = "S234ByteStreamSkipFilter", skip_events: int = 0):
                super(S234ByteStreamSkipFilter, self).__init__(name=name)
                self.skip_events = int(skip_events)
                self.n_seen = 0
                self.n_pass = 0

            def initialize(self):
                self.msg.info(f"S234ByteStreamSkipFilter initialized (skip_events={self.skip_events})")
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
                    f"S234ByteStreamSkipFilter: skipped {min(self.n_seen, self.skip_events)}, "
                    f"passed {self.n_pass}/{self.n_seen}"
                )
                return PyAthena.StatusCode.Success

        class S234TargetEventFilter(PyAthena.AthFilterAlgorithm):
            """Event-number & runtime run-range blinding filter for data_xaod, data_raw25, clean_align_raw, mc_rdo."""

            def __init__(
                self,
                name: str = "S234TargetEventFilter",
                targets: set[int] | None = None,
                max_run_inclusive: int | None = None,
                min_run_inclusive: int | None = None,
                excluded_runs: frozenset[int] = frozenset(),
            ):
                super(S234TargetEventFilter, self).__init__(name=name)
                self.targets = targets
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
                self.msg.info(
                    f"S234TargetEventFilter initialized (n_targets={nt}, "
                    f"min_run={self.min_run_inclusive}, max_run={self.max_run_inclusive})"
                )
                return PyAthena.StatusCode.Success

            def execute(self):
                self.n_proc += 1
                ei = self.sg["EventInfo"]
                ev_run = int(ei.runNumber())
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

                if self.targets is None:
                    passed = True
                else:
                    passed = int(ei.eventNumber()) in self.targets
                if passed:
                    self.n_pass += 1
                self.setFilterPassed(passed)
                return PyAthena.StatusCode.Success

            def finalize(self):
                self.msg.info(f"S234TargetEventFilter: passed {self.n_pass}/{self.n_proc}")
                return PyAthena.StatusCode.Success

        class S234PreCkfGateFilter(PyAthena.AthFilterAlgorithm):
            """Lossless pre-CKF SCT_ClusterContainer gate: nS1>=1 && nS2>=1 && nS3>=1 && sum>=6."""

            def __init__(self, name: str = "S234PreCkfGateFilter", disable_gate: bool = False):
                super(S234PreCkfGateFilter, self).__init__(name=name)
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
                self.msg.info(f"S234PreCkfGateFilter initialized (disable_gate={self.disable_gate})")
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
                        self.msg.warning(f"S234PreCkfGateFilter: lookup error ({exc}); fail-open")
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
                self.msg.info(f"S234PreCkfGateFilter: passed {self.n_pass}/{self.n_proc} ({frac:.2f}%)")
                return PyAthena.StatusCode.Success

        # Add PyAthena filters STRICTLY AFTER foreach_component("*")
        if bs_skip_events > 0:
            acc.addEventAlgo(
                S234ByteStreamSkipFilter("S234ByteStreamSkipFilter", skip_events=bs_skip_events),
                sequenceName="S234SkipSeq",
            )
        target_filter = None
        if target_event_ids is not None or is_xaod:
            target_filter = S234TargetEventFilter(
                "S234TargetEventFilter",
                targets=target_event_ids,
                max_run_inclusive=(UNBLINDED_MAX_RUN if (is_xaod or is_clean_align) else None),
                min_run_inclusive=(RAW25_MIN_WAVE_RANGE_RUN if is_raw25 else None),
                excluded_runs=(frozenset({EXCLUDED_RUN_8248}) if is_xaod else frozenset()),
            )
            acc.addEventAlgo(target_filter, sequenceName="S234FilterSeq")
        else:
            acc.addEventAlgo(
                S234PreCkfGateFilter("S234PreCkfGateFilter", disable_gate=bool(args.disable_pre_ckf_gate)),
                sequenceName="S234FilterSeq",
            )

        sc = acc.run()
        wall_s = time.monotonic() - t0
        log.info(
            "S234 study-reco (%s, %s) finished in %.2f s (success=%s)",
            mode, str(args.config_name), wall_s, sc.isSuccess(),
        )
        if not sc.isSuccess():
            return 1
        if explicit_coll and target_event_ids is not None and target_filter is not None:
            max_ev_i = int(args.nevents)
            avail = max(0, len(target_event_ids) - max(0, int(args.skip)))
            expected_pass = avail if max_ev_i < 0 else min(avail, max_ev_i)
            if int(target_filter.n_pass) != expected_pass:
                raise RuntimeError(
                    f"EXPLICIT_COLLECTION RECALL MISMATCH: passed={target_filter.n_pass} "
                    f"!= expected={expected_pass} (len_targets={len(target_event_ids)}, "
                    f"skip={args.skip}, n_proc={target_filter.n_proc})"
                )
        if not Path(out_root_abs).is_file():
            log.error("S234 study-reco succeeded but output file missing: %s", out_root_abs)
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
    ap = argparse.ArgumentParser(description="Stage 234 Stock-92edaf0d Env C GeoModel Study Reco Driver")
    ap.add_argument(
        "--input-mode",
        required=True,
        choices=["clean_align_raw", "data_raw25", "data_xaod", "mc_rdo"],
    )
    ap.add_argument("--config-id", type=int, default=0, help="Stage 234 config_id (0..16)")
    ap.add_argument("--config-name", default="C0_BEFORE_OFF", help="Stage 234 config_name")
    ap.add_argument("--geom", required=True, help="TI12{Data,MC}{03,04,05,CaloNu}")
    ap.add_argument("--cond", default="", help="Optional GlobalTag override")
    ap.add_argument(
        "--geomdb-sqlite",
        default="",
        help="Patched geomDB_sqlite path (staged in isolated CWD data/geomDB/geomDB_sqlite ONLY when expected-dz-geo-mm != 0)",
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
        help="FaserActsTrackingGeometrySvc.IFTLayerEnvelopeMarginMm [mm] in [0.0, 9.0]",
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
    ap.add_argument(
        "--expect-stock-geom-lib",
        dest="expect_stock_geom_lib",
        action="store_true",
        default=None,
        help="Fail-closed require stock 92edaf0d libFaserActsGeometryLib.so (default when --c8b-s233-zshift-preload is omitted)",
    )
    ap.add_argument(
        "--no-expect-stock-geom-lib",
        dest="expect_stock_geom_lib",
        action="store_false",
        help="Allow non-stock preloaded libFaserActsGeometryLib.so (for C8b control)",
    )
    ap.add_argument(
        "--c8b-s233-zshift-preload",
        default="",
        help="Path to frozen build_s233_athena libFaserActsGeometryLib.so for C8b LD_PRELOAD control",
    )
    ap.add_argument(
        "--c8b-zshift-mm",
        type=float,
        default=-25.0,
        help="S233_ACTS_IFT_ZSHIFT_MM value exported when --c8b-s233-zshift-preload is active (default: -25.0)",
    )
    ap.add_argument("--explicit-collection", default="", help="ExplicitROOT POOLCollectionTree ROOT file")
    ap.add_argument("--target-events-json", default="", help="Target event-ID JSON for S234TargetEventFilter")
    ap.add_argument("--inputs", nargs="*", default=[], help="Input xAOD / RDO / ByteStream .raw files")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--nevents", type=int, default=-1)
    ap.add_argument("--out-root", default="s234_geomodel_study_raw.root", help="Output Schema 23401 ROOT file")
    ap.add_argument("--run-iov-id", type=int, default=0, help="Explicit run_iov_id (0 = EventInfo::runNumber())")
    ap.add_argument("--dataset-id", type=int, default=0, help="Optional dataset_id metadata")
    ap.add_argument("--sample-kind", type=int, default=0, help="Optional sample_kind metadata")
    ap.add_argument("--stream-tag", type=int, default=0, help="Optional stream_tag metadata")
    ap.add_argument("--era-id", type=int, default=0, help="Optional era_id metadata")
    ap.add_argument("--max-tracks-per-coll", type=int, default=6, help="Max long S1&S2&S3 tracks per collection")
    ap.add_argument("--disable-pre-ckf-gate", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    return ap


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()
    return run_study_reco(args)


if __name__ == "__main__":
    raise SystemExit(main())
