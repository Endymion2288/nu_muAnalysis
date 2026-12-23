#!/usr/bin/env python3
"""
s233_athena_quad_reco.py — Stage 233 Native Calypso 92edaf0d Env C Athena ComponentAccumulator Driver.

Supports six modes (`--input-mode`):
  - data_xaod       : Grouped target-event single-pass aligned quad-reco (`CKF_3ST`, `Orig_3ST`,
                      `CKF_4ST_Fwd`, `CKF_4ST_Bwd`, `CKF_4ST_Bi`) + `S233RichIftDumpAlg`
  - mc_rdo          : Digitized MC RDO -> single-pass quad-reco + `S233RichIftDumpAlg`
  - data_raw25      : Raw 2025 ByteStream -> clusterization + gate + quad-reco + `S233RichIftDumpAlg`
  - clean_align_raw : Official Commissioning `CleanAlignment/{011705,016661}` & `CleanAlignment3ST/{008294}`
                      ByteStream -> clusterization + gate + quad-reco + `S233RichIftDumpAlg` (`stream_tag=4`)
  - mfis_gen        : Targeted lf_ext260 > 0 3D-Yoke MFIS ParticleGun + G4 simulation
  - calonu_nh_gen   : Custom TI12MCCaloNu Neutral Hadron ParticleGun + G4 simulation

Hard Stage 233 Invariants (arch_plan_stage233.md §0.2, §2.2–§2.3):
  1. Native Calypso HEAD=92edaf0d flags (ZERO obsolete Stage 16 flags!):
       - `cf.TrackingGeometry.GeometryRotation = True`
       - `cf.FaserActs.TrackingPreset = "tuned"`
       - `cf.TrackingGeometry.MaterialSource = <uncompressed complete 17.8196 X0 Pb .json>`
  2. Option A physical `Trk::Track` contract: `TrackCollectionRotated = [0, 0, 0, 0, 0]` passed to
     `S233RichIftDumpAlg` (strictly separated from `GeometryRotation = True` active ACTS frame!).
  3. Supports 4-way alignment benchmark (`--align-mode {auto, official, oscar, s232, s233}` +
     explicit `--acts-ift-zshift-mm` controlling `S233_ACTS_IFT_ZSHIFT_MM` cleanly: `-25.0` for
     `s232/s233` on real Data, `0.0` [unset] for `official`, `oscar`, and all MC!).
  4. Fail-closed Commissioning CleanAlignment Guard: `clean_align_raw` strictly requires
     `run in {8294, 11705, 16661}` (`<= 17230`, ZERO 2025–2026 data!) and input path under
     `/eos/project/f/faser-commissioning/Tracking/CleanAlignment`.
  5. Single-pass quad-reco with `Output.doWritexAOD = False`, ZERO ntuple dumper, ZERO wave/calo reco.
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
import time
from typing import Any

# ---------------------------------------------------------------------------
# 1. Locked Stage 233 Constants & Fail-Closed Guards
# ---------------------------------------------------------------------------

_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else _THIS_FILE.parent
DEFAULT_MATERIAL_MAP = str(
    _REPO_ROOT / "build_s233_athena" / "run" / "data"
    / "material-maps-fasernu04-complete-rotated-rowmajor.json"
)

# Hashable 1-tuple required by Athena 24.0.41 IOVDbSvcConfig.getSqliteContent (@functools.cache)
ALIGN_SQLITE_FOLDERS: tuple[str, ...] = ("/Tracker/Align",)

# Custom TI12MCCaloNu Neutral Hadron Gun PDG masses [MeV] (PDG 2024)
NH_SPECIES_MASS_MEV: dict[int, float] = {
    310: 497.611,     # K_S^0
    130: 497.611,     # K_L^0
    2112: 939.565,    # n
    -2112: 939.565,   # nbar
    3122: 1115.683,   # Lambda
    -3122: 1115.683,  # Lambdabar
}

# Verified CVMFS /WAVE/DAQ/Range lower bound for 2025 raw ByteStream decoding
RAW25_MIN_WAVE_RANGE_RUN = 19635
UNBLINDED_MAX_RUN = 17230

# Strictly whitelisted FASER Commissioning CleanAlignment runs, exact (geom, cond), & EOS prefixes (ZERO 2025-2026!)
CLEAN_ALIGN_ALLOWED_RUNS: frozenset[int] = frozenset({8294, 11705, 16661})
CLEAN_ALIGN_EXPECTED_GEOM_COND: dict[int, tuple[str, str]] = {
    8294: ("TI12Data03", "OFLCOND-FASER-04"),
    11705: ("TI12Data04", "OFLCOND-FASER-06"),
    16661: ("TI12Data04", "OFLCOND-FASER-06"),
}
CLEAN_ALIGN_ALLOWED_PREFIXES: tuple[str, ...] = (
    "/eos/project/f/faser-commissioning/Tracking/CleanAlignment/",
    "/eos/project/f/faser-commissioning/Tracking/CleanAlignment3ST/",
    "/eos/project-f/faser-commissioning/Tracking/CleanAlignment/",
    "/eos/project-f/faser-commissioning/Tracking/CleanAlignment3ST/",
)

# Verified broken/offline official EOS rec/ xAODs (fail-closed guard matching Stage 231/232)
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


def _validate_uncompressed_json_material_map(mat_map_path: str) -> str:
    """Fail-closed check: 92edaf0d FaserActsTrackingGeometrySvc rejects .json.gz with ATH_MSG_FATAL."""
    p = Path(mat_map_path)
    if p.name.lower().endswith(".gz"):
        raise ValueError(
            f"FAIL-CLOSED MATERIAL MAP CHECK: {mat_map_path!r} has .gz suffix; "
            f"92edaf0d requires an uncompressed .json file (run build_s233_athena.sh to decompress!)"
        )
    if not p.is_file():
        raise FileNotFoundError(f"Missing uncompressed rotated material map: {mat_map_path}")
    with p.open("rb") as fh:
        head = fh.read(64)
    if len(head) >= 2 and head[:2] == b"\x1f\x8b":
        raise ValueError(
            f"FAIL-CLOSED MATERIAL MAP CHECK: {mat_map_path!r} is gzip-compressed; "
            f"92edaf0d requires uncompressed JSON (run build_s233_athena.sh to decompress!)"
        )
    trimmed = head
    if trimmed.startswith(b"\xef\xbb\xbf"):
        trimmed = trimmed[3:]
    trimmed = trimmed.lstrip(b" \t\r\n")
    if not trimmed or trimmed[:1] not in (b"{", b"["):
        raise ValueError(f"FAIL-CLOSED MATERIAL MAP CHECK: {mat_map_path!r} is not valid JSON")
    return os.path.abspath(str(p))


def _validate_reco_inputs(mode: str, input_files: list[str], run_hint: int = 0) -> int | None:
    """Fail-closed input guard for data_raw25, clean_align_raw, and known-corrupt data_xaod.

    Returns the verified single clean-alignment run number for `clean_align_raw` (else None).
    """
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
                f"whitelisted Commissioning CleanAlignment runs {sorted(CLEAN_ALIGN_ALLOWED_RUNS)}!"
            )
        if len(uniq_runs) != 1:
            raise ValueError(
                f"FAIL-CLOSED CLEAN_ALIGNMENT GUARD: single-run homogeneity violated; "
                f"got mixed runs {uniq_runs} across --inputs / --run-iov-id!"
            )
        return uniq_runs[0]
    if mode == "data_xaod":
        bad_xaods = []
        for fp in input_files:
            bn = Path(str(fp).split("?", 1)[0]).name
            if bn in KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS:
                bad_xaods.append(bn)
        if bad_xaods:
            raise ValueError(
                f"FAIL-CLOSED CORRUPT XAOD GUARD: refusing known corrupt/offline official xAOD(s): "
                f"{sorted(set(bad_xaods))}"
            )
    return None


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


def _verify_ext260_fieldmap_datapath(fieldmap_datapath: str, *, require_ext260: bool) -> None:
    """Fail-closed verification that MagneticFieldMaps/FaserFieldTable_v2.root resolves to 105x105 ext260."""
    dp = (fieldmap_datapath or "").strip()
    if dp:
        dp_real = os.path.realpath(dp)
        cur = os.environ.get("DATAPATH", "")
        parts = [p for p in cur.split(":") if p]
        if not parts or os.path.realpath(parts[0]) != dp_real:
            os.environ["DATAPATH"] = f"{dp_real}:{cur}" if cur else dp_real
    if not require_ext260:
        return
    if not dp:
        raise RuntimeError(
            "FAIL-CLOSED FIELDMAP CHECK: mfis_gen with |x|,|y|,r > 200 mm REQUIRES --fieldmap-datapath "
            "pointing to ext260 MagneticFieldMaps/FaserFieldTable_v2.root!"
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
        for d in os.environ.get("DATAPATH", "").split(":"):
            cand = Path(d) / "MagneticFieldMaps" / "FaserFieldTable_v2.root"
            if cand.is_file():
                resolved = str(cand)
                break
    if not resolved or not os.path.realpath(resolved).startswith(dp_real + "/"):
        raise RuntimeError(
            f"FAIL-CLOSED FIELDMAP CHECK: PathResolver resolved {resolved!r}, expected inside {dp_real!r}"
        )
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
        if (nx, ny) != (105, 105):
            raise RuntimeError(
                f"FAIL-CLOSED FIELDMAP CHECK: expected ext260 (105x105), got ({nx}x{ny}) in {resolved!r}"
            )
    finally:
        tf.Close()
    print(f"[s233] PathResolver verified ext260 (105x105) field map: {resolved}", flush=True)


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


def _configure_acts_ift_zshift_env(
    *,
    is_mc: bool,
    align_mode: str,
    align_sqlite: str,
    explicit_zshift_mm: float | None,
) -> float:
    """Configure S233_ACTS_IFT_ZSHIFT_MM cleanly (0-ULP when unset/0; -25.0 mm for S232/S233 Data)."""
    if explicit_zshift_mm is not None:
        v = float(explicit_zshift_mm)
        if not math.isfinite(v) or v < -60.0 or v > 5.0:
            raise ValueError(f"Invalid --acts-ift-zshift-mm={v!r} (must be finite in [-60, +5] mm)")
        if (is_mc or align_mode in ("official", "oscar")) and abs(v) > 1e-2:
            raise ValueError(
                f"FAIL-CLOSED ZSHIFT GUARD: non-zero --acts-ift-zshift-mm={v:.3f} is forbidden "
                f"for is_mc={is_mc}, align_mode={align_mode!r} (must be 0.0 / unset!)"
            )
        if abs(v) <= 1e-2:
            os.environ.pop("S233_ACTS_IFT_ZSHIFT_MM", None)
            return 0.0
        os.environ["S233_ACTS_IFT_ZSHIFT_MM"] = f"{v:.3f}"
        return v

    if (not is_mc) and bool(align_sqlite) and align_mode in ("s232", "s233"):
        os.environ["S233_ACTS_IFT_ZSHIFT_MM"] = "-25.0"
        return -25.0

    os.environ.pop("S233_ACTS_IFT_ZSHIFT_MM", None)
    return 0.0


# ---------------------------------------------------------------------------
# 2. Custom G4 Simulation Modes (`mfis_gen` and `calonu_nh_gen`)
# ---------------------------------------------------------------------------

def run_mfis_or_nh_sim(args: argparse.Namespace) -> int:
    """Run G4 simulation (HITS output) for `mfis_gen` (3D-yoke muons) or `calonu_nh_gen` (NH gun)."""
    if int(args.nevents) <= 0:
        raise ValueError(f"Simulation mode {args.input_mode!r} requires --nevents > 0, got {args.nevents}")
    need_ext260 = False
    if args.input_mode == "mfis_gen":
        if args.pos_mode == "rect":
            max_abs = max(
                abs(float(args.xrange[0])), abs(float(args.xrange[1])),
                abs(float(args.yrange[0])), abs(float(args.yrange[1])),
            )
        else:
            max_abs = math.hypot(float(args.xpos), float(args.ypos)) + float(args.radius[1])
        need_ext260 = (max_abs > 200.0) or bool(args.fieldmap_datapath)
    _verify_ext260_fieldmap_datapath(args.fieldmap_datapath, require_ext260=need_ext260)

    t0 = time.monotonic()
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
    outfile = args.out_hits or f"FaserMC-{args.short_tag}-{args.run:06d}-{args.segment:05d}-HITS.root"

    cf = initConfigFlags()
    cf.Exec.MaxEvents = int(args.nevents)
    cf.Exec.SkipEvents = int(args.segment) * int(args.nevents)
    cf.Common.ProductionStep = ProductionStep.Simulation
    cf.Common.MsgSourceLength = 30
    cf.Input.RunNumbers = [int(args.run)]
    cf.Input.OverrideRunNumber = True
    cf.Input.LumiBlockNumbers = [int(args.segment) + 1]
    cf.Input.isMC = True
    cf.Input.MCCampaign = Campaign.Unknown
    cf.Input.TypedCollections = []
    cf.Input.MetadataItems = []
    cf.IOVDb.DatabaseInstance = "OFLP200"
    cf.Output.HITSFileName = outfile
    cf.Beam.Type = BeamType.Collisions
    cf.GeoModel.Layout = "FASER"
    cf.Sim.PhysicsList = str(args.physics_list)
    cf.Sim.ReleaseGeoModel = False
    cf.Sim.IncludeParentsInG4Event = True
    cf.addFlag("Input.InitialTimeStamp", 0)
    cf.addFlag("Sim.Gun", {"Generator": "SingleParticle"})

    if args.geom == "TI12MC04":
        cf.GeoModel.FaserVersion = "FASERNU-04"
        cf.IOVDb.GlobalTag = "OFLCOND-FASER-06"
        detectors = ["Veto", "VetoNu", "Preshower", "FaserSCT", "Ecal", "Trigger", "Dipole", "Emulsion", "Trench"]
    elif args.geom == "TI12MCCaloNu":
        cf.GeoModel.FaserVersion = "FASERNU-CALONU"
        cf.IOVDb.GlobalTag = "OFLCOND-FASER-CALONU"
        detectors = ["Veto", "VetoNu", "Preshower", "FaserSCT", "Ecal", "CaloNu", "Trigger", "Dipole", "Trench"]
    else:
        raise ValueError(f"Sim mode requires TI12MC04 or TI12MCCaloNu, got {args.geom!r}")

    if args.input_mode == "mfis_gen":
        sg_dict: dict[str, Any] = {
            "Generator": "SingleParticle",
            "pid": {-13, 13},
            "mass": 105.6583755,
            "randomSeed": Path(outfile).name,
            "z": float(args.zpos),
            "energy": PG.LogSampler(float(args.min_e) * GeV, float(args.max_e) * GeV),
        }
        if args.pos_mode == "rect":
            sg_dict["x"] = [float(args.xrange[0]), float(args.xrange[1])]
            sg_dict["y"] = [float(args.yrange[0]), float(args.yrange[1])]
        else:
            sg_dict["radius"] = [float(args.radius[0]), float(args.radius[1])]
            sg_dict["x"] = float(args.xpos)
            sg_dict["y"] = float(args.ypos)
        if args.ang_mode == "box":
            parts = str(args.ang_distr).split(":")
            if len(parts) != 6:
                raise ValueError(f"Expected 6-part --ang-distr, got {args.ang_distr!r}")
            sg_dict["ang_distr"] = args.ang_distr
            sg_dict["theta_x"] = PG.TH2Sampler(*parts)
            sg_dict["theta_y"] = None
        else:
            sg_dict["theta"] = PG.GaussianSampler(0, float(args.angle), oneside=True)
            sg_dict["phi"] = [0, 2 * pi]
    else:
        pid = int(args.nh_pid)
        if pid not in NH_SPECIES_MASS_MEV:
            raise ValueError(f"Unsupported --nh-pid={pid}; expected one of {sorted(NH_SPECIES_MASS_MEV)}")
        sg_dict = {
            "Generator": "SingleParticle",
            "pid": pid,
            "mass": NH_SPECIES_MASS_MEV[pid],
            "randomSeed": Path(outfile).name,
            "x": float(args.xpos),
            "y": float(args.ypos),
            "z": float(args.zpos),
            "radius": [float(args.radius[0]), float(args.radius[1])],
            "theta": PG.GaussianSampler(0, float(args.angle), oneside=True),
            "phi": [0, 2 * pi],
            "energy": PG.LogSampler(float(args.min_e) * GeV, float(args.max_e) * GeV),
        }

    cf.Sim.Gun = sg_dict
    setupDetectorsFromList(cf, detectors, toggle_geometry=True)
    cf.lock()

    cfg = MainServicesCfg(cf)
    for sub in (
        FaserParticleGunCfg(cf),
        McEventSelectorCfg(cf),
        EventInfoCnvAlgCfg(cf, disableBeamSpot=True),
        G4FaserAlgCfg(cf, RandomStreamName=Path(outfile).name),
        OutputStreamCfg(
            cf, "HITS", ItemList=getG4FaserAlgItemList(cf), disableEventTag=True, AcceptAlgs=["G4FaserAlg"]
        ),
        SetupMetaDataForStreamCfg(cf, "HITS", AcceptAlgs=["G4FaserAlg"]),
    ):
        cfg.merge(sub)
    sc = cfg.run()
    log.info("S233 %s G4FaserAlg finished in %.2f s (success=%s)", args.input_mode, time.monotonic() - t0, sc.isSuccess())
    if not sc.isSuccess():
        return 1
    if not Path(outfile).is_file():
        log.error("S233 %s G4FaserAlg succeeded but HITS file missing: %s", args.input_mode, outfile)
        return 2
    return 0


# ---------------------------------------------------------------------------
# 3. Lean Single-Pass 92edaf0d Aligned Quad-Reco + S233RichIftDumpAlg Driver
# ---------------------------------------------------------------------------

def run_quad_reco(args: argparse.Namespace) -> int:
    """Run lean single-pass 92edaf0d quad-reco (CKF_3ST, Orig_3ST, 4ST Fwd/Bwd/Bi) + S233RichIftDumpAlg."""
    if args.fieldmap_datapath:
        _verify_ext260_fieldmap_datapath(args.fieldmap_datapath, require_ext260=True)

    t0 = time.monotonic()
    mode = str(args.input_mode)
    is_mc = (mode == "mc_rdo")
    is_xaod = (mode == "data_xaod")
    is_raw25 = (mode == "data_raw25")
    is_clean_align = (mode == "clean_align_raw")
    is_bytestream = is_raw25 or is_clean_align

    if int(args.run_iov_id) < 0:
        raise ValueError(f"--run-iov-id must be >= 0, got {args.run_iov_id}")
    if int(args.max_tracks_per_coll) <= 0:
        raise ValueError(f"--max-tracks-per-coll must be > 0, got {args.max_tracks_per_coll}")

    input_files = [f for f in args.inputs if f]
    clean_align_run = _validate_reco_inputs(mode, input_files, run_hint=int(getattr(args, "run_iov_id", 0) or 0))

    mat_map = _validate_uncompressed_json_material_map(str(args.material_map or DEFAULT_MATERIAL_MAP).strip())

    # Validate optional COOL /Tracker/Align SQLite + PoolFileCatalog pair (fail-closed!)
    align_sqlite = str(args.align_sqlite or "").strip()
    align_catalog = str(args.align_catalog or "").strip()
    if bool(align_sqlite) != bool(align_catalog):
        raise ValueError("--align-sqlite and --align-catalog must be provided together (or both omitted)")
    if align_sqlite:
        if not Path(align_sqlite).is_file():
            raise FileNotFoundError(f"Missing --align-sqlite file: {align_sqlite}")
        if not Path(align_catalog).is_file():
            raise FileNotFoundError(f"Missing --align-catalog file: {align_catalog}")

    align_mode = str(args.align_mode or "auto").strip().lower()
    if align_mode == "auto":
        align_mode = "s233" if align_sqlite else "official"
    if is_mc and (align_sqlite or align_mode != "official"):
        raise ValueError(
            f"FAIL-CLOSED ALIGNMENT GUARD: mc_rdo forbids --align-sqlite and non-official --align-mode "
            f"(got align_mode={align_mode!r}, align_sqlite={align_sqlite!r})"
        )
    if align_mode == "official" and align_sqlite:
        raise ValueError("--align-mode official cannot be combined with --align-sqlite")
    if align_mode in ("oscar", "s232", "s233") and not align_sqlite:
        raise ValueError(f"--align-mode {align_mode} requires --align-sqlite and --align-catalog")

    eff_zshift_mm = _configure_acts_ift_zshift_env(
        is_mc=is_mc,
        align_mode=align_mode,
        align_sqlite=align_sqlite,
        explicit_zshift_mm=args.acts_ift_zshift_mm,
    )

    # Validate optional ExplicitROOT POOL collection (supported on data_xaod AND mc_rdo!)
    explicit_coll = str(args.explicit_collection or "").strip()
    if explicit_coll:
        if is_bytestream:
            raise ValueError(f"--explicit-collection is not supported in ByteStream mode {mode!r}")
        if not Path(explicit_coll).is_file():
            raise FileNotFoundError(f"Missing --explicit-collection file: {explicit_coll}")
        if not Path("PoolFileCatalog.xml").is_file():
            raise FileNotFoundError(
                "Missing PoolFileCatalog.xml in CWD (required by ExplicitROOT; "
                "clear PoolFileCatalog.xml* BEFORE s231_xaod_target_indexer, never after!)"
            )

    target_event_ids = _load_target_event_ids(str(args.target_events_json or "").strip())

    from AthenaCommon.Configurable import Configurable
    Configurable.configurableRun3Behavior = True
    from AthenaCommon.Constants import INFO, VERBOSE
    from AthenaCommon.Logging import log
    from AthenaConfiguration.ComponentFactory import CompFactory
    from AthenaPython import PyAthena
    from CalypsoConfiguration.AllConfigFlags import initConfigFlags
    from CalypsoConfiguration.MainServicesConfig import MainServicesCfg
    from FaserActsGeometry.ActsGeometryConfig import ActsTrackingGeometryToolCfg
    from FaserActsKalmanFilter.CKF2Config import CKF2Cfg
    from FaserGeoModel.FaserGeoModelConfig import FaserGeometryCfg
    from MagFieldServices.MagFieldServicesConfig import MagneticFieldSvcCfg
    from TrackerSegmentFit.GhostBustersConfig import GhostBustersCfg
    from TrackerSegmentFit.TrackerSegmentFitConfig import SegmentFitAlgCfg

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

    # FASERNU-05 (2025-2026 TI12Data05 / TI12MC05) shifts silicon volumes to {2,26,28,30} and enters
    # FaserJsonMaterialDecorator Mode-2 canonical remap; opt-in passive sen=1 skip STRICTLY on FASERNU-05
    # and explicitly clear ambient env on all canonical 4ST layouts (FASERNU-03/04/CALONU) to keep Mode 1 fail-closed!
    if fver == "FASERNU-05":
        os.environ["S233_ALLOW_REMAP_SKIP_PASSIVE"] = "1"
        log.warning(
            "S233 FASERNU-05 (%s) material remap opt-in: exported S233_ALLOW_REMAP_SKIP_PASSIVE=1 "
            "(Mode-2 canonical remap skips non-canonical passive sen=1 surfaces)",
            args.geom,
        )
    else:
        os.environ.pop("S233_ALLOW_REMAP_SKIP_PASSIVE", None)

    log.info(
        "S233 92edaf0d driver: mode=%s geom=%s (%s, %s) align_mode=%s zshift=%.3f mm remap_skip_passive=%s mat_map=%s",
        mode, args.geom, fver, gtag, align_mode, eff_zshift_mm,
        os.environ.get("S233_ALLOW_REMAP_SKIP_PASSIVE", "0"), mat_map,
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
    cf.Exec.SkipEvents = int(args.skip)
    cf.Exec.MaxEvents = int(args.nevents)

    # Mandatory native 92edaf0d flags (NO obsolete Stage 16 UseFixed4St* flags!)
    cf.TrackingGeometry.GeometryRotation = True
    cf.FaserActs.TrackingPreset = "tuned"
    cf.TrackingGeometry.MaterialSource = mat_map

    # Collision-free COOL /Tracker/Align injection BEFORE cf.lock()
    # CRITICAL: SqliteFolders MUST be a hashable 1-tuple for Athena 24.0.41 @functools.cache!
    if align_sqlite:
        cf.IOVDb.SqliteInput = os.path.abspath(align_sqlite)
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
    else:
        from AthenaPoolCnvSvc.PoolReadConfig import PoolReadCfg
        acc.merge(PoolReadCfg(cf))
        if explicit_coll:
            ev_sel = acc.getService("EventSelector")
            ev_sel.CollectionType = "ExplicitROOT"
            ev_sel.InputCollections = [f"PFN:{os.path.abspath(explicit_coll)}"]
            acc.getService("AthenaPoolCnvSvc").InputPoolAttributes = [
                "DatabaseName = '*'; ContainerName = 'CollectionTree'; TREE_CACHE = '0'"
            ]

    acc.merge(FaserGeometryCfg(cf))
    acc.merge(MagneticFieldSvcCfg(cf))

    # Append alignment POOL catalog AFTER PoolReadCfg & FaserGeometryCfg (ZERO clash with CWD PoolFileCatalog.xml!)
    if align_catalog:
        pool_svc = acc.getService("PoolSvc")
        align_cat_uri = f"xmlcatalog_file:{os.path.abspath(align_catalog)}"
        cur_cats = list(pool_svc.ReadCatalog) if pool_svc.ReadCatalog else []
        if align_cat_uri not in cur_cats:
            pool_svc.ReadCatalog = cur_cats + [align_cat_uri]

    # Explicit sequencer hierarchy: S233GatedSeq[ S233PreClusterSeq -> S233FilterSeq -> S233RecoSeq ]
    acc.addSequence(CompFactory.AthSequencer("S233GatedSeq", StopOverride=False), parentName="AthAlgSeq")
    acc.addSequence(CompFactory.AthSequencer("S233PreClusterSeq", StopOverride=False), parentName="S233GatedSeq")
    acc.addSequence(CompFactory.AthSequencer("S233FilterSeq", StopOverride=False), parentName="S233GatedSeq")
    acc.addSequence(CompFactory.AthSequencer("S233RecoSeq", StopOverride=False), parentName="S233GatedSeq")

    # 1. Pre-Filter TruthCnv & Clusterization (ZERO scintillator/Calo reconstruction!)
    if is_mc:
        # Instantiate xAODTruthCnvAlg directly (NEVER xAODTruthCnvAlgCfg which merges OutputStreamCfg("xAOD")!)
        truth_cnv = CompFactory.xAODMaker.xAODTruthCnvAlg(
            "xAODTruthCnvAlg",
            WriteTruthMetaData=False,
            AODContainerName="TruthEvent",
            EventInfo="McEventInfo",
        )
        acc.addEventAlgo(truth_cnv, sequenceName="S233PreClusterSeq")

    if is_mc or is_bytestream:
        from TrackerPrepRawDataFormation.TrackerPrepRawDataFormationConfig import FaserSCT_ClusterizationCfg
        acc.merge(
            FaserSCT_ClusterizationCfg(cf, DataObjectName="SCT_RDOs", checkBadChannels=True),
            sequenceName="S233PreClusterSeq",
        )
        from TrackerSpacePointFormation.TrackerSpacePointFormationConfig import TrackerSpacePointFinderCfg
        acc.merge(TrackerSpacePointFinderCfg(cf), sequenceName="S233RecoSeq")

    # 2. Lean Quad-Reco inside S233RecoSeq with distinct S233_* StoreGate keys
    k_segfit = "S233_SegmentFit"
    k_segs = "S233_Segments"
    k_4f = "S233_CKFTrackCollection"
    k_4b = "S233_CKFTrackCollectionBackward"
    k_3f = "S233_CKFTrackCollectionWithoutIFT"
    k_3b = "S233_CKFTrackCollectionBackwardWithoutIFT"
    k_4m = "S233_CKFTrackCollectionMerge"
    k_3m = "S233_CKFTrackCollectionMergeWithoutIFT"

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
        sequenceName="S233RecoSeq",
    )
    acc.merge(
        GhostBustersCfg(cf, TrackCollection=k_segfit, OutputCollection=k_segs),
        sequenceName="S233RecoSeq",
    )

    seed_kw = {"seedToolKwargs": {"TrackCollection": k_segs}}
    acc.merge(
        CKF2Cfg(
            cf, actsOutputTag="s233_4st_fwd", OutputCollection=k_4f,
            BackwardPropagation=False, noDiagnostics=True, **seed_kw,
        ),
        sequenceName="S233RecoSeq",
    )
    acc.merge(
        CKF2Cfg(
            cf, name="CKF_Back", actsOutputTag="s233_4st_bwd", OutputCollection=k_4b,
            BackwardPropagation=True, noDiagnostics=True, **seed_kw,
        ),
        sequenceName="S233RecoSeq",
    )
    acc.merge(
        CKF2Cfg(
            cf, name="CKF_woIFT", maskedLayers=[0, 1, 2, 3, 4, 5],
            actsOutputTag="s233_3st_fwd", OutputCollection=k_3f,
            BackwardPropagation=False, noDiagnostics=True, **seed_kw,
        ),
        sequenceName="S233RecoSeq",
    )
    acc.merge(
        CKF2Cfg(
            cf, name="CKF_Back_woIFT", maskedLayers=[0, 1, 2, 3, 4, 5],
            actsOutputTag="s233_3st_bwd", OutputCollection=k_3b,
            BackwardPropagation=True, noDiagnostics=True, **seed_kw,
        ),
        sequenceName="S233RecoSeq",
    )

    # Two explicitly named CompFactory.MergeTracksAlg (Stage 16b BUG-M2..M5 fixed C++ component!)
    acc.addEventAlgo(
        CompFactory.MergeTracksAlg(
            "MergeTrackAlg_4ST",
            TrackCollectionForward=k_4f,
            TrackCollectionBackward=k_4b,
            MergeTrackCollection=k_4m,
        ),
        sequenceName="S233RecoSeq",
    )
    acc.addEventAlgo(
        CompFactory.MergeTracksAlg(
            "MergeTrackAlg_3ST",
            TrackCollectionForward=k_3f,
            TrackCollectionBackward=k_3b,
            MergeTrackCollection=k_3m,
        ),
        sequenceName="S233RecoSeq",
    )

    # Native C++ S233RichIftDumpAlg (Schema 23301) with distinct Mat/NoMat extrapolation tools
    # NOTE: FaserActsExtrapolationTool property is spelled `InteractionMultiScatering` (single 't')!
    tg_acc, acts_tg_tool = ActsTrackingGeometryToolCfg(cf)
    acc.merge(tg_acc)

    extrap_mat = CompFactory.FaserActsExtrapolationTool(
        "S233ExtrapMatTool",
        FieldMode="FASER",
        MaxSteps=10000,
        TrackingGeometryTool=acts_tg_tool,
        InteractionMultiScatering=True,
        InteractionEloss=True,
        InteractionRecord=False,
    )
    extrap_nomat = CompFactory.FaserActsExtrapolationTool(
        "S233ExtrapNoMatTool",
        FieldMode="FASER",
        MaxSteps=10000,
        TrackingGeometryTool=acts_tg_tool,
        InteractionMultiScatering=False,
        InteractionEloss=False,
        InteractionRecord=False,
    )

    rich_alg = CompFactory.S233RichIftDumpAlg(
        "S233RichIftDumpAlg",
        OutputFile=str(args.out_rich_root),
        IsMC=bool(is_mc),
        GeometryRotation=True,
        AlignedS233=bool((not is_mc) and bool(align_sqlite) and (align_mode == "s233")),
        IsCleanAlignmentRaw=bool(is_clean_align),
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
        # 92edaf0d Option A: ALL persisted Trk::Track collections are physical FASER!
        TrackCollectionRotated=[0, 0, 0, 0, 0],
        ExtrapolationTool=extrap_mat,
        ExtrapolationToolNoMat=extrap_nomat,
    )
    acc.addEventAlgo(rich_alg, sequenceName="S233RecoSeq")

    # DBReplicaSvc SQLite mode for real Data (matches faser_reco.py & Stage 231/232)
    if not is_mc:
        replica_svc = acc.getService("DBReplicaSvc")
        replica_svc.COOLSQLiteVetoPattern = ""
        replica_svc.UseCOOLSQLite = True
        replica_svc.UseCOOLFrontier = False
        replica_svc.UseGeomSQLite = True

    event_loop = CompFactory.AthenaEventLoopMgr()
    event_loop.EventPrintoutInterval = 500
    acc.addService(event_loop)

    # CRITICAL: Call foreach_component("*") STRICTLY BEFORE adding any PyAthena.Alg!
    acc.foreach_component("*").OutputLevel = VERBOSE if args.verbose else INFO
    acc.foreach_component("*ClassID*").OutputLevel = INFO
    acc.getService("MessageSvc").Format = "% F%40W%S%7W%R%T %0W%M"

    # 3. Lightweight Filter inside S233FilterSeq (TargetEventFilter or PreCkfGateFilter)
    class S233TargetEventFilter(PyAthena.AthFilterAlgorithm):
        """Event-number filter for grouped data_xaod, data_raw25, clean_align_raw, or fallback mc_rdo."""

        def __init__(self, name: str = "S233TargetEventFilter", targets: set[int] | None = None):
            super(S233TargetEventFilter, self).__init__(name=name)
            self.targets = targets
            self.sg = None
            self.n_proc = 0
            self.n_pass = 0

        def initialize(self):
            self.sg = PyAthena.py_svc("StoreGateSvc")
            if self.sg is None:
                return PyAthena.StatusCode.Failure
            nt = len(self.targets) if self.targets is not None else -1
            self.msg.info(f"S233TargetEventFilter initialized (n_targets={nt})")
            return PyAthena.StatusCode.Success

        def execute(self):
            self.n_proc += 1
            if self.targets is None:
                passed = True
            else:
                ei = self.sg["EventInfo"]
                passed = int(ei.eventNumber()) in self.targets
            if passed:
                self.n_pass += 1
            self.setFilterPassed(passed)
            return PyAthena.StatusCode.Success

        def finalize(self):
            self.msg.info(f"S233TargetEventFilter: passed {self.n_pass}/{self.n_proc}")
            return PyAthena.StatusCode.Success

    class S233PreCkfGateFilter(PyAthena.AthFilterAlgorithm):
        """Lossless pre-CKF SCT_ClusterContainer gate: nS1>=1 && nS2>=1 && nS3>=1 && sum>=6."""

        def __init__(self, name: str = "S233PreCkfGateFilter", disable_gate: bool = False):
            super(S233PreCkfGateFilter, self).__init__(name=name)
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
            self.msg.info(f"S233PreCkfGateFilter initialized (disable_gate={self.disable_gate})")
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
                    self.msg.warning(f"S233PreCkfGateFilter: lookup error ({exc}); fail-open")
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
            self.msg.info(f"S233PreCkfGateFilter: passed {self.n_pass}/{self.n_proc} ({frac:.2f}%)")
            return PyAthena.StatusCode.Success

    # Add PyAthena filter STRICTLY AFTER foreach_component("*")
    target_filter = None
    if target_event_ids is not None or is_xaod:
        target_filter = S233TargetEventFilter("S233TargetEventFilter", targets=target_event_ids)
        acc.addEventAlgo(target_filter, sequenceName="S233FilterSeq")
    else:
        acc.addEventAlgo(
            S233PreCkfGateFilter("S233PreCkfGateFilter", disable_gate=bool(args.disable_pre_ckf_gate)),
            sequenceName="S233FilterSeq",
        )

    sc = acc.run()
    wall_s = time.monotonic() - t0
    log.info("S233 quad-reco (%s) finished in %.2f s (success=%s)", mode, wall_s, sc.isSuccess())
    if not sc.isSuccess():
        return 1
    if explicit_coll and target_event_ids is not None and target_filter is not None:
        max_ev_i = int(args.nevents)
        avail = max(0, len(target_event_ids) - max(0, int(args.skip)))
        expected_pass = avail if max_ev_i < 0 else min(avail, max_ev_i)
        if int(target_filter.n_pass) != expected_pass:
            raise RuntimeError(
                f"EXPLICIT_COLLECTION RECALL MISMATCH: passed={target_filter.n_pass} "
                f"!= expected={expected_pass} (len_targets={len(target_event_ids)}, skip={args.skip}, n_proc={target_filter.n_proc})"
            )
    if not Path(args.out_rich_root).is_file():
        log.error("S233 quad-reco succeeded but output file missing: %s", args.out_rich_root)
        return 2
    return 0


# ---------------------------------------------------------------------------
# 4. CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Stage 233 Native 92edaf0d Env C Quad-Reco & G4 Sim Driver")
    ap.add_argument(
        "--input-mode",
        required=True,
        choices=["data_xaod", "mc_rdo", "data_raw25", "clean_align_raw", "mfis_gen", "calonu_nh_gen"],
    )
    ap.add_argument("--geom", required=True, help="TI12{Data,MC}{03,04,05,CaloNu}")
    ap.add_argument("--cond", default="", help="Optional GlobalTag override")
    ap.add_argument("--material-map", default=DEFAULT_MATERIAL_MAP, help="Uncompressed rotated FASERNU-04 JSON material map")
    ap.add_argument(
        "--align-mode",
        default="auto",
        choices=["auto", "official", "oscar", "s232", "s233"],
        help="4-way alignment mode (controls AlignedS233 flag & default S233_ACTS_IFT_ZSHIFT_MM)",
    )
    ap.add_argument("--align-sqlite", default="", help="Optional COOL /Tracker/Align SQLite DB")
    ap.add_argument("--align-catalog", default="", help="Optional POOL XML catalog for align-sqlite")
    ap.add_argument(
        "--acts-ift-zshift-mm",
        type=float,
        default=None,
        help="Optional explicit S233_ACTS_IFT_ZSHIFT_MM override in [-60, +5] mm (default: -25.0 for s232/s233 Data, 0.0 else)",
    )
    ap.add_argument("--explicit-collection", default="", help="ExplicitROOT POOLCollectionTree ROOT file")
    ap.add_argument("--target-events-json", default="", help="Target event-ID JSON for S233TargetEventFilter")
    ap.add_argument("--inputs", nargs="*", default=[], help="Input xAOD / RDO / raw files")
    ap.add_argument("--out-rich-root", default="s233_rich_ift_raw.root", help="Output Schema 23301 raw ROOT file")
    ap.add_argument("--run-iov-id", type=int, default=0, help="Explicit run_iov_id for wafer frame table (0=run)")
    ap.add_argument("--max-tracks-per-coll", type=int, default=12, help="Max long tracks per collection")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--nevents", type=int, default=-1)
    ap.add_argument("--disable-pre-ckf-gate", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    # Sim-mode arguments (mfis_gen / calonu_nh_gen)
    ap.add_argument("--run", type=int, default=294902)
    ap.add_argument("--segment", type=int, default=0)
    ap.add_argument("--short-tag", default="S233SIM")
    ap.add_argument("--out-hits", default="")
    ap.add_argument("--physics-list", default="FTFP_BERT")
    ap.add_argument("--fieldmap-datapath", default="")
    ap.add_argument("--pos-mode", default="rect", choices=["rect", "annulus"])
    ap.add_argument("--ang-mode", default="box", choices=["box", "iso_gauss"])
    ap.add_argument("--xrange", nargs=2, type=float, default=[-240.0, -130.0])
    ap.add_argument("--yrange", nargs=2, type=float, default=[-170.0, 130.0])
    ap.add_argument("--xpos", type=float, default=0.0)
    ap.add_argument("--ypos", type=float, default=0.0)
    ap.add_argument("--zpos", type=float, default=-3200.0)
    ap.add_argument("--radius", nargs=2, type=float, default=[0.0, 110.0])
    ap.add_argument("--angle", type=float, default=0.005)
    ap.add_argument("--ang-distr", default="")
    ap.add_argument("--min-e", type=float, default=25.0)
    ap.add_argument("--max-e", type=float, default=2000.0)
    ap.add_argument("--nh-pid", type=int, default=310)
    return ap


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()
    if args.input_mode in ("mfis_gen", "calonu_nh_gen"):
        return run_mfis_or_nh_sim(args)
    return run_quad_reco(args)


if __name__ == "__main__":
    raise SystemExit(main())
