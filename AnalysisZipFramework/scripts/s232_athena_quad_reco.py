#!/usr/bin/env python3
"""
s232_athena_quad_reco.py — Stage 232 Lean Env C Athena ComponentAccumulator Driver.

Supports five modes (`--input-mode`):
  - data_xaod     : Grouped target-event single-pass aligned quad-reco (`CKF_3ST`, `Orig_3ST`,
                    `CKF_4ST_Fwd`, `CKF_4ST_Bwd`, `CKF_4ST_Bi`) + `S232RichIftDumpAlg`
  - mc_rdo        : Digitized MC RDO -> single-pass quad-reco + `S232RichIftDumpAlg`
  - data_raw25    : Raw 2025 ByteStream -> clusterization + target/cluster gate + quad-reco
                    + `S232RichIftDumpAlg`
  - mfis_gen      : Targeted lf_ext260 > 0 3D-Yoke MFIS ParticleGun + G4 simulation
  - calonu_nh_gen : Custom TI12MCCaloNu Neutral Hadron ParticleGun + G4 simulation

Hard Stage 232 Invariants (arch_plan_stage232.md §2–§3, §4.3(c)):
  1. Single-pass quad-reco with `Output.doWritexAOD = False` (ZERO xAODs written).
  2. ZERO ntuple dumper, ZERO scintillator wave reco, ZERO calo reco on Wave-1 reco jobs
     (~3x faster Athena CPU; PMT/Calo/Truth/Weight join by `(run, event_id, uid64)`).
  3. `GeometryRotation = True` paired strictly with complete rotated FASERNU-04 material map
     (`material-maps-fasernu04-complete-rotated-rowmajor.json.gz`).
  4. Collision-free COOL `/Tracker/Align` injection (`TRACKER-ALIGN-S232`):
       - BEFORE `cf.lock()`: `cf.IOVDb.SqliteInput` + `cf.IOVDb.SqliteFolders = ("/Tracker/Align",)`
         (MUST be a hashable 1-tuple for Athena 24.0.41 `IOVDbSvcConfig.getSqliteContent` `@functools.cache`!)
       - AFTER `PoolReadCfg` & `FaserGeometryCfg`: append `xmlcatalog_file:<align_catalog>` to
         `PoolSvc.ReadCatalog` WITHOUT touching CWD `PoolFileCatalog.xml` (zero `ExplicitROOT` clash!).
  5. Two distinct `FaserActsExtrapolationTool` instances passed to `S232RichIftDumpAlg`:
       - `S232ExtrapMatTool`   (`InteractionMultiScatering=True,  InteractionEloss=True`)
       - `S232ExtrapNoMatTool` (`InteractionMultiScatering=False, InteractionEloss=False`)
  6. Distinct StoreGate keys (`S232_*`) + two explicitly named `CompFactory.MergeTracksAlg`
     (`MergeTrackAlg_4ST`, `MergeTrackAlg_3ST`).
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
):
    os.environ[_env_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

# ---------------------------------------------------------------------------
# 1. Locked Constants & Helpers (Zero Stage-231 Mutation)
# ---------------------------------------------------------------------------

DEFAULT_MATERIAL_MAP = (
    "/eos/home-x/xcheng/FASER/geoRotation_test_results/stage16_matrix/builds/"
    "exp_stage16_kf_merge_fix/run/data/FaserActsGeometry/"
    "material-maps-fasernu04-complete-rotated-rowmajor.json.gz"
)

# Hashable 1-tuple required by Athena 24.0.41 IOVDbSvcConfig.getSqliteContent (@functools.cache)
ALIGN_SQLITE_FOLDERS: tuple[str, ...] = ("/Tracker/Align",)

# Custom TI12MCCaloNu Neutral Hadron Gun PDG masses [MeV] (PDG 2024)
NH_SPECIES_MASS_MEV: dict[int, float] = {
    310: 497.611,    # K_S^0
    130: 497.611,    # K_L^0
    2112: 939.565,   # n
    -2112: 939.565,  # nbar
    3122: 1115.683,  # Lambda
    -3122: 1115.683, # Lambdabar
}

# Verified CVMFS /WAVE/DAQ/Range lower bound for 2025 raw ByteStream decoding
RAW25_MIN_WAVE_RANGE_RUN = 19635

# Verified broken/offline official EOS rec/ xAODs (fail-closed guard matching Stage 231)
KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS: frozenset[str] = frozenset(
    {
        "Faser-Physics-022311-00082-p0015-xAOD.root",
        "Faser-Physics-015024-00309-r0022-xAOD.root",
    }
)


def _validate_reco_inputs(mode: str, input_files: list[str], run_hint: int = 0) -> None:
    """Fail-closed input guard for data_raw25 (/WAVE/DAQ/Range >= 19635) and known-corrupt data_xaod."""
    if not input_files:
        raise ValueError("At least one input file (--inputs) is required")
    if mode == "data_raw25":
        found_runs: list[int] = []
        if int(run_hint) > 0:
            found_runs.append(int(run_hint))
        for fp in input_files:
            m = re.search(r"Faser-Physics-(\d{6})-", str(fp))
            if m:
                found_runs.append(int(m.group(1)))
        if not found_runs:
            raise ValueError(
                f"data_raw25 mode requires verifiable 6-digit run number (>= {RAW25_MIN_WAVE_RANGE_RUN}) "
                f"in --inputs or --run; got inputs={input_files[:2]!r}"
            )
        bad_runs = sorted({r for r in found_runs if r < RAW25_MIN_WAVE_RANGE_RUN})
        if bad_runs:
            raise ValueError(
                f"FAIL-CLOSED RAW25 RANGE GUARD: run(s) {bad_runs} < RAW25_MIN_WAVE_RANGE_RUN "
                f"({RAW25_MIN_WAVE_RANGE_RUN}); CVMFS /WAVE/DAQ/Range has an IOV gap below 19635!"
            )
    elif mode == "data_xaod":
        bad_xaods = []
        for fp in input_files:
            bn = Path(str(fp).split("?")[0]).name
            if bn in KNOWN_CORRUPT_OR_OFFLINE_OFFICIAL_XAODS:
                bad_xaods.append(bn)
        if bad_xaods:
            raise ValueError(
                f"FAIL-CLOSED CORRUPT XAOD GUARD: refusing known corrupt/offline official xAOD(s): "
                f"{sorted(set(bad_xaods))}"
            )


def _resolve_geom_and_cond(geom: str, is_mc: bool, cond_override: str) -> tuple[str, str]:
    """Map FASER geom tag -> (FaserVersion, GlobalTag)."""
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
    print(f"[s232] PathResolver verified ext260 (105x105) field map: {resolved}", flush=True)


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
    log.info("S232 %s G4FaserAlg finished in %.2f s", args.input_mode, time.monotonic() - t0)
    return 0 if sc.isSuccess() else 1


# ---------------------------------------------------------------------------
# 3. Lean Single-Pass Aligned Quad-Reco + S232RichIftDumpAlg Driver
# ---------------------------------------------------------------------------

def run_quad_reco(args: argparse.Namespace) -> int:
    """Run lean single-pass quad-reco (CKF_3ST, Orig_3ST, 4ST Fwd/Bwd/Bi) + S232RichIftDumpAlg."""
    if args.fieldmap_datapath:
        _verify_ext260_fieldmap_datapath(args.fieldmap_datapath, require_ext260=True)

    t0 = time.monotonic()
    mode = str(args.input_mode)
    is_mc = (mode == "mc_rdo")
    is_xaod = (mode == "data_xaod")
    is_raw25 = (mode == "data_raw25")

    input_files = [f for f in args.inputs if f]
    _validate_reco_inputs(mode, input_files, run_hint=int(getattr(args, "run_iov_id", 0) or 0))

    mat_map = str(args.material_map or DEFAULT_MATERIAL_MAP).strip()
    if not Path(mat_map).is_file():
        raise FileNotFoundError(f"Missing rotated material map: {mat_map}")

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

    # Opt-in ACTS Station_0 approach-box shift (-25.0 mm from nominal ProtoLayer midpoints
    # -1891.65/-1860.15/-1828.65 mm) ONLY when aligned Real Data COOL DB is active:
    # nominal MC / unaligned runs explicitly clear S232_ACTS_IFT_ZSHIFT_MM -> 0.0 mm (0-ULP identical to OV_S16).
    if (not is_mc) and bool(align_sqlite):
        os.environ.setdefault("S232_ACTS_IFT_ZSHIFT_MM", "-25.0")
    else:
        os.environ.pop("S232_ACTS_IFT_ZSHIFT_MM", None)

    # Validate optional ExplicitROOT POOL collection (supported on data_xaod AND mc_rdo!)
    explicit_coll = str(args.explicit_collection or "").strip()
    if explicit_coll:
        if is_raw25:
            raise ValueError("--explicit-collection is not supported in data_raw25 ByteStream mode")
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

    # Mandatory GeoRotation + Complete FASERNU-04 Rotated Material Map (arch_plan_stage232.md §2.1)
    cf.TrackingGeometry.GeometryRotation = True
    cf.TrackingGeometry.UseFixed4StMaterialMap = True
    cf.TrackingGeometry.UseCompleteFASERNU04MaterialMap = True
    cf.TrackingGeometry.MaterialSource = mat_map

    # Clean collision-free COOL /Tracker/Align injection BEFORE cf.lock() (§2.2 Step B)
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
    if is_raw25:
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

    # Explicit sequencer hierarchy: S232GatedSeq[ S232PreClusterSeq -> S232FilterSeq -> S232RecoSeq ]
    acc.addSequence(CompFactory.AthSequencer("S232GatedSeq", StopOverride=False), parentName="AthAlgSeq")
    acc.addSequence(CompFactory.AthSequencer("S232PreClusterSeq", StopOverride=False), parentName="S232GatedSeq")
    acc.addSequence(CompFactory.AthSequencer("S232FilterSeq", StopOverride=False), parentName="S232GatedSeq")
    acc.addSequence(CompFactory.AthSequencer("S232RecoSeq", StopOverride=False), parentName="S232GatedSeq")

    # 1. Pre-Filter TruthCnv & Clusterization (ZERO scintillator/Calo reconstruction!)
    if is_mc:
        # Instantiate xAODTruthCnvAlg directly (NEVER xAODTruthCnvAlgCfg which merges OutputStreamCfg("xAOD")!)
        truth_cnv = CompFactory.xAODMaker.xAODTruthCnvAlg(
            "xAODTruthCnvAlg",
            WriteTruthMetaData=False,
            AODContainerName="TruthEvent",
            EventInfo="McEventInfo",
        )
        acc.addEventAlgo(truth_cnv, sequenceName="S232PreClusterSeq")

    if is_mc or is_raw25:
        from TrackerPrepRawDataFormation.TrackerPrepRawDataFormationConfig import FaserSCT_ClusterizationCfg
        acc.merge(
            FaserSCT_ClusterizationCfg(cf, DataObjectName="SCT_RDOs", checkBadChannels=True),
            sequenceName="S232PreClusterSeq",
        )
        from TrackerSpacePointFormation.TrackerSpacePointFormationConfig import TrackerSpacePointFinderCfg
        acc.merge(TrackerSpacePointFinderCfg(cf), sequenceName="S232RecoSeq")

    # 2. Lean Quad-Reco inside S232RecoSeq with distinct S232_* StoreGate keys
    k_segfit = "S232_SegmentFit"
    k_segs = "S232_Segments"
    k_4f = "S232_CKFTrackCollection"
    k_4b = "S232_CKFTrackCollectionBackward"
    k_3f = "S232_CKFTrackCollectionWithoutIFT"
    k_3b = "S232_CKFTrackCollectionBackwardWithoutIFT"
    k_4m = "S232_CKFTrackCollectionMerge"
    k_3m = "S232_CKFTrackCollectionMergeWithoutIFT"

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
        sequenceName="S232RecoSeq",
    )
    acc.merge(
        GhostBustersCfg(cf, TrackCollection=k_segfit, OutputCollection=k_segs),
        sequenceName="S232RecoSeq",
    )

    seed_kw = {"seedToolKwargs": {"TrackCollection": k_segs}}
    acc.merge(
        CKF2Cfg(
            cf, actsOutputTag="s232_4st_fwd", OutputCollection=k_4f,
            BackwardPropagation=False, noDiagnostics=True, **seed_kw,
        ),
        sequenceName="S232RecoSeq",
    )
    acc.merge(
        CKF2Cfg(
            cf, name="CKF_Back", actsOutputTag="s232_4st_bwd", OutputCollection=k_4b,
            BackwardPropagation=True, noDiagnostics=True, **seed_kw,
        ),
        sequenceName="S232RecoSeq",
    )
    acc.merge(
        CKF2Cfg(
            cf, name="CKF_woIFT", maskedLayers=[0, 1, 2, 3, 4, 5],
            actsOutputTag="s232_3st_fwd", OutputCollection=k_3f,
            BackwardPropagation=False, noDiagnostics=True, **seed_kw,
        ),
        sequenceName="S232RecoSeq",
    )
    acc.merge(
        CKF2Cfg(
            cf, name="CKF_Back_woIFT", maskedLayers=[0, 1, 2, 3, 4, 5],
            actsOutputTag="s232_3st_bwd", OutputCollection=k_3b,
            BackwardPropagation=True, noDiagnostics=True, **seed_kw,
        ),
        sequenceName="S232RecoSeq",
    )

    # Two explicitly named CompFactory.MergeTracksAlg (avoids MergeTrackCfg singleton name clash)
    acc.addEventAlgo(
        CompFactory.MergeTracksAlg(
            "MergeTrackAlg_4ST",
            TrackCollectionForward=k_4f,
            TrackCollectionBackward=k_4b,
            MergeTrackCollection=k_4m,
        ),
        sequenceName="S232RecoSeq",
    )
    acc.addEventAlgo(
        CompFactory.MergeTracksAlg(
            "MergeTrackAlg_3ST",
            TrackCollectionForward=k_3f,
            TrackCollectionBackward=k_3b,
            MergeTrackCollection=k_3m,
        ),
        sequenceName="S232RecoSeq",
    )

    # Native C++ S232RichIftDumpAlg with BOTH material-included and material-free extrapolation tools
    # NOTE: FaserActsExtrapolationTool property is spelled `InteractionMultiScatering` (single 't')!
    tg_acc, acts_tg_tool = ActsTrackingGeometryToolCfg(cf)
    acc.merge(tg_acc)

    extrap_mat = CompFactory.FaserActsExtrapolationTool(
        "S232ExtrapMatTool",
        FieldMode="FASER",
        MaxSteps=10000,
        TrackingGeometryTool=acts_tg_tool,
        InteractionMultiScatering=True,
        InteractionEloss=True,
        InteractionRecord=False,
    )
    extrap_nomat = CompFactory.FaserActsExtrapolationTool(
        "S232ExtrapNoMatTool",
        FieldMode="FASER",
        MaxSteps=10000,
        TrackingGeometryTool=acts_tg_tool,
        InteractionMultiScatering=False,
        InteractionEloss=False,
        InteractionRecord=False,
    )

    rich_alg = CompFactory.S232RichIftDumpAlg(
        "S232RichIftDumpAlg",
        OutputFile=str(args.out_rich_root),
        IsMC=bool(is_mc),
        GeometryRotation=True,
        AlignedS232=bool(align_sqlite),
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
        TrackCollectionRotated=[1, 0, 1, 1, 1],
        ExtrapolationTool=extrap_mat,
        ExtrapolationToolNoMat=extrap_nomat,
    )
    acc.addEventAlgo(rich_alg, sequenceName="S232RecoSeq")

    # DBReplicaSvc SQLite mode for real Data (matches faser_reco.py & Stage 231)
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

    # 3. Lightweight Filter inside S232FilterSeq (TargetEventFilter or PreCkfGateFilter)
    class S232TargetEventFilter(PyAthena.AthFilterAlgorithm):
        """Event-number filter for grouped data_xaod, data_raw25, or fallback mc_rdo."""

        def __init__(self, name: str = "S232TargetEventFilter", targets: set[int] | None = None):
            super(S232TargetEventFilter, self).__init__(name=name)
            self.targets = targets
            self.sg = None
            self.n_proc = 0
            self.n_pass = 0

        def initialize(self):
            self.sg = PyAthena.py_svc("StoreGateSvc")
            if self.sg is None:
                return PyAthena.StatusCode.Failure
            nt = len(self.targets) if self.targets is not None else -1
            self.msg.info(f"S232TargetEventFilter initialized (n_targets={nt})")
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
            self.msg.info(f"S232TargetEventFilter: passed {self.n_pass}/{self.n_proc}")
            return PyAthena.StatusCode.Success

    class S232PreCkfGateFilter(PyAthena.AthFilterAlgorithm):
        """Lossless pre-CKF SCT_ClusterContainer gate: nS1>=1 && nS2>=1 && nS3>=1 && sum>=6."""

        def __init__(self, name: str = "S232PreCkfGateFilter", disable_gate: bool = False):
            super(S232PreCkfGateFilter, self).__init__(name=name)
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
            self.msg.info(f"S232PreCkfGateFilter initialized (disable_gate={self.disable_gate})")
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
                    self.msg.warning(f"S232PreCkfGateFilter: lookup error ({exc}); fail-open")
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
            self.msg.info(f"S232PreCkfGateFilter: passed {self.n_pass}/{self.n_proc} ({frac:.2f}%)")
            return PyAthena.StatusCode.Success

    # Add PyAthena filter STRICTLY AFTER foreach_component("*")
    target_filter = None
    if target_event_ids is not None or is_xaod:
        target_filter = S232TargetEventFilter("S232TargetEventFilter", targets=target_event_ids)
        acc.addEventAlgo(
            target_filter,
            sequenceName="S232FilterSeq",
        )
    else:
        acc.addEventAlgo(
            S232PreCkfGateFilter("S232PreCkfGateFilter", disable_gate=bool(args.disable_pre_ckf_gate)),
            sequenceName="S232FilterSeq",
        )

    sc = acc.run()
    wall_s = time.monotonic() - t0
    log.info("S232 quad-reco (%s) finished in %.2f s (success=%s)", mode, wall_s, sc.isSuccess())
    if not sc.isSuccess():
        return 1
    # Fail-closed Design A1 ExplicitROOT recall check: every indexed target MUST pass!
    if explicit_coll and target_event_ids is not None and target_filter is not None:
        max_ev_i = int(args.nevents)
        expected_pass = len(target_event_ids) if max_ev_i < 0 else min(len(target_event_ids), max_ev_i)
        if int(target_filter.n_pass) != expected_pass:
            raise RuntimeError(
                f"EXPLICIT_COLLECTION RECALL MISMATCH: passed={target_filter.n_pass} "
                f"!= expected={expected_pass} (len_targets={len(target_event_ids)}, n_proc={target_filter.n_proc})"
            )
    if not Path(args.out_rich_root).is_file():
        log.error("S232 quad-reco succeeded but output file missing: %s", args.out_rich_root)
        return 2
    return 0


# ---------------------------------------------------------------------------
# 4. CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Stage 232 Lean Env C Quad-Reco & G4 Sim Driver")
    ap.add_argument(
        "--input-mode",
        required=True,
        choices=["data_xaod", "mc_rdo", "data_raw25", "mfis_gen", "calonu_nh_gen"],
    )
    ap.add_argument("--geom", required=True, help="TI12{Data,MC}{03,04,05,CaloNu}")
    ap.add_argument("--cond", default="", help="Optional GlobalTag override")
    ap.add_argument("--material-map", default=DEFAULT_MATERIAL_MAP, help="Rotated FASERNU-04 material map")
    ap.add_argument("--align-sqlite", default="", help="Optional COOL /Tracker/Align SQLite DB (TRACKER-ALIGN-S232)")
    ap.add_argument("--align-catalog", default="", help="Optional POOL XML catalog for align-sqlite")
    ap.add_argument("--explicit-collection", default="", help="ExplicitROOT POOLCollectionTree ROOT file")
    ap.add_argument("--target-events-json", default="", help="Target event-ID JSON for S232TargetEventFilter")
    ap.add_argument("--inputs", nargs="*", default=[], help="Input xAOD / RDO / raw files")
    ap.add_argument("--out-rich-root", default="s232_rich_ift_raw.root", help="Output Schema 23201 raw ROOT file")
    ap.add_argument("--run-iov-id", type=int, default=0, help="Explicit run_iov_id for wafer frame table (0=run)")
    ap.add_argument("--max-tracks-per-coll", type=int, default=12, help="Max long tracks per collection")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--nevents", type=int, default=-1)
    ap.add_argument("--disable-pre-ckf-gate", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    # Sim-mode arguments (mfis_gen / calonu_nh_gen)
    ap.add_argument("--run", type=int, default=294902)
    ap.add_argument("--segment", type=int, default=0)
    ap.add_argument("--short-tag", default="S232SIM")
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
