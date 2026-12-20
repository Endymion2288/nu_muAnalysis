#!/usr/bin/env python3
"""
s230_p1_mfis3d_and_p2_dynamic_r.py -- Stage 230 WP3:
  P1b: Unified exact signed 3D FaserFieldTable_v2 (ext260 + vanilla v2) GPU/CPU FP64 f^(2)
       (direct full-box trilinear lookup, +1e-5 T outside the box as FaserFieldCache.h:158-161,
       right-handed Lorentz RK4 in (x, y, sx, sy) with Nd2Fe14B MCS/eloss in D0/D1/D2,
       zero-MCS RK4 back-extrapolation S1 -> IFT -> VetoNu), strict < 1e-12 GPU/CPU parity,
       blind VR1/VR2 closure with the WP2 3D (E, r, phi) flux, and 2-fold RB-CV MFIS on the
       360k 12-stratum 3D-yoke pilot (B_geom, UL90, Kish N_eff, PSIS k-hat, rho_12, M_1,
       3ST vs 4ST-KF, horizontal vs vertical sector, E0/E1/Band_L/Band_H) + cell LUT export.
  P2 : Fixed-other-cuts dynamic r_max boundary study (B0_R100 baseline, Ref_R95, Ref_R105,
       B1_Rpz_th, B2_Rpz_th_phi, B3_r_plus_ksig, B4_combined) with 9-class + 30-bin Woodbury,
       2-fold event_id%2 OOF CV, unblinded 2022-24 admitted [100,105) closure on the 155
       forensic events (+ 4r16 retrack) and the 6-gate SAFE-OPEN verdict.

Strict 2-Env isolation (ZERO `import ROOT` anywhere in this file):
  --stage extract  : Env A (LCG_109, 1-core CPU, lazy uproot)      -> s230_wp3_staged.npz
  --stage p1b_mfis : Env B (LCG_109_cuda, --device cuda_strict)    -> p1_flux3d_yoke/ + LUT
  --stage p2_dynr  : Env B (LCG_109_cuda, 1-core)                  -> p2_dynamic_r/
"""
from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS",
):
    os.environ[_env_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/xcheng_s230_cache/cupy_cache")

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# ---------------------------------------------------------------------------
# 1. Locked constants (ZERO top-level ROOT / uproot / cupy / torch / matplotlib)
# ---------------------------------------------------------------------------
SCHEMA_VERSION = 23003
MAX_UNBLINDED_RUN_2224 = 17230
EXPECTED_STRATA_HASH = "018d47ef39a40edc"
DEFAULT_CACHE_DIR = Path("/tmp/xcheng_s230_cache")
DEFAULT_P1_DIR = REPO_DIR / "workbook" / "stage230_study" / "p1_flux3d_yoke"
DEFAULT_P2_DIR = REPO_DIR / "workbook" / "stage230_study" / "p2_dynamic_r"
CVMFS_FIELDMAP_V2 = Path("/cvmfs/faser.cern.ch/repo/sw/software/22.0/faser/offline/ReleaseData/v20/MagneticFieldMaps/FaserFieldTable_v2.root")
DEFAULT_EXT260 = DEFAULT_CACHE_DIR / "MagneticFieldMaps" / "FaserFieldTable_v2_ext260.root"
DEFAULT_S227_CALIB = REPO_DIR / "workbook" / "stage227_study" / "hardware_and_flux" / "s227_hardware_and_flux_calib.json"
DEFAULT_S227_VETOGM_TSV = REPO_DIR / "workbook" / "stage227_study" / "hardware_and_flux" / "vetogm_per_run_calib.tsv"
DEFAULT_S227_ATLAS_SUMMARY = REPO_DIR / "workbook" / "stage227_study" / "atlas_and_benchmark" / "summary.json"
DEFAULT_S228_WP2_SUMMARY = REPO_DIR / "workbook" / "stage228_study" / "p0_ben_ineff" / "summary.json"
DEFAULT_S229_P1_SUMMARY = REPO_DIR / "workbook" / "stage229_study" / "p1_5way_105mm" / "summary.json"
DEFAULT_S229_VR_SUMMARY = REPO_DIR / "workbook" / "stage229_study" / "p2_p3_flux_r105" / "p2a_flux_vr_summary.json"
DEFAULT_S229_KAPPA_TSV = REPO_DIR / "workbook" / "stage229_study" / "p0_yoke_resp" / "kappa_kernel_params.tsv"
DEFAULT_TRANSFER_4ST = REPO_DIR / "workbook" / "stage226_study" / "georot_4st_pilot" / "transfer_tensors_4st.json"

# Exact field / geometry constants (s230_bfield3d_facts.md; FaserFieldCache.h:158-161 default B)
FIELD_OUT_B_T = 1.0e-5
C_LIGHT_GEV_PER_T_MM = 0.299792458e-3
Z_GEN_MM = -3200.0
Z_FNB0_MM, Z_FNB1_MM = -3026.535, -1984.825
Z_PB0_MM, Z_PB1_MM = -1744.65, -1644.65
Z_IFT_MM, Z_VN_MM = -1609.65, -3112.0
Z_S1_MM, Z_S2_MM, Z_S3_MM = 47.4, 1237.4, 2427.4
D0_Z, D1_Z, D2_Z = (-1565.3, -65.3), (137.4, 1137.4), (1337.4, 2337.4)
NDFEB_R_IN_MM, NDFEB_R_OUT_MM = 100.0, 215.0
NDFEB_X0_MM = 14.5
NDFEB_RHO_GCM3 = 5.8
# Mass-weighted Bethe minimum for Nd2Fe14B (w_Nd=0.267 x 1.20, w_Fe=0.723 x 1.451, w_B=0.010 x 1.623 MeV cm^2/g)
NDFEB_DEDX_MIP_MEV_CM2_G = 0.267 * 1.20 + 0.723 * 1.451 + 0.010 * 1.623
NDFEB_DEDX_GEV_PER_MM = NDFEB_DEDX_MIP_MEV_CM2_G * NDFEB_RHO_GCM3 * 1.0e-4
PB_X0_MM, PB_DEDX_GEV_PER_MM = 5.612, 0.00127
# (z0, z1, n_steps, material) ; material 0=none, 1=FASERnu/CaloNu box, 2=Pb plate, 3=Nd2Fe14B dipoles
FWD_SEGMENTS: tuple[tuple[float, float, int, int], ...] = (
    (Z_GEN_MM, Z_FNB0_MM, 1, 0), (Z_FNB0_MM, Z_FNB1_MM, 8, 1), (Z_FNB1_MM, Z_PB0_MM, 2, 0),
    (Z_PB0_MM, Z_PB1_MM, 2, 2), (Z_PB1_MM, Z_IFT_MM, 1, 0), (Z_IFT_MM, Z_S1_MM, 32, 3),
    (Z_S1_MM, Z_S2_MM, 24, 3), (Z_S2_MM, Z_S3_MM, 24, 3),
)
BACK_SEGMENTS: tuple[tuple[float, float, int], ...] = ((Z_S1_MM, Z_IFT_MM, 32), (Z_IFT_MM, Z_VN_MM, 8))

N_FCOLS, N_VRCOLS, N_GATES = 40, 23, 8
GATE_NAMES = ("R95", "R100", "R105", "SH95_105", "SH100_105", "WP2", "R100_IFT100", "R105_IFT100")
SECTORS = ("all", "horiz", "vert")
K0_COLS = ("r_max_k0", "r_ift_k0", "r_vn_k0", "theta_k0", "pz0_k0", "x_max_k0", "y_max_k0", "q_reco_k0",
           "p_tht_k0", "f_wall_k0", "p_s1_k0", "p_lt1_k0", "x_s1_k0", "y_s1_k0")
MFIS_WPS = ("R95", "R100", "R105", "R105_vert", "R105_guard", "WP2_circle", "SH95_105", "SH100_105")
MFIS_BANDS = (("all", 0.0, 1.0e9), ("E0", 25.0, 55.0), ("E1", 55.0, 100.0), ("Band_L", 25.0, 100.0), ("Band_H", 100.0, 1.0e9))
BFAKE_SHAPE = (13, 5, 5, 9, 2, 3, 2)
OI = {"blue": "#0072B2", "orange": "#E69F00", "vermilion": "#D55E00", "green": "#009E73",
      "purple": "#CC79A7", "sky": "#56B4E9", "black": "#1A1A1A", "gray": "#777777"}


# ---------------------------------------------------------------------------
# 2. Generic I/O helpers (frozen S229 helpers re-used; JSON allow_nan=False)
# ---------------------------------------------------------------------------
def _safe_float(val: Any, default: float = float("nan")) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else default
    except (TypeError, ValueError):
        return default


def _sanitize(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    return obj


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".s230.tmp")
    tmp.write_text(json.dumps(_sanitize(obj), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_tsv(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        fh.write("\t".join(header) + "\n")
        for r in rows:
            fh.write("\t".join(str(v) for v in r) + "\n")


def _fmt(v: Any, nd: int = 6) -> str:
    fv = _safe_float(v)
    return f"{fv:.{nd}g}" if math.isfinite(fv) else "nan"


def _load_npz(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with np.load(path, allow_pickle=False) as npz:
        arrs = {k: np.asarray(npz[k]) for k in npz.files if k != "meta_json"}
        meta = json.loads(str(npz["meta_json"].item())) if "meta_json" in npz.files else {}
    return arrs, meta


def _load_json(path: Path) -> dict[str, Any]:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def _prefixed(staged: Mapping[str, np.ndarray], pfx: str) -> dict[str, np.ndarray]:
    return {k[len(pfx):]: v for k, v in staged.items() if k.startswith(pfx)}


def _assert_unblinded_runs(runs: np.ndarray, label: str) -> int:
    r = np.asarray(runs, dtype=np.int64)
    mx = int(np.max(r)) if r.size > 0 else 0
    if mx > MAX_UNBLINDED_RUN_2224:
        raise RuntimeError(f"BLINDING ABORT: {label} has run={mx} > {MAX_UNBLINDED_RUN_2224}!")
    return mx


# ---------------------------------------------------------------------------
# 3. Stage EXTRACT (Env A ONLY: lazy uproot, ZERO ROOT / cupy / torch)
# ---------------------------------------------------------------------------
PILOT_COLS = (
    "run", "event_id", "stratum_id", "is_calonu_geom", "is_canary", "e_band", "truth_pdg",
    "has_lead_track", "charge", "n_meas", "n_layers", "n_hits_st0", "in_station0",
    "has_lead_4st", "charge_4st", "n_meas_4st", "n_layers_4st", "in_st0_4st", "n_s0_sides_4st",
    "log_q_mfis_slope", "log_q_stratum_slope", "truth_e_gev", "truth_vx_mm", "truth_vy_mm", "truth_vz_mm",
    "truth_sx", "truth_sy", "truth_r_max_s123", "p0_gev", "pz0_gev", "px0_gev", "py0_gev", "pz1_gev", "py1_gev",
    "ndof", "chi2_ndf", "theta_mrad", "phi_rad", "r_max", "r_ift", "x_ift", "y_ift", "r_vn", "x_vn", "y_vn",
    "q0_raw", "q1_raw", "v20_q", "v21_q", "tim_q_match", "ps0_q", "ps1_q",
    "p0_4st", "pz0_4st", "px0_4st", "py0_4st", "px1_4st", "py1_4st", "pz1_4st", "ndof_4st", "chi2_ndf_4st",
    "theta_4st", "phi_4st", "r_max_4st", "r_ift_4st", "x_ift_4st", "y_ift_4st", "r_vn_4st", "x_vn_4st", "y_vn_4st",
    "seg1_tx", "seg3_tx",
)
FORENSIC_COLS = (
    "run", "event_id", "period_id", "region_tag", "is_red30", "is_raw30", "aux_ok", "dist_coll", "charge",
    "n_layers", "in_st0", "n_s0_sides", "ledger_pz0", "ledger_theta", "ledger_r_max", "ledger_r_ift", "ledger_r_vn",
    "pz0", "p0", "p1", "theta_mrad", "phi_rad", "r_max", "x_max", "y_max", "z_max", "r_ift", "r_vn",
    "chi2", "ndof", "chi2_ndf",
)
RETRACK_COLS = (
    "run", "event_id", "region_tag", "is_red30",
    "orig3st_has_lead", "orig3st_charge", "orig3st_pz0", "orig3st_r_max",
    "r4st_has_lead", "r4st_charge", "r4st_n_layers", "r4st_in_st0", "r4st_pz0", "r4st_r_max", "r4st_r_ift", "r4st_r_vn",
    "r4st_theta", "r4st_phi", "r4st_ndof", "r4st_chi2_ndf",
)


def _read_fieldmap_uproot(uproot_mod: Any, path: Path, tag: str, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    with uproot_mod.open(path) as f:
        t = f["BFieldMap"]
        one = lambda b: np.asarray(t[b].array(library="np")[0])
        mx, my, mz = (np.asarray(one(b), dtype=np.float64) for b in ("meshx", "meshy", "meshz"))
        fx, fy, fz = (np.asarray(one(b), dtype=np.int16) for b in ("fieldx", "fieldy", "fieldz"))
        bscale = float(one("bscale"))
    nx, ny, nz = mx.size, my.size, mz.size
    if fx.size != nx * ny * nz or fy.size != fx.size or fz.size != fx.size:
        raise RuntimeError(f"{tag}: nfield={fx.size} != {nx}*{ny}*{nz}")
    for ax, m in (("x", mx), ("y", my), ("z", mz)):
        d = np.diff(m)
        if np.max(np.abs(d - d[0])) > 1.0e-6:
            raise RuntimeError(f"{tag}: non-uniform mesh{ax} (max step dev {np.max(np.abs(d - d[0])):.3e})")
    if abs(bscale - 1.0e-7) > 1.0e-12:
        raise RuntimeError(f"{tag}: unexpected bscale={bscale} (expected 1e-7 kT/count)")
    arrays[f"fm_{tag}_meshx"], arrays[f"fm_{tag}_meshy"], arrays[f"fm_{tag}_meshz"] = mx, my, mz
    arrays[f"fm_{tag}_fx"], arrays[f"fm_{tag}_fy"], arrays[f"fm_{tag}_fz"] = fx, fy, fz
    arrays[f"fm_{tag}_bscale"] = np.array(bscale, dtype=np.float64)
    return {"path": str(path), "nx": nx, "ny": ny, "nz": nz, "x": [mx[0], mx[-1]], "y": [my[0], my[-1]], "z": [mz[0], mz[-1]]}


def _read_tree_cols(tree: Any, cols: Sequence[str], step: int = 4_000_000) -> dict[str, np.ndarray]:
    avail = [c for c in cols if c in tree.keys()]
    out: dict[str, list[np.ndarray]] = {c: [] for c in avail}
    for ch in tree.iterate(avail, step_size=step, library="np"):
        for c in avail:
            out[c].append(np.asarray(ch[c]))
    return {c: (np.concatenate(v) if v else np.zeros(0)) for c, v in out.items()}


def run_stage_extract(args: argparse.Namespace) -> dict[str, Any]:
    import uproot  # Env A ONLY (lazy)

    t0 = time.perf_counter()
    cache = Path(args.cache_dir)
    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "mc_sample_groups": [], "fieldmaps": {}}

    # (a) Field maps: ext260 (105x105x861) + vanilla CVMFS v2 (81x81x861), int16 + bscale (B[T] = s * bscale * 1e3)
    for tag, p in (("ext260", Path(args.ext260_root)), ("v2", Path(args.v2_root))):
        if not p.is_file():
            raise FileNotFoundError(f"Missing field map {tag}: {p}")
        meta["fieldmaps"][tag] = _read_fieldmap_uproot(uproot, p, tag, arrays)

    # (b) s228_mc_merged.root -> eps4 histograms + bookkeeping + pure qual+scint efficiency (t_mc_fake)
    mc_root = Path(args.mc_root) if args.mc_root else cache / "s228_mc_merged.root"
    if mc_root.is_file():
        eps_stages = ("all", "P1_missVN", "P2_enterTrk", "P2_enterTrk_oct", "P3_reco", "P3_reco_oct",
                      "P4_cuts", "P4_cuts_oct", "ltge1_all")
        eps_r_edges = np.array([0, 70, 80, 85, 90, 95, 100, 105, 110, 120, 135, 150, 165, 180, 220], dtype=np.float64)
        with uproot.open(mc_root) as f:
            keys = list(f.keys(cycle=False))
            sgs = sorted({k.split("eps4_", 1)[1].split("/")[0] for k in keys if k.startswith("eps4_")})
            meta["mc_sample_groups"] = sgs
            meta["bookkeeping"] = {}
            for sg in sgs:
                bk = f"mc_bookkeeping/h_mc_bookkeeping_{sg}"
                if bk in f:
                    v = np.asarray(f[bk].values(flow=False), dtype=np.float64)
                    meta["bookkeeping"][sg] = {"n_total": float(v[0]), "n_lt0": float(v[1]), "n_lt0_truth_ok": float(v[2]), "n_ltge1": float(v[3])}
                h4 = f"eps4_{sg}/h_eps4_4d_{sg}"
                if h4 in f:
                    arrays[f"eps4d__{sg}"] = np.asarray(f[h4].values(flow=False), dtype=np.float64).reshape((9, 2, 14, 8, 6))
                cube, ok = np.zeros((9, 2, 44, 36), dtype=np.float64), False
                for si, stg in enumerate(eps_stages):
                    for qi, ql in enumerate(("mup", "mum")):
                        hk = f"eps4_{sg}/h_eps4_r_phi_{sg}_{stg}_{ql}"
                        if hk in f:
                            cube[si, qi] = np.asarray(f[hk].values(flow=False), dtype=np.float64)
                            ok = True
                if ok:
                    arrays[f"eps2d_r_phi__{sg}"] = cube
            if "t_mc_fake" in f:
                tf = f["t_mc_fake"]
                need = ["is_lead", "sample_id", "prescale", "has_down_veto", "r_max", "n_layers", "ndof", "chi2_ndf",
                        "v20_q", "v21_q", "tim_q", "ps0_q", "ps1_q"]
                avail = [b for b in need if b in tf.keys()]
                if {"is_lead", "sample_id", "prescale", "has_down_veto", "r_max", "n_layers", "ndof", "chi2_ndf"}.issubset(avail):
                    q_den, q_num = np.zeros(14), np.zeros(14)
                    for ch in tf.iterate(avail, step_size=4_000_000, library="np"):
                        sid = np.asarray(ch["sample_id"], dtype=np.int32)
                        isl = np.asarray(ch["is_lead"]) != 0
                        rm = np.asarray(ch["r_max"], dtype=np.float64)
                        ps = np.asarray(ch["prescale"], dtype=np.float64)
                        ps = np.where(np.isfinite(ps) & (ps > 0.0), ps, 1.0)
                        hdv = np.asarray(ch["has_down_veto"]) != 0
                        g = lambda k, d: np.asarray(ch[k], dtype=np.float64) if k in ch else np.full(rm.shape, d)
                        sc_ok = (~hdv) | ((g("v20_q", 100.0) > 40.0) & (g("v21_q", 100.0) > 40.0) & (g("tim_q", 100.0) > 20.0)
                                          & (g("ps0_q", 10.0) > 2.5) & (g("ps1_q", 10.0) > 2.5))
                        nl = np.asarray(ch["n_layers"], dtype=np.int32)
                        nd = np.asarray(ch["ndof"], dtype=np.float64)
                        c2 = np.asarray(ch["chi2_ndf"], dtype=np.float64)
                        is_t = sc_ok & (nl >= 7) & np.isfinite(nd) & (nd >= 9.0) & np.isfinite(c2) & (c2 < 15.0)
                        m_mu = isl & (sid < 300) & np.isfinite(rm) & (rm >= 0.0) & (rm < 220.0)
                        if np.any(m_mu):
                            ir = np.clip(np.searchsorted(eps_r_edges, rm[m_mu], side="right") - 1, 0, 13)
                            np.add.at(q_den, ir, ps[m_mu])
                            tm = is_t[m_mu]
                            np.add.at(q_num, ir[tm], ps[m_mu][tm])
                    arrays["qual_scint_den_r"], arrays["qual_scint_num_r"] = q_den, q_num

    # (c) s228_data2224_merged.root -> VR1 histos + B_fake CR + unblinded t_ben_prd_ledger (run <= 17230)
    d_root = Path(args.data2224_root) if args.data2224_root else cache / "s228_data2224_merged.root"
    meta["has_data2224"] = False
    if d_root.is_file():
        with uproot.open(d_root) as f:
            rm_c = np.zeros((3, 2, 2, 220), dtype=np.float64)
            rp_c = np.zeros((3, 2, 2, 20, 36), dtype=np.float64)
            ok_vr = False
            for ei, (et, en) in enumerate(zip(("2223", "24nocn", "24cn"), ("2022_2023", "2024_noCaloNu", "2024_CaloNu"))):
                for si, sl in enumerate(("lt1", "tight")):
                    for vi, vl in enumerate(("quiet_vn", "all")):
                        for nm, dst in (("rmax", rm_c), ("rphi", rp_c)):
                            k = f"vr1/h_vr1_{nm}_{et}_{sl}_{vl}"
                            k = k if k in f else f"vr1/h_vr1_{nm}_{en}_{sl}_{vl}"
                            if k in f:
                                dst[ei, si, vi] = np.asarray(f[k].values(flow=False), dtype=np.float64)
                                ok_vr = True
            meta["has_data2224_vr1"] = ok_vr
            if ok_vr:
                arrays["data2224_vr1_rmax"], arrays["data2224_vr1_rphi"] = rm_c, rp_c
            if "bfake/h_bfake_cr_w0" in f:
                for k in ("w0", "w1", "w2"):
                    v = np.asarray(f[f"bfake/h_bfake_cr_{k}"].values(flow=False), dtype=np.float64)
                    if v.size != int(np.prod(BFAKE_SHAPE)):
                        raise ValueError(f"h_bfake_cr_{k} size {v.size} != {int(np.prod(BFAKE_SHAPE))}")
                    arrays[f"data_bfake_{k}"] = v.reshape(BFAKE_SHAPE)
                for lbl, pfx in (("tight", "h_bck_tof_"), ("loose", "h_bck_tof_loose_")):
                    tof = np.zeros((3, 60, 117), dtype=np.float64)
                    for ie, era in enumerate(("2223", "24nocn", "24cn")):
                        if f"bfake/{pfx}{era}" in f:
                            tof[ie] = np.asarray(f[f"bfake/{pfx}{era}"].values(flow=False), dtype=np.float64)
                    arrays[f"data_bck_tof_{lbl}"] = tof
                arrays["has_data2224"] = np.array(1, dtype=np.int8)
                meta["has_data2224"] = True
            else:
                arrays["has_data2224"] = np.array(0, dtype=np.int8)
            if "t_ben_prd_ledger" in f:
                la = _read_tree_cols(f["t_ben_prd_ledger"], ("run", "period_id", "sel_mask", "pz0", "theta", "r_vn", "r_max",
                                                             "r_ift", "charge", "q0_raw", "q1_raw", "q0_red", "q1_red"))
                meta["max_run_2224_ledger"] = _assert_unblinded_runs(la.get("run", np.zeros(0)), "t_ben_prd_ledger")
                for c, v in la.items():
                    arrays[f"ledger__{c}"] = v
                meta["has_data2224_ledger"] = True

    # (d) s230_pilot (is_canary == 0 strictly; #1349 schema)
    pilot_root = Path(args.pilot_root) if args.pilot_root else cache / "s230_mfis_pilot_merged.root"
    meta["has_mfis_pilot"] = False
    if pilot_root.is_file():
        with uproot.open(pilot_root) as f:
            if "s230_pilot" in f:
                pa = _read_tree_cols(f["s230_pilot"], PILOT_COLS)
                can = np.asarray(pa.get("is_canary", np.zeros(len(pa["run"]))), dtype=np.int32) != 0
                meta["n_pilot_entries_raw"] = int(len(pa["run"]))
                meta["n_pilot_canary_excluded"] = int(np.count_nonzero(can))
                for c, v in pa.items():
                    arrays[f"pilot__{c}"] = v[~can]
                meta["has_mfis_pilot"] = True
                meta["n_pilot_entries"] = int(np.count_nonzero(~can))

    # (e) 155+50 forensic events (s230_phys_forensics) + xAOD 4r16 re-track (s230_xaod_retrack)
    for key, fname, tname, cols in (
        ("forensic", args.forensics_root or str(cache / "s230_data155_phys_forensics.root"), "s230_phys_forensics", FORENSIC_COLS),
        ("retrack", args.retrack_root or str(cache / "s230_data155_retrack_merged.root"), "s230_xaod_retrack", RETRACK_COLS),
    ):
        meta[f"has_{key}"] = False
        p = Path(fname)
        if not p.is_file():
            continue
        with uproot.open(p) as f:
            if tname not in f:
                continue
            d = _read_tree_cols(f[tname], cols)
        meta[f"max_run_{key}"] = _assert_unblinded_runs(d.get("run", np.zeros(0)), tname)
        if "dist_coll" in d and d["dist_coll"].size > 0 and int(np.max(np.abs(d["dist_coll"]))) >= 3564:
            raise RuntimeError(f"BLINDING ABORT: {tname} has |dist_coll| >= 3564")
        for c, v in d.items():
            arrays[f"{key}__{c}"] = v
        meta[f"has_{key}"] = True
        meta[f"n_{key}"] = int(len(d.get("run", ())))

    meta["extract_wall_s"] = round(time.perf_counter() - t0, 3)
    arrays["meta_json"] = np.array(json.dumps(_sanitize(meta), sort_keys=True, allow_nan=False), dtype=np.str_)
    out = Path(args.staged_npz)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    print(f"[S230-WP3:extract] {out} ({out.stat().st_size / 1e6:.1f} MB) in {meta['extract_wall_s']:.1f} s | "
          f"pilot={meta.get('n_pilot_entries', 0)} forensic={meta.get('n_forensic', 0)} retrack={meta.get('n_retrack', 0)}")
    return meta


# ---------------------------------------------------------------------------
# 4. Exact signed full-box trilinear field grid (NO octant mirroring, NO legacy CSV)
# ---------------------------------------------------------------------------
class FieldGrid:
    """FP64 [Bx, By, Bz] in Tesla on the exact FaserFieldMap mesh (z-fastest im0 = (ix*ny + iy)*nz + iz)."""

    def __init__(self, tag: str, mx: np.ndarray, my: np.ndarray, mz: np.ndarray,
                 fx: np.ndarray, fy: np.ndarray, fz: np.ndarray, bscale_kt: float) -> None:
        self.tag = tag
        self.nx, self.ny, self.nz = int(mx.size), int(my.size), int(mz.size)
        self.xmin, self.xmax = float(mx[0]), float(mx[-1])
        self.ymin, self.ymax = float(my[0]), float(my[-1])
        self.zmin, self.zmax = float(mz[0]), float(mz[-1])
        self.dx = (self.xmax - self.xmin) / float(self.nx - 1)
        self.dy = (self.ymax - self.ymin) / float(self.ny - 1)
        self.dz = (self.zmax - self.zmin) / float(self.nz - 1)
        sc = float(bscale_kt) * 1.0e3  # kT/count -> T/count (= 1e-4 T)
        self.bx = np.ascontiguousarray(np.asarray(fx, dtype=np.float64) * sc)
        self.by = np.ascontiguousarray(np.asarray(fy, dtype=np.float64) * sc)
        self.bz = np.ascontiguousarray(np.asarray(fz, dtype=np.float64) * sc)
        self.out_b = FIELD_OUT_B_T
        self.mesh = (np.asarray(mx, dtype=np.float64), np.asarray(my, dtype=np.float64), np.asarray(mz, dtype=np.float64))

    def scalars(self) -> tuple[Any, ...]:
        return (np.int32(self.nx), np.int32(self.ny), np.int32(self.nz),
                np.float64(self.xmin), np.float64(self.xmax), np.float64(self.ymin), np.float64(self.ymax),
                np.float64(self.zmin), np.float64(self.zmax), np.float64(self.dx), np.float64(self.dy),
                np.float64(self.dz), np.float64(self.out_b))


def load_field_grids(staged: Mapping[str, np.ndarray]) -> dict[str, FieldGrid]:
    out: dict[str, FieldGrid] = {}
    for tag in ("ext260", "v2"):
        k = f"fm_{tag}_"
        if f"{k}fx" not in staged:
            raise RuntimeError(f"Staged npz lacks field map {tag}; rerun --stage extract!")
        out[tag] = FieldGrid(tag, staged[f"{k}meshx"], staged[f"{k}meshy"], staged[f"{k}meshz"],
                             staged[f"{k}fx"], staged[f"{k}fy"], staged[f"{k}fz"], float(staged[f"{k}bscale"]))
    return out


def field_cpu(fm: FieldGrid, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 1:1 FP64 CPU mirror of CUDA `s230_bfield` (+1e-5 T on all 3 components outside the box)."""
    inside = (x >= fm.xmin) & (x <= fm.xmax) & (y >= fm.ymin) & (y <= fm.ymax) & (z >= fm.zmin) & (z <= fm.zmax)
    bx = np.full(x.shape, fm.out_b)
    by = np.full(x.shape, fm.out_b)
    bz = np.full(x.shape, fm.out_b)
    if np.any(inside):
        fx = (x[inside] - fm.xmin) / fm.dx
        fy = (y[inside] - fm.ymin) / fm.dy
        fz = (z[inside] - fm.zmin) / fm.dz
        ix = np.minimum(fx.astype(np.int64), fm.nx - 2)
        iy = np.minimum(fy.astype(np.int64), fm.ny - 2)
        iz = np.minimum(fz.astype(np.int64), fm.nz - 2)
        tx, ty, tz = fx - ix, fy - iy, fz - iz
        sy, sx = fm.nz, fm.ny * fm.nz
        i000 = ix * sx + iy * sy + iz
        i001, i010 = i000 + 1, i000 + sy
        i011, i100 = i010 + 1, i000 + sx
        i101, i110 = i100 + 1, i100 + sy
        i111 = i110 + 1
        w000 = (1.0 - tx) * (1.0 - ty) * (1.0 - tz)
        w001 = (1.0 - tx) * (1.0 - ty) * tz
        w010 = (1.0 - tx) * ty * (1.0 - tz)
        w011 = (1.0 - tx) * ty * tz
        w100 = tx * (1.0 - ty) * (1.0 - tz)
        w101 = tx * (1.0 - ty) * tz
        w110 = tx * ty * (1.0 - tz)
        w111 = tx * ty * tz
        for dst, t in ((bx, fm.bx), (by, fm.by), (bz, fm.bz)):
            dst[inside] = (w000 * t[i000] + w001 * t[i001] + w010 * t[i010] + w011 * t[i011]
                           + w100 * t[i100] + w101 * t[i101] + w110 * t[i110] + w111 * t[i111])
    return bx, by, bz


# ---------------------------------------------------------------------------
# 5. Fused FP64 CUDA kernel (ASCII-only, NVRTC -std=c++17 --fmad=false, NO fast-math)
# ---------------------------------------------------------------------------
_CUDA_S230_SRC = r"""
extern "C" {

struct S230Field {
    const double* bx; const double* by; const double* bz;
    int nx; int ny; int nz;
    double xmin; double xmax; double ymin; double ymax; double zmin; double zmax;
    double dx; double dy; double dz; double out_b;
};

__device__ __forceinline__ unsigned long long s230_splitmix64(unsigned long long &state) {
    state += 0x9e3779b97f4a7c15ULL;
    unsigned long long z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ double s230_u01(unsigned long long &state) {
    unsigned long long r = s230_splitmix64(state) >> 11;
    return (static_cast<double>(r) + 0.5) * (1.0 / 9007199254740992.0);
}

__device__ __forceinline__ void s230_gauss2(unsigned long long &state, double &g0, double &g1) {
    double u1 = s230_u01(state);
    double u2 = s230_u01(state);
    double rad = sqrt(-2.0 * log(u1));
    double ang = 6.28318530717958647692 * u2;
    g0 = rad * cos(ang);
    g1 = rad * sin(ang);
}

__device__ __forceinline__ void s230_bfield(const S230Field &f, double x, double y, double z,
                                            double &bx, double &by, double &bz) {
    if (!(x >= f.xmin && x <= f.xmax && y >= f.ymin && y <= f.ymax && z >= f.zmin && z <= f.zmax)) {
        bx = f.out_b; by = f.out_b; bz = f.out_b;
        return;
    }
    double fx = (x - f.xmin) / f.dx, fy = (y - f.ymin) / f.dy, fz = (z - f.zmin) / f.dz;
    int ix = static_cast<int>(fx), iy = static_cast<int>(fy), iz = static_cast<int>(fz);
    if (ix > f.nx - 2) ix = f.nx - 2;
    if (iy > f.ny - 2) iy = f.ny - 2;
    if (iz > f.nz - 2) iz = f.nz - 2;
    double tx = fx - static_cast<double>(ix), ty = fy - static_cast<double>(iy), tz = fz - static_cast<double>(iz);
    long long sy = static_cast<long long>(f.nz);
    long long sx = static_cast<long long>(f.ny) * static_cast<long long>(f.nz);
    long long i000 = static_cast<long long>(ix) * sx + static_cast<long long>(iy) * sy + static_cast<long long>(iz);
    long long i001 = i000 + 1, i010 = i000 + sy, i011 = i010 + 1, i100 = i000 + sx;
    long long i101 = i100 + 1, i110 = i100 + sy, i111 = i110 + 1;
    double w000 = (1.0 - tx) * (1.0 - ty) * (1.0 - tz);
    double w001 = (1.0 - tx) * (1.0 - ty) * tz;
    double w010 = (1.0 - tx) * ty * (1.0 - tz);
    double w011 = (1.0 - tx) * ty * tz;
    double w100 = tx * (1.0 - ty) * (1.0 - tz);
    double w101 = tx * (1.0 - ty) * tz;
    double w110 = tx * ty * (1.0 - tz);
    double w111 = tx * ty * tz;
    bx = w000 * f.bx[i000] + w001 * f.bx[i001] + w010 * f.bx[i010] + w011 * f.bx[i011]
       + w100 * f.bx[i100] + w101 * f.bx[i101] + w110 * f.bx[i110] + w111 * f.bx[i111];
    by = w000 * f.by[i000] + w001 * f.by[i001] + w010 * f.by[i010] + w011 * f.by[i011]
       + w100 * f.by[i100] + w101 * f.by[i101] + w110 * f.by[i110] + w111 * f.by[i111];
    bz = w000 * f.bz[i000] + w001 * f.bz[i001] + w010 * f.bz[i010] + w011 * f.bz[i011]
       + w100 * f.bz[i100] + w101 * f.bz[i101] + w110 * f.bz[i110] + w111 * f.bz[i111];
}

/* Right-handed Lorentz ODE in z: dsx/dz = kq*A*(sx*sy*Bx - (1+sx^2)*By + sy*Bz),
   dsy/dz = kq*A*((1+sy^2)*Bx - sx*sy*By - sx*Bz), A = sqrt(1+sx^2+sy^2), kq = q*c/p.
   Check: q=+1, sx=sy=0, Bx<0 -> dsy/dz = kq*Bx < 0 = F_y = q*vz*Bx (v x B = (0, vz*Bx, 0)). */
__device__ __forceinline__ void s230_rk4_step(const S230Field &f, double z, double h, double kq,
                                              double &x, double &y, double &sx, double &sy) {
    double bx, by, bz;
    s230_bfield(f, x, y, z, bx, by, bz);
    double a1 = sqrt(1.0 + sx * sx + sy * sy);
    double k1sx = kq * a1 * (sx * sy * bx - (1.0 + sx * sx) * by + sy * bz);
    double k1sy = kq * a1 * ((1.0 + sy * sy) * bx - sx * sy * by - sx * bz);
    double hh = 0.5 * h;
    double x2 = x + hh * sx, y2 = y + hh * sy, sx2 = sx + hh * k1sx, sy2 = sy + hh * k1sy;
    s230_bfield(f, x2, y2, z + hh, bx, by, bz);
    double a2 = sqrt(1.0 + sx2 * sx2 + sy2 * sy2);
    double k2sx = kq * a2 * (sx2 * sy2 * bx - (1.0 + sx2 * sx2) * by + sy2 * bz);
    double k2sy = kq * a2 * ((1.0 + sy2 * sy2) * bx - sx2 * sy2 * by - sx2 * bz);
    double x3 = x + hh * sx2, y3 = y + hh * sy2, sx3 = sx + hh * k2sx, sy3 = sy + hh * k2sy;
    s230_bfield(f, x3, y3, z + hh, bx, by, bz);
    double a3 = sqrt(1.0 + sx3 * sx3 + sy3 * sy3);
    double k3sx = kq * a3 * (sx3 * sy3 * bx - (1.0 + sx3 * sx3) * by + sy3 * bz);
    double k3sy = kq * a3 * ((1.0 + sy3 * sy3) * bx - sx3 * sy3 * by - sx3 * bz);
    double x4 = x + h * sx3, y4 = y + h * sy3, sx4 = sx + h * k3sx, sy4 = sy + h * k3sy;
    s230_bfield(f, x4, y4, z + h, bx, by, bz);
    double a4 = sqrt(1.0 + sx4 * sx4 + sy4 * sy4);
    double k4sx = kq * a4 * (sx4 * sy4 * bx - (1.0 + sx4 * sx4) * by + sy4 * bz);
    double k4sy = kq * a4 * ((1.0 + sy4 * sy4) * bx - sx4 * sy4 * by - sx4 * bz);
    double h6 = h / 6.0;
    double xn = x + h6 * (sx + 2.0 * sx2 + 2.0 * sx3 + sx4);
    double yn = y + h6 * (sy + 2.0 * sy2 + 2.0 * sy3 + sy4);
    double sxn = sx + h6 * (k1sx + 2.0 * k2sx + 2.0 * k3sx + k4sx);
    double syn = sy + h6 * (k1sy + 2.0 * k2sy + 2.0 * k3sy + k4sy);
    x = xn; y = yn; sx = sxn; sy = syn;
}

/* Verbatim S229 antithetic Highland MCS + Bethe/radiative eloss (mirrors s228 _mcs_cpu_anti). */
__device__ __forceinline__ void s230_mcs_eloss(double &x, double &y, double &tx, double &ty, double &p_gev,
                                               double dz_mm, double x0_mm, double dedx, double anti_sgn,
                                               unsigned long long &rng) {
    if (dz_mm <= 0.0 || x0_mm <= 0.0 || p_gev <= 0.5) return;
    double ds = dz_mm * sqrt(1.0 + tx * tx + ty * ty);
    double xx0 = ds / x0_mm;
    if (xx0 <= 1e-9) return;
    double lt = 1.0 + 0.038 * log(xx0);
    if (lt < 0.25) lt = 0.25;
    double th0 = (0.0136 / p_gev) * sqrt(xx0) * lt;
    double g0, g1, g2, g3;
    s230_gauss2(rng, g0, g1);
    s230_gauss2(rng, g2, g3);
    double dtx, dty;
    if (s230_u01(rng) < 0.02) {
        double tm = 2.5 * th0 / sqrt(s230_u01(rng) + 1e-4);
        if (tm > 0.35) tm = 0.35;
        double ph = 6.28318530717958647692 * s230_u01(rng);
        dtx = anti_sgn * tm * cos(ph);
        dty = anti_sgn * tm * sin(ph);
    } else {
        dtx = anti_sgn * th0 * g0;
        dty = anti_sgn * th0 * g1;
    }
    x += dz_mm * (0.5 * dtx + anti_sgn * th0 * 0.28867513459481288225 * g2);
    y += dz_mm * (0.5 * dty + anti_sgn * th0 * 0.28867513459481288225 * g3);
    tx += dtx;
    ty += dty;
    p_gev = p_gev - dedx * ds * (1.0 + 0.0022 * p_gev);
    if (p_gev < 0.5) p_gev = 0.5;
}

__device__ __forceinline__ void s230_segment(const S230Field &f, double z0, double z1, int nst, int mat, double q,
                                             double &x, double &y, double &sx, double &sy, double &p,
                                             double fnb_x0, double fnb_dedx, double ndfeb_dedx, double asgn,
                                             unsigned long long &rng, int &n_d12, int &n_wall) {
    double h = (z1 - z0) / static_cast<double>(nst);
    for (int s = 0; s < nst; ++s) {
        double z = z0 + h * static_cast<double>(s);
        double xo = x;
        double yo = y;
        double kq = q * 0.000299792458 / (p > 0.5 ? p : 0.5);
        s230_rk4_step(f, z, h, kq, x, y, sx, sy);
        if (mat == 0) continue;
        double xm = 0.5 * (xo + x);
        double ym = 0.5 * (yo + y);
        double zm = z + 0.5 * h;
        if (mat == 1) {
            if (xm >= -115.0 && xm <= 135.0 && ym >= -171.0 && ym <= 129.0) {
                s230_mcs_eloss(x, y, sx, sy, p, h, fnb_x0, fnb_dedx, asgn, rng);
            }
        } else if (mat == 2) {
            if (xm >= -200.0 && xm <= 200.0 && ym >= -175.0 && ym <= 175.0) {
                s230_mcs_eloss(x, y, sx, sy, p, h, 5.612, 0.00127, asgn, rng);
            }
        } else {
            bool in_d0 = (zm >= -1565.3 && zm <= -65.3);
            bool in_d12 = ((zm >= 137.4 && zm <= 1137.4) || (zm >= 1337.4 && zm <= 2337.4));
            double rm = sqrt(xm * xm + ym * ym);
            bool in_w = (rm >= 100.0 && rm <= 215.0);
            if (in_d12) {
                n_d12 += 1;
                if (in_w) n_wall += 1;
            }
            if ((in_d0 || in_d12) && in_w) {
                s230_mcs_eloss(x, y, sx, sy, p, h, 14.5, ndfeb_dedx, asgn, rng);
            }
        }
    }
}

__device__ __forceinline__ int s230_find_bin(double v, const double* __restrict__ e, int nb) {
    if (v < e[0]) return 0;
    for (int i = 0; i < nb; ++i) {
        if (v < e[i + 1]) return i;
    }
    return nb - 1;
}

__device__ __forceinline__ double s230_wafer_margin(double x, double y) {
    double ax = fabs(x), ay = fabs(y);
    double d = 128.10 - ax, d1 = 127.12 - ay;
    if (d1 < d) d = d1;
    double d2 = ax - 1.0;
    if (d2 < d) d = d2;
    double d3 = ay - 1.0;
    if (d3 < d) d = d3;
    double d4 = fabs(ay - 63.56) - 1.0;
    if (d4 < d) d = d4;
    return d;
}

__device__ __forceinline__ double s230_student_t(unsigned long long &rng, double nu_d, double z0) {
    int nu = static_cast<int>(nu_d + 0.5);
    if (nu < 2) nu = 2;
    if (nu > 30) nu = 30;
    double c2 = 0.0;
    int pairs = nu / 2;
    for (int i = 0; i < pairs; ++i) {
        double a, b;
        s230_gauss2(rng, a, b);
        c2 += a * a + b * b;
    }
    if ((nu & 1) != 0) {
        double a, b;
        s230_gauss2(rng, a, b);
        c2 += a * a;
    }
    double denom = sqrt(c2 / static_cast<double>(nu));
    return (denom > 1e-12) ? (z0 / denom) : z0;
}

__global__ void s230_field_probe(
    int n, const double* __restrict__ xs, const double* __restrict__ ys, const double* __restrict__ zs,
    const double* __restrict__ bx_tbl, const double* __restrict__ by_tbl, const double* __restrict__ bz_tbl,
    int nx, int ny, int nz, double xmin, double xmax, double ymin, double ymax, double zmin, double zmax,
    double dxm, double dym, double dzm, double out_b, double* __restrict__ out3
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    S230Field f;
    f.bx = bx_tbl; f.by = by_tbl; f.bz = bz_tbl; f.nx = nx; f.ny = ny; f.nz = nz;
    f.xmin = xmin; f.xmax = xmax; f.ymin = ymin; f.ymax = ymax; f.zmin = zmin; f.zmax = zmax;
    f.dx = dxm; f.dy = dym; f.dz = dzm; f.out_b = out_b;
    double bx, by, bz;
    s230_bfield(f, xs[i], ys[i], zs[i], bx, by, bz);
    out3[3 * i + 0] = bx;
    out3[3 * i + 1] = by;
    out3[3 * i + 2] = bz;
}

__global__ void s230_rb_raytrace_fp64(
    int n_rays, long long idx_offset, int k_rb, unsigned long long seed_base,
    double fnb_x0, double fnb_dedx, double ndfeb_dedx, double bend_asym,
    const double* __restrict__ x0_in, const double* __restrict__ y0_in,
    const double* __restrict__ sx0_in, const double* __restrict__ sy0_in,
    const double* __restrict__ p0_in, const double* __restrict__ q_in,
    const double* __restrict__ bx_tbl, const double* __restrict__ by_tbl, const double* __restrict__ bz_tbl,
    int nx, int ny, int nz, double xmin, double xmax, double ymin, double ymax, double zmin, double zmax,
    double dxm, double dym, double dzm, double out_b,
    double vn_xl, double vn_xr, double vn_yb, double vn_yt,
    const double* __restrict__ eps_lut, const double* __restrict__ eps_cuts,
    const double* __restrict__ re, const double* __restrict__ pe, const double* __restrict__ te,
    const double* __restrict__ rk_edges, int n_rk,
    const double* __restrict__ kp_tbl, const double* __restrict__ dth_tbl,
    double* __restrict__ out_f, double* __restrict__ out_vr,
    int* __restrict__ out_vn_miss, int* __restrict__ out_gm_mask,
    int rep_k, double* __restrict__ out_rep
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rays) return;
    S230Field f;
    f.bx = bx_tbl; f.by = by_tbl; f.bz = bz_tbl; f.nx = nx; f.ny = ny; f.nz = nz;
    f.xmin = xmin; f.xmax = xmax; f.ymin = ymin; f.ymax = ymax; f.zmin = zmin; f.zmax = zmax;
    f.dx = dxm; f.dy = dym; f.dz = dzm; f.out_b = out_b;
    double xi = x0_in[idx], yi = y0_in[idx], sxi = sx0_in[idx], syi = sy0_in[idx], pi = p0_in[idx], q = q_in[idx];

    double x_v0 = xi + sxi * 77.5, y_v0 = yi + syi * 77.5;
    double x_v1 = xi + sxi * 98.5, y_v1 = yi + syi * 98.5;
    bool h0 = (x_v0 >= vn_xl && x_v0 <= vn_xr && y_v0 >= vn_yb && y_v0 <= vn_yt);
    bool h1 = (x_v1 >= vn_xl && x_v1 <= vn_xr && y_v1 >= vn_yb && y_v1 <= vn_yt);
    bool vn_miss = (!h0) && (!h1);
    double x_gm = xi + sxi * 150.0, y_gm = yi + syi * 150.0;
    bool g0m = (x_gm >= vn_xl - 20.0 && x_gm <= vn_xr + 20.0 && y_gm >= vn_yt - 5.0 && y_gm <= vn_yt + 160.0);
    bool g1m = (x_gm >= vn_xr - 5.0 && x_gm <= vn_xr + 160.0 && y_gm >= vn_yb - 20.0 && y_gm <= vn_yt + 20.0);
    int gm_mask = (g0m ? 1 : 0) | (g1m ? 2 : 0);
    out_vn_miss[idx] = vn_miss ? 1 : 0;
    out_gm_mask[idx] = gm_mask;

    double acc_f[26];
    for (int j = 0; j < 26; ++j) acc_f[j] = 0.0;
    double acc_vr[23];
    for (int j = 0; j < 23; ++j) acc_vr[j] = 0.0;
    double k0[14];
    for (int j = 0; j < 14; ++j) k0[j] = 0.0;
    const double e22[8] = {100.0, 110.0, 120.0, 135.0, 150.0, 165.0, 180.0, 200.0};
    int ku = (k_rb < 1) ? 1 : k_rb;
    double inv_k = 1.0 / static_cast<double>(ku);
    unsigned long long gidx = static_cast<unsigned long long>(idx_offset + static_cast<long long>(idx) + 1LL);

    for (int kk = 0; kk < ku; ++kk) {
        double asgn = ((kk & 1) == 0) ? 1.0 : -1.0;
        unsigned long long rng = seed_base ^ ((gidx * 64ULL + static_cast<unsigned long long>(kk >> 1)) * 0x9e3779b97f4a7c15ULL);
        double x = xi, y = yi, sx = sxi, sy = syi, p = pi;
        int n_d12 = 0, n_wall = 0;
        s230_segment(f, -3200.0, -3026.535, 1, 0, q, x, y, sx, sy, p, fnb_x0, fnb_dedx, ndfeb_dedx, asgn, rng, n_d12, n_wall);
        s230_segment(f, -3026.535, -1984.825, 8, 1, q, x, y, sx, sy, p, fnb_x0, fnb_dedx, ndfeb_dedx, asgn, rng, n_d12, n_wall);
        s230_segment(f, -1984.825, -1744.65, 2, 0, q, x, y, sx, sy, p, fnb_x0, fnb_dedx, ndfeb_dedx, asgn, rng, n_d12, n_wall);
        s230_segment(f, -1744.65, -1644.65, 2, 2, q, x, y, sx, sy, p, fnb_x0, fnb_dedx, ndfeb_dedx, asgn, rng, n_d12, n_wall);
        s230_segment(f, -1644.65, -1609.65, 1, 0, q, x, y, sx, sy, p, fnb_x0, fnb_dedx, ndfeb_dedx, asgn, rng, n_d12, n_wall);
        s230_segment(f, -1609.65, 47.4, 32, 3, q, x, y, sx, sy, p, fnb_x0, fnb_dedx, ndfeb_dedx, asgn, rng, n_d12, n_wall);
        double xs1 = x, ys1 = y, sx_s1 = sx, sy_s1 = sy, p_s1 = p;
        s230_segment(f, 47.4, 1237.4, 24, 3, q, x, y, sx, sy, p, fnb_x0, fnb_dedx, ndfeb_dedx, asgn, rng, n_d12, n_wall);
        double xs2 = x, ys2 = y;
        s230_segment(f, 1237.4, 2427.4, 24, 3, q, x, y, sx, sy, p, fnb_x0, fnb_dedx, ndfeb_dedx, asgn, rng, n_d12, n_wall);
        double xs3 = x, ys3 = y;
        double r_s1 = sqrt(xs1 * xs1 + ys1 * ys1);
        double r_s2 = sqrt(xs2 * xs2 + ys2 * ys2);
        double r_s3 = sqrt(xs3 * xs3 + ys3 * ys3);
        double r_max = r_s1, x_mx = xs1, y_mx = ys1;
        if (r_s2 > r_max) { r_max = r_s2; x_mx = xs2; y_mx = ys2; }
        if (r_s3 > r_max) { r_max = r_s3; x_mx = xs3; y_mx = ys3; }
        double c2 = (r_max > 1.0e-9) ? ((x_mx * x_mx - y_mx * y_mx) / (r_max * r_max)) : 0.0;
        double f_wall = (n_d12 > 0) ? (static_cast<double>(n_wall) / static_cast<double>(n_d12)) : 0.0;

        /* S229 P0 curvature + S1-angle response kernel (NO synthetic by_k2 term: exact field already in f^(2)) */
        unsigned long long rng_k = seed_base ^ ((gidx * 128ULL + static_cast<unsigned long long>(kk) + 0x55AA55ULL) * 0xbf58476d1ce4e5b9ULL);
        int ir_k = s230_find_bin(r_max, rk_edges, n_rk);
        int ie_k = (p_s1 >= 100.0) ? 1 : 0;
        int kp_off = (ir_k * 2 + ie_k) * 6;
        double w_kink = kp_tbl[kp_off + 0];
        double a_eff = kp_tbl[kp_off + 1];
        double s_core = kp_tbl[kp_off + 2];
        double a_kink = kp_tbl[kp_off + 3];
        double s_kink = kp_tbl[kp_off + 4];
        double nu_k = kp_tbl[kp_off + 5];
        double k_true = q / (p_s1 > 0.5 ? p_s1 : 0.5);
        double u_k = s230_u01(rng_k);
        double gk0, gk1;
        s230_gauss2(rng_k, gk0, gk1);
        double k_reco;
        if (u_k < w_kink) {
            double t_draw = s230_student_t(rng_k, nu_k, gk0);
            k_reco = a_kink * k_true + s_kink * t_draw;
        } else {
            k_reco = a_eff * k_true + s_core * gk0;
        }
        double q_reco = (k_reco >= 0.0) ? 1.0 : -1.0;
        double ak_rec = fabs(k_reco);
        double p_reco = (ak_rec > 2.0e-4) ? (1.0 / ak_rec) : 5000.0;
        if (p_reco < 0.5) p_reco = 0.5;
        if (p_reco > 5000.0) p_reco = 5000.0;
        int dth_off = (ir_k * 2 + ie_k) * 4;
        double w_th = dth_tbl[dth_off + 0];
        double st_c = dth_tbl[dth_off + 1];
        double st_t = dth_tbl[dth_off + 2];
        double gd0, gd1;
        s230_gauss2(rng_k, gd0, gd1);
        double st_use = (s230_u01(rng_k) < w_th) ? st_t : st_c;
        double tx_rec = sx_s1 + st_use * gd0;
        double ty_rec = sy_s1 + st_use * gd1;
        double th_m = atan(sqrt(tx_rec * tx_rec + ty_rec * ty_rec)) * 1000.0;
        double pz_rec = p_reco / sqrt(1.0 + tx_rec * tx_rec + ty_rec * ty_rec);

        /* Deterministic zero-MCS RK4 back-extrapolation with RECO (q, p, slopes): S1 -> IFT -> VetoNu */
        double xb = xs1, yb = ys1, sxb = tx_rec, syb = ty_rec, pb = p_reco;
        int nd_b = 0, nw_b = 0;
        s230_segment(f, 47.4, -1609.65, 32, 0, q_reco, xb, yb, sxb, syb, pb, fnb_x0, fnb_dedx, ndfeb_dedx, 1.0, rng_k, nd_b, nw_b);
        double r_ift = sqrt(xb * xb + yb * yb);
        s230_segment(f, -1609.65, -3112.0, 8, 0, q_reco, xb, yb, sxb, syb, pb, fnb_x0, fnb_dedx, ndfeb_dedx, 1.0, rng_k, nd_b, nw_b);
        double r_vn = sqrt(xb * xb + yb * yb);

        double dm = s230_wafer_margin(xs1, ys1);
        double dm2 = s230_wafer_margin(xs2, ys2);
        if (dm2 < dm) dm = dm2;
        double dm3 = s230_wafer_margin(xs3, ys3);
        if (dm3 < dm) dm = dm3;
        double p2 = (dm >= 0.0) ? 1.0 : ((dm > -4.0) ? 0.02 * exp(dm / 1.5) : 0.0);
        double p_lt1 = 0.0, p_tht = 0.0;
        if (vn_miss && p2 > 0.0) {
            int ir = s230_find_bin(r_max, re, 14), ip = s230_find_bin(pz_rec, pe, 8), it = s230_find_bin(th_m, te, 6);
            double cph = (r_s1 > 1e-6) ? (xs1 / r_s1) : 0.0;
            double bm = 1.0 + bend_asym * q * cph * (100.0 / (p_s1 > 25.0 ? p_s1 : 25.0));
            if (bm < 0.70) bm = 0.70;
            if (bm > 1.30) bm = 1.30;
            double er = eps_lut[(ir * 8 + ip) * 6 + it] * bm;
            if (er < 0.0) er = 0.0;
            if (er > 1.0) er = 1.0;
            p_lt1 = p2 * er;
            p_tht = p_lt1 * eps_cuts[ir];
        }
        if (kk == 0) {
            k0[0] = r_max; k0[1] = r_ift; k0[2] = r_vn; k0[3] = th_m; k0[4] = pz_rec; k0[5] = x_mx; k0[6] = y_mx;
            k0[7] = q_reco; k0[8] = p_tht; k0[9] = f_wall; k0[10] = p_s1; k0[11] = p_lt1; k0[12] = xs1; k0[13] = ys1;
        }
        if (kk < rep_k) {
            long long o = (static_cast<long long>(idx) * static_cast<long long>(rep_k) + static_cast<long long>(kk)) * 8LL;
            out_rep[o + 0] = r_max; out_rep[o + 1] = r_ift; out_rep[o + 2] = r_vn; out_rep[o + 3] = th_m;
            out_rep[o + 4] = pz_rec; out_rep[o + 5] = x_mx; out_rep[o + 6] = y_mx; out_rep[o + 7] = q_reco * p_tht;
        }
        acc_f[0] += p_lt1;
        acc_f[1] += p_tht;
        if (p_tht > 0.0 && pz_rec > 100.0) {
            bool b95 = (r_ift < 95.0 && r_vn < 120.0 && th_m < 25.0);
            bool b100 = (r_ift < 100.0 && r_vn < 120.0 && th_m < 25.0);
            bool g[8];
            g[0] = b95 && r_max < 95.0;
            g[1] = b95 && r_max < 100.0;
            g[2] = b95 && r_max < 105.0;
            g[3] = b95 && r_max >= 95.0 && r_max < 105.0;
            g[4] = b95 && r_max >= 100.0 && r_max < 105.0;
            g[5] = (r_max < 210.0 && r_ift < 95.0 && r_vn < 110.0 && th_m < 45.0);
            g[6] = b100 && r_max < 100.0;
            g[7] = b100 && r_max < 105.0;
            bool sh = (c2 > 0.5);
            bool sv = (c2 < -0.5);
            for (int j = 0; j < 8; ++j) {
                if (g[j]) {
                    acc_f[2 + j] += p_tht;
                    if (sh) acc_f[10 + j] += p_tht;
                    if (sv) acc_f[18 + j] += p_tht;
                }
            }
        }
        if (p_lt1 > 0.0) {
            bool in_sr = (pz_rec > 100.0 && r_max < 95.0 && r_ift < 95.0 && r_vn < 120.0 && th_m < 25.0);
            bool in_out = (r_max >= 165.0 || r_ift >= 155.0 || th_m >= 85.0 || r_vn >= 165.0);
            bool in_ed = (pz_rec > 100.0 && r_max < 95.0 && r_ift < 95.0 && th_m < 25.0 && r_vn >= 120.0 && r_vn < 180.0);
            bool in_hl = (pz_rec > 100.0 && r_max < 135.0 && r_ift < 135.0 && th_m < 55.0 && r_vn >= 120.0 && r_vn < 280.0);
            bool in_ul = (pz_rec >= 12.0 && pz_rec <= 40.0);
            if (pz_rec > 100.0 && (!in_ed) && (!in_hl)) {
                if (r_max >= 165.0 && r_max < 200.0) {
                    int b = static_cast<int>((r_max - 165.0) / 7.0);
                    if (b >= 0 && b < 5) acc_vr[b] += p_lt1;
                }
                if (gm_mask != 0 && (!in_sr) && r_max >= 100.0 && r_max < 150.0) {
                    int b = static_cast<int>((r_max - 100.0) / 12.5);
                    if (b >= 0 && b < 4) acc_vr[5 + b] += p_lt1;
                }
            }
            if (gm_mask != 0 && (!in_sr) && (!in_out) && (!in_ed) && (!in_hl) && (!in_ul) && pz_rec >= 25.0) {
                int c_gm = (gm_mask == 1) ? 0 : ((gm_mask == 2) ? 1 : 2);
                acc_vr[9 + c_gm] += p_lt1;
                if (pz_rec <= 100.0) acc_vr[19 + c_gm] += p_lt1;
            }
            if (pz_rec > 100.0 && r_max >= 100.0 && r_max < 200.0) {
                acc_vr[12 + s230_find_bin(r_max, e22, 7)] += p_lt1;
                if (r_max < 150.0) acc_vr[22] += p_lt1 * c2;
            }
        }
    }
    for (int j = 0; j < 26; ++j) out_f[idx * 40 + j] = acc_f[j] * inv_k;
    for (int j = 0; j < 14; ++j) out_f[idx * 40 + 26 + j] = k0[j];
    for (int j = 0; j < 23; ++j) out_vr[idx * 23 + j] = acc_vr[j] * inv_k;
}

}
"""

_S230_CP: dict[str, Any] = {"tried": False, "cp": None, "rt": None, "probe": None, "err": "", "dev": {}}


def _assert_cuda_constants_synced() -> None:
    """Fail-closed check that every hard-coded CUDA geometry literal equals its Python mirror."""
    src = _CUDA_S230_SRC
    if not src.isascii():
        raise ValueError("Non-ASCII character in S230 CUDA source!")
    if src.count("{") != src.count("}") or src.count("(") != src.count(")"):
        raise ValueError("Unbalanced braces/parentheses in S230 CUDA source!")
    lits = [Z_GEN_MM, Z_FNB0_MM, Z_FNB1_MM, Z_PB0_MM, Z_PB1_MM, Z_IFT_MM, Z_VN_MM, Z_S1_MM, Z_S2_MM, Z_S3_MM,
            *D0_Z, *D1_Z, *D2_Z, NDFEB_X0_MM, PB_X0_MM, PB_DEDX_GEV_PER_MM, C_LIGHT_GEV_PER_T_MM]
    for v in lits:
        if repr(float(v)) not in src and f"{v:g}" not in src:
            raise ValueError(f"CUDA source lacks literal {v!r}")
    for z0, z1, nst, mat in FWD_SEGMENTS:
        tok = f"s230_segment(f, {z0!r}, {z1!r}, {nst}, {mat}, q,"
        if tok not in src:
            raise ValueError(f"CUDA forward segment schedule out of sync: {tok}")
    for z0, z1, nst in BACK_SEGMENTS:
        if f"s230_segment(f, {z0!r}, {z1!r}, {nst}, 0, q_reco," not in src:
            raise ValueError(f"CUDA back segment schedule out of sync: {z0}->{z1}")


def _load_s230_kernels() -> tuple[Any, Any, Any] | None:
    st = _S230_CP
    if st["tried"]:
        return (st["cp"], st["rt"], st["probe"]) if st["rt"] is not None else None
    st["tried"] = True
    try:
        import cupy as cp  # Env B ONLY (lazy)

        if cp.cuda.runtime.getDeviceCount() <= 0:
            st["err"] = "No CUDA device"
            return None
        _assert_cuda_constants_synced()
        mod = cp.RawModule(code=_CUDA_S230_SRC, options=("-std=c++17", "--fmad=false"))
        st["cp"], st["rt"], st["probe"] = cp, mod.get_function("s230_rb_raytrace_fp64"), mod.get_function("s230_field_probe")
        return st["cp"], st["rt"], st["probe"]
    except Exception as exc:  # noqa: BLE001 - reported & fail-closed under cuda_strict
        st["err"] = f"{type(exc).__name__}: {exc}"
        print(f"[S230-WP3:cuda] kernel load failed: {st['err']}", file=sys.stderr)
        return None


def _dev_field(cp: Any, fm: FieldGrid) -> tuple[Any, Any, Any]:
    cache = _S230_CP["dev"]
    if fm.tag not in cache:
        cache[fm.tag] = (cp.asarray(fm.bx), cp.asarray(fm.by), cp.asarray(fm.bz))
    return cache[fm.tag]


def _release_dev() -> None:
    _S230_CP["dev"].clear()
    try:
        from s227_mfmc_geom_muon import _release_gpu_pools

        _release_gpu_pools()
    except ImportError:
        pass


def field_probe(fm: FieldGrid, x: np.ndarray, y: np.ndarray, z: np.ndarray, device: str) -> np.ndarray:
    if device == "cpu":
        return np.stack(field_cpu(fm, x, y, z), axis=1)
    ld = _load_s230_kernels()
    if ld is None:
        raise RuntimeError(f"CUDA unavailable under device={device}: {_S230_CP['err']}")
    cp, _, probe = ld
    n = int(x.size)
    dbx, dby, dbz = _dev_field(cp, fm)
    d_x, d_y, d_z = (cp.asarray(np.ascontiguousarray(a, dtype=np.float64)) for a in (x, y, z))
    d_o = cp.empty(3 * n, dtype=cp.float64)
    probe(((n + 127) // 128,), (128,), (np.int32(n), d_x, d_y, d_z, dbx, dby, dbz, *fm.scalars(), d_o))
    cp.cuda.Stream.null.synchronize()
    return cp.asnumpy(d_o).reshape((n, 3))


# ---------------------------------------------------------------------------
# 6. Exact 1:1 FP64 CPU mirror of `s230_rb_raytrace_fp64`
# ---------------------------------------------------------------------------
def _rk4_cpu(fm: FieldGrid, z: float, h: float, kq: np.ndarray, x: np.ndarray, y: np.ndarray,
             sx: np.ndarray, sy: np.ndarray) -> None:
    n = x.shape[0]
    bx, by, bz = field_cpu(fm, x, y, np.full(n, z))
    a1 = np.sqrt(1.0 + sx * sx + sy * sy)
    k1sx = kq * a1 * (sx * sy * bx - (1.0 + sx * sx) * by + sy * bz)
    k1sy = kq * a1 * ((1.0 + sy * sy) * bx - sx * sy * by - sx * bz)
    hh = 0.5 * h
    x2, y2, sx2, sy2 = x + hh * sx, y + hh * sy, sx + hh * k1sx, sy + hh * k1sy
    bx, by, bz = field_cpu(fm, x2, y2, np.full(n, z + hh))
    a2 = np.sqrt(1.0 + sx2 * sx2 + sy2 * sy2)
    k2sx = kq * a2 * (sx2 * sy2 * bx - (1.0 + sx2 * sx2) * by + sy2 * bz)
    k2sy = kq * a2 * ((1.0 + sy2 * sy2) * bx - sx2 * sy2 * by - sx2 * bz)
    x3, y3, sx3, sy3 = x + hh * sx2, y + hh * sy2, sx + hh * k2sx, sy + hh * k2sy
    bx, by, bz = field_cpu(fm, x3, y3, np.full(n, z + hh))
    a3 = np.sqrt(1.0 + sx3 * sx3 + sy3 * sy3)
    k3sx = kq * a3 * (sx3 * sy3 * bx - (1.0 + sx3 * sx3) * by + sy3 * bz)
    k3sy = kq * a3 * ((1.0 + sy3 * sy3) * bx - sx3 * sy3 * by - sx3 * bz)
    x4, y4, sx4, sy4 = x + h * sx3, y + h * sy3, sx + h * k3sx, sy + h * k3sy
    bx, by, bz = field_cpu(fm, x4, y4, np.full(n, z + h))
    a4 = np.sqrt(1.0 + sx4 * sx4 + sy4 * sy4)
    k4sx = kq * a4 * (sx4 * sy4 * bx - (1.0 + sx4 * sx4) * by + sy4 * bz)
    k4sy = kq * a4 * ((1.0 + sy4 * sy4) * bx - sx4 * sy4 * by - sx4 * bz)
    h6 = h / 6.0
    xn = x + h6 * (sx + 2.0 * sx2 + 2.0 * sx3 + sx4)
    yn = y + h6 * (sy + 2.0 * sy2 + 2.0 * sy3 + sy4)
    sxn = sx + h6 * (k1sx + 2.0 * k2sx + 2.0 * k3sx + k4sx)
    syn = sy + h6 * (k1sy + 2.0 * k2sy + 2.0 * k3sy + k4sy)
    x[:], y[:], sx[:], sy[:] = xn, yn, sxn, syn


def _segment_cpu(fm: FieldGrid, z0: float, z1: float, nst: int, mat: int, q: np.ndarray,
                 x: np.ndarray, y: np.ndarray, sx: np.ndarray, sy: np.ndarray, p: np.ndarray,
                 fnb_x0: float, fnb_dedx: float, asgn: float, rng: np.ndarray, cnt: np.ndarray) -> None:
    from s228_p1_epsreco_and_vr_closure import _mcs_cpu_anti

    h = (z1 - z0) / float(nst)
    for s in range(nst):
        z = z0 + h * float(s)
        xo, yo = x.copy(), y.copy()
        kq = q * C_LIGHT_GEV_PER_T_MM / np.maximum(p, 0.5)
        _rk4_cpu(fm, z, h, kq, x, y, sx, sy)
        if mat == 0:
            continue
        xm, ym, zm = 0.5 * (xo + x), 0.5 * (yo + y), z + 0.5 * h
        if mat == 1:
            _mcs_cpu_anti((xm >= -115.0) & (xm <= 135.0) & (ym >= -171.0) & (ym <= 129.0), x, y, sx, sy, p, h, fnb_x0, fnb_dedx, asgn, rng)
        elif mat == 2:
            _mcs_cpu_anti((xm >= -200.0) & (xm <= 200.0) & (ym >= -175.0) & (ym <= 175.0), x, y, sx, sy, p, h, PB_X0_MM, PB_DEDX_GEV_PER_MM, asgn, rng)
        else:
            in_d0 = D0_Z[0] <= zm <= D0_Z[1]
            in_d12 = (D1_Z[0] <= zm <= D1_Z[1]) or (D2_Z[0] <= zm <= D2_Z[1])
            rm = np.sqrt(xm * xm + ym * ym)
            in_w = (rm >= NDFEB_R_IN_MM) & (rm <= NDFEB_R_OUT_MM)
            if in_d12:
                cnt[0] += 1
                cnt[1:] += in_w.astype(np.int64)
            if in_d0 or in_d12:
                _mcs_cpu_anti(in_w, x, y, sx, sy, p, h, NDFEB_X0_MM, NDFEB_DEDX_GEV_PER_MM, asgn, rng)


def _unpack_rb(f40: np.ndarray, vr23: np.ndarray, vnm: np.ndarray, gmm: np.ndarray, rep: Any = None) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {"g_lt1": f40[:, 0].copy(), "g_tight": f40[:, 1].copy(), "G": f40[:, 2:26].reshape((-1, 3, 8)).copy()}
    for i, c in enumerate(K0_COLS):
        out[c] = f40[:, 26 + i].copy()
    out["g_vr1_out5"], out["g_vr1_gm4"], out["g_vr2_ex3"] = vr23[:, 0:5].copy(), vr23[:, 5:9].copy(), vr23[:, 9:12].copy()
    out["g_vr1_2224_7"], out["g_vr2_lowE3"], out["g_vr_c2_100_150"] = vr23[:, 12:19].copy(), vr23[:, 19:22].copy(), vr23[:, 22].copy()
    out["vn_miss"], out["gm_mask"] = vnm.astype(np.int32), gmm.astype(np.int32)
    out["_f40"], out["_vr23"] = f40, vr23
    if rep is not None:
        out["_rep"] = rep
    return out


def _compact_rep(rep: np.ndarray, offset: int) -> dict[str, np.ndarray]:
    """Keep only replica rows that can enter the p2 dynamic-boundary region (all K_RB replicas, ~0 rows dropped in-region)."""
    sel = (rep[..., 7] != 0.0) & (rep[..., 4] > 100.0) & (rep[..., 0] < 110.0) & (rep[..., 1] < 100.0) & (rep[..., 2] < 120.0) & (rep[..., 3] < 25.0)
    ii, kk = np.nonzero(sel)
    v = rep[ii, kk]
    return {"ray": (ii + offset).astype(np.int64), "kk": kk.astype(np.int16), "r_max": v[:, 0], "r_ift": v[:, 1], "r_vn": v[:, 2],
            "theta": v[:, 3], "pz": v[:, 4], "x_max": v[:, 5], "y_max": v[:, 6], "qp": v[:, 7]}


def _geom_consts(is_calonu: bool) -> tuple[float, float]:
    from s228_p1_epsreco_and_vr_closure import CALONU_S228_DEDX, CALONU_S228_EFF_X0_MM, FASERNU_S228_DEDX, FASERNU_S228_EFF_X0_MM

    return (CALONU_S228_EFF_X0_MM, CALONU_S228_DEDX) if is_calonu else (FASERNU_S228_EFF_X0_MM, FASERNU_S228_DEDX)


def raytrace_s230_cpu(x0: np.ndarray, y0: np.ndarray, sx0: np.ndarray, sy0: np.ndarray, p0: np.ndarray, q: np.ndarray,
                      fm: FieldGrid, eps: Mapping[str, Any], kernel: Mapping[str, Any], *, k_rb: int, is_calonu: bool,
                      seed_base: int, use_4st: bool, idx_offset: int = 0, rep_k: int = 0) -> dict[str, np.ndarray]:
    from s227_mfmc_geom_muon import _rng_gauss2_vec, _rng_uniform01_vec
    from s228_p1_epsreco_and_vr_closure import EPS4_PZ_EDGES, EPS4_R_EDGES, EPS4_TH_EDGES, VN_CAD_EDGES, signed_wafer_margin_mm
    from s229_p2_flux_mfis_and_p3_r105 import _draw_student_t_cpu_vec

    n = int(len(x0))
    xi, yi, sxi, syi, pi, qv = (np.asarray(a, dtype=np.float64) for a in (x0, y0, sx0, sy0, p0, q))
    vxl, vxr, vyb, vyt = (float(v) for v in VN_CAD_EDGES)
    xv0, yv0, xv1, yv1 = xi + sxi * 77.5, yi + syi * 77.5, xi + sxi * 98.5, yi + syi * 98.5
    vn_miss = ~(((xv0 >= vxl) & (xv0 <= vxr) & (yv0 >= vyb) & (yv0 <= vyt)) | ((xv1 >= vxl) & (xv1 <= vxr) & (yv1 >= vyb) & (yv1 <= vyt)))
    xg, yg = xi + sxi * 150.0, yi + syi * 150.0
    g0 = (xg >= vxl - 20.0) & (xg <= vxr + 20.0) & (yg >= vyt - 5.0) & (yg <= vyt + 160.0)
    g1 = (xg >= vxr - 5.0) & (xg <= vxr + 160.0) & (yg >= vyb - 20.0) & (yg <= vyt + 20.0)
    gmm = np.where(g0, 1, 0) | np.where(g1, 2, 0)
    rk_e = np.asarray(kernel["r_edges"], dtype=np.float64)
    n_rk = int(rk_e.size - 1)
    kp = np.asarray(kernel["params_4st" if use_4st else "params_3st"], dtype=np.float64)
    dth = np.asarray(kernel["dth_4st" if use_4st else "dth_3st"], dtype=np.float64)
    eps_lut, eps_cuts, bend = np.asarray(eps["eps_reco_lut_3d"]), np.asarray(eps["eps_cuts_r_1d"]), float(eps["bend_asym_coeff"])
    fnb_x0, fnb_dedx = _geom_consts(is_calonu)
    f40, vr23 = np.zeros((n, N_FCOLS)), np.zeros((n, N_VRCOLS))
    ku = max(1, int(k_rb))
    rep = np.zeros((n, min(int(rep_k), ku), 8)) if rep_k > 0 else None
    gidx = np.arange(1, n + 1, dtype=np.uint64) + np.uint64(idx_offset)
    e22 = np.array([100.0, 110.0, 120.0, 135.0, 150.0, 165.0, 180.0, 200.0])
    for kk in range(ku):
        asgn = 1.0 if (kk & 1) == 0 else -1.0
        with np.errstate(over="ignore"):
            rng = np.uint64(seed_base) ^ ((gidx * np.uint64(64) + np.uint64(kk >> 1)) * np.uint64(0x9E3779B97F4A7C15))
        x, y, sx, sy, p = xi.copy(), yi.copy(), sxi.copy(), syi.copy(), pi.copy()
        cnt = np.zeros(n + 1, dtype=np.int64)
        st: dict[float, tuple[np.ndarray, ...]] = {}
        for z0, z1, nst, mat in FWD_SEGMENTS:
            _segment_cpu(fm, z0, z1, nst, mat, qv, x, y, sx, sy, p, fnb_x0, fnb_dedx, asgn, rng, cnt)
            if z1 in (Z_S1_MM, Z_S2_MM, Z_S3_MM):
                st[z1] = (x.copy(), y.copy(), sx.copy(), sy.copy(), p.copy())
        xs1, ys1, sxs1, sys1, ps1 = st[Z_S1_MM]
        xs2, ys2 = st[Z_S2_MM][0], st[Z_S2_MM][1]
        xs3, ys3 = st[Z_S3_MM][0], st[Z_S3_MM][1]
        rs1, rs2, rs3 = np.sqrt(xs1 * xs1 + ys1 * ys1), np.sqrt(xs2 * xs2 + ys2 * ys2), np.sqrt(xs3 * xs3 + ys3 * ys3)
        rmax, xmx, ymx = rs1.copy(), xs1.copy(), ys1.copy()
        m2 = rs2 > rmax
        rmax, xmx, ymx = np.where(m2, rs2, rmax), np.where(m2, xs2, xmx), np.where(m2, ys2, ymx)
        m3 = rs3 > rmax
        rmax, xmx, ymx = np.where(m3, rs3, rmax), np.where(m3, xs3, xmx), np.where(m3, ys3, ymx)
        c2 = np.where(rmax > 1.0e-9, (xmx * xmx - ymx * ymx) / np.where(rmax > 1.0e-9, rmax * rmax, 1.0), 0.0)
        f_wall = (cnt[1:].astype(np.float64) / float(cnt[0])) if cnt[0] > 0 else np.zeros(n)

        with np.errstate(over="ignore"):
            rng_k = np.uint64(seed_base) ^ ((gidx * np.uint64(128) + np.uint64(kk) + np.uint64(0x55AA55)) * np.uint64(0xBF58476D1CE4E5B9))
        ir_k = np.clip(np.searchsorted(rk_e, rmax, side="right") - 1, 0, n_rk - 1)
        ie_k = (ps1 >= 100.0).astype(np.int64)
        wk, ae, sc, ak, sk, nuk = (kp[ir_k, ie_k, j] for j in range(6))
        k_true = qv / np.maximum(ps1, 0.5)
        rng_k, u_k = _rng_uniform01_vec(rng_k)
        rng_k, gk0, _ = _rng_gauss2_vec(rng_k)
        k_reco = ae * k_true + sc * gk0
        m_kink = u_k < wk
        if np.any(m_kink):
            r_sub, t_sub = _draw_student_t_cpu_vec(rng_k[m_kink], nuk[m_kink], gk0[m_kink])
            rng_k[m_kink] = r_sub
            k_reco[m_kink] = ak[m_kink] * k_true[m_kink] + sk[m_kink] * t_sub
        q_reco = np.where(k_reco >= 0.0, 1.0, -1.0)
        akr = np.abs(k_reco)
        p_reco = np.clip(np.where(akr > 2.0e-4, 1.0 / np.where(akr > 2.0e-4, akr, 1.0), 5000.0), 0.5, 5000.0)
        w_th, st_c, st_t = dth[ir_k, ie_k, 0], dth[ir_k, ie_k, 1], dth[ir_k, ie_k, 2]
        rng_k, gd0, gd1 = _rng_gauss2_vec(rng_k)
        rng_k, u_th = _rng_uniform01_vec(rng_k)
        st_use = np.where(u_th < w_th, st_t, st_c)
        tx_rec, ty_rec = sxs1 + st_use * gd0, sys1 + st_use * gd1
        thm = np.arctan(np.sqrt(tx_rec * tx_rec + ty_rec * ty_rec)) * 1000.0
        pz_rec = p_reco / np.sqrt(1.0 + tx_rec * tx_rec + ty_rec * ty_rec)

        xb, yb, sxb, syb, pb = xs1.copy(), ys1.copy(), tx_rec.copy(), ty_rec.copy(), p_reco.copy()
        dummy = np.zeros(n + 1, dtype=np.int64)
        (za, zb, na), (zc, zd, nc) = BACK_SEGMENTS
        _segment_cpu(fm, za, zb, na, 0, q_reco, xb, yb, sxb, syb, pb, fnb_x0, fnb_dedx, 1.0, rng_k, dummy)
        rift = np.sqrt(xb * xb + yb * yb)
        _segment_cpu(fm, zc, zd, nc, 0, q_reco, xb, yb, sxb, syb, pb, fnb_x0, fnb_dedx, 1.0, rng_k, dummy)
        rvn = np.sqrt(xb * xb + yb * yb)

        dm = np.minimum.reduce([signed_wafer_margin_mm(xs1, ys1), signed_wafer_margin_mm(xs2, ys2), signed_wafer_margin_mm(xs3, ys3)])
        p2 = np.where(dm >= 0.0, 1.0, np.where(dm > -4.0, 0.02 * np.exp(dm / 1.5), 0.0))
        ir = np.clip(np.searchsorted(EPS4_R_EDGES, rmax, side="right") - 1, 0, 13)
        ip = np.clip(np.searchsorted(EPS4_PZ_EDGES, pz_rec, side="right") - 1, 0, 7)
        it = np.clip(np.searchsorted(EPS4_TH_EDGES, thm, side="right") - 1, 0, 5)
        cph = np.where(rs1 > 1e-6, xs1 / np.where(rs1 > 1e-6, rs1, 1.0), 0.0)
        bm = np.clip(1.0 + bend * qv * cph * (100.0 / np.maximum(ps1, 25.0)), 0.70, 1.30)
        er = np.clip(eps_lut[ir, ip, it] * bm, 0.0, 1.0)
        p_lt1 = np.where(vn_miss & (p2 > 0.0), p2 * er, 0.0)
        p_tht = p_lt1 * eps_cuts[ir]
        if kk == 0:
            for ci, val in enumerate((rmax, rift, rvn, thm, pz_rec, xmx, ymx, q_reco, p_tht, f_wall, ps1, p_lt1, xs1, ys1)):
                f40[:, 26 + ci] = val
        if rep is not None and kk < rep.shape[1]:
            for ci, val in enumerate((rmax, rift, rvn, thm, pz_rec, xmx, ymx, q_reco * p_tht)):
                rep[:, kk, ci] = val
        f40[:, 0] += p_lt1
        f40[:, 1] += p_tht
        mh = (p_tht > 0.0) & (pz_rec > 100.0)
        b95 = (rift < 95.0) & (rvn < 120.0) & (thm < 25.0)
        b100 = (rift < 100.0) & (rvn < 120.0) & (thm < 25.0)
        gl = (b95 & (rmax < 95.0), b95 & (rmax < 100.0), b95 & (rmax < 105.0), b95 & (rmax >= 95.0) & (rmax < 105.0),
              b95 & (rmax >= 100.0) & (rmax < 105.0), (rmax < 210.0) & (rift < 95.0) & (rvn < 110.0) & (thm < 45.0),
              b100 & (rmax < 100.0), b100 & (rmax < 105.0))
        for j, gj in enumerate(gl):
            mj = mh & gj
            f40[:, 2 + j] += np.where(mj, p_tht, 0.0)
            f40[:, 10 + j] += np.where(mj & (c2 > 0.5), p_tht, 0.0)
            f40[:, 18 + j] += np.where(mj & (c2 < -0.5), p_tht, 0.0)
        in_sr = (pz_rec > 100.0) & (rmax < 95.0) & (rift < 95.0) & (rvn < 120.0) & (thm < 25.0)
        in_out = (rmax >= 165.0) | (rift >= 155.0) | (thm >= 85.0) | (rvn >= 165.0)
        in_ed = (pz_rec > 100.0) & (rmax < 95.0) & (rift < 95.0) & (thm < 25.0) & (rvn >= 120.0) & (rvn < 180.0)
        in_hl = (pz_rec > 100.0) & (rmax < 135.0) & (rift < 135.0) & (thm < 55.0) & (rvn >= 120.0) & (rvn < 280.0)
        in_ul = (pz_rec >= 12.0) & (pz_rec <= 40.0)
        lt = p_lt1 > 0.0
        mv1 = lt & (pz_rec > 100.0) & (~in_ed) & (~in_hl)
        bo = np.where(mv1 & (rmax >= 165.0) & (rmax < 200.0), ((rmax - 165.0) / 7.0), -1.0).astype(np.int64)
        bg = np.where(mv1 & (gmm != 0) & (~in_sr) & (rmax >= 100.0) & (rmax < 150.0), ((rmax - 100.0) / 12.5), -1.0).astype(np.int64)
        for b in range(5):
            vr23[:, b] += np.where(bo == b, p_lt1, 0.0)
        for b in range(4):
            vr23[:, 5 + b] += np.where(bg == b, p_lt1, 0.0)
        mv2 = lt & (gmm != 0) & (~in_sr) & (~in_out) & (~in_ed) & (~in_hl) & (~in_ul) & (pz_rec >= 25.0)
        cgm = np.where(gmm == 1, 0, np.where(gmm == 2, 1, 2))
        for b in range(3):
            vr23[:, 9 + b] += np.where(mv2 & (cgm == b), p_lt1, 0.0)
            vr23[:, 19 + b] += np.where(mv2 & (cgm == b) & (pz_rec <= 100.0), p_lt1, 0.0)
        m22 = lt & (pz_rec > 100.0) & (rmax >= 100.0) & (rmax < 200.0)
        b22 = np.clip(np.searchsorted(e22, rmax, side="right") - 1, 0, 6)
        for b in range(7):
            vr23[:, 12 + b] += np.where(m22 & (b22 == b), p_lt1, 0.0)
        vr23[:, 22] += np.where(m22 & (rmax < 150.0), p_lt1 * c2, 0.0)
    inv_k = 1.0 / float(ku)
    f40[:, :26] *= inv_k
    vr23 *= inv_k
    return _unpack_rb(f40, vr23, vn_miss, gmm, rep)


def raytrace_s230(x0: np.ndarray, y0: np.ndarray, sx0: np.ndarray, sy0: np.ndarray, p0: np.ndarray, q: np.ndarray,
                  fm: FieldGrid, eps: Mapping[str, Any], kernel: Mapping[str, Any], *, k_rb: int, is_calonu: bool,
                  seed_base: int, use_4st: bool, device: str, chunk: int = 100_000, rep: str = "none") -> dict[str, np.ndarray]:
    from s228_p1_epsreco_and_vr_closure import EPS4_PZ_EDGES, EPS4_R_EDGES, EPS4_TH_EDGES, VN_CAD_EDGES

    n = int(len(x0))
    rep_k = max(1, int(k_rb)) if rep != "none" else 0
    if device == "cpu" or n == 0:
        o = raytrace_s230_cpu(x0, y0, sx0, sy0, p0, q, fm, eps, kernel, k_rb=k_rb, is_calonu=is_calonu,
                              seed_base=seed_base, use_4st=use_4st, rep_k=rep_k)
        if rep == "compact":
            o["_repc"] = _compact_rep(o.pop("_rep"), 0)
        return o
    ld = _load_s230_kernels()
    if ld is None:
        raise RuntimeError(f"CuPy kernel unavailable under device='{device}': {_S230_CP['err']}")
    cp, kern, _ = ld
    fnb_x0, fnb_dedx = _geom_consts(is_calonu)
    dbx, dby, dbz = _dev_field(cp, fm)
    rk_e = np.ascontiguousarray(kernel["r_edges"], dtype=np.float64)
    d_c = [cp.asarray(np.ascontiguousarray(np.asarray(a, dtype=np.float64).ravel())) for a in (
        eps["eps_reco_lut_3d"], eps["eps_cuts_r_1d"], EPS4_R_EDGES, EPS4_PZ_EDGES, EPS4_TH_EDGES, rk_e,
        kernel["params_4st" if use_4st else "params_3st"], kernel["dth_4st" if use_4st else "dth_3st"])]
    f_all, v_all, vm_all, gm_all, rp_all = [], [], [], [], []
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        m = e - s
        d_in = [cp.asarray(np.ascontiguousarray(np.asarray(a[s:e], dtype=np.float64))) for a in (x0, y0, sx0, sy0, p0, q)]
        d_f, d_v = cp.empty(m * N_FCOLS, dtype=cp.float64), cp.empty(m * N_VRCOLS, dtype=cp.float64)
        d_vm, d_gm = cp.empty(m, dtype=cp.int32), cp.empty(m, dtype=cp.int32)
        d_rp = cp.zeros(max(m * rep_k * 8, 8), dtype=cp.float64)
        kern(((m + 127) // 128,), (128,), (
            np.int32(m), np.int64(s), np.int32(k_rb), np.uint64(seed_base),
            np.float64(fnb_x0), np.float64(fnb_dedx), np.float64(NDFEB_DEDX_GEV_PER_MM), np.float64(eps["bend_asym_coeff"]),
            *d_in, dbx, dby, dbz, *fm.scalars(), *[np.float64(v) for v in VN_CAD_EDGES],
            d_c[0], d_c[1], d_c[2], d_c[3], d_c[4], d_c[5], np.int32(rk_e.size - 1), d_c[6], d_c[7],
            d_f, d_v, d_vm, d_gm, np.int32(rep_k), d_rp,
        ))
        cp.cuda.Stream.null.synchronize()
        f_all.append(cp.asnumpy(d_f).reshape((m, N_FCOLS)))
        v_all.append(cp.asnumpy(d_v).reshape((m, N_VRCOLS)))
        vm_all.append(cp.asnumpy(d_vm))
        gm_all.append(cp.asnumpy(d_gm))
        if rep_k > 0:
            rp = cp.asnumpy(d_rp[: m * rep_k * 8]).reshape((m, rep_k, 8))
            rp_all.append(_compact_rep(rp, s) if rep == "compact" else rp)
    o = _unpack_rb(np.concatenate(f_all), np.concatenate(v_all), np.concatenate(vm_all), np.concatenate(gm_all),
                   np.concatenate(rp_all) if (rep == "full" and rp_all) else None)
    if rep == "compact":
        o["_repc"] = {k: np.concatenate([c[k] for c in rp_all]) for k in rp_all[0]}
    return o


def verify_field_octants(fms: Mapping[str, FieldGrid], device: str) -> dict[str, Any]:
    """Grid-node trilinear check in all 8 octants (< 1e-12 T) on CPU AND GPU + GPU/CPU off-grid parity."""
    rng = np.random.default_rng(2300077)
    res: dict[str, Any] = {}
    for tag, fm in fms.items():
        mx, my, mz = fm.mesh
        zc = 0.5 * (fm.zmin + fm.zmax)
        ix_l, iy_l, iz_l = [], [], []
        for sxo in (-1, 1):
            for syo in (-1, 1):
                for szo in (-1, 1):
                    cx = np.flatnonzero((mx * sxo) > 0.0)
                    cy = np.flatnonzero((my * syo) > 0.0)
                    cz = np.flatnonzero(((mz - zc) * szo) > 0.0)
                    ix_l.append(rng.choice(cx, 64)); iy_l.append(rng.choice(cy, 64)); iz_l.append(rng.choice(cz, 64))
        ixa, iya, iza = np.concatenate(ix_l), np.concatenate(iy_l), np.concatenate(iz_l)
        gi = (ixa * fm.ny + iya) * fm.nz + iza
        ref = np.stack([fm.bx[gi], fm.by[gi], fm.bz[gi]], axis=1)
        xs, ys, zs = mx[ixa], my[iya], mz[iza]
        cpu_v = field_probe(fm, xs, ys, zs, "cpu")
        d_cpu = float(np.max(np.abs(cpu_v - ref)))
        xo = rng.uniform(fm.xmin - 30.0, fm.xmax + 30.0, 20000)
        yo = rng.uniform(fm.ymin - 30.0, fm.ymax + 30.0, 20000)
        zo = rng.uniform(fm.zmin - 50.0, fm.zmax + 50.0, 20000)
        rec = {"n_node_pts": int(gi.size), "max_abs_node_diff_cpu_T": d_cpu,
               "bx_bore_d0_mid_T": float(field_cpu(fm, np.array([0.0]), np.array([0.0]), np.array([-812.3]))[0][0]),
               "bx_205_0_d0_mid_T": float(field_cpu(fm, np.array([205.0]), np.array([0.0]), np.array([-812.3]))[0][0])}
        if device != "cpu":
            gpu_v = field_probe(fm, xs, ys, zs, device)
            rec["max_abs_node_diff_gpu_T"] = float(np.max(np.abs(gpu_v - ref)))
            rec["max_abs_offgrid_gpu_cpu_T"] = float(np.max(np.abs(field_probe(fm, xo, yo, zo, device) - field_probe(fm, xo, yo, zo, "cpu"))))
        worst = max(d_cpu, rec.get("max_abs_node_diff_gpu_T", 0.0), rec.get("max_abs_offgrid_gpu_cpu_T", 0.0))
        rec["passed_lt_1e12"] = bool(worst < 1.0e-12)
        if not rec["passed_lt_1e12"]:
            raise RuntimeError(f"S230 field octant/parity check FAILED for {tag}: {rec}")
        if not rec["bx_bore_d0_mid_T"] < -0.5:
            raise RuntimeError(f"S230 field polarity check FAILED for {tag}: Bx(0,0,-812.3)={rec['bx_bore_d0_mid_T']}")
        res[tag] = rec
    return res


def verify_gpu_cpu_parity(fms: Mapping[str, FieldGrid], eps: Mapping[str, Any], kernel: Mapping[str, Any], *,
                          n_rays: int, k_rb: int, device: str) -> dict[str, Any]:
    """Strict < 1e-12 GPU vs CPU FP64 parity on n_rays for BOTH ext260 & vanilla v2, 3ST & 4ST-KF, FASERnu & CaloNu."""
    if device == "cpu":
        return {"gpu_available": False, "passed_lt_1e12": False, "note": "device=cpu"}
    from s227_mfmc_geom_muon import VN_CENTER_X_MM, VN_CENTER_Y_MM

    rng = np.random.default_rng(2300001)
    r = np.sqrt(rng.uniform(60.0 ** 2, 280.0 ** 2, n_rays))
    ph = rng.uniform(-math.pi, math.pi, n_rays)
    x0, y0 = VN_CENTER_X_MM + r * np.cos(ph), VN_CENTER_Y_MM + r * np.sin(ph)
    sx0, sy0 = rng.normal(0.0, 0.035, n_rays), rng.normal(0.0, 0.035, n_rays)
    p0 = 25.0 * np.exp(rng.uniform(0.0, math.log(80.0), n_rays))
    qq = np.where(rng.random(n_rays) < 0.5, -1.0, 1.0)
    q1, q2, q3 = n_rays // 4, n_rays // 2, (3 * n_rays) // 4
    combos = ((False, False, slice(0, q1)), (False, True, slice(q1, q2)), (True, False, slice(q2, q3)), (True, True, slice(q3, n_rays)))
    kin = ("r_max_k0", "r_ift_k0", "r_vn_k0", "theta_k0", "pz0_k0", "x_max_k0", "y_max_k0", "q_reco_k0", "x_s1_k0", "y_s1_k0", "p_s1_k0")
    per: dict[str, Any] = {}
    adp = adk = rdm = 0.0
    t_cpu = t_gpu = 0.0
    for tag, fm in fms.items():
        a_p = a_k = r_m = 0.0
        for ci, (is_cn, u4, sl) in enumerate(combos):
            sb = 2300900 + 10 * ci + (1 if tag == "v2" else 0)
            tc = time.perf_counter()
            c = raytrace_s230_cpu(x0[sl], y0[sl], sx0[sl], sy0[sl], p0[sl], qq[sl], fm, eps, kernel, k_rb=k_rb, is_calonu=is_cn, seed_base=sb, use_4st=u4, rep_k=k_rb)
            t_cpu += time.perf_counter() - tc
            tg = time.perf_counter()
            g = raytrace_s230(x0[sl], y0[sl], sx0[sl], sy0[sl], p0[sl], qq[sl], fm, eps, kernel, k_rb=k_rb, is_calonu=is_cn, seed_base=sb, use_4st=u4, device=device, rep="full")
            t_gpu += time.perf_counter() - tg
            for a, b, is_prob in ((c["_f40"][:, :26], g["_f40"][:, :26], True), (c["_vr23"], g["_vr23"], True),
                                  (c["p_tht_k0"], g["p_tht_k0"], True), (c["vn_miss"], g["vn_miss"], True),
                                  (c["gm_mask"], g["gm_mask"], True), (c["_rep"][..., 7], g["_rep"][..., 7], True),
                                  (c["_rep"][..., :7], g["_rep"][..., :7], False)) + tuple((c[k], g[k], False) for k in kin):
                a64, b64 = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
                d = np.abs(a64 - b64)
                ad = float(np.max(d)) if d.size else 0.0
                rd = float(np.max(d / np.maximum(np.maximum(np.abs(a64), np.abs(b64)), 1.0))) if d.size else 0.0
                if is_prob:
                    a_p = max(a_p, ad)
                else:
                    a_k = max(a_k, ad)
                r_m = max(r_m, rd)
        per[tag] = {"max_abs_diff_prob": a_p, "max_abs_diff_kin": a_k, "max_rel_diff": r_m}
        adp, adk, rdm = max(adp, a_p), max(adk, a_k), max(rdm, r_m)
    ok = bool(math.isfinite(adp) and math.isfinite(rdm) and adp < 1.0e-12 and rdm < 1.0e-12)
    out = {"gpu_available": True, "n_rays": n_rays, "k_rb": k_rb, "field_maps": list(fms.keys()), "kernels_tested": ["3ST", "4ST-KF"],
           "geoms_tested": ["FASERnu", "CaloNu"], "max_abs_diff_prob": adp, "max_abs_diff_kin": adk, "max_rel_diff": rdm,
           "passed_lt_1e12": ok, "per_map": per, "cpu_wall_s": round(t_cpu, 3), "gpu_wall_s": round(t_gpu, 3)}
    if not ok:
        raise RuntimeError(f"S230 GPU/CPU FP64 parity FAILED: {out}")
    return out


# ---------------------------------------------------------------------------
# 7. Response kernel, strata (fail-closed hash), sampler, flux weights
# ---------------------------------------------------------------------------
def load_kappa_kernel(cache_dir: Path, tsv_path: Path) -> dict[str, Any]:
    """S229 P0 kappa/S1-angle response kernel: npz cache -> frozen S229 TSV -> analytic fallback."""
    from s229_p2_flux_mfis_and_p3_r105 import load_yoke_kappa_kernel

    for cand in (cache_dir / "s229_yoke_kappa_kernel.npz", Path("/tmp/xcheng_s229_cache/s229_yoke_kappa_kernel.npz")):
        if cand.is_file():
            return load_yoke_kappa_kernel(cand)
    base = load_yoke_kappa_kernel(cache_dir / "__absent__.npz")
    if not tsv_path.is_file():
        return base
    lines = [ln.rstrip("\r\n").split("\t") for ln in tsv_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    hdr, rows = [h.strip() for h in lines[0]], [r for r in lines[1:] if len(r) == len(lines[0])]
    col = {h: i for i, h in enumerate(hdr)}
    edges = sorted({float(r[col["r_lo_mm"]]) for r in rows} | {float(r[col["r_hi_mm"]]) for r in rows})
    re = np.asarray(edges, dtype=np.float64)
    nr = re.size - 1
    rc = 0.5 * (re[:-1] + re[1:])
    imap = np.clip(np.searchsorted(base["r_edges"], rc, side="right") - 1, 0, base["params_3st"].shape[0] - 1)
    out = {"source": f"s229_kappa_kernel_params_tsv:{tsv_path}", "path": str(tsv_path), "r_edges": re, "n_rows_ok": 0}
    for t in ("3st", "4st"):
        out[f"params_{t}"] = np.array(base[f"params_{t}"][imap], dtype=np.float64)
        out[f"dth_{t}"] = np.array(base[f"dth_{t}"][imap], dtype=np.float64)
    pcols = ("w_kink", "alpha_eff", "sigma_core", "alpha_kink", "sigma_kink", "nu_kink")
    dcols = ("w_th_tail", "sigma_th_core", "sigma_th_tail", "nu_th")
    for r in rows:
        t = "3st" if r[col["cfg"]].strip().lower().startswith("3") else "4st"
        ie = 0 if r[col["e_band"]].strip().lower().startswith("bandl") else 1
        ir = int(np.clip(np.searchsorted(re, float(r[col["r_lo_mm"]]), side="right") - 1, 0, nr - 1))
        if r[col["fit_status"]].strip() == "ok":
            vals = [_safe_float(r[col[c]]) for c in pcols]
            if all(math.isfinite(v) for v in vals):
                out[f"params_{t}"][ir, ie] = vals
                out["n_rows_ok"] += 1
        if "dth_status" in col and r[col["dth_status"]].strip() == "ok":
            dv = [_safe_float(r[col[c]]) for c in dcols]
            if all(math.isfinite(v) for v in dv):
                out[f"dth_{t}"][ir, ie] = dv
    for t in ("3st", "4st"):
        a, d = out[f"params_{t}"], out[f"dth_{t}"]
        for j, (lo, hi) in enumerate(((0.0, 0.95), (0.10, 2.0), (1.0e-6, 0.20), (-0.5, 2.0), (1.0e-6, 0.50), (2.05, 30.0))):
            a[:, :, j] = np.clip(a[:, :, j], lo, hi)
        for j, (lo, hi) in enumerate(((0.0, 0.95), (1.0e-6, 0.08), (1.0e-6, 0.20), (2.05, 30.0))):
            d[:, :, j] = np.clip(d[:, :, j], lo, hi)
        out[f"params_{t}"], out[f"dth_{t}"] = np.ascontiguousarray(a), np.ascontiguousarray(d)
    return out


def load_and_verify_s230_strata(cache_dir: Path) -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
    """Canonical 12-stratum 3-band proposal; FAIL-CLOSED unless every visible hash == 018d47ef39a40edc."""
    from submit_s229_condor import compute_strata_hash, finalize_strata
    from submit_s230_condor import S230_MFIS_STRATA_SPEC

    strata = finalize_strata(S230_MFIS_STRATA_SPEC, weight_key="units")
    shash = compute_strata_hash(strata)
    if shash != EXPECTED_STRATA_HASH:
        raise RuntimeError(f"FAIL-CLOSED canonical strata_hash {shash} != {EXPECTED_STRATA_HASH}")
    if len(strata) != 12 or sorted({int(s["e_band"]) for s in strata}) != [0, 1, 2]:
        raise RuntimeError("FAIL-CLOSED: expected 12 strata over 3 disjoint e_bands")
    audit: dict[str, Any] = {"canonical_hash": shash, "checked": []}
    cands = [cache_dir / "s230_mfis_strata.json", *sorted(cache_dir.glob("s230_mfis*audit*.json"))]
    cands += sorted((Path.home() / "condor" / "nu_muAnalysis" / "stage230_study" / "mfis_3dyoke").glob("*/strata.json"))
    for p in cands:
        if not p.is_file():
            continue
        j = json.loads(p.read_text(encoding="utf-8"))
        hs = [str(j["strata_hash"])] if isinstance(j, Mapping) and "strata_hash" in j else []
        if isinstance(j, Mapping) and isinstance(j.get("strata"), list):
            hs.append(compute_strata_hash(list(j["strata"])))
        for h in hs:
            if h != EXPECTED_STRATA_HASH:
                raise RuntimeError(f"FAIL-CLOSED strata_hash mismatch in {p}: {h} != {EXPECTED_STRATA_HASH}")
        if hs:
            audit["checked"].append(str(p))
    audit["hash_verified_external"] = bool(audit["checked"])
    return strata, shash, audit


def _stratum_pdf(st: Mapping[str, Any], vx: np.ndarray, vy: np.ndarray, tx: np.ndarray, ty: np.ndarray,
                 th: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Vectorized mirror of submit_s230_condor `_eval_density(..., is_own=False)` (3 half-open bands)."""
    if str(st["pos_mode"]) == "rect":
        x1, x2, y1, y2 = float(st["x_min_mm"]), float(st["x_max_mm"]), float(st["y_min_mm"]), float(st["y_max_mm"])
        in_xy = (vx >= x1) & (vx <= x2) & (vy >= y1) & (vy <= y2)
        area = (x2 - x1) * (y2 - y1)
    else:
        rmin, rmax = float(st["r_min_mm"]), float(st["r_max_mm"])
        rr = np.hypot(vx - float(st["xpos_mm"]), vy - float(st["ypos_mm"]))
        in_xy = np.isfinite(rr) & (rr >= rmin) & (rr <= rmax)
        area = math.pi * (rmax * rmax - rmin * rmin)
    emin, emax, eb = float(st["min_e_gev"]), float(st["max_e_gev"]), int(st["e_band"])
    if eb == 0:
        in_e = (e >= emin * (1.0 - 1.0e-6)) & (e < emax)
    elif eb == 1:
        in_e = (e >= emin) & (e < emax)
    else:
        in_e = (e >= emin) & (e <= emax * (1.0 + 1.0e-6))
    base = 0.5 / (area * np.maximum(e, 1.0e-12) * math.log(emax / emin))
    if str(st["ang_mode"]) == "box":
        htx, hty = float(st["half_tx_rad"]), float(st["half_ty_rad"])
        in_a = (np.abs(tx - float(st["tx0_rad"])) <= htx) & (np.abs(ty - float(st["ty0_rad"])) <= hty)
        return np.where(in_xy & in_e & in_a, base / (4.0 * htx * hty), 0.0)
    sig = float(st["sigma_theta_rad"])
    p_th = math.sqrt(2.0 / math.pi) / sig * np.exp(-0.5 * (th / sig) ** 2)
    return np.where(in_xy & in_e, base * (p_th / (2.0 * math.pi)) * (np.cos(tx) * np.cos(ty))
                    / (np.maximum(np.sin(th), 1.0e-12) * np.maximum(np.cos(th), 1.0e-12)), 0.0)


def log_q_slope_s230(strata: Sequence[Mapping[str, Any]], vx: np.ndarray, vy: np.ndarray, sx: np.ndarray,
                     sy: np.ndarray, e: np.ndarray) -> np.ndarray:
    nrm = np.sqrt(1.0 + sx * sx + sy * sy)
    tx = np.arcsin(np.clip(sx / nrm, -1.0 + 1.0e-12, 1.0 - 1.0e-12))
    ty = np.arcsin(np.clip(sy / nrm, -1.0 + 1.0e-12, 1.0 - 1.0e-12))
    th = np.arctan(np.hypot(sx, sy))
    qa = np.zeros_like(vx, dtype=np.float64)
    for st in strata:
        qa += float(st["alpha"]) * _stratum_pdf(st, vx, vy, tx, ty, th, e)
    qs = qa * (np.cos(th) ** 4) / np.maximum(np.cos(tx) * np.cos(ty), 1.0e-12)
    return np.where(qs > 0.0, np.log(np.maximum(qs, 1.0e-300)), np.nan)


def sample_rays_s230(strata: Sequence[Mapping[str, Any]], n_total: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    al = np.array([float(s["alpha"]) for s in strata], dtype=np.float64)
    counts = np.round(al / np.sum(al) * n_total).astype(np.int64)
    counts[-1] = n_total - int(np.sum(counts[:-1]))
    acc: dict[str, list[np.ndarray]] = {k: [] for k in ("x0", "y0", "sx0", "sy0", "e0", "q0")}
    for st, nk in zip(strata, counts):
        k = int(nk)
        if k <= 0:
            continue
        if str(st["pos_mode"]) == "rect":
            acc["x0"].append(rng.uniform(float(st["x_min_mm"]), float(st["x_max_mm"]), k))
            acc["y0"].append(rng.uniform(float(st["y_min_mm"]), float(st["y_max_mm"]), k))
        else:
            r1, r2 = float(st["r_min_mm"]), float(st["r_max_mm"])
            rr = np.sqrt(r1 * r1 + rng.random(k) * (r2 * r2 - r1 * r1))
            ph = 2.0 * math.pi * rng.random(k)
            acc["x0"].append(float(st["xpos_mm"]) + rr * np.cos(ph))
            acc["y0"].append(float(st["ypos_mm"]) + rr * np.sin(ph))
        emin, emax = float(st["min_e_gev"]), float(st["max_e_gev"])
        e_draw = emin * np.exp(rng.random(k) * math.log(emax / emin))
        if int(st["e_band"]) in (0, 1):
            e_draw = np.minimum(e_draw, emax * (1.0 - 1.0e-9))
        acc["e0"].append(e_draw)
        acc["q0"].append(np.where(rng.random(k) < 0.5, -1.0, 1.0))
        if str(st["ang_mode"]) == "box":
            tx = float(st["tx0_rad"]) + rng.uniform(-float(st["half_tx_rad"]), float(st["half_tx_rad"]), k)
            ty = float(st["ty0_rad"]) + rng.uniform(-float(st["half_ty_rad"]), float(st["half_ty_rad"]), k)
            ux, uy = np.sin(tx), np.sin(ty)
            uz = np.sqrt(np.maximum(1.0 - ux * ux - uy * uy, 1.0e-12))
            acc["sx0"].append(ux / uz)
            acc["sy0"].append(uy / uz)
        else:
            tth = np.tan(np.minimum(np.abs(rng.normal(0.0, float(st["sigma_theta_rad"]), k)), 0.45))
            pd = 2.0 * math.pi * rng.random(k)
            acc["sx0"].append(tth * np.cos(pd))
            acc["sy0"].append(tth * np.sin(pd))
    out = {k: np.concatenate(v) for k, v in acc.items()}
    out["log_q_slope"] = log_q_slope_s230(strata, out["x0"], out["y0"], out["sx0"], out["sy0"], out["e0"])
    return out


FluxFn = Callable[[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def make_flux_fn(args: argparse.Namespace, s227_calib: Mapping[str, Any]) -> tuple[FluxFn, dict[str, Any]]:
    """WP2 `eval_s230_flux3d` (dN/(dx dy dsx dsy dE) per charge per fb^-1, z=-3200 plane); fail-closed."""
    p = Path(args.flux3d_npz)
    if p.is_file():
        from s230_p0_forensics_and_flux3d import eval_s230_flux3d

        with np.load(p, allow_pickle=False) as z:
            fd = {k: np.asarray(z[k]) for k in z.files}

        def _fn(era: str, x: np.ndarray, y: np.ndarray, sx: np.ndarray, sy: np.ndarray, e: np.ndarray, q: np.ndarray) -> np.ndarray:
            v = np.asarray(eval_s230_flux3d(era, x, y, sx, sy, e, q, fd, lumi_fb=1.0), dtype=np.float64)
            return np.where(np.isfinite(v) & (v > 0.0), v, 0.0)

        return _fn, {"source": "wp2_eval_s230_flux3d", "path": str(p), "schema_version": _safe_float(fd.get("schema_version", np.nan))}
    if str(args.flux_fallback) == "s227":
        from s228_p1_epsreco_and_vr_closure import _eval_calibrated_era_flux

        def _fb(era: str, x: np.ndarray, y: np.ndarray, sx: np.ndarray, sy: np.ndarray, e: np.ndarray, q: np.ndarray) -> np.ndarray:
            v = np.asarray(_eval_calibrated_era_flux("2025_2026" if era == "2025" else era, x, y, sx, sy, e, q, s227_calib, lumi_fb=1.0), dtype=np.float64)
            return np.where(np.isfinite(v) & (v > 0.0), v, 0.0)

        return _fb, {"source": "s227_calibrated_shape_FALLBACK", "path": ""}
    raise FileNotFoundError(f"Missing WP2 flux calibration {p}; run WP2 --stage p1a_flux first (or --flux-fallback s227)")


def ray_weights(flux_fn: FluxFn, era: str, smp: Mapping[str, np.ndarray]) -> np.ndarray:
    phi = flux_fn(era, smp["x0"], smp["y0"], smp["sx0"], smp["sy0"], smp["e0"], smp["q0"])
    lq = smp["log_q_slope"]
    ok = np.isfinite(lq) & (phi > 0.0)
    w = np.where(ok, np.exp(np.log(np.maximum(phi, 1.0e-300)) - np.where(ok, lq, 0.0)), 0.0)
    return np.where(np.isfinite(w), w, 0.0) / float(max(len(lq), 1))


# ---------------------------------------------------------------------------
# 8. Blind VR1 / VR2 closure (WP2 3D flux, exact ext260 vs vanilla v2 truncation)
# ---------------------------------------------------------------------------
def evaluate_s230_vr_closure(staged: Mapping[str, np.ndarray], meta: Mapping[str, Any], strata: Sequence[Mapping[str, Any]],
                             fms: Mapping[str, FieldGrid], eps: Mapping[str, Any], kernel: Mapping[str, Any], flux_fn: FluxFn,
                             s227_atlas: Mapping[str, Any], p01_info: Mapping[str, Any], s229_vr: Mapping[str, Any],
                             out_dir: Path, *, m2_vr: int, k_rb: int, device: str) -> dict[str, Any]:
    from s227_mfmc_geom_muon import VETOGM_LIVE_LUMI_FB
    from s227_unified_bkg_engine import RUN22_24_GEOM_LUMI_FB, RUN3_GEOM_LUMI_FB
    from s228_p1_epsreco_and_vr_closure import (EPS4_R_EDGES, RUN25_26_FASERNU_FB, S227_VR1_REF, S227_VR2_REF,
                                                VR1_2224_EDGES, baker_cousins_pull)
    from s229_p2_flux_mfis_and_p3_r105 import _fit_fourier_cos2phi

    vs = [dict(s) for s in strata]
    for s in vs:
        if s.get("ang_mode") == "iso_gauss":
            s["r_max_mm"] = max(float(s["r_max_mm"]), 380.0)
            s["sigma_theta_rad"] = max(float(s["sigma_theta_rad"]), 0.085)
    sv_fn, sv_cn = sample_rays_s230(vs, m2_vr, 2301501), sample_rays_s230(vs, m2_vr, 2301502)
    w22, w24 = ray_weights(flux_fn, "2022_2023", sv_fn), ray_weights(flux_fn, "2024_noCaloNu", sv_fn)
    w25, w25o = ray_weights(flux_fn, "2025_2026", sv_fn), ray_weights(flux_fn, "2025", sv_fn)
    wcn = ray_weights(flux_fn, "2024_CaloNu", sv_cn)
    wf_r3 = RUN3_GEOM_LUMI_FB["2022_2023"] * w22 + RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"] * w24 + RUN25_26_FASERNU_FB * w25
    wc_r3 = RUN3_GEOM_LUMI_FB["2024_CaloNu"] * wcn
    w_gm = w25o * VETOGM_LIVE_LUMI_FB
    vrs = {r["vr_id"]: r for r in s227_atlas.get("vr_summary", {}).get("results", []) if isinstance(r, Mapping)}
    d1 = vrs.get("VR1_Halbach_Annulus", {}).get("details", {})
    d2 = vrs.get("VR2_VetoGm_BlindFold", {}).get("details", {})
    obs_out = np.asarray(d1.get("outer_obs_bins", S227_VR1_REF["outer_obs"]), dtype=np.float64)
    w2_out = np.asarray(d1.get("outer_obs_w2_bins", S227_VR1_REF["outer_w2"]), dtype=np.float64)
    obs_gm = np.asarray(d1.get("vetogm_ann_obs_bins", S227_VR1_REF["gm_obs"]), dtype=np.float64)
    obs_v2 = np.asarray(d2.get("obs_bins", S227_VR2_REF["obs"]), dtype=np.float64)
    p01 = float(np.clip(_safe_float(p01_info.get("p01_gm"), 1.55e-4), 0.0, 0.05))
    p01_sig = 0.5 * max(_safe_float(p01_info.get("p01_hi"), p01) - _safe_float(p01_info.get("p01_lo"), p01), 0.3 * p01)
    hrm = np.asarray(staged["data2224_vr1_rmax"], dtype=np.float64) if "data2224_vr1_rmax" in staged else None
    hrp = np.asarray(staged["data2224_vr1_rphi"], dtype=np.float64) if "data2224_vr1_rphi" in staged else None
    rc22 = 0.5 * (VR1_2224_EDGES[:-1] + VR1_2224_EDGES[1:])
    tsc7 = np.asarray(eps["eps_cuts_r_1d"], dtype=np.float64)[np.clip(np.searchsorted(EPS4_R_EDGES, rc22, side="right") - 1, 0, 13)]
    phc = np.linspace(-math.pi, math.pi, 37)
    phc = 0.5 * (phc[:-1] + phc[1:])
    res: dict[str, Any] = {}
    for mtag, fm in fms.items():
        rf = raytrace_s230(sv_fn["x0"], sv_fn["y0"], sv_fn["sx0"], sv_fn["sy0"], sv_fn["e0"], sv_fn["q0"], fm, eps, kernel,
                           k_rb=k_rb, is_calonu=False, seed_base=2302501, use_4st=False, device=device)
        rcn = raytrace_s230(sv_cn["x0"], sv_cn["y0"], sv_cn["sx0"], sv_cn["sy0"], sv_cn["e0"], sv_cn["q0"], fm, eps, kernel,
                            k_rb=k_rb, is_calonu=True, seed_base=2302502, use_4st=False, device=device)
        sm = lambda w, a: (w[:, None] * a).sum(axis=0)
        sv2 = lambda w, a: ((w[:, None] * a) ** 2).sum(axis=0)
        p_out = sm(wf_r3, rf["g_vr1_out5"]) + sm(wc_r3, rcn["g_vr1_out5"])
        v_out = sv2(wf_r3, rf["g_vr1_out5"]) + sv2(wc_r3, rcn["g_vr1_out5"])
        p_gm, v_gm = sm(w_gm, rf["g_vr1_gm4"]), sv2(w_gm, rf["g_vr1_gm4"])
        pv2r, vv2r, pv2l = sm(w_gm, rf["g_vr2_ex3"]), sv2(w_gm, rf["g_vr2_ex3"]), sm(w_gm, rf["g_vr2_lowE3"])
        p_v2 = np.array([pv2r[0] * (1.0 - p01), pv2r[1] * (1.0 - p01), pv2r[2] + p01 * (pv2r[0] + pv2r[1])])
        v_v2 = np.array([vv2r[0], vv2r[1], vv2r[2] + (p01_sig * (pv2r[0] + pv2r[1])) ** 2])
        p_v2l = np.array([pv2l[0] * (1.0 - p01), pv2l[1] * (1.0 - p01), pv2l[2] + p01 * (pv2l[0] + pv2l[1])])
        o1, w1 = np.concatenate([obs_out, obs_gm]), np.concatenate([w2_out, 2.0 * obs_gm])
        pr1, vr1 = np.concatenate([p_out, p_gm]), np.concatenate([v_out, v_gm])
        dev1, pl1, pv1 = baker_cousins_pull(o1, pr1, vr1 + (0.12 * pr1) ** 2, w1, 67.0)
        dev2, pl2, pvv2 = baker_cousins_pull(obs_v2, p_v2, v_v2 + (0.10 * p_v2) ** 2, 2.0 * obs_v2, 2.0)
        by_era: dict[str, Any] = {}
        c2_d_n = c2_d_s = c2_p_n = c2_p_s = 0.0
        for ei, el, we, rbe in ((0, "2022_2023", w22 * RUN22_24_GEOM_LUMI_FB["2022_2023"], rf),
                                (1, "2024_noCaloNu", w24 * RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"], rf),
                                (2, "2024_CaloNu", wcn * RUN22_24_GEOM_LUMI_FB["2024_CaloNu"], rcn)):
            plt7, vlt7 = sm(we, rbe["g_vr1_2224_7"]), sv2(we, rbe["g_vr1_2224_7"])
            pc2 = float(np.sum(we * rbe["g_vr_c2_100_150"]))
            c2_p_n, c2_p_s = c2_p_n + float(np.sum(plt7[:4])), c2_p_s + pc2
            if hrm is None:
                continue
            for si, sl, sc7 in ((0, "lt1", np.ones(7)), (1, "tight", tsc7)):
                o7 = np.array([float(np.sum(hrm[ei, si, 0, int(VR1_2224_EDGES[b]):int(VR1_2224_EDGES[b + 1])])) for b in range(7)])
                p7 = plt7 * sc7
                _, pl7, _ = baker_cousins_pull(o7, p7, vlt7 * sc7 ** 2 + (0.12 * p7) ** 2, o7, 1.0)
                by_era[f"{el}__{sl}"] = {"obs": o7.tolist(), "pred": p7.tolist(), "pulls": pl7.tolist(),
                                         "ratio_100_150": float(np.sum(p7[:4]) / max(np.sum(o7[:4]), 1.0)),
                                         "ratio_all": float(np.sum(p7) / max(np.sum(o7), 1.0))}
            if hrp is not None:
                cnt = np.sum(hrp[ei, 0, 0, 0:10, :], axis=0)
                c2_d_n, c2_d_s = c2_d_n + float(np.sum(cnt)), c2_d_s + float(np.sum(cnt * np.cos(2.0 * phc)))
        c2_data = c2_d_s / c2_d_n if c2_d_n > 0.0 else float("nan")
        c2_pred = c2_p_s / c2_p_n if c2_p_n > 0.0 else float("nan")
        z_c2 = (c2_data - c2_pred) / math.sqrt(0.5 / max(c2_d_n, 1.0)) if math.isfinite(c2_data) and math.isfinite(c2_pred) else float("nan")
        four = _fit_fourier_cos2phi(phc, np.sum(hrp[:, 0, 0, 0:10, :], axis=(0, 1))) if hrp is not None else {}
        res[mtag] = {
            "vr1_sub_a": {"obs": obs_out.tolist(), "pred": p_out.tolist(), "ratio": float(np.sum(p_out) / max(np.sum(obs_out), 1.0))},
            "vr1_sub_b": {"obs": obs_gm.tolist(), "pred": p_gm.tolist(), "ratio": float(np.sum(p_gm) / max(np.sum(obs_gm), 1.0))},
            "vr1_combined": {"deviance": dev1, "p_value": pv1, "med_abs_pull": float(np.median(np.abs(pl1)))},
            "vr2": {"labels": list(S227_VR2_REF["labels"]), "obs": obs_v2.tolist(), "pred": p_v2.tolist(),
                    "ratio": float(np.sum(p_v2) / max(np.sum(obs_v2), 1.0)), "deviance": dev2, "p_value": pvv2,
                    "pred_lowE_40_100_sum": float(np.sum(p_v2l)), "pred_lowE_frac": float(np.sum(p_v2l) / max(np.sum(p_v2), 1.0e-12))},
            "vr1_2224_by_era": by_era,
            "cos2phi_100_150": {"mean_c2_data": c2_data, "mean_c2_pred": c2_pred, "z_data_vs_pred": z_c2,
                                "n_data": c2_d_n, "data_fourier": four},
        }
    ext = res["ext260"]
    ratios = {"VR1_SubB_VetoGm": ext["vr1_sub_b"]["ratio"], "VR2_VetoGm": ext["vr2"]["ratio"]}
    for el in ("2022_2023", "2024_noCaloNu", "2024_CaloNu"):
        rec = ext["vr1_2224_by_era"].get(f"{el}__lt1")
        if rec:
            ratios[f"VR1_2224_{el}_100_150"] = rec["ratio_100_150"]
    max_err = max((abs(v - 1.0) for v in ratios.values() if math.isfinite(v)), default=float("nan"))
    s229_r = s229_vr.get("vr_closure", {}).get("g2_ratios", {}) if isinstance(s229_vr, Mapping) else {}
    rows: list[list[Any]] = []
    for reg, key in (("VR1_SubA_outer", "vr1_sub_a"), ("VR1_SubB_VetoGm", "vr1_sub_b"), ("VR2_VetoGm", "vr2")):
        a, b = res["ext260"][key], res["v2"][key]
        for i, o in enumerate(a["obs"]):
            rows.append([reg, "lt1", str(i), _fmt(o), _fmt(a["pred"][i]), _fmt(b["pred"][i]),
                         _fmt(a["pred"][i] / max(o, 1e-12)), _fmt(b["pred"][i] / max(o, 1e-12)), _fmt(s229_r.get(reg))])
    for k, rec in ext["vr1_2224_by_era"].items():
        rb2 = res["v2"]["vr1_2224_by_era"].get(k, rec)
        for b in range(7):
            o = rec["obs"][b]
            rows.append([f"VR1_2224_{k}", "bin", f"[{VR1_2224_EDGES[b]:.0f},{VR1_2224_EDGES[b + 1]:.0f})", _fmt(o), _fmt(rec["pred"][b]),
                         _fmt(rb2["pred"][b]), _fmt(rec["pred"][b] / max(o, 1e-12)), _fmt(rb2["pred"][b] / max(o, 1e-12)), "nan"])
    c2e, c2v = ext["cos2phi_100_150"], res["v2"]["cos2phi_100_150"]
    rows.append(["VR1_2224_cos2phi_100_150", "mean_c2", "all", _fmt(c2e["mean_c2_data"]), _fmt(c2e["mean_c2_pred"]),
                 _fmt(c2v["mean_c2_pred"]), _fmt(c2e["z_data_vs_pred"]), _fmt(c2v["z_data_vs_pred"]), "nan"])
    _write_tsv(out_dir / "vr_closure.tsv", ["region", "selection", "bin", "obs", "pred_ext260", "pred_v2",
                                            "ratio_or_z_ext260", "ratio_or_z_v2", "s229_ratio"], rows)
    return {"by_field": res, "g3_ratios": ratios, "g3_max_abs_err": max_err,
            "g3_pass_0p75_1p25": bool(math.isfinite(max_err) and max_err <= 0.25), "s229_baseline_ratios": s229_r,
            "p01_gm_info": dict(p01_info), "m2_vr": m2_vr}


# ---------------------------------------------------------------------------
# 9. 2-fold cross-fitted RB-CV MFIS on the 360k 3D-yoke pilot + cell LUT + ray list export
# ---------------------------------------------------------------------------
def _lf_gate(G: np.ndarray, wid: str, sec: str, g_rej: float) -> np.ndarray:
    s = SECTORS.index(sec)
    simple = {"R95": 0, "R100": 1, "R105": 2, "SH95_105": 3, "SH100_105": 4, "WP2_circle": 5}
    if wid in simple:
        return G[:, s, simple[wid]]
    if wid == "R105_vert":
        return G[:, s, 1] + (G[:, 2, 4] if s in (0, 2) else 0.0)
    if wid == "R105_guard":
        return G[:, s, 0] + g_rej * G[:, s, 3]
    raise KeyError(wid)


def _pilot_hf_mask(sub: Mapping[str, np.ndarray], wid: str, trk: str, sec: str, guard_spec: Mapping[str, Any]) -> np.ndarray:
    from s229_p2_flux_mfis_and_p3_r105 import _eval_s229_pilot_wp_mask

    base = {"coord": "circle", "r_min": 0.0, "r_ift": 95.0, "r_vn": 120.0, "theta": 25.0, "pz_min": 100.0, "q_vn": 30.0, "guard": False}
    W = lambda **kw: _eval_s229_pilot_wp_mask(sub, {**base, **kw}, tracking=trk, guard_spec=guard_spec)
    phi = np.asarray(sub["phi_4st" if trk == "4ST-KF" else "phi_rad"], dtype=np.float64)
    fin = np.isfinite(phi)
    c2 = np.cos(2.0 * np.where(fin, phi, 0.0))
    sh, sv = fin & (c2 > 0.5), fin & (c2 < -0.5)
    spec = {"R95": {"r_max": 95.0}, "R100": {"r_max": 100.0}, "R105": {"r_max": 105.0},
            "SH95_105": {"r_min": 95.0, "r_max": 105.0}, "SH100_105": {"r_min": 100.0, "r_max": 105.0},
            "WP2_circle": {"r_max": 210.0, "r_vn": 110.0, "theta": 45.0}, "R105_guard": {"r_max": 105.0, "guard": True}}
    if wid == "R105_vert":
        m = W(r_max=100.0) | (W(r_min=100.0, r_max=105.0) & sv)
    else:
        m = W(**spec[wid])
    return m & (sh if sec == "horiz" else (sv if sec == "vert" else np.ones_like(m, dtype=bool)))


def _pilot_rays(pa: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    vx, vy, vz, sx, sy, e0 = (np.asarray(pa[c], dtype=np.float64) for c in
                              ("truth_vx_mm", "truth_vy_mm", "truth_vz_mm", "truth_sx", "truth_sy", "truth_e_gev"))
    dzb = Z_GEN_MM - np.where(np.isfinite(vz), vz, Z_GEN_MM)
    return {"x0": vx + sx * dzb, "y0": vy + sy * dzb, "sx0": sx, "sy0": sy, "e0": e0,
            "q0": np.where(np.asarray(pa["truth_pdg"], dtype=np.int64) == 13, -1.0, 1.0),
            "log_q_slope": np.asarray(pa["log_q_mfis_slope"], dtype=np.float64)}


def run_s230_rbcv_mfis(staged: Mapping[str, np.ndarray], meta: Mapping[str, Any], strata: Sequence[Mapping[str, Any]],
                       fms: Mapping[str, FieldGrid], eps: Mapping[str, Any], kernel: Mapping[str, Any],
                       guard_spec: Mapping[str, Any], flux_fn: FluxFn, out_dir: Path, lut_path: Path, rays_path: Path, *,
                       m2: int, k_rb: int, device: str) -> dict[str, Any]:
    from s227_mfmc_geom_muon import _assign_analysis_bin_30, crossfit_mfmc_estimate, mc_gamma_poisson_ul
    from s227_unified_bkg_engine import RUN22_24_GEOM_LUMI_FB as L24, RUN3_GEOM_LUMI_FB as LR3
    from s228_p1_epsreco_and_vr_closure import (LUT_ERA_LABELS, LUT_PHI_EDGES, LUT_PZ_EDGES, LUT_RMAX_EDGES, LUT_TH_EDGES,
                                                RUN22_24_TOTAL_FB, RUN25_26_FASERNU_FB, RUN3_TOTAL_FB)
    from s229_p2_flux_mfis_and_p3_r105 import compute_psis_khat

    smp = {"fn": sample_rays_s230(strata, m2, 2301001), "cn": sample_rays_s230(strata, m2, 2301002)}
    rb: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}
    for gk, is_cn in (("fn", False), ("cn", True)):
        s = smp[gk]
        for mtag, fm in fms.items():
            for trk in ("3ST", "4ST-KF"):
                rb[(gk, mtag, trk)] = raytrace_s230(s["x0"], s["y0"], s["sx0"], s["sy0"], s["e0"], s["q0"], fm, eps, kernel, k_rb=k_rb,
                                                    is_calonu=is_cn, seed_base=2302001 + (1 if is_cn else 0), use_4st=(trk == "4ST-KF"), device=device,
                                                    rep=("compact" if mtag == "ext260" else "none"))
    w22, w24 = ray_weights(flux_fn, "2022_2023", smp["fn"]), ray_weights(flux_fn, "2024_noCaloNu", smp["fn"])
    w25, wcn = ray_weights(flux_fn, "2025_2026", smp["fn"]), ray_weights(flux_fn, "2024_CaloNu", smp["cn"])
    wper = {"2022_24": {"fn": L24["2022_2023"] * w22 + L24["2024_noCaloNu"] * w24, "cn": L24["2024_CaloNu"] * wcn},
            "Run3": {"fn": LR3["2022_2023"] * w22 + L24["2024_noCaloNu"] * w24 + RUN25_26_FASERNU_FB * w25, "cn": LR3["2024_CaloNu"] * wcn}}
    ltot = {"2022_24": RUN22_24_TOTAL_FB, "Run3": RUN3_TOTAL_FB}

    pa = _prefixed(staged, "pilot__")
    has_pilot = bool(meta.get("has_mfis_pilot")) and len(pa.get("log_q_mfis_slope", ())) > 0
    diag: dict[str, Any] = {"has_mfis_pilot": has_pilot, "n_canary_in_staged": 0, "n_bad_weights": 0}
    pg_all: dict[str, dict[str, Any]] = {}
    if has_pilot:
        diag["n_canary_in_staged"] = int(np.count_nonzero(np.asarray(pa.get("is_canary", np.zeros(1)), dtype=np.int64) != 0))
        if diag["n_canary_in_staged"] != 0:
            raise RuntimeError("FAIL-CLOSED: canary rows present in staged s230_pilot (is_canary != 0)!")
        is_cnp = np.asarray(pa["is_calonu_geom"], dtype=np.int64) != 0
        for gk, mg in (("fn", ~is_cnp), ("cn", is_cnp)):
            idx = np.flatnonzero(mg)
            if idx.size < 20:
                continue
            sub = {k: np.asarray(v)[idx] for k, v in pa.items()}
            pr = _pilot_rays(sub)
            ws: dict[str, np.ndarray] = {}
            for era in ("2022_2023", "2024_noCaloNu", "2025_2026", "2024_CaloNu"):
                ph = flux_fn(era, pr["x0"], pr["y0"], pr["sx0"], pr["sy0"], pr["e0"], pr["q0"])
                bad = (~np.isfinite(pr["log_q_slope"])) | (ph <= 0.0)
                we = np.where(~bad, np.exp(np.log(np.maximum(ph, 1.0e-300)) - np.where(~bad, pr["log_q_slope"], 0.0)), 0.0)
                ws[era] = np.where(np.isfinite(we), we, 0.0)
                diag["n_bad_weights"] += int(np.count_nonzero(bad))
            if gk == "fn":
                wpp = {"2022_24": L24["2022_2023"] * ws["2022_2023"] + L24["2024_noCaloNu"] * ws["2024_noCaloNu"],
                       "Run3": LR3["2022_2023"] * ws["2022_2023"] + L24["2024_noCaloNu"] * ws["2024_noCaloNu"] + RUN25_26_FASERNU_FB * ws["2025_2026"]}
            else:
                wpp = {"2022_24": L24["2024_CaloNu"] * ws["2024_CaloNu"], "Run3": LR3["2024_CaloNu"] * ws["2024_CaloNu"]}
            rbp = {trk: raytrace_s230(pr["x0"], pr["y0"], pr["sx0"], pr["sy0"], pr["e0"], pr["q0"], fms["ext260"], eps, kernel, k_rb=k_rb,
                                      is_calonu=(gk == "cn"), seed_base=2303001 + (10 if gk == "cn" else 0), use_4st=(trk == "4ST-KF"), device=device)
                   for trk in ("3ST", "4ST-KF")}
            pg_all[gk] = {"sub": sub, "n": int(idx.size), "e_true": pr["e0"], "w": wpp, "rb": rbp, "idx": idx,
                          "fold_a": (np.asarray(sub["event_id"], dtype=np.int64) & 1) == 0}

    rows: list[list[Any]] = []
    wpr: dict[str, dict[str, Any]] = {}
    tails: dict[str, np.ndarray] = {}
    rbs = {(t, g): 1.0 for t in ("3ST", "4ST-KF") for g in ("fn", "cn")}
    rbs_src = {f"{t}__{g}": False for t in ("3ST", "4ST-KF") for g in ("fn", "cn")}
    for wid in MFIS_WPS:
        for trk in ("3ST", "4ST-KF"):
            if trk == "4ST-KF" and wid == "WP2_circle":
                continue
            gs = guard_spec.get(trk, guard_spec) if isinstance(guard_spec.get(trk), Mapping) else guard_spec
            g_rej = 1.0
            if wid == "R105_guard":
                rej = _safe_float(gs.get("vn_miss_rejection_shell"), _safe_float(gs.get("c4_bkg_rejection_shell"), 0.65))
                g_rej = float(np.clip(1.0 - rej, 0.02, 1.0))
            for blbl, elo, ehi in MFIS_BANDS:
                if trk == "4ST-KF" and blbl not in ("all", "Band_L"):
                    continue
                for sec in SECTORS:
                    if sec != "all" and blbl != "all":
                        continue
                    for plbl in ("2022_24", "Run3"):
                        if blbl != "all" and plbl != "Run3":
                            continue
                        y2: dict[tuple[str, str], float] = {}
                        v2: dict[tuple[str, str], float] = {}
                        for mtag in fms:
                            for gk in ("fn", "cn"):
                                eb = (smp[gk]["e0"] >= elo) & (smp[gk]["e0"] < ehi)
                                wv = wper[plbl][gk] * np.where(eb, _lf_gate(rb[(gk, mtag, trk)]["G"], wid, sec, g_rej), 0.0)
                                y2[(mtag, gk)], v2[(mtag, gk)] = float(np.sum(wv)), float(np.sum(wv * wv))
                        y_ext = y2[("ext260", "fn")] + y2[("ext260", "cn")]
                        y_v2 = y2[("v2", "fn")] + y2[("v2", "cn")]
                        r_v2 = (y_v2 / y_ext) if y_ext > 1.0e-12 else 1.0
                        mu_t = var_t = var_n = 0.0
                        rhos: list[float] = []
                        wl: list[np.ndarray] = []
                        supp: list[np.ndarray] = []
                        npass = ngen = 0
                        mode = "rb_f2_gpu_only"
                        for gk in ("fn", "cn"):
                            y2g, v2g = y2[("ext260", gk)], v2[("ext260", gk)]
                            if gk not in pg_all:
                                mu_t, var_t, var_n, ngen = mu_t + y2g, var_t + v2g, var_n + v2g, ngen + m2
                                continue
                            mode = "rbcv_mfis_2fold"
                            pg = pg_all[gk]
                            m_eb = (pg["e_true"] >= elo) & (pg["e_true"] < ehi)
                            mh = m_eb & _pilot_hf_mask(pg["sub"], wid, trk, sec, guard_spec)
                            # IDENTICAL g_rej / gate transform on paired lf_g as on y2g (unbiased CV, Stage 229 lesson)
                            lf = np.where(m_eb, _lf_gate(pg["rb"][trk]["G"], wid, sec, g_rej), 0.0)
                            wev = pg["w"][plbl]
                            r = crossfit_mfmc_estimate(mh.astype(np.float64) * wev, lf * wev, y2g, v2g, fold_mask_a=pg["fold_a"])
                            mg = max(0.0, float(r["mu_mfmc"]))
                            mu_t, var_t, var_n = mu_t + mg, var_t + max(0.0, float(r["var_mfmc"])), var_n + max(0.0, float(r["var_hf"]))
                            rhos.append(float(r["rho12_cv"]))
                            npass, ngen = npass + int(np.count_nonzero(mh)), ngen + pg["n"]
                            wu = wev / float(pg["n"])
                            if np.any(mh):
                                wl.append(wu[mh])
                            sp = m_eb & (lf > 0.0) & (wu > 0.0)
                            supp.append(wu[sp] if np.any(sp) else wu[m_eb & (wu > 0.0)])
                            if wid == "R105" and blbl == "all" and sec == "all" and plbl == "Run3" and y2g > 0.0 and mg > 0.0:
                                rbs[(trk, gk)], rbs_src[f"{trk}__{gk}"] = float(np.clip(mg / y2g, 0.25, 4.0)), True
                        if mode == "rbcv_mfis_2fold" and wl:
                            wc = np.concatenate(wl)
                            sw, sw2 = float(np.sum(wc)), float(np.sum(wc * wc))
                            neff, wtyp, psis, w_store = (sw * sw / sw2) if sw2 > 0.0 else 0.0, float(np.median(wc)), compute_psis_khat(wc), wc
                        elif mode == "rbcv_mfis_2fold":
                            # k = 0: pilot-only support weights for the UL90 floor (NEVER GPU surrogate weights!)
                            pc = np.concatenate([a for a in supp if a.size > 0]) if any(a.size > 0 for a in supp) else np.zeros(0)
                            neff, wtyp, psis, w_store = 0.0, (float(np.median(pc)) if pc.size else 0.0), compute_psis_khat(np.zeros(0)), pc
                        else:
                            pos = np.concatenate([wper[plbl]["fn"] * np.where((smp["fn"]["e0"] >= elo) & (smp["fn"]["e0"] < ehi), _lf_gate(rb[("fn", "ext260", trk)]["G"], wid, sec, g_rej), 0.0),
                                                  wper[plbl]["cn"] * np.where((smp["cn"]["e0"] >= elo) & (smp["cn"]["e0"] < ehi), _lf_gate(rb[("cn", "ext260", trk)]["G"], wid, sec, g_rej), 0.0)])
                            pos = pos[pos > 0.0]
                            sw, sw2 = float(np.sum(pos)), float(np.sum(pos * pos))
                            neff, wtyp, psis, w_store = (sw * sw / sw2) if sw2 > 0.0 else 0.0, (float(np.median(pos)) if pos.size else 0.0), compute_psis_khat(pos), pos
                        m1 = (var_n / var_t) if (var_t > 1.0e-30 and var_n > 0.0) else 1.0
                        rho = float(np.mean(rhos)) if rhos else 0.0
                        ul90 = mc_gamma_poisson_ul(mu_t, var_t, cl=0.90, w_typ=wtyp)
                        b_v2 = mu_t * r_v2
                        key = f"{wid}__{trk}__{blbl}__{sec}__{plbl}"
                        if blbl == "all" and sec == "all" and plbl == "Run3" and trk == "3ST" and w_store.size > 0:
                            tails[wid] = w_store[:50_000].copy()
                        wpr[key] = {"wp_id": wid, "tracking": trk, "band": blbl, "sector": sec, "period": plbl, "mode": mode,
                                    "lumi_fb": ltot[plbl], "n_gen": ngen, "n_pass_raw": npass, "b_geom": mu_t,
                                    "sigma_mc": math.sqrt(max(var_t, 0.0)), "ul90": ul90, "b_geom_v2_trunc": b_v2,
                                    "v2_over_ext260": r_v2, "delta_trunc_v2_minus_ext260": b_v2 - mu_t,
                                    "lf_ext260": y_ext, "lf_v2": y_v2, "kish_neff": neff, "psis_khat": psis["khat"],
                                    "psis_m_tail": psis["m_tail"], "rho12_cv": rho, "m1_var_reduction": m1, "w_typ_used": wtyp, "g_rej": g_rej}
                        rows.append([wid, trk, blbl, sec, plbl, mode, f"{ltot[plbl]:.3f}", str(ngen), str(npass), f"{mu_t:.6e}",
                                     f"{math.sqrt(max(var_t, 0.0)):.6e}", f"{ul90:.6e}", f"{b_v2:.6e}", f"{r_v2:.5f}",
                                     f"{b_v2 - mu_t:.6e}", f"{neff:.2f}", _fmt(psis["khat"], 4), f"{rho:.4f}", f"{m1:.4f}"])
    _write_tsv(out_dir / "mfis_summary.tsv",
               ["wp_id", "tracking", "band", "sector", "period", "mode", "lumi_fb", "n_gen", "n_pass_raw", "B_geom_ext260",
                "sigma_mc", "UL90", "B_geom_v2_trunc", "v2_over_ext260", "delta_trunc_v2_minus_ext260", "kish_Neff",
                "psis_khat", "rho12_cv", "M1_var_reduction"], rows)

    for gk in ("fn", "cn"):
        if (not rbs_src[f"4ST-KF__{gk}"]) and rbs_src[f"3ST__{gk}"]:
            rbs[("4ST-KF", gk)] = rbs[("3ST", gk)]
    # Cell LUT (15 r_max x 4 pz x 5 theta x 8 phi_at_rmax x 2 q[mup,mum] x 4 eras) + bin30, s228_p2-compatible axis order
    lut: dict[str, np.ndarray] = {}
    era_w = (("fn", w22 * LR3["2022_2023"]), ("fn", w24 * L24["2024_noCaloNu"]), ("cn", wcn * LR3["2024_CaloNu"]), ("fn", w25 * RUN25_26_FASERNU_FB))
    for tagk, mtag, trk in (("", "ext260", "3ST"), ("_v2", "v2", "3ST"), ("_4st", "ext260", "4ST-KF")):
        cy, cv = np.zeros((15, 4, 5, 8, 2, 4)), np.zeros((15, 4, 5, 8, 2, 4))
        by30, bv30 = np.zeros((15, 4, 5, 2, 4, 30)), np.zeros((15, 4, 5, 2, 4, 30))
        for ei, (gk, we) in enumerate(era_w):
            o = rb[(gk, mtag, trk)]
            rm, pz, th, ri, rv = o["r_max_k0"], o["pz0_k0"], o["theta_k0"], o["r_ift_k0"], o["r_vn_k0"]
            wt = we * rbs[(trk, gk)] * o["p_tht_k0"]
            ok = (wt > 0.0) & np.isfinite(rm) & (pz >= 100.0) & (rm < 210.0) & (th < 45.0) & (ri < 95.0) & (rv < 120.0)
            if not np.any(ok):
                continue
            ir = np.clip(np.searchsorted(LUT_RMAX_EDGES, rm[ok], side="right") - 1, 0, 14)
            ip = np.clip(np.searchsorted(LUT_PZ_EDGES, pz[ok], side="right") - 1, 0, 3)
            it = np.clip(np.searchsorted(LUT_TH_EDGES, th[ok], side="right") - 1, 0, 4)
            iph = np.clip(np.searchsorted(LUT_PHI_EDGES, np.arctan2(o["y_max_k0"][ok], o["x_max_k0"][ok]), side="right") - 1, 0, 7)
            iq = np.where(o["q_reco_k0"][ok] > 0.0, 0, 1)
            wv = wt[ok]
            np.add.at(cy, (ir, ip, it, iph, iq, ei), wv)
            np.add.at(cv, (ir, ip, it, iph, iq, ei), wv * wv)
            b30 = _assign_analysis_bin_30(pz[ok], o["q_reco_k0"][ok], th[ok], r_vn_mm=rv[ok])
            np.add.at(by30, (ir, ip, it, iq, ei, b30), wv)
            np.add.at(bv30, (ir, ip, it, iq, ei, b30), wv * wv)
        lut[f"bgeom_yield{tagk}"], lut[f"bgeom_var_mc{tagk}"] = cy, cv
        lut[f"bgeom_bin30_yield{tagk}"], lut[f"bgeom_bin30_var_mc{tagk}"] = by30, bv30
    wfl = float(np.median(w24[w24 > 0.0])) * 100.0 if np.any(w24 > 0.0) else 1.0e-4
    lut_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(lut_path, rmax_edges_mm=LUT_RMAX_EDGES, pz_edges_gev=LUT_PZ_EDGES, theta_edges_mrad=LUT_TH_EDGES,
                        phi_edges_rad=LUT_PHI_EDGES, phi_definition=np.array("atan2(y_at_rmax, x_at_rmax)"),
                        charge_labels=np.array(["mup", "mum"]), era_labels=np.array(LUT_ERA_LABELS),
                        bgeom_w_eff=np.where(lut["bgeom_yield"] > 0.0, lut["bgeom_var_mc"] / np.maximum(lut["bgeom_yield"], 1.0e-300), wfl),
                        rb_scale_json=np.array(json.dumps({f"{t}__{g}": v for (t, g), v in rbs.items()}, sort_keys=True, allow_nan=False)),
                        strata_hash=np.array(EXPECTED_STRATA_HASH),
                        wp_summary_json=np.array(json.dumps(_sanitize(wpr), sort_keys=True, allow_nan=False)), **lut)

    # Per-replica (ALL K_RB replicas, weight / K_RB) B_geom rows + ray ids (exact RB variance grouping) for p2_dynr
    rays: dict[str, np.ndarray] = {}
    inv_k = 1.0 / float(max(1, int(k_rb)))
    for tk, trk in (("3st", "3ST"), ("4st", "4ST-KF")):
        parts: list[dict[str, np.ndarray]] = []
        for gk in ("fn", "cn"):
            c = rb[(gk, "ext260", trk)]["_repc"]
            ry, qp = c["ray"], c["qp"]
            w2224 = np.abs(qp) * wper["2022_24"][gk][ry] * rbs[(trk, gk)] * inv_k
            wr3 = np.abs(qp) * wper["Run3"][gk][ry] * rbs[(trk, gk)] * inv_k
            ki = np.flatnonzero((wr3 > 0.0) | (w2224 > 0.0))
            qs = np.where(qp[ki] > 0.0, 1.0, -1.0)
            parts.append({"r_max": c["r_max"][ki], "r_ift": c["r_ift"][ki], "r_vn": c["r_vn"][ki], "theta": c["theta"][ki], "pz": c["pz"][ki],
                          "phi": np.arctan2(c["y_max"][ki], c["x_max"][ki]), "q": qs, "w2224": w2224[ki], "wr3": wr3[ki],
                          "fold": (ry[ki] & 1).astype(np.int8), "is_cn": np.full(ki.size, 1 if gk == "cn" else 0, dtype=np.int8),
                          "rid": ry[ki] + (int(m2) if gk == "cn" else 0),
                          "b30": _assign_analysis_bin_30(c["pz"][ki], qs, c["theta"][ki], r_vn_mm=c["r_vn"][ki]).astype(np.int16)})
        for k in parts[0]:
            rays[f"{tk}__{k}"] = np.concatenate([pp[k] for pp in parts])
    # Pilot paired-LF shell support ([100,105) gate, replica-averaged) aligned to staged pilot order (G2 k=0 UL90 support)
    n_pil = len(pa.get("log_q_mfis_slope", ()))
    for tk, trk in (("3st", "3ST"), ("4st", "4ST-KF")):
        sup = np.full(n_pil, np.nan)
        for pg in pg_all.values():
            sup[pg["idx"]] = pg["rb"][trk]["G"][:, 0, 4]
        rays[f"pilot__lf_sh100_{tk}"] = sup
    np.savez_compressed(rays_path, k_rb=np.array(int(k_rb)), n_pilot=np.array(n_pil),
                        rb_scale_json=np.array(json.dumps({f"{t}__{g}": v for (t, g), v in rbs.items()}, sort_keys=True, allow_nan=False)), **rays)
    diag.update({"rb_scale": {f"{t}__{g}": v for (t, g), v in rbs.items()}, "rb_scale_from_pilot": rbs_src,
                 "n_ray_rows_export_3st": int(rays["3st__r_max"].size), "n_ray_rows_export_4st": int(rays["4st__r_max"].size)})
    return {"pilot_diag": diag, "wp_results": wpr, "tail_weights": tails, "lut_path": str(lut_path), "rays_path": str(rays_path),
            "m2_per_geom": m2, "k_rb": k_rb}


def check_pilot_log_q(staged: Mapping[str, np.ndarray], strata: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Cross-check stored 3-band `log_q_mfis_slope` vs vectorized recomputation (fail-closed > 1% mismatch)."""
    pa = _prefixed(staged, "pilot__")
    if len(pa.get("log_q_mfis_slope", ())) == 0:
        return {"n": 0, "status": "no_pilot"}
    pr = _pilot_rays(pa)
    vx, vy = np.asarray(pa["truth_vx_mm"], dtype=np.float64), np.asarray(pa["truth_vy_mm"], dtype=np.float64)
    lq = log_q_slope_s230(strata, vx, vy, pr["sx0"], pr["sy0"], pr["e0"])
    ok = np.isfinite(lq) & np.isfinite(pr["log_q_slope"])
    d = np.abs(lq[ok] - pr["log_q_slope"][ok])
    frac_bad = float(np.mean(d > 1.0e-6)) if d.size else 1.0
    out = {"n": int(lq.size), "n_finite_both": int(np.count_nonzero(ok)), "n_nan_stored": int(np.count_nonzero(~np.isfinite(pr["log_q_slope"]))),
           "median_abs_diff": float(np.median(d)) if d.size else float("nan"), "max_abs_diff": float(np.max(d)) if d.size else float("nan"),
           "frac_absdiff_gt_1e-6": frac_bad}
    if frac_bad > 0.01:
        raise RuntimeError(f"FAIL-CLOSED: stored log_q_mfis_slope disagrees with canonical 3-band strata for {100 * frac_bad:.2f}% of pilot rows: {out}")
    return out


# ---------------------------------------------------------------------------
# 10. Stage P1b runner + fig05..fig08
# ---------------------------------------------------------------------------
def run_stage_p1b_mfis(args: argparse.Namespace) -> dict[str, Any]:
    from s227_mfmc_geom_muon import _configure_strict_fp64_torch
    from s228_p1_epsreco_and_vr_closure import _load_vetogm_calib, _measure_disjoint_vetogm_crosstalk, build_eps_reco_factors_and_lut
    from s229_p2_flux_mfis_and_p3_r105 import _load_shell_guard_spec

    t0 = time.perf_counter()
    _configure_strict_fp64_torch()
    cache, out_dir = Path(args.cache_dir), Path(args.p1_out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    staged, meta = _load_npz(Path(args.staged_npz))
    s227_calib = _load_json(Path(args.s227_calib))
    fms = load_field_grids(staged)
    eps = build_eps_reco_factors_and_lut(staged, meta, out_dir)
    kernel = load_kappa_kernel(cache, Path(args.kappa_tsv))
    guard = _load_shell_guard_spec(Path(args.s229_p1_summary))
    strata, shash, s_audit = load_and_verify_s230_strata(cache)
    flux_fn, flux_info = make_flux_fn(args, s227_calib)
    octants = verify_field_octants(fms, args.device)
    parity = verify_gpu_cpu_parity(fms, eps, kernel, n_rays=int(args.parity_rays), k_rb=4, device=args.device)
    if args.device == "cuda_strict" and not parity.get("passed_lt_1e12"):
        raise RuntimeError("FAIL-CLOSED: GPU/CPU parity gate not passed under cuda_strict")
    logq = check_pilot_log_q(staged, strata)
    vg_off = _load_vetogm_calib(s227_calib, Path(args.vetogm_tsv))
    p01 = _measure_disjoint_vetogm_crosstalk(Path(args.s227_soa_dir), s227_calib, vg_off)
    if int(p01.get("blinding_leaked_2025_26_sr", 0)) != 0:
        raise RuntimeError(f"BLINDING ABORT in VetoGm crosstalk: {p01}")
    vr = evaluate_s230_vr_closure(staged, meta, strata, fms, eps, kernel, flux_fn, _load_json(Path(args.s227_atlas_summary)), p01,
                                  _load_json(Path(args.s229_vr_summary)), out_dir, m2_vr=int(args.m2_vr), k_rb=min(16, int(args.k_rb)), device=args.device)
    mfis = run_s230_rbcv_mfis(staged, meta, strata, fms, eps, kernel, guard, flux_fn, out_dir, cache / "s230_bgeom_cell_lut.npz",
                              cache / "s230_bgeom_rays.npz", m2=int(args.m2_per_geom), k_rb=int(args.k_rb), device=args.device)
    summary = {
        "tool": "s230_p1_mfis3d_and_p2_dynamic_r", "stage": "p1b_mfis", "schema_version": SCHEMA_VERSION,
        "blinding_leaked_data_2526": int(p01.get("blinding_leaked_2025_26_sr", 0)), "device": args.device,
        "field": {"maps": {t: {"nx": f.nx, "ny": f.ny, "nz": f.nz, "x": [f.xmin, f.xmax], "y": [f.ymin, f.ymax], "z": [f.zmin, f.zmax]} for t, f in fms.items()},
                  "outside_box_B_T": FIELD_OUT_B_T, "octant_check": octants, "rk4_steps_fwd": [s[2] for s in FWD_SEGMENTS],
                  "rk4_steps_back": [s[2] for s in BACK_SEGMENTS], "ndfeb": {"x0_mm": NDFEB_X0_MM, "rho_gcm3": NDFEB_RHO_GCM3,
                                                                              "dedx_gev_per_mm": NDFEB_DEDX_GEV_PER_MM, "r_mm": [NDFEB_R_IN_MM, NDFEB_R_OUT_MM]}},
        "gpu_cpu_parity": parity, "kernel_source": kernel.get("source"), "guard_spec": guard, "strata_hash": shash,
        "strata_audit": s_audit, "pilot_log_q_check": logq, "flux_source": flux_info, "eps_cuts_source": eps.get("eps_cuts_source"),
        "vr_closure": vr, "pilot_diag": mfis["pilot_diag"], "wp_results": mfis["wp_results"],
        "bgeom_cell_lut_path": mfis["lut_path"], "bgeom_rays_path": mfis["rays_path"], "m2_per_geom": int(args.m2_per_geom), "k_rb": int(args.k_rb),
    }
    summary["figures"] = make_p1_figures(summary, fms, mfis["tail_weights"], out_dir)
    summary["wall_s"] = round(time.perf_counter() - t0, 3)
    _write_json(out_dir / "summary.json", summary)
    _release_dev()
    sh = mfis["wp_results"].get("SH100_105__3ST__all__all__Run3", {})
    print(f"[S230-WP3:p1b_mfis] {summary['wall_s']:.1f} s | parity={parity.get('max_abs_diff_prob', float('nan')):.2e} | "
          f"VR max|r-1|={vr['g3_max_abs_err']:.3f} | SH100_105 B_geom={sh.get('b_geom', float('nan')):.4f} UL90={sh.get('ul90', float('nan')):.4f}")
    return summary


def _sax(ax: Any) -> None:
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _mpl() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "legend.fontsize": 8.0, "savefig.dpi": 300})
    return plt


def make_p1_figures(summ: Mapping[str, Any], fms: Mapping[str, FieldGrid], tails: Mapping[str, np.ndarray], out_dir: Path) -> list[str]:
    plt = _mpl()
    out: list[str] = []
    # fig05: signed Bx profiles at D0 mid-plane, ext260 vs vanilla v2 (phi = 0 and 90 deg)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), dpi=300)
    rr = np.linspace(0.0, 258.0, 517)
    for ax, (lbl, ux, uy) in zip(axes, (("(a) phi = 0 deg (x axis)", 1.0, 0.0), ("(b) phi = 90 deg (y axis)", 0.0, 1.0))):
        for tag, col, ls in (("ext260", OI["blue"], "-"), ("v2", OI["vermilion"], "--")):
            bx = field_cpu(fms[tag], rr * ux, rr * uy, np.full(rr.size, -812.3))[0]
            ax.plot(rr, bx, ls, color=col, lw=1.5, label=f"{tag}")
        for xv in (100.0, 200.0, 215.0):
            ax.axvline(xv, color=OI["gray"], ls=":", lw=0.9)
        ax.set(xlabel="r [mm]", ylabel=r"$B_x$ [T] at z = -812.3 mm", title=lbl)
        ax.legend(frameon=False)
        _sax(ax)
    fig.tight_layout()
    p = out_dir / "fig05_bx_profile_ext260_vs_v2.png"
    fig.savefig(p, dpi=300); plt.close(fig); out.append(str(p))
    # fig06: VR closure ratios ext260 vs v2
    vr = summ.get("vr_closure", {}).get("by_field", {})
    keys = ("VR1_SubA", "VR1_SubB", "VR2")
    fig, ax = plt.subplots(1, 1, figsize=(8.0, 4.4), dpi=300)
    xs = np.arange(len(keys), dtype=np.float64)
    for off, tag, col in ((-0.18, "ext260", OI["blue"]), (0.18, "v2", OI["vermilion"])):
        rv = vr.get(tag, {})
        vals = [_safe_float(rv.get(k2, {}).get("ratio"), 0.0) for k2 in ("vr1_sub_a", "vr1_sub_b", "vr2")]
        ax.bar(xs + off, vals, width=0.34, color=col, label=tag)
    ax.axhspan(0.75, 1.25, color=OI["green"], alpha=0.12, label="G3 band [0.75, 1.25]")
    ax.set_xticks(xs); ax.set_xticklabels(keys)
    ax.set(ylabel="Pred / Obs", title="Blind VR closure with WP2 3D flux")
    ax.legend(frameon=False); _sax(ax)
    fig.tight_layout()
    p = out_dir / "fig06_vr_closure_ext260_vs_v2.png"
    fig.savefig(p, dpi=300); plt.close(fig); out.append(str(p))
    # fig07: B_geom and UL90 per WP (Run-3, 3ST vs 4ST-KF) + horizontal vs vertical
    wpr = summ.get("wp_results", {})
    wids = [w for w in MFIS_WPS if w != "WP2_circle"]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6), dpi=300)
    xw = np.arange(len(wids), dtype=np.float64)
    for off, trk, col in ((-0.2, "3ST", OI["blue"]), (0.2, "4ST-KF", OI["orange"])):
        bg = [max(_safe_float(wpr.get(f"{w}__{trk}__all__all__Run3", {}).get("b_geom"), 1e-6), 1e-6) for w in wids]
        ul = [max(_safe_float(wpr.get(f"{w}__{trk}__all__all__Run3", {}).get("ul90"), 1e-6), 1e-6) for w in wids]
        axes[0].bar(xw + off, bg, width=0.38, color=col, label=f"{trk} B_geom")
        axes[0].plot(xw + off, ul, "v", color=OI["black"], ms=5)
    axes[0].set_yscale("log"); axes[0].set_xticks(xw); axes[0].set_xticklabels(wids, rotation=20, ha="right")
    axes[0].set(ylabel=r"Run-3 $B_{\mathrm{geom}}$ (markers: UL90)", title="(a) RB-CV MFIS B_geom by working point")
    axes[0].legend(frameon=False); _sax(axes[0])
    for off, sec, col in ((-0.2, "horiz", OI["sky"]), (0.2, "vert", OI["purple"])):
        bg = [max(_safe_float(wpr.get(f"{w}__3ST__all__{sec}__Run3", {}).get("b_geom"), 1e-6), 1e-6) for w in wids]
        axes[1].bar(xw + off, bg, width=0.38, color=col, label=f"{sec} sector")
    axes[1].set_yscale("log"); axes[1].set_xticks(xw); axes[1].set_xticklabels(wids, rotation=20, ha="right")
    axes[1].set(ylabel=r"Run-3 $B_{\mathrm{geom}}$ (3ST)", title=r"(b) Horizontal ($\cos 2\phi > 0.5$) vs vertical ($\cos 2\phi < -0.5$)")
    axes[1].legend(frameon=False); _sax(axes[1])
    fig.tight_layout()
    p = out_dir / "fig07_mfis_bgeom_wp_sector.png"
    fig.savefig(p, dpi=300); plt.close(fig); out.append(str(p))
    # fig08: MFIS diagnostics (PSIS k-hat, Kish N_eff, E-band split)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6), dpi=300)
    kh = [_safe_float(wpr.get(f"{w}__3ST__all__all__Run3", {}).get("psis_khat"), 0.0) for w in wids]
    ne = [max(_safe_float(wpr.get(f"{w}__3ST__all__all__Run3", {}).get("kish_neff"), 0.1), 0.1) for w in wids]
    axes[0].bar(xw - 0.2, kh, width=0.38, color=OI["blue"], label=r"PSIS $\hat{k}$")
    axes[0].axhline(0.7, color=OI["vermilion"], ls=":", lw=1.2, label=r"$\hat{k} = 0.7$")
    ax2 = axes[0].twinx()
    ax2.bar(xw + 0.2, ne, width=0.38, color=OI["sky"], label=r"Kish $N_{\mathrm{eff}}$")
    ax2.set_yscale("log"); ax2.set_ylabel(r"Kish $N_{\mathrm{eff}}$")
    axes[0].set_xticks(xw); axes[0].set_xticklabels(wids, rotation=20, ha="right")
    axes[0].set(ylabel=r"PSIS $\hat{k}$", title="(a) Importance-weight tail diagnostics (3ST, Run-3)")
    axes[0].legend(frameon=False, loc="upper left"); _sax(axes[0])
    bands = ("E0", "E1", "Band_L", "Band_H")
    xb = np.arange(len(bands), dtype=np.float64)
    for off, w, col in ((-0.27, "R100", OI["green"]), (0.0, "R105", OI["orange"]), (0.27, "SH100_105", OI["purple"])):
        vals = [max(_safe_float(wpr.get(f"{w}__3ST__{b}__all__Run3", {}).get("b_geom"), 1e-6), 1e-6) for b in bands]
        axes[1].bar(xb + off, vals, width=0.26, color=col, label=w)
    axes[1].set_yscale("log"); axes[1].set_xticks(xb); axes[1].set_xticklabels(bands)
    axes[1].set(ylabel=r"Run-3 $B_{\mathrm{geom}}$", title="(b) Truth-energy band decomposition")
    axes[1].legend(frameon=False); _sax(axes[1])
    fig.tight_layout()
    p = out_dir / "fig08_mfis_diag_bands.png"
    fig.savefig(p, dpi=300); plt.close(fig); out.append(str(p))
    return out


# ---------------------------------------------------------------------------
# 11. Stage P2: dynamic r_max boundaries (ALL other cuts fixed) + 6-gate SAFE-OPEN verdict
# ---------------------------------------------------------------------------
SIGMA_KEYS = ("sigma0_mm", "a_p_mm_gev", "a_theta_mm_per_mrad", "n_ref", "s_st0_in", "s_st0_out")
SIGMA_FALLBACK = {"sigma0_mm": 0.10, "a_p_mm_gev": 20.0, "a_theta_mm_per_mrad": 0.0, "n_ref": 12.0, "s_st0_in": 1.0, "s_st0_out": 1.0}
FAMILY_GRIDS: dict[str, list[tuple[float, ...]]] = {
    "B1_Rpz_th": [(r0, cp_, ct) for r0 in range(95, 106) for cp_ in (0.0, 1.0, 2.0, 3.0, 5.0) for ct in (0.0, 1.0, 2.0, 4.0)],
    "B2_Rpz_th_phi": [(r0, cp_, ct, d2) for r0 in range(97, 106) for cp_ in (0.0, 1.0, 2.0, 3.0, 5.0) for ct in (0.0, 1.0, 2.0, 4.0)
                      for d2 in (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0)],
    "B3_r_plus_ksig": [(0.25 * ik, 100.0 + 0.5 * iw) for ik in range(13) for iw in range(13)],
    "B4_combined": [(0.25 * ik, r0, d2) for ik in range(13) for r0 in range(98, 107) for d2 in (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0)],
}
FAMILY_B0 = {"B1_Rpz_th": (100, 0.0, 0.0), "B2_Rpz_th_phi": (100, 0.0, 0.0, 0.0), "B3_r_plus_ksig": (0.0, 100.0), "B4_combined": (0.0, 100, 0.0)}
PARAM_NAMES = {"flat": ("R",), "B1_Rpz_th": ("R0", "c_p", "c_th"), "B2_Rpz_th_phi": ("R0", "c_p", "c_th", "dR2"),
               "B3_r_plus_ksig": ("k", "R_wall"), "B4_combined": ("k", "R0", "dR2")}


def load_sigma_r_model(path: Path) -> dict[str, Any]:
    j = _load_json(path)
    if all(k in j for k in SIGMA_KEYS):
        modes = {m: {k: float(v[k]) for k in SIGMA_KEYS} for m, v in (j.get("modes") or {}).items()
                 if isinstance(v, Mapping) and all(k in v for k in SIGMA_KEYS)}
        return {"base": {k: float(j[k]) for k in SIGMA_KEYS}, "modes": modes, "source": "wp2_s230_sigma_r_model_json", "path": str(path)}
    return {"base": dict(SIGMA_FALLBACK), "modes": {}, "source": "FALLBACK_UNMEASURED", "path": str(path)}


def sigma_r_hat(model: Mapping[str, Any], pz: np.ndarray, th: np.ndarray, ndof: np.ndarray, chi2: np.ndarray,
                in_st0: np.ndarray | None, mode: str) -> np.ndarray:
    """s_st0 * sqrt(s0^2 + (a_p/pz)^2 + (a_th*th)^2) * sqrt(max(1, chi2/ndof)) * (n_ref/ndof) [mm] (WP2 #1360 keys)."""
    p = model["modes"].get(mode, model["base"])
    if in_st0 is None:
        s = np.full(np.shape(pz), 0.5 * (p["s_st0_in"] + p["s_st0_out"]))
    else:
        s = np.where(np.asarray(in_st0) == 1, p["s_st0_in"], p["s_st0_out"])
    nd = np.where(np.isfinite(ndof) & (ndof > 0.0), ndof, p["n_ref"])
    c2 = np.where(np.isfinite(chi2), chi2, 1.0)
    pzc = np.maximum(np.where(np.isfinite(pz), pz, 1.0e3), 1.0)
    thc = np.where(np.isfinite(th), th, 0.0)
    return s * np.sqrt(p["sigma0_mm"] ** 2 + (p["a_p_mm_gev"] / pzc) ** 2 + (p["a_theta_mm_per_mrad"] * thc) ** 2) * np.sqrt(np.maximum(1.0, c2)) * (p["n_ref"] / nd)


def admit_dynamic(fam: str, prm: Sequence[float], r: np.ndarray, pz: np.ndarray, th: np.ndarray, c2: np.ndarray, sig: np.ndarray) -> np.ndarray:
    """Admitted iff r_max is below the dynamic boundary (all other cuts are applied upstream and fixed)."""
    if fam == "flat":
        return r < float(prm[0])
    if fam in ("B1_Rpz_th", "B2_Rpz_th_phi"):
        lp = np.tanh(np.log(np.maximum(pz, 1.0e-3) / 200.0))
        rb = float(prm[0]) + float(prm[1]) * lp - float(prm[2]) * (th / 15.0) ** 2
        if fam == "B2_Rpz_th_phi":
            rb = rb - float(prm[3]) * c2
        return r < np.clip(rb, 95.0, 105.0)
    if fam == "B3_r_plus_ksig":
        return (r + float(prm[0]) * sig) < float(prm[1])
    if fam == "B4_combined":
        return (r + float(prm[0]) * sig) < np.clip(float(prm[1]) - float(prm[2]) * c2, 98.0, 106.0)
    raise KeyError(fam)


def _c2_from_xy(x: np.ndarray, y: np.ndarray, xb: np.ndarray, yb: np.ndarray) -> np.ndarray:
    ph = np.where(np.isfinite(x) & np.isfinite(y), np.arctan2(y, x), np.arctan2(yb, xb))
    return np.where(np.isfinite(ph), np.cos(2.0 * ph), 0.0)


def _genie_pool(engine: Any, bkg_mod: Any, rule: Any, p2d: Mapping[str, Any], sig_model: Mapping[str, Any], mode: str, *,
                allow_prd: bool, era_scale: bool) -> dict[str, np.ndarray]:
    from s228_p1_epsreco_and_vr_closure import RUN22_24_TOTAL_FB, RUN3_TOTAL_FB
    from s228_p2_bfake_and_p3_rpz import BFAKE_RMAX_EDGES, BFAKE_TH_EDGES

    g = engine.soa.get("genie_v7")
    if not g or len(g.get("pz0_gev", ())) == 0:
        raise RuntimeError("genie_v7 stream unavailable in s227_soa")
    n = len(g["pz0_gev"])
    m = bkg_mod.eval_cut_rule_mask(g, rule, engine.calib, apply_vn_quiet=True, allow_prd_legacy=allow_prd)
    idx = np.flatnonzero(m)
    get = lambda k, d=np.nan: np.asarray(g[k], dtype=np.float64)[idx] if k in g else np.full(idx.size, d)
    w = get("weight", 0.0)
    w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    if era_scale:
        rg = get("run", -1.0).astype(np.int64)
        sc = np.full(idx.size, float(RUN22_24_TOTAL_FB / RUN3_TOTAL_FB))
        sc = np.where(np.isin(rg, (200082, 200083, 200089, 200139, 200140, 200146)), 1.0, sc)
        sc = np.where(np.isin(rg, (200093, 200094, 200100)), float(bkg_mod.RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"] / bkg_mod.RUN3_GEOM_LUMI_FB["2024_noCaloNu"]), sc)
        w = w * sc
    pz, th, rm = get("pz0_gev"), get("theta_mrad"), get("r_max")
    nu = get("truth_nu_pdg", 0.0)
    is_cc, is_fid = get("truth_is_cc", 0.0) != 0.0, get("truth_is_fid", 0.0) != 0.0
    p_mu = np.asarray(g.get("truth_mu_p_gev", g["truth_pz_gev"]), dtype=np.float64)[idx]
    is_sig = is_cc & (np.abs(nu) == 14) & is_fid & ((~np.isfinite(p_mu)) | (p_mu >= float(rule.pz_min_gev)))
    is_ot = (is_cc & ((np.abs(nu) == 12) | (np.abs(nu) == 16))) | (~is_cc)
    is_nf = is_cc & (np.abs(nu) == 14) & (~is_sig)
    chg_full = np.asarray(g.get("charge", np.full(n, -1.0)), dtype=np.float64)
    b30 = bkg_mod._assign_analysis_bin_30(g["pz0_gev"], chg_full, g["theta_mrad"], g.get("y_nu_reco"), p0_gev=g.get("p0_gev"), r_vn_mm=g.get("r_vn"))[idx]
    ff_lut, ff_ul = np.asarray(p2d["f_fake_lut"], dtype=np.float64), np.asarray(p2d["f_fake_ul90_lut_safe"], dtype=np.float64)
    ir_b = np.clip(np.searchsorted(BFAKE_RMAX_EDGES, rm, side="right") - 1, 0, 12)
    it_b = np.clip(np.searchsorted(BFAKE_TH_EDGES, th, side="right") - 1, 0, 4)
    ev = np.asarray(g["event_id"], dtype=np.int64)[idx] if "event_id" in g else idx.astype(np.int64)
    ist0 = np.asarray(g["in_station0"])[idx] if "in_station0" in g else (np.asarray(g["in_st0"])[idx] if "in_st0" in g else None)
    q_true = np.where(nu > 0.0, -1.0, 1.0)
    return {"w": w, "b30": b30.astype(np.int64), "r": rm, "pz": pz, "th": th, "r_ift": get("r_ift"),
            "c2": _c2_from_xy(get("x_ift"), get("y_ift"), get("x_vn"), get("y_vn")),
            "sig": sigma_r_hat(sig_model, pz, th, get("ndof"), get("chi2_ndf"), ist0, mode),
            "is_sig": is_sig, "is_nf": is_nf, "is_ot": is_ot, "wrong": is_sig & (chg_full[idx] != q_true),
            "ff": w * ff_lut[ir_b, it_b], "ffu": w * ff_ul[ir_b, it_b], "fold": (ev & 1).astype(np.int8)}


def _engine_anchors(engine: Any, rule: Any, pool: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Exact engine 30-bin components at the r_max<106 superset; per-event shapes normalized to them."""
    res = engine.evaluate_all(rule, verify_frozen=False, allow_prd_legacy=False)
    c = res.components
    y = lambda k: np.asarray(c[k].yield_30, dtype=np.float64)
    vmc = sum(np.asarray(c[k].var_mc_30, dtype=np.float64) for k in c if k != "B_geom")
    du2 = 0.0
    for k in ("B_cosmic", "B_beamgas_noncoll", "B_acc_timing"):
        if k in c and not (c[k].cr_counts.get("tau_type") == "triggered_event_count_ratio_not_bcid_livetime" and float(c[k].total_yield) == 0.0):
            du2 += max(0.0, float(c[k].ul90) - float(c[k].total_yield)) ** 2
    w, b = pool["w"], pool["b30"]
    s_pe = np.bincount(b[pool["is_sig"]], weights=w[pool["is_sig"]], minlength=30)
    nf_pe = np.bincount(b[pool["is_nf"]], weights=w[pool["is_nf"]], minlength=30)
    ot_pe = np.bincount(b[pool["is_ot"]], weights=w[pool["is_ot"]], minlength=30)
    bnf, bot = y("B_nu_nf"), y("B_nu_ot")
    return {"a_nf": np.where(nf_pe > 0.0, bnf / np.where(nf_pe > 0.0, nf_pe, 1.0), 0.0),
            "a_ot": np.where(ot_pe > 0.0, bot / np.where(ot_pe > 0.0, ot_pe, 1.0), 0.0),
            "res_nf": np.where(nf_pe > 0.0, 0.0, bnf), "res_ot": np.where(ot_pe > 0.0, 0.0, bot), "s_pe": s_pe,
            "bnh": y("B_nh"), "bother": y("B_cosmic") + y("B_beamgas_noncoll") + y("B_acc_timing"), "vmc": vmc,
            "nh_du": max(0.0, float(c["B_nh"].ul90) - float(c["B_nh"].total_yield)), "other_du2": du2,
            "b_beamgas": float(c["B_beamgas_noncoll"].total_yield)}


def _view(pool: Mapping[str, np.ndarray], sel: np.ndarray | None, fw: float) -> dict[str, Any]:
    v = {k: (a[sel] if sel is not None else a) for k, a in pool.items() if isinstance(a, np.ndarray)}
    w = v["w"] * fw
    v.update({"wS": np.where(v["is_sig"], w, 0.0), "wNF": np.where(v["is_nf"], w, 0.0), "wOT": np.where(v["is_ot"], w, 0.0),
              "wFF": v["ff"] * fw, "wFU": v["ffu"] * fw, "wWS": np.where(v["wrong"], w, 0.0), "rsh": v["r"] >= 100.0,
              "r100": (v["r"] >= 100.0) & (v["r"] < 105.0)})
    v["wS2"] = v["wS"] ** 2
    return v


def _ray_view(rays: Mapping[str, np.ndarray], tk: str, sig_model: Mapping[str, Any], sel_fold: int | None, fw: float, rift: float) -> dict[str, np.ndarray]:
    r = {k.split("__", 1)[1]: v for k, v in rays.items() if k.startswith(f"{tk}__")}
    m = (r["r_ift"] < rift) & (r["r_vn"] < 120.0) & (r["theta"] < 25.0) & (r["pz"] > 100.0)
    if sel_fold is not None:
        m &= r["fold"] == sel_fold
    out = {k: v[m] for k, v in r.items()}
    out["c2"] = np.cos(2.0 * out["phi"])
    out["sig"] = sigma_r_hat(sig_model, out["pz"], out["theta"], np.full(out["pz"].size, np.nan), np.full(out["pz"].size, 1.0), None,
                             "3st" if tk == "3st" else "4st")
    out["wr3f"], out["w2224f"] = out["wr3"] * fw, out["w2224"] * fw
    out["rsh"], out["r100"] = out["r_max"] >= 100.0, (out["r_max"] >= 100.0) & (out["r_max"] < 105.0)
    _, rid_c = np.unique(out["rid"], return_inverse=True)
    out["rid_c"], out["n_rid"] = rid_c.astype(np.int64), np.array(int(rid_c.max()) + 1 if rid_c.size else 1)
    per_sh = np.bincount(out["rid_c"][out["rsh"]], weights=out["wr3f"][out["rsh"]], minlength=int(out["n_rid"]))
    per_all = np.bincount(out["rid_c"], weights=out["wr3f"], minlength=int(out["n_rid"]))
    out["wmed"] = np.array(float(np.median(per_sh[per_sh > 0.0])) if np.any(per_sh > 0.0) else (float(np.median(per_all[per_all > 0.0])) if np.any(per_all > 0.0) else 0.0))
    return out


def _grouped_var(rv: Mapping[str, np.ndarray], m: np.ndarray, w: np.ndarray) -> tuple[float, np.ndarray]:
    """Exact replica-averaged MC variance: sum over rays of (sum of that ray's admitted replica weights)^2."""
    per = np.bincount(rv["rid_c"][m], weights=w[m], minlength=int(rv["n_rid"]))
    return float(np.sum(per * per)), per


def _eval_grid(fam: str, grid: Sequence[Sequence[float]], pv: Mapping[str, Any], rv: Mapping[str, np.ndarray],
               anc: Mapping[str, Any], bineff: tuple[float, float], s_wp0: float, ctx: Mapping[str, Any]) -> dict[str, np.ndarray]:
    nc = len(grid)
    S, VS, NF, OT, FF, BG, BGV = (np.zeros((nc, 30)) for _ in range(7))
    sc = {k: np.zeros(nc) for k in ("S_sh", "FF_sh", "FU", "BG_sh", "BGV_sh", "WS100", "S100", "S_tot", "BG_wtyp")}
    for i, prm in enumerate(grid):
        a = admit_dynamic(fam, prm, pv["r"], pv["pz"], pv["th"], pv["c2"], pv["sig"])
        b = pv["b30"][a]
        S[i] = np.bincount(b, weights=pv["wS"][a], minlength=30)
        VS[i] = np.bincount(b, weights=pv["wS2"][a], minlength=30)
        NF[i] = np.bincount(b, weights=pv["wNF"][a], minlength=30)
        OT[i] = np.bincount(b, weights=pv["wOT"][a], minlength=30)
        FF[i] = np.bincount(b, weights=pv["wFF"][a], minlength=30)
        ash, a100 = a & pv["rsh"], a & pv["r100"]
        sc["S_sh"][i], sc["FF_sh"][i], sc["FU"][i] = float(np.sum(pv["wS"][ash])), float(np.sum(pv["wFF"][ash])), float(np.sum(pv["wFU"][a]))
        sc["WS100"][i], sc["S100"][i] = float(np.sum(pv["wWS"][a100])), float(np.sum(pv["wS"][a100]))
        ar = admit_dynamic(fam, prm, rv["r_max"], rv["pz"], rv["theta"], rv["c2"], rv["sig"])
        br = rv["b30"][ar].astype(np.int64)
        BG[i] = np.bincount(br, weights=rv["wr3f"][ar], minlength=30)
        vt, _ = _grouped_var(rv, ar, rv["wr3f"])
        sbg = float(np.sum(BG[i]))
        BGV[i] = BG[i] * (vt / sbg) if sbg > 0.0 else 0.0
        vsh, per_sh = _grouped_var(rv, ar & rv["rsh"], rv["wr3f"])
        sc["BG_sh"][i], sc["BGV_sh"][i] = float(np.sum(per_sh)), vsh
        sc["BG_wtyp"][i] = float(np.median(per_sh[per_sh > 0.0])) if np.any(per_sh > 0.0) else float(rv["wmed"])
    s_tot = S.sum(axis=1)
    sc["S_tot"] = s_tot
    frac = np.where(anc["s_pe"][None, :] > 0.0, S / np.where(anc["s_pe"] > 0.0, anc["s_pe"], 1.0)[None, :],
                    (s_tot / max(float(np.sum(anc["s_pe"])), 1.0e-12))[:, None])
    bnf = anc["a_nf"][None, :] * NF + anc["res_nf"][None, :] * frac
    bot = anc["a_ot"][None, :] * OT + anc["res_ot"][None, :] * frac
    bnh, both = anc["bnh"][None, :] * frac, anc["bother"][None, :] * frac
    b_in = bineff[0] * s_tot / max(s_wp0, 1.0e-12)
    bnn = BG + (b_in / 30.0)[:, None] + bnh + both + FF
    vmc = anc["vmc"][None, :] * frac + BGV
    sig_inc, sig30 = _woodbury_batch(ctx, S, bnn, bnf, bot, vmc, VS)
    shf = sc["S_sh"] / np.maximum(s_tot, 1.0e-12)
    bnn_sh = sc["BG_sh"] + sc["FF_sh"] + shf * (bnh.sum(axis=1) + both.sum(axis=1) + b_in)
    ul_proxy = sc["BG_sh"] + 1.2816 * np.sqrt(sc["BGV_sh"]) + 2.3 * sc["BG_wtyp"]
    ratio_sh = np.where(sc["S_sh"] > 0.0, bnn_sh / np.maximum(sc["S_sh"], 1.0e-12), np.where(bnn_sh > 0.0, np.inf, 0.0))
    return {"sig_inc": sig_inc, "sig30": sig30, "S": s_tot, "B_geom": BG.sum(axis=1), "B_geom_var": BGV.sum(axis=1),
            "B_fake": FF.sum(axis=1), "B_fake_ul": sc["FU"], "B_nh": bnh.sum(axis=1), "B_other": both.sum(axis=1), "B_ineff": b_in,
            "B_nu": (bnf + bot).sum(axis=1), "B_nonnu": bnn.sum(axis=1), "S_sh": sc["S_sh"], "Bnn_sh": bnn_sh, "ratio_sh": ratio_sh,
            "BG_sh": sc["BG_sh"], "BGV_sh": sc["BGV_sh"], "BG_wtyp": sc["BG_wtyp"], "ul_proxy_sh": ul_proxy,
            "ws_frac_100_105": np.where(sc["S100"] > 0.0, sc["WS100"] / np.maximum(sc["S100"], 1.0e-12), 0.0), "S_100_105": sc["S100"],
            "feasible": (ratio_sh < 0.02) & (ul_proxy < 12.0)}


def _woodbury_batch(ctx: Mapping[str, Any], S: np.ndarray, bnn: np.ndarray, bnf: np.ndarray, bot: np.ndarray,
                    vmc: np.ndarray, vs: np.ndarray, chunk: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Batched exact mirror of s228_p2._woodbury_eval_single(apply_eff_ratio=True, vs_30=...)."""
    tier = "T3_hybrid_43st" if ctx["tracking_mode"] == "hybrid_43st" else "T0_master_3st"
    cfg = ctx["t4"]["override_by_tier"][tier]["n_truth_bins_30"]
    eff, pmu = np.asarray(cfg["eff_ratio_30"], dtype=np.float64), np.asarray(cfg["pilot_mc_rel_unc_30"], dtype=np.float64)
    s_eff = np.maximum(S * eff[None, :], 0.0)
    v = np.maximum(vmc, 0.0) + np.maximum(vs, 0.0) * (eff ** 2)[None, :] + (pmu[None, :] * s_eff) ** 2
    si, s3 = np.zeros(S.shape[0]), np.zeros(S.shape[0])
    for lo in range(0, S.shape[0], chunk):
        hi = min(S.shape[0], lo + chunk)
        wb = ctx["sat_mod"].compute_woodbury_asimov_metrics_batch(s_eff[lo:hi], bnn[lo:hi], bnf[lo:hi], bot[lo:hi], v[lo:hi], layout_mode="era_split")
        si[lo:hi] = 100.0 * np.asarray(wb["sigma_xsec_inc"], dtype=np.float64)
        s3[lo:hi] = 100.0 * np.asarray(wb["sigma_30bin_tikh"], dtype=np.float64)
    return si, s3


def _pick(res: Mapping[str, np.ndarray], grid: Sequence[Sequence[float]], b0: Sequence[float]) -> tuple[int, bool]:
    feas = np.asarray(res["feasible"], dtype=bool) & np.isfinite(res["sig_inc"])
    if not np.any(feas):
        return int([tuple(g) for g in grid].index(tuple(b0))), False
    return int(np.flatnonzero(feas)[np.argmin(res["sig_inc"][feas])]), True


def _engine_scalar_row(engine: Any, bkg_mod: Any, s228_p2: Any, sat_mod: Any, t4: Any, rule: Any, rv: Mapping[str, np.ndarray],
                       p2d: Mapping[str, Any], bineff: tuple[float, float], s_wp0: float) -> dict[str, Any]:
    """Engine-exact scalar-rule evaluation (Stage 229 arm convention) for anchor closure & r_ift<100 sensitivity."""
    res = engine.evaluate_all(rule, verify_frozen=False, allow_prd_legacy=False)
    c = res.components
    s30, vs30 = s228_p2._eval_signal_30_for_rule(engine, bkg_mod, rule, allow_prd_legacy=False)
    y = lambda k: np.asarray(c[k].yield_30, dtype=np.float64)
    vmc = sum(np.asarray(c[k].var_mc_30, dtype=np.float64) for k in c if k != "B_geom")
    ar = rv["r_max"] < float(rule.r_max_mm)
    bg30 = np.bincount(rv["b30"][ar].astype(np.int64), weights=rv["wr3f"][ar], minlength=30)
    vt, _ = _grouped_var(rv, ar, rv["wr3f"])
    bgv30 = bg30 * (vt / float(np.sum(bg30))) if float(np.sum(bg30)) > 0.0 else np.zeros(30)
    b_in = bineff[0] * float(np.sum(s30)) / max(s_wp0, 1.0e-12)
    b_fake, bf_ul, bf30 = s228_p2._eval_local_bfake_for_rule(engine, bkg_mod, rule, p2d["f_fake_lut"], p2d["f_fake_ul90_lut_safe"])
    bnn30 = bg30 + b_in / 30.0 + y("B_nh") + y("B_cosmic") + y("B_beamgas_noncoll") + y("B_acc_timing") + bf30
    wb = s228_p2._woodbury_eval_single(sat_mod, s30, bnn30, y("B_nu_nf"), y("B_nu_ot"), vmc + bgv30, transfer_4st=t4,
                                       tracking_mode=str(rule.tracking_mode), layout_mode=str(rule.layout_mode), vs_30=vs30)
    return {"rule_id": rule.rule_id, "r_max_mm": float(rule.r_max_mm), "r_ift_mm": float(rule.r_ift_mm), "S": wb["S"],
            "B_geom": float(np.sum(bg30)), "B_fake": b_fake, "B_fake_ul90": bf_ul, "B_nh": float(c["B_nh"].total_yield),
            "B_ineff": b_in, "B_nonnu": float(np.sum(bnn30)), "B_nu": float(np.sum(y("B_nu_nf") + y("B_nu_ot"))),
            "sigma_xsec_inc": wb["sigma_xsec_inc"], "sigma_30bin_tikh": wb["sigma_30bin_tikh"]}


def _pilot_sr_view(staged: Mapping[str, np.ndarray], flux_fn: FluxFn, guard_spec: Mapping[str, Any], sig_model: Mapping[str, Any],
                   rays: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Pilot (Geant4 3D-yoke) Run-3 weights, 3ST/4ST SR superset masks (r_max<106), 4ST reco/SR flags and paired-LF shell support."""
    from s227_unified_bkg_engine import RUN22_24_GEOM_LUMI_FB as L24, RUN3_GEOM_LUMI_FB as LR3
    from s228_p1_epsreco_and_vr_closure import RUN25_26_FASERNU_FB
    from s229_p2_flux_mfis_and_p3_r105 import _eval_s229_pilot_wp_mask

    pa = _prefixed(staged, "pilot__")
    if len(pa.get("log_q_mfis_slope", ())) == 0:
        return {"available": False}
    pr = _pilot_rays(pa)
    is_cn = np.asarray(pa["is_calonu_geom"], dtype=np.int64) != 0
    ph = {era: flux_fn(era, pr["x0"], pr["y0"], pr["sx0"], pr["sy0"], pr["e0"], pr["q0"]) for era in ("2022_2023", "2024_noCaloNu", "2025_2026", "2024_CaloNu")}
    lq = pr["log_q_slope"]
    wq = lambda era: np.where(np.isfinite(lq) & (ph[era] > 0.0), np.exp(np.log(np.maximum(ph[era], 1.0e-300)) - np.where(np.isfinite(lq), lq, 0.0)), 0.0)
    wr3 = np.where(is_cn, LR3["2024_CaloNu"] * wq("2024_CaloNu"),
                   LR3["2022_2023"] * wq("2022_2023") + L24["2024_noCaloNu"] * wq("2024_noCaloNu") + RUN25_26_FASERNU_FB * wq("2025_2026"))
    n_geo = np.where(is_cn, max(int(np.count_nonzero(is_cn)), 1), max(int(np.count_nonzero(~is_cn)), 1)).astype(np.float64)
    wr3 = np.where(np.isfinite(wr3), wr3, 0.0) / n_geo
    base = {"coord": "circle", "r_min": 0.0, "r_max": 106.0, "r_ift": 95.0, "r_vn": 120.0, "theta": 25.0, "pz_min": 100.0, "q_vn": 30.0, "guard": False}
    f = lambda k: np.asarray(pa[k], dtype=np.float64)
    out: dict[str, Any] = {"available": True, "w_r3": wr3, "n": int(wr3.size)}
    for trk, tk, ist, cols in (("3ST", "3st", "in_station0", ("r_max", "pz0_gev", "theta_mrad", "phi_rad", "ndof", "chi2_ndf")),
                               ("4ST-KF", "4st", "in_st0_4st", ("r_max_4st", "pz0_4st", "theta_4st", "phi_4st", "ndof_4st", "chi2_ndf_4st"))):
        r, pz, th, phi, nd, c2n = (f(c) for c in cols)
        sup = np.asarray(rays.get(f"pilot__lf_sh100_{tk}", np.full(wr3.size, np.nan)), dtype=np.float64)
        out[trk] = {"sr": _eval_s229_pilot_wp_mask(pa, base, tracking=trk, guard_spec=guard_spec), "r": r, "pz": pz, "th": th,
                    "c2": np.where(np.isfinite(phi), np.cos(2.0 * phi), 0.0), "sig": sigma_r_hat(sig_model, pz, th, nd, c2n, np.asarray(pa[ist]), tk),
                    "lf_support": (sup > 0.0) if sup.size == wr3.size else np.zeros(wr3.size, dtype=bool)}
    out["reco4"] = f("has_lead_4st") > 0.0
    out["sr4_base"] = out["reco4"] & (f("charge_4st") == f("charge")) & (f("n_layers_4st") >= 7) & (f("ndof_4st") >= 9.0) & (f("chi2_ndf_4st") < 15.0) & (f("pz0_4st") > 100.0) \
        & (f("r_ift_4st") < 95.0) & (f("r_vn_4st") < 120.0) & (f("theta_4st") < 25.0)
    return out


def _data_shell(staged: Mapping[str, np.ndarray], sig_model: Mapping[str, Any]) -> dict[str, Any]:
    """Unblinded 2022-24 red30 forensic events (3ST ledger kinematics) + matched 4r16 re-track kinematics (run<=17230, run!=8248)."""
    fr = _prefixed(staged, "forensic__")
    if len(fr.get("run", ())) == 0:
        return {"available": False}
    _assert_unblinded_runs(fr["run"], "s230_phys_forensics")
    f = lambda k: np.asarray(fr[k], dtype=np.float64)
    reg = np.asarray(fr["region_tag"], dtype=np.int64)
    red = (f("is_red30") == 1) & np.isin(reg, (1, 2)) & (np.asarray(fr["run"], dtype=np.int64) != 8248)
    phi = f("phi_rad")
    n = red.size
    d: dict[str, Any] = {"available": True, "sel": red, "r": f("ledger_r_max"), "pz": f("ledger_pz0"), "th": f("ledger_theta"), "phi": phi,
                         "c2": np.where(np.isfinite(phi), np.cos(2.0 * phi), 0.0),
                         "sig": sigma_r_hat(sig_model, f("ledger_pz0"), f("ledger_theta"), f("ndof"), f("chi2_ndf"), np.asarray(fr["in_st0"]) if "in_st0" in fr else None, "3st"),
                         "n_red30_95_100": int(np.count_nonzero(red & (reg == 1))), "n_red30_100_105": int(np.count_nonzero(red & (reg == 2))),
                         "has_retrack": False, "has_rt": np.zeros(n, dtype=bool), "reco4": np.zeros(n, dtype=bool), "sr4_base": np.zeros(n, dtype=bool)}
    rt = _prefixed(staged, "retrack__")
    if len(rt.get("run", ())) > 0:
        _assert_unblinded_runs(rt["run"], "s230_xaod_retrack")
        key_r = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(rt["run"], rt["event_id"]))}
        ii = np.array([key_r.get((int(a), int(b)), -1) for a, b in zip(fr["run"], fr["event_id"])], dtype=np.int64)
        ok, i0 = ii >= 0, np.maximum(ii, 0)
        g = lambda k: np.where(ok, np.asarray(rt[k], dtype=np.float64)[i0], np.nan) if k in rt else np.full(n, np.nan)
        r4, pz4, th4, ph4 = g("r4st_r_max"), g("r4st_pz0"), g("r4st_theta"), g("r4st_phi")
        reco4 = ok & (g("r4st_has_lead") > 0.0)
        d.update({"has_retrack": True, "has_rt": ok, "reco4": reco4, "r4": r4, "pz4": pz4, "th4": th4,
                  "c2_4": np.where(np.isfinite(ph4), np.cos(2.0 * ph4), 0.0),
                  "sig4": sigma_r_hat(sig_model, pz4, th4, g("r4st_ndof"), g("r4st_chi2_ndf"), np.where(ok, g("r4st_in_st0"), 0.0), "4st"),
                  "sr4_base": reco4 & (g("r4st_charge") == f("charge")) & (g("r4st_n_layers") >= 7) & (g("r4st_ndof") >= 9.0) & (g("r4st_chi2_ndf") < 15.0) & (pz4 > 100.0)
                  & (g("r4st_r_ift") < 95.0) & (g("r4st_r_vn") < 120.0) & (th4 < 25.0)})
    return d


def load_p_sig_4st(tsv_path: Path, t4: Mapping[str, Any]) -> dict[str, Any]:
    """Calibrated MC signal-muon 4ST(4r16)/3ST(3u15) reco survival in truth shell [100,105), Band_H (S229 P1 paired metrics)."""
    if tsv_path.is_file():
        lines = [ln.rstrip("\r\n").split("\t") for ln in tsv_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        hdr = [h.strip() for h in lines[0]]
        rows = [dict(zip(hdr, [c.strip() for c in r])) for r in lines[1:] if len(r) == len(hdr)]
        pick = lambda cfg: next((r for r in rows if r.get("cfg") == cfg and r.get("r_axis") == "r_max_truth_s123" and r.get("shell") == "100-105"
                                 and r.get("e_band") == "BandH" and r.get("phi_sector") == "all"), None)
        a, b = pick("4r16"), pick("3u15")
        if a is not None and b is not None:
            e4, n4, e3, n3 = _safe_float(a["reco_eff"]), _safe_float(a["n_events"]), _safe_float(b["reco_eff"]), _safe_float(b["n_events"])
            if all(math.isfinite(v) and v > 0.0 for v in (e4, n4, e3, n3)):
                p = min(1.0, e4 / e3)
                err = max(p * math.sqrt(max(1.0 - e4, 0.0) / (n4 * e4) + max(1.0 - e3, 0.0) / (n3 * e3)), 0.005)
                return {"p": p, "err": err, "source": f"s229_p1_paired_metrics:{tsv_path}", "eff_4r16": e4, "eff_3u15": e3}
    eff = np.asarray(t4.get("override_by_tier", {}).get("T3_hybrid_43st", {}).get("n_truth_bins_30", {}).get("eff_ratio_30", [1.0]), dtype=np.float64)
    return {"p": float(min(1.0, np.mean(eff))), "err": 0.05, "source": "transfer_4st_T3_eff_ratio_FALLBACK"}


def _cond_c2(fam: str, prm: Sequence[float], r: np.ndarray, pz: np.ndarray, th: np.ndarray, sig: np.ndarray, nphi: int = 720) -> tuple[np.ndarray, np.ndarray]:
    """Per-event mean & variance of cos(2 phi) under uniform-in-phi, restricted to the phi-arc the candidate boundary admits."""
    phg = (np.arange(nphi) + 0.5) * (2.0 * math.pi / nphi) - math.pi
    c2g = np.cos(2.0 * phg)[None, :]
    A = np.broadcast_to(admit_dynamic(fam, prm, r[:, None], pz[:, None], th[:, None], c2g, sig[:, None]), (r.size, nphi))
    na = A.sum(axis=1).astype(np.float64)
    mu = np.where(na > 0.0, (A * c2g).sum(axis=1) / np.maximum(na, 1.0), 0.0)
    m2 = np.where(na > 0.0, (A * c2g * c2g).sum(axis=1) / np.maximum(na, 1.0), 0.5)
    return mu, np.maximum(m2 - mu * mu, 0.0)


def _gate_eval(fam: str, prm: Sequence[float], trk: str, frozen: Mapping[str, float], oof: Mapping[str, float], data: Mapping[str, Any],
               qpool: Mapping[str, np.ndarray] | None, rays_q: Mapping[str, np.ndarray], pil: Mapping[str, Any], r3_other: float,
               vr_pass: bool, b4_admitted: bool, sig_src: str, psig4: Mapping[str, Any], rbcv_ul_sh: float) -> dict[str, Any]:
    from s227_mfmc_geom_muon import mc_gamma_poisson_ul
    from s228_p1_epsreco_and_vr_closure import RUN22_24_TOTAL_FB, RUN3_TOTAL_FB, baker_cousins_pull

    g: dict[str, Any] = {}
    g["G1"] = {"delta_sigma_inc_oof_pp": oof["d_inc"], "delta_sigma_30_oof_pp": oof["d_30"], "optimism_gap_pct": oof["gap_pct"],
               "pass": bool((oof["d_inc"] > 0.0 or oof["d_30"] > 0.0) and abs(oof["gap_pct"]) < 0.5)}
    # G2: shell = admitted r_max >= 100 (beyond B0_R100); ray-LF (grouped replica variance) AND pilot-HF UL90 with paired-LF k=0 support
    opened = bool(frozen["S_sh"] > 0.0 or frozen["BG_sh"] > 0.0)
    mu_hf, ul_hf, wt_hf = 0.0, 0.0, 0.0
    if pil.get("available"):
        pt = pil[trk]
        m = pt["sr"] & admit_dynamic(fam, prm, pt["r"], pt["pz"], pt["th"], pt["c2"], pt["sig"]) & (pt["r"] >= 100.0)
        wv = pil["w_r3"][m]
        mu_hf = float(np.sum(wv))
        opened = opened or mu_hf > 0.0
        sup = pil["w_r3"][pt["lf_support"] & (pil["w_r3"] > 0.0)]
        wt_hf = float(np.median(wv)) if wv.size else (float(np.median(sup)) if sup.size else 0.0)
        ul_hf = mc_gamma_poisson_ul(mu_hf, float(np.sum(wv * wv)), cl=0.90, w_typ=wt_hf) if opened else 0.0
    ul_lf = mc_gamma_poisson_ul(frozen["BG_sh"], frozen["BGV_sh"], cl=0.90, w_typ=frozen["BG_wtyp"]) if opened else 0.0
    g2_ok = (not opened) or bool(ul_lf < 12.0 and bool(pil.get("available")) and math.isfinite(ul_hf) and ul_hf < 12.0 and frozen["ratio_sh"] < 0.02)
    g["G2"] = {"shell_opened": opened, "B_geom_shell_lf": frozen["BG_sh"], "UL90_shell_lf": ul_lf, "B_geom_shell_pilot_hf": mu_hf,
               "UL90_shell_pilot_hf": ul_hf, "w_typ_pilot_support": wt_hf, "B_nonnu_over_S_shell": frozen["ratio_sh"],
               "rbcv_UL90_SH100_105_ref": rbcv_ul_sh, "pass": bool(g2_ok)}
    ws = 100.0 * frozen["ws_frac_100_105"]
    g["G3"] = {"wrong_sign_pct_100_105": ws, "vr_closure_0p75_1p25": vr_pass, "pass": bool(ws < 2.0 and vr_pass)}
    if not (data.get("available") and qpool is not None):
        for k in ("G4", "G5", "G6"):
            g[k] = {"pass": False, "status": "unmeasured_no_forensic_data"}
    else:
        # 2022-24 3ST prediction in the admitted [100,105) shell (q_red_prd GENIE, engine-anchored B_nu incl. down100 + suppressions)
        a3 = data["sel"] & (data["r"] >= 100.0) & (data["r"] < 105.0) & admit_dynamic(fam, prm, data["r"], data["pz"], data["th"], data["c2"], data["sig"])
        aq = admit_dynamic(fam, prm, qpool["r"], qpool["pz"], qpool["th"], qpool["c2"], qpool["sig"]) & (qpool["r"] >= 100.0) & (qpool["r"] < 105.0)
        s_q, bnu_q = float(np.sum(qpool["w"][aq & qpool["is_sig"]])), float(np.sum(qpool["wbnu"][aq]))
        bf_q = float(np.sum(qpool["ff"][aq]))
        ar = admit_dynamic(fam, prm, rays_q["r_max"], rays_q["pz"], rays_q["theta"], rays_q["c2"], rays_q["sig"]) & rays_q["r100"]
        bgv_q, per_q = _grouped_var(rays_q, ar, rays_q["w2224f"])
        bg_q = float(np.sum(per_q))
        oth = r3_other * float(RUN22_24_TOTAL_FB / RUN3_TOTAL_FB) * (frozen["S_100_105"] / max(frozen["S"], 1.0e-12))
        w_sb = s_q + bnu_q + bf_q + oth
        pred3 = w_sb + bg_q
        var_sb = float(np.sum(qpool["w"][aq & qpool["is_sig"]] ** 2) + np.sum(qpool["wbnu"][aq] ** 2))
        var3 = var_sb + bgv_q + (0.08 * pred3) ** 2
        # Expected 4ST survival of 3ST-selected shell events: ((S+B_nu+...)*p_sig_4st + B_geom*p_pilot_4st)/(S+B), never NaN when B_geom == 0
        p_sig, s_sig = float(psig4["p"]), float(psig4["err"])
        p_pil_reco = p_pil_sr = float("nan")
        if pil.get("available"):
            p3 = pil["3ST"]
            den = p3["sr"] & admit_dynamic(fam, prm, p3["r"], p3["pz"], p3["th"], p3["c2"], p3["sig"]) & (p3["r"] >= 100.0) & (p3["r"] < 105.0)
            wd = pil["w_r3"][den]
            if float(np.sum(wd)) > 0.0:
                p4 = pil["4ST-KF"]
                sr4 = pil["sr4_base"] & admit_dynamic(fam, prm, p4["r"], p4["pz"], p4["th"], p4["c2"], p4["sig"])
                p_pil_reco = float(np.sum(wd[pil["reco4"][den]]) / np.sum(wd))
                p_pil_sr = float(np.sum(wd[sr4[den]]) / np.sum(wd))
        mix = lambda pp: (w_sb * p_sig + bg_q * (pp if math.isfinite(pp) else p_sig)) / pred3 if pred3 > 0.0 else p_sig
        p_exp_reco, p_exp_sr = mix(p_pil_reco), mix(p_pil_sr)
        s_exp = s_sig * (w_sb / pred3 if pred3 > 0.0 else 1.0)
        if trk == "3ST":
            a, n_obs, pred, var = a3, int(np.count_nonzero(a3)), pred3, var3
            kin = (data["r"], data["pz"], data["th"], data["sig"], data["c2"])
        else:
            if data.get("has_retrack"):
                a = a3 & data["has_rt"] & data["sr4_base"] & admit_dynamic(fam, prm, data["r4"], data["pz4"], data["th4"], data["c2_4"], data["sig4"])
                kin = (data["r4"], data["pz4"], data["th4"], data["sig4"], data["c2_4"])
            else:
                a, kin = np.zeros_like(a3), (data["r"], data["pz"], data["th"], data["sig"], data["c2"])
            n_obs = int(np.count_nonzero(a))
            # 4ST rows: signal-like part x calibrated 4ST survival (boundary migration of signal unmodeled, flagged) + 4ST-ray B_geom
            pred = w_sb * p_sig + bg_q
            var = var_sb * p_sig ** 2 + bgv_q + (0.08 * pred) ** 2 + (w_sb * s_sig) ** 2
        if trk != "3ST" and not data.get("has_retrack"):
            g["G4"] = {"pass": False, "status": "unmeasured_no_retrack"}
            g["G5"] = {"pass": False, "status": "unmeasured_no_retrack"}
        else:
            _, pl, _ = baker_cousins_pull(np.array([float(n_obs)]), np.array([pred]), np.array([var]), np.array([float(n_obs)]), 1.0)
            g["G4"] = {"n_obs_2224_100_105_admitted": n_obs, "pred_S": s_q, "pred_B_nu": bnu_q, "pred_B_fake": bf_q, "pred_B_geom": bg_q,
                       "pred_B_other": oth, "pred_total_3st_subset_model": pred3, "p_sig_4st": p_sig, "pred_total": pred, "pull_SB": float(pl[0]),
                       "signal_boundary_migration_4st": "unmodeled" if trk != "3ST" else "n/a",
                       "tracking_subset": "3ST_ledger" if trk == "3ST" else "3ST_ledger_AND_4r16_SR_with_candidate_on_4ST_track",
                       "pass": bool(abs(float(pl[0])) < 1.5)}
            r_, pz_, th_, sg_, c2_ = (v[a] for v in kin)
            mu_i, var_i = _cond_c2(fam, prm, r_, pz_, th_, sg_)
            z_cond = float(np.sum(c2_ - mu_i) / math.sqrt(np.sum(var_i))) if (n_obs > 0 and float(np.sum(var_i)) > 0.0) else 0.0
            z_flat = float(np.sum(c2_) * math.sqrt(2.0 / n_obs)) if n_obs > 0 else 0.0
            mq = aq & (qpool["is_sig"] | qpool["is_nf"] | qpool["is_ot"])
            wq, cq = qpool["w"][mq], qpool["c2"][mq]
            mu_c = float(np.sum(wq * cq) / np.sum(wq)) if np.sum(wq) > 0.0 else 0.0
            var_c = float(np.sum(wq * (cq - mu_c) ** 2) / np.sum(wq)) if np.sum(wq) > 0.0 else 0.5
            z_mc = float((np.sum(c2_) - n_obs * mu_c) / math.sqrt(max(n_obs * var_c, 1.0e-12))) if n_obs > 0 else 0.0
            g["G5"] = {"z_cos2phi_conditional_arc": z_cond, "z_cos2phi_flat_info": z_flat, "z_cos2phi_vs_mc_ift_phi_info": z_mc,
                       "mean_c2_data": float(np.mean(c2_)) if n_obs else 0.0, "mean_c2_expected_arc": float(np.mean(mu_i)) if n_obs else 0.0,
                       "pass": bool(abs(z_cond) < 2.0)}
        if data.get("has_retrack"):
            k_rt = a3 & data["has_rt"]
            n_rt, k_sv = int(np.count_nonzero(k_rt)), int(np.count_nonzero(k_rt & data["reco4"]))
            k_sr = int(np.count_nonzero(k_rt & data["sr4_base"] & admit_dynamic(fam, prm, data["r4"], data["pz4"], data["th4"], data["c2_4"], data["sig4"])))
            p_d = k_sv / n_rt if n_rt > 0 else float("nan")
            pj = (k_sv + 0.5) / (n_rt + 1.0)
            s_d = math.sqrt(pj * (1.0 - pj) / max(n_rt, 1))
            z6 = abs(p_d - p_exp_reco) / math.sqrt(s_d ** 2 + s_exp ** 2) if n_rt > 0 else 0.0
            g["G6"] = {"n_data_retracked": n_rt, "k_data_reco4": k_sv, "p_data_reco4": p_d, "p_exp_reco4": p_exp_reco, "p_sig_4st": p_sig,
                       "p_sig_4st_source": psig4.get("source"), "p_pilot_reco4": p_pil_reco, "z": z6,
                       "k_data_sr4_candidate_on_4st": k_sr, "p_data_sr4_info": (k_sr / n_rt) if n_rt > 0 else float("nan"), "p_exp_sr4_info": p_exp_sr,
                       "pass": bool(n_rt == 0 or z6 < 2.0)}
        else:
            g["G6"] = {"pass": False, "status": "unmeasured_no_retrack"}
    npass = sum(1 for k in ("G1", "G2", "G3", "G4", "G5", "G6") if g[k]["pass"])
    safety_fail = (not g["G1"]["pass"]) or (not g["G2"]["pass"]) or (not g["G4"]["pass"]) or (not g["G5"]["pass"])
    if npass == 6 and (fam != "B4_combined" or b4_admitted) and not (fam in ("B3_r_plus_ksig", "B4_combined") and sig_src.startswith("FALLBACK")):
        verdict = "OPEN_PARTIAL"
    elif safety_fail:
        verdict = "KEEP_R100"
    else:
        verdict = "CONDITIONAL"
    g["n_pass"], g["verdict"] = npass, verdict
    return g


def _fit_family(fam: str, grid: Sequence[Sequence[float]], ev: Callable[[str, Sequence[Sequence[float]], Any], dict[str, np.ndarray]],
                flat: Mapping[Any, Mapping[str, np.ndarray]]) -> dict[str, Any]:
    """Fit on fold f (x2 weights), score on fold 1-f (strict 2-fold event_id%2 OOF); then freeze on the full MC sample."""
    res_f = {f: ev(fam, grid, f) for f in (0, 1)}
    parts = []
    for f in (0, 1):
        i_hat, ok = _pick(res_f[f], grid, FAMILY_B0[fam])
        te = 1 - f
        parts.append({"params": list(grid[i_hat]), "feasible": ok, "sig_te": float(res_f[te]["sig_inc"][i_hat]), "sig_tr": float(res_f[f]["sig_inc"][i_hat]),
                      "s30_te": float(res_f[te]["sig30"][i_hat]), "b0_te": float(flat[te]["sig_inc"][1]), "b0_tr": float(flat[f]["sig_inc"][1]),
                      "b030_te": float(flat[te]["sig30"][1])})
    res_full = ev(fam, grid, "full")
    i_full, ok_full = _pick(res_full, grid, FAMILY_B0[fam])
    oof = {"d_inc": float(np.mean([p["b0_te"] - p["sig_te"] for p in parts])), "d_30": float(np.mean([p["b030_te"] - p["s30_te"] for p in parts])),
           "gap_pct": float(np.mean([100.0 * ((p["sig_te"] - p["sig_tr"]) - (p["b0_te"] - p["b0_tr"])) / max(p["b0_tr"], 1.0e-9) for p in parts])),
           "sig_inc_oof": float(np.mean([p["sig_te"] for p in parts])), "folds": parts}
    return {"fam": fam, "prm": tuple(grid[i_full]), "frozen": {k: float(v[i_full]) for k, v in res_full.items()}, "oof": oof,
            "fit_feasible": ok_full, "n_grid": len(grid)}


def run_stage_p2_dynr(args: argparse.Namespace) -> dict[str, Any]:
    import s227_sat_gpu_scanner as sat_mod
    import s227_unified_bkg_engine as bkg_mod
    import s228_p2_bfake_and_p3_rpz as s228_p2
    from s227_mfmc_geom_muon import _configure_strict_fp64_torch
    from s229_p2_flux_mfis_and_p3_r105 import _load_shell_guard_spec

    t0 = time.perf_counter()
    _configure_strict_fp64_torch()
    cache, out_dir, p1_dir = Path(args.cache_dir), Path(args.p2_out_dir), Path(args.p1_out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    staged, meta = _load_npz(Path(args.staged_npz))
    s227_calib = _load_json(Path(args.s227_calib))
    p1 = _load_json(p1_dir / "summary.json")
    if not p1:
        raise FileNotFoundError(f"Missing {p1_dir / 'summary.json'}; run --stage p1b_mfis first!")
    rays_p = Path(p1.get("bgeom_rays_path") or (cache / "s230_bgeom_rays.npz"))
    with np.load(rays_p, allow_pickle=False) as z:
        rays = {k: np.asarray(z[k]) for k in z.files}
    sig_model = load_sigma_r_model(Path(args.sigma_r_json))
    guard = _load_shell_guard_spec(Path(args.s229_p1_summary))
    flux_fn, flux_info = make_flux_fn(args, s227_calib)
    vr_pass = bool(p1.get("vr_closure", {}).get("g3_pass_0p75_1p25", False))
    data = _data_shell(staged, sig_model)
    pil = _pilot_sr_view(staged, flux_fn, guard, sig_model, rays)
    soa = bkg_mod.load_s227_soa(Path(args.s227_soa_dir), calib=s227_calib, enforce_blinding=True)
    engine = bkg_mod.UnifiedBkgEngine(soa, s227_calib, transfer_4st_path=Path(args.transfer_4st), device="cpu",
                                      likelihood_backend="auto", likelihood_device="auto", enforce_blinding=True)
    try:
        breps = getattr(engine, "blinding_reports", {})
        if any(bool(soa.get(k)) for k in ("data_vault", "data_vetogm", "data_wide")) and (not isinstance(breps, Mapping) or len(breps) == 0):
            raise RuntimeError("FAIL-CLOSED BLINDING: empty engine.blinding_reports with data streams loaded!")
        leaked = sum(int(r.get("blinding_leaked_data", 0)) for r in breps.values() if isinstance(r, Mapping))
        if leaked != 0:
            raise RuntimeError(f"BLINDING VIOLATION in p2_dynr: leaked={leaked}")
        wp23 = s228_p2._load_wp2_wp3_inputs(Path(args.s228_wp2_summary), p1_dir / "summary.json", cache / "s230_bgeom_cell_lut.npz")
        bineff = (float(wp23["bineff_s228_wp0"]), float(wp23["bineff_s228_ul90_wp0"]))
        p2d = s228_p2.run_p2d_local_gmm(staged, soa, bkg_mod, out_dir)
        t4 = engine.transfer_4st
        mk = lambda rid, rmax, rift, tm, cm="q_raw": bkg_mod.CutRule(rule_id=rid, coord_mode="circle", r_max_mm=float(rmax), r_ift_mm=float(rift),
                                                                      r_vn_mm=120.0, theta_mrad=25.0, pz_min_gev=100.0, charge_mode=cm, tracking_mode=tm)
        rules_x = {"Ref_R95": mk("S230_R95", 95, 95, "3st"), "B0_R100": mk("S230_R100", 100, 95, "3st"), "Ref_R105": mk("S230_R105", 105, 95, "3st"),
                   "B0_R100_rift100": mk("S230_R100_I100", 100, 100, "3st"), "Ref_R105_rift100": mk("S230_R105_I100", 105, 100, "3st")}
        s_wp0 = float(np.sum(s228_p2._eval_signal_30_for_rule(engine, bkg_mod, rules_x["Ref_R95"], allow_prd_legacy=False)[0]))
        rv95, rv100 = _ray_view(rays, "3st", sig_model, None, 1.0, 95.0), _ray_view(rays, "3st", sig_model, None, 1.0, 100.0)
        exact = {k: _engine_scalar_row(engine, bkg_mod, s228_p2, sat_mod, t4, r, rv100 if "rift100" in k else rv95, p2d, bineff, s_wp0)
                 for k, r in rules_x.items()}
        qpool = _genie_pool(engine, bkg_mod, mk("S230_SUP_QRED", 106, 95, "3st", "q_red_prd"), p2d, sig_model, "3st", allow_prd=True, era_scale=True)
        results: dict[str, Any] = {}
        for trk, tmode, tk in (("3ST", "3st", "3st"), ("4ST-KF", "hybrid_43st", "4st")):
            rule_sup = mk(f"S230_SUP_{tk}", 106.0, 95.0, tmode)
            pool = _genie_pool(engine, bkg_mod, rule_sup, p2d, sig_model, tk, allow_prd=False, era_scale=False)
            anc = _engine_anchors(engine, rule_sup, pool)
            ctx = {"t4": t4, "sat_mod": sat_mod, "tracking_mode": tmode}
            views: dict[Any, tuple[dict[str, Any], dict[str, np.ndarray]]] = {"full": (_view(pool, None, 1.0), _ray_view(rays, tk, sig_model, None, 1.0, 95.0))}
            for f in (0, 1):
                views[f] = (_view(pool, pool["fold"] == f, 2.0), _ray_view(rays, tk, sig_model, f, 2.0, 95.0))
            ev = lambda fam, grid, vk: _eval_grid(fam, grid, views[vk][0], views[vk][1], anc, bineff, s_wp0, ctx)
            flat_grid = [(95.0,), (100.0,), (105.0,)]
            flat = {vk: ev("flat", flat_grid, vk) for vk in ("full", 0, 1)}
            cands: dict[str, dict[str, Any]] = {}
            for cid, gi in (("Ref_R95", 0), ("B0_R100", 1), ("Ref_R105", 2)):
                cands[cid] = {"fam": "flat", "prm": flat_grid[gi], "frozen": {k: float(v[gi]) for k, v in flat["full"].items()}, "fit_feasible": True, "n_grid": 1,
                              "oof": {"d_inc": float(np.mean([flat[f]["sig_inc"][1] - flat[f]["sig_inc"][gi] for f in (0, 1)])),
                                      "d_30": float(np.mean([flat[f]["sig30"][1] - flat[f]["sig30"][gi] for f in (0, 1)])), "gap_pct": 0.0,
                                      "sig_inc_oof": float(np.mean([flat[f]["sig_inc"][gi] for f in (0, 1)])), "folds": []}}
            for fam, grid in FAMILY_GRIDS.items():
                cands[fam] = _fit_family(fam, grid, ev, flat)
            oof_sig = {fam: cands[fam]["oof"]["sig_inc_oof"] for fam in FAMILY_GRIDS}
            b4_adm = bool(oof_sig["B4_combined"] < min(oof_sig["B1_Rpz_th"], oof_sig["B2_Rpz_th_phi"], oof_sig["B3_r_plus_ksig"]))
            for cid, co in cands.items():
                co["_rays_full"] = views["full"][1]
            results[trk] = {"candidates": cands, "b4_admitted": b4_adm, "oof_sigma_inc": oof_sig, "anc": anc,
                            "anchor_s_superset": float(np.sum(anc["s_pe"])), "b_beamgas_superset": anc["b_beamgas"]}
        # Engine-anchored per-event B_nu weights on the 2022-24 q_red_prd pool (genie_down100 + Pb/radial suppressions via a_nf/a_ot)
        a3 = results["3ST"]["anc"]
        qb = qpool["b30"]
        qpool["wbnu"] = np.where(qpool["is_nf"], qpool["w"] * a3["a_nf"][qb], 0.0) + np.where(qpool["is_ot"], qpool["w"] * a3["a_ot"][qb], 0.0)
        psig4 = load_p_sig_4st(Path(args.s229_p1_paired_tsv), t4)
        wpr1 = p1.get("wp_results", {})
        for trk, rt in results.items():
            rbcv_ul = _safe_float(wpr1.get(f"SH100_105__{trk}__all__all__Run3", {}).get("ul90"))
            for cid, co in rt["candidates"].items():
                fr = co["frozen"]
                co["gates"] = _gate_eval(co["fam"], co["prm"], trk, fr, co["oof"], data, qpool, co.pop("_rays_full"), pil,
                                         fr["B_nh"] + fr["B_other"] + fr["B_ineff"], vr_pass, rt["b4_admitted"], sig_model["source"], psig4, rbcv_ul)
                if cid in ("B0_R100", "Ref_R95"):
                    co["gates"]["verdict"] = "BASELINE" if cid == "B0_R100" else "REFERENCE"
            rt.pop("anc")
        anchor_closure = {k: {"anchored_sigma_inc": results["3ST"]["candidates"][k]["frozen"]["sig_inc"], "engine_exact_sigma_inc": exact[k]["sigma_xsec_inc"],
                              "anchored_S": results["3ST"]["candidates"][k]["frozen"]["S"], "engine_exact_S": exact[k]["S"]}
                          for k in ("Ref_R95", "B0_R100", "Ref_R105")}
    finally:
        engine.close()

    comp_rows: list[list[Any]] = []
    ver_rows: list[list[Any]] = []
    opens: list[tuple[float, str, str]] = []
    n_cond = 0
    for trk, rt in results.items():
        for cid, co in rt["candidates"].items():
            fr, oo, g = co["frozen"], co["oof"], co["gates"]
            pj = json.dumps(dict(zip(PARAM_NAMES[co["fam"]], [float(v) for v in co["prm"]])), sort_keys=True, allow_nan=False)
            comp_rows.append([cid, trk, co["fam"], pj, str(co["fit_feasible"]), _fmt(fr["S"]), _fmt(fr["B_geom"]), _fmt(fr["B_fake"]), _fmt(fr["B_nh"]),
                              _fmt(fr["B_other"]), _fmt(fr["B_ineff"]), _fmt(fr["B_nu"]), _fmt(fr["B_nonnu"]), _fmt(fr["sig_inc"]), _fmt(fr["sig30"]),
                              _fmt(oo["sig_inc_oof"]), _fmt(oo["d_inc"]), _fmt(oo["d_30"]), _fmt(oo["gap_pct"]), _fmt(fr["S_sh"]), _fmt(fr["Bnn_sh"]),
                              _fmt(fr["ratio_sh"]), _fmt(fr["BG_sh"]), _fmt(100.0 * fr["ws_frac_100_105"])])
            gv = lambda k, f: _fmt(g.get(k, {}).get(f))
            ver_rows.append([cid, trk, pj] + [str(bool(g[k]["pass"])) for k in ("G1", "G2", "G3", "G4", "G5", "G6")]
                            + [gv("G1", "delta_sigma_inc_oof_pp"), gv("G1", "optimism_gap_pct"), gv("G2", "UL90_shell_lf"), gv("G2", "UL90_shell_pilot_hf"),
                               gv("G2", "B_nonnu_over_S_shell"), gv("G3", "wrong_sign_pct_100_105"), gv("G4", "n_obs_2224_100_105_admitted"),
                               gv("G4", "pred_total"), gv("G4", "pull_SB"), gv("G5", "z_cos2phi_conditional_arc"), gv("G6", "p_data_reco4"), gv("G6", "p_exp_reco4"),
                               gv("G6", "z"), str(g["n_pass"]), g["verdict"]])
            if g["verdict"] == "OPEN_PARTIAL":
                opens.append((fr["sig_inc"], cid, trk))
            n_cond += int(g["verdict"] == "CONDITIONAL")
    for k, r in exact.items():
        comp_rows.append([f"{k}__engine_exact", "3ST", "flat", json.dumps({"R": r["r_max_mm"], "r_ift": r["r_ift_mm"]}, allow_nan=False), "True", _fmt(r["S"]), _fmt(r["B_geom"]),
                          _fmt(r["B_fake"]), _fmt(r["B_nh"]), "nan", _fmt(r["B_ineff"]), _fmt(r["B_nu"]), _fmt(r["B_nonnu"]), _fmt(r["sigma_xsec_inc"]),
                          _fmt(r["sigma_30bin_tikh"])] + ["nan"] * 9)
    _write_tsv(out_dir / "dynamic_r_comparison.tsv",
               ["candidate", "tracking", "family", "params", "fit_feasible", "S", "B_geom", "B_fake", "B_nh", "B_other", "B_ineff", "B_nu", "B_nonnu",
                "sigma_inc_pct", "sigma_30bin_pct", "sigma_inc_oof_pct", "oof_delta_inc_pp", "oof_delta_30_pp", "optimism_gap_pct",
                "S_shell100", "B_nonnu_shell100", "Bnonnu_over_S_shell100", "B_geom_shell100", "wrong_sign_pct_100_105"], comp_rows)
    _write_tsv(out_dir / "safe_open_verdict.tsv",
               ["candidate", "tracking", "params", "G1", "G2", "G3", "G4", "G5", "G6", "oof_delta_inc_pp", "optimism_gap_pct", "UL90_shell_lf",
                "UL90_shell_pilot_hf", "Bnonnu_over_S_shell", "wrong_sign_pct", "n_obs_2224_100_105", "pred_2224_100_105", "pull_SB",
                "z_cos2phi_cond_arc", "reco4st_data", "reco4st_expected", "z_surv", "n_pass", "verdict"], ver_rows)
    if opens:
        best = min(opens)
        overall = {"verdict": "OPEN_PARTIAL", "best_candidate": best[1], "best_tracking": best[2], "best_sigma_inc_pct": best[0]}
    else:
        overall = {"verdict": "CONDITIONAL" if n_cond > 0 else "KEEP_R100", "best_candidate": "B0_R100", "best_tracking": "3ST"}
    summary = {"tool": "s230_p1_mfis3d_and_p2_dynamic_r", "stage": "p2_dynr", "schema_version": SCHEMA_VERSION, "blinding_leaked_data_2526": int(leaked),
               "overall": overall, "fixed_cuts": {"r_ift_mm": 95.0, "r_ift_sensitivity_mm": 100.0, "r_vn_mm": 120.0, "theta_mrad": 25.0, "pz_min_gev": 100.0,
                                                  "n_layers_min": 7, "ndof_min": 9.0, "chi2_ndf_max": 15.0, "q_vn_pc": 30.0, "down_scint": "MIP",
                                                  "data_2224_charge_mode": "q_red_prd (red30)"},
               "sigma_r_model": {"source": sig_model["source"], "path": sig_model["path"], "base": sig_model["base"]}, "flux_source": flux_info,
               "family_grids": {k: len(v) for k, v in FAMILY_GRIDS.items()}, "bineff_wp0": bineff, "vr_closure_pass": vr_pass,
               "data_shell": {k: data.get(k) for k in ("available", "n_red30_95_100", "n_red30_100_105", "has_retrack")},
               "pilot_available": bool(pil.get("available")), "p_sig_4st": psig4, "engine_exact_rows": exact, "anchor_closure": anchor_closure,
               "results": {trk: {"b4_admitted": rt["b4_admitted"], "oof_sigma_inc": rt["oof_sigma_inc"],
                                 "candidates": {cid: {"family": co["fam"], "params": dict(zip(PARAM_NAMES[co["fam"]], [float(v) for v in co["prm"]])),
                                                      "fit_feasible": co["fit_feasible"], "frozen": co["frozen"], "oof": co["oof"], "gates": co["gates"]}
                                                for cid, co in rt["candidates"].items()}} for trk, rt in results.items()}}
    summary["figures"] = make_p2_figures(summary, data, out_dir)
    summary["wall_s"] = round(time.perf_counter() - t0, 3)
    _write_json(out_dir / "summary.json", summary)
    print(f"[S230-WP3:p2_dynr] {summary['wall_s']:.1f} s | overall={overall['verdict']} ({overall['best_candidate']}/{overall['best_tracking']}) | "
          f"B0_R100 sigma_inc={results['3ST']['candidates']['B0_R100']['frozen']['sig_inc']:.3f}%")
    return summary


def make_p2_figures(summ: Mapping[str, Any], data: Mapping[str, Any], out_dir: Path) -> list[str]:
    plt = _mpl()
    out: list[str] = []
    res3 = summ["results"]["3ST"]["candidates"]
    # fig09: frozen dynamic boundaries R(pz, theta) and R vs phi
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=300)
    pz = np.geomspace(100.0, 3000.0, 200)
    for fam, col in (("B1_Rpz_th", OI["blue"]), ("B2_Rpz_th_phi", OI["orange"])):
        p = res3[fam]["params"]
        for th, ls in ((5.0, "-"), (20.0, "--")):
            rb = np.clip(p["R0"] + p["c_p"] * np.tanh(np.log(pz / 200.0)) - p["c_th"] * (th / 15.0) ** 2, 95.0, 105.0)
            axes[0].plot(pz, rb, ls, color=col, lw=1.5, label=f"{fam} theta={th:.0f} mrad")
    axes[0].axhline(100.0, color=OI["black"], lw=1.0, ls=":", label="B0_R100")
    axes[0].set_xscale("log")
    axes[0].set(xlabel=r"$p_z$ [GeV]", ylabel=r"$R(p_z,\theta)$ [mm]", title="(a) Frozen momentum/angle boundaries (3ST)")
    axes[0].legend(frameon=False, fontsize=7); _sax(axes[0])
    ph = np.linspace(-math.pi, math.pi, 361)
    p2, p4 = res3["B2_Rpz_th_phi"]["params"], res3["B4_combined"]["params"]
    axes[1].plot(np.degrees(ph), np.clip(p2["R0"] - p2["dR2"] * np.cos(2.0 * ph), 95.0, 105.0), color=OI["orange"], lw=1.5, label="B2 (pz=200, theta=0)")
    axes[1].plot(np.degrees(ph), np.clip(p4["R0"] - p4["dR2"] * np.cos(2.0 * ph), 98.0, 106.0), color=OI["purple"], lw=1.5, label="B4 wall (before k sigma)")
    axes[1].axhline(100.0, color=OI["black"], lw=1.0, ls=":")
    axes[1].set(xlabel=r"$\phi$ at $r_{\max}$ [deg]", ylabel="Boundary [mm]", title=r"(b) $\cos 2\phi$ vertical-open boundaries")
    axes[1].legend(frameon=False); _sax(axes[1])
    fig.tight_layout()
    p = out_dir / "fig09_dynamic_boundaries.png"
    fig.savefig(p, dpi=300); plt.close(fig); out.append(str(p))
    # fig10: sigma_inc in-sample (frozen) vs OOF per candidate, 3ST & 4ST-KF
    cids = ("Ref_R95", "B0_R100", "Ref_R105", "B1_Rpz_th", "B2_Rpz_th_phi", "B3_r_plus_ksig", "B4_combined")
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6), dpi=300)
    xc = np.arange(len(cids), dtype=np.float64)
    for ax, trk in zip(axes, ("3ST", "4ST-KF")):
        rr = summ["results"][trk]["candidates"]
        ax.bar(xc - 0.2, [_safe_float(rr[c]["frozen"]["sig_inc"], 0.0) for c in cids], width=0.38, color=OI["blue"], label="frozen (full MC)")
        ax.bar(xc + 0.2, [_safe_float(rr[c]["oof"]["sig_inc_oof"], 0.0) for c in cids], width=0.38, color=OI["green"], label="2-fold OOF")
        ax.set_xticks(xc); ax.set_xticklabels(cids, rotation=25, ha="right", fontsize=7.5)
        lo = min(_safe_float(rr[c]["frozen"]["sig_inc"], 1e9) for c in cids)
        ax.set_ylim(max(0.0, 0.9 * lo), None)
        ax.set(ylabel=r"Inclusive $\sigma_{\mathrm{xsec}}$ [%]", title=f"({'a' if trk == '3ST' else 'b'}) {trk} Woodbury precision")
        ax.legend(frameon=False); _sax(ax)
    fig.tight_layout()
    p = out_dir / "fig10_oof_sigma_comparison.png"
    fig.savefig(p, dpi=300); plt.close(fig); out.append(str(p))
    # fig11: gate matrix
    rows_l, mat = [], []
    for trk in ("3ST", "4ST-KF"):
        for c in ("Ref_R105", "B1_Rpz_th", "B2_Rpz_th_phi", "B3_r_plus_ksig", "B4_combined"):
            g = summ["results"][trk]["candidates"][c]["gates"]
            rows_l.append(f"{c} {trk} [{g['verdict']}]")
            mat.append([1.0 if g[k]["pass"] else 0.0 for k in ("G1", "G2", "G3", "G4", "G5", "G6")])
    fig, ax = plt.subplots(1, 1, figsize=(8.6, 5.4), dpi=300)
    ax.imshow(np.asarray(mat), cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(6)); ax.set_xticklabels(["G1", "G2", "G3", "G4", "G5", "G6"])
    ax.set_yticks(np.arange(len(rows_l))); ax.set_yticklabels(rows_l, fontsize=7)
    ax.set_title("6-gate SAFE-OPEN matrix (green = pass)")
    fig.tight_layout()
    p = out_dir / "fig11_safe_open_gates.png"
    fig.savefig(p, dpi=300); plt.close(fig); out.append(str(p))
    # fig12: 2022-24 data shell (phi distribution of [100,105) red30 events and admitted pulls)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=300)
    if data.get("available"):
        m100 = data["sel"] & (data["r"] >= 100.0) & (data["r"] < 105.0) & np.isfinite(data["phi"])
        axes[0].hist(np.degrees(data["phi"][m100]), bins=np.linspace(-180.0, 180.0, 19), color=OI["sky"], edgecolor=OI["black"], label="red30 [100,105)")
        axes[0].set(xlabel=r"$\phi$ at $r_{\max}$ [deg]", ylabel="Events", title="(a) 2022-24 unblinded [100,105) azimuth")
        axes[0].legend(frameon=False)
    _sax(axes[0])
    labs, pulls, zs = [], [], []
    for c in ("Ref_R105", "B1_Rpz_th", "B2_Rpz_th_phi", "B3_r_plus_ksig", "B4_combined"):
        g = res3[c]["gates"]
        labs.append(c)
        pulls.append(_safe_float(g.get("G4", {}).get("pull_SB"), 0.0))
        zs.append(_safe_float(g.get("G5", {}).get("z_cos2phi_conditional_arc"), 0.0))
    xl = np.arange(len(labs), dtype=np.float64)
    axes[1].bar(xl - 0.2, pulls, width=0.38, color=OI["blue"], label="G4 pull (S+B)")
    axes[1].bar(xl + 0.2, zs, width=0.38, color=OI["purple"], label=r"G5 $Z_{\cos 2\phi}$")
    for yv, col in ((1.5, OI["blue"]), (-1.5, OI["blue"]), (2.0, OI["purple"]), (-2.0, OI["purple"])):
        axes[1].axhline(yv, color=col, ls=":", lw=1.0)
    axes[1].set_xticks(xl); axes[1].set_xticklabels(labs, rotation=20, ha="right", fontsize=7.5)
    axes[1].set(ylabel="Significance", title="(b) Admitted [100,105) data closure (3ST)")
    axes[1].legend(frameon=False); _sax(axes[1])
    fig.tight_layout()
    p = out_dir / "fig12_data_shell_2224.png"
    fig.savefig(p, dpi=300); plt.close(fig); out.append(str(p))
    return out


# ---------------------------------------------------------------------------
# 12. CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 230 WP3: exact 3D-field f^(2), RB-CV MFIS & dynamic r_max SAFE-OPEN")
    ap.add_argument("--stage", required=True, choices=("extract", "p1b_mfis", "p2_dynr"))
    ap.add_argument("--device", default="cuda_strict", choices=("cuda_strict", "cpu"))
    ap.add_argument("--k-rb", type=int, default=16)
    ap.add_argument("--m2-per-geom", type=int, default=400_000)
    ap.add_argument("--m2-vr", type=int, default=200_000)
    ap.add_argument("--parity-rays", type=int, default=10_000)
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--staged-npz", default="")
    ap.add_argument("--ext260-root", default=str(DEFAULT_EXT260))
    ap.add_argument("--v2-root", default=str(CVMFS_FIELDMAP_V2))
    ap.add_argument("--mc-root", default="")
    ap.add_argument("--data2224-root", default="")
    ap.add_argument("--pilot-root", default="")
    ap.add_argument("--forensics-root", default="")
    ap.add_argument("--retrack-root", default="")
    ap.add_argument("--s227-soa-dir", default="")
    ap.add_argument("--s227-calib", default=str(DEFAULT_S227_CALIB))
    ap.add_argument("--vetogm-tsv", default=str(DEFAULT_S227_VETOGM_TSV))
    ap.add_argument("--s227-atlas-summary", default=str(DEFAULT_S227_ATLAS_SUMMARY))
    ap.add_argument("--s228-wp2-summary", default=str(DEFAULT_S228_WP2_SUMMARY))
    ap.add_argument("--s229-p1-summary", default=str(DEFAULT_S229_P1_SUMMARY))
    ap.add_argument("--s229-vr-summary", default=str(DEFAULT_S229_VR_SUMMARY))
    ap.add_argument("--kappa-tsv", default=str(DEFAULT_S229_KAPPA_TSV))
    ap.add_argument("--s229-p1-paired-tsv", default=str(DEFAULT_S229_P1_SUMMARY.parent / "p1_paired_metrics.tsv"))
    ap.add_argument("--transfer-4st", default=str(DEFAULT_TRANSFER_4ST))
    ap.add_argument("--flux3d-npz", default="")
    ap.add_argument("--flux-fallback", default="none", choices=("none", "s227"))
    ap.add_argument("--sigma-r-json", default="")
    ap.add_argument("--p1-out-dir", default=str(DEFAULT_P1_DIR))
    ap.add_argument("--p2-out-dir", default=str(DEFAULT_P2_DIR))
    args = ap.parse_args(argv)
    cdir = Path(args.cache_dir)
    args.staged_npz = args.staged_npz or str(cdir / "s230_wp3_staged.npz")
    args.s227_soa_dir = args.s227_soa_dir or str(cdir / "s227_soa")
    args.flux3d_npz = args.flux3d_npz or str(cdir / "s230_flux3d_calib.npz")
    args.sigma_r_json = args.sigma_r_json or str(cdir / "s230_sigma_r_model.json")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stage == "extract":
        run_stage_extract(args)
    elif args.stage == "p1b_mfis":
        run_stage_p1b_mfis(args)
    else:
        run_stage_p2_dynr(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
