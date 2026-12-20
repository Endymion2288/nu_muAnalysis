#!/usr/bin/env python3
"""
submit_s230_condor.py — Stage 230 WP1 Unified Field-Map Builder, HTCondor
Launcher, Single-Core Merger (`hadd -f509`), and EOS Temp Cleaner.

Commands:
  --build-fieldmap : Build 105x105x861 extended 3D Halbach map
                     (`FaserFieldTable_v2_ext260.root` + `ext260_datapath/`
                     override for zero-compile Geant4+ACTS injection). Env A.
  --probe-fieldmap : Env C Athena probe verifying `DATAPATH` prepend loads
                     `ext260` with `|Bx(205,0,-812.3)| > 0.35 T`.
  --mode forensic_scan :
                     Unblinded 2022-24 (`run<=17230, run!=8248`) PHYS forensic
                     snapshot + exact `(xaod_file, xaod_entry_idx)` locator for
                     `[95,100)` (`48` red30), `[100,105)` (`107` red30), plus
                     deterministic `50`-event `[0,95)` control (`seed=230`).
                     Output: `s230_data155_phys_forensics.{root,tsv}`
                     (`TTree s230_phys_forensics`).
  --mode xaod_retrack :
                     Real-data `PoolReadCfg` xAOD re-tracking with Stage 16B
                     `4ST-KF + GeoRotation` (`4r16`) + embedded `PyAthena.Alg`
                     exact `5x5` bound covariance dumper (`Orig_3ST` & `4r16`).
                     Mandatory 3-year canary gate (`2022/2023/2024`).
                     Output: `s230_data155_retrack_merged.root`
                     (`TTree s230_xaod_retrack`).
  --mode mfis_3dyoke :
                     Gapless 12-stratum 60-unit low-E horizontal-enriched 3D
                     yoke MFIS pilot under `v2_ext260` (`120 MC04` run 293002 +
                     `60 CaloNu` run 293003 = 360k full; `2x200` canary
                     293902/293903 + MC04 `xAOD` `5x5` cov subset).
                     Output: `s230_mfis_pilot_merged.root` (`TTree s230_pilot`)
                     + `s230_mc04_cov_subset.root` (`TTree s230_mc_cov`).
"""

from __future__ import annotations

import os

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import csv
import hashlib
import json
import math
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from condor_schedd_utils import (  # noqa: E402
    DEFAULT_CONDOR_ROOT,
    LCG_CPU_VIEW_SETUP,
    build_condor_submit_cmd,
    build_condor_submit_env,
    format_condor_q_hint,
    resolve_condor_dir,
)
from submit_s228_g4_and_pilot_condor import (  # noqa: E402
    ASETUP_FASER,
    FORBIDDEN_DATA_TOKENS,
    STAGE16_OVERLAY_RUN,
    TIER3_CALYPSO_RUN,
    _query_schedd_table,
    assert_no_forbidden_tokens,
    assert_unique_seeds,
    assert_zero_intermediates_on_eos,
    compute_job_config_hash,
    to_xrootd_url,
)
from submit_s229_condor import (  # noqa: E402
    ENV_UNSET_BLOCK,
    RUN_RECT_GUN_SRC,
    compute_strata_hash,
    finalize_strata,
)

# ---------------------------------------------------------------------------
# 1. Locked Constants, Schedd Policy & 12-Stratum MFIS Proposal
# ---------------------------------------------------------------------------

REPO_DIR = Path("/eos/home-x/xcheng/FASER/nu_muAnalysis")
DEFAULT_CACHE_DIR = Path("/tmp/xcheng_s230_cache")
CONFIG_VERSION = "s230_v1"

CVMFS_FIELDMAP_V2 = Path(
    "/cvmfs/faser.cern.ch/repo/sw/software/22.0/faser/offline/ReleaseData/v20/"
    "MagneticFieldMaps/FaserFieldTable_v2.root"
)

MAX_UNBLINDED_RUN_2224 = 17230
EXCLUDED_RUN_8248 = 8248
MAX_DIST_COLL = 3564

ALLOWED_MC_RUNS: frozenset[int] = frozenset({293002, 293003, 293902, 293903})
ALLOWED_MC_GEOMS: frozenset[str] = frozenset({"TI12MC04", "TI12MCCaloNu"})

EXCLUDED_SCHEDDS: frozenset[str] = frozenset(
    {
        "bigbird14.cern.ch",
        "bigbird17.cern.ch",
        "bigbird18.cern.ch",
        "bigbird20.cern.ch",
        "bigbird21.cern.ch",
        "bigbird22.cern.ch",
        "bigbird23.cern.ch",
        "bigbird27.cern.ch",
        "bigbird101.cern.ch",
    }
)
DEFAULT_SCHEDD_POOL: tuple[str, ...] = (
    "bigbird11.cern.ch",
    "bigbird25.cern.ch",
    "bigbird19.cern.ch",
    "bigbird26.cern.ch",
    "bigbird16.cern.ch",
    "bigbird103.cern.ch",
    "bigbird102.cern.ch",
)
MAX_SCHEDD_DUTY = 0.85

JOB_LISTS_SEARCH_DIRS: tuple[Path, ...] = (
    DEFAULT_CONDOR_ROOT / "stage230_study" / "s228_reuse" / "data2224_unblind" / "job_lists",
    DEFAULT_CONDOR_ROOT / "stage229_study" / "s228_reuse" / "data2224_unblind" / "job_lists",
    DEFAULT_CONDOR_ROOT / "stage228_study" / "data2224_unblind" / "job_lists",
)

MODE_DEFAULTS: dict[str, dict[str, Any]] = {
    "forensic_scan": {
        "condor_dir": DEFAULT_CONDOR_ROOT / "stage230_study" / "forensic_scan",
        "eos_subdir": "ntuples/stage230_forensic_scan_tmp",
        "merged_full": "s230_data155_phys_forensics.root",
        "merged_canary": "s230_data155_phys_forensics_canary.root",
        "tsv_full": "s230_data155_phys_forensics.tsv",
        "tsv_canary": "s230_data155_phys_forensics_canary.tsv",
        "audit_prefix": "s230_forensic_scan",
        "schedd_pref": "bigbird11.cern.ch",
        "memory_mb": 2500,
        "disk_kb": 2000000,
        "flavour": "microcentury",
    },
    "xaod_retrack": {
        "condor_dir": DEFAULT_CONDOR_ROOT / "stage230_study" / "xaod_retrack",
        "eos_subdir": "ntuples/stage230_xaod_retrack_tmp",
        "merged_full": "s230_data155_retrack_merged.root",
        "merged_canary": "s230_data155_retrack_canary_merged.root",
        "audit_prefix": "s230_xaod_retrack",
        "schedd_pref": "bigbird25.cern.ch",
        "memory_mb": 2500,
        "disk_kb": 12000000,
        "flavour": "workday",
    },
    "mfis_3dyoke": {
        "condor_dir": DEFAULT_CONDOR_ROOT / "stage230_study" / "mfis_3dyoke",
        "eos_subdir": "ntuples/stage230_mfis_3dyoke_tmp",
        "merged_full": "s230_mfis_pilot_merged.root",
        "merged_canary": "s230_mfis_pilot_canary_merged.root",
        "cov_full": "s230_mc04_cov_subset.root",
        "cov_canary": "s230_mc04_cov_canary_subset.root",
        "audit_prefix": "s230_mfis_3dyoke",
        "schedd_pref": "bigbird11.cern.ch",
        "memory_mb": 2500,
        "disk_kb": 12000000,
        "flavour": "workday",
    },
}

# Gapless 12-stratum 60-unit proposal (s230_plan_xhigh.md:47-51)
# E0 [25,55): 24u (40.0%); E1 [55,100): 26u (43.3%); E2 [100,2000]: 10u (16.7%)
_HL_SPEC = {
    "pos_mode": "rect", "ang_mode": "box",
    "x_min_mm": -240.0, "x_max_mm": -130.0, "y_min_mm": -186.0, "y_max_mm": 144.0,
    "tx0_rad": 0.032, "ty0_rad": 0.005, "half_tx_rad": 0.030, "half_ty_rad": 0.044,
}
_HR_SPEC = {
    "pos_mode": "rect", "ang_mode": "box",
    "x_min_mm": 150.0, "x_max_mm": 260.0, "y_min_mm": -186.0, "y_max_mm": 144.0,
    "tx0_rad": -0.036, "ty0_rad": 0.005, "half_tx_rad": 0.030, "half_ty_rad": 0.044,
}
_T_SPEC = {
    "pos_mode": "rect", "ang_mode": "box",
    "x_min_mm": -240.0, "x_max_mm": 260.0, "y_min_mm": 144.0, "y_max_mm": 250.0,
    "tx0_rad": -0.003, "ty0_rad": -0.035, "half_tx_rad": 0.052, "half_ty_rad": 0.032,
}
_B_SPEC = {
    "pos_mode": "rect", "ang_mode": "box",
    "x_min_mm": -240.0, "x_max_mm": 260.0, "y_min_mm": -296.0, "y_max_mm": -186.0,
    "tx0_rad": -0.003, "ty0_rad": 0.046, "half_tx_rad": 0.052, "half_ty_rad": 0.032,
}
_DEF_SPEC = {
    "pos_mode": "annulus", "ang_mode": "iso_gauss",
    "xpos_mm": 10.0, "ypos_mm": -21.0, "r_min_mm": 125.0, "r_max_mm": 260.0,
    "sigma_theta_rad": 0.045,
}
_EDGE_H_SPEC = {
    "pos_mode": "annulus", "ang_mode": "iso_gauss",
    "xpos_mm": 10.0, "ypos_mm": -21.0, "r_min_mm": 125.0, "r_max_mm": 215.0,
    "sigma_theta_rad": 0.032,
}

S230_MFIS_STRATA_SPEC: tuple[dict[str, Any], ...] = (
    {"stratum_id": 0, "name": "S0_HL_L1", "units": 6, "e_band": 0, "zpos_mm": -3200.0, "min_e_gev": 25.0, "max_e_gev": 55.0, **_HL_SPEC},
    {"stratum_id": 1, "name": "S1_HR_L1", "units": 6, "e_band": 0, "zpos_mm": -3200.0, "min_e_gev": 25.0, "max_e_gev": 55.0, **_HR_SPEC},
    {"stratum_id": 2, "name": "S2_T_L1", "units": 3, "e_band": 0, "zpos_mm": -3200.0, "min_e_gev": 25.0, "max_e_gev": 55.0, **_T_SPEC},
    {"stratum_id": 3, "name": "S3_B_L1", "units": 3, "e_band": 0, "zpos_mm": -3200.0, "min_e_gev": 25.0, "max_e_gev": 55.0, **_B_SPEC},
    {"stratum_id": 4, "name": "S4_DEF_L1", "units": 6, "e_band": 0, "zpos_mm": -3200.0, "min_e_gev": 25.0, "max_e_gev": 55.0, **_DEF_SPEC},
    {"stratum_id": 5, "name": "S5_HL_L2", "units": 7, "e_band": 1, "zpos_mm": -3200.0, "min_e_gev": 55.0, "max_e_gev": 100.0, **_HL_SPEC},
    {"stratum_id": 6, "name": "S6_HR_L2", "units": 7, "e_band": 1, "zpos_mm": -3200.0, "min_e_gev": 55.0, "max_e_gev": 100.0, **_HR_SPEC},
    {"stratum_id": 7, "name": "S7_T_L2", "units": 3, "e_band": 1, "zpos_mm": -3200.0, "min_e_gev": 55.0, "max_e_gev": 100.0, **_T_SPEC},
    {"stratum_id": 8, "name": "S8_B_L2", "units": 3, "e_band": 1, "zpos_mm": -3200.0, "min_e_gev": 55.0, "max_e_gev": 100.0, **_B_SPEC},
    {"stratum_id": 9, "name": "S9_DEF_L2", "units": 6, "e_band": 1, "zpos_mm": -3200.0, "min_e_gev": 55.0, "max_e_gev": 100.0, **_DEF_SPEC},
    {"stratum_id": 10, "name": "S10_EDGE_H", "units": 4, "e_band": 2, "zpos_mm": -3200.0, "min_e_gev": 100.0, "max_e_gev": 2000.0, **_EDGE_H_SPEC},
    {"stratum_id": 11, "name": "S11_DEF_H", "units": 6, "e_band": 2, "zpos_mm": -3200.0, "min_e_gev": 100.0, "max_e_gev": 2000.0, **_DEF_SPEC},
)


def _write_atomic(path: Path, text: str, *, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp_{path.name}_{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    if mode is not None:
        tmp.chmod(mode)
    os.replace(tmp, path)


def pick_s230_schedd(requested: str, preferred: str, max_duty: float = MAX_SCHEDD_DUTY) -> str:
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
        if (
            cand in table
            and cand not in excl_low
            and table[cand][0] >= 0.0
            and table[cand][1] >= 0.0
            and 0.0 <= table[cand][2] < max_duty
        ):
            return cand
    cands = sorted(
        (idle + 0.25 * run, duty, name)
        for name, (idle, run, duty) in table.items()
        if re.fullmatch(r"bigbird\d+\.cern\.ch", name)
        and name not in excl_low
        and name.split(".", 1)[0] not in excl_short
        and idle >= 0.0
        and run >= 0.0
        and 0.0 <= duty < max_duty
    )
    if not cands:
        raise RuntimeError(f"FAIL-CLOSED SCHEDD CHECK: no healthy non-excluded schedd (duty < {max_duty:.2f})")
    return cands[0][2]


def assert_unblinded_data_run(run: int, label: str) -> None:
    if run <= 0 or run > MAX_UNBLINDED_RUN_2224 or run == EXCLUDED_RUN_8248:
        raise RuntimeError(
            f"BLINDING VIOLATION in {label}: run={run} forbidden "
            f"(requires 1 <= run <= {MAX_UNBLINDED_RUN_2224}, run != {EXCLUDED_RUN_8248})"
        )


def assert_mc_only_s230_job(job: dict[str, Any]) -> None:
    run = int(job["run"])
    if job.get("is_mc") is not True or run not in ALLOWED_MC_RUNS:
        raise RuntimeError(f"BLINDING VIOLATION in {job.get('job_id')!r}: is_mc={job.get('is_mc')} run={run}")
    if str(job.get("geom", "")) not in ALLOWED_MC_GEOMS or int(job.get("nevents", 0)) <= 0 or int(job.get("segment", -1)) < 0:
        raise RuntimeError(f"Invalid S230 MC job spec: {job.get('job_id')!r}")
    for k, v in job.items():
        if isinstance(v, str):
            assert_no_forbidden_tokens(v, f"{job.get('job_id')}.{k}")


# ---------------------------------------------------------------------------
# 2. Extended 3D Halbach Field Map Builder (`--build-fieldmap` & `--probe-fieldmap`)
# ---------------------------------------------------------------------------

def _apply_collar_bc(arr: Any, robin_x: Any, robin_y: Any, pad: int) -> None:
    # Outer Robin BC: (B_outer - B_adj)/h + (2/r)*B_outer = 0 => B_outer = B_adj / (1 + 2*h/r)
    arr[0, :, :] = arr[1, :, :] * robin_x[:, None]
    arr[-1, :, :] = arr[-2, :, :] * robin_x[:, None]
    arr[:, 0, :] = arr[:, 1, :] * robin_y[:, None]
    arr[:, -1, :] = arr[:, -2, :] * robin_y[:, None]
    # Neumann dB/dz = 0 on exterior collar z faces only (preserve interior 12:93 x 12:93)
    arr[:pad, :, 0] = arr[:pad, :, 1]
    arr[:pad, :, -1] = arr[:pad, :, -2]
    arr[-pad:, :, 0] = arr[-pad:, :, 1]
    arr[-pad:, :, -1] = arr[-pad:, :, -2]
    arr[pad:-pad, :pad, 0] = arr[pad:-pad, :pad, 1]
    arr[pad:-pad, :pad, -1] = arr[pad:-pad, :pad, -2]
    arr[pad:-pad, -pad:, 0] = arr[pad:-pad, -pad:, 1]
    arr[pad:-pad, -pad:, -1] = arr[pad:-pad, -pad:, -2]


def _rb_sor_collar_3d(
    u: Any,
    rhs: Any | None,
    *,
    pad: int,
    n_iter: int,
    omega: float,
    robin_x: Any | None,
    robin_y: Any | None,
    dirichlet_outer_zero: bool,
    h2_over_6: float = 0.0,
) -> None:
    """Vectorized Red-Black SOR over the 4 non-overlapping exterior collar slabs."""
    nx, ny, nz = u.shape
    slabs = (
        (1, pad, 1, ny - 1),
        (nx - pad, nx - 1, 1, ny - 1),
        (pad, nx - pad, 1, pad),
        (pad, nx - pad, ny - pad, ny - 1),
    )
    om1 = 1.0 - omega
    inv6 = 1.0 / 6.0
    for _ in range(n_iter):
        for parity in (0, 1):
            for x0, x1, y0, y1 in slabs:
                for dx in (0, 1):
                    xs = slice(x0 + dx, x1, 2)
                    if x0 + dx >= x1:
                        continue
                    for dy in (0, 1):
                        ys = slice(y0 + dy, y1, 2)
                        if y0 + dy >= y1:
                            continue
                        z0 = 1 + ((x0 + dx + y0 + dy + 1 + parity) & 1)
                        zs = slice(z0, nz - 1, 2)
                        xm = slice(x0 + dx - 1, x1 - 1, 2)
                        xp = slice(x0 + dx + 1, x1 + 1, 2)
                        ym = slice(y0 + dy - 1, y1 - 1, 2)
                        yp = slice(y0 + dy + 1, y1 + 1, 2)
                        zm = slice(z0 - 1, nz - 2, 2)
                        zp = slice(z0 + 1, nz, 2)
                        avg = (
                            u[xm, ys, zs] + u[xp, ys, zs]
                            + u[xs, ym, zs] + u[xs, yp, zs]
                            + u[xs, ys, zm] + u[xs, ys, zp]
                        ) * inv6
                        if rhs is not None:
                            avg = avg - h2_over_6 * rhs[xs, ys, zs]
                        u[xs, ys, zs] = om1 * u[xs, ys, zs] + omega * avg
        if dirichlet_outer_zero:
            u[0, :, :] = 0.0
            u[-1, :, :] = 0.0
            u[:, 0, :] = 0.0
            u[:, -1, :] = 0.0
            u[:pad, :, 0] = u[:pad, :, 1]
            u[:pad, :, -1] = u[:pad, :, -2]
            u[-pad:, :, 0] = u[-pad:, :, 1]
            u[-pad:, :, -1] = u[-pad:, :, -2]
            u[pad:-pad, :pad, 0] = u[pad:-pad, :pad, 1]
            u[pad:-pad, :pad, -1] = u[pad:-pad, :pad, -2]
            u[pad:-pad, -pad:, 0] = u[pad:-pad, -pad:, 1]
            u[pad:-pad, -pad:, -1] = u[pad:-pad, -pad:, -2]
        else:
            _apply_collar_bc(u, robin_x, robin_y, pad)


def build_extended_fieldmap(cache_dir: Path, input_root: Path = CVMFS_FIELDMAP_V2) -> dict[str, Any]:
    """Build 105x105x861 FaserFieldTable_v2_ext260.root + DATAPATH override (Env A)."""
    import numpy as np  # lazy Env A import
    import ROOT  # lazy Env A import
    from array import array

    t0 = time.monotonic()
    if not input_root.is_file():
        raise FileNotFoundError(f"Missing input CVMFS field map: {input_root}")

    fin = ROOT.TFile.Open(str(input_root), "READ")
    if not fin or fin.IsZombie():
        raise RuntimeError(f"Cannot open {input_root}")
    try:
        tin = fin.Get("BFieldMap")
        if not tin or int(tin.GetEntries()) != 1:
            raise RuntimeError(f"Unexpected BFieldMap TTree in {input_root}")
        tin.GetEntry(0)
        nx0, ny0, nz0, nf0 = int(tin.nmeshx), int(tin.nmeshy), int(tin.nmeshz), int(tin.nfield)
        bscale = float(tin.bscale)
        zone_id = int(tin.id)
        if (nx0, ny0, nz0, nf0) != (81, 81, 861, 81 * 81 * 861):
            raise RuntimeError(f"Unexpected v2.root dims: {(nx0, ny0, nz0, nf0)}")
        meshx_in = np.frombuffer(tin.meshx, dtype=np.float64, count=nx0).copy()
        meshy_in = np.frombuffer(tin.meshy, dtype=np.float64, count=ny0).copy()
        meshz_in = np.frombuffer(tin.meshz, dtype=np.float64, count=nz0).copy()
        fx_in = np.frombuffer(tin.fieldx, dtype=np.int16, count=nf0).reshape(nx0, ny0, nz0).copy()
        fy_in = np.frombuffer(tin.fieldy, dtype=np.int16, count=nf0).reshape(nx0, ny0, nz0).copy()
        fz_in = np.frombuffer(tin.fieldz, dtype=np.int16, count=nf0).reshape(nx0, ny0, nz0).copy()
    finally:
        fin.Close()

    h = 5.0
    pad = 12
    nx, ny, nz = 105, 105, nz0
    nfield = nx * ny * nz
    meshx = np.linspace(-260.0, 260.0, nx, dtype=np.float64)
    meshy = np.linspace(-260.0, 260.0, ny, dtype=np.float64)
    meshz = meshz_in.copy()
    if np.max(np.abs(meshx[pad:-pad] - meshx_in)) > 1e-9 or np.max(np.abs(meshy[pad:-pad] - meshy_in)) > 1e-9:
        raise RuntimeError("Extended meshx/meshy does not align with v2.root interior")
    if np.max(np.abs(np.diff(meshz) - h)) > 1e-6:
        raise RuntimeError("Non-uniform meshz in v2.root; expected 5.0 mm step")

    # Initialize working FP64 arrays (Tesla = short * 1e-4 since bscale=1e-7 kT = 1e-4 T)
    scale_to_t = bscale * 1.0e3  # 1e-7 kT -> 1e-4 T
    bx = np.zeros((nx, ny, nz), dtype=np.float64)
    by = np.zeros((nx, ny, nz), dtype=np.float64)
    bz = np.zeros((nx, ny, nz), dtype=np.float64)
    bx[pad:-pad, pad:-pad, :] = fx_in.astype(np.float64) * scale_to_t
    by[pad:-pad, pad:-pad, :] = fy_in.astype(np.float64) * scale_to_t
    bz[pad:-pad, pad:-pad, :] = fz_in.astype(np.float64) * scale_to_t

    # Smooth dipole r^-2 initialization on exterior collar via radial projection to |x|,|y|=200
    xg, yg = np.meshgrid(meshx, meshy, indexing="ij")
    max_xy = np.maximum(np.abs(xg), np.abs(yg))
    ext_mask = max_xy > 200.0
    ex_i, ex_j = np.nonzero(ext_mask)
    x_e, y_e = xg[ex_i, ex_j], yg[ex_i, ex_j]
    s_proj = 200.0 / max_xy[ex_i, ex_j]
    xb, yb = x_e * s_proj, y_e * s_proj
    ux = np.clip((xb + 200.0) / h, 0.0, nx0 - 1.0 - 1e-9)
    uy = np.clip((yb + 200.0) / h, 0.0, ny0 - 1.0 - 1e-9)
    ix0, iy0 = np.floor(ux).astype(np.int64), np.floor(uy).astype(np.int64)
    tx, ty = (ux - ix0)[:, None], (uy - iy0)[:, None]
    w00 = (1.0 - tx) * (1.0 - ty)
    w10 = tx * (1.0 - ty)
    w01 = (1.0 - tx) * ty
    w11 = tx * ty
    decay = (s_proj * s_proj)[:, None]
    for arr, fin_arr in ((bx, fx_in), (by, fy_in), (bz, fz_in)):
        f_t = fin_arr.astype(np.float64) * scale_to_t
        b_bnd = (
            w00 * f_t[ix0, iy0, :]
            + w10 * f_t[ix0 + 1, iy0, :]
            + w01 * f_t[ix0, iy0 + 1, :]
            + w11 * f_t[ix0 + 1, iy0 + 1, :]
        )
        arr[ex_i, ex_j, :] = b_bnd * decay

    # Robin BC factors at x=+/-260 (function of y) and y=+/-260 (function of x)
    r_xface = np.hypot(260.0, meshy)
    r_yface = np.hypot(meshx, 260.0)
    robin_x = 1.0 / (1.0 + 2.0 * h / r_xface)
    robin_y = 1.0 / (1.0 + 2.0 * h / r_yface)

    # 1) Red-Black SOR solving 3D Laplace nabla^2 B = 0 on exterior collar
    for arr in (bx, by, bz):
        _apply_collar_bc(arr, robin_x, robin_y, pad)
        _rb_sor_collar_3d(
            arr, None, pad=pad, n_iter=45, omega=1.60,
            robin_x=robin_x, robin_y=robin_y, dirichlet_outer_zero=False,
        )

    # 2) Matching-stencil 2h divergence cleaning with harmonic seam anchoring at max(|x|,|y|)==205 mm
    #    Minimizes 0.5*sum(h*div_{2h} B)^2 + 0.5*lam_s*sum_{seam}(B_205 - B_laplace_205)^2
    #    (avoids L_h vs L_{2h} stencil mismatch and inner Dirichlet chi=0 boundary layer).
    slabs = (
        (1, pad, 1, ny - 1),
        (nx - pad, nx - 1, 1, ny - 1),
        (pad, nx - pad, 1, pad),
        (pad, nx - pad, ny - pad, ny - 1),
    )
    seam_ref = [
        (
            arr[pad - 1, pad:-pad, :].copy(),
            arr[nx - pad, pad:-pad, :].copy(),
            arr[pad:-pad, pad - 1, :].copy(),
            arr[pad:-pad, ny - pad, :].copy(),
        )
        for arr in (bx, by, bz)
    ]
    div_d = np.zeros((nx, ny, nz), dtype=np.float64)
    alpha_dc = 0.55
    lam_seam = 0.35
    for _ in range(35):
        div_d.fill(0.0)
        for x0, x1, y0, y1 in slabs:
            div_d[x0:x1, y0:y1, 1:-1] = 0.5 * (
                (bx[x0 + 1:x1 + 1, y0:y1, 1:-1] - bx[x0 - 1:x1 - 1, y0:y1, 1:-1])
                + (by[x0:x1, y0 + 1:y1 + 1, 1:-1] - by[x0:x1, y0 - 1:y1 - 1, 1:-1])
                + (bz[x0:x1, y0:y1, 2:] - bz[x0:x1, y0:y1, :-2])
            )
        step = 0.5 * alpha_dc
        for x0, x1, y0, y1 in slabs:
            bx[x0:x1, y0:y1, 1:-1] += step * (div_d[x0 + 1:x1 + 1, y0:y1, 1:-1] - div_d[x0 - 1:x1 - 1, y0:y1, 1:-1])
            by[x0:x1, y0:y1, 1:-1] += step * (div_d[x0:x1, y0 + 1:y1 + 1, 1:-1] - div_d[x0:x1, y0 - 1:y1 - 1, 1:-1])
            bz[x0:x1, y0:y1, 1:-1] += step * (div_d[x0:x1, y0:y1, 2:] - div_d[x0:x1, y0:y1, :-2])
        for arr, (s_w, s_e, s_s, s_n) in zip((bx, by, bz), seam_ref):
            arr[pad - 1, pad:-pad, :] = (1.0 - lam_seam) * arr[pad - 1, pad:-pad, :] + lam_seam * s_w
            arr[nx - pad, pad:-pad, :] = (1.0 - lam_seam) * arr[nx - pad, pad:-pad, :] + lam_seam * s_e
            arr[pad:-pad, pad - 1, :] = (1.0 - lam_seam) * arr[pad:-pad, pad - 1, :] + lam_seam * s_s
            arr[pad:-pad, ny - pad, :] = (1.0 - lam_seam) * arr[pad:-pad, ny - pad, :] + lam_seam * s_n
            _apply_collar_bc(arr, robin_x, robin_y, pad)

    # 3) Quantize to int16 and re-stamp exact v2 interior values (bit-identity == 0)
    inv_scale = 1.0 / scale_to_t  # 1e4
    fx_q = np.rint(bx * inv_scale).clip(-32767, 32767).astype(np.int16)
    fy_q = np.rint(by * inv_scale).clip(-32767, 32767).astype(np.int16)
    fz_q = np.rint(bz * inv_scale).clip(-32767, 32767).astype(np.int16)
    fx_q[pad:-pad, pad:-pad, :] = fx_in
    fy_q[pad:-pad, pad:-pad, :] = fy_in
    fz_q[pad:-pad, pad:-pad, :] = fz_in

    # 4) Write ROOT file matching FaserFieldMap.cxx:68-175 schema verbatim
    out_main = cache_dir / "MagneticFieldMaps" / "FaserFieldTable_v2_ext260.root"
    out_dp = cache_dir / "ext260_datapath" / "MagneticFieldMaps" / "FaserFieldTable_v2.root"
    out_main.parent.mkdir(parents=True, exist_ok=True)
    out_dp.parent.mkdir(parents=True, exist_ok=True)
    tmp_root = out_main.with_name(f".tmp_{out_main.name}_{os.getpid()}")

    fout = ROOT.TFile.Open(str(tmp_root), "RECREATE")
    if not fout or fout.IsZombie():
        raise RuntimeError(f"Cannot create {tmp_root}")
    try:
        tmap = ROOT.TTree("BFieldMap", "Extended 3D Halbach BFieldMap [-260,260] mm")
        a_id = array("i", [zone_id])
        a_xmin = array("d", [float(meshx[0])])
        a_xmax = array("d", [float(meshx[-1])])
        a_ymin = array("d", [float(meshy[0])])
        a_ymax = array("d", [float(meshy[-1])])
        a_zmin = array("d", [float(meshz[0])])
        a_zmax = array("d", [float(meshz[-1])])
        a_bscale = array("d", [bscale])
        a_nx = array("i", [nx])
        a_ny = array("i", [ny])
        a_nz = array("i", [nz])
        a_nf = array("i", [nfield])
        mx_buf = np.ascontiguousarray(meshx, dtype=np.float64)
        my_buf = np.ascontiguousarray(meshy, dtype=np.float64)
        mz_buf = np.ascontiguousarray(meshz, dtype=np.float64)
        fx_buf = np.ascontiguousarray(fx_q.ravel(), dtype=np.int16)
        fy_buf = np.ascontiguousarray(fy_q.ravel(), dtype=np.int16)
        fz_buf = np.ascontiguousarray(fz_q.ravel(), dtype=np.int16)

        tmap.Branch("id", a_id, "id/I")
        tmap.Branch("xmin", a_xmin, "xmin/D")
        tmap.Branch("xmax", a_xmax, "xmax/D")
        tmap.Branch("ymin", a_ymin, "ymin/D")
        tmap.Branch("ymax", a_ymax, "ymax/D")
        tmap.Branch("zmin", a_zmin, "zmin/D")
        tmap.Branch("zmax", a_zmax, "zmax/D")
        tmap.Branch("bscale", a_bscale, "bscale/D")
        tmap.Branch("nmeshx", a_nx, "nmeshx/I")
        tmap.Branch("nmeshy", a_ny, "nmeshy/I")
        tmap.Branch("nmeshz", a_nz, "nmeshz/I")
        tmap.Branch("nfield", a_nf, "nfield/I")
        tmap.Branch("meshx", mx_buf, "meshx[nmeshx]/D")
        tmap.Branch("meshy", my_buf, "meshy[nmeshy]/D")
        tmap.Branch("meshz", mz_buf, "meshz[nmeshz]/D")
        tmap.Branch("fieldx", fx_buf, "fieldx[nfield]/S")
        tmap.Branch("fieldy", fy_buf, "fieldy[nfield]/S")
        tmap.Branch("fieldz", fz_buf, "fieldz[nfield]/S")
        tmap.Fill()

        tsize = ROOT.TTree("BFieldMapSize", "Buffer sizes for BFieldMap")
        u_nx = array("I", [nx])
        u_ny = array("I", [ny])
        u_nz = array("I", [nz])
        u_nf = array("I", [nfield])
        tsize.Branch("maxmeshx", u_nx, "maxmeshx/i")
        tsize.Branch("maxmeshy", u_ny, "maxmeshy/i")
        tsize.Branch("maxmeshz", u_nz, "maxmeshz/i")
        tsize.Branch("maxfield", u_nf, "maxfield/i")
        tsize.Fill()

        fout.Write("", ROOT.TObject.kOverwrite)
    finally:
        fout.Close()

    os.replace(tmp_root, out_main)
    tmp_dp = out_dp.with_name(f".tmp_{out_dp.name}_{os.getpid()}")
    shutil.copy2(out_main, tmp_dp)
    os.replace(tmp_dp, out_dp)

    # 5) Round-trip readback & Gates 1-3 verification
    fchk = ROOT.TFile.Open(str(out_dp), "READ")
    if not fchk or fchk.IsZombie():
        raise RuntimeError(f"Round-trip open failed: {out_dp}")
    try:
        tchk = fchk.Get("BFieldMap")
        tchk.GetEntry(0)
        rx = np.frombuffer(tchk.fieldx, dtype=np.int16, count=nfield).reshape(nx, ny, nz).copy()
        ry = np.frombuffer(tchk.fieldy, dtype=np.int16, count=nfield).reshape(nx, ny, nz).copy()
        rz = np.frombuffer(tchk.fieldz, dtype=np.int16, count=nfield).reshape(nx, ny, nz).copy()
    finally:
        fchk.Close()

    max_diff_inner = int(
        max(
            np.max(np.abs(rx[pad:-pad, pad:-pad, :].astype(np.int32) - fx_in.astype(np.int32))),
            np.max(np.abs(ry[pad:-pad, pad:-pad, :].astype(np.int32) - fy_in.astype(np.int32))),
            np.max(np.abs(rz[pad:-pad, pad:-pad, :].astype(np.int32) - fz_in.astype(np.int32))),
        )
    )
    rx_t, ry_t, rz_t = rx.astype(np.float64) * scale_to_t, ry.astype(np.float64) * scale_to_t, rz.astype(np.float64) * scale_to_t

    # Gate 2: 200 -> 205 mm seam jump across all 4 boundary faces
    seam_jumps = []
    for arr_t in (rx_t, ry_t, rz_t):
        seam_jumps.extend(
            [
                np.abs(arr_t[pad - 1, pad:-pad, :] - arr_t[pad, pad:-pad, :]),
                np.abs(arr_t[nx - pad, pad:-pad, :] - arr_t[nx - pad - 1, pad:-pad, :]),
                np.abs(arr_t[pad:-pad, pad - 1, :] - arr_t[pad:-pad, pad, :]),
                np.abs(arr_t[pad:-pad, ny - pad, :] - arr_t[pad:-pad, ny - pad - 1, :]),
            ]
        )
    all_seam = np.concatenate([s.ravel() for s in seam_jumps])
    max_seam_jump_t = float(np.max(all_seam))
    p99_seam_jump_t = float(np.percentile(all_seam, 99.0))

    # Gate 3: exterior RMS |div B| * dx < 3e-3 T (central diff on interior collar nodes)
    div_vals = []
    for x0, x1, y0, y1 in slabs:
        d = 0.5 * (
            (rx_t[x0 + 1:x1 + 1, y0:y1, 1:-1] - rx_t[x0 - 1:x1 - 1, y0:y1, 1:-1])
            + (ry_t[x0:x1, y0 + 1:y1 + 1, 1:-1] - ry_t[x0:x1, y0 - 1:y1 - 1, 1:-1])
            + (rz_t[x0:x1, y0:y1, 2:] - rz_t[x0:x1, y0:y1, :-2])
        )
        div_vals.append(d.ravel())
    div_all = np.concatenate(div_vals)
    rms_div_dx_t = float(np.sqrt(np.mean(div_all * div_all)))
    max_div_dx_t = float(np.max(np.abs(div_all)))

    # Reference check at D0 midplane (x=205, y=0, z=-812.3 mm)
    iz_d0 = int(np.argmin(np.abs(meshz - (-812.3))))
    ix_205 = int(np.argmin(np.abs(meshx - 205.0)))
    iy_0 = int(np.argmin(np.abs(meshy - 0.0)))
    bx_205_d0 = float(rx_t[ix_205, iy_0, iz_d0])
    bx_200_d0 = float(rx_t[ix_205 - 1, iy_0, iz_d0])

    gate1_ok = max_diff_inner == 0
    gate2_ok = (p99_seam_jump_t < 0.04) and (max_seam_jump_t < 0.085)
    gate3_ok = rms_div_dx_t < 3.0e-3
    gate_d0_ok = abs(bx_205_d0) > 0.35

    audit: dict[str, Any] = {
        "config_version": CONFIG_VERSION,
        "input_v2_root": str(input_root),
        "output_ext260_root": str(out_main),
        "output_datapath_root": str(out_dp),
        "size_mb": round(out_main.stat().st_size / 1048576.0, 4),
        "dims": [nx, ny, nz],
        "nfield": nfield,
        "bounds_mm": {"xmin": float(meshx[0]), "xmax": float(meshx[-1]), "ymin": float(meshy[0]), "ymax": float(meshy[-1]), "zmin": float(meshz[0]), "zmax": float(meshz[-1])},
        "bscale": bscale,
        "gate1_bit_identity_max_diff_short": max_diff_inner,
        "gate1_passed": gate1_ok,
        "gate2_max_seam_jump_T": round(max_seam_jump_t, 6),
        "gate2_p99_seam_jump_T": round(p99_seam_jump_t, 6),
        "gate2_passed": gate2_ok,
        "gate3_rms_divB_dx_T": round(rms_div_dx_t, 6),
        "gate3_max_divB_dx_T": round(max_div_dx_t, 6),
        "gate3_passed": gate3_ok,
        "bx_200_0_m812p3_T": round(bx_200_d0, 6),
        "bx_205_0_m812p3_T": round(bx_205_d0, 6),
        "gate_d0_passed": gate_d0_ok,
        "passed_build_gates": bool(gate1_ok and gate2_ok and gate3_ok and gate_d0_ok),
        "wall_s": round(time.monotonic() - t0, 3),
    }
    audit_path = cache_dir / "v2_ext260_audit.json"
    _write_atomic(audit_path, json.dumps(audit, indent=2) + "\n")
    print(
        f"[build-fieldmap] {out_main} ({audit['size_mb']:.2f} MB) wall={audit['wall_s']:.2f}s "
        f"diff={max_diff_inner} seam_p99={p99_seam_jump_t:.4f}T seam_max={max_seam_jump_t:.4f}T "
        f"rms_div={rms_div_dx_t:.5f}T Bx(205,0,-812.3)={bx_205_d0:+.4f}T passed={audit['passed_build_gates']}"
    )
    if not audit["passed_build_gates"]:
        raise RuntimeError(f"Field map build gates FAILED: {json.dumps(audit)}")
    return audit


FIELD_PROBE_PY_SRC = r'''#!/usr/bin/env python3
"""Env C Athena probe verifying DATAPATH prepend resolves ext260 & B(205,0,-812.3)."""
from __future__ import annotations
import json, os, sys
from pathlib import Path


def main() -> int:
    expected_dp = os.path.realpath(sys.argv[1])
    out_json = Path(sys.argv[2])
    import cppyy
    import ROOT
    ROOT.gSystem.Load("libPathResolver.so")
    ROOT.gSystem.Load("libMagFieldElements.so")
    cppyy.include("PathResolver/PathResolver.h")
    cppyy.include("MagFieldElements/FaserFieldMap.h")
    cppyy.include("MagFieldElements/FaserFieldCache.h")
    cppyy.cppdef(r"""
#include <array>
std::array<double, 3> s230_eval_field(MagField::FaserFieldCache& c, double x, double y, double z) {
    double xyz[3] = {x, y, z};
    double b[3] = {0.0, 0.0, 0.0};
    c.getField(xyz, b);
    return {b[0], b[1], b[2]};
}
""")

    resolved = str(cppyy.gbl.PathResolver.find_file("MagneticFieldMaps/FaserFieldTable_v2.root", "DATAPATH"))
    resolved_real = os.path.realpath(resolved) if resolved else ""
    if resolved_real != expected_dp:
        raise RuntimeError(f"DATAPATH override failed: resolved={resolved_real!r} expected={expected_dp!r}")

    f = ROOT.TFile.Open(resolved, "READ")
    if not f or f.IsZombie():
        raise RuntimeError(f"Cannot open resolved map {resolved}")
    fmap = cppyy.gbl.MagField.FaserFieldMap()
    ok = bool(fmap.initializeMap(f))
    f.Close()
    if not ok:
        raise RuntimeError("FaserFieldMap::initializeMap returned false")

    cache = cppyy.gbl.MagField.FaserFieldCache(1.0, fmap)
    probes = {}
    for lbl, pt in (
        ("bore_d0", (0.0, 0.0, -812.3)),
        ("collar_x205_d0", (205.0, 0.0, -812.3)),
        ("collar_x250_d0", (250.0, 0.0, -812.3)),
        ("collar_y205_d0", (0.0, 205.0, -812.3)),
        ("collar_diag_200", (200.0, 200.0, -812.3)),
        ("outside_265", (265.0, 0.0, -812.3)),
    ):
        b_kt = cppyy.gbl.s230_eval_field(cache, float(pt[0]), float(pt[1]), float(pt[2]))
        probes[lbl] = [round(float(b_kt[0]) * 1000.0, 6), round(float(b_kt[1]) * 1000.0, 6), round(float(b_kt[2]) * 1000.0, 6)]

    bx_205 = probes["collar_x205_d0"][0]
    bx_bore = probes["bore_d0"][0]
    passed = (abs(bx_205) > 0.35) and (abs(bx_bore - (-0.5689)) < 0.01)
    res = {
        "athena_probe_resolved": resolved_real,
        "athena_probe_probes_T": probes,
        "athena_probe_passed": passed,
    }
    out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"[probe-fieldmap] resolved={resolved_real} Bx(205,0,-812.3)={bx_205:+.4f}T bore={bx_bore:+.4f}T passed={passed}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def probe_extended_fieldmap(cache_dir: Path) -> dict[str, Any]:
    """Run Env C Athena probe verifying DATAPATH prepend loads ext260."""
    dp_dir = cache_dir / "ext260_datapath"
    dp_file = dp_dir / "MagneticFieldMaps" / "FaserFieldTable_v2.root"
    if not dp_file.is_file():
        raise FileNotFoundError(f"Missing {dp_file}; run --build-fieldmap first.")
    probe_dir = cache_dir / ".probe_fieldmap"
    probe_dir.mkdir(parents=True, exist_ok=True)
    py_path = probe_dir / "probe_ext260.py"
    out_json = probe_dir / "probe_result.json"
    _write_atomic(py_path, FIELD_PROBE_PY_SRC, mode=0o755)
    sh_cmd = (
        f"set -euo pipefail; {ENV_UNSET_BLOCK}; "
        f"set --; set +eu; export ATLAS_LOCAL_ROOT_BASE=/cvmfs/atlas.cern.ch/repo/ATLASLocalRootBase; "
        f"cd {probe_dir}; "
        f"source ${{ATLAS_LOCAL_ROOT_BASE}}/user/atlasLocalSetup.sh --quiet > probe_env.log 2>&1; "
        f"source ${{AtlasSetup}}/scripts/asetup.sh --input={ASETUP_FASER} Athena,24.0.41 >> probe_env.log 2>&1; "
        f"source {TIER3_CALYPSO_RUN}/setup.sh >> probe_env.log 2>&1; "
        f"set -eu; "
        f"export DATAPATH={dp_dir}:$DATAPATH; "
        f"python3 {py_path} {dp_file} {out_json}"
    )
    subprocess.run(["/bin/bash", "-c", sh_cmd], check=True)
    probe = json.loads(out_json.read_text(encoding="utf-8"))
    audit_path = cache_dir / "v2_ext260_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.is_file() else {}
    audit.update(probe)
    audit["passed_all_gates"] = bool(audit.get("passed_build_gates", False) and probe.get("athena_probe_passed", False))
    _write_atomic(audit_path, json.dumps(audit, indent=2) + "\n")
    shutil.rmtree(probe_dir, ignore_errors=True)
    return audit


# ---------------------------------------------------------------------------
# 3. Mode A (`forensic_scan`): Target Builder & Embedded Worker
# ---------------------------------------------------------------------------

def _resolve_job_lists_dir(override: str) -> Path:
    if override:
        p = Path(override).expanduser()
        if p.is_dir() and any(p.glob("*.files.txt")):
            return p
        raise FileNotFoundError(f"--job-lists-dir has no *.files.txt: {p}")
    for cand in JOB_LISTS_SEARCH_DIRS:
        if cand.is_dir() and any(cand.glob("*.files.txt")):
            return cand
    raise FileNotFoundError(f"Could not find data2224_unblind job_lists in {JOB_LISTS_SEARCH_DIRS}")


def _load_phys_files_by_run(job_lists_dir: Path) -> dict[int, list[str]]:
    by_run: dict[int, set[str]] = {}
    rx_run = re.compile(r"/(\d{6})/Faser-Physics-(\d{6})-")
    for ftxt in sorted(job_lists_dir.glob("*.files.txt")):
        for raw in ftxt.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            m = rx_run.search(line)
            if not m:
                continue
            run_id = int(m.group(2))
            if run_id > MAX_UNBLINDED_RUN_2224:
                raise RuntimeError(f"BLINDING ABORT: job_lists contains run={run_id} > {MAX_UNBLINDED_RUN_2224}: {line}")
            by_run.setdefault(run_id, set()).add(line)
    return {r: sorted(ps) for r, ps in by_run.items()}


def select_forensic_targets(ledger_root: Path, *, seed: int = 230) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Select exact [95,100) + [100,105) union(red30,raw30) + 50 ctrl [0,95) red30 from t_ben_prd_ledger."""
    import ROOT  # lazy Env A import

    if not ledger_root.is_file():
        raise FileNotFoundError(f"Missing s228_data2224_merged.root: {ledger_root}")
    f = ROOT.TFile.Open(str(ledger_root), "READ")
    if not f or f.IsZombie():
        raise RuntimeError(f"Cannot open {ledger_root}")
    try:
        t = f.Get("t_ben_prd_ledger")
        if not t:
            raise RuntimeError(f"Missing TTree 't_ben_prd_ledger' in {ledger_root}")
        n = int(t.GetEntries())
        ctrl_pool: list[dict[str, Any]] = []
        shell_rows: list[dict[str, Any]] = []
        seen_keys: set[tuple[int, int]] = set()
        n_red30 = {0: 0, 1: 0, 2: 0}
        n_raw30 = {0: 0, 1: 0, 2: 0}
        for i in range(n):
            t.GetEntry(i)
            run = int(t.run)
            if run > MAX_UNBLINDED_RUN_2224:
                raise RuntimeError(f"BLINDING ABORT: t_ben_prd_ledger entry {i} has run={run} > {MAX_UNBLINDED_RUN_2224}")
            sm = int(t.sel_mask)
            if run == EXCLUDED_RUN_8248 or (sm & (1 << 12)) != 0:
                continue
            rm, ri, rv, th, pz = float(t.r_max), float(t.r_ift), float(t.r_vn), float(t.theta), float(t.pz0)
            q0r, q1r = float(t.q0_raw), float(t.q1_raw)
            q0d, q1d = float(t.q0_red), float(t.q1_red)
            if not (all(math.isfinite(x) for x in (rm, ri, rv, th, pz)) and ri < 95.0 and rv < 120.0 and th < 25.0 and pz > 100.0):
                continue
            is_red30 = 1 if (sm & ((1 << 3) | (1 << 9))) != 0 else 0
            raw30_flag = (math.isfinite(q0r) and q0r < 30.0 and math.isfinite(q1r) and q1r < 30.0)
            is_raw30 = 1 if ((sm & (1 << 10)) != 0 or (is_red30 == 1 and raw30_flag)) else 0
            if not (is_red30 or is_raw30):
                continue
            if 0.0 <= rm < 95.0:
                reg = 0
            elif 95.0 <= rm < 100.0:
                reg = 1
            elif 100.0 <= rm < 105.0:
                reg = 2
            else:
                continue
            ev = int(t.event_id)
            key = (run, ev)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            n_red30[reg] += is_red30
            n_raw30[reg] += is_raw30
            p_raw = t.period_id
            per_id = ord(p_raw) if isinstance(p_raw, (str, bytes)) else int(p_raw)
            row = {
                "run": run, "event_id": ev, "period_id": per_id, "region_tag": reg,
                "is_red30": is_red30, "is_raw30": is_raw30, "aux_ok": 1 if (sm & (1 << 13)) != 0 else 0,
                "sel_mask": sm, "ledger_pz0": pz, "ledger_theta": th, "ledger_r_max": rm,
                "ledger_r_ift": ri, "ledger_r_vn": rv, "ledger_q0_raw": q0r, "ledger_q1_raw": q1r,
                "ledger_q0_red": q0d, "ledger_q1_red": q1d,
            }
            if reg in (1, 2):
                shell_rows.append(row)
            elif is_red30 == 1:
                ctrl_pool.append(row)
    finally:
        f.Close()

    if n_red30[1] != 48:
        raise RuntimeError(f"LEDGER ASSERTION FAILED: [95,100) red30={n_red30[1]} (expected 48)")
    if n_red30[2] != 107:
        raise RuntimeError(f"LEDGER ASSERTION FAILED: [100,105) red30={n_red30[2]} (expected 107)")
    if len(ctrl_pool) < 50:
        raise RuntimeError(f"LEDGER ASSERTION FAILED: [0,95) red30 pool={len(ctrl_pool)} < 50")

    ctrl_pool.sort(key=lambda r: (r["run"], r["event_id"]))
    rng = random.Random(seed)
    ctrl_sel = sorted(rng.sample(ctrl_pool, 50), key=lambda r: (r["run"], r["event_id"]))
    targets = sorted(ctrl_sel + shell_rows, key=lambda r: (r["region_tag"], r["run"], r["event_id"]))
    counts = {
        "ctrl_0_95_pool_red30": len(ctrl_pool),
        "ctrl_0_95_selected": len(ctrl_sel),
        "shell_95_100_red30": n_red30[1],
        "shell_95_100_raw30": n_raw30[1],
        "shell_100_105_red30": n_red30[2],
        "shell_100_105_raw30": n_raw30[2],
        "total_targets": len(targets),
    }
    return targets, counts


def build_forensic_jobs(
    ledger_root: Path, job_lists_dir: Path, *, is_canary: bool, n_jobs: int = 20
) -> tuple[list[dict[str, Any]], dict[str, int], str]:
    targets, counts = select_forensic_targets(ledger_root, seed=230)
    phys_by_run = _load_phys_files_by_run(job_lists_dir)

    by_run: dict[int, list[dict[str, Any]]] = {}
    for row in targets:
        r = int(row["run"])
        assert_unblinded_data_run(r, "forensic_target")
        if r not in phys_by_run or not phys_by_run[r]:
            raise RuntimeError(f"Target run {r:06d} not found in job_lists {job_lists_dir}")
        by_run.setdefault(r, []).append(row)

    if is_canary:
        # Pick 1x2022, 1x2023, 1x2024 target (preferring region_tag==2, is_red30==1)
        era_picks: list[dict[str, Any]] = []
        for elo, ehi, elbl in ((1, 9999, "2022"), (10000, 13999, "2023"), (14000, MAX_UNBLINDED_RUN_2224, "2024")):
            cands = [t for t in targets if elo <= t["run"] <= ehi]
            cands.sort(key=lambda x: (-int(x["region_tag"] == 2), -int(x["is_red30"]), x["run"], x["event_id"]))
            if not cands:
                raise RuntimeError(f"No forensic target found for canary era {elbl}")
            era_picks.append(cands[0])
        runs_map = {str(t["run"]): phys_by_run[int(t["run"])] for t in era_picks}
        job: dict[str, Any] = {
            "job_id": "canary_forensic_3yr",
            "mode": "forensic_scan",
            "config_version": CONFIG_VERSION,
            "is_canary": True,
            "targets": era_picks,
            "phys_files_by_run": runs_map,
            "n_targets": len(era_picks),
        }
        job["config_hash"] = compute_job_config_hash(job)
        thash = hashlib.sha256(json.dumps(era_picks, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
        return [job], counts, thash

    # Greedy load-balanced bin packing of runs by PHYS file count into ~n_jobs
    run_items = sorted(by_run.items(), key=lambda kv: (-len(phys_by_run[kv[0]]), kv[0]))
    nbins = max(1, min(int(n_jobs), len(run_items)))
    bins: list[list[tuple[int, list[dict[str, Any]]]]] = [[] for _ in range(nbins)]
    loads = [0] * nbins
    for r, rows in run_items:
        bi = min(range(nbins), key=lambda k: (loads[k], k))
        bins[bi].append((r, rows))
        loads[bi] += len(phys_by_run[r])

    jobs: list[dict[str, Any]] = []
    for idx, bucket in enumerate(bins):
        if not bucket:
            continue
        tlist = sorted((row for _, rows in bucket for row in rows), key=lambda x: (x["run"], x["event_id"]))
        rmap = {str(r): phys_by_run[r] for r, _ in bucket}
        j: dict[str, Any] = {
            "job_id": f"forensic_j{idx:02d}",
            "mode": "forensic_scan",
            "config_version": CONFIG_VERSION,
            "is_canary": False,
            "targets": tlist,
            "phys_files_by_run": rmap,
            "n_targets": len(tlist),
        }
        j["config_hash"] = compute_job_config_hash(j)
        jobs.append(j)
    thash = hashlib.sha256(json.dumps(targets, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
    return jobs, counts, thash


FORENSIC_WORKER_PY_SRC = r'''#!/usr/bin/env python3
"""Env C (Athena,24.0.41) worker: PHYS forensic snapshot + xAOD binary-search locator."""
from __future__ import annotations
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"
import argparse, csv, json, math, re, time
from array import array
from pathlib import Path
import ROOT

MEV_TO_GEV = 1.0e-3
SENTINEL = 1.0e5
NAN = float("nan")
MAX_UNBLINDED_RUN = 17230
MAX_DIST_COLL = 3564
K_ST1, K_ST2, K_ST3 = 0x03F000, 0x000FC0, 0x00003F
SEG_Z_WINDOWS = ((-2100.0, -1700.0), (-150.0, 250.0), (1050.0, 1450.0), (2250.0, 2650.0))

EXTRAP_PLANES = (
    ("vn", "VetoNu"),
    ("v1", "VetoStation1"),
    ("v2", "VetoStation2"),
    ("trig", "Trig"),
    ("ps1", "Preshower1"),
    ("ps2", "Preshower2"),
    ("calo", "Calo"),
)

TSV_COLS = [
    "run", "event_id", "period_id", "region_tag", "is_red30", "is_raw30", "aux_ok", "sel_mask",
    "dist_coll", "longTracks", "n_track_segments", "phys_seg_lo", "phys_seg_hi", "phys_entry_idx",
    "xaod_seg", "xaod_entry_idx", "charge", "n_layers", "in_st0", "in_st1", "in_st2", "in_st3",
    "n_s0_sides", "hit_set", "prop_err", "n_clusters0", "n_clusters1", "n_clusters2", "n_clusters3",
    "pz0", "p0", "px0", "py0", "pz1", "p1", "chi2", "ndof", "chi2_ndf", "theta_mrad", "phi_rad",
    "r_max", "x_max", "y_max", "z_max", "r_ift", "r_vn",
    "q0_raw", "q1_raw", "q0_red", "q1_red", "ledger_q0_red", "ledger_q1_red",
    "v10_q_raw", "v11_q_raw", "v20_q", "v21_q", "tim_q_match", "ps0_q", "ps1_q",
    "calo_e_em_gev", "calo_q_sum", "phys_file", "xaod_file",
]


def _xrd(path: str) -> str:
    if path.startswith("/eos/experiment/"):
        return "root://eospublic.cern.ch/" + path
    return path


def _sf(t, b, pres, d=NAN):
    try:
        v = float(getattr(t, b)) if b in pres else d
        return v if math.isfinite(v) else d
    except Exception:
        return d


def _si(t, b, pres, d=0):
    try:
        return int(getattr(t, b)) if b in pres else d
    except Exception:
        return d


def _vf(vec, i, d=NAN, extrap=False):
    if vec is None or i < 0 or i >= len(vec):
        return d
    try:
        v = float(vec[i])
        return d if (not math.isfinite(v) or (extrap and abs(v) >= SENTINEL)) else v
    except Exception:
        return d


def _vi(vec, i, d=0):
    if vec is None or i < 0 or i >= len(vec):
        return d
    try:
        return int(vec[i])
    except Exception:
        return d


def _pack_vn_status(s0: int, s1: int) -> int:
    out, fatal = 0, (1 << 3) | (1 << 6) | (1 << 7) | (1 << 8)
    for bit, st in ((0, s0), (1, s1)):
        if st in (0, 512):
            out |= 1 << bit
        if st >= 0 and (st & (1 << 2)):
            out |= 1 << (2 + bit)
        if st >= 0 and (st & (1 << 4)):
            out |= 1 << (4 + bit)
        if st >= 0 and (st & ~0x3FF) == 0 and (st & fatal) == 0:
            out |= 1 << (6 + bit)
    return out


def _xaod_dir_and_list(run: int, seg_lo: int, seg_hi: int):
    if run < 10000:
        base = Path(f"/eos/experiment/faser/rec/2022/r0021/{run:06d}")
        pat = re.compile(rf"Faser-Physics-{run:06d}-(\d{{5}})-xAOD\.root$")
    elif run < 14000:
        base = Path(f"/eos/experiment/faser/rec/2023/r0021/{run:06d}")
        pat = re.compile(rf"Faser-Physics-{run:06d}-(\d{{5}})-xAOD\.root$")
    else:
        base = Path(f"/eos/experiment/faser/rec/2024/r0022/{run:06d}")
        pat = re.compile(rf"Faser-Physics-{run:06d}-(\d{{5}})-r0022-xAOD\.root$")
    all_segs = []
    if base.is_dir():
        for p in base.iterdir():
            m = pat.match(p.name)
            if m:
                all_segs.append((int(m.group(1)), str(p)))
    all_segs.sort(key=lambda x: x[0])
    in_rng = [x for x in all_segs if seg_lo <= x[0] <= seg_hi]
    return in_rng if in_rng else all_segs, all_segs


def _xaod_bounds(path: str, cache: dict):
    if path in cache:
        return cache[path]
    f = ROOT.TFile.Open(_xrd(path), "READ")
    if not f or f.IsZombie():
        cache[path] = None
        return None
    try:
        t = f.Get("CollectionTree")
        if not t or not t.GetBranch("EventInfoAux."):
            cache[path] = None
            return None
        n = int(t.GetEntries())
        if n <= 0:
            cache[path] = None
            return None
        t.SetBranchStatus("*", 0)
        t.SetBranchStatus("EventInfoAux.", 1)
        t.GetEntry(0)
        ev0 = int(getattr(t, "EventInfoAux.").eventNumber)
        t.GetEntry(n - 1)
        ev1 = int(getattr(t, "EventInfoAux.").eventNumber)
        cache[path] = (ev0, ev1, n)
        return cache[path]
    finally:
        f.Close()


def _xaod_bsearch_entry(path: str, target_ev: int) -> int:
    f = ROOT.TFile.Open(_xrd(path), "READ")
    if not f or f.IsZombie():
        return -1
    try:
        t = f.Get("CollectionTree")
        if not t or not t.GetBranch("EventInfoAux."):
            return -1
        n = int(t.GetEntries())
        if n <= 0:
            return -1
        t.SetBranchStatus("*", 0)
        t.SetBranchStatus("EventInfoAux.", 1)
        lo, hi = 0, n - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            t.GetEntry(mid)
            ev = int(getattr(t, "EventInfoAux.").eventNumber)
            if ev == target_ev:
                return mid
            if ev < target_ev:
                lo = mid + 1
            else:
                hi = mid - 1
        # Fallback local window scan near hi/lo if small non-monotonicity exists
        for idx in range(max(0, lo - 64), min(n, lo + 64)):
            t.GetEntry(idx)
            if int(getattr(t, "EventInfoAux.").eventNumber) == target_ev:
                return idx
        return -1
    finally:
        f.Close()


def _locate_xaod(run: int, target_ev: int, seg_lo: int, seg_hi: int, bcache: dict):
    in_rng, all_segs = _xaod_dir_and_list(run, seg_lo, seg_hi)
    for seg_list in (in_rng, all_segs):
        if not seg_list:
            continue
        lo, hi = 0, len(seg_list) - 1
        cand_idx = -1
        while lo <= hi:
            mid = (lo + hi) // 2
            b = _xaod_bounds(seg_list[mid][1], bcache)
            if b is None:
                lo = mid + 1
                continue
            ev0, ev1, _ = b
            lo_ev, hi_ev = (ev0, ev1) if ev0 <= ev1 else (ev1, ev0)
            if lo_ev <= target_ev <= hi_ev:
                cand_idx = mid
                break
            if target_ev < lo_ev:
                hi = mid - 1
            else:
                lo = mid + 1
        probe_indices = []
        if cand_idx >= 0:
            probe_indices.append(cand_idx)
        for off in (-1, 1, 0, -2, 2):
            j = (cand_idx if cand_idx >= 0 else lo) + off
            if 0 <= j < len(seg_list) and j not in probe_indices:
                probe_indices.append(j)
        for j in probe_indices:
            seg_num, xpath = seg_list[j]
            eidx = _xaod_bsearch_entry(xpath, target_ev)
            if eidx >= 0:
                return seg_num, xpath, eidx
        # Fallback scan over remaining segments in seg_list if non-monotonic across boundaries
        probed = set(probe_indices)
        for j, (seg_num, xpath) in enumerate(seg_list):
            if j in probed:
                continue
            b = _xaod_bounds(xpath, bcache)
            if b is None:
                continue
            ev0, ev1, _ = b
            lo_ev, hi_ev = (ev0, ev1) if ev0 <= ev1 else (ev1, ev0)
            if lo_ev <= target_ev <= hi_ev:
                eidx = _xaod_bsearch_entry(xpath, target_ev)
                if eidx >= 0:
                    return seg_num, xpath, eidx
    return -1, "", -1


def _extract_closest_tseg(t, pres, x0, y0, z0, px0, py0, pz0):
    xs = t.TrackSegment_x if "TrackSegment_x" in pres else None
    out = [{"n": 0, "x": NAN, "y": NAN, "z": NAN, "px": NAN, "py": NAN, "pz": NAN, "chi2": NAN, "ndof": NAN} for _ in range(4)]
    if xs is None or len(xs) <= 0:
        return out
    ys, zs = t.TrackSegment_y, t.TrackSegment_z
    pxs = t.TrackSegment_px if "TrackSegment_px" in pres else None
    pys = t.TrackSegment_py if "TrackSegment_py" in pres else None
    pzs = t.TrackSegment_pz if "TrackSegment_pz" in pres else None
    c2s = t.TrackSegment_Chi2 if "TrackSegment_Chi2" in pres else None
    nds = t.TrackSegment_nDoF if "TrackSegment_nDoF" in pres else None
    has_ref = all(math.isfinite(v) for v in (x0, y0, z0, px0, py0, pz0)) and abs(pz0) > 1e-9
    sx0, sy0 = (px0 / pz0, py0 / pz0) if has_ref else (NAN, NAN)
    by_st = [[], [], [], []]
    for i in range(len(xs)):
        x, y, z = _vf(xs, i), _vf(ys, i), _vf(zs, i)
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            continue
        for k, (zlo, zhi) in enumerate(SEG_Z_WINDOWS):
            if zlo <= z <= zhi:
                px = _vf(pxs, i) * MEV_TO_GEV
                py = _vf(pys, i) * MEV_TO_GEV
                pz = _vf(pzs, i) * MEV_TO_GEV
                c2, nd = _vf(c2s, i), _vf(nds, i)
                by_st[k].append((x, y, z, px, py, pz, c2, nd))
                break
    for k, cands in enumerate(by_st):
        out[k]["n"] = len(cands)
        if not cands:
            continue
        if has_ref:
            best = min(cands, key=lambda c: (c[0] - (x0 + sx0 * (c[2] - z0))) ** 2 + (c[1] - (y0 + sy0 * (c[2] - z0))) ** 2)
        else:
            best = min(cands, key=lambda c: (c[6] / c[7]) if (math.isfinite(c[6]) and math.isfinite(c[7]) and c[7] > 0.0) else 1.0e30)
        out[k].update(zip(("x", "y", "z", "px", "py", "pz", "chi2", "ndof"), best))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-json", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--out-tsv", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    t0 = time.monotonic()

    ROOT.xAOD.Init().ignore()

    job = json.loads(Path(args.job_json).read_text(encoding="utf-8"))
    targets = list(job["targets"])
    phys_by_run = {int(k): list(v) for k, v in job["phys_files_by_run"].items()}
    rem_by_run = {}
    for row in targets:
        r = int(row["run"])
        if r <= 0 or r > MAX_UNBLINDED_RUN or r == 8248:
            raise RuntimeError(f"BLINDING VIOLATION: run={r}")
        rem_by_run.setdefault(r, {})[int(row["event_id"])] = row

    ib_n = [
        "run", "period_id", "region_tag", "is_red30", "is_raw30", "aux_ok", "dist_coll",
        "longTracks", "n_track_segments", "phys_seg_lo", "phys_seg_hi", "phys_entry_idx",
        "xaod_seg", "xaod_entry_idx", "charge", "n_layers", "in_st0", "in_st1", "in_st2", "in_st3",
        "n_s0_sides", "prop_err", "n_clusters0", "n_clusters1", "n_clusters2", "n_clusters3",
        "vn0_status", "vn1_status", "vn_status", "tseg0_n", "tseg1_n", "tseg2_n", "tseg3_n",
    ]
    ub_n = ["sel_mask", "hit_set"]
    fb_n = [
        "ledger_pz0", "ledger_theta", "ledger_r_max", "ledger_r_ift", "ledger_r_vn",
        "ledger_q0_raw", "ledger_q1_raw", "ledger_q0_red", "ledger_q1_red",
        "p0", "px0", "py0", "pz0", "x0", "y0", "z0", "p1", "px1", "py1", "pz1", "x1", "y1", "z1",
        "chi2", "ndof", "chi2_ndf", "theta_mrad", "phi_rad",
        "r_max", "x_max", "y_max", "z_max", "r_ift", "r_vn",
        "q0_raw", "q1_raw", "q0_red", "q1_red", "vn0_t", "vn1_t",
        "v10_q_raw", "v10_q", "v10_t", "v11_q_raw", "v11_q", "v11_t",
        "v20_q_raw", "v20_q", "v20_t", "v21_q_raw", "v21_q", "v21_t",
        "tim0_q", "tim1_q", "tim2_q", "tim3_q", "tim0_q_raw", "tim1_q_raw", "tim2_q_raw", "tim3_q_raw",
        "tim0_t", "tim1_t", "tim2_t", "tim3_t", "tim_q_match",
        "ps0_q", "ps0_q_raw", "ps0_t", "ps1_q", "ps1_q_raw", "ps1_t",
        "calo_e_em_gev", "calo_hi_e_em_gev", "calo_lo_e_em_gev", "calo_q_sum", "calo_lo_q_sum",
        "calo0_q_raw", "calo1_q_raw", "calo2_q_raw", "calo3_q_raw",
    ]
    for sh, _ in EXTRAP_PLANES:
        for q in ("x", "y", "tx", "ty"):
            fb_n.append(f"{q}_{sh}")
    for k in range(4):
        for q in ("x", "y", "z", "px", "py", "pz", "chi2", "ndof"):
            fb_n.append(f"tseg{k}_{q}")

    fout = ROOT.TFile.Open(args.out_root, "RECREATE", "", int(ROOT.CompressionSettings(ROOT.RCompressionSetting.EAlgorithm.kZSTD, 9)))
    if not fout or fout.IsZombie():
        raise RuntimeError(f"Cannot create {args.out_root}")
    ot = ROOT.TTree("s230_phys_forensics", "Stage 230 2022-24 unblinded PHYS forensics + xAOD locator")
    ib = {k: array("i", [0]) for k in ib_n}
    ub = {k: array("I", [0]) for k in ub_n}
    lb = {"event_id": array("q", [0])}
    fb = {k: array("f", [0.0]) for k in fb_n}
    sb = {"phys_file": ROOT.std.string(""), "xaod_file": ROOT.std.string("")}
    for m, tc in ((ib, "I"), (ub, "i"), (lb, "L"), (fb, "F")):
        for k, a in m.items():
            ot.Branch(k, a, f"{k}/{tc}")
    for k, s in sb.items():
        ot.Branch(k, s)

    want_branches = [
        "run", "eventID", "longTracks", "distanceToCollidingBCID", "TrackSegments",
        "Track_charge", "Track_Chi2", "Track_nDoF", "Track_nLayers", "Track_hitSet", "Track_PropagationError",
        "Track_x_atMaxRadius", "Track_y_atMaxRadius", "Track_z_atMaxRadius", "Track_r_atMaxRadius",
        "VetoNu0_raw_charge", "VetoNu1_raw_charge", "VetoNu0_reduced_charge", "VetoNu1_reduced_charge",
        "VetoNu0_localtime", "VetoNu1_localtime", "VetoNu0_status", "VetoNu1_status",
        "Preshower0_charge", "Preshower1_charge", "Preshower0_raw_charge", "Preshower1_raw_charge",
        "Preshower0_localtime", "Preshower1_localtime",
        "Calo_total_E_EM", "CaloHi_total_E_EM", "CaloLo_total_E_EM",
    ] + [f"Track_{q}{s}" for s in (0, 1) for q in ("p", "px", "py", "pz", "x", "y", "z")] \
      + [f"Track_InStation{k}" for k in range(4)] \
      + [f"nClusters{k}" for k in range(4)] \
      + [f"Track_{c}_at{pl}" for _, pl in EXTRAP_PLANES for c in ("X", "Y", "ThetaX", "ThetaY")] \
      + [f"TrackSegment_{q}" for q in ("x", "y", "z", "px", "py", "pz", "Chi2", "nDoF")] \
      + [f"Timing{k}_{q}" for k in range(4) for q in ("charge", "raw_charge", "localtime")] \
      + [f"{p}{ch}_{q}" for p in ("Veto", "VetoSt") for ch in (10, 11, 20, 21) for q in ("raw_charge", "charge", "localtime", "time")] \
      + [f"{cp}{k}_raw_charge" for cp in ("CaloHi", "Calo", "CaloLo") for k in range(4)]

    rx_seg = re.compile(r"Faser-Physics-\d{6}-(\d{5})-(\d{5})")
    tsv_rows = []
    n_found = 0
    n_xaod_ok = 0
    max_run_seen = 0
    max_abs_dc = 0
    bcache = {}

    for run_id, ev_map in sorted(rem_by_run.items()):
        remaining = dict(ev_map)
        for pfile in phys_by_run.get(run_id, []):
            if not remaining:
                break
            pf = ROOT.TFile.Open(_xrd(pfile), "READ")
            if not pf or pf.IsZombie():
                continue
            try:
                nt = pf.Get("nt")
                if not nt:
                    continue
                n_ent = int(nt.GetEntries())
                if n_ent <= 0 or not nt.GetBranch("eventID"):
                    continue
                nt.SetBranchStatus("*", 0)
                nt.SetBranchStatus("eventID", 1)
                hits = []
                for idx in range(n_ent):
                    nt.GetEntry(idx)
                    ev = int(nt.eventID)
                    if ev in remaining:
                        hits.append((idx, ev))
                if not hits:
                    continue
                pres = {b for b in want_branches if bool(nt.GetBranch(b))}
                for b in pres:
                    nt.SetBranchStatus(b, 1)
                pick = lambda *bs: next((b for b in bs if b in pres), "")
                ms = rx_seg.search(os.path.basename(pfile))
                seg_lo, seg_hi = (int(ms.group(1)), int(ms.group(2))) if ms else (0, 99999)

                for idx, ev in hits:
                    row_t = remaining.pop(ev)
                    nt.GetEntry(idx)
                    dc = _si(nt, "distanceToCollidingBCID", pres, 0)
                    if abs(dc) >= MAX_DIST_COLL:
                        raise RuntimeError(f"BCID violation run={run_id} ev={ev} dist_coll={dc}")
                    max_run_seen = max(max_run_seen, run_id)
                    max_abs_dc = max(max_abs_dc, abs(dc))
                    n_found += 1

                    xseg, xfile, xidx = _locate_xaod(run_id, ev, seg_lo, seg_hi, bcache)
                    if xidx >= 0:
                        n_xaod_ok += 1

                    # Select lead track (S1&S2&S3, highest pz0)
                    p0v = nt.Track_p0 if "Track_p0" in pres else None
                    pz0v = nt.Track_pz0 if "Track_pz0" in pres else p0v
                    ntr = len(p0v) if p0v is not None else 0
                    has_st = all(f"Track_InStation{k}" in pres for k in (1, 2, 3))
                    bi, best_pz = -1, -1.0e30
                    for ti in range(ntr):
                        if has_st and not (int(nt.Track_InStation1[ti]) > 0 and int(nt.Track_InStation2[ti]) > 0 and int(nt.Track_InStation3[ti]) > 0):
                            continue
                        pz_c = float(pz0v[ti]) if pz0v is not None else float(p0v[ti])
                        if math.isfinite(pz_c) and pz_c > best_pz:
                            best_pz, bi = pz_c, ti
                    if bi < 0:
                        raise RuntimeError(f"No lead track for forensic target run={run_id} ev={ev}")

                    gv = lambda b, ex=False: _vf(getattr(nt, b) if b in pres else None, bi, extrap=ex)
                    hs, nh0 = 0, -1
                    if "Track_hitSet" in pres and nt.Track_hitSet is not None:
                        raw_hs = [int(nt.Track_hitSet[j]) for j in range(len(nt.Track_hitSet))]
                        if len(raw_hs) > ntr:
                            raw_hs = [h for h in raw_hs if (h & K_ST1) and (h & K_ST2) and (h & K_ST3)]
                        if len(raw_hs) == ntr:
                            hs = raw_hs[bi]
                            nh0 = bin((hs >> 18) & 0x3F).count("1")

                    p0, px0, py0, pz0 = gv("Track_p0") * MEV_TO_GEV, gv("Track_px0") * MEV_TO_GEV, gv("Track_py0") * MEV_TO_GEV, gv("Track_pz0") * MEV_TO_GEV
                    x0, y0, z0 = gv("Track_x0", True), gv("Track_y0", True), gv("Track_z0", True)
                    p1, px1, py1, pz1 = gv("Track_p1") * MEV_TO_GEV, gv("Track_px1") * MEV_TO_GEV, gv("Track_py1") * MEV_TO_GEV, gv("Track_pz1") * MEV_TO_GEV
                    x1, y1, z1 = gv("Track_x1", True), gv("Track_y1", True), gv("Track_z1", True)
                    chi2, ndof = gv("Track_Chi2"), gv("Track_nDoF")
                    c2n = (chi2 / ndof) if (math.isfinite(chi2) and math.isfinite(ndof) and ndof > 0.0) else NAN
                    th_mrad = (1000.0 * math.atan2(math.hypot(px0, py0), pz0)) if (math.isfinite(px0) and math.isfinite(py0) and pz0 > 0.0) else NAN
                    rmax = gv("Track_r_atMaxRadius", True)
                    xmax, ymax, zmax = gv("Track_x_atMaxRadius", True), gv("Track_y_atMaxRadius", True), gv("Track_z_atMaxRadius", True)
                    phi_rad = math.atan2(ymax, xmax) if (math.isfinite(xmax) and math.isfinite(ymax)) else (math.atan2(py0, px0) if (math.isfinite(px0) and math.isfinite(py0)) else NAN)

                    for sh, pl in EXTRAP_PLANES:
                        fb[f"x_{sh}"][0] = gv(f"Track_X_at{pl}", True)
                        fb[f"y_{sh}"][0] = gv(f"Track_Y_at{pl}", True)
                        fb[f"tx_{sh}"][0] = gv(f"Track_ThetaX_at{pl}", True)
                        fb[f"ty_{sh}"][0] = gv(f"Track_ThetaY_at{pl}", True)
                    r_vn = math.hypot(fb["x_vn"][0], fb["y_vn"][0]) if (math.isfinite(fb["x_vn"][0]) and math.isfinite(fb["y_vn"][0])) else NAN
                    r_ift = math.hypot(fb["x_v2"][0], fb["y_v2"][0]) if (math.isfinite(fb["x_v2"][0]) and math.isfinite(fb["y_v2"][0])) else NAN

                    tsegs = _extract_closest_tseg(nt, pres, x0, y0, z0, px0, py0, pz0)
                    for k in range(4):
                        ib[f"tseg{k}_n"][0] = tsegs[k]["n"]
                        for q in ("x", "y", "z", "px", "py", "pz", "chi2", "ndof"):
                            fb[f"tseg{k}_{q}"][0] = tsegs[k][q]

                    # Scintillators & Calo
                    vn0_s, vn1_s = _si(nt, "VetoNu0_status", pres, -1), _si(nt, "VetoNu1_status", pres, -1)
                    ib["vn0_status"][0], ib["vn1_status"][0], ib["vn_status"][0] = vn0_s, vn1_s, _pack_vn_status(vn0_s, vn1_s)
                    fb["q0_raw"][0], fb["q1_raw"][0] = _sf(nt, "VetoNu0_raw_charge", pres), _sf(nt, "VetoNu1_raw_charge", pres)
                    fb["q0_red"][0], fb["q1_red"][0] = _sf(nt, "VetoNu0_reduced_charge", pres), _sf(nt, "VetoNu1_reduced_charge", pres)
                    fb["vn0_t"][0], fb["vn1_t"][0] = _sf(nt, "VetoNu0_localtime", pres), _sf(nt, "VetoNu1_localtime", pres)
                    for ch in (10, 11, 20, 21):
                        fb[f"v{ch}_q_raw"][0] = _sf(nt, pick(f"Veto{ch}_raw_charge", f"VetoSt{ch}_raw_charge"), pres)
                        fb[f"v{ch}_q"][0] = _sf(nt, pick(f"Veto{ch}_charge", f"VetoSt{ch}_charge", f"Veto{ch}_raw_charge", f"VetoSt{ch}_raw_charge"), pres)
                        fb[f"v{ch}_t"][0] = _sf(nt, pick(f"Veto{ch}_localtime", f"Veto{ch}_time", f"VetoSt{ch}_localtime"), pres)
                    tqs = []
                    for k in range(4):
                        tq = _sf(nt, f"Timing{k}_charge" if f"Timing{k}_charge" in pres else f"Timing{k}_raw_charge", pres)
                        tqs.append(tq)
                        fb[f"tim{k}_q"][0] = tq
                        fb[f"tim{k}_q_raw"][0] = _sf(nt, f"Timing{k}_raw_charge", pres)
                        fb[f"tim{k}_t"][0] = _sf(nt, f"Timing{k}_localtime", pres)
                    y_tr = fb["y_trig"][0]
                    tbot, ttop = tqs[0] + tqs[1], tqs[2] + tqs[3]
                    fb["tim_q_match"][0] = (ttop if y_tr > 20.0 else (tbot if y_tr < -20.0 else (ttop + tbot))) if math.isfinite(y_tr) else NAN
                    for k in (0, 1):
                        fb[f"ps{k}_q"][0] = _sf(nt, f"Preshower{k}_charge" if f"Preshower{k}_charge" in pres else f"Preshower{k}_raw_charge", pres)
                        fb[f"ps{k}_q_raw"][0] = _sf(nt, f"Preshower{k}_raw_charge", pres)
                        fb[f"ps{k}_t"][0] = _sf(nt, f"Preshower{k}_localtime", pres)
                    cp = "CaloHi" if "CaloHi0_raw_charge" in pres else "Calo"
                    cv = [_sf(nt, f"{cp}{k}_raw_charge", pres) for k in range(4)]
                    clv = [_sf(nt, f"CaloLo{k}_raw_charge", pres) for k in range(4)]
                    for k in range(4):
                        fb[f"calo{k}_q_raw"][0] = cv[k]
                    fb["calo_q_sum"][0] = sum(v for v in cv if math.isfinite(v)) if any(math.isfinite(v) for v in cv) else NAN
                    fb["calo_lo_q_sum"][0] = sum(v for v in clv if math.isfinite(v)) if any(math.isfinite(v) for v in clv) else NAN
                    ce_hi = _sf(nt, "CaloHi_total_E_EM", pres)
                    ce_lo = _sf(nt, "CaloLo_total_E_EM", pres)
                    ce_b = pick(f"{cp}_total_E_EM", "Calo_total_E_EM", "CaloLo_total_E_EM")
                    ce = _sf(nt, ce_b, pres) if ce_b else NAN
                    fb["calo_e_em_gev"][0] = ce * MEV_TO_GEV if math.isfinite(ce) else NAN
                    fb["calo_hi_e_em_gev"][0] = ce_hi * MEV_TO_GEV if math.isfinite(ce_hi) else NAN
                    fb["calo_lo_e_em_gev"][0] = ce_lo * MEV_TO_GEV if math.isfinite(ce_lo) else NAN

                    # Fill scalar & lead track branches
                    ib["run"][0], lb["event_id"][0] = run_id, ev
                    ib["period_id"][0], ib["region_tag"][0] = int(row_t["period_id"]), int(row_t["region_tag"])
                    ib["is_red30"][0], ib["is_raw30"][0], ib["aux_ok"][0] = int(row_t["is_red30"]), int(row_t["is_raw30"]), int(row_t["aux_ok"])
                    ub["sel_mask"][0], ub["hit_set"][0] = int(row_t["sel_mask"]) & 0xFFFFFFFF, hs & 0xFFFFFFFF
                    ib["dist_coll"][0], ib["longTracks"][0] = dc, _si(nt, "longTracks", pres, ntr)
                    ib["n_track_segments"][0] = _si(nt, "TrackSegments", pres, sum(tsegs[k]["n"] for k in range(4)))
                    ib["phys_seg_lo"][0], ib["phys_seg_hi"][0], ib["phys_entry_idx"][0] = seg_lo, seg_hi, idx
                    ib["xaod_seg"][0], ib["xaod_entry_idx"][0] = xseg, xidx
                    ib["charge"][0] = _vi(nt.Track_charge if "Track_charge" in pres else None, bi, 0)
                    ib["n_layers"][0] = _vi(nt.Track_nLayers if "Track_nLayers" in pres else None, bi, 0)
                    for k in range(4):
                        ib[f"in_st{k}"][0] = 1 if _vi(getattr(nt, f"Track_InStation{k}") if f"Track_InStation{k}" in pres else None, bi, 0) > 0 else 0
                        ib[f"n_clusters{k}"][0] = _si(nt, f"nClusters{k}", pres, -1)
                    ib["n_s0_sides"][0], ib["prop_err"][0] = nh0, _si(nt, "Track_PropagationError", pres, 0)
                    for lk in ("ledger_pz0", "ledger_theta", "ledger_r_max", "ledger_r_ift", "ledger_r_vn",
                               "ledger_q0_raw", "ledger_q1_raw", "ledger_q0_red", "ledger_q1_red"):
                        fb[lk][0] = float(row_t[lk])
                    for k, v in (
                        ("p0", p0), ("px0", px0), ("py0", py0), ("pz0", pz0), ("x0", x0), ("y0", y0), ("z0", z0),
                        ("p1", p1), ("px1", px1), ("py1", py1), ("pz1", pz1), ("x1", x1), ("y1", y1), ("z1", z1),
                        ("chi2", chi2), ("ndof", ndof), ("chi2_ndf", c2n), ("theta_mrad", th_mrad), ("phi_rad", phi_rad),
                        ("r_max", rmax), ("x_max", xmax), ("y_max", ymax), ("z_max", zmax), ("r_ift", r_ift), ("r_vn", r_vn),
                    ):
                        fb[k][0] = v
                    sb["phys_file"].assign(pfile)
                    sb["xaod_file"].assign(xfile)
                    ot.Fill()

                    tsv_rows.append({
                        "run": run_id, "event_id": ev, "period_id": ib["period_id"][0], "region_tag": ib["region_tag"][0],
                        "is_red30": ib["is_red30"][0], "is_raw30": ib["is_raw30"][0], "aux_ok": ib["aux_ok"][0],
                        "sel_mask": ub["sel_mask"][0], "dist_coll": dc, "longTracks": ib["longTracks"][0],
                        "n_track_segments": ib["n_track_segments"][0], "phys_seg_lo": seg_lo, "phys_seg_hi": seg_hi,
                        "phys_entry_idx": idx, "xaod_seg": xseg, "xaod_entry_idx": xidx,
                        "charge": ib["charge"][0], "n_layers": ib["n_layers"][0],
                        "in_st0": ib["in_st0"][0], "in_st1": ib["in_st1"][0], "in_st2": ib["in_st2"][0], "in_st3": ib["in_st3"][0],
                        "n_s0_sides": nh0, "hit_set": ub["hit_set"][0], "prop_err": ib["prop_err"][0],
                        "n_clusters0": ib["n_clusters0"][0], "n_clusters1": ib["n_clusters1"][0],
                        "n_clusters2": ib["n_clusters2"][0], "n_clusters3": ib["n_clusters3"][0],
                        "pz0": pz0, "p0": p0, "px0": px0, "py0": py0, "pz1": pz1, "p1": p1,
                        "chi2": chi2, "ndof": ndof, "chi2_ndf": c2n, "theta_mrad": th_mrad, "phi_rad": phi_rad,
                        "r_max": rmax, "x_max": xmax, "y_max": ymax, "z_max": zmax, "r_ift": r_ift, "r_vn": r_vn,
                        "q0_raw": fb["q0_raw"][0], "q1_raw": fb["q1_raw"][0], "q0_red": fb["q0_red"][0], "q1_red": fb["q1_red"][0],
                        "ledger_q0_red": fb["ledger_q0_red"][0], "ledger_q1_red": fb["ledger_q1_red"][0],
                        "v10_q_raw": fb["v10_q_raw"][0], "v11_q_raw": fb["v11_q_raw"][0],
                        "v20_q": fb["v20_q"][0], "v21_q": fb["v21_q"][0], "tim_q_match": fb["tim_q_match"][0],
                        "ps0_q": fb["ps0_q"][0], "ps1_q": fb["ps1_q"][0],
                        "calo_e_em_gev": fb["calo_e_em_gev"][0], "calo_q_sum": fb["calo_q_sum"][0],
                        "phys_file": pfile, "xaod_file": xfile,
                    })
            finally:
                pf.Close()
        if remaining:
            raise RuntimeError(f"Unmatched forensic targets in run {run_id}: {sorted(remaining.keys())[:10]}")

    fout.Write("", ROOT.TObject.kOverwrite)
    fout.Close()

    with open(args.out_tsv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=TSV_COLS, delimiter="\t")
        w.writeheader()
        for r in tsv_rows:
            w.writerow(r)

    if n_found != len(targets):
        raise RuntimeError(f"Target count mismatch: found={n_found} expected={len(targets)}")
    if n_xaod_ok != len(targets):
        raise RuntimeError(f"xAOD locator failed on {len(targets) - n_xaod_ok}/{len(targets)} targets")

    summary = {
        "status": "ok", "mode": "forensic_scan", "config_version": job["config_version"],
        "job_id": job["job_id"], "config_hash": job["config_hash"], "is_canary": bool(job["is_canary"]),
        "n_targets": len(targets), "n_found": n_found, "n_xaod_ok": n_xaod_ok,
        "max_run": max_run_seen, "max_abs_dist_coll": max_abs_dc,
        "zero_xaods_on_eos": True, "blinding_leaked_data": 0,
        "shard_size_mb": round(Path(args.out_root).stat().st_size / 1048576.0, 4),
        "wall_s": round(time.monotonic() - t0, 3),
    }
    Path(args.out_json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


# ---------------------------------------------------------------------------
# 4. Mode B (`xaod_retrack`): Job Builder, Athena CA Driver & Env A Reducer
# ---------------------------------------------------------------------------

def build_retrack_jobs(
    forensics_tsv: Path,
    *,
    is_canary: bool,
    cond_2022: str,
    cond_2324: str,
    use_ext260: bool,
    distinct_sg_keys: bool,
    max_events_per_job: int = 5,
) -> tuple[list[dict[str, Any]], str]:
    if not forensics_tsv.is_file():
        raise FileNotFoundError(f"Missing forensics TSV: {forensics_tsv}; run --mode forensic_scan --merge first.")
    rows: list[dict[str, Any]] = []
    with open(forensics_tsv, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            run = int(r["run"])
            assert_unblinded_data_run(run, "xaod_retrack_input")
            xidx = int(r["xaod_entry_idx"])
            xfile = str(r["xaod_file"]).strip()
            if xidx < 0 or not xfile:
                raise RuntimeError(f"Missing xAOD locator for run={run} ev={r['event_id']}")
            rows.append({
                "run": run, "event_id": int(r["event_id"]), "period_id": int(r["period_id"]),
                "region_tag": int(r["region_tag"]), "is_red30": int(r["is_red30"]), "is_raw30": int(r["is_raw30"]),
                "aux_ok": int(r["aux_ok"]), "xaod_file": xfile, "xaod_entry_idx": xidx,
                "phys_pz0": float(r["pz0"]), "phys_r_max": float(r["r_max"]),
                "phys_p0": float(r["p0"]), "phys_px0": float(r["px0"]), "phys_py0": float(r["py0"]),
                "phys_pz1": float(r["pz1"]), "phys_p1": float(r["p1"]), "phys_charge": int(r["charge"]),
                "phys_chi2": float(r["chi2"]), "phys_ndof": float(r["ndof"]), "phys_chi2_ndf": float(r["chi2_ndf"]),
                "phys_n_layers": int(r["n_layers"]), "phys_hit_set": int(r["hit_set"]),
                "phys_in_st0": int(r["in_st0"]), "phys_n_s0_sides": int(r["n_s0_sides"]),
                "phys_prop_err": int(r["prop_err"]), "phys_longTracks": int(r["longTracks"]),
                "phys_x_max": float(r["x_max"]), "phys_y_max": float(r["y_max"]), "phys_z_max": float(r["z_max"]),
                "phys_r_ift": float(r["r_ift"]), "phys_r_vn": float(r["r_vn"]),
                "phys_theta": float(r["theta_mrad"]), "phys_phi": float(r["phi_rad"]),
            })
    if not rows:
        raise RuntimeError(f"No rows in {forensics_tsv}")

    common = {
        "mode": "xaod_retrack", "config_version": CONFIG_VERSION,
        "cond_2022": cond_2022, "cond_2324": cond_2324,
        "use_ext260": bool(use_ext260), "distinct_sg_keys": bool(distinct_sg_keys),
    }

    if is_canary:
        jobs: list[dict[str, Any]] = []
        for elo, ehi, elbl in ((1, 9999, "2022"), (10000, 13999, "2023"), (14000, MAX_UNBLINDED_RUN_2224, "2024")):
            cands = [x for x in rows if elo <= x["run"] <= ehi]
            cands.sort(key=lambda x: (-int(x["region_tag"] == 2), -int(x["is_red30"]), x["run"], x["event_id"]))
            if not cands:
                raise RuntimeError(f"No forensics target for canary year {elbl}")
            ev = cands[0]
            j = {**common, "job_id": f"canary_retrack_{elbl}", "era_label": elbl, "is_canary": True, "events": [ev], "n_events": 1}
            j["config_hash"] = compute_job_config_hash(j)
            jobs.append(j)
        thash = hashlib.sha256(json.dumps(common, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
        return jobs, thash

    # Group by era & run into balanced chunks of <= max_events_per_job (~40-50 jobs)
    rows.sort(key=lambda x: (0 if x["run"] < 10000 else (1 if x["run"] < 14000 else 2), x["run"], x["event_id"]))
    jobs = []
    cur: list[dict[str, Any]] = []
    cur_era = -1
    for r in rows:
        era = 0 if r["run"] < 10000 else (1 if r["run"] < 14000 else 2)
        if cur and (era != cur_era or len(cur) >= max(1, int(max_events_per_job))):
            j = {**common, "job_id": f"retrack_j{len(jobs):03d}", "era_label": ("2022", "2023", "2024")[cur_era],
                 "is_canary": False, "events": cur, "n_events": len(cur)}
            j["config_hash"] = compute_job_config_hash(j)
            jobs.append(j)
            cur = []
        cur.append(r)
        cur_era = era
    if cur:
        j = {**common, "job_id": f"retrack_j{len(jobs):03d}", "era_label": ("2022", "2023", "2024")[cur_era],
             "is_canary": False, "events": cur, "n_events": len(cur)}
        j["config_hash"] = compute_job_config_hash(j)
        jobs.append(j)
    thash = hashlib.sha256(json.dumps(common, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
    return jobs, thash


# Shared PyAthena 5x5 covariance extraction helper embedded in BOTH Mode B and Mode C MC cov subset!
COV_EXTRACTOR_COMMON_PY = r'''
import math
SEG_Z_WINDOWS = ((-2100.0, -1700.0), (-150.0, 250.0), (1050.0, 1450.0), (2250.0, 2650.0))


def _to_faser_vec(vx: float, vy: float, vz: float, rotated: bool):
    if rotated:
        return (-vz, vy, vx)
    return (vx, vy, vz)


def _is_spd_5x5(c15) -> bool:
    """Exact Cholesky SPD check on upper-triangle 15-element 5x5 symmetric matrix (no numpy needed)."""
    if len(c15) != 15 or not all(math.isfinite(x) for x in c15):
        return False
    m = [[0.0] * 5 for _ in range(5)]
    idx = 0
    for r in range(5):
        for c in range(r, 5):
            m[r][c] = float(c15[idx])
            m[c][r] = float(c15[idx])
            idx += 1
    L = [[0.0] * 5 for _ in range(5)]
    for i in range(5):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                val = m[i][i] - s
                if not (math.isfinite(val) and val > 0.0):
                    return False
                L[i][j] = math.sqrt(val)
            else:
                L[i][j] = (m[i][j] - s) / L[j][j]
    return True


def _extract_track_cov_payload(tc, *, rotated: bool):
    """Extract lead S1&S2&S3 track exact 5x5 bound covariance, FASER pos/mom & surface basis per station."""
    if tc is None or len(tc) == 0:
        return {"has_track": False}
    best_trk = None
    best_pz = -1.0e30
    best_rmax = 0.0
    for trk in tc:
        if not trk:
            continue
        tps = trk.trackParameters()
        if not tps or len(tps) == 0:
            continue
        st_seen = set()
        tsos_all = trk.trackStateOnSurfaces()
        if tsos_all:
            for tsos in tsos_all:
                if not tsos or not tsos.measurementOnTrack():
                    continue
                tp = tsos.trackParameters()
                if not tp:
                    continue
                p = tp.position()
                _, _, zf = _to_faser_vec(float(p.x()), float(p.y()), float(p.z()), rotated)
                for k, (zlo, zhi) in enumerate(SEG_Z_WINDOWS):
                    if zlo <= zf <= zhi:
                        st_seen.add(k)
                        break
        if not ({1, 2, 3}.issubset(st_seen)):
            continue
        rmax_t = 0.0
        for tp in tps:
            if not tp:
                continue
            p = tp.position()
            xf, yf, _ = _to_faser_vec(float(p.x()), float(p.y()), float(p.z()), rotated)
            r = math.hypot(xf, yf)
            if r > rmax_t:
                rmax_t = r
        m0 = tps.front().momentum()
        _, _, pz_f = _to_faser_vec(float(m0.x()), float(m0.y()), float(m0.z()), rotated)
        pz_gev = pz_f * 1.0e-3
        if math.isfinite(pz_gev) and pz_gev > best_pz:
            best_pz, best_trk, best_rmax = pz_gev, trk, rmax_t
    if best_trk is None:
        return {"has_track": False}

    def _pack_tp(tp):
        cov = tp.covariance()
        if not cov:
            return None
        c15 = [float(cov(r, c)) for r in range(5) for c in range(r, 5)]
        p, m = tp.position(), tp.momentum()
        xf, yf, zf = _to_faser_vec(float(p.x()), float(p.y()), float(p.z()), rotated)
        pxf, pyf, pzf = _to_faser_vec(float(m.x()) * 1e-3, float(m.y()) * 1e-3, float(m.z()) * 1e-3, rotated)
        mat = tp.associatedSurface().transform().matrix()
        u0 = _to_faser_vec(float(mat(0, 0)), float(mat(1, 0)), float(mat(2, 0)), rotated)
        u1 = _to_faser_vec(float(mat(0, 1)), float(mat(1, 1)), float(mat(2, 1)), rotated)
        return {
            "cov15": c15,
            "pos6": [xf, yf, zf, pxf, pyf, pzf],
            "basis6": [u0[0], u0[1], u0[2], u1[0], u1[1], u1[2]],
            "pd": _is_spd_5x5(c15),
        }

    stations = {}
    first_rec = None
    tsos_list = best_trk.trackStateOnSurfaces()
    if tsos_list:
        for tsos in tsos_list:
            if not tsos:
                continue
            tp = tsos.trackParameters()
            if not tp:
                continue
            rec = _pack_tp(tp)
            if rec is None:
                continue
            if first_rec is None:
                first_rec = rec
            zf = rec["pos6"][2]
            for k, (zlo, zhi) in enumerate(SEG_Z_WINDOWS):
                if zlo <= zf <= zhi and str(k) not in stations:
                    stations[str(k)] = rec
                    break
    pd_all = bool(first_rec and first_rec["pd"] and all(v["pd"] for v in stations.values()))
    return {
        "has_track": True,
        "rotated": bool(rotated),
        "lead_pz0_gev": best_pz,
        "lead_r_max_mm": best_rmax,
        "cov_pd": pd_all,
        "first": first_rec,
        "stations": stations,
    }
'''

RETRACK_EVENT_PY_SRC = r'''#!/usr/bin/env python3
"""Env C (Athena,24.0.41 + Tier3 + Stage16B) single-event real-data xAOD re-tracker + 5x5 cov dumper."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

''' + COV_EXTRACTOR_COMMON_PY + r'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xaod-in", required=True)
    ap.add_argument("--skip-events", required=True, type=int)
    ap.add_argument("--expected-run", required=True, type=int)
    ap.add_argument("--expected-event-id", required=True, type=int)
    ap.add_argument("--faser-version", required=True)
    ap.add_argument("--cond", required=True)
    ap.add_argument("--material-map", required=True)
    ap.add_argument("--xaod-out", required=True)
    ap.add_argument("--cov-json", required=True)
    ap.add_argument("--distinct-sg-keys", action="store_true")
    ap.add_argument("--dump-distinct-ntuple", choices=["", "4r16", "3r16"], default="")
    ap.add_argument("--out-phys", default="")
    args = ap.parse_args()

    from AthenaCommon.Configurable import Configurable
    Configurable.configurableRun3Behavior = True
    from AthenaCommon.Constants import INFO
    from AthenaPoolCnvSvc.PoolReadConfig import PoolReadCfg
    from AthenaPoolCnvSvc.PoolWriteConfig import PoolWriteCfg
    from AthenaPython import PyAthena
    from CalypsoConfiguration.AllConfigFlags import initConfigFlags
    from CalypsoConfiguration.MainServicesConfig import MainServicesCfg
    from FaserActsKalmanFilter.CKF2Config import CKF2Cfg
    from FaserGeoModel.FaserGeoModelConfig import FaserGeometryCfg
    from OutputStreamAthenaPool.OutputStreamConfig import OutputStreamCfg
    from SGComps.AddressRemappingConfig import AddressRemappingCfg
    from TrackerPrepRawDataFormation.TrackerPrepRawDataFormationConfig import FaserSCT_ClusterizationCfg
    from TrackerSegmentFit.GhostBustersConfig import GhostBustersCfg
    from TrackerSegmentFit.TrackerSegmentFitConfig import SegmentFitAlgCfg
    from TrackerSpacePointFormation.TrackerSpacePointFormationConfig import TrackerSpacePointFinderCfg
    from TrkAlgorithms.MergeTracksConfig import MergeTrackCfg

    if args.dump_distinct_ntuple:
        from NtupleDumper.NtupleDumperConfig import NtupleDumperAlgCfg
        cf = initConfigFlags()
        cf.Input.Files = [args.xaod_in]
        cf.Input.isMC = False
        cf.IOVDb.DatabaseInstance = "CONDBR3"
        cf.Input.ProjectName = "data21"
        cf.Common.isOnline = False
        cf.Beam.NumberOfCollisions = 0.0
        cf.GeoModel.FaserVersion = args.faser_version
        cf.IOVDb.GlobalTag = args.cond
        cf.Detector.GeometryFaserSCT = True
        cf.TrackingGeometry.GeometryRotation = True
        cf.TrackingGeometry.MaterialSource = args.material_map
        cf.Exec.MaxEvents = -1
        cf.lock()
        acc = MainServicesCfg(cf)
        acc.merge(PoolReadCfg(cf))
        if args.dump_distinct_ntuple == "4r16":
            acc.merge(NtupleDumperAlgCfg(
                cf, args.out_phys,
                DoBlinding=False, DoScintFilter=False, DoTrackFilter=False, DoTrigFilter=False, StableOnly=False,
                VetoVetoNuTimeDifference=33.165, PreshowerVetoNuTimeDifference=53.625,
                UseIFT=True, TrackType="merge",
                TrackCollection="S230_CKFTrackCollectionMerge", TrackCollectionWithoutIFT="S230_CKFTrackCollectionMerge",
                GhostBustedTrackSegmentCollection="S230_Segments", TrackSegmentCollection="S230_SegmentFit",
            ))
        else:
            acc.merge(NtupleDumperAlgCfg(
                cf, args.out_phys,
                DoBlinding=False, DoScintFilter=False, DoTrackFilter=False, DoTrigFilter=False, StableOnly=False,
                VetoVetoNuTimeDifference=33.165, PreshowerVetoNuTimeDifference=53.625,
                UseIFT=False, TrackType="backward",
                TrackCollection="S230_CKFTrackCollectionBackwardWithoutIFT",
                TrackCollectionWithoutIFT="S230_CKFTrackCollectionBackwardWithoutIFT",
                GhostBustedTrackSegmentCollection="S230_Segments", TrackSegmentCollection="S230_SegmentFit",
            ))
        replicaSvc = acc.getService("DBReplicaSvc")
        replicaSvc.COOLSQLiteVetoPattern = ""
        replicaSvc.UseCOOLSQLite = True
        replicaSvc.UseCOOLFrontier = False
        replicaSvc.UseGeomSQLite = True
        acc.foreach_component("*").OutputLevel = INFO
        acc.getService("MessageSvc").Format = "% F%40W%S%7W%R%T %0W%M"
        sc = acc.run(maxEvents=-1)
        if not sc.isSuccess():
            raise RuntimeError(f"Distinct-SG ntuple dump ({args.dump_distinct_ntuple}) failed")
        return 0

    cf = initConfigFlags()
    cf.Input.Files = [args.xaod_in]
    cf.Input.isMC = False
    cf.IOVDb.DatabaseInstance = "CONDBR3"
    cf.Input.ProjectName = "data21"
    cf.Common.isOnline = False
    cf.Beam.NumberOfCollisions = 0.0
    cf.GeoModel.FaserVersion = args.faser_version
    cf.IOVDb.GlobalTag = args.cond
    cf.Detector.GeometryFaserSCT = True
    cf.TrackingGeometry.GeometryRotation = True
    cf.TrackingGeometry.MaterialSource = args.material_map
    cf.Exec.SkipEvents = int(args.skip_events)
    cf.Exec.MaxEvents = 1
    cf.addFlag("Output.xAODFileName", str(args.xaod_out))
    cf.Output.doWriteESD = False
    cf.addFlag("Output.doWritexAOD", True)
    cf.lock()

    acc = MainServicesCfg(cf)
    acc.merge(PoolWriteCfg(cf))
    acc.merge(PoolReadCfg(cf))
    acc.merge(FaserGeometryCfg(cf))

    if not args.distinct_sg_keys:
        acc.merge(AddressRemappingCfg(renameMaps=[
            "Tracker::FaserSCT_ClusterContainer#SCT_ClusterContainer->Orig_SCT_ClusterContainer",
            "FaserSCT_SpacePointContainer#SCT_SpacePointContainer->Orig_SCT_SpacePointContainer",
            "FaserSCT_SpacePointOverlapCollection#SCT_SpacePointOverlapCollection->Orig_SCT_SpacePointOverlapCollection",
            "TrackCollection#SegmentFit->Orig_SegmentFit",
            "TrackCollection#Segments->Orig_Segments",
            "TrackCollection#CKFTrackCollection->Orig_CKFTrackCollection",
            "TrackCollection#CKFTrackCollectionBackward->Orig_CKFTrackCollectionBackward",
            "TrackCollection#CKFTrackCollectionWithoutIFT->Orig_CKFTrackCollectionWithoutIFT",
            "TrackCollection#CKFTrackCollectionBackwardWithoutIFT->Orig_CKFTrackCollectionBackwardWithoutIFT",
        ]))
        acc.merge(FaserSCT_ClusterizationCfg(cf, DataObjectName="SCT_RDOs", checkBadChannels=True))
        acc.merge(TrackerSpacePointFinderCfg(cf))
        acc.merge(SegmentFitAlgCfg(cf, ReducedChi2Cut=25.0, SharedHitFraction=0.61, MinClustersPerFit=5, TanThetaXZCut=0.083))
        acc.merge(GhostBustersCfg(cf))
        k_4f, k_4b, k_3f, k_3b, k_4m = (
            "CKFTrackCollection", "CKFTrackCollectionBackward",
            "CKFTrackCollectionWithoutIFT", "CKFTrackCollectionBackwardWithoutIFT",
            "CKFTrackCollectionMerge",
        )
        orig_keys = ("Orig_CKFTrackCollectionBackwardWithoutIFT", "Orig_CKFTrackCollectionWithoutIFT")
        seed_kw = {}
    else:
        # Fallback if AddressRemapping collides: read existing SCT_ClusterContainer, write S230_* TrackCollections
        acc.merge(SegmentFitAlgCfg(cf, ClustersName="SCT_ClusterContainer", OutputCollection="S230_SegmentFit",
                                   ReducedChi2Cut=25.0, SharedHitFraction=0.61, MinClustersPerFit=5, TanThetaXZCut=0.083))
        acc.merge(GhostBustersCfg(cf, TrackCollection="S230_SegmentFit", OutputCollection="S230_Segments"))
        k_4f, k_4b, k_3f, k_3b, k_4m = (
            "S230_CKFTrackCollection", "S230_CKFTrackCollectionBackward",
            "S230_CKFTrackCollectionWithoutIFT", "S230_CKFTrackCollectionBackwardWithoutIFT",
            "S230_CKFTrackCollectionMerge",
        )
        orig_keys = ("CKFTrackCollectionBackwardWithoutIFT", "CKFTrackCollectionWithoutIFT")
        seed_kw = {"seedToolKwargs": {"TrackCollection": "S230_Segments"}}

    acc.merge(CKF2Cfg(cf, actsOutputTag="s230_4st_fwd", OutputCollection=k_4f, BackwardPropagation=False, noDiagnostics=True, **seed_kw))
    acc.merge(CKF2Cfg(cf, name="CKF_Back", actsOutputTag="s230_4st_bwd", OutputCollection=k_4b, BackwardPropagation=True, noDiagnostics=True, **seed_kw))
    acc.merge(CKF2Cfg(cf, name="CKF_woIFT", maskedLayers=[0, 1, 2, 3, 4, 5], actsOutputTag="s230_3st_fwd", OutputCollection=k_3f, BackwardPropagation=False, noDiagnostics=True, **seed_kw))
    acc.merge(CKF2Cfg(cf, name="CKF_Back_woIFT", maskedLayers=[0, 1, 2, 3, 4, 5], actsOutputTag="s230_3st_bwd", OutputCollection=k_3b, BackwardPropagation=True, noDiagnostics=True, **seed_kw))
    acc.merge(MergeTrackCfg(cf, TrackCollectionForward=k_4f, TrackCollectionBackward=k_4b, MergeTrackCollection=k_4m))

    cov_result = {"executed": False}
    exp_run, exp_ev = int(args.expected_run), int(args.expected_event_id)

    class S230CovDumperAlg(PyAthena.Alg):
        def __init__(self, name="S230CovDumperAlg"):
            super(S230CovDumperAlg, self).__init__(name, OutputLevel=INFO)

        def execute(self):
            sg = self.evtStore
            ei = sg["EventInfo"]
            got_run, got_ev = int(ei.runNumber()), int(ei.eventNumber())
            if got_run != exp_run or got_ev != exp_ev:
                self.msg.error(f"Event mismatch: expected ({exp_run},{exp_ev}) got ({got_run},{got_ev})")
                return PyAthena.StatusCode.Failure

            def _get_first(keys):
                for k in keys:
                    try:
                        tc = sg[k]
                        if tc is not None and len(tc) > 0:
                            return k, tc
                    except Exception:
                        continue
                return "", None

            ok_k, tc_orig = _get_first(orig_keys)
            r4_k, tc_4r16 = _get_first((k_4m, k_4b, k_4f))
            cov_result.update({
                "executed": True, "run": got_run, "event_id": got_ev,
                "orig_sg_key": ok_k, "r4_sg_key": r4_k,
                "orig": _extract_track_cov_payload(tc_orig, rotated=False),
                "4r16": _extract_track_cov_payload(tc_4r16, rotated=True),
            })
            return PyAthena.StatusCode.Success

    itemList = [
        "xAOD::EventInfo#*", "xAOD::EventAuxInfo#*",
        "xAOD::FaserTriggerData#*", "xAOD::FaserTriggerDataAux#*",
        "xAOD::FaserEventInfo#*", "xAOD::FaserEventInfoAux#*",
        "xAOD::FaserLHCData#*", "xAOD::FaserLHCDataAux#*",
        "xAOD::WaveformHitContainer#*", "xAOD::WaveformHitAuxContainer#*",
        "xAOD::WaveformClock#*", "xAOD::WaveformClockAuxInfo#*",
        "xAOD::CalorimeterHitContainer#*", "xAOD::CalorimeterHitAuxContainer#*",
        "FaserSCT_RDO_Container#SCT_RDOs*",
        "FaserSCT_SpacePointContainer#SCT_SpacePointContainer",
        "Tracker::FaserSCT_ClusterContainer#SCT_ClusterContainer",
    ]
    if args.distinct_sg_keys:
        itemList.extend([
            "TrackCollection#S230_CKFTrackCollection*",
            "TrackCollection#S230_SegmentFit",
            "TrackCollection#S230_Segments",
        ])
    else:
        # Omit Segments & CKFTrackCollectionMerge: faser_ntuple_maker.py runs GhostBustersCfg & MergeTrackCfg
        itemList.extend([
            "TrackCollection#CKFTrackCollection",
            "TrackCollection#CKFTrackCollectionBackward",
            "TrackCollection#CKFTrackCollectionWithoutIFT",
            "TrackCollection#CKFTrackCollectionBackwardWithoutIFT",
            "TrackCollection#SegmentFit",
        ])
    acc.merge(OutputStreamCfg(cf, "xAOD", itemList, disableEventTag=True))

    replicaSvc = acc.getService("DBReplicaSvc")
    replicaSvc.COOLSQLiteVetoPattern = ""
    replicaSvc.UseCOOLSQLite = True
    replicaSvc.UseCOOLFrontier = False
    replicaSvc.UseGeomSQLite = True
    # Must call foreach_component BEFORE adding PyAthena.Alg (CfgPyAlgorithm has no _descriptors)
    acc.foreach_component("*").OutputLevel = INFO
    acc.addEventAlgo(S230CovDumperAlg("S230CovDumperAlg"))
    acc.getService("MessageSvc").Format = "% F%40W%S%7W%R%T %0W%M"

    sc = acc.run(maxEvents=1)
    if not sc.isSuccess() or not cov_result.get("executed"):
        raise RuntimeError(f"Retrack Athena run failed for ({exp_run}, {exp_ev})")
    Path(args.cov_json).write_text(json.dumps(cov_result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


RETRACK_REDUCER_PY_SRC = r'''#!/usr/bin/env python3
"""Env A (LCG_109) single-core compact Zstd-9 reducer for Stage 230 Mode B (xaod_retrack)."""
from __future__ import annotations
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"
import argparse, json, math, time
from array import array
from pathlib import Path
import ROOT

MEV_TO_GEV, SENTINEL, NAN = 1.0e-3, 1.0e5, float("nan")
K_ST1, K_ST2, K_ST3 = 0x03F000, 0x000FC0, 0x00003F
SEG_Z_WINDOWS = ((-2100.0, -1700.0), (-150.0, 250.0), (1050.0, 1450.0), (2250.0, 2650.0))
TRK_F = (
    "p0", "pz0", "px0", "py0", "x0", "y0", "z0",
    "p1", "pz1", "px1", "py1", "x1", "y1", "z1",
    "chi2", "ndof", "chi2_ndf", "r_max", "x_max", "y_max", "z_max",
    "r_ift", "x_ift", "y_ift", "r_vn", "x_vn", "y_vn", "theta", "phi",
)


def _vf(vec, i, d=NAN, extrap=False):
    if vec is None or i < 0 or i >= len(vec):
        return d
    try:
        v = float(vec[i])
        return d if (not math.isfinite(v) or (extrap and abs(v) >= SENTINEL)) else v
    except Exception:
        return d


def _vi(vec, i, d=0):
    if vec is None or i < 0 or i >= len(vec):
        return d
    try:
        return int(vec[i])
    except Exception:
        return d


def _si(t, b, pres, d=0):
    try:
        return int(getattr(t, b)) if b in pres else d
    except Exception:
        return d


def _read_single_phys(path: Path, expected_ev: int, *, is_4st: bool, want_gseg: bool):
    f = ROOT.TFile.Open(str(path), "READ")
    if not f or f.IsZombie():
        raise RuntimeError(f"Cannot open {path}")
    try:
        t = f.Get("nt")
        if not t or int(t.GetEntries()) != 1:
            raise RuntimeError(f"Expected 1 entry in {path}, got {int(t.GetEntries()) if t else -1}")
        t.GetEntry(0)
        pres = {b.GetName() for b in t.GetListOfBranches()}
        ev = _si(t, "eventID", pres, -1)
        if ev != expected_ev:
            raise RuntimeError(f"PHYS eventID mismatch in {path}: got {ev} expected {expected_ev}")
        lt = _si(t, "longTracks", pres, 0)
        ncl = [_si(t, f"nClusters{k}", pres, -1) for k in range(4)]
        p0v = t.Track_p0 if "Track_p0" in pres else None
        pz0v = t.Track_pz0 if "Track_pz0" in pres else p0v
        n = len(p0v) if p0v is not None else 0
        has_st = all(f"Track_InStation{k}" in pres for k in (1, 2, 3))
        bi, best_pz = -1, -1.0e30
        for i in range(n):
            if has_st and not (int(t.Track_InStation1[i]) > 0 and int(t.Track_InStation2[i]) > 0 and int(t.Track_InStation3[i]) > 0):
                continue
            pz = float(pz0v[i]) if pz0v is not None else float(p0v[i])
            if math.isfinite(pz) and pz > best_pz:
                best_pz, bi = pz, i
        ld = None
        if bi >= 0:
            g = lambda b, ex=False: _vf(getattr(t, b) if b in pres else None, bi, extrap=ex)
            hs, nh0, nmeas = 0, -1, -1
            if "Track_hitSet" in pres and t.Track_hitSet is not None:
                raw_hs = [int(t.Track_hitSet[j]) for j in range(len(t.Track_hitSet))]
                n_raw_hs = len(raw_hs)
                raw_nm = [int(t.Track_nMeasurements[j]) for j in range(len(t.Track_nMeasurements))] if ("Track_nMeasurements" in pres and t.Track_nMeasurements is not None) else []
                if n_raw_hs > n:
                    keep = [j for j, h in enumerate(raw_hs) if (h & K_ST1) and (h & K_ST2) and (h & K_ST3)]
                    raw_hs = [raw_hs[j] for j in keep]
                    if len(raw_nm) == n_raw_hs:
                        raw_nm = [raw_nm[j] for j in keep]
                if len(raw_hs) == n:
                    hs = raw_hs[bi]
                    nh0 = bin((hs >> 18) & 0x3F).count("1")
                    if len(raw_nm) == n:
                        nmeas = raw_nm[bi]
            elif "Track_nMeasurements" in pres and t.Track_nMeasurements is not None and len(t.Track_nMeasurements) == n:
                nmeas = int(t.Track_nMeasurements[bi])
            p0, px0, py0, pz0 = g("Track_p0") * MEV_TO_GEV, g("Track_px0") * MEV_TO_GEV, g("Track_py0") * MEV_TO_GEV, g("Track_pz0") * MEV_TO_GEV
            p1, px1, py1, pz1 = g("Track_p1") * MEV_TO_GEV, g("Track_px1") * MEV_TO_GEV, g("Track_py1") * MEV_TO_GEV, g("Track_pz1") * MEV_TO_GEV
            chi2, ndof = g("Track_Chi2"), g("Track_nDoF")
            xvn, yvn, xift, yift = g("Track_X_atVetoNu", True), g("Track_Y_atVetoNu", True), g("Track_X_atVetoStation2", True), g("Track_Y_atVetoStation2", True)
            xm, ym, zm, rm = g("Track_x_atMaxRadius", True), g("Track_y_atMaxRadius", True), g("Track_z_atMaxRadius", True), g("Track_r_atMaxRadius", True)
            ld = {
                "charge": _vi(t.Track_charge if "Track_charge" in pres else None, bi, 0),
                "n_meas": nmeas, "n_layers": _vi(t.Track_nLayers if "Track_nLayers" in pres else None, bi, 0),
                "in_st0": 1 if _vi(t.Track_InStation0 if "Track_InStation0" in pres else None, bi, 0) > 0 else 0,
                "n_s0_sides": nh0, "hit_set": hs & 0xFFFFFFFF,
                "is_fwd": _vi(t.Track_isForward if "Track_isForward" in pres else None, bi, -1),
                "p0": p0, "pz0": pz0, "px0": px0, "py0": py0,
                "x0": g("Track_x0", True), "y0": g("Track_y0", True), "z0": g("Track_z0", True),
                "p1": p1, "pz1": pz1, "px1": px1, "py1": py1,
                "x1": g("Track_x1", True), "y1": g("Track_y1", True), "z1": g("Track_z1", True),
                "chi2": chi2, "ndof": ndof, "chi2_ndf": (chi2 / ndof) if (math.isfinite(chi2) and ndof > 0.0) else NAN,
                "r_max": rm, "x_max": xm, "y_max": ym, "z_max": zm,
                "x_ift": xift, "y_ift": yift, "r_ift": math.hypot(xift, yift) if (math.isfinite(xift) and math.isfinite(yift)) else NAN,
                "x_vn": xvn, "y_vn": yvn, "r_vn": math.hypot(xvn, yvn) if (math.isfinite(xvn) and math.isfinite(yvn)) else NAN,
                "theta": (1000.0 * math.atan2(math.hypot(px0, py0), pz0)) if (math.isfinite(px0) and math.isfinite(py0) and pz0 > 0.0) else NAN,
                "phi": math.atan2(ym, xm) if (math.isfinite(xm) and math.isfinite(ym)) else (math.atan2(py0, px0) if (math.isfinite(px0) and math.isfinite(py0)) else NAN),
            }
        gsegs = [{"n": 0, "x": NAN, "y": NAN, "z": NAN, "tx": NAN, "ty": NAN, "chi2_ndf": NAN} for _ in range(4)]
        if want_gseg and "GhostBustedTrackSegment_x" in pres and t.GhostBustedTrackSegment_x is not None:
            xs = t.GhostBustedTrackSegment_x
            ys, zs = t.GhostBustedTrackSegment_y, t.GhostBustedTrackSegment_z
            pxs, pys, pzs = t.GhostBustedTrackSegment_px, t.GhostBustedTrackSegment_py, t.GhostBustedTrackSegment_pz
            c2s = t.GhostBustedTrackSegment_Chi2 if "GhostBustedTrackSegment_Chi2" in pres else None
            nds = t.GhostBustedTrackSegment_nDoF if "GhostBustedTrackSegment_nDoF" in pres else None
            by_st = [[], [], [], []]
            for i in range(len(xs)):
                x, y, z = _vf(xs, i), _vf(ys, i), _vf(zs, i)
                if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                    continue
                for k, (zlo, zhi) in enumerate(SEG_Z_WINDOWS):
                    if zlo <= z <= zhi:
                        px, py, pz, c2, nd = _vf(pxs, i), _vf(pys, i), _vf(pzs, i), _vf(c2s, i), _vf(nds, i)
                        tx = px / pz if (math.isfinite(px) and math.isfinite(pz) and abs(pz) > 1e-9) else NAN
                        ty = py / pz if (math.isfinite(py) and math.isfinite(pz) and abs(pz) > 1e-9) else NAN
                        c2n = c2 / nd if (math.isfinite(c2) and math.isfinite(nd) and nd > 0.0) else NAN
                        by_st[k].append((x, y, z, tx, ty, c2n))
                        break
            for k, cands in enumerate(by_st):
                gsegs[k]["n"] = len(cands)
                if cands:
                    best = min(cands, key=lambda c: c[5] if math.isfinite(c[5]) else 1.0e30)
                    gsegs[k].update(zip(("x", "y", "z", "tx", "ty", "chi2_ndf"), best))
        return {"longTracks": lt, "prop_err": _si(t, "Track_PropagationError", pres, 0), "n_clusters": ncl, "lead": ld, "gsegs": gsegs}
    finally:
        f.Close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-json", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--wall-s", type=float, default=0.0)
    ap.add_argument("--cpu-s", type=float, default=0.0)
    args = ap.parse_args()
    t0 = time.monotonic()

    job = json.loads(Path(args.job_json).read_text(encoding="utf-8"))
    events = list(job["events"])
    wdir = Path(args.work_dir)

    ib_n = [
        "run", "period_id", "region_tag", "is_red30", "is_raw30", "aux_ok", "xaod_entry_idx",
        "used_ext260", "used_distinct_sg", "cov_frame_orig", "cov_frame_4r16", "cov_pd_orig", "cov_pd_4r16",
        "n_clusters0", "n_clusters1", "n_clusters2", "n_clusters3", "gseg0_n", "gseg1_n", "gseg2_n", "gseg3_n",
    ]
    for cfg in ("orig3st", "r4st", "r3st"):
        for q in ("longTracks", "has_lead", "charge", "n_meas", "n_layers", "in_st0", "n_s0_sides", "prop_err", "is_fwd"):
            ib_n.append(f"{cfg}_{q}")
    for tag in ("orig", "4r16"):
        for sl in ("first", "st0", "st1", "st2", "st3"):
            ib_n.append(f"has_cov_{tag}_{sl}")
    ub_n = ["orig3st_hit_set", "r4st_hit_set", "r3st_hit_set"]
    fb_n = ["orig_xaod_pz0", "orig_xaod_r_max", "orig_xaod_dpz0", "orig_xaod_drmax"]
    for cfg in ("orig3st", "r4st", "r3st"):
        for q in TRK_F:
            fb_n.append(f"{cfg}_{q}")
    for k in range(4):
        for q in ("x", "y", "z", "tx", "ty", "chi2_ndf"):
            fb_n.append(f"gseg{k}_{q}")

    fout = ROOT.TFile.Open(args.out_root, "RECREATE", "", int(ROOT.CompressionSettings(ROOT.RCompressionSetting.EAlgorithm.kZSTD, 9)))
    if not fout or fout.IsZombie():
        raise RuntimeError(f"Cannot create {args.out_root}")
    ot = ROOT.TTree("s230_xaod_retrack", "Stage 230 real-data 4ST-KF+GeoRotation xAOD retrack + 5x5 cov")
    ib = {k: array("i", [0]) for k in ib_n}
    ub = {k: array("I", [0]) for k in ub_n}
    lb = {"event_id": array("q", [0])}
    fb = {k: array("f", [0.0]) for k in fb_n}
    arr_d = {}
    for m, tc in ((ib, "I"), (ub, "i"), (lb, "L"), (fb, "F")):
        for k, a in m.items():
            ot.Branch(k, a, f"{k}/{tc}")
    for tag in ("orig", "4r16"):
        for sl in ("first", "st0", "st1", "st2", "st3"):
            for pref, dim in (("cov15", 15), ("pos6", 6), ("basis6", 6)):
                bn = f"{pref}_{tag}_{sl}"
                arr_d[bn] = array("d", [NAN] * dim)
                ot.Branch(bn, arr_d[bn], f"{bn}[{dim}]/D")

    n_4st_pop = 0
    n_cov_pd_orig = 0
    n_cov_pd_4r16 = 0
    max_dpz0 = 0.0
    max_drmax = 0.0

    for idx, ev in enumerate(events):
        edir = wdir / f"ev_{idx:03d}"
        run_id, ev_id = int(ev["run"]), int(ev["event_id"])
        p4 = _read_single_phys(edir / "phys_4r16.root", ev_id, is_4st=True, want_gseg=True)
        p3 = _read_single_phys(edir / "phys_3r16.root", ev_id, is_4st=False, want_gseg=False)
        cov = json.loads((edir / "cov_event.json").read_text(encoding="utf-8"))

        ib["run"][0], lb["event_id"][0] = run_id, ev_id
        ib["period_id"][0], ib["region_tag"][0] = int(ev["period_id"]), int(ev["region_tag"])
        ib["is_red30"][0], ib["is_raw30"][0], ib["aux_ok"][0] = int(ev["is_red30"]), int(ev["is_raw30"]), int(ev["aux_ok"])
        ib["xaod_entry_idx"][0] = int(ev["xaod_entry_idx"])
        ib["used_ext260"][0] = int(bool(job.get("use_ext260", False)))
        ib["used_distinct_sg"][0] = int(bool(job.get("distinct_sg_keys", False)))
        ib["cov_frame_orig"][0], ib["cov_frame_4r16"][0] = 0, 1
        for k in range(4):
            ib[f"n_clusters{k}"][0] = p4["n_clusters"][k]
            ib[f"gseg{k}_n"][0] = p4["gsegs"][k]["n"]
            for q in ("x", "y", "z", "tx", "ty", "chi2_ndf"):
                fb[f"gseg{k}_{q}"][0] = p4["gsegs"][k][q]

        # Orig 3ST from forensics manifest (exact official PHYS values) + xAOD parity check
        ib["orig3st_longTracks"][0] = int(ev["phys_longTracks"])
        ib["orig3st_has_lead"][0] = 1
        ib["orig3st_charge"][0] = int(ev["phys_charge"])
        ib["orig3st_n_meas"][0] = -1
        ib["orig3st_n_layers"][0] = int(ev["phys_n_layers"])
        ib["orig3st_in_st0"][0] = int(ev["phys_in_st0"])
        ib["orig3st_n_s0_sides"][0] = int(ev["phys_n_s0_sides"])
        ib["orig3st_prop_err"][0] = int(ev["phys_prop_err"])
        ib["orig3st_is_fwd"][0] = 0
        ub["orig3st_hit_set"][0] = int(ev["phys_hit_set"]) & 0xFFFFFFFF
        for q in TRK_F:
            pk = f"phys_{q}"
            fb[f"orig3st_{q}"][0] = float(ev[pk]) if pk in ev else NAN

        # Retracked 4ST & 3ST from fresh Stage 16B PHYS
        for cfg, pdata in (("r4st", p4), ("r3st", p3)):
            ib[f"{cfg}_longTracks"][0] = pdata["longTracks"]
            ib[f"{cfg}_prop_err"][0] = pdata["prop_err"]
            ld = pdata["lead"]
            ib[f"{cfg}_has_lead"][0] = 1 if ld else 0
            if ld:
                if cfg == "r4st":
                    n_4st_pop += 1
                for q in ("charge", "n_meas", "n_layers", "in_st0", "n_s0_sides", "is_fwd"):
                    ib[f"{cfg}_{q}"][0] = ld[q]
                ub[f"{cfg}_hit_set"][0] = ld["hit_set"]
                for q in TRK_F:
                    fb[f"{cfg}_{q}"][0] = ld[q]
            else:
                for q in ("charge", "n_layers", "in_st0"):
                    ib[f"{cfg}_{q}"][0] = 0
                for q in ("n_meas", "n_s0_sides", "is_fwd"):
                    ib[f"{cfg}_{q}"][0] = -1
                ub[f"{cfg}_hit_set"][0] = 0
                for q in TRK_F:
                    fb[f"{cfg}_{q}"][0] = NAN

        # Covariance payloads + Orig_3ST parity check against PHYS
        orig_c = cov.get("orig", {})
        r4_c = cov.get("4r16", {})
        ox_pz = float(orig_c.get("lead_pz0_gev", NAN)) if orig_c.get("has_track") else NAN
        ox_rm = float(orig_c.get("lead_r_max_mm", NAN)) if orig_c.get("has_track") else NAN
        dpz = abs(ox_pz - float(ev["phys_pz0"])) if math.isfinite(ox_pz) else NAN
        drm = abs(ox_rm - float(ev["phys_r_max"])) if math.isfinite(ox_rm) else NAN
        fb["orig_xaod_pz0"][0], fb["orig_xaod_r_max"][0] = ox_pz, ox_rm
        fb["orig_xaod_dpz0"][0], fb["orig_xaod_drmax"][0] = dpz, drm
        if math.isfinite(dpz):
            max_dpz0 = max(max_dpz0, dpz)
        else:
            max_dpz0 = float("inf")
        if math.isfinite(drm):
            max_drmax = max(max_drmax, drm)
        else:
            max_drmax = float("inf")

        pd_o = 1 if (orig_c.get("has_track") and orig_c.get("cov_pd")) else 0
        pd_4 = 1 if (r4_c.get("has_track") and r4_c.get("cov_pd")) else 0
        ib["cov_pd_orig"][0], ib["cov_pd_4r16"][0] = pd_o, pd_4
        n_cov_pd_orig += pd_o
        n_cov_pd_4r16 += pd_4

        for tag, cobj in (("orig", orig_c), ("4r16", r4_c)):
            sts = cobj.get("stations", {}) if cobj.get("has_track") else {}
            slot_map = {"first": cobj.get("first") if cobj.get("has_track") else None}
            for k in range(4):
                slot_map[f"st{k}"] = sts.get(str(k))
            for sl, rec in slot_map.items():
                ib[f"has_cov_{tag}_{sl}"][0] = 1 if rec else 0
                for pref, dim in (("cov15", 15), ("pos6", 6), ("basis6", 6)):
                    buf = arr_d[f"{pref}_{tag}_{sl}"]
                    vals = rec[pref] if rec else [NAN] * dim
                    for j in range(dim):
                        buf[j] = float(vals[j])
        ot.Fill()

    fout.Write("", ROOT.TObject.kOverwrite)
    fout.Close()

    summary = {
        "status": "ok", "mode": "xaod_retrack", "config_version": job["config_version"],
        "job_id": job["job_id"], "era_label": job.get("era_label", ""), "config_hash": job["config_hash"],
        "is_canary": bool(job["is_canary"]), "n_events": len(events),
        "n_4st_pop": n_4st_pop, "n_cov_pd_orig": n_cov_pd_orig, "n_cov_pd_4r16": n_cov_pd_4r16,
        "max_abs_dpz0": round(max_dpz0, 6) if math.isfinite(max_dpz0) else 999.0,
        "max_abs_drmax": round(max_drmax, 6) if math.isfinite(max_drmax) else 999.0,
        "cond_2022": job["cond_2022"], "cond_2324": job["cond_2324"],
        "use_ext260": bool(job["use_ext260"]), "distinct_sg_keys": bool(job["distinct_sg_keys"]),
        "zero_xaods_on_eos": True, "blinding_leaked_data": 0,
        "shard_size_mb": round(Path(args.out_root).stat().st_size / 1048576.0, 4),
        "wall_s": round(float(args.wall_s) + (time.monotonic() - t0), 3), "cpu_s": round(float(args.cpu_s), 3),
    }
    Path(args.out_json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


# ---------------------------------------------------------------------------
# 5. Mode C (`mfis_3dyoke`): Job Builder, MC Cov Extractor & Env A Reducer
# ---------------------------------------------------------------------------

def _make_mc_job(
    job_id: str, tag: str, run_id: int, seg: int, geom: str, nev: int,
    is_canary: bool, st: dict[str, Any], strata_hash: str, *,
    do_cov_extract: bool, max_cov_events: int,
) -> dict[str, Any]:
    job: dict[str, Any] = {
        "job_id": job_id, "mode": "mfis_3dyoke", "config_version": CONFIG_VERSION, "short_tag": tag,
        "run": run_id, "segment": seg, "geom": geom, "nevents": nev, "is_mc": True, "is_canary": is_canary,
        "rng_seed_key": f"FaserMC-{tag}-{run_id:06d}-{seg:05d}-HITS.root",
        "strata_hash": strata_hash, "stratum_id": int(st["stratum_id"]), "stratum_name": str(st["name"]),
        "e_band": int(st["e_band"]), "pos_mode": str(st["pos_mode"]), "ang_mode": str(st["ang_mode"]),
        "use_s16": True, "do_4st": True, "use_ext260": True,
        "do_cov_extract": bool(do_cov_extract), "max_cov_events": int(max_cov_events),
        **{
            k: float(st[k])
            for k in (
                "x_min_mm", "x_max_mm", "y_min_mm", "y_max_mm", "xpos_mm", "ypos_mm", "zpos_mm",
                "r_min_mm", "r_max_mm", "tx0_rad", "ty0_rad", "half_tx_rad", "half_ty_rad",
                "sigma_theta_rad", "min_e_gev", "max_e_gev",
            )
        },
    }
    job["config_hash"] = compute_job_config_hash(job)
    assert_mc_only_s230_job(job)
    return job


def build_mfis_jobs(*, is_canary: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    strata = finalize_strata(S230_MFIS_STRATA_SPEC, weight_key="units")
    if sum(int(s["units"]) for s in strata) != 60:
        raise RuntimeError("S230 MFIS strata units must sum to 60")
    shash = compute_strata_hash(strata)
    if is_canary:
        jobs = [
            _make_mc_job("canary_mfis_mc04_s0", "S230M4C", 293902, 0, "TI12MC04", 200, True, strata[0], shash, do_cov_extract=True, max_cov_events=200),
            _make_mc_job("canary_mfis_calonu_s5", "S230CNC", 293903, 0, "TI12MCCaloNu", 200, True, strata[5], shash, do_cov_extract=False, max_cov_events=0),
        ]
    else:
        jobs = []
        for glbl, tag, run_id, geom, mult in (
            ("mc04", "S230M4", 293002, "TI12MC04", 2),
            ("calonu", "S230CN", 293003, "TI12MCCaloNu", 1),
        ):
            seg = 0
            for st in strata:
                for _ in range(int(st["units"]) * mult):
                    do_cov = (geom == "TI12MC04" and seg == 0)
                    jobs.append(
                        _make_mc_job(
                            f"mfis_{glbl}_s{int(st['stratum_id']):02d}_seg{seg:03d}",
                            tag, run_id, seg, geom, 2000, False, st, shash,
                            do_cov_extract=do_cov, max_cov_events=(1000 if do_cov else 0),
                        )
                    )
                    seg += 1
    assert_unique_seeds(jobs)
    return jobs, strata, shash


MC_COV_EXTRACT_PY_SRC = r'''#!/usr/bin/env python3
"""Env C Athena CA driver extracting exact 5x5 bound covariances from MC04 xAOD subset."""
from __future__ import annotations
import argparse, json
from pathlib import Path

''' + COV_EXTRACTOR_COMMON_PY + r'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xaod-in", required=True)
    ap.add_argument("--geom", required=True)
    ap.add_argument("--max-events", required=True, type=int)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    from AthenaCommon.Configurable import Configurable
    Configurable.configurableRun3Behavior = True
    from AthenaCommon.Constants import INFO
    from AthenaPoolCnvSvc.PoolReadConfig import PoolReadCfg
    from AthenaPython import PyAthena
    from CalypsoConfiguration.AllConfigFlags import initConfigFlags
    from CalypsoConfiguration.MainServicesConfig import MainServicesCfg
    from FaserGeoModel.FaserGeoModelConfig import FaserGeometryCfg
    from TrkAlgorithms.MergeTracksConfig import MergeTrackCfg

    cf = initConfigFlags()
    cf.Input.Files = [args.xaod_in]
    cf.Input.isMC = True
    cf.IOVDb.DatabaseInstance = "OFLP200"
    cf.Input.ProjectName = "data21"
    cf.Common.isOnline = False
    cf.GeoModel.FaserVersion = "FASERNU-04" if args.geom == "TI12MC04" else "FASERNU-CALONU"
    cf.IOVDb.GlobalTag = "OFLCOND-FASER-06" if args.geom == "TI12MC04" else "OFLCOND-FASER-CALONU"
    cf.Detector.GeometryFaserSCT = True
    cf.TrackingGeometry.GeometryRotation = True
    cf.TrackingGeometry.MaterialSource = "RotatedInput"
    cf.Exec.MaxEvents = int(args.max_events)
    cf.lock()

    acc = MainServicesCfg(cf)
    acc.merge(PoolReadCfg(cf))
    acc.merge(FaserGeometryCfg(cf))
    acc.merge(MergeTrackCfg(cf, TrackCollectionForward="CKFTrackCollection",
                            TrackCollectionBackward="CKFTrackCollectionBackward",
                            MergeTrackCollection="CKFTrackCollectionMerge"))

    records = {}

    class S230McCovAlg(PyAthena.Alg):
        def __init__(self, name="S230McCovAlg"):
            super(S230McCovAlg, self).__init__(name, OutputLevel=INFO)

        def execute(self):
            sg = self.evtStore
            ei = sg["EventInfo"]
            ev_id = int(ei.eventNumber())

            def _get(keys):
                for k in keys:
                    try:
                        tc = sg[k]
                        if tc is not None and len(tc) > 0:
                            return tc
                    except Exception:
                        continue
                return None

            tc3 = _get(("CKFTrackCollectionBackwardWithoutIFT", "CKFTrackCollectionWithoutIFT"))
            tc4 = _get(("CKFTrackCollectionMerge", "CKFTrackCollectionBackward", "CKFTrackCollection"))
            records[str(ev_id)] = {
                "3st": _extract_track_cov_payload(tc3, rotated=True),
                "4st": _extract_track_cov_payload(tc4, rotated=True),
            }
            return PyAthena.StatusCode.Success

    acc.foreach_component("*").OutputLevel = INFO
    acc.addEventAlgo(S230McCovAlg("S230McCovAlg"))
    acc.getService("MessageSvc").Format = "% F%40W%S%7W%R%T %0W%M"
    sc = acc.run(maxEvents=int(args.max_events))
    if not sc.isSuccess():
        raise RuntimeError("S230McCovAlg failed")
    Path(args.out_json).write_text(json.dumps(records), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


MFIS_REDUCER_PY_SRC = r'''#!/usr/bin/env python3
"""Env A (LCG_109) single-core compact Zstd-9 reducer for S230 Mode C (mfis_3dyoke)."""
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
ALLOWED_RUNS = {293002, 293003, 293902, 293903}
K_ST1, K_ST2, K_ST3 = 0x03F000, 0x000FC0, 0x00003F
SEG_Z_WINDOWS = ((-2100.0, -1700.0), (-150.0, 250.0), (1050.0, 1450.0), (2250.0, 2650.0))

P2_SCINT = (
    "q0_raw", "q1_raw", "q0_red", "q1_red", "dt0", "dt1", "v10_q_raw", "v11_q_raw",
    "v20_q", "v21_q", "tim_q_match", "ps0_q", "ps1_q", "gm0_q_raw", "gm1_q_raw",
    "calo_e_em_gev", "calo_q_sum", "gm0_dt_raw", "gm1_dt_raw", "dt_tof_ps_v2",
)
P2_L3_MAP = (
    ("truth_hit_ratio", "thr"), ("p0_gev", "p0"), ("pz0_gev", "pz0"), ("px0_gev", "px0"), ("py0_gev", "py0"),
    ("x0", "x0"), ("y0", "y0"), ("z0", "z0"), ("p1_gev", "p1"), ("pz1_gev", "pz1"), ("px1_gev", "px1"),
    ("py1_gev", "py1"), ("x1", "x1"), ("y1", "y1"), ("z1", "z1"), ("ndof", "ndof"), ("chi2", "chi2"),
    ("chi2_ndf", "chi2_ndf"), ("theta_mrad", "theta"), ("phi_rad", "phi"), ("r_max", "r_max"),
    ("x_max", "x_max"), ("y_max", "y_max"), ("z_max", "z_max"),
    ("r_ift", "r_ift"), ("x_ift", "x_ift"), ("y_ift", "y_ift"), ("r_vn", "r_vn"), ("x_vn", "x_vn"),
    ("y_vn", "y_vn"), ("x_trig", "x_trig"), ("y_trig", "y_trig"),
)
P2_L4_MAP = (
    ("p0_4st", "p0"), ("pz0_4st", "pz0"), ("px0_4st", "px0"), ("py0_4st", "py0"),
    ("ndof_4st", "ndof"), ("chi2_4st", "chi2"), ("chi2_ndf_4st", "chi2_ndf"),
    ("theta_4st", "theta"), ("phi_4st", "phi"),
    ("r_max_4st", "r_max"), ("x_max_4st", "x_max"), ("y_max_4st", "y_max"), ("z_max_4st", "z_max"),
    ("r_ift_4st", "r_ift"), ("x_ift_4st", "x_ift"), ("y_ift_4st", "y_ift"),
    ("r_vn_4st", "r_vn"), ("x_vn_4st", "x_vn"), ("y_vn_4st", "y_vn"),
    ("px1_4st", "px1"), ("py1_4st", "py1"), ("pz1_4st", "pz1"), ("thr_4st", "thr"),
)


def _sf(t, b, pres, d=NAN):
    try:
        v = float(getattr(t, b)) if b in pres else d
        return v if math.isfinite(v) else d
    except Exception:
        return d


def _si(t, b, pres, d=0):
    try:
        return int(getattr(t, b)) if b in pres else d
    except Exception:
        return d


def _vf(vec, i, d=NAN, extrap=False):
    if vec is None or i < 0 or i >= len(vec):
        return d
    try:
        v = float(vec[i])
        return d if (not math.isfinite(v) or (extrap and abs(v) >= SENTINEL)) else v
    except Exception:
        return d


def _vi(vec, i, d=0):
    if vec is None or i < 0 or i >= len(vec):
        return d
    try:
        return int(vec[i])
    except Exception:
        return d


def _pack_vn_status(s0: int, s1: int) -> int:
    out, fatal = 0, (1 << 3) | (1 << 6) | (1 << 7) | (1 << 8)
    for bit, st in ((0, s0), (1, s1)):
        if st in (0, 512):
            out |= 1 << bit
        if st >= 0 and (st & (1 << 2)):
            out |= 1 << (2 + bit)
        if st >= 0 and (st & (1 << 4)):
            out |= 1 << (4 + bit)
        if st >= 0 and (st & ~0x3FF) == 0 and (st & fatal) == 0:
            out |= 1 << (6 + bit)
    return out


def _open_nt(path: str, *, need_truth: bool):
    f = ROOT.TFile.Open(str(path), "READ")
    if not f or f.IsZombie():
        raise RuntimeError(f"Cannot open {path}")
    t = f.Get("nt")
    if not t:
        raise RuntimeError(f"Missing TTree 'nt' in {path}")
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
        "Track_nMeasurements", "Track_nDoF", "Track_Chi2", "Track_hitSet",
        "Track_r_atMaxRadius", "Track_x_atMaxRadius", "Track_y_atMaxRadius", "Track_z_atMaxRadius",
        "Track_X_atVetoNu", "Track_Y_atVetoNu", "Track_X_atVetoStation2", "Track_Y_atVetoStation2",
        "Track_X_atTrig", "Track_Y_atTrig", "t_truthHitRatio", "t_pdg", "Track_t_pdg", "Track_truth_pdg",
    ] + [f"Track_{q}{s}" for s in (0, 1) for q in ("p", "px", "py", "pz", "x", "y", "z")] + [f"Track_InStation{k}" for k in range(4)]
    if need_truth:
        needed += [
            "truth_pdg", "truth_px", "truth_py", "truth_pz", "truth_E", "truth_m",
            "truth_prod_x", "truth_prod_y", "truth_prod_z", "truth_isFiducial",
            "VetoNu0_raw_charge", "VetoNu1_raw_charge", "VetoNu0_reduced_charge", "VetoNu1_reduced_charge",
            "VetoNu0_localtime", "VetoNu1_localtime", "VetoNu0_status", "VetoNu1_status",
            "VetoGm0_raw_charge", "VetoGm1_raw_charge", "VetoGm0_localtime", "VetoGm1_localtime",
            "Preshower0_charge", "Preshower1_charge", "Preshower0_raw_charge", "Preshower1_raw_charge",
            "Preshower0_localtime", "Preshower1_localtime",
            "Calo_total_E_EM", "CaloHi_total_E_EM", "CaloLo_total_E_EM",
        ] + [f"nClusters{k}" for k in range(4)] \
          + [f"GhostBustedTrackSegment_{q}" for q in ("x", "y", "z", "px", "py", "pz", "Chi2", "nDoF")] \
          + [f"Timing{k}_{q}" for k in range(4) for q in ("charge", "raw_charge")] \
          + [f"{cp}{k}_raw_charge" for cp in ("CaloHi", "Calo") for k in range(4)] \
          + [f"truth_st{k}_{q}" for k in range(4) for q in ("x", "y", "z", "px", "py", "pz")] \
          + [b for b in vm.values() if b]
    t.SetBranchStatus("*", 0)
    pres = {b for b in needed if has(b)}
    for b in pres:
        t.SetBranchStatus(b, 1)
    return f, t, pres, vm


def _extract_segments(t, pres, truth_st_xy):
    xs = t.GhostBustedTrackSegment_x if "GhostBustedTrackSegment_x" in pres else None
    out = [{"x": NAN, "y": NAN, "tx": NAN, "ty": NAN} for _ in range(4)]
    if xs is None or len(xs) <= 0:
        return out
    ys, zs, pxs, pys, pzs = t.GhostBustedTrackSegment_y, t.GhostBustedTrackSegment_z, t.GhostBustedTrackSegment_px, t.GhostBustedTrackSegment_py, t.GhostBustedTrackSegment_pz
    c2s = t.GhostBustedTrackSegment_Chi2 if "GhostBustedTrackSegment_Chi2" in pres else None
    nds = t.GhostBustedTrackSegment_nDoF if "GhostBustedTrackSegment_nDoF" in pres else None
    by_st = [[], [], [], []]
    for i in range(len(xs)):
        x, y, z = _vf(xs, i), _vf(ys, i), _vf(zs, i)
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            continue
        for k, (zlo, zhi) in enumerate(SEG_Z_WINDOWS):
            if zlo <= z <= zhi:
                px, py, pz, c2, nd = _vf(pxs, i), _vf(pys, i), _vf(pzs, i), _vf(c2s, i), _vf(nds, i)
                by_st[k].append((x, y,
                                 px / pz if (math.isfinite(px) and math.isfinite(pz) and abs(pz) > 1e-9) else NAN,
                                 py / pz if (math.isfinite(py) and math.isfinite(pz) and abs(pz) > 1e-9) else NAN,
                                 c2 / nd if (math.isfinite(c2) and math.isfinite(nd) and nd > 0.0) else NAN))
                break
    for k, cands in enumerate(by_st):
        if not cands:
            continue
        txr, tyr = truth_st_xy[k]
        best = min(cands, key=(lambda c: (c[0] - txr) ** 2 + (c[1] - tyr) ** 2) if (math.isfinite(txr) and math.isfinite(tyr))
                   else (lambda c: c[4] if math.isfinite(c[4]) else 1.0e30))
        out[k].update(zip(("x", "y", "tx", "ty"), best[:4]))
    return out


def _lead_track(t, pres, *, is_4st: bool):
    p0v = t.Track_p0 if "Track_p0" in pres else None
    pz0v = t.Track_pz0 if "Track_pz0" in pres else p0v
    n = len(p0v) if p0v is not None else 0
    if n <= 0:
        return None
    has_st = all(f"Track_InStation{k}" in pres for k in (1, 2, 3))
    bi, best_pz = -1, -1.0e30
    for i in range(n):
        if has_st and not (int(t.Track_InStation1[i]) > 0 and int(t.Track_InStation2[i]) > 0 and int(t.Track_InStation3[i]) > 0):
            continue
        pz = float(pz0v[i]) if pz0v is not None else float(p0v[i])
        if math.isfinite(pz) and pz > best_pz:
            best_pz, bi = pz, i
    if bi < 0:
        return None
    hs, nh0, nmeas = 0, -1, -1
    if "Track_hitSet" in pres and t.Track_hitSet is not None:
        raw_hs = [int(t.Track_hitSet[j]) for j in range(len(t.Track_hitSet))]
        n_raw_hs = len(raw_hs)
        raw_nm = [int(t.Track_nMeasurements[j]) for j in range(len(t.Track_nMeasurements))] if ("Track_nMeasurements" in pres and t.Track_nMeasurements is not None) else []
        if n_raw_hs > n:
            keep = [j for j, h in enumerate(raw_hs) if (h & K_ST1) and (h & K_ST2) and (h & K_ST3)]
            raw_hs = [raw_hs[j] for j in keep]
            if len(raw_nm) == n_raw_hs:
                raw_nm = [raw_nm[j] for j in keep]
        if len(raw_hs) == n:
            hs, nh0 = raw_hs[bi], bin((raw_hs[bi] >> 18) & 0x3F).count("1")
            if len(raw_nm) == n:
                nmeas = raw_nm[bi]
    elif "Track_nMeasurements" in pres and t.Track_nMeasurements is not None and len(t.Track_nMeasurements) == n:
        nmeas = int(t.Track_nMeasurements[bi])
    g = lambda b, ex=False: _vf(getattr(t, b) if b in pres else None, bi, extrap=ex)
    p0, px0, py0, pz0 = g("Track_p0") * MEV_TO_GEV, g("Track_px0") * MEV_TO_GEV, g("Track_py0") * MEV_TO_GEV, g("Track_pz0") * MEV_TO_GEV
    ndof, chi2 = g("Track_nDoF"), g("Track_Chi2")
    xvn, yvn, xift, yift = g("Track_X_atVetoNu", True), g("Track_Y_atVetoNu", True), g("Track_X_atVetoStation2", True), g("Track_Y_atVetoStation2", True)
    xm, ym, zm, rm = g("Track_x_atMaxRadius", True), g("Track_y_atMaxRadius", True), g("Track_z_atMaxRadius", True), g("Track_r_atMaxRadius", True)
    return {
        "charge": _vi(t.Track_charge if "Track_charge" in pres else None, bi, 0),
        "n_meas": nmeas, "n_layers": _vi(t.Track_nLayers if "Track_nLayers" in pres else None, bi, 0),
        "n_s0_sides": nh0, "hit_set": hs & 0xFFFFFFFF,
        "t_pdg": next((_vi(getattr(t, b), bi, 0) for b in ("t_pdg", "Track_t_pdg", "Track_truth_pdg") if b in pres), 0),
        "thr": g("t_truthHitRatio"),
        "in_st0": 1 if _vi(t.Track_InStation0 if "Track_InStation0" in pres else None, bi, 0) > 0 else 0,
        "p0": p0, "px0": px0, "py0": py0, "pz0": pz0, "x0": g("Track_x0", True), "y0": g("Track_y0", True), "z0": g("Track_z0", True),
        "p1": g("Track_p1") * MEV_TO_GEV, "px1": g("Track_px1") * MEV_TO_GEV, "py1": g("Track_py1") * MEV_TO_GEV, "pz1": g("Track_pz1") * MEV_TO_GEV,
        "x1": g("Track_x1", True), "y1": g("Track_y1", True), "z1": g("Track_z1", True),
        "chi2": chi2, "ndof": ndof, "chi2_ndf": (chi2 / ndof) if (math.isfinite(chi2) and ndof > 0.0) else NAN,
        "theta": (1000.0 * math.atan2(math.hypot(px0, py0), pz0)) if (math.isfinite(px0) and math.isfinite(py0) and pz0 > 0.0) else NAN,
        "phi": math.atan2(ym, xm) if (math.isfinite(xm) and math.isfinite(ym)) else (math.atan2(py0, px0) if (math.isfinite(px0) and math.isfinite(py0)) else NAN),
        "r_max": rm, "x_max": xm, "y_max": ym, "z_max": zm,
        "x_ift": xift, "y_ift": yift, "r_ift": math.hypot(xift, yift) if (math.isfinite(xift) and math.isfinite(yift)) else NAN,
        "x_vn": xvn, "y_vn": yvn, "r_vn": math.hypot(xvn, yvn) if (math.isfinite(xvn) and math.isfinite(yvn)) else NAN,
        "x_trig": g("Track_X_atTrig", True), "y_trig": g("Track_Y_atTrig", True),
    }


def _eval_density(st, vx, vy, tx, ty, th, e_gev, *, is_own: bool):
    """Exact 3-band balance-heuristic density (area-uniform r^2 annulus + FP32 xAODTruth tol guards)."""
    if st["pos_mode"] == "rect":
        x1, x2, y1, y2 = float(st["x_min_mm"]), float(st["x_max_mm"]), float(st["y_min_mm"]), float(st["y_max_mm"])
        tol = 1e-4 if is_own else 0.0
        if not (x1 - tol <= vx <= x2 + tol and y1 - tol <= vy <= y2 + tol):
            return 0.0
        area = (x2 - x1) * (y2 - y1)
    else:
        rmin, rmax = float(st["r_min_mm"]), float(st["r_max_mm"])
        tol = 1e-4 if is_own else 0.0
        r = math.hypot(vx - float(st["xpos_mm"]), vy - float(st["ypos_mm"]))
        if not (math.isfinite(r) and rmin - tol <= r <= rmax + tol):
            return 0.0
        # RadialPosSampler samples r = sqrt(Uniform(rmin^2, rmax^2)) -> uniform over annulus area
        area = math.pi * (rmax * rmax - rmin * rmin)
    emin, emax, eb = float(st["min_e_gev"]), float(st["max_e_gev"]), int(st.get("e_band", -1))
    if is_own or eb not in (0, 1, 2):
        if not (emin * (1.0 - 1e-6) <= e_gev <= emax * (1.0 + 1e-6)):
            return 0.0
    elif eb == 0:
        if not (emin * (1.0 - 1e-6) <= e_gev < emax):
            return 0.0
    elif eb == 1:
        if not (emin <= e_gev < emax):
            return 0.0
    else:
        if not (emin <= e_gev <= emax * (1.0 + 1e-6)):
            return 0.0
    base = 0.5 / (area * e_gev * math.log(emax / emin))
    if st["ang_mode"] == "box":
        htx, hty = float(st["half_tx_rad"]), float(st["half_ty_rad"])
        atol = 1e-7 if is_own else 0.0
        if abs(tx - float(st["tx0_rad"])) > htx + atol or abs(ty - float(st["ty0_rad"])) > hty + atol:
            return 0.0
        return base / (4.0 * htx * hty)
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
    def _dt(bk):
        tv = _sf(nt, bk, pres)
        return (tv - v2tm) if (math.isfinite(tv) and math.isfinite(v2tm)) else NAN
    return {
        "q0_raw": _sf(nt, "VetoNu0_raw_charge", pres), "q1_raw": _sf(nt, "VetoNu1_raw_charge", pres),
        "q0_red": _sf(nt, "VetoNu0_reduced_charge", pres), "q1_red": _sf(nt, "VetoNu1_reduced_charge", pres),
        "vn_status": _pack_vn_status(_si(nt, "VetoNu0_status", pres, -1), _si(nt, "VetoNu1_status", pres, -1)),
        "dt0": _dt("VetoNu0_localtime"), "dt1": _dt("VetoNu1_localtime"),
        "gm0_dt_raw": _dt("VetoGm0_localtime"), "gm1_dt_raw": _dt("VetoGm1_localtime"),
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
    if not math.isfinite(te) and math.isfinite(tp):
        te = math.hypot(tp, mass_gev)
    tvx, tvy, tvz = (_vf(getattr(nt, b) if b in pres else None, pidx, extrap=True) for b in ("truth_prod_x", "truth_prod_y", "truth_prod_z"))
    st, r_s123, r_all = {}, [], []
    for k in range(4):
        sx, sy, sz = (_vf(getattr(nt, f"truth_st{k}_{c}") if f"truth_st{k}_{c}" in pres else None, pidx, extrap=True) for c in ("x", "y", "z"))
        spx, spy, spz = (_vf(getattr(nt, f"truth_st{k}_{c}") if f"truth_st{k}_{c}" in pres else None, pidx) * MEV_TO_GEV for c in ("px", "py", "pz"))
        st[k] = (sx, sy, sz, spx, spy, spz)
        if math.isfinite(sx) and math.isfinite(sy):
            rk = math.hypot(sx, sy)
            r_all.append(rk)
            if k >= 1:
                r_s123.append(rk)
    return {
        "pdg": _vi(pdgv, pidx, 0), "p": tp, "px": tpx, "py": tpy, "pz": tpz, "e": te,
        "vx": tvx, "vy": tvy, "vz": tvz, "st": st,
        "has_st": int(all(f"truth_st{k}_x" in pres for k in (1, 2, 3))),
        "r_max_s123": max(r_s123) if r_s123 else NAN, "r_max_wall": max(r_all) if r_all else NAN,
    }


def _write_mc_cov_tree(path: str, cov_rows: list):
    fout = ROOT.TFile.Open(path, "RECREATE", "", int(ROOT.CompressionSettings(ROOT.RCompressionSetting.EAlgorithm.kZSTD, 9)))
    if not fout or fout.IsZombie():
        raise RuntimeError(f"Cannot create {path}")
    ot = ROOT.TTree("s230_mc_cov", "Stage 230 MC04 xAOD 5x5 covariance closure subset")
    ib_n = [
        "run", "segment", "stratum_id", "e_band", "in_st0_3st", "in_st0_4st",
        "cov_frame_3st", "cov_frame_4st", "cov_pd_3st", "cov_pd_4st",
    ] + [f"has_cov_{t}_{sl}" for t in ("3st", "4st") for sl in ("first", "st0", "st1", "st2", "st3")]
    fb_n = [
        "truth_pz_gev", "truth_r_max_s123", "truth_r_max_wall",
        "r_max_3st", "r_max_4st", "pz0_3st", "pz0_4st", "theta_3st", "theta_4st",
        "ndof_3st", "ndof_4st", "chi2_ndf_3st", "chi2_ndf_4st",
    ]
    ib = {k: array("i", [0]) for k in ib_n}
    lb = {"event_id": array("q", [0])}
    fb = {k: array("f", [0.0]) for k in fb_n}
    arr_d = {}
    for m, tc in ((ib, "I"), (lb, "L"), (fb, "F")):
        for k, a in m.items():
            ot.Branch(k, a, f"{k}/{tc}")
    for t in ("3st", "4st"):
        for sl in ("first", "st0", "st1", "st2", "st3"):
            for pref, dim in (("cov15", 15), ("pos6", 6), ("basis6", 6)):
                bn = f"{pref}_{t}_{sl}"
                arr_d[bn] = array("d", [NAN] * dim)
                ot.Branch(bn, arr_d[bn], f"{bn}[{dim}]/D")

    for rec in cov_rows:
        ib["run"][0], lb["event_id"][0], ib["segment"][0] = rec["run"], rec["event_id"], rec["segment"]
        ib["stratum_id"][0], ib["e_band"][0] = rec["stratum_id"], rec["e_band"]
        ib["in_st0_3st"][0], ib["in_st0_4st"][0] = rec["in_st0_3st"], rec["in_st0_4st"]
        ib["cov_frame_3st"][0], ib["cov_frame_4st"][0] = 1, 1
        for k in fb_n:
            fb[k][0] = rec[k]
        for t in ("3st", "4st"):
            cobj = rec["cov"].get(t, {})
            ib[f"cov_pd_{t}"][0] = 1 if (cobj.get("has_track") and cobj.get("cov_pd")) else 0
            sts = cobj.get("stations", {}) if cobj.get("has_track") else {}
            smap = {"first": cobj.get("first") if cobj.get("has_track") else None}
            for k in range(4):
                smap[f"st{k}"] = sts.get(str(k))
            for sl, sr in smap.items():
                ib[f"has_cov_{t}_{sl}"][0] = 1 if sr else 0
                for pref, dim in (("cov15", 15), ("pos6", 6), ("basis6", 6)):
                    buf = arr_d[f"{pref}_{t}_{sl}"]
                    vals = sr[pref] if sr else [NAN] * dim
                    for j in range(dim):
                        buf[j] = float(vals[j])
        ot.Fill()
    fout.Write("", ROOT.TObject.kOverwrite)
    fout.Close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-json", required=True)
    ap.add_argument("--strata-json", required=True)
    ap.add_argument("--phys-3st", required=True)
    ap.add_argument("--phys-4st", default="")
    ap.add_argument("--cov-json", default="")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--out-cov-root", default="")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--wall-s", type=float, default=0.0)
    ap.add_argument("--cpu-s", type=float, default=0.0)
    args = ap.parse_args()
    t0 = time.monotonic()

    job = json.loads(Path(args.job_json).read_text(encoding="utf-8"))
    strata = json.loads(Path(args.strata_json).read_text(encoding="utf-8"))
    if int(job["run"]) not in ALLOWED_RUNS or job.get("is_mc") is not True:
        raise RuntimeError("BLINDING VIOLATION in mfis reducer")

    cov_map = json.loads(Path(args.cov_json).read_text(encoding="utf-8")) if (args.cov_json and Path(args.cov_json).is_file()) else {}

    f3, nt3, pres3, vm3 = _open_nt(args.phys_3st, need_truth=True)
    n_ent = int(nt3.GetEntries())
    if n_ent != int(job["nevents"]):
        raise RuntimeError(f"Expected {job['nevents']} entries, got {n_ent}")
    f4 = nt4 = None
    pres4 = set()
    if args.phys_4st:
        f4, nt4, pres4, _ = _open_nt(args.phys_4st, need_truth=False)
        if int(nt4.GetEntries()) != n_ent:
            raise RuntimeError("3ST/4ST entry mismatch")

    ib_n = [
        "run", "stratum_id", "is_calonu_geom", "is_canary", "segment", "e_band", "pos_mode_id",
        "truth_pdg", "has_truth_st", "longTracks", "has_lead_track", "charge", "n_meas", "n_layers",
        "n_hits_st0", "in_station0", "lead_trk_truth_pdg", "vn_status",
        "n_clusters0", "n_clusters1", "n_clusters2", "n_clusters3",
        "longTracks_4st", "has_lead_4st", "charge_4st", "n_meas_4st", "n_layers_4st",
        "in_st0_4st", "n_s0_sides_4st", "truth_pdg_4st",
    ]
    db_n = [
        "log_q_stratum", "log_q_mfis", "log_q_stratum_slope", "log_q_mfis_slope",
        "log_q_stratum_asin", "log_q_mfis_asin",
        "truth_e_gev", "truth_px_gev", "truth_py_gev", "truth_pz_gev",
        "truth_vx_mm", "truth_vy_mm", "truth_vz_mm", "truth_tx", "truth_ty", "truth_sx", "truth_sy",
    ]
    fb_n = (
        [f"truth_st{k}_{c}" for k in range(4) for c in ("x", "y")]
        + ["truth_r_max_wall", "truth_r_max_s123"]
        + [d for d, _ in P2_L3_MAP] + list(P2_SCINT) + [d for d, _ in P2_L4_MAP]
        + [f"seg{k}_{q}" for k in range(4) for q in ("x", "y", "tx", "ty")]
    )

    fout = ROOT.TFile.Open(args.out_root, "RECREATE", "", int(ROOT.CompressionSettings(ROOT.RCompressionSetting.EAlgorithm.kZSTD, 9)))
    if not fout or fout.IsZombie():
        raise RuntimeError(f"Cannot create {args.out_root}")
    ot = ROOT.TTree("s230_pilot", "Stage 230 3D-yoke ext260 MFIS pilot (3ST + 4ST-KF)")
    ib = {k: array("i", [0]) for k in ib_n}
    ub = {"hit_set": array("I", [0]), "hit_set_4st": array("I", [0])}
    lb = {"event_id": array("q", [0])}
    db = {k: array("d", [0.0]) for k in db_n}
    fb = {k: array("f", [0.0]) for k in fb_n}
    for m, tc in ((ib, "I"), (ub, "i"), (lb, "L"), (db, "D"), (fb, "F")):
        for k, a in m.items():
            ot.Branch(k, a, f"{k}/{tc}")

    own_st = next(s for s in strata if int(s["stratum_id"]) == int(job["stratum_id"]))
    is_cn = 1 if job["geom"] == "TI12MCCaloNu" else 0
    pm_id = 0 if own_st["pos_mode"] == "rect" else 1
    n_l3 = n_l4 = n_qvn = n_lt0 = n_tok0 = n_nan_logq = n_bounds_bad = 0
    cov_rows = []

    for i in range(n_ent):
        nt3.GetEntry(i)
        ev_id = _si(nt3, "eventID", pres3, i)
        if nt4 is not None:
            nt4.GetEntry(i)
            if _si(nt4, "eventID", pres4, -1) != ev_id:
                raise RuntimeError(f"3ST/4ST eventID mismatch at entry {i}")
        ib["run"][0], lb["event_id"][0], ib["stratum_id"][0] = int(job["run"]), ev_id, int(job["stratum_id"])
        ib["is_calonu_geom"][0], ib["is_canary"][0], ib["segment"][0], ib["e_band"][0], ib["pos_mode_id"][0] = (
            is_cn, int(bool(job["is_canary"])), int(job["segment"]), int(job["e_band"]), pm_id
        )
        lt3 = _si(nt3, "longTracks", pres3, 0)
        ib["longTracks"][0] = lt3
        for k in range(4):
            ib[f"n_clusters{k}"][0] = _si(nt3, f"nClusters{k}", pres3, -1)

        tr = _read_truth(nt3, pres3)
        tpx, tpy, tpz, tp, te, tvx, tvy, tvz = tr["px"], tr["py"], tr["pz"], tr["p"], tr["e"], tr["vx"], tr["vy"], tr["vz"]
        if lt3 == 0:
            n_lt0 += 1
            if abs(tr["pdg"]) == 13 and math.isfinite(tpz):
                n_tok0 += 1
        if own_st["pos_mode"] == "rect":
            if not (math.isfinite(tvx) and math.isfinite(tvy)
                    and own_st["x_min_mm"] - 1e-4 <= tvx <= own_st["x_max_mm"] + 1e-4
                    and own_st["y_min_mm"] - 1e-4 <= tvy <= own_st["y_max_mm"] + 1e-4):
                n_bounds_bad += 1
        else:
            r = math.hypot(tvx - own_st["xpos_mm"], tvy - own_st["ypos_mm"]) if (math.isfinite(tvx) and math.isfinite(tvy)) else NAN
            if not (math.isfinite(r) and own_st["r_min_mm"] - 1e-4 <= r <= own_st["r_max_mm"] + 1e-4):
                n_bounds_bad += 1

        ttx = math.asin(max(-1.0, min(1.0, tpx / tp))) if (math.isfinite(tp) and tp > 0.0) else NAN
        tty = math.asin(max(-1.0, min(1.0, tpy / tp))) if (math.isfinite(tp) and tp > 0.0) else NAN
        tsx = (tpx / tpz) if (math.isfinite(tpx) and math.isfinite(tpz) and tpz > 0.0) else NAN
        tsy = (tpy / tpz) if (math.isfinite(tpy) and math.isfinite(tpz) and tpz > 0.0) else NAN
        tth = math.atan2(math.hypot(tpx, tpy), tpz) if (math.isfinite(tpz) and tpz > 0.0) else NAN
        ib["truth_pdg"][0], ib["has_truth_st"][0] = tr["pdg"], tr["has_st"]
        for k, v in (
            ("truth_e_gev", te), ("truth_px_gev", tpx), ("truth_py_gev", tpy), ("truth_pz_gev", tpz),
            ("truth_vx_mm", tvx), ("truth_vy_mm", tvy), ("truth_vz_mm", tvz),
            ("truth_tx", ttx), ("truth_ty", tty), ("truth_sx", tsx), ("truth_sy", tsy),
        ):
            db[k][0] = v
        for k in range(4):
            fb[f"truth_st{k}_x"][0], fb[f"truth_st{k}_y"][0] = tr["st"][k][0], tr["st"][k][1]
        fb["truth_r_max_wall"][0], fb["truth_r_max_s123"][0] = tr["r_max_wall"], tr["r_max_s123"]

        lqs_a = lqm_a = lqs_s = lqm_s = NAN
        if all(math.isfinite(x) for x in (tvx, tvy, ttx, tty, tth, te)):
            qs = _eval_density(own_st, tvx, tvy, ttx, tty, tth, te, is_own=True)
            own_eb = int(own_st["e_band"])
            e_hi = math.nextafter(float(own_st["max_e_gev"]), 0.0) if own_eb in (0, 1) else float(own_st["max_e_gev"])
            e_m = min(max(te, float(own_st["min_e_gev"])), e_hi)
            qm = (
                sum(
                    float(s["alpha"]) * (qs if s is own_st else _eval_density(s, tvx, tvy, ttx, tty, tth, e_m, is_own=False))
                    for s in strata if int(s["e_band"]) == own_eb
                )
                if qs > 0.0 else 0.0
            )
            cos_th, cos_tx, cos_ty = math.cos(tth), math.cos(ttx), math.cos(tty)
            if qs > 0.0 and qm > 0.0 and cos_th > 0.0 and cos_tx > 0.0 and cos_ty > 0.0:
                log_jac = 4.0 * math.log(cos_th) - math.log(cos_tx) - math.log(cos_ty)
                lqs_a, lqm_a = math.log(qs), math.log(qm)
                lqs_s, lqm_s = lqs_a + log_jac, lqm_a + log_jac
        if not all(math.isfinite(x) for x in (lqs_a, lqm_a, lqs_s, lqm_s)):
            n_nan_logq += 1
        db["log_q_stratum_asin"][0], db["log_q_mfis_asin"][0] = lqs_a, lqm_a
        db["log_q_stratum_slope"][0], db["log_q_mfis_slope"][0] = lqs_s, lqm_s
        db["log_q_stratum"][0], db["log_q_mfis"][0] = lqs_s, lqm_s

        segs = _extract_segments(nt3, pres3, [(tr["st"][k][0], tr["st"][k][1]) for k in range(4)])
        for k in range(4):
            for q in ("x", "y", "tx", "ty"):
                fb[f"seg{k}_{q}"][0] = segs[k][q]

        l3 = _lead_track(nt3, pres3, is_4st=False) if lt3 > 0 else None
        ib["has_lead_track"][0] = 1 if l3 else 0
        if l3:
            n_l3 += 1
            y_trig = l3["y_trig"]
            ib["charge"][0], ib["n_meas"][0], ib["n_layers"][0], ib["n_hits_st0"][0], ib["in_station0"][0], ib["lead_trk_truth_pdg"][0], ub["hit_set"][0] = (
                l3["charge"], l3["n_meas"], l3["n_layers"], l3["n_s0_sides"], l3["in_st0"], l3["t_pdg"], l3["hit_set"]
            )
            for d, s in P2_L3_MAP:
                fb[d][0] = l3[s]
        else:
            y_trig = NAN
            ib["charge"][0] = ib["n_layers"][0] = ib["in_station0"][0] = ib["lead_trk_truth_pdg"][0] = ub["hit_set"][0] = 0
            ib["n_meas"][0] = ib["n_hits_st0"][0] = -1
            for d, _ in P2_L3_MAP:
                fb[d][0] = NAN

        sc = _read_scint_calo(nt3, pres3, vm3, y_trig)
        ib["vn_status"][0] = sc["vn_status"]
        for k in P2_SCINT:
            fb[k][0] = sc[k]
        if l3 and sc["v20_q"] > 40 and sc["v21_q"] > 40 and sc["tim_q_match"] > 20 and sc["ps0_q"] > 2.5 and sc["ps1_q"] > 2.5 and sc["q0_raw"] < 30 and sc["q1_raw"] < 30:
            n_qvn += 1

        lt4 = _si(nt4, "longTracks", pres4, 0) if nt4 is not None else 0
        ib["longTracks_4st"][0] = lt4
        l4 = _lead_track(nt4, pres4, is_4st=True) if (nt4 is not None and lt4 > 0) else None
        ib["has_lead_4st"][0] = 1 if l4 else 0
        if l4:
            n_l4 += 1
            ib["charge_4st"][0], ib["n_meas_4st"][0], ib["n_layers_4st"][0], ib["in_st0_4st"][0], ib["n_s0_sides_4st"][0], ib["truth_pdg_4st"][0], ub["hit_set_4st"][0] = (
                l4["charge"], l4["n_meas"], l4["n_layers"], l4["in_st0"], l4["n_s0_sides"], l4["t_pdg"], l4["hit_set"]
            )
            for d, s in P2_L4_MAP:
                fb[d][0] = l4[s]
        else:
            ib["charge_4st"][0] = ib["n_layers_4st"][0] = ib["in_st0_4st"][0] = ib["truth_pdg_4st"][0] = ub["hit_set_4st"][0] = 0
            ib["n_meas_4st"][0] = ib["n_s0_sides_4st"][0] = -1
            for d, _ in P2_L4_MAP:
                fb[d][0] = NAN

        if str(ev_id) in cov_map:
            cov_rows.append({
                "run": int(job["run"]), "event_id": ev_id, "segment": int(job["segment"]),
                "stratum_id": int(job["stratum_id"]), "e_band": int(job["e_band"]),
                "truth_pz_gev": tpz, "truth_r_max_s123": tr["r_max_s123"], "truth_r_max_wall": tr["r_max_wall"],
                "r_max_3st": l3["r_max"] if l3 else NAN, "r_max_4st": l4["r_max"] if l4 else NAN,
                "pz0_3st": l3["pz0"] if l3 else NAN, "pz0_4st": l4["pz0"] if l4 else NAN,
                "theta_3st": l3["theta"] if l3 else NAN, "theta_4st": l4["theta"] if l4 else NAN,
                "ndof_3st": l3["ndof"] if l3 else NAN, "ndof_4st": l4["ndof"] if l4 else NAN,
                "chi2_ndf_3st": l3["chi2_ndf"] if l3 else NAN, "chi2_ndf_4st": l4["chi2_ndf"] if l4 else NAN,
                "in_st0_3st": l3["in_st0"] if l3 else 0, "in_st0_4st": l4["in_st0"] if l4 else 0,
                "cov": cov_map[str(ev_id)],
            })
        ot.Fill()

    fout.Write("", ROOT.TObject.kOverwrite)
    fout.Close()
    f3.Close()
    if f4 is not None:
        f4.Close()

    if args.out_cov_root and cov_rows:
        _write_mc_cov_tree(args.out_cov_root, cov_rows)

    if n_bounds_bad > 0:
        raise RuntimeError(f"rect_bounds_ok FAILED: {n_bounds_bad}/{n_ent} outside spatial bounds")
    if n_nan_logq > 0:
        raise RuntimeError(f"n_nan_logq FAILED: {n_nan_logq}/{n_ent} non-finite log_q")

    summary = {
        "status": "ok", "mode": "mfis_3dyoke", "config_version": job["config_version"], "job_id": job["job_id"],
        "run": int(job["run"]), "geom": job["geom"], "stratum_id": int(job["stratum_id"]), "e_band": int(job["e_band"]),
        "is_canary": bool(job["is_canary"]), "config_hash": job["config_hash"], "strata_hash": job["strata_hash"],
        "is_mc": True, "blinding_leaked_data": 0, "zero_xaods_on_eos": True, "ext260_verified": True,
        "do_4st": bool(args.phys_4st), "n_cov_extracted": len(cov_rows),
        "ang_coord_basis": "both_slope_and_arcsin", "log_q_mfis_alias_basis": "slope",
        "nevents": int(job["nevents"]), "n_gen": n_ent, "n_lead_3st": n_l3, "n_lead_4st": n_l4,
        "n_quiet_vn_raw30": n_qvn, "n_nan_logq": n_nan_logq, "n_bounds_bad": n_bounds_bad,
        "rect_bounds_ok": (n_bounds_bad == 0),
        "frac_truth_ok_lt0": round(float(n_tok0) / float(n_lt0), 6) if n_lt0 > 0 else 1.0,
        "shard_size_mb": round(Path(args.out_root).stat().st_size / 1048576.0, 4),
        "wall_s": round(float(args.wall_s) + (time.monotonic() - t0), 3), "cpu_s": round(float(args.cpu_s), 3),
    }
    Path(args.out_json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


# ---------------------------------------------------------------------------
# 6. Bundle Writers, Worker Bash Wrappers (Py3.9-Safe) & Condor Submit
# ---------------------------------------------------------------------------

_CPU_C_SNIPPET = """times > "$SCRATCH/cpu_times.txt"
CPU_C=$(python3 - "$SCRATCH/cpu_times.txt" <<'PY'
import re, sys
s = open(sys.argv[1]).read()
pat = r"(\\d+)m([\\d.]+)s"
tot = sum(int(a) * 60.0 + float(b) for a, b in re.findall(pat, s))
print("%.3f" % tot)
PY
)"""


def _overlay_verify_s16_snippet(mode_tag: str) -> str:
    return f"""python3 - "{TIER3_CALYPSO_RUN}" "{STAGE16_OVERLAY_RUN}" <<'PY'
import os, sys
from pathlib import Path
tpy = os.path.realpath(str(Path(sys.argv[1]) / "python")).rstrip("/")
ov_run = sys.argv[2].rstrip("/")
ov_lib, ov_py, ov_data = (os.path.realpath(str(Path(ov_run) / s)).rstrip("/") for s in ("lib", "python", "data"))
ldp = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p]
pyp = [p for p in os.environ.get("PYTHONPATH", "").split(":") if p]
dtp = [p for p in os.environ.get("DATAPATH", "").split(":") if p]
for p in ldp + pyp:
    assert "LCG_109" not in p and "base_9efc808c" not in p, "[{mode_tag}] Env C contamination: %r" % (p,)
for lib in ("libFaserActsGeometry.so", "libFaserActsKalmanFilter.so", "libNtupleDumper.so", "libTrkAlgorithms.so"):
    first = next((os.path.realpath(str(Path(d) / lib)) for d in ldp if (Path(d) / lib).is_file()), "")
    assert first.startswith(ov_lib + "/"), "[{mode_tag}] Overlay .so precedence failed for %s: %r" % (lib, first)
for mod in ("FaserActsKalmanFilter/CKF2Config.py", "FaserActsGeometry/ActsGeometryConfig.py"):
    if (Path(ov_run) / "python" / mod).is_file():
        first = next((os.path.realpath(str(Path(d) / mod)) for d in pyp if (Path(d) / mod).is_file()), "")
        assert first.startswith(ov_py + "/"), "[{mode_tag}] PYTHONPATH precedence failed for %s: %r" % (mod, first)
for dat in ("FaserActsGeometry/material-maps-fasernu04-complete-rotated-rowmajor.json.gz",):
    first = next((os.path.realpath(str(Path(d) / dat)) for d in dtp if (Path(d) / dat).is_file()), "")
    assert first.startswith(ov_data + "/"), "[{mode_tag}] DATAPATH material map failed: %r" % (first,)
PY"""


def write_bundle(stage_dir: Path, mode: str, jobs: list[dict[str, Any]], meta: dict[str, Any], strata: list[dict[str, Any]] | None = None) -> Path:
    bsrc = stage_dir / f".bundle_src_{os.getpid()}"
    shutil.rmtree(bsrc, ignore_errors=True)
    bsrc.mkdir(parents=True, exist_ok=True)
    m_txt = json.dumps(jobs, indent=2) + "\n"
    (bsrc / "jobs_manifest.json").write_text(m_txt, encoding="utf-8")
    _write_atomic(stage_dir / "jobs_manifest.json", m_txt)
    _write_atomic(stage_dir / "batch_meta.json", json.dumps(meta, indent=2) + "\n")
    files = ["jobs_manifest.json"]

    if mode == "forensic_scan":
        (bsrc / "s230_forensic_worker.py").write_text(FORENSIC_WORKER_PY_SRC, encoding="utf-8")
        (bsrc / "s230_forensic_worker.py").chmod(0o755)
        files.append("s230_forensic_worker.py")
    elif mode == "xaod_retrack":
        (bsrc / "s230_retrack_event.py").write_text(RETRACK_EVENT_PY_SRC, encoding="utf-8")
        (bsrc / "s230_retrack_event.py").chmod(0o755)
        (bsrc / "s230_retrack_reducer.py").write_text(RETRACK_REDUCER_PY_SRC, encoding="utf-8")
        (bsrc / "s230_retrack_reducer.py").chmod(0o755)
        files.extend(["s230_retrack_event.py", "s230_retrack_reducer.py"])
    elif mode == "mfis_3dyoke":
        assert strata is not None
        s_txt = json.dumps(strata, indent=2) + "\n"
        (bsrc / "strata.json").write_text(s_txt, encoding="utf-8")
        _write_atomic(stage_dir / "strata.json", json.dumps({"config_version": CONFIG_VERSION, "mode": mode, "strata_hash": meta["strata_hash"], "strata": strata}, indent=2) + "\n")
        for fn, src in (
            ("run_rect_gun.py", RUN_RECT_GUN_SRC),
            ("s230_mc_cov_extract.py", MC_COV_EXTRACT_PY_SRC),
            ("s230_mfis_reducer.py", MFIS_REDUCER_PY_SRC),
        ):
            (bsrc / fn).write_text(src, encoding="utf-8")
            (bsrc / fn).chmod(0o755)
            files.append(fn)
        files.append("strata.json")

    bpath = stage_dir / "bundle.tar.gz"
    tmp_b = stage_dir / f".tmp_bundle_{os.getpid()}.tar.gz"
    with tarfile.open(tmp_b, "w:gz") as tar:
        for fn in files:
            tar.add(bsrc / fn, arcname=fn)
    os.replace(tmp_b, bpath)
    shutil.rmtree(bsrc, ignore_errors=True)
    return bpath


def render_forensic_runner(eos_tmp_root: Path) -> str:
    url = to_xrootd_url(str(eos_tmp_root)).rstrip("/")
    return f"""#!/usr/bin/env bash
set -euo pipefail
JOB_ID="$1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CCACHE_DISABLE=1 XrdSecPROTOCOL=krb5,unix XRD_PARALLELEVTLOOP=1 XRD_SUBSTREAMSPERCHANNEL=1 XRD_STREAMTIMEOUT=600
unset XRD_READAHEAD
SCRATCH=$(mktemp -d "${{_CONDOR_SCRATCH_DIR:-/tmp}}/s230_forensic_${{JOB_ID}}.XXXXXX")
trap 'cd / 2>/dev/null || true; rm -rf "$SCRATCH"' EXIT
tar -xzf bundle.tar.gz -C "$SCRATCH" && cd "$SCRATCH"
python3 - "$SCRATCH/jobs_manifest.json" "$JOB_ID" "$SCRATCH/job.json" <<'PY'
import json, sys
from pathlib import Path
j = {{x["job_id"]: x for x in json.loads(Path(sys.argv[1]).read_text())}}[sys.argv[2]]
assert j.get("mode") == "forensic_scan"
for t in j["targets"]:
    r = int(t["run"])
    assert 1 <= r <= {MAX_UNBLINDED_RUN_2224} and r != {EXCLUDED_RUN_8248}, "BLINDING: run=%d" % r
Path(sys.argv[3]).write_text(json.dumps(j, indent=2) + "\\n")
PY
mkdir -p "$SCRATCH/env" "$SCRATCH/work/tmp"
(
    set -euo pipefail
    export TMPDIR="$SCRATCH/work/tmp"
    {ENV_UNSET_BLOCK}
    set --; set +eu; export ATLAS_LOCAL_ROOT_BASE=/cvmfs/atlas.cern.ch/repo/ATLASLocalRootBase
    cd "$SCRATCH/env"
    source "${{ATLAS_LOCAL_ROOT_BASE}}/user/atlasLocalSetup.sh" --quiet > "$SCRATCH/work/env.log" 2>&1
    source "${{AtlasSetup}}/scripts/asetup.sh" --input="{ASETUP_FASER}" Athena,24.0.41 >> "$SCRATCH/work/env.log" 2>&1
    set -eu
    cd "$SCRATCH/work"
    python3 "$SCRATCH/s230_forensic_worker.py" --job-json "$SCRATCH/job.json" \\
        --out-root "$SCRATCH/shard_${{JOB_ID}}.root" \\
        --out-tsv "$SCRATCH/shard_${{JOB_ID}}.tsv" \\
        --out-json "$SCRATCH/${{JOB_ID}}_summary.json"
)
xrdcp --retry 3 --silent --force --posc "$SCRATCH/shard_${{JOB_ID}}.root" "{url}/shards/shard_${{JOB_ID}}.root"
xrdcp --retry 3 --silent --force --posc "$SCRATCH/shard_${{JOB_ID}}.tsv" "{url}/tsvs/shard_${{JOB_ID}}.tsv"
xrdcp --retry 3 --silent --force --posc "$SCRATCH/${{JOB_ID}}_summary.json" "{url}/summaries/${{JOB_ID}}_summary.json"
"""


def render_retrack_runner(eos_tmp_root: Path) -> str:
    url = to_xrootd_url(str(eos_tmp_root)).rstrip("/")
    return f"""#!/usr/bin/env bash
set -euo pipefail
JOB_ID="$1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CCACHE_DISABLE=1 XrdSecPROTOCOL=krb5,unix XRD_PARALLELEVTLOOP=1 XRD_SUBSTREAMSPERCHANNEL=1 XRD_STREAMTIMEOUT=600
unset XRD_READAHEAD
SCRATCH=$(mktemp -d "${{_CONDOR_SCRATCH_DIR:-/tmp}}/s230_retrack_${{JOB_ID}}.XXXXXX")
trap 'cd / 2>/dev/null || true; rm -rf "$SCRATCH"' EXIT
tar -xzf bundle.tar.gz -C "$SCRATCH" && cd "$SCRATCH"
python3 - "$SCRATCH/jobs_manifest.json" "$JOB_ID" "$SCRATCH/job.json" "$SCRATCH/job.env" "$SCRATCH/events.tsv" <<'PY'
import json, shlex, sys
from pathlib import Path
j = {{x["job_id"]: x for x in json.loads(Path(sys.argv[1]).read_text())}}[sys.argv[2]]
assert j.get("mode") == "xaod_retrack"
for e in j["events"]:
    r = int(e["run"])
    assert 1 <= r <= {MAX_UNBLINDED_RUN_2224} and r != {EXCLUDED_RUN_8248}, "BLINDING: run=%d" % r
Path(sys.argv[3]).write_text(json.dumps(j, indent=2) + "\\n")
lines = [
    "USE_EXT260=%d" % int(bool(j["use_ext260"])),
    "DISTINCT_SG=%d" % int(bool(j["distinct_sg_keys"])),
    "COND_2022=%s" % shlex.quote(str(j["cond_2022"])),
    "COND_2324=%s" % shlex.quote(str(j["cond_2324"])),
]
Path(sys.argv[4]).write_text("\\n".join(lines) + "\\n")
rows = []
for idx, e in enumerate(j["events"]):
    rows.append("%d\\t%d\\t%d\\t%d\\t%s" % (idx, int(e["run"]), int(e["event_id"]), int(e["xaod_entry_idx"]), str(e["xaod_file"])))
Path(sys.argv[5]).write_text("\\n".join(rows) + "\\n")
PY
source "$SCRATCH/job.env"
T0=$(python3 -c 'import time; print("%.6f" % time.monotonic())')
if [[ "$USE_EXT260" == "1" ]]; then
    mkdir -p "$SCRATCH/ext260_datapath/MagneticFieldMaps"
    xrdcp --retry 3 --silent --force "{url}/fieldmap/FaserFieldTable_v2.root" "$SCRATCH/ext260_datapath/MagneticFieldMaps/FaserFieldTable_v2.root"
fi
SUB_DIR="$SCRATCH/work"; ENV_DIR="$SCRATCH/env"; mkdir -p "$SUB_DIR/tmp" "$ENV_DIR"
(
    set -euo pipefail
    export TMPDIR="$SUB_DIR/tmp"
    {ENV_UNSET_BLOCK}
    set --; set +eu; export ATLAS_LOCAL_ROOT_BASE=/cvmfs/atlas.cern.ch/repo/ATLASLocalRootBase
    cd "$ENV_DIR"; ENV_RC=0
    source "${{ATLAS_LOCAL_ROOT_BASE}}/user/atlasLocalSetup.sh" --quiet > "$SUB_DIR/env.log" 2>&1 || ENV_RC=$?
    [[ $ENV_RC -eq 0 ]] && {{ source "${{AtlasSetup}}/scripts/asetup.sh" --input="{ASETUP_FASER}" Athena,24.0.41 >> "$SUB_DIR/env.log" 2>&1 || ENV_RC=$?; }}
    [[ $ENV_RC -eq 0 ]] && {{ source "{TIER3_CALYPSO_RUN}/setup.sh" >> "$SUB_DIR/env.log" 2>&1 || ENV_RC=$?; }}
    unset WorkDir_SET_UP WorkDir_EXTONLY_SET_UP WorkDir_RELONLY_SET_UP || true
    [[ $ENV_RC -eq 0 ]] && {{ source "{STAGE16_OVERLAY_RUN}/setup.sh" >> "$SUB_DIR/env.log" 2>&1 || ENV_RC=$?; }}
    set -eu
    if [[ $ENV_RC -ne 0 ]]; then tail -n 40 "$SUB_DIR/env.log" >&2 || true; exit "$ENV_RC"; fi
    {_overlay_verify_s16_snippet("xaod_retrack")}
    if [[ "$USE_EXT260" == "1" ]]; then
        export DATAPATH="$SCRATCH/ext260_datapath:$DATAPATH"
    fi
    while IFS=$'\\t' read -r IDX RUN_ID EV_ID SKIP_EV XAOD_IN; do
        [[ -n "$IDX" ]] || continue
        EDIR="$SUB_DIR/$(printf 'ev_%03d' "$IDX")"
        mkdir -p "$EDIR" && cd "$EDIR"
        if (( RUN_ID < 10000 )); then
            GEOM="TI12Data03"; FVER="FASERNU-03"; COND="$COND_2022"
            MMAP="{STAGE16_OVERLAY_RUN}/data/FaserActsGeometry/material-maps-alma9-rotated-rowmajor.json.gz"
        else
            GEOM="TI12Data04"; FVER="FASERNU-04"; COND="$COND_2324"
            MMAP="{STAGE16_OVERLAY_RUN}/data/FaserActsGeometry/material-maps-fasernu04-complete-rotated-rowmajor.json.gz"
        fi
        [[ -f "$MMAP" ]] || {{ echo "ERROR: Missing material map: $MMAP" >&2; exit 17; }}
        XAOD_URL="$XAOD_IN"
        if [[ "$XAOD_IN" == /eos/experiment/* ]]; then
            XAOD_URL="root://eospublic.cern.ch/${{XAOD_IN}}"
        fi
        rm -f "$EDIR"/PoolFileCatalog.xml*
        if [[ "$DISTINCT_SG" == "1" ]]; then
            python3 "$SCRATCH/s230_retrack_event.py" \\
                --xaod-in "$XAOD_URL" --skip-events "$SKIP_EV" \\
                --expected-run "$RUN_ID" --expected-event-id "$EV_ID" \\
                --faser-version "$FVER" --cond "$COND" --material-map "$MMAP" \\
                --xaod-out "$EDIR/retrack_xaod.root" --cov-json "$EDIR/cov_event.json" \\
                --distinct-sg-keys \\
                > "$EDIR/retrack.log" 2>&1 || {{ tail -n 60 "$EDIR/retrack.log" >&2; exit 18; }}
            [[ -s "$EDIR/retrack_xaod.root" ]]
            rm -f "$EDIR"/PoolFileCatalog.xml*
            python3 "$SCRATCH/s230_retrack_event.py" \\
                --xaod-in "$EDIR/retrack_xaod.root" --skip-events 0 \\
                --expected-run "$RUN_ID" --expected-event-id "$EV_ID" \\
                --faser-version "$FVER" --cond "$COND" --material-map "$MMAP" \\
                --xaod-out "$EDIR/unused.root" --cov-json "$EDIR/unused.json" \\
                --dump-distinct-ntuple 4r16 --out-phys "$EDIR/phys_4r16.root" \\
                > "$EDIR/nt4.log" 2>&1 || {{ tail -n 60 "$EDIR/nt4.log" >&2; exit 19; }}
            rm -f "$EDIR"/PoolFileCatalog.xml*
            python3 "$SCRATCH/s230_retrack_event.py" \\
                --xaod-in "$EDIR/retrack_xaod.root" --skip-events 0 \\
                --expected-run "$RUN_ID" --expected-event-id "$EV_ID" \\
                --faser-version "$FVER" --cond "$COND" --material-map "$MMAP" \\
                --xaod-out "$EDIR/unused.root" --cov-json "$EDIR/unused.json" \\
                --dump-distinct-ntuple 3r16 --out-phys "$EDIR/phys_3r16.root" \\
                > "$EDIR/nt3.log" 2>&1 || {{ tail -n 60 "$EDIR/nt3.log" >&2; exit 20; }}
            rm -f "$EDIR/retrack_xaod.root" "$EDIR"/PoolFileCatalog.xml*
        else
            python3 "$SCRATCH/s230_retrack_event.py" \\
                --xaod-in "$XAOD_URL" --skip-events "$SKIP_EV" \\
                --expected-run "$RUN_ID" --expected-event-id "$EV_ID" \\
                --faser-version "$FVER" --cond "$COND" --material-map "$MMAP" \\
                --xaod-out "$EDIR/retrack_xaod.root" --cov-json "$EDIR/cov_event.json" \\
                > "$EDIR/retrack.log" 2>&1 || {{ tail -n 60 "$EDIR/retrack.log" >&2; exit 18; }}
            [[ -s "$EDIR/retrack_xaod.root" ]]
            rm -f "$EDIR"/PoolFileCatalog.xml*
            "{STAGE16_OVERLAY_RUN}/bin/faser_ntuple_maker.py" "$EDIR/retrack_xaod.root" \\
                --geom "$GEOM" --cond "$COND" --no_stable --unblind --NoTrackFilt \\
                --geometryRotation --materialMap "$MMAP" --useIFT --CKFTrackType merge \\
                --outfile "$EDIR/phys_4r16.root" > "$EDIR/nt4.log" 2>&1 || {{ tail -n 60 "$EDIR/nt4.log" >&2; exit 19; }}
            grep -Fq "MergeTracksAlg::finalize()" "$EDIR/nt4.log" || {{ tail -n 40 "$EDIR/nt4.log" >&2; exit 19; }}
            rm -f "$EDIR"/PoolFileCatalog.xml*
            "{STAGE16_OVERLAY_RUN}/bin/faser_ntuple_maker.py" "$EDIR/retrack_xaod.root" \\
                --geom "$GEOM" --cond "$COND" --no_stable --unblind --NoTrackFilt \\
                --geometryRotation --materialMap "$MMAP" --CKFTrackType backward \\
                --outfile "$EDIR/phys_3r16.root" > "$EDIR/nt3.log" 2>&1 || {{ tail -n 60 "$EDIR/nt3.log" >&2; exit 20; }}
            rm -f "$EDIR/retrack_xaod.root" "$EDIR"/PoolFileCatalog.xml*
        fi
        [[ -s "$EDIR/phys_4r16.root" && -s "$EDIR/phys_3r16.root" && -s "$EDIR/cov_event.json" ]]
    done < "$SCRATCH/events.tsv"
    rm -rf "$SUB_DIR/tmp" "$ENV_DIR"
)
T1=$(python3 -c 'import time; print("%.6f" % time.monotonic())')
WALL_C=$(python3 -c 'import sys; print("%.3f" % (float(sys.argv[2]) - float(sys.argv[1])))' "$T0" "$T1")
{_CPU_C_SNIPPET}
(
    set -euo pipefail
    {ENV_UNSET_BLOCK}
    set --; set +eu; source "{LCG_CPU_VIEW_SETUP}"; set -eu
    OUT_ROOT="$SCRATCH/shard_${{JOB_ID}}.root"; OUT_JSON="$SCRATCH/${{JOB_ID}}_summary.json"
    python3 "$SCRATCH/s230_retrack_reducer.py" --job-json "$SCRATCH/job.json" --work-dir "$SUB_DIR" \\
        --out-root "$OUT_ROOT" --out-json "$OUT_JSON" --wall-s "$WALL_C" --cpu-s "$CPU_C"
    rm -rf "$SUB_DIR" "$SCRATCH/ext260_datapath"
    if find "$SCRATCH" \\( -name "*-xAOD.root" -o -name "*xaod*.root" -o -name "phys_*.root" \\) | grep -q .; then
        echo "ERROR: Intermediate xAOD/PHYS file remained on scratch!" >&2; exit 28
    fi
    xrdcp --retry 3 --silent --force --posc "$OUT_ROOT" "{url}/shards/shard_${{JOB_ID}}.root"
    xrdcp --retry 3 --silent --force --posc "$OUT_JSON" "{url}/summaries/${{JOB_ID}}_summary.json"
)
"""


def render_mfis_runner(eos_tmp_root: Path) -> str:
    url = to_xrootd_url(str(eos_tmp_root)).rstrip("/")
    allowed_csv = ",".join(str(r) for r in sorted(ALLOWED_MC_RUNS))
    env_keys = (
        "short_tag", "run", "segment", "geom", "nevents", "pos_mode", "ang_mode",
        "x_min_mm", "x_max_mm", "y_min_mm", "y_max_mm", "xpos_mm", "ypos_mm", "zpos_mm",
        "r_min_mm", "r_max_mm", "tx0_rad", "ty0_rad", "half_tx_rad", "half_ty_rad",
        "sigma_theta_rad", "min_e_gev", "max_e_gev", "max_cov_events",
    )
    return f"""#!/usr/bin/env bash
set -euo pipefail
JOB_ID="$1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CCACHE_DISABLE=1 XrdSecPROTOCOL=krb5,unix XRD_PARALLELEVTLOOP=1 XRD_SUBSTREAMSPERCHANNEL=1 XRD_STREAMTIMEOUT=600
unset XRD_READAHEAD
SCRATCH=$(mktemp -d "${{_CONDOR_SCRATCH_DIR:-/tmp}}/s230_mfis_${{JOB_ID}}.XXXXXX")
trap 'cd / 2>/dev/null || true; rm -rf "$SCRATCH"' EXIT
tar -xzf bundle.tar.gz -C "$SCRATCH" && cd "$SCRATCH"
python3 - "$SCRATCH/jobs_manifest.json" "$JOB_ID" "$SCRATCH/job.json" "$SCRATCH/job.env" <<'PY'
import json, shlex, sys
from pathlib import Path
j = {{x["job_id"]: x for x in json.loads(Path(sys.argv[1]).read_text())}}[sys.argv[2]]
forbidden = {FORBIDDEN_DATA_TOKENS!r}
assert j.get("is_mc") is True and int(j["run"]) in {{{allowed_csv}}} and j.get("mode") == "mfis_3dyoke"
for k, v in j.items():
    if isinstance(v, str):
        assert not any(tok in v.lower() for tok in forbidden), "BLINDING: %s=%s" % (k, v)
Path(sys.argv[3]).write_text(json.dumps(j, indent=2) + "\\n")
lines = ["%s=%s" % (k.upper(), shlex.quote(str(j[k]))) for k in {env_keys!r}]
lines.append("DO_COV_EXTRACT=%d" % int(bool(j["do_cov_extract"])))
Path(sys.argv[4]).write_text("\\n".join(lines) + "\\n")
PY
source "$SCRATCH/job.env"
T0=$(python3 -c 'import time; print("%.6f" % time.monotonic())')
mkdir -p "$SCRATCH/ext260_datapath/MagneticFieldMaps"
xrdcp --retry 3 --silent --force "{url}/fieldmap/FaserFieldTable_v2.root" "$SCRATCH/ext260_datapath/MagneticFieldMaps/FaserFieldTable_v2.root"
[[ -s "$SCRATCH/ext260_datapath/MagneticFieldMaps/FaserFieldTable_v2.root" ]]
SUB_DIR="$SCRATCH/work"; ENV_DIR="$SCRATCH/env"; mkdir -p "$SUB_DIR/tmp" "$ENV_DIR"
(
    set -euo pipefail
    export TMPDIR="$SUB_DIR/tmp"
    {ENV_UNSET_BLOCK}
    set --; set +eu; export ATLAS_LOCAL_ROOT_BASE=/cvmfs/atlas.cern.ch/repo/ATLASLocalRootBase
    cd "$ENV_DIR"; ENV_RC=0
    source "${{ATLAS_LOCAL_ROOT_BASE}}/user/atlasLocalSetup.sh" --quiet > "$SUB_DIR/env.log" 2>&1 || ENV_RC=$?
    [[ $ENV_RC -eq 0 ]] && {{ source "${{AtlasSetup}}/scripts/asetup.sh" --input="{ASETUP_FASER}" Athena,24.0.41 >> "$SUB_DIR/env.log" 2>&1 || ENV_RC=$?; }}
    [[ $ENV_RC -eq 0 ]] && {{ source "{TIER3_CALYPSO_RUN}/setup.sh" >> "$SUB_DIR/env.log" 2>&1 || ENV_RC=$?; }}
    unset WorkDir_SET_UP WorkDir_EXTONLY_SET_UP WorkDir_RELONLY_SET_UP || true
    [[ $ENV_RC -eq 0 ]] && {{ source "{STAGE16_OVERLAY_RUN}/setup.sh" >> "$SUB_DIR/env.log" 2>&1 || ENV_RC=$?; }}
    set -eu
    if [[ $ENV_RC -ne 0 ]]; then tail -n 40 "$SUB_DIR/env.log" >&2 || true; exit "$ENV_RC"; fi
    {_overlay_verify_s16_snippet("mfis_3dyoke")}
    export DATAPATH="$SCRATCH/ext260_datapath:$DATAPATH"
    cd "$SUB_DIR"
    GUN_ARGS=(--geom "$GEOM" --run "$RUN" --segment "$SEGMENT" --file_length "$NEVENTS" --short "$SHORT_TAG"
              --pos_mode "$POS_MODE" --zpos "$ZPOS_MM" --ang_mode "$ANG_MODE" --minE "$MIN_E_GEV" --maxE "$MAX_E_GEV")
    if [[ "$POS_MODE" == "rect" ]]; then
        GUN_ARGS+=(--xrange "$X_MIN_MM" "$X_MAX_MM" --yrange "$Y_MIN_MM" "$Y_MAX_MM")
    else
        GUN_ARGS+=(--xpos "$XPOS_MM" --ypos "$YPOS_MM" --radius "$R_MIN_MM" "$R_MAX_MM")
    fi
    if [[ "$ANG_MODE" == "box" ]]; then
        python3 - "$SUB_DIR/ang_unit_box.root" <<'PY'
import sys, ROOT
f = ROOT.TFile.Open(sys.argv[1], "RECREATE")
h = ROOT.TH2D("h2_unit_box", "unit box", 1, -1.0, 1.0, 1, -1.0, 1.0)
h.SetBinContent(1, 1, 1.0); h.SetEntries(1); h.Write(); f.Close()
PY
        GUN_ARGS+=(--ang_distr "$SUB_DIR/ang_unit_box.root:h2_unit_box:${{HALF_TX_RAD}}:${{HALF_TY_RAD}}:${{TX0_RAD}}:${{TY0_RAD}}")
    else
        GUN_ARGS+=(--angle "$SIGMA_THETA_RAD")
    fi
    python3 "$SCRATCH/run_rect_gun.py" "${{GUN_ARGS[@]}}" > "$SUB_DIR/sim.log" 2>&1 || {{ tail -n 50 "$SUB_DIR/sim.log" >&2; exit 16; }}
    grep -Fq "Initialized the field map from" "$SUB_DIR/sim.log" && grep -Fq "ext260_datapath/MagneticFieldMaps/FaserFieldTable_v2.root" "$SUB_DIR/sim.log" || {{ echo "ERROR: FaserFieldSvc did not load ext260!" >&2; grep -i "field map" "$SUB_DIR/sim.log" >&2 || true; exit 22; }}
    HITS=$(ls "$SUB_DIR"/*-HITS.root | head -n 1); [[ -s "$HITS" ]]; rm -f "$SUB_DIR"/PoolFileCatalog.xml*
    "{TIER3_CALYPSO_RUN}/bin/faser_digi.py" "$HITS" --geom "$GEOM" > "$SUB_DIR/digi.log" 2>&1 || {{ tail -n 40 "$SUB_DIR/digi.log" >&2; exit 17; }}
    rm -f "$HITS" "$SUB_DIR"/PoolFileCatalog.xml*; RDO=$(ls "$SUB_DIR"/*-RDO.root | head -n 1); [[ -s "$RDO" ]]
    "{STAGE16_OVERLAY_RUN}/bin/faser_reco.py" "$RDO" --isMC --geom "$GEOM" --geometryRotation --materialMap RotatedInput > "$SUB_DIR/reco.log" 2>&1 || {{ tail -n 50 "$SUB_DIR/reco.log" >&2; exit 18; }}
    grep -Fq "GeometryRotation is: true" "$SUB_DIR/reco.log" || {{ tail -n 40 "$SUB_DIR/reco.log" >&2; exit 18; }}
    grep -Fq "updateFieldMap: Initialized the field map from" "$SUB_DIR/reco.log" && grep -Fq "ext260_datapath/MagneticFieldMaps/FaserFieldTable_v2.root" "$SUB_DIR/reco.log" || {{ echo "ERROR: FaserFieldMapCondAlg did not load ext260!" >&2; grep -i "field map" "$SUB_DIR/reco.log" >&2 || true; exit 23; }}
    rm -f "$RDO" "$SUB_DIR"/PoolFileCatalog.xml*; XAOD=$(ls "$SUB_DIR"/*-xAOD.root | head -n 1); [[ -s "$XAOD" ]]
    "{STAGE16_OVERLAY_RUN}/bin/faser_ntuple_maker.py" "$XAOD" --isMC --geom "$GEOM" --geometryRotation --materialMap RotatedInput \\
        --CKFTrackType backward --NoTrackFilt --outfile "$SUB_DIR/phys_3st.root" > "$SUB_DIR/nt3.log" 2>&1 || {{ tail -n 40 "$SUB_DIR/nt3.log" >&2; exit 19; }}
    [[ -s "$SUB_DIR/phys_3st.root" ]]
    rm -f "$SUB_DIR"/PoolFileCatalog.xml*
    "{STAGE16_OVERLAY_RUN}/bin/faser_ntuple_maker.py" "$XAOD" --isMC --geom "$GEOM" --geometryRotation --materialMap RotatedInput \\
        --CKFTrackType merge --useIFT --NoTrackFilt --outfile "$SUB_DIR/phys_4st.root" > "$SUB_DIR/nt4.log" 2>&1 || {{ tail -n 40 "$SUB_DIR/nt4.log" >&2; exit 20; }}
    grep -Fq "MergeTracksAlg::finalize()" "$SUB_DIR/nt4.log" || {{ tail -n 40 "$SUB_DIR/nt4.log" >&2; exit 20; }}
    [[ -s "$SUB_DIR/phys_4st.root" ]]
    if [[ "$DO_COV_EXTRACT" == "1" ]]; then
        rm -f "$SUB_DIR"/PoolFileCatalog.xml*
        python3 "$SCRATCH/s230_mc_cov_extract.py" --xaod-in "$XAOD" --geom "$GEOM" --max-events "$MAX_COV_EVENTS" \\
            --out-json "$SUB_DIR/cov_mc.json" > "$SUB_DIR/cov.log" 2>&1 || {{ tail -n 50 "$SUB_DIR/cov.log" >&2; exit 21; }}
        [[ -s "$SUB_DIR/cov_mc.json" ]]
    fi
    rm -f "$XAOD" "$SUB_DIR"/PoolFileCatalog.xml* "$SUB_DIR/ang_unit_box.root"; rm -rf "$SUB_DIR/tmp" "$ENV_DIR"
)
T1=$(python3 -c 'import time; print("%.6f" % time.monotonic())')
WALL_C=$(python3 -c 'import sys; print("%.3f" % (float(sys.argv[2]) - float(sys.argv[1])))' "$T0" "$T1")
{_CPU_C_SNIPPET}
(
    set -euo pipefail
    {ENV_UNSET_BLOCK}
    set --; set +eu; source "{LCG_CPU_VIEW_SETUP}"; set -eu
    OUT_ROOT="$SCRATCH/shard_${{JOB_ID}}.root"; OUT_JSON="$SCRATCH/${{JOB_ID}}_summary.json"
    COV_ARGS=()
    if [[ "$DO_COV_EXTRACT" == "1" && -s "$SUB_DIR/cov_mc.json" ]]; then
        COV_ARGS=(--cov-json "$SUB_DIR/cov_mc.json" --out-cov-root "$SCRATCH/cov_${{JOB_ID}}.root")
    fi
    python3 "$SCRATCH/s230_mfis_reducer.py" --job-json "$SCRATCH/job.json" --strata-json "$SCRATCH/strata.json" \\
        --phys-3st "$SUB_DIR/phys_3st.root" --phys-4st "$SUB_DIR/phys_4st.root" ${{COV_ARGS[@]+"${{COV_ARGS[@]}}"}} \\
        --out-root "$OUT_ROOT" --out-json "$OUT_JSON" --wall-s "$WALL_C" --cpu-s "$CPU_C"
    rm -rf "$SUB_DIR" "$SCRATCH/ext260_datapath"
    if find "$SCRATCH" \\( -name "*-HITS.root" -o -name "*-RDO.root" -o -name "*-xAOD.root" -o -name "phys_*.root" \\) | grep -q .; then
        echo "ERROR: Intermediate HITS/RDO/xAOD/PHYS file remained on scratch!" >&2; exit 28
    fi
    xrdcp --retry 3 --silent --force --posc "$OUT_ROOT" "{url}/shards/shard_${{JOB_ID}}.root"
    if [[ -s "$SCRATCH/cov_${{JOB_ID}}.root" ]]; then
        xrdcp --retry 3 --silent --force --posc "$SCRATCH/cov_${{JOB_ID}}.root" "{url}/shards/cov_${{JOB_ID}}.root"
    fi
    xrdcp --retry 3 --silent --force --posc "$OUT_JSON" "{url}/summaries/${{JOB_ID}}_summary.json"
)
"""


def write_condor_submit(
    stage_dir: Path, runner_name: str, pending: list[dict[str, Any]], *,
    slice_tag: str, memory_mb: int, disk_kb: int, flavour: str,
) -> Path:
    logs_dir = stage_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    args_file = stage_dir / f"jobs_{slice_tag}.args"
    sub_path = stage_dir / f"condor_{slice_tag}.sub"
    _write_atomic(args_file, "\n".join(str(j["job_id"]) for j in pending) + ("\n" if pending else ""))
    _write_atomic(
        sub_path,
        (
            f"universe = vanilla\ninitialdir = {stage_dir}\nexecutable = /bin/bash\ntransfer_executable = False\n"
            f"arguments = {runner_name} $(job_id)\nshould_transfer_files = YES\nwhen_to_transfer_output = ON_EXIT\n"
            f"transfer_input_files = {stage_dir / runner_name},{stage_dir / 'bundle.tar.gz'}\ntransfer_output_files = \"\"\n"
            f"MY.SendCredential = True\nrequirements = (OpSysAndVer =?= \"AlmaLinux9\")\n"
            f"output = {logs_dir}/$(job_id)_$(ClusterId).out\nerror = {logs_dir}/$(job_id)_$(ClusterId).err\n"
            f"log = {logs_dir}/condor_{slice_tag}.log\nrequest_cpus = 1\nrequest_memory = {int(memory_mb)}\n"
            f"request_disk = {int(disk_kb)}\n+JobFlavour = \"{flavour}\"\nmax_retries = 2\nqueue job_id from {args_file}\n"
        ),
    )
    return sub_path


# ---------------------------------------------------------------------------
# 7. Completion Checks, Canary Gates, Single-Core Merge & EOS Cleanup
# ---------------------------------------------------------------------------

def check_completed(mode: str, eos_tmp_root: Path, jobs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    done, pending, errors = [], [], []
    for j in jobs:
        jid = str(j["job_id"])
        sp = eos_tmp_root / "summaries" / f"{jid}_summary.json"
        rp = eos_tmp_root / "shards" / f"shard_{jid}.root"
        if not (sp.is_file() and sp.stat().st_size > 20 and rp.is_file() and rp.stat().st_size > 200):
            pending.append(j)
            continue
        try:
            sj = json.loads(sp.read_text(encoding="utf-8"))
        except Exception:
            pending.append(j)
            continue
        if sj.get("status") != "ok" or str(sj.get("config_version", "")) != CONFIG_VERSION:
            pending.append(j)
            continue
        if str(sj.get("config_hash", "")) != str(j["config_hash"]):
            pending.append(j)
            continue
        if int(sj.get("blinding_leaked_data", 1)) != 0 or sj.get("zero_xaods_on_eos") is not True:
            errors.append(f"{jid}: blinding/EOS hygiene audit failed")
            pending.append(j)
            continue
        if mode == "forensic_scan":
            tp = eos_tmp_root / "tsvs" / f"shard_{jid}.tsv"
            if (
                tp.is_file()
                and int(sj.get("n_found", -1)) == int(j["n_targets"])
                and int(sj.get("n_xaod_ok", -1)) == int(j["n_targets"])
                and int(sj.get("max_run", 999999)) <= MAX_UNBLINDED_RUN_2224
                and int(sj.get("max_abs_dist_coll", 999999)) < MAX_DIST_COLL
            ):
                done.append(j)
                continue
        elif mode == "xaod_retrack":
            if int(sj.get("n_events", -1)) == int(j["n_events"]):
                done.append(j)
                continue
        elif mode == "mfis_3dyoke":
            cov_ok = (not j["do_cov_extract"]) or (eos_tmp_root / "shards" / f"cov_{jid}.root").is_file()
            if (
                cov_ok
                and sj.get("is_mc") is True
                and sj.get("ext260_verified") is True
                and int(sj.get("n_nan_logq", 1)) == 0
                and sj.get("rect_bounds_ok") is True
                and int(sj.get("n_gen", -1)) == int(j["nevents"])
                and str(sj.get("strata_hash", "")) == str(j["strata_hash"])
                and abs(float(sj.get("frac_truth_ok_lt0", 0.0)) - 1.0) < 1e-6
                and int(sj.get("run", -1)) == int(j["run"])
            ):
                done.append(j)
                continue
        pending.append(j)
    return done, pending, errors


def check_canary_gate(condor_root: Path, mode: str, expected_key: str) -> tuple[bool, Path]:
    gate = condor_root / "canary_verified.json"
    if not gate.is_file():
        return False, gate
    try:
        d = json.loads(gate.read_text(encoding="utf-8"))
        return (
            d.get("passed") is True
            and d.get("mode") == mode
            and d.get("config_version") == CONFIG_VERSION
            and d.get("gate_key") == expected_key
            and int(d.get("blinding_leaked_data", 1)) == 0
            and d.get("zero_xaods_on_eos") is True
        ), gate
    except Exception:
        return False, gate


def _hadd_single_core(out_path: Path, shards: list[str]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".tmp_{out_path.name}_{os.getpid()}")
    env = {**os.environ, "XrdSecPROTOCOL": "krb5,unix", "XRD_PARALLELEVTLOOP": "1", "XRD_SUBSTREAMSPERCHANNEL": "1", "XRD_STREAMTIMEOUT": "600"}
    env.pop("XRD_READAHEAD", None)
    if len(shards) == 1:
        shutil.copy2(shards[0], tmp_path)
    else:
        hadd = shutil.which("hadd")
        if not hadd:
            raise RuntimeError("Missing 'hadd' in PATH; source Env A (LCG_109) before --merge.")
        subprocess.run([hadd, "-f509", str(tmp_path)] + shards, env=env, check=True)
    os.replace(tmp_path, out_path)


def merge_outputs(
    mode: str, eos_tmp_root: Path, cache_dir: Path, condor_root: Path,
    jobs: list[dict[str, Any]], meta: dict[str, Any], *,
    is_canary: bool, strata: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    assert_zero_intermediates_on_eos(eos_tmp_root)
    done, pending, errors = check_completed(mode, eos_tmp_root, jobs)
    if errors:
        raise RuntimeError("AUDIT FAILURE in shards: " + "; ".join(errors))
    if pending:
        raise RuntimeError(f"Cannot merge {mode}: {len(pending)}/{len(jobs)} incomplete (first: {pending[0]['job_id']})")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cfg = MODE_DEFAULTS[mode]
    out_name = cfg["merged_canary"] if is_canary else cfg["merged_full"]
    out_root = cache_dir / out_name
    shards = [str(eos_tmp_root / "shards" / f"shard_{j['job_id']}.root") for j in done]
    _hadd_single_core(out_root, shards)
    sjs = [json.loads((eos_tmp_root / "summaries" / f"{j['job_id']}_summary.json").read_text(encoding="utf-8")) for j in done]

    audit: dict[str, Any] = {
        "mode": mode, "config_version": CONFIG_VERSION, "is_canary": is_canary,
        "blinding_leaked_data": 0, "zero_xaods_on_eos": True, "n_shards": len(done),
        "merged_root": str(out_root), "merged_size_mb": round(out_root.stat().st_size / 1048576.0, 4),
        "wall_max_s": round(max((float(s.get("wall_s", 0.0)) for s in sjs), default=0.0), 3),
        "gate_key": str(meta.get("gate_key", "")),
    }

    if mode == "forensic_scan":
        tsv_name = cfg["tsv_canary"] if is_canary else cfg["tsv_full"]
        out_tsv = cache_dir / tsv_name
        all_rows: list[dict[str, str]] = []
        fieldnames: list[str] = []
        for j in done:
            with open(eos_tmp_root / "tsvs" / f"shard_{j['job_id']}.tsv", newline="", encoding="utf-8") as fh:
                rd = csv.DictReader(fh, delimiter="\t")
                if not fieldnames and rd.fieldnames:
                    fieldnames = list(rd.fieldnames)
                all_rows.extend(rd)
        all_rows.sort(key=lambda r: (int(r["region_tag"]), int(r["run"]), int(r["event_id"])))
        tmp_tsv = out_tsv.with_name(f".tmp_{out_tsv.name}_{os.getpid()}")
        with open(tmp_tsv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
            w.writeheader()
            for r in all_rows:
                w.writerow(r)
        os.replace(tmp_tsv, out_tsv)

        c_red = {0: 0, 1: 0, 2: 0}
        c_tot = {0: 0, 1: 0, 2: 0}
        max_run = 0
        max_dc = 0
        n_xok = 0
        for r in all_rows:
            reg = int(r["region_tag"])
            c_tot[reg] = c_tot.get(reg, 0) + 1
            c_red[reg] = c_red.get(reg, 0) + int(r["is_red30"])
            max_run = max(max_run, int(r["run"]))
            max_dc = max(max_dc, abs(int(r["dist_coll"])))
            if int(r["xaod_entry_idx"]) >= 0 and str(r["xaod_file"]).strip():
                n_xok += 1
        if max_run > MAX_UNBLINDED_RUN_2224 or max_dc >= MAX_DIST_COLL:
            raise RuntimeError(f"BLINDING/BCID AUDIT FAILED: max_run={max_run} max_dc={max_dc}")
        if n_xok != len(all_rows):
            raise RuntimeError(f"xAOD locator incomplete: {n_xok}/{len(all_rows)}")
        if not is_canary:
            if c_red[1] != 48 or c_red[2] != 107 or c_red[0] != 50:
                raise RuntimeError(f"FORENSIC COUNTS MISMATCH: red30={c_red} expected {{0:50, 1:48, 2:107}}")
        audit.update({
            "merged_tsv": str(out_tsv), "n_rows": len(all_rows), "n_xaod_ok": n_xok,
            "red30_by_region": c_red, "total_by_region": c_tot,
            "max_run": max_run, "max_abs_dist_coll": max_dc, "passed": True,
        })

    elif mode == "xaod_retrack":
        tot_ev = sum(int(s["n_events"]) for s in sjs)
        tot_4st = sum(int(s["n_4st_pop"]) for s in sjs)
        tot_pd_o = sum(int(s["n_cov_pd_orig"]) for s in sjs)
        tot_pd_4 = sum(int(s["n_cov_pd_4r16"]) for s in sjs)
        max_dpz = max((float(s["max_abs_dpz0"]) for s in sjs), default=999.0)
        max_drm = max((float(s["max_abs_drmax"]) for s in sjs), default=999.0)
        eras_ok = sorted({str(s.get("era_label", "")) for s in sjs})
        gate_pass = (max_dpz < 1.0e-3) and (max_drm < 1.0e-3) and (tot_4st > 0) and (tot_pd_o == tot_ev) and (tot_pd_4 >= tot_4st)
        if is_canary:
            gate_pass = gate_pass and (eras_ok == ["2022", "2023", "2024"]) and (tot_4st == tot_ev)
        audit.update({
            "tot_events": tot_ev, "n_4st_pop": tot_4st, "n_cov_pd_orig": tot_pd_o, "n_cov_pd_4r16": tot_pd_4,
            "max_abs_dpz0": round(max_dpz, 6), "max_abs_drmax": round(max_drm, 6),
            "eras": eras_ok, "passed": bool(gate_pass),
            "cpu_h": round(sum(float(s.get("cpu_s", 0.0)) for s in sjs) / 3600.0, 4),
        })
        if is_canary and not gate_pass:
            raise RuntimeError(f"xaod_retrack CANARY GATE FAILED: {json.dumps(audit)}")

    elif mode == "mfis_3dyoke":
        cov_shards = [str(eos_tmp_root / "shards" / f"cov_{j['job_id']}.root") for j in done if j.get("do_cov_extract")]
        cov_out = ""
        if cov_shards:
            cov_path = cache_dir / (cfg["cov_canary"] if is_canary else cfg["cov_full"])
            _hadd_single_core(cov_path, cov_shards)
            cov_out = str(cov_path)
        audit.update({
            "is_mc_only": True, "ext260_verified": True, "strata_hash": meta["strata_hash"],
            "tot_gen": sum(int(s["n_gen"]) for s in sjs),
            "n_lead_3st": sum(int(s["n_lead_3st"]) for s in sjs),
            "n_lead_4st": sum(int(s["n_lead_4st"]) for s in sjs),
            "n_nan_logq": sum(int(s["n_nan_logq"]) for s in sjs),
            "rect_bounds_ok": all(bool(s["rect_bounds_ok"]) for s in sjs),
            "n_cov_extracted": sum(int(s.get("n_cov_extracted", 0)) for s in sjs),
            "merged_cov_root": cov_out,
            "cpu_h": round(sum(float(s.get("cpu_s", 0.0)) for s in sjs) / 3600.0, 4),
            "passed": True,
        })
        assert strata is not None
        _write_atomic(cache_dir / "s230_mfis_strata.json", json.dumps({"config_version": CONFIG_VERSION, "strata_hash": meta["strata_hash"], "strata": strata}, indent=2) + "\n")

    audit_path = cache_dir / f"{cfg['audit_prefix']}_{'canary_' if is_canary else ''}merge_audit.json"
    _write_atomic(audit_path, json.dumps(audit, indent=2) + "\n")
    if is_canary and audit.get("passed"):
        condor_root.mkdir(parents=True, exist_ok=True)
        _write_atomic(condor_root / "canary_verified.json", json.dumps({**audit, "audit_path": str(audit_path)}, indent=2) + "\n")
        print(f"[canary-gate:{mode}] Verified -> {condor_root / 'canary_verified.json'}")
    print(f"[merge:{mode}] OK {out_root} ({audit['merged_size_mb']:.3f} MB), shards={len(done)}")
    return audit


def cleanup_eos_tmp(eos_tmp_root: Path, merged_root: Path, *, is_canary: bool, force: bool) -> None:
    resolved, ntuples = eos_tmp_root.resolve(), (REPO_DIR / "ntuples").resolve()
    if ntuples not in resolved.parents or not resolved.name.startswith("stage230_") or not resolved.name.endswith("_tmp"):
        raise RuntimeError(f"Refusing to delete unexpected path: {resolved} (requires ntuples/stage230_*_tmp)")
    if not force and (not merged_root.is_file() or merged_root.stat().st_size <= 200):
        raise RuntimeError(f"Refusing --clean-eos: merged output missing/empty: {merged_root}")
    if not resolved.exists():
        print(f"[clean-eos] Already absent: {resolved}")
        return
    if is_canary:
        targets = (
            list((resolved / "shards").glob("shard_canary_*.root"))
            + list((resolved / "shards").glob("cov_canary_*.root"))
            + list((resolved / "tsvs").glob("shard_canary_*.tsv"))
            + list((resolved / "summaries").glob("canary_*_summary.json"))
        )
        for p in targets:
            p.unlink(missing_ok=True)
        print(f"[clean-eos:canary] Deleted {len(targets)} canary file(s) under {resolved}")
    else:
        shutil.rmtree(resolved)
        print(f"[clean-eos:full] Deleted {resolved}")


def _stage_fieldmap_on_eos(cache_dir: Path, eos_tmp_root: Path) -> Path:
    src = cache_dir / "ext260_datapath" / "MagneticFieldMaps" / "FaserFieldTable_v2.root"
    audit_p = cache_dir / "v2_ext260_audit.json"
    if not src.is_file() or not audit_p.is_file():
        raise FileNotFoundError(f"Missing extended field map {src} or {audit_p}; run --build-fieldmap first.")
    aud = json.loads(audit_p.read_text(encoding="utf-8"))
    if not aud.get("passed_build_gates"):
        raise RuntimeError(f"Refusing to stage ext260 field map: build gates not passed in {audit_p}")
    dst = eos_tmp_root / "fieldmap" / "FaserFieldTable_v2.root"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.is_file() or dst.stat().st_size != src.stat().st_size:
        tmp = dst.with_name(f".tmp_{dst.name}_{os.getpid()}")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    return dst


def _filter_jobs(jobs: list[dict[str, Any]], geom_opt: str, slice_opt: str) -> tuple[list[dict[str, Any]], str]:
    sel = jobs if geom_opt == "all" else [j for j in jobs if str(j.get("geom", "")) == geom_opt]
    if not sel:
        raise ValueError(f"No jobs match --geom {geom_opt!r}")
    if not slice_opt:
        return sel, ("all" if geom_opt == "all" else geom_opt)
    m = re.fullmatch(r"(\d+):(\d+)", slice_opt.strip())
    if not m:
        raise ValueError(f"Invalid --job-slice {slice_opt!r}: expected START:END")
    start, end = int(m.group(1)), int(m.group(2))
    if not (0 <= start < end <= len(sel)):
        raise ValueError(f"Invalid --job-slice {start}:{end} for {len(sel)} matching jobs")
    return sel[start:end], f"{geom_opt}_{start}_{end}"


# ---------------------------------------------------------------------------
# 8. CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 230 WP1 Fieldmap Builder, HTCondor Submitter & Single-Core Merger")
    ap.add_argument("--build-fieldmap", action="store_true", help="Build 105x105x861 FaserFieldTable_v2_ext260.root (Env A)")
    ap.add_argument("--probe-fieldmap", action="store_true", help="Run Env C Athena DATAPATH probe on ext260 field map")
    ap.add_argument("--mode", choices=["forensic_scan", "xaod_retrack", "mfis_3dyoke"], default="")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--canary", action="store_true")
    grp.add_argument("--full", action="store_true")
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--status-only", "--status", dest="status_only", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--clean-eos", "--cleanup-eos-tmp", dest="clean_eos", action="store_true")
    ap.add_argument("--force-cleanup", action="store_true")
    ap.add_argument("--force-after-canary", action="store_true")
    ap.add_argument("--schedd", type=str, default="auto")
    ap.add_argument("--geom", choices=["all", "TI12MC04", "TI12MCCaloNu"], default="all")
    ap.add_argument("--job-slice", type=str, default="")
    ap.add_argument("--cache-dir", type=str, default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--condor-dir", type=str, default="")
    ap.add_argument("--eos-subdir", type=str, default="")
    # Mode A options
    ap.add_argument("--ledger-root", type=str, default="")
    ap.add_argument("--job-lists-dir", type=str, default="")
    ap.add_argument("--n-forensic-jobs", type=int, default=20)
    # Mode B options
    ap.add_argument("--forensics-tsv", type=str, default="")
    ap.add_argument("--cond-2022", type=str, default="OFLCOND-FASER-04")
    ap.add_argument("--cond-2324", type=str, default="OFLCOND-FASER-05")
    ap.add_argument("--use-ext260", action="store_true")
    ap.add_argument("--retrack-distinct-sg-keys", action="store_true")
    ap.add_argument("--max-events-per-job", type=int, default=5)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    cache_dir = Path(args.cache_dir)

    if args.build_fieldmap:
        build_extended_fieldmap(cache_dir)
        if not args.probe_fieldmap and not args.mode:
            return 0
    if args.probe_fieldmap:
        probe_extended_fieldmap(cache_dir)
        if not args.mode:
            return 0

    if not args.mode:
        print("Specify --build-fieldmap, --probe-fieldmap, or --mode {forensic_scan,xaod_retrack,mfis_3dyoke}.")
        return 2

    cfg = MODE_DEFAULTS[args.mode]
    is_canary = bool(args.canary) if (args.canary or args.full) else (args.mode != "forensic_scan")
    batch_tag = "canary" if is_canary else "full"
    condor_root = resolve_condor_dir(args.condor_dir or cfg["condor_dir"])
    stage_dir = condor_root / batch_tag
    eos_subdir = args.eos_subdir or cfg["eos_subdir"]
    eos_tmp_root = REPO_DIR / eos_subdir
    out_name = cfg["merged_canary"] if is_canary else cfg["merged_full"]
    merged_root = cache_dir / out_name

    if args.mode == "mfis_3dyoke":
        for lbl, val in (("eos_subdir", eos_subdir), ("cache_dir", str(cache_dir)), ("condor_dir", str(condor_root))):
            if val:
                assert_no_forbidden_tokens(val, lbl)

    if args.clean_eos and not (args.prepare or args.submit or args.status_only or args.merge):
        cleanup_eos_tmp(eos_tmp_root, merged_root, is_canary=is_canary, force=args.force_cleanup)
        return 0

    strata: list[dict[str, Any]] | None = None
    if args.mode == "forensic_scan":
        ledger_root = Path(args.ledger_root) if args.ledger_root else (cache_dir / "s228_data2224_merged.root")
        jl_dir = _resolve_job_lists_dir(args.job_lists_dir)
        all_jobs, counts, gkey = build_forensic_jobs(ledger_root, jl_dir, is_canary=is_canary, n_jobs=args.n_forensic_jobs)
        meta = {"mode": args.mode, "config_version": CONFIG_VERSION, "gate_key": gkey, "counts": counts}
    elif args.mode == "xaod_retrack":
        ftsv = Path(args.forensics_tsv) if args.forensics_tsv else (cache_dir / MODE_DEFAULTS["forensic_scan"]["tsv_full"])
        all_jobs, gkey = build_retrack_jobs(
            ftsv, is_canary=is_canary, cond_2022=args.cond_2022, cond_2324=args.cond_2324,
            use_ext260=args.use_ext260, distinct_sg_keys=args.retrack_distinct_sg_keys,
            max_events_per_job=args.max_events_per_job,
        )
        meta = {"mode": args.mode, "config_version": CONFIG_VERSION, "gate_key": gkey}
    else:
        all_jobs, strata, shash = build_mfis_jobs(is_canary=is_canary)
        meta = {"mode": args.mode, "config_version": CONFIG_VERSION, "strata_hash": shash, "gate_key": shash}

    sel_jobs, slice_tag = _filter_jobs(all_jobs, args.geom if args.mode == "mfis_3dyoke" else "all", args.job_slice)

    if args.status_only:
        done, pending, errors = check_completed(args.mode, eos_tmp_root, sel_jobs)
        print(f"[status:{args.mode}:{batch_tag}:{slice_tag}] done={len(done)}/{len(sel_jobs)} pending={len(pending)} errors={len(errors)} eos={eos_tmp_root}")
        for err in errors:
            print(f"  ERROR: {err}", file=sys.stderr)
        return 1 if errors else 0

    if args.merge:
        if (args.mode == "mfis_3dyoke" and args.geom != "all") or args.job_slice:
            raise RuntimeError("Refusing --merge on partial --geom/--job-slice; merge the full batch.")
        merge_outputs(args.mode, eos_tmp_root, cache_dir, condor_root, all_jobs, meta, is_canary=is_canary, strata=strata)
        if args.clean_eos:
            cleanup_eos_tmp(eos_tmp_root, merged_root, is_canary=is_canary, force=args.force_cleanup)
        return 0

    if args.prepare or args.submit or args.dry_run:
        if not is_canary and args.submit and args.mode in ("xaod_retrack", "mfis_3dyoke") and not args.force_after_canary:
            ok, gate_p = check_canary_gate(condor_root, args.mode, meta["gate_key"])
            if not ok:
                raise RuntimeError(f"CANARY GATE BLOCKED for {args.mode}: verified {gate_p} missing or mismatched.")
        done, pending, errors = check_completed(args.mode, eos_tmp_root, sel_jobs)
        if errors:
            raise RuntimeError("Existing shard audit errors: " + "; ".join(errors))
        if args.dry_run and not (args.prepare or args.submit):
            print(f"[dry-run:{args.mode}:{batch_tag}:{slice_tag}] total={len(all_jobs)} selected={len(sel_jobs)} done={len(done)} pending={len(pending)} eos={eos_tmp_root}")
            return 0

        (eos_tmp_root / "shards").mkdir(parents=True, exist_ok=True)
        (eos_tmp_root / "summaries").mkdir(parents=True, exist_ok=True)
        if args.mode == "forensic_scan":
            (eos_tmp_root / "tsvs").mkdir(parents=True, exist_ok=True)
        if args.mode == "mfis_3dyoke" or (args.mode == "xaod_retrack" and args.use_ext260):
            _stage_fieldmap_on_eos(cache_dir, eos_tmp_root)

        stage_dir.mkdir(parents=True, exist_ok=True)
        write_bundle(stage_dir, args.mode, all_jobs, meta, strata=strata)
        if args.mode == "mfis_3dyoke" and strata is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            _write_atomic(cache_dir / "s230_mfis_strata.json", json.dumps({"config_version": CONFIG_VERSION, "strata_hash": meta["strata_hash"], "strata": strata}, indent=2) + "\n")

        runner_name = f"run_s230_{args.mode}_worker.sh"
        runner_src = (
            render_forensic_runner(eos_tmp_root) if args.mode == "forensic_scan"
            else (render_retrack_runner(eos_tmp_root) if args.mode == "xaod_retrack" else render_mfis_runner(eos_tmp_root))
        )
        _write_atomic(stage_dir / runner_name, runner_src, mode=0o755)
        sub_path = write_condor_submit(
            stage_dir, runner_name, pending, slice_tag=slice_tag,
            memory_mb=int(cfg["memory_mb"]), disk_kb=int(cfg["disk_kb"]), flavour=str(cfg["flavour"]),
        )
        print(f"[prepare:{args.mode}:{batch_tag}:{slice_tag}] stage_dir={stage_dir} sub={sub_path.name} selected={len(sel_jobs)} done={len(done)} pending={len(pending)}")
        if args.submit:
            if not pending:
                print(f"[submit:{args.mode}:{batch_tag}:{slice_tag}] All {len(sel_jobs)} selected jobs already complete.")
                return 0
            schedd = pick_s230_schedd(args.schedd, str(cfg["schedd_pref"]))
            cmd, env = build_condor_submit_cmd(sub_path, schedd), build_condor_submit_env(schedd)
            print(f"[submit:{args.mode}:{batch_tag}:{slice_tag}] schedd={schedd} cmd={' '.join(cmd)}")
            if args.dry_run:
                print("[dry-run] Skipping condor_submit.")
                return 0
            subprocess.run(cmd, env=env, cwd=stage_dir, check=True)
            print(f"[submit:{args.mode}:{batch_tag}:{slice_tag}] Submitted {len(pending)} jobs. Monitor: {format_condor_q_hint(schedd)}")
        return 0

    print("Specify one of --prepare, --submit, --dry-run, --status-only, --merge, or --clean-eos.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
