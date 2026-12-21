#!/usr/bin/env python3
"""
s231_schemes_and_migration.py — Stage 231 Module 2 (Part 2/3)

Exact 4ST Track-Consistency Physics Observables (Vectorized FP64 5x5 RK4 +
Highland Pb-Wall MCS Mahalanobis `D2_ift`, `z_kink`, `Z_ift`, `dchi2_ift`,
`S_q_4st`, `delta_p10_4st`, `N_ift_excess`, `S_vtx`, `R_v1_v2`, `R_ps_v2`,
`tim_q_offhem_clean_4st`), Unbiased 7-Scheme Reconstruction Comparison
(`A0, A1, B, C1, C2, C3, C4`), Exact 5x4 Bidirectional Transition Matrix
`T_{3<->4}` Across All 8 Truth Classes (Gate C2), 8 Standardized Metrics
(`M1..M8`), and Unblinded 2022-2024 7-State Migration (`M1..M7`).

Strict Engineering & Physics Invariants (Gate Sets A & C):
  1. Single-CPU-core pinned BEFORE imports (`OMP/OPENBLAS/MKL/NUMEXPR/VECLIB/NUMBA = "1"`).
  2. Env B (`LCG_109_cuda`), ZERO ROOT/uproot imports, read-only `np.memmap` over `Schema 23101`.
  3. Strictly NoRedQ; `pmt_width` hard-quarantined.
  4. Fail-closed `2025-2026` SR blinding (`blinding_leaked_data_2526 == 0`);
     unblinded 7-state migration strictly restricted to `run <= 17230 && run != 8248`.
  5. Unbiased denominators from `s231_truth_denoms.json` (`by_dataset_run`):
     `sum(T_{3<->4}) = 1.000000 +/- 1e-12`.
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
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from s231_pairing_and_timing_closure import (  # noqa: E402
    DEAD_VN_HV_RUNS,
    DEFAULT_OUT_DIR,
    DEFAULT_SOA_DIR,
    DEFAULT_SYNTH_DIR,
    EXCLUDED_RUN_8248,
    F231_BAD_BCID_3564,
    F231_DEAD_VN_HV,
    K_WAVE_BIT_OVERFLOW,
    K_WAVE_BIT_TIMING_SHIFTED,
    K_WAVE_CHARGE_FATAL_MASK,
    K_WAVE_KNOWN_MASK,
    L_PB_MM,
    MAX_DIST_COLL_VALID,
    MAX_UNBLINDED_RUN_2224,
    PB_DEDX_GEV,
    PB_X0_MM,
    PMT_TIM0,
    PMT_TIM1,
    PMT_TIM2,
    PMT_TIM3,
    PMT_V10,
    PMT_V11,
    PMT_V20,
    PMT_V21,
    PMT_VN0,
    PMT_VN1,
    SCHEMA_VERSION_S231,
    TIM_2D_DATA_ANCHOR,
    TIM_2D_MC_ANCHOR,
    TRUTH_Z_RADW_SPLIT_MM,
    W_TGT_V1,
    W_TGT_VN,
    Z_PB_MID_MM,
    Z_S1_MM,
    build_synthetic_s231_soa,
    clopper_pearson_ci,
    compute_rapidity_and_bins,
    decode_ift_hitset,
    get_pmt_array,
    gluckstern_rel_3st,
    gluckstern_rel_4st,
    gluckstern_sigma_qop_3st,
    gluckstern_sigma_qop_4st,
    iqr68,
    load_s231_soa_bundle,
    sanitize_extrap,
    weighted_clopper_pearson_ci,
    weighted_quantile,
    write_json_atomic,
    write_tsv_atomic,
)

# ---------------------------------------------------------------------------
# 1. Exact FASER Magnetic Field, RK4 5x5 Transport & Highland Pb-Wall MCS
# ---------------------------------------------------------------------------

C_BEND_GEV_PER_T_MM = 0.299792458e-3
CALYPSO_ZERO_B_T = 1.0e-5
BX_HALBACH_NOM_T = -0.5761  # Exact FASER horizontal dipole Bx = -0.5761 T (vertical y bending!)
D0_Z = (-1565.3, -65.3)
D1_Z = (137.4, 1137.4)
D2_Z = (1337.4, 2337.4)
D2_TIKHONOV_FLOOR = 1.0e-6  # In balanced (mm, mm, mrad, mrad) units!
RK4_DEFAULT_N_STEPS = 56    # ~35 mm/step across S1 (47.4) -> S0 (-1896.0), matching Stage 230
FID_GENIE_KINDS: frozenset[int] = frozenset({1, 2})      # 1=GENIE_Nom, 2=GENIE_HS100 (upstream/fiducial + RadW)
DOWN_GENIE_KIND: int = 3                                   # 3=GENIE_Down (Pb/Dipole0 downstream vz > -1920 mm)
NOMINAL_GENIE_KINDS: frozenset[int] = frozenset({1, 2, 3})  # Nominal union (exclude 4=AltG4, 5=FluxChk)

T_PB_X0 = L_PB_MM / PB_X0_MM
HIGHLAND_PB_COEFF_GEV_RAD = 0.0136 * math.sqrt(T_PB_X0) * (1.0 + 0.038 * math.log(T_PB_X0))

T3_ROW_STATES: tuple[str, ...] = (
    "R0_3ST_Pass_CorrectQ",
    "R1_3ST_Pass_WrongQ",
    "R2_3ST_Valid_FailAcc",
    "R3_3ST_Valid_FailQual",
    "R4_3ST_NoTrack",
)
T4_COL_STATES: tuple[str, ...] = (
    "C0_4ST_Clean_Pass",
    "C1_4ST_St0_FailClean",
    "C2_4ST_3StOnly_NoSt0",
    "C3_4ST_NoTrack",
)
MIG7_STATES: tuple[str, ...] = (
    "M1_rmax_lt_100",
    "M2_rmax_ge_105",
    "M3_pz0_le_100",
    "M4_fail_shell_guard",
    "M5_fail_base_qual",
    "M6_stay_100_105_qflip",
    "M7_survive_100_105_sameq",
)
ENERGY_SLICES: tuple[tuple[str, float, float], ...] = (
    ("100_300", 100.0, 300.0),
    ("300_600", 300.0, 600.0),
    ("600_1000", 600.0, 1000.0),
    ("1000_2000", 1000.0, 2000.0),
    ("ge_2000", 2000.0, 1.0e9),
    ("ge_1000", 1000.0, 1.0e9),
    ("all_ge100", 100.0, 1.0e9),
)
SCHEME_NAMES: tuple[str, ...] = ("A0", "A1", "B", "C1", "C2", "C3", "C4")


def _nanmean_pair(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """NaN-safe pairwise average: returns 0.5*(a+b) when both finite, else the finite one, else NaN."""
    af = np.asarray(a, dtype=np.float64)
    bf = np.asarray(b, dtype=np.float64)
    fa, fb = np.isfinite(af), np.isfinite(bf)
    return np.where(fa & fb, 0.5 * (af + bf), np.where(fa, af, np.where(fb, bf, np.nan)))


class VectorizedFaserBField:
    """
    Vectorized FP64 FASER magnetic field evaluator (ZERO ROOT/uproot imports!).
    Loads optional pre-staged 3D `BFieldMap` NPZ when provided (failing closed if explicit
    path is missing or invalid); otherwise evaluates the exact 3-dipole Halbach bore field
    (`Bx = -0.5761 T` horizontal dipole inside D0/D1/D2, `1e-5 T` outside).
    """

    def __init__(self, npz_path: Path | None = None) -> None:
        self.has_grid = False
        if npz_path is not None:
            if not npz_path.is_file():
                raise FileNotFoundError(f"Explicit --bfield-npz file does not exist: {npz_path}")
            req_keys = {"bfield_meshx", "bfield_meshy", "bfield_meshz", "bfield_scale_t", "bfield_fx", "bfield_fy", "bfield_fz"}
            with np.load(npz_path, allow_pickle=False) as z:
                missing_k = sorted(req_keys - set(z.files))
                if missing_k:
                    raise RuntimeError(f"Explicit --bfield-npz {npz_path} missing required keys: {missing_k}")
                self.mx = np.asarray(z["bfield_meshx"], dtype=np.float64)
                self.my = np.asarray(z["bfield_meshy"], dtype=np.float64)
                self.mz = np.asarray(z["bfield_meshz"], dtype=np.float64)
                sc = float(np.asarray(z["bfield_scale_t"]).item())
                self.bx = np.asarray(z["bfield_fx"], dtype=np.float64) * sc
                self.by = np.asarray(z["bfield_fy"], dtype=np.float64) * sc
                self.bz = np.asarray(z["bfield_fz"], dtype=np.float64) * sc
                exp_shape = (self.mx.size, self.my.size, self.mz.size)
                if self.bx.shape != exp_shape or self.by.shape != exp_shape or self.bz.shape != exp_shape:
                    raise RuntimeError(
                        f"BFieldMap grid shape mismatch in {npz_path}: got {self.bx.shape}, expected {exp_shape}"
                    )
                if min(exp_shape) < 2:
                    raise RuntimeError(f"BFieldMap grid too small in {npz_path}: {exp_shape}")
                self.nx, self.ny, self.nz = self.bx.shape
                self.x0, self.y0, self.z0 = float(self.mx[0]), float(self.my[0]), float(self.mz[0])
                self.x1, self.y1, self.z1 = float(self.mx[-1]), float(self.my[-1]), float(self.mz[-1])
                self.dx = float(self.mx[1] - self.mx[0])
                self.dy = float(self.my[1] - self.my[0])
                self.dz = float(self.mz[1] - self.mz[0])
                self.has_grid = True
                # Verify FASER horizontal dipole polarity Bx(0, 0, -812.3 mm) < -0.5 T!
                bx_chk, _, _, _ = self.eval_with_grad_vec(
                    np.array([0.0]), np.array([0.0]), np.array([-812.3])
                )
                if not (math.isfinite(float(bx_chk[0])) and float(bx_chk[0]) < -0.5):
                    raise RuntimeError(
                        f"BFieldMap polarity check FAILED in {npz_path}: Bx(0,0,-812.3) = {float(bx_chk[0]):.4f} T (expected < -0.5 T)"
                    )

    def eval_with_grad_vec(
        self, x: np.ndarray, y: np.ndarray, z: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = x.shape[0]
        if not self.has_grid:
            in_r = (x * x + y * y) <= (100.0 * 100.0)
            in_z = (
                ((z >= D0_Z[0]) & (z <= D0_Z[1]))
                | ((z >= D1_Z[0]) & (z <= D1_Z[1]))
                | ((z >= D2_Z[0]) & (z <= D2_Z[1]))
            )
            in_bore = in_r & in_z
            bx = np.where(in_bore, BX_HALBACH_NOM_T, CALYPSO_ZERO_B_T)
            by = np.full(n, CALYPSO_ZERO_B_T, dtype=np.float64)
            bz = np.full(n, CALYPSO_ZERO_B_T, dtype=np.float64)
            grad = np.zeros((n, 3, 2), dtype=np.float64)
            return bx, by, bz, grad

        inside = (
            (x >= self.x0) & (x <= self.x1)
            & (y >= self.y0) & (y <= self.y1)
            & (z >= self.z0) & (z <= self.z1)
        )
        fx = np.clip((x - self.x0) / self.dx, 0.0, float(self.nx - 1) - 1.0e-9)
        fy = np.clip((y - self.y0) / self.dy, 0.0, float(self.ny - 1) - 1.0e-9)
        fz = np.clip((z - self.z0) / self.dz, 0.0, float(self.nz - 1) - 1.0e-9)
        ix = np.clip(np.floor(fx).astype(np.int64), 0, self.nx - 2)
        iy = np.clip(np.floor(fy).astype(np.int64), 0, self.ny - 2)
        iz = np.clip(np.floor(fz).astype(np.int64), 0, self.nz - 2)
        tx, ty, tz = fx - ix, fy - iy, fz - iz
        ox, oy, oz = 1.0 - tx, 1.0 - ty, 1.0 - tz
        inv_dx, inv_dy = 1.0 / self.dx, 1.0 / self.dy

        b_out = np.full((3, n), CALYPSO_ZERO_B_T, dtype=np.float64)
        grad = np.zeros((n, 3, 2), dtype=np.float64)
        for ci, g in enumerate((self.bx, self.by, self.bz)):
            c00 = g[ix, iy, iz] * oz + g[ix, iy, iz + 1] * tz
            c01 = g[ix, iy + 1, iz] * oz + g[ix, iy + 1, iz + 1] * tz
            c10 = g[ix + 1, iy, iz] * oz + g[ix + 1, iy, iz + 1] * tz
            c11 = g[ix + 1, iy + 1, iz] * oz + g[ix + 1, iy + 1, iz + 1] * tz
            c0 = c00 * oy + c01 * ty
            c1 = c10 * oy + c11 * ty
            b_out[ci] = np.where(inside, c0 * ox + c1 * tx, CALYPSO_ZERO_B_T)
            grad[:, ci, 0] = np.where(inside, (c1 - c0) * inv_dx, 0.0)
            grad[:, ci, 1] = np.where(inside, ((c01 - c00) * ox + (c11 - c10) * tx) * inv_dy, 0.0)
        return b_out[0], b_out[1], b_out[2], grad


def _unpack_cov15_batch(cov15: np.ndarray) -> np.ndarray:
    n = cov15.shape[0]
    c = np.zeros((n, 5, 5), dtype=np.float64)
    idx = 0
    for r in range(5):
        for col in range(r, 5):
            v = cov15[:, idx].astype(np.float64)
            c[:, r, col] = v
            c[:, col, r] = v
            idx += 1
    return c


def _bound_cov_to_faser_state_cov_batch(
    cov15: np.ndarray,
    pos6: np.ndarray,
    basis6: np.ndarray,
    charge_hint: np.ndarray,
    *,
    cov_frame: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized exact conversion of 5x5 bound covariance `(mm, mm, rad, rad, MeV^-1)`
    to FASER fixed-z state `[x, y, tx, ty, kappa(GeV^-1)]` and `5x5` covariance
    with full 4x4/5x5 eigenvalue SPD verification.
    """
    n = pos6.shape[0]
    p6 = np.asarray(pos6, dtype=np.float64)
    b6 = np.asarray(basis6, dtype=np.float64)
    c15 = np.asarray(cov15, dtype=np.float64)
    qh = np.asarray(charge_hint, dtype=np.float64)

    xf, yf, zf = p6[:, 0], p6[:, 1], p6[:, 2]
    pxf, pyf, pzf = p6[:, 3], p6[:, 4], p6[:, 5]
    pmag = np.sqrt(pxf * pxf + pyf * pyf + pzf * pzf)
    ok_kin = (
        np.all(np.isfinite(p6), axis=1)
        & np.all(np.isfinite(b6), axis=1)
        & np.all(np.isfinite(c15), axis=1)
        & (pmag > 0.1)
        & (np.abs(pzf) > 0.05)
    )
    pmag_s = np.where(ok_kin, pmag, 1.0)
    pzf_s = np.where(ok_kin, pzf, 1.0)
    dx, dy, dz = pxf / pmag_s, pyf / pmag_s, pzf_s / pmag_s
    tx, ty = dx / dz, dy / dz
    q_eff = np.where(np.isfinite(qh) & (np.abs(qh) > 0.5), qh, 1.0)
    kappa = q_eff / pmag_s

    if cov_frame == 1:
        dmx, dmy, dmz = dz, dy, -dx
        th_m = np.arccos(np.clip(dmz, -1.0, 1.0))
        ph_m = np.arctan2(dmy, dmx)
        st, ct, sp, cp = np.sin(th_m), np.cos(th_m), np.sin(ph_m), np.cos(ph_m)
        eph0 = np.zeros(n, dtype=np.float64)
        eph1 = st * cp
        eph2 = -st * sp
        eth0 = st
        eth1 = ct * sp
        eth2 = ct * cp
    else:
        th_m = np.arccos(np.clip(dz, -1.0, 1.0))
        ph_m = np.arctan2(dy, dx)
        st, ct, sp, cp = np.sin(th_m), np.cos(th_m), np.sin(ph_m), np.cos(ph_m)
        eph0, eph1, eph2 = -st * sp, st * cp, np.zeros(n, dtype=np.float64)
        eth0, eth1, eth2 = ct * cp, ct * sp, -st

    u0 = b6[:, :3]
    u1 = b6[:, 3:6]
    J = np.zeros((n, 5, 5), dtype=np.float64)
    J[:, 0, 0] = u0[:, 0] - tx * u0[:, 2]
    J[:, 1, 0] = u0[:, 1] - ty * u0[:, 2]
    J[:, 0, 1] = u1[:, 0] - tx * u1[:, 2]
    J[:, 1, 1] = u1[:, 1] - ty * u1[:, 2]
    J[:, 2, 2] = (eph0 - tx * eph2) / dz
    J[:, 3, 2] = (eph1 - ty * eph2) / dz
    J[:, 2, 3] = (eth0 - tx * eth2) / dz
    J[:, 3, 3] = (eth1 - ty * eth2) / dz
    J[:, 4, 4] = 1000.0  # MeV^-1 -> GeV^-1

    c_raw = _unpack_cov15_batch(c15)
    c_s = np.einsum("nij,njk,nlk->nil", J, c_raw, J)
    c_s = 0.5 * (c_s + np.swapaxes(c_s, 1, 2))

    # Full 4x4 & 5x5 eigenvalue SPD check (only on finite rows)
    fin_c = ok_kin & np.all(np.isfinite(c_s), axis=(1, 2))
    is_spd = np.zeros(n, dtype=bool)
    if np.any(fin_c):
        eigs5 = np.linalg.eigvalsh(c_s[fin_c])
        eigs4 = np.linalg.eigvalsh(c_s[fin_c, :4, :4])
        is_spd[fin_c] = (eigs4[:, 0] > 0.0) & (eigs5[:, 0] > -1.0e-12)
    state = np.column_stack([xf, yf, tx, ty, kappa])
    return state, c_s, zf, is_spd


def _lorentz_rhs_and_jac_batch(
    s: np.ndarray, z: np.ndarray, bfield: VectorizedFaserBField
) -> tuple[np.ndarray, np.ndarray]:
    x, y, tx, ty, kap = s[:, 0], s[:, 1], s[:, 2], s[:, 3], s[:, 4]
    bx, by, bz, gb = bfield.eval_with_grad_vec(x, y, z)
    rn = np.sqrt(1.0 + tx * tx + ty * ty)
    c_k = C_BEND_GEV_PER_T_MM * kap
    a_x = tx * ty * bx - (1.0 + tx * tx) * by + ty * bz
    a_y = (1.0 + ty * ty) * bx - tx * ty * by - tx * bz

    n = s.shape[0]
    rhs = np.empty((n, 5), dtype=np.float64)
    rhs[:, 0] = tx
    rhs[:, 1] = ty
    rhs[:, 2] = c_k * rn * a_x
    rhs[:, 3] = c_k * rn * a_y
    rhs[:, 4] = 0.0

    A = np.zeros((n, 5, 5), dtype=np.float64)
    A[:, 0, 2] = 1.0
    A[:, 1, 3] = 1.0
    for col in (0, 1):
        dbx, dby, dbz = gb[:, 0, col], gb[:, 1, col], gb[:, 2, col]
        A[:, 2, col] = c_k * rn * (tx * ty * dbx - (1.0 + tx * tx) * dby + ty * dbz)
        A[:, 3, col] = c_k * rn * ((1.0 + ty * ty) * dbx - tx * ty * dby - tx * dbz)
    drn_tx, drn_ty = tx / rn, ty / rn
    A[:, 2, 2] = c_k * (drn_tx * a_x + rn * (ty * bx - 2.0 * tx * by))
    A[:, 2, 3] = c_k * (drn_ty * a_x + rn * (tx * bx + bz))
    A[:, 3, 2] = c_k * (drn_tx * a_y + rn * (-ty * by - bz))
    A[:, 3, 3] = c_k * (drn_ty * a_y + rn * (2.0 * ty * bx - tx * by))
    A[:, 2, 4] = C_BEND_GEV_PER_T_MM * rn * a_x
    A[:, 3, 4] = C_BEND_GEV_PER_T_MM * rn * a_y
    return rhs, A


def rk4_transport_batch(
    s0: np.ndarray,
    c0: np.ndarray,
    z0: np.ndarray,
    z_target: np.ndarray,
    bfield: VectorizedFaserBField,
    *,
    n_steps: int = RK4_DEFAULT_N_STEPS,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized coupled 4th-order Runge-Kutta transport of `(N, 5)` state & `(N, 5, 5)` cov."""
    n = s0.shape[0]
    s = s0.astype(np.float64, copy=True)
    F = np.broadcast_to(np.eye(5, dtype=np.float64), (n, 5, 5)).copy()
    h = (z_target - z0) / float(n_steps)
    h1 = h[:, None]
    h2 = h[:, None, None]
    z = z0.astype(np.float64, copy=True)

    for _ in range(n_steps):
        k1_s, a1 = _lorentz_rhs_and_jac_batch(s, z, bfield)
        k1_f = np.matmul(a1, F)
        k2_s, a2 = _lorentz_rhs_and_jac_batch(s + 0.5 * h1 * k1_s, z + 0.5 * h, bfield)
        k2_f = np.matmul(a2, F + 0.5 * h2 * k1_f)
        k3_s, a3 = _lorentz_rhs_and_jac_batch(s + 0.5 * h1 * k2_s, z + 0.5 * h, bfield)
        k3_f = np.matmul(a3, F + 0.5 * h2 * k2_f)
        k4_s, a4 = _lorentz_rhs_and_jac_batch(s + h1 * k3_s, z + h, bfield)
        k4_f = np.matmul(a4, F + h2 * k3_f)
        s = s + (h1 / 6.0) * (k1_s + 2.0 * k2_s + 2.0 * k3_s + k4_s)
        F = F + (h2 / 6.0) * (k1_f + 2.0 * k2_f + 2.0 * k3_f + k4_f)
        z = z + h

    c_t = np.einsum("nij,njk,nlk->nil", F, c0, F)
    c_t = 0.5 * (c_t + np.swapaxes(c_t, 1, 2))
    return s, c_t


def _analytic_sigma_r_mm(pz: np.ndarray, theta_mrad: np.ndarray, ndof: np.ndarray, chi2_ndf: np.ndarray, in_st0: np.ndarray) -> np.ndarray:
    """Calibrated Stage 230 parametric radial uncertainty fallback [mm] when xAOD cov_pd == 0."""
    pz_e = np.where(np.isfinite(pz) & (pz > 1.0), np.clip(pz, 10.0, 5000.0), 100.0)
    th_e = np.where(np.isfinite(theta_mrad) & (theta_mrad >= 0.0), np.clip(theta_mrad, 0.0, 200.0), 10.0)
    nd_e = np.where(np.isfinite(ndof) & (ndof > 0.0), np.clip(ndof, 5.0, 40.0), 14.0)
    c2_e = np.where(np.isfinite(chi2_ndf) & (chi2_ndf > 0.0), np.clip(chi2_ndf, 1.0, 100.0), 1.0)
    s_fac = np.where(in_st0, 0.85, 1.0)
    out = s_fac * np.sqrt(0.35**2 + (22.0 / pz_e) ** 2 + (0.015 * th_e) ** 2) * np.sqrt(c2_e) * (14.0 / nd_e)
    return np.where(np.isfinite(out) & (out > 1.0e-4), out, 0.5)


def compute_4st_track_consistency_observables(
    cols: Mapping[str, np.ndarray],
    *,
    is_data: bool = False,
    bfield: VectorizedFaserBField | None = None,
    chunk_size: int = 32768,
) -> dict[str, np.ndarray]:
    """
    Compute all exact Module 2 physics discriminants on a Schema 23101 sample:
      - `n_hits_st0`, `n_planes_st0` (from Track_hitSet bits 18..23)
      - `dchi2_ift`, `D2_ift` (exact 5x5 RK4 + Highland Pb MCS + 1e-6 Tikhonov + analytical fallback),
      - `z_kink`, `Z_ift`, `S_q_4st` (exact `t4_cov15_s0[4,4]` on ALL 4ST incl. 4ST-only!),
      - `delta_p10_4st`, `N_ift_excess`, `S_vtx`, `R_v1_v2`, `R_ps_v2`, `tim_q_offhem_clean_4st`.
    Strictly NoRedQ, ZERO `pmt_width`.
    """
    if bfield is None:
        bfield = VectorizedFaserBField(None)

    n = int(len(cols["uid64"]))
    v4 = np.asarray(cols["t4_valid"], dtype=np.uint8) == 1
    v3 = np.asarray(cols["t3_valid"], dtype=np.uint8) == 1
    _, n_hits_st0, n_planes_st0 = decode_ift_hitset(cols["t4_hit_set"])
    n_hits_st0 = np.where(v4, n_hits_st0, 0).astype(np.int8)
    n_planes_st0 = np.where(v4, n_planes_st0, 0).astype(np.int8)

    p0_4 = np.asarray(cols["t4_p0"], dtype=np.float64)
    p1_4 = np.asarray(cols["t4_p1"], dtype=np.float64)
    px0_4 = np.asarray(cols["t4_px0"], dtype=np.float64)
    py0_4 = np.asarray(cols["t4_py0"], dtype=np.float64)
    pz0_4 = np.asarray(cols["t4_pz0"], dtype=np.float64)
    q_4 = np.asarray(cols["t4_charge"], dtype=np.int8)
    c2_4 = np.asarray(cols["t4_chi2"], dtype=np.float64)
    nd_4 = np.asarray(cols["t4_ndof"], dtype=np.float64)
    z0_4 = sanitize_extrap(cols["t4_z0"])

    p0_3 = np.asarray(cols["t3_p0"], dtype=np.float64)
    px0_3 = np.asarray(cols["t3_px0"], dtype=np.float64)
    py0_3 = np.asarray(cols["t3_py0"], dtype=np.float64)
    pz0_3 = np.asarray(cols["t3_pz0"], dtype=np.float64)
    q_3 = np.asarray(cols["t3_charge"], dtype=np.int8)
    c2_3 = np.asarray(cols["t3_chi2"], dtype=np.float64)
    nd_3 = np.asarray(cols["t3_ndof"], dtype=np.float64)

    dchi2_ift = np.where(
        v4 & v3 & np.isfinite(c2_4) & np.isfinite(c2_3) & np.isfinite(nd_4) & np.isfinite(nd_3),
        (c2_4 - c2_3) / np.maximum(1.0, nd_4 - nd_3),
        np.nan,
    )

    qop_4 = np.where(v4 & (np.abs(q_4) == 1) & np.isfinite(p0_4) & (p0_4 > 0.0), q_4 / p0_4, np.nan)
    qop_3 = np.where(v3 & (np.abs(q_3) == 1) & np.isfinite(p0_3) & (p0_3 > 0.0), q_3 / p0_3, np.nan)
    sig4_gluck = gluckstern_sigma_qop_4st(p0_4)
    sig3_gluck = gluckstern_sigma_qop_3st(p0_3)
    denom_z = np.sqrt(np.maximum(sig3_gluck**2 - sig4_gluck**2, sig4_gluck**2))
    z_ift = np.where(np.isfinite(qop_4) & np.isfinite(qop_3) & (denom_z > 0.0), (qop_4 - qop_3) / denom_z, np.nan)

    delta_p10_4st = np.where(
        v4 & np.isfinite(p0_4) & (p0_4 > 0.1) & np.isfinite(p1_4),
        np.abs(p1_4 - p0_4) / np.maximum(p0_4, 1.0e-6),
        np.nan,
    )

    d2_ift = np.full(n, np.nan, dtype=np.float64)
    z_kink = np.full(n, np.nan, dtype=np.float64)
    sig_qop_4_eff = sig4_gluck.copy()
    used_exact_cov = np.zeros(n, dtype=bool)

    has_cov4_cols = all(k in cols for k in ("t4_cov15_s0", "t4_pos6_s0", "t4_basis6_s0"))
    has_cov3_cols = all(k in cols for k in ("t3_cov15_s1", "t3_pos6_s1", "t3_basis6_s1"))
    cov_pd_4 = (np.asarray(cols["t4_cov_pd"], dtype=np.uint8) != 0) if "t4_cov_pd" in cols else np.zeros(n, dtype=bool)
    cov_pd_3 = (np.asarray(cols["t3_cov_pd"], dtype=np.uint8) != 0) if "t3_cov_pd" in cols else np.zeros(n, dtype=bool)

    # Populate exact sig_qop_4_eff from t4_cov15_s0[4,4] on ALL 4ST tracks (INCLUDING 4ST-only!)
    if has_cov4_cols:
        idx_4s0 = np.flatnonzero(v4 & (n_hits_st0 >= 1) & np.isfinite(z0_4) & (z0_4 < -1500.0) & cov_pd_4)
        for st in range(0, idx_4s0.size, chunk_size):
            sl4 = idx_4s0[st : st + chunk_size]
            q4_s = np.where(np.abs(q_4[sl4]) == 1, q_4[sl4].astype(np.float64), 1.0)
            _, c4_c, _, spd4 = _bound_cov_to_faser_state_cov_batch(
                get_pmt_array(cols, "t4_cov15_s0", 15)[sl4],
                get_pmt_array(cols, "t4_pos6_s0", 6)[sl4],
                get_pmt_array(cols, "t4_basis6_s0", 6)[sl4],
                q4_s,
                cov_frame=1,
            )
            vk = c4_c[:, 4, 4]
            ok_k = spd4 & np.isfinite(vk) & (vk > 1.0e-14)
            if np.any(ok_k):
                sig_qop_4_eff[sl4[ok_k]] = np.sqrt(vk[ok_k])

    both_st0 = v4 & v3 & (n_hits_st0 >= 1) & np.isfinite(z0_4) & (z0_4 < -1500.0)
    idx_both = np.flatnonzero(both_st0)

    s_scale = np.array([1.0, 1.0, 1000.0, 1000.0], dtype=np.float64)
    s_outer = np.outer(s_scale, s_scale)
    eye4_reg = D2_TIKHONOV_FLOOR * np.eye(4, dtype=np.float64)

    for st in range(0, idx_both.size, chunk_size):
        sl = idx_both[st : st + chunk_size]
        nc = sl.size

        z3_raw = sanitize_extrap(cols["t3_z0"][sl])
        z3_fb = np.where(np.isfinite(z3_raw), z3_raw, Z_S1_MM)
        z4_fb = z0_4[sl]
        pz3_s = np.where(np.isfinite(pz0_3[sl]) & (np.abs(pz0_3[sl]) > 0.1), pz0_3[sl], 100.0)
        pz4_s = np.where(np.isfinite(pz0_4[sl]) & (np.abs(pz0_4[sl]) > 0.1), pz0_4[sl], 100.0)
        p3_s = np.clip(np.where(np.isfinite(p0_3[sl]) & (p0_3[sl] > 5.0), p0_3[sl], 100.0), 5.0, 1.0e4)
        p4_s = np.clip(np.where(np.isfinite(p0_4[sl]) & (p0_4[sl] > 5.0), p0_4[sl], 100.0), 5.0, 1.0e4)
        q3_s = np.where(np.abs(q_3[sl]) == 1, q_3[sl].astype(np.float64), 1.0)
        q4_s = np.where(np.abs(q_4[sl]) == 1, q_4[sl].astype(np.float64), 1.0)

        s3_fb = np.column_stack([
            sanitize_extrap(cols["t3_x0"][sl]), sanitize_extrap(cols["t3_y0"][sl]),
            px0_3[sl] / pz3_s, py0_3[sl] / pz3_s, q3_s / p3_s,
        ])
        s4_fb = np.column_stack([
            sanitize_extrap(cols["t4_x0"][sl]), sanitize_extrap(cols["t4_y0"][sl]),
            px0_4[sl] / pz4_s, py0_4[sl] / pz4_s, q4_s / p4_s,
        ])

        exact_ok = np.zeros(nc, dtype=bool)
        s3_use, s4_use = s3_fb.copy(), s4_fb.copy()
        z3_use, z4_use = z3_fb.copy(), z4_fb.copy()
        c3_s1 = np.zeros((nc, 5, 5), dtype=np.float64)
        c4_s0 = np.zeros((nc, 5, 5), dtype=np.float64)

        if has_cov4_cols and has_cov3_cols:
            s3_c, c3_c, z3_c, spd3 = _bound_cov_to_faser_state_cov_batch(
                get_pmt_array(cols, "t3_cov15_s1", 15)[sl],
                get_pmt_array(cols, "t3_pos6_s1", 6)[sl],
                get_pmt_array(cols, "t3_basis6_s1", 6)[sl],
                q3_s, cov_frame=1,
            )
            s4_c, c4_c, z4_c, spd4 = _bound_cov_to_faser_state_cov_batch(
                get_pmt_array(cols, "t4_cov15_s0", 15)[sl],
                get_pmt_array(cols, "t4_pos6_s0", 6)[sl],
                get_pmt_array(cols, "t4_basis6_s0", 6)[sl],
                q4_s, cov_frame=1,
            )
            exact_ok = cov_pd_3[sl] & cov_pd_4[sl] & spd3 & spd4 & np.isfinite(z3_c) & np.isfinite(z4_c)
            if np.any(exact_ok):
                s3_use[exact_ok], s4_use[exact_ok] = s3_c[exact_ok], s4_c[exact_ok]
                z3_use[exact_ok], z4_use[exact_ok] = z3_c[exact_ok], z4_c[exact_ok]
                c3_s1[exact_ok], c4_s0[exact_ok] = c3_c[exact_ok], c4_c[exact_ok]

        # Analytical fallback covariance (isotropic per-axis variance var_xy = sr^2!)
        fb_m = ~exact_ok
        if np.any(fb_m):
            th3 = 1000.0 * np.hypot(s3_fb[fb_m, 2], s3_fb[fb_m, 3])
            th4 = 1000.0 * np.hypot(s4_fb[fb_m, 2], s4_fb[fb_m, 3])
            sr3 = _analytic_sigma_r_mm(pz3_s[fb_m], th3, nd_3[sl[fb_m]], c2_3[sl[fb_m]] / np.maximum(nd_3[sl[fb_m]], 1.0), np.zeros(int(np.count_nonzero(fb_m)), dtype=bool))
            sr4 = _analytic_sigma_r_mm(pz4_s[fb_m], th4, nd_4[sl[fb_m]], c2_4[sl[fb_m]] / np.maximum(nd_4[sl[fb_m]], 1.0), np.ones(int(np.count_nonzero(fb_m)), dtype=bool))
            var_xy3, var_ang3 = sr3 * sr3, (sr3 / 1190.0) ** 2
            var_xy4, var_ang4 = sr4 * sr4, (sr4 / 1943.0) ** 2
            c3_s1[fb_m, 0, 0] = var_xy3
            c3_s1[fb_m, 1, 1] = var_xy3
            c3_s1[fb_m, 2, 2] = var_ang3
            c3_s1[fb_m, 3, 3] = var_ang3
            c3_s1[fb_m, 4, 4] = gluckstern_sigma_qop_3st(p3_s[fb_m]) ** 2
            c4_s0[fb_m, 0, 0] = var_xy4
            c4_s0[fb_m, 1, 1] = var_xy4
            c4_s0[fb_m, 2, 2] = var_ang4
            c4_s0[fb_m, 3, 3] = var_ang4
            c4_s0[fb_m, 4, 4] = gluckstern_sigma_qop_4st(p4_s[fb_m]) ** 2

        fin_row = np.all(np.isfinite(s3_use), axis=1) & np.all(np.isfinite(s4_use), axis=1) & np.isfinite(z3_use) & np.isfinite(z4_use)
        if not np.any(fin_row):
            continue
        s3_r, c3_r, z3_r, z4_r = s3_use[fin_row], c3_s1[fin_row], z3_use[fin_row], z4_use[fin_row]
        s4_r, c4_r, p3_r = s4_use[fin_row], c4_s0[fin_row], p3_s[fin_row]

        s3_at_0, c3_at_0 = rk4_transport_batch(s3_r, c3_r, z3_r, z4_r, bfield, n_steps=RK4_DEFAULT_N_STEPS)

        theta0_rad = HIGHLAND_PB_COEFF_GEV_RAD / np.maximum(p3_r, 5.0)
        theta0_mrad = 1000.0 * theta0_rad
        d_lever = np.maximum(Z_PB_MID_MM - z4_r, 0.0)
        q_mcs = np.zeros((s3_r.shape[0], 4, 4), dtype=np.float64)
        var_x_mcs = (theta0_rad * theta0_rad) * (d_lever * d_lever + (L_PB_MM * L_PB_MM) / 12.0)
        var_t_mcs = theta0_mrad * theta0_mrad
        cov_xt_mcs = -d_lever * theta0_rad * theta0_mrad
        q_mcs[:, 0, 0] = var_x_mcs
        q_mcs[:, 1, 1] = var_x_mcs
        q_mcs[:, 2, 2] = var_t_mcs
        q_mcs[:, 3, 3] = var_t_mcs
        q_mcs[:, 0, 2] = cov_xt_mcs
        q_mcs[:, 2, 0] = cov_xt_mcs
        q_mcs[:, 1, 3] = cov_xt_mcs
        q_mcs[:, 3, 1] = cov_xt_mcs

        sig_4x4 = (
            c3_at_0[:, :4, :4] * s_outer[None, :, :]
            + c4_r[:, :4, :4] * s_outer[None, :, :]
            + q_mcs
            + eye4_reg[None, :, :]
        )
        sig_4x4 = 0.5 * (sig_4x4 + np.swapaxes(sig_4x4, 1, 2))
        du = (s3_at_0[:, :4] - s4_r[:, :4]) * s_scale[None, :]

        d2_chunk = np.full(s3_r.shape[0], np.nan, dtype=np.float64)
        try:
            L = np.linalg.cholesky(sig_4x4)
            y_sol = np.linalg.solve(L, du[:, :, None])[:, :, 0]
            d2_chunk = np.sum(y_sol * y_sol, axis=1)
        except np.linalg.LinAlgError:
            for j in range(s3_r.shape[0]):
                mat = sig_4x4[j]
                try:
                    Lj = np.linalg.cholesky(mat)
                    yj = np.linalg.solve(Lj, du[j])
                    d2_chunk[j] = float(np.dot(yj, yj))
                except np.linalg.LinAlgError:
                    ev, vec = np.linalg.eigh(mat)
                    ev = np.maximum(ev, D2_TIKHONOV_FLOOR)
                    proj = vec.T @ du[j]
                    d2_chunk[j] = float(np.sum((proj * proj) / ev))

        var_tx_tot = var_t_mcs + np.maximum(c3_at_0[:, 2, 2] + c4_r[:, 2, 2], 0.0) * 1.0e6 + D2_TIKHONOV_FLOOR
        var_ty_tot = var_t_mcs + np.maximum(c3_at_0[:, 3, 3] + c4_r[:, 3, 3], 0.0) * 1.0e6 + D2_TIKHONOV_FLOOR
        zk_chunk = np.sqrt(0.5 * ((du[:, 2] ** 2) / var_tx_tot + (du[:, 3] ** 2) / var_ty_tot))

        sl_fin = sl[fin_row]
        d2_ift[sl_fin] = np.maximum(d2_chunk, 0.0)
        z_kink[sl_fin] = np.maximum(zk_chunk, 0.0)
        used_exact_cov[sl_fin] = exact_ok[fin_row]

    s_q_4st = np.where(np.isfinite(qop_4), np.abs(qop_4) / np.maximum(sig_qop_4_eff, 1.0e-12), np.nan)

    # Station-0 vertex shower activity & NaN-safe longitudinal scintillator ratios
    nc0 = np.asarray(cols["n_clusters0"], dtype=np.int32)
    n_ift_excess = np.where(nc0 >= 0, np.maximum(0, nc0 - n_hits_st0.astype(np.int32)), np.nan).astype(np.float64)

    pmt_q_raw = get_pmt_array(cols, "pmt_q_raw", 16).astype(np.float64)
    pmt_q_fit = get_pmt_array(cols, "pmt_q_fit", 16).astype(np.float64)
    v1_mip_sc = 62.0 if is_data else 65.0
    v2_mip_sc = 90.0 if is_data else 95.0
    tim_mip_sc = 80.0 if is_data else 85.0
    ps_mip_sc = 18.0

    q_v1_mip = np.maximum(np.fmax(pmt_q_raw[:, PMT_V10], pmt_q_raw[:, PMT_V11]), 0.0) / v1_mip_sc
    q_v2_mip = np.maximum(_nanmean_pair(pmt_q_fit[:, PMT_V20], pmt_q_fit[:, PMT_V21]), 0.0) / v2_mip_sc
    ps0_e = np.asarray(cols["ps0_q_eff"], dtype=np.float64)
    ps1_e = np.asarray(cols["ps1_q_eff"], dtype=np.float64)
    q_ps_sum_mip = np.maximum(_nanmean_pair(ps0_e, ps1_e), 0.0) / ps_mip_sc

    n_sp_ann = np.asarray(cols["n_sp_st0_ann15_50"], dtype=np.float64)
    n_sp_ann = np.where(np.isfinite(n_sp_ann) & (n_sp_ann >= 0.0), n_sp_ann, 0.0)
    v12_avg = _nanmean_pair(q_v1_mip, q_v2_mip)
    s_vtx = np.log1p(n_sp_ann) + np.log1p(np.where(np.isfinite(v12_avg), np.maximum(v12_avg, 0.0), 0.0))
    r_v1_v2 = np.where(
        np.isfinite(q_v1_mip) & np.isfinite(q_v2_mip),
        np.log((q_v1_mip + 0.05) / (q_v2_mip + 0.05)),
        np.nan,
    )
    r_ps_v2 = np.where(
        np.isfinite(q_ps_sum_mip) & np.isfinite(q_v2_mip),
        np.log((q_ps_sum_mip + 0.05) / (q_v2_mip + 0.05)),
        np.nan,
    )

    # NaN-safe Stage 226 2D paddle-edge overlap-masked off-hemisphere Timing charge on 4ST
    xt4 = sanitize_extrap(cols["t4_x_trig"])
    yt4 = sanitize_extrap(cols["t4_y_trig"])
    anc = TIM_2D_DATA_ANCHOR if is_data else TIM_2D_MC_ANCHOR
    y_mid = anc["y_mid0_mm"] + anc["m_mid"] * np.where(np.isfinite(xt4), xt4, 0.0)
    half_excl = 0.5 * anc["overlap_mm"] + 5.0
    is_overlap = (~np.isfinite(yt4)) | (np.abs(yt4 - y_mid) < half_excl)
    tim_bot_q = np.maximum(_nanmean_pair(pmt_q_fit[:, PMT_TIM0], pmt_q_fit[:, PMT_TIM1]), 0.0) / tim_mip_sc
    tim_top_q = np.maximum(_nanmean_pair(pmt_q_fit[:, PMT_TIM2], pmt_q_fit[:, PMT_TIM3]), 0.0) / tim_mip_sc
    off_raw = np.where(yt4 >= y_mid, tim_bot_q, tim_top_q)
    tim_q_offhem_clean_4st = np.where(is_overlap, 0.0, np.where(np.isfinite(off_raw), off_raw, 0.0))

    return {
        "n_hits_st0": n_hits_st0,
        "n_planes_st0": n_planes_st0,
        "dchi2_ift": dchi2_ift,
        "D2_ift": d2_ift,
        "z_kink": z_kink,
        "Z_ift": z_ift,
        "S_q_4st": s_q_4st,
        "delta_p10_4st": delta_p10_4st,
        "N_ift_excess": n_ift_excess,
        "S_vtx": s_vtx,
        "R_v1_v2": r_v1_v2,
        "R_ps_v2": r_ps_v2,
        "tim_q_offhem_clean_4st": tim_q_offhem_clean_4st,
        "used_exact_cov": used_exact_cov,
    }


# ---------------------------------------------------------------------------
# 2. Exact NoRedQ Timing Selection & 7-Scheme Evaluator (A0, A1, B, C1..C4)
# ---------------------------------------------------------------------------

def eval_noredq_timing_selection(
    cols: Mapping[str, np.ndarray],
    *,
    use_4st: bool = True,
    is_data: bool = False,
    vn_mip_per_event: np.ndarray | float | None = None,
) -> dict[str, np.ndarray]:
    """
    Canonical NoRedQ, Zero-`VetoNu_width` timing selection synced 1:1 with
    Stage 224 `WP_Global_BDTDistilled` & `s231_fast_soa_builder.cxx`:
      - Continuous active-pulse floor: `q_mip >= 0.12` AND `q_raw >= 12.0 pC` (non-fatal status)
      - T0_quiet: 0 active VetoNu layers (both finite & non-fatal status)
      - T1_1hit : 1 active layer with strict clean timing status `(st & ~512) == 0`,
                  `4.0 < dt_comb_bs < 140.0 ns`, `rf_comb_dist_k6 > 2.5 ns`
      - T2_2hit : 2 active layers, BOTH individual layers `dt0 > 1.8 & dt1 > 1.8 ns`,
                  standard clean `(st & ~512) == 0` with `dt_comb_bs > 4.5 & < 140 & rf_k6 > 2.5 & q_max_mip < 1.6`,
                  OR late off-RF overflow salvage (`ovf`, `dt_comb_bs > 6.0 & < 140 & rf_k6 > 3.0 & q_min_mip < 1.6`).
    """
    pmt_q = get_pmt_array(cols, "pmt_q_raw", 16).astype(np.float64)
    pmt_st = get_pmt_array(cols, "pmt_status", 16).astype(np.int32)
    q0 = pmt_q[:, PMT_VN0]
    q1 = pmt_q[:, PMT_VN1]
    st0 = pmt_st[:, PMT_VN0]
    st1 = pmt_st[:, PMT_VN1]

    vn_mip = (95.0 if is_data else 100.0) if vn_mip_per_event is None else vn_mip_per_event
    q0_mip = q0 / vn_mip
    q1_mip = q1 / vn_mip
    nf0 = (st0 >= 0) & ((st0 & ~K_WAVE_KNOWN_MASK) == 0) & ((st0 & K_WAVE_CHARGE_FATAL_MASK) == 0)
    nf1 = (st1 >= 0) & ((st1 & ~K_WAVE_KNOWN_MASK) == 0) & ((st1 & K_WAVE_CHARGE_FATAL_MASK) == 0)
    clean0 = (st0 >= 0) & ((st0 & ~K_WAVE_BIT_TIMING_SHIFTED) == 0)
    clean1 = (st1 >= 0) & ((st1 & ~K_WAVE_BIT_TIMING_SHIFTED) == 0)
    ovf = ((st0 & K_WAVE_BIT_OVERFLOW) != 0) | ((st1 & K_WAVE_BIT_OVERFLOW) != 0)

    a0 = np.isfinite(q0) & (q0 >= 12.0) & np.isfinite(q0_mip) & (q0_mip >= 0.12) & nf0
    a1 = np.isfinite(q1) & (q1 >= 12.0) & np.isfinite(q1_mip) & (q1_mip >= 0.12) & nf1
    n_act = a0.astype(np.int8) + a1.astype(np.int8)

    q0_a = np.where(a0, q0_mip, np.nan)
    q1_a = np.where(a1, q1_mip, np.nan)
    q_max_mip = np.fmax(q0_a, q1_a)
    q_min_mip = np.fmin(q0_a, q1_a)

    sfx = "_4st" if use_4st else "_3st"
    dt0 = np.asarray(cols[f"dt0{sfx}"], dtype=np.float64)
    dt1 = np.asarray(cols[f"dt1{sfx}"], dtype=np.float64)
    dt_bs = np.asarray(cols[f"dt_comb_bs{sfx}"], dtype=np.float64)
    rf_k6 = np.asarray(cols[f"rf_comb_dist_k6{sfx}"], dtype=np.float64)
    down_ok = np.asarray(cols[f"down_guard_ok{sfx}"], dtype=np.uint8) != 0

    pass_t0 = (n_act == 0) & nf0 & nf1 & np.isfinite(q0) & np.isfinite(q1)
    clean_1h = (a0 & clean0) | (a1 & clean1)
    dt_1h_ok = (a0 & np.isfinite(dt0) & (dt0 > 1.8)) | (a1 & np.isfinite(dt1) & (dt1 > 1.8))
    pass_t1 = (
        (n_act == 1) & down_ok & nf0 & nf1 & np.isfinite(q0) & np.isfinite(q1) & clean_1h & dt_1h_ok
        & np.isfinite(dt_bs) & (dt_bs > 4.0) & (dt_bs < 140.0)
        & np.isfinite(rf_k6) & (rf_k6 > 2.5)
    )
    dt_2h_both_late = np.isfinite(dt0) & (dt0 > 1.8) & np.isfinite(dt1) & (dt1 > 1.8)
    pass_t2_std = (
        (n_act == 2) & down_ok & clean0 & clean1 & dt_2h_both_late
        & np.isfinite(dt_bs) & (dt_bs > 4.5) & (dt_bs < 140.0)
        & np.isfinite(rf_k6) & (rf_k6 > 2.5)
        & np.isfinite(q_max_mip) & (q_max_mip < 1.6)
    )
    pass_t2_ovf = (
        (n_act == 2) & down_ok & ovf & nf0 & nf1 & dt_2h_both_late
        & np.isfinite(dt_bs) & (dt_bs > 6.0) & (dt_bs < 140.0)
        & np.isfinite(rf_k6) & (rf_k6 > 3.0)
        & np.isfinite(q_min_mip) & (q_min_mip < 1.6)
    )
    pass_t2 = pass_t2_std | pass_t2_ovf
    return {
        "pass_all": pass_t0 | pass_t1 | pass_t2,
        "pass_t0_quiet": pass_t0,
        "pass_t1_1hit": pass_t1,
        "pass_t2_2hit": pass_t2,
        "n_act": n_act,
        "q_max_mip": q_max_mip,
        "q_min_mip": q_min_mip,
        "clean_both": clean0 & clean1,
        "nonfatal_both": nf0 & nf1,
    }


def _pass_down_scint_mip(cols: Mapping[str, np.ndarray]) -> np.ndarray:
    pmt_fit = get_pmt_array(cols, "pmt_q_fit", 16).astype(np.float64)
    v20 = pmt_fit[:, PMT_V20]
    v21 = pmt_fit[:, PMT_V21]
    tim_max = np.fmax(
        np.fmax(pmt_fit[:, PMT_TIM0], pmt_fit[:, PMT_TIM1]),
        np.fmax(pmt_fit[:, PMT_TIM2], pmt_fit[:, PMT_TIM3]),
    )
    ps0 = np.asarray(cols["ps0_q_eff"], dtype=np.float64)
    ps1 = np.asarray(cols["ps1_q_eff"], dtype=np.float64)
    return (
        np.isfinite(v20) & (v20 > 40.0)
        & np.isfinite(v21) & (v21 > 40.0)
        & np.isfinite(tim_max) & (tim_max > 20.0)
        & np.isfinite(ps0) & (ps0 > 2.5)
        & np.isfinite(ps1) & (ps1 > 2.5)
    )


def evaluate_all_schemes(
    cols: Mapping[str, np.ndarray],
    phys: Mapping[str, np.ndarray] | None = None,
    *,
    is_data: bool = False,
    bfield: VectorizedFaserBField | None = None,
    r_max_cut_mm: float = 100.0,
    d2_max: float = 20.0,
    zkink_max: float = 4.5,
    dp10_max: float = 0.40,
) -> dict[str, Any]:
    """Evaluate all 7 schemes (`A0, A1, B, C1, C2, C3, C4`) on the exact same Schema 23101 sample."""
    if phys is None:
        phys = compute_4st_track_consistency_observables(cols, is_data=is_data, bfield=bfield)

    n = int(len(cols["uid64"]))
    runs = np.asarray(cols["run"], dtype=np.int64)
    ca = np.asarray(cols["crossing_angle"], dtype=np.float64)
    dc64 = np.asarray(cols["dist_coll"], dtype=np.int64)
    flags = np.asarray(cols["flags_s231"], dtype=np.uint32)
    if is_data:
        dead_hv = ((flags & np.uint32(F231_DEAD_VN_HV)) != 0) | np.isin(runs, list(DEAD_VN_HV_RUNS))
        not_raw25 = (np.asarray(cols["stream_tag"], dtype=np.uint8) != np.uint8(3)) if "stream_tag" in cols else np.ones(n, dtype=bool)
        good_bcid = (
            not_raw25
            & (np.abs(dc64) < MAX_DIST_COLL_VALID)
            & ((flags & np.uint32(F231_BAD_BCID_3564)) == 0)
            & (~dead_hv)
            & (runs != EXCLUDED_RUN_8248)
        )
    else:
        # MC has no LHC BCID fill table (dist_coll = 999999 sentinel); mirror S231NoRedQBlindingGuard.h:358!
        good_bcid = (flags & np.uint32(F231_BAD_BCID_3564)) == 0
    scint_ok = _pass_down_scint_mip(cols)

    tim4 = eval_noredq_timing_selection(cols, use_4st=True, is_data=is_data)
    tim3 = eval_noredq_timing_selection(cols, use_4st=False, is_data=is_data)

    v4 = np.asarray(cols["t4_valid"], dtype=np.uint8) == 1
    p0_4 = np.asarray(cols["t4_p0"], dtype=np.float64)
    px0_4, py0_4, pz0_4 = np.asarray(cols["t4_px0"], dtype=np.float64), np.asarray(cols["t4_py0"], dtype=np.float64), np.asarray(cols["t4_pz0"], dtype=np.float64)
    q_4 = np.asarray(cols["t4_charge"], dtype=np.int8)
    x0_4, y0_4, z0_4 = sanitize_extrap(cols["t4_x0"]), sanitize_extrap(cols["t4_y0"]), sanitize_extrap(cols["t4_z0"])
    nl_4, nd_4, c2_4 = np.asarray(cols["t4_n_layers"], dtype=np.uint8), np.asarray(cols["t4_ndof"], dtype=np.float64), np.asarray(cols["t4_chi2"], dtype=np.float64)
    rmax_s123_4 = sanitize_extrap(cols["t4_r_max_s123"])
    xvn_4, yvn_4 = sanitize_extrap(cols["t4_x_vn"]), sanitize_extrap(cols["t4_y_vn"])
    xv1_4, yv1_4 = sanitize_extrap(cols["t4_x_v1"]), sanitize_extrap(cols["t4_y_v1"])
    rvn_4 = np.hypot(xvn_4, yvn_4)
    rift_4_true = np.hypot(x0_4, y0_4)
    rtgt_4 = np.hypot(W_TGT_V1 * xv1_4 + W_TGT_VN * xvn_4, W_TGT_V1 * yv1_4 + W_TGT_VN * yvn_4)
    theta_4 = 1000.0 * np.arctan2(np.hypot(px0_4, py0_4), np.maximum(np.abs(pz0_4), 1.0e-6))

    v3 = np.asarray(cols["t3_valid"], dtype=np.uint8) == 1
    p0_3 = np.asarray(cols["t3_p0"], dtype=np.float64)
    px0_3, py0_3, pz0_3 = np.asarray(cols["t3_px0"], dtype=np.float64), np.asarray(cols["t3_py0"], dtype=np.float64), np.asarray(cols["t3_pz0"], dtype=np.float64)
    q_3 = np.asarray(cols["t3_charge"], dtype=np.int8)
    nl_3, nd_3, c2_3 = np.asarray(cols["t3_n_layers"], dtype=np.uint8), np.asarray(cols["t3_ndof"], dtype=np.float64), np.asarray(cols["t3_chi2"], dtype=np.float64)
    rmax_s123_3 = sanitize_extrap(cols["t3_r_max_s123"])
    xvn_3, yvn_3 = sanitize_extrap(cols["t3_x_vn"]), sanitize_extrap(cols["t3_y_vn"])
    xv1_3, yv1_3 = sanitize_extrap(cols["t3_x_v1"]), sanitize_extrap(cols["t3_y_v1"])
    xv2_3, yv2_3 = sanitize_extrap(cols["t3_x_v2"]), sanitize_extrap(cols["t3_y_v2"])
    rvn_3 = np.hypot(xvn_3, yvn_3)
    rift_3 = np.hypot(xv2_3, yv2_3)
    rtgt_3 = np.hypot(W_TGT_V1 * xv1_3 + W_TGT_VN * xvn_3, W_TGT_V1 * yv1_3 + W_TGT_VN * yvn_3)
    theta_3 = 1000.0 * np.arctan2(np.hypot(px0_3, py0_3), np.maximum(np.abs(pz0_3), 1.0e-6))

    # CRITICAL FIX: On production MC `orig_valid` exists as all-zeros -> check `any(orig_valid == 1)`!
    has_orig = ("orig_valid" in cols) and bool(np.any(np.asarray(cols["orig_valid"], dtype=np.uint8) == 1))
    if has_orig:
        vo = np.asarray(cols["orig_valid"], dtype=np.uint8) == 1
        p0_o = np.asarray(cols["orig_p0"], dtype=np.float64)
        px0_o, py0_o, pz0_o = np.asarray(cols["orig_px0"], dtype=np.float64), np.asarray(cols["orig_py0"], dtype=np.float64), np.asarray(cols["orig_pz0"], dtype=np.float64)
        q_o = np.asarray(cols["orig_charge"], dtype=np.int8)
        nl_o, nd_o, c2_o = np.asarray(cols["orig_n_layers"], dtype=np.uint8), np.asarray(cols["orig_ndof"], dtype=np.float64), np.asarray(cols["orig_chi2"], dtype=np.float64)
        rmax_o = sanitize_extrap(cols["orig_r_max_s123"])
        xvn_o, yvn_o = sanitize_extrap(cols["orig_x_vn"]), sanitize_extrap(cols["orig_y_vn"])
        xv1_o, yv1_o = sanitize_extrap(cols["orig_x_v1"]), sanitize_extrap(cols["orig_y_v1"])
        xv2_o, yv2_o = sanitize_extrap(cols["orig_x_v2"]), sanitize_extrap(cols["orig_y_v2"])
        rvn_o = np.hypot(xvn_o, yvn_o)
        rift_o = np.hypot(xv2_o, yv2_o)
        rtgt_o = np.hypot(W_TGT_V1 * xv1_o + W_TGT_VN * xvn_o, W_TGT_V1 * yv1_o + W_TGT_VN * yvn_o)
        theta_o = 1000.0 * np.arctan2(np.hypot(px0_o, py0_o), np.maximum(np.abs(pz0_o), 1.0e-6))
    else:
        vo, p0_o, pz0_o, q_o, nl_o, nd_o, c2_o = v3, p0_3, pz0_3, q_3, nl_3, nd_3, c2_3
        rmax_o, xvn_o, yvn_o, xv1_o, yv1_o, rvn_o, rift_o, rtgt_o, theta_o = (
            rmax_s123_3, xvn_3, yvn_3, xv1_3, yv1_3, rvn_3, rift_3, rtgt_3, theta_3
        )

    q_ok_o = (
        vo & (np.abs(q_o) == 1) & np.isfinite(p0_o) & (p0_o > 0.0)
        & (nl_o >= 7) & np.isfinite(nd_o) & (nd_o >= 9.0)
        & np.isfinite(c2_o) & ((c2_o / np.maximum(nd_o, 1.0)) < 15.0)
    )
    q_ok_3 = (
        v3 & (np.abs(q_3) == 1) & np.isfinite(p0_3) & (p0_3 > 0.0)
        & (nl_3 >= 7) & np.isfinite(nd_3) & (nd_3 >= 9.0)
        & np.isfinite(c2_3) & ((c2_3 / np.maximum(nd_3, 1.0)) < 15.0)
    )
    q_ok_4_base = (
        v4 & (np.abs(q_4) == 1) & np.isfinite(p0_4) & (p0_4 > 0.0)
        & (nl_4 >= 7) & np.isfinite(nd_4) & (nd_4 >= 9.0)
        & np.isfinite(c2_4) & ((c2_4 / np.maximum(nd_4, 1.0)) < 15.0)
    )

    nc0 = np.asarray(cols["n_clusters0"], dtype=np.int32)
    nh0, np0 = phys["n_hits_st0"], phys["n_planes_st0"]
    z_ift, dchi2, d2, zk, dp10, sq_4 = phys["Z_ift"], phys["dchi2_ift"], phys["D2_ift"], phys["z_kink"], phys["delta_p10_4st"], phys["S_q_4st"]

    dchi2_thr_std = np.where(nc0 > 15, 3.0, 4.0)
    dchi2_thr_c3 = np.clip(4.5 - 0.04 * np.maximum(nc0, 0) + 0.35 * np.log(np.fmax(p0_4, 100.0) / 100.0), 2.5, 6.0)

    def _build_4st_clean(dchi2_thr: np.ndarray) -> np.ndarray:
        topo = (
            q_ok_4_base
            & (np0 >= 2) & (nh0 >= 4)
            & np.isfinite(z0_4) & (z0_4 < -1500.0)
            & (nl_4 >= 10) & (nd_4 >= 15.0)
            & ((~np.isfinite(dp10)) | (dp10 < dp10_max))
        )
        cons_when_3 = (
            np.isfinite(z_ift) & (np.abs(z_ift) < 3.5)
            & np.isfinite(dchi2) & (dchi2 < dchi2_thr)
            & ((~np.isfinite(d2)) | (d2 < d2_max))
            & ((~np.isfinite(zk)) | (zk < zkink_max))
        )
        cons_4only = (c2_4 / np.maximum(nd_4, 1.0)) < 10.0
        return topo & np.where(v3, cons_when_3, cons_4only)

    is_4st_clean = _build_4st_clean(dchi2_thr_std)
    is_4st_clean_c3 = _build_4st_clean(dchi2_thr_c3)

    def _acc_3st(pz: np.ndarray, rmax: np.ndarray, rift: np.ndarray, rvn: np.ndarray, th: np.ndarray, rift_cap: float) -> np.ndarray:
        return (
            np.isfinite(pz) & (pz > 100.0)
            & np.isfinite(rmax) & (rmax < r_max_cut_mm)
            & np.isfinite(rift) & (rift < rift_cap)
            & np.isfinite(rvn) & (rvn < 120.0)
            & np.isfinite(th) & (th < 25.0)
        )

    acc_4st = (
        np.isfinite(pz0_4) & (pz0_4 > 100.0)
        & np.isfinite(rmax_s123_4) & (rmax_s123_4 < r_max_cut_mm)
        & np.isfinite(rift_4_true) & (rift_4_true < 117.0)
        & np.isfinite(rvn_4) & (rvn_4 < 120.0)
        & np.isfinite(theta_4) & (theta_4 < 25.0)
    )

    p0_3_pb = p0_3 + PB_DEDX_GEV
    pz0_3_pb = pz0_3 + PB_DEDX_GEV * (pz0_3 / np.maximum(p0_3, 1.0e-6))
    acc_3st_fb = _acc_3st(pz0_3_pb, rmax_s123_3, rift_3, rvn_3, theta_3, rift_cap=117.0)

    pass_A0_novn = good_bcid & scint_ok & q_ok_o & _acc_3st(pz0_o, rmax_o, rift_o, rvn_o, theta_o, 95.0)
    pass_A1_novn = good_bcid & scint_ok & q_ok_3 & _acc_3st(pz0_3, rmax_s123_3, rift_3, rvn_3, theta_3, 95.0)
    pass_B_novn = good_bcid & scint_ok & is_4st_clean & acc_4st

    pass_A0 = pass_A0_novn & tim3["pass_all"]
    pass_A1 = pass_A1_novn & tim3["pass_all"]
    pass_B = pass_B_novn & tim4["pass_all"]

    # Scheme C2: Flagship Disjoint 2+1 (Cat-A + Cat-B1 + Cat-B2)
    cat_a = pass_B
    fb_cand = good_bcid & scint_ok & (~cat_a) & q_ok_3 & acc_3st_fb & tim3["pass_all"]
    pmt_q_raw = get_pmt_array(cols, "pmt_q_raw", 16).astype(np.float64)
    v10_q, v11_q = pmt_q_raw[:, PMT_V10], pmt_q_raw[:, PMT_V11]
    # Fail-closed V1 quietness & valid n_clusters0 >= 0 for Cat-B2 Pb sideband
    v1_quiet = np.isfinite(v10_q) & (v10_q < 40.0) & np.isfinite(v11_q) & (v11_q < 40.0)
    is_pb_sideband_topo = (nh0 <= 0) & (nc0 >= 0) & (nc0 < 6) & v1_quiet
    cat_b2 = fb_cand & is_pb_sideband_topo
    cat_b1 = fb_cand & (~cat_b2)

    # No-VetoNu routing masks for prompt-muon track quality/charge-flip evaluation (M8 on FLUKA)
    cat_a_novn = pass_B_novn
    fb_cand_novn = good_bcid & scint_ok & (~cat_a_novn) & q_ok_3 & acc_3st_fb
    cat_b2_novn = fb_cand_novn & is_pb_sideband_topo
    cat_b1_novn = fb_cand_novn & (~cat_b2_novn)
    q_h_novn = np.where(cat_a_novn, q_4, q_3).astype(np.int8)

    cat_a_c3_novn = good_bcid & scint_ok & is_4st_clean_c3 & acc_4st
    fb_cand_c3_novn = good_bcid & scint_ok & (~cat_a_c3_novn) & q_ok_3 & acc_3st_fb
    cat_b2_c3_novn = fb_cand_c3_novn & is_pb_sideband_topo
    cat_b1_c3_novn = fb_cand_c3_novn & (~cat_b2_c3_novn)
    q_c3_novn = np.where(cat_a_c3_novn, q_4, q_3).astype(np.int8)

    assert int(np.count_nonzero(cat_a & cat_b1)) == 0, "C2 Cat-A and Cat-B1 overlap!"
    assert int(np.count_nonzero(cat_a & cat_b2)) == 0, "C2 Cat-A and Cat-B2 overlap!"
    assert int(np.count_nonzero(cat_b1 & cat_b2)) == 0, "C2 Cat-B1 and Cat-B2 overlap!"

    c2_cat_id = np.full(n, -1, dtype=np.int8)
    c2_cat_id[cat_a] = 0
    c2_cat_id[cat_b1] = 1
    c2_cat_id[cat_b2] = 2

    pass_C1 = cat_a | cat_b1 | cat_b2
    pass_C2_sig = cat_a | cat_b1

    cat_a_c3 = good_bcid & scint_ok & is_4st_clean_c3 & acc_4st & tim4["pass_all"]
    fb_cand_c3 = good_bcid & scint_ok & (~cat_a_c3) & q_ok_3 & acc_3st_fb & tim3["pass_all"]
    cat_b2_c3 = fb_cand_c3 & is_pb_sideband_topo
    cat_b1_c3 = fb_cand_c3 & (~cat_b2_c3)

    def _pack_scheme(
        pass_mask: np.ndarray,
        use_4_mask: np.ndarray,
        p0_u: np.ndarray,
        pz0_u: np.ndarray,
        q_u: np.ndarray,
        xvn_u: np.ndarray,
        yvn_u: np.ndarray,
        xv1_u: np.ndarray,
        yv1_u: np.ndarray,
        rtgt_u: np.ndarray,
        sq_u: np.ndarray,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        ymu, qop_e, b30, b35, ie7 = compute_rapidity_and_bins(xvn_u, yvn_u, xv1_u, yv1_u, p0_u, q_u, runs, ca)
        qop_u = np.where((np.abs(q_u) == 1) & np.isfinite(p0_u) & (p0_u > 0.0), q_u / p0_u, np.nan)
        unres = pass_mask & (~(np.isfinite(sq_u) & (sq_u >= 2.0)))
        out: dict[str, Any] = {
            "pass": pass_mask,
            "use_4st": use_4_mask,
            "p0_gev": p0_u,
            "pz0_gev": pz0_u,
            "charge": q_u,
            "qop": qop_u,
            "sq": sq_u,
            "is_unresolved_sign": unres,
            "r_tgt_mm": rtgt_u,
            "y_mu": ymu,
            "reco_b30": b30,
            "reco_b35": b35,
            "reco_ie7": ie7,
        }
        if extra:
            out.update(extra)
        return out

    sq_o = np.where(vo & (p0_o > 0.0), (1.0 / np.maximum(p0_o, 1.0)) / np.maximum(gluckstern_sigma_qop_3st(p0_o), 1e-12), np.nan)
    sq_3 = np.where(v3 & (p0_3 > 0.0), (1.0 / np.maximum(p0_3, 1.0)) / np.maximum(gluckstern_sigma_qop_3st(p0_3), 1e-12), np.nan)
    sq_3_pb = np.where(v3 & (p0_3_pb > 0.0), (1.0 / np.maximum(p0_3_pb, 1.0)) / np.maximum(gluckstern_sigma_qop_3st(p0_3_pb), 1e-12), np.nan)

    p0_h, pz0_h = np.where(cat_a, p0_4, p0_3_pb), np.where(cat_a, pz0_4, pz0_3_pb)
    q_h = np.where(cat_a, q_4, q_3).astype(np.int8)
    xvn_h, yvn_h = np.where(cat_a, xvn_4, xvn_3), np.where(cat_a, yvn_4, yvn_3)
    xv1_h, yv1_h = np.where(cat_a, xv1_4, xv1_3), np.where(cat_a, yv1_4, yv1_3)
    rtgt_h, sq_h = np.where(cat_a, rtgt_4, rtgt_3), np.where(cat_a, sq_4, sq_3_pb)

    p0_c3, pz0_c3 = np.where(cat_a_c3, p0_4, p0_3_pb), np.where(cat_a_c3, pz0_4, pz0_3_pb)
    q_c3 = np.where(cat_a_c3, q_4, q_3).astype(np.int8)
    xvn_c3, yvn_c3 = np.where(cat_a_c3, xvn_4, xvn_3), np.where(cat_a_c3, yvn_4, yvn_3)
    xv1_c3, yv1_c3 = np.where(cat_a_c3, xv1_4, xv1_3), np.where(cat_a_c3, yv1_4, yv1_3)
    rtgt_c3, sq_c3 = np.where(cat_a_c3, rtgt_4, rtgt_3), np.where(cat_a_c3, sq_4, sq_3_pb)

    era_ab = np.where(np.asarray(cols["era_id"], dtype=np.uint8) <= 2, 0, 1).astype(np.int8)
    c4_m_eff_layout = 2 * (35 + 30 + 10)  # 150 active bins <= 600
    assert c4_m_eff_layout <= 600

    schemes = {
        "A0": _pack_scheme(pass_A0, np.zeros(n, dtype=bool), p0_o, pz0_o, q_o, xvn_o, yvn_o, xv1_o, yv1_o, rtgt_o, sq_o, {"m_eff_bins": 30, "used_orig_block": has_orig, "pass_novn": pass_A0_novn, "charge_novn": q_o}),
        "A1": _pack_scheme(pass_A1, np.zeros(n, dtype=bool), p0_3, pz0_3, q_3, xvn_3, yvn_3, xv1_3, yv1_3, rtgt_3, sq_3, {"m_eff_bins": 30, "pass_novn": pass_A1_novn, "charge_novn": q_3}),
        "B": _pack_scheme(pass_B, pass_B, p0_4, pz0_4, q_4, xvn_4, yvn_4, xv1_4, yv1_4, rtgt_4, sq_4, {"m_eff_bins": 35, "pass_novn": pass_B_novn, "charge_novn": q_4}),
        "C1": _pack_scheme(pass_C1, cat_a, p0_h, pz0_h, q_h, xvn_h, yvn_h, xv1_h, yv1_h, rtgt_h, sq_h, {"m_eff_bins": 35, "pass_novn": cat_a_novn | cat_b1_novn | cat_b2_novn, "charge_novn": q_h_novn}),
        "C2": _pack_scheme(
            pass_C2_sig, cat_a, p0_h, pz0_h, q_h, xvn_h, yvn_h, xv1_h, yv1_h, rtgt_h, sq_h,
            {"cat_id": c2_cat_id, "cat_a": cat_a, "cat_b1": cat_b1, "cat_b2": cat_b2, "m_eff_bins": 75, "pass_novn": cat_a_novn | cat_b1_novn, "charge_novn": q_h_novn},
        ),
        "C3": _pack_scheme(
            cat_a_c3 | cat_b1_c3, cat_a_c3, p0_c3, pz0_c3, q_c3, xvn_c3, yvn_c3, xv1_c3, yv1_c3, rtgt_c3, sq_c3,
            {"cat_a": cat_a_c3, "cat_b1": cat_b1_c3, "cat_b2": cat_b2_c3, "m_eff_bins": 75, "pass_novn": cat_a_c3_novn | cat_b1_c3_novn, "charge_novn": q_c3_novn},
        ),
        "C4": _pack_scheme(
            pass_C2_sig, cat_a, p0_h, pz0_h, q_h, xvn_h, yvn_h, xv1_h, yv1_h, rtgt_h, sq_h,
            {"cat_id": c2_cat_id, "era_ab": era_ab, "cat_a": cat_a, "cat_b1": cat_b1, "cat_b2": cat_b2, "m_eff_bins": c4_m_eff_layout, "pass_novn": cat_a_novn | cat_b1_novn, "charge_novn": q_h_novn},
        ),
    }

    return {
        "schemes": schemes,
        "phys": phys,
        "tim4": tim4,
        "tim3": tim3,
        "q_ok_3": q_ok_3,
        "q_ok_o": q_ok_o,
        "scint_ok": scint_ok,
        "acc_3st_fb": acc_3st_fb,
        "is_4st_clean": is_4st_clean,
        "acc_4st": acc_4st,
        "c2_cat_id": c2_cat_id,
    }


# ---------------------------------------------------------------------------
# 3. Exact Unfiltered Denominator Aggregator & 5x4 Transition Matrix (Gate C2)
# ---------------------------------------------------------------------------

def _aggregate_weighted_genie_truth_denoms(
    genie_cols: Mapping[str, np.ndarray],
    truth_denoms: Mapping[str, Any],
    m_up: np.ndarray,
    m_dn: np.ndarray,
    has_down: bool,
) -> dict[str, float]:
    """
    Aggregate exact weighted unfiltered GENIE denominators from `s231_truth_denoms.json`
    (`by_dataset_run`, reading `bin30`, `bin35`, `n_fid_cc_numu`, `n_nf_radw`, `n_nf_pbmag`, `n_nu_ot`)
    scaled by the exact per-`(sample_kind, dataset_id, run)` `sample_weight` with strict disjoint
    ownership between upstream `{1=Nom, 2=HS100}` (`FidSig/FidW/B_nf_RadW`, `vz <= -1920 mm`)
    and downstream `{3=Down}` (`B_nf_PbMag`, `vz > -1920 mm`, falling back to `{1,2}` if absent)!
    Fails closed if nominal upstream GENIE rows exist but `FidSig <= 0` (incl. missing/empty JSON).
    """
    nom_union = m_up | m_dn
    ds_arr = np.asarray(genie_cols["dataset_id"][nom_union], dtype=np.uint16)
    rn_arr = np.asarray(genie_cols["run"][nom_union], dtype=np.uint32)
    sk_arr = np.asarray(genie_cols["sample_kind"][nom_union], dtype=np.uint8)
    w_arr = np.asarray(genie_cols["sample_weight"][nom_union], dtype=np.float64)
    w_arr = np.where(np.isfinite(w_arr) & (w_arr >= 0.0), w_arr, 0.0)
    n_up_rows = int(np.count_nonzero(m_up & (np.asarray(genie_cols["sample_weight"], dtype=np.float64) > 0.0)))

    # Measure upstream/downstream split fractions for B_nu_ot when dedicated GENIE_Down (sk=3) is present
    gcls_all = np.asarray(genie_cols["genie_class_2comp"], dtype=np.uint8)
    vz_all = np.asarray(genie_cols["truth_vz_mm"], dtype=np.float64)
    w_all = np.asarray(genie_cols["sample_weight"], dtype=np.float64)
    w_all = np.where(np.isfinite(w_all) & (w_all >= 0.0), w_all, 0.0)
    if has_down:
        m_ot_up_tot = m_up & (gcls_all == 4)
        w_ot_up_tot = float(np.sum(w_all[m_ot_up_tot]))
        frac_ot_up = (
            float(np.sum(w_all[m_ot_up_tot & (vz_all <= TRUTH_Z_RADW_SPLIT_MM)])) / w_ot_up_tot
            if w_ot_up_tot > 0.0 else 1.0
        )
        m_ot_dn_tot = m_dn & (gcls_all == 4)
        w_ot_dn_tot = float(np.sum(w_all[m_ot_dn_tot]))
        frac_ot_dn = (
            float(np.sum(w_all[m_ot_dn_tot & (vz_all > TRUTH_Z_RADW_SPLIT_MM)])) / w_ot_dn_tot
            if w_ot_dn_tot > 0.0 else 1.0
        )
    else:
        frac_ot_up, frac_ot_dn = 1.0, 0.0

    # Compute mean sample_weight per (sample_kind, dataset_id, run) AND (dataset_id, run)
    w_by_sk_ds_run: dict[tuple[int, int, int], float] = {}
    w_by_ds_run_up: dict[tuple[int, int], float] = {}
    if ds_arr.size > 0:
        keys3 = (
            sk_arr.astype(np.uint64) * np.uint64(1 << 48)
            + ds_arr.astype(np.uint64) * np.uint64(1 << 32)
            + rn_arr.astype(np.uint64)
        )
        uniq3, inv3 = np.unique(keys3, return_inverse=True)
        for ui, uk in enumerate(uniq3.tolist()):
            sk_k = int((uk >> 48) & 0xFF)
            ds_k = int((uk >> 32) & 0xFFFF)
            rn_k = int(uk & 0xFFFFFFFF)
            w_by_sk_ds_run[(sk_k, ds_k, rn_k)] = float(np.mean(w_arr[inv3 == ui]))

        is_up_sub = np.isin(sk_arr, list(FID_GENIE_KINDS))
        if np.any(is_up_sub):
            keys2 = ds_arr[is_up_sub].astype(np.uint64) * np.uint64(1 << 32) + rn_arr[is_up_sub].astype(np.uint64)
            w_sub = w_arr[is_up_sub]
            uniq2, inv2 = np.unique(keys2, return_inverse=True)
            for ui, uk in enumerate(uniq2.tolist()):
                ds_k = int((uk >> 32) & 0xFFFF)
                rn_k = int(uk & 0xFFFFFFFF)
                w_by_ds_run_up[(ds_k, rn_k)] = float(np.mean(w_sub[inv2 == ui]))

    out = {
        "FidSig": 0.0,
        "FidW_lt1TeV": 0.0,
        "FidW_ge1TeV": 0.0,
        "B_nf_RadW": 0.0,
        "B_nf_PbMag": 0.0,
        "B_nu_ot": 0.0,
    }

    matched_any = False
    by_dr = truth_denoms.get("by_dataset_run")
    if isinstance(by_dr, Mapping) and len(by_dr) > 0:
        for k_dr, rec in by_dr.items():
            if not isinstance(rec, Mapping):
                continue
            sk_rec = rec.get("sample_kind")
            ds_rec = rec.get("dataset_id")
            rn_rec = rec.get("run")
            parts = str(k_dr).split(":")
            if sk_rec is None and len(parts) == 3:
                try:
                    sk_rec = int(parts[0])
                except ValueError:
                    sk_rec = None
            if ds_rec is None and len(parts) in (2, 3):
                try:
                    ds_rec = int(parts[-2])
                except ValueError:
                    ds_rec = None
            if rn_rec is None and len(parts) in (2, 3):
                try:
                    rn_rec = int(parts[-1])
                except ValueError:
                    rn_rec = None
            if ds_rec is None or rn_rec is None:
                continue
            ds_i, rn_i = int(ds_rec), int(rn_rec)
            if sk_rec is not None:
                sk_i = int(sk_rec)
                if sk_i not in NOMINAL_GENIE_KINDS:
                    continue  # Ignore AltG4/FluxChk/non-GENIE sample_kind entries
                w_scale = w_by_sk_ds_run.get((sk_i, ds_i, rn_i))
                if w_scale is None and sk_i in FID_GENIE_KINDS:
                    w_scale = w_by_ds_run_up.get((ds_i, rn_i))
                is_up_rec = sk_i in FID_GENIE_KINDS
                is_dn_rec = (sk_i == DOWN_GENIE_KIND) if has_down else is_up_rec
            else:
                w_scale = w_by_ds_run_up.get((ds_i, rn_i))
                is_up_rec = True
                is_dn_rec = not has_down
            if w_scale is None or w_scale <= 0.0:
                continue  # Ignore unmatched or zero-weighted (e.g. partial hs100 / 200078-79) DSIDs
            matched_any = True

            # Upstream `{1, 2}` owns FidSig, FidW_lt1TeV, FidW_ge1TeV, and B_nf_RadW strictly!
            if is_up_rec:
                b30 = np.asarray(rec.get("bin30", []), dtype=np.float64)
                b35 = np.asarray(rec.get("bin35", []), dtype=np.float64)
                n_fid = float(rec.get("n_fid_cc_numu", 0.0))
                if b35.size == 35 and float(np.sum(b35)) > 0.0:
                    b35_2d = b35.reshape(5, 7)
                    lt1 = float(np.sum(b35_2d[:, [0, 1, 2, 5, 6]]))
                    ge1 = float(np.sum(b35_2d[:, [3, 4]]))
                    tot_b = lt1 + ge1
                    fid_eff = max(n_fid, tot_b)
                    out["FidSig"] += w_scale * fid_eff
                    out["FidW_lt1TeV"] += w_scale * fid_eff * (lt1 / max(tot_b, 1.0e-12))
                    out["FidW_ge1TeV"] += w_scale * fid_eff * (ge1 / max(tot_b, 1.0e-12))
                elif b30.size == 30 and float(np.sum(b30)) > 0.0:
                    b30_2d = b30.reshape(5, 6)
                    lt1 = float(np.sum(b30_2d[:, [0, 1, 2, 4, 5]]))
                    ge1 = float(np.sum(b30_2d[:, 3]))
                    tot_b = lt1 + ge1
                    fid_eff = max(n_fid, tot_b)
                    out["FidSig"] += w_scale * fid_eff
                    out["FidW_lt1TeV"] += w_scale * fid_eff * (lt1 / max(tot_b, 1.0e-12))
                    out["FidW_ge1TeV"] += w_scale * fid_eff * (ge1 / max(tot_b, 1.0e-12))
                elif n_fid > 0.0:
                    out["FidSig"] += w_scale * n_fid

                out["B_nf_RadW"] += w_scale * float(rec.get("n_nf_radw", 0.0))
                out["B_nu_ot"] += w_scale * float(rec.get("n_nu_ot", 0.0)) * frac_ot_up

            # Downstream `{3}` (or `{1,2}` fallback if sk=3 absent) owns B_nf_PbMag strictly!
            if is_dn_rec:
                out["B_nf_PbMag"] += w_scale * float(rec.get("n_nf_pbmag", 0.0))
                if has_down:
                    out["B_nu_ot"] += w_scale * float(rec.get("n_nu_ot", 0.0)) * frac_ot_dn
    elif isinstance(truth_denoms.get("genie_class_counts"), Mapping):
        gc = truth_denoms["genie_class_counts"]
        for k in ("FidSig", "B_nf_RadW", "B_nf_PbMag", "B_nu_ot"):
            out[k] = float(gc.get(k, 0.0))

    # Fail closed ALWAYS (outside `if by_dr`) if upstream nominal GENIE rows exist but FidSig <= 0!
    if n_up_rows > 0 and out["FidSig"] <= 0.0:
        raise RuntimeError(
            f"GATE C2 FAILURE: s231_truth_denoms.json yielded FidSig == 0 for {n_up_rows} nominal upstream GENIE rows "
            f"(has_by_dataset_run={isinstance(by_dr, Mapping) and len(by_dr) > 0}, matched_any={matched_any})!"
        )

    return out


def compute_unbiased_5x4_transition_matrices(
    samples: Mapping[str, Mapping[str, np.ndarray]],
    evals: Mapping[str, Mapping[str, Any]],
    truth_denoms: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Compute exact unbiased 5x4 Joint Tracking-Topology Transition Matrix T_{3<->4}^{(c)}
    across all 8 truth classes, asserting `sum(T) == 1.000000 +/- 1e-12` and
    `Both + 4ST_only + 3ST_only + Neither == 1.000000 +/- 1e-12`.
    """
    results: dict[str, Any] = {}
    tsv_rows: list[dict[str, Any]] = []

    def _compute_one(
        cname: str,
        cols: Mapping[str, np.ndarray],
        ev: Mapping[str, Any],
        mask: np.ndarray,
        q_true_opt: np.ndarray | None,
        extra_pregate_denom: float = 0.0,
    ) -> None:
        idx = np.flatnonzero(mask)
        w = np.asarray(cols["sample_weight"][idx], dtype=np.float64)
        w = np.where(np.isfinite(w) & (w >= 0.0), w, 0.0)
        pos_w = w > 0.0
        idx = idx[pos_w]
        w = w[pos_w]
        n_obs = int(idx.size)
        w_obs = float(np.sum(w))
        w_extra = max(float(extra_pregate_denom), 0.0)
        w_denom = w_obs + w_extra
        if w_denom <= 0.0:
            results[cname] = {"n_obs": 0, "w_denom": 0.0, "empty": True}
            return

        v3 = np.asarray(cols["t3_valid"][idx], dtype=np.uint8) == 1
        q3 = np.asarray(cols["t3_charge"][idx], dtype=np.int8)
        q_ok_3 = ev["q_ok_3"][idx]
        acc_3 = ev["acc_3st_fb"][idx]
        p3_pass = q_ok_3 & acc_3

        row_id = np.full(n_obs, 4, dtype=np.int8)
        row_id[v3 & (~q_ok_3)] = 3
        row_id[q_ok_3 & (~acc_3)] = 2
        if q_true_opt is not None:
            qt = q_true_opt[idx]
            wrong_q = p3_pass & (np.abs(qt) == 1) & (q3 != qt)
            row_id[p3_pass & (~wrong_q)] = 0
            row_id[wrong_q] = 1
        else:
            row_id[p3_pass] = 0

        v4 = np.asarray(cols["t4_valid"][idx], dtype=np.uint8) == 1
        nh0 = ev["phys"]["n_hits_st0"][idx]
        c4_pass = ev["is_4st_clean"][idx] & ev["acc_4st"][idx]
        col_id = np.full(n_obs, 3, dtype=np.int8)
        col_id[v4 & (nh0 <= 0)] = 2
        col_id[v4 & (nh0 >= 1) & (~c4_pass)] = 1
        col_id[c4_pass] = 0

        mat_w = np.zeros((5, 4), dtype=np.float64)
        np.add.at(mat_w, (row_id, col_id), w)
        mat_w[4, 3] += w_extra
        mat_p = mat_w / w_denom

        total_prob = float(np.sum(mat_p))
        if abs(total_prob - 1.0) > 1.0e-12:
            raise RuntimeError(f"GATE C2 FAILURE in `{cname}`: sum(T_{{3<->4}}) = {total_prob:.15f} != 1.0")

        p_both = float(np.sum(mat_p[0:2, 0]))
        p_4only = float(np.sum(mat_p[2:5, 0]))
        p_3only = float(np.sum(mat_p[0:2, 1:4]))
        p_neither = float(np.sum(mat_p[2:5, 1:4]))
        part_sum = p_both + p_4only + p_3only + p_neither
        if abs(part_sum - 1.0) > 1.0e-12:
            raise RuntimeError(f"GATE C2 PARTITION FAILURE in `{cname}`: sum = {part_sum:.15f} != 1.0")

        results[cname] = {
            "n_obs": n_obs, "w_obs": w_obs, "w_extra_pregate": w_extra, "w_denom": w_denom,
            "sum_check": total_prob,
            "row_sums": np.sum(mat_p, axis=1).tolist(),
            "col_sums": np.sum(mat_p, axis=0).tolist(),
            "matrix_prob_5x4": mat_p.tolist(),
            "frac_both": p_both,
            "frac_4st_only_recovery": p_4only,
            "frac_3st_only_shower_rescue": p_3only,
            "frac_neither": p_neither,
            "partition_sum_check": part_sum,
        }
        for ri, rname in enumerate(T3_ROW_STATES):
            for ci, cname_col in enumerate(T4_COL_STATES):
                tsv_rows.append(
                    {"truth_class": cname, "row_3st": rname, "col_4st": cname_col, "weight_sum": mat_w[ri, ci], "prob": mat_p[ri, ci]}
                )

    if "genie" in samples and int(samples["genie"]["uid64"].size) > 0:
        g = samples["genie"]
        eg = evals["genie"]
        sk_g = np.asarray(g["sample_kind"], dtype=np.uint8)
        # Disjoint upstream {1=Nom, 2=HS100} vs downstream {3=Down}; exclude {4=AltG4, 5=FluxChk}!
        has_down = bool(np.any(sk_g == DOWN_GENIE_KIND))
        m_up = np.isin(sk_g, list(FID_GENIE_KINDS))
        m_dn = (sk_g == DOWN_GENIE_KIND) if has_down else m_up
        gcls = np.asarray(g["genie_class_2comp"], dtype=np.uint8)
        e_nu = np.asarray(g["truth_E_nu_gev"], dtype=np.float64)
        vz_g = np.asarray(g["truth_vz_mm"], dtype=np.float64)
        nu_pdg = np.asarray(g["truth_nu_pdg"], dtype=np.int32)
        q_t = np.where(nu_pdg == 14, -1, np.where(nu_pdg == -14, 1, 0)).astype(np.int8)
        w_g = np.asarray(g["sample_weight"], dtype=np.float64)
        w_g = np.where(np.isfinite(w_g) & (w_g >= 0.0), w_g, 0.0)

        w_den = _aggregate_weighted_genie_truth_denoms(g, truth_denoms, m_up, m_dn, has_down)

        m_fid = m_up & (w_g > 0.0) & (gcls == 1)
        m_lt1 = m_fid & np.isfinite(e_nu) & (e_nu < 1000.0)
        m_ge1 = m_fid & np.isfinite(e_nu) & (e_nu >= 1000.0)
        m_bs = m_fid & (eg["tim4"]["n_act"] >= 1)
        m_radw = m_up & (w_g > 0.0) & (gcls == 2) & (vz_g <= TRUTH_Z_RADW_SPLIT_MM)
        m_pb = m_dn & (w_g > 0.0) & (gcls == 3) & (vz_g > TRUTH_Z_RADW_SPLIT_MM)
        m_ot = ((m_up & (vz_g <= TRUTH_Z_RADW_SPLIT_MM)) | (m_dn & (vz_g > TRUTH_Z_RADW_SPLIT_MM))) & (w_g > 0.0) & (gcls == 4)

        extra_lt1 = max(0.0, w_den["FidW_lt1TeV"] - float(np.sum(w_g[m_lt1])))
        extra_ge1 = max(0.0, w_den["FidW_ge1TeV"] - float(np.sum(w_g[m_ge1])))
        extra_rad = max(0.0, w_den["B_nf_RadW"] - float(np.sum(w_g[m_radw])))
        extra_pb = max(0.0, w_den["B_nf_PbMag"] - float(np.sum(w_g[m_pb])))
        extra_ot = max(0.0, w_den["B_nu_ot"] - float(np.sum(w_g[m_ot])))

        _compute_one("FidW_lt1TeV", g, eg, m_lt1, q_t, extra_lt1)
        _compute_one("FidW_ge1TeV", g, eg, m_ge1, q_t, extra_ge1)
        _compute_one("FidW_Backscatter", g, eg, m_bs, q_t, 0.0)
        _compute_one("B_nu_nf_RadW", g, eg, m_radw, q_t, extra_rad)
        _compute_one("B_nu_nf_PbMag", g, eg, m_pb, q_t, extra_pb)
        _compute_one("B_nu_ot", g, eg, m_ot, q_t, extra_ot)

    if "fluka" in samples and int(samples["fluka"]["uid64"].size) > 0:
        f = samples["fluka"]
        t_pdg_f = np.asarray(f["truth_pdg"], dtype=np.int32)
        q_t_f = np.where(t_pdg_f == 13, -1, np.where(t_pdg_f == -13, 1, 0)).astype(np.int8)
        _compute_one("FLUKA_mu", f, evals["fluka"], np.ones(int(f["uid64"].size), dtype=bool), q_t_f if np.any(q_t_f != 0) else None, 0.0)

    if "nh" in samples and int(samples["nh"]["uid64"].size) > 0:
        nh = samples["nh"]
        _compute_one("B_nh", nh, evals["nh"], np.ones(int(nh["uid64"].size), dtype=bool), None, 0.0)

    return results, tsv_rows


# ---------------------------------------------------------------------------
# 4. All 8 Standardized Metrics (M1..M8) & Unblinded 2022-2024 7-State Migration
# ---------------------------------------------------------------------------

def _weighted_mean(mask_bool: np.ndarray, weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=np.float64)
    w_tot = float(np.sum(w))
    return float(np.sum(w * mask_bool.astype(np.float64)) / w_tot) if w_tot > 0.0 else float("nan")


def _weighted_rate_and_ci(mask_bool: np.ndarray, weights: np.ndarray) -> tuple[float, float, float]:
    """Weighted rate + continuous Kish-N_eff Clopper-Pearson 68% CI (guarantees lo <= rate <= hi)."""
    w = np.asarray(weights, dtype=np.float64)
    pos = np.isfinite(w) & (w > 0.0)
    if not np.any(pos):
        return float("nan"), float("nan"), float("nan")
    wp = w[pos]
    sw = float(np.sum(wp))
    sw2 = float(np.sum(wp * wp))
    if sw <= 0.0 or sw2 <= 0.0:
        return float("nan"), float("nan"), float("nan")
    rate = float(np.sum(wp * mask_bool[pos].astype(np.float64)) / sw)
    n_eff = (sw * sw) / sw2
    return weighted_clopper_pearson_ci(rate, n_eff)


def compute_8_metrics_across_schemes(
    samples: Mapping[str, Mapping[str, np.ndarray]],
    evals: Mapping[str, Mapping[str, Any]],
    truth_denoms: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute weighted M1..M8 across all 7 schemes (A0..C4) on nominal GENIE + FLUKA truth."""
    summary: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []

    has_g = "genie" in samples and int(samples["genie"]["uid64"].size) > 0
    has_f = "fluka" in samples and int(samples["fluka"]["uid64"].size) > 0

    w_den: dict[str, float] = {}
    m_up_g = np.zeros(0, dtype=bool)
    m_dn_g = np.zeros(0, dtype=bool)
    has_down_g = False
    if has_g:
        g_tmp = samples["genie"]
        sk_tmp = np.asarray(g_tmp["sample_kind"], dtype=np.uint8)
        has_down_g = bool(np.any(sk_tmp == DOWN_GENIE_KIND))
        m_up_g = np.isin(sk_tmp, list(FID_GENIE_KINDS))
        m_dn_g = (sk_tmp == DOWN_GENIE_KIND) if has_down_g else m_up_g
        w_den = _aggregate_weighted_genie_truth_denoms(g_tmp, truth_denoms, m_up_g, m_dn_g, has_down_g)

    for sname in SCHEME_NAMES:
        s_rec: dict[str, Any] = {"scheme": sname}
        if has_g:
            g = samples["genie"]
            eg = evals["genie"]
            sc = eg["schemes"][sname]
            gcls = np.asarray(g["genie_class_2comp"], dtype=np.uint8)
            e_nu = np.asarray(g["truth_E_nu_gev"], dtype=np.float64)
            p_lep = np.asarray(g["truth_p_lep_gev"], dtype=np.float64)
            r_true = np.asarray(g["truth_vr_mm"], dtype=np.float64)
            nu_pdg = np.asarray(g["truth_nu_pdg"], dtype=np.int32)
            q_true = np.where(nu_pdg == 14, -1, np.where(nu_pdg == -14, 1, 0)).astype(np.int8)
            w_g = np.asarray(g["sample_weight"], dtype=np.float64)
            w_g = np.where(np.isfinite(w_g) & (w_g >= 0.0), w_g, 0.0)

            m_fid = m_up_g & (w_g > 0.0) & (gcls == 1) & (np.abs(q_true) == 1) & np.isfinite(p_lep) & (p_lep > 0.0)
            w_fid_obs = float(np.sum(w_g[m_fid]))
            w_fid_unfilt = max(float(w_den.get("FidSig", w_fid_obs)), w_fid_obs)

            p_mask = sc["pass"]
            m_sel_fid = m_fid & p_mask
            w_sel_fid = float(np.sum(w_g[m_sel_fid]))
            m1_eff_all = w_sel_fid / max(w_fid_unfilt, 1.0e-12)

            m_ge1 = m_fid & np.isfinite(e_nu) & (e_nu >= 1000.0)
            m_sel_ge1 = m_ge1 & p_mask
            n_ge1_sel = int(np.count_nonzero(m_sel_ge1))
            if n_ge1_sel > 0:
                w_ge1 = w_g[m_sel_ge1]
                qop_t = q_true[m_sel_ge1] / p_lep[m_sel_ge1]
                dqop_rel = p_lep[m_sel_ge1] * (sc["qop"][m_sel_ge1] - qop_t)
                m2_sig_ge1 = iqr68(dqop_rel, weights=w_ge1)
                rel_p_err = np.abs(sc["p0_gev"][m_sel_ge1] / p_lep[m_sel_ge1] - 1.0)
                fin_pe = np.isfinite(rel_p_err)
                if np.any(fin_pe):
                    m3_tail50 = _weighted_mean(rel_p_err[fin_pe] > 0.50, w_ge1[fin_pe])
                    m3_tail100 = _weighted_mean(rel_p_err[fin_pe] > 1.00, w_ge1[fin_pe])
                    m3_q95 = float(weighted_quantile(rel_p_err[fin_pe], w_ge1[fin_pe], [0.95])[0])
                else:
                    m3_tail50 = m3_tail100 = m3_q95 = float("nan")
                m4_pmis_ge1, m4_lo, m4_hi = _weighted_rate_and_ci(sc["charge"][m_sel_ge1] != q_true[m_sel_ge1], w_ge1)
                unres_ge1 = _weighted_mean(sc["is_unresolved_sign"][m_sel_ge1], w_ge1)
            else:
                m2_sig_ge1 = m3_tail50 = m3_tail100 = m3_q95 = m4_pmis_ge1 = m4_lo = m4_hi = unres_ge1 = float("nan")

            m_bs = m_fid & (eg["tim4"]["n_act"] >= 1)
            w_bs = float(np.sum(w_g[m_bs]))
            m5_bs_acc = float(np.sum(w_g[m_bs & p_mask]) / w_bs) if w_bs > 0.0 else float("nan")

            m_pb = m_dn_g & (w_g > 0.0) & (gcls == 3) & (np.asarray(g["truth_vz_mm"], dtype=np.float64) > TRUTH_Z_RADW_SPLIT_MM)
            w_pb = float(np.sum(w_g[m_pb]))
            m6_pb_veto = float(1.0 - np.sum(w_g[m_pb & p_mask]) / w_pb) if w_pb > 0.0 else float("nan")
            cat_b2_pb_cap = float(np.sum(w_g[m_pb & sc["cat_b2"]]) / w_pb) if ("cat_b2" in sc and w_pb > 0.0) else float("nan")

            m7_rtgt_iqr = iqr68(sc["r_tgt_mm"][m_sel_fid] - r_true[m_sel_fid], weights=w_g[m_sel_fid]) if int(np.count_nonzero(m_sel_fid)) >= 10 else float("nan")

            e_breakdown: dict[str, Any] = {}
            for ename, elo, ehi in ENERGY_SLICES:
                me = m_fid & np.isfinite(e_nu) & (e_nu >= elo) & (e_nu < ehi)
                ms = me & p_mask
                ns, nd = int(np.count_nonzero(ms)), int(np.count_nonzero(me))
                we_den, we_sel = float(np.sum(w_g[me])), float(np.sum(w_g[ms]))
                if ns > 0:
                    w_ms = w_g[ms]
                    dq = p_lep[ms] * (sc["qop"][ms] - q_true[ms] / p_lep[ms])
                    sig_e = iqr68(dq, weights=w_ms)
                    pm_e, pm_lo, pm_hi = _weighted_rate_and_ci(sc["charge"][ms] != q_true[ms], w_ms)
                    p_med = float(weighted_quantile(p_lep[ms], w_ms, [0.5])[0])
                    gl_ref = float(gluckstern_rel_4st(p_med) if sname in ("B", "C1", "C2", "C3", "C4") else gluckstern_rel_3st(p_med))
                else:
                    sig_e = pm_e = pm_lo = pm_hi = gl_ref = float("nan")
                e_breakdown[ename] = {
                    "n_denom": nd, "n_pass": ns,
                    "eff_cond": float(we_sel / we_den) if we_den > 0.0 else float("nan"),
                    "sigma_qop_iqr68": sig_e, "gluckstern_ref": gl_ref,
                    "p_misid": pm_e, "p_misid_lo68": pm_lo, "p_misid_hi68": pm_hi,
                }

            s_rec.update(
                {
                    "m_eff_bins": int(sc.get("m_eff_bins", 35)),
                    "M1_reco_eff_unbiased": m1_eff_all,
                    "M2_sigma_qop_ge1TeV": m2_sig_ge1,
                    "M3_tail_gt50pct_ge1TeV": m3_tail50,
                    "M3_tail_gt100pct_ge1TeV": m3_tail100,
                    "M3_q95_rel_p_err_ge1TeV": m3_q95,
                    "M4_p_misid_ge1TeV": m4_pmis_ge1,
                    "M4_p_misid_ge1TeV_lo68": m4_lo,
                    "M4_p_misid_ge1TeV_hi68": m4_hi,
                    "M4_unresolved_sign_frac_ge1TeV": unres_ge1,
                    "M5_backscatter_acc": m5_bs_acc,
                    "M6_pb_dipole0_veto_eff": m6_pb_veto,
                    "M6_cat_b2_pb_capture": cat_b2_pb_cap,
                    "M7_rtgt_iqr68_mm": m7_rtgt_iqr,
                    "frac_4st_clean_in_sel": _weighted_mean(sc["use_4st"][m_sel_fid], w_g[m_sel_fid]) if int(np.count_nonzero(m_sel_fid)) > 0 else float("nan"),
                    "energy_slices": e_breakdown,
                }
            )

        # M8: FLUKA rock-muon >=1 TeV true charge-flip rate against FLUKA TRUTH (`truth_pdg`, `truth_p_lep_gev`)
        # evaluated on track+quality+acceptance+downstream-scintillator routing WITHOUT VetoNu timing veto
        # (while M8_fluka_pass_frac retains full VetoNu timing veto `scf["pass"]`).
        if has_f:
            f = samples["fluka"]
            ef = evals["fluka"]
            scf = ef["schemes"][sname]
            t_pdg = np.asarray(f["truth_pdg"], dtype=np.int32)
            t_p = np.asarray(f["truth_p_lep_gev"], dtype=np.float64)
            q_true_f = np.where(t_pdg == 13, -1, np.where(t_pdg == -13, 1, 0)).astype(np.int8)
            w_f = np.asarray(f["sample_weight"], dtype=np.float64)
            w_f = np.where(np.isfinite(w_f) & (w_f >= 0.0), w_f, 0.0)
            m_f_ge1 = (w_f > 0.0) & (np.abs(q_true_f) == 1) & np.isfinite(t_p) & (t_p >= 1000.0) & scf["pass_novn"]
            n_f_ge1 = int(np.count_nonzero(m_f_ge1))
            if n_f_ge1 > 0:
                q_rec_f = scf["charge_novn"][m_f_ge1]
                m8_flip, m8_lo, m8_hi = _weighted_rate_and_ci(q_rec_f != q_true_f[m_f_ge1], w_f[m_f_ge1])
            else:
                m8_flip = m8_lo = m8_hi = float("nan")
            m8_leak = _weighted_mean(scf["pass"], w_f)
            s_rec.update(
                {
                    "M8_fluka_ge1TeV_n": n_f_ge1,
                    "M8_fluka_ge1TeV_qflip": m8_flip,
                    "M8_fluka_ge1TeV_qflip_lo68": m8_lo,
                    "M8_fluka_ge1TeV_qflip_hi68": m8_hi,
                    "M8_fluka_pass_frac": m8_leak,
                }
            )

        summary[sname] = s_rec
        rows.append({k: v for k, v in s_rec.items() if not isinstance(v, dict)})

    return summary, rows


def compute_unblinded_2224_7state_migration(
    data_cols: Mapping[str, np.ndarray],
    data_eval: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Exact Stage 230 7-state disjoint migration matrix (`M1..M7`) strictly on unblinded
    2022-2024 colliding Data (`run <= 17230 && run != 8248`, `|int64(dist_coll)| < 3564`),
    with full Stage 229/230 shell guard (`in_st0/z0<-1500`, `nh0>=4`, `chi2/ndf<=4`,
    `r_ift<=105`, `|py1/pz1 - py0/pz0|<=0.008`) and complete reference candidate selection.
    """
    runs = np.asarray(data_cols["run"], dtype=np.uint32)
    dc64 = np.asarray(data_cols["dist_coll"], dtype=np.int64)
    flags = np.asarray(data_cols["flags_s231"], dtype=np.uint32)
    # Restrict strictly to unprescaled D1 candidates (`stream_tag` not in `{2=D2_CR, 3=raw25_cr}`; compatible with synthetic 0)
    is_d1_stream = (
        ~np.isin(np.asarray(data_cols["stream_tag"], dtype=np.uint8), [2, 3])
        if "stream_tag" in data_cols
        else np.ones(runs.size, dtype=bool)
    )

    unb_2224 = (
        is_d1_stream
        & (runs > 0) & (runs <= np.uint32(MAX_UNBLINDED_RUN_2224))
        & (runs != np.uint32(EXCLUDED_RUN_8248))
        & (dc64 == 0) & (np.abs(dc64) < MAX_DIST_COLL_VALID)
        & ((flags & np.uint32(F231_BAD_BCID_3564)) == 0)
    )
    if np.any(runs[unb_2224] > np.uint32(MAX_UNBLINDED_RUN_2224)):
        raise RuntimeError("BLINDING ABORT: 2025-2026 run leaked into unblinded 2022-2024 migration!")

    has_orig = ("orig_valid" in data_cols) and bool(np.any(np.asarray(data_cols["orig_valid"], dtype=np.uint8) == 1))
    pfx_ref = "orig_" if has_orig else "t3_"
    r_ref = sanitize_extrap(data_cols[f"{pfx_ref}r_max_s123"])
    q_ref = np.asarray(data_cols[f"{pfx_ref}charge"], dtype=np.int8)
    px_ref = np.asarray(data_cols[f"{pfx_ref}px0"], dtype=np.float64)
    py_ref = np.asarray(data_cols[f"{pfx_ref}py0"], dtype=np.float64)
    pz_ref = np.asarray(data_cols[f"{pfx_ref}pz0"], dtype=np.float64)
    rvn_ref = np.hypot(sanitize_extrap(data_cols[f"{pfx_ref}x_vn"]), sanitize_extrap(data_cols[f"{pfx_ref}y_vn"]))
    th_ref = 1000.0 * np.arctan2(np.hypot(px_ref, py_ref), np.maximum(np.abs(pz_ref), 1.0e-6))
    q_ok_ref = data_eval["q_ok_o"] if has_orig else data_eval["q_ok_3"]

    v4 = np.asarray(data_cols["t4_valid"], dtype=np.uint8) == 1
    nl4 = np.asarray(data_cols["t4_n_layers"], dtype=np.uint8)
    nd4 = np.asarray(data_cols["t4_ndof"], dtype=np.float64)
    c2_4 = np.asarray(data_cols["t4_chi2"], dtype=np.float64)
    c2_ndf4 = c2_4 / np.maximum(nd4, 1.0)
    rm4 = sanitize_extrap(data_cols["t4_r_max_s123"])
    pz4 = np.asarray(data_cols["t4_pz0"], dtype=np.float64)
    py0_4 = np.asarray(data_cols["t4_py0"], dtype=np.float64)
    py1_4 = np.asarray(data_cols["t4_py1"], dtype=np.float64)
    pz1_4 = np.asarray(data_cols["t4_pz1"], dtype=np.float64)
    z0_4 = sanitize_extrap(data_cols["t4_z0"])
    q4 = np.asarray(data_cols["t4_charge"], dtype=np.int8)
    nh0 = data_eval["phys"]["n_hits_st0"]
    rift4 = np.hypot(sanitize_extrap(data_cols["t4_x0"]), sanitize_extrap(data_cols["t4_y0"]))

    ok_sl = np.isfinite(py1_4) & np.isfinite(pz1_4) & (pz1_4 > 1.0) & np.isfinite(py0_4) & np.isfinite(pz4) & (pz4 > 1.0)
    dthy4 = np.where(ok_sl, np.abs(py1_4 / np.where(ok_sl, pz1_4, 1.0) - py0_4 / np.where(ok_sl, pz4, 1.0)), np.nan)

    pass_base4 = (
        v4 & np.isfinite(rm4) & np.isfinite(pz4) & (np.abs(q4) == 1)
        & (nl4 >= 7) & np.isfinite(nd4) & (nd4 >= 9.0) & np.isfinite(c2_ndf4) & (c2_ndf4 < 15.0)
    )
    pass_guard4 = (
        (nh0 >= 4) & np.isfinite(z0_4) & (z0_4 < -1500.0)
        & np.isfinite(c2_ndf4) & (c2_ndf4 <= 4.0)
        & np.isfinite(rift4) & (rift4 <= 105.0)
        & ((~np.isfinite(dthy4)) | (dthy4 <= 0.008))
    )

    mig_code = np.full(runs.size, 4, dtype=np.int8)
    m_p = pass_base4
    mig_code[m_p & (pz4 <= 100.0)] = 2
    m_hi = m_p & (pz4 > 100.0)
    mig_code[m_hi & (rm4 < 100.0)] = 0
    mig_code[m_hi & (rm4 >= 105.0)] = 1
    m_sh = m_hi & (rm4 >= 100.0) & (rm4 < 105.0)
    mig_code[m_sh & (~pass_guard4)] = 3
    m_sh_g = m_sh & pass_guard4
    mig_code[m_sh_g & (q4 != q_ref)] = 5
    mig_code[m_sh_g & (q4 == q_ref)] = 6

    cand_2224 = (
        unb_2224 & data_eval["scint_ok"] & q_ok_ref
        & (np.abs(q_ref) == 1) & np.isfinite(pz_ref) & (pz_ref > 100.0)
        & np.isfinite(rvn_ref) & (rvn_ref < 120.0)
        & np.isfinite(th_ref) & (th_ref < 25.0)
        & data_eval["tim3"]["pass_all"]
    )
    cohorts = (("R_0_95", 0.0, 95.0), ("R_95_100", 95.0, 100.0), ("R_100_105", 100.0, 105.0))

    out_summary: dict[str, Any] = {"max_run_checked": int(np.max(runs[unb_2224])) if np.any(unb_2224) else 0, "cohorts": {}}
    tsv_rows: list[dict[str, Any]] = []
    for cname, rlo, rhi in cohorts:
        mc = cand_2224 & np.isfinite(r_ref) & (r_ref >= rlo) & (r_ref < rhi)
        nt = int(np.count_nonzero(mc))
        counts = [int(np.count_nonzero(mig_code[mc] == k)) for k in range(7)]
        if sum(counts) != nt:
            raise RuntimeError(f"7-state migration partition mismatch in {cname}: sum={sum(counts)} != {nt}")
        out_summary["cohorts"][cname] = {
            "n_total": nt,
            "counts": {MIG7_STATES[k]: counts[k] for k in range(7)},
            "fracs": {MIG7_STATES[k]: (float(counts[k] / nt) if nt > 0 else float("nan")) for k in range(7)},
            "sum_check_pct": 100.0 if nt > 0 else 0.0,
        }
        for k, st_name in enumerate(MIG7_STATES):
            fr, lo, hi = clopper_pearson_ci(counts[k], nt)
            tsv_rows.append(
                {"cohort": cname, "state": st_name, "count": counts[k], "n_cohort": nt, "frac": fr, "frac_lo68": lo, "frac_hi68": hi}
            )
    return out_summary, tsv_rows


# ---------------------------------------------------------------------------
# 5. CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage 231 7-Scheme Comparison, Unbiased 5x4 Migration Matrix & 2022-24 7-State Migration"
    )
    ap.add_argument("--soa-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--bfield-npz", type=Path, default=None, help="Optional staged 3D BFieldMap NPZ (zero ROOT).")
    ap.add_argument("--synthetic-test", action="store_true")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    t0 = time.perf_counter()
    args = parse_args(argv)
    soa_dir = args.soa_dir if args.soa_dir is not None else (DEFAULT_SYNTH_DIR if args.synthetic_test else DEFAULT_SOA_DIR)
    out_dir = args.out_dir if args.out_dir is not None else ((DEFAULT_SYNTH_DIR / "calib_disc_out") if args.synthetic_test else DEFAULT_OUT_DIR)
    if args.synthetic_test and not (soa_dir / "s231_soa_manifest.json").is_file():
        build_synthetic_s231_soa(soa_dir)

    bfield = VectorizedFaserBField(args.bfield_npz)
    samples, manifest, schema_audit = load_s231_soa_bundle(soa_dir)
    truth_denoms = manifest.get("_extras", {}).get("truth_denoms", {})

    # Evaluate only the 4 samples consumed by T_{3<->4}, M1..M8, and 2022-24 migration
    # (skips unused 18.68M-row `muongun` & `mfis` after full manifest blinding/schema audit above).
    active_scheme_samples = ("data", "genie", "fluka", "nh")
    evals: dict[str, Any] = {}
    for sname in active_scheme_samples:
        if sname not in samples:
            continue
        cols = samples[sname]
        if int(cols["uid64"].size) == 0:
            continue
        is_data = sname == "data"
        phys = compute_4st_track_consistency_observables(cols, is_data=is_data, bfield=bfield)
        evals[sname] = evaluate_all_schemes(cols, phys=phys, is_data=is_data, bfield=bfield)

    trans_summary, trans_rows = compute_unbiased_5x4_transition_matrices(samples, evals, truth_denoms)
    metrics_summary, metrics_rows = compute_8_metrics_across_schemes(samples, evals, truth_denoms)
    if "data" in samples and "data" in evals:
        mig2224_summary, mig2224_rows = compute_unblinded_2224_7state_migration(samples["data"], evals["data"])
    else:
        mig2224_summary, mig2224_rows = {"max_run_checked": 0, "cohorts": {}, "note": "data_sample_absent"}, []

    out_dir.mkdir(parents=True, exist_ok=True)
    write_tsv_atomic(out_dir / "transition_matrix_5x4.tsv", trans_rows)
    write_tsv_atomic(out_dir / "schemes_8metrics.tsv", metrics_rows)
    write_tsv_atomic(out_dir / "data_2224_7state_migration.tsv", mig2224_rows)

    summary = {
        "schema_version": SCHEMA_VERSION_S231,
        "wall_s": round(time.perf_counter() - t0, 3),
        "bfield_grid_used": bfield.has_grid,
        "schema_and_blinding_audit": schema_audit,
        "transition_matrices_5x4": trans_summary,
        "schemes_8metrics": metrics_summary,
        "data_2224_7state_migration": mig2224_summary,
    }
    out_json = out_dir / "schemes_migration_summary.json"
    write_json_atomic(out_json, summary)

    c2_m = metrics_summary.get("C2", {})
    print(
        f"[s231_schemes] DONE in {summary['wall_s']:.2f}s | "
        f"C2 M1_eff={c2_m.get('M1_reco_eff_unbiased', float('nan')):.4f}, "
        f"M2_sig1TeV={c2_m.get('M2_sigma_qop_ge1TeV', float('nan')):.4f}, "
        f"M4_pmis1TeV={c2_m.get('M4_p_misid_ge1TeV', float('nan')):.4f}, "
        f"M6_PbVeto={c2_m.get('M6_pb_dipole0_veto_eff', float('nan')):.4f} | "
        f"out={out_json}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
