#!/usr/bin/env python3
"""
Deterministic unittest suite for Stage 223 WP-Q (compare_quirk_tof_maps.py).

Verifies:
  1. COOL binary BLOB unpacking (<400f / <200f), ix*ny+iy layout, and -999999.0f sentinel mask
  2. Exact 1D Y-overlap area-weighted regridding for Timing01/Timing23 & inner 10x10 slicing
  3. Orthonormal discrete 2D Legendre basis (<1e-12 Gram error) & Pythagorean partition
  4. Exact Rook Moran's I adjacency, analytical Cliff-Ord variance, & deterministic permutations
  5. Exact circular wrapping modulo T_BCID = 1000.0 / 40.07897 ns
  6. Closed-form WLS leverage identity, exact common-mode cancellation, SPD PD, & chi2/ndof < 2 truncation
  7. Piecewise-linear time-walk, VetoNu 0.82*sigma_2d floor, & EMG right-tail skewness shift
  8. Bit-for-bit parity (max_abs_diff == 0.0) between both authoritative Quirk COOL DBs on AFS
"""

from __future__ import annotations

import os

for _env_key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_env_key] = "1"

import math
import struct
import sys
import unittest
from pathlib import Path

import numpy as np

# Ensure sibling import works whether invoked via `python3 -m unittest path/to/test_*.py` or directly
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import compare_quirk_tof_maps as cq


class TestCompareQuirkTofMaps(unittest.TestCase):
    def test_cool_blob_unpack_and_sentinel(self) -> None:
        # 10x10 synthetic blob
        nx, ny = 10, 10
        flat = []
        for ix in range(nx):
            for iy in range(ny):
                if ix == 3 and iy == 7:
                    flat.extend([-999999.0, -999999.0, -999999.0, -999999.0])
                else:
                    flat.extend([0.01 * ix - 0.02 * iy, 0.25 + 0.001 * ix, 1.5 + 0.1 * iy, 0.35])
        blob = struct.pack(f"<{4 * nx * ny}f", *flat)
        out = cq.unpack_cool_blob(blob, nx, ny)
        self.assertEqual(out["T"].shape, (10, 10))
        self.assertTrue(np.isnan(out["T"][3, 7]))
        self.assertTrue(np.isnan(out["SD"][3, 7]))
        self.assertTrue(np.isnan(out["SD_A"][3, 7]))
        self.assertTrue(np.isnan(out["SD_a"][3, 7]))
        self.assertAlmostEqual(out["T"][6, 2], 0.01 * 6 - 0.02 * 2, places=6)
        self.assertAlmostEqual(out["SD"][6, 2], 0.256, places=6)
        self.assertAlmostEqual(out["SD_A"][6, 2], 1.7, places=6)
        self.assertAlmostEqual(out["SD_a"][6, 2], 0.35, places=6)

        # 10x5 Timing synthetic blob
        blob_t = struct.pack("<200f", *[float(k) * 0.001 for k in range(200)])
        out_t = cq.unpack_cool_blob(blob_t, 10, 5)
        self.assertEqual(out_t["T"].shape, (10, 5))
        # bin = ix*5 + iy -> ix=4, iy=3 => bin=23 => T at 4*23=92
        self.assertAlmostEqual(out_t["T"][4, 3], 0.092, places=6)
        self.assertAlmostEqual(out_t["SD"][4, 3], 0.093, places=6)

        # Wrong byte size must raise
        with self.assertRaises(ValueError):
            cq.unpack_cool_blob(blob[:100], 10, 10)

    def test_1d_y_overlap_regridding_exact(self) -> None:
        # Exact weight properties for Timing01 and Timing23
        for pl, expected_zero_slice in (("Timing01", slice(7, 12)), ("Timing23", slice(0, 6))):
            grid = cq.quirk_grid_arrays(pl)
            w = cq.compute_1d_overlap_weights(grid["y_edges"], cq.OURS_EDGES_MM)
            self.assertEqual(w.shape, (5, 12))
            self.assertTrue(np.all(w >= 0.0))
            np.testing.assert_allclose(np.sum(w, axis=1), np.ones(5), atol=1e-14)
            # Zero leakage from unpopulated IDW halves (including Timing23 gap-edge k=5)
            self.assertEqual(float(np.max(np.abs(w[:, expected_zero_slice]))), 0.0)

        # Analytical spot-check: Timing01 j=4 is [-17, +10] -> 17/27 of k=5 ([-25,0]) + 10/27 of k=6 ([0,+25])
        w01 = cq.compute_1d_overlap_weights(cq.quirk_grid_arrays("Timing01")["y_edges"], cq.OURS_EDGES_MM)
        self.assertAlmostEqual(w01[4, 5], 17.0 / 27.0, places=14)
        self.assertAlmostEqual(w01[4, 6], 10.0 / 27.0, places=14)

        # Analytical spot-check: Timing23 j=0 is [+10, +33] -> 15/23 of k=6 ([0,+25]) + 8/23 of k=7 ([+25,+50])
        w23 = cq.compute_1d_overlap_weights(cq.quirk_grid_arrays("Timing23")["y_edges"], cq.OURS_EDGES_MM)
        self.assertAlmostEqual(w23[0, 6], 15.0 / 23.0, places=14)
        self.assertAlmostEqual(w23[0, 7], 8.0 / 23.0, places=14)

        # Constant preservation & immunity to huge poisoned unpopulated IDW cells
        arr_t01 = np.full((12, 12), 0.42, dtype=np.float64)
        arr_t01[:, 7:] = 999.0  # poisoned unpopulated top half
        reg_t01 = cq.regrid_ours_to_quirk(arr_t01, "Timing01", method="overlap")
        np.testing.assert_allclose(reg_t01, 0.42, atol=1e-14)

        arr_t23 = np.full((12, 12), -0.37, dtype=np.float64)
        arr_t23[:, :6] = -999.0  # poisoned unpopulated bottom half + gap-edge k=5
        reg_t23 = cq.regrid_ours_to_quirk(arr_t23, "Timing23", method="overlap")
        np.testing.assert_allclose(reg_t23, -0.37, atol=1e-14)

        # Immunity to 0.0 * NaN propagation from unpopulated IDW halves
        arr_t01_nan = np.full((12, 12), 0.42, dtype=np.float64)
        arr_t01_nan[:, 7:] = np.nan
        np.testing.assert_allclose(cq.regrid_ours_to_quirk(arr_t01_nan, "Timing01", method="overlap"), 0.42, atol=1e-14)

        arr_t23_nan = np.full((12, 12), -0.37, dtype=np.float64)
        arr_t23_nan[:, :6] = np.nan
        np.testing.assert_allclose(cq.regrid_ours_to_quirk(arr_t23_nan, "Timing23", method="overlap"), -0.37, atol=1e-14)

        # Bilinear preserves exact linear planes T(x,y) = c0 + gx*x + gy*y
        xx, yy = np.meshgrid(cq.OURS_CENTERS_MM, cq.OURS_CENTERS_MM, indexing="ij")
        lin = 0.12 - 0.003 * xx + 0.002 * yy
        for pl in ("Timing01", "Timing23"):
            g = cq.quirk_grid_arrays(pl)
            qx, qy = np.meshgrid(g["x_centers"], g["y_centers"], indexing="ij")
            expected = 0.12 - 0.003 * qx + 0.002 * qy
            got_bi = cq.regrid_ours_to_quirk(lin, pl, method="bilinear")
            np.testing.assert_allclose(got_bi, expected, atol=1e-13)

        # Exact inner 10x10 slice for non-Timing planes
        arr_v = np.arange(144, dtype=np.float64).reshape(12, 12)
        sl = cq.regrid_ours_to_quirk(arr_v, "VetoNu0", method="overlap")
        np.testing.assert_array_equal(sl, arr_v[1:11, 1:11])

    def test_legendre_orthonormality_and_pythagorean(self) -> None:
        for pl in ("VetoNu0", "Timing01", "Timing23"):
            g = cq.quirk_grid_arrays(pl)
            xx, yy = np.meshgrid(g["x_centers"], g["y_centers"], indexing="ij")
            q, gram_err = cq.build_orthonormal_legendre_basis(xx.ravel(), yy.ravel())
            self.assertLess(gram_err, 1e-12)
            self.assertEqual(q.shape[1], 6)

            # Pure dipole recovery
            gx_true, gy_true = -0.0035, +0.0018  # ns/mm
            dip = gx_true * xx + gy_true * yy
            dec = cq.legendre_variance_decomposition(dip, g["x_centers"], g["y_centers"])
            self.assertAlmostEqual(dec["frac_dipole_pct"], 100.0, places=10)
            self.assertLess(dec["frac_quad_pct"], 1e-10)
            self.assertLess(dec["frac_stoch_pct"], 1e-10)
            fit = cq.fit_planar_gradient(dip.ravel(), xx.ravel(), yy.ravel())
            self.assertAlmostEqual(fit["gx_ns_per_mm"], gx_true, places=12)
            self.assertAlmostEqual(fit["gy_ns_per_mm"], gy_true, places=12)
            self.assertAlmostEqual(fit["v_eff_mm_per_ns"], 1.0 / math.hypot(gx_true, gy_true), places=10)
            self.assertAlmostEqual(fit["phi_pmt_deg"], math.degrees(math.atan2(-gy_true, -gx_true)), places=10)

            # Pure quadrupole + dipole + stochastic Pythagorean sum
            rng = np.random.default_rng(12345)
            mixed = dip + 2e-5 * (xx * xx - 0.5 * yy * yy + 0.3 * xx * yy) + rng.normal(0.0, 0.01, size=xx.shape)
            dec_m = cq.legendre_variance_decomposition(mixed, g["x_centers"], g["y_centers"])
            self.assertLess(dec_m["pythagorean_err"], 1e-14)
            self.assertAlmostEqual(
                dec_m["frac_dipole_pct"] + dec_m["frac_quad_pct"] + dec_m["frac_stoch_pct"],
                100.0,
                places=10,
            )

        # Explicit PMT azimuth quadrant check:
        # VetoNu0 (PMT top-left, T increases toward +x, -y -> gx > 0, gy < 0 -> phi in (+90, +180) deg)
        # VetoNu1 (PMT top-right, T increases toward -x, -y -> gx < 0, gy < 0 -> phi in (0, +90) deg)
        g_vn = cq.quirk_grid_arrays("VetoNu0")
        vx, vy = np.meshgrid(g_vn["x_centers"], g_vn["y_centers"], indexing="ij")
        fit_vn0_syn = cq.fit_planar_gradient((+0.0030 * vx - 0.0020 * vy).ravel(), vx.ravel(), vy.ravel())
        fit_vn1_syn = cq.fit_planar_gradient((-0.0030 * vx - 0.0016 * vy).ravel(), vx.ravel(), vy.ravel())
        self.assertGreater(fit_vn0_syn["phi_pmt_deg"], 90.0)
        self.assertLess(fit_vn0_syn["phi_pmt_deg"], 180.0)
        self.assertGreater(fit_vn1_syn["phi_pmt_deg"], 0.0)
        self.assertLess(fit_vn1_syn["phi_pmt_deg"], 90.0)

        # Missing cells mask still yields <1e-12 Gram orthogonality
        g = cq.quirk_grid_arrays("Veto20")
        xx, yy = np.meshgrid(g["x_centers"], g["y_centers"], indexing="ij")
        mask = np.ones((10, 10), dtype=bool)
        mask[0, 0] = False
        mask[9, 9] = False
        mask[4, 5] = False
        _, gram_err_m = cq.build_orthonormal_legendre_basis(xx[mask], yy[mask])
        self.assertLess(gram_err_m, 1e-12)

    def test_morans_i_exact_and_deterministic(self) -> None:
        # Adjacency edge counts: 10x10 -> 2*(10*9 + 9*10) = 360; 10x5 -> 2*(10*4 + 9*5) = 170
        w10 = cq.build_rook_adjacency(np.ones((10, 10), dtype=bool))
        self.assertEqual(float(np.sum(w10)), 360.0)
        np.testing.assert_array_equal(w10, w10.T)
        w5 = cq.build_rook_adjacency(np.ones((10, 5), dtype=bool))
        self.assertEqual(float(np.sum(w5)), 170.0)

        # Smooth spatial gradient -> strong positive Moran's I
        xx, yy = np.meshgrid(np.arange(10, dtype=float), np.arange(10, dtype=float), indexing="ij")
        m_grad = cq.compute_morans_i(xx + 0.5 * yy, n_perms=400, seed=cq.PERM_SEED)
        self.assertGreater(m_grad["morans_I"], 0.75)
        self.assertLess(m_grad["p_perm"], 0.01)
        self.assertAlmostEqual(m_grad["E0_I"], -1.0 / 99.0, places=14)

        # Checkerboard (-1)^(ix+iy) -> exact Moran's I == -1.0
        chk = ((xx.astype(int) + yy.astype(int)) % 2) * 2.0 - 1.0
        m_chk = cq.compute_morans_i(chk, n_perms=400, seed=cq.PERM_SEED)
        self.assertAlmostEqual(m_chk["morans_I"], -1.0, places=12)
        self.assertLess(m_chk["p_perm"], 0.01)

        # Strict determinism
        rng = np.random.default_rng(777)
        noise = rng.normal(0.0, 0.01, size=(10, 10))
        m_a = cq.compute_morans_i(noise, n_perms=500, seed=cq.PERM_SEED)
        m_b = cq.compute_morans_i(noise, n_perms=500, seed=cq.PERM_SEED)
        self.assertEqual(m_a, m_b)

    def test_circular_bcid_wrap(self) -> None:
        t_b = cq.T_BCID_NS
        self.assertAlmostEqual(t_b, 1000.0 / 40.07897, places=15)
        self.assertAlmostEqual(t_b, 24.950740999581576, places=12)
        self.assertAlmostEqual(cq.wrap_bcid(0.0), 0.0, places=14)
        self.assertAlmostEqual(cq.wrap_bcid(t_b + 0.015), 0.015, places=12)
        self.assertAlmostEqual(cq.wrap_bcid(-t_b - 0.015), -0.015, places=12)
        self.assertAlmostEqual(cq.wrap_bcid(t_b - 0.020), -0.020, places=12)
        # Simulated 25.0 vs T_BCID rollover step (~49.259 ps)
        rollover = cq.wrap_bcid(25.0)
        self.assertAlmostEqual(rollover * 1000.0, (25.0 - t_b) * 1000.0, places=9)
        self.assertAlmostEqual(rollover * 1000.0, 49.2590004, places=4)

    def test_wls_leverage_closed_form_and_cm_cancellation(self) -> None:
        planes = list(cq.OVERLAP_PLANES)
        z = np.array([cq.QUIRK_Z_METERS[p] for p in planes], dtype=np.float64)
        sig = np.array([0.58, 0.58, 0.24, 0.24, 0.24, 0.24, 0.34, 0.34, 0.26, 0.26], dtype=np.float64)
        w = 1.0 / (sig ** 2)
        alpha, beta = cq.compute_wls_intercept_weights(z, w)
        self.assertAlmostEqual(float(np.sum(alpha)), 1.0, places=13)
        self.assertAlmostEqual(float(np.sum(alpha * z)), 0.0, places=13)
        self.assertAlmostEqual(float(np.sum(beta)), 0.0, places=13)
        self.assertAlmostEqual(float(np.sum(beta * z)), 1.0, places=13)

        # Exact closed-form vs matrix form & exact common-mode invariance
        cov_ind = np.diag(sig ** 2)
        cov_spd = cq.build_spd_covariance_matrix(
            planes,
            sig,
            {"rho_same_station": 0.17103, "rho_same_plate": 0.5, "sigma_shared_board_ns": 0.04},
        )
        p_q = np.eye(len(planes)) - np.outer(np.ones(len(planes)), alpha)
        cm = (0.22325 ** 2) * np.ones((len(planes), len(planes)))

        v_ind_m = np.diag(p_q @ cov_ind @ p_q.T)
        v_ind_cm = np.diag(p_q @ (cov_ind + cm) @ p_q.T)
        np.testing.assert_allclose(v_ind_m, v_ind_cm, atol=1e-14)

        v_spd_m = np.diag(p_q @ cov_spd @ p_q.T)
        v_spd_cm = np.diag(p_q @ (cov_spd + cm) @ p_q.T)
        np.testing.assert_allclose(v_spd_m, v_spd_cm, atol=1e-14)

        # Analytical incomplete-gamma truncation vs 50,000-draw MC on Sigma = W^{-1}
        tr = cq.compute_chi2_truncation_factors(z, w, cov_ind, chi2_red_cut=2.0, n_mc=50000, seed=cq.PERM_SEED)
        self.assertAlmostEqual(tr["pass_frac_analytic"], tr["pass_frac_mc"], delta=0.005)
        np.testing.assert_allclose(tr["kappa_analytic"], tr["kappa_mc"], atol=0.006)

    def test_sigma_q_time_walk_and_emg_shift(self) -> None:
        qs = [20.0, 50.0, 100.0]
        dts = [-1.0, -0.2, 0.0]
        self.assertAlmostEqual(cq.eval_piecewise_linear(qs, dts, 10.0), -1.0, places=12)
        self.assertAlmostEqual(cq.eval_piecewise_linear(qs, dts, 35.0), -0.6, places=12)
        self.assertAlmostEqual(cq.eval_piecewise_linear(qs, dts, 200.0), 0.0, places=12)

        # VetoNu 0.82*sigma_2d floor activation at high Q
        amp = np.array([[5.0]])
        pwr = np.array([[0.6]])
        flr = np.array([[0.10]])
        s2d = np.array([[0.60]])
        hpl = np.array([[True]])
        s_vn = cq.eval_ours_sigma_q_cell(amp, pwr, flr, s2d, hpl, q_pc=400.0, is_vetonu=True)
        self.assertAlmostEqual(float(s_vn[0, 0]), 0.82 * 0.60, places=12)
        s_nonvn = cq.eval_ours_sigma_q_cell(amp, pwr, flr, s2d, hpl, q_pc=400.0, is_vetonu=False)
        self.assertLess(float(s_nonvn[0, 0]), 0.82 * 0.60)

        # Positive right-tail EMG pulls ROOT Poisson-chi2 [-2,+2] ns Gaussian mean positive
        # (~+13 ps vs ~+4 ps unweighted) -> Pass-2 core minus Quirk ROOT fit is negative (~-10 ps)
        emg = cq.compute_emg_gaussian_fit_shift(0.58, 0.0181, 1.55, 0.12)
        self.assertGreater(emg["mu_quirk_unweighted_2ns_ps"], 0.0)
        self.assertGreater(emg["mu_quirk_root_poisson_2ns_ps"], emg["mu_quirk_unweighted_2ns_ps"])
        self.assertLess(emg["delta_emg_ours_minus_quirk_ps"], -5.0)
        self.assertLess(emg["delta_emg_unweighted_only_ps"], 0.0)

    def test_real_db_parity_and_mc_oflp200(self) -> None:
        p_db = cq.DEFAULT_PATHS["primary_db"]
        s_db = cq.DEFAULT_PATHS["parity_db"]
        if not (os.path.exists(p_db) and os.path.exists(s_db)):
            self.skipTest("Authoritative AFS COOL DBs not mounted in this environment")

        prim_iovs = cq.load_cool_maps(p_db, "CONDBR3", "ScintTimeMap-01")
        self.assertEqual(len(prim_iovs), 3)
        prim_by_yr = {
            "2022": prim_iovs[0]["planes"],
            "2023": prim_iovs[1]["planes"],
            "2024": prim_iovs[2]["planes"],
        }
        par_by_yr = {
            "2022": cq.load_cool_maps(s_db, "OFLP200", "ScintTimeMap-22-00")[0]["planes"],
            "2023": cq.load_cool_maps(s_db, "OFLP200", "ScintTimeMap-23-00")[0]["planes"],
            "2024": cq.load_cool_maps(s_db, "OFLP200", "ScintTimeMap-24-00")[0]["planes"],
        }
        rep = cq.verify_db_parity(prim_by_yr, par_by_yr)
        self.assertTrue(rep["passed"])
        self.assertEqual(rep["max_abs_diff"], 0.0)
        self.assertEqual(rep["n_blob_exact_matches"], 30)

        # Veto11 empty in 2022 & 2023, populated (100/100) in 2024
        self.assertEqual(int(np.sum(np.isfinite(prim_by_yr["2022"]["Veto11"]["T"]))), 0)
        self.assertEqual(int(np.sum(np.isfinite(prim_by_yr["2023"]["Veto11"]["T"]))), 0)
        self.assertEqual(int(np.sum(np.isfinite(prim_by_yr["2024"]["Veto11"]["T"]))), 100)

        # CONDBR3 RefOffsets count == 461, and parity DB NEW_HEAD_ID=0 deduplication on multi-version history
        ro = cq.load_cool_ref_offsets(p_db, "CONDBR3", "ScintTimeRefOffsets-01")
        self.assertEqual(len(ro), 461)
        ro_par_24 = cq.load_cool_ref_offsets(s_db, "OFLP200", "ScintTimeRefOffsets-24-00")
        self.assertEqual(len(ro_par_24), 256)

        # Verify physical VetoNu0/1 PMT azimuth quadrants on real 2024 Quirk maps
        g_vn = cq.quirk_grid_arrays("VetoNu0")
        vx, vy = np.meshgrid(g_vn["x_centers"], g_vn["y_centers"], indexing="ij")
        f_vn0 = cq.fit_planar_gradient(prim_by_yr["2024"]["VetoNu0"]["T"].ravel(), vx.ravel(), vy.ravel())
        f_vn1 = cq.fit_planar_gradient(prim_by_yr["2024"]["VetoNu1"]["T"].ravel(), vx.ravel(), vy.ravel())
        self.assertGreater(f_vn0["phi_pmt_deg"], 90.0)
        self.assertLess(f_vn0["phi_pmt_deg"], 180.0)
        self.assertGreater(f_vn1["phi_pmt_deg"], 0.0)
        self.assertLess(f_vn1["phi_pmt_deg"], 90.0)

        # OFLP200 MC Preshower0/1 matches -y/230.0 & scint_time_map_mc_2024.json
        mc_db = cq.load_cool_maps(p_db, "OFLP200", "ScintTimeMap-01")[0]["planes"]
        for pl in ("Preshower0", "Preshower1"):
            g = cq.quirk_grid_arrays(pl)
            _, yy = np.meshgrid(g["x_centers"], g["y_centers"], indexing="ij")
            np.testing.assert_allclose(mc_db[pl]["T"], -yy / 230.0, atol=1e-5)
        if os.path.exists(cq.DEFAULT_PATHS["json_mc_2024"]):
            mc_js = cq.load_quirk_standalone_json(cq.DEFAULT_PATHS["json_mc_2024"])
            for pl in cq.OVERLAP_PLANES:
                np.testing.assert_allclose(mc_db[pl]["T"], mc_js[pl]["T"], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
