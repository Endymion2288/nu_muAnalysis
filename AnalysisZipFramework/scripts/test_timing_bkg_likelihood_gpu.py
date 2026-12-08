#!/usr/bin/env python3
"""
Unit and parity tests for `timing_bkg_likelihood_gpu.py` (Stage 220 WP5 / AUD-09).

Supports `--device cpu`, `--device cuda`, or `--device auto`:
  python3 AnalysisZipFramework/scripts/test_timing_bkg_likelihood_gpu.py --device cpu
  python3 AnalysisZipFramework/scripts/test_timing_bkg_likelihood_gpu.py --device cuda

Verifies `< 1e-9` exact numerical agreement against the frozen CPU oracle
`timing_bkg_likelihood.py` across:
  1. Strict `torch.float64` precision (no float32 anywhere).
  2. Zero-count Garwood bounds & Stage 218 Audit-002 reproduction.
  3. Empty-cell `_ProductChannelModel` concave vertices, populated smooth splits,
     mixed populated/empty Candidate 3 trade-off, GENIE-subtracted strata, and >12 strata.
  4. `_B5Model` zero-accidental, `emp_unp`, and direct NonColl (`nc_direct_transfer > 0`).
  5. `(6 x 7)` shared-nuisance profiling (`genie_corr_frac`, `transfer_corr_frac`)
     in both homogeneous and heterogeneous batches.
  6. Chunk-size invariance (`batch_size = 1, 4, 64`).
  7. Stage 219 T4 realistic inputs (`workbook/stage219_timing_audit_remediation/t4/`).
  8. Frequentist Neyman coverage smoke test & Tesla T4 VRAM safety (`< 4 GB`).
"""

from __future__ import annotations

import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import special, stats
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import timing_bkg_likelihood as tbl
import timing_bkg_likelihood_fast as tbl_fast
import timing_bkg_likelihood_gpu as tbl_gpu

TEST_DEVICE_REQUEST = os.environ.get("TEST_GPU_LIKELIHOOD_DEVICE", "auto")


def _get_test_device() -> torch.device:
    return tbl_gpu.resolve_torch_device(TEST_DEVICE_REQUEST)


class TestTimingBkgLikelihoodGPU(unittest.TestCase):
    """Exact numerical parity & physics invariant tests against CPU oracle."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.device = _get_test_device()
        cls.tol = 1e-9

    def _assert_dict_parity(
        self,
        cpu_res: dict,
        gpu_res: dict,
        label: str,
        *,
        inp: tbl.JointBkgInput | None = None,
        tol: float = 1e-9,
        strict_only: bool = False,
    ) -> None:
        if strict_only or inp is None:
            cmp = tbl_gpu._compare_result_dicts(cpu_res, gpu_res)
            self.assertFalse(
                cmp["has_nonfinite"],
                f"{label}: non-finite value on {cmp['nonfinite_key']}: cpu={cmp['rel_cpu']}, gpu={cmp['rel_gpu']}",
            )
            self.assertFalse(cmp["flag_mismatches"], f"{label}: flag mismatch {cmp['flag_mismatches']}")
            self.assertLess(
                cmp["max_rel"],
                tol,
                f"{label}: GPU vs CPU mismatch on {cmp['rel_key']}: cpu={cmp['rel_cpu']:.12g}, "
                f"gpu={cmp['rel_gpu']:.12g}, max_rel={cmp['max_rel']:.3e}, max_abs={cmp['max_abs']:.3e} (tol={tol:.1e})",
            )
            return

        ev = tbl_gpu.evaluate_oracle_parity_case(inp, cpu_res, gpu_res, device=self.device, tol=tol)
        self.assertTrue(
            ev["passed"],
            f"{label}: parity FAILED (status={ev['status']}) on {ev['rel_key']}: "
            f"cpu={ev['rel_cpu']:.12g}, gpu={ev['rel_gpu']:.12g}, max_rel={ev['max_rel']:.3e}, "
            f"max_abs={ev['max_abs']:.3e}, gpu_root_resid={ev['max_gpu_root_residual']:.3e}, "
            f"cand3_dev_excess={ev['cand3_dev_excess']:.3e}, flags={ev['flag_mismatches']}",
        )

    def test_compare_result_dicts_rejects_nan_and_small_key_masking(self) -> None:
        base = {
            "B_tot_UL95": 25000.0,
            "B4_UL90": 0.023,
            "dominant_ul90_component": "B3_2hit",
            "zero_muon_gate_pass_0p5": False,
            "zero_muon_gate_pass_1p0": False,
            "components": {"B4": {"UL90": 0.023}},
        }
        # Large key has abs=5e-6 (rel=2e-10), small key has abs=1e-6 (rel=1e-6) -> max_rel must report B4_UL90!
        masked = {
            **base,
            "B_tot_UL95": 25000.000005,
            "B4_UL90": 0.023001,
            "components": {"B4": {"UL90": 0.023001}},
        }
        cmp = tbl_gpu._compare_result_dicts(base, masked)
        self.assertFalse(cmp["has_nonfinite"])
        self.assertEqual(cmp["abs_key"], "B_tot_UL95")
        self.assertIn("B4", cmp["rel_key"])
        self.assertGreater(cmp["max_rel"], 9e-7)

        # NaN must never silently pass
        nan_case = {**base, "B4_UL90": float("nan")}
        cmp_nan = tbl_gpu._compare_result_dicts(base, nan_case)
        self.assertTrue(cmp_nan["has_nonfinite"])
        self.assertEqual(cmp_nan["nonfinite_key"], "B4_UL90")
        self.assertFalse(math.isfinite(cmp_nan["max_rel"]))

    def test_exact_deterministic_kernels_1e11(self) -> None:
        """Direct < 1e-11 numerical identity tests for every discrete/deterministic kernel vs CPU oracle."""
        # 1. _profile_deviance_linear_vec_torch vs tbl._profile_deviance_linear_vec
        b_grid_np = np.linspace(0.0, 25.0, 121, dtype=np.float64)
        lin_cases = [
            (0.0, 0.0, 0.0, 1.5, 0.0),
            (0.0, 0.35, 0.16, 0.01, 0.35),
            (52.0, 58.2552, 4.2, 1.4946, 0.15),
            (18.0, 6.0, 1.2, 1.5, 0.0),
            (5.0, 2.0, 0.5, 0.0, 0.15),
        ]
        B_t = torch.from_numpy(np.tile(b_grid_np, (len(lin_cases), 1))).to(device=self.device, dtype=torch.float64)
        n_t = torch.tensor([[c[0]] for c in lin_cases], device=self.device, dtype=torch.float64)
        mu_t = torch.tensor([[c[1]] for c in lin_cases], device=self.device, dtype=torch.float64)
        sb_t = torch.tensor([[c[2]] for c in lin_cases], device=self.device, dtype=torch.float64)
        tr_t = torch.tensor([[c[3]] for c in lin_cases], device=self.device, dtype=torch.float64)
        st_t = torch.tensor([[c[4]] for c in lin_cases], device=self.device, dtype=torch.float64)
        q_lin_gpu = tbl_gpu._profile_deviance_linear_vec_torch(B_t, n_t, mu_t, sb_t, tr_t, st_t).cpu().numpy()
        for i, (nv, muv, sbv, trv, stv) in enumerate(lin_cases):
            q_lin_cpu = tbl._profile_deviance_linear_vec(b_grid_np, nv, muv, sbv, trv, stv)
            self.assertLess(float(np.max(np.abs(q_lin_gpu[i] - q_lin_cpu))), 1e-11, f"linear_vec case {i}")

        # 2. _BatchedB5Model._acc_deviance_unshifted vs tbl._B5Model._acc_deviance_unshifted
        b5_inps = [
            tbl.JointBkgInput(b5=tbl.B5Input(n_sr_za_obs=1280.0, mu_sr_za_genie=1301.73, mu_sr_za_genie_sumw2=150.0, mu_sr_za_genie_rel_syst=0.06, n_acc_hits_beam1=2900.0, n_acc_denom_beam1=1e6, kappa_acc=1.0, sigma_ln_kappa_acc=0.30, enabled=True)),
            tbl.JointBkgInput(b5=tbl.B5Input(n_sr_za_obs=1280.0, mu_sr_za_genie=1301.73, mu_sr_za_genie_sumw2=150.0, mu_sr_za_genie_rel_syst=0.06, n_acc_hits_beam1=0.0, n_acc_denom_beam1=1e6, kappa_acc=1.0, sigma_ln_kappa_acc=0.30, enabled=True)),
            tbl.JointBkgInput(b5=tbl.B5Input(n_sr_za_obs=1350.0, mu_sr_za_genie=1300.0, mu_sr_za_genie_sumw2=200.0, mu_sr_za_genie_rel_syst=0.05, n_acc_hits_emp_unp=25.0, n_acc_denom_emp_unp=2e5, kappa_acc=1.0, sigma_ln_kappa_acc=0.0, rate_mode="emp_unp", enabled=True)),
        ]
        m_b5_gpu, _, _ = tbl_gpu._pack_b5_models(b5_inps, zero_genie=False, device=self.device)
        b_test_np = np.array([0.0, 0.05, 0.25, 1.0, 5.0], dtype=np.float64)
        b_test_t = torch.from_numpy(np.tile(b_test_np, (len(b5_inps), 1))).to(device=self.device, dtype=torch.float64)
        d_b5_gpu, ne_b5_gpu = m_b5_gpu._acc_deviance_unshifted(b_test_t)
        d_b5_np = d_b5_gpu.cpu().numpy()
        ne_b5_np = ne_b5_gpu.cpu().numpy()
        for i, j_inp in enumerate(b5_inps):
            m_b5_cpu = tbl._B5Model(j_inp.b5, zero_genie=False)
            for j, bv in enumerate(b_test_np):
                dc, nec = m_b5_cpu._acc_deviance_unshifted(float(bv))
                self.assertLess(abs(float(d_b5_np[i, j]) - dc), 1e-11, f"b5_acc d[{i},{j}]")
                self.assertLess(abs(float(ne_b5_np[i, j]) - nec), 1e-11, f"b5_acc ne[{i},{j}]")

        # 3. _BatchedProductChannelModel Candidate 1 & 2 exact < 1e-11, Candidate 3 optimality dev_gpu <= dev_cpu + 1e-12
        edge_map = dict(tbl_gpu.build_edge_case_suite())
        for cname in ("edge04_b1_empty_single_cell", "edge05_b1_multi_populated_nosig", "edge08_b1_16_strata_pruning"):
            j_inp = edge_map[cname]
            m_gpu, _ = tbl_gpu._pack_product_models_b1([j_inp], zero_genie=False, device=self.device)
            m_cpu = tbl._build_b1_model(j_inp.b1, zero_genie=False)
            b_pts = np.linspace(m_cpu.B_hat, m_cpu.B_hat + max(1e-4, m_cpu.B_hat * 2.0), 15, dtype=np.float64)
            q_g, ne_g = m_gpu.profile_deviance(torch.from_numpy(b_pts).unsqueeze(0).to(device=self.device, dtype=torch.float64))
            for j, bv in enumerate(b_pts):
                qc, nec = m_cpu.profile_deviance(float(bv))
                self.assertLess(abs(float(q_g[0, j].item()) - qc), 1e-11, f"{cname} q[{j}]")
                self.assertLess(abs(float(ne_g[0, j].item()) - nec), 1e-11, f"{cname} ne[{j}]")

        cand3_inp = edge_map["edge06_b1_mixed_pop_empty_cand3"]
        m_c3_gpu, _ = tbl_gpu._pack_product_models_b1([cand3_inp], zero_genie=False, device=self.device)
        m_c3_cpu = tbl._build_b1_model(cand3_inp.b1, zero_genie=False)
        for m_val in (3e-5, 5e-5, 9e-5, 2e-4):
            dg, _ = m_c3_gpu._sum_deviance_for_M(torch.tensor([[m_val]], device=self.device, dtype=torch.float64))
            dc, _ = m_c3_cpu._sum_deviance_for_M(m_val)
            self.assertLessEqual(float(dg[0, 0].item()), dc + 1e-12, f"Cand3 GPU deviance must be <= CPU at M={m_val}")

        # 4. _min_plus_convolve_pair_torch vs tbl._min_plus_convolve_pair (n_grid=97 and n_grid=121)
        rng = np.random.default_rng(20261204)
        for n_g in (tbl_gpu.N_GRID_TOPO, tbl_gpu.N_GRID_JOINT):
            tables = tbl_gpu._get_conv_tables_torch(n_g, self.device)
            r1 = np.cumsum(rng.uniform(0.0, 0.08, size=(4, n_g)), axis=-1)
            r1[:, 0] = 0.0
            r2 = np.cumsum(rng.uniform(0.0, 0.08, size=(4, n_g)), axis=-1)
            r2[:, 0] = 0.0
            qc1 = rng.uniform(2.7, 4.6, size=(4, n_g))
            qc2 = rng.uniform(2.7, 4.6, size=(4, n_g))
            r_g, qc_g = tbl_gpu._min_plus_convolve_pair_torch(
                torch.from_numpy(r1).to(device=self.device, dtype=torch.float64),
                torch.from_numpy(qc1).to(device=self.device, dtype=torch.float64),
                torch.from_numpy(r2).to(device=self.device, dtype=torch.float64),
                torch.from_numpy(qc2).to(device=self.device, dtype=torch.float64),
                tables,
            )
            r_g_np, qc_g_np = r_g.cpu().numpy(), qc_g.cpu().numpy()
            for bi in range(4):
                rc, qcc = tbl._min_plus_convolve_pair(r1[bi], qc1[bi], r2[bi], qc2[bi])
                self.assertLess(float(np.max(np.abs(r_g_np[bi] - rc))), 1e-12, f"min_plus r n_g={n_g} b={bi}")
                self.assertLess(float(np.max(np.abs(qc_g_np[bi] - qcc))), 1e-12, f"min_plus qc n_g={n_g} b={bi}")

        # 5. _interp_unit_crossing_torch vs tbl._interp_unit_crossing (at_zero, interior, extrapolate)
        eg = np.tile(np.linspace(0.0, 10.0, 121, dtype=np.float64), (3, 1))
        rg = np.vstack([
            np.linspace(1.2, 5.0, 121, dtype=np.float64),   # at_zero
            np.linspace(0.0, 2.5, 121, dtype=np.float64),   # interior crossing
            np.linspace(0.0, 0.75, 121, dtype=np.float64),  # right-edge extrapolation
        ])
        bases = np.array([0.5, 1.25, 0.0], dtype=np.float64)
        cross_g = tbl_gpu._interp_unit_crossing_torch(
            torch.from_numpy(eg).to(device=self.device, dtype=torch.float64),
            torch.from_numpy(rg).to(device=self.device, dtype=torch.float64),
            torch.from_numpy(bases).to(device=self.device, dtype=torch.float64),
        ).cpu().numpy()
        for bi in range(3):
            cc = tbl._interp_unit_crossing(eg[bi], rg[bi], float(bases[bi]))
            self.assertLess(abs(float(cross_g[bi]) - cc), 1e-12, f"interp_unit_crossing[{bi}]")

        # 6. Direct (6 x 7) 121-pt shared-nuisance convolution parity on identical grids
        n_tn, n_tt, n_g = len(tbl_gpu.TN_VALS), len(tbl_gpu.TT_VALS), tbl_gpu.N_GRID_JOINT
        tables_j = tbl_gpu._get_conv_tables_torch(n_g, self.device)
        r_a = np.cumsum(rng.uniform(0.0, 0.04, size=(n_tn, n_tt, n_g)), axis=-1)
        r_b = np.cumsum(rng.uniform(0.0, 0.04, size=(n_tn, n_tt, n_g)), axis=-1)
        r_a[..., 0] = 0.0
        r_b[..., 0] = 0.0
        qc_a = rng.uniform(2.7, 4.6, size=(n_tn, n_tt, n_g))
        qc_b = rng.uniform(2.7, 4.6, size=(n_tn, n_tt, n_g))
        tn_arr = np.asarray(tbl_gpu.TN_VALS, dtype=np.float64)
        tt_arr = np.asarray(tbl_gpu.TT_VALS, dtype=np.float64)
        pen_np = (tn_arr[:, None] ** 2 + tt_arr[None, :] ** 2)[:, :, None]

        r_conv_g, qc_conv_g = tbl_gpu._min_plus_convolve_pair_torch(
            torch.from_numpy(r_a).to(device=self.device, dtype=torch.float64),
            torch.from_numpy(qc_a).to(device=self.device, dtype=torch.float64),
            torch.from_numpy(r_b).to(device=self.device, dtype=torch.float64),
            torch.from_numpy(qc_b).to(device=self.device, dtype=torch.float64),
            tables_j,
        )
        pen_t = torch.from_numpy(pen_np).to(device=self.device, dtype=torch.float64)
        best_r_gpu = torch.amin(r_conv_g + pen_t / torch.clamp(qc_conv_g, min=1e-12), dim=(0, 1)).cpu().numpy()

        best_r_cpu = np.full(n_g, 1e30, dtype=np.float64)
        for i_tn in range(n_tn):
            for i_tt in range(n_tt):
                rc, qcc = tbl._min_plus_convolve_pair(r_a[i_tn, i_tt], qc_a[i_tn, i_tt], r_b[i_tn, i_tt], qc_b[i_tn, i_tt])
                best_r_cpu = np.minimum(best_r_cpu, rc + pen_np[i_tn, i_tt, 0] / np.maximum(qcc, 1e-12))
        self.assertLess(float(np.max(np.abs(best_r_gpu - best_r_cpu))), 1e-11, "6x7 121-pt shared-nuisance convolution")

    def test_float64_dtype_enforcement(self) -> None:
        self.assertEqual(tbl_gpu.DTYPE, torch.float64)
        n = torch.tensor([0.0, 1.0, 12.0, 52.0], device=self.device, dtype=torch.float64)
        lam = torch.tensor([0.0, 2.3, 15.0, 60.0], device=self.device, dtype=torch.float64)
        dev = tbl_gpu._poisson_deviance_torch(n, lam)
        self.assertEqual(dev.dtype, torch.float64)
        self.assertEqual(dev.device.type, self.device.type)
        qc = tbl_gpu._q_garwood_critical_torch(n, 0.90)
        self.assertEqual(qc.dtype, torch.float64)
        self.assertEqual(qc.device.type, self.device.type)

    def test_exact_poisson_deviance_and_garwood_critical(self) -> None:
        n_vals = [0.0, 0.0, 0.0, 0.5, 1.0, 5.0, 52.0, 1000.0]
        lam_vals = [-1.0, 0.0, 2.302585, 0.0, 3.8897, 8.2, 58.2552, 1050.0]
        n_t = torch.tensor(n_vals, device=self.device, dtype=torch.float64)
        l_t = torch.tensor(lam_vals, device=self.device, dtype=torch.float64)
        d_gpu = tbl_gpu._poisson_deviance_torch(n_t, l_t).cpu().numpy()
        for nv, lv, dg in zip(n_vals, lam_vals, d_gpu):
            dc = tbl.poisson_deviance(nv, lv)
            self.assertAlmostEqual(float(dg), dc, delta=1e-12)

        for cl in (0.90, 0.95, tbl_gpu.CL_68):
            qc_gpu = tbl_gpu._q_garwood_critical_torch(n_t, cl).cpu().numpy()
            for nv, qg in zip(n_vals, qc_gpu):
                qc = tbl.q_garwood_critical(nv, cl)
                self.assertAlmostEqual(float(qg), qc, delta=1e-12)

        # Analytic min_pois_gauss_bg parity
        s_t = torch.tensor([0.0, 0.5, 2.0, 10.0, 0.0, 5.0, 8.0, 50.0], device=self.device, dtype=torch.float64)
        mu_t = torch.tensor([0.0, 1.2, 5.0, 0.0, 58.25, 10.0, 52.0, 900.0], device=self.device, dtype=torch.float64)
        sig_t = torch.tensor([0.0, 0.0, 1.5, 2.0, 4.5, 0.0, 3.2, 45.0], device=self.device, dtype=torch.float64)
        mg_gpu = tbl_gpu._min_pois_gauss_bg_torch(n_t, s_t, mu_t, sig_t).cpu().numpy()
        for i in range(len(n_vals)):
            mg_cpu = tbl._min_pois_gauss_bg(n_vals[i], float(s_t[i]), float(mu_t[i]), float(sig_t[i]))
            self.assertAlmostEqual(float(mg_gpu[i]), mg_cpu, delta=1e-11)

    def test_single_channel_profile_limits_exact(self) -> None:
        configs = [
            (0.0, 0.0, 0.0, 0.0, 1.0, 0.0),
            (0.0, 0.35, 0.14, 0.09, 25.0 / 2502.0, 0.35),
            (52.0, 58.2552, 0.0, 0.0, 10.778 / math.sqrt(52.0), 0.0),
            (18.0, 6.0, 0.7, 0.6, 1.5, 0.12),
            (40.0, 55.0, 1.4, 5.5, 1.5, 0.15),
            (5.0, 2.0, 0.5, 0.3, 0.0, 0.10),
        ]
        n_t = torch.tensor([c[0] for c in configs], device=self.device, dtype=torch.float64)
        mu_t = torch.tensor([c[1] for c in configs], device=self.device, dtype=torch.float64)
        ss_t = torch.tensor([c[2] for c in configs], device=self.device, dtype=torch.float64)
        sy_t = torch.tensor([c[3] for c in configs], device=self.device, dtype=torch.float64)
        tr_t = torch.tensor([c[4] for c in configs], device=self.device, dtype=torch.float64)
        st_t = torch.tensor([c[5] for c in configs], device=self.device, dtype=torch.float64)

        for cl in (0.90, 0.95):
            gpu_out = tbl_gpu.profile_poisson_excess_limit_batch_torch(n_t, mu_t, ss_t, sy_t, tr_t, st_t, cl=cl)
            for idx, (n_v, mu_v, ss_v, sy_v, tr_v, st_v) in enumerate(configs):
                cpu_out = tbl.profile_poisson_excess_limit(
                    n_obs=n_v, mu_bg=mu_v, sigma_bg_stat=ss_v, sigma_bg_syst=sy_v,
                    transfer=tr_v, sigma_ln_transfer=st_v, cl=cl,
                )
                for k, cv in cpu_out.items():
                    gv = float(gpu_out[k][idx].item())
                    self.assertTrue(math.isfinite(gv), f"single_channel idx={idx} cl={cl} key={k} non-finite")
                    scale = max(1.0, abs(cv), abs(gv))
                    rel = abs(cv - gv) / scale
                    # Frozen CPU `brentq(xtol=1e-7, rtol=1e-7)` can stop ~1e-8..1e-7 from exact root
                    # on UL, garwood_UL, zero_bg_UL, CLs_UL, and derived err_sym (from UL68);
                    # verify GPU's own root residual < 1e-10 whenever rel >= 1e-9!
                    brent_keys = ("UL", "garwood_UL", "err_sym", "zero_bg_UL", "CLs_UL")
                    if rel >= self.tol and k in brent_keys and tr_v > 0.0:
                        sig_b = math.hypot(ss_v, sy_v)
                        b_mle_gpu = float(gpu_out["central_mle"][idx].item())
                        f0 = float(tbl._min_pois_gauss_bg(n_v, 0.0, mu_v, sig_b)) if (n_v <= mu_v) else 0.0

                        def _q_lin(b_val: float, zero_bg: bool = False) -> float:
                            b_t = torch.tensor([b_val], device=self.device, dtype=torch.float64)
                            z1 = torch.zeros(1, device=self.device, dtype=torch.float64)
                            sb_t = z1 if zero_bg else torch.tensor([sig_b], device=self.device, dtype=torch.float64)
                            mu_arg = z1 if zero_bg else mu_t[idx : idx + 1]
                            return float(
                                tbl_gpu._profile_deviance_linear_channel_torch(
                                    b_t, n_t[idx : idx + 1], mu_arg, sb_t, tr_t[idx : idx + 1], st_t[idx : idx + 1]
                                )[0].item()
                            )

                        if k == "UL":
                            self.assertGreater(gv, b_mle_gpu, f"UL idx={idx} cl={cl}: expected gv > b_mle_gpu")
                            self.assertLess(abs((_q_lin(gv) - f0) - tbl.q_garwood_critical(n_v, cl)), 1e-10)
                        elif k == "garwood_UL":
                            q_crit_cl = tbl.q_garwood_critical(n_v, cl)
                            if gv > b_mle_gpu:
                                self.assertLess(abs(_q_lin(gv) - q_crit_cl), 1e-10)
                            else:
                                self.assertGreaterEqual(_q_lin(b_mle_gpu), q_crit_cl - 1e-10)
                        elif k == "err_sym":
                            ul68_gpu = b_mle_gpu + gv
                            self.assertGreater(ul68_gpu, b_mle_gpu, f"err_sym idx={idx} cl={cl}: expected ul68 > b_mle")
                            self.assertLess(abs((_q_lin(ul68_gpu) - f0) - tbl.q_garwood_critical(n_v, tbl_gpu.CL_68)), 1e-10)
                        elif k == "zero_bg_UL":
                            self.assertGreater(gv, n_v * tr_v, f"zero_bg_UL idx={idx} cl={cl}: expected gv > n*T")
                            self.assertLess(abs(_q_lin(gv, zero_bg=True) - tbl.q_garwood_critical(n_v, cl)), 1e-10)
                        elif k == "CLs_UL":
                            self.assertGreater(gv, b_mle_gpu, f"CLs_UL idx={idx} cl={cl}: expected gv > b_mle_gpu")
                            p_b_v = float(gpu_out["p_value_bg_only"][idx].item())
                            tgt_cls = min(0.999999999, 1.0 - (1.0 - cl) * max(p_b_v, 1e-12))
                            r_cls = abs(_q_lin(gv) - tbl.q_garwood_critical(n_v, tgt_cls))
                            r_ul = abs((_q_lin(gv) - f0) - tbl.q_garwood_critical(n_v, cl))
                            self.assertLess(min(r_cls, r_ul), 1e-10)
                        self.assertLess(rel, 2e-7, f"single_channel idx={idx} cl={cl} key={k}: cpu={cv:.12g}, gpu={gv:.12g}")
                    else:
                        self.assertLess(
                            rel,
                            self.tol,
                            f"single_channel idx={idx} cl={cl} key={k}: cpu={cv:.12g}, gpu={gv:.12g}",
                        )

    def test_all_20_edge_cases_exact_parity(self) -> None:
        edge_cases = tbl_gpu.build_edge_case_suite()
        self.assertEqual(len(edge_cases), 20)
        names = [nm for nm, _ in edge_cases]
        inps = [inp for _, inp in edge_cases]

        cpu_res = [tbl.evaluate_joint_background(inp, run_zero_genie=True) for inp in inps]
        gpu_res = tbl_gpu.evaluate_joint_background_batch(
            inps, device=self.device, batch_size=16, run_zero_genie=True
        )
        for nm, inp, cr, gr in zip(names, inps, cpu_res, gpu_res):
            self._assert_dict_parity(cr, gr, nm, inp=inp, tol=self.tol)

    def test_shared_nuisance_grid_variations(self) -> None:
        inps = []
        labels = []
        for g_corr in (0.0, 0.5, 0.8, 1.0):
            for t_corr in (0.0, 0.5, 1.0):
                labels.append(f"g{g_corr}_t{t_corr}")
                inps.append(tbl.JointBkgInput(
                    b1=tbl.B1Input(
                        strata=[tbl.B1StratumInput("s0", 1.5e7, 1e7, 4.0, 6.0)],
                        kappa=1.2, sigma_ln_kappa=0.20, c_t0=1.05, sigma_ln_c_t0=0.10, enabled=True,
                    ),
                    b2=tbl.B2Input(
                        n_sr_1hit_prompt_0=3.0, n_sr_1hit_prompt_1=1.0,
                        n_cr_1hit_prompt_0=3.0, n_cr_1hit_prompt_1=1.0,
                        n_tail0_single=4.0, n_tail1_single=2.0, n_tail_denom=5000.0, enabled=True,
                    ),
                    b3_2hit=tbl.B3ChannelInput(
                        n_cr_obs=6.0, mu_cr_genie=4.5, mu_cr_genie_sumw2=0.5,
                        genie_rel_syst=0.15, transfer=1.5, sigma_ln_transfer=0.15, enabled=True,
                    ),
                    b3_1hit=tbl.B3ChannelInput(
                        n_cr_obs=10.0, mu_cr_genie=12.5, mu_cr_genie_sumw2=1.2,
                        genie_rel_syst=0.15, transfer=1.5, sigma_ln_transfer=0.15, enabled=True,
                    ),
                    b4=tbl.B4Input(
                        n_edge_obs=1.0, mu_edge_genie=0.4, mu_edge_genie_sumw2=0.05,
                        genie_rel_syst=0.25, grazing_sr_za_bound=25.0, n_edge_denom=2502.0,
                        sigma_ln_transfer=0.35, enabled=True,
                    ),
                    b5=tbl.B5Input(
                        n_sr_za_obs=1290.0, mu_sr_za_genie=1305.0, mu_sr_za_genie_sumw2=100.0,
                        mu_sr_za_genie_rel_syst=0.06, n_acc_hits_beam1=250.0, n_acc_denom_beam1=1e5,
                        kappa_acc=1.0, sigma_ln_kappa_acc=0.25, enabled=True,
                    ),
                    genie_corr_frac=g_corr,
                    transfer_corr_frac=t_corr,
                ))

        cpu_res = [tbl.evaluate_joint_background(inp, run_zero_genie=True) for inp in inps]
        # Evaluate all 12 heterogeneous correlation settings in a single batch!
        gpu_res = tbl_gpu.evaluate_joint_background_batch(
            inps, device=self.device, batch_size=32, run_zero_genie=True
        )
        for lbl, inp, cr, gr in zip(labels, inps, cpu_res, gpu_res):
            self._assert_dict_parity(cr, gr, lbl, inp=inp, tol=self.tol)

    def test_batch_chunk_size_invariance(self) -> None:
        cases = [inp for _, inp in tbl_gpu.build_edge_case_suite()[:10]]
        r1 = tbl_gpu.evaluate_joint_background_batch(cases, device=self.device, batch_size=1, run_zero_genie=True)
        r4 = tbl_gpu.evaluate_joint_background_batch(cases, device=self.device, batch_size=4, run_zero_genie=True)
        r64 = tbl_gpu.evaluate_joint_background_batch(cases, device=self.device, batch_size=64, run_zero_genie=True)
        for i in range(len(cases)):
            self._assert_dict_parity(r1[i], r4[i], f"chunk_1_vs_4_{i}", tol=1e-12, strict_only=True)
            self._assert_dict_parity(r1[i], r64[i], f"chunk_1_vs_64_{i}", tol=1e-12, strict_only=True)

    def test_evaluate_wp_batch_from_counts_parity(self) -> None:
        kw_list = [
            {
                "allow_2hit": True, "allow_1hit": True,
                "b1_strata": [tbl.B1StratumInput("s0", 1e7, 5e6, 2.0, 3.0)],
                "n_cr_obs_2h": 7.0, "mu_cr_genie_2h": 2.3, "mu_cr_genie_2h_sumw2": 0.2,
                "n_cr_obs_1h": 40.0, "mu_cr_genie_1h": 42.4, "mu_cr_genie_1h_sumw2": 3.0,
                "transfer_sr_cr": 1.52, "sigma_ln_transfer": 0.15,
                "n_edge_obs": 0.0, "mu_edge_genie": 0.3, "n_edge_denom": 2502.0,
                "n_sr_za_obs": 1280.0, "mu_sr_za_genie": 1301.73,
                "n_acc_hits_beam1": 2900.0, "n_acc_denom_beam1": 1e6,
            },
            {
                "allow_2hit": False, "allow_1hit": True,
                "n_sr_1hit_prompt_0": 2.0, "n_cr_1hit_prompt_0": 10.0,
                "n_tail0_single": 0.0, "n_tail_denom": 1e5,
                "n_cr_obs_1h": 33.0, "mu_cr_genie_1h": 39.56, "mu_cr_genie_1h_sumw2": 2.1,
                "transfer_sr_cr": 1.52, "sigma_ln_transfer": 0.15,
                "n_edge_obs": 0.0, "n_edge_denom": 2502.0,
                "n_sr_za_obs": 1280.0, "mu_sr_za_genie": 1301.73,
                "n_acc_hits_beam1": 1500.0, "n_acc_denom_beam1": 1e6,
            },
        ]
        cpu_res = [tbl.evaluate_wp_from_counts(**kw, run_zero_genie=True) for kw in kw_list]
        gpu_res = tbl_gpu.evaluate_wp_batch_from_counts(kw_list, device=self.device, batch_size=8, run_zero_genie=True)
        j_inps = [tbl_gpu._wp_counts_kwargs_to_joint_input(kw) for kw in kw_list]
        for i, (inp, cr, gr) in enumerate(zip(j_inps, cpu_res, gpu_res)):
            self._assert_dict_parity(cr, gr, f"wp_counts_{i}", inp=inp, tol=self.tol)

    def test_stage219_t4_realistic_inputs_parity(self) -> None:
        t4_cases = tbl_gpu.load_stage219_t4_inputs(tbl_gpu.DEFAULT_T4_DIR)
        if not t4_cases:
            self.skipTest(f"Stage 219 T4 directory not found: {tbl_gpu.DEFAULT_T4_DIR}")
        names = [nm for nm, _ in t4_cases]
        inps = [inp for _, inp in t4_cases]
        cpu_res = [tbl.evaluate_joint_background(inp, run_zero_genie=True) for inp in inps]
        gpu_res = tbl_gpu.evaluate_joint_background_batch(
            inps, device=self.device, batch_size=32, run_zero_genie=True
        )
        for nm, inp, cr, gr in zip(names, inps, cpu_res, gpu_res):
            self._assert_dict_parity(cr, gr, nm, inp=inp, tol=self.tol)

    def test_neyman_coverage_smoke_and_vram(self) -> None:
        cov = tbl_gpu.run_neyman_coverage_benchmark(
            mu_grid=(0.0, 0.25),
            n_toys=120,
            device=self.device,
            batch_size=64,
            seed=20261204,
            cpu_ref_toys=5,
            run_zero_genie=False,
        )
        self.assertTrue(cov["vram_under_4gb"], f"Peak VRAM exceeded 4 GB: {cov['peak_vram_allocated_mb']} MB")
        self.assertEqual(len(cov["rows"]), 2)
        for r in cov["rows"]:
            self.assertGreaterEqual(r["median_UL95"], r["median_UL90"])
            self.assertGreaterEqual(r["cov90"], 0.85, f"Low 90% coverage at mu={r['mu_B_true']}: {r['cov90']}")
            self.assertGreaterEqual(r["cov95"], 0.90, f"Low 95% coverage at mu={r['mu_B_true']}: {r['cov95']}")

    def test_native_special_functions_accuracy(self) -> None:
        """Verify C++17 FP64 special functions against SciPy (< 1e-13) across [1, 1e8]."""
        if not tbl_fast.native_available():
            self.skipTest("Native C++17 library libtiming_bkg_likelihood.so unavailable.")

        rc, max_self_err, n_checks = tbl_fast.special_selftest_native()
        self.assertEqual(rc, 0, f"tbl_special_selftest failed: max_err={max_self_err:.3e}, n={n_checks}")
        self.assertGreater(n_checks, 100)
        self.assertLess(max_self_err, 1e-12)

        # 1. ndtri
        p_norm = np.array(
            [1e-9, 1e-6, 1e-3, 0.02425, 0.1, 0.25, 0.5, 0.75, 0.8413447460685429,
             0.90, 0.95, 0.97575, 0.999, 1.0 - 1e-6, 1.0 - 1e-9],
            dtype=np.float64,
        )
        z_cpp = tbl_fast.eval_special_native(2, np.zeros_like(p_norm), p_norm)
        z_ref = special.ndtri(p_norm)
        rel_z = np.max(np.abs(z_cpp - z_ref) / np.maximum(1.0, np.abs(z_ref)))
        self.assertLess(float(rel_z), 1e-14, f"ndtri max rel err {rel_z:.3e}")

        # 2. gammainc_p, gammaincc_q, gammaincinv, q_garwood_critical across small, boundary, large a
        a_grid = [1.0, 1.5, 2.0, 10.0, 53.0, 499.0, 500.0, 1001.0, 1281.0, 1291.0, 2901.0, 11605.0, 1.314e6 + 1.0, 1e8 + 1.0]
        p_grid = [0.01, 0.5, 0.8413447460685429, 0.90, 0.95, 0.999, 0.999999999]
        a_pairs, p_pairs = np.meshgrid(a_grid, p_grid, indexing="ij")
        a_flat = a_pairs.ravel()
        p_flat = p_pairs.ravel()

        x_cpp = tbl_fast.eval_special_native(3, a_flat, p_flat)
        x_ref = special.gammaincinv(a_flat, p_flat)
        rel_inv = np.max(np.abs(x_cpp - x_ref) / np.maximum(1.0, np.abs(x_ref)))
        self.assertLess(float(rel_inv), 1e-13, f"gammaincinv max rel err {rel_inv:.3e}")

        p_cpp = tbl_fast.eval_special_native(0, a_flat, x_ref)
        p_ref = special.gammainc(a_flat, x_ref)
        self.assertLess(float(np.max(np.abs(p_cpp - p_ref))), 1e-13)

        q_cpp = tbl_fast.eval_special_native(1, a_flat, x_ref)
        q_ref = special.gammaincc(a_flat, x_ref)
        rel_q = np.max(np.abs(q_cpp - q_ref) / np.maximum(1e-12, np.abs(q_ref)))
        self.assertLess(float(rel_q), 1e-12, f"gammaincc_q max rel err {rel_q:.3e}")

        # 3. q_garwood_critical (compare vs cancellation-free SciPy ref < 1e-13 AND vs frozen tbl within FP64 floor)
        n_eff_arr = np.array([0.0, 0.25, 1.0, 5.0, 52.0, 499.0, 500.0, 1280.0, 1290.0, 2900.0, 11604.0, 1.314e6], dtype=np.float64)
        eps_f64 = float(np.finfo(np.float64).eps)
        for cl in (tbl_gpu.CL_68, tbl_gpu.CL_90, tbl_gpu.CL_95):
            cl_arr = np.full_like(n_eff_arr, cl)
            qc_cpp = tbl_fast.eval_special_native(4, n_eff_arr, cl_arr)
            lam_u = special.gammaincinv(n_eff_arr + 1.0, cl)
            z_sq = float(special.ndtri(cl) ** 2)
            qc_exact = np.empty_like(n_eff_arr)
            for idx_n, (nv, lv) in enumerate(zip(n_eff_arr, lam_u)):
                if nv == 0.0:
                    qv = 2.0 * float(lv)
                else:
                    d_v = (float(lv) - float(nv)) / float(nv)
                    if abs(d_v) < 1e-3:
                        poly = (
                            (((((((-1.0 / 9.0) * d_v + 1.0 / 8.0) * d_v - 1.0 / 7.0) * d_v + 1.0 / 6.0) * d_v
                                - 1.0 / 5.0) * d_v + 1.0 / 4.0) * d_v - 1.0 / 3.0) * d_v + 0.5
                        )
                        qv = 2.0 * float(nv) * (d_v * d_v * poly)
                    else:
                        qv = 2.0 * float(nv) * (d_v - math.log1p(d_v))
                qc_exact[idx_n] = max(qv, z_sq)
            rel_exact = np.max(np.abs(qc_cpp - qc_exact) / np.maximum(1.0, np.abs(qc_exact)))
            # At n_eff = 1.314e6, d = (lam_u - n)/n ~ 1.4e-3 has condition number ~2/d ~ 1400,
            # so a 1-ULP (~2.2e-16) rounding difference in gammaincinv propagates to ~2.1e-13.
            self.assertLess(float(rel_exact), 5e-13, f"q_garwood_critical(cl={cl}) exact rel err {rel_exact:.3e}")

            qc_tbl = np.array([tbl.q_garwood_critical(float(v), cl) for v in n_eff_arr], dtype=np.float64)
            for nv, q_c, q_t in zip(n_eff_arr, qc_cpp, qc_tbl):
                tol_tbl = max(1e-13, 4.0 * eps_f64 * float(nv))
                rel_t = abs(float(q_c) - float(q_t)) / max(1.0, abs(float(q_t)))
                self.assertLess(
                    rel_t, tol_tbl, f"q_garwood_critical(n={nv}, cl={cl}) vs frozen tbl rel err {rel_t:.3e}"
                )

        # 4. poisson_cdf_rounded
        n_cdf = np.array([0.0, 0.0, 1.0, 5.0, 52.0, 500.0, 1280.0], dtype=np.float64)
        mu_cdf = np.array([0.1, 2.5, 1.5, 8.0, 58.2552, 510.0, 1301.73], dtype=np.float64)
        cdf_cpp = tbl_fast.eval_special_native(6, n_cdf, mu_cdf)
        cdf_ref = stats.poisson.cdf(np.rint(n_cdf).astype(np.int64), mu_cdf)
        self.assertLess(float(np.max(np.abs(cdf_cpp - cdf_ref))), 1e-13)

    def _build_t5_large_strata_case(self) -> tbl.JointBkgInput:
        """Build a 175-strata (7 periods x 5 r x 5 Q) B1 case matching Stage T5 production scale."""
        strata = [
            tbl.B1StratumInput(
                label=f"p{ip}_r{ir}_q{iq}",
                n_sr_prompt=5e6 * (1.0 + 0.1 * ip + 0.05 * ir),
                n_cr_prompt=3e6 * (1.0 + 0.08 * ip + 0.07 * iq),
                n_cr_tail0=float((ip + ir + iq) % 4),
                n_cr_tail1=float((2 * ip + ir + 3 * iq) % 5),
            )
            for ip in range(7)
            for ir in range(5)
            for iq in range(5)
        ]
        return tbl.JointBkgInput(
            b1=tbl.B1Input(
                strata=strata, kappa=1.318, sigma_ln_kappa=0.2515,
                c_t0=1.05, sigma_ln_c_t0=0.12, genie_rel_syst=0.15, enabled=True,
            ),
            b2=tbl.B2Input(
                n_sr_1hit_prompt_0=3.0, n_sr_1hit_prompt_1=1.0,
                n_cr_1hit_prompt_0=5.0, n_cr_1hit_prompt_1=2.0,
                n_tail0_single=2.0, n_tail1_single=1.0, n_tail_denom=2e4, enabled=True,
            ),
            b3_2hit=tbl.B3ChannelInput(
                n_cr_obs=6.0, mu_cr_genie=4.2, mu_cr_genie_sumw2=0.4,
                genie_rel_syst=0.15, transfer=1.52, sigma_ln_transfer=0.15, enabled=True,
            ),
            b3_1hit=tbl.B3ChannelInput(
                n_cr_obs=12.0, mu_cr_genie=14.0, mu_cr_genie_sumw2=1.1,
                genie_rel_syst=0.15, transfer=1.52, sigma_ln_transfer=0.15, enabled=True,
            ),
            b4=tbl.B4Input(
                n_edge_obs=0.0, mu_edge_genie=0.25, mu_edge_genie_sumw2=0.02,
                grazing_sr_za_bound=25.0, n_edge_denom=2502.0, sigma_ln_transfer=0.35, enabled=True,
            ),
            b5=tbl.B5Input(
                n_sr_za_obs=1280.0, mu_sr_za_genie=1301.73, mu_sr_za_genie_sumw2=150.0,
                mu_sr_za_genie_rel_syst=0.06, n_acc_hits_beam1=2500.0, n_acc_denom_beam1=1e6,
                kappa_acc=1.0, sigma_ln_kappa_acc=0.30, enabled=True,
            ),
            genie_corr_frac=0.80,
            transfer_corr_frac=0.50,
        )

    def test_native_cpu_backend_parity(self) -> None:
        """Verify native C++17 OpenMP backend vs frozen CPU oracle AND vs torch (< 1e-10)."""
        if not tbl_fast.native_available():
            self.skipTest("Native C++17 library libtiming_bkg_likelihood.so unavailable.")

        edge_cases = tbl_gpu.build_edge_case_suite()
        t4_cases = tbl_gpu.load_stage219_t4_inputs(tbl_gpu.DEFAULT_T4_DIR)
        t5_case = [("t5_175_strata", self._build_t5_large_strata_case())]
        all_cases = t4_cases + edge_cases + t5_case
        names = [nm for nm, _ in all_cases]
        inps = [inp for _, inp in all_cases]

        cpu_res = [tbl.evaluate_joint_background(inp, run_zero_genie=True) for inp in inps]
        nat_res = tbl_gpu.evaluate_joint_background_batch(
            inps, device="cpu", run_zero_genie=True, backend="native"
        )
        # Avoid 16x dense strata padding of legacy torch on the 175-strata T5 case
        torch_res = tbl_gpu.evaluate_joint_background_batch(
            inps[:-1], device="cpu", batch_size=16, run_zero_genie=True, backend="torch"
        ) + tbl_gpu.evaluate_joint_background_batch(
            inps[-1:], device="cpu", batch_size=1, run_zero_genie=True, backend="torch"
        )

        cand3_cases = {"edge06_b1_mixed_pop_empty_cand3", "t5_175_strata"}
        b5_direct_cases = {"edge14_b5_direct_pos_emp_unp"}
        for nm, inp, cr, nr, tr in zip(names, inps, cpu_res, nat_res, torch_res):
            self._assert_dict_parity(cr, nr, f"native_vs_oracle:{nm}", inp=inp, tol=self.tol)
            if nm in b5_direct_cases:
                torch_tol = 5e-6
            elif nm in cand3_cases:
                torch_tol = 1e-7
            else:
                torch_tol = 1e-10
            self._assert_dict_parity(tr, nr, f"native_vs_torch:{nm}", tol=torch_tol, strict_only=True)

    def test_cupy_cuda_backend_parity_and_native_agreement(self) -> None:
        """Verify CuPy RawKernel CUDA backend vs oracle AND direct < 1e-11 parity vs native CPU."""
        if not (tbl_fast.cupy_available() and tbl_fast._load_cupy_kernels() is not None):
            self.skipTest("CuPy CUDA RawKernel unavailable on this host.")

        edge_cases = tbl_gpu.build_edge_case_suite()
        t4_cases = tbl_gpu.load_stage219_t4_inputs(tbl_gpu.DEFAULT_T4_DIR)
        t5_case = [("t5_175_strata", self._build_t5_large_strata_case())]
        all_cases = t4_cases + edge_cases + t5_case
        names = [nm for nm, _ in all_cases]
        inps = [inp for _, inp in all_cases]

        tbl_fast.reset_cupy_vram_stats()
        cupy_res = tbl_gpu.evaluate_joint_background_batch(
            inps, device="cuda", run_zero_genie=True, backend="cupy"
        )
        alloc_mb, resv_mb = tbl_fast.get_last_cupy_vram_mb()
        self.assertLess(alloc_mb, 100.0, f"CuPy allocated VRAM unexpectedly high: {alloc_mb:.2f} MB")
        self.assertLess(resv_mb, 256.0, f"CuPy reserved VRAM unexpectedly high: {resv_mb:.2f} MB")

        cpu_res = [tbl.evaluate_joint_background(inp, run_zero_genie=True) for inp in inps]
        for nm, inp, cr, gr in zip(names, inps, cpu_res, cupy_res):
            self._assert_dict_parity(cr, gr, f"cupy_vs_oracle:{nm}", inp=inp, tol=self.tol)

        if tbl_fast.native_available():
            nat_res = tbl_gpu.evaluate_joint_background_batch(
                inps, device="cpu", run_zero_genie=True, backend="native"
            )
            for nm, nr, gr in zip(names, nat_res, cupy_res):
                self._assert_dict_parity(nr, gr, f"cupy_vs_native:{nm}", tol=1e-11, strict_only=True)

            # Also verify GPU special-function kernel matches native CPU to < 1e-14
            a_test = np.array([1.0, 2.0, 53.0, 499.0, 500.0, 11605.0, 1.314e6 + 1.0], dtype=np.float64)
            p_test = np.full_like(a_test, 0.90)
            inv_gpu = tbl_fast.eval_special_cupy(3, a_test, p_test)
            inv_cpu = tbl_fast.eval_special_native(3, a_test, p_test)
            rel_d = np.max(np.abs(inv_gpu - inv_cpu) / np.maximum(1.0, np.abs(inv_cpu)))
            self.assertLess(float(rel_d), 1e-14, f"CuPy vs native gammaincinv diff {rel_d:.3e}")

            n_cdf = np.array([0.0, 1.0, 52.0, 500.0, 1280.0], dtype=np.float64)
            mu_cdf = np.array([0.1, 1.5, 58.2552, 510.0, 1301.73], dtype=np.float64)
            cdf_gpu = tbl_fast.eval_special_cupy(6, n_cdf, mu_cdf)
            cdf_cpu = tbl_fast.eval_special_native(6, n_cdf, mu_cdf)
            self.assertLess(float(np.max(np.abs(cdf_gpu - cdf_cpu))), 1e-14)

        # Neyman coverage smoke test on CuPy RawKernel
        cov = tbl_gpu.run_neyman_coverage_benchmark(
            mu_grid=(0.0, 0.25),
            n_toys=120,
            device="cuda",
            seed=20261204,
            cpu_ref_toys=2,
            run_zero_genie=False,
            backend="cupy",
        )
        self.assertEqual(cov["backend"], "cupy")
        self.assertLess(cov["peak_vram_allocated_mb"], 40.0)
        self.assertGreaterEqual(cov["min_cov90"], 0.85)
        self.assertGreaterEqual(cov["min_cov95"], 0.90)

    def test_backend_resolution_rules(self) -> None:
        """Verify explicit and auto backend resolution rules."""
        b_torch, _ = tbl_gpu.resolve_execution_backend("torch", "cpu")
        self.assertEqual(b_torch, "torch")
        if tbl_fast.native_available():
            b_nat, dev_nat = tbl_gpu.resolve_execution_backend("native", "cpu")
            self.assertEqual(b_nat, "native")
            self.assertEqual(dev_nat.type, "cpu")
            b_auto_cpu, _ = tbl_gpu.resolve_execution_backend("auto", "cpu")
            self.assertEqual(b_auto_cpu, "native")
        with self.assertRaises(ValueError):
            tbl_gpu.resolve_execution_backend("invalid_backend", "cpu")


if __name__ == "__main__":
    # Parse --device cleanly before forwarding remaining arguments to unittest.main
    filtered_argv = [sys.argv[0]]
    idx = 1
    while idx < len(sys.argv):
        arg = sys.argv[idx]
        if arg == "--device" and idx + 1 < len(sys.argv):
            TEST_DEVICE_REQUEST = sys.argv[idx + 1]
            idx += 2
        elif arg.startswith("--device="):
            TEST_DEVICE_REQUEST = arg.split("=", 1)[1]
            idx += 1
        else:
            filtered_argv.append(arg)
            idx += 1
    unittest.main(argv=filtered_argv, verbosity=2)
