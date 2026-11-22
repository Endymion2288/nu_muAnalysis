#!/usr/bin/env python3
"""
Unit, adversarial, and frequentist toy-MC coverage tests for
`timing_bkg_likelihood.py` (Stage 218 AUDIT-002 & AUDIT-010).

Verifies:
  1. Exact reproduction of Stage 218 Audit-002's B3 UL90 = 6.37 / UL95 = 10.85
     and zero-GENIE UL90 = 93.44 on (n=52, mu=58.2339, B1_CR=0.0213, T=10.778/sqrt(52)).
  2. Frequentist coverage >= 90% / 95% in Poisson toy MC across zero-count,
     small-count, nuisance-dominated, B1 product-cell, B5 unclipped Zone-A,
     and full 6-component joint B_tot regimes.
  3. Zero 1-hit/2-hit cancellation (1-hit GENIE overprediction never masks a 2-hit excess)
     and zero B2/B3_1hit or B1/B3_2hit double-counting.
  4. Never-zero empty-cell bounds for B1, B2, B4, and unclipped B5.
  5. Exact 18 ns bin-edge enforcement vs the Stage 218 16-22 ns bug regression test.
  6. VetoGm physical coverage map, uncovered-azimuth infinite-bound honesty, and exact
     Clopper-Pearson bounds (3/3 -> 46.42% 90% lower bound; 0/2502 -> 0.023007).
  7. Zero-added-muon-background Pareto frontier & honest budget failure reporting.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import timing_bkg_likelihood as tbl


class TestExactBinSlicingAnd18nsBug(unittest.TestCase):
    """Regression tests for the Stage 218 16-22 ns bin-slicing bug."""

    def test_old_coarse_edges_reject_18ns(self) -> None:
        old_edges = np.array(
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 22.0],
            dtype=np.float64,
        )
        # Old code did np.searchsorted(edges, 18.0, side='left') -> index of 22.0,
        # silently including a 21 ns synthetic event!
        with self.assertRaises(ValueError):
            tbl.slice_histogram_exact(old_edges, 4.0, 18.0)

    def test_aligned_0p5ns_edges_exclude_21ns_event(self) -> None:
        # New scanner edges: 0.25 ns in [0, 8], 0.5 ns in [8, 25]
        aligned_edges = np.concatenate([
            np.arange(0.0, 8.0, 0.25),
            np.arange(8.0, 25.5, 0.5),
        ])
        dt_events = np.array([3.9, 4.1, 10.2, 17.9, 18.1, 21.0, float("nan")], dtype=np.float64)
        hist_vals, _ = np.histogram(dt_events[np.isfinite(dt_events)], bins=aligned_edges)

        # Exact histogram integration over [4.0, 18.0)
        hist_count = float(tbl.integrate_hist_exact(hist_vals, aligned_edges, 4.0, 18.0))
        # Exact event-level inequality
        ev_mask = tbl.evaluate_exact_window_mask(dt_events, 4.0, 18.0)
        ev_count = int(np.count_nonzero(ev_mask))

        # Only 4.1, 10.2, 17.9 pass; 18.1 and 21.0 MUST be excluded!
        self.assertEqual(ev_count, 3)
        self.assertAlmostEqual(hist_count, 3.0, places=9)
        self.assertFalse(bool(ev_mask[4]))  # 18.1 ns excluded
        self.assertFalse(bool(ev_mask[5]))  # 21.0 ns excluded
        self.assertFalse(bool(ev_mask[6]))  # NaN excluded


class TestAudit002ExactReproduction(unittest.TestCase):
    """Exact reproduction of Stage 218 Audit-002 numbers."""

    def test_audit002_b3_old_n52_reproduction(self) -> None:
        n_cr = 52.0
        mu_nu = 58.2339
        b1_cr = 0.0213
        transfer = 10.778 / math.sqrt(n_cr)

        r90 = tbl.profile_poisson_excess_limit(
            n_obs=n_cr,
            mu_bg=mu_nu + b1_cr,
            sigma_bg_stat=0.0,
            sigma_bg_syst=0.0,
            transfer=transfer,
            sigma_ln_transfer=0.0,
            cl=0.90,
        )
        r95 = tbl.profile_poisson_excess_limit(
            n_obs=n_cr,
            mu_bg=mu_nu + b1_cr,
            sigma_bg_stat=0.0,
            sigma_bg_syst=0.0,
            transfer=transfer,
            sigma_ln_transfer=0.0,
            cl=0.95,
        )
        # Stage 218 lines 80 & 445-453: UL90 = 6.3709, UL95 = 10.8519, zero-GENIE = 93.44, p = 0.2282
        self.assertAlmostEqual(r90["garwood_UL"], 6.3709, delta=0.01)
        self.assertAlmostEqual(r95["garwood_UL"], 10.8519, delta=0.01)
        self.assertAlmostEqual(r90["zero_bg_UL"], 93.4408, delta=0.02)
        self.assertAlmostEqual(r90["p_value_bg_only"], 0.2282, delta=0.001)
        # Constrained profile UL and CLs UL are strictly >= Garwood UL on downward fluctuations
        self.assertGreater(r90["UL"], r90["garwood_UL"])
        self.assertGreater(r90["CLs_UL"], r90["UL"])
        # Raw unclipped excess is negative, never silently hidden
        self.assertLess(r90["central_unclipped"], 0.0)
        self.assertEqual(r90["central_mle"], 0.0)

    def test_zero_count_exact_garwood(self) -> None:
        r90 = tbl.profile_poisson_excess_limit(n_obs=0, mu_bg=0.0, transfer=1.0, cl=0.90)
        r95 = tbl.profile_poisson_excess_limit(n_obs=0, mu_bg=0.0, transfer=1.0, cl=0.95)
        self.assertAlmostEqual(r90["UL"], -math.log(0.10), places=5)
        self.assertAlmostEqual(r95["UL"], -math.log(0.05), places=5)


class TestMutualExclusivityAndNoCancellation(unittest.TestCase):
    """Verify no 1-hit/2-hit cancellation, no B2/B3 double-counting, and no zero-error empty cells."""

    def test_1hit_overprediction_cannot_cancel_2hit_excess(self) -> None:
        # 1-hit has strong GENIE overprediction (40 obs vs 55 GENIE -> -15 excess)
        # 2-hit has real positive muon excess (18 obs vs 6 GENIE -> +12 excess)
        # Naive sum would see 58 vs 61 -> clipped to 0!
        res = tbl.evaluate_wp_from_counts(
            allow_2hit=True,
            allow_1hit=True,
            n_cr_obs_2h=18.0,
            mu_cr_genie_2h=6.0,
            mu_cr_genie_2h_sumw2=0.5,
            n_cr_obs_1h=40.0,
            mu_cr_genie_1h=55.0,
            mu_cr_genie_1h_sumw2=2.0,
            transfer_sr_cr=1.5,
            sigma_ln_transfer=0.10,
            genie_rel_syst=0.10,
        )
        # B3_2hit central MUST be ~12 * 1.5 = 18.0, NEVER cancelled to 0 by 1-hit!
        self.assertAlmostEqual(res["B3_2hit_central"], 18.0, delta=0.1)
        self.assertAlmostEqual(res["B3_1hit_central"], 0.0, places=6)
        self.assertLess(res["B3_1hit_unclipped_raw"], -20.0)
        self.assertGreaterEqual(res["B_tot_central"], 18.0 - 0.1)
        self.assertGreater(res["B_tot_UL90"], 25.0)

    def test_no_b2_b3_1hit_double_counting(self) -> None:
        # Construct pure 1-hit case where B2 explains ALL CR 1-hit delayed events:
        # Suppose SR has 10 prompt 1-hit, CR has 10 prompt 1-hit, single-layer tail rate = 0.5,
        # so B2_SR = 5.0 and B2_CR = 5.0, and n_cr_obs_1h = 5 with mu_cr_genie_1h = 0.
        # Because B2_CR = 5.0 is subtracted inside n_cr_obs_1h, B3_1hit_central MUST be 0 (not 5 * T)!
        res = tbl.evaluate_wp_from_counts(
            allow_2hit=False,
            allow_1hit=True,
            n_sr_1hit_prompt_0=10.0,
            n_sr_1hit_prompt_1=0.0,
            n_cr_1hit_prompt_0=10.0,
            n_cr_1hit_prompt_1=0.0,
            n_tail0_single=500.0,
            n_tail1_single=0.0,
            n_tail_denom=1000.0,
            n_cr_obs_1h=5.0,
            mu_cr_genie_1h=0.0,
            transfer_sr_cr=1.5,
            sigma_ln_transfer=0.0,
            n_edge_obs=0.0,
            n_edge_denom=2502.0,
            n_sr_za_obs=100.0,
            mu_sr_za_genie=100.0,
            n_acc_hits_beam1=0.0,
            n_acc_denom_beam1=1e6,
        )
        self.assertAlmostEqual(res["B2_central"], 5.0, delta=0.05)
        self.assertAlmostEqual(res["B2_CR"], 5.0, delta=0.05)
        self.assertAlmostEqual(res["B3_1hit_central"], 0.0, delta=0.05)
        # Coupled B_1hit central is 5.0 (NOT 5.0 + 7.5 = 12.5!)
        self.assertAlmostEqual(res["B_1hit_central"], 5.0, delta=0.05)

    def test_empty_cells_and_unclipped_b5_never_zero_ul(self) -> None:
        # Empty B1 cells (n_tail0 = n_tail1 = 0), empty B2, empty B4, and n_sr_za < mu_sr_za (old B5=0+-0!)
        res = tbl.evaluate_wp_from_counts(
            allow_2hit=True,
            allow_1hit=True,
            b1_strata=[
                tbl.B1StratumInput("s0", n_sr_prompt=1e7, n_cr_prompt=5e6, n_cr_tail0=0.0, n_cr_tail1=0.0),
            ],
            b1_kappa=1.0,
            b1_sigma_ln_kappa=0.25,
            b1_c_t0=1.05,
            b1_sigma_ln_c_t0=0.15,
            n_sr_1hit_prompt_0=0.0,
            n_sr_1hit_prompt_1=0.0,
            n_tail0_single=0.0,
            n_tail1_single=0.0,
            n_tail_denom=1e7,
            n_cr_obs_2h=0.0,
            mu_cr_genie_2h=0.0,
            n_cr_obs_1h=0.0,
            mu_cr_genie_1h=0.0,
            transfer_sr_cr=1.5,
            n_edge_obs=0.0,
            n_edge_denom=2502.0,
            n_sr_za_obs=1280.0,
            mu_sr_za_genie=1301.73,
            mu_sr_za_genie_rel_syst=0.06,
            n_acc_hits_beam1=2900.0,
            n_acc_denom_beam1=1_000_000.0,
        )
        # B1 empty cell MUST have strictly positive UL90 > 0 (exact AM-GM Garwood bound!)
        self.assertEqual(res["B1_central"], 0.0)
        self.assertGreater(res["B1_UL90"], 0.0)
        self.assertGreater(res["B1_UL95"], res["B1_UL90"])
        # B2 empty cell MUST have strictly positive UL90 > 0
        self.assertGreater(res["B2_UL90"], 0.0)
        # B4 0/2502 MUST have UL90 >= 0.023
        self.assertGreaterEqual(res["B4_UL90"], 0.023)
        # B5 with n_za=1280 < mu_za=1301.73 MUST NOT freeze N_S0_mu to 0 with zero error!
        self.assertEqual(res["B5_central"], 0.0)
        self.assertGreater(res["N_S0_mu_UL90"], 80.0)
        self.assertGreater(res["B5_UL90"], 0.20)
        # Total UL90 must exceed every single component UL90
        self.assertGreaterEqual(res["B_tot_UL90"], res["B3_2hit_UL90"] - 1e-3)
        self.assertGreater(res["B_tot_UL95"], res["B_tot_UL90"])


class TestFrequentistToyCoverage(unittest.TestCase):
    """Toy MC verification of >= 90% and >= 95% frequentist coverage across regimes."""

    def test_single_channel_coverage_zero_small_large(self) -> None:
        rng = np.random.default_rng(20261120)
        scenarios = [
            ("zero_boundary", 0.0, 0.0, 0.0, 1.5, 0.0, 400),
            ("small_pure", 1.2, 0.0, 0.0, 1.5, 0.0, 400),
            ("small_with_bg_nuis", 2.0, 6.2, 1.0, 1.5, 0.12, 350),
            ("downfluct_regime", 0.0, 52.0, 4.0, 1.5, 0.10, 350),
            ("moderate_signal", 12.0, 52.0, 4.0, 1.5, 0.10, 350),
        ]
        for label, b_true, mu_b, sig_b, T, sig_T, ntoys in scenarios:
            hit90 = 0
            hit95 = 0
            for _ in range(ntoys):
                b_m = max(0.0, rng.normal(mu_b, sig_b)) if sig_b > 0 else mu_b
                T_m = T * math.exp(rng.normal(0.0, sig_T)) if sig_T > 0 else T
                n_obs = int(rng.poisson(mu_b + b_true / T))
                r90 = tbl.profile_poisson_excess_limit(
                    n_obs=n_obs, mu_bg=b_m, sigma_bg_stat=sig_b, transfer=T_m, sigma_ln_transfer=sig_T, cl=0.90
                )
                r95 = tbl.profile_poisson_excess_limit(
                    n_obs=n_obs, mu_bg=b_m, sigma_bg_stat=sig_b, transfer=T_m, sigma_ln_transfer=sig_T, cl=0.95
                )
                if r90["UL"] >= b_true - 1e-9:
                    hit90 += 1
                if r95["UL"] >= b_true - 1e-9:
                    hit95 += 1
            cov90 = hit90 / ntoys
            cov95 = hit95 / ntoys
            # Allow 2.5-sigma binomial MC margin below nominal (for n=350, SE(0.90)=0.016, SE(0.95)=0.012)
            self.assertGreaterEqual(cov90, 0.87, f"{label}: 90% coverage too low ({cov90:.3f})")
            self.assertGreaterEqual(cov95, 0.925, f"{label}: 95% coverage too low ({cov95:.3f})")

    def test_b1_product_poisson_coverage_including_empty_cells(self) -> None:
        rng = np.random.default_rng(1337)
        # True single-layer tail means (lam0, lam1) -> true B1 = a * lam0 * lam1
        n_sr = 1.5e7
        n_cr = 1.0e7
        a_coeff = n_sr / (n_cr * n_cr)
        for lam0_true, lam1_true in [(0.0, 0.0), (0.8, 0.8), (3.0, 0.5), (4.0, 6.0)]:
            b1_true = a_coeff * lam0_true * lam1_true
            ntoys = 300
            hit90 = 0
            hit95 = 0
            for _ in range(ntoys):
                n0 = int(rng.poisson(lam0_true))
                n1 = int(rng.poisson(lam1_true))
                m = tbl._build_b1_model(
                    tbl.B1Input(
                        strata=[tbl.B1StratumInput("s", n_sr, n_cr, n0, n1)],
                        kappa=1.0,
                        sigma_ln_kappa=0.0,
                        c_t0=1.0,
                        sigma_ln_c_t0=0.0,
                    )
                )
                lim = m.evaluate_limits()
                if lim["UL90"] >= b1_true - 1e-12:
                    hit90 += 1
                if lim["UL95"] >= b1_true - 1e-12:
                    hit95 += 1
            cov90 = hit90 / ntoys
            cov95 = hit95 / ntoys
            self.assertGreaterEqual(cov90, 0.87, f"B1 ({lam0_true},{lam1_true}) 90% cov={cov90:.3f}")
            self.assertGreaterEqual(cov95, 0.925, f"B1 ({lam0_true},{lam1_true}) 95% cov={cov95:.3f}")

    def test_joint_6component_btot_coverage(self) -> None:
        rng = np.random.default_rng(98765)
        # True components: B1=0.05, B2=0.01, B3_2h=2.0, B3_1h=1.0, B4=0.01, B5=0.15 => B_tot=3.22
        T_cr = 1.5
        T_edge = 25.0 / 2502.0
        n_sr_p, n_cr_p = 1.5e7, 1.0e7
        lam_b1 = math.sqrt(0.05 / (n_sr_p / (n_cr_p * n_cr_p)))
        b1_cr_true = (n_cr_p / n_sr_p) * 0.05
        # B2: N_sr_1h = 5, p_tail = 0.002 -> B2 = 0.01
        n_sr_1h_true = 5.0
        p_tail_true = 0.002
        den_tail = 10000.0
        b2_cr_true = 5.0 * p_tail_true
        # B5: N_za_mu = 50, p_acc = 0.003 -> B5 = 0.15
        n_za_mu_true = 50.0
        mu_za_true = 1300.0
        p_acc_true = 0.003
        den_acc = 100000.0
        b_tot_true = 0.05 + 0.01 + 2.0 + 1.0 + 0.01 + 0.15

        ntoys = 120
        hit90 = 0
        hit95 = 0
        for _ in range(ntoys):
            t0 = int(rng.poisson(lam_b1))
            t1 = int(rng.poisson(lam_b1))
            sr_1h0 = int(rng.poisson(n_sr_1h_true))
            tail0_s = int(rng.poisson(den_tail * p_tail_true))
            n_cr_2h = int(rng.poisson(5.0 + b1_cr_true + 2.0 / T_cr))
            n_cr_1h = int(rng.poisson(12.0 + b2_cr_true + 1.0 / T_cr))
            n_edge = int(rng.poisson(0.01 / T_edge))
            n_za = int(rng.poisson(mu_za_true + n_za_mu_true))
            n_acc = int(rng.poisson(den_acc * p_acc_true))

            res = tbl.evaluate_wp_from_counts(
                allow_2hit=True,
                allow_1hit=True,
                b1_strata=[tbl.B1StratumInput("s0", n_sr_p, n_cr_p, t0, t1)],
                b1_kappa=1.0,
                b1_sigma_ln_kappa=0.05,
                b1_c_t0=1.0,
                b1_sigma_ln_c_t0=0.05,
                n_sr_1hit_prompt_0=sr_1h0,
                n_cr_1hit_prompt_0=5.0,
                n_tail0_single=tail0_s,
                n_tail_denom=den_tail,
                n_cr_obs_2h=n_cr_2h,
                mu_cr_genie_2h=5.0,
                n_cr_obs_1h=n_cr_1h,
                mu_cr_genie_1h=12.0,
                transfer_sr_cr=T_cr,
                sigma_ln_transfer=0.05,
                genie_rel_syst=0.05,
                n_edge_obs=n_edge,
                n_edge_denom=2502.0,
                grazing_sr_za_bound=25.0,
                sigma_ln_transfer_edge=0.10,
                n_sr_za_obs=n_za,
                mu_sr_za_genie=mu_za_true,
                mu_sr_za_genie_rel_syst=0.03,
                n_acc_hits_beam1=n_acc,
                n_acc_denom_beam1=den_acc,
                run_zero_genie=False,
            )
            if res["B_tot_UL90"] >= b_tot_true - 1e-6:
                hit90 += 1
            if res["B_tot_UL95"] >= b_tot_true - 1e-6:
                hit95 += 1

        cov90 = hit90 / ntoys
        cov95 = hit95 / ntoys
        self.assertGreaterEqual(cov90, 0.88, f"Joint 6-component 90% coverage too low ({cov90:.3f})")
        self.assertGreaterEqual(cov95, 0.93, f"Joint 6-component 95% coverage too low ({cov95:.3f})")


class TestVetoGmCoverageAndAudit010(unittest.TestCase):
    """Verify VetoGm physical coverage, uncovered azimuth accounting, and Clopper-Pearson bounds."""

    def test_vetogm_uncovered_azimuth_and_clopper_pearson(self) -> None:
        # Build synthetic 2D VetoNu map [-200, 200] x [-200, 200] mm
        # Place VetoGm0 ONLY on +x rim (x > 110, |y| < 90) at 40% efficiency,
        # and VetoGm1 ONLY on +y rim (y > 110, |x| < 90) at 12% efficiency.
        # Leave -x and -y completely uncovered (eps_phi = 0)!
        edges = np.linspace(-200.0, 200.0, 81)
        xc = 0.5 * (edges[:-1] + edges[1:])
        XX, YY = np.meshgrid(xc, xc, indexing="ij")
        h2_den = np.full_like(XX, 100.0)
        m_gm0 = (XX > 110.0) & (np.abs(YY) < 90.0)
        m_gm1 = (YY > 110.0) & (np.abs(XX) < 90.0)
        h2_gm0 = np.where(m_gm0, 40.0, 0.0)
        h2_gm1 = np.where(m_gm1, 12.0, 0.0)
        h2_gma = np.where(m_gm0 & m_gm1, 47.2, h2_gm0 + h2_gm1)

        out = tbl.evaluate_vetogm_b4_coverage(
            h2_denom=h2_den,
            h2_gm0=h2_gm0,
            h2_gm1=h2_gm1,
            h2_gmany=h2_gma,
            xedges=edges,
            yedges=edges,
            lumi_live_gm_fb=95.0,
            lumi_total_active_fb=333.46,
            n_edge_vn_run3_total=2502,
            n_edge_vn_run3_wp=0,
            n_edge_gm_intime_live=0,
            n_halo_wp_total=15,
            n_halo_wp_tagged=3,
            n_halo_wp_intime=3,
        )

        # 1. Exact Clopper-Pearson 3/3 90% one-sided lower bound = 0.10^(1/3) = 0.464159!
        self.assertAlmostEqual(out["halo_intime_cond_lo90"], 0.10 ** (1.0 / 3.0), places=5)
        # 2. 3/15 tagging efficiency = 0.20, 90% 2-sided CI strictly contains 0.20
        self.assertAlmostEqual(out["halo_total_tag_eff"], 0.20, places=6)
        self.assertLess(out["halo_total_tag_ci90"][0], 0.20)
        self.assertGreater(out["halo_total_tag_ci90"][1], 0.20)
        # 3. Direct CR-EdgeVN Garwood 90% UL = -ln(0.1)*25/2502 = 0.023007 (Stage 218 line 128!)
        self.assertAlmostEqual(out["edge_vn_direct_garwood_UL90"], -math.log(0.10) * 25.0 / 2502.0, places=6)
        # 4. Uncovered azimuth MUST be >= 50% and VetoGm-only bound on uncovered sector MUST be +inf!
        self.assertGreaterEqual(out["f_uncovered_azimuth_geom"], 0.50)
        self.assertTrue(math.isinf(out["vetogm_uncovered_sector_only_UL90"]))
        # 5. Covered-sector conservative bound > nominal bound (due to 46.4% lower bound on timing check!)
        self.assertGreater(out["vetogm_covered_sector_cons_UL90"], out["vetogm_covered_sector_nom_UL90"])
        # 6. Combined CR-EdgeVN + transfer nuisance bound is finite and >= fixed-transfer Garwood bound
        self.assertTrue(math.isfinite(out["b4_combined_UL90"]))
        self.assertGreaterEqual(out["b4_combined_UL90"], out["edge_vn_direct_garwood_UL90"])


class TestZeroMuonFrontierAndOddsRatio(unittest.TestCase):
    """Verify Pareto frontier gating on B_tot_UL90 and odds-ratio kappa estimation."""

    def test_frontier_gates_on_ul90_not_clipped_central(self) -> None:
        rows = [
            # Old WP_Primary lookalike: tiny clipped central (0.027) but huge UL90 (12.5)!
            {"name": "WP_ClippedIllusion", "B_tot_central": 0.027, "B_tot_UL90": 12.5, "B_tot_UL95": 16.0, "S_rec_336fb": 72.9, "dominant_ul90_component": "B3_1hit"},
            # Tighter WP genuinely meeting UL90 <= 0.50 budget
            {"name": "WP_ZeroMuon", "B_tot_central": 0.010, "B_tot_UL90": 0.42, "B_tot_UL95": 0.65, "S_rec_336fb": 48.0, "dominant_ul90_component": "B5"},
            # Dominated point (worse UL90 AND worse S_rec than WP_ZeroMuon)
            {"name": "WP_Dominated", "B_tot_central": 0.005, "B_tot_UL90": 0.48, "B_tot_UL95": 0.72, "S_rec_336fb": 40.0, "dominant_ul90_component": "B5"},
        ]
        fr = tbl.select_zero_muon_frontier(rows, ul90_budget=0.50)
        self.assertTrue(fr["meets_budget"])
        self.assertEqual(fr["best_in_budget"]["name"], "WP_ZeroMuon")
        pareto_names = [r["name"] for r in fr["pareto_frontier"]]
        self.assertEqual(pareto_names, ["WP_ZeroMuon", "WP_ClippedIllusion"])

        # Tight budget that NO WP meets -> MUST honestly return meets_budget=False!
        fr_imp = tbl.select_zero_muon_frontier(rows, ul90_budget=0.10)
        self.assertFalse(fr_imp["meets_budget"])
        self.assertIsNone(fr_imp["best_in_budget"])
        self.assertEqual(fr_imp["min_ul90_candidate"]["name"], "WP_ZeroMuon")
        self.assertEqual(fr_imp["bottleneck_component"], "B5")

    def test_odds_ratio_kappa_estimation(self) -> None:
        # Independent 2x2 table: N_D = 1e6, N_B = 1000, N_C = 1000, N_A = 1 => kappa = 1
        k_ind = tbl.estimate_odds_ratio_kappa(1, 1000, 1000, 1_000_000)
        self.assertAlmostEqual(k_ind["kappa_hat"], 1.0, places=4)
        self.assertGreater(k_ind["kappa_UL90"], 3.0)
        # Empty A cell: N_A = 0 must STILL give positive finite sigma and UL90!
        k_zero = tbl.estimate_odds_ratio_kappa(0, 1000, 1000, 1_000_000)
        self.assertGreater(k_zero["sigma_ln_kappa_total"], 0.0)
        self.assertGreater(k_zero["kappa_UL90"], 2.0)


class TestT4EstimatorUnifiedLogic(unittest.TestCase):
    """Verify Stage T4 unified period boundary, #12 reduced-charge state machine, nonfinite, & blinding."""

    def setUp(self) -> None:
        import estimate_timing_bkg_abcd as t4
        self.t4 = t4

    def test_period_boundary_14000_unified(self) -> None:
        self.assertEqual(self.t4._period_for_run(9999), "2022")
        self.assertEqual(self.t4._period_for_run(12500), "2023")
        self.assertEqual(self.t4._period_for_run(13500), "2023")
        self.assertEqual(self.t4._period_for_run(13999), "2023")
        self.assertEqual(self.t4._period_for_run(14000), "2024_preCaloNu")
        self.assertEqual(self.t4._period_for_run(16000), "2024_CaloNu")
        self.assertEqual(self.t4._period_for_run(19500), "2025")
        self.assertEqual(self.t4._period_for_run(22000), "2026")

    def test_reduced_charge_state_machine_all_eras_and_aux_missing(self) -> None:
        # 11 canonical #12 edge cases:
        # 0: valid red=10, raw=50 -> Zone A (True)
        # 1: valid red=35, raw=50 -> Zone B (False)
        # 2: exact-zero bug red=0, raw=80 -> raw fallback (80<40 False)
        # 3: true zero red=0, raw=5 -> valid red (0<30 True)
        # 4: small neg baseline red=-2.5, raw=50 -> Zone A (True)
        # 5: sentinel red=-1.0, raw=25 -> raw fallback (25<40 True)
        # 6: sentinel red=-1.0, raw=55 -> raw fallback (55<40 False)
        # 7: AuxMissingKey red=-99999.0, raw=10 -> FAIL-CLOSED (False!)
        # 8: NaN raw -> FAIL-CLOSED (False!)
        # 9: NaN red, raw=25 -> raw fallback (25<40 True)
        # 10: status WAVEFORM_MISSING (128), raw=10, red=5 -> FAIL-CLOSED (False!)
        q_raw = np.array([50.0, 50.0, 80.0, 5.0, 50.0, 25.0, 55.0, 10.0, np.nan, 25.0, 10.0])
        q_red = np.array([10.0, 35.0, 0.0, 0.0, -2.5, -1.0, -1.0, -99999.0, 5.0, np.nan, 5.0])
        use_red = np.ones(11, dtype=bool)
        vn_st = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 128], dtype=np.int32)
        za = self.t4._layer_zone_a_mask(q_raw, q_red, use_red, vn_st)
        expected = np.array([True, False, False, True, True, True, False, False, False, True, False])
        np.testing.assert_array_equal(za, expected)

    def test_s1_masks_18ns_exact_nan_fail_closed_and_station_guard(self) -> None:
        n = 5
        te = {
            "run": np.full(n, 16000, dtype=np.int32),
            "flags": np.full(n, self.t4.FLAG_HAS_REDQ | self.t4.FLAG_DOWN_OK | self.t4.FLAG_VN0_VALID | self.t4.FLAG_VN1_VALID, dtype=np.uint32),
            "t0_down": np.zeros(n, dtype=np.float64),
            "q0_raw": np.array([100.0, 100.0, np.nan, 100.0, 100.0]),
            "q1_raw": np.array([100.0, 100.0, 100.0, 100.0, 100.0]),
            "q0_red": np.array([80.0, 80.0, 80.0, 80.0, 80.0]),
            "q1_red": np.array([80.0, 80.0, 80.0, 80.0, 80.0]),
            "dt0": np.array([6.0, 21.0, 6.0, 6.0, 6.0]),
            "dt1": np.array([6.0, 21.0, 6.0, 6.0, 6.0]),
            "w0": np.array([8.0, 8.0, 8.0, np.nan, 8.0]),
            "w1": np.array([8.0, 8.0, 8.0, 8.0, 8.0]),
            "dchi2_back": np.full(n, 40.0),
            "pull0": np.full(n, 6.0),
            "pull1": np.full(n, 6.0),
            "passes_station_guard": np.array([1, 1, 1, 1, 0], dtype=np.int32),
            "unwrap_anomaly": np.array([0, 0, 0, 0, 0], dtype=np.int32),
        }
        # Default require_station_guard=True must reject event 4 without explicit kwarg!
        m = self.t4._s1_s2_masks(te, use_raw40=False, t2=4.0, t1=3.0, wmax=16.0, t_max=18.0, q2hit_max=180.0)
        # Event 0 passes; event 1 fails 18 ns (dt=21); event 2 fails NaN q0_raw; event 3 fails NaN w0; event 4 fails station guard!
        np.testing.assert_array_equal(m["s1_2"], np.array([True, False, False, False, False]))
        # Unwrap anomaly also rejected by default station guard (event 0 rejected; event 4 now has guard=1 -> passes):
        te_unw = dict(te, passes_station_guard=np.ones(n, dtype=np.int32), unwrap_anomaly=np.array([1, 0, 0, 0, 0], dtype=np.int32))
        m_unw = self.t4._s1_s2_masks(te_unw, use_raw40=False, t2=4.0, t1=3.0, wmax=16.0, t_max=18.0, q2hit_max=180.0)
        np.testing.assert_array_equal(m_unw["s1_2"], np.array([False, False, False, False, True]))

    def test_blinding_leak_detector_catches_nan_and_delayed_sr_zoneb(self) -> None:
        te_leak = {
            "run": np.array([20000], dtype=np.int32),
            "region": np.array([self.t4.REG_KIN_SR], dtype=np.int32),
            "flags": np.array([self.t4.FLAG_HAS_REDQ], dtype=np.uint32),
            "q0_raw": np.array([np.nan]),
            "q1_raw": np.array([5.0]),
            "q0_red": np.array([5.0]),
            "q1_red": np.array([5.0]),
            "dt0": np.array([5.0]),
            "dt1": np.array([0.0]),
        }
        with self.assertRaises(RuntimeError):
            self.t4._assert_zero_blinding_leak(te_leak, {}, "synthetic_leak.root")

    def test_empty_abcd_cell_never_zero_error(self) -> None:
        pred, err = self.t4._abcd_pred_err(0.0, 0.0, 1e6)
        self.assertEqual(pred, 0.0)
        self.assertGreater(err, 0.0)


class TestT6AuditAndPhase1Reconciliation(unittest.TestCase):
    """Verify Stage T6 strict VetoGm status, dynamic EOS probe, +34% vs +5.60% reconciliation, and real gates."""

    def setUp(self) -> None:
        import analyze_timing_t6 as t6
        self.t6 = t6

    def test_vetogm_status_rejects_bit16_and_bit2_on_timing_allows_bit4_on_charge(self) -> None:
        # Events: 0=clean(0), 1=Dig2(512), 2=GFIT_FAILED(16), 3=SECONDARY(2), 4=OVERFLOW(4), 5=MISSING(128), 6=neg(-1)
        st0 = np.array([0, 512, 16, 2, 4, 128, -1], dtype=np.int32)
        st1 = np.full(7, 128, dtype=np.int32)
        q0 = np.full(7, 50.0)
        q1 = np.zeros(7)
        dt0 = np.full(7, -49.0)
        dt1 = np.full(7, np.nan)
        gq0, _, it0, _, _, _ = self.t6.compute_vetogm_hit_masks(st0, st1, q0, q1, dt0, dt1, -49.0, -51.0, 3.0)
        # Charge tag allows 0, 512, 16, 2, 4 (all non-fatal); rejects 128, -1
        np.testing.assert_array_equal(gq0, np.array([True, True, True, True, True, False, False]))
        # Timing tag passes ONLY 0 and 512 (rejects 16 GFIT_FAILED, 2 SECONDARY, 4 OVERFLOW, 128, -1)!
        np.testing.assert_array_equal(it0, np.array([True, True, False, False, False, False, False]))

    def test_dynamic_eos_mc_probe_not_hardcoded(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "mc22").mkdir()
            (p / "mc24").mkdir()
            res_no = self.t6.probe_eos_mc_availability((str(p),))
            self.assertFalse(res_no["has_mc25"])
            self.assertFalse(res_no["has_mc26"])
            self.assertEqual(res_no["status"], "NOT_PRESENT_ON_PROBED_EOS_ROOTS")
            (p / "mc25").mkdir()
            res_p = self.t6.probe_eos_mc_availability((str(p),))
            self.assertTrue(res_p["has_mc25"])
            self.assertEqual(res_p["status"], "PARTIAL_PRESENT")
            (p / "mc26").mkdir()
            res_both = self.t6.probe_eos_mc_availability((str(p),))
            self.assertTrue(res_both["has_mc25"] and res_both["has_mc26"])
            self.assertEqual(res_both["status"], "BOTH_PRESENT")

    def test_phase1_projection_reconciles_5p60pct_vs_34pct_and_gates_never_hardcoded(self) -> None:
        # Exact archived Stage T5 WP_Primary figures (S0=1301.732, S_rec=72.8816 -> +5.5988%, NOT +34%!)
        mock_t5 = {
            "lumi_total_fb": 335.9197,
            "S0_signal_genie": 1301.732,
            "frozen_metrics": [
                {"label": "WP_Primary", "S_rec": 72.8816, "B_tot": 0.027, "B_tot_UL90": 16.7, "B_tot_UL95": 20.5, "B_tot_zero_genie_UL90": 95.0},
            ],
        }
        proj = self.t6.build_phase1_projection(mock_t5, lumi_active_fb=333.4591, lumi_total_fb=335.9197, phase1_fraction=0.10)
        self.assertTrue(proj["available"])
        wp = proj["working_points"][0]
        self.assertAlmostEqual(wp["rel_gain_over_S0_pct"], 5.5988, places=3)
        self.assertAlmostEqual(wp["S_rec_phase1_10pct"], 72.8816 * (33.34591 / 335.9197), places=3)

        # Gate checks MUST dynamically report INSUFFICIENT_STATISTICS, PARTIAL_COVERAGE_ONLY, and FAIL (NEVER hardcoded PASS!)
        gates = self.t6.evaluate_t6_gate_checks(
            sr_zoneb_leaked=0,
            missing_active_runs=[],
            sr_zonea_clean6_pvalue=0.45,
            halo_timing_cp90_lo=0.10 ** (1.0 / 3.0),  # 3/3 = 46.4%
            halo_n_tagged=3,
            f_uncovered_azimuth_geom=0.75,
            phase1_proj=proj,
            mc_probe={"has_mc25": False, "has_mc26": False, "campaigns_found": ["mc22", "mc24"]},
            zero_muon_ul90_budget=0.50,
        )
        self.assertEqual(gates["blinding_zero_leak"]["status"], "PASS")
        self.assertEqual(gates["vetogm_halo_timing_positive_control"]["status"], "INSUFFICIENT_STATISTICS")
        self.assertEqual(gates["vetogm_azimuthal_coverage"]["status"], "PARTIAL_COVERAGE_ONLY")
        self.assertEqual(gates["zero_muon_bkg_ul90_standard"]["status"], "FAIL")

        # Blinding leak MUST trigger FAIL immediately
        gates_bad = self.t6.evaluate_t6_gate_checks(
            sr_zoneb_leaked=1,
            missing_active_runs=[20001],
            sr_zonea_clean6_pvalue=0.01,
            halo_timing_cp90_lo=0.90,
            halo_n_tagged=30,
            f_uncovered_azimuth_geom=0.0,
            phase1_proj=proj,
            mc_probe={"has_mc25": True, "has_mc26": True, "campaigns_found": ["mc25", "mc26"]},
        )
        self.assertEqual(gates_bad["blinding_zero_leak"]["status"], "FAIL")
        self.assertEqual(gates_bad["manifest_active_run_coverage"]["status"], "FAIL")
        self.assertEqual(gates_bad["sr_zonea_clean6_raw40_closure"]["status"], "FAIL")

    def test_b5_has_direct_zero_genie_monotone_upper(self) -> None:
        """Verify B5 with nc_direct_transfer > 0 & n_nc_direct_sr_zb == 0 preserves B_tot_zero_genie_UL90 >= B_tot_UL90."""
        for n_acc in (0.0, 1280.0):
            inp = tbl.JointBkgInput(
                b1=tbl.B1Input(enabled=False),
                b2=tbl.B2Input(enabled=False),
                b3_2hit=tbl.B3ChannelInput(enabled=False),
                b3_1hit=tbl.B3ChannelInput(enabled=False),
                b4=tbl.B4Input(enabled=False),
                b5=tbl.B5Input(
                    n_sr_za_obs=1200.0,
                    mu_sr_za_genie=1280.0,
                    mu_sr_za_genie_sumw2=400.0,
                    mu_sr_za_genie_rel_syst=0.06,
                    n_acc_hits_beam1=n_acc,
                    n_acc_denom_beam1=5.0e8,
                    n_nc_direct_sr_zb=0.0,
                    nc_direct_transfer=42.3793,
                    kappa_acc=1.0,
                    sigma_ln_kappa_acc=0.30,
                    rate_mode="beam1_conservative",
                    enabled=True,
                ),
            )
            res = tbl.evaluate_joint_background(inp)
            b5_zg = tbl._B5Model(inp.b5, zero_genie=True).evaluate_limits()
            self.assertGreaterEqual(res["B_tot_zero_genie_UL90"], res["B_tot_UL90"] - 1e-6, f"n_acc={n_acc}")
            self.assertGreaterEqual(b5_zg["UL90"], res["components"]["B5"]["UL90"] - 1e-6, f"n_acc={n_acc}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
