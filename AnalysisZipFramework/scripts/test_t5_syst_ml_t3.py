#!/usr/bin/env python3
"""
Comprehensive Unit & Adversarial Verification Suite for Stage T5/T3 Post-Audit Fixes:
  1) AUDIT-007 Part A: F7 unified parent-key lookup (200094/200164 + Stage 199 NPZ) & PYTHONHASHSEED invariance
  2) AUDIT-007 Part B: S3 matched delayed support counterexample (AUC=0.50), true 2000x/100x weights, & 5x4 Nested CV
  3) AUDIT-008: 30-bin covariance symmetry <1e-10, PSD, no `+1` hack, Fisher vs profiled-NLL <1%, paired bootstrap, & toys
  4) AUDIT-011 & P2 & #10/#12: CaloNu s0015 vs master_dev separation, LOS +12.3 mm lock, fail-closed nonfinite,
     18 ns exact slice, and Stage 218 B3 UL90=6.37 / UL95=10.85 / zero-sub UL90=93.44 benchmark
  5) AUDIT-009: T3 ancestry conservation (linked + inferred + unmatched == total) & --mode self-test
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import uproot

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import optimize_freeze_t5 as t5  # noqa: E402
import analyze_t3_backward_hadrons as t3  # noqa: E402


STAGE199_DIR = (
    REPO_ROOT / "ntuples/energy_ml_stage199"
    if (REPO_ROOT / "ntuples/energy_ml_stage199/split.npz").exists()
    else Path("/eos/home-x/xcheng/FASER/nu_muAnalysis/ntuples/energy_ml_stage199")
)
EOS_PHYS_200094 = Path("/eos/experiment/fasernu-data0/faser/sim/mc24/genie/200094/phy/s0014/FaserMC-MC24_Genie_24_xing_angle_wo_caloNu_epos_k-200094-00000-00009-s0014-PHYS.root")
EOS_PHYS_200164 = Path("/eos/experiment/fasernu-data0/faser/sim/mc24/genie/200164/phy/master_dev/FaserMC-MC24_Genie_24_xing_angle_wo_caloNu_epos_k_FTFP_INCLXX-200164-00000-00009-master_dev-PHYS.root")
T3_PILOT_ROOT = Path("/afs/cern.ch/user/x/xcheng/.gemini/antigravity-cli/brain/faf353d8-f5d1-40f0-a2a4-d17c790836e6/scratch/t3_pilot_4runs.root")
_T3_BIN_ENV = os.environ.get("NU_MU_T3_BINARY", "").strip()
T3_BINARY = (
    (Path(_T3_BIN_ENV) if Path(_T3_BIN_ENV).is_absolute() else (REPO_ROOT / _T3_BIN_ENV))
    if _T3_BIN_ENV
    else (REPO_ROOT / "build/t3_genie_hits_scanner")
)
TIMING_CALIB_DIR = REPO_ROOT / "AnalysisZipFramework/config/timing_calib"


def _make_synthetic_events(
    n: int,
    *,
    run: int = 200094,
    region: int = t5.REG_KIN_SR,
    flags: int = (t5.FLAG_HAS_REDQ | t5.FLAG_DOWN_OK | t5.FLAG_VN0_VALID | t5.FLAG_VN1_VALID | t5.FLAG_PASS_NOM_SR),
    seed: int = 12345,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "run": np.full(n, run, dtype=np.int32),
        "eventID": np.arange(1, n + 1, dtype=np.int64),
        "region": np.full(n, region, dtype=np.int32),
        "is_prompt_sub": np.zeros(n, dtype=np.int32),
        "flags": np.full(n, flags, dtype=np.int32),
        "q0_raw": rng.uniform(50.0, 120.0, size=n),
        "q1_raw": rng.uniform(50.0, 120.0, size=n),
        "q0_red": rng.uniform(50.0, 120.0, size=n),
        "q1_red": rng.uniform(50.0, 120.0, size=n),
        "dt0": rng.uniform(3.0, 12.0, size=n),
        "dt1": rng.uniform(3.0, 12.0, size=n),
        "sig_dt0": rng.uniform(0.3, 0.7, size=n),
        "sig_dt1": rng.uniform(0.3, 0.7, size=n),
        "w0": rng.uniform(3.0, 10.0, size=n),
        "w1": rng.uniform(3.0, 10.0, size=n),
        "chi2_ndof_down": rng.uniform(0.5, 4.0, size=n),
        "t0_down": rng.normal(0.0, 0.4, size=n),
        "pull0": rng.uniform(5.0, 15.0, size=n),
        "pull1": rng.uniform(5.0, 15.0, size=n),
        "dchi2_back": rng.uniform(30.0, 100.0, size=n),
        "r_vn": rng.uniform(10.0, 110.0, size=n),
        "pz0_gev": rng.uniform(150.0, 1200.0, size=n),
        "p0_gev": rng.uniform(150.0, 1200.0, size=n),
        "theta_mrad": rng.uniform(1.0, 20.0, size=n),
    }


class TestT5SystMlT3(unittest.TestCase):
    # ------------------------------------------------------------------
    # (1) AUDIT-007 Part A: F7 Parent-Key Leakage & PYTHONHASHSEED
    # ------------------------------------------------------------------
    def test_01_f7_parent_key_zero_overlap_and_hashseed_invariance(self) -> None:
        self.assertTrue(STAGE199_DIR.exists(), f"Missing Stage 199 dir: {STAGE199_DIR}")
        geom_cf_eid_map, inc_role_map = t5.load_stage199_parent_maps(STAGE199_DIR)

        # Load permanent EOS MC24 GENIE PHYS 200094 & 200164 events (no /tmp dependency)
        self.assertTrue(EOS_PHYS_200094.exists(), f"Missing EOS PHYS 200094: {EOS_PHYS_200094}")
        self.assertTrue(EOS_PHYS_200164.exists(), f"Missing EOS PHYS 200164: {EOS_PHYS_200164}")
        runs_l, eids_l, inc_l = [], [], []
        for rnum, ppath in [(200094, EOS_PHYS_200094), (200164, EOS_PHYS_200164)]:
            with uproot.open(ppath) as f:
                a = f["nt"].arrays(["eventID", "truth_pdg", "truth_px", "truth_py", "truth_pz"], library="ak")
            pdg0 = np.asarray(a["truth_pdg"][:, 0], dtype=np.int64)
            px0 = np.asarray(a["truth_px"][:, 0], dtype=np.float64)
            py0 = np.asarray(a["truth_py"][:, 0], dtype=np.float64)
            pz0 = np.asarray(a["truth_pz"][:, 0], dtype=np.float64)
            eid = np.asarray(a["eventID"], dtype=np.int64)
            ok = (np.abs(pdg0) == 14) & (pz0 > 50000.0)
            n_ok = int(np.count_nonzero(ok))
            runs_l.append(np.full(n_ok, rnum, dtype=np.int64))
            eids_l.append(eid[ok])
            inc_l.append(np.column_stack([pdg0[ok], px0[ok], py0[ok], pz0[ok]]))

        # Verify the old Stage 216 bug WOULD leak >=7 pairs when cf_eid ignores geom and G4Alt skips inc_map
        with np.load(STAGE199_DIR / "split.npz", allow_pickle=False) as sp, \
             np.load(STAGE199_DIR / "input.npz", allow_pickle=False) as inp:
            old_cf_map = dict(zip(zip(inp["canonical_flux"].astype(str).tolist(), sp["eventID"].astype(np.int64).tolist()), sp["role"].astype(np.int8).tolist()))
            old_inc_map = dict(zip(map(tuple, np.round(inp["incoming"].astype(np.float32), 2).tolist()), sp["role"].astype(np.int8).tolist()))
        r94_inc_tr = set()
        for eid, iv in zip(eids_l[0].tolist(), np.round(inc_l[0].astype(np.float32), 2).tolist()):
            r_old = old_cf_map.get(("epos_k", eid), 0) or old_inc_map.get(tuple(iv), 0)
            if r_old == 1:
                r94_inc_tr.add((eid, tuple(iv)))
        leaked_old = 0
        for eid, iv in zip(eids_l[1].tolist(), np.round(inc_l[1].astype(np.float32), 2).tolist()):
            r_g4_old = old_cf_map.get(("epos_k", eid), 3)
            if r_g4_old == 3 and (eid, tuple(iv)) in r94_inc_tr:
                leaked_old += 1
        self.assertGreaterEqual(leaked_old, 7, f"Expected >=7 leaked pairs under old bug, got {leaked_old}")

        runs = np.concatenate(runs_l)
        eids = np.concatenate(eids_l)
        inc4 = np.vstack(inc_l)

        # Unified 3-step parent-key lookup MUST achieve ZERO cross-split overlap and exercise Step-2 inc4
        res = t5.assign_f7_parent_roles(
            runs=runs, event_ids=eids, incoming_4vec=inc4,
            cf_eid_role_map=geom_cf_eid_map, inc_role_map=inc_role_map,
            assert_zero_overlap=True,
        )
        self.assertEqual(res["key_overlap_count"], 0)
        self.assertEqual(res["inc_overlap_count"], 0)
        self.assertGreater(res["source_counts"]["step2_inc4"], 0)
        self.assertTrue(np.any(res["roles"] == 3))
        self.assertTrue(np.any(res["roles"] == 1))

        # CaloNu geometry group separation in parent lookup (200139 s0015 vs 200172 master_dev)
        self.assertEqual(t5.run_to_geom_group(200139), "2024_CaloNu_s0015")
        self.assertEqual(t5.run_to_geom_group(200172), "2024_CaloNu_master_dev")
        calonu_res = t5.assign_f7_parent_roles(
            runs=np.array([200139, 200172], dtype=np.int64),
            event_ids=np.array([8800001, 8800001], dtype=np.int64),
            incoming_4vec=np.array([[14, 1.0, 2.0, 300000.0], [14, 1.0, 2.0, 300000.0]], dtype=np.float32),
            cf_eid_role_map={}, inc_role_map={}, assert_zero_overlap=True,
        )
        self.assertEqual(int(calonu_res["roles"][0]), int(calonu_res["roles"][1]))
        self.assertEqual(calonu_res["inc_overlap_count"], 0)

        # PYTHONHASHSEED invariance test on Step-3 SHA256 fallback
        script_snippet = (
            "import sys, numpy as np; "
            f"sys.path.insert(0, {str(SCRIPT_DIR)!r}); "
            "import optimize_freeze_t5 as t5; "
            "r = np.array([200094, 200164, 200139, 200172, 200082, 200104], dtype=np.int64); "
            "e = np.array([99900001, 99900001, 99900002, 99900002, 99900003, 99900003], dtype=np.int64); "
            "i = np.array([[14,1.1,2.2,300000.0],[14,1.1,2.2,300000.0],[-14,3.3,4.4,400000.0],[-14,3.3,4.4,400000.0],[14,0.1,0.2,500000.0],[14,0.1,0.2,500000.0]], dtype=np.float32); "
            "out = t5.assign_f7_parent_roles(r, e, i, {}, {}, assert_zero_overlap=True); "
            "print(','.join(map(str, out['roles'].tolist())))"
        )
        out1 = subprocess.check_output([sys.executable, "-c", script_snippet], env={**os.environ, "PYTHONHASHSEED": "1"}, text=True).strip()
        out2 = subprocess.check_output([sys.executable, "-c", script_snippet], env={**os.environ, "PYTHONHASHSEED": "987654321"}, text=True).strip()
        self.assertEqual(out1, out2)

        # Verify stratified metrics + conformal coverage + schema missingness + model manifest
        rng = np.random.default_rng(7)
        n_t = 300
        e_true = rng.uniform(100.0, 2000.0, size=n_t)
        e_hat = e_true * np.exp(rng.normal(0.0, 0.2, size=n_t))
        strat = t5.compute_f7_stratified_metrics(
            model_name="M3_test", e_hat_test=e_hat, e_true_test=e_true, w_test=np.ones(n_t),
            e_hat_cal=e_true * np.exp(rng.normal(0.0, 0.2, size=n_t)), e_true_cal=e_true, w_cal=np.ones(n_t),
            z_vtx_test=rng.uniform(-3000.0, -2000.0, size=n_t), r_vn_test=rng.uniform(5.0, 115.0, size=n_t),
            runs_test=np.where(np.arange(n_t) % 2 == 0, 200094, 200164),
        )
        axes = {r["axis"] for r in strat}
        self.assertEqual(axes, {"inclusive", "E_nu", "z_vtx", "r_vn", "era_geom", "G4_model"})
        inc_row = next(r for r in strat if r["axis"] == "inclusive")
        self.assertTrue(55.0 <= inc_row["cov68_pct"] <= 80.0)
        self.assertTrue(88.0 <= inc_row["cov95_pct"] <= 99.5)

        sch = t5.summarize_f7_schema_missingness(["f0", "f1"], {"train": np.array([[1.0, np.nan], [2.0, -1.0]])})
        self.assertEqual(sch["per_feature"][1]["splits"]["train"]["nan_frac"], 0.5)
        self.assertEqual(sch["per_feature"][1]["splits"]["train"]["sentinel_m1_frac"], 0.5)

    # ------------------------------------------------------------------
    # (2) AUDIT-007 Part B: S3 Matched Delayed Support, Weights & Nested CV
    # ------------------------------------------------------------------
    def test_02_s3_matched_delayed_support_counterexample_and_nested_cv(self) -> None:
        from sklearn.metrics import roc_auc_score

        n_sig = 300
        n_bkg_del = 300
        n_bkg_pr = 600
        sig = _make_synthetic_events(n_sig, run=200094, region=t5.REG_KIN_SR, seed=101)
        bkg_del = _make_synthetic_events(n_bkg_del, run=15000, region=t5.REG_CR_GEOM_OUTER, seed=102)
        bkg_pr = _make_synthetic_events(n_bkg_pr, run=15001, region=t5.REG_CR_GEOM_OUTER, seed=103)
        bkg_pr["dt0"][:] = 0.2
        bkg_pr["dt1"][:] = 0.3
        bkg_pr["is_prompt_sub"][:] = 1

        # Verify true inverse-prescale weights (2000x Data prompt, 100x FLUKA prompt)
        w_data = t5.compute_s3_true_weights(bkg_pr, "data")
        self.assertTrue(np.all(w_data == 2000.0))
        w_fluka = t5.compute_s3_true_weights(bkg_pr, "fluka")
        self.assertTrue(np.all(w_fluka == 100.0))

        # Mismatched support counterexample: signal requires delayed, background includes prompt!
        sup_sig = t5.build_s3_support_mask(sig, require_delayed_support=True)["support"]
        bkg_all = {k: np.concatenate([bkg_del[k], bkg_pr[k]]) for k in bkg_del}
        sup_bkg_mismatched = t5.build_s3_support_mask(bkg_all, require_delayed_support=False)["support"]
        self.assertEqual(int(np.sum(sup_sig)), n_sig)
        self.assertEqual(int(np.sum(sup_bkg_mismatched)), n_bkg_del + n_bkg_pr)

        # Dummy classifier: 1(max_active(dt) > 1.5)
        def _dummy_score(ev_d: dict[str, np.ndarray]) -> np.ndarray:
            a0, a1, _ = t5._zone_a_mask(ev_d, "era")
            d_max = np.maximum(np.where(a0, ev_d["dt0"], -999.0), np.where(a1, ev_d["dt1"], -999.0))
            return (d_max > 1.5).astype(np.float64)

        w_bkg_mism = t5.compute_s3_true_weights(bkg_all, "data")[sup_bkg_mismatched]
        y_mism = np.concatenate([np.ones(n_sig), np.zeros(int(np.sum(sup_bkg_mismatched)))])
        sc_mism = np.concatenate([_dummy_score(sig)[sup_sig], _dummy_score(bkg_all)[sup_bkg_mismatched]])
        w_mism = np.concatenate([np.ones(n_sig), w_bkg_mism])
        auc_mism = roc_auc_score(y_mism, sc_mism, sample_weight=w_mism)
        self.assertGreater(auc_mism, 0.99, f"Expected inflated AUC > 0.99 on mismatched prompt support, got {auc_mism}")

        # Matched delayed support: dummy classifier MUST give exact AUC = 0.50!
        sup_bkg_matched = t5.build_s3_support_mask(bkg_all, require_delayed_support=True)["support"]
        self.assertEqual(int(np.sum(sup_bkg_matched)), n_bkg_del)
        y_mat = np.concatenate([np.ones(n_sig), np.zeros(n_bkg_del)])
        sc_mat = np.concatenate([_dummy_score(sig)[sup_sig], _dummy_score(bkg_all)[sup_bkg_matched]])
        w_mat = np.concatenate([np.ones(n_sig), t5.compute_s3_true_weights(bkg_all, "data")[sup_bkg_matched]])
        auc_mat = roc_auc_score(y_mat, sc_mat, sample_weight=w_mat)
        self.assertAlmostEqual(auc_mat, 0.50, places=12)

        # Optional #11 station-guard branch enforcement
        sig_sg = dict(sig)
        sig_sg["passes_station_guard"] = np.ones(n_sig, dtype=np.int32)
        sig_sg["passes_station_guard"][:10] = 0
        sig_sg["n_down_stations"] = np.full(n_sig, 3, dtype=np.int32)
        sig_sg["n_down_stations"][10:20] = 1
        sup_sg = t5.build_s3_support_mask(sig_sg, require_delayed_support=True, require_station_guard=True)["support"]
        self.assertFalse(np.any(sup_sg[:20]))
        self.assertTrue(np.all(sup_sg[20:]))

        # 5x4 Nested GroupKFold CV zero leakage check (with >=10 Data runs & shared MC parent across runs)
        rng = np.random.default_rng(42)
        sig2 = _make_synthetic_events(250, run=200094, region=t5.REG_KIN_SR, seed=201)
        sig2["q0_raw"][:] = rng.uniform(35.0, 58.0, size=250)  # genuine discrimination
        sig2_alt = dict(sig2)
        sig2_alt["run"] = np.full(250, 200164, dtype=np.int32)

        # Realistic GENIE CR-Geom events (Data CR delayed events are mostly GENIE neutrinos!)
        dev_comb = _make_synthetic_events(300, run=15000, region=t5.REG_CR_GEOM_OUTER, seed=202)
        dev_comb["run"] = np.repeat(np.arange(15000, 15030, dtype=np.int32), 10)
        is_nu_cr = (np.arange(300) % 10) < 9  # 270 neutrino-like CR events across all runs, 30 muon-like
        dev_comb["q0_raw"][is_nu_cr] = rng.uniform(48.0, 75.0, size=int(np.count_nonzero(is_nu_cr)))
        dev_comb["q0_raw"][~is_nu_cr] = rng.uniform(115.0, 160.0, size=int(np.count_nonzero(~is_nu_cr)))

        g_cr = _make_synthetic_events(270, run=200094, region=t5.REG_CR_GEOM_OUTER, seed=203)
        g_cr["eventID"] = np.arange(10001, 10271, dtype=np.int64)
        g_cr["q0_raw"][:] = rng.uniform(48.0, 75.0, size=270)

        mc_comb = {k: np.concatenate([sig2[k], sig2_alt[k], g_cr[k]]) for k in sig2}
        w_comb = np.concatenate([np.ones(500), np.full(270, 1.05)])
        m_fid_comb = mc_comb["region"] == t5.REG_KIN_SR
        b_kw = {"n_acc_denom_beam1": 1e6, "n_acc_denom_emp_unp": 1e6, "grazing_sr_za_bound": 0.05}

        s3_out = t5.run_s3_nested_cv_evaluation(
            mc=mc_comb, w_nom=w_comb, m_fid_sr=m_fid_comb, dev=dev_comb,
            t_sr_cr_tot=0.015, t_sr_cr_rel_err=0.10, ul90_budget=0.50, b1_b5_base_kwargs=b_kw,
            n_outer=5, n_inner=4, n_threads=1, num_boost_round=30,
        )
        mc_no_gcr = {k: np.concatenate([sig2[k], sig2_alt[k]]) for k in sig2}
        s3_no_gcr = t5.run_s3_nested_cv_evaluation(
            mc=mc_no_gcr, w_nom=np.ones(500), m_fid_sr=np.ones(500, dtype=bool), dev=dev_comb,
            t_sr_cr_tot=0.015, t_sr_cr_rel_err=0.10, ul90_budget=0.50, b1_b5_base_kwargs=b_kw,
            n_outer=5, n_inner=4, n_threads=1, num_boost_round=30,
        )
        # Verify shared MC parent (200094 eid k and 200164 eid k) landed in the EXACT same outer fold
        for eid in range(250):
            self.assertEqual(s3_out["outer_fold_of_idx"][eid], s3_out["outer_fold_of_idx"][250 + eid])
        self.assertGreater(s3_out["auc_delayed_support"], 0.90)
        # Verify inner CV subtracts GENIE CR so outer_thresholds rescue signal rather than over-tightening
        self.assertLess(float(np.median(s3_out["outer_thresholds"])), float(np.median(s3_no_gcr["outer_thresholds"])))
        self.assertGreater(s3_out["nested_s_rec_336fb"], s3_no_gcr["nested_s_rec_336fb"])
        self.assertGreater(s3_out["nested_s_rec_336fb"], 400.0)
        # Verify S3 is NOT re-tuned on outer oof_gbdt
        self.assertIs(s3_out["best_row"], s3_out["nested_eval_row"])
        self.assertEqual(s3_out["nested_eval_row"]["S_rec_336fb"], round(s3_out["nested_s_rec_336fb"], 3))

    # ------------------------------------------------------------------
    # (3) AUDIT-008: 30-Bin Covariance, No +1 Hack, Estimands, Bootstrap & Toys
    # ------------------------------------------------------------------
    def test_03_30bin_covariance_no_plus1_hack_estimands_bootstrap_and_toys(self) -> None:
        rng = np.random.default_rng(2026)
        Y_nom = np.diag(np.full(30, 120.0)) + 4.0 * np.diag(np.ones(29), 1) + 4.0 * np.diag(np.ones(29), -1)
        # Give bins 25..29 low counts (<30) to test low-count toy coverage too
        for k in range(25, 30):
            Y_nom[:, k] *= 0.15
        # Zero truth bin 14 completely to verify NO +1 diagonal hack!
        Y_nom[:, 14] = 0.0

        den30_tot = np.maximum(np.sum(Y_nom, axis=0) * 3.0, 1.0)
        den30_tot[14] = 50.0  # truth events exist, zero reconstructed -> unidentifiable!
        den30_box = 0.92 * den30_tot
        den30_lead = 0.08 * den30_tot
        B_nu_nf = np.full(30, 5.0)
        B_nu_ot = np.full(30, 2.0)
        B_mu_zb = np.full(30, 0.2)

        nuis = [
            ("G4_0", "Geant4_Albedo", 0.03 * np.sum(Y_nom, axis=1)),
            ("Timing_0", "Timing_Calib", 0.01 * np.sum(Y_nom, axis=1) * np.linspace(-1.0, 1.0, 30)),
            ("LOS_1mm", "Alignment_LOS", 0.005 * np.sum(Y_nom, axis=1)),
        ]
        cov_res = t5.build_30bin_covariance_and_diagnostics(
            Y_nom=Y_nom, B_nu_nonfid=B_nu_nf, B_nu_other=B_nu_ot, B_mu_zb=B_mu_zb,
            den30_tot=den30_tot, den30_box=den30_box, den30_lead=den30_lead, nuisances=nuis,
        )
        diag = cov_res["diagnostics"]
        self.assertLess(diag["raw_sym_err_H"], 1e-10)
        self.assertLess(diag["rel_sym_err_V"], 1e-10)
        self.assertTrue(diag["is_psd"])
        self.assertGreaterEqual(diag["min_eig_V_mu_tot"], -1e-12)
        self.assertEqual(diag["n_identifiable_bins"], 29)
        self.assertEqual(diag["effective_rank"], 29)
        self.assertTrue(np.isfinite(diag["cond_H_stat"]))

        # NO +1 hack check on empty truth bin 14
        self.assertFalse(cov_res["identifiable_mask"][14])
        self.assertTrue(np.isnan(cov_res["V_mu_tot"][14, 14]))
        self.assertTrue(np.isnan(cov_res["V_n_tot"][14, 14]))
        self.assertTrue(np.isnan(cov_res["u_tot"]["bin30_rel_pct"][14]))

        # Estimand alignment: Fisher total fiducial yield vs jointly-profiled 30-bin NLL < 1%
        est = cov_res["estimands"]
        self.assertLess(est["total_yield_nll_vs_fisher_rel_diff"], 0.01)

        # Save signable matrix artifacts and verify SHA256
        with tempfile.TemporaryDirectory() as td:
            art = t5.save_30bin_matrix_artifacts(Path(td), "WP_Test", cov_res)
            self.assertTrue(Path(art["npz_path"]).exists())
            self.assertTrue(Path(art["json_path"]).exists())
            self.assertTrue(Path(art["tsv_path"]).exists())
            self.assertEqual(len(art["npz_sha256"]), 64)
            self.assertEqual(len(art["tsv_sha256"]), 64)
            loaded = json.loads(Path(art["json_path"]).read_text())
            self.assertEqual(loaded["canonical_los_sign_mm"], +12.3)

        # Shared-parent paired bootstrap: variance MUST collapse to exact 0.0 when S1 == S0!
        p_keys = np.repeat(np.arange(500), 2)
        w_mc = rng.uniform(0.5, 1.5, size=1000)
        m_s0 = rng.random(1000) < 0.6
        boot_same = t5.run_paired_bootstrap_and_coverage_toys(
            parent_keys=p_keys, weights_mc=w_mc, mask_s0=m_s0, mask_s1=m_s0.copy(),
            total_xsec_norm=1000.0, n_bootstrap=100, cov_res=cov_res, cov_res_s0=cov_res, n_toys=200,
        )
        self.assertEqual(boot_same["paired_bootstrap"]["delta_S_std"], 0.0)
        self.assertEqual(boot_same["paired_bootstrap"]["delta_xsec_std"], 0.0)
        self.assertEqual(boot_same["paired_unfolded_toy_diff"]["delta_S_unfolded_std"], 0.0)

        cov_res_s0_diff = t5.build_30bin_covariance_and_diagnostics(
            Y_nom=0.85 * Y_nom, B_nu_nonfid=B_nu_nf, B_nu_other=B_nu_ot, B_mu_zb=B_mu_zb,
            den30_tot=den30_tot, den30_box=den30_box, den30_lead=den30_lead, nuisances=nuis,
        )
        m_s1 = m_s0 | (rng.random(1000) < 0.1)
        boot_diff = t5.run_paired_bootstrap_and_coverage_toys(
            parent_keys=p_keys, weights_mc=w_mc, mask_s0=m_s0, mask_s1=m_s1,
            total_xsec_norm=1000.0, n_bootstrap=150, cov_res=cov_res, cov_res_s0=cov_res_s0_diff, n_toys=400, seed=99,
        )
        self.assertGreater(boot_diff["paired_bootstrap"]["delta_S_std"], 0.0)
        self.assertGreater(boot_diff["paired_unfolded_toy_diff"]["delta_S_unfolded_std"], 0.0)
        toys = boot_diff["coverage_toys"]
        self.assertTrue(60.0 <= toys["tot_yield_cov68_pct"] <= 76.0, f"Unexpected tot cov68={toys['tot_yield_cov68_pct']}")
        self.assertTrue(90.0 <= toys["tot_yield_cov95_pct"] <= 99.0, f"Unexpected tot cov95={toys['tot_yield_cov95_pct']}")
        self.assertTrue(60.0 <= toys["mean_bin_cov68_pct"] <= 76.0, f"Unexpected bin cov68={toys['mean_bin_cov68_pct']}")
        self.assertTrue(90.0 <= toys["mean_bin_cov95_pct"] <= 99.0, f"Unexpected bin cov95={toys['mean_bin_cov95_pct']}")
        self.assertIsNotNone(toys["low_count_bin_cov68_pct"])
        self.assertTrue(58.0 <= toys["low_count_bin_cov68_pct"] <= 78.0)

        # Data-driven CR background shape independence from GENIE signal shape
        dev_cr = _make_synthetic_events(400, run=15000, region=t5.REG_CR_GEOM_OUTER, seed=77)
        b_zb_1, _, _ = t5.build_cr_data_driven_bkg_shape(dev_cr, {"strategy": "S1", "t2": 3.0, "t1": 3.0, "tmax": 16.0, "wmax": 12.0, "q2hit_max": 180.0}, 2.0, 1.0)
        self.assertAlmostEqual(float(np.sum(b_zb_1)), 2.0, places=6)

    # ------------------------------------------------------------------
    # (4) CaloNu Separation, LOS Sign Lock, Nonfinite Parity & #10 Benchmark
    # ------------------------------------------------------------------
    def test_04_calonu_decoupling_los_nonfinite_and_bkg_likelihood(self) -> None:
        # 4a. CaloNu s0015 vs master_dev strict separation
        g4_wmaps, _ = t5.build_genie_run_weights(None, t5.RUN3_GEOM_LUMI_FB)
        truth_by_run = {}
        for geom, m_map in t5.GEOM_TRIPLETS.items():
            for _, trip in m_map.items():
                for rn in trip:
                    truth_by_run[rn] = {"bin30_box_p12": np.full(30, 100.0), "bin30_lead_p12": np.full(30, 10.0)}

        def _synth_2d(rw: dict[int, float]) -> dict[str, np.ndarray]:
            runs_set = set(rw.keys())
            # Inject an artificial +40% shift ONLY into s0015 (200139/140/146) relative to master_dev (200172..183)!
            scale = 1.40 if runs_set.issubset(t5.CALONU_S0015_RUNS) else 1.00
            return {
                "Y_ik": np.diag(np.full(30, 10.0 * scale)),
                "B_nu_nonfid": np.full(30, 1.0 * scale),
                "B_nu_other": np.full(30, 0.5 * scale),
            }

        dec = t5.compute_matched_g4_and_calonu_nuisances(_synth_2d, truth_by_run, "bin30_box_p12", "bin30_lead_p12", g4_wmaps)
        self.assertAlmostEqual(dec["g4_spread_selected_yield_matched_pct"], 0.0, places=10)
        self.assertAlmostEqual(dec["g4_spread_reco_tot_matched_pct"], 0.0, places=10)
        self.assertEqual(len(dec["g4_modes"]), 0)
        # Shift must appear ONLY in calonu_geom_emulsion_shift_pct (~ (1.4-1.0)/1.4 = 28.57%)
        self.assertAlmostEqual(dec["calonu_geom_emulsion_shift_pct"], (0.40 / 1.40) * 100.0, places=4)

        # 4b. LOS +12.3 mm independent sign lock
        self.assertEqual(t5.CANONICAL_LOS_SIGN_MM, +12.3)

        # 4c. Nonfinite NaN/Inf/-Inf & reduced-charge AuxMissingKey (-99999.0) fail-closed parity
        ev_nf = _make_synthetic_events(9, seed=333)
        ev_nf["q0_raw"] = np.array([np.nan, np.inf, -np.inf, 50.0, 25.0, 25.0, 25.0, 25.0, 20.0])
        ev_nf["q0_red"] = np.array([10.0, 10.0, 10.0, 0.0, 0.0, -1.0, -999.0, -0.5, -99999.0])
        ev_nf["q1_raw"] = np.array([10.0, np.inf, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
        ev_nf["q1_red"] = np.full(9, 10.0)
        act0, act1, _ = t5._zone_a_mask(ev_nf, "era")
        # Indices 0,1,2: !isfinite(q0_raw) -> zoneA=False (act0=True)
        self.assertTrue(np.all(act0[:3]))
        self.assertTrue(act1[1])  # q1_raw=+inf -> act1=True
        # Index 3: q_red==0 & q_raw=50 (>30) -> raw fallback (50 >= 40) -> act0=True
        self.assertTrue(act0[3])
        # Index 4: q_red==0 & q_raw=25 -> zoneA=True (act0=False)
        self.assertFalse(act0[4])
        # Index 5,6: q_red==-1 / -999 -> raw fallback (25 < 40) -> act0=False
        self.assertFalse(act0[5])
        self.assertFalse(act0[6])
        # Index 7: q_red==-0.5 in [-5, 0) -> zoneA=True (act0=False)
        self.assertFalse(act0[7])
        # Index 8: AuxMissingKey q_red=-99999.0 even with q_raw=20.0 -> fail-closed zoneA=False (act0=True)
        self.assertTrue(act0[8])

        # Exact parity check in analyze_t3_backward_hadrons.evaluate_selection_masks
        t3_ev = {
            "vn_dt": np.full((9, 2), 5.0), "vn_dt_tgeom": np.full((9, 2), 5.0), "vn_dt_trim": np.full((9, 2), 5.0),
            "n_down_used": np.full(9, 4), "ndof_down": np.full(9, 2), "chi2_down": np.full(9, 1.0),
            "t0_down": np.zeros(9), "delta_chi2_back": np.full(9, 40.0), "vn_z_comb": np.full(9, 8.0),
            "n_down_tgeom": np.full(9, 4), "ndof_down_tgeom": np.full(9, 2), "chi2_down_tgeom": np.full(9, 1.0),
            "t0_down_tgeom": np.zeros(9), "delta_chi2_back_tgeom": np.full(9, 40.0), "vn_z_comb_tgeom": np.full(9, 8.0),
            "n_down_trim": np.full(9, 4), "ndof_down_trim": np.full(9, 2), "chi2_down_trim": np.full(9, 1.0),
            "t0_down_trim": np.zeros(9), "delta_chi2_back_trim": np.full(9, 40.0), "vn_z_comb_trim": np.full(9, 8.0),
            "vn_t0_mc": np.zeros((9, 2)), "vn_width": np.full((9, 2), 6.0), "vn_valid": np.ones((9, 2), dtype=bool),
            "vn_sigma": np.full((9, 2), 0.5), "sigma_t0_down": np.full(9, 0.3),
            "vn_q_raw": np.column_stack([ev_nf["q0_raw"], ev_nf["q1_raw"]]),
            "vn_q_red": np.column_stack([ev_nf["q0_red"], ev_nf["q1_red"]]),
        }
        t3_sel = t3.evaluate_selection_masks(t3_ev, mode="AllValid", use_raw40=False)
        self.assertTrue(np.array_equal(t3_sel["act"][:, 0], act0))
        self.assertTrue(np.array_equal(t3_sel["act"][:, 1], act1))

        # eval_wp_mask VetoNu_qraw_max fails closed on Inf (never nan_to_num!)
        ev_inf = _make_synthetic_events(2, seed=444)
        ev_inf["q0_raw"][0] = np.inf
        ev_inf["q1_raw"][0] = 60.0
        wp_s1 = {"strategy": "S1", "t2": 2.0, "t1": 2.0, "tmax": 16.0, "wmax": 12.0, "q2hit_max": 180.0}
        res_inf = t5.eval_wp_mask(ev_inf, wp_s1)
        self.assertFalse(res_inf["zb"][0])
        self.assertFalse(res_inf["pass"][0])

        # 4d. W_CAP_MAP w10p0, exact 18 ns bin-edge slicing, and #10 Stage 218 B3 benchmark
        self.assertEqual(t5.W_CAP_MAP.get(10.0), "w10p0")
        edges_legacy = np.array([1.0, 4.0, 10.0, 12.0, 16.0, 22.0])
        with self.assertRaises(ValueError):
            t5.slice_histogram_exact(edges_legacy, 4.0, 18.0)
        dt_probe = np.array([5.0, 17.99, 18.0, 21.0, np.nan])
        m_dt = t5.evaluate_exact_window_mask(dt_probe, 4.0, 18.0)
        self.assertEqual(m_dt.tolist(), [True, True, False, False, False])

        # Stage 218 benchmark: n=52, mu=58.2339+0.0213, T=10.778/sqrt(52)
        T_bench = 10.778 / math.sqrt(52.0)
        wp_bench = t5.evaluate_wp_from_counts(
            allow_2hit=True, allow_1hit=False,
            n_cr_obs_2h=52.0, mu_cr_genie_2h=58.2339 + 0.0213, mu_cr_genie_2h_sumw2=0.0,
            genie_rel_syst=0.0, transfer_sr_cr=T_bench, sigma_ln_transfer=0.0,
            n_edge_obs=0.0, n_edge_denom=2502.0, grazing_sr_za_bound=25.0, sigma_ln_transfer_edge=0.0,
            run_zero_genie=True,
        )
        self.assertAlmostEqual(wp_bench["B3_2hit_garwood_UL90"], 6.37087, places=2)
        jb_bench = t5.JointBkgInput(
            b1=t5.B1Input(enabled=False),
            b2=t5.B2Input(enabled=False),
            b3_1hit=t5.B3ChannelInput(enabled=False),
            b3_2hit=t5.B3ChannelInput(
                n_cr_obs=52.0, mu_cr_genie=58.2339 + 0.0213, mu_cr_genie_sumw2=0.0,
                genie_rel_syst=0.0, transfer=T_bench, sigma_ln_transfer=0.0, enabled=True,
            ),
            b4=t5.B4Input(n_edge_obs=0.0, n_edge_denom=2502.0, grazing_sr_za_bound=25.0, sigma_ln_transfer=0.0),
            b5=t5.B5Input(enabled=False),
        )
        jb_res = t5.evaluate_joint_background(jb_bench, run_zero_genie=True)
        self.assertAlmostEqual(jb_res["B3_2hit_garwood_UL90"], 6.37087, places=2)
        self.assertAlmostEqual(jb_res["B3_2hit_garwood_UL95"], 10.85187, places=2)
        self.assertGreaterEqual(jb_res["B3_2hit_UL90"], 6.37087 - 1e-3)
        self.assertAlmostEqual(jb_res["B3_2hit_zero_genie_UL90"], 93.44140, places=2)
        self.assertFalse(jb_res["zero_muon_gate_pass_0p5"])

        # B1 empty-cell Garwood UL90 > 0 & kappa nuisance + B5 non-frozen error when n_sr_za_obs < mu_sr_za_genie
        jb_empty = t5.evaluate_joint_background(t5.JointBkgInput(
            b1=t5.B1Input(
                strata=[t5.B1StratumInput(label="empty", n_sr_prompt=5000.0, n_cr_prompt=1000.0, n_cr_tail0=0.0, n_cr_tail1=0.0)],
                kappa=1.0, sigma_ln_kappa=0.25, enabled=True,
            ),
            b2=t5.B2Input(enabled=False), b3_2hit=t5.B3ChannelInput(enabled=False),
            b3_1hit=t5.B3ChannelInput(enabled=False), b4=t5.B4Input(enabled=False),
            b5=t5.B5Input(
                n_sr_za_obs=1100.0, mu_sr_za_genie=1300.0, mu_sr_za_genie_sumw2=0.0,
                mu_sr_za_genie_rel_syst=0.05, n_acc_hits_beam1=0.0, n_acc_denom_beam1=1000.0,
            ),
        ))
        self.assertGreater(jb_empty["B1_UL90"], 0.0)
        self.assertGreater(jb_empty["B5_err"], 0.0)
        self.assertGreater(jb_empty["B5_CLs_UL90"], 0.0)

        jb_b5_near = t5.evaluate_joint_background(t5.JointBkgInput(
            b1=t5.B1Input(enabled=False), b2=t5.B2Input(enabled=False),
            b3_2hit=t5.B3ChannelInput(enabled=False), b3_1hit=t5.B3ChannelInput(enabled=False),
            b4=t5.B4Input(enabled=False),
            b5=t5.B5Input(
                n_sr_za_obs=1280.0, mu_sr_za_genie=1300.0, mu_sr_za_genie_sumw2=0.0,
                mu_sr_za_genie_rel_syst=0.05, n_acc_hits_beam1=0.0, n_acc_denom_beam1=1000.0,
            ),
        ))
        self.assertGreater(jb_b5_near["B5_err"], 0.0)
        self.assertGreater(jb_b5_near["B5_UL90"], 0.0)
        self.assertGreater(jb_b5_near["B5_CLs_UL90"], 0.0)

        # Frontier gating MUST reject high-UL90 even if central=0.027
        front = t5.select_zero_muon_frontier([
            {"name": "WP_Fake", "S_rec_336fb": 72.88, "B_tot_central": 0.027, "B_tot_UL90": 6.37, "B_tot_UL95": 10.85, "dominant_ul90_component": "B3_2hit"},
        ], ul90_budget=0.50)
        self.assertFalse(front["meets_budget"])
        self.assertIsNone(front["best_in_budget"])
        self.assertEqual(front["min_ul90_candidate"]["name"], "WP_Fake")
        self.assertEqual(front["bottleneck_component"], "B3_2hit")

        # 4e. Manifest-driven active period luminosities (AUDIT-008, excluding DEAD_VETONU_RUNS)
        self.assertTrue(t5.MANIFEST_PATH.exists(), f"Missing manifest: {t5.MANIFEST_PATH}")
        manifest_data = json.loads(t5.MANIFEST_PATH.read_text())
        period_lumis = t5.compute_active_period_luminosities_fb(manifest_data)
        self.assertAlmostEqual(period_lumis["2026"], 31.898091, places=3)
        self.assertAlmostEqual(period_lumis["2024_CaloNu"], 70.033105, places=3)
        self.assertGreaterEqual(period_lumis["2025"], 115.0)
        self.assertLessEqual(period_lumis["2025"], 117.85)
        self.assertAlmostEqual(period_lumis["2022"] + period_lumis["2023"], 66.045139, places=3)
        self.assertEqual(set(t5.PERIOD_TO_GEOM.keys()), set(t5.PERIODS))

        # S1_2hitOnly (enable_1hit=False) rejects all 1-hit events while keeping 2-hit
        ev_1h_2h = _make_synthetic_events(4, seed=555)
        ev_1h_2h["q1_raw"][:2] = 10.0  # 1-hit only (vn0 active, vn1 quiet)
        ev_1h_2h["q1_red"][:2] = 10.0
        ev_1h_2h["dt0"][:] = 7.0
        ev_1h_2h["dt1"][:] = 7.0
        wp_2h_only = {"strategy": "S1", "allow_2hit": True, "enable_1hit": False, "t2": 6.0, "t1": 99.0, "tmax": 16.0, "wmax": 12.0, "q2hit_max": 180.0}
        res_2h_only = t5.eval_wp_mask(ev_1h_2h, wp_2h_only)
        self.assertFalse(np.any(res_2h_only["zb"][:2]))
        self.assertFalse(np.any(res_2h_only["z10"]))
        self.assertFalse(np.any(res_2h_only["z11"]))
        self.assertTrue(np.all(res_2h_only["z2"][2:]))

    # ------------------------------------------------------------------
    # (5) AUDIT-009: T3 Ancestry Conservation & --mode self-test
    # ------------------------------------------------------------------
    def test_05_t3_ancestry_conservation_and_self_test(self) -> None:
        self.assertTrue(T3_BINARY.exists(), f"Missing built binary: {T3_BINARY}")
        official_env = Path("/eos/home-x/xcheng/FASER/nu_muAnalysis/setup_env.sh")
        if official_env.exists():
            proc = subprocess.run(
                ["bash", "-c", f"source {str(official_env)!r} --official >/dev/null 2>&1 && {str(T3_BINARY)!r} --mode self-test"],
                capture_output=True, text=True,
            )
        else:
            proc = subprocess.run([str(T3_BINARY), "--mode", "self-test"], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, f"t3_genie_hits_scanner --mode self-test failed:\n{proc.stdout}\n{proc.stderr}")

        with tempfile.TemporaryDirectory() as td:
            if T3_PILOT_ROOT.exists():
                pilot_path = T3_PILOT_ROOT
            else:
                self.assertTrue(EOS_PHYS_200094.exists(), f"Missing EOS PHYS 200094: {EOS_PHYS_200094}")
                self.assertTrue(TIMING_CALIB_DIR.exists(), f"Missing timing calib dir: {TIMING_CALIB_DIR}")
                pilot_path = Path(td) / "t3_fallback_200094.root"
                gen_cmd = (
                    f"{str(T3_BINARY)!r} --mode t3-extract --input-files {str(EOS_PHYS_200094)!r}"
                    f" --timing-calib {str(TIMING_CALIB_DIR)!r} --output {str(pilot_path)!r}"
                )
                if official_env.exists():
                    gen_proc = subprocess.run(
                        ["bash", "-c", f"source {str(official_env)!r} --official >/dev/null 2>&1 && {gen_cmd}"],
                        capture_output=True, text=True,
                    )
                else:
                    gen_proc = subprocess.run([
                        str(T3_BINARY), "--mode", "t3-extract",
                        "--input-files", str(EOS_PHYS_200094),
                        "--timing-calib", str(TIMING_CALIB_DIR),
                        "--output", str(pilot_path),
                    ], capture_output=True, text=True)
                self.assertEqual(gen_proc.returncode, 0, f"Fallback t3-extract failed:\n{gen_proc.stdout}\n{gen_proc.stderr}")
            shard = t3._read_one_shard(str(pilot_path))
        ev = shard["events"]
        acc = t3.summarize_hits_ancestry_accounting(ev, scope_name="all")
        prov = acc["provenance"]

        # Exact hit-count conservation
        hit_sum = prov["linked"]["hit_count"] + prov["inferred"]["hit_count"] + prov["unmatched"]["hit_count"]
        self.assertEqual(hit_sum, acc["total_hits"])
        self.assertGreater(acc["total_hits"], 0)

        # Exact E_dep conservation
        edep_sum = prov["linked"]["sum_E_dep_MeV"] + prov["inferred"]["sum_E_dep_MeV"] + prov["unmatched"]["sum_E_dep_MeV"]
        self.assertAlmostEqual(edep_sum, acc["total_E_dep_MeV"], delta=1e-4)

        # Fraction sums == 100.0%
        self.assertAlmostEqual(sum(prov[k]["edep_fraction_pct"] for k in ("linked", "inferred", "unmatched")), 100.0, delta=0.05)
        self.assertAlmostEqual(sum(prov[k]["charge_fraction_pct"] for k in ("linked", "inferred", "unmatched")), 100.0, delta=0.05)
        self.assertAlmostEqual(sum(prov[k]["leading_edge_pulse_fraction_pct"] for k in ("linked", "inferred", "unmatched")), 100.0, delta=0.05)

        # Event-count conservation & monotonic purity bounds
        dom_sum = prov["linked"]["event_count_dominant"] + prov["inferred"]["event_count_dominant"] + prov["unmatched"]["event_count_dominant"]
        self.assertEqual(dom_sum + acc["zero_hit_events"], acc["n_events"])
        self.assertLessEqual(acc["neutron_edep_linked_lower_bound_pct"], acc["neutron_edep_linked_plus_inferred_heuristic_pct"] + 1e-9)
        self.assertLessEqual(acc["neutron_edep_linked_plus_inferred_heuristic_pct"], acc["neutron_edep_upper_bound_hidedx_pct"] + 1e-9)
        self.assertLessEqual(acc["neutron_edep_upper_bound_hidedx_pct"], acc["neutron_edep_upper_bound_all_unmatched_pct"] + 1e-9)

    # ------------------------------------------------------------------
    # (6) Stage 221 E6: T3 Missing-Upstream-HITS Gate & Zero Dilution
    # ------------------------------------------------------------------
    def test_06_t3_missing_hits_gate_and_zero_dilution(self) -> None:
        def _make_gate_fixture(run_specs: list[tuple[int, int, int, int, int]]) -> tuple[dict[int, dict[str, int]], dict[str, np.ndarray]]:
            """Build synthetic (run_summary, ev) for audit_hits_run_integrity.
            Each spec is (run, n_sr, n_hits_matched, n_vtx_match, g4_nhits_per_evt).
            """
            rs: dict[int, dict[str, int]] = {}
            runs_l, vtx_l, nh_l = [], [], []
            for r, n_sr, n_hm, n_vm, nh_evt in run_specs:
                rs[r] = {"n_gen": n_sr * 10, "n_fid_pz100": n_sr * 2, "n_kin_sr": n_sr, "n_hits_matched": n_hm}
                runs_l.append(np.full(n_sr, r, dtype=np.int32))
                vm = np.zeros(n_sr, dtype=bool)
                vm[:n_vm] = True
                vtx_l.append(vm)
                nh_l.append(np.full((n_sr, 2), nh_evt, dtype=np.int32))
            ev_syn = {
                "run": np.concatenate(runs_l),
                "hits_vtx_match": np.concatenate(vtx_l),
                "g4_nhits": np.concatenate(nh_l, axis=0),
            }
            return rs, ev_syn

        # Case 1: 100% HITS pass with default allow_missing_hits_runs=False
        rs1, ev1 = _make_gate_fixture([(200093, 500, 500, 500, 2), (200139, 500, 500, 500, 2)])
        res1 = t3.audit_hits_run_integrity(rs1, ev1, allow_missing_hits_runs=False, min_hits_present_runs=2)
        self.assertEqual(res1["hits_present_runs"], [200093, 200139])
        self.assertEqual(res1["missing_hits_runs"], [])
        self.assertAlmostEqual(res1["integrity"]["hits_match_fraction_present_runs"], 1.0, places=9)

        # Case 2: Zero-HITS run fails closed with default allow_missing_hits_runs=False
        rs2, ev2 = _make_gate_fixture([(200082, 400, 0, 0, 0), (200093, 500, 500, 500, 2), (200139, 500, 500, 500, 2)])
        with self.assertRaises(RuntimeError):
            t3.audit_hits_run_integrity(rs2, ev2, allow_missing_hits_runs=False, min_hits_present_runs=2)

        # Case 3: Zero-HITS run + 200092-like 99.76% run + 100% run pass with allow=True & agg >= 99.9%
        rs3, ev3 = _make_gate_fixture([
            (200082, 400, 0, 0, 0),
            (200092, 418, 417, 417, 2),   # 99.7608% (>= 99.0% per-run)
            (200139, 1000, 1000, 1000, 2),  # agg present = 1417/1418 = 99.9295% (>= 99.9%)
        ])
        res3 = t3.audit_hits_run_integrity(rs3, ev3, allow_missing_hits_runs=True, min_hits_present_runs=2)
        self.assertEqual(res3["missing_hits_runs"], [200082])
        self.assertEqual(res3["hits_present_runs"], [200092, 200139])
        self.assertEqual(res3["integrity"]["min_per_run_hits_match_run_present"], 200092)
        self.assertAlmostEqual(res3["integrity"]["min_per_run_hits_match_fraction_present"], 417.0 / 418.0, places=6)
        self.assertEqual(res3["per_run"][200082]["hits_status"], "missing_upstream_hits")
        self.assertEqual(res3["per_run"][200092]["hits_status"], "present")

        # Case 4: Partial corruption (50%) on a present run fails closed even with allow=True
        # Use 200,000 events in 200139 so aggregate (200100/200200 = 99.95%) >= 99.9%, isolating the per-run gate!
        rs4, ev4 = _make_gate_fixture([
            (200082, 400, 0, 0, 0),
            (200093, 200, 100, 100, 1),
            (200139, 200000, 200000, 200000, 2),
        ])
        with self.assertRaisesRegex(RuntimeError, "Per-run HITS matching gate failed"):
            t3.audit_hits_run_integrity(rs4, ev4, allow_missing_hits_runs=True, min_hits_present_runs=2)

        # Case 4b: Run with n_hits_matched=0 but non-zero g4_nhits stays classified as present and fails closed
        rs4b, ev4b = _make_gate_fixture([
            (200082, 100, 0, 0, 1),
            (200093, 50000, 50000, 50000, 2),
        ])
        with self.assertRaisesRegex(RuntimeError, "Per-run HITS matching gate failed"):
            t3.audit_hits_run_integrity(rs4b, ev4b, allow_missing_hits_runs=True, min_hits_present_runs=1)

        # Case 4c: Aggregate gate failure (agg_gate=0.999) when EVERY present run passes per_run_gate=0.99
        rs4c, ev4c = _make_gate_fixture([
            (200093, 1000, 995, 995, 2),  # 99.5% >= 99.0%
            (200139, 1000, 995, 995, 2),  # 99.5% >= 99.0%, agg = 99.5% < 99.9%
        ])
        with self.assertRaisesRegex(RuntimeError, "Aggregate HITS-present matching"):
            t3.audit_hits_run_integrity(rs4c, ev4c, allow_missing_hits_runs=True, min_hits_present_runs=2)

        # Case 4d: Per-run vtx/hits < agg_gate (0.999) failure even when hits/sr == 100% and vtx/sr >= 99%
        rs4d, ev4d = _make_gate_fixture([
            (200093, 1000, 1000, 995, 2),   # vtx/hits = 0.995 < 0.999
            (200139, 20000, 20000, 20000, 2),
        ])
        with self.assertRaisesRegex(RuntimeError, "Per-run HITS matching gate failed"):
            t3.audit_hits_run_integrity(rs4d, ev4d, allow_missing_hits_runs=True, min_hits_present_runs=2)

        # Case 4e: Counter upper-bound consistency, n_sr==0 handling, sentinel & unknown-run fail-closed checks
        # (i) n_vtx > n_hits
        rs_vgt, ev_vgt = _make_gate_fixture([(200093, 1000, 995, 1000, 2), (200139, 1000, 1000, 1000, 2)])
        with self.assertRaisesRegex(RuntimeError, "Per-run HITS matching gate failed"):
            t3.audit_hits_run_integrity(rs_vgt, ev_vgt, allow_missing_hits_runs=True, min_hits_present_runs=2)
        # (ii) n_hits > n_sr
        rs_hgt, ev_hgt = _make_gate_fixture([(200093, 1000, 1005, 1000, 2), (200139, 1000, 1000, 1000, 2)])
        with self.assertRaisesRegex(RuntimeError, "Per-run HITS matching gate failed"):
            t3.audit_hits_run_integrity(rs_hgt, ev_hgt, allow_missing_hits_runs=True, min_hits_present_runs=2)
        # (iii) Clean n_sr == 0 run classified as "no_kin_sr", excluded from hits_present_runs floor
        rs_z0, ev_z0 = _make_gate_fixture([(200088, 0, 0, 0, 0), (200093, 500, 500, 500, 2)])
        with self.assertRaisesRegex(RuntimeError, "HITS-present run count below floor"):
            t3.audit_hits_run_integrity(rs_z0, ev_z0, allow_missing_hits_runs=False, min_hits_present_runs=2)
        res_z0 = t3.audit_hits_run_integrity(rs_z0, ev_z0, allow_missing_hits_runs=False, min_hits_present_runs=1)
        self.assertEqual(res_z0["per_run"][200088]["hits_status"], "no_kin_sr")
        self.assertEqual(res_z0["per_run"][200088]["hits_match_frac"], 0.0)
        self.assertEqual(res_z0["hits_present_runs"], [200093])
        # (iv) Corrupted n_sr == 0 with n_hits > 0 fails closed
        rs_zbad, ev_zbad = _make_gate_fixture([(200088, 0, 5, 0, 0), (200093, 500, 500, 500, 2)])
        with self.assertRaisesRegex(RuntimeError, "Corrupted zero-SR run"):
            t3.audit_hits_run_integrity(rs_zbad, ev_zbad, allow_missing_hits_runs=True, min_hits_present_runs=1)
        # (v) Invalid hits_vtx_match sentinel (-1) fails closed
        rs_sent, ev_sent = _make_gate_fixture([(200093, 100, 100, 100, 2)])
        ev_sent["hits_vtx_match"] = np.full(100, -1, dtype=np.int32)
        with self.assertRaisesRegex(RuntimeError, "Invalid non-binary sentinel"):
            t3.audit_hits_run_integrity(rs_sent, ev_sent, allow_missing_hits_runs=False, min_hits_present_runs=1)
        # (vi) Unknown run in ev["run"] absent from run_summary fails closed
        rs_unk, ev_unk = _make_gate_fixture([(200093, 100, 100, 100, 2)])
        ev_unk["run"][-1] = 299999
        with self.assertRaisesRegex(RuntimeError, "absent from run_summary"):
            t3.audit_hits_run_integrity(rs_unk, ev_unk, allow_missing_hits_runs=False, min_hits_present_runs=1)

        # Case 5: Below min_hits_present_runs floor fails closed
        with self.assertRaisesRegex(RuntimeError, "HITS-present run count below floor"):
            t3.audit_hits_run_integrity(rs3, ev3, allow_missing_hits_runs=True, min_hits_present_runs=3)

        # Case 6: 2-run task1_truth_dissection fixture verifies full-run PHYS counts + zero HITS dilution
        # Run 200082 (nominal 2022_2023, missing HITS) + Run 200093 (nominal 2024_noCaloNu, present HITS)
        n_per_run = 6  # per run: 2 Zone-A S0, 2 Zone-B S1-pass, 2 Zone-B S1-fail (prompt dt=0.5 ns)
        n_tot = 2 * n_per_run
        run_arr = np.array([200082] * n_per_run + [200093] * n_per_run, dtype=np.int32)
        q_red = np.zeros((n_tot, 2), dtype=np.float32)
        q_raw = np.zeros((n_tot, 2), dtype=np.float32)
        vn_dt = np.zeros((n_tot, 2), dtype=np.float32)
        vn_w = np.full((n_tot, 2), 6.0, dtype=np.float32)
        vn_st = np.zeros((n_tot, 2), dtype=np.int32)
        vn_valid = np.ones((n_tot, 2), dtype=bool)
        g4_nhits = np.zeros((n_tot, 2), dtype=np.int32)
        g4_dom_cat = np.zeros((n_tot, 2), dtype=np.int32)
        g4_dom_ke = np.zeros((n_tot, 2), dtype=np.float32)
        g4_dom_cos = np.zeros((n_tot, 2), dtype=np.float32)
        g4_dedx = np.zeros((n_tot, 2), dtype=np.float32)
        g4_t_ew = np.zeros((n_tot, 2), dtype=np.float32)
        g4_sum_e = np.zeros((n_tot, 2), dtype=np.float32)
        g4_prov_nhits = np.zeros((n_tot, 2, 3), dtype=np.int32)
        g4_prov_sum_e = np.zeros((n_tot, 2, 3), dtype=np.float32)
        g4_prov_qfrac = np.zeros((n_tot, 2, 3), dtype=np.float32)
        g4_prov_lead_e = np.zeros((n_tot, 2, 3), dtype=np.float32)
        g4_dom_prov = np.full((n_tot, 2), -1, dtype=np.int32)

        for r_idx, base in enumerate((0, n_per_run)):
            # 0,1: Zone-A (quiet VetoNu)
            q_red[base:base + 2, :] = 5.0
            q_raw[base:base + 2, :] = 5.0
            # 2,3: Zone-B S1-pass (both layers active, delayed dt=6.0 ns)
            q_red[base + 2:base + 4, :] = 80.0
            q_raw[base + 2:base + 4, :] = 80.0
            vn_dt[base + 2:base + 4, :] = 6.0
            # 4,5: Zone-B S1-fail (both layers active, prompt dt=0.5 ns)
            q_red[base + 4:base + 6, :] = 80.0
            q_raw[base + 4:base + 6, :] = 80.0
            vn_dt[base + 4:base + 6, :] = 0.5

            if r_idx == 1:
                # Present HITS on 200093 (protons, cat=1, linked provenance=0)
                g4_nhits[base:base + n_per_run, :] = 2
                g4_dom_cat[base:base + n_per_run, :] = 1
                g4_dom_ke[base:base + n_per_run, :] = 120.0
                g4_dom_cos[base:base + n_per_run, :] = 0.85
                g4_dedx[base:base + n_per_run, :] = 0.65
                g4_t_ew[base:base + n_per_run, :] = 5.0
                g4_sum_e[base:base + n_per_run, :] = 4.0
                g4_prov_nhits[base:base + n_per_run, :, 0] = 2
                g4_prov_sum_e[base:base + n_per_run, :, 0] = 4.0
                g4_prov_qfrac[base:base + n_per_run, :, 0] = 1.0
                g4_prov_lead_e[base:base + n_per_run, :, 0] = 4.0
                g4_dom_prov[base:base + n_per_run, :] = 0

        ev_t1 = {
            "run": run_arr,
            "vn_q_red": q_red,
            "vn_q_raw": q_raw,
            "vn_dt": vn_dt,
            "vn_dt_tgeom": vn_dt,
            "vn_dt_trim": vn_dt,
            "vn_t0_mc": np.zeros((n_tot, 2), dtype=np.float32),
            "vn_sigma": np.full((n_tot, 2), 0.5, dtype=np.float32),
            "sigma_t0_down": np.full(n_tot, 0.2, dtype=np.float32),
            "vn_width": vn_w,
            "vn_st": vn_st,
            "vn_valid": vn_valid,
            "n_down_used": np.full(n_tot, 6, dtype=np.int32),
            "ndof_down": np.full(n_tot, 5, dtype=np.int32),
            "chi2_down": np.full(n_tot, 4.0, dtype=np.float32),
            "t0_down": np.zeros(n_tot, dtype=np.float32),
            "n_down_tgeom": np.full(n_tot, 6, dtype=np.int32),
            "ndof_down_tgeom": np.full(n_tot, 5, dtype=np.int32),
            "chi2_down_tgeom": np.full(n_tot, 4.0, dtype=np.float32),
            "t0_down_tgeom": np.zeros(n_tot, dtype=np.float32),
            "n_down_trim": np.full(n_tot, 6, dtype=np.int32),
            "ndof_down_trim": np.full(n_tot, 5, dtype=np.int32),
            "chi2_down_trim": np.full(n_tot, 4.0, dtype=np.float32),
            "t0_down_trim": np.zeros(n_tot, dtype=np.float32),
            "vn_z_comb": np.where(vn_dt[:, 0] > 3.0, 6.0, 0.5).astype(np.float32),
            "vn_z_comb_tgeom": np.where(vn_dt[:, 0] > 3.0, 6.0, 0.5).astype(np.float32),
            "vn_z_comb_trim": np.where(vn_dt[:, 0] > 3.0, 6.0, 0.5).astype(np.float32),
            "delta_chi2_back": np.where(vn_dt[:, 0] > 3.0, 20.0, 0.0).astype(np.float32),
            "delta_chi2_back_tgeom": np.where(vn_dt[:, 0] > 3.0, 20.0, 0.0).astype(np.float32),
            "delta_chi2_back_trim": np.where(vn_dt[:, 0] > 3.0, 20.0, 0.0).astype(np.float32),
            "truth_dec_z": np.full(n_tot, -2600.0, dtype=np.float32),
            "g4_nhits": g4_nhits,
            "g4_dom_cat": g4_dom_cat,
            "g4_dom_ke_mev": g4_dom_ke,
            "g4_dom_cos_back": g4_dom_cos,
            "g4_dedx": g4_dedx,
            "g4_t_ew": g4_t_ew,
            "g4_t_first": np.where(g4_nhits > 0, g4_t_ew, np.nan).astype(np.float32),
            "g4_sum_e_mev": g4_sum_e,
            "g4_sum_quenched_e_mev": g4_sum_e.copy(),
            "g4_prov_nhits": g4_prov_nhits,
            "g4_prov_sum_e_mev": g4_prov_sum_e,
            "g4_prov_charge_frac": g4_prov_qfrac,
            "g4_prov_lead_e_mev": g4_prov_lead_e,
            "g4_dom_prov": g4_dom_prov,
            "g4_lead_prov": g4_dom_prov.copy(),
            "g4_linked_neutron_e_mev": np.zeros((n_tot, 2), dtype=np.float32),
            "g4_inferred_neutron_e_mev": np.zeros((n_tot, 2), dtype=np.float32),
            "g4_unmatched_hidedx_e_mev": np.zeros((n_tot, 2), dtype=np.float32),
            "g4_unmatched_tot_e_mev": np.zeros((n_tot, 2), dtype=np.float32),
            "g4_link_mismatch_bound_e_mev": np.zeros((n_tot, 2), dtype=np.float32),
            "g4_nhits_bc_missing": np.zeros((n_tot, 2), dtype=np.int32),
            "g4_nhits_multi_in_vtx": np.zeros((n_tot, 2), dtype=np.int32),
            "g4_nhits_no_prim_chain": np.zeros((n_tot, 2), dtype=np.int32),
            "g4_nhits_noncausal": np.zeros((n_tot, 2), dtype=np.int32),
        }
        with tempfile.TemporaryDirectory() as td:
            res_t1 = t3.task1_truth_dissection(ev_t1, mode="Trimmed3Sigma", out_dir=Path(td), hits_present_runs=[200093])
        for sc_key in ("nominal_ftfp_bert_30ab", "all_69_runs"):
            sc = res_t1[sc_key]
            # PHYS-only totals include ALL runs (both 200082 and 200093)
            self.assertEqual(sc["n_kin_sr"], 12)
            self.assertEqual(sc["n_zoneA_s0"], 4)
            self.assertEqual(sc["n_zoneB"], 8)
            self.assertEqual(sc["n_s1"], 8)  # 4 Zone-A + 4 Zone-B S1-pass
            # HITS-present scope excludes 200082 cleanly
            self.assertEqual(sc["hits_present_runs_in_scope"], [200093])
            self.assertEqual(sc["missing_hits_runs_in_scope"], [200082])
            self.assertEqual(sc["n_kin_sr_hits_present"], 6)
            self.assertEqual(sc["n_zoneB_hits_present"], 4)
            self.assertEqual(sc["total_zoneB_fail_S1_all_runs"], 4)
            self.assertEqual(sc["excluded_missing_hits_zoneB_fail_S1"], 2)
            # Zero "none" (cat_id=0) dilution in species_rows
            self.assertEqual(len(sc["species_rows"]), 1)
            self.assertEqual(sc["species_rows"][0]["cat_id"], 1)
            self.assertAlmostEqual(sc["species_rows"][0]["frac_zoneB_pct"], 100.0, places=6)
            # Zero bogus electronic_noise_no_g4 & zero unexplained failures
            anom = sc["anomaly_accounting_s1_fail"]
            self.assertEqual(anom["total_zoneB_fail_S1"], 2)
            self.assertEqual(anom["electronic_noise_no_g4"], 0)
            self.assertEqual(anom["active_prompt_or_small_delay"], 2)
            self.assertEqual(anom["unexplained"], 0)
            # Zero zero_hit_events across all 3 ancestry provenance scopes
            for sub_k in ("zoneB_active", "zoneB_s1_active", "sr_all_plates"):
                self.assertEqual(sc["ancestry_provenance"][sub_k]["zero_hit_events"], 0)

        # Positive control: WITHOUT hits_present_runs filter, missing-HITS run 200082 DOES cause
        # 50% cat_id=0 ("none") dilution & bogus electronic_noise_no_g4 == 2!
        with tempfile.TemporaryDirectory() as td:
            res_unfilt = t3.task1_truth_dissection(ev_t1, mode="Trimmed3Sigma", out_dir=Path(td), hits_present_runs=None)
        sc_u = res_unfilt["nominal_ftfp_bert_30ab"]
        cat_ids_u = {r["cat_id"]: r["frac_zoneB_pct"] for r in sc_u["species_rows"]}
        self.assertIn(0, cat_ids_u)
        self.assertAlmostEqual(cat_ids_u[0], 50.0, places=6)
        self.assertEqual(sc_u["anomaly_accounting_s1_fail"]["electronic_noise_no_g4"], 2)

    # ------------------------------------------------------------------
    # (7) WP4B: Vectorized 30x30x66 Jacobian, Asimov GLS Toys, Bootstrap & Decoupled Loaders
    # ------------------------------------------------------------------
    def test_07_t5_vectorized_jacobian_and_toys_parity(self) -> None:
        import importlib.util

        rng = np.random.default_rng(20261208)

        # Ensure use_numba=True actually compiles/uses Numba when numba is installed (no silent fallback!)
        if importlib.util.find_spec("numba") is not None:
            self.assertIsNotNone(t5._get_numba_jacobian_kernels())

        # 7a. 30x30x66 Jacobian accumulator parity (Numba @njit & pure-NumPy fallback vs naive reference)
        # Includes adversarial edge cases: NaN/+Inf/-Inf weights, OOB bins (< -1, >= 30), genie_class == 0
        n_ev = 1800
        n_wps = 5
        n_k = 66
        wp_bitmask = rng.integers(0, 1 << n_wps, size=n_ev, dtype=np.uint64)
        reco_bin30 = rng.integers(-3, 33, size=n_ev, dtype=np.int32)
        truth_bin30 = rng.integers(-3, 33, size=n_ev, dtype=np.int32)
        genie_class = rng.choice(np.array([0, 1, 2, 3], dtype=np.int32), size=n_ev, p=[0.08, 0.64, 0.18, 0.10])
        weights_66 = rng.uniform(-0.15, 1.85, size=(n_ev, n_k)).astype(np.float64)
        weights_66[rng.random((n_ev, n_k)) < 0.20] = 0.0
        # Inject NaN, +Inf, -Inf weights on active events
        weights_66[0, 0] = np.nan
        weights_66[1, 1] = np.inf
        weights_66[2, 2] = -np.inf
        weights_66[3, 5] = np.inf
        wp_bitmask[:4] = np.uint64(0x1F)
        reco_bin30[:4] = np.array([0, 1, 2, 3], dtype=np.int32)
        truth_bin30[:4] = np.array([0, 1, 2, 3], dtype=np.int32)
        genie_class[:4] = np.array([1, 1, 2, 3], dtype=np.int32)

        # Naive reference loops (exact finite FP64 definition)
        Y_ref = np.zeros((n_wps, 30, 30, n_k), dtype=np.float64)
        B_nf_ref = np.zeros((n_wps, 30, n_k), dtype=np.float64)
        B_ot_ref = np.zeros((n_wps, 30, n_k), dtype=np.float64)
        Y_allcls_ref = np.zeros((n_wps, 30, 30, n_k), dtype=np.float64)
        for i in range(n_ev):
            bm = int(wp_bitmask[i])
            if bm == 0:
                continue
            r = int(reco_bin30[i])
            if r < 0 or r >= 30:
                continue
            t = int(truth_bin30[i])
            gc = int(genie_class[i])
            wpos = np.where(np.isfinite(weights_66[i]) & (weights_66[i] > 0.0), weights_66[i], 0.0)
            for w in range(n_wps):
                if (bm >> w) & 1:
                    if 0 <= t < 30:
                        Y_allcls_ref[w, r, t, :] += wpos
                    if gc == 1 and 0 <= t < 30:
                        Y_ref[w, r, t, :] += wpos
                    elif gc == 2:
                        B_nf_ref[w, r, :] += wpos
                    elif gc >= 3:
                        B_ot_ref[w, r, :] += wpos

        for use_nb in (True, False):
            Y_got, B_nf_got, B_ot_got = t5.accumulate_30bin_jacobian(
                wp_bitmask,
                reco_bin30,
                truth_bin30,
                weights_66,
                n_wps=n_wps,
                genie_class=genie_class,
                use_numba=use_nb,
            )
            self.assertEqual(Y_got.shape, (n_wps, 30, 30, n_k))
            self.assertTrue(np.all(np.isfinite(Y_got)))
            self.assertTrue(np.all(np.isfinite(B_nf_got)))
            self.assertTrue(np.all(np.isfinite(B_ot_got)))
            self.assertLess(float(np.max(np.abs(Y_got - Y_ref))), 1e-12)
            self.assertLess(float(np.max(np.abs(B_nf_got - B_nf_ref))), 1e-12)
            self.assertLess(float(np.max(np.abs(B_ot_got - B_ot_ref))), 1e-12)

            Y_only = t5.accumulate_30bin_jacobian(
                wp_bitmask,
                reco_bin30,
                truth_bin30,
                weights_66,
                n_wps=n_wps,
                genie_class=None,
                use_numba=use_nb,
            )
            self.assertEqual(Y_only.shape, (n_wps, 30, 30, n_k))
            self.assertTrue(np.all(np.isfinite(Y_only)))
            self.assertLess(float(np.max(np.abs(Y_only - Y_allcls_ref))), 1e-12)

        # High bitmask edge case: n_wps=64 with bit 63 (uint64 MSB) set
        bm_hi = np.array([np.uint64(1) << np.uint64(63), (np.uint64(1) << np.uint64(63)) | np.uint64(1)], dtype=np.uint64)
        rb_hi = np.array([4, 4], dtype=np.int32)
        tb_hi = np.array([9, 9], dtype=np.int32)
        gc_hi = np.array([1, 1], dtype=np.int32)
        wk_hi = np.array([[1.25, 0.5], [2.75, 1.5]], dtype=np.float64)
        for use_nb in (True, False):
            Y_hi, _, _ = t5.accumulate_30bin_jacobian(bm_hi, rb_hi, tb_hi, wk_hi, n_wps=64, genie_class=gc_hi, use_numba=use_nb)
            self.assertEqual(Y_hi.shape, (64, 30, 30, 2))
            self.assertAlmostEqual(float(Y_hi[63, 4, 9, 0]), 4.0, places=12)
            self.assertAlmostEqual(float(Y_hi[63, 4, 9, 1]), 2.0, places=12)
            self.assertAlmostEqual(float(Y_hi[0, 4, 9, 0]), 2.75, places=12)
            self.assertAlmostEqual(float(Y_hi[62, 4, 9, 0]), 0.0, places=12)

        # 7b. Run-indexed sparse 30x30xK accumulator parity (Numba & pure-NumPy vs naive reference)
        # Includes unused run with +Inf/NaN/-Inf weights (tests zero BLAS 0*inf NaN poisoning) & OOB run_idx!
        n_runs = 12
        n_k_run = 22
        run_idx = rng.integers(0, n_runs - 1, size=n_ev, dtype=np.int32)  # run 11 unused!
        run_idx[10] = -1
        run_idx[11] = n_runs
        run_idx[12] = 999
        run_weights_rk = rng.uniform(0.0, 2.5, size=(n_runs, n_k_run)).astype(np.float64)
        run_weights_rk[rng.random((n_runs, n_k_run)) < 0.45] = 0.0
        run_weights_rk[n_runs - 1, :] = np.inf  # unused run poisoned with +Inf
        run_weights_rk[0, 0] = np.inf
        run_weights_rk[1, 1] = np.nan
        run_weights_rk[2, 2] = -np.inf

        valid_r = (run_idx >= 0) & (run_idx < n_runs)
        dense_run_w = np.zeros((n_ev, n_k_run), dtype=np.float64)
        dense_run_w[valid_r] = run_weights_rk[run_idx[valid_r]]
        Y_run_ref, B_nf_run_ref, B_ot_run_ref = t5.accumulate_30bin_jacobian(
            wp_bitmask,
            reco_bin30,
            truth_bin30,
            dense_run_w,
            n_wps=n_wps,
            genie_class=genie_class,
            use_numba=False,
        )
        for use_nb in (True, False):
            Y_r, B_nf_r, B_ot_r = t5.accumulate_30bin_jacobian_by_run(
                wp_bitmask,
                reco_bin30,
                truth_bin30,
                genie_class,
                run_idx,
                run_weights_rk,
                n_wps=n_wps,
                use_numba=use_nb,
            )
            self.assertTrue(np.all(np.isfinite(Y_r)))
            self.assertTrue(np.all(np.isfinite(B_nf_r)))
            self.assertTrue(np.all(np.isfinite(B_ot_r)))
            self.assertLess(float(np.max(np.abs(Y_r - Y_run_ref))), 1e-12)
            self.assertLess(float(np.max(np.abs(B_nf_r - B_nf_run_ref))), 1e-12)
            self.assertLess(float(np.max(np.abs(B_ot_r - B_ot_run_ref))), 1e-12)

            # Empty run-weight matrix (n_runs == 0) returns exact zeros safely
            Y_e, B_nf_e, B_ot_e = t5.accumulate_30bin_jacobian_by_run(
                wp_bitmask,
                reco_bin30,
                truth_bin30,
                genie_class,
                run_idx,
                np.zeros((0, n_k_run), dtype=np.float64),
                n_wps=n_wps,
                use_numba=use_nb,
            )
            self.assertEqual(float(np.max(np.abs(Y_e))), 0.0)
            self.assertEqual(float(np.max(np.abs(B_nf_e))), 0.0)
            self.assertEqual(float(np.max(np.abs(B_ot_e))), 0.0)

        # 7c. Vectorized Asimov GLS toys (evaluate_gls_toys_batch) parity vs naive per-toy loop (<1e-12)
        Y_nom = np.diag(np.full(30, 110.0)) + 3.5 * np.diag(np.ones(29), 1) + 3.5 * np.diag(np.ones(29), -1)
        Y_nom[:, 7] = 0.0  # unidentifiable truth bin edge case
        den30_tot = np.maximum(np.sum(Y_nom, axis=0) * 2.5, 1.0)
        den30_tot[7] = 40.0
        cov_res = t5.build_30bin_covariance_and_diagnostics(
            Y_nom=Y_nom,
            B_nu_nonfid=np.full(30, 4.0),
            B_nu_other=np.full(30, 1.5),
            B_mu_zb=np.full(30, 0.25),
            den30_tot=den30_tot,
            den30_box=0.90 * den30_tot,
            den30_lead=0.10 * den30_tot,
            nuisances=[
                ("G4_0", "Geant4_Albedo", 0.025 * np.sum(Y_nom, axis=1)),
                ("Timing_0", "Timing_Calib", 0.012 * np.sum(Y_nom, axis=1) * np.linspace(-1.0, 1.0, 30)),
            ],
        )
        active_idx = np.flatnonzero(np.asarray(cov_res["identifiable_mask"], dtype=bool))
        n_eff = len(active_idx)
        Y_sub = cov_res["Y_ik"][:, active_idx]
        J_nuis = cov_res["J_nuis"]
        nu_nom = cov_res["nu_nom"]
        den_id = cov_res["den30_tot"][active_idx]
        W_inv = np.where(nu_nom > 0.0, 1.0 / np.maximum(nu_nom, 1e-9), 0.0)
        J_full_sub = np.hstack([Y_sub, J_nuis])
        cov_full_sub = np.linalg.pinv(cov_res["H_full_sub"], rcond=1e-12)
        K_proj = (cov_full_sub[:n_eff, :] @ J_full_sub.T) * W_inv[None, :]

        n_toys = 400
        n_obs_30xT = rng.poisson(np.maximum(nu_nom[:, None], 0.0), size=(30, n_toys)).astype(np.float64)
        mu_batch, S_batch = t5.evaluate_gls_toys_batch(K_proj, nu_nom, den_id, n_obs_30xT)
        mu_loop = np.empty((n_eff, n_toys), dtype=np.float64)
        S_loop = np.empty(n_toys, dtype=np.float64)
        for t in range(n_toys):
            mu_t = 1.0 + K_proj @ (n_obs_30xT[:, t] - nu_nom)
            mu_loop[:, t] = mu_t
            S_loop[t] = float(np.dot(den_id, mu_t))
        self.assertLess(float(np.max(np.abs(mu_batch - mu_loop))), 1e-12)
        self.assertLess(float(np.max(np.abs(S_batch - S_loop) / np.maximum(np.abs(S_loop), 1.0))), 1e-13)
        self.assertLess(float(np.max(np.abs(S_batch - S_loop))), 1e-10)

        # L_nuis == 0 (stat-only) GLS toys broadcasting regression test (unpaired & paired)
        cov_res_no_nuis = t5.build_30bin_covariance_and_diagnostics(
            Y_nom=Y_nom,
            B_nu_nonfid=np.full(30, 4.0),
            B_nu_other=np.full(30, 1.5),
            B_mu_zb=np.full(30, 0.25),
            den30_tot=den30_tot,
            den30_box=0.90 * den30_tot,
            den30_lead=0.10 * den30_tot,
            nuisances=[],
        )
        self.assertEqual(cov_res_no_nuis["J_nuis"].shape[1], 0)
        toys_unpaired_0 = t5.run_paired_bootstrap_and_coverage_toys(
            cov_res=cov_res_no_nuis, n_toys=100, seed=20261210,
        )
        ct0 = toys_unpaired_0["coverage_toys"]
        self.assertEqual(ct0["n_toys"], 100)
        self.assertGreater(ct0["tot_yield_cov68_pct"], 40.0)
        self.assertGreater(ct0["tot_yield_cov95_pct"], 75.0)
        self.assertGreater(ct0["mean_bin_cov68_pct"], 40.0)
        toys_paired_0 = t5.run_paired_bootstrap_and_coverage_toys(
            cov_res=cov_res_no_nuis, cov_res_s0=cov_res_no_nuis, n_toys=100, seed=20261211,
        )
        self.assertEqual(toys_paired_0["paired_unfolded_toy_diff"]["delta_S_unfolded_std"], 0.0)
        self.assertGreater(toys_paired_0["coverage_toys"]["tot_yield_cov68_pct"], 40.0)

        # 7d. Chunked paired bootstrap exact RNG & statistical parity vs naive scalar loop (<1e-12)
        n_par_tot = 450
        p_keys = np.repeat(np.arange(n_par_tot, dtype=np.int64), 2)
        w_mc = rng.uniform(0.4, 1.8, size=len(p_keys))
        m_s0 = rng.random(len(p_keys)) < 0.55
        m_s1 = m_s0 | (rng.random(len(p_keys)) < 0.18)
        n_boot = 120
        boot_seed = 20261209
        total_xsec_norm = 1250.0
        res_vec = t5.run_paired_bootstrap_and_coverage_toys(
            parent_keys=p_keys,
            weights_mc=w_mc,
            mask_s0=m_s0,
            mask_s1=m_s1,
            total_xsec_norm=total_xsec_norm,
            n_bootstrap=n_boot,
            cov_res=cov_res,
            cov_res_s0=cov_res,
            n_toys=100,
            seed=boot_seed,
        )
        # Naive scalar reference using identical seed & exact multinomial stream
        rng_ref = np.random.default_rng(boot_seed)
        _, inv_p = np.unique(p_keys, return_inverse=True)
        n_par = int(np.max(inv_p)) + 1
        s0_per_p = np.bincount(inv_p, weights=np.where(m_s0, w_mc, 0.0), minlength=n_par)
        s1_per_p = np.bincount(inv_p, weights=np.where(m_s1, w_mc, 0.0), minlength=n_par)
        diff_per_p = s1_per_p - s0_per_p
        pvals = np.full(n_par, 1.0 / n_par, dtype=np.float64)
        boot_ref = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            mult = rng_ref.multinomial(n_par, pvals)
            boot_ref[b] = float(np.dot(mult, diff_per_p))
        pb = res_vec["paired_bootstrap"]
        self.assertLess(abs(pb["delta_S_nominal"] - float(np.sum(diff_per_p))), 1e-12)
        self.assertLess(abs(pb["delta_S_mean"] - float(np.mean(boot_ref))), 1e-12)
        self.assertLess(abs(pb["delta_S_std"] - float(np.std(boot_ref, ddof=1))), 1e-12)
        self.assertLess(abs(pb["delta_S_ci68"][0] - float(np.percentile(boot_ref, 16.0))), 1e-12)
        self.assertLess(abs(pb["delta_S_ci68"][1] - float(np.percentile(boot_ref, 84.0))), 1e-12)
        self.assertLess(abs(pb["delta_S_ci95"][0] - float(np.percentile(boot_ref, 2.5))), 1e-12)
        self.assertLess(abs(pb["delta_S_ci95"][1] - float(np.percentile(boot_ref, 97.5))), 1e-12)
        self.assertLess(abs(pb["delta_xsec_std"] - float(np.std(boot_ref / total_xsec_norm, ddof=1))), 1e-12)
        self.assertEqual(res_vec["paired_unfolded_toy_diff"]["delta_S_unfolded_std"], 0.0)

        # 7e. --skip-wp-scan / --frozen-wps-json & --load-f7-dir smoke & negative validation checks
        import xgboost as xgb

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            wp_payload = {
                "frozen_wps": {
                    "S0": {"name": "S0_ZoneA", "strategy": "S0"},
                    "WP_Primary": {
                        "name": "S1_t2_2p5_t1_4p0_tmax16_w12_Qlt180",
                        "strategy": "S1",
                        "t2": 2.5,
                        "t1": 4.0,
                        "tmax": 16.0,
                        "wmax": 12.0,
                        "q2hit_max": 180.0,
                    },
                    "WP_Strict": {
                        "name": "S1_t2_3p0_t1_inf_tmax16_w12_Qlt150",
                        "strategy": "S1",
                        "t2": 3.0,
                        "t1": 999.0,
                        "tmax": 16.0,
                        "wmax": 12.0,
                        "q2hit_max": 150.0,
                    },
                    "WP_S2": {
                        "name": "S2_dchi2_10_z2_2p5_z1_4p0_tmax16_w12_Qlt180",
                        "strategy": "S2",
                        "dchi2": 10.0,
                        "z2": 2.5,
                        "z1": 4.0,
                        "tmax": 16.0,
                        "wmax": 12.0,
                        "q2hit_max": 180.0,
                    },
                },
                "s1_frontier_meets_budget": True,
                "s1_frontier_bottleneck": "none",
                "s3_benchmark": {"auc_delayed_support": 0.91},
            }
            wp_json = td_path / "t5_summary.json"
            wp_json.write_text(json.dumps(wp_payload))
            loaded_wps = t5.load_frozen_wps_from_json(wp_json)
            self.assertEqual(loaded_wps["frozen_wps"]["WP_Primary"]["t2"], 2.5)
            self.assertEqual(loaded_wps["frozen_wps"]["WP_S2"]["dchi2"], 10.0)
            self.assertTrue(loaded_wps["s1_frontier_meets_budget"])
            self.assertEqual(loaded_wps["s3_benchmark"]["auc_delayed_support"], 0.91)

            with self.assertRaises(FileNotFoundError):
                t5.load_frozen_wps_from_json(td_path / "does_not_exist.json")
            bad_json = td_path / "bad_t5_summary.json"
            bad_json.write_text(json.dumps({"frozen_wps": {"S0": {"name": "S0", "strategy": "S0"}}}))
            with self.assertRaises(ValueError):
                t5.load_frozen_wps_from_json(bad_json)
            # Negative test: WP_S2 missing dchi2/z2/z1 must fail closed!
            bad_s2_payload = json.loads(json.dumps(wp_payload))
            bad_s2_payload["frozen_wps"]["WP_S2"] = {"name": "S2_bad", "strategy": "S2", "t2": 2.5, "t1": 4.0}
            bad_s2_json = td_path / "bad_s2_t5_summary.json"
            bad_s2_json.write_text(json.dumps(bad_s2_payload))
            with self.assertRaises(ValueError):
                t5.load_frozen_wps_from_json(bad_s2_json)
            # Negative test: S0 with wrong strategy must fail closed!
            bad_s0_payload = json.loads(json.dumps(wp_payload))
            bad_s0_payload["frozen_wps"]["S0"]["strategy"] = "S1"
            bad_s0_json = td_path / "bad_s0_t5_summary.json"
            bad_s0_json.write_text(json.dumps(bad_s0_payload))
            with self.assertRaises(ValueError):
                t5.load_frozen_wps_from_json(bad_s0_json)

            # Tiny 1-tree CPU F7 save/load round-trip & schema/non-finite guards
            f62_names = [f"f62_{i}" for i in range(62)]
            f58_names = [f"f58_{i}" for i in range(58)]
            X62_tr = rng.normal(size=(40, 62)).astype(np.float32)
            X58_tr = rng.normal(size=(40, 58)).astype(np.float32)
            y_tr = rng.normal(loc=5.0, scale=0.5, size=40).astype(np.float32)
            d62 = xgb.DMatrix(X62_tr, label=y_tr, nthread=1)
            d58 = xgb.DMatrix(X58_tr, label=y_tr, nthread=1)
            params_tiny = {"objective": "reg:squarederror", "max_depth": 2, "eta": 0.3, "nthread": 1, "device": "cpu", "seed": 7}
            b62 = xgb.train(params_tiny, d62, num_boost_round=1)
            b58 = xgb.train(params_tiny, d58, num_boost_round=1)
            specs = [
                {"name": "M1_F7_62_trainS0", "boosters": [b62], "seeds": [42], "feature_names": f62_names, "offset": 0.01, "init_score": 5.0, "fit_wall_s": 0.01},
                {"name": "M2_F7_58_noVN_trainS0", "boosters": [b58], "seeds": [42], "feature_names": f58_names, "offset": -0.02, "init_score": 5.0, "fit_wall_s": 0.01},
                {"name": "M3_F7_58_noVN_trainS1", "boosters": [b58], "seeds": [42], "feature_names": f58_names, "offset": 0.03, "init_score": 5.0, "fit_wall_s": 0.01},
                {"name": "M4_F7_62_trainS1", "boosters": [b62], "seeds": [42], "feature_names": f62_names, "offset": -0.01, "init_score": 5.0, "fit_wall_s": 0.01},
            ]
            t5.save_f7_models_manifest(td_path, specs)
            loaded_f7 = t5.load_f7_models_from_dir(td_path, f62_names, f58_names)
            self.assertEqual(set(loaded_f7.keys()), {s["name"] for s in specs})
            pred_ref_62 = b62.predict(d62)
            pred_got_62 = loaded_f7["M1_F7_62_trainS0"]["boosters"][0].predict(d62)
            self.assertLess(float(np.max(np.abs(pred_got_62 - pred_ref_62))), 1e-6)
            # Also accept pointing directly at f7_models/ subdir
            loaded_sub = t5.load_f7_models_from_dir(td_path / "f7_models", f62_names, f58_names)
            self.assertAlmostEqual(loaded_sub["M3_F7_58_noVN_trainS1"]["offset"], 0.03, places=12)
            # Fail closed on feature-schema mismatch
            with self.assertRaises(ValueError):
                t5.load_f7_models_from_dir(td_path, f62_names[::-1], f58_names)
            # Fail closed on non-finite cal_offset
            mpath = td_path / "f7_models_manifest.json"
            mdata = json.loads(mpath.read_text())
            mdata["models"]["M1_F7_62_trainS0"]["cal_offset"] = float("nan")
            mpath.write_text(json.dumps(mdata))
            with self.assertRaises(ValueError):
                t5.load_f7_models_from_dir(td_path, f62_names, f58_names)


if __name__ == "__main__":
    unittest.main(verbosity=2)
