#!/usr/bin/env python3
"""
test_s231_engines.py — Comprehensive Unit & Gate Verification Suite for Stage 231 Module 3:
  1. Static AST/regex lock (Module 2 & 3 production scripts): zero legacy charge tokens
     (including folded AST strings), zero `import ROOT`, zero `--use_fast_math`, zero
     `\\text{` in Matplotlib strings, all 6 CPU thread env vars pinned BEFORE numerical
     imports, and `_release_gpu_pools()` strictly inside `try...finally`.
  2. Runtime `NoRedQBlindingGuardV3` (`2025-2026` SR blinding across `{t4, t3, orig}` union,
     0-track, NaN charge, `run <= 0`, `|dc| == 1 / 3564`, dead HV + W1), engine & plot
     blinding abort tests, and `VetoNu_width` quarantine.
  3. KKT Active-Set Projected-Newton `1000/1000` sparse-bin convergence on genuinely sparse
     decoupled bins (`nu ~ 0.15..0.5`, hitting `n_obs == 0` & `mu_min = 1e-6`), GPU/CPU
     parity, + `6/6` non-vacuous out-of-model fake-data closures (`d_mc` + `M_alt` + `tau_star`).
  4. Exact zero-sum 6-stratum `theta_{4<->3}` (`< 1e-14` column conservation, exact nonzero
     magnitude/sign), zero ghost bins (`< 1e-12`), non-constant 4D flux truth-reweighting
     + sentinel guards, exact `2^k` combinatorial IFT thinning, & Tikhonov `L2` nullspace.
  5. Exact `TAP == 16` BCID livetime ratios (refusing `n_coll` fallback), `< 5%` pass AND
     `>= 5%` fail LHC fill cross-checks, & CLT on-off.
  6. `TimingBkgLikelihoodCore.hpp` (`cupy`/`native` ONLY) `< 1e-6` parity vs frozen
     `timing_bkg_likelihood.py` via nested `JointBkgInput` + engine `T1+T2` & `T0_quiet == 0`.
  7. 3D-field `f^(2)` exact `Bx < -0.5 T` polarity + GPU/CPU FP64 `< 1e-12` parity,
     PSIS `k_hat` (`< 0.5` light-tail AND `>= 0.5` heavy-tail Pareto!), 2-fold RB-CV MFIS,
     5D SAT 32-corner brute-force & GPU parity, `neos`-INFERNO V2 `FD4 < 1e-8` + FP64/TF32
     checks, true nested OOF CV gap rejection, `B_nu_nf` exact `-1920 mm` sums, non-Asimov
     30 & 35-bin Wiener-SVD `A_C` `< 0.5 sigma`, ALL 6 `SAFE-OPEN` single-gate failures +
     `shell_opened=False`, and full CLI `plot_mod.main()` round-trip!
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
os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/xcheng_s231_cache/cupy_cache")

import ast
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import timing_bkg_likelihood as tbl_frozen
import s231_unified_43st_bkg_engine as bkg_mod
import s231_multi_axis_opt_and_xsec as xsec_mod
import s231_make_plots_and_tables as plot_mod


MOD3_PROD_FILES: tuple[Path, ...] = (
    SCRIPT_DIR / "s231_unified_43st_bkg_engine.py",
    SCRIPT_DIR / "s231_multi_axis_opt_and_xsec.py",
    SCRIPT_DIR / "s231_make_plots_and_tables.py",
)

MOD2_PROD_FILES: tuple[Path, ...] = (
    SCRIPT_DIR / "s231_pairing_and_timing_closure.py",
    SCRIPT_DIR / "s231_schemes_and_migration.py",
    SCRIPT_DIR / "s231_track_timing_discriminants.py",
)

THREAD_ENV_KEYS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
)

FORBIDDEN_CHARGE_TOKENS: tuple[str, ...] = (
    "red" + "uced_charge",
    "q0_" + "red",
    "q1_" + "red",
    "vn0_" + "red_q",
    "vn1_" + "red_q",
    "Aux" + "ReducedChargeLoader",
    "cuts_" + "timing",
)


def _fold_ast_str(node: ast.AST) -> str | None:
    """Resolve constant string expressions including `a + b` concatenations."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _fold_ast_str(node.left)
        right = _fold_ast_str(node.right)
        if left is not None and right is not None:
            return left + right
    return None


def _make_synthetic_unfolding_problem(
    n_truth_bins: int = 35,
    *,
    sparse_bins: bool = True,
    seed: int = 23109,
) -> dict[str, object]:
    """
    Build realistic stacked `[Cat-A, Cat-B1, Cat-B2]` synthetic unfolding problem.
    When `sparse_bins=True`, sparse high-E bins `(iy in {0,4}, ie in {3,4})` are
    decoupled from dense neighbors so their expected reco count is genuinely
    `nu ~ 0.15..0.5` — guaranteeing `n_obs == 0` toys & `mu_min` boundary hits!
    """
    rng = np.random.default_rng(seed)
    n_tr = int(n_truth_bins)
    stride = 6 if n_tr == 30 else 7
    den_tot = np.full(n_tr, 600.0, dtype=np.float64)
    sparse_set: set[int] = set()
    for iy in range(5):
        if sparse_bins:
            # Realistic non-uniform spectrum (so L2 @ den_tot != 0 for Wiener-SVD!)
            den_tot[iy * stride + 0] = 900.0
            den_tot[iy * stride + 1] = 650.0
            den_tot[iy * stride + 2] = 420.0
            if iy in (0, 4):
                den_tot[iy * stride + 3] = 4.0
                sparse_set.add(iy * stride + 3)
                if n_tr == 35:
                    den_tot[iy * stride + 4] = 3.0
                    sparse_set.add(iy * stride + 4)
            else:
                den_tot[iy * stride + 3] = 85.0
                if n_tr == 35:
                    den_tot[iy * stride + 4] = 45.0
        else:
            # Non-uniform physical spectrum so L2 @ s_prior != 0
            for ie in range(stride):
                den_tot[iy * stride + ie] = 800.0 * math.exp(-0.25 * ie) * (1.0 + 0.15 * iy)

    den_box = den_tot * 0.92
    den_lead = den_tot * 0.08

    eff_a = np.full(n_tr, 0.55, dtype=np.float64)
    eff_b1 = np.full(n_tr, 0.14, dtype=np.float64)
    for k in sparse_set:
        eff_a[k] = 0.06
        eff_b1[k] = 0.03

    Ma = np.eye(n_tr, dtype=np.float64) * 0.86
    Mb1 = np.eye(n_tr, dtype=np.float64) * 0.78
    for k in range(n_tr):
        if k in sparse_set:
            # Keep sparse bins diagonal so dense neighbors don't bleed ~25 events into them!
            Ma[:, k] = 0.0
            Ma[k, k] = 1.0
            Mb1[:, k] = 0.0
            Mb1[k, k] = 1.0
            continue
        for nb, mat, leak in ((k - 1, Ma, 0.07), (k + 1, Ma, 0.07), (k - 1, Mb1, 0.11), (k + 1, Mb1, 0.11)):
            if 0 <= nb < n_tr and nb not in sparse_set:
                mat[nb, k] += leak
            else:
                mat[k, k] += leak

    Ya = Ma * (den_tot * eff_a)[None, :]
    Yb1 = Mb1 * (den_tot * eff_b1)[None, :]
    Yb2 = np.zeros((5, n_tr), dtype=np.float64)
    for iy in range(5):
        Yb2[iy, iy * stride] = 0.5

    Ba = np.full(n_tr, 0.35, dtype=np.float64)
    Bb1 = np.full(n_tr, 0.45, dtype=np.float64)
    Bb2 = np.full(5, 18.0, dtype=np.float64)
    for k in sparse_set:
        Ba[k] = 0.04
        Bb1[k] = 0.03

    nu_approx = np.sum(np.vstack([Ya, Yb1, Yb2]), axis=1) + np.concatenate([Ba, Bb1, Bb2])
    d_mc = 0.015 * np.maximum(nu_approx, 0.0)
    return {
        "Ya": Ya, "Yb1": Yb1, "Yb2": Yb2,
        "Ba": Ba, "Bb1": Bb1, "Bb2": Bb2,
        "den_tot": den_tot, "den_box": den_box, "den_lead": den_lead,
        "d_mc": d_mc, "sparse_set": sparse_set, "rng": rng,
    }


def _build_nested_joint_bkg_input() -> tbl_frozen.JointBkgInput:
    """Build valid nested `tbl_frozen.JointBkgInput` matching `timing_bkg_likelihood.py:425-645`."""
    return tbl_frozen.JointBkgInput(
        b1=tbl_frozen.B1Input(
            strata=[
                tbl_frozen.B1StratumInput(
                    label="Cat-A_test",
                    n_sr_prompt=1.2e6, n_cr_prompt=2.5e6,
                    n_cr_tail0=10.0, n_cr_tail1=8.0,
                    genie_cr_tail0=0.1, genie_cr_tail0_sumw2=0.01,
                    genie_cr_tail1=0.1, genie_cr_tail1_sumw2=0.01,
                )
            ],
            kappa=1.0, sigma_ln_kappa=0.25, c_t0=1.0, sigma_ln_c_t0=0.10, genie_rel_syst=0.25,
        ),
        b2=tbl_frozen.B2Input(
            n_sr_1hit_prompt_0=400.0, n_sr_1hit_prompt_1=400.0,
            n_cr_1hit_prompt_0=900.0, n_cr_1hit_prompt_1=900.0,
            n_tail0_single=1.0, n_tail1_single=1.0, n_tail_denom=1.0e5,
            kappa_1hit=1.0, sigma_ln_kappa_1hit=0.30,
        ),
        b3_2hit=tbl_frozen.B3ChannelInput(
            n_cr_obs=1.0, mu_cr_genie=0.4, mu_cr_genie_sumw2=0.04,
            genie_rel_syst=0.25, transfer=0.5, sigma_ln_transfer=0.20,
        ),
        b3_1hit=tbl_frozen.B3ChannelInput(
            n_cr_obs=0.0, mu_cr_genie=0.1, mu_cr_genie_sumw2=0.01,
            genie_rel_syst=0.25, transfer=0.5, sigma_ln_transfer=0.25,
        ),
        b4=tbl_frozen.B4Input(
            n_edge_obs=0.0, mu_edge_genie=0.1, mu_edge_genie_sumw2=0.01,
            genie_rel_syst=0.25, grazing_sr_za_bound=0.5, n_edge_denom=1.0e4, sigma_ln_transfer=0.25,
        ),
        b5=tbl_frozen.B5Input(
            n_sr_za_obs=150.0, mu_sr_za_genie=150.0, mu_sr_za_genie_sumw2=7.5,
            mu_sr_za_genie_rel_syst=0.10,
            n_acc_hits_beam1=2.0, n_acc_denom_beam1=1.0e5,
            n_acc_hits_emp_unp=1.0, n_acc_denom_emp_unp=2.0e5,
            n_nc_direct_sr_zb=0.0, nc_direct_transfer=0.5,
            kappa_acc=1.0, sigma_ln_kappa_acc=0.20,
        ),
    )


class TestStage231Engines(unittest.TestCase):
    """Gate Sets A & D unit verification for Stage 231 Module 3."""

    @classmethod
    def tearDownClass(cls) -> None:
        bkg_mod._release_gpu_pools()

    def test_01_static_ast_noredq_envb_threads_gpu_hygiene_and_mathtext(self) -> None:
        files_to_scan = list(MOD3_PROD_FILES) + [p for p in MOD2_PROD_FILES if p.is_file()]
        for path in files_to_scan:
            src = path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(path))
            low = src.lower()

            # Zero raw forbidden legacy charge tokens
            for tok in FORBIDDEN_CHARGE_TOKENS:
                self.assertNotIn(tok.lower(), low, f"Forbidden token {tok!r} found in {path.name}")

            # Zero --use_fast_math
            self.assertNotIn("--use_fast_math", src, f"Fast-math flag forbidden in {path.name}")

            # Walk AST: zero ROOT/uproot imports, zero forbidden identifiers, and zero folded forbidden strings
            # (exempting only blocklist constants & `_forbidden_legacy_charge_tokens` helper!)
            guard_nodes: set[int] = set()
            for node in ast.walk(tree):
                if isinstance(node, (ast.Assign, ast.AnnAssign)):
                    t_names = (
                        [t.id for t in node.targets if isinstance(t, ast.Name)]
                        if isinstance(node, ast.Assign)
                        else ([node.target.id] if isinstance(node.target, ast.Name) else [])
                    )
                    if any(nm in ("_FORBIDDEN_CHARGE_PREFIXES", "FORBIDDEN_CHARGE_TOKENS") for nm in t_names):
                        for sub in ast.walk(node):
                            guard_nodes.add(id(sub))
                elif isinstance(node, ast.FunctionDef) and node.name == "_forbidden_legacy_charge_tokens":
                    for sub in ast.walk(node):
                        guard_nodes.add(id(sub))

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, ("ROOT", "uproot"), f"import {top} forbidden in {path.name}")
                elif isinstance(node, ast.ImportFrom):
                    top = (node.module or "").split(".")[0]
                    self.assertNotIn(top, ("ROOT", "uproot"), f"from {top} forbidden in {path.name}")
                elif isinstance(node, ast.Name):
                    for tok in FORBIDDEN_CHARGE_TOKENS:
                        self.assertNotIn(tok.lower(), node.id.lower(), f"Forbidden identifier {node.id} in {path.name}")
                elif id(node) not in guard_nodes:
                    folded = _fold_ast_str(node)
                    if folded is not None:
                        fl_low = folded.lower()
                        for tok in FORBIDDEN_CHARGE_TOKENS:
                            self.assertNotIn(
                                tok.lower(), fl_low, f"Folded forbidden string {tok!r} in {path.name}"
                            )

            # All 6 thread env vars pinned BEFORE `import numpy`
            pos_np = src.find("import numpy")
            self.assertGreater(pos_np, 0, f"import numpy missing in {path.name}")
            for tk in THREAD_ENV_KEYS:
                pos_t = src.find(tk)
                self.assertGreater(pos_t, 0, f"{tk} missing in {path.name}")
                self.assertLess(pos_t, pos_np, f"{tk} must be pinned before import numpy in {path.name}")

        # Verify `_release_gpu_pools()` is called inside `finally:` blocks in GPU-using Mod 3 files
        for path in (SCRIPT_DIR / "s231_unified_43st_bkg_engine.py", SCRIPT_DIR / "s231_multi_axis_opt_and_xsec.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            found_finally_release = False
            for node in ast.walk(tree):
                if isinstance(node, ast.Try) and node.finalbody:
                    for sub in ast.walk(ast.Module(body=node.finalbody, type_ignores=[])):
                        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "_release_gpu_pools":
                            found_finally_release = True
            self.assertTrue(found_finally_release, f"Missing finally: _release_gpu_pools() in {path.name}")

        # Zero unsupported `\text{` in Matplotlib strings
        plot_src = (SCRIPT_DIR / "s231_make_plots_and_tables.py").read_text(encoding="utf-8")
        self.assertNotIn(r"\text{", plot_src, "Unsupported \\text{} found in s231_make_plots_and_tables.py")

    def test_02_runtime_blinding_2526_union_entrypoints_and_quarantine(self) -> None:
        guard = bkg_mod.NoRedQBlindingGuardV3

        with self.assertRaises(RuntimeError):
            guard.assert_zero_forbidden_charge(charge_mode="q_red_prd", label="test")
        with self.assertRaises(RuntimeError):
            guard.assert_zero_forbidden_charge(
                charge_mode="q_raw", column_names=["t4_pz0", "VetoNu0_" + "red" + "uced_charge"], label="test"
            )
        with self.assertRaises(RuntimeError):
            guard.assert_zero_forbidden_charge(
                charge_mode="q_raw", active_features=["dchi2_ift", "VetoNu_width"], label="test"
            )
        with self.assertRaises(RuntimeError):
            guard.assert_zero_2526_sr_leak(manifest={"schema_version": 23101}, label="missing_key")
        with self.assertRaises(RuntimeError):
            guard.assert_zero_2526_sr_leak(manifest={"blinding_leaked_data_2526": 1}, label="nonzero_leak")

        # Valid Era-A + verified W1 prompt + verified W2 Neg-Mirror MUST pass
        clean_arrs = {
            "is_mc": np.array([0, 0, 0], dtype=np.uint8),
            "run": np.array([15000, 19878, 22132], dtype=np.uint32),
            "dist_coll": np.array([0, 0, 0], dtype=np.int32),
            "flags_s231": np.array([
                bkg_mod.FLAG_IS_COLL | bkg_mod.FLAG_IN_UNION_EMAX,
                bkg_mod.FLAG_IS_COLL | bkg_mod.FLAG_IS_W1_PROMPT2H | bkg_mod.FLAG_DOWN_VALID_4ST | bkg_mod.FLAG_VN0_CAL_VALID_4ST | bkg_mod.FLAG_VN1_CAL_VALID_4ST,
                bkg_mod.FLAG_IS_COLL | bkg_mod.FLAG_IS_W2_NEGMIRROR | bkg_mod.FLAG_DOWN_VALID_4ST | bkg_mod.FLAG_VN0_CAL_VALID_4ST | bkg_mod.FLAG_VN1_CAL_VALID_4ST,
            ], dtype=np.uint32),
            "t4_valid": np.array([1, 1, 1], dtype=np.uint8),
            "t4_pz0": np.array([250.0, 200.0, 180.0], dtype=np.float32),
            "t4_r_max_s123": np.array([60.0, 50.0, 55.0], dtype=np.float32),
            "t3_valid": np.array([1, 1, 1], dtype=np.uint8),
            "t3_pz0": np.array([240.0, 195.0, 175.0], dtype=np.float32),
            "t3_r_max_s123": np.array([61.0, 51.0, 56.0], dtype=np.float32),
            "orig_valid": np.array([1, 1, 1], dtype=np.uint8),
            "orig_pz0": np.array([240.0, 195.0, 175.0], dtype=np.float32),
            "orig_r_max_s123": np.array([61.0, 51.0, 56.0], dtype=np.float32),
            "pmt_q_raw": np.array([[5.0, 4.0], [120.0, 115.0], [95.0, 88.0]], dtype=np.float32),
            "pmt_status": np.array([[0, 0], [0, 512], [0, 0]], dtype=np.int32),
            "dt0_4st": np.array([0.0, 0.2, -12.0], dtype=np.float32),
            "dt1_4st": np.array([0.0, -0.3, -0.4], dtype=np.float32),
        }
        self.assertEqual(guard.assert_zero_2526_sr_leak(arrs=clean_arrs, manifest={"blinding_leaked_data_2526": 0}), 0)

        # Test EVERY fail-closed leak vector: run==0, |dc|==1, |dc|==3564, dead_vn+W1, NaN charge, 0-track, t3/orig union!
        cases = []
        # 1. run == 0 on Data
        c = {k: v.copy() for k, v in clean_arrs.items()}; c["run"][0] = 0; cases.append(("run_zero", c))
        # 2. Adjacent |dist_coll| == 1 on run > 17230
        c = {k: v.copy() for k, v in clean_arrs.items()}; c["dist_coll"][1] = 1; cases.append(("adj_bcid_1", c))
        # 3. Bad BCID -3564 on run > 17230
        c = {k: v.copy() for k, v in clean_arrs.items()}; c["dist_coll"][1] = -3564; cases.append(("bad_bcid_3564", c))
        # 4. Dead VN HV + W1 flag on run > 17230
        c = {k: v.copy() for k, v in clean_arrs.items()}; c["flags_s231"][1] |= bkg_mod.FLAG_DEAD_VN_HV; cases.append(("dead_vn_w1", c))
        # 5. NaN raw charge on W2 run > 17230
        c = {k: v.copy() for k, v in clean_arrs.items()}; c["pmt_q_raw"][2, 1] = np.nan; cases.append(("nan_q_w2", c))
        # 6. 0 valid tracks on colliding run > 17230
        c = {k: v.copy() for k, v in clean_arrs.items()}
        c["flags_s231"][1] = bkg_mod.FLAG_IS_COLL
        c["t4_valid"][1] = 0; c["t3_valid"][1] = 0; c["orig_valid"][1] = 0
        cases.append(("zero_tracks_2526", c))
        # 7. t4 proven outside (pz=30) BUT orig_3ST inside E_max (pz=180, r=50) without W1/W2!
        c = {k: v.copy() for k, v in clean_arrs.items()}
        c["flags_s231"][2] = bkg_mod.FLAG_IS_COLL
        c["t4_pz0"][2] = 30.0; c["t3_pz0"][2] = 30.0; c["orig_pz0"][2] = 180.0
        cases.append(("orig_union_leak", c))

        for name, bad_arrs in cases:
            with self.subTest(leak_case=name):
                with self.assertRaises(RuntimeError):
                    guard.assert_zero_2526_sr_leak(arrs=bad_arrs, manifest={"blinding_leaked_data_2526": 0}, label=name)
                # Engine entrypoint must also abort!
                with self.assertRaises(RuntimeError):
                    bkg_mod.S231Unified43STBkgEngine({"manifest": {"blinding_leaked_data_2526": 0}, "samples": {"data": bad_arrs}})

        # Plot exporter must abort BEFORE creating output dir if blinding_leaked_data_2526 != 0 OR data_2526_sr_rows != 0!
        with tempfile.TemporaryDirectory() as td:
            sub_out = Path(td) / "must_not_be_created"
            with self.assertRaises(RuntimeError):
                plot_mod.export_all_plots_and_tables(
                    bkg_by_scheme={"C2": {"blinding_leaked_data_2526": 1, "totals_by_category": {}}},
                    xsec_summary={"blinding_leaked_data_2526": 0}, wiener_res={"blinding_leaked_data_2526": 0},
                    kkt_summary={"blinding_leaked_data_2526": 0}, fake6_summary={"blinding_leaked_data_2526": 0},
                    opt_summary={"blinding_leaked_data_2526": 0}, mfis_summary={"blinding_leaked_data_2526": 0},
                    vr_closure={}, safe_open={"blinding_leaked_data_2526": 0},
                    era_a={"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0},
                    out_dir=sub_out,
                )
            self.assertFalse(sub_out.exists(), "Plot exporter created output dir despite blinding_leaked != 0!")
            sub_out2 = Path(td) / "must_not_be_created_sr_rows"
            with self.assertRaises(RuntimeError):
                plot_mod.export_all_plots_and_tables(
                    bkg_by_scheme={"C2": {"blinding_leaked_data_2526": 0, "totals_by_category": {}}},
                    xsec_summary={"blinding_leaked_data_2526": 0}, wiener_res={"blinding_leaked_data_2526": 0},
                    kkt_summary={"blinding_leaked_data_2526": 0}, fake6_summary={"blinding_leaked_data_2526": 0},
                    opt_summary={"blinding_leaked_data_2526": 0}, mfis_summary={"blinding_leaked_data_2526": 0},
                    vr_closure={}, safe_open={"blinding_leaked_data_2526": 0},
                    era_a={"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 1},
                    out_dir=sub_out2,
                )
            self.assertFalse(sub_out2.exists(), "Plot exporter created output dir despite data_2526_sr_rows != 0!")

        # Dual-view 16-PMT positive & negative checks (3ST-only W2, orig-only W1/W2, 4ST/3ST disagreement,
        # dead-HV run 20667, FLAG_IS_MC on Data, long_tracks>0, uncal pmt_loc W1 & broken p0013 PS reject!)
        def _mk_dual16(n_r: int = 1) -> dict[str, np.ndarray]:
            pq16 = np.full((n_r, 16), 80.0, dtype=np.float32)
            pst16 = np.zeros((n_r, 16), dtype=np.int32)
            ploc16 = np.full((n_r, 16), np.nan, dtype=np.float32)
            return {
                "is_mc": np.zeros(n_r, dtype=np.uint8),
                "run": np.full(n_r, 19878, dtype=np.uint32),
                "dist_coll": np.zeros(n_r, dtype=np.int32),
                "flags_s231": np.full(
                    n_r,
                    bkg_mod.FLAG_IS_COLL | bkg_mod.FLAG_IS_W1_PROMPT2H
                    | bkg_mod.FLAG_DOWN_VALID_4ST | bkg_mod.FLAG_DOWN_VALID_3ST
                    | bkg_mod.FLAG_VN0_CAL_VALID_4ST | bkg_mod.FLAG_VN1_CAL_VALID_4ST,
                    dtype=np.uint32,
                ),
                "t4_valid": np.ones(n_r, dtype=np.uint8),
                "t4_long_tracks": np.ones(n_r, dtype=np.int32),
                "t4_pz0": np.full(n_r, 200.0, dtype=np.float32),
                "t4_r_max_s123": np.full(n_r, 50.0, dtype=np.float32),
                "t3_valid": np.ones(n_r, dtype=np.uint8),
                "t3_long_tracks": np.ones(n_r, dtype=np.int32),
                "t3_pz0": np.full(n_r, 195.0, dtype=np.float32),
                "t3_r_max_s123": np.full(n_r, 51.0, dtype=np.float32),
                "orig_valid": np.ones(n_r, dtype=np.uint8),
                "orig_long_tracks": np.ones(n_r, dtype=np.int32),
                "orig_pz0": np.full(n_r, 195.0, dtype=np.float32),
                "orig_r_max_s123": np.full(n_r, 51.0, dtype=np.float32),
                "pmt_q_raw": pq16, "pmt_status": pst16, "pmt_loc": ploc16,
                "t0_down_4st": np.zeros(n_r, dtype=np.float32),
                "t0_down_3st": np.zeros(n_r, dtype=np.float32),
                "dt0_4st": np.full(n_r, 0.2, dtype=np.float32),
                "dt1_4st": np.full(n_r, -0.2, dtype=np.float32),
                "dt0_3st": np.full(n_r, 0.2, dtype=np.float32),
                "dt1_3st": np.full(n_r, -0.2, dtype=np.float32),
            }

        # Valid 3ST-only 25-26 W2 (t4_valid=0, dt_4st=NaN, t3_valid=1, dt_3st W2) -> MUST PASS!
        d_3w2 = _mk_dual16(1)
        d_3w2["t4_valid"][0] = 0; d_3w2["t4_long_tracks"][0] = 0
        d_3w2["t0_down_4st"][0] = np.nan; d_3w2["dt0_4st"][0] = np.nan; d_3w2["dt1_4st"][0] = np.nan
        d_3w2["dt0_3st"][0] = -10.5; d_3w2["dt1_3st"][0] = -0.3
        d_3w2["flags_s231"][0] = bkg_mod.FLAG_IS_COLL | bkg_mod.FLAG_IS_W2_NEGMIRROR | bkg_mod.FLAG_DOWN_VALID_3ST
        self.assertEqual(guard.assert_zero_2526_sr_leak(arrs=d_3w2), 0)

        # Valid orig-only 25-26 W1 & W2 (orig_valid=1, t4_valid=0, t3_valid=0 on calibrated run) -> MUST PASS!
        d_orig = _mk_dual16(3)  # row 0 gives run_has_cal=True; rows 1,2 are orig-only W1 & W2
        d_orig["t4_valid"][1:] = 0; d_orig["t4_long_tracks"][1:] = 0
        d_orig["t3_valid"][1:] = 0; d_orig["t3_long_tracks"][1:] = 0
        d_orig["t0_down_4st"][1:] = np.nan; d_orig["dt0_4st"][1:] = np.nan; d_orig["dt1_4st"][1:] = np.nan
        d_orig["t0_down_3st"][1:] = np.nan; d_orig["dt0_3st"][1:] = np.nan; d_orig["dt1_3st"][1:] = np.nan
        d_orig["flags_s231"][1] = bkg_mod.FLAG_IS_COLL | bkg_mod.FLAG_IS_W1_PROMPT2H
        d_orig["flags_s231"][2] = bkg_mod.FLAG_IS_COLL | bkg_mod.FLAG_IS_W2_NEGMIRROR
        self.assertEqual(guard.assert_zero_2526_sr_leak(arrs=d_orig), 0)

        # Valid uncalibrated pmt_loc W1 on run 19500 (V20/V21 pair with off_v2=33.166) -> MUST PASS!
        d_uncal = _mk_dual16(1)
        d_uncal["run"][0] = 19500
        d_uncal["flags_s231"][0] = bkg_mod.FLAG_IS_COLL | bkg_mod.FLAG_IS_W1_PROMPT2H
        d_uncal["t0_down_4st"][0] = np.nan; d_uncal["t0_down_3st"][0] = np.nan
        d_uncal["dt0_4st"][0] = np.nan; d_uncal["dt1_4st"][0] = np.nan
        d_uncal["dt0_3st"][0] = np.nan; d_uncal["dt1_3st"][0] = np.nan
        d_uncal["pmt_loc"][0, bkg_mod.PMT_V20] = 53.166
        d_uncal["pmt_loc"][0, bkg_mod.PMT_V21] = 53.166
        d_uncal["pmt_loc"][0, bkg_mod.PMT_VN0] = 19.5  # raw_d0 = 19.5 - 20.0 = -0.5 in [-2.5, +0.5]
        d_uncal["pmt_loc"][0, bkg_mod.PMT_VN1] = 19.8
        self.assertEqual(guard.assert_zero_2526_sr_leak(arrs=d_uncal), 0)

        # Negative dual-view cases MUST ALL ABORT:
        # (a) Broken p0013 PS-only on uncalibrated run 19500 (V2 missing, PS broken in p0013!)
        d_bps = {k: v.copy() for k, v in d_uncal.items()}
        d_bps["pmt_loc"][0, bkg_mod.PMT_V20] = np.nan; d_bps["pmt_loc"][0, bkg_mod.PMT_V21] = np.nan
        d_bps["pmt_loc"][0, bkg_mod.PMT_PS0] = 33.330; d_bps["pmt_loc"][0, bkg_mod.PMT_PS1] = 33.330
        # (b) 4ST/3ST timing disagreement (4ST prompt, 3ST delayed +9 ns on W1!)
        d_dis = _mk_dual16(1); d_dis["dt0_3st"][0] = 9.0
        # (c) Dead HV run 20667 (even without FLAG_DEAD_VN_HV bit set!)
        d_hv = _mk_dual16(1); d_hv["run"][0] = 20667
        # (d) FLAG_IS_MC set on Data
        d_fmc = _mk_dual16(1); d_fmc["flags_s231"][0] |= bkg_mod.FLAG_IS_MC
        # (e) long_tracks > 0 with trk_valid==0 and no W1/W2 on colliding 25-26 run
        d_lt = _mk_dual16(1)
        d_lt["flags_s231"][0] = bkg_mod.FLAG_IS_COLL
        d_lt["t4_valid"][0] = 0; d_lt["t3_valid"][0] = 0; d_lt["orig_valid"][0] = 0
        d_lt["t4_long_tracks"][0] = 1; d_lt["t3_long_tracks"][0] = 0; d_lt["orig_long_tracks"][0] = 0
        for dnm, darr in (("p0013_broken_ps", d_bps), ("4st_3st_disagree", d_dis), ("run_20667_dead_hv", d_hv), ("flag_is_mc_data", d_fmc), ("long_tracks_gt0_no_w12", d_lt)):
            with self.subTest(dual_leak=dnm):
                with self.assertRaises(RuntimeError):
                    guard.assert_zero_2526_sr_leak(arrs=darr, label=dnm)

    def test_03_kkt_projected_newton_1000_toys_truly_sparse_bins_and_6_closures(self) -> None:
        prob = _make_synthetic_unfolding_problem(n_truth_bins=35, sparse_bins=True, seed=23109)
        cov = xsec_mod.build_full_systematics_matrix_s231(
            prob["Ya"], prob["Yb1"], prob["Yb2"],
            prob["Ba"], prob["Bb1"], prob["Bb2"],
            prob["den_tot"], prob["den_box"], prob["den_lead"],
            align_model="M2", halbach_mode="5D", d_mc=prob["d_mc"],
        )
        # Verify sparse bins genuinely have nu < 0.6 (no neighbor bleed!)
        nu_sparse = [float(cov["nu_nom"][k]) for k in prob["sparse_set"]]
        self.assertTrue(all(v < 0.6 for v in nu_sparse), f"Sparse bins not genuinely sparse: {nu_sparse}")

        toys = xsec_mod.solve_kkt_projected_newton_toys(
            cov["Y_stack"], cov["B_stack"], cov,
            n_toys=2000, seed=231001, mu_min=1e-6, tol_kkt=1e-8, device="auto",
        )
        self.assertEqual(toys["n_converged"], 2000, f"KKT stall: {toys['n_converged']}/2000, max_g={toys['max_kkt_grad_inf']}")
        self.assertLessEqual(toys["max_kkt_grad_inf"], 1e-8)
        self.assertGreater(toys["n_toys_touching_lower_bound"], 400, "Expected sparse bins to trigger mu_min active set heavily!")
        self.assertLess(abs(toys["toy_bias_pct"]), 0.15, f"Bias too large: {toys['toy_bias_pct']:.4f}%")
        self.assertGreaterEqual(toys["cov68_pct"], 66.5)
        self.assertLessEqual(toys["cov68_pct"], 69.5)
        self.assertGreaterEqual(toys["cov95_pct"], 93.8)
        self.assertLessEqual(toys["cov95_pct"], 96.2)

        # Non-vacuous 6/6 out-of-model fake-data closures (with d_mc + M_alt + tau_star!)
        f6 = xsec_mod.run_6_fake_data_closures(
            cov["Y_stack"], cov["B_stack"], cov, d_mc=cov["d_mc_pruned"], device="cpu"
        )
        self.assertTrue(f6["all_6_passed"], f"Fake-data closures failed: {f6}")
        self.assertLess(f6["max_abs_pull_sigma"], 0.6)

    def test_04_theta43_distinct_strata_ift_2k_flux4d_and_tikhonov_nullspace(self) -> None:
        prob = _make_synthetic_unfolding_problem(n_truth_bins=35, sparse_bins=False, seed=23111)
        Ya, Yb1, Yb2 = prob["Ya"], prob["Yb1"], prob["Yb2"]
        m_a, m_b1, m_b2 = Ya.shape[0], Yb1.shape[0], Yb2.shape[0]

        cov = xsec_mod.build_full_systematics_matrix_s231(
            Ya, Yb1, Yb2, prob["Ba"], prob["Bb1"], prob["Bb2"],
            prob["den_tot"], prob["den_box"], prob["den_lead"], d_mc=prob["d_mc"],
        )
        t43_nuis = [(nm, vec) for nm, gp, vec in cov["nuisances"] if gp == "Theta43_Migration"]
        self.assertEqual(len(t43_nuis), 6)
        # Verify exact < 1e-14 zero-sum conservation, negative on Cat-A, positive on Cat-B1, nonzero magnitude, & distinct strata!
        j_mat = np.column_stack([v for _, v in t43_nuis])
        self.assertGreaterEqual(int(np.linalg.matrix_rank(j_mat)), 3, "6 theta_{4<->3} strata must NOT collapse to rank-1!")
        for nm, jv in t43_nuis:
            s_a = float(np.sum(jv[:m_a]))
            s_b1 = float(np.sum(jv[m_a : m_a + m_b1]))
            s_b2 = float(np.sum(np.abs(jv[m_a + m_b1 :])))
            self.assertLess(s_a, -1.0, f"{nm} expected negative shift on Cat-A, got {s_a}")
            self.assertGreater(s_b1, +1.0, f"{nm} expected positive shift on Cat-B1, got {s_b1}")
            self.assertLess(abs(s_a + s_b1), 1e-14 * abs(s_a))
            self.assertEqual(s_b2, 0.0)

        # Zero ghost bins & MC_Stat present in group_impacts
        expected_s = float(np.sum(Ya) + np.sum(Yb1) + np.sum(Yb2))
        xsec_mod.assert_zero_ghost_bins(cov["Y_stack"], expected_s, tol=1e-12)
        self.assertIn("MC_Stat", cov["group_impacts_pct"])

        # Non-constant 4D flux truth-reweighting + NaN/sentinel/pdg==0 guards
        grid = np.arange(2 * 4 * 3 * 4, dtype=np.float64).reshape(2, 4, 3, 4) * 0.01 + 0.80
        e_ed = np.linspace(math.log(50.0), math.log(3000.0), 5)
        r_ed = np.array([0.0, 40.0, 80.0, 120.0])
        w_rw = xsec_mod.eval_flux_4d_truth_reweight(
            np.array([14, -14, 14, 14, 0]),
            np.array([100.0, 1200.0, np.nan, 999999.0, 300.0]),
            np.array([20.0, 95.0, 10.0, 10.0, 20.0]),
            np.array([0, 3, 1, 2, 0]),
            grid, e_ed, r_ed,
        )
        self.assertNotAlmostEqual(float(w_rw[0]), float(w_rw[1]))
        self.assertEqual(float(w_rw[2]), 1.0)
        self.assertEqual(float(w_rw[3]), 1.0)
        self.assertEqual(float(w_rw[4]), 1.0)

        # Exact 2^k combinatorial IFT bitmask thinning: for 6/6 hits at r=0.98, P(>=4 hits & >=2 planes)
        # = r^6 + 6*r^5*(1-r) + 15*r^4*(1-r)^2 (since any 4 of 6 hits automatically spans >= 2 stereo planes!)
        r = 0.98
        p_exact_6 = (r ** 6) + 6.0 * (r ** 5) * (1.0 - r) + 15.0 * (r ** 4) * ((1.0 - r) ** 2)
        hs = np.array([0x3F << 18, 0x0F << 18, 0x03 << 18], dtype=np.uint32)
        pid8 = np.array([0, 6, 7], dtype=np.int32)  # Tests canonical PERIOD8_TO_7 (6->5, 7->6)
        eps_tbl = np.full((7, 6), r, dtype=np.float64)
        w_thin = xsec_mod.apply_ift_bitmask_thinning_weights(hs, pid8, eps_tbl, n_planes_min=2, n_hits_min=4)
        self.assertAlmostEqual(float(w_thin[0]), p_exact_6, places=12)
        self.assertAlmostEqual(float(w_thin[1]), r ** 4, places=12)
        self.assertEqual(float(w_thin[2]), 0.0)

        # Tikhonov L2 exact nullspace (< 1e-13) on constant & linear ln(E) tilts for BOTH 30 & 35 bins
        for n_tr, c_ln in ((30, xsec_mod.LOG_E_CENTERS_6), (35, xsec_mod.LOG_E_CENTERS_7)):
            L2 = xsec_mod.build_tikhonov_L2_matrix_s231(n_tr)
            self.assertLess(float(np.max(np.abs(L2 @ np.ones(n_tr)))), 1e-13)
            self.assertLess(float(np.max(np.abs(L2 @ np.tile(c_ln, 5)))), 1e-13)

        # Weighted aggregate_truth_denoms_json: verify exact per-(sk,ds,run) weighting (Nom 10x vs HS100 1x, ignoring Down sk=3)
        td_json = {
            "by_dataset_run": {
                "1:1001:200082": {"sample_kind": 1, "dataset_id": 1001, "run": 200082, "era_id": 0, "bin30": [10.0] * 30, "bin35": [10.0] * 35},
                "2:1002:200082": {"sample_kind": 2, "dataset_id": 1002, "run": 200082, "era_id": 0, "bin30": [100.0] * 30, "bin35": [100.0] * 35},
                "3:1003:200082": {"sample_kind": 3, "dataset_id": 1003, "run": 200082, "era_id": 0, "bin30": [999.0] * 30, "bin35": [999.0] * 35},
            }
        }
        gn_w = {
            "sample_kind": np.array([1, 1, 2, 2, 3], dtype=np.uint8),
            "dataset_id": np.array([1001, 1001, 1002, 1002, 1003], dtype=np.uint16),
            "run": np.array([200082, 200082, 200082, 200082, 200082], dtype=np.uint32),
            "sample_weight": np.array([0.05, 0.05, 0.005, 0.005, 9.0], dtype=np.float64),
        }
        agg = bkg_mod.aggregate_truth_denoms_json(td_json, genie_arrs=gn_w)
        # Expected per bin: 10 * 0.05 + 100 * 0.005 = 0.5 + 0.5 = 1.0 (sk=3 excluded!)
        self.assertAlmostEqual(float(agg["den_tot_35"][0]), 1.0, places=12)

    def test_05_tap16_bcid_livetime_strict_keys_lhc_fills_and_clt_onoff(self) -> None:
        # Must refuse physics-triggered n_coll fallback when n_tap16_coll absent!
        with self.assertRaises(KeyError):
            bkg_mod.compute_tap16_bcid_livetime_ratios({"runs": [{"run": 14001, "n_coll": 5000, "n_empty": 7500}]})

        ledger = {
            "bcid_livetime_by_run": {
                "14001": {"n_tap16_coll": 2000, "n_tap16_empty": 3000, "n_tap16_unp_b1": 200, "n_tap16_unp_b2": 220, "n_tap16_bad3564": 0},
                "14002": {"n_tap16_coll": 3000, "n_tap16_empty": 4500, "n_tap16_unp_b1": 300, "n_tap16_unp_b2": 330, "n_tap16_bad3564": 5},
                "19501": {"n_tap16_coll": 0, "n_tap16_empty": 99999, "n_tap16_unp_b1": 0, "n_tap16_unp_b2": 0, "n_tap16_bad3564": 99999},
            },
            "reference_fills": [
                {"fill": 9500, "n_coll_bunches": 1200, "n_empty_bunches": 1800, "n_tap16_coll": 2000, "n_tap16_empty": 3030},
            ],
        }
        lt = bkg_mod.compute_tap16_bcid_livetime_ratios(ledger, reference_fills=ledger["reference_fills"])
        self.assertEqual(lt["n_good_runs"], 2)
        self.assertEqual(lt["n_excluded_bad_bcid_runs"], 1)
        self.assertAlmostEqual(lt["tau_empty_true"], 1.5, places=12)
        self.assertTrue(lt["fill_closure_lt_5pct"])

        # >= 5% mismatch MUST fail fill_closure_lt_5pct!
        lt_bad = bkg_mod.compute_tap16_bcid_livetime_ratios(
            ledger, reference_fills=[{"fill": 9502, "n_coll_bunches": 1000, "n_empty_bunches": 1500, "n_tap16_coll": 1000, "n_tap16_empty": 1700}]
        )
        self.assertFalse(lt_bad["fill_closure_lt_5pct"])

        c0 = bkg_mod.clt_poisson_beta_onoff(0.0, lt["tau_empty_true"], cl=0.90)
        self.assertEqual(c0["b_central"], 0.0)
        self.assertAlmostEqual(c0["ul"], -math.log(0.10) / 1.5, places=10)

        # Canonical `v1_acc_b5` parser: uses `t_edges_ns`/`q_edges_pc` (excluding prompt & <12 pC) + ALL-NonColl `n_acc_denom_*`!
        # 2 time bins: [-2, 4] (prompt, EXCLUDED) and [4, 140] (delayed, INCLUDED); 2 charge bins: [0, 12] (EXCL) & [12, 1e9] (INCL)
        b5_ledger = {
            "v1_acc_b5_edges": {"t_edges_ns": [-2.0, 4.0, 140.0], "q_edges_pc": [0.0, 12.0, 1e9]},
            "v1_acc_b5_by_period": {
                "p0": {
                    "nowidth": {
                        "beam1_vn0": [999.0, 888.0, 777.0, 6.0],
                        "beam1_vn1": [999.0, 888.0, 777.0, 4.0],
                        "emp_unp_vn0": [500.0, 500.0, 500.0, 2.0],
                        "emp_unp_vn1": [500.0, 500.0, 500.0, 2.0],
                    }
                }
            },
            "bcid_livetime_by_period": {
                "p0": {
                    "n_tap16_inb_b1": 10,  # MUST NOT be used!
                    "n_acc_denom_beam1": 50000,
                    "n_acc_denom_empty": 80000,
                    "n_acc_denom_unp_b1": 10000,
                    "n_acc_denom_unp_b2": 10000,
                }
            },
        }
        p_b5 = bkg_mod.parse_v1_acc_b5_from_ledger(b5_ledger, dt_min_ns=4.0, dt_max_ns=140.0, q_min_pc=12.0)
        self.assertTrue(p_b5["available"])
        self.assertAlmostEqual(p_b5["hits_b1"], 5.0, places=12)
        self.assertAlmostEqual(p_b5["denom_b1"], 50000.0, places=12)
        self.assertAlmostEqual(p_b5["hits_eu"], 2.0, places=12)
        self.assertAlmostEqual(p_b5["denom_eu"], 100000.0, places=12)
        # Refuses n_tap16_* fallback when canonical n_acc_denom_* keys are missing!
        b5_bad = {
            **b5_ledger,
            "bcid_livetime_by_period": {"p0": {"n_tap16_inb_b1": 10, "n_tap16_empty": 20}},
        }
        with self.assertRaises(KeyError):
            bkg_mod.parse_v1_acc_b5_from_ledger(b5_bad)

    def test_06_timing_bkg_likelihood_core_parity_nested_and_engine(self) -> None:
        with self.assertRaises(RuntimeError):
            bkg_mod.resolve_strict_timing_backend(backend="scipy")

        jbi = _build_nested_joint_bkg_input()
        out = bkg_mod.evaluate_timing_bkg_strict_core(jbi, backend="auto", device="auto", verify_frozen=True, parity_tol=1e-6)
        self.assertIn(out["backend"], ("cupy", "native"))
        self.assertTrue(out["parity"]["passed"])
        self.assertLess(out["parity"]["max_rel_diff"], 1e-6)

        # Exercise engine `evaluate_b_acc_timing` in BOTH T0_quiet (exact 0.000) AND T1+T2 delayed!
        eng = bkg_mod.S231Unified43STBkgEngine({
            "manifest": {"blinding_leaked_data_2526": 0},
            "samples": {},
            "calib": {
                "timing_bkg_inputs": {
                    "Cat-A": {
                        "b1_n_sr_prompt": 1.2e6, "b1_n_cr_prompt": 2.5e6,
                        "b1_n_cr_tail0": 10.0, "b1_n_cr_tail1": 8.0,
                        "b3_2h_n_cr_obs": 1.0, "b3_2h_mu_cr_genie": 0.4, "b3_2h_transfer": 0.5,
                        "v1_acc_b5": {"hits_b1": 2.0, "denom_b1": 1.0e5, "hits_eu": 1.0, "denom_eu": 2.0e5},
                    }
                }
            },
        })
        rule_q = bkg_mod.S231SchemeRule(rule_id="T0_quiet", scheme="C2", include_delayed_t12=False)
        r_q = eng.evaluate_b_acc_timing(rule_q, cat_scope="Cat-A")
        self.assertEqual(r_q.total_yield, 0.0)
        self.assertEqual(r_q.ul90, 0.0)

        rule_d = bkg_mod.S231SchemeRule(rule_id="T12_del", scheme="C2", include_delayed_t12=True)
        r_d = eng.evaluate_b_acc_timing(rule_d, cat_scope="Cat-A", s_za_est=150.0, verify_frozen=True)
        self.assertTrue(r_d.diagnostics["parity"]["passed"])
        self.assertTrue(r_d.diagnostics["b5_enabled"], "B5 must be enabled when calib v1_acc_b5 is provided!")
        self.assertGreater(r_d.ul90, 0.0)

    def test_07_f2_bx_polarity_bscale_psis_rbcv_sat5d_neos_and_nested_oof(self) -> None:
        # 1. Exact FASER dipole polarity Bx(0, 0, -812.3) < -0.5 T AND kT -> T bscale (* 1e3) in load_staged_field_grid_3d!
        fg = bkg_mod.make_analytic_faser_field_grid_3d()
        bx_c, by_c, _ = bkg_mod._trilinear_field_eval(np.array([0.0]), np.array([0.0]), -812.3, fg, fg.bx, fg.by, fg.bz, np)
        self.assertLess(float(bx_c[0]), -0.5)
        self.assertAlmostEqual(float(by_c[0]), bkg_mod.FIELD_OUT_B_T, places=10)

        with tempfile.TemporaryDirectory() as td:
            fm_p = Path(td) / "test_fm.npz"
            bscale_kt = 1.0e-6  # kT/count -> 1e-3 T/count
            np.savez(
                fm_p,
                fm_ext260_meshx=np.linspace(fg.x0, fg.x0 + fg.dx * (fg.nx - 1), fg.nx),
                fm_ext260_meshy=np.linspace(fg.y0, fg.y0 + fg.dy * (fg.ny - 1), fg.ny),
                fm_ext260_meshz=np.linspace(fg.z0, fg.z0 + fg.dz * (fg.nz - 1), fg.nz),
                fm_ext260_bscale=np.array(bscale_kt, dtype=np.float64),
                fm_ext260_fx=(fg.bx / (bscale_kt * 1.0e3)).ravel(),
                fm_ext260_fy=(fg.by / (bscale_kt * 1.0e3)).ravel(),
                fm_ext260_fz=(fg.bz / (bscale_kt * 1.0e3)).ravel(),
            )
            fg_loaded = bkg_mod.load_staged_field_grid_3d(fm_p, tag="ext260")
            self.assertLess(float(np.max(np.abs(fg_loaded.bx - fg.bx))), 1e-12)

        # 2. PSIS k_hat discriminates BOTH light-tailed (< 0.5) AND heavy-tailed Pareto (alpha=0.9 -> k ~ 1.11 >= 0.5)!
        rng = np.random.default_rng(23117)
        psis_ok = bkg_mod.compute_psis_khat(np.exp(rng.normal(0.0, 0.30, size=2000)))
        self.assertTrue(psis_ok["finite_var_ok"])
        self.assertLess(psis_ok["khat"], 0.5)
        u_par = rng.uniform(1e-8, 1.0, size=8000)
        psis_heavy = bkg_mod.compute_psis_khat(u_par ** (-1.0 / 0.9))
        self.assertFalse(psis_heavy["finite_var_ok"])
        self.assertGreaterEqual(psis_heavy["khat"], 0.5)

        # 3. 2-fold RB-CV variance reduction M_1 > 1 on correlated HF/LF surrogate
        x_base = rng.exponential(1.0, size=2000)
        lf = x_base
        hf = 0.9 * x_base + rng.normal(0.0, 0.1, size=2000)
        cv = bkg_mod.crossfit_rbcv_mfis_2fold(hf, lf, y2_total=1.0, v2_total=1e-6, fold_a_mask=(np.arange(2000) & 1) == 0)
        self.assertGreater(cv["m1_var_reduction"], 5.0)
        self.assertAlmostEqual(cv["mu_mfmc"], 0.9, delta=0.05)

        # 4. 5D SAT: EXACT brute-force 32-corner IE parity + brute-force cut-mask parity!
        n_ev = 3000
        vals_5d = np.column_stack([
            rng.uniform(70.0, 106.0, size=n_ev),
            rng.uniform(65.0, 180.0, size=n_ev),
            rng.uniform(0.5, 15.0, size=n_ev),
            rng.uniform(2.0, 13.0, size=n_ev),
            rng.uniform(0.5, 4.2, size=n_ev),
        ])
        ws = rng.uniform(0.05, 0.5, size=n_ev)
        wb = rng.uniform(0.005, 0.05, size=n_ev)
        tb = rng.integers(0, 35, size=n_ev)
        sat_cpu = xsec_mod.build_and_screen_5d_sat_fp64(vals_5d, ws, wb, tb, max_wps_screen=5000, device="cpu", return_sat_array=True)
        # Verify 32-corner inclusion-exclusion query EQUALS exact brute-force sum of underlying 5D box cells!
        lo_b, hi_b = (2, 1, 1, 2, 1), (10, 8, 7, 9, 8)
        q_box = xsec_mod.query_5d_sat_box(sat_cpu["sat_padded"], lo_b, hi_b)
        m_box_bf = np.ones(n_ev, dtype=bool)
        for d in range(5):
            ax = xsec_mod.SAT5D_AXES[d]
            if xsec_mod.SAT5D_OPS[d] == "<":
                idx_d = np.searchsorted(ax, vals_5d[:, d], side="right")
                m_box_bf &= (idx_d >= lo_b[d]) & (idx_d < hi_b[d])
            else:
                idx_d = np.searchsorted(ax, vals_5d[:, d], side="left") - 1
                m_box_bf &= (idx_d >= lo_b[d]) & (idx_d < hi_b[d])
        self.assertAlmostEqual(float(q_box[0]), float(np.sum(ws[m_box_bf])), places=10)
        self.assertAlmostEqual(float(q_box[1]), float(np.sum(wb[m_box_bf])), places=10)

        # Verify exact match of a random cell against brute-force cut mask
        c_test = (11, 6, 4, 4, 5)  # r<100, pz>100, dchi2<4.5, dt>4.5, q<1.8
        m_bf = (
            (vals_5d[:, 0] < xsec_mod.SAT5D_AXES[0][c_test[0]])
            & (vals_5d[:, 1] > xsec_mod.SAT5D_AXES[1][c_test[1]])
            & (vals_5d[:, 2] < xsec_mod.SAT5D_AXES[2][c_test[2]])
            & (vals_5d[:, 3] > xsec_mod.SAT5D_AXES[3][c_test[3]])
            & (vals_5d[:, 4] < xsec_mod.SAT5D_AXES[4][c_test[4]])
        )
        self.assertAlmostEqual(float(sat_cpu["sat_array"][c_test][0]), float(np.sum(ws[m_bf])), places=10)

        # 5. neos-INFERNO V2 constant-VRAM 2-pass adjoint on CPU: inject canonical NaN dt_comb_bs on T0_quiet rows
        #    to lock 0.0 * NaN = NaN backward regression protection (`FD4 < 1e-8`)!
        rb_syn = np.clip(tb[:500] + rng.integers(-1, 2, size=500), 0, 34)
        t0_syn = (np.arange(500) % 3) == 0
        vals_5d_neos = vals_5d[:500].copy()
        vals_5d_neos[t0_syn, 3] = np.nan  # Canonical T0_quiet dt_comb_bs_4st == NaN!
        neos_res = xsec_mod.run_neos_inferno_v2_fp64(
            vals_5d_neos, ws[:500], wb[:500], tb[:500],
            phi_init=[98.0, 100.0, 5.0, 4.5, 1.6],
            phi_bounds=[(80.0, 105.0), (70.0, 130.0), (2.5, 14.0), (2.5, 12.0), (0.8, 4.0)],
            reco_bins=rb_syn, is_t0_quiet=t0_syn,
            n_truth_bins=35, n_reco_bins=35, n_steps=4, chunk_rows=128, device="cpu", verify_fd4=True,
        )
        self.assertEqual(neos_res["dtype"], "torch.float64")
        self.assertFalse(neos_res["allow_tf32"])
        self.assertTrue(neos_res["constant_vram_adjoint"])
        self.assertTrue(neos_res["fd4_check"]["passed"])
        self.assertLess(neos_res["fd4_check"]["max_rel_err"], 1e-8)

        # 6. True nested 2-fold OOF CV rejects overfitted move when BOTH OOF folds improve (+0.10 pp)
        #    YET |train - oof| = 0.25 pp >= 0.08 pp!
        def _overfit_eval(prm: dict, fold_id: int) -> dict[str, float]:
            x = int(prm.get("x", 0))
            if x == 0:
                val = 5.00
            elif x == 1:
                val = 4.65 if fold_id == 0 else 4.90  # train0: +0.35 pp, oof1: +0.10 pp
            else:
                val = 4.90 if fold_id == 0 else 4.65  # train1: +0.35 pp, oof0: +0.10 pp
            return {"J": (val / 100.0) ** 2, "rel_xsec_tot_pct": val, "diff_tikh_rms_pct": val}

        oof_rej = xsec_mod.run_bilevel_optuna_and_oof_cv(_overfit_eval, {"x": 0}, [{"x": 0}, {"x": 1}, {"x": 2}], n_trials=6)
        self.assertTrue(oof_rej["both_folds_improve"], "Both held-out OOF folds must improve (+0.10 pp)!")
        self.assertGreaterEqual(oof_rej["train_delta_inc_mean_pp"] - oof_rej["oof_delta_inc_mean_pp"], 0.20)
        self.assertGreaterEqual(oof_rej["oof_gap_pp"], 0.20)
        self.assertFalse(oof_rej["accepted_move"])
        self.assertEqual(oof_rej["selected_params"]["x"], 0)

    def test_08_b_nu_nf_exact_split_wiener_non_asimov_safe_open_and_cli_plots(self) -> None:
        # 1. Exact B_nu_nf split at truth_vz_mm = -1920.0 mm + 4ST-only rescue & disjointness!
        n_g = 200
        rng = np.random.default_rng(23119)
        vz = np.concatenate([rng.uniform(-2900.0, -1920.0, size=100), rng.uniform(-1919.0, -1500.0, size=100)])
        gcls = np.where(vz <= -1920.0, bkg_mod.GENIE_NF_RADW, bkg_mod.GENIE_NF_PBMAG)
        w_g = rng.uniform(0.1, 0.5, size=n_g)
        gn = {
            "flags_s231": np.full(n_g, bkg_mod.FLAG_IS_MC | bkg_mod.FLAG_IS_COLL, dtype=np.uint32),
            "dist_coll": np.zeros(n_g, dtype=np.int32),
            "run": np.full(n_g, 200082, dtype=np.uint32),
            "crossing_angle": np.full(n_g, -160.0, dtype=np.float32),
            "sample_kind": np.full(n_g, bkg_mod.SAMPLE_GENIE_NOM, dtype=np.uint8),
            "genie_class_2comp": gcls.astype(np.uint8),
            "truth_vz_mm": vz.astype(np.float32),
            "sample_weight": w_g,
            "t4_valid": np.ones(n_g, dtype=np.uint8),
            "t3_valid": np.concatenate([np.zeros(20, dtype=np.uint8), np.ones(180, dtype=np.uint8)]),  # 20 4ST-only!
            "t4_p0": rng.uniform(180.0, 500.0, size=n_g).astype(np.float32),
            "t4_pz0": rng.uniform(180.0, 500.0, size=n_g).astype(np.float32),
            "t3_p0": rng.uniform(180.0, 500.0, size=n_g).astype(np.float32),
            "t3_pz0": rng.uniform(180.0, 500.0, size=n_g).astype(np.float32),
            "t4_charge": rng.choice(np.array([-1, 1], dtype=np.int8), size=n_g),
            "t3_charge": rng.choice(np.array([-1, 1], dtype=np.int8), size=n_g),
            "t4_r_max_s123": rng.uniform(10.0, 80.0, size=n_g).astype(np.float32),
            "t3_r_max_s123": rng.uniform(10.0, 80.0, size=n_g).astype(np.float32),
            "t4_x_vn": rng.uniform(-30.0, 30.0, size=n_g).astype(np.float32),
            "t4_y_vn": rng.uniform(-30.0, 30.0, size=n_g).astype(np.float32),
            "t4_x_v1": rng.uniform(-30.0, 30.0, size=n_g).astype(np.float32),
            "t4_y_v1": rng.uniform(-30.0, 30.0, size=n_g).astype(np.float32),
            "t3_x_vn": rng.uniform(-30.0, 30.0, size=n_g).astype(np.float32),
            "t3_y_vn": rng.uniform(-30.0, 30.0, size=n_g).astype(np.float32),
            "t3_x_v1": rng.uniform(-30.0, 30.0, size=n_g).astype(np.float32),
            "t3_y_v1": rng.uniform(-30.0, 30.0, size=n_g).astype(np.float32),
            "pmt_q_raw": np.tile(np.array([2.0, 2.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0], dtype=np.float32), (n_g, 1)),
            "pmt_q_fit": np.tile(np.array([2.0, 2.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0], dtype=np.float32), (n_g, 1)),
            "pmt_status": np.zeros((n_g, 16), dtype=np.int32),
        }
        # Inject NaN dchi2_ift on the 20 4ST-only tracks -> MUST still pass Cat-A via 4ST-only rescue!
        sc_nan = {"dchi2_ift": np.concatenate([np.full(20, np.nan), np.ones(180)])}
        m_c2 = bkg_mod.eval_scheme_masks(gn, bkg_mod.S231SchemeRule(scheme="C2"), sc_nan, is_data=False)
        self.assertEqual(int(np.count_nonzero(m_c2["cat_a"][:20])), 20, "4ST-only tracks must be rescued!")
        self.assertEqual(int(np.count_nonzero(m_c2["cat_a"] & m_c2["cat_b1"])), 0)

        eng = bkg_mod.S231Unified43STBkgEngine({"manifest": {"blinding_leaked_data_2526": 0}, "samples": {"genie": gn}, "scores": {"genie": sc_nan}})
        r_nf, _ = eng.evaluate_b_nu_nf_and_ot(bkg_mod.S231SchemeRule(scheme="C2"), cat_scope="Total")
        self.assertAlmostEqual(r_nf.diagnostics["yield_radw"], float(np.sum(w_g[:100])), places=10)
        self.assertAlmostEqual(r_nf.diagnostics["yield_pbmag"], float(np.sum(w_g[100:])), places=10)
        self.assertAlmostEqual(r_nf.diagnostics["yield_radw"] + r_nf.diagnostics["yield_pbmag"], r_nf.total_yield, places=10)

        # 2. Non-tautological Wiener-SVD A_C cross-check on BOTH 30-bin AND 35-bin with tilted + fluctuated data!
        wsvd_35 = None
        cov_35 = None
        for n_tr, c_ln in ((30, xsec_mod.LOG_E_CENTERS_6), (35, xsec_mod.LOG_E_CENTERS_7)):
            prob = _make_synthetic_unfolding_problem(n_truth_bins=n_tr, sparse_bins=False, seed=23121 + n_tr)
            cov = xsec_mod.build_full_systematics_matrix_s231(
                prob["Ya"], prob["Yb1"], prob["Yb2"], prob["Ba"], prob["Bb1"], prob["Bb2"],
                prob["den_tot"], prob["den_box"], prob["den_lead"], d_mc=prob["d_mc"],
            )
            lnE_z = (np.tile(c_ln, 5) - float(np.mean(c_ln))) / max(float(np.std(c_ln)), 1e-12)
            mu_tilt = 1.0 + 0.08 * lnE_z[cov["active_idx"]]
            n_obs_f = rng.poisson(cov["B_stack"] + cov["Y_stack"][:, cov["active_idx"]] @ mu_tilt).astype(np.float64)
            plu_f = xsec_mod.solve_kkt_projected_newton_toys(
                cov["Y_stack"], cov["B_stack"], cov, n_toys=1, device="cpu", n_obs_override=n_obs_f[None, :]
            )
            wsvd = xsec_mod.run_wiener_svd_unfolding(
                n_obs_f, cov["Y_stack"], cov["B_stack"], cov, mu_plu=plu_f["mu_hat_all"][:, 0]
            )
            # Non-vacuous: Wiener weights strictly in (0, 1) (curved modes NOT collapsed!) AND < 0.5 sigma vs PLU!
            self.assertGreater(float(np.mean(wsvd["wiener_weights"])), 0.25)
            self.assertTrue(wsvd["agreement_lt_0p5_sigma"], f"{n_tr}-bin Wiener-SVD pull={wsvd['max_pull_vs_plu_sigma']}")
            if n_tr == 35:
                wsvd_35, cov_35 = wsvd, cov

        # 3. 6-gate SAFE-OPEN: test EVERY individual gate failure G1..G6 + shell_opened=False + 6/6 pass!
        base_g = dict(
            oof_delta_inc_pp=0.12, oof_delta_diff_pp=0.15, oof_gap_pp=0.03,
            ul90_shell_lf=5.5, ul90_shell_hf=7.8, b_nonnu_over_s_shell=0.01,
            wrong_sign_pct_100_105=0.8, vr_closure_passed=True,
            n_obs_2224_shell=45, pred_2224_shell=43.2, var_pred_2224_shell=12.0,
            z_cos2phi_cond_arc=0.6, z_4st_data_survival=0.4, shell_opened=True,
        )
        g_pass = xsec_mod.evaluate_safe_open_6gates(**base_g)
        self.assertTrue(g_pass["allow_open_105mm"])
        self.assertEqual(g_pass["r_max_s123_locked_mm"], 105.0)
        # shell_opened=False MUST stay locked at 100 mm even if 6/6 pass!
        g_closed = xsec_mod.evaluate_safe_open_6gates(**{**base_g, "shell_opened": False})
        self.assertFalse(g_closed["allow_open_105mm"])
        self.assertEqual(g_closed["r_max_s123_locked_mm"], 100.0)
        for g_override in (
            {"oof_gap_pp": 0.12}, {"ul90_shell_hf": 13.0}, {"vr_closure_passed": False},
            {"n_obs_2224_shell": 90}, {"z_cos2phi_cond_arc": 2.5}, {"z_4st_data_survival": 2.4},
        ):
            gf = xsec_mod.evaluate_safe_open_6gates(**{**base_g, **g_override})
            self.assertFalse(gf["allow_open_105mm"], f"SAFE-OPEN failed to lock on {g_override}")
            self.assertEqual(gf["r_max_s123_locked_mm"], 100.0)

        # 4. Full CLI `plot_mod.main()` round-trip test verifying exact JSON contract!
        with tempfile.TemporaryDirectory() as td:
            in_dir, out_dir = Path(td) / "in", Path(td) / "out"
            in_dir.mkdir()
            bkg_json = {
                "schema_version": bkg_mod.SCHEMA_VERSION,
                "blinding_leaked_data_2526": 0,
                "totals_by_category": {c: {"yield": 1.0 + i, "ul90": 2.0 + i, "ul95": 3.0 + i} for i, c in enumerate(plot_mod.BKG_9_ORDER)},
                "by_scope": {"Cat-A": {"B_geom": {"diagnostics": {"psis_khat_all": 0.22, "ul90_shell_100_105": 4.5}}}},
                "vr_closure": bkg_mod.eval_vr12_blind_closure({"VR1_SubA": 96.0, "VR1_SubB": 104.0, "VR2": 108.0}, {"VR1_SubA": 100.0, "VR1_SubB": 100.0, "VR2": 100.0}),
            }
            xsec_json = {
                "schema_version": bkg_mod.SCHEMA_VERSION,
                "blinding_leaked_data_2526": 0,
                "matrix_M1M2_Cons5D": {
                    "M2_5D": {
                        "rel_stat_pct": cov_35["rel_stat_pct"],
                        "rel_xsec_tot_pct": cov_35["rel_xsec_tot_pct"],
                        "diff_tikh_rms_pct": cov_35["diff_tikh_rms_pct"],
                        "cond_M": cov_35["cond_M"],
                        "ew_ratios": cov_35["ew_ratios"],
                    }
                },
                "opt_summary": {
                    "blinding_leaked_data_2526": 0,
                    "top_wps": [{"S_yield": 1200.0, "J_proxy": 0.002}],
                    "fold0_delta_inc_pp": 0.14, "fold1_delta_inc_pp": 0.11, "oof_gap_pp": 0.03,
                },
                "safe_open": g_pass,
                "kkt_toys": {
                    "blinding_leaked_data_2526": 0, "n_toys": 1000, "n_converged": 1000,
                    "toy_bias_pct": 0.01, "cov68_pct": 68.2, "cov95_pct": 95.1,
                    "S_hat_rel_pct": [0.0, 0.5, -0.5, 0.2, -0.3],
                },
                "fake_data_6_closures": {
                    "blinding_leaked_data_2526": 0,
                    "models": {f"M{i}_Shift": {"pull_sigma": 0.08 * i, "passed": True} for i in range(1, 7)},
                },
                "wiener_svd": {
                    "blinding_leaked_data_2526": 0,
                    "n_truth_bins": wsvd_35["n_truth_bins"],
                    "active_idx": wsvd_35["active_idx"],
                    "max_pull_vs_plu_sigma": wsvd_35["max_pull_vs_plu_sigma"],
                    "agreement_lt_0p5_sigma": wsvd_35["agreement_lt_0p5_sigma"],
                    "pulls_vs_plu_sigma": wsvd_35["pulls_vs_plu_sigma"].tolist(),
                    "A_C": wsvd_35["A_C"].tolist(),
                },
                "era_a_2224_closure": {
                    "blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0,
                    "lumi_era_a_fb": bkg_mod.RUN22_24_TOTAL_FB,
                    "n_obs_2224": 520, "pred_sb_2224": 510.0, "sigma_pred_2224": 25.0, "pull_sigma": 0.31,
                },
            }
            bkg_mod.write_json_atomic(in_dir / "s231_bkg_9cat_C2.json", bkg_json)
            bkg_mod.write_json_atomic(in_dir / "s231_xsec_C2_35bin.json", xsec_json)

            rc = plot_mod.main(["--in-dir", str(in_dir), "--out-dir", str(out_dir), "--schemes", "C2", "--n-truth-bins", "35"])
            self.assertEqual(rc, 0)
            master = json.loads((out_dir / "s231_master_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(master["blinding_leaked_data_2526"], 0)
            for p_str in master["artifacts"].values():
                p = Path(p_str)
                self.assertTrue(p.is_file() and p.stat().st_size > 0, f"Missing artifact: {p}")

        # 5. Cat-B2 routing (`t4_valid==0` + `v1_quiet` + `0 <= nc0 < 6`, `t4_hit_set` decode, NaN-V1 & nc0=-1 reject)
        #    AND Cat-B2 scoping in B_ineff & B_acc_timing, PLUS B_nh run=100090..100101 / dataset_id=4090..4101!
        gn_b2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in gn.items()}
        gn_b2["t4_valid"][:12] = 0
        gn_b2["t3_valid"][:12] = 1
        # Use canonical t4_hit_set (no explicit t4_n_hits_st0 column!) -> bits 18..23 = 0x3F for 4ST, 0 for ~v4
        gn_b2["t4_hit_set"] = np.where(gn_b2["t4_valid"] == 1, np.uint32(0x3F << 18), np.uint32(0))
        gn_b2["n_clusters0"] = np.full(n_g, 10, dtype=np.int32)
        gn_b2["n_clusters0"][:12] = 2
        gn_b2["n_clusters0"][10] = -1  # Invalid nc0=-1 MUST NOT enter Cat-B2!
        gn_b2["pmt_q_raw"][:12, bkg_mod.PMT_V10] = 5.0
        gn_b2["pmt_q_raw"][:12, bkg_mod.PMT_V11] = 6.0
        gn_b2["pmt_q_raw"][11, bkg_mod.PMT_V10] = np.nan  # NaN V1 MUST NOT enter Cat-B2!
        m_b2 = bkg_mod.eval_scheme_masks(gn_b2, bkg_mod.S231SchemeRule(scheme="C2"), sc_nan, is_data=False)
        self.assertEqual(int(np.count_nonzero(m_b2["cat_b2"][:10])), 10, "t4_valid==0 + v1_quiet + 0<=nc0<6 MUST route to Cat-B2!")
        self.assertFalse(bool(m_b2["cat_b2"][10]), "nc0 == -1 MUST NOT route to Cat-B2!")
        self.assertFalse(bool(m_b2["cat_b2"][11]), "NaN V1 MUST NOT route to Cat-B2!")
        self.assertEqual(int(np.count_nonzero(m_b2["cat_b2"] & m_b2["cat_a"])), 0)
        self.assertEqual(int(np.count_nonzero(m_b2["cat_b2"] & m_b2["cat_b1"])), 0)

        # Verify Cat-B2 scoping in evaluate_b_ineff & evaluate_b_acc_timing does NOT fall through to any_sr!
        dat_b2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in gn_b2.items()}
        dat_b2["is_mc"] = np.zeros(n_g, dtype=np.uint8)
        dat_b2["run"] = np.full(n_g, 15000, dtype=np.uint32)
        dat_b2["flags_s231"] = np.full(n_g, bkg_mod.FLAG_IS_COLL | bkg_mod.FLAG_IS_W1_PROMPT2H, dtype=np.uint32)
        dat_b2["pmt_q_raw"][:, bkg_mod.PMT_VN0] = 100.0
        dat_b2["pmt_q_raw"][:, bkg_mod.PMT_VN1] = 100.0
        dat_b2["sample_weight"] = np.ones(n_g, dtype=np.float64)
        eng_b2 = bkg_mod.S231Unified43STBkgEngine({
            "manifest": {"blinding_leaked_data_2526": 0},
            "samples": {"data": dat_b2},
            "scores": {"data": sc_nan},
            "calib": {
                "w7_ineff": {"n_tag0": 1e5, "k_miss1": 10.0, "n_tag1": 1e5, "k_miss0": 10.0, "n_2p": 1e6, "k_00": 0.0},
                "timing_bkg_inputs": {
                    "b1_n_cr_prompt": 1000.0, "b1_n_cr_tail0": 5.0, "b1_n_cr_tail1": 5.0,
                },
            },
        })
        r_ineff_b2 = eng_b2.evaluate_b_ineff(bkg_mod.S231SchemeRule(scheme="C2"), cat_scope="Cat-B2")
        r_ineff_tot = eng_b2.evaluate_b_ineff(bkg_mod.S231SchemeRule(scheme="C2"), cat_scope="Total")
        self.assertAlmostEqual(r_ineff_b2.diagnostics["w7_waterfall_t0_quiet"]["n_mu_prompt_sr"], 10.0, places=6)
        self.assertGreater(r_ineff_tot.diagnostics["w7_waterfall_t0_quiet"]["n_mu_prompt_sr"], 100.0)
        self.assertLess(r_ineff_b2.total_yield, r_ineff_tot.total_yield)

        r_acc_b2 = eng_b2.evaluate_b_acc_timing(bkg_mod.S231SchemeRule(scheme="C2", include_delayed_t12=True), cat_scope="Cat-B2", verify_frozen=False)
        r_acc_tot = eng_b2.evaluate_b_acc_timing(bkg_mod.S231SchemeRule(scheme="C2", include_delayed_t12=True), cat_scope="Total", verify_frozen=False)
        self.assertLess(r_acc_b2.total_yield, r_acc_tot.total_yield)

        # Verify B_nh distinguishes FTFP vs QGSP using canonical run=100090..100101 & uint16 dataset_id=4090..4101!
        nh_arr = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in gn.items()}
        nh_arr["sample_kind"] = np.full(n_g, bkg_mod.SAMPLE_NH, dtype=np.uint8)
        nh_arr["run"] = np.where(np.arange(n_g) < 100, 100090, 100096).astype(np.uint32)
        nh_arr["dataset_id"] = np.where(np.arange(n_g) < 100, 4090, 4096).astype(np.uint16)
        eng_nh = bkg_mod.S231Unified43STBkgEngine({"manifest": {"blinding_leaked_data_2526": 0}, "samples": {"nh": nh_arr}, "scores": {"nh": sc_nan}})
        r_nh = eng_nh.evaluate_b_nh(bkg_mod.S231SchemeRule(scheme="C2"), cat_scope="Total")
        self.assertTrue(r_nh.diagnostics["has_ftfp_and_qgsp"])
        self.assertEqual(r_nh.diagnostics["n_pass_raw"], 100, "B_nh must NOT double-count FTFP + QGSP!")

    def test_09_gpu_fp64_parity_strict(self) -> None:
        """Dedicated strict IEEE-754 FP64 GPU-vs-CPU parity suite (explicit skipTest if GPU unavailable!)."""
        gpu_ok, gpu_msg = bkg_mod.check_gpu_vram_budget(1.0)
        if not gpu_ok:
            self.skipTest(f"CUDA GPU or 1.0 GiB VRAM headroom unavailable: {gpu_msg}")

        # 1. Shared n_obs_32 KKT Active-Set Projected-Newton GPU vs CPU parity (zero RNG desync!)
        prob = _make_synthetic_unfolding_problem(n_truth_bins=35, sparse_bins=True, seed=23109)
        cov = xsec_mod.build_full_systematics_matrix_s231(
            prob["Ya"], prob["Yb1"], prob["Yb2"],
            prob["Ba"], prob["Bb1"], prob["Bb2"],
            prob["den_tot"], prob["den_box"], prob["den_lead"],
            align_model="M2", halbach_mode="5D", d_mc=prob["d_mc"],
        )
        rng = np.random.default_rng(231099)
        n_obs_32 = rng.poisson(cov["nu_nom"][None, :], size=(32, cov["nu_nom"].size)).astype(np.float64)
        t_cpu = xsec_mod.solve_kkt_projected_newton_toys(
            cov["Y_stack"], cov["B_stack"], cov, n_toys=32, mu_min=1e-6, tol_kkt=1e-10,
            device="cpu", n_obs_override=n_obs_32,
        )
        t_gpu = xsec_mod.solve_kkt_projected_newton_toys(
            cov["Y_stack"], cov["B_stack"], cov, n_toys=32, mu_min=1e-6, tol_kkt=1e-10,
            device="cuda_strict", n_obs_override=n_obs_32,
        )
        self.assertEqual(t_cpu["n_converged"], 32)
        self.assertEqual(t_gpu["n_converged"], 32)
        self.assertLess(float(np.max(np.abs(t_gpu["mu_hat_all"] - t_cpu["mu_hat_all"]))), 1e-7)

        # 2. f^(2) 3D-field GPU vs CPU < 1e-12 FP64 parity
        fg = bkg_mod.make_analytic_faser_field_grid_3d()
        p_f2 = bkg_mod.verify_f2_gpu_cpu_fp64_parity(fg, n_rays=256, tol=1e-12, require_gpu=True)
        self.assertTrue(p_f2["gpu_tested"])
        self.assertTrue(p_f2["passed"], f"f^(2) GPU FP64 parity failed: {p_f2}")

        # 3. 5D SAT full-array GPU vs CPU < 1e-12 parity
        n_ev = 3000
        vals_5d = np.column_stack([
            rng.uniform(70.0, 106.0, size=n_ev),
            rng.uniform(65.0, 180.0, size=n_ev),
            rng.uniform(0.5, 15.0, size=n_ev),
            rng.uniform(2.0, 13.0, size=n_ev),
            rng.uniform(0.5, 4.2, size=n_ev),
        ])
        ws = rng.uniform(0.05, 0.5, size=n_ev)
        wb = rng.uniform(0.005, 0.05, size=n_ev)
        tb = rng.integers(0, 35, size=n_ev)
        sat_cpu = xsec_mod.build_and_screen_5d_sat_fp64(vals_5d, ws, wb, tb, max_wps_screen=5000, device="cpu", return_sat_array=True)
        sat_gpu = xsec_mod.build_and_screen_5d_sat_fp64(vals_5d, ws, wb, tb, max_wps_screen=5000, device="cuda_strict", return_sat_array=True)
        self.assertLess(float(np.max(np.abs(sat_gpu["sat_array"] - sat_cpu["sat_array"]))), 1e-12)
        self.assertEqual(sat_gpu["top_wps"][0]["cell_idx"], sat_cpu["top_wps"][0]["cell_idx"])

        # 4. neos-INFERNO V2 constant-VRAM 2-pass adjoint on cuda_strict: strict FP64, allow_tf32=False, FD4 < 1e-8
        import torch  # type: ignore

        if not torch.cuda.is_available():
            self.skipTest("PyTorch CUDA unavailable in current environment")
        rb_syn = np.clip(tb + rng.choice([-1, 0, 1], size=n_ev, p=[0.12, 0.76, 0.12]), 0, 34)
        t0_syn = (np.arange(n_ev) % 3) == 0
        vals_5d_gpu = vals_5d.copy()
        vals_5d_gpu[t0_syn, 3] = np.nan
        neos_gpu = xsec_mod.run_neos_inferno_v2_fp64(
            vals_5d_gpu, ws, wb, tb,
            phi_init=[98.0, 100.0, 5.0, 4.5, 1.6],
            phi_bounds=[(80.0, 105.0), (70.0, 130.0), (2.5, 14.0), (2.5, 12.0), (0.8, 4.0)],
            reco_bins=rb_syn, is_t0_quiet=t0_syn,
            n_truth_bins=35, n_reco_bins=35, n_steps=4, chunk_rows=512, device="cuda_strict", verify_fd4=True,
        )
        self.assertEqual(neos_gpu["dtype"], "torch.float64")
        self.assertFalse(neos_gpu["allow_tf32"])
        self.assertTrue(neos_gpu["constant_vram_adjoint"])
        self.assertTrue(neos_gpu["fd4_check"]["passed"])
        self.assertLess(neos_gpu["fd4_check"]["max_rel_err"], 1e-8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
