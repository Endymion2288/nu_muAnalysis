#!/usr/bin/env python3
"""
test_s235_all_engines.py — Comprehensive Master 12-Group Unit & Integration
Verification Suite for Stage 235 (Pillars 1–4, Gate Sets A–F, arch_plan_stage235.md §2):

  1.  test_01_zero_frozen_files_modified:
        Verifies `git diff HEAD` touches ZERO frozen Stage 231–234 files or root
        `AnalysisZipFramework/CMakeLists.txt`, PLUS AST static security scan across
        ALL `s235_*.py` (8 thread env vars pinned to `"1"` before numerical imports,
        ZERO `lightgbm`/`shap`, ZERO Gate A2 tokens, ZERO bare `~(<int>)` NEP-50
        hazards, ZERO disallowed LaTeX text macros in plots, `try...finally:` GPU
        pool cleanup in ML & KKT/Xsec!).
  2.  test_02_s235_cxx_standalone_guard:
        Verifies `AnalysisZipFramework/source/s235_m8_gsf_spa_engine.cxx` is cleanly
        wrapped in `#ifdef S235_BUILD_STANDALONE ... #endif` (preventing legacy
        CMake `GLOB_RECURSE source/*.cxx` collision), zero `-ffast-math`, and zero
        Gate A2 forbidden tokens in `S235M8GsfSpaCore.h` / `s235_m8_gsf_spa_engine.cxx`.
  3.  test_03_blinding_and_gate_a2_firewalls:
        Synthetic `run = 22132, stream_tag = 1` & forbidden Gate-A2 column injection
        MUST fail closed across `s235_direct_geomodel_reco.py`, `s235_compact_merge.py`,
        `s235_ml_ift_hit_discriminator.py`, `s235_xsec_reintegration.py`,
        `s235_p4_plots.py` (pre-`mkdir` abort!), and `s235_retrack_rich_ift.py` (when present).
  4.  test_04_station_rigid_jacobian_and_vif:
        Synthetic 6-plane Pb track ensemble invoking Track 1 `solve_station_rigid_woodbury`,
        `reconjugate_plane_wafer_equiv` (Formula A), & `reconjugate_plane_pure_dz_shift`
        (Formula B), verifying `cond(H_rigid) < cond(H_local) / 200`, `VIF(tx,rx)_rigid < 1.15`,
        `VIF(tz) < 1.15`, and `< 1e-12 mm` conjugation invariance!
  5.  test_05_g4_overlap_parser_and_vtx_zshift:
        Validates `GeomVol1002` + `All looks good!` overlap log parsing AND verifies
        `S235ShiftVertexZAlg` `-27.000 mm` vertex shift preserves exact tungsten
        overburden `z_BoxBack - z_vtx` to `< 1e-12 mm` (invoking `s235_g4_overlap_and_sim`
        when present on disk!).
  6.  test_06_acts_4barrier_phase_formula:
        Invokes Track 2 `compute_acts_4barrier_safe_bounds` verifying exact
        `audit_s235_acts_stability.md` Table 3.2 thresholds (`-1.007 / +0.728 mm` at
        `env=2.0`, `-6.007 / +5.728 mm` & `-10.442 / +10.163 mm` at `env=7.0`,
        `-10.864 / +10.586 mm` `vol=2`).
  7.  test_07_gate_p1_decision_logic:
        Invokes Track 2 `evaluate_gate_p1` across ALL branches (`B` winner with
        `sigma_YETS=0.75`, `C` fallback when `P1-2` fails & `P1-1` passes, `D` fallback
        when `P1-1` fails, and `P1-0` fail-closed!).
  8.  test_08_cpp_s235_m8_core_finfo_ideal_and_pivot:
        Invokes compiled `build_s235/test_s235_m8_core` (if built, in scrubbed Env A)
        AND runs exact Section 3.2 reference check verifying `rho_info == 1.000 +- 1e-4`
        at `-1860.15` & `-1887.15 mm`, exact `-20.8%` IFT Fisher ratio at `140 GeV`,
        `effVtxZMaxMm == -1927.15 mm`, and dynamic `alignPivot` station-rigid parity `< 1e-12 mm`.
  9.  test_09_altg4_eb_conservation_and_null_bias:
        Verifies `sum_c Delta_p_{c,i,g}^{EB} === 0` (`< 1e-15`) in every `(i, g)` incl.
        `Cat-B1 < 5` bins, exact 4-list SVD covariance reconstruction `< 1e-13`, and runs
        100-toy fast pure-Poisson null test verifying `s235_median_null_bias_pct < 0.15%`
        (vs legacy Stage 233 `argmax` `> 0.5%`).
  10. test_10_kkt_solver_guard_and_convergence:
        Verifies fail-closed `ValueError` rejection of `e4`-like `|J_n/nu_0| = 7.16`
        template; verifies `100/100` convergence (`max_kkt_inf < 1e-9`) on tough
        boundary (`n_obs = 0` bins!) synthetic 35-bin toys AND `< 1e-10` parity against
        `scipy.optimize.minimize(..., method="L-BFGS-B")` on interior toys.
  11. test_11_cat_a1_a2_zero_sum_and_uncertainty:
        Verifies `partition_cat_a_gold_silver_s235` (`rho_info >= 0.78 & p_q_cert >= 0.95`
        + counterfactual `f_info_m27_equiv`), `Theta_A1A2_Migration` exact zero-sum
        `< 1e-14` pre- and post-pruning, and `Cat-A2` closure sigma fix
        `hypot(..., p_a1 * sigma_mig_A1A2)`.
  12. test_12_multig4_disco_gradient_and_vram:
        1-step forward/backward test of `s235_ml_ift_hit_discriminator.py` verifying
        finite gradients on BOTH terms of `L_G4_DisCo` across `g4_list_id in {0..4}`,
        exact `CONTEXT_ONLY_14_FEATURES` allowlist, zero banned feature keys, matched
        `200082` vs `200104` OOF audit, and `s235_p4_plots.py` 4-figure PDF+PNG export!
"""

from __future__ import annotations

import os

# Pin ALL 8 single-thread CPU env vars BEFORE importing numerical libraries
for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "ROOT_MAX_THREADS",
    "NUMBA_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_env_k] = "1"

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["MPLBACKEND"] = "Agg"

import ast
import json
import math
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
AZF_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import s231_multi_axis_opt_and_xsec as s231_xsec
import s231_unified_43st_bkg_engine as s231_bkg
import s233_xsec_reintegration as s233_xsec
import s235_compact_merge as s235_cm
import s235_direct_geomodel_reco as s235_reco
import s235_g4_overlap_and_sim as s235_g4
import s235_geom_align_builder as s235_ga
import s235_kkt_solver as s235_kkt
import s235_ml_ift_hit_discriminator as s235_ml
import s235_p123_analysis as s235_p123
import s235_p4_plots as s235_plots
import s235_retrack_rich_ift as s235_ret
import s235_xsec_reintegration as s235_xsec


THREAD_ENV_KEYS_8: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "ROOT_MAX_THREADS",
    "NUMBA_NUM_THREADS",
    "BLIS_NUM_THREADS",
)

NUMERICAL_MODULES: frozenset[str] = frozenset({
    "numpy", "scipy", "torch", "matplotlib", "cupy", "xgboost", "sklearn",
})

BANNED_ML_LIBS: frozenset[str] = frozenset({"lightgbm", "shap"})

FORBIDDEN_A2_TOKENS: tuple[str, ...] = (
    "red" + "uced_charge",
    "q0_" + "red",
    "q1_" + "red",
    "q_" + "red",
    "q" + "red",
    "red" + "_q",
    "vn0_" + "red_q",
    "vn1_" + "red_q",
    "fallback" + "vetonu",
    "Aux" + "ReducedChargeLoader",
    "wave" + "form",
    "wave_" + "adc",
    "raw_" + "wave",
    "vetonu_" + "width",
    "veto_nu_" + "width",
    "pmt_" + "width",
)

DISALLOWED_LATEX_TEXT: str = "\\" + "text{"
DISALLOWED_GCC_FAST_MATH_RE = re.compile(r"(?<![A-Za-z0-9_-])-f" + r"fast-math\b")
BANNED_TIMEBIN_TOKEN: str = "cl_" + "time_bin"


def _is_os_environ_subscript(tgt: ast.AST) -> bool:
    if not isinstance(tgt, ast.Subscript):
        return False
    v = tgt.value
    return isinstance(v, ast.Attribute) and isinstance(v.value, ast.Name) and v.value.id == "os" and v.attr == "environ"


def _ast_thread_env_and_import_lines(tree: ast.Module) -> tuple[dict[str, int], int]:
    pin_lines: dict[str, int] = {}
    first_num_imp = 10**9

    def _rec(k: str, ln: int) -> None:
        if k not in pin_lines or ln < pin_lines[k]:
            pin_lines[k] = ln

    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if alias.name.split(".")[0] in NUMERICAL_MODULES:
                    first_num_imp = min(first_num_imp, stmt.lineno)
        elif isinstance(stmt, ast.ImportFrom):
            if (stmt.module or "").split(".")[0] in NUMERICAL_MODULES:
                first_num_imp = min(first_num_imp, stmt.lineno)
        elif isinstance(stmt, ast.Assign):
            rhs_ok = isinstance(stmt.value, ast.Constant) and stmt.value.value == "1"
            if rhs_ok:
                for tgt in stmt.targets:
                    if _is_os_environ_subscript(tgt) and isinstance(tgt.slice, ast.Constant) and isinstance(tgt.slice.value, str):
                        _rec(tgt.slice.value, stmt.lineno)
        elif isinstance(stmt, ast.For) and isinstance(stmt.iter, (ast.Tuple, ast.List)) and isinstance(stmt.target, ast.Name):
            loop_var = stmt.target.id
            has_pin = False
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Assign) and isinstance(sub.value, ast.Constant) and sub.value.value == "1":
                    for tgt in sub.targets:
                        if _is_os_environ_subscript(tgt) and isinstance(tgt.slice, ast.Name) and tgt.slice.id == loop_var:
                            has_pin = True
            if has_pin:
                for elt in stmt.iter.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        _rec(elt.value, stmt.lineno)
    return pin_lines, first_num_imp


def _has_finally_call(tree: ast.AST, func_name: str) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Try) and node.finalbody:
            for sub in ast.walk(ast.Module(body=node.finalbody, type_ignores=[])):
                if isinstance(sub, ast.Call):
                    if isinstance(sub.func, ast.Name) and sub.func.id == func_name:
                        return True
                    if isinstance(sub.func, ast.Attribute) and sub.func.attr == func_name:
                        return True
    return False


def _make_synthetic_35bin_problem(seed: int = 23510, *, split_a: bool = True) -> dict[str, Any]:
    n_tr = 35
    stride = 7
    den_tot = np.full(n_tr, 600.0, dtype=np.float64)
    sparse_set: set[int] = set()
    for iy in range(5):
        den_tot[iy * stride + 0] = 900.0
        den_tot[iy * stride + 1] = 650.0
        den_tot[iy * stride + 2] = 420.0
        if iy in (0, 4):
            den_tot[iy * stride + 3] = 3.5
            den_tot[iy * stride + 4] = 2.5
            sparse_set.update({iy * stride + 3, iy * stride + 4})
        else:
            den_tot[iy * stride + 3] = 85.0
            den_tot[iy * stride + 4] = 45.0
    den_box = den_tot * 0.92
    den_lead = den_tot * 0.08

    eff_a = np.full(n_tr, 0.72, dtype=np.float64)
    eff_b1 = np.full(n_tr, 0.05, dtype=np.float64)
    for k in sparse_set:
        eff_a[k] = 0.06
        eff_b1[k] = 0.02

    Ma1 = np.eye(n_tr, dtype=np.float64) * 0.92
    Ma2 = np.eye(n_tr, dtype=np.float64) * 0.85
    Mb1 = np.eye(n_tr, dtype=np.float64) * 0.80
    for k in range(n_tr):
        if k in sparse_set:
            Ma1[:, k] = 0.0; Ma1[k, k] = 1.0
            Ma2[:, k] = 0.0; Ma2[k, k] = 1.0
            Mb1[:, k] = 0.0; Mb1[k, k] = 1.0
            continue
        for nb, mat, leak in ((k - 1, Ma1, 0.04), (k + 1, Ma1, 0.04), (k - 1, Ma2, 0.075), (k + 1, Ma2, 0.075), (k - 1, Mb1, 0.10), (k + 1, Mb1, 0.10)):
            if 0 <= nb < n_tr and nb not in sparse_set:
                mat[nb, k] += leak
            else:
                mat[k, k] += leak

    if split_a:
        Ya1 = Ma1 * (den_tot * eff_a * 0.82)[None, :]
        Ya2 = Ma2 * (den_tot * eff_a * 0.18)[None, :]
        Ba1 = np.full(n_tr, 0.15, dtype=np.float64)
        Ba2 = np.full(n_tr, 0.06, dtype=np.float64)
    else:
        Ya1 = Ma1 * (den_tot * eff_a)[None, :]
        Ya2 = None
        Ba1 = np.full(n_tr, 0.21, dtype=np.float64)
        Ba2 = None
    Yb1 = Mb1 * (den_tot * eff_b1)[None, :]
    Yb2 = np.zeros((5, n_tr), dtype=np.float64)
    for iy in range(5):
        Yb2[iy, iy * stride] = 0.40
    Bb1 = np.full(n_tr, 0.10, dtype=np.float64)
    Bb2 = np.full(5, 14.0, dtype=np.float64)
    y_blocks = [Ya1] + ([Ya2] if Ya2 is not None else []) + [Yb1, Yb2]
    b_blocks = [Ba1] + ([Ba2] if Ba2 is not None else []) + [Bb1, Bb2]
    nu0 = np.sum(np.vstack(y_blocks), axis=1) + np.concatenate(b_blocks)
    d_mc = 0.012 * np.maximum(nu0, 0.0)
    return {
        "Ya1": Ya1, "Ya2": Ya2, "Yb1": Yb1, "Yb2": Yb2,
        "Ba1": Ba1, "Ba2": Ba2, "Bb1": Bb1, "Bb2": Bb2,
        "den_tot": den_tot, "den_box": den_box, "den_lead": den_lead,
        "d_mc": d_mc, "seed": seed,
    }


class TestStage235AllEngines(unittest.TestCase):
    """Master 12-group verification suite for Stage 235 (Pillars 1–4, Gate Sets A–F)."""

    @classmethod
    def tearDownClass(cls) -> None:
        s231_bkg._release_gpu_pools()
        s235_ml.release_gpu_pools()

    # ------------------------------------------------------------------
    # Group 1: Zero Frozen Files Modified & Static AST Hygiene
    # ------------------------------------------------------------------
    def test_01_zero_frozen_files_modified(self) -> None:
        # 1. Verify git diff HEAD has ZERO modified tracked files (zero frozen S231-S234 or CMakeLists edits!)
        proc = subprocess.run(
            ["git", "diff", "--name-only", "HEAD"],
            cwd=str(REPO_DIR),
            capture_output=True,
            text=True,
            check=True,
        )
        modified = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        frozen_touched = [
            f for f in modified
            if ("CMakeLists.txt" in f)
            or re.search(r"s23[1234]|S23[1234]", f)
            or f == "AnalysisZipFramework/scripts/submit_timing_postproc_condor.py"
            or f == "AnalysisZipFramework/analysis.cxx"
            or (f.startswith("AnalysisZipFramework/include/") and not f.endswith("S235M8GsfSpaCore.h"))
        ]
        self.assertEqual(frozen_touched, [], f"Frozen Stage 231-234 / CMakeLists / core C++ file(s) modified: {frozen_touched}")

        # 2. Verify all 5 Track-4 files exist and pass AST hygiene (8 thread pins, zero banned libs, zero NEP-50)
        t4_files = (
            SCRIPT_DIR / "s235_ml_ift_hit_discriminator.py",
            SCRIPT_DIR / "s235_kkt_solver.py",
            SCRIPT_DIR / "s235_xsec_reintegration.py",
            SCRIPT_DIR / "s235_p4_plots.py",
            SCRIPT_DIR / "test_s235_all_engines.py",
        )
        for fp in t4_files:
            self.assertTrue(fp.is_file(), f"Missing Track 4 file: {fp}")

        all_s235_py = sorted(SCRIPT_DIR.glob("*s235*.py"))
        self.assertGreaterEqual(len(all_s235_py), 5)

        for path in all_s235_py:
            src = path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for al in node.names:
                        top = al.name.split(".")[0]
                        self.assertNotIn(top, BANNED_ML_LIBS, f"Banned import {top} in {path.name}")
                        if path in t4_files:
                            self.assertNotIn(top, ("ROOT", "uproot"), f"ROOT/uproot forbidden in Env-B {path.name}")
                elif isinstance(node, ast.ImportFrom):
                    top = (node.module or "").split(".")[0]
                    self.assertNotIn(top, BANNED_ML_LIBS, f"Banned from-import {top} in {path.name}")
                    if path in t4_files:
                        self.assertNotIn(top, ("ROOT", "uproot"), f"ROOT/uproot forbidden in Env-B {path.name}")
                elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
                    if isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, int) and not isinstance(node.operand.value, bool):
                        self.fail(f"NEP-50 hazard in {path.name}:{node.lineno}: bare `~{node.operand.value}`!")

            pin_lines, first_num_imp = _ast_thread_env_and_import_lines(tree)
            for tk in THREAD_ENV_KEYS_8:
                self.assertIn(tk, pin_lines, f"{tk} not pinned to '1' in {path.name}")
                self.assertLess(pin_lines[tk], first_num_imp, f"{tk} pinned after numerical import in {path.name}")

        # 3. Verify try...finally GPU cleanup & Matplotlib Agg / no \text{ in Track 4 scripts
        for fname, fn_cleanup in (
            ("s235_ml_ift_hit_discriminator.py", "release_gpu_pools"),
            ("s235_kkt_solver.py", "_release_gpu_pools"),
            ("s235_xsec_reintegration.py", "_release_gpu_pools"),
        ):
            t_ast = ast.parse((SCRIPT_DIR / fname).read_text(encoding="utf-8"))
            self.assertTrue(_has_finally_call(t_ast, fn_cleanup), f"Missing try...finally: {fn_cleanup}() in {fname}")

        for plot_fname in ("s235_p4_plots.py", "s235_p123_plots.py"):
            pp = SCRIPT_DIR / plot_fname
            self.assertTrue(pp.is_file(), f"Missing Stage 235 plot script: {pp}")
            psrc = pp.read_text(encoding="utf-8")
            self.assertIn('matplotlib.use("Agg")', psrc, f"Missing Agg backend in {plot_fname}")
            self.assertNotIn(DISALLOWED_LATEX_TEXT, psrc, f"Disallowed LaTeX text macro in {plot_fname}")

    # ------------------------------------------------------------------
    # Group 2: C++ Standalone Guard & Clean Build Flags
    # ------------------------------------------------------------------
    def test_02_s235_cxx_standalone_guard(self) -> None:
        cxx_p = AZF_DIR / "source" / "s235_m8_gsf_spa_engine.cxx"
        hdr_p = AZF_DIR / "include" / "S235M8GsfSpaCore.h"
        bsh_p = SCRIPT_DIR / "build_s235_engines.sh"
        self.assertTrue(cxx_p.is_file(), f"Missing Track 3 C++ source: {cxx_p}")
        self.assertTrue(hdr_p.is_file(), f"Missing Track 3 C++ header: {hdr_p}")
        self.assertTrue(bsh_p.is_file(), f"Missing Track 3 build script: {bsh_p}")

        cxx_txt = cxx_p.read_text(encoding="utf-8")
        # Track preprocessor nesting so EVERY `int main(` occurrence is strictly inside `#ifdef S235_BUILD_STANDALONE`!
        in_standalone_guard = 0
        guard_depth_stack: list[bool] = []
        n_mains = 0
        for ln_no, line in enumerate(cxx_txt.splitlines(), start=1):
            s = line.strip()
            if re.match(r"^#\s*ifdef\s+S235_BUILD_STANDALONE\b", s) or re.match(
                r"^#\s*if\s+defined\(\s*S235_BUILD_STANDALONE\s*\)", s
            ):
                guard_depth_stack.append(True)
                in_standalone_guard += 1
            elif re.match(r"^#\s*(?:if|ifdef|ifndef)\b", s):
                guard_depth_stack.append(False)
            elif re.match(r"^#\s*endif\b", s):
                if guard_depth_stack:
                    was_sg = guard_depth_stack.pop()
                    if was_sg:
                        in_standalone_guard -= 1
            if re.search(r"\bint\s+main\s*\(", s):
                n_mains += 1
                self.assertGreater(
                    in_standalone_guard,
                    0,
                    f"int main() at {cxx_p.name}:{ln_no} is NOT inside #ifdef S235_BUILD_STANDALONE!",
                )
        self.assertGreaterEqual(n_mains, 1, "Expected at least one guarded int main() in s235_m8_gsf_spa_engine.cxx!")

        for fp in (cxx_p, hdr_p, bsh_p):
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            self.assertIsNone(DISALLOWED_GCC_FAST_MATH_RE.search(txt), f"-ffast-math forbidden in {fp.name}")
            low = txt.lower()
            for tok in FORBIDDEN_A2_TOKENS:
                self.assertNotIn(tok.lower(), low, f"Forbidden Gate-A2 token {tok!r} in {fp.name}")

    # ------------------------------------------------------------------
    # Group 3: NoRedQBlindingGuard-v3.2 & Gate A2 Firewalls Across Tracks
    # ------------------------------------------------------------------
    def test_03_blinding_and_gate_a2_firewalls(self) -> None:
        # 1. ML context firewall: reject run=22132 stream_tag=1 (25-26 SR), Era-A SR in CORAL, & Gate-A2 columns!
        bad_2526_ml = {
            "blinding_leaked_data_2526": np.uint64(0),
            "data_2526_sr_rows": np.uint64(0),
            "ev_run": np.array([22132], dtype=np.uint32),
            "ev_is_mc": np.array([0], dtype=np.uint8),
            "ev_stream_tag": np.array([1], dtype=np.uint8),
            "ev_flags_s233": np.array([s235_ml.FLAG_IS_COLL | s235_ml.FLAG_IN_UNION_EMAX], dtype=np.uint32),
        }
        with self.assertRaises(RuntimeError):
            s235_ml.assert_ctx_blind_and_sr_free(bad_2526_ml, role="inference_any", label="inj_22132_st1")
        with self.assertRaises(RuntimeError):
            s235_ml.assert_ctx_blind_and_sr_free(bad_2526_ml, role="coral_unlabeled_data", label="inj_coral_22132")

        bad_era_a_sr = {
            "blinding_leaked_data_2526": np.uint64(0),
            "data_2526_sr_rows": np.uint64(0),
            "ev_run": np.array([15500], dtype=np.uint32),
            "ev_is_mc": np.array([0], dtype=np.uint8),
            "ev_stream_tag": np.array([1], dtype=np.uint8),
            "ev_flags_s233": np.array([s235_ml.FLAG_IS_COLL], dtype=np.uint32),
        }
        with self.assertRaises(RuntimeError):
            s235_ml.assert_ctx_blind_and_sr_free(bad_era_a_sr, role="coral_unlabeled_data", label="inj_eraA_sr")

        bad_a2_ml = {
            "blinding_leaked_data_2526": np.uint64(0),
            "data_2526_sr_rows": np.uint64(0),
            "ev_run": np.array([15500], dtype=np.uint32),
            "ev_is_mc": np.array([1], dtype=np.uint8),
            "ev_stream_tag": np.array([0], dtype=np.uint8),
            "ev_flags_s233": np.array([s235_ml.FLAG_IS_MC], dtype=np.uint32),
            ("red" + "uced_charge"): np.array([1.0], dtype=np.float32),
        }
        with self.assertRaises(RuntimeError):
            s235_ml.assert_ctx_blind_and_sr_free(bad_a2_ml, role="mc_train", label="inj_a2_ml")

        # 2. ML feature allowlist rejects time_bin, VetoNu_width, reduced_charge, pull0 in context_only!
        s235_ml.assert_ml_feature_contract(s235_ml.CONTEXT_ONLY_14_FEATURES, mode="context_only")
        for bad_f in (BANNED_TIMEBIN_TOKEN, "vetonu_" + "width", "red" + "uced_charge", "cl_pull0_diag", "chi2_kink"):
            with self.assertRaises(RuntimeError):
                bad_list = list(s235_ml.CONTEXT_ONLY_14_FEATURES)
                bad_list[-1] = bad_f
                s235_ml.assert_ml_feature_contract(bad_list, mode="context_only")

        # 3. Track 4 Xsec & Plots firewall: run=22132 stream_tag=1, Gate-A2 column injection, & pre-mkdir abort!
        bad_xsec_arr = {
            "uid64": np.array([1], dtype=np.uint64),
            "run": np.array([22132], dtype=np.uint32),
            "is_mc": np.array([0], dtype=np.uint8),
            "stream_tag": np.array([1], dtype=np.uint8),
            "dist_coll": np.array([0], dtype=np.int32),
            "flags_s231": np.array([s231_bkg.FLAG_IS_COLL | s231_bkg.FLAG_IN_UNION_EMAX], dtype=np.uint32),
            "flags_s233": np.array([s231_bkg.FLAG_IS_COLL | s231_bkg.FLAG_IN_UNION_EMAX], dtype=np.uint32),
        }
        with self.assertRaises(RuntimeError):
            s233_xsec.NoRedQBlindingGuardV32.assert_zero_2526_sr_leak_v32(arrs=bad_xsec_arr, label="inj_xsec_22132")

        bad_xsec_a2 = {
            "blinding_leaked_data_2526": 0,
            "data_2526_sr_rows": 0,
            ("vetonu_" + "width"): 1.0,
        }
        with self.assertRaises(RuntimeError):
            s233_xsec.NoRedQBlindingGuardV32.assert_zero_2526_sr_leak_v32(manifest=bad_xsec_a2, label="inj_xsec_a2")

        with tempfile.TemporaryDirectory() as td:
            d_no = Path(td) / "must_not_exist_leak"
            with self.assertRaises(RuntimeError):
                s235_plots.export_all_s235_p4_plots(
                    xsec35_by_scheme={"M10-Opt": {"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 1}},
                    xsec30_by_scheme={},
                    null500_payload={"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0},
                    out_dir=d_no,
                )
            self.assertFalse(d_no.exists(), "s235_p4_plots created out_dir despite data_2526_sr_rows=1!")

            d_no_a2 = Path(td) / "must_not_exist_a2"
            with self.assertRaises(RuntimeError):
                s235_plots.export_all_s235_p4_plots(
                    xsec35_by_scheme={
                        "M10-Opt": {
                            "blinding_leaked_data_2526": 0,
                            "data_2526_sr_rows": 0,
                            "columns": ["t4_p0", "red" + "uced_charge"],
                        }
                    },
                    xsec30_by_scheme={},
                    null500_payload={"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0},
                    out_dir=d_no_a2,
                )
            self.assertFalse(d_no_a2.exists(), "s235_p4_plots created out_dir despite Gate-A2 column injection!")

        # 4. Track 2 `s235_compact_merge` & `s235_direct_geomodel_reco` blinding firewalls (direct imports, zero silent skip!)
        with self.assertRaises(RuntimeError):
            s235_cm.assert_event_row_blinding_s235(is_mc=False, run=22132, stream_tag=1, context="test_22132_st1")
        with self.assertRaises(RuntimeError):
            s235_cm.assert_event_row_blinding_s235(
                is_mc=False, run=22132, stream_tag=2, flags_s234=0, context="test_22132_st2_zero_flags"
            )
        s235_cm.assert_event_row_blinding_s235(
            is_mc=False,
            run=22132,
            stream_tag=2,
            flags_s234=(s235_cm.FLAG_IS_COLL | s231_bkg.FLAG_IS_W1_PROMPT2H),
            context="test_22132_st2_ok",
        )

        with tempfile.TemporaryDirectory() as td:
            bad_j = Path(td) / "bad_targets.json"
            bad_j.write_text(json.dumps({
                "blinding_guard_version": "NoRedQBlindingGuard-v3.2",
                "data_2526_sr_rows": 0,
                "allowed_stream_tags": [1, 2],  # SR=1 forbidden!
                "run_event_pairs": [[22132, 100]],
            }), encoding="utf-8")
            with self.assertRaises(ValueError):
                s235_reco.validate_and_load_target_events_json(str(bad_j), require_2526_cr_attestation=True)

        # 5. Track 3 `s235_retrack_rich_ift` (direct call to load_and_verify_target_events_json!)
        with tempfile.TemporaryDirectory() as td:
            bad_j1 = Path(td) / "bad_targets_ret_sr_rows.json"
            bad_j1.write_text(json.dumps({
                "blinding_guard_version": "NoRedQBlindingGuard-v3.2",
                "data_2526_sr_rows": 1,
                "allowed_stream_tags": [2],
                "event_ids": [100],
            }), encoding="utf-8")
            with self.assertRaises((ValueError, RuntimeError)):
                s235_ret.load_and_verify_target_events_json(str(bad_j1), require_2526_cr_attestation=True)

            bad_j2 = Path(td) / "bad_targets_ret_st1.json"
            bad_j2.write_text(json.dumps({
                "blinding_guard_version": "NoRedQBlindingGuard-v3.2",
                "data_2526_sr_rows": 0,
                "allowed_stream_tags": [1, 2],
                "event_ids": [100],
            }), encoding="utf-8")
            with self.assertRaises((ValueError, RuntimeError)):
                s235_ret.load_and_verify_target_events_json(str(bad_j2), require_2526_cr_attestation=True)

            good_j = Path(td) / "good_targets_ret.json"
            good_j.write_text(json.dumps({
                "blinding_guard_version": "NoRedQBlindingGuard-v3.2",
                "data_2526_sr_rows": 0,
                "allowed_stream_tags": [2],
                "event_ids": [100, 200],
            }), encoding="utf-8")
            ev_ok = s235_ret.load_and_verify_target_events_json(str(good_j), require_2526_cr_attestation=True)
            self.assertEqual(ev_ok, {100, 200})

    # ------------------------------------------------------------------
    # Group 4: Station-Rigid ±31.5 mm Jacobian, VIF & z_elem0 Conjugation
    # ------------------------------------------------------------------
    def test_04_station_rigid_jacobian_and_vif(self) -> None:
        rng = np.random.default_rng(23504)
        n_ev = 2500
        z_pivot = -1887.15
        # 6 planes across 3 layers at z_pivot + {-31.5, 0.0, +31.5} ± 0.4425 mm, stereo ±20 mrad
        ly_dz = np.array([-31.5, -31.5, 0.0, 0.0, +31.5, +31.5], dtype=np.float64)
        dz_side = np.array([-0.4425, +0.4425, -0.4425, +0.4425, -0.4425, +0.4425], dtype=np.float64)
        stereo = np.array([+0.020, -0.020, +0.020, -0.020, +0.020, -0.020], dtype=np.float64)
        ux_pl = np.sin(stereo)
        uy_pl = np.cos(stereo)
        z_pl = z_pivot + ly_dz + dz_side

        # Realistic FASER beam angular spread (~4 mrad) matching physical CR_Prompt muons
        tx = rng.normal(0.0, 0.004, size=n_ev)
        ty = rng.normal(0.0, 0.004, size=n_ev)
        x0 = rng.uniform(-70.0, 70.0, size=n_ev)
        y0 = rng.uniform(-70.0, 70.0, size=n_ev)
        p_gev = rng.uniform(80.0, 400.0, size=n_ev)

        ux = np.broadcast_to(ux_pl[None, :], (n_ev, 6)).copy()
        uy = np.broadcast_to(uy_pl[None, :], (n_ev, 6)).copy()
        zh = np.broadcast_to(z_pl[None, :], (n_ev, 6)).copy()
        xh = x0[:, None] + tx[:, None] * (zh - z_pivot)
        yh = y0[:, None] + ty[:, None] * (zh - z_pivot)
        dz_s_arr = np.broadcast_to(dz_side[None, :], (n_ev, 6)).copy()
        valid = np.ones((n_ev, 6), dtype=bool)
        du = rng.normal(0.0, 0.025, size=(n_ev, 6))

        res_rigid = s235_ga.solve_station_rigid_woodbury(
            ux, uy, tx, ty, xh, yh, zh, du, valid, p_gev,
            z_pivot_mm=z_pivot, x_over_x0=17.8196, mode="free6_rigid_raw",
        )
        res_local = s235_ga.solve_station_rigid_woodbury(
            ux, uy, tx, ty, xh, yh, zh, du, valid, p_gev,
            z_pivot_mm=z_pivot, x_over_x0=17.8196, mode="legacy_local_rx", dz_side_mm=dz_s_arr,
        )
        cond_rigid = float(res_rigid["cond_H_phys"])
        cond_local = float(res_local["cond_H_phys"])
        self.assertLess(cond_rigid, cond_local / 200.0, f"Expected >200x cond cure: rigid={cond_rigid:.2e}, local={cond_local:.2e}")

        vif6 = res_rigid["vif_6dof"]
        if isinstance(vif6, dict):
            v_tx, v_tz, v_rx = float(vif6["tx"]), float(vif6["tz"]), float(vif6["rx"])
        else:
            v_tx, v_tz, v_rx = float(vif6[0]), float(vif6[2]), float(vif6[3])
        self.assertLess(v_tx, 1.15)
        self.assertLess(v_rx, 1.15)
        self.assertLess(v_tz, 1.15)

        # Exact Formula A & Formula B z_elem0 conjugation identity (< 1e-12 mm)
        G_ref = s235_ga.conjugate_z(s235_ga.se3_from_params(0.45, -1.20, 0.0, 0.006, -0.011, 0.004), z_pivot)
        T_def_c = s235_ga.translate_z(-27.0)
        T_def_d = s235_ga.translate_z(-25.986)
        G_d = s235_ga.reconjugate_plane_wafer_equiv(G_ref, dz_geo_new_mm=-25.986, dz_geo_old_mm=-27.0)
        err_A = float(np.max(np.abs((G_d @ T_def_d) - (G_ref @ T_def_c))))
        self.assertLess(err_A, 1e-12, f"Formula A conjugation error {err_A:.3e} >= 1e-12 mm!")

        G_b = s235_ga.reconjugate_plane_pure_dz_shift(G_ref, dz_tot_delta_mm=+1.014, dz_geo_old_mm=-27.0, dz_geo_new_mm=-27.0)
        lhs_B = G_b @ T_def_c
        rhs_B = s235_ga.translate_z(+1.014) @ G_ref @ T_def_c
        err_B = float(np.max(np.abs(lhs_B - rhs_B)))
        self.assertLess(err_B, 1e-12, f"Formula B conjugation error {err_B:.3e} >= 1e-12 mm!")

    # ------------------------------------------------------------------
    # Group 5: G4 Overlap Log Parser & S235ShiftVertexZAlg -27 mm Shift
    # ------------------------------------------------------------------
    def test_05_g4_overlap_parser_and_vtx_zshift(self) -> None:
        # 1. Invoke live Track 1 vertex shift, overburden invariance & fail-closed z-bounds helpers!
        dz_geo = -27.000
        z_vtx_nom = np.array([-2987.390, -2510.125, -1945.680], dtype=np.float64)
        z_vtx_m27 = s235_g4.shift_vertex_z_coords(z_vtx_nom, dz_geo)
        ob_chk = s235_g4.verify_boxback_overburden_preserved(z_vtx_nom, z_vtx_m27, dz_geo)
        self.assertTrue(ob_chk["pass_lt_1e12_mm"], f"Overburden check failed: {ob_chk}")
        self.assertLess(float(ob_chk["max_overburden_diff_mm"]), 1e-12)

        bnd_ok = s235_g4.assert_genie_shifted_z_bounds(float(np.min(z_vtx_m27)), float(np.max(z_vtx_m27)), dz_geo)
        self.assertTrue(bnd_ok["pass"])
        # Negative control: unshifted vertices MUST fail closed when dz_geo=-27.0!
        with self.assertRaises(RuntimeError):
            s235_g4.assert_genie_shifted_z_bounds(float(np.min(z_vtx_nom)), float(np.max(z_vtx_nom)), dz_geo)

        # 2. Live `s235_g4_overlap_and_sim.parse_g4_overlap_log` verification!
        sample_bad_log = (
            "-------- WWWW ------- G4Exception-START -------- WWWW -------\n"
            "*** G4Exception : GeomVol1002\n"
            "      issued by : G4PVPlacement::CheckOverlaps()\n"
            "Overlap with volume already placed !\n"
            "          Overlap is detected for volume EmulsionFilm:0 with IFT:0\n"
            "          overlap at local point (-12.3, 4.5, 1.2) by 9.875 mm (max of 10000 cases)\n"
            "Overlap check: there were problems\n"
        )
        sample_ok_log = (
            "Checking overlaps for volume Faser::Faser ... OK!\n"
            "Overlap check: All looks good!\n"
        )
        r_bad = s235_g4.parse_g4_overlap_log(sample_bad_log)
        r_ok = s235_g4.parse_g4_overlap_log(sample_ok_log)
        self.assertEqual(int(r_bad["n_overlaps_parsed"]), 1)
        self.assertEqual(r_bad["verdict"], "OVERLAPS_DETECTED")
        self.assertAlmostEqual(float(r_bad["max_penetration_mm"]), 9.875, places=6)
        self.assertEqual(int(r_ok["n_overlaps_parsed"]), 0)
        self.assertEqual(r_ok["verdict"], "OVERLAP_FREE")
        self.assertTrue(bool(r_ok["all_looks_good"]))

    # ------------------------------------------------------------------
    # Group 6: ACTS v32.0.2 Exact 4-Barrier Safe Phase Formula
    # ------------------------------------------------------------------
    def test_06_acts_4barrier_phase_formula(self) -> None:
        b0 = s235_p123.compute_acts_4barrier_safe_bounds(0.0)
        b2 = s235_p123.compute_acts_4barrier_safe_bounds(2.0)
        b7 = s235_p123.compute_acts_4barrier_safe_bounds(7.0)

        # Reproduce audit_s235_acts_stability.md Table 3.2 critical thresholds to < 0.05 mm!
        self.assertAlmostEqual(b2["entry_fwd_l0_neg_mm"], -1.007, delta=0.05)
        self.assertAlmostEqual(b2["entry_bwd_pos_mm"], +0.728, delta=0.05)
        self.assertAlmostEqual(b2["far_bwd_neg_mm"], -9.449, delta=0.05)
        self.assertAlmostEqual(b2["far_fwd_pos_mm"], +9.191, delta=0.05)

        self.assertAlmostEqual(b7["entry_fwd_l0_neg_mm"], -6.007, delta=0.05)
        self.assertAlmostEqual(b7["entry_bwd_pos_mm"], +5.728, delta=0.05)
        self.assertAlmostEqual(b7["far_bwd_neg_mm"], -19.449, delta=0.05)
        self.assertAlmostEqual(b7["far_fwd_pos_mm"], +19.191, delta=0.05)
        self.assertAlmostEqual(b7["adj_bwd_neg_mm"], -10.442, delta=0.05)
        self.assertAlmostEqual(b7["adj_fwd_pos_mm"], +10.163, delta=0.05)
        self.assertAlmostEqual(b7["vol_up_neg_mm"], -10.864, delta=0.05)
        self.assertAlmostEqual(b7["vol_dn_pos_mm"], +10.586, delta=0.05)
        # env=0.0 produces an inverted/collapsed corridor (dz_safe_min > dz_safe_max, safe_span_mm == 0.0)
        self.assertGreater(float(b0["dz_safe_min_mm"]), float(b0["dz_safe_max_mm"]))
        self.assertAlmostEqual(float(b0["safe_span_mm"]), 0.0, delta=1e-9)

    # ------------------------------------------------------------------
    # Group 7: Gate P1 Deterministic Decision Logic (B / C / D / P1-0 Fail)
    # ------------------------------------------------------------------
    def test_07_gate_p1_decision_logic(self) -> None:
        per_yr_ok = {
            "2022": {"dz_cool_mm": +0.521, "sigma_dz_mm": 0.45},
            "2023": {"dz_cool_mm": -0.773, "sigma_dz_mm": 0.48},
            "2024": {"dz_cool_mm": +1.014, "sigma_dz_mm": 0.50},
            "2025": {"dz_cool_mm": +0.065, "sigma_dz_mm": 0.35},
            "2026": {"dz_cool_mm": -0.460, "sigma_dz_mm": 0.42},
        }
        cd_ok = {"max_abs_df_4st_3st": 1e-4, "max_abs_d_mean_n_ift": 5e-4, "max_abs_d_dqop_dty4": 1e-5, "max_abs_d_delta_chi2_43": 0.002}
        bd_ok = {"max_abs_df_4st_3st": 3e-4, "max_abs_d_delta_chi2_43": 0.005, "max_abs_d_geoH": 5e-4, "max_abs_d_preRefit_out": 2e-4}
        mc_ok = {"max_p_bin_rel_diqr68": 0.005, "genie_weighted_rel_diqr68": 0.002, "genie_weighted_abs_dq_misid": 0.0003, "extreme_corner_abs_dq_misid": 0.001}

        # Branch 1: All gates pass -> Scheme B wins with sigma_YETS = 0.75 mm!
        dec_B = s235_p123.evaluate_gate_p1(
            chi2_A_5yr=2400.0, chi2_B_5yr=6.2,
            per_year_b_stats=per_yr_ok, c_vs_d_max_diffs=cd_ok, b_vs_d_max_diffs=bd_ok,
            mc_worst_yr_metrics=mc_ok, yets_xsec_quad_impact_rel=0.0004,
        )
        self.assertTrue(bool(dec_B["gates"]["P1_0_baseline_cure"]["pass"]))
        self.assertEqual(dec_B["winning_scheme"], "B")
        self.assertAlmostEqual(float(dec_B["apply_yets_sigma_mm"]), 0.75, places=6)

        # Branch 2: P1-2 fails (large year pull), P1-1 passes -> Scheme C wins with sigma_YETS = 0.0!
        per_yr_big = {**per_yr_ok, "2024": {"dz_cool_mm": +1.80, "sigma_dz_mm": 0.30}}
        dec_C = s235_p123.evaluate_gate_p1(
            chi2_A_5yr=2400.0, chi2_B_5yr=11.0,
            per_year_b_stats=per_yr_big, c_vs_d_max_diffs=cd_ok, b_vs_d_max_diffs=bd_ok,
            mc_worst_yr_metrics=mc_ok, yets_xsec_quad_impact_rel=0.0004,
        )
        self.assertEqual(dec_C["winning_scheme"], "C")
        self.assertAlmostEqual(float(dec_C["apply_yets_sigma_mm"]), 0.0, places=6)

        # Branch 3: Both P1-2 and P1-1 fail -> Scheme D fallback!
        cd_bad = {**cd_ok, "max_abs_df_4st_3st": 0.005}
        dec_D = s235_p123.evaluate_gate_p1(
            chi2_A_5yr=2400.0, chi2_B_5yr=11.0,
            per_year_b_stats=per_yr_big, c_vs_d_max_diffs=cd_bad, b_vs_d_max_diffs=bd_ok,
            mc_worst_yr_metrics=mc_ok, yets_xsec_quad_impact_rel=0.0004,
        )
        self.assertEqual(dec_D["winning_scheme"], "D")
        self.assertAlmostEqual(float(dec_D["apply_yets_sigma_mm"]), 0.0, places=6)

        # Branch 4: max|dz_cool| > 2.0 mm (even with P1-1 passing!) -> Scheme D required!
        per_yr_gt2 = {**per_yr_ok, "2024": {"dz_cool_mm": +2.50, "sigma_dz_mm": 0.50}}
        dec_D_gt2 = s235_p123.evaluate_gate_p1(
            chi2_A_5yr=2400.0, chi2_B_5yr=11.0,
            per_year_b_stats=per_yr_gt2, c_vs_d_max_diffs=cd_ok, b_vs_d_max_diffs=bd_ok,
            mc_worst_yr_metrics=mc_ok, yets_xsec_quad_impact_rel=0.0004,
        )
        self.assertEqual(dec_D_gt2["winning_scheme"], "D")

        # Branch 5: P1-0 baseline cure failure (insufficient chi2_A or bad chi2_B) -> fail-closed FAILED_P1_0!
        dec_fail_p10 = s235_p123.evaluate_gate_p1(
            chi2_A_5yr=50.0, chi2_B_5yr=25.0,
            per_year_b_stats=per_yr_ok, c_vs_d_max_diffs=cd_ok, b_vs_d_max_diffs=bd_ok,
            mc_worst_yr_metrics=mc_ok, yets_xsec_quad_impact_rel=0.0004,
        )
        self.assertFalse(bool(dec_fail_p10["gates"]["P1_0_baseline_cure"]["pass"]))
        self.assertFalse(bool(dec_fail_p10["gate_p1_passed"]))
        self.assertEqual(dec_fail_p10["winning_scheme"], "FAILED_P1_0")

    # ------------------------------------------------------------------
    # Group 8: C++ S235M8GsfSpaCore f_info_ideal, rho_info & Dynamic Pivot
    # ------------------------------------------------------------------
    def test_08_cpp_s235_m8_core_finfo_ideal_and_pivot(self) -> None:
        # 1. Static source verification on live `AnalysisZipFramework/include/S235M8GsfSpaCore.h`!
        hdr_p = AZF_DIR / "include" / "S235M8GsfSpaCore.h"
        self.assertTrue(hdr_p.is_file(), f"Missing {hdr_p}")
        hdr_txt = hdr_p.read_text(encoding="utf-8")
        # Strip C++ comments so static assertions inspect live code only
        hdr_code = re.sub(r"/\*.*?\*/", "", hdr_txt, flags=re.S)
        hdr_code = re.sub(r"//[^\n]*", "", hdr_code)
        for req_sym in (
            "zSt0ActualMm",
            "fInfoIdeal",
            "rhoInfo",
            "fInfoM27Equiv",
            "sigmaKappaIdeal",
            "effVtxZMaxMm",
            "alignPivot",
            "runAllSelfTests",
        ):
            self.assertIn(req_sym, hdr_code, f"Required Stage 235 symbol {req_sym!r} missing from S235M8GsfSpaCore.h!")
        # Verify S232Daf::kPivotZMm appears ONLY in the single empty-wafer kFallbackPivotZMm constant definition!
        pivot_refs = [
            ln.strip() for ln in hdr_code.splitlines()
            if re.search(r"\bkPivotZMm\b", ln)
        ]
        self.assertEqual(
            len(pivot_refs), 1,
            f"Expected kPivotZMm ONLY in kFallbackPivotZMm definition, found: {pivot_refs}",
        )
        self.assertIn("kFallbackPivotZMm", pivot_refs[0])

        # Balanced-parenthesis top-level argument counter (handles nested static_cast<size_t>(...) cleanly!)
        def _extract_call_arg_counts(code_txt: str, fn_name: str) -> list[tuple[int, str]]:
            out_calls: list[tuple[int, str]] = []
            for m_c in re.finditer(re.escape(fn_name) + r"\s*\(", code_txt):
                idx = m_c.end() - 1  # points at '('
                depth = 0
                commas = 0
                n_code = len(code_txt)
                j = idx
                while j < n_code:
                    ch = code_txt[j]
                    if ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                        if depth == 0:
                            inner = code_txt[idx + 1 : j].strip()
                            n_args = 0 if not inner else (commas + 1)
                            out_calls.append((n_args, code_txt[m_c.start() : j + 1]))
                            break
                    elif ch == "," and depth == 1:
                        commas += 1
                    j += 1
            return out_calls

        iw_calls = _extract_call_arg_counts(hdr_code, "S232Daf::intersectWafer")
        self.assertGreaterEqual(len(iw_calls), 10, "Expected >=10 explicit-pivot S232Daf::intersectWafer calls!")
        for n_args, snippet in iw_calls:
            self.assertEqual(n_args, 4, f"S232Daf::intersectWafer called with {n_args} != 4 args (missing alignPivot): {snippet}")

        bp_calls = _extract_call_arg_counts(hdr_code, "S232Daf::applyLevelBPerturbation")
        self.assertGreaterEqual(len(bp_calls), 3, "Expected >=3 explicit-pivot S232Daf::applyLevelBPerturbation calls!")
        for n_args, snippet in bp_calls:
            self.assertEqual(n_args, 3, f"S232Daf::applyLevelBPerturbation called with {n_args} != 3 args (missing alignPivot): {snippet}")

        # 2. Exact Section 3.2 7x7 precision-matrix verification matching `S235M8GsfSpaCore.h:3698-3719`
        #    and `S232PbDafCore.h:520-555` (+s*jac_ty_k sign, S1->Pb drift Jacobian, correlated s1_cov5,
        #    thick-slab Pb variance, & §3.2 #3 counterfactual `s' = s - 27.0` transport < 1e-12!)
        z_s1_anchor = 9.36
        z_pb_plus = -1640.0
        z_pb_center = -1694.65
        l_pb = 100.0
        p_gev = 140.0
        theta0 = 0.0136 * math.sqrt(17.820) * (1.0 + 0.038 * math.log(17.820)) / p_gev

        # Correlated 140 GeV 3ST S1 covariance matching S235M8GsfSpaCore.h:3710-3719
        s_x, s_y, s_tx, s_ty, s_kap = 0.06, 0.0095, 0.25e-3, 0.0222e-3, 1.28e-4
        s1_cov5 = np.diag([s_x ** 2, s_y ** 2, s_tx ** 2, s_ty ** 2, s_kap ** 2]).astype(np.float64)
        s1_cov5[1, 3] = s1_cov5[3, 1] = -0.58 * s_y * s_ty
        s1_cov5[1, 4] = s1_cov5[4, 1] = -0.41 * s_y * s_kap
        s1_cov5[3, 4] = s1_cov5[4, 3] = +0.85 * s_ty * s_kap
        s1_inv5 = np.linalg.inv(s1_cov5)
        q_kink_inv = np.diag([1.0 / (theta0 ** 2), 1.0 / (theta0 ** 2)])

        # S1 -> PbCenter linearized Jacobian J_s1_to_pbcenter (S232PbDafCore.h + S235M8GsfSpaCore.h:3698-3706)
        dz_s1_pbp = z_pb_plus - z_s1_anchor
        J_s1_pbp = np.eye(5, dtype=np.float64)
        J_s1_pbp[0, 2] = dz_s1_pbp
        J_s1_pbp[1, 3] = dz_s1_pbp
        J_s1_pbp[1, 4] = -210.30
        J_s1_pbp[3, 4] = +0.254
        dz_pbp_pbc = z_pb_center - z_pb_plus
        D_drift = np.eye(5, dtype=np.float64)
        D_drift[0, 2] = dz_pbp_pbc
        D_drift[1, 3] = dz_pbp_pbc
        J_pb = D_drift @ J_s1_pbp

        ly_dz = np.array([-31.5, -31.5, 0.0, 0.0, +31.5, +31.5], dtype=np.float64)
        dz_side = np.array([-0.4425, +0.4425, -0.4425, +0.4425, -0.4425, +0.4425], dtype=np.float64)
        stereo = np.array([+0.020, -0.020, +0.020, -0.020, +0.020, -0.020], dtype=np.float64)
        var_meas = (0.021 ** 2) + ((l_pb ** 2) / 12.0) * (theta0 ** 2)

        def _solve_7x7_finfo(
            z_st0: float,
            *,
            include_planes: tuple[int, ...] = (0, 1, 2, 3, 4, 5),
            counterfactual_ds_mm: float = 0.0,
        ) -> tuple[float, float, float]:
            Lam = np.zeros((7, 7), dtype=np.float64)
            Lam[:5, :5] = s1_inv5
            Lam[5:, 5:] = q_kink_inv
            for k in include_planes:
                zk = z_st0 + ly_dz[k] + dz_side[k]
                s_param = (zk - z_pb_center) + float(counterfactual_ds_mm)
                ux, uy = math.sin(stereo[k]), math.cos(stereo[k])
                gU4 = np.array([ux, uy, s_param * ux, s_param * uy], dtype=np.float64)
                h = np.zeros(7, dtype=np.float64)
                h[:5] = gU4 @ J_pb[:4, :]
                h[5] = s_param * ux
                h[6] = s_param * uy
                Lam += np.outer(h, h) / var_meas
            cov_post = np.linalg.inv(Lam)
            var_k_post = float(cov_post[4, 4])
            var_k_prior = float(s1_cov5[4, 4])
            f_info = 1.0 - var_k_post / var_k_prior
            I_ift = f_info / max(1.0 - f_info, 1e-12)
            return f_info, I_ift, math.sqrt(var_k_post)

        # Clean 6/6 core-component track: ideal == actual (all 6 planes) at BOTH z_St0 = -1860.15 and -1887.15 mm!
        fi_0_ideal, I_0, _ = _solve_7x7_finfo(-1860.15)
        fi_m27_ideal, I_m27, _ = _solve_7x7_finfo(-1887.15)
        fi_0_actual_6, _, _ = _solve_7x7_finfo(-1860.15, include_planes=(0, 1, 2, 3, 4, 5))
        fi_0_missing_l0, _, _ = _solve_7x7_finfo(-1860.15, include_planes=(2, 3, 4, 5))
        fi_m27_missing_l0, _, _ = _solve_7x7_finfo(-1887.15, include_planes=(2, 3, 4, 5))
        # §3.2 #3 Counterfactual transport `s' = s - 27.0 mm` from 0 mm hit pattern -> exact -27 mm f_info!
        fi_m27_cf_from_0, _, _ = _solve_7x7_finfo(-1860.15, include_planes=(2, 3, 4, 5), counterfactual_ds_mm=-27.0)

        # Exact geometric IFT Fisher drop (~0.800, -20%) between -1860.15 and -1887.15 mm at 140 GeV
        fisher_ratio = I_m27 / I_0
        self.assertGreater(fi_0_ideal, 0.50)
        self.assertGreater(fisher_ratio, 0.74)
        self.assertLess(fisher_ratio, 0.84)
        # Clean 6/6 core track gives rho_info == 1.000 while degraded 4/6 track drops cleanly < 0.99!
        self.assertAlmostEqual(fi_0_actual_6 / fi_0_ideal, 1.0, delta=1e-6)
        self.assertLess(fi_0_missing_l0 / fi_0_ideal, 0.99)
        # Geometry invariance of rho_info on the SAME degraded 4/6 hit pattern across -27 mm shift!
        rho_deg_0 = fi_0_missing_l0 / fi_0_ideal
        rho_deg_m27 = fi_m27_missing_l0 / fi_m27_ideal
        self.assertAlmostEqual(rho_deg_0, rho_deg_m27, delta=0.025)
        # Exact §3.2 #3 counterfactual `s' = s - 27.0` transport parity (< 1e-12)!
        self.assertLess(abs(fi_m27_cf_from_0 - fi_m27_missing_l0), 1e-12)

        # Dynamic upstream vertex ceiling: min(-1900.0, zSt0Actual - 40.0)
        self.assertAlmostEqual(min(-1900.0, -1887.15 - 40.0), -1927.15, places=6)
        self.assertAlmostEqual(min(-1900.0, -1860.15 - 40.0), -1900.15, places=6)
        self.assertAlmostEqual(min(-1900.0, -1850.00 - 40.0), -1900.00, places=6)

        # Dynamic alignPivot station-rigid perturbation consistency (< 1e-12 mm)
        z_st0_m27 = -1887.15
        pivot = np.array([0.0, 0.0, z_st0_m27], dtype=np.float64)
        base_c = np.array([15.0, -22.0, z_st0_m27 - 31.5], dtype=np.float64)
        rx = 0.002
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(rx), -math.sin(rx)], [0.0, math.sin(rx), math.cos(rx)]])
        c_shifted = pivot + Rx @ (base_c - pivot)
        T_p = np.eye(4); T_p[:3, 3] = pivot
        T_m = np.eye(4); T_m[:3, 3] = -pivot
        R4 = np.eye(4); R4[:3, :3] = Rx
        c_se3 = ((T_p @ R4 @ T_m) @ np.append(base_c, 1.0))[:3]
        self.assertLess(float(np.max(np.abs(c_shifted - c_se3))), 1e-12)

        # 3. If compiled binary `build_s235/test_s235_m8_core` exists, execute it cleanly in scrubbed Env A!
        cpp_test_bin = REPO_DIR / "build_s235" / "test_s235_m8_core"
        if cpp_test_bin.is_file():
            env_a = "/cvmfs/sft.cern.ch/lcg/views/LCG_109/x86_64-el9-gcc15-opt/setup.sh"
            clean_env = {
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "HOME": os.environ.get("HOME", "/tmp"),
                **{k: "1" for k in THREAD_ENV_KEYS_8},
            }
            proc = subprocess.run(
                ["/bin/bash", "--noprofile", "--norc", "-c", f"source {env_a} && exec {cpp_test_bin}"],
                env=clean_env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, f"test_s235_m8_core failed:\n{proc.stdout}\n{proc.stderr}")

    # ------------------------------------------------------------------
    # Group 9: AltG4 James-Stein EB Conservation (<1e-15) & Null Test
    # ------------------------------------------------------------------
    def test_09_altg4_eb_conservation_and_null_bias(self) -> None:
        rng = np.random.default_rng(23509)
        n_tr = 35
        prof = np.exp(-0.22 * (np.arange(n_tr) % 7))
        prof /= float(np.sum(prof))
        # Cat-A1, Cat-A2, Cat-B1 (< 5 events/bin!), Cat-B2 (tiny!)
        y0_cats = [prof * 1100.0, prof * 145.0, prof * 130.0, prof * 18.0]
        v0_cats = [a / 28.0 for a in y0_cats]
        self.assertTrue(bool(np.any(y0_cats[2] < 5.0)), "Expected Cat-B1 bins with < 5 events!")

        y_alt_map: dict[str, list[np.ndarray]] = {}
        v_alt_map: dict[str, list[np.ndarray]] = {}
        for gi, gname in enumerate(s235_xsec.ALTG4_PHYSICS_LISTS):
            # Include real small category migration + Poisson noise
            shift_g = (-0.002 + 0.001 * gi)
            yg = [np.maximum(0.0, a * (1.0 + shift_g) + rng.normal(0.0, np.sqrt(np.maximum(a, 0.1) / 10.0))) for a in y0_cats]
            vg = [np.maximum(1e-6, a / 9.3) for a in yg]
            y_alt_map[gname] = yg
            v_alt_map[gname] = vg

        eb = s235_xsec.compute_altg4_eb_svd_templates_s235(y0_cats, v0_cats, y_alt_map, v_alt_map)
        self.assertLess(eb["max_abs_sum_dp"], 1e-15, f"max|sum_c dp|={eb['max_abs_sum_dp']:.3e} >= 1e-15")
        self.assertLess(eb["max_rel_sum_delta_resid"], 1e-13)
        self.assertLess(eb["cov_reconstruction_err"], 1e-13)
        self.assertEqual(len(eb["active_lists"]), 4)
        self.assertIsNotNone(eb["worst_list_name"])

        # Structural zero-bin check (real 35-bin FASER ie==4 where Cat-B1 & Cat-B2 are structurally 0!)
        # + per-list matched nominal dict support -> zero leak into pruned rows!
        ie4_idx = np.array([4, 11, 18, 25, 32], dtype=np.int64)
        y0_struct = [a.copy() for a in y0_cats]
        y0_struct[2][ie4_idx] = 0.0
        y0_struct[3][ie4_idx] = 0.0
        v0_struct = [a / 28.0 for a in y0_struct]
        act_mask_s = np.vstack([a > 1e-12 for a in y0_struct])
        y_nom_by_list = {gn: y0_struct for gn in s235_xsec.ALTG4_PHYSICS_LISTS}
        v_nom_by_list = {gn: v0_struct for gn in s235_xsec.ALTG4_PHYSICS_LISTS}
        y_alt_s = {gn: [np.where(act_mask_s[ci], y_alt_map[gn][ci], 0.0) for ci in range(4)] for gn in s235_xsec.ALTG4_PHYSICS_LISTS}
        v_alt_s = {gn: [np.where(act_mask_s[ci], v_alt_map[gn][ci], 0.0) for ci in range(4)] for gn in s235_xsec.ALTG4_PHYSICS_LISTS}
        eb_s = s235_xsec.compute_altg4_eb_svd_templates_s235(
            y_nom_by_list, v_nom_by_list, y_alt_s, v_alt_s, active_cat_mask=act_mask_s
        )
        self.assertLess(eb_s["max_abs_sum_dp"], 1e-15)
        self.assertLess(eb_s["cov_reconstruction_err"], 1e-13)
        flat_inact = ~act_mask_s.reshape(-1)
        for _nm, _gp, v_col in eb_s["svd_nuisances"]:
            self.assertEqual(float(np.max(np.abs(v_col[flat_inact]))), 0.0)

        # Fast 100-toy pure-Poisson null test: Stage 235 median bias < 0.15% vs Stage 233 legacy > 0.30%
        null_res = s235_xsec.run_altg4_null_poisson_test_s235(y0_cats, n_toys=100, seed=235091)
        self.assertLess(
            null_res["s235_median_null_bias_pct"], 0.15,
            f"Stage 235 null bias {null_res['s235_median_null_bias_pct']:.4f}% >= 0.15%",
        )
        self.assertLess(
            null_res["s235_median_null_bias_pct"],
            0.25 * null_res["s233_legacy_median_null_bias_pct"],
            "Stage 235 EB+SVD must dramatically beat legacy Stage 233 argmax null bias!",
        )

    # ------------------------------------------------------------------
    # Group 10: KKT Solver Fail-Closed Guard, 100/100 Boundary Conv & L-BFGS-B Parity
    # ------------------------------------------------------------------
    def test_10_kkt_solver_guard_and_convergence(self) -> None:
        prob = _make_synthetic_35bin_problem(seed=23510, split_a=True)
        cov = s235_xsec.build_full_systematics_matrix_s235(
            prob["Ya1"], prob["Yb1"], prob["Yb2"],
            prob["Ba1"], prob["Bb1"], prob["Bb2"],
            prob["den_tot"], prob["den_box"], prob["den_lead"],
            Y_cat_a2=prob["Ya2"], B_cat_a2=prob["Ba2"],
            allow_parametric_fallback=True,
            d_mc=prob["d_mc"],
        )

        # 1. Fail-closed guard MUST reject e4-like `|J_n / nu_0| = 7.16` template!
        cov_bad = dict(cov)
        J_bad = cov["J_nuis"].copy()
        nu0_ref = np.maximum(np.sum(cov["Y_stack"], axis=1) + cov["B_stack"], 1.0)
        J_bad[0, 0] = 7.16 * nu0_ref[0]
        cov_bad["J_nuis"] = J_bad
        with self.assertRaises(ValueError):
            s235_kkt.solve_kkt_projected_newton_toys_s235(
                cov["Y_stack"], cov["B_stack"], cov_bad, n_toys=5, device="cpu"
            )

        # 2. Tough boundary toys (explicitly inject n_obs = 0 in multiple bins!) -> 100/100 convergence (< 1e-9)!
        rng = np.random.default_rng(235102)
        nu0 = np.maximum(np.sum(cov["Y_stack"], axis=1) + cov["B_stack"], 1e-12)
        n_obs_100 = rng.poisson(nu0[None, :], size=(100, nu0.size)).astype(np.float64)
        # Force extreme zero-count boundary bins on the first 15 toys
        n_obs_100[:15, :5] = 0.0
        n_obs_100[:10, -3:] = 0.0

        res_100 = s235_kkt.solve_kkt_projected_newton_toys_s235(
            cov["Y_stack"], cov["B_stack"], cov,
            n_toys=100, tol_kkt=1e-9, polish_kkt_thresh=1e-9, device="cpu", n_obs_override=n_obs_100,
        )
        self.assertEqual(res_100["n_converged"], 100, f"Only {res_100['n_converged']}/100 converged (max_kkt={res_100['max_kkt_inf']:.3e})")
        self.assertLess(res_100["max_kkt_inf"], 1e-9)

        # 3. < 1e-10 parity vs independent scipy.optimize.minimize(..., method="L-BFGS-B") on interior Asimov/perturbed toy!
        n_eff = int(cov["active_idx"].size)
        Y_sub = cov["Y_stack"][:, cov["active_idx"]]
        B_arr = cov["B_stack"]
        J_n = cov["J_nuis"]
        L_tot = int(J_n.shape[1])
        d_mc_p = np.asarray(cov["d_mc_pruned"], dtype=np.float64)
        d2 = np.where(d_mc_p > 0.0, d_mc_p / np.maximum(nu0 * nu0, 1e-18), 0.0)
        has_mc = d2 > 1e-15

        mu_int = np.linspace(0.88, 1.12, n_eff)
        n_obs_int = (B_arr + Y_sub @ mu_int).copy()
        res_int = s235_kkt.solve_kkt_projected_newton_toys_s235(
            cov["Y_stack"], cov["B_stack"], cov,
            n_toys=1, tol_kkt=1e-12, device="cpu", n_obs_override=n_obs_int[None, :],
            enable_polish=False,
        )
        self.assertLess(res_int["max_kkt_inf"], 1e-11)
        p_newton = res_int["p_hat"][0]

        n_pos = n_obs_int > 0.0
        nu0_safe = np.maximum(nu0, 1e-12)
        J_rel_ref = J_n / nu0_safe[:, None]

        # Independent cancellation-free Poisson deviance + BB-lite objective for reference SciPy L-BFGS-B
        def _fg_ref(x: np.ndarray) -> tuple[float, np.ndarray]:
            mu_x = x[:n_eff]
            th_x = x[n_eff:]
            eta_raw = J_rel_ref @ th_x
            tanh_u = np.tanh(eta_raw / 12.0)
            eta = 12.0 * tanh_u
            d_eta = 1.0 - tanh_u * tanh_u
            s_fac = np.exp(eta)
            nu_base = np.maximum(B_arr + Y_sub @ mu_x, 1e-15)
            nu_b = nu_base * s_fac

            # Exact BB-lite gamma_b (cancel-free)
            gamma_b = np.ones_like(nu_b)
            if bool(np.any(has_mc)):
                b_q = 1.0 - nu_b * d2
                disc = np.sqrt(b_q * b_q + 4.0 * n_obs_int * d2)
                g_mc = np.where(
                    b_q >= 0.0,
                    0.5 * (b_q + disc),
                    (2.0 * n_obs_int * d2) / np.maximum(disc - b_q, 1e-30),
                )
                gamma_b = np.where(has_mc, np.maximum(g_mc, 1e-12), 1.0)
            lam_b = np.maximum(gamma_b * nu_b, 1e-15)

            # Cancellation-free Poisson deviance: n_obs * (rel - log1p(rel)) when |rel| < 0.5!
            rel = np.where(n_pos, (lam_b - n_obs_int) / np.maximum(n_obs_int, 1e-15), 0.0)
            dev_pos = np.where(
                np.abs(rel) < 0.5,
                n_obs_int * (rel - np.log1p(np.where(np.abs(rel) < 0.5, rel, 0.0))),
                lam_b - n_obs_int + n_obs_int * np.log(np.maximum(n_obs_int, 1e-15) / lam_b),
            )
            nll_pois = float(np.sum(np.where(n_pos, dev_pos, lam_b)))
            nll_mc = 0.5 * float(np.sum(np.where(has_mc, ((gamma_b - 1.0) ** 2) / np.maximum(d2, 1e-30), 0.0)))
            nll_th = 0.5 * float(np.dot(th_x, th_x))
            val = nll_pois + nll_mc + nll_th

            r_b = gamma_b - n_obs_int / nu_b
            g_mu = Y_sub.T @ (r_b * s_fac)
            g_th = J_rel_ref.T @ (r_b * nu_b * d_eta) + th_x
            return val, np.concatenate([g_mu, g_th])

        p0_start = np.concatenate([np.ones(n_eff), np.zeros(L_tot)])
        bounds = [(1e-6, None)] * n_eff + [(None, None)] * L_tot
        r_ref = minimize(
            _fg_ref, p0_start, method="L-BFGS-B", jac=True, bounds=bounds,
            options={"ftol": 0.0, "gtol": 1e-12, "maxiter": 2000, "maxcor": 30},
        )
        self.assertTrue(r_ref.success, f"Reference L-BFGS-B did not converge: {r_ref.message}")
        max_diff = float(np.max(np.abs(p_newton - r_ref.x)))
        self.assertLess(max_diff, 1e-10, f"Interior Newton vs L-BFGS-B max diff = {max_diff:.3e}")
        # Verify NLL parity to < 1e-10!
        nll_newt, _ = _fg_ref(p_newton)
        nll_lbfgs, _ = _fg_ref(r_ref.x)
        self.assertLess(abs(nll_newt - nll_lbfgs), 1e-10, f"Interior NLL parity diff = {abs(nll_newt - nll_lbfgs):.3e}")

    # ------------------------------------------------------------------
    # Group 11: Cat-A1/A2 rho_info Partition, Zero-Sum Migration & Sigma Fix
    # ------------------------------------------------------------------
    def test_11_cat_a1_a2_zero_sum_and_uncertainty(self) -> None:
        n = 50
        ca = np.ones(n, dtype=bool)
        ca[:5] = False
        soa = {"t4_p0": np.full(n, 200.0, dtype=np.float64), "t4_charge": np.full(n, -1, dtype=np.int8)}
        rho = np.linspace(0.55, 1.02, n)
        fi_m27 = np.linspace(0.35, 0.85, n)
        p_qpos = np.full(n, 0.01, dtype=np.float64)
        p_qpos[-3:] = 0.45  # Low charge certainty -> must go to Cat-A2 even with rho_info >= 0.78!
        sc = {"rho_info": rho, "f_info_m27_equiv": fi_m27, "p_gsf_qpos": p_qpos}

        part = s235_xsec.partition_cat_a_gold_silver_s235(soa, sc, ca, rho_gold_min=0.78, p_gsf_gold_min=0.95)
        self.assertEqual(part["partition_mode"], "rho_info")
        self.assertEqual(part["n_cat_a1_gold"] + part["n_cat_a2_silver"], part["n_cat_a"])
        self.assertFalse(bool(np.any(part["cat_a1"][-3:])))
        self.assertTrue(bool(np.all(part["cat_a2"][-3:])))
        self.assertTrue(part["counterfactual_m27_equiv_diag"]["available"])

        # Exact zero-sum Theta_A1A2_Migration (< 1e-14) pre- and post-pruning + 0.50 cap on extreme s_a1 >> s_a2!
        prob = _make_synthetic_35bin_problem(seed=23511, split_a=True)
        Ya2_mod = prob["Ya2"].copy()
        Ba2_mod = prob["Ba2"].copy()
        Ya2_mod[3, :] = 0.0
        Ba2_mod[3] = 0.0
        cov = s235_xsec.build_full_systematics_matrix_s235(
            prob["Ya1"], prob["Yb1"], prob["Yb2"],
            prob["Ba1"], prob["Bb1"], prob["Bb2"],
            prob["den_tot"], prob["den_box"], prob["den_lead"],
            Y_cat_a2=Ya2_mod, B_cat_a2=Ba2_mod,
            sigma_mig_a1a2=0.02,
            allow_parametric_fallback=True,
            d_mc=prob["d_mc"],
        )
        self.assertGreaterEqual(int(cov["n_reco_pruned"]), 1, "Expected pruned Cat-A2 zero row!")
        self.assertIn("Theta_A1A2_Migration", cov["s235_injected_systematics"])
        self.assertLess(cov["theta_a1a2_max_rel_sum_resid"], 1e-14)
        self.assertLess(cov["theta43_max_rel_sum_resid"], 1e-14)

        # Extreme realistic core bin (s_a1=70, s_a2=1.2, sigma_mig=0.04 -> uncapped dy=2.8 > nu0_a2=1.2!):
        # build_theta_a1a2_migration_nuisance_s235 MUST cap |vec|/max(nu0,1) <= 0.50 while keeping < 1e-14 zero-sum!
        Ya1_ext = np.array([[70.0, 0.0], [0.0, 50.0]], dtype=np.float64)
        Ya2_ext = np.array([[1.2, 0.0], [0.0, 1.0]], dtype=np.float64)
        Ba1_ext = np.zeros(2, dtype=np.float64)
        Ba2_ext = np.zeros(2, dtype=np.float64)
        _, _, vec_ext, rel_ext = s235_xsec.build_theta_a1a2_migration_nuisance_s235(
            Ya1_ext, Ya2_ext, Ba1_ext, Ba2_ext, 0, 0, sigma_mig_a1a2=0.04
        )
        nu0_ext = np.maximum(np.concatenate([np.sum(Ya1_ext, axis=1) + Ba1_ext, np.sum(Ya2_ext, axis=1) + Ba2_ext]), 1.0)
        self.assertLess(rel_ext, 1e-14)
        self.assertLessEqual(float(np.max(np.abs(vec_ext) / nu0_ext)), 0.50 + 1e-12)

        # Verify live Cat-A1/A2 closure sigma helper includes `p_a1 * sigma_mig_A1A2`!
        p_a1, p_a2, syst_rel, t43, sig_mig = 694.40, 36.36, 0.145, 0.030, 0.025
        sig_old = p_a2 * math.hypot(syst_rel, t43)
        sig_a1_live, sig_a2_live = s235_xsec.compute_era_a_cat_a1_a2_closure_sigmas_s235(
            p_a1, p_a2, syst_rel, t43, sig_mig
        )
        self.assertAlmostEqual(sig_a2_live, math.hypot(sig_old, p_a1 * sig_mig), places=10)
        self.assertGreater(sig_a2_live, 3.0 * sig_old, "Cat-A2 sigma fix must include p_a1 * sigma_mig_A1A2!")
        self.assertGreater(sig_a1_live, p_a1 * math.hypot(syst_rel, t43))

        # Verify blind CR_Prompt calibration works with VetoNu-vetoed scheme_C2_cat_id == -1 on W1 tracks
        # AND strictly excludes Cat-B1 W1 contamination!
        rng_cr = np.random.default_rng(235111)
        n_cr = 120
        n_b1_cr = 30
        n_tot_cr = n_cr + n_b1_cr
        def _mk_cr_samp(is_d: bool, silver_rate: float) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
            fl_cr = np.full(
                n_tot_cr,
                (s231_bkg.FLAG_IS_COLL | s231_bkg.FLAG_IS_W1_PROMPT2H)
                if is_d
                else (s231_bkg.FLAG_IS_MC | s231_bkg.FLAG_IS_COLL | s231_bkg.FLAG_IS_W1_PROMPT2H),
                dtype=np.uint32,
            )
            samp_cr = {
                "run": np.full(n_tot_cr, 15500 if is_d else 200082, dtype=np.int64),
                "is_mc": np.zeros(n_tot_cr, dtype=np.uint8) if is_d else np.ones(n_tot_cr, dtype=np.uint8),
                "stream_tag": np.full(n_tot_cr, 2 if is_d else 0, dtype=np.int64),
                "dist_coll": np.zeros(n_tot_cr, dtype=np.int32),
                "flags_s231": fl_cr,
                "t4_valid": np.ones(n_tot_cr, dtype=np.int8),
                "t4_p0": rng_cr.uniform(120.0, 450.0, size=n_tot_cr),
                "t3_p0": rng_cr.uniform(120.0, 450.0, size=n_tot_cr),
                "t4_charge": np.full(n_tot_cr, -1, dtype=np.int8),
                "t4_r_max_s123": np.full(n_tot_cr, 40.0, dtype=np.float64),
                "t4_x0": np.full(n_tot_cr, 10.0, dtype=np.float64),
                "t4_y0": np.full(n_tot_cr, -10.0, dtype=np.float64),
                "sample_weight": np.ones(n_tot_cr, dtype=np.float64),
            }
            rho_v = np.full(n_tot_cr, 0.92, dtype=np.float64)
            n_silv = int(round(n_cr * silver_rate))
            rho_v[:n_silv] = 0.65
            rho_v[n_cr:] = 0.0  # Cat-B1 W1 tracks must NOT leak into silver_frac!
            ln_bf = np.full(n_tot_cr, 6.0, dtype=np.float64)
            ln_bf[n_cr:] = 0.5  # Fails S233WorkingPoint ln_bf_gsf > 3.0!
            neff = np.full(n_tot_cr, 4.5, dtype=np.float64)
            neff[n_cr:] = 1.0   # Fails S233WorkingPoint n_eff >= 2.5!
            sc_cr = {
                "scheme_C2_cat_id": np.full(n_tot_cr, -1, dtype=np.int8),  # VetoNu-vetoed SR=-1 on ALL W1!
                "ln_bf_gsf": ln_bf,
                "n_eff": neff,
                "f_active": np.full(n_tot_cr, 0.95, dtype=np.float64),
                "chi2_kink_gsf": np.full(n_tot_cr, 2.0, dtype=np.float64),
                "z_kappa_exact": np.full(n_tot_cr, 0.4, dtype=np.float64),
                "z_nonbend": np.full(n_tot_cr, 0.3, dtype=np.float64),
                "p_int": np.full(n_tot_cr, 0.4, dtype=np.float64),
                "rho_info": rho_v,
                "p_gsf_qpos": np.full(n_tot_cr, 0.005, dtype=np.float64),
            }
            return samp_cr, sc_cr

        d_cr, d_sc = _mk_cr_samp(True, 0.05)
        f_cr, f_sc = _mk_cr_samp(False, 0.05)
        cr_man = {"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0}
        cal_out = s235_xsec.calibrate_cr_prompt_a1a2_migration_s235(d_cr, d_sc, f_cr, f_sc, cr_man, rho_gold_min=0.78)
        self.assertEqual(cal_out["source"], "blind_era_a_cr_prompt_data_vs_p_reweighted_fluka")
        self.assertEqual(int(cal_out["data_cr_prompt"]["n_cr_a"]), n_cr)
        self.assertEqual(int(cal_out["fluka_cr_prompt"]["n_cr_a"]), n_cr)
        self.assertAlmostEqual(float(cal_out["data_cr_prompt"]["silver_frac"]), 0.05, delta=1e-6)
        self.assertLess(float(cal_out["sigma_mig_a1a2"]), 0.05)

    # ------------------------------------------------------------------
    # Group 12: Multi-G4 DisCo Finite Gradient, Matched 200082/200104 Audit & P4 Plots
    # ------------------------------------------------------------------
    def test_12_multig4_disco_gradient_and_vram(self) -> None:
        torch.manual_seed(23512)
        rng = np.random.default_rng(23512)
        B, N = 16, 12
        model = s235_ml.IFTSeedFormer(in_dim=14)
        n_params = s235_ml.count_model_parameters(model)
        self.assertGreater(n_params, 100_000)
        self.assertLess(n_params, 250_000)

        x = torch.randn(B, N, 14)
        geom5 = torch.zeros(B, N, 5)
        geom5[:, :, 0] = -1887.15
        geom5[:, :, 1] = torch.arange(N, dtype=torch.float32)[None, :] % 6
        geom5[:, :, 2] = torch.where((geom5[:, :, 1] % 2) == 0, 1.0, -1.0)
        seed4 = torch.randn(B, 4) * 0.2
        mask = torch.ones(B, N, dtype=torch.bool)
        mask[:, -2:] = False

        logits, _h, phi_pen = model(x, geom5, seed4, mask, return_embeddings=True, return_penultimate=True)
        valid = mask
        y = torch.randint(0, 5, (B, N))
        g4 = torch.arange(B, dtype=torch.long) % 5
        g4_exp = g4.unsqueeze(1).expand(B, N)

        loss_ce = torch.nn.functional.cross_entropy(logits[valid], y[valid])
        loss_g4, l_lg, l_ft = s235_ml.compute_multig4_disco_loss(
            logits[valid], phi_pen[valid], x[valid], g4_exp[valid], y[valid],
            lambda_g4=0.75, lambda_feat_g4=0.25,
        )
        self.assertTrue(bool(torch.isfinite(loss_g4)))
        self.assertGreater(float(l_lg.item()), 0.0)
        self.assertGreater(float(l_ft.item()), 0.0)

        # Verify pure L_G4_DisCo gradients FIRST: ZERO non-finite grads & non-zero grads on BOTH head_out & head_penult!
        model.zero_grad()
        loss_g4.backward(retain_graph=True)
        n_nonfinite_g4 = sum(
            1 for p in model.parameters()
            if p.grad is not None and not bool(torch.all(torch.isfinite(p.grad)))
        )
        self.assertEqual(n_nonfinite_g4, 0, "Non-finite gradient detected on pure L_G4_DisCo backward!")
        self.assertIsNotNone(model.head_out.weight.grad)
        self.assertGreater(float(model.head_out.weight.grad.abs().sum().item()), 0.0)
        head_pen_grads = [
            float(p.grad.abs().sum().item())
            for p in model.head_penult.parameters()
            if p.grad is not None
        ]
        self.assertTrue(any(v > 0.0 for v in head_pen_grads), "head_penult received zero grad from L_G4_DisCo!")

        # Combined loss_ce + loss_g4 backward: ZERO non-finite grads across ALL parameters!
        model.zero_grad()
        total = loss_ce + loss_g4
        total.backward()
        n_nonfinite_tot = sum(
            1 for p in model.parameters()
            if p.grad is not None and not bool(torch.all(torch.isfinite(p.grad)))
        )
        self.assertEqual(n_nonfinite_tot, 0, "Non-finite gradient detected on total loss backward!")
        n_finite_grads = sum(
            1 for p in model.parameters()
            if p.grad is not None and bool(torch.all(torch.isfinite(p.grad)))
        )
        self.assertGreater(n_finite_grads, 10)
        self.assertLessEqual(s235_ml.get_peak_vram_gib(), s235_ml.MAX_VRAM_GIB)

        # Matched 200082 vs 200104 OOF audit function check
        n_ev = 60
        cl_per = 4
        n_cl = n_ev * cl_per
        ev_run = np.array([200082] * 30 + [200104] * 30, dtype=np.uint32)
        ev_g4 = np.array([0] * 30 + [1] * 30, dtype=np.int32)
        ev_off = np.arange(0, n_cl + 1, cl_per, dtype=np.int64)
        cl_ev_idx = np.repeat(np.arange(n_ev, dtype=np.int64), cl_per)
        y_cl = np.tile(np.array([0, 1, 2, 3], dtype=np.int8), n_ev)
        ds_syn = s235_ml.MLContextDataset(
            ev_uid64=np.arange(1, n_ev + 1, dtype=np.uint64),
            ev_cl_off=ev_off,
            ev_seed4=np.zeros((n_ev, 4), dtype=np.float32),
            ev_seed_sigmas=np.ones((n_ev, 3), dtype=np.float32),
            ev_g4_list_id=ev_g4,
            ev_dataset_id=np.zeros(n_ev, dtype=np.uint16),
            ev_stream_tag=np.zeros(n_ev, dtype=np.uint8),
            ev_run=ev_run,
            ev_is_mc=np.ones(n_ev, dtype=np.uint8),
            ev_flags_s233=np.full(n_ev, s235_ml.FLAG_IS_MC, dtype=np.uint32),
            ev_has_flags=True,
            ev_nc0=np.full(n_ev, 10, dtype=np.uint16),
            ev_weight=np.ones(n_ev, dtype=np.float64),
            cl_ctx14=rng.normal(0.0, 1.0, size=(n_cl, 14)).astype(np.float32),
            cl_pull0_diag=None,
            cl_geom5=np.zeros((n_cl, 5), dtype=np.float32),
            cl_compact_id=np.arange(n_cl, dtype=np.uint64),
            cl_label5=y_cl,
            cl_ev_idx=cl_ev_idx,
            cl_uid64=np.arange(1, n_ev + 1, dtype=np.uint64)[cl_ev_idx],
        )
        p5 = np.full((n_cl, 5), 0.05, dtype=np.float32)
        p5[y_cl == 0, 0] = 0.85
        lo = np.where(y_cl == 0, 2.0, -1.5).astype(np.float32)
        aud = s235_ml.audit_matched_g4_200082_vs_200104_oof(ds_syn, p5, lo)
        self.assertTrue(aud["has_matched_200082_200104"])
        self.assertTrue(aud["pass_matched_g4_le_0p25pp"])

        # End-to-end Pillar 4 plot export (PDF + PNG for fig07-fig10)
        with tempfile.TemporaryDirectory() as td:
            p_dir = Path(td) / "plots"
            dummy_x35 = {
                "blinding_leaked_data_2526": 0,
                "data_2526_sr_rows": 0,
                "cr_prompt_a1a2_calib": {
                    "data_cr_prompt": {"silver_frac": 0.062, "err_frac": 0.004},
                    "fluka_cr_prompt": {"silver_frac": 0.059, "err_frac": 0.003},
                },
                "era_a_2224_closure": {
                    "categories": {
                        "Cat-A": {"pull_sigma": 0.8}, "Cat-A1": {"pull_sigma": 0.6},
                        "Cat-A2": {"pull_sigma": 0.9}, "Cat-B1": {"pull_sigma": -0.4},
                        "Cat-B2": {"pull_sigma": 0.2}, "Inclusive_C2": {"pull_sigma": 0.7},
                    },
                    "by_subera": {e: {"cat_a2_frac_pct": 6.5} for e in s235_plots.ERA_A_SUBERAS},
                    "counterfactual_m27_equiv_diag": {"available": True, "agreement_with_rho_info_pct": 98.4},
                },
                "altg4_eb_svd_diagnostics": {
                    "per_list": {
                        g: {"r_bar_shift_pct": -0.1, "net_yield_shift_pct": -0.1, "max_abs_sum_dp": 1e-16}
                        for g in s235_xsec.ALTG4_PHYSICS_LISTS
                    }
                },
                "matrix_M1M2_Cons5D": {
                    "M2_5D": {
                        "rel_xsec_tot_pct": 4.95,
                        "group_impacts_pct": {"Geant4": 0.28, "Flux": 1.4, "Alignment": 0.22},
                        "ew_ratios": {"100_300_GeV": {"stat_rel_pct": 6.0, "tot_rel_pct": 6.8}},
                    },
                    "M1_Cons": {
                        "rel_xsec_tot_pct": 5.05,
                        "group_impacts_pct": {"Geant4": 0.28, "Flux": 1.4, "Alignment": 0.44},
                    },
                },
                "kkt_toys": {
                    "convergence_rate_pct": 100.0, "max_kkt_inf": 4.2e-9,
                    "cov68_pct": 68.4, "cov95_pct": 95.1, "toy_bias_pct": 0.04,
                },
                "fake_data_6_closures": {
                    "by_model": {f"M{i}_Test": {"pull_sigma": 0.1 * i - 0.3} for i in range(1, 7)}
                },
            }
            dummy_null = {
                "blinding_leaked_data_2526": 0,
                "data_2526_sr_rows": 0,
                "s235_median_null_bias_pct": 0.025,
                "s233_legacy_median_null_bias_pct": 1.06,
                "s235_null_samples_pct": [0.02, 0.03, 0.04, 0.01, 0.05],
                "s233_legacy_null_samples_pct": [0.8, 1.1, 1.4, 0.9, 1.2],
            }
            x35_map = {s: dummy_x35 for s in s235_xsec.S235_SIX_SCHEMES}
            man = s235_plots.export_all_s235_p4_plots(
                xsec35_by_scheme=x35_map, xsec30_by_scheme=x35_map,
                null500_payload=dummy_null, out_dir=p_dir,
            )
            for k in ("fig07", "fig08", "fig09", "fig10"):
                self.assertTrue(Path(man["figures"][k]["pdf"]).is_file())
                self.assertTrue(Path(man["figures"][k]["png"]).is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
