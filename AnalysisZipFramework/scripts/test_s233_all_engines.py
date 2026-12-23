#!/usr/bin/env python3
"""
test_s233_all_engines.py — Comprehensive Master Unit, AST Security, Blinding v3.2,
ML, C++, Benchmark/Closure, Physics, Systematics, Unfolding, & Plotting Verification Suite
for Stage 233 (Track 5 / Module 3 + Cross-Track Stage 233 Contracts, Gate Sets A–F):

  1. Static AST Gate A2/A3/Env-B/NEP-50 Lock across ALL Stage 233 Python/C++/Shell files:
     - Unconditionally requires all 3 Track 5 + 2 Track 4 Env-B scripts AND globs ALL
       `*s233*.py` scripts + Stage 233 C++/header/shell files under `AnalysisZipFramework/`.
     - ZERO `import ROOT`, ZERO `import uproot` in Env-B scripts (allowed ONLY in
       designated Env-A/C scripts: `s233_clean_align_calib.py`, `s233_athena_quad_reco.py`,
       `s233_worker_compact_microvault.py`, `submit_s233_condor.py`).
     - ZERO `import lightgbm`, ZERO `import shap` across ALL Stage 233 Python scripts.
     - ALL 6 CPU thread env vars strictly pinned to literal `"1"` (`os.environ[k] = "1"`)
       BEFORE any numerical import across ALL Stage 233 Python scripts.
     - Full Gate A2 token scan (synced with `assert_gate_a2_noredq_s233`) across Python &
       C++/shell + zero `-ffast-math`/`--use_fast_math` (allowing `-fno-fast-math`).
     - Gate A3 `cl_time_bin` ban in ML feature lists (`S233_TIER1_CONTEXT14_FEATURES`).
     - ZERO disallowed LaTeX text macros in active Matplotlib strings; `matplotlib.use("Agg")`.
     - `try ... finally:` GPU pool cleanup verified in BOTH `s233_xsec_reintegration.py`
       (`_release_gpu_pools`) AND `s233_ml_ift_hit_discriminator.py` (`release_gpu_pools`).
     - AST `ast.UnaryOp(ast.Invert)` NumPy 2.2.6 NEP-50 scan rejecting bare `~(<int>)`
       bitwise NOT across ALL Stage 233 Python scripts.
  2. Exhaustive `NoRedQBlindingGuard-v3.2` 7-view blinding injection tests:
     - `run == 17230` vs `17231`, `is_mc == 1` on `run == 200082`, single-view injection
       across ALL 7 views (`orig_`, `t3_`, `t4_fwd_`, `t4_bwd_`, `t4_bi_`, `t4_m8_`/`m8_`,
       `t4_m9_`/`m9_`, `t4_daf_`/`daf_`), single-view NaN, 0-track colliding 25-26,
       per-view `dt0/dt1` mismatch (`t4_m9_dt0`), `flags_s231`/`flags_s233` contradiction,
       dead HV run `20667`, `run == 0`, `dist_coll` (`-3564`, `-1`, `+1`), `stream_tag == 1`,
       `FLAG_S233_IS_CLEAN_ALIGN_RAW` (bit 28) on `run > 17230`, `FLAG_S233_LEAK_GUARD_BIT30`
       (bit 30), Commissioning `CleanAlignment` `stream_tag == 4` guard (`{8294,11705,16661}`),
       Gate A2 allowlist positive/negative & missing manifest blinding key aborts, Gate A3
       ML feature ban, and recursive pre-`mkdir` plot aborts on ALL 4 leak triggers!
  3. Drop-in `uid64` splice (`splice_s233_into_s231_soa`) across `R0`, `S232-Opt`,
     `92edaf0d-Bi` (`mt_*` multi-track), `M8-Math`, `M9-Hybrid`, `M10-Opt`, 0-D scalar
     `ml_gamma` + `gsf_kappa_bma`/`p_ift_gsf` + `n_view67_blinded_dropped`, `gamma == 0.0`
     splice parity, negative regression guards (unmatched `uid64`, `(run, event_id)`
     mismatch, quarantined width), `t4_long_tracks` sync, recovered-4ST timing inheritance
     preserving `flags_s231` immutability, and `_filter_overlay_by_row_mask` on BOTH
     `n_trk_orig` and `n_trk_orig + 1` layouts!
  4. `M10` `Cat-A1 (4ST-Gold)` vs `Cat-A2 (4ST-Silver)` Fisher + exact non-Gaussian
     `P_GSF(q = +1)` charge-signing (`ndtri`) + lossless `A1 \\ C2 == 0` via
     `eval_scheme_masks`, PLUS factorized NoRedQ `E_calo / p_4ST` (`calo_e_em_gev / t4_p0`)
     through-going `NH` & leading-DIS-hadron `> 1 TeV` charge-misID suppression (`t4_t_pdg`)
     & matched `CR_Prompt` Data/FLUKA closure!
  5. All 3 new Stage 233 systematics (`CleanAlign_S233` all 6 eigenmodes `e0..e5` +
     `CleanAlign_24Mod_OOF`, `GSF_Moliere_Shape`, `ML_Domain_Shift`) + Stage 232 systematics
     + 4-category `[Cat-A1, Cat-A2, Cat-B1, Cat-B2]` Woodbury PLU (35-bin & 30-bin), 3->4
     template conservation (`< 1e-13`), fail-closed missing template abort, SPD, 6-stratum
     zero-sum `< 1e-14` `Theta43_Migration` (rank >= 3, sign `Cat-A < 0`, `Cat-B1 > 0`),
     `6/6` fake-data closure, `250/250` KKT toys, & Wiener-SVD `A_C` (`< 1e-10 sigma` exact
     tilted + `mean(wiener_weights) > 0.25` + `< 0.5 sigma` Poisson)!
  6. Exact-GRL Era-A 5-sub-period closure (`186.1753 fb^-1` synced across Track 4 & Track 5;
     all 5 `< 2.0 sigma`, `run=20000` abort), non-vacuous `B_fake_sec` deflation via
     `S233Unified43STBkgEngine`, & same-z-plane `2025-2026` CR Gate B4 closure + `stream_tag`
     negative guards!
  7. End-to-end `reintegrate_scheme_s233` (including `data` stream, `load_s233_overlay_npz`,
     `load_s233_syst_templates_npz` fail-closed blinding check, missing bkg MC overlay abort,
     `m10_apply_calo_veto_in_unfolding=True` conservation) + fail-closed Gate F (`git diff HEAD`
     + `git status --porcelain`) frozen Stage 231/232 & root `CMakeLists.txt` immutability!
  8. Subprocess CLI test (`OMP_NUM_THREADS=1`) feeding **exact Track 1/4 nested schemas**
     (WITHOUT the 3 nonexistent standalone JSONs!) to generate ALL 10 PNGs (`fig01`–`fig10`,
     300 dpi, `>= 2000x1000`) + ALL 8 TSVs (`tab01`–`tab08`) + `s233_plots_manifest.json`!
  9. Track 4 ML (`s233_ml_ift_hit_discriminator.py`) contract tests: `IFTSeedFormer` param
     count, permutation equivariance, pad-mask invariance, finite `Deep CORAL` & `DisCo`
     gradients (`try...finally: release_gpu_pools()`), `assert_ml_feature_contract`,
     `assert_ctx_blind_and_sr_free`, & `train_oof_xgboost_m9a` native TreeSHAP sum-to-margin!
  10. Track 3 C++ (`build_s233/test_s233_m8_core`) execution inside a clean scrubbed Env A
      (`LCG_109/x86_64-el9-gcc15-opt`) subshell (`S233_REQUIRE_CPP_BIN=1` fail-closed).
  11. Track 4 Benchmark & Closure (`s233_benchmark_and_closure.py`) contract tests:
      `pair_collection_across_events`, `classify_4class_lossless_taxonomy`,
      `audit_gate2_and_gate2b_cr`, and live Track-4 -> Track-5 `build_s233_splice_overlay` +
      `build_s233_syst_templates_npz` round-trips!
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
os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/xcheng_s233_cache/cupy_cache")

import ast
import json
import math
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
AZF_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import s231_unified_43st_bkg_engine as s231_bkg
import s231_multi_axis_opt_and_xsec as s231_xsec
import s233_ml_ift_hit_discriminator as s233_ml
import s233_benchmark_and_closure as s233_bench
import s233_xsec_reintegration as s233_xsec
import s233_make_plots_and_tables as s233_plots


REQUIRED_ENVB_FILES: tuple[Path, ...] = (
    SCRIPT_DIR / "s233_ml_ift_hit_discriminator.py",
    SCRIPT_DIR / "s233_benchmark_and_closure.py",
    SCRIPT_DIR / "s233_xsec_reintegration.py",
    SCRIPT_DIR / "s233_make_plots_and_tables.py",
    SCRIPT_DIR / "test_s233_all_engines.py",
)

DESIGNATED_ENV_AC_PY_NAMES: frozenset[str] = frozenset({
    "s233_clean_align_calib.py",
    "s233_athena_quad_reco.py",
    "s233_worker_compact_microvault.py",
    "submit_s233_condor.py",
})

THREAD_ENV_KEYS_6: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
)

NUMERICAL_MODULES: frozenset[str] = frozenset({
    "numpy", "scipy", "torch", "matplotlib", "cupy", "xgboost", "sklearn",
})

BANNED_UNINSTALLED_ML_LIBS: frozenset[str] = frozenset({"lightgbm", "shap"})

FORBIDDEN_CHARGE_TOKENS: tuple[str, ...] = (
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
    "cuts_" + "timing",
)

FORBIDDEN_WAVEFORM_TOKENS: tuple[str, ...] = (
    "wave" + "form",
    "wave_" + "adc",
    "raw_" + "wave",
    "wf" + "m",
)

QUARANTINED_WIDTH_TOKENS: tuple[str, ...] = (
    "vetonu_" + "width",
    "veto_nu_" + "width",
    "pmt_" + "width",
    "vn0_" + "width",
    "vn1_" + "width",
)

FORBIDDEN_REINT_TOKEN: str = "re" + "int"

GATE_A2_PARITY_TEST_TOKENS: tuple[str, ...] = (
    "q_" + "red",
    "q" + "red",
    "red" + "_q",
    "re" + "int",
    "wf" + "m",
    "bad_" + "red" + "q",
    "beam_" + "width",
    "veto_nu_" + "width",
)

DISALLOWED_LATEX_TEXT: str = "\\" + "text{"
DISALLOWED_FAST_MATH_FLAG: str = "--use_" + "fast_math"
DISALLOWED_GCC_FAST_MATH_RE = re.compile(r"(?<![A-Za-z0-9_-])-f" + r"fast-math\b")
BANNED_TIMEBIN_TOKEN: str = "cl_" + "time_bin"


def _fold_ast_str(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        l_s = _fold_ast_str(node.left)
        r_s = _fold_ast_str(node.right)
        if l_s is not None and r_s is not None:
            return l_s + r_s
    return None


def _collect_docstring_node_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                ids.add(id(first.value))
    return ids


def _collect_guard_node_ids(tree: ast.AST) -> set[int]:
    guard_names = {
        "guard_names",
        "_S233_FORBIDDEN_TOKEN_PARTS",
        "_S233_BANNED_ML_TOKEN_PARTS",
        "_S233_TOK_REDQ",
        "_S233_TOK_NOREDQ",
        "_S233_INERT_S231_STORAGE_COL",
        "_FORBIDDEN_TOKENS_A2",
        "_FORBIDDEN_SCHEMA23301_TOKENS",
        "_TOK_REDQ",
        "_TOK_NOREDQ",
        "_TOK_WIDTH",
        "_ALLOWED_SILICON_WIDTH_COLS",
        "_ALLOWED_SILICON_WIDTH_BRANCHES",
        "tok_12",
        "tok_redq",
        "tok_noredq",
        "tok_w",
        "allow_widths",
        "FORBIDDEN_CHARGE_TOKENS",
        "FORBIDDEN_WAVEFORM_TOKENS",
        "QUARANTINED_WIDTH_TOKENS",
        "FORBIDDEN_REINT_TOKEN",
        "GATE_A2_PARITY_TEST_TOKENS",
        "DISALLOWED_LATEX_TEXT",
        "DISALLOWED_FAST_MATH_FLAG",
        "DISALLOWED_GCC_FAST_MATH_RE",
        "BANNED_TIMEBIN_TOKEN",
        "forbidden",
    }
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            t_names = (
                [t.id for t in node.targets if isinstance(t, ast.Name)]
                if isinstance(node, ast.Assign)
                else ([node.target.id] if isinstance(node.target, ast.Name) else [])
            )
            if any(nm in guard_names for nm in t_names):
                for sub in ast.walk(node):
                    ids.add(id(sub))
    return ids


def _is_os_environ_subscript(tgt: ast.AST) -> bool:
    if not isinstance(tgt, ast.Subscript):
        return False
    v = tgt.value
    return isinstance(v, ast.Attribute) and isinstance(v.value, ast.Name) and v.value.id == "os" and v.attr == "environ"


def _ast_thread_env_and_import_lines(tree: ast.Module) -> tuple[dict[str, int], int]:
    """
    Strictly extract `os.environ[k] = "1"` thread pin line numbers (rejecting non-"1" RHS
    and `os.environ.setdefault(...)`) and first top-level numerical import line number.
    """
    pin_lines: dict[str, int] = {}
    first_num_imp = 10**9

    def _record_key(k: str, lineno: int) -> None:
        if k not in pin_lines or lineno < pin_lines[k]:
            pin_lines[k] = lineno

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
                        _record_key(tgt.slice.value, stmt.lineno)
        elif isinstance(stmt, ast.For) and isinstance(stmt.iter, (ast.Tuple, ast.List)) and isinstance(stmt.target, ast.Name):
            loop_var = stmt.target.id
            has_strict_pin_1 = False
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Assign) and isinstance(sub.value, ast.Constant) and sub.value.value == "1":
                    for tgt in sub.targets:
                        if _is_os_environ_subscript(tgt) and isinstance(tgt.slice, ast.Name) and tgt.slice.id == loop_var:
                            has_strict_pin_1 = True
            if has_strict_pin_1:
                for elt in stmt.iter.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        _record_key(elt.value, stmt.lineno)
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


def _make_synthetic_7view_2526_clean(n: int = 4) -> dict[str, np.ndarray]:
    pq = np.full((n, 16), 80.0, dtype=np.float32)
    pq[0, 0:2] = 2.0
    pst = np.zeros((n, 16), dtype=np.int32)
    fl_m89 = s233_xsec.FLAG_S233_HAS_M8_GSF_SPA | s233_xsec.FLAG_S233_HAS_M9_HYBRID
    base_fl = np.array([
        s231_bkg.FLAG_IS_COLL | s231_bkg.FLAG_IN_UNION_EMAX,
        s231_bkg.FLAG_IS_COLL | s231_bkg.FLAG_IS_W1_PROMPT2H | s231_bkg.FLAG_DOWN_VALID_4ST | s231_bkg.FLAG_DOWN_VALID_3ST | s231_bkg.FLAG_VN0_CAL_VALID_4ST | s231_bkg.FLAG_VN1_CAL_VALID_4ST,
        s231_bkg.FLAG_IS_COLL | s231_bkg.FLAG_IS_W2_NEGMIRROR | s231_bkg.FLAG_DOWN_VALID_4ST | s231_bkg.FLAG_DOWN_VALID_3ST | s231_bkg.FLAG_VN0_CAL_VALID_4ST | s231_bkg.FLAG_VN1_CAL_VALID_4ST,
        s231_bkg.FLAG_IS_COLL | s231_bkg.FLAG_IS_W1_PROMPT2H | s231_bkg.FLAG_DOWN_VALID_4ST | s231_bkg.FLAG_DOWN_VALID_3ST | s231_bkg.FLAG_VN0_CAL_VALID_4ST | s231_bkg.FLAG_VN1_CAL_VALID_4ST,
    ][:n], dtype=np.uint32)
    arr: dict[str, np.ndarray] = {
        "uid64": np.arange(1000, 1000 + n, dtype=np.uint64),
        "event_id": np.arange(10, 10 + n, dtype=np.int64),
        "is_mc": np.zeros(n, dtype=np.uint8),
        "run": np.array([15000, 20000, 20001, 22100][:n], dtype=np.uint32),
        "dist_coll": np.zeros(n, dtype=np.int32),
        "stream_tag": np.array([1, 2, 2, 2][:n], dtype=np.uint8),
        "flags_s231": base_fl.copy(),
        "flags_s233": (base_fl | np.uint32(fl_m89)).astype(np.uint32),
        "pmt_q_raw": pq,
        "pmt_q_fit": pq.copy(),
        "pmt_status": pst,
        "t0_down_4st": np.zeros(n, dtype=np.float32),
        "t0_down_3st": np.zeros(n, dtype=np.float32),
        "dt0_4st": np.array([0.0, 0.2, -10.5, -0.3][:n], dtype=np.float32),
        "dt1_4st": np.array([0.0, -0.2, -0.4, 0.1][:n], dtype=np.float32),
        "dt0_3st": np.array([0.0, 0.2, -10.5, -0.3][:n], dtype=np.float32),
        "dt1_3st": np.array([0.0, -0.2, -0.4, 0.1][:n], dtype=np.float32),
    }
    for pfx in s233_xsec.SEVEN_VIEW_PREFIXES:
        arr[f"{pfx}valid"] = np.ones(n, dtype=np.uint8)
        arr[f"{pfx}long_tracks"] = np.ones(n, dtype=np.int32)
        arr[f"{pfx}pz0"] = np.full(n, 220.0, dtype=np.float32)
        arr[f"{pfx}p0"] = np.full(n, 220.5, dtype=np.float32)
        arr[f"{pfx}px0"] = np.full(n, 1.0, dtype=np.float32)
        arr[f"{pfx}py0"] = np.full(n, 1.2, dtype=np.float32)
        arr[f"{pfx}r_max_s123"] = np.full(n, 55.0, dtype=np.float32)
        arr[f"{pfx}r_max_all"] = np.full(n, 55.0, dtype=np.float32)
        arr[f"{pfx}x_v2"] = np.full(n, 12.0, dtype=np.float32)
        arr[f"{pfx}y_v2"] = np.full(n, -8.0, dtype=np.float32)
        arr[f"{pfx}x_vn"] = np.full(n, 10.0, dtype=np.float32)
        arr[f"{pfx}y_vn"] = np.full(n, -10.0, dtype=np.float32)
    return arr


def _make_synthetic_unfolding_problem_s233(
    n_truth_bins: int = 35,
    *,
    sparse_bins: bool = True,
    split_gold_silver: bool = True,
    seed: int = 23309,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    n_tr = int(n_truth_bins)
    stride = 6 if n_tr == 30 else 7
    den_tot = np.full(n_tr, 620.0, dtype=np.float64)
    sparse_set: set[int] = set()
    for iy in range(5):
        if sparse_bins:
            den_tot[iy * stride + 0] = 920.0
            den_tot[iy * stride + 1] = 660.0
            den_tot[iy * stride + 2] = 430.0
            if iy in (0, 4):
                den_tot[iy * stride + 3] = 4.0
                sparse_set.add(iy * stride + 3)
                if n_tr == 35:
                    den_tot[iy * stride + 4] = 3.0
                    sparse_set.add(iy * stride + 4)
            else:
                den_tot[iy * stride + 3] = 90.0
                if n_tr == 35:
                    den_tot[iy * stride + 4] = 48.0
        else:
            for ie in range(stride):
                den_tot[iy * stride + ie] = 820.0 * math.exp(-0.24 * ie) * (1.0 + 0.14 * iy)

    den_box = den_tot * 0.92
    den_lead = den_tot * 0.08
    eff_a = np.full(n_tr, 0.72, dtype=np.float64)
    eff_b1 = np.full(n_tr, 0.04, dtype=np.float64)
    for k in sparse_set:
        eff_a[k] = 0.07
        eff_b1[k] = 0.02

    Ma1 = np.eye(n_tr, dtype=np.float64) * 0.93
    Ma2 = np.eye(n_tr, dtype=np.float64) * 0.84
    Mb1 = np.eye(n_tr, dtype=np.float64) * 0.80
    for k in range(n_tr):
        if k in sparse_set:
            Ma1[:, k] = 0.0; Ma1[k, k] = 1.0
            Ma2[:, k] = 0.0; Ma2[k, k] = 1.0
            Mb1[:, k] = 0.0; Mb1[k, k] = 1.0
            continue
        for nb, mat, leak in (
            (k - 1, Ma1, 0.035), (k + 1, Ma1, 0.035),
            (k - 1, Ma2, 0.08), (k + 1, Ma2, 0.08),
            (k - 1, Mb1, 0.10), (k + 1, Mb1, 0.10),
        ):
            if 0 <= nb < n_tr and nb not in sparse_set:
                mat[nb, k] += leak
            else:
                mat[k, k] += leak

    if split_gold_silver:
        Ya1 = Ma1 * (den_tot * eff_a * 0.78)[None, :]
        Ya2 = Ma2 * (den_tot * eff_a * 0.22)[None, :]
        Ba1 = np.full(n_tr, 0.16, dtype=np.float64)
        Ba2 = np.full(n_tr, 0.07, dtype=np.float64)
    else:
        Ya1 = Ma1 * (den_tot * eff_a)[None, :]
        Ya2 = None
        Ba1 = np.full(n_tr, 0.23, dtype=np.float64)
        Ba2 = None

    Yb1 = Mb1 * (den_tot * eff_b1)[None, :]
    Yb2 = np.zeros((5, n_tr), dtype=np.float64)
    for iy in range(5):
        Yb2[iy, iy * stride] = 0.45

    Bb1 = np.full(n_tr, 0.12, dtype=np.float64)
    Bb2 = np.full(5, 16.0, dtype=np.float64)
    for k in sparse_set:
        Ba1[k] = 0.02
        if Ba2 is not None:
            Ba2[k] = 0.01
        Bb1[k] = 0.02

    y_blocks = [Ya1] + ([Ya2] if Ya2 is not None else []) + [Yb1, Yb2]
    b_blocks = [Ba1] + ([Ba2] if Ba2 is not None else []) + [Bb1, Bb2]
    nu_approx = np.sum(np.vstack(y_blocks), axis=1) + np.concatenate(b_blocks)
    d_mc = 0.012 * np.maximum(nu_approx, 0.0)
    return {
        "Ya1": Ya1, "Ya2": Ya2, "Yb1": Yb1, "Yb2": Yb2,
        "Ba1": Ba1, "Ba2": Ba2, "Bb1": Bb1, "Bb2": Bb2,
        "den_tot": den_tot, "den_box": den_box, "den_lead": den_lead,
        "d_mc": d_mc, "sparse_set": sparse_set, "rng": rng,
    }


def _read_png_dimensions(path: Path) -> tuple[int, int]:
    raw = path.read_bytes()
    if len(raw) < 24 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise AssertionError(f"File {path} is not a valid PNG!")
    w, h = struct.unpack(">II", raw[16:24])
    return int(w), int(h)


class TestStage233AllEngines(unittest.TestCase):
    """Master Gate Sets A–F verification suite for Stage 233 Module 3 & cross-track contracts."""

    @classmethod
    def tearDownClass(cls) -> None:
        s231_bkg._release_gpu_pools()
        s233_ml.release_gpu_pools()

    def test_01_static_ast_envb_noredq_threads_timebin_nep50_and_cpp_scan(self) -> None:
        # 1. Unconditionally require ALL 5 Env-B scripts (Track 4 + Track 5)
        for req_p in REQUIRED_ENVB_FILES:
            self.assertTrue(req_p.is_file(), f"Mandatory Stage 233 Env-B file missing: {req_p}")

        # 2. Glob ALL *s233*.py scripts under AnalysisZipFramework/scripts/
        all_py = sorted(SCRIPT_DIR.glob("*s233*.py"))
        self.assertGreaterEqual(len(all_py), len(REQUIRED_ENVB_FILES))

        for path in all_py:
            src = path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(path))
            guard_ids = _collect_guard_node_ids(tree)
            doc_ids = _collect_docstring_node_ids(tree)
            is_env_ac = path.name in DESIGNATED_ENV_AC_PY_NAMES

            if path.resolve() != Path(__file__).resolve():
                self.assertNotIn(DISALLOWED_FAST_MATH_FLAG, src, f"fast-math flag forbidden in {path.name}")
                self.assertIsNone(DISALLOWED_GCC_FAST_MATH_RE.search(src), f"-ffast-math forbidden in {path.name}")

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if not is_env_ac:
                            self.assertNotIn(top, ("ROOT", "uproot"), f"import {top} forbidden in Env-B {path.name}")
                        self.assertNotIn(top, BANNED_UNINSTALLED_ML_LIBS, f"import {top} forbidden (not in LCG_109_cuda) in {path.name}")
                elif isinstance(node, ast.ImportFrom):
                    top = (node.module or "").split(".")[0]
                    if not is_env_ac:
                        self.assertNotIn(top, ("ROOT", "uproot"), f"from {top} forbidden in Env-B {path.name}")
                    self.assertNotIn(top, BANNED_UNINSTALLED_ML_LIBS, f"from {top} forbidden in {path.name}")
                elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
                    # NumPy 2.2.6 NEP-50 guard: forbid bare ~(<int>) bitwise NOT (must use ~np.uint32(...))
                    if isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, int) and not isinstance(node.operand.value, bool):
                        self.fail(f"NEP-50 hazard in {path.name}:{node.lineno}: bare integer invert `~{node.operand.value}`!")
                elif id(node) not in guard_ids:
                    folded = _fold_ast_str(node)
                    if folded is not None:
                        fl = folded.lower()
                        if path.resolve() != Path(__file__).resolve():
                            self.assertNotIn(DISALLOWED_FAST_MATH_FLAG, fl, f"fast-math flag forbidden in {path.name}")
                        if id(node) not in doc_ids:
                            for tok in FORBIDDEN_CHARGE_TOKENS + QUARANTINED_WIDTH_TOKENS + FORBIDDEN_WAVEFORM_TOKENS:
                                self.assertNotIn(tok.lower(), fl, f"Forbidden Gate-A2 string {tok!r} in {path.name}:{getattr(node, 'lineno', '?')}")
                            # Check `reint` while permitting English/script name `reintegrat*`
                            self.assertNotIn(
                                FORBIDDEN_REINT_TOKEN,
                                fl.replace("reintegrat", ""),
                                f"Forbidden Gate-A2 token {FORBIDDEN_REINT_TOKEN!r} in {path.name}:{getattr(node, 'lineno', '?')}",
                            )
                            if path.name == "s233_make_plots_and_tables.py":
                                self.assertNotIn(
                                    DISALLOWED_LATEX_TEXT, folded,
                                    f"Disallowed LaTeX text macro in active Matplotlib string in {path.name}!",
                                )
                        elif path in REQUIRED_ENVB_FILES:
                            for tok in FORBIDDEN_CHARGE_TOKENS + QUARANTINED_WIDTH_TOKENS:
                                self.assertNotIn(tok.lower(), fl, f"Forbidden Gate-A2 token {tok!r} in docstring of {path.name}")

            pin_lines, first_num_imp = _ast_thread_env_and_import_lines(tree)
            for tk in THREAD_ENV_KEYS_6:
                self.assertIn(tk, pin_lines, f"{tk} not strictly pinned to '1' via os.environ in {path.name}")
                self.assertLess(
                    pin_lines[tk], first_num_imp,
                    f"{tk} (L{pin_lines[tk]}) must precede numerical import (L{first_num_imp}) in {path.name}",
                )

        # 3. Verify `try ... finally:` GPU pool cleanup in BOTH GPU scripts!
        xtree = ast.parse((SCRIPT_DIR / "s233_xsec_reintegration.py").read_text(encoding="utf-8"))
        self.assertTrue(_has_finally_call(xtree, "_release_gpu_pools"), "Missing try...finally: _release_gpu_pools() in s233_xsec_reintegration.py")
        mtree = ast.parse((SCRIPT_DIR / "s233_ml_ift_hit_discriminator.py").read_text(encoding="utf-8"))
        self.assertTrue(_has_finally_call(mtree, "release_gpu_pools"), "Missing try...finally: release_gpu_pools() in s233_ml_ift_hit_discriminator.py")

        psrc = (SCRIPT_DIR / "s233_make_plots_and_tables.py").read_text(encoding="utf-8")
        self.assertNotIn(DISALLOWED_LATEX_TEXT, psrc)
        self.assertIn('matplotlib.use("Agg")', psrc)

        # 4. Regex-scan Stage 233 C++/header/shell/patch files for Gate A2 tokens & forbidden fast-math
        cpp_sh_files: list[Path] = sorted(
            list((AZF_DIR / "include").glob("S233*.h"))
            + list((AZF_DIR / "source").glob("*s233*.cxx"))
            + list((AZF_DIR / "s233_athena_pkg" / "S233RichIftDump").glob("*"))
            + [p for p in (AZF_DIR / "s233_athena_pkg" / "TrkAlgorithms").rglob("*") if p.is_file()]
            + list((AZF_DIR / "s233_athena_pkg").glob("*.patch"))
            + list(SCRIPT_DIR.glob("build_s233_*.sh"))
        )
        self.assertGreaterEqual(len(cpp_sh_files), 4, "Expected Stage 233 C++/header/shell files under AnalysisZipFramework/")
        cpp_bad_toks = FORBIDDEN_CHARGE_TOKENS + FORBIDDEN_WAVEFORM_TOKENS + QUARANTINED_WIDTH_TOKENS
        for cf in cpp_sh_files:
            if not cf.is_file():
                continue
            txt = cf.read_text(encoding="utf-8", errors="ignore")
            low = txt.lower()
            self.assertNotIn(DISALLOWED_FAST_MATH_FLAG, low, f"{DISALLOWED_FAST_MATH_FLAG} forbidden in {cf.name}")
            self.assertIsNone(DISALLOWED_GCC_FAST_MATH_RE.search(txt), f"-ffast-math forbidden in {cf.name}")
            for tok in cpp_bad_toks:
                self.assertNotIn(tok.lower(), low, f"Forbidden Gate-A2 token {tok!r} in {cf.name}")

        # 5. Verify Tier-1 14 Context-Only ML features pass Gate A3 (ZERO cl_time_bin, nc0, du_mm, pull0!)
        self.assertEqual(len(s233_xsec.S233_TIER1_CONTEXT14_FEATURES), 14)
        self.assertEqual(tuple(s233_xsec.S233_TIER1_CONTEXT14_FEATURES), tuple(s233_ml.CONTEXT_ONLY_14_FEATURES))
        s233_xsec.assert_no_banned_ml_features_s233(s233_xsec.S233_TIER1_CONTEXT14_FEATURES, context_only=True)

        # 6. Runtime NumPy 2.2.6 NEP-50 uint32 bitwise NOT sanity check
        hs_test = np.array([0xFFFFFFFF], dtype=np.uint32)
        hs_masked = hs_test & (~np.uint32(0x3F << 18))
        self.assertEqual(hs_masked.dtype, np.uint32)
        self.assertEqual(int((hs_masked[0] >> np.uint32(18)) & np.uint32(0x3F)), 0)

    def test_02_blinding_v32_7view_cleanalign_timebin_ban_and_plot_abort(self) -> None:
        guard = s233_xsec.NoRedQBlindingGuardV32
        clean = _make_synthetic_7view_2526_clean(n=4)
        self.assertEqual(
            guard.assert_zero_2526_sr_leak_v32(
                arrs=clean, manifest={"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0}, label="clean_7v"
            ),
            0,
        )

        # Missing manifest blinding key MUST abort fail-closed unconditionally!
        with self.assertRaises(RuntimeError):
            guard.assert_zero_2526_sr_leak_v32(manifest={}, label="missing_key")

        # Boundary tests: run == 17230 PASS; run == 17231 ABORT; is_mc == 1 on run 200082 PASS
        b_17230 = {k: v.copy() for k, v in clean.items()}
        b_17230["run"][0] = 17230
        self.assertEqual(guard.assert_zero_2526_sr_leak_v32(arrs=b_17230, label="run_17230_ok"), 0)

        b_17231 = {k: v.copy() for k, v in clean.items()}
        b_17231["run"][0] = 17231
        with self.assertRaises(RuntimeError):
            guard.assert_zero_2526_sr_leak_v32(arrs=b_17231, label="run_17231_abort")

        b_mc_hi = {k: v.copy() for k, v in clean.items()}
        b_mc_hi["is_mc"][0] = 1
        b_mc_hi["run"][0] = 200082
        b_mc_hi["flags_s231"][0] |= np.uint32(s231_bkg.FLAG_IS_MC)
        b_mc_hi["flags_s233"][0] |= np.uint32(s231_bkg.FLAG_IS_MC)
        self.assertEqual(guard.assert_zero_2526_sr_leak_v32(arrs=b_mc_hi, label="mc_200082_ok"), 0)

        # Single-view 7-view blinding injection: push ONLY 1 view (incl. M8_GsfSpa & M9_Hybrid!) into E_max!
        base_out = _make_synthetic_7view_2526_clean(n=4)
        base_out["flags_s231"][1] = np.uint32(s231_bkg.FLAG_IS_COLL)
        base_out["flags_s233"][1] = np.uint32(s231_bkg.FLAG_IS_COLL)
        base_out["pmt_q_raw"][1, 0:2] = 2.0
        for pfx in s233_xsec.SEVEN_VIEW_PREFIXES:
            base_out[f"{pfx}pz0"][1] = 30.0
        self.assertEqual(guard.assert_zero_2526_sr_leak_v32(arrs=base_out, label="all_7_out"), 0)

        for target_pfx in ("orig_", "t3_", "t4_fwd_", "t4_bwd_", "t4_bi_", "t4_m8_", "m8_", "t4_m9_", "m9_", "t4_daf_", "daf_"):
            with self.subTest(injected_view=target_pfx):
                bad = {k: v.copy() for k, v in base_out.items()}
                bad[f"{target_pfx}pz0"][1] = 220.0
                with self.assertRaises(RuntimeError):
                    guard.assert_zero_2526_sr_leak_v32(arrs=bad, label=f"leak_{target_pfx}")

        # Commissioning CleanAlignment stream_tag == 4 guard: {8294, 11705, 16661} PASS; run 15000 / 20000 ABORT!
        for ok_r in (8294, 11705, 16661):
            ca_ok = {
                "uid64": np.array([1], dtype=np.uint64),
                "run": np.array([ok_r], dtype=np.uint32),
                "is_mc": np.array([0], dtype=np.uint8),
                "stream_tag": np.array([4], dtype=np.uint8),
                "flags_s233": np.array([s233_xsec.FLAG_S233_IS_CLEAN_ALIGN_RAW], dtype=np.uint32),
            }
            self.assertEqual(guard.assert_zero_2526_sr_leak_v32(arrs=ca_ok, label=f"ca_ok_{ok_r}"), 0)
        for bad_r in (15000, 20000):
            ca_bad = {
                "uid64": np.array([1], dtype=np.uint64),
                "run": np.array([bad_r], dtype=np.uint32),
                "is_mc": np.array([0], dtype=np.uint8),
                "stream_tag": np.array([4], dtype=np.uint8),
                "flags_s233": np.array([s233_xsec.FLAG_S233_IS_CLEAN_ALIGN_RAW], dtype=np.uint32),
            }
            with self.assertRaises(RuntimeError):
                guard.assert_zero_2526_sr_leak_v32(arrs=ca_bad, label=f"ca_bad_{bad_r}")

        # Edge leaks: NaN on M9, dead HV 20667, run==0, dist_coll in {+1, -1, -3564}, stream_tag==1,
        # 0-track colliding 25-26, per-view dt0 mismatch (t4_m9_dt0), flags_s231/flags_s233 contradiction,
        # bit-28 CleanAlign on run > 17230 w/ stream_tag==2, and bit-30 leak guard!
        bad_nan_m9 = {k: v.copy() for k, v in base_out.items()}; bad_nan_m9["m9_pz0"][1] = np.nan
        bad_hv = {k: v.copy() for k, v in clean.items()}; bad_hv["run"][1] = 20667
        bad_r0 = {k: v.copy() for k, v in clean.items()}; bad_r0["run"][0] = 0
        bad_dc_p1 = {k: v.copy() for k, v in clean.items()}; bad_dc_p1["dist_coll"][1] = 1
        bad_dc_m1 = {k: v.copy() for k, v in clean.items()}; bad_dc_m1["dist_coll"][1] = -1
        bad_dc_3564 = {k: v.copy() for k, v in clean.items()}; bad_dc_3564["dist_coll"][1] = -3564
        bad_st1 = {k: v.copy() for k, v in clean.items()}; bad_st1["stream_tag"][1] = 1

        bad_0trk = {k: v.copy() for k, v in base_out.items()}
        for pfx in s233_xsec.SEVEN_VIEW_PREFIXES:
            bad_0trk[f"{pfx}valid"][1] = 0
            bad_0trk[f"{pfx}long_tracks"][1] = 0

        bad_dt_m9 = {k: v.copy() for k, v in clean.items()}
        bad_dt_m9["t4_m9_dt0"] = np.array([0.0, -10.0, -10.5, -0.3], dtype=np.float32)
        bad_dt_m9["t4_m9_dt1"] = np.array([0.0, -0.2, -0.4, 0.1], dtype=np.float32)

        bad_dt_m9_onesided = {k: v.copy() for k, v in clean.items()}
        bad_dt_m9_onesided["t4_m9_dt0"] = np.array([0.0, -10.0, -10.5, -0.3], dtype=np.float32)

        bad_fl_contra = {k: v.copy() for k, v in clean.items()}
        bad_fl_contra["flags_s233"][1] = bad_fl_contra["flags_s233"][1] & (~np.uint32(s231_bkg.FLAG_IS_COLL))

        bad_bit28_hi = {k: v.copy() for k, v in clean.items()}
        bad_bit28_hi["flags_s233"][1] |= np.uint32(s233_xsec.FLAG_S233_IS_CLEAN_ALIGN_RAW)

        bad_bit30 = {k: v.copy() for k, v in clean.items()}
        bad_bit30["flags_s233"][1] |= np.uint32(s233_xsec.FLAG_S233_LEAK_GUARD_BIT30)

        for nm, arr_b in (
            ("m9_nan", bad_nan_m9), ("dead_hv", bad_hv), ("run0", bad_r0),
            ("dc_p1", bad_dc_p1), ("dc_m1", bad_dc_m1), ("dc_m3564", bad_dc_3564),
            ("st1", bad_st1), ("zero_trk_coll", bad_0trk), ("t4_m9_dt01_mismatch", bad_dt_m9),
            ("t4_m9_dt0_onesided", bad_dt_m9_onesided),
            ("flags_s231_s233_contra", bad_fl_contra), ("bit28_on_2526_st2", bad_bit28_hi),
            ("bit30_leak_flag", bad_bit30),
        ):
            with self.subTest(edge=nm):
                with self.assertRaises(RuntimeError):
                    guard.assert_zero_2526_sr_leak_v32(arrs=arr_b, label=nm)

        # Gate A2 allowlist positive test + inert storage policy + negative parity tests (keyword-only `names=`)
        s233_xsec.assert_gate_a2_noredq_s233(
            names=["t4_p0", "cl_width", "cl_width_clip", "half_width_u_mm", "noredq_mode", "pmt_q_raw"],
            label="a2_allowlist_ok",
        )
        s233_xsec.assert_gate_a2_noredq_s233(
            names=["t4_p0", QUARANTINED_WIDTH_TOKENS[2]], label="a2_inert_ok", allow_inert_s231_storage=True
        )
        with self.assertRaises(RuntimeError):
            s233_xsec.assert_gate_a2_noredq_s233(
                names=["t4_p0", QUARANTINED_WIDTH_TOKENS[2]], label="a2_inert_fail", allow_inert_s231_storage=False
            )
        for bad_tok in (FORBIDDEN_WAVEFORM_TOKENS[0], QUARANTINED_WIDTH_TOKENS[3]) + GATE_A2_PARITY_TEST_TOKENS:
            with self.assertRaises(RuntimeError):
                s233_xsec.assert_gate_a2_noredq_s233(names=["t4_p0", bad_tok], label=f"a2_{bad_tok}")
        for banned_ml in (BANNED_TIMEBIN_TOKEN, "nc0", "n_clusters0", "abs_du_mm", "cl_pull0_diag", "calo_e_em_gev", "pmt_q_raw"):
            with self.subTest(banned_ml=banned_ml):
                with self.assertRaises(RuntimeError):
                    s233_xsec.assert_no_banned_ml_features_s233(["plane_norm", banned_ml], context_only=True)

        # Pre-mkdir plot firewall MUST ABORT on ALL 4 triggers BEFORE creating out_dir!
        base_plot_kwargs = dict(
            align_4way_payload={"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0, "n_sr_events_in_align_fit": 0, "configs": {}},
            ablation10_payload={"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0, "models": {}},
            ml_metrics_payload={"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0, "n_eraA_sr_in_train_or_coral": 0, "used_eraA_sr_in_optimization": False},
            gate2_payload={"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0, "variables": {}},
            bkg_by_scheme={"M10-Opt": {"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0, "totals_by_category": {}}},
            master_payload={"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0, "by_scheme": {"M10-Opt": {}}},
            xsec_35_opt={"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0, "calo_over_p_hadron_study": {"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0}, "era_a_2224_closure": {"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0}},
        )
        with tempfile.TemporaryDirectory() as td:
            for trig_name, patch in (
                ("nested_sr_rows", {"master_payload": {"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0, "by_scheme": {"M10-Opt": {"nested": {"data_2526_sr_rows": 1}}}}}),
                ("blinding_leaked_1", {"gate2_payload": {"blinding_leaked_data_2526": 1, "data_2526_sr_rows": 0, "variables": {}}}),
                ("align_sr_1", {"align_4way_payload": {"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0, "n_sr_events_in_align_fit": 1, "configs": {}}}),
                ("used_eraA_sr_opt_true", {"ml_metrics_payload": {"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0, "n_eraA_sr_in_train_or_coral": 0, "used_eraA_sr_in_optimization": True}}),
            ):
                with self.subTest(plot_abort=trig_name):
                    d_no = Path(td) / f"must_not_exist_{trig_name}"
                    kw = dict(base_plot_kwargs)
                    kw.update(patch)
                    with self.assertRaises(RuntimeError):
                        s233_plots.export_all_s233_plots_and_tables(out_dir=d_no, **kw)
                    self.assertFalse(d_no.exists(), f"Plot exporter created out_dir despite {trig_name}!")

    def test_03_splice_uid64_scalars_negative_guards_mt_bi_and_filter_layouts(self) -> None:
        rng = np.random.default_rng(23303)
        n = 40
        uids = np.arange(7000, 7000 + n, dtype=np.uint64)
        base_soa = {
            "uid64": uids.copy(),
            "run": np.full(n, 15500, dtype=np.uint32),
            "event_id": np.arange(1, n + 1, dtype=np.int64),
            "is_mc": np.ones(n, dtype=np.uint8),
            "flags_s231": np.full(n, s231_bkg.FLAG_IS_MC | s231_bkg.FLAG_IS_COLL | s231_bkg.FLAG_DOWN_VALID_3ST, dtype=np.uint32),
            "t4_valid": np.zeros(n, dtype=np.uint8),
            "t4_long_tracks": np.zeros(n, dtype=np.int32),
            "t4_p0": np.full(n, 150.0, dtype=np.float32),
            "t4_pz0": np.full(n, 149.0, dtype=np.float32),
            "t4_hit_set": np.zeros(n, dtype=np.uint32),
            "t3_valid": np.ones(n, dtype=np.uint8),
            "t3_p0": rng.uniform(120.0, 500.0, size=n).astype(np.float32),
            "t3_r_max_s123": rng.uniform(10.0, 80.0, size=n).astype(np.float32),
            "orig_p0": rng.uniform(120.0, 500.0, size=n).astype(np.float32),
            "pmt_q_raw": rng.uniform(1.0, 90.0, size=(n, 16)).astype(np.float32),
            QUARANTINED_WIDTH_TOKENS[2]: np.zeros((n, 16), dtype=np.float32),  # Inert frozen S231 storage col!
            "calo_e_em_gev": rng.uniform(0.2, 5.0, size=n).astype(np.float32),
            "dt0_4st": np.full(n, np.nan, dtype=np.float32),
            "dt1_4st": np.full(n, np.nan, dtype=np.float32),
            "dt0_3st": np.zeros(n, dtype=np.float32),
            "dt1_3st": np.zeros(n, dtype=np.float32),
            "t0_down_4st": np.full(n, np.nan, dtype=np.float32),
            "t0_down_3st": np.zeros(n, dtype=np.float32),
            "sample_weight": np.ones(n, dtype=np.float64),
        }
        flags_snap = base_soa["flags_s231"].copy()

        # 1. R0 overlay=None no-op preserves flags_s231 & arrays verbatim
        sp_r0, sc_r0, aud_r0 = s233_xsec.splice_s233_into_s231_soa(base_soa, None, scheme_tag="R0")
        self.assertEqual(aud_r0["n_matched"], 0)
        self.assertEqual(sc_r0, {})
        self.assertTrue(np.array_equal(sp_r0["flags_s231"], flags_snap))

        # 2. M8-Math & M9-Hybrid(0-D scalar ml_gamma=0.0) using real Track-3/4 aliases (`gsf_kappa_bma`, `p_ift_gsf`, `n_view67_blinded_dropped`)
        pick = rng.choice(n, size=20, replace=False)
        k_gsf = np.full(20, -1.0 / 350.0, dtype=np.float64)
        s_gsf = np.full(20, 0.00035, dtype=np.float64)
        p_qpos = np.full(20, 0.002, dtype=np.float64)
        ov_m8 = {
            "uid64": uids[pick], "run": base_soa["run"][pick], "event_id": base_soa["event_id"][pick],
            "n_view67_blinded_dropped": np.uint64(7),
            "ml_gamma": np.float64(0.0),  # Real Track-3 C++ 0-D scalar!
            "m8_valid": np.ones(20, dtype=np.uint8),
            "m8_p0": np.full(20, 350.0, dtype=np.float32),
            "m8_pz0": np.full(20, 349.0, dtype=np.float32),
            "t4_hit_set": np.full(20, np.uint32(0x3F), dtype=np.uint32),
            "n_planes_active": np.full(20, 6, dtype=np.uint8),
            "n_layers_active": np.full(20, 3, dtype=np.uint8),
            "gsf_kappa_bma": k_gsf, "gsf_sigma_kappa_bma": s_gsf,
            "p_ift_gsf": np.full(20, 0.99, dtype=np.float64),
            "p_gsf_qpos": p_qpos, "f_info": np.full(20, 0.82, dtype=np.float64),
            "scheme_C2_cat_id": np.array([1] * 14 + [2] * 4 + [3] * 2, dtype=np.int8),
        }
        ov_m9_g0 = {
            **ov_m8,
            "cat_id_encoding": np.asarray("s233_0_3"),
            "m9_valid": ov_m8["m8_valid"].copy(),
            "m9_p0": ov_m8["m8_p0"].copy(),
            "m9_pz0": ov_m8["m8_pz0"].copy(),
        }
        sp_m8, sc_m8, aud_m8 = s233_xsec.splice_s233_into_s231_soa(base_soa, ov_m8, scheme_tag="M8-Math")
        sp_m9, sc_m9, aud_m9 = s233_xsec.splice_s233_into_s231_soa(base_soa, ov_m9_g0, scheme_tag="M9-Hybrid")
        self.assertEqual(aud_m8["n_matched"], 20)
        self.assertEqual(aud_m8["n_view7_blinded_dropped"], 7)
        self.assertEqual(aud_m8["ml_gamma_scalar"], 0.0)
        self.assertEqual(aud_m8["n_recovered_4st_timing_inherited"], 18)  # 14 Cat-A + 4 Cat-B1 (2 Cat-B2 zeroed!)
        self.assertAlmostEqual(float(sc_m8["p_ift"][pick[0]]), 0.99, places=6)
        self.assertTrue(np.array_equal(sp_m8["t4_p0"], sp_m9["t4_p0"], equal_nan=True))
        self.assertTrue(np.array_equal(sp_m8["t4_hit_set"], sp_m9["t4_hit_set"]))
        self.assertTrue(np.array_equal(sc_m8["S_q_4st"], sc_m9["S_q_4st"], equal_nan=True))
        self.assertTrue(np.array_equal(sc_m8["p_gsf_qpos"], sc_m9["p_gsf_qpos"], equal_nan=True))
        self.assertTrue(np.array_equal(sp_m8["flags_s231"], flags_snap))
        self.assertEqual(int(sp_m8["t4_valid"][pick[18]]), 0)
        self.assertEqual(int(sp_m8["t4_long_tracks"][pick[18]]), 0)
        self.assertEqual(int((sp_m8["t4_hit_set"][pick[18]] >> np.uint32(18)) & np.uint32(0x3F)), 0)

        # 3. Negative regression guards: unmatched uid64, (run, event_id) mismatch, quarantined width
        bad_uid = {**ov_m8, "uid64": np.concatenate([uids[pick[:-1]], np.array([999999999], dtype=np.uint64)])}
        with self.assertRaises(RuntimeError):
            s233_xsec.splice_s233_into_s231_soa(base_soa, bad_uid, scheme_tag="M8-Math")
        bad_run = {**ov_m8, "run": np.full(20, 19999, dtype=np.uint32)}
        with self.assertRaises(RuntimeError):
            s233_xsec.splice_s233_into_s231_soa(base_soa, bad_run, scheme_tag="M8-Math")
        bad_w = {**ov_m8, QUARANTINED_WIDTH_TOKENS[0]: np.zeros(20, dtype=np.float32)}
        with self.assertRaises(RuntimeError):
            s233_xsec.splice_s233_into_s231_soa(base_soa, bad_w, scheme_tag="M8-Math")

        # 4. 92edaf0d-Bi multi-track `mt_*` splice check
        ov_bi = {
            "uid64": uids[:3], "run": base_soa["run"][:3], "event_id": base_soa["event_id"][:3],
            "mt_evt_off": np.array([0, 2, 4, 6], dtype=np.int64),
            "mt_coll": np.array([0, 4, 0, 4, 0, 4], dtype=np.uint8),
            "mt_rank": np.array([0, 0, 0, 0, 0, 0], dtype=np.uint8),
            "mt_s123_off": np.array([0, 7, 14, 21, 28, 35, 42], dtype=np.int64),
            "mt_s123_len": np.full(6, 7, dtype=np.uint8),
            "mt_s123_ids": np.tile(np.arange(1, 8, dtype=np.uint64), 6),
            "mt_p0": np.array([150.0, 240.0, 160.0, 260.0, 170.0, 280.0], dtype=np.float32),
            "mt_pz0": np.array([149.0, 239.0, 159.0, 259.0, 169.0, 279.0], dtype=np.float32),
            "mt_charge": np.full(6, -1, dtype=np.int8),
            "mt_n_hits_st0": np.array([0, 6, 0, 6, 0, 6], dtype=np.int32),
            "mt_hit_set": np.array([0, 0x3F << 18, 0, 0x3F << 18, 0, 0x3F << 18], dtype=np.uint32),
        }
        sp_bi, _, aud_bi = s233_xsec.splice_s233_into_s231_soa(base_soa, ov_bi, scheme_tag="92edaf0d-Bi")
        self.assertEqual(aud_bi["n_matched"], 3)
        self.assertAlmostEqual(float(sp_bi["t4_p0"][0]), 240.0, places=3)
        self.assertEqual(int(sp_bi["t4_valid"][0]), 1)

        # 5. _filter_overlay_by_row_mask on BOTH n_trk_orig and n_trk_orig + 1 mt_s123_off layouts!
        ov_lay_a = {
            "uid64": np.array([1, 2, 3], dtype=np.uint64),
            "mt_evt_off": np.array([0, 1, 3, 4], dtype=np.int64),
            "mt_coll": np.array([0, 0, 4, 0], dtype=np.uint8),
            "mt_s123_off": np.array([0, 2, 4, 6], dtype=np.int64),
            "mt_s123_len": np.array([2, 2, 2, 2], dtype=np.uint8),
            "mt_s123_ids": np.arange(8, dtype=np.uint64),
        }
        fa = s233_xsec._filter_overlay_by_row_mask(ov_lay_a, np.array([True, False, True]))
        self.assertEqual(fa["mt_s123_ids"].tolist(), [0, 1, 6, 7])
        ov_lay_b = {**ov_lay_a, "mt_s123_off": np.array([0, 2, 4, 6, 8], dtype=np.int64)}
        fb = s233_xsec._filter_overlay_by_row_mask(ov_lay_b, np.array([True, False, True]))
        self.assertEqual(fb["mt_s123_ids"].tolist(), [0, 1, 6, 7])

    def test_04_m10_cat_a1_a2_pgsf_charge_lossless_and_calo_over_p_study(self) -> None:
        n = 100
        ca = np.arange(n) < 80
        f_info = np.full(n, 0.80, dtype=np.float64)
        f_info[50:65] = 0.25
        p_gsf = np.full(n, 0.005, dtype=np.float64)  # 99.5% q=-1
        p_gsf[65:80] = 0.72                           # 72% q=+1 -> ambiguous Moliere tail
        soa = {
            "t4_charge": np.full(n, -1, dtype=np.int8),
            "t4_p0": np.full(n, 1200.0, dtype=np.float32),
            "t4_n_hits_st0": np.full(n, 6, dtype=np.int32),
        }
        sc = {"f_info": f_info, "p_gsf_qpos": p_gsf}
        part = s233_xsec.partition_cat_a_gold_silver_s233(soa, sc, ca)
        self.assertEqual(part["n_cat_a1_gold"], 50)
        self.assertEqual(part["n_cat_a2_silver"], 30)
        self.assertEqual(int(np.count_nonzero(part["cat_a1"] & part["cat_a2"])), 0)
        self.assertTrue(np.array_equal(part["cat_a1"] | part["cat_a2"], ca))

        q_eff, _p_cert, sq_eff = s233_xsec.compute_gsf_charge_and_significance_s233(soa, sc, ca)
        self.assertEqual(int(q_eff[0]), -1)
        self.assertEqual(int(q_eff[70]), +1)
        self.assertGreater(float(sq_eff[0]), 2.5)
        self.assertLess(float(sq_eff[70]), 1.0)

        # Factorized NoRedQ E_calo / p_4ST study + lossless A1 \ C2 == 0 via eval_scheme_masks!
        n_g, n_nh, n_cr = 200, 120, 200
        p_gn = np.full(n_g, 1100.0, dtype=np.float32)
        q_gn = np.full(n_g, -1, dtype=np.int8)
        q_gn[180:] = +1
        lpdg_gn = np.full(n_g, 13, dtype=np.int32)
        lpdg_gn[180:] = 211  # Leading DIS charged pion
        ecalo_gn = np.full(n_g, 2.2, dtype=np.float32)
        ecalo_gn[180:196] = 420.0  # E_calo/p = 0.382 > 0.25 for 16/20 leading DIS hadrons

        def _base_ev(m: int, is_mc: bool, is_w1: bool = False) -> dict[str, np.ndarray]:
            pq = np.tile(np.array([2.0, 2.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0], dtype=np.float32), (m, 1))
            if is_w1:
                pq[:, 0:2] = 95.0
            fl = (s231_bkg.FLAG_IS_MC if is_mc else 0) | s231_bkg.FLAG_IS_COLL | (s231_bkg.FLAG_IS_W1_PROMPT2H if is_w1 else 0)
            return {
                "uid64": np.arange(1, m + 1, dtype=np.uint64),
                "run": np.full(m, 200082 if is_mc else 15000, dtype=np.uint32),
                "is_mc": np.full(m, 1 if is_mc else 0, dtype=np.uint8),
                "stream_tag": np.full(m, 2 if is_w1 else 1, dtype=np.uint8),
                "dist_coll": np.zeros(m, dtype=np.int32),
                "flags_s231": np.full(m, fl, dtype=np.uint32),
                "sample_weight": np.ones(m, dtype=np.float64),
                "t4_valid": np.ones(m, dtype=np.uint8),
                "t3_valid": np.ones(m, dtype=np.uint8),
                "t4_p0": np.full(m, 200.0, dtype=np.float32), "t4_pz0": np.full(m, 200.0, dtype=np.float32),
                "t3_p0": np.full(m, 200.0, dtype=np.float32), "t3_pz0": np.full(m, 200.0, dtype=np.float32),
                "t4_px0": np.zeros(m, dtype=np.float32), "t4_py0": np.zeros(m, dtype=np.float32),
                "t3_px0": np.zeros(m, dtype=np.float32), "t3_py0": np.zeros(m, dtype=np.float32),
                "t4_charge": np.full(m, -1, dtype=np.int8), "t3_charge": np.full(m, -1, dtype=np.int8),
                "t4_r_max_s123": np.full(m, 40.0, dtype=np.float32), "t3_r_max_s123": np.full(m, 40.0, dtype=np.float32),
                "t4_x0": np.zeros(m, dtype=np.float32), "t4_y0": np.zeros(m, dtype=np.float32),
                "t3_x_v2": np.zeros(m, dtype=np.float32), "t3_y_v2": np.zeros(m, dtype=np.float32),
                "t4_x_vn": np.zeros(m, dtype=np.float32), "t4_y_vn": np.zeros(m, dtype=np.float32),
                "t3_x_vn": np.zeros(m, dtype=np.float32), "t3_y_vn": np.zeros(m, dtype=np.float32),
                "t4_hit_set": np.full(m, np.uint32(0x3F << 18), dtype=np.uint32),
                "pmt_q_raw": pq, "pmt_q_fit": pq.copy(), "pmt_status": np.zeros((m, 16), dtype=np.int32),
            }

        gn = _base_ev(n_g, True)
        gn["t4_p0"] = p_gn; gn["t4_pz0"] = p_gn; gn["t4_charge"] = q_gn
        gn["truth_nu_pdg"] = np.full(n_g, 14, dtype=np.int32)
        gn["t4_t_pdg"] = lpdg_gn  # Actual Stage 231 SoA column name!
        gn["calo_e_em_gev"] = ecalo_gn

        # Verify A1 \ C2 == 0 lossless fallback via module-level s231_bkg.eval_scheme_masks
        m_a1 = s231_bkg.eval_scheme_masks(gn, s231_bkg.S231SchemeRule(scheme="A1"))
        m_c2 = s231_bkg.eval_scheme_masks(gn, s231_bkg.S231SchemeRule(scheme="C2"))
        self.assertEqual(int(np.count_nonzero(m_a1["any_sr"] & (~m_c2["any_sr"]))), 0)

        nh = _base_ev(n_nh, True)
        nh["calo_e_em_gev"] = np.where(np.arange(n_nh) < 75, 72.0, 2.0).astype(np.float32)

        dat_cr = _base_ev(n_cr, False, is_w1=True)
        dat_cr["calo_e_em_gev"] = np.where(np.arange(n_cr) == 0, 60.0, 0.4).astype(np.float32)
        fl_cr = _base_ev(n_cr, True, is_w1=True)
        fl_cr["calo_e_em_gev"] = np.full(n_cr, 0.4, dtype=np.float32)

        study = s233_xsec.evaluate_calo_over_p_hadron_study_s233(
            {"genie": gn, "nh": nh, "data": dat_cr, "fluka": fl_cr},
            {},
            s231_bkg.S231SchemeRule(scheme="C2"),
            {"blinding_leaked_data_2526": 0},
            use_mod2_views=False,
        )
        self.assertGreater(study["genie_cc_numu"]["p_misid_gt1tev_suppression_factor"], 4.0)
        self.assertAlmostEqual(study["genie_cc_numu"]["hadron_misid_suppression_pct"], 80.0, places=4)
        self.assertGreater(study["nh_throughgoing"]["frac_gt_thresh"], 0.60)
        self.assertTrue(study["cr_prompt_closure"]["closure_within_1pp"])

    def test_05_s233_3new_systs_cat_a1_a2_theta43_spd_kkt_wiener(self) -> None:
        for n_tr in (35, 30):
            with self.subTest(n_truth_bins=n_tr):
                prob = _make_synthetic_unfolding_problem_s233(n_truth_bins=n_tr, sparse_bins=True, split_gold_silver=True, seed=23305 + n_tr)
                Ya1, Ya2, Yb1, Yb2 = prob["Ya1"], prob["Ya2"], prob["Yb1"], prob["Yb2"]
                m_a1, m_a2, m_b1, m_b2 = Ya1.shape[0], Ya2.shape[0], Yb1.shape[0], Yb2.shape[0]
                m_3cat = m_a1 + m_b1 + m_b2
                rng = np.random.default_rng(23355 + n_tr)

                # Fail-closed when Level-B templates missing & allow_parametric_fallback=False!
                with self.assertRaises(RuntimeError):
                    s233_xsec.build_full_systematics_matrix_s233(
                        Ya1, Yb1, Yb2, prob["Ba1"], prob["Bb1"], prob["Bb2"],
                        prob["den_tot"], prob["den_box"], prob["den_lead"],
                        Y_cat_a2=Ya2, B_cat_a2=prob["Ba2"], allow_parametric_fallback=False,
                    )

                # Supply 3-cat templates and verify exact 3->4 Cat-A1/A2 conservation (< 1e-13)!
                s_a_tot = np.sum(Ya1, axis=1) + np.sum(Ya2, axis=1)
                s_3cat = np.concatenate([s_a_tot, np.sum(Yb1, axis=1), np.sum(Yb2, axis=1)])
                eig6_3 = rng.normal(0.0, 0.0006, size=(m_3cat, 6)) * s_3cat[:, None]
                adapted = s233_xsec._adapt_template_to_cat_a1_a2(
                    eig6_3, m_a1, m_a2, m_b1, m_b2, np.sum(Ya1, axis=1), np.sum(Ya2, axis=1)
                )
                self.assertEqual(adapted.shape, (m_a1 + m_a2 + m_b1 + m_b2, 6))
                self.assertLess(float(np.max(np.abs((adapted[:m_a1] + adapted[m_a1 : m_a1 + m_a2]) - eig6_3[:m_a1]))), 1e-13)

                tpls = {
                    "CleanAlign_S233": eig6_3,
                    "CleanAlign_24Mod_OOF": 0.0004 * s_3cat,
                    "Align_S123_RotY": 0.0012 * s_3cat,
                    "IFT_LayerEff_DM": np.concatenate([0.003 * s_a_tot, np.zeros(m_b1 + m_b2)]),
                    "Pb_MS_Tail": np.concatenate([0.002 * s_a_tot, -0.001 * np.sum(Yb1, axis=1), np.zeros(m_b2)]),
                    "GSF_Moliere_Shape": np.concatenate([0.0022 * s_a_tot, np.zeros(m_b1 + m_b2)]),
                    "DAF_Clutter_Sens": np.concatenate([0.0020 * s_a_tot, np.zeros(m_b1 + m_b2)]),
                    "ML_Domain_Shift": np.concatenate([0.0025 * s_a_tot, np.zeros(m_b1 + m_b2)]),
                }
                cov = s233_xsec.build_full_systematics_matrix_s233(
                    Ya1, Yb1, Yb2, prob["Ba1"], prob["Bb1"], prob["Bb2"],
                    prob["den_tot"], prob["den_box"], prob["den_lead"],
                    Y_cat_a2=Ya2, B_cat_a2=prob["Ba2"],
                    align_model="M2", halbach_mode="5D",
                    allow_parametric_fallback=False,
                    s233_shifted_templates=tpls, d_mc=prob["d_mc"],
                )
                self.assertTrue(cov["cat_a_split_gold_silver"])
                for sn in s233_xsec.S233_ALL_TRACKING_SYST_NAMES:
                    self.assertIn(sn, cov["s233_injected_systematics"])

                # Explicitly verify ALL 6 CleanAlign_S233_e0..e5 + CleanAlign_24Mod_OOF nuisances!
                nuis_names = {nm for nm, _gp, _v in cov["nuisances"]}
                for ei in range(6):
                    self.assertIn(f"CleanAlign_S233_e{ei}", nuis_names)
                self.assertIn("CleanAlign_24Mod_OOF", nuis_names)
                self.assertIn("GSF_Pb_Moliere", cov["group_impacts_pct"])
                self.assertIn("ML_Domain_Shift", cov["group_impacts_pct"])

                V_sub = cov["V_mu_tot"][np.ix_(cov["active_idx"], cov["active_idx"])]
                self.assertGreater(float(np.min(np.linalg.eigvalsh(V_sub))), 0.0)

                # Exact 6-stratum zero-sum Theta43_Migration (< 1e-14, rank >= 3, Cat-A < 0, Cat-B1 > 0)!
                t43 = [v for _, gp, v in cov["nuisances"] if gp == "Theta43_Migration"]
                self.assertEqual(len(t43), 6)
                self.assertGreaterEqual(int(np.linalg.matrix_rank(np.column_stack(t43))), 3)
                self.assertLess(cov["theta43_max_rel_sum_resid"], 1e-14)
                for v43 in t43:
                    sa = float(np.sum(v43[: m_a1 + m_a2]))
                    sb1 = float(np.sum(v43[m_a1 + m_a2 : m_a1 + m_a2 + m_b1]))
                    if abs(sa) > 1e-12:
                        self.assertLess(sa, 0.0, "Theta43_Migration Cat-A sum must be negative!")
                        self.assertGreater(sb1, 0.0, "Theta43_Migration Cat-B1 sum must be positive!")

                # 6/6 fake-data closure
                f6 = s231_xsec.run_6_fake_data_closures(cov["Y_stack"], cov["B_stack"], cov, d_mc=cov["d_mc_pruned"], device="cpu")
                self.assertTrue(f6["all_6_passed"])

                # KKT toys with lower-bound active-set touches
                toys = s231_xsec.solve_kkt_projected_newton_toys(
                    cov["Y_stack"], cov["B_stack"], cov, n_toys=250, seed=233001, mu_min=1e-6, tol_kkt=1e-8, device="cpu"
                )
                self.assertEqual(toys["n_converged"], 250)
                self.assertGreater(toys["n_toys_touching_lower_bound"], 20)

                # Wiener-SVD A_C exact tilted (< 1e-10 sigma, mean(wiener_weights) > 0.25) AND Poisson (< 0.5 sigma)
                lnE_c = s231_xsec.LOG_E_CENTERS_6 if n_tr == 30 else s231_xsec.LOG_E_CENTERS_7
                lnE_z = (np.tile(lnE_c, 5) - float(np.mean(lnE_c))) / max(float(np.std(lnE_c)), 1e-12)
                mu_tilt = 1.0 + 0.08 * lnE_z[cov["active_idx"]]
                n_obs_tilt = cov["B_stack"] + cov["Y_stack"][:, cov["active_idx"]] @ mu_tilt
                plu_ex = s231_xsec.solve_kkt_projected_newton_toys(
                    cov["Y_stack"], cov["B_stack"], cov, n_toys=1, tol_kkt=1e-12, device="cpu", n_obs_override=n_obs_tilt[None, :]
                )
                wsvd_ex = s231_xsec.run_wiener_svd_unfolding(
                    n_obs_tilt, cov["Y_stack"], cov["B_stack"], cov, mu_plu=plu_ex["mu_hat_all"][:, 0]
                )
                self.assertLess(wsvd_ex["max_pull_vs_plu_sigma"], 1e-10)
                self.assertGreater(float(np.mean(wsvd_ex["wiener_weights"])), 0.25)

                n_obs_p = rng.poisson(n_obs_tilt).astype(np.float64)
                plu_p = s231_xsec.solve_kkt_projected_newton_toys(
                    cov["Y_stack"], cov["B_stack"], cov, n_toys=1, device="cpu", n_obs_override=n_obs_p[None, :]
                )
                wsvd_p = s231_xsec.run_wiener_svd_unfolding(
                    n_obs_p, cov["Y_stack"], cov["B_stack"], cov, mu_plu=plu_p["mu_hat_all"][:, 0]
                )
                self.assertTrue(wsvd_p["agreement_lt_0p5_sigma"])

    def test_06_exact_grl_eraA_5subera_bfake_deflation_and_2526_cr(self) -> None:
        # 1. Exact GRL Era-A sub-era luminosities synced 1:1 across Track 4 & Track 5!
        self.assertAlmostEqual(s233_xsec.ERA_A_SUBERA_LUMI_FB_EXACT["24pre"], 38.7435, places=4)
        self.assertAlmostEqual(s233_xsec.ERA_A_SUBERA_LUMI_FB_EXACT["24post"], 11.3535, places=4)
        self.assertAlmostEqual(s233_xsec.ERA_A_TOTAL_LUMI_FB_EXACT, 186.1753, places=4)
        self.assertAlmostEqual(s233_xsec.ERA_A_TOTAL_LUMI_FB_EXACT, s233_bench.ERA_A_TOTAL_LUMI_FB, places=4)

        counts = {"2022": 165, "2023": 135, "24pre": 176, "24CN": 318, "24post": 52}
        run_rep = {"2022": 9000, "2023": 11500, "24pre": 14500, "24CN": 16200, "24post": 17050}
        runs_a = np.concatenate([np.full(counts[e], run_rep[e], dtype=np.uint32) for e in counts])
        n = int(runs_a.size)
        pq = np.tile(np.array([2.0, 2.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0], dtype=np.float32), (n, 1))
        dat = {
            "uid64": np.arange(1, n + 1, dtype=np.uint64),
            "event_id": np.arange(1, n + 1, dtype=np.int64),
            "is_mc": np.zeros(n, dtype=np.uint8),
            "run": runs_a,
            "dist_coll": np.zeros(n, dtype=np.int32),
            "stream_tag": np.ones(n, dtype=np.uint8),
            "flags_s231": np.full(n, s231_bkg.FLAG_IS_COLL, dtype=np.uint32),
            "t4_valid": np.ones(n, dtype=np.uint8),
            "t3_valid": np.ones(n, dtype=np.uint8),
            "t4_p0": np.full(n, 250.0, dtype=np.float32), "t4_pz0": np.full(n, 250.0, dtype=np.float32),
            "t3_p0": np.full(n, 250.0, dtype=np.float32), "t3_pz0": np.full(n, 250.0, dtype=np.float32),
            "t4_px0": np.zeros(n, dtype=np.float32), "t4_py0": np.zeros(n, dtype=np.float32),
            "t3_px0": np.zeros(n, dtype=np.float32), "t3_py0": np.zeros(n, dtype=np.float32),
            "t4_charge": np.full(n, -1, dtype=np.int8), "t3_charge": np.full(n, -1, dtype=np.int8),
            "t4_r_max_s123": np.full(n, 40.0, dtype=np.float32), "t3_r_max_s123": np.full(n, 40.0, dtype=np.float32),
            "t4_x0": np.zeros(n, dtype=np.float32), "t4_y0": np.zeros(n, dtype=np.float32),
            "t3_x_v2": np.zeros(n, dtype=np.float32), "t3_y_v2": np.zeros(n, dtype=np.float32),
            "t4_x_vn": np.zeros(n, dtype=np.float32), "t4_y_vn": np.zeros(n, dtype=np.float32),
            "t3_x_vn": np.zeros(n, dtype=np.float32), "t3_y_vn": np.zeros(n, dtype=np.float32),
            "t4_hit_set": np.full(n, np.uint32(0x3F << 18), dtype=np.uint32),
            "pmt_q_raw": pq, "pmt_q_fit": pq.copy(), "pmt_status": np.zeros((n, 16), dtype=np.int32),
        }
        sc_d = {
            "f_info": np.where(np.arange(n) % 4 == 0, 0.30, 0.85),
            "p_gsf_qpos": np.full(n, 0.002, dtype=np.float64),
        }
        tot_pred = 846.0
        pred_sub = {
            e: (tot_pred * l / s233_xsec.ERA_A_TOTAL_LUMI_FB_EXACT, 0.06 * tot_pred * l / s233_xsec.ERA_A_TOTAL_LUMI_FB_EXACT)
            for e, l in s233_xsec.ERA_A_SUBERA_LUMI_FB_EXACT.items()
        }
        pred_cat = {
            "Cat-A": (846.0, 42.0), "Cat-A1": (634.0, 32.0), "Cat-A2": (212.0, 12.0),
            "Cat-B1": (1.0, 1.0), "Cat-B2": (1.0, 1.0), "Inclusive_C2": (846.0, 42.0),
        }
        cl = s233_xsec.evaluate_era_a_exact_grl_closure_s233(
            dat, {"blinding_leaked_data_2526": 0}, s231_bkg.S231SchemeRule(scheme="C2"),
            pred_cat, scores_data=sc_d, split_cat_a_gold_silver=True, pred_by_subera_cat_a=pred_sub,
        )
        self.assertTrue(cl["all_5_suberas_within_2sigma"])
        self.assertEqual(cl["n_obs_cat_a1"] + cl["n_obs_cat_a2"], cl["n_obs_cat_a"])
        self.assertLess(cl["subera_chi2_ndof"], 1.0)

        # Negative Era-A regression: run=20000 MUST ABORT!
        dat_bad_25 = {k: v.copy() for k, v in dat.items()}
        dat_bad_25["run"][0] = 20000
        with self.assertRaises(RuntimeError):
            s233_xsec.evaluate_era_a_exact_grl_closure_s233(
                dat_bad_25, {"blinding_leaked_data_2526": 0}, s231_bkg.S231SchemeRule(scheme="C2"), pred_cat
            )

        # 2. Non-vacuous B_fake_sec deflation: rescuing 4ST tracks deflates Cat-B1/B2 fallback AND exercises S233Unified43STBkgEngine.evaluate_b_fake_sec!
        n_fl = 80
        pq_fl = np.tile(np.array([2.0, 2.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0], dtype=np.float32), (n_fl, 1))
        fl_base = {
            "uid64": np.arange(5000, 5000 + n_fl, dtype=np.uint64),
            "event_id": np.arange(1, n_fl + 1, dtype=np.int64),
            "run": np.full(n_fl, 200082, dtype=np.uint32),
            "is_mc": np.ones(n_fl, dtype=np.uint8),
            "dist_coll": np.zeros(n_fl, dtype=np.int32),
            "flags_s231": np.full(n_fl, s231_bkg.FLAG_IS_MC | s231_bkg.FLAG_IS_COLL, dtype=np.uint32),
            "sample_weight": np.full(n_fl, 1.5, dtype=np.float64),
            "t4_valid": (np.arange(n_fl) < 20).astype(np.uint8),  # R0: only 20/80 pass 4ST -> 60 fall into Cat-B1!
            "t3_valid": np.ones(n_fl, dtype=np.uint8),
            "t4_p0": np.full(n_fl, 220.0, dtype=np.float32), "t4_pz0": np.full(n_fl, 220.0, dtype=np.float32),
            "t3_p0": np.full(n_fl, 220.0, dtype=np.float32), "t3_pz0": np.full(n_fl, 220.0, dtype=np.float32),
            "t4_px0": np.zeros(n_fl, dtype=np.float32), "t4_py0": np.zeros(n_fl, dtype=np.float32),
            "t3_px0": np.zeros(n_fl, dtype=np.float32), "t3_py0": np.zeros(n_fl, dtype=np.float32),
            "t4_charge": np.full(n_fl, -1, dtype=np.int8), "t3_charge": np.full(n_fl, -1, dtype=np.int8),
            "t4_r_max_s123": np.full(n_fl, 40.0, dtype=np.float32), "t3_r_max_s123": np.full(n_fl, 40.0, dtype=np.float32),
            "t4_x0": np.zeros(n_fl, dtype=np.float32), "t4_y0": np.zeros(n_fl, dtype=np.float32),
            "t3_x_v2": np.zeros(n_fl, dtype=np.float32), "t3_y_v2": np.zeros(n_fl, dtype=np.float32),
            "t4_x_vn": np.zeros(n_fl, dtype=np.float32), "t4_y_vn": np.zeros(n_fl, dtype=np.float32),
            "t3_x_vn": np.zeros(n_fl, dtype=np.float32), "t3_y_vn": np.zeros(n_fl, dtype=np.float32),
            "t4_hit_set": np.where(np.arange(n_fl) < 20, np.uint32(0x3F << 18), np.uint32(0)),
            "pmt_q_raw": pq_fl, "pmt_q_fit": pq_fl.copy(), "pmt_status": np.zeros((n_fl, 16), dtype=np.int32),
        }
        rule_c2 = s231_bkg.S231SchemeRule(scheme="C2")
        m_fl_r0 = s231_bkg.eval_scheme_masks(fl_base, rule_c2)
        fl_opt = {**fl_base, "t4_valid": (np.arange(n_fl) < 65).astype(np.uint8), "t4_hit_set": np.where(np.arange(n_fl) < 65, np.uint32(0x3F << 18), np.uint32(0))}
        m_fl_opt = s231_bkg.eval_scheme_masks(fl_opt, rule_c2)
        b_fb_r0 = float(np.sum(fl_base["sample_weight"][m_fl_r0["cat_b1"] | m_fl_r0["cat_b2"]]))
        b_fb_opt = float(np.sum(fl_opt["sample_weight"][m_fl_opt["cat_b1"] | m_fl_opt["cat_b2"]]))
        self.assertGreater(b_fb_r0, 80.0)
        self.assertLess(b_fb_opt, 0.30 * b_fb_r0)

        # Exercise S233Unified43STBkgEngine(bundle).evaluate_b_fake_sec directly on 22-24 D1 Data!
        n_dfk = 60
        pq_fk = np.tile(np.array([90.0, 90.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0], dtype=np.float32), (n_dfk, 1))
        pq_fk[30:, 0:2] = 2.0  # 30 W1 prompt CR + 30 D1 low-pz (65 GeV) fake-enriched CR!
        dat_fk = {
            "uid64": np.arange(9000, 9000 + n_dfk, dtype=np.uint64),
            "event_id": np.arange(1, n_dfk + 1, dtype=np.int64),
            "run": np.full(n_dfk, 15000, dtype=np.uint32),
            "is_mc": np.zeros(n_dfk, dtype=np.uint8),
            "stream_tag": np.ones(n_dfk, dtype=np.uint8),
            "dist_coll": np.zeros(n_dfk, dtype=np.int32),
            "flags_s231": np.where(
                np.arange(n_dfk) < 30,
                np.uint32(s231_bkg.FLAG_IS_COLL | s231_bkg.FLAG_IS_W1_PROMPT2H | s231_bkg.FLAG_DOWN_VALID_4ST | s231_bkg.FLAG_DOWN_VALID_3ST | s231_bkg.FLAG_VN0_CAL_VALID_4ST | s231_bkg.FLAG_VN1_CAL_VALID_4ST),
                np.uint32(s231_bkg.FLAG_IS_COLL | s231_bkg.FLAG_DOWN_VALID_4ST | s231_bkg.FLAG_DOWN_VALID_3ST),
            ),
            "sample_weight": np.ones(n_dfk, dtype=np.float64),
            "orig_pz0": np.full(n_dfk, 65.0, dtype=np.float32),
            "t4_valid": np.ones(n_dfk, dtype=np.uint8), "t3_valid": np.ones(n_dfk, dtype=np.uint8),
            "t4_p0": np.full(n_dfk, 65.0, dtype=np.float32), "t4_pz0": np.full(n_dfk, 65.0, dtype=np.float32),
            "t3_p0": np.full(n_dfk, 65.0, dtype=np.float32), "t3_pz0": np.full(n_dfk, 65.0, dtype=np.float32),
            "t4_px0": np.zeros(n_dfk, dtype=np.float32), "t4_py0": np.zeros(n_dfk, dtype=np.float32),
            "t3_px0": np.zeros(n_dfk, dtype=np.float32), "t3_py0": np.zeros(n_dfk, dtype=np.float32),
            "t4_charge": np.full(n_dfk, -1, dtype=np.int8), "t3_charge": np.full(n_dfk, -1, dtype=np.int8),
            "t4_chi2": np.where(np.arange(n_dfk) < 30, 10.0, 90.0).astype(np.float32),
            "t4_ndof": np.full(n_dfk, 12.0, dtype=np.float32), "t4_n_layers": np.full(n_dfk, 12, dtype=np.int32),
            "t3_chi2": np.where(np.arange(n_dfk) < 30, 10.0, 90.0).astype(np.float32),
            "t3_ndof": np.full(n_dfk, 12.0, dtype=np.float32), "t3_n_layers": np.full(n_dfk, 9, dtype=np.int32),
            "t4_r_max_s123": np.full(n_dfk, 40.0, dtype=np.float32), "t3_r_max_s123": np.full(n_dfk, 40.0, dtype=np.float32),
            "t4_x0": np.zeros(n_dfk, dtype=np.float32), "t4_y0": np.zeros(n_dfk, dtype=np.float32),
            "t3_x_v2": np.zeros(n_dfk, dtype=np.float32), "t3_y_v2": np.zeros(n_dfk, dtype=np.float32),
            "t4_x_vn": np.zeros(n_dfk, dtype=np.float32), "t4_y_vn": np.zeros(n_dfk, dtype=np.float32),
            "t3_x_vn": np.zeros(n_dfk, dtype=np.float32), "t3_y_vn": np.zeros(n_dfk, dtype=np.float32),
            "t4_hit_set": np.full(n_dfk, np.uint32(0x3F << 18), dtype=np.uint32),
            "dt0_4st": np.zeros(n_dfk, dtype=np.float32), "dt1_4st": np.zeros(n_dfk, dtype=np.float32),
            "dt0_3st": np.zeros(n_dfk, dtype=np.float32), "dt1_3st": np.zeros(n_dfk, dtype=np.float32),
            "t0_down_4st": np.zeros(n_dfk, dtype=np.float32), "t0_down_3st": np.zeros(n_dfk, dtype=np.float32),
            "pmt_q_raw": pq_fk, "pmt_q_fit": pq_fk.copy(), "pmt_status": np.zeros((n_dfk, 16), dtype=np.int32),
        }
        eng_fk = s233_xsec.S233Unified43STBkgEngine({"manifest": {"blinding_leaked_data_2526": 0}, "samples": {"data": dat_fk}, "scores": {}, "calib": {}, "bcid_ledger": {}})
        res_fk = eng_fk.evaluate_b_fake_sec(rule_c2, "Total", n_cand_sr=200.0)
        self.assertEqual(res_fk.name, "B_fake_sec")
        self.assertTrue(math.isfinite(float(res_fk.total_yield)))
        self.assertGreaterEqual(float(res_fk.total_yield), 0.0)

        # 3. Same-z-plane 2025-2026 CR closure: aligned PASS, misaligned dz=-25.4 mm FAIL, stream_tag==1 / missing ABORT!
        ncr = 240
        ty_slice = np.linspace(-0.022, 0.022, 80, dtype=np.float64)
        ty = np.tile(ty_slice, 3)
        half_sym = np.where((np.arange(40) % 2) == 0, 1.0, -1.0)
        even_240 = np.tile(np.concatenate([half_sym, half_sym[::-1]]), 3)
        p_half = np.linspace(60.0, 260.0, 40, dtype=np.float64)
        p3 = np.tile(np.concatenate([p_half, p_half[::-1]]), 3)
        z0_4 = np.full(ncr, -1885.0, dtype=np.float64)
        y_v2_3 = np.tile(np.linspace(-18.0, 18.0, 80, dtype=np.float64), 3)
        y_at_z4 = y_v2_3 + ty * (z0_4 - s231_bkg.Z_IFT_MM)
        cr = {
            "is_mc": np.zeros(ncr, dtype=np.uint8),
            "run": np.concatenate([np.full(80, 19500), np.full(80, 20000), np.full(80, 22200)]).astype(np.uint32),
            "dist_coll": np.zeros(ncr, dtype=np.int32),
            "stream_tag": np.concatenate([np.full(80, 2), np.full(80, 3), np.full(80, 2)]).astype(np.uint8),
            "flags_s231": np.full(
                ncr,
                s231_bkg.FLAG_IS_COLL | s231_bkg.FLAG_IS_W1_PROMPT2H | s231_bkg.FLAG_DOWN_VALID_4ST
                | s231_bkg.FLAG_DOWN_VALID_3ST | s231_bkg.FLAG_VN0_CAL_VALID_4ST | s231_bkg.FLAG_VN1_CAL_VALID_4ST,
                dtype=np.uint32,
            ),
            "pmt_q_raw": np.full((ncr, 16), 95.0, dtype=np.float32),
            "pmt_status": np.zeros((ncr, 16), dtype=np.int32),
            "t0_down_4st": np.zeros(ncr, dtype=np.float32), "t0_down_3st": np.zeros(ncr, dtype=np.float32),
            "dt0_4st": np.zeros(ncr, dtype=np.float32), "dt1_4st": np.zeros(ncr, dtype=np.float32),
            "dt0_3st": np.zeros(ncr, dtype=np.float32), "dt1_3st": np.zeros(ncr, dtype=np.float32),
            "t3_valid": np.ones(ncr, dtype=np.uint8), "t4_valid": np.ones(ncr, dtype=np.uint8),
            "t3_r_max_s123": np.full(ncr, 40.0, dtype=np.float32), "t4_r_max_s123": np.full(ncr, 40.0, dtype=np.float32),
            "t3_p0": p3.astype(np.float32), "t3_pz0": p3.astype(np.float32), "t3_py0": (p3 * ty).astype(np.float32),
            "t3_charge": np.ones(ncr, dtype=np.int8),
            "t4_p0": (p3 + 0.15 * even_240).astype(np.float32), "t4_pz0": p3.astype(np.float32), "t4_py0": (p3 * ty).astype(np.float32),
            "t4_charge": np.ones(ncr, dtype=np.int8),
            "t3_x_v2": np.zeros(ncr, dtype=np.float32), "t3_y_v2": y_v2_3.astype(np.float32),
            "t4_y0": (y_at_z4 + 0.05 * even_240).astype(np.float32), "t4_z0": z0_4.astype(np.float32),
            "t3_n_layers": np.full(ncr, 9, dtype=np.int32), "t3_chi2": np.full(ncr, 10.0, dtype=np.float32),
            "t3_ndof": np.full(ncr, 12.0, dtype=np.float32), "n_clusters0": np.full(ncr, 6, dtype=np.int32),
        }
        cr_ok = s233_xsec.evaluate_2526_cr_alignment_closure_s233(cr, {"blinding_leaked_data_2526": 0})
        self.assertTrue(cr_ok["gate_b4_passed"])
        self.assertTrue(cr_ok["gate_b4_physical_passed"])
        cr_mis = {**cr, "t4_y0": (y_at_z4 - 25.4 * ty + 0.05 * even_240).astype(np.float32)}
        self.assertFalse(s233_xsec.evaluate_2526_cr_alignment_closure_s233(cr_mis, {"blinding_leaked_data_2526": 0})["gate_b4_physical_passed"])

        cr_st1 = {**cr, "stream_tag": np.ones(ncr, dtype=np.uint8)}
        with self.assertRaises(RuntimeError):
            s233_xsec.evaluate_2526_cr_alignment_closure_s233(cr_st1, {"blinding_leaked_data_2526": 0})
        cr_nost = {k: v for k, v in cr.items() if k != "stream_tag"}
        with self.assertRaises(RuntimeError):
            s233_xsec.evaluate_2526_cr_alignment_closure_s233(cr_nost, {"blinding_leaked_data_2526": 0})

    def test_07_e2e_reintegrate_loaders_cat_h_and_fail_closed_gate_f(self) -> None:
        # 1. End-to-end reintegrate_scheme_s233 across R0, M8-Math, M9-Hybrid, M10-Opt (with Data + Calo-Veto!)
        n_g = 350
        tbin35 = np.arange(n_g, dtype=np.int32) % 35
        iy_g = tbin35 // 7
        ie_g = tbin35 % 7
        tbin30 = (iy_g * 6 + np.where(ie_g <= 3, ie_g, ie_g - 1)).astype(np.int32)
        p_map = np.array([160.0, 360.0, 640.0, 1100.0, 1100.0, 450.0, 160.0])
        q_map = np.array([-1, -1, -1, -1, +1, +1, +1], dtype=np.int8)
        r_rel_map = np.array([150.0, 105.0, 82.0, 55.0, 20.0])
        p0_g = p_map[ie_g].astype(np.float32)
        q_g = q_map[ie_g]
        y_los = 480000.0 * math.tan(-160.0e-6) - 12.0
        y_vn_g = (y_los + r_rel_map[iy_g]).astype(np.float32)
        pq_sr = np.tile(np.array([2.0, 2.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0], dtype=np.float32), (n_g, 1))

        gn = {
            "uid64": np.arange(10_000, 10_000 + n_g, dtype=np.uint64),
            "event_id": np.arange(1, n_g + 1, dtype=np.int64),
            "run": np.full(n_g, 200082, dtype=np.uint32),
            "dataset_id": np.full(n_g, 1001, dtype=np.uint16),
            "is_mc": np.ones(n_g, dtype=np.uint8),
            "sample_kind": np.full(n_g, s231_bkg.SAMPLE_GENIE_NOM, dtype=np.uint8),
            "genie_class_2comp": np.full(n_g, s231_bkg.GENIE_FID_SIG, dtype=np.uint8),
            "era_id": np.zeros(n_g, dtype=np.int32),
            "period_id": np.zeros(n_g, dtype=np.int32),
            "crossing_angle": np.full(n_g, -160.0, dtype=np.float32),
            "flags_s231": np.full(n_g, s231_bkg.FLAG_IS_MC | s231_bkg.FLAG_IS_COLL, dtype=np.uint32),
            "dist_coll": np.zeros(n_g, dtype=np.int32),
            "sample_weight": np.full(n_g, 2.5, dtype=np.float64),
            "truth_bin35": tbin35, "truth_bin30": tbin30,
            "truth_nu_pdg": np.where(q_g < 0, 14, -14).astype(np.int32),
            "t4_t_pdg": np.where(q_g < 0, 13, -13).astype(np.int32),
            "t4_valid": ((np.arange(n_g) % 5) != 0).astype(np.uint8),
            "t3_valid": np.ones(n_g, dtype=np.uint8),
            "t4_p0": p0_g, "t4_pz0": p0_g, "t3_p0": p0_g, "t3_pz0": p0_g,
            "t4_px0": np.zeros(n_g, dtype=np.float32), "t4_py0": np.zeros(n_g, dtype=np.float32),
            "t3_px0": np.zeros(n_g, dtype=np.float32), "t3_py0": np.zeros(n_g, dtype=np.float32),
            "t4_charge": q_g, "t3_charge": q_g,
            "t4_r_max_s123": np.full(n_g, 50.0, dtype=np.float32), "t3_r_max_s123": np.full(n_g, 50.0, dtype=np.float32),
            "t4_x0": np.zeros(n_g, dtype=np.float32), "t4_y0": np.zeros(n_g, dtype=np.float32),
            "t4_z0": np.full(n_g, -1885.0, dtype=np.float32),
            "t3_x_v2": np.zeros(n_g, dtype=np.float32), "t3_y_v2": np.zeros(n_g, dtype=np.float32),
            "t4_x_vn": np.zeros(n_g, dtype=np.float32), "t4_y_vn": y_vn_g,
            "t4_x_v1": np.zeros(n_g, dtype=np.float32), "t4_y_v1": y_vn_g,
            "t3_x_vn": np.zeros(n_g, dtype=np.float32), "t3_y_vn": y_vn_g,
            "t3_x_v1": np.zeros(n_g, dtype=np.float32), "t3_y_v1": y_vn_g,
            "t4_hit_set": np.full(n_g, np.uint32(0x3F << 18), dtype=np.uint32),
            "n_clusters0": np.full(n_g, 15, dtype=np.int32),
            "calo_e_em_gev": np.where((np.arange(n_g) % 17) == 0, 0.40 * p0_g, 1.5).astype(np.float32),
            "pmt_q_raw": pq_sr, "pmt_q_fit": pq_sr.copy(), "pmt_status": np.zeros((n_g, 16), dtype=np.int32),
        }

        # Include Era-A real Data stream (run=15000, stream_tag=1) to verify E2E Era-A closure + Cat-H conservation!
        n_d = 35
        dat_e2e = {
            k: (v[:n_d].copy() if isinstance(v, np.ndarray) and v.shape[0] == n_g else v)
            for k, v in gn.items()
        }
        dat_e2e["uid64"] = np.arange(50_000, 50_000 + n_d, dtype=np.uint64)
        dat_e2e["run"] = np.full(n_d, 15000, dtype=np.uint32)
        dat_e2e["is_mc"] = np.zeros(n_d, dtype=np.uint8)
        dat_e2e["stream_tag"] = np.ones(n_d, dtype=np.uint8)
        dat_e2e["flags_s231"] = np.full(n_d, s231_bkg.FLAG_IS_COLL, dtype=np.uint32)

        td_json = {"totals": {"bin30": [100.0] * 30, "bin35": [100.0] * 35}}
        bcid_ledger = {
            "n_tap16_coll": 5_000_000,
            "n_tap16_empty": 4_000_000,
            "n_tap16_unp_b1": 500_000,
            "n_tap16_unp_b2": 500_000,
        }
        bundle = {
            "manifest": {"blinding_leaked_data_2526": 0},
            "samples": {"genie": gn, "data": dat_e2e},
            "scores": {}, "calib": {}, "truth_denoms": td_json, "bcid_ledger": bcid_ledger,
        }
        cat_opt = np.where((np.arange(n_g) % 10) == 0, 2, 1).astype(np.int8)
        f_info_g = np.where((np.arange(n_g) % 4) == 0, 0.30, 0.85)
        p_gsf_g = np.where(q_g > 0, 0.996, 0.004)
        ov_gn = {
            "uid64": gn["uid64"], "run": gn["run"], "event_id": gn["event_id"],
            "blinding_leaked_data_2526": np.uint64(0), "data_2526_sr_rows": np.uint64(0),
            "m8_valid": np.ones(n_g, dtype=np.uint8), "m8_p0": gn["t4_p0"], "m8_pz0": gn["t4_pz0"],
            "m9_valid": np.ones(n_g, dtype=np.uint8), "m9_p0": gn["t4_p0"], "m9_pz0": gn["t4_pz0"],
            "m8_kappa_gsf": (q_g / np.maximum(gn["t4_p0"], 1.0)).astype(np.float64),
            "m8_sigma_kappa_gsf": np.full(n_g, 1.0e-4, dtype=np.float64),
            "m9_kappa_gsf": (q_g / np.maximum(gn["t4_p0"], 1.0)).astype(np.float64),
            "m9_sigma_kappa_gsf": np.full(n_g, 1.0e-4, dtype=np.float64),
            "p_gsf_qpos": p_gsf_g, "f_info": f_info_g,
            "scheme_C2_cat_id": cat_opt,
        }
        ov_dat = {
            "uid64": dat_e2e["uid64"], "run": dat_e2e["run"], "event_id": dat_e2e["event_id"],
            "is_mc": dat_e2e["is_mc"], "stream_tag": dat_e2e["stream_tag"],
            "blinding_leaked_data_2526": np.uint64(0), "data_2526_sr_rows": np.uint64(0),
            "m8_valid": np.ones(n_d, dtype=np.uint8), "m8_p0": dat_e2e["t4_p0"], "m8_pz0": dat_e2e["t4_pz0"],
            "m9_valid": np.ones(n_d, dtype=np.uint8), "m9_p0": dat_e2e["t4_p0"], "m9_pz0": dat_e2e["t4_pz0"],
            "p_gsf_qpos": p_gsf_g[:n_d], "f_info": f_info_g[:n_d],
            "scheme_C2_cat_id": np.ones(n_d, dtype=np.int8),
        }

        # Round-trip load_s233_overlay_npz & load_s233_syst_templates_npz (incl. fail-closed blinding abort!)
        with tempfile.TemporaryDirectory() as td:
            ov_p = Path(td) / "ov_gn.npz"
            s233_bench.write_npz_atomic(ov_p, ov_gn)
            ov_loaded = s233_xsec.load_s233_overlay_npz(ov_p)
            self.assertTrue(np.array_equal(ov_loaded["uid64"], ov_gn["uid64"]))

            tpl_bad = Path(td) / "syst_bad.npz"
            np.savez_compressed(tpl_bad, **{"35__GSF_Moliere_Shape": np.zeros(105, dtype=np.float64)})
            with self.assertRaises(RuntimeError):
                s233_xsec.load_s233_syst_templates_npz(tpl_bad)

            tpl_ok = Path(td) / "syst_ok.npz"
            np.savez_compressed(
                tpl_ok,
                blinding_leaked_data_2526=np.uint64(0),
                data_2526_sr_rows=np.uint64(0),
                **{"35__GSF_Moliere_Shape": np.zeros(105, dtype=np.float64)},
            )
            loaded_tpl = s233_xsec.load_s233_syst_templates_npz(tpl_ok)
            self.assertIn("GSF_Moliere_Shape", loaded_tpl[35])

        # Missing bkg MC overlay fail-closed abort when bkg sample present in bundle!
        bundle_with_nh = {**bundle, "samples": {**bundle["samples"], "nh": gn}}
        with self.assertRaises(RuntimeError):
            s233_xsec.reintegrate_scheme_s233(
                bundle_with_nh, {"genie": ov_gn, "data": ov_dat}, scheme_tag="M10-Opt",
                n_toys=10, device="cpu", verify_frozen_timing=False, allow_parametric_systs=True,
            )

        res_r0 = s233_xsec.reintegrate_scheme_s233(bundle, None, scheme_tag="R0", n_toys=15, device="cpu", verify_frozen_timing=False)
        res_m8 = s233_xsec.reintegrate_scheme_s233(bundle, {"genie": ov_gn, "data": ov_dat}, scheme_tag="M8-Math", n_toys=15, device="cpu", verify_frozen_timing=False, allow_parametric_systs=True)
        res_m9 = s233_xsec.reintegrate_scheme_s233(bundle, {"genie": ov_gn, "data": ov_dat}, scheme_tag="M9-Hybrid", n_toys=15, device="cpu", verify_frozen_timing=False, allow_parametric_systs=True)
        res_m10 = s233_xsec.reintegrate_scheme_s233(bundle, {"genie": ov_gn, "data": ov_dat}, scheme_tag="M10-Opt", n_toys=15, device="cpu", verify_frozen_timing=False, allow_parametric_systs=True, m10_apply_calo_veto_in_unfolding=True)

        self.assertNotIn("ML_Domain_Shift", res_m8["xsec_35bin"]["matrix_M1M2_Cons5D"]["M2_5D"]["s233_injected_systematics"])
        self.assertIn("ML_Domain_Shift", res_m9["xsec_35bin"]["matrix_M1M2_Cons5D"]["M2_5D"]["s233_injected_systematics"])
        self.assertTrue(res_m10["xsec_35bin"]["cat_a_split_gold_silver"])
        self.assertTrue(res_m10["xsec_35bin"]["m10_calo_veto_applied"])
        self.assertIn("Cat-A1_Gold", res_m10["xsec_35bin"]["signal_yields_by_cat"])
        self.assertIn("Cat-A2_Silver", res_m10["xsec_35bin"]["signal_yields_by_cat"])
        self.assertGreater(res_m10["xsec_35bin"]["signal_yields_by_cat"]["Cat-H_HadronTagged"], 0.0)
        self.assertGreater(
            res_m10["xsec_35bin"]["signal_yields_by_cat"]["Cat-A"] + res_m10["xsec_35bin"]["signal_yields_by_cat"]["Cat-H_HadronTagged"],
            res_r0["xsec_35bin"]["signal_yields_by_cat"]["Cat-A"],
        )
        # Verify lossless Era-A Cat-A1 + Cat-A2 + Cat-H + Cat-B1 + Cat-B2 == n_obs_2224 AND finite Cat-H pred!
        era_a_cl = res_m10["xsec_35bin"]["era_a_2224_closure"]
        self.assertEqual(
            era_a_cl["n_obs_cat_a1"] + era_a_cl["n_obs_cat_a2"] + era_a_cl["n_obs_cat_h"] + era_a_cl["n_obs_cat_b1"] + era_a_cl["n_obs_cat_b2"],
            era_a_cl["n_obs_2224"],
        )
        self.assertTrue(math.isfinite(float(era_a_cl["categories"]["Cat-H"]["pred_sb"])))
        self.assertGreater(float(era_a_cl["categories"]["Cat-H"]["pred_sb"]), 0.0)
        self.assertTrue(res_m10["xsec_35bin"]["wiener_svd"]["agreement_lt_1e12_sigma"])

        # 2. Fail-closed Gate F: verify ZERO frozen Stage 231/232 files OR root CMakeLists.txt modified (staged OR unstaged!)
        git_diff = subprocess.run(
            ["git", "diff", "HEAD", "--name-only"],
            cwd=str(REPO_DIR), capture_output=True, text=True, check=False,
        )
        self.assertEqual(git_diff.returncode, 0, f"GATE F: git diff HEAD failed: {git_diff.stderr}")
        git_stat = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(REPO_DIR), capture_output=True, text=True, check=False,
        )
        self.assertEqual(git_stat.returncode, 0, f"GATE F: git status failed: {git_stat.stderr}")

        touched: set[str] = {ln.strip() for ln in git_diff.stdout.splitlines() if ln.strip()}
        for ln in git_stat.stdout.splitlines():
            if len(ln) >= 4 and not ln.startswith("??"):
                raw_p = ln[3:].strip()
                if " -> " in raw_p:
                    old_p, new_p = raw_p.split(" -> ", 1)
                    touched.add(old_p.strip())
                    touched.add(new_p.strip())
                else:
                    touched.add(raw_p)
        frozen_patterns = ("s231_", "s232_", "S231", "S232", "stage231", "stage232")
        frozen_hits = [
            f for f in sorted(touched)
            if f == "AnalysisZipFramework/CMakeLists.txt" or any(pat in f for pat in frozen_patterns)
        ]
        self.assertEqual(frozen_hits, [], f"GATE F VIOLATION: modified frozen S231/S232/CMakeLists files: {frozen_hits}")

    def test_08_all_10_pngs_and_8_tsvs_subprocess_cli_on_real_track14_schemas(self) -> None:
        # Exact Track 1 `s233_4way_align_benchmark.json` (`matrix[era][cfg]`) + `s233_ift_align_params.json`!
        align_4way = {
            "blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0, "n_sr_events_in_align_fit": 0,
            "matrix": {
                "2022": {
                    "official": {"tz_s_eiv_mm": -25.1, "err_tz_s_eiv_mm": 0.4, "dqop_dty4_p100_gev_inv_rad": 0.032, "err_dqop_dty4_p100": 0.001, "iqr68_all_um": 318.0, "iqr68_wide_um": 520.0, "rx_res_mrad": 8.0, "ry_res_mrad": 68.0},
                    "oscar": {"tz_s_eiv_mm": -26.2, "err_tz_s_eiv_mm": 0.4, "dqop_dty4_p100_gev_inv_rad": 0.032, "err_dqop_dty4_p100": 0.001, "iqr68_all_um": 295.0, "iqr68_wide_um": 540.0, "rx_res_mrad": 4.0, "ry_res_mrad": 12.0},
                    "s232": {"tz_s_eiv_mm": 0.8, "err_tz_s_eiv_mm": 0.3, "dqop_dty4_p100_gev_inv_rad": -0.001, "err_dqop_dty4_p100": 0.0005, "iqr68_all_um": 314.7, "iqr68_wide_um": 340.0, "rx_res_mrad": 5.0, "ry_res_mrad": 12.0},
                    "s233": {"tz_s_eiv_mm": 0.2, "err_tz_s_eiv_mm": 0.2, "dqop_dty4_p100_gev_inv_rad": 0.0004, "err_dqop_dty4_p100": 0.0004, "iqr68_all_um": 131.0, "iqr68_wide_um": 140.0, "rx_res_mrad": 1.2, "ry_res_mrad": 2.1},
                },
                "2023": {
                    "official": {"tz_s_eiv_mm": -26.4, "err_tz_s_eiv_mm": 0.4, "dqop_dty4_p100_gev_inv_rad": 0.033, "err_dqop_dty4_p100": 0.001, "iqr68_all_um": 240.0, "iqr68_wide_um": 510.0, "rx_res_mrad": 6.0, "ry_res_mrad": 72.0},
                    "oscar": {"tz_s_eiv_mm": -26.7, "err_tz_s_eiv_mm": 0.4, "dqop_dty4_p100_gev_inv_rad": 0.033, "err_dqop_dty4_p100": 0.001, "iqr68_all_um": 215.0, "iqr68_wide_um": 530.0, "rx_res_mrad": 3.0, "ry_res_mrad": 10.0},
                    "s232": {"tz_s_eiv_mm": 0.6, "err_tz_s_eiv_mm": 0.3, "dqop_dty4_p100_gev_inv_rad": -0.001, "err_dqop_dty4_p100": 0.0005, "iqr68_all_um": 148.0, "iqr68_wide_um": 175.0, "rx_res_mrad": 8.0, "ry_res_mrad": 42.9},
                    "s233": {"tz_s_eiv_mm": -0.1, "err_tz_s_eiv_mm": 0.2, "dqop_dty4_p100_gev_inv_rad": -0.0003, "err_dqop_dty4_p100": 0.0004, "iqr68_all_um": 128.0, "iqr68_wide_um": 135.0, "rx_res_mrad": 0.9, "ry_res_mrad": 1.8},
                },
                "2024": {
                    "official": {"tz_s_eiv_mm": -26.8, "err_tz_s_eiv_mm": 0.4, "dqop_dty4_p100_gev_inv_rad": 0.031, "err_dqop_dty4_p100": 0.001, "iqr68_all_um": 230.0, "iqr68_wide_um": 495.0, "rx_res_mrad": 5.0, "ry_res_mrad": 74.0},
                    "oscar": {"tz_s_eiv_mm": -26.9, "err_tz_s_eiv_mm": 0.4, "dqop_dty4_p100_gev_inv_rad": 0.0326, "err_dqop_dty4_p100": 0.001, "iqr68_all_um": 205.0, "iqr68_wide_um": 534.0, "rx_res_mrad": 2.0, "ry_res_mrad": 9.0},
                    "s232": {"tz_s_eiv_mm": 0.5, "err_tz_s_eiv_mm": 0.3, "dqop_dty4_p100_gev_inv_rad": -0.001, "err_dqop_dty4_p100": 0.0005, "iqr68_all_um": 142.0, "iqr68_wide_um": 168.0, "rx_res_mrad": -31.9, "ry_res_mrad": 49.0},
                    "s233": {"tz_s_eiv_mm": 0.1, "err_tz_s_eiv_mm": 0.2, "dqop_dty4_p100_gev_inv_rad": 0.0002, "err_dqop_dty4_p100": 0.0004, "iqr68_all_um": 125.0, "iqr68_wide_um": 132.0, "rx_res_mrad": 0.8, "ry_res_mrad": 1.5},
                },
            },
        }
        # Real Track-1 `s233_ift_align_params.json` schema (`eb_fit["per_module"]` + `oof_2fold`)!
        align_params = {
            "blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0, "n_sr_events_in_align_fit": 0,
            "era_fits": {
                "2022": {
                    "module_24_eb": {
                        "eb_fit": {
                            "iqr68_pre_um": 314.7, "iqr68_post_um": 131.0,
                            "per_module": [
                                {"mod24": i, "med_res_pre_um": 240.0 * math.sin(0.5 * i), "med_res_post_um": 18.0 * math.sin(0.5 * i)}
                                for i in range(24)
                            ],
                        },
                        "oof_2fold": {"oof_pre_um": 314.7, "oof_post_um": 131.0},
                    }
                }
            },
        }
        # Exact Track-4 `s233_ablation_10method.json` keys!
        m10_names = ("Fwd", "Bwd", "Bi", "M7", "M8a", "M8b", "M8c", "M9a", "M9b", "M9c")
        ab10 = {
            "blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0,
            "models": {
                nm: {
                    "eff_all_pct": 55.0 + 4.0 * i,
                    "eff_nc0_gt100_pct": 50.0 + 4.8 * i,
                    "wrong_bc_nc0_gt100_pct": max(0.45, 3.8 - 0.36 * i),
                    "q95_gt2tev_pct": max(16.2, 26.0 - 1.05 * i),
                    "p_misid_gt1tev_pct": max(0.12, 0.48 - 0.038 * i),
                    "primary_mu_misid_gt1tev_pct": max(0.003, 0.08 - 0.008 * i),
                }
                for i, nm in enumerate(m10_names)
            },
        }
        # Exact Track-4 `s233_ml_hit_metrics.json` nested schema (incl. `n_pos` on BOTH m9a & m9b!)
        ml_p = {
            "blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0,
            "n_eraA_sr_in_train_or_coral": 0, "n_2526_sr_in_train_or_coral": 0,
            "used_eraA_sr_in_optimization": False,
            "m9a_xgboost_ctx14": {
                "metrics_oof": {
                    "per_class": {
                        "Signal_mu": {"roc_auc_ovr": 0.945, "n_pos": 1420},
                        "DIS_Hadron": {"roc_auc_ovr": 0.918, "n_pos": 2850},
                        "EM_Conv": {"roc_auc_ovr": 0.931, "n_pos": 3610},
                        "Delta_Ray": {"roc_auc_ovr": 0.905, "n_pos": 1140},
                        "Pb_Albedo_Noise": {"roc_auc_ovr": 0.962, "n_pos": 980},
                    }
                },
                "treeshap_ranking": [
                    {"rank": i + 1, "feature": f, "mean_abs_shap_signal_muon": 0.35 - 0.02 * i}
                    for i, f in enumerate(s233_xsec.S233_TIER1_CONTEXT14_FEATURES[:8])
                ],
            },
            "m9b_seedformer_ctx14": {
                "n_params": 153221,
                "metrics_oof": {
                    "per_class": {
                        "Signal_mu": {"roc_auc_ovr": 0.989, "n_pos": 1420},
                        "DIS_Hadron": {"roc_auc_ovr": 0.955, "n_pos": 2850},
                        "EM_Conv": {"roc_auc_ovr": 0.968, "n_pos": 3610},
                        "Delta_Ray": {"roc_auc_ovr": 0.941, "n_pos": 1140},
                        "Pb_Albedo_Noise": {"roc_auc_ovr": 0.981, "n_pos": 980},
                    }
                },
                "guo_calibration": {
                    "temperature_star": 1.18, "ece_post_heldout": 0.008,
                    "reliability_bins_post": [
                        {"mean_pred": x, "emp_pos": x + 0.004 * (0.5 - x)} for x in (0.1, 0.3, 0.5, 0.7, 0.9)
                    ],
                },
            },
        }
        # Exact Track-4 `s233_frozen_working_point.json` schema (`frozen_wp` + `gamma_scan_points`)!
        wp_p = {
            "blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0, "used_eraA_sr_in_optimization": False,
            "frozen_wp": {"ml_gamma": 0.75},
            "gamma_scan_points": [
                {"gamma": g, "eff_nc0_gt100_pct": 91.0 + 2.2 * g, "wrong_bc_nc0_gt100_pct": 0.72 - 0.22 * g}
                for g in (0.0, 0.25, 0.50, 0.75, 1.0)
            ],
        }
        # Exact Track-4 `s233_gate2_and_rad_cr.json` schema (`gate2b_radiative_cr`, `w1_nc0_gt100`, `ml_logodds`)!
        gate2_p = {
            "blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0,
            "variables": {
                "chi2_int_red": {"ks_stat": 0.022, "auc": 0.495},
                "z_kappa_exact": {"ks_stat": 0.028, "auc": 0.502},
                "z_nonbend": {"ks_stat": 0.031, "auc": 0.498},
                "chi2_kink_gsf": {"ks_stat": 0.025, "auc": 0.504},
                "n_eff": {"ks_stat": 0.019, "auc": 0.501},
                "ln_bf_gsf": {"ks_stat": 0.027, "auc": 0.506},
                "dlnl_12": {"ks_stat": 0.030, "auc": 0.497},
                "ml_logodds": {"ks_stat": 0.035, "auc": 0.508},
            },
            "gate2b_radiative_cr": {
                "w1_nc0_gt50": {"eff_data_pct": 94.2, "eff_data_ci68_pct": [93.1, 95.1], "eff_mc_pct": 94.8, "rms_z_kappa": 1.01},
                "w1_nc0_gt100": {"eff_data_pct": 91.5, "eff_data_ci68_pct": [89.8, 93.0], "eff_mc_pct": 92.1, "rms_z_kappa": 1.03},
            },
        }
        bkg_r0 = {"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0, "totals_by_category": {c: {"yield": 5.0 + i, "ul90": 7.0 + i, "ul95": 8.0 + i} for i, c in enumerate(s233_plots.BKG_9_ORDER)}}
        bkg_opt = {
            "blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0,
            "totals_by_category": {c: {"yield": 3.0 + 0.5 * i, "ul90": 4.5 + 0.5 * i, "ul95": 5.5 + 0.5 * i} for i, c in enumerate(s233_plots.BKG_9_ORDER)},
            "vr_closure": {"regions": {"VR1_SubA": {"ratio_obs_pred": 0.96}, "VR1_SubB": {"ratio_obs_pred": 1.03}, "VR2": {"ratio_obs_pred": 0.98}}},
        }
        cr_r0 = {"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0, "slices": {"2025_D2": {"n_4st_cr": 1800, "dy_dty_mm": -15.5, "dy_dty_err_mm": 0.2, "dqop_dty_gev_inv_per_rad": 0.016, "dqop_dty_err": 0.0005}}}
        cr_opt = {"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0, "slices": {"2025_D2": {"n_4st_cr": 1800, "dy_dty_mm": 0.2, "dy_dty_err_mm": 0.2, "dqop_dty_gev_inv_per_rad": -0.0002, "dqop_dty_err": 0.0004}}}
        master_p = {
            "blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0,
            "by_scheme": {
                "R0": {
                    "b_fake_sec_yield": 91.1, "total_background_yield": 295.5,
                    "m2_5d_35bin_stat_pct": 3.21, "m2_5d_35bin_tot_pct": 5.17, "m2_5d_35bin_cond_M": 2.51,
                    "m2_5d_30bin_tot_pct": 5.29, "wiener_35_max_pull_sigma": 6e-13,
                    "ew_ratios_35bin_m2_5d": {"gt1000_GeV": {"tot_rel_pct": 15.27}},
                    "group_impacts_35bin_m2_5d": {"Alignment": 0.60, "Background": 1.85, "Flux": 1.50, "Geant4": 0.51, "MC_Stat": 0.39},
                    "cr_2526_alignment_closure": cr_r0,
                },
                "M10-Opt": {
                    "b_fake_sec_yield": 43.2, "total_background_yield": 244.0,
                    "m2_5d_35bin_stat_pct": 3.16, "m2_5d_35bin_tot_pct": 4.92, "m2_5d_35bin_cond_M": 2.42,
                    "m2_5d_30bin_tot_pct": 4.98, "wiener_35_max_pull_sigma": 4e-13,
                    "ew_ratios_35bin_m2_5d": {"gt1000_GeV": {"tot_rel_pct": 13.85}},
                    "group_impacts_35bin_m2_5d": {"Alignment": 0.02, "Background": 1.38, "Flux": 1.50, "Geant4": 0.34, "GSF_Pb_Moliere": 0.09, "ML_Domain_Shift": 0.11, "MC_Stat": 0.37},
                    "cr_2526_alignment_closure": cr_opt,
                },
            },
        }
        xsec35_opt = {
            "blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0,
            "matrix_M1M2_Cons5D": {"M2_5D": {"cond_M": 2.42, "rel_xsec_tot_pct": 4.92}},
            "wiener_svd": {"pulls_vs_plu_sigma": [0.0] * 35},
            "cr_2526_alignment_closure": cr_opt,
            "calo_over_p_hadron_study": {
                "blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0,
                "thresh_cat_h": 0.25, "max_p_gev_brem_guard": 1500.0,
                "genie_cc_numu": {"frac_gt_0p10": 0.007, "frac_gt_0p20": 0.003, "frac_gt_thresh": 0.002, "p_misid_gt1tev_before_pct": 0.28, "p_misid_gt1tev_after_cat_h_pct": 0.11},
                "nh_throughgoing": {"frac_gt_0p10": 0.676, "frac_gt_0p20": 0.558, "frac_gt_thresh": 0.512},
                "cr_prompt_closure": {
                    "data_cr_prompt": {"frac_gt_0p10": 0.005, "frac_gt_0p20": 0.002, "frac_gt_thresh": 0.002, "pass_rate_pct": 99.8},
                    "fluka_cr_prompt": {"frac_gt_0p10": 0.002, "frac_gt_0p20": 0.001, "frac_gt_thresh": 0.001, "pass_rate_pct": 99.9},
                },
            },
            "era_a_2224_closure": {
                "blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0,
                "by_subera": {
                    e: {"lumi_fb_exact": l, "n_obs_cat_a": int(round(4.6 * l)), "pred_cat_a": 4.5 * l, "sigma_cat_a": 0.35 * l, "pull_cat_a_sigma": 0.4 - 0.15 * i, "f_4_given_3_data": 0.89}
                    for i, (e, l) in enumerate(s233_xsec.ERA_A_SUBERA_LUMI_FB_EXACT.items())
                },
                "categories": {
                    "Cat-A1": {"n_obs": 690, "pred_sb": 680.0, "sigma_pred": 35.0},
                    "Cat-A2": {"n_obs": 180, "pred_sb": 175.0, "sigma_pred": 14.0},
                    "Cat-A": {"n_obs": 870, "pred_sb": 855.0, "sigma_pred": 42.0},
                    "Cat-B1": {"n_obs": 94, "pred_sb": 102.0, "sigma_pred": 11.0},
                    "Cat-B2": {"n_obs": 7, "pred_sb": 12.0, "sigma_pred": 3.5},
                    "Inclusive_C2": {"n_obs": 971, "pred_sb": 969.0, "sigma_pred": 46.0},
                },
            },
        }

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            m_dir, b_dir, x_dir, o_dir = td_p / "ml", td_p / "bench", td_p / "xsec", td_p / "plots"
            m_dir.mkdir(); b_dir.mkdir(); x_dir.mkdir()
            a_json = td_p / "s233_4way_align_benchmark.json"
            s233_xsec.write_json_atomic_s233(a_json, align_4way)
            s233_xsec.write_json_atomic_s233(td_p / "s233_ift_align_params.json", align_params)
            # Notice: ZERO standalone hit_anatomy / gsf / gamma_scan JSONs written — proves pure Track 1/4/5 contract!
            s233_xsec.write_json_atomic_s233(b_dir / "s233_ablation_10method.json", ab10)
            s233_xsec.write_json_atomic_s233(b_dir / "s233_frozen_working_point.json", wp_p)
            s233_xsec.write_json_atomic_s233(m_dir / "s233_ml_hit_metrics.json", ml_p)
            s233_xsec.write_json_atomic_s233(b_dir / "s233_gate2_and_rad_cr.json", gate2_p)
            s233_xsec.write_json_atomic_s233(x_dir / "s233_master_summary.json", master_p)
            s233_xsec.write_json_atomic_s233(x_dir / "s233_bkg_9cat_R0.json", bkg_r0)
            s233_xsec.write_json_atomic_s233(x_dir / "s233_bkg_9cat_M10_Opt.json", bkg_opt)
            s233_xsec.write_json_atomic_s233(x_dir / "s233_xsec_M10_Opt_35bin.json", xsec35_opt)

            env_sub = dict(os.environ)
            for tk in THREAD_ENV_KEYS_6:
                env_sub[tk] = "1"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_DIR / "s233_make_plots_and_tables.py"),
                    "--align-4way-json", str(a_json),
                    "--ml-dir", str(m_dir),
                    "--bench-dir", str(b_dir),
                    "--xsec-dir", str(x_dir),
                    "--schemes", "R0,M10-Opt",
                    "--flagship", "M10-Opt",
                    "--out-dir", str(o_dir),
                ],
                env=env_sub, capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, f"Plots CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

            man = json.loads((o_dir / "s233_plots_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(man["blinding_leaked_data_2526"], 0)
            self.assertEqual(man["data_2526_sr_rows"], 0)
            self.assertEqual(man["n_figures"], 10)
            self.assertEqual(man["n_tables"], 8)

            for i in range(1, 11):
                p = Path(man["artifacts"][f"fig{i:02d}"])
                self.assertTrue(p.is_file(), f"Missing fig{i:02d}: {p}")
                self.assertGreater(p.stat().st_size, 10_000, f"PNG too small: {p}")
                w_px, h_px = _read_png_dimensions(p)
                self.assertGreaterEqual(w_px, 2000)
                self.assertGreaterEqual(h_px, 1000)

            for tk in (
                "tab01_align_4way", "tab02_ablation_10method", "tab03_ml_5class_shap",
                "tab04_gate2_and_rad_cr", "tab05_bkg9_and_bfake", "tab06_era_a_5subera_closure",
                "tab07_unfolding_35_30bin", "tab08_syst_budget",
            ):
                p = Path(man["artifacts"][tk])
                self.assertTrue(p.is_file(), f"Missing TSV {tk}: {p}")
                lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertGreaterEqual(len(lines), 3, f"Too few rows in TSV {tk}: {p}")

            # Verify Track 1/4 parsed rows are genuinely populated (not blank/empty)!
            self.assertIn("131", (o_dir / "tab01_align_4way.tsv").read_text(encoding="utf-8"))
            self.assertIn("M9c", (o_dir / "tab02_ablation_10method.tsv").read_text(encoding="utf-8"))
            self.assertIn("0.989", (o_dir / "tab03_ml_5class_shap.tsv").read_text(encoding="utf-8"))
            self.assertIn("w1_nc0_gt100", (o_dir / "tab04_gate2_and_rad_cr.tsv").read_text(encoding="utf-8"))
            self.assertIn("unmeasured", (o_dir / "tab08_syst_budget.tsv").read_text(encoding="utf-8"))

    def test_09_ml_seedformer_and_xgboost_contracts(self) -> None:
        # Must NOT skip if torch or xgboost missing in Env B!
        import torch
        import xgboost as xgb  # noqa: F401

        self.assertEqual(tuple(s233_ml.CONTEXT_ONLY_14_FEATURES), tuple(s233_xsec.S233_TIER1_CONTEXT14_FEATURES))

        # 1. assert_ml_feature_contract positive & negative tests
        s233_ml.assert_ml_feature_contract(s233_ml.CONTEXT_ONLY_14_FEATURES, mode="context_only")
        s233_ml.assert_ml_feature_contract(
            s233_ml.CONTEXT_ONLY_14_FEATURES + (s233_ml.DIAGNOSTIC_PULL0_FEATURE,),
            mode="full_standalone",
        )
        for bad_feat in (BANNED_TIMEBIN_TOKEN, "nc0", "abs_du_mm", "cl_pull0_diag"):
            with self.subTest(bad_ml_feat=bad_feat):
                with self.assertRaises(RuntimeError):
                    s233_ml.assert_ml_feature_contract(
                        list(s233_ml.CONTEXT_ONLY_14_FEATURES[:-1]) + [bad_feat],
                        mode="context_only",
                    )
        with self.assertRaises(ValueError):
            s233_ml.assert_ml_feature_contract(s233_ml.CONTEXT_ONLY_14_FEATURES, mode="bogus_mode")

        # 2. assert_ctx_blind_and_sr_free firewall checks
        ctx_mc = {
            "blinding_leaked_data_2526": np.uint64(0),
            "data_2526_sr_rows": np.uint64(0),
            "ev_run": np.array([200082, 200082], dtype=np.uint32),
            "ev_is_mc": np.array([1, 1], dtype=np.uint8),
            "ev_stream_tag": np.array([1, 1], dtype=np.uint8),
            "ev_flags_s233": np.full(2, s233_ml.FLAG_IS_MC | s233_ml.FLAG_IS_COLL, dtype=np.uint32),
        }
        s233_ml.assert_ctx_blind_and_sr_free(ctx_mc, role="mc_train", label="ok_mc")
        with self.assertRaises(RuntimeError):
            s233_ml.assert_ctx_blind_and_sr_free({**ctx_mc, "ev_is_mc": np.array([1, 0], dtype=np.uint8)}, role="mc_train")
        ctx_era_a_sr = {
            "blinding_leaked_data_2526": np.uint64(0),
            "data_2526_sr_rows": np.uint64(0),
            "ev_run": np.array([15000], dtype=np.uint32),
            "ev_is_mc": np.array([0], dtype=np.uint8),
            "ev_stream_tag": np.array([1], dtype=np.uint8),
            "ev_flags_s233": np.array([s233_ml.FLAG_IS_COLL | s233_ml.FLAG_IN_UNION_EMAX], dtype=np.uint32),
        }
        with self.assertRaises(RuntimeError):
            s233_ml.assert_ctx_blind_and_sr_free(ctx_era_a_sr, role="coral_unlabeled_data")
        ctx_2526_sr = {**ctx_era_a_sr, "ev_run": np.array([20000], dtype=np.uint32)}
        with self.assertRaises(RuntimeError):
            s233_ml.assert_ctx_blind_and_sr_free(ctx_2526_sr, role="inference_any")

        # 3. IFTSeedFormer: ~153k params, permutation equivariance, pad-mask invariance, Deep CORAL & DisCo gradients!
        torch.manual_seed(23309)
        try:
            model = s233_ml.IFTSeedFormer(in_dim=14, d_model=64, n_layers=3, n_heads=4, d_ff=128, n_classes=5, dropout=0.0)
            n_params = s233_ml.count_model_parameters(model)
            self.assertGreaterEqual(n_params, 100_000)
            self.assertLessEqual(n_params, 250_000)

            model.eval()
            B, N = 2, 8
            x = torch.randn(B, N, 14)
            geom5 = torch.randn(B, N, 5)
            geom5[:, :, 0] = torch.tensor([[-1890.0, -1886.0, -1858.0, -1854.0, -1826.0, 0.0, 0.0, 0.0],
                                           [-1890.0, -1886.0, -1858.0, -1854.0, -1826.0, -1822.0, 0.0, 0.0]])
            geom5[:, :, 1] = torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0],
                                           [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 0.0, 0.0]])
            geom5[:, :, 2] = torch.tensor([[1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0],
                                           [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0]])
            seed4 = torch.tensor([[0.7, 0.005, 0.008, 1.0], [1.1, 0.003, 0.004, 1.0]])
            seed_sig = torch.tensor([[1.2, 0.003, 0.008], [0.9, 0.002, -0.004]])
            pad_mask = torch.tensor([[True, True, True, True, True, False, False, False],
                                     [True, True, True, True, True, True, False, False]])

            with torch.no_grad():
                logits = model(x, geom5, seed4, pad_mask, seed_sig)
                self.assertEqual(tuple(logits.shape), (B, N, 5))
                self.assertTrue(torch.all(torch.isfinite(logits)))

                # Exact permutation equivariance
                perm = torch.tensor([3, 0, 5, 1, 7, 2, 4, 6])
                logits_p = model(x[:, perm], geom5[:, perm], seed4, pad_mask[:, perm], seed_sig)
                self.assertTrue(torch.allclose(logits_p, logits[:, perm], atol=1e-5, rtol=1e-4))

                # Exact pad-mask invariance (corrupting padded slots MUST NOT alter valid outputs!)
                x_mut = x.clone(); geom_mut = geom5.clone()
                x_mut[~pad_mask] = 999.0
                geom_mut[~pad_mask] = -777.0
                logits_m = model(x_mut, geom_mut, seed4, pad_mask, seed_sig)
                self.assertTrue(torch.allclose(logits_m[pad_mask], logits[pad_mask], atol=1e-5, rtol=1e-4))
                self.assertTrue(torch.all(logits_m[~pad_mask] == 0.0))

            # Finite non-trivial gradients through Deep CORAL & class-conditioned DisCo!
            model.train()
            B2, N2 = 8, 6
            x2 = torch.randn(B2, N2, 14)
            g2 = torch.randn(B2, N2, 5)
            g2[:, :, 0] = torch.tensor([-1890.0, -1886.0, -1858.0, -1854.0, -1826.0, -1822.0]).unsqueeze(0).expand(B2, N2)
            g2[:, :, 1] = torch.arange(6, dtype=torch.float32).unsqueeze(0).expand(B2, N2)
            g2[:, :, 2] = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0]).unsqueeze(0).expand(B2, N2)
            s2 = torch.randn(B2, 4) * 0.2 + torch.tensor([0.8, 0.005, 0.005, 1.0])
            ss2 = torch.tensor([1.0, 0.003, 0.005]).unsqueeze(0).expand(B2, 3)
            pm2 = torch.ones(B2, N2, dtype=torch.bool)
            out_logits, emb = model(x2, g2, s2, pm2, ss2, return_embeddings=True)
            h_flat = emb.reshape(-1, 64)
            loss_coral = s233_ml.compute_deep_coral_loss(h_flat[:24], h_flat[24:])
            grp = torch.arange(48) % 2
            lbl5 = torch.arange(48) % 5
            loss_disco = s233_ml.compute_disco_loss(out_logits.reshape(-1, 5)[:, 0], grp, labels=lbl5)
            self.assertTrue(torch.isfinite(loss_coral) and float(loss_coral.item()) >= 0.0)
            self.assertTrue(torch.isfinite(loss_disco) and float(loss_disco.item()) >= 0.0)
            model.zero_grad()
            (loss_coral + loss_disco).backward()
            grad0 = model.node_embed[0].weight.grad
            self.assertIsNotNone(grad0)
            self.assertTrue(torch.all(torch.isfinite(grad0)))
            self.assertGreater(float(grad0.abs().sum().item()), 0.0)
        finally:
            s233_ml.release_gpu_pools()

        # 4. train_oof_xgboost_m9a (2-fold uid64 & 1 OOF + native TreeSHAP sum-to-margin!)
        rng_m = np.random.default_rng(23309)
        n_ev, cl_per_ev = 40, 5
        n_cl = n_ev * cl_per_ev
        ev_uid = np.arange(1000, 1000 + n_ev, dtype=np.uint64)
        ev_off = np.arange(0, n_cl + 1, cl_per_ev, dtype=np.int64)
        cl_ev = np.repeat(np.arange(n_ev, dtype=np.int64), cl_per_ev)
        cl_y = np.tile(np.arange(5, dtype=np.int8), n_ev)
        cl_x = rng_m.normal(size=(n_cl, 14)).astype(np.float32)
        cl_x[:, 2] += 0.8 * (cl_y > 0).astype(np.float32)  # Signal muon narrower than background
        ds_xgb = s233_ml.MLContextDataset(
            ev_uid64=ev_uid, ev_cl_off=ev_off,
            ev_seed4=np.tile(np.array([0.8, 0.005, 0.005, 1.0], dtype=np.float32), (n_ev, 1)),
            ev_seed_sigmas=np.tile(np.array([1.0, 0.003, 0.005], dtype=np.float32), (n_ev, 1)),
            ev_g4_list_id=np.zeros(n_ev, dtype=np.int32),
            ev_dataset_id=np.full(n_ev, 10, dtype=np.uint16),
            ev_stream_tag=np.ones(n_ev, dtype=np.uint8),
            ev_run=np.full(n_ev, 200082, dtype=np.uint32),
            ev_is_mc=np.ones(n_ev, dtype=np.uint8),
            ev_flags_s233=np.full(n_ev, s233_ml.FLAG_IS_MC | s233_ml.FLAG_IS_COLL, dtype=np.uint32),
            ev_has_flags=True,
            ev_nc0=np.full(n_ev, cl_per_ev, dtype=np.uint16),
            ev_weight=np.ones(n_ev, dtype=np.float64),
            cl_ctx14=cl_x, cl_pull0_diag=None,
            cl_geom5=np.zeros((n_cl, 5), dtype=np.float32),
            cl_compact_id=np.arange(1, n_cl + 1, dtype=np.uint64),
            cl_label5=cl_y, cl_ev_idx=cl_ev, cl_uid64=ev_uid[cl_ev],
        )
        res_xgb = s233_ml.train_oof_xgboost_m9a(
            ds_xgb, mode="context_only", n_estimators=8, max_depth=3,
            learning_rate=0.2, min_child_weight=1.0, device="cpu", shap_sample_n=60,
        )
        self.assertEqual(res_xgb["oof_probs"].shape, (n_cl, 5))
        self.assertTrue(np.all(np.isfinite(res_xgb["oof_probs"])))
        self.assertTrue(np.allclose(res_xgb["oof_probs"].sum(axis=1), 1.0, atol=1e-5))
        self.assertGreater(res_xgb["treeshap_summary"]["n_samples_evaluated"], 0)
        self.assertLess(res_xgb["treeshap_summary"]["max_sum_to_margin_abs_err"], 1e-4)
        self.assertEqual(len(res_xgb["treeshap_summary"]["ranking_signal_muon"]), 14)

    def test_10_cpp_m8_core_binary_in_clean_env_a(self) -> None:
        cpp_bin = REPO_DIR / "build_s233" / "test_s233_m8_core"
        if not cpp_bin.is_file():
            if os.environ.get("S233_REQUIRE_CPP_BIN") == "1":
                self.fail(f"Required C++ M8 core unit-test binary missing: {cpp_bin}")
            self.skipTest(f"Pre-build: {cpp_bin} not compiled yet (set S233_REQUIRE_CPP_BIN=1 post-build)")

        # Invoke in a clean scrubbed Env A subshell to avoid Env B (gcc13) vs Env A (gcc15) libstdc++ ABI collision!
        cmd = [
            "env", "-i",
            f"HOME={os.environ.get('HOME', '/tmp')}",
            "PATH=/usr/bin:/bin",
            "bash", "-c",
            'source /cvmfs/sft.cern.ch/lcg/views/LCG_109/x86_64-el9-gcc15-opt/setup.sh >/dev/null 2>&1 '
            '&& export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 '
            'NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1 ROOT_MAX_THREADS=1 '
            '&& exec "$1"',
            "_",
            str(cpp_bin),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, f"test_s233_m8_core failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        self.assertIn("ALL STAGE 233 MODULE 2A UNIT TESTS PASSED!", proc.stdout)

    def test_11_benchmark_and_closure_live_track4_to_track5_contracts(self) -> None:
        # 1. pair_collection_across_events (Hungarian bipartite matching)
        ov_mt = {
            "uid64": np.array([101, 102], dtype=np.uint64),
            "mt_evt_off": np.array([0, 2, 4], dtype=np.int64),
            "mt_coll": np.array([0, 4, 0, 4], dtype=np.uint8),
            "mt_rank": np.array([0, 0, 0, 1], dtype=np.uint8),
            "mt_s123_off": np.array([0, 8, 16, 24, 32], dtype=np.int64),
            "mt_s123_len": np.array([8, 8, 8, 8], dtype=np.uint8),
            "mt_s123_ids": np.tile(np.arange(10, 18, dtype=np.uint64), 4),
        }
        pr = s233_bench.pair_collection_across_events(ov_mt, target_coll=s233_bench.COLL_CKF_4ST_BI)
        self.assertEqual(pr["n_shared"].tolist(), [8, 8])
        self.assertEqual(pr["matched4_rank"].tolist(), [0, 1])

        # 2. classify_4class_lossless_taxonomy (0.000% 3ST loss + Gold/Silver tiering)
        base_m = np.array([True, True, True, True, True, False])
        tax = s233_bench.classify_4class_lossless_taxonomy(
            pass_3st_base=base_m,
            has_matched4=np.array([True, True, True, False, True, False]),
            matched4_rank=np.array([0, 1, 0, -1, 0, -1]),
            jaccard=np.array([0.95, 0.85, 0.90, 0.0, 0.90, 0.0]),
            has_ift_hits=np.array([True, True, True, False, True, False]),
            pass_cat_a_on_matched4=np.array([True, True, False, False, False, False]),
            is_pb_sideband=np.array([False, False, False, True, False, False]),
            f_info=np.array([0.80, 0.30, 0.10, 0.0, 0.10, 0.0]),
            p_gsf_qpos=np.array([0.002, 0.990, 0.50, 0.50, 0.50, 0.50]),
        )
        self.assertEqual(tax["summary"]["n_lost_a1_minus_c2"], 0)
        self.assertEqual(tax["cat_id"].tolist(), [1, 1, 2, 3, 2, 0])
        self.assertEqual(tax["cat_a_tier"].tolist(), [1, 2, 0, 0, 0, 0])

        # 3. audit_gate2_and_gate2b_cr (passes on matched CR Data/FLUKA, aborts if n_cl_ift missing)
        n_cr = 60
        rng_b = np.random.default_rng(23311)
        def _mk_cr_ov(is_mc: bool) -> dict[str, np.ndarray]:
            fl = (s233_bench.FLAG_IS_MC if is_mc else 0) | s233_bench.FLAG_IS_COLL | s233_bench.FLAG_IS_W1_PROMPT_2H
            return {
                "uid64": np.arange(1, n_cr + 1, dtype=np.uint64),
                "event_id": np.arange(1, n_cr + 1, dtype=np.uint64),
                "run": np.full(n_cr, 200082 if is_mc else 15000, dtype=np.uint32),
                "is_mc": np.full(n_cr, 1 if is_mc else 0, dtype=np.uint8),
                "stream_tag": np.full(n_cr, 2, dtype=np.uint8),
                "era_id": np.full(n_cr, 4, dtype=np.uint8),
                "dist_coll": np.zeros(n_cr, dtype=np.int32),
                "flags_s233": np.full(n_cr, fl, dtype=np.uint32),
                "blinding_leaked_data_2526": np.uint64(0),
                "data_2526_sr_rows": np.uint64(0),
                "n_cl_ift": np.where(np.arange(n_cr) < 25, 120, 60).astype(np.int32),
                "m9_valid": np.ones(n_cr, dtype=np.uint8),
                "m9_p0": np.full(n_cr, 200.0, dtype=np.float32),
                "m9_pz0": np.full(n_cr, 200.0, dtype=np.float32),
                "chi2_int_red": rng_b.uniform(0.5, 1.5, size=n_cr),
                "p_int": np.full(n_cr, 0.50, dtype=np.float64),
                "z_kappa_exact": rng_b.normal(0.0, 1.0, size=n_cr),
                "z_nonbend": rng_b.normal(0.0, 1.0, size=n_cr),
                "chi2_kink_gsf": rng_b.uniform(0.5, 4.0, size=n_cr),
                "n_eff": np.full(n_cr, 5.2, dtype=np.float64),
                "n_planes_active": np.full(n_cr, 6, dtype=np.uint8),
                "ln_bf_gsf": np.full(n_cr, 9.5, dtype=np.float64),
                "dlnl_12": np.full(n_cr, 4.0, dtype=np.float64),
                "f_info": np.full(n_cr, 0.80, dtype=np.float64),
                "ml_logodds_mean": rng_b.normal(1.2, 0.3, size=n_cr),
            }
        ov_d_cr, ov_f_cr = _mk_cr_ov(False), _mk_cr_ov(True)
        g2_res = s233_bench.audit_gate2_and_gate2b_cr(
            ov_d_cr, ov_f_cr, np.ones(n_cr, dtype=bool), np.ones(n_cr, dtype=bool),
            wp=s233_bench.S233WorkingPoint(ml_gamma=0.50),
        )
        self.assertIn("variables", g2_res)
        self.assertIn("gate2b_radiative_cr", g2_res)
        self.assertIn("ml_logodds", g2_res["variables"])
        with self.assertRaises(RuntimeError):
            s233_bench.audit_gate2_and_gate2b_cr(
                {k: v for k, v in ov_d_cr.items() if k != "n_cl_ift"},
                ov_f_cr, np.ones(n_cr, dtype=bool), np.ones(n_cr, dtype=bool),
            )

        # 4. Live Track-4 -> Track-5 contract: build_s233_splice_overlay -> splice_s233_into_s231_soa
        #    AND build_s233_syst_templates_npz -> load_s233_syst_templates_npz (with genuine non-zero bin shift!)
        n_c = 16
        y_los_c = 480000.0 * math.tan(-160.0e-6) - 12.0 + 55.0
        ov_mc = {
            "uid64": np.arange(8000, 8000 + n_c, dtype=np.uint64),
            "event_id": np.arange(1, n_c + 1, dtype=np.uint64),
            "run": np.full(n_c, 200082, dtype=np.uint32),
            "crossing_angle": np.full(n_c, -160.0, dtype=np.float32),
            "is_mc": np.ones(n_c, dtype=np.uint8),
            "stream_tag": np.ones(n_c, dtype=np.uint8),
            "era_id": np.zeros(n_c, dtype=np.uint8),
            "dist_coll": np.zeros(n_c, dtype=np.int32),
            "flags_s233": np.full(n_c, s233_bench.FLAG_IS_MC | s233_bench.FLAG_IS_COLL | s233_bench.FLAG_S233_HAS_M9_HYBRID, dtype=np.uint32),
            "blinding_leaked_data_2526": np.uint64(0), "data_2526_sr_rows": np.uint64(0),
            "m9_valid": np.ones(n_c, dtype=np.uint8),
            "m9_p0": np.full(n_c, 200.0, dtype=np.float32), "m9_pz0": np.full(n_c, 199.5, dtype=np.float32),
            "m9_px0": np.zeros(n_c, dtype=np.float32), "m9_py0": np.zeros(n_c, dtype=np.float32),
            "m9_x_vn": np.zeros(n_c, dtype=np.float32), "m9_y_vn": np.full(n_c, y_los_c, dtype=np.float32),
            "m9_x_v1": np.zeros(n_c, dtype=np.float32), "m9_y_v1": np.full(n_c, y_los_c, dtype=np.float32),
            "m9_r_ift": np.full(n_c, 40.0, dtype=np.float32),
            "m9_r_vn": np.full(n_c, abs(y_los_c), dtype=np.float32),
            "m9_theta_mrad": np.full(n_c, 2.0, dtype=np.float32),
            "m9_charge": np.full(n_c, -1, dtype=np.int8),
            "gsf_kappa_bma": np.full(n_c, -1.0 / 200.0, dtype=np.float64),
            "gsf_sigma_kappa_bma": np.full(n_c, 2.0e-4, dtype=np.float64),
            "p_gsf_qpos": np.full(n_c, 0.002, dtype=np.float64),
            "f_info": np.full(n_c, 0.85, dtype=np.float64),
            "n_eff": np.full(n_c, 5.5, dtype=np.float64),
            "n_planes_active": np.full(n_c, 6, dtype=np.uint8),
            "ln_bf_gsf": np.full(n_c, 10.0, dtype=np.float64),
            "p_int": np.full(n_c, 0.4, dtype=np.float64),
            "z_kappa_exact": np.zeros(n_c, dtype=np.float64),
            "z_nonbend": np.zeros(n_c, dtype=np.float64),
            "chi2_kink_gsf": np.full(n_c, 1.2, dtype=np.float64),
            "t3_px0": np.zeros(n_c, dtype=np.float32), "t3_py0": np.zeros(n_c, dtype=np.float32),
            "t3_pz0": np.full(n_c, 199.5, dtype=np.float32), "t3_charge": np.full(n_c, -1, dtype=np.int8),
        }
        cid = np.full(n_c, s233_bench.CAT_A_4ST, dtype=np.int8)
        tier = np.where(np.arange(n_c) < 12, s233_bench.CAT_A1_GOLD, s233_bench.CAT_A2_SILVER).astype(np.int8)
        sp_built = s233_bench.build_s233_splice_overlay(ov_mc, cid, cat_a_tier=tier, scheme_tag="M9-Hybrid")
        soa_stub = {
            "uid64": ov_mc["uid64"].copy(), "run": ov_mc["run"].copy(),
            "event_id": ov_mc["event_id"].astype(np.int64), "is_mc": ov_mc["is_mc"].copy(),
            "flags_s231": (ov_mc["flags_s233"] & np.uint32(0x803FFFFF)).astype(np.uint32),
            "t4_valid": np.zeros(n_c, dtype=np.uint8), "t4_long_tracks": np.zeros(n_c, dtype=np.int32),
            "t4_p0": np.full(n_c, 150.0, dtype=np.float32), "t4_pz0": np.full(n_c, 150.0, dtype=np.float32),
            "t4_hit_set": np.zeros(n_c, dtype=np.uint32), "t3_valid": np.ones(n_c, dtype=np.uint8),
            "t3_p0": np.full(n_c, 199.5, dtype=np.float32), "t3_r_max_s123": np.full(n_c, 40.0, dtype=np.float32),
            "orig_p0": np.full(n_c, 199.5, dtype=np.float32),
            "pmt_q_raw": np.full((n_c, 16), 60.0, dtype=np.float32),
            "dt0_4st": np.full(n_c, np.nan, dtype=np.float32), "dt1_4st": np.full(n_c, np.nan, dtype=np.float32),
            "dt0_3st": np.zeros(n_c, dtype=np.float32), "dt1_3st": np.zeros(n_c, dtype=np.float32),
            "t0_down_4st": np.full(n_c, np.nan, dtype=np.float32), "t0_down_3st": np.zeros(n_c, dtype=np.float32),
        }
        sp_out, sc_out, aud_out = s233_xsec.splice_s233_into_s231_soa(soa_stub, sp_built, scheme_tag="M9-Hybrid")
        self.assertEqual(aud_out["n_matched"], n_c)
        self.assertAlmostEqual(float(sp_out["t4_p0"][0]), 200.0, places=3)
        self.assertAlmostEqual(float(sc_out["f_info"][0]), 0.85, places=5)

        with tempfile.TemporaryDirectory() as td:
            tpl_out = Path(td) / "s233_syst_templates.npz"
            # Shift m9_p0/m8_p0 & gsf_kappa_bma across a reco bin boundary (200 -> 650 GeV) so template diffs are genuinely non-zero!
            ov_sh = {
                **ov_mc,
                "m9_p0": np.full(n_c, 650.0, dtype=np.float32),
                "m9_pz0": np.full(n_c, 649.5, dtype=np.float32),
                "m8_valid": np.ones(n_c, dtype=np.uint8),
                "m8_p0": np.full(n_c, 650.0, dtype=np.float32),
                "m8_pz0": np.full(n_c, 649.5, dtype=np.float32),
                "m8_x_vn": np.zeros(n_c, dtype=np.float32),
                "m8_y_vn": np.full(n_c, y_los_c, dtype=np.float32),
                "m8_x_v1": np.zeros(n_c, dtype=np.float32),
                "m8_y_v1": np.full(n_c, y_los_c, dtype=np.float32),
                "m8_r_ift": np.full(n_c, 40.0, dtype=np.float32),
                "m8_r_vn": np.full(n_c, abs(y_los_c), dtype=np.float32),
                "m8_theta_mrad": np.full(n_c, 2.0, dtype=np.float32),
                "m8_charge": np.full(n_c, -1, dtype=np.int8),
                "gsf_kappa_bma": np.full(n_c, -1.0 / 650.0, dtype=np.float64),
            }
            s233_bench.build_s233_syst_templates_npz(
                ov_mc,
                {"GSF_Moliere_Shape": ov_sh, "ML_Domain_Shift": ov_sh},
                pass_3st_base=np.ones(n_c, dtype=bool),
                is_pb_sideband=np.zeros(n_c, dtype=bool),
                weights=np.ones(n_c, dtype=np.float64),
                wp=s233_bench.S233WorkingPoint(ml_gamma=0.50),
                out_npz_path=tpl_out,
                clean_align_eigen_overlays=[ov_sh] * 6,
            )
            loaded = s233_xsec.load_s233_syst_templates_npz(tpl_out)
            self.assertEqual(loaded[35]["CleanAlign_S233"].shape, (105, 6))
            self.assertEqual(loaded[30]["CleanAlign_S233"].shape, (90, 6))
            self.assertEqual(loaded[35]["GSF_Moliere_Shape"].shape, (105,))
            self.assertEqual(loaded[35]["ML_Domain_Shift"].shape, (105,))
            self.assertGreater(float(np.linalg.norm(loaded[35]["CleanAlign_S233"])), 0.0)
            self.assertGreater(float(np.linalg.norm(loaded[35]["GSF_Moliere_Shape"])), 0.0)
            self.assertGreater(float(np.linalg.norm(loaded[35]["ML_Domain_Shift"])), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
