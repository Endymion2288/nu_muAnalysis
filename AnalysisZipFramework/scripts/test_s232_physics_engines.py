#!/usr/bin/env python3
"""
test_s232_physics_engines.py — Comprehensive Unit & Gate Verification Suite
for Stage 232 Module 3 (`s232_xsec_reintegration.py`, `s232_make_plots_and_tables.py`)
and Cross-Module Stage 232 Physics/Blinding Contracts (Gate Sets A–D):

  1. AST-based static lock (ALL Module 3 scripts required unconditionally + Mod 2 Env-B):
     zero legacy charge / raw-signal / quarantined width tokens (outside blocklists),
     zero `import ROOT`/`uproot`, zero fast-math compiler flags, AST-verified pre-import
     pinning of all 6 thread env vars before `numpy`/`scipy`/`torch`/`matplotlib`/`cupy`,
     `_release_gpu_pools()` inside `try...finally:`, zero disallowed LaTeX text macros
     in active Matplotlib AST string literals!
  2. Exhaustive `NoRedQBlindingGuard-v3.1` 6-view blinding injection tests:
     `run == 17230` vs `17231`, `is_mc == 1` on `run > 17230`, single-view injection
     across ALL 6 views (`orig_`, `t3_`, `t4_fwd_`, `t4_bwd_`, `t4_bi_`, `t4_daf_`, `daf_`),
     single-view NaN, 0-track, per-view `dt0`/`dt1` mismatch, dead HV run 20667,
     C++ scalar `.npz` overlay counters, nested plot-payload blinding abort before `mkdir`!
  3. Drop-in `uid64` splice (`splice_s232_into_s231_soa`) with shuffled keys, C++ lowercase
     score mapping + fresh `S_q_4st`, fail-closed non-R0 empty/mismatched overlay abort,
     ambiguous `cat_id_encoding` rejection, 100% immutability of protected arrays.
  4. REAL production 18-plane St1-3 bipartite pairing (`solve_event_bipartite_pairing` &
     `classify_4class_lossless_taxonomy` from `s232_cluster_assoc_and_benchmark.py`) +
     non-vacuous `Cat-A`/`Cat-B1`/`Cat-B2` spliced fallback `0.000%` losslessness!
  5. All 6 new Stage 232 systematics (`Align_IFT_6DOF` 6 eigenvectors, `Align_S123_RotY`,
     `IFT_LayerEff_DM`, `Pb_MS_Tail`, `DAF_Clutter_Sens`, `Theta43_Migration` relative
     `< 1e-14` + rank >= 3 + sign), fail-closed missing-template rejection, SPD covariance,
     35/30-bin `6/6` fake-data closure, KKT sparse lower-bound convergence, exact tilted
     Wiener-SVD `< 1e-10 sigma` AND Poisson-fluctuated non-Asimov Wiener-SVD `< 0.5 sigma`!
  6. Non-vacuous `B_fake_sec` deflation (with `total_yield > 0` AND stratified `n_layers_123`
     GMM), Era-A individual `Cat-A`/`Cat-B1`/`Cat-B2`/`C2` + finite `subera_chi2_ndof` +
     25-26 SR abort, and same-z-plane `2025-2026` CR closure (aligned PASS, misaligned
     `dz = -25.4 mm` FAIL, non-CR `stream_tag == 1` ABORT)!
  7. Stage 231 `R0` regression check (with non-None overlay!) + end-to-end
     `load_s232_overlay_npz` & `reintegrate_scheme_s232` integration test!
  8. Subprocess CLI test (`OMP_NUM_THREADS=1`) generating ALL 8 PNGs (`fig01`–`fig08`) +
     ALL 7 TSVs + `s232_plots_manifest.json`!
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
os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/xcheng_s232_cache/cupy_cache")

import ast
import json
import math
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import s231_unified_43st_bkg_engine as s231_bkg
import s231_multi_axis_opt_and_xsec as s231_xsec
import s232_xsec_reintegration as s232_xsec
import s232_make_plots_and_tables as s232_plots
import s232_cluster_assoc_and_benchmark as s232_bench


REQUIRED_MOD3_ENVB_FILES: tuple[Path, ...] = (
    SCRIPT_DIR / "s232_xsec_reintegration.py",
    SCRIPT_DIR / "s232_make_plots_and_tables.py",
    SCRIPT_DIR / "test_s232_physics_engines.py",
)

OPTIONAL_PEER_ENVB_FILES: tuple[Path, ...] = (
    SCRIPT_DIR / "s232_cluster_assoc_and_benchmark.py",
)

THREAD_ENV_KEYS_COMMON: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

THREAD_ENV_KEYS_MOD3: tuple[str, ...] = THREAD_ENV_KEYS_COMMON + ("NUMBA_NUM_THREADS",)

NUMERICAL_MODULES: frozenset[str] = frozenset({"numpy", "scipy", "torch", "matplotlib", "cupy"})

FORBIDDEN_CHARGE_TOKENS: tuple[str, ...] = (
    "red" + "uced_charge",
    "q0_" + "red",
    "q1_" + "red",
    "vn0_" + "red_q",
    "vn1_" + "red_q",
    "Aux" + "ReducedChargeLoader",
    "cuts_" + "timing",
)

FORBIDDEN_WAVEFORM_TOKENS: tuple[str, ...] = (
    "wave" + "form",
    "wave_" + "adc",
    "raw_" + "wave",
)

QUARANTINED_WIDTH_TOKENS: tuple[str, ...] = (
    "vetonu_" + "width",
    "pmt_" + "width",
    "vn0_" + "width",
    "vn1_" + "width",
)

GATE_A2_PARITY_TEST_TOKENS: tuple[str, ...] = (
    "q_" + "red",
    "q" + "red",
    "re" + "int",
    "wf" + "m",
    "bad_" + "red" + "q",
    "beam_" + "width",
)

DISALLOWED_LATEX_TEXT: str = "\\" + "text{"
DISALLOWED_FAST_MATH_FLAG: str = "--use_" + "fast_math"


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
    """Identify dedicated blocklist constants so static scans never false-positive on the guard itself."""
    guard_names = {
        "guard_names",
        "_S232_FORBIDDEN_TOKEN_PARTS",
        "_S232_TOK_REDQ",
        "_S232_TOK_NOREDQ",
        "_S232_INERT_S231_STORAGE_COL",
        "FORBIDDEN_CHARGE_TOKENS",
        "FORBIDDEN_WAVEFORM_TOKENS",
        "QUARANTINED_WIDTH_TOKENS",
        "GATE_A2_PARITY_TEST_TOKENS",
        "DISALLOWED_LATEX_TEXT",
        "DISALLOWED_FAST_MATH_FLAG",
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


def _ast_thread_env_and_import_lines(tree: ast.Module) -> tuple[dict[str, int], int]:
    """Extract earliest AST line where each thread env key is pinned and earliest numerical import line."""
    pin_lines: dict[str, int] = {}
    first_num_imp = 10**9

    def _record_key(k: str, lineno: int) -> None:
        if k not in pin_lines or lineno < pin_lines[k]:
            pin_lines[k] = lineno

    for stmt in tree.body:
        # Top-level numerical imports
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if alias.name.split(".")[0] in NUMERICAL_MODULES:
                    first_num_imp = min(first_num_imp, stmt.lineno)
        elif isinstance(stmt, ast.ImportFrom):
            if (stmt.module or "").split(".")[0] in NUMERICAL_MODULES:
                first_num_imp = min(first_num_imp, stmt.lineno)
        # Direct `os.environ["OMP_NUM_THREADS"] = "1"`
        elif isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Subscript) and isinstance(tgt.slice, ast.Constant) and isinstance(tgt.slice.value, str):
                    _record_key(tgt.slice.value, stmt.lineno)
        # Loop `for _k in ("OMP_NUM_THREADS", ...): os.environ[_k] = "1"`
        elif isinstance(stmt, ast.For) and isinstance(stmt.iter, (ast.Tuple, ast.List)):
            has_env_set = any(
                isinstance(sub, ast.Attribute) and sub.attr == "environ"
                for sub in ast.walk(stmt)
            )
            if has_env_set:
                for elt in stmt.iter.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        _record_key(elt.value, stmt.lineno)
    return pin_lines, first_num_imp


def _make_synthetic_6view_2526_clean(n: int = 4) -> dict[str, np.ndarray]:
    pq = np.full((n, 16), 80.0, dtype=np.float32)
    pq[0, 0:2] = 2.0
    pst = np.zeros((n, 16), dtype=np.int32)
    arr: dict[str, np.ndarray] = {
        "uid64": np.arange(1000, 1000 + n, dtype=np.uint64),
        "event_id": np.arange(10, 10 + n, dtype=np.int64),
        "is_mc": np.zeros(n, dtype=np.uint8),
        "run": np.array([15000, 20000, 20001, 22100][:n], dtype=np.uint32),
        "dist_coll": np.zeros(n, dtype=np.int32),
        "stream_tag": np.array([1, 2, 2, 2][:n], dtype=np.uint8),
        "flags_s231": np.array([
            s231_bkg.FLAG_IS_COLL | s231_bkg.FLAG_IN_UNION_EMAX,
            s231_bkg.FLAG_IS_COLL | s231_bkg.FLAG_IS_W1_PROMPT2H | s231_bkg.FLAG_DOWN_VALID_4ST | s231_bkg.FLAG_DOWN_VALID_3ST | s231_bkg.FLAG_VN0_CAL_VALID_4ST | s231_bkg.FLAG_VN1_CAL_VALID_4ST,
            s231_bkg.FLAG_IS_COLL | s231_bkg.FLAG_IS_W2_NEGMIRROR | s231_bkg.FLAG_DOWN_VALID_4ST | s231_bkg.FLAG_DOWN_VALID_3ST | s231_bkg.FLAG_VN0_CAL_VALID_4ST | s231_bkg.FLAG_VN1_CAL_VALID_4ST,
            s231_bkg.FLAG_IS_COLL | s231_bkg.FLAG_IS_W1_PROMPT2H | s231_bkg.FLAG_DOWN_VALID_4ST | s231_bkg.FLAG_DOWN_VALID_3ST | s231_bkg.FLAG_VN0_CAL_VALID_4ST | s231_bkg.FLAG_VN1_CAL_VALID_4ST,
        ][:n], dtype=np.uint32),
        "flags_s232": np.array([
            s231_bkg.FLAG_IS_COLL | s231_bkg.FLAG_IN_UNION_EMAX | s232_xsec.FLAG_S232_HAS_7D_DAF,
            s231_bkg.FLAG_IS_COLL | s231_bkg.FLAG_IS_W1_PROMPT2H | s231_bkg.FLAG_DOWN_VALID_4ST | s231_bkg.FLAG_DOWN_VALID_3ST | s231_bkg.FLAG_VN0_CAL_VALID_4ST | s231_bkg.FLAG_VN1_CAL_VALID_4ST | s232_xsec.FLAG_S232_HAS_7D_DAF,
            s231_bkg.FLAG_IS_COLL | s231_bkg.FLAG_IS_W2_NEGMIRROR | s231_bkg.FLAG_DOWN_VALID_4ST | s231_bkg.FLAG_DOWN_VALID_3ST | s231_bkg.FLAG_VN0_CAL_VALID_4ST | s231_bkg.FLAG_VN1_CAL_VALID_4ST | s232_xsec.FLAG_S232_HAS_7D_DAF,
            s231_bkg.FLAG_IS_COLL | s231_bkg.FLAG_IS_W1_PROMPT2H | s231_bkg.FLAG_DOWN_VALID_4ST | s231_bkg.FLAG_DOWN_VALID_3ST | s231_bkg.FLAG_VN0_CAL_VALID_4ST | s231_bkg.FLAG_VN1_CAL_VALID_4ST | s232_xsec.FLAG_S232_HAS_7D_DAF,
        ][:n], dtype=np.uint32),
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
    for pfx in s232_xsec.SIX_VIEW_PREFIXES:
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


def _make_synthetic_unfolding_problem_s232(
    n_truth_bins: int = 35,
    *,
    sparse_bins: bool = True,
    seed: int = 23209,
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
    eff_a = np.full(n_tr, 0.66, dtype=np.float64)
    eff_b1 = np.full(n_tr, 0.05, dtype=np.float64)
    for k in sparse_set:
        eff_a[k] = 0.07
        eff_b1[k] = 0.02

    Ma = np.eye(n_tr, dtype=np.float64) * 0.89
    Mb1 = np.eye(n_tr, dtype=np.float64) * 0.80
    for k in range(n_tr):
        if k in sparse_set:
            Ma[:, k] = 0.0; Ma[k, k] = 1.0
            Mb1[:, k] = 0.0; Mb1[k, k] = 1.0
            continue
        for nb, mat, leak in ((k - 1, Ma, 0.055), (k + 1, Ma, 0.055), (k - 1, Mb1, 0.10), (k + 1, Mb1, 0.10)):
            if 0 <= nb < n_tr and nb not in sparse_set:
                mat[nb, k] += leak
            else:
                mat[k, k] += leak

    Ya = Ma * (den_tot * eff_a)[None, :]
    Yb1 = Mb1 * (den_tot * eff_b1)[None, :]
    Yb2 = np.zeros((5, n_tr), dtype=np.float64)
    for iy in range(5):
        Yb2[iy, iy * stride] = 0.45

    Ba = np.full(n_tr, 0.25, dtype=np.float64)
    Bb1 = np.full(n_tr, 0.15, dtype=np.float64)
    Bb2 = np.full(5, 16.0, dtype=np.float64)
    for k in sparse_set:
        Ba[k] = 0.03
        Bb1[k] = 0.02

    nu_approx = np.sum(np.vstack([Ya, Yb1, Yb2]), axis=1) + np.concatenate([Ba, Bb1, Bb2])
    d_mc = 0.012 * np.maximum(nu_approx, 0.0)
    return {
        "Ya": Ya, "Yb1": Yb1, "Yb2": Yb2,
        "Ba": Ba, "Bb1": Bb1, "Bb2": Bb2,
        "den_tot": den_tot, "den_box": den_box, "den_lead": den_lead,
        "d_mc": d_mc, "sparse_set": sparse_set, "rng": rng,
    }


def _read_png_dimensions(path: Path) -> tuple[int, int]:
    raw = path.read_bytes()
    if len(raw) < 24 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise AssertionError(f"File {path} is not a valid PNG!")
    w, h = struct.unpack(">II", raw[16:24])
    return int(w), int(h)


class TestStage232PhysicsEngines(unittest.TestCase):
    """Gate Sets A–D unit & integration tests for Stage 232 Module 3."""

    @classmethod
    def tearDownClass(cls) -> None:
        s231_bkg._release_gpu_pools()

    def test_01_static_ast_envb_noredq_threads_gpu_and_mathtext(self) -> None:
        # HIGH-1: Require all 3 Module 3 files UNCONDITIONALLY!
        for req_p in REQUIRED_MOD3_ENVB_FILES:
            self.assertTrue(req_p.is_file(), f"Mandatory Module 3 file missing: {req_p}")

        files_to_scan = list(REQUIRED_MOD3_ENVB_FILES) + [p for p in OPTIONAL_PEER_ENVB_FILES if p.is_file()]
        for path in files_to_scan:
            src = path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(path))
            guard_ids = _collect_guard_node_ids(tree)
            doc_ids = _collect_docstring_node_ids(tree)

            if path.resolve() != Path(__file__).resolve():
                self.assertNotIn(DISALLOWED_FAST_MATH_FLAG, src, f"fast-math flag forbidden in {path.name}")

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, ("ROOT", "uproot"), f"import {top} forbidden in Env-B {path.name}")
                elif isinstance(node, ast.ImportFrom):
                    top = (node.module or "").split(".")[0]
                    self.assertNotIn(top, ("ROOT", "uproot"), f"from {top} forbidden in Env-B {path.name}")
                elif id(node) not in guard_ids:
                    folded = _fold_ast_str(node)
                    if folded is not None:
                        fl = folded.lower()
                        self.assertNotIn(DISALLOWED_FAST_MATH_FLAG, fl, f"fast-math flag forbidden in {path.name}")
                        for tok in FORBIDDEN_CHARGE_TOKENS + QUARANTINED_WIDTH_TOKENS:
                            self.assertNotIn(tok.lower(), fl, f"Forbidden string {tok!r} in {path.name}")
                        if (path in REQUIRED_MOD3_ENVB_FILES) or (id(node) not in doc_ids):
                            for tok in FORBIDDEN_WAVEFORM_TOKENS:
                                self.assertNotIn(tok.lower(), fl, f"Forbidden raw-signal token {tok!r} in {path.name}")
                        if path.name == "s232_make_plots_and_tables.py" and (id(node) not in doc_ids):
                            self.assertNotIn(
                                DISALLOWED_LATEX_TEXT, folded,
                                f"Disallowed LaTeX text macro in active Matplotlib string in {path.name}!",
                            )

            # MED-1: AST-based pre-import thread-env check before ANY numerical import!
            pin_lines, first_num_imp = _ast_thread_env_and_import_lines(tree)
            self.assertLess(first_num_imp, 10**9, f"No numerical import found in {path.name}")
            req_keys = THREAD_ENV_KEYS_MOD3 if path in REQUIRED_MOD3_ENVB_FILES else THREAD_ENV_KEYS_COMMON
            for tk in req_keys:
                self.assertIn(tk, pin_lines, f"{tk} not pinned in os.environ in {path.name}")
                self.assertLess(pin_lines[tk], first_num_imp, f"{tk} (L{pin_lines[tk]}) must be pinned BEFORE numerical import (L{first_num_imp}) in {path.name}")

        # Verify `_release_gpu_pools()` called inside `try...finally:` in s232_xsec_reintegration.py
        xtree = ast.parse((SCRIPT_DIR / "s232_xsec_reintegration.py").read_text(encoding="utf-8"))
        found_finally_release = False
        for node in ast.walk(xtree):
            if isinstance(node, ast.Try) and node.finalbody:
                for sub in ast.walk(ast.Module(body=node.finalbody, type_ignores=[])):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "_release_gpu_pools":
                        found_finally_release = True
        self.assertTrue(found_finally_release, "Missing try...finally: _release_gpu_pools() in s232_xsec_reintegration.py")

        psrc = (SCRIPT_DIR / "s232_make_plots_and_tables.py").read_text(encoding="utf-8")
        self.assertNotIn(DISALLOWED_LATEX_TEXT, psrc)
        self.assertIn('matplotlib.use("Agg")', psrc)

    def test_02_blinding_v31_6view_injection_and_plot_abort(self) -> None:
        guard = s232_xsec.NoRedQBlindingGuardV31
        clean = _make_synthetic_6view_2526_clean(n=4)
        self.assertEqual(
            guard.assert_zero_2526_sr_leak_v31(
                arrs=clean, manifest={"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0}, label="clean_6v"
            ),
            0,
        )

        # Boundary tests: run == 17230 SR MUST PASS; run == 17231 SR MUST ABORT; is_mc == 1 on run 200082 MUST PASS!
        b_17230 = {k: v.copy() for k, v in clean.items()}
        b_17230["run"][0] = 17230
        self.assertEqual(guard.assert_zero_2526_sr_leak_v31(arrs=b_17230, label="run_17230_ok"), 0)

        b_17231 = {k: v.copy() for k, v in clean.items()}
        b_17231["run"][0] = 17231
        with self.assertRaises(RuntimeError):
            guard.assert_zero_2526_sr_leak_v31(arrs=b_17231, label="run_17231_sr_abort")

        b_mc_hi = {k: v.copy() for k, v in clean.items()}
        b_mc_hi["is_mc"][0] = 1
        b_mc_hi["run"][0] = 200082
        b_mc_hi["flags_s231"][0] |= s231_bkg.FLAG_IS_MC
        b_mc_hi["flags_s232"][0] |= s231_bkg.FLAG_IS_MC
        self.assertEqual(guard.assert_zero_2526_sr_leak_v31(arrs=b_mc_hi, label="mc_200082_ok"), 0)

        # Era-A (run <= 17230) W1 edge flip between flags_s231 & flags_s232 MUST NOT false-abort!
        era_a_w1_flip = {k: v.copy() for k, v in clean.items()}
        era_a_w1_flip["flags_s232"][0] ^= np.uint32(s231_bkg.FLAG_IS_W1_PROMPT2H)
        self.assertEqual(guard.assert_zero_2526_sr_leak_v31(arrs=era_a_w1_flip, label="era_a_w1_flip_ok"), 0)

        # Round-4 CRIT-4 regression: 4ST-only C++ overlay with valid 25-26 Cat-B CR muon (daf_valid==0, n_3st==1, W1)
        # MUST PASS pre-splice guard, while truly 0-track (daf_valid==0, n_3st==0) MUST ABORT!
        catb_4st_ov = {
            "uid64": np.array([3001], dtype=np.uint64),
            "run": np.array([20000], dtype=np.uint32),
            "is_mc": np.array([0], dtype=np.uint8),
            "stream_tag": np.array([2], dtype=np.uint8),
            "flags_s232": np.array([s231_bkg.FLAG_IS_COLL | s231_bkg.FLAG_IS_W1_PROMPT2H], dtype=np.uint32),
            "n_3st": np.array([1], dtype=np.uint8),
            "daf_valid": np.array([0], dtype=np.uint8),
            "daf_pz0": np.array([np.nan], dtype=np.float32),
        }
        self.assertEqual(guard.assert_zero_2526_sr_leak_v31(arrs=catb_4st_ov, label="catb_4st_ov_ok"), 0)
        bad_0trk_cpp = {**catb_4st_ov, "n_3st": np.array([0], dtype=np.uint8)}
        with self.assertRaises(RuntimeError):
            guard.assert_zero_2526_sr_leak_v31(arrs=bad_0trk_cpp, label="catb_0trk_cpp_abort")

        # Single-view 6-view (+ daf_) blinding injection: all views outside E_max (pz=30) -> push ONLY 1 view into E_max!
        base_out = _make_synthetic_6view_2526_clean(n=4)
        base_out["flags_s231"][1] = s231_bkg.FLAG_IS_COLL
        base_out["flags_s232"][1] = s231_bkg.FLAG_IS_COLL
        base_out["pmt_q_raw"][1, 0:2] = 2.0
        for pfx in s232_xsec.SIX_VIEW_PREFIXES:
            base_out[f"{pfx}pz0"][1] = 30.0
        self.assertEqual(guard.assert_zero_2526_sr_leak_v31(arrs=base_out, label="all_6_out"), 0)

        for target_pfx in ("orig_", "t3_", "t4_fwd_", "t4_bwd_", "t4_bi_", "t4_daf_", "daf_"):
            with self.subTest(injected_view=target_pfx):
                bad = {k: v.copy() for k, v in base_out.items()}
                bad[f"{target_pfx}pz0"][1] = 220.0
                with self.assertRaises(RuntimeError):
                    guard.assert_zero_2526_sr_leak_v31(arrs=bad, label=f"leak_{target_pfx}")

        # Single-view NaN pz0 (fail-closed!), 0-track colliding 25-26, per-view dt mismatch, dead HV run 20667, run==0, |dc|==1, stream_tag==1!
        bad_nan = {k: v.copy() for k, v in base_out.items()}
        bad_nan["daf_pz0"][1] = np.nan

        bad_0trk = {k: v.copy() for k, v in base_out.items()}
        for pfx in s232_xsec.SIX_VIEW_PREFIXES:
            bad_0trk[f"{pfx}valid"][1] = 0
            bad_0trk[f"{pfx}long_tracks"][1] = 0

        bad_per_view_dt = {k: v.copy() for k, v in clean.items()}
        bad_per_view_dt["t4_daf_dt0"] = np.array([0.0, 9.5, -10.5, -0.3], dtype=np.float32)  # W1 prompt violated!
        bad_per_view_dt["t4_daf_dt1"] = np.array([0.0, -0.2, -0.4, 0.1], dtype=np.float32)

        bad_hv_run = {k: v.copy() for k, v in clean.items()}
        bad_hv_run["run"][1] = 20667  # Dead HV run WITHOUT flag bit!

        bad_run0 = {k: v.copy() for k, v in clean.items()}; bad_run0["run"][0] = 0
        bad_adj = {k: v.copy() for k, v in clean.items()}; bad_adj["dist_coll"][1] = 1
        bad_st1 = {k: v.copy() for k, v in clean.items()}; bad_st1["stream_tag"][1] = 1
        bad_flag_contra = {k: v.copy() for k, v in clean.items()}
        bad_flag_contra["flags_s232"][1] ^= np.uint32(s231_bkg.FLAG_IS_W1_PROMPT2H)
        bad_compact_0trk = {
            "uid64": np.array([2001], dtype=np.uint64),
            "run": np.array([20000], dtype=np.uint32),
            "is_mc": np.array([0], dtype=np.uint8),
            "stream_tag": np.array([2], dtype=np.uint8),
            "flags_s232": np.array([s231_bkg.FLAG_IS_COLL | s231_bkg.FLAG_IS_W1_PROMPT2H], dtype=np.uint32),
            "n_3st": np.array([0], dtype=np.uint8),
            "daf_valid": np.array([0], dtype=np.uint8),
            "daf_pz0": np.array([np.nan], dtype=np.float32),
        }

        for nm, arr_bad in (
            ("single_view_nan", bad_nan),
            ("zero_track_2526", bad_0trk),
            ("per_view_dt_mismatch", bad_per_view_dt),
            ("dead_hv_run_20667", bad_hv_run),
            ("run_zero", bad_run0),
            ("adj_bcid_1", bad_adj),
            ("stream_tag_1_2526", bad_st1),
            ("flags_s231_s232_contradiction", bad_flag_contra),
            ("compact_zero_track_2526", bad_compact_0trk),
        ):
            with self.subTest(edge_leak=nm):
                with self.assertRaises(RuntimeError):
                    guard.assert_zero_2526_sr_leak_v31(arrs=arr_bad, label=nm)

        # Manifest & Gate A2 forbidden tokens (using guarded constants so test_01 AST scan stays 100% clean!)
        with self.assertRaises(RuntimeError):
            guard.assert_zero_2526_sr_leak_v31(manifest={"schema_version": 23201}, label="missing_key")
        for bad_tok in (FORBIDDEN_WAVEFORM_TOKENS[0], QUARANTINED_WIDTH_TOKENS[2]) + GATE_A2_PARITY_TEST_TOKENS:
            with self.subTest(gate_a2_reject=bad_tok):
                with self.assertRaises(RuntimeError):
                    s232_xsec.assert_gate_a2_noredq_s232(names=["t4_p0", bad_tok], label=f"reject_{bad_tok}")
        # Legitimate `noredq` metadata and silicon allowlist (`cl_width`, `half_width_u_mm`) MUST pass!
        s232_xsec.assert_gate_a2_noredq_s232(
            names=["t4_p0", "cl_width", "half_width_u_mm", "noredq_verified"], label="gate_a2_allowlist_ok"
        )

        # Nested blinding leak inside plot payloads MUST abort BEFORE creating out_dir!
        with tempfile.TemporaryDirectory() as td:
            d_nest = Path(td) / "must_not_exist_nested_leak"
            with self.assertRaises(RuntimeError):
                s232_plots.export_all_s232_plots_and_tables(
                    align_payload={"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0, "n_sr_events_in_align_fit": 0, "eras": {}},
                    cr_2526_closure={"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0, "slices": {}},
                    rungs_payload={"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0, "rungs": {}},
                    bench_payload={"blinding_leaked_data_2526": 0, "methods": {}},
                    ablation_payload={"blinding_leaked_data_2526": 0, "models": {}},
                    partial_ift_payload={"blinding_leaked_data_2526": 0, "by_n_ift": {}},
                    orthog7_payload={"blinding_leaked_data_2526": 0, "variables": {}},
                    bkg_by_scheme={"S232-Opt": {"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0, "totals_by_category": {}}},
                    master_payload={"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0, "by_scheme": {"S232-Opt": {"era_a_2224_closure": {"data_2526_sr_rows": 1}}}},
                    xsec_35_opt={"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0},
                    out_dir=d_nest,
                )
            self.assertFalse(d_nest.exists(), "Plot exporter created out_dir despite nested data_2526_sr_rows == 1!")

    def test_03_splice_uid64_immutability_cpp_schema_and_fail_closed(self) -> None:
        rng = np.random.default_rng(23203)
        n = 50
        uids = np.arange(5000, 5000 + n, dtype=np.uint64)
        base_soa = {
            "uid64": uids.copy(),
            "run": np.full(n, 15500, dtype=np.uint32),
            "event_id": np.arange(100, 100 + n, dtype=np.int64),
            "is_mc": np.ones(n, dtype=np.uint8),
            "t4_valid": np.zeros(n, dtype=np.uint8),
            "t4_p0": np.full(n, 150.0, dtype=np.float32),
            "t4_pz0": np.full(n, 149.0, dtype=np.float32),
            "t4_hit_set": np.zeros(n, dtype=np.uint32),
            "t3_valid": np.ones(n, dtype=np.uint8),
            "t3_p0": rng.uniform(120.0, 500.0, size=n).astype(np.float32),
            "t3_r_max_s123": rng.uniform(10.0, 80.0, size=n).astype(np.float32),
            "orig_p0": rng.uniform(120.0, 500.0, size=n).astype(np.float32),
            "pmt_q_raw": rng.uniform(1.0, 90.0, size=(n, 16)).astype(np.float32),
            QUARANTINED_WIDTH_TOKENS[1]: np.zeros((n, 16), dtype=np.float32),  # Inert frozen S231 storage column!
            "calo_e_tot": rng.uniform(5.0, 200.0, size=n).astype(np.float32),
            "truth_vz_mm": rng.uniform(-2900.0, -2100.0, size=n).astype(np.float32),
            "sample_weight": rng.uniform(0.1, 0.4, size=n),
        }
        snap = {k: base_soa[k].copy() for k in ("t3_p0", "orig_p0", "pmt_q_raw", "calo_e_tot", "truth_vz_mm", "sample_weight")}

        # Shuffled C++ `s232_7d_pb_daf_engine.cxx` lowercase schema overlay
        pick = rng.choice(n, size=20, replace=False)
        ov = {
            "uid64": uids[pick],
            "run": base_soa["run"][pick],
            "event_id": base_soa["event_id"][pick],
            "daf_valid": np.ones(20, dtype=np.uint8),
            "daf_p0": np.full(20, 312.5, dtype=np.float32),
            "daf_pz0": np.full(20, 311.0, dtype=np.float32),
            "t4_hit_set": np.full(20, np.uint32(0x3F), dtype=np.uint32),  # Legacy C++ bits 0..5 -> MUST shift to 18..23!
            "n_planes_active": np.full(20, 5, dtype=np.uint8),
            "n_layers_active": np.full(20, 3, dtype=np.uint8),
            "m7_kappa_bma": np.full(20, -1.0 / 312.5, dtype=np.float64),
            "m7_sigma_kappa_bma": np.full(20, 0.0004, dtype=np.float64),
            "z_kappa_exact": np.full(20, 0.35, dtype=np.float64),
            "ln_bf_ift": np.full(20, 12.5, dtype=np.float64),
            "scheme_C2_cat_id": np.array([1] * 12 + [2] * 4 + [3] * 2 + [0] * 2, dtype=np.int8),
        }
        sp_soa, sp_sc, aud = s232_xsec.splice_s232_into_s231_soa(
            base_soa, ov, scheme_tag="S232-Opt", cat_id_encoding="s232_0_3", verify_immutability=True
        )
        self.assertEqual(aud["n_matched"], 20)
        self.assertAlmostEqual(aud["match_rate_pct"], 100.0, places=12)
        self.assertTrue(np.all(sp_soa["t4_p0"][pick] == 312.5))
        self.assertTrue(np.all(base_soa["t4_p0"] == 150.0))  # Base immutable!
        # Verify CRIT-3: legacy C++ bits 0..5 shifted to canonical bits 18..23 on Cat-A, and zeroed on Cat-B2!
        self.assertEqual(int((sp_soa["t4_hit_set"][pick[0]] >> 18) & 0x3F), 0x3F)
        self.assertEqual(int((sp_soa["t4_hit_set"][pick[16]] >> 18) & 0x3F), 0)
        self.assertEqual(int(sp_soa["t4_n_hits_st0"][pick[16]]), 0)
        # Verify CRIT-2: CAT_FAIL rows (indices 18..19) have t4_valid==0 and dchi2_ift==99.0!
        self.assertEqual(int(sp_soa["t4_valid"][pick[18]]), 0)
        self.assertAlmostEqual(float(sp_sc["dchi2_ift"][pick[18]]), 99.0, places=6)
        # Verify fresh BMA S_q_4st = |kappa| / sigma_kappa = (1/312.5)/0.0004 = 8.0!
        self.assertIn("S_q_4st", sp_sc)
        self.assertAlmostEqual(float(sp_sc["S_q_4st"][pick[0]]), 8.0, places=10)
        self.assertIn("z_kappa_exact", sp_sc)
        self.assertIn("ln_bf_ift", sp_sc)
        for k, orig_copy in snap.items():
            self.assertTrue(np.array_equal(sp_soa[k], orig_copy))

        # Verify CRIT-1: feeding M7-only DAF overlay (no mt_*) to R2 MUST fail closed!
        with self.assertRaises(RuntimeError):
            s232_xsec.splice_s232_into_s231_soa(base_soa, ov, scheme_tag="R2", cat_id_encoding="s232_0_3")

        # Verify CRIT-1: R2 splice from ragged `mt_*` extrapolates t4_x_vn/y_vn/x_v1/y_v1 & does NOT bleed DAF scores!
        n_ov_mt = 2
        s123_ids_ev = np.array([100 + i for i in range(12)], dtype=np.uint64)
        mt_ov = {
            "uid64": uids[:2], "run": base_soa["run"][:2], "event_id": base_soa["event_id"][:2],
            "daf_valid": np.ones(n_ov_mt, dtype=np.uint8),
            "m7_kappa_bma": np.full(n_ov_mt, -0.005, dtype=np.float64),
            "m7_sigma_kappa_bma": np.full(n_ov_mt, 0.0005, dtype=np.float64),
            "mt_evt_off": np.array([0, 2, 4], dtype=np.int64),
            "mt_coll": np.array([0, 4, 0, 4], dtype=np.uint8),
            "mt_rank": np.array([0, 0, 0, 0], dtype=np.uint8),
            "mt_charge": np.array([-1, -1, 1, 1], dtype=np.int8),
            "mt_n_layers": np.array([9, 12, 9, 12], dtype=np.int32),
            "mt_n_hits_st0": np.array([0, 6, 0, 6], dtype=np.int32),
            "mt_n_planes_st0": np.array([0, 3, 0, 3], dtype=np.int32),
            "mt_hit_set": np.array([0, 0x3F, 0, 0x3F], dtype=np.uint32),
            "mt_p0": np.array([200.0, 205.0, 300.0, 305.0], dtype=np.float32),
            "mt_px0": np.array([0.0, 2.05, 0.0, -3.05], dtype=np.float32),
            "mt_py0": np.array([0.0, -2.05, 0.0, 3.05], dtype=np.float32),
            "mt_pz0": np.array([200.0, 205.0, 300.0, 305.0], dtype=np.float32),
            "mt_x0": np.array([0.0, 10.0, 0.0, -5.0], dtype=np.float32),
            "mt_y0": np.array([0.0, 5.0, 0.0, -8.0], dtype=np.float32),
            "mt_z0": np.array([0.0, -1885.0, 0.0, -1885.0], dtype=np.float32),
            "mt_chi2": np.array([10.0, 14.0, 10.0, 15.0], dtype=np.float32),
            "mt_ndof": np.array([12.0, 16.0, 12.0, 16.0], dtype=np.float32),
            "mt_r_max_s123": np.array([40.0, 42.0, 35.0, 36.0], dtype=np.float32),
            "mt_r_max_all": np.array([40.0, 42.0, 35.0, 36.0], dtype=np.float32),
            "mt_s123_off": np.array([0, 12, 24, 36, 48], dtype=np.int64),
            "mt_s123_len": np.array([12, 12, 12, 12], dtype=np.uint8),
            "mt_s123_ids": np.tile(s123_ids_ev, 4),
        }
        # Verify CRIT-1 (R4): inert frozen S231 storage duration col allowed, while in Stage 232 overlay MUST ABORT!
        with self.assertRaises(RuntimeError):
            s232_xsec.splice_s232_into_s231_soa(
                base_soa, {**ov, QUARANTINED_WIDTH_TOKENS[1]: np.zeros(20, dtype=np.float32)}, scheme_tag="S232-Opt"
            )
        # Verify MED-2 (R4): legacy bit 0 -> canonical bit 23 (23-k order), and 3ST-only St1-3 bits NOT falsely promoted!
        self.assertEqual(
            int(s232_xsec._normalize_t4_hit_set_ift_bits(np.array([1], dtype=np.uint32))[0]),
            1 << 23,
        )
        self.assertEqual(
            int(s232_xsec._normalize_t4_hit_set_ift_bits(np.array([0x41], dtype=np.uint32))[0]),
            0x41,
        )

        # Verify CRIT-2 (R4): stale R0 s231_scores (scheme_C2_cat_id, t4_n_hits_st0=0, S_q_4st=NaN) MUST NOT shadow R2 mt_*!
        stale_r0_scores = {
            "scheme_C2_cat_id": np.full(n, s231_bkg.CAT_B1_3ST_SHWFB, dtype=np.int8),
            "t4_n_hits_st0": np.zeros(n, dtype=np.int32),
            "t4_n_planes_st0": np.zeros(n, dtype=np.int32),
            "S_q_4st": np.full(n, np.nan, dtype=np.float64),
        }
        sp_r2, sc_r2, aud_r2 = s232_xsec.splice_s232_into_s231_soa(
            base_soa, mt_ov, scheme_tag="R2", s231_scores=stale_r0_scores, verify_immutability=True
        )
        self.assertAlmostEqual(float(sp_r2["t4_p0"][0]), 205.0, places=4)
        # tx = 0.01, x0 = 10 at z0 = -1885 -> x_vn at -3112 = 10 + 0.01 * (-1227) = -2.27 mm!
        self.assertAlmostEqual(float(sp_r2["t4_x_vn"][0]), -2.27, places=2)
        self.assertNotIn("m7_kappa_bma", sc_r2, "DAF m7_kappa_bma MUST NOT bleed into R2!")
        self.assertNotIn("scheme_C2_cat_id", sc_r2, "Stale R0 scheme_C2_cat_id MUST be cleared on R2 mt_*!")
        self.assertFalse(aud_r2["s232_cat_id_updated"])
        self.assertNotIn("S_q_4st", sc_r2, "Stale R0 S_q_4st=NaN MUST be cleared on R2!")
        self.assertEqual(int(sc_r2["t4_n_hits_st0"][0]), 6, "R2 mt_* t4_n_hits_st0 MUST update spliced_scores!")
        self.assertEqual(int((sp_r2["t4_hit_set"][0] >> 18) & 0x3F), 0x3F)

        # Fail-closed checks: None overlay on non-R0, unmatched uid64, mismatched event_id, ambiguous cat_id_encoding="auto"
        with self.assertRaises(RuntimeError):
            s232_xsec.splice_s232_into_s231_soa(base_soa, None, scheme_tag="S232-Opt")
        with self.assertRaises(RuntimeError):
            s232_xsec.splice_s232_into_s231_soa(base_soa, {**ov, "uid64": np.append(ov["uid64"][:-1], np.uint64(999999))}, scheme_tag="S232-Opt")
        with self.assertRaises(RuntimeError):
            s232_xsec.splice_s232_into_s231_soa(base_soa, {**ov, "event_id": ov["event_id"] + 1}, scheme_tag="S232-Opt")
        with self.assertRaises(ValueError):
            s232_xsec._normalize_cat_id_to_s231(np.array([0, 1, 2], dtype=np.int8), encoding="auto")

    def test_04_production_18plane_bipartite_and_nonvacuous_catb2_fallback(self) -> None:
        # HIGH-3: Invoke REAL production `solve_event_bipartite_pairing` & `classify_4class_lossless_taxonomy`!
        t3_lead = np.array([1000 + p for p in range(18)], dtype=np.uint64)
        t3_sec = np.array([2000 + p for p in range(16)], dtype=np.uint64)
        t4_swapped_0 = np.array([2000 + p for p in range(15)] + [1000, 1001], dtype=np.uint64)
        t4_true_mu_1 = np.array([1000 + p for p in range(17)] + [9999], dtype=np.uint64)

        m_idx, m_ov = s232_bench.solve_event_bipartite_pairing([t3_lead, t3_sec], [t4_swapped_0, t4_true_mu_1])
        self.assertEqual(m_idx[0], 1, "Production bipartite pairing MUST recover swapped matched t4*!")
        self.assertEqual(m_idx[1], 0)
        self.assertGreater(m_ov[0].jaccard, 0.85)

        # Production 4-class lossless taxonomy with Cat-A, Cat-B1, AND Cat-B2 populated!
        n = 120
        rng = np.random.default_rng(23204)
        base3 = np.ones(n, dtype=bool)
        has_m4 = np.arange(n) < 100
        r4 = np.where((np.arange(n) >= 70) & (np.arange(n) < 85), 1, 0)  # 15 LeadTrack swaps!
        jac = np.where(has_m4, 0.90, 0.0)
        hift = np.arange(n) < 95
        pass_a = np.arange(n) < 80
        pbsb = np.arange(n) >= 105  # 15 genuine Cat-B2 events!
        tax = s232_bench.classify_4class_lossless_taxonomy(base3, has_m4, r4, jac, hift, pass_a, pbsb)
        self.assertEqual(tax["summary"]["n_lost_a1_minus_c2"], 0)
        self.assertGreater(int(np.count_nonzero(tax["cat_a"])), 0)
        self.assertGreater(int(np.count_nonzero(tax["cat_b1"])), 0)
        self.assertEqual(int(np.count_nonzero(tax["cat_b2"])), 15)

        # Also verify spliced S232-Opt inside eval_scheme_masks with real Cat-A, Cat-B1 (consistency fail), & Cat-B2!
        ev = {
            "uid64": np.arange(1, n + 1, dtype=np.uint64),
            "run": np.full(n, 200082, dtype=np.uint32),
            "event_id": np.arange(1, n + 1, dtype=np.int64),
            "flags_s231": np.full(n, s231_bkg.FLAG_IS_MC | s231_bkg.FLAG_IS_COLL, dtype=np.uint32),
            "dist_coll": np.zeros(n, dtype=np.int32),
            "t4_valid": (np.arange(n) < 105).astype(np.uint8),
            "t3_valid": np.ones(n, dtype=np.uint8),
            "t4_p0": rng.uniform(130.0, 800.0, size=n).astype(np.float32),
            "t4_pz0": rng.uniform(130.0, 800.0, size=n).astype(np.float32),
            "t3_p0": rng.uniform(130.0, 800.0, size=n).astype(np.float32),
            "t3_pz0": rng.uniform(130.0, 800.0, size=n).astype(np.float32),
            "t4_charge": rng.choice(np.array([-1, 1], dtype=np.int8), size=n),
            "t3_charge": rng.choice(np.array([-1, 1], dtype=np.int8), size=n),
            "t4_r_max_s123": rng.uniform(5.0, 92.0, size=n).astype(np.float32),
            "t3_r_max_s123": rng.uniform(5.0, 92.0, size=n).astype(np.float32),
            "t4_x0": rng.uniform(-35.0, 35.0, size=n).astype(np.float32),
            "t4_y0": rng.uniform(-35.0, 35.0, size=n).astype(np.float32),
            "t4_z0": np.full(n, -1885.0, dtype=np.float32),
            "t3_x_v2": rng.uniform(-35.0, 35.0, size=n).astype(np.float32),
            "t3_y_v2": rng.uniform(-35.0, 35.0, size=n).astype(np.float32),
            "t4_x_vn": rng.uniform(-30.0, 30.0, size=n).astype(np.float32),
            "t4_y_vn": rng.uniform(-30.0, 30.0, size=n).astype(np.float32),
            "t3_x_vn": rng.uniform(-30.0, 30.0, size=n).astype(np.float32),
            "t3_y_vn": rng.uniform(-30.0, 30.0, size=n).astype(np.float32),
            "t4_hit_set": np.where(np.arange(n) < 105, np.uint32(0x3F << 18), np.uint32(0)),
            "n_clusters0": np.where(np.arange(n) >= 105, 2, 25).astype(np.int32),
            "pmt_q_raw": np.tile(np.array([2.0, 2.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0], dtype=np.float32), (n, 1)),
            "pmt_q_fit": np.tile(np.array([2.0, 2.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0], dtype=np.float32), (n, 1)),
            "pmt_status": np.zeros((n, 16), dtype=np.int32),
        }
        ev["pmt_q_raw"][105:, s231_bkg.PMT_V10] = 5.0
        ev["pmt_q_raw"][105:, s231_bkg.PMT_V11] = 5.0
        ov = {
            "uid64": ev["uid64"], "run": ev["run"], "event_id": ev["event_id"],
            "daf_valid": ev["t4_valid"], "scheme_C2_cat_id": tax["cat_id"],
        }
        sp_ev, sp_sc, _ = s232_xsec.splice_s232_into_s231_soa(ev, ov, scheme_tag="S232-Opt", cat_id_encoding="s232_0_3")
        m_a1 = s231_bkg.eval_scheme_masks(sp_ev, s231_bkg.S231SchemeRule(scheme="A1"), is_data=False)
        m_c2 = s231_bkg.eval_scheme_masks(sp_ev, s231_bkg.S231SchemeRule(scheme="C2"), sp_sc, is_data=False)
        self.assertEqual(int(np.count_nonzero(m_a1["any_sr"] & (~m_c2["any_sr"]))), 0)
        self.assertEqual(int(np.count_nonzero(m_c2["cat_a"])), 80)
        self.assertEqual(int(np.count_nonzero(m_c2["cat_b1"])), 25)
        self.assertEqual(int(np.count_nonzero(m_c2["cat_b2"])), 15)

    def test_05_s232_6_systematics_theta43_spd_kkt_wiener(self) -> None:
        for n_tr in (35, 30):
            with self.subTest(n_truth_bins=n_tr):
                prob = _make_synthetic_unfolding_problem_s232(n_truth_bins=n_tr, sparse_bins=True, seed=23205 + n_tr)
                Ya, Yb1, Yb2 = prob["Ya"], prob["Yb1"], prob["Yb2"]
                m_a, m_b1 = Ya.shape[0], Yb1.shape[0]
                m_full = m_a + m_b1 + Yb2.shape[0]
                s_vec = np.sum(np.vstack([Ya, Yb1, Yb2]), axis=1)
                rng = np.random.default_rng(23255 + n_tr)

                # Fail-closed when Level-B templates missing & allow_parametric_fallback=False!
                with self.assertRaises(RuntimeError):
                    s232_xsec.build_full_systematics_matrix_s232(
                        Ya, Yb1, Yb2, prob["Ba"], prob["Bb1"], prob["Bb2"],
                        prob["den_tot"], prob["den_box"], prob["den_lead"],
                        allow_parametric_fallback=False,
                    )

                eig6 = rng.normal(0.0, 0.0008, size=(m_full, 6)) * s_vec[:, None]
                tpls = {
                    "Align_IFT_6DOF": eig6,
                    "Align_S123_RotY": 0.0015 * s_vec,
                    "IFT_LayerEff_DM": np.concatenate([0.004 * np.sum(Ya, axis=1), np.zeros(m_b1 + Yb2.shape[0])]),
                    "Pb_MS_Tail": np.concatenate([0.003 * np.sum(Ya, axis=1), -0.002 * np.sum(Yb1, axis=1), np.zeros(Yb2.shape[0])]),
                    "DAF_Clutter_Sens": np.concatenate([0.0025 * np.sum(Ya, axis=1), np.zeros(m_b1 + Yb2.shape[0])]),
                }
                cov = s232_xsec.build_full_systematics_matrix_s232(
                    Ya, Yb1, Yb2, prob["Ba"], prob["Bb1"], prob["Bb2"],
                    prob["den_tot"], prob["den_box"], prob["den_lead"],
                    align_model="M2", halbach_mode="5D",
                    allow_parametric_fallback=False,
                    s232_shifted_templates=tpls, d_mc=prob["d_mc"],
                )
                for sn in s232_xsec.S232_NEW_SYST_NAMES:
                    self.assertIn(sn, cov["s232_injected_systematics"])
                # Verify all 6 Align_IFT_6DOF eigenvectors present!
                eig_names = [nm for nm, _, _ in cov["nuisances"] if nm.startswith("Align_IFT_6DOF_e")]
                self.assertEqual(len(eig_names), 6)

                V_sub = cov["V_mu_tot"][np.ix_(cov["active_idx"], cov["active_idx"])]
                self.assertGreater(float(np.min(np.linalg.eigvalsh(V_sub))), 0.0)

                # Theta43_Migration: exact relative < 1e-14, rank >= 3, negative Cat-A / positive Cat-B1!
                t43 = [v for _, gp, v in cov["nuisances"] if gp == "Theta43_Migration"]
                self.assertEqual(len(t43), 6)
                self.assertGreaterEqual(int(np.linalg.matrix_rank(np.column_stack(t43))), 3)
                for vec_t in t43:
                    self.assertLess(abs(float(np.sum(vec_t))) / max(1.0, float(np.sum(np.abs(vec_t)))), 1e-14)
                    self.assertLess(float(np.sum(vec_t[:m_a])), 0.0)
                    self.assertGreater(float(np.sum(vec_t[m_a : m_a + m_b1])), 0.0)
                self.assertLess(cov["theta43_max_rel_sum_resid"], 1e-14)

                # 6/6 fake-data closure
                f6 = s231_xsec.run_6_fake_data_closures(cov["Y_stack"], cov["B_stack"], cov, d_mc=cov["d_mc_pruned"], device="cpu")
                self.assertTrue(f6["all_6_passed"])

                # KKT sparse-bin toys with verified lower-bound active-set touches!
                toys = s231_xsec.solve_kkt_projected_newton_toys(
                    cov["Y_stack"], cov["B_stack"], cov, n_toys=250, seed=232001, mu_min=1e-6, tol_kkt=1e-8, device="cpu"
                )
                self.assertEqual(toys["n_converged"], 250)
                self.assertGreater(toys["n_toys_touching_lower_bound"], 20)

                # Wiener-SVD: exact tilted (< 1e-10 sigma) AND Poisson-fluctuated (< 0.5 sigma, non-vacuous weights!)
                lnE_c = s231_xsec.LOG_E_CENTERS_6 if n_tr == 30 else s231_xsec.LOG_E_CENTERS_7
                lnE_z = (np.tile(lnE_c, 5) - float(np.mean(lnE_c))) / max(float(np.std(lnE_c)), 1e-12)
                mu_tilt = 1.0 + 0.08 * lnE_z[cov["active_idx"]]
                n_obs_tilt = cov["B_stack"] + cov["Y_stack"][:, cov["active_idx"]] @ mu_tilt
                plu_exact = s231_xsec.solve_kkt_projected_newton_toys(
                    cov["Y_stack"], cov["B_stack"], cov, n_toys=1, tol_kkt=1e-12, device="cpu", n_obs_override=n_obs_tilt[None, :]
                )
                wsvd_ex = s231_xsec.run_wiener_svd_unfolding(
                    n_obs_tilt, cov["Y_stack"], cov["B_stack"], cov, mu_plu=plu_exact["mu_hat_all"][:, 0]
                )
                self.assertGreater(float(np.mean(wsvd_ex["wiener_weights"])), 0.25)
                self.assertLess(wsvd_ex["max_pull_vs_plu_sigma"], 1e-10)

                n_obs_pois = rng.poisson(n_obs_tilt).astype(np.float64)
                plu_p = s231_xsec.solve_kkt_projected_newton_toys(
                    cov["Y_stack"], cov["B_stack"], cov, n_toys=1, device="cpu", n_obs_override=n_obs_pois[None, :]
                )
                wsvd_p = s231_xsec.run_wiener_svd_unfolding(
                    n_obs_pois, cov["Y_stack"], cov["B_stack"], cov, mu_plu=plu_p["mu_hat_all"][:, 0]
                )
                self.assertTrue(wsvd_p["agreement_lt_0p5_sigma"])

    def test_06_bfake_deflation_eraA_cat_closure_and_2526_cr(self) -> None:
        # 1. Non-vacuous B_fake_sec deflation (BOTH total_yield > 0 AND ul90 deflate + stratified n_layers_123!)
        n = 520
        rng = np.random.default_rng(23206)
        dat_base = {
            "uid64": np.arange(1, n + 1, dtype=np.uint64),
            "event_id": np.arange(1, n + 1, dtype=np.int64),
            "is_mc": np.zeros(n, dtype=np.uint8),
            "run": np.concatenate([np.full(140, 9000), np.full(140, 11500), np.full(240, 15000)]).astype(np.uint32),
            "dist_coll": np.zeros(n, dtype=np.int32),
            "stream_tag": np.ones(n, dtype=np.uint8),
            "flags_s231": np.full(n, s231_bkg.FLAG_IS_COLL, dtype=np.uint32),
            "sample_weight": np.ones(n, dtype=np.float64),
            "t4_valid": np.zeros(n, dtype=np.uint8),
            "t3_valid": np.ones(n, dtype=np.uint8),
            "t4_p0": rng.uniform(120.0, 400.0, size=n).astype(np.float32),
            "t4_pz0": rng.uniform(120.0, 400.0, size=n).astype(np.float32),
            "t3_p0": rng.uniform(120.0, 400.0, size=n).astype(np.float32),
            "t3_pz0": rng.uniform(120.0, 400.0, size=n).astype(np.float32),
            "t4_px0": rng.normal(0.0, 0.3, size=n).astype(np.float32),
            "t4_py0": rng.normal(0.0, 0.3, size=n).astype(np.float32),
            "t3_px0": rng.normal(0.0, 0.3, size=n).astype(np.float32),
            "t3_py0": rng.normal(0.0, 0.3, size=n).astype(np.float32),
            "t4_charge": np.full(n, -1, dtype=np.int8),
            "t3_charge": np.full(n, -1, dtype=np.int8),
            "t4_r_max_s123": rng.uniform(10.0, 80.0, size=n).astype(np.float32),
            "t3_r_max_s123": rng.uniform(10.0, 80.0, size=n).astype(np.float32),
            "t4_x0": rng.uniform(-25.0, 25.0, size=n).astype(np.float32),
            "t4_y0": rng.uniform(-25.0, 25.0, size=n).astype(np.float32),
            "t4_z0": np.full(n, -1885.0, dtype=np.float32),
            "t3_x_v2": rng.uniform(-25.0, 25.0, size=n).astype(np.float32),
            "t3_y_v2": rng.uniform(-25.0, 25.0, size=n).astype(np.float32),
            "t4_x_vn": rng.uniform(-25.0, 25.0, size=n).astype(np.float32),
            "t4_y_vn": rng.uniform(-25.0, 25.0, size=n).astype(np.float32),
            "t3_x_vn": rng.uniform(-25.0, 25.0, size=n).astype(np.float32),
            "t3_y_vn": rng.uniform(-25.0, 25.0, size=n).astype(np.float32),
            "t4_n_layers": np.full(n, 12, dtype=np.int32),
            "t3_n_layers": np.where((np.arange(n) % 2) == 0, 8, 9).astype(np.int32),
            "t4_ndof": np.full(n, 18.0, dtype=np.float32),
            "t3_ndof": np.full(n, 12.0, dtype=np.float32),
            "t4_chi2": np.full(n, 18.0, dtype=np.float32),
            "t3_chi2": np.full(n, 12.0, dtype=np.float32),
            "t4_hit_set": np.where(np.arange(n) < 260, np.uint32(0x3F << 18), np.uint32(0)),
            "n_clusters0": np.where((np.arange(n) >= 285) & (np.arange(n) < 300), 2, 20).astype(np.int32),
            "pmt_q_raw": np.tile(np.array([2.0, 2.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0], dtype=np.float32), (n, 1)),
            "pmt_q_fit": np.tile(np.array([2.0, 2.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0], dtype=np.float32), (n, 1)),
            "pmt_loc": np.tile(np.array([0.0, 0.0, 33.0, 33.0, 33.165, 33.165, 33.0, 33.0, 33.0, 33.0, 53.625, 53.625, 53.625, 53.625, 55.0, 55.0], dtype=np.float32), (n, 1)),
            "pmt_status": np.zeros((n, 16), dtype=np.int32),
        }
        # SR rows: [0:260] Cat-A, [260:285] Cat-B1, [285:300] Cat-B2 (v1 quiet + nc0=2 + nh0=0)
        dat_base["t4_valid"][:260] = 1
        dat_base["pmt_q_raw"][285:300, s231_bkg.PMT_V10] = 5.0
        dat_base["pmt_q_raw"][285:300, s231_bkg.PMT_V11] = 5.0
        # CR [62, 70) rows [300:380]: 60 tight (chi2/ndof=1), 20 loose-only (chi2/ndof=15 -> non-zero fake rate!)
        dat_base["t3_pz0"][300:380] = 66.0; dat_base["t4_pz0"][300:380] = 66.0
        dat_base["t3_chi2"][360:380] = 180.0  # 180/12 = 15.0 in [10, 20) -> loose & !tight!
        # W1 prompt rows [380:460]: 100% tight (chi2/ndof=1.0 -> eps_real = 1.0)
        dat_base["flags_s231"][380:460] |= s231_bkg.FLAG_IS_W1_PROMPT2H
        dat_base["pmt_q_raw"][380:460, 0:2] = 95.0
        dat_base["t3_pz0"][380:460] = 60.0; dat_base["t4_pz0"][380:460] = 60.0
        # Fake-enriched rows [460:520]: fails scint; [460:476] (8/stratum) have c2n=7.0 in [5, 10) -> eps_fake = 8/30 = 0.267!
        dat_base["pmt_q_fit"][460:, s231_bkg.PMT_V20] = 5.0
        dat_base["t3_chi2"][460:476] = 84.0   # 84/12 = 7.0 (in [5, 10) -> fake-enriched & tight!)
        dat_base["t3_chi2"][476:] = 192.0     # 192/12 = 16.0 (in [10, 20) -> fake-enriched & loose-only!)

        eng = s232_xsec.S232Unified43STBkgEngine({"manifest": {"blinding_leaked_data_2526": 0}, "samples": {"data": dat_base}})
        rule_c2 = s231_bkg.S231SchemeRule(scheme="C2")
        bf_big = eng.evaluate_b_fake_sec(rule_c2, cat_scope="Cat-B1", n_cand_sr=400.0)
        bf_small = eng.evaluate_b_fake_sec(rule_c2, cat_scope="Cat-B1", n_cand_sr=100.0)
        self.assertTrue(bf_big.diagnostics["n_layers_123_stratified"]["used"])
        self.assertGreater(bf_big.total_yield, 1.0, "Non-vacuous B_fake_sec test requires total_yield > 0!")
        self.assertLess(bf_small.total_yield, bf_big.total_yield)
        self.assertLess(bf_small.ul90, bf_big.ul90)

        # 2. Era-A individual Cat-A, Cat-B1, Cat-B2, & Inclusive C2 + finite subera_chi2_ndof + 25-26 SR abort!
        era_a = s232_xsec.evaluate_era_a_individual_cat_closure_s232(
            dat_base,
            {"blinding_leaked_data_2526": 0},
            rule_c2,
            {"Cat-A": (258.0, 12.0), "Cat-B1": (24.0, 3.0), "Cat-B2": (14.5, 2.0), "Inclusive_C2": (296.5, 12.0)},
            pred_by_subera_cat_a={"2022": (135.0, 8.0), "2023": (125.0, 8.0)},
        )
        self.assertEqual(era_a["n_obs_cat_a"], 260)
        self.assertEqual(era_a["n_obs_cat_b1"], 25)
        self.assertEqual(era_a["n_obs_cat_b2"], 15)
        self.assertTrue(math.isfinite(era_a["subera_chi2_ndof"]))
        self.assertTrue(era_a["all_key_cats_within_2sigma"])

        dat_2526_leak = {k: v.copy() for k, v in dat_base.items()}
        dat_2526_leak["run"][0] = 20000
        with self.assertRaises(RuntimeError):
            s232_xsec.evaluate_era_a_individual_cat_closure_s232(
                dat_2526_leak, {"blinding_leaked_data_2526": 0}, rule_c2, {"Cat-A": (258.0, 12.0)}
            )

        # 3. Same-z-plane 2025-2026 CR alignment closure: aligned PASS, misaligned dz=-25.4 mm FAIL, stream_tag==1 / missing ABORT!
        ncr = 240
        # Deterministic even-symmetric residuals strictly orthogonal to [1, ty_slice] -> exact 0-slope, 0% flake risk!
        ty_slice = np.linspace(-0.022, 0.022, 80, dtype=np.float64)
        ty = np.tile(ty_slice, 3)
        half_sym = np.where((np.arange(40) % 2) == 0, 1.0, -1.0)
        even_80 = np.concatenate([half_sym, half_sym[::-1]])
        even_240 = np.tile(even_80, 3)
        p_half = np.linspace(60.0, 260.0, 40, dtype=np.float64)
        p3 = np.tile(np.concatenate([p_half, p_half[::-1]]), 3)
        z0_4 = np.full(ncr, -1885.0, dtype=np.float64)
        y_v2_3 = np.tile(np.linspace(-18.0, 18.0, 80, dtype=np.float64), 3)
        # Exact field-free propagation from z_V2 = -1609.65 mm to z0_4 = -1885.0 mm!
        y_at_z4_true = y_v2_3 + ty * (z0_4 - s231_bkg.Z_IFT_MM)

        cr_2526 = {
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
            "t0_down_4st": np.zeros(ncr, dtype=np.float32),
            "t0_down_3st": np.zeros(ncr, dtype=np.float32),
            "dt0_4st": np.zeros(ncr, dtype=np.float32),
            "dt1_4st": np.zeros(ncr, dtype=np.float32),
            "dt0_3st": np.zeros(ncr, dtype=np.float32),
            "dt1_3st": np.zeros(ncr, dtype=np.float32),
            "t3_valid": np.ones(ncr, dtype=np.uint8),
            "t4_valid": np.ones(ncr, dtype=np.uint8),
            "t3_r_max_s123": rng.uniform(5.0, 80.0, size=ncr).astype(np.float32),
            "t4_r_max_s123": rng.uniform(5.0, 80.0, size=ncr).astype(np.float32),
            "t3_p0": p3.astype(np.float32),
            "t3_pz0": p3.astype(np.float32),
            "t3_py0": (p3 * ty).astype(np.float32),
            "t3_charge": np.ones(ncr, dtype=np.int8),
            "t4_p0": (p3 + 0.15 * even_240).astype(np.float32),
            "t4_pz0": p3.astype(np.float32),
            "t4_py0": (p3 * ty).astype(np.float32),
            "t4_charge": np.ones(ncr, dtype=np.int8),
            "t3_x_v2": rng.uniform(-30.0, 30.0, size=ncr).astype(np.float32),
            "t3_y_v2": y_v2_3.astype(np.float32),
            "t4_y0": (y_at_z4_true + 0.05 * even_240).astype(np.float32),
            "t4_z0": z0_4.astype(np.float32),
            "t3_n_layers": np.full(ncr, 9, dtype=np.int32),
            "t3_chi2": np.full(ncr, 10.0, dtype=np.float32),
            "t3_ndof": np.full(ncr, 12.0, dtype=np.float32),
            "n_clusters0": np.full(ncr, 6, dtype=np.int32),
        }
        cr_ok = s232_xsec.evaluate_2526_cr_alignment_closure_s232(cr_2526, {"blinding_leaked_data_2526": 0})
        self.assertTrue(cr_ok["gate_b4_passed"], f"Same-z aligned CR failed: {cr_ok}")
        self.assertLess(abs(cr_ok["slices"]["2025_2026_AllCR"]["dy_dty_mm"]), 1.0)
        self.assertTrue(math.isfinite(cr_ok["slices"]["2025_2026_AllCR"]["f_4_given_3_abs_ty_span"]))

        # Misaligned dz = -25.4 mm MUST FAIL Gate B4!
        cr_mis = {k: v.copy() for k, v in cr_2526.items()}
        cr_mis["t4_y0"] = (y_at_z4_true - 25.4 * ty + 0.05 * even_240).astype(np.float32)
        cr_mis_res = s232_xsec.evaluate_2526_cr_alignment_closure_s232(cr_mis, {"blinding_leaked_data_2526": 0})
        self.assertFalse(cr_mis_res["gate_b4_passed"])
        self.assertLess(cr_mis_res["slices"]["2025_2026_AllCR"]["dy_dty_mm"], -20.0)

        # Non-CR stream_tag == 1 OR missing stream_tag on run > 17230 MUST ABORT!
        cr_bad_st = {k: v.copy() for k, v in cr_2526.items()}
        cr_bad_st["stream_tag"][0] = 1
        with self.assertRaises(RuntimeError):
            s232_xsec.evaluate_2526_cr_alignment_closure_s232(cr_bad_st, {"blinding_leaked_data_2526": 0})
        cr_no_st = {k: v.copy() for k, v in cr_2526.items() if k != "stream_tag"}
        with self.assertRaises(RuntimeError):
            s232_xsec.evaluate_2526_cr_alignment_closure_s232(cr_no_st, {"blinding_leaked_data_2526": 0})

    def test_07_r0_regression_overlay_loader_and_reintegrate_e2e(self) -> None:
        # 1. R0 regression check with non-None overlay MUST ignore overlay & match frozen Stage 231 bit-for-bit!
        clean = _make_synthetic_6view_2526_clean(n=4)
        dummy_ov = {"uid64": clean["uid64"], "run": clean["run"], "event_id": clean["event_id"], "daf_p0": np.full(4, 999.0, dtype=np.float32)}
        sp_soa, sp_sc, aud = s232_xsec.splice_s232_into_s231_soa(clean, dummy_ov, scheme_tag="R0", is_data=True)
        self.assertEqual(aud["mode"], "r0_passthrough")
        self.assertTrue(np.array_equal(sp_soa["t4_p0"], clean["t4_p0"]))

        # 2. C++ scalar `.npz` overlay loader (`load_s232_overlay_npz`) positive + negative blinding tests
        with tempfile.TemporaryDirectory() as td:
            p_ok = Path(td) / "s232_daf_overlay_data.npz"
            np.savez(
                p_ok,
                schema_version=np.uint32(23201),
                blinding_leaked_data_2526=np.uint64(0),
                data_2526_sr_rows=np.uint64(0),
                uid64=np.array([1001, 1002], dtype=np.uint64),
                event_id=np.array([11, 12], dtype=np.uint64),
                run=np.array([20000, 20001], dtype=np.uint32),
                is_mc=np.array([0, 0], dtype=np.uint8),
                stream_tag=np.array([2, 2], dtype=np.uint8),
                flags_s232=np.array([
                    s231_bkg.FLAG_IS_COLL | s231_bkg.FLAG_IS_W1_PROMPT2H | s232_xsec.FLAG_S232_HAS_7D_DAF,
                    s231_bkg.FLAG_IS_NONCOLL_VALID | s232_xsec.FLAG_S232_HAS_7D_DAF,
                ], dtype=np.uint32),
                daf_valid=np.array([1, 1], dtype=np.uint8),
                daf_pz0=np.array([210.0, 180.0], dtype=np.float32),
                mt_coll=np.array([0, 4, 0, 4, 2], dtype=np.uint8),  # Ragged length != n_events!
            )
            loaded = s232_xsec.load_s232_overlay_npz(p_ok, is_data=True)
            self.assertEqual(int(loaded["uid64"].size), 2)

            p_bad = Path(td) / "s232_daf_overlay_leak.npz"
            np.savez(
                p_bad,
                blinding_leaked_data_2526=np.uint64(1),
                data_2526_sr_rows=np.uint64(0),
                uid64=np.array([1001], dtype=np.uint64),
            )
            with self.assertRaises(RuntimeError):
                s232_xsec.load_s232_overlay_npz(p_bad, is_data=True)

        # 3. End-to-end `reintegrate_scheme_s232` on synthetic GENIE + Era-A Data bundle (`R0` & `S232-Opt`)
        rng = np.random.default_rng(23207)
        n_g = 350
        # Populate every 35-bin and 30-bin truth bin cleanly with realistic LOS coordinates (r_vn < 70 mm < 120 mm!)
        tbin35 = np.arange(n_g, dtype=np.int32) % 35
        iy_g = tbin35 // 7
        ie_g = tbin35 % 7
        ie30 = np.where(ie_g <= 3, ie_g, ie_g - 1)
        tbin30 = (iy_g * 6 + ie30).astype(np.int32)
        p_map = np.array([160.0, 360.0, 640.0, 1100.0, 1100.0, 450.0, 160.0])
        q_map = np.array([-1, -1, -1, -1, +1, +1, +1], dtype=np.int8)
        r_rel_map = np.array([150.0, 105.0, 82.0, 55.0, 20.0])  # spans y_mu across all 5 rapidity bins cleanly!
        p0_g = p_map[ie_g].astype(np.float32)
        q_g = q_map[ie_g]
        y_los = 480000.0 * math.tan(-160.0e-6) - 12.0
        y_vn_g = (y_los + r_rel_map[iy_g]).astype(np.float32)  # r_vn = |y_vn_g| <= 69 mm < 120 mm!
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
            "truth_bin35": tbin35,
            "truth_bin30": tbin30,
            "t4_valid": ((np.arange(n_g) % 5) != 0).astype(np.uint8),
            "t3_valid": np.ones(n_g, dtype=np.uint8),
            "t4_p0": p0_g, "t4_pz0": p0_g, "t3_p0": p0_g, "t3_pz0": p0_g,
            "t4_px0": np.zeros(n_g, dtype=np.float32), "t4_py0": np.zeros(n_g, dtype=np.float32),
            "t3_px0": np.zeros(n_g, dtype=np.float32), "t3_py0": np.zeros(n_g, dtype=np.float32),
            "t4_charge": q_g, "t3_charge": q_g,
            "t4_r_max_s123": np.full(n_g, 50.0, dtype=np.float32),
            "t3_r_max_s123": np.full(n_g, 50.0, dtype=np.float32),
            "t4_x0": np.zeros(n_g, dtype=np.float32), "t4_y0": np.zeros(n_g, dtype=np.float32),
            "t4_z0": np.full(n_g, -1885.0, dtype=np.float32),
            "t3_x_v2": np.zeros(n_g, dtype=np.float32), "t3_y_v2": np.zeros(n_g, dtype=np.float32),
            "t4_x_vn": np.zeros(n_g, dtype=np.float32), "t4_y_vn": y_vn_g,
            "t4_x_v1": np.zeros(n_g, dtype=np.float32), "t4_y_v1": y_vn_g,
            "t3_x_vn": np.zeros(n_g, dtype=np.float32), "t3_y_vn": y_vn_g,
            "t3_x_v1": np.zeros(n_g, dtype=np.float32), "t3_y_v1": y_vn_g,
            "t4_hit_set": np.full(n_g, np.uint32(0x3F << 18), dtype=np.uint32),
            "n_clusters0": np.full(n_g, 15, dtype=np.int32),
            "pmt_q_raw": np.tile(np.array([2.0, 2.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0], dtype=np.float32), (n_g, 1)),
            "pmt_q_fit": np.tile(np.array([2.0, 2.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0], dtype=np.float32), (n_g, 1)),
            "pmt_status": np.zeros((n_g, 16), dtype=np.int32),
        }
        # Build integrated Era-A SR + 2025-26 CR Data sample so `reintegrate_scheme_s232` tests full Data splice & closures!
        n_da, n_cr = 40, 80
        n_d = n_da + n_cr
        ty_d = np.concatenate([np.zeros(n_da), np.linspace(-0.022, 0.022, n_cr)])
        half_cr = np.where((np.arange(n_cr // 2) % 2) == 0, 1.0, -1.0)
        even_cr = np.concatenate([np.zeros(n_da), half_cr, half_cr[::-1]])
        p3_d = np.concatenate([np.full(n_da, 220.0), np.full(n_cr, 150.0)])
        z4_d = np.full(n_d, -1885.0, dtype=np.float64)
        yv2_d = np.zeros(n_d, dtype=np.float64)
        y4_d = yv2_d + ty_d * (z4_d - s231_bkg.Z_IFT_MM) + 0.05 * even_cr
        p4_d = p3_d + 0.15 * even_cr
        pq_d = np.tile(np.array([2.0, 2.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0], dtype=np.float32), (n_d, 1))
        pq_d[n_da:, 0:2] = 95.0
        dat_e2e = {
            "uid64": np.arange(50_000, 50_000 + n_d, dtype=np.uint64),
            "event_id": np.arange(1, n_d + 1, dtype=np.int64),
            "run": np.concatenate([np.full(20, 9000), np.full(20, 15000), np.full(n_cr, 20000)]).astype(np.uint32),
            "is_mc": np.zeros(n_d, dtype=np.uint8),
            "stream_tag": np.concatenate([np.full(n_da, 1), np.full(n_cr, 2)]).astype(np.uint8),
            "dist_coll": np.zeros(n_d, dtype=np.int32),
            "flags_s231": np.concatenate([
                np.full(n_da, s231_bkg.FLAG_IS_COLL, dtype=np.uint32),
                np.full(
                    n_cr,
                    s231_bkg.FLAG_IS_COLL | s231_bkg.FLAG_IS_W1_PROMPT2H | s231_bkg.FLAG_DOWN_VALID_4ST
                    | s231_bkg.FLAG_DOWN_VALID_3ST | s231_bkg.FLAG_VN0_CAL_VALID_4ST | s231_bkg.FLAG_VN1_CAL_VALID_4ST,
                    dtype=np.uint32,
                ),
            ]),
            "sample_weight": np.ones(n_d, dtype=np.float64),
            "t0_down_4st": np.zeros(n_d, dtype=np.float32),
            "t0_down_3st": np.zeros(n_d, dtype=np.float32),
            "dt0_4st": np.zeros(n_d, dtype=np.float32),
            "dt1_4st": np.zeros(n_d, dtype=np.float32),
            "dt0_3st": np.zeros(n_d, dtype=np.float32),
            "dt1_3st": np.zeros(n_d, dtype=np.float32),
            "t4_valid": np.ones(n_d, dtype=np.uint8),
            "t3_valid": np.ones(n_d, dtype=np.uint8),
            "t4_p0": p4_d.astype(np.float32), "t4_pz0": p3_d.astype(np.float32),
            "t3_p0": p3_d.astype(np.float32), "t3_pz0": p3_d.astype(np.float32),
            "t4_px0": np.zeros(n_d, dtype=np.float32), "t4_py0": (p3_d * ty_d).astype(np.float32),
            "t3_px0": np.zeros(n_d, dtype=np.float32), "t3_py0": (p3_d * ty_d).astype(np.float32),
            "t4_charge": np.full(n_d, -1, dtype=np.int8), "t3_charge": np.full(n_d, -1, dtype=np.int8),
            "t4_r_max_s123": np.full(n_d, 40.0, dtype=np.float32),
            "t3_r_max_s123": np.full(n_d, 40.0, dtype=np.float32),
            "t4_x0": np.zeros(n_d, dtype=np.float32), "t4_y0": y4_d.astype(np.float32),
            "t4_z0": z4_d.astype(np.float32),
            "t3_x_v2": np.zeros(n_d, dtype=np.float32), "t3_y_v2": yv2_d.astype(np.float32),
            "t4_x_vn": np.zeros(n_d, dtype=np.float32), "t4_y_vn": np.zeros(n_d, dtype=np.float32),
            "t4_x_v1": np.zeros(n_d, dtype=np.float32), "t4_y_v1": np.zeros(n_d, dtype=np.float32),
            "t3_x_vn": np.zeros(n_d, dtype=np.float32), "t3_y_vn": np.zeros(n_d, dtype=np.float32),
            "t3_x_v1": np.zeros(n_d, dtype=np.float32), "t3_y_v1": np.zeros(n_d, dtype=np.float32),
            "t4_n_layers": np.full(n_d, 12, dtype=np.int32), "t3_n_layers": np.full(n_d, 9, dtype=np.int32),
            "t4_chi2": np.full(n_d, 15.0, dtype=np.float32), "t3_chi2": np.full(n_d, 10.0, dtype=np.float32),
            "t4_ndof": np.full(n_d, 18.0, dtype=np.float32), "t3_ndof": np.full(n_d, 12.0, dtype=np.float32),
            "t4_hit_set": np.full(n_d, np.uint32(0x3F << 18), dtype=np.uint32),
            "n_clusters0": np.full(n_d, 8, dtype=np.int32),
            "pmt_q_raw": pq_d, "pmt_q_fit": pq_d.copy(),
            QUARANTINED_WIDTH_TOKENS[1]: np.zeros((n_d, 16), dtype=np.float32),  # Inert frozen S231 storage column!
            "pmt_status": np.zeros((n_d, 16), dtype=np.int32),
        }
        ov_dat = {
            "uid64": dat_e2e["uid64"], "run": dat_e2e["run"], "event_id": dat_e2e["event_id"],
            "is_mc": dat_e2e["is_mc"], "stream_tag": dat_e2e["stream_tag"],
            "flags_s232": dat_e2e["flags_s231"] | np.uint32(s232_xsec.FLAG_S232_HAS_7D_DAF),
            "daf_valid": np.ones(n_d, dtype=np.uint8),
            "daf_p0": dat_e2e["t4_p0"], "daf_pz0": dat_e2e["t4_pz0"],
            "daf_y0": dat_e2e["t4_y0"], "daf_z0": dat_e2e["t4_z0"],
            "scheme_C2_cat_id": np.concatenate([np.full(32, 1), np.full(8, 2), np.full(n_cr, 1)]).astype(np.int8),
        }

        td_json = {"totals": {"bin30": [100.0] * 30, "bin35": [100.0] * 35}}
        bcid_ledger = {
            "bcid_livetime_by_run": {
                "9000": {"n_tap16_coll": 1500, "n_tap16_empty": 2500, "n_tap16_unp_b1": 150, "n_tap16_unp_b2": 160, "n_tap16_bad3564": 0},
                "15000": {"n_tap16_coll": 2000, "n_tap16_empty": 3000, "n_tap16_unp_b1": 200, "n_tap16_unp_b2": 220, "n_tap16_bad3564": 0},
            }
        }
        bundle = {
            "manifest": {"blinding_leaked_data_2526": 0},
            "samples": {"genie": gn, "data": dat_e2e},
            "scores": {}, "calib": {}, "truth_denoms": td_json, "bcid_ledger": bcid_ledger,
        }

        res_r0 = s232_xsec.reintegrate_scheme_s232(bundle, None, scheme_tag="R0", n_toys=20, device="cpu", verify_frozen_timing=False)
        self.assertEqual(res_r0["blinding_leaked_data_2526"], 0)
        self.assertEqual(res_r0["data_2526_sr_rows"], 0)
        self.assertEqual(res_r0["xsec_35bin"]["matrix_M1M2_Cons5D"]["M2_5D"]["s232_injected_systematics"], ["Stage231_Baseline"])
        self.assertEqual(res_r0["era_a_2224_closure"]["n_obs_cat_a"], 40)

        # S232-Opt overlay upgrades 50% of fallback tracks to Cat-A + splices Data Era-A & 25-26 CR!
        cat_opt = np.where((np.arange(n_g) % 10) == 0, 2, 1).astype(np.int8)  # 90% Cat-A, 10% Cat-B1 (s232_0_3)
        ov_gn = {
            "uid64": gn["uid64"], "run": gn["run"], "event_id": gn["event_id"],
            "daf_valid": np.ones(n_g, dtype=np.uint8), "daf_p0": gn["t4_p0"], "daf_pz0": gn["t4_pz0"],
            "m7_kappa_bma": (gn["t4_charge"] / np.maximum(gn["t4_p0"], 1.0)).astype(np.float64),
            "m7_sigma_kappa_bma": np.full(n_g, 1.0e-4, dtype=np.float64),
            "scheme_C2_cat_id": cat_opt,
        }
        res_opt = s232_xsec.reintegrate_scheme_s232(
            bundle, {"genie": ov_gn, "data": ov_dat}, scheme_tag="S232-Opt", n_toys=20, device="cpu",
            verify_frozen_timing=False, allow_parametric_systs=True,
            s232_align_params={"s2_internal_roty_sagitta": {"recommended_syst_anchors_mrad": {"2024": 6.9, "2025": 11.8, "2026": 12.1}}},
        )
        self.assertGreater(res_opt["xsec_35bin"]["signal_yields_by_cat"]["Cat-A"], res_r0["xsec_35bin"]["signal_yields_by_cat"]["Cat-A"])
        self.assertEqual(res_opt["era_a_2224_closure"]["n_obs_cat_a"], 32)
        self.assertEqual(res_opt["era_a_2224_closure"]["n_obs_cat_b1"], 8)
        self.assertTrue(res_opt["cr_2526_alignment_closure"]["gate_b4_passed"])
        self.assertLess(res_opt["xsec_35bin"]["wiener_svd"]["max_pull_vs_plu_sigma"], 1e-10)
        self.assertTrue(res_opt["xsec_35bin"]["fake_data_6_closures"]["all_6_passed"])

        # HIGH-2: Fail-closed when a non-empty background MC sample (`fluka`) lacks a Stage 232 overlay!
        bundle_with_fluka = {**bundle, "samples": {**bundle["samples"], "fluka": {"uid64": np.array([99999], dtype=np.uint64)}}}
        with self.assertRaises(RuntimeError):
            s232_xsec.reintegrate_scheme_s232(
                bundle_with_fluka, {"genie": ov_gn, "data": ov_dat}, scheme_tag="S232-Opt",
                n_toys=10, device="cpu", verify_frozen_timing=False, allow_parametric_systs=True,
            )

    def test_08_all_8_pngs_and_7_tsvs_subprocess_cli(self) -> None:
        align_p = {
            "blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0, "n_sr_events_in_align_fit": 0,
            "eras": {
                e: {"n_cr": 2500 + 300 * i, "dx_mm": 0.1, "dy_mm": -0.1, "dz_mm": -25.4 + 0.2 * i if i < 7 else 0.1,
                    "dz_err_mm": 0.35, "rx_mrad": 0.5, "ry_mrad": -45.0 if i in (1, 2, 3, 4, 5, 6) else 0.2,
                    "ry_err_mrad": 1.2, "rz_mrad": 3.2 if i == 0 else 0.1, "rz_err_mrad": 0.2}
                for i, e in enumerate(("2022", "2023", "24pre", "24CN", "24post", "2025", "2026", "FLUKA_MC"))
            },
        }
        cr2526_r0 = {
            "blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0,
            "slices": {
                "2025_D2": {"n_4st_cr": 1800, "dy_dty_mm": -25.2, "dy_dty_err_mm": 0.6, "dqop_dty_gev_inv_per_rad": 0.032, "dqop_dty_err": 0.002},
                "2025_raw25_D3": {"n_4st_cr": 70000, "dy_dty_mm": -25.5, "dy_dty_err_mm": 0.2, "dqop_dty_gev_inv_per_rad": 0.033, "dqop_dty_err": 0.001},
                "2026_D2": {"n_4st_cr": 9500, "dy_dty_mm": -24.9, "dy_dty_err_mm": 0.4, "dqop_dty_gev_inv_per_rad": 0.031, "dqop_dty_err": 0.0015},
            },
        }
        cr2526_opt = {
            "blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0,
            "slices": {
                "2025_D2": {"n_4st_cr": 1800, "dy_dty_mm": -0.3, "dy_dty_err_mm": 0.6, "dqop_dty_gev_inv_per_rad": 0.0005, "dqop_dty_err": 0.001},
                "2025_raw25_D3": {"n_4st_cr": 70000, "dy_dty_mm": 0.1, "dy_dty_err_mm": 0.2, "dqop_dty_gev_inv_per_rad": -0.0003, "dqop_dty_err": 0.0005},
                "2026_D2": {"n_4st_cr": 9500, "dy_dty_mm": -0.2, "dy_dty_err_mm": 0.4, "dqop_dty_gev_inv_per_rad": 0.0004, "dqop_dty_err": 0.0008},
            },
        }
        rungs_p = {
            "blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0,
            "rungs": {
                "R0": {"obs_cat_a": 457, "pred_cat_a": 668.3, "pull_cat_a": -6.13, "obs_cat_b1": 490, "pred_cat_b1": 295.0, "pull_cat_b1": 5.4, "f_4_given_3_data": 0.48, "f_4_given_3_mc": 0.69},
                "R1": {"obs_cat_a": 540, "pred_cat_a": 670.0, "pull_cat_a": -3.80, "obs_cat_b1": 405, "pred_cat_b1": 292.0, "pull_cat_b1": 3.5, "f_4_given_3_data": 0.57, "f_4_given_3_mc": 0.70},
                "R2": {"obs_cat_a": 710, "pred_cat_a": 745.0, "pull_cat_a": -1.10, "obs_cat_b1": 240, "pred_cat_b1": 215.0, "pull_cat_b1": 1.1, "f_4_given_3_data": 0.75, "f_4_given_3_mc": 0.78},
                "R3": {"obs_cat_a": 770, "pred_cat_a": 790.0, "pull_cat_a": -0.60, "obs_cat_b1": 180, "pred_cat_b1": 170.0, "pull_cat_b1": 0.5, "f_4_given_3_data": 0.81, "f_4_given_3_mc": 0.82},
                "R4": {"obs_cat_a": 830, "pred_cat_a": 838.0, "pull_cat_a": -0.25, "obs_cat_b1": 120, "pred_cat_b1": 122.0, "pull_cat_b1": -0.1, "f_4_given_3_data": 0.87, "f_4_given_3_mc": 0.87},
            },
        }
        bench_p = {
            "blinding_leaked_data_2526": 0,
            "methods": {
                "CKF_4ST_Fwd": {"eff_pct": 76.2, "truth_purity_pct": 92.5, "sigma_dkappa_pct": 14.1, "p_misid_gt1tev_pct": 6.8},
                "CKF_4ST_Bwd": {"eff_pct": 81.5, "truth_purity_pct": 94.1, "sigma_dkappa_pct": 12.8, "p_misid_gt1tev_pct": 5.9},
                "CKF_4ST_Bi": {"eff_pct": 83.4, "truth_purity_pct": 94.6, "sigma_dkappa_pct": 12.3, "p_misid_gt1tev_pct": 5.5},
                "Seeded_7D_DAF": {"eff_pct": 90.8, "truth_purity_pct": 97.9, "sigma_dkappa_pct": 10.9, "p_misid_gt1tev_pct": 3.8},
            },
        }
        ablat_p = {
            "blinding_leaked_data_2526": 0,
            "models": {
                f"M{i}": {"eff_all_pct": 70.0 + 3.0 * i, "eff_nc0_gt100_pct": 42.0 + 6.5 * i, "purity_st0_pct": 90.0 + 1.1 * i, "cr_data_mc_gap_pp": -12.2 + 1.6 * i}
                for i in range(8)
            },
        }
        part_p = {
            "blinding_leaked_data_2526": 0,
            "by_n_ift": {
                str(k): {"f_info": 0.35 + 0.10 * k, "sigma_kappa_rel_pct": 17.5 - 1.2 * k, "mean_p_ift": 0.60 + 0.06 * k, "bma_pull_rms": 1.01 - 0.005 * k}
                for k in range(1, 7)
            },
        }
        orth_p = {
            "blinding_leaked_data_2526": 0,
            "variables": {
                k: {"ks_stat": 0.025 + 0.005 * i, "auc": 0.50 + 0.004 * (i - 3)}
                for i, k in enumerate(s232_plots.ORTHOG7_ORDER)
            },
        }
        bkg_r0 = {
            "blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0,
            "totals_by_category": {c: {"yield": 2.0 + i, "ul90": 3.5 + i, "ul95": 4.2 + i} for i, c in enumerate(s232_plots.BKG_9_ORDER)},
        }
        bkg_opt = {
            "blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0,
            "totals_by_category": {c: {"yield": (0.8 if c == "B_fake_sec" else 1.5 + 0.5 * i), "ul90": 2.0 + 0.5 * i, "ul95": 2.6 + 0.5 * i} for i, c in enumerate(s232_plots.BKG_9_ORDER)},
        }
        master_p = {
            "blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0,
            "by_scheme": {
                "R0": {
                    "b_fake_sec_yield": 9.8, "total_background_yield": 36.2,
                    "m2_5d_35bin_stat_pct": 2.45, "m2_5d_35bin_tot_pct": 5.05, "m2_5d_35bin_cond_M": 2.65,
                    "m2_5d_30bin_tot_pct": 4.82, "wiener_35_max_pull_sigma": 1e-13,
                    "ew_ratios_35bin_m2_5d": {"gt1000_GeV": {"tot_rel_pct": 14.2}},
                    "group_impacts_35bin_m2_5d": {"Alignment": 0.72, "Background": 1.61, "Flux": 1.50, "Geant4": 1.75, "MC_Stat": 0.60},
                    "cr_2526_alignment_closure": cr2526_r0,
                },
                "S232-Opt": {
                    "b_fake_sec_yield": 2.9, "total_background_yield": 27.1,
                    "m2_5d_35bin_stat_pct": 2.38, "m2_5d_35bin_tot_pct": 4.58, "m2_5d_35bin_cond_M": 2.28,
                    "m2_5d_30bin_tot_pct": 4.41, "wiener_35_max_pull_sigma": 2e-13,
                    "ew_ratios_35bin_m2_5d": {"gt1000_GeV": {"tot_rel_pct": 11.4}},
                    "group_impacts_35bin_m2_5d": {"Alignment": 0.28, "Background": 0.88, "Flux": 1.48, "Geant4": 1.70, "MC_Stat": 0.58, "Pb_Material_MS": 0.31, "DAF_Tracking": 0.24},
                    "cr_2526_alignment_closure": cr2526_opt,
                },
            },
        }
        xsec35_opt = {
            "blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0,
            "matrix_M1M2_Cons5D": {"M2_5D": {"cond_M": 2.28, "rel_xsec_tot_pct": 4.58}},
            "wiener_svd": {"pulls_vs_plu_sigma": [0.0] * 35},
            "cr_2526_alignment_closure": cr2526_opt,
        }

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            b_dir, x_dir, o_dir = td_p / "bench", td_p / "xsec", td_p / "plots"
            b_dir.mkdir(); x_dir.mkdir()
            a_json = td_p / "s232_ift_align_params.json"
            s232_xsec.write_json_atomic_s232(a_json, align_p)
            s232_xsec.write_json_atomic_s232(b_dir / "s232_eraA_5rung_closure.json", rungs_p)
            s232_xsec.write_json_atomic_s232(b_dir / "s232_4way_benchmark.json", bench_p)
            s232_xsec.write_json_atomic_s232(b_dir / "s232_ablation_M0_M7.json", ablat_p)
            s232_xsec.write_json_atomic_s232(b_dir / "s232_partial_ift_bma.json", part_p)
            s232_xsec.write_json_atomic_s232(b_dir / "s232_orthog7_cr_prompt.json", orth_p)
            s232_xsec.write_json_atomic_s232(x_dir / "s232_master_summary.json", master_p)
            s232_xsec.write_json_atomic_s232(x_dir / "s232_bkg_9cat_R0.json", bkg_r0)
            s232_xsec.write_json_atomic_s232(x_dir / "s232_bkg_9cat_S232_Opt.json", bkg_opt)
            s232_xsec.write_json_atomic_s232(x_dir / "s232_xsec_S232_Opt_35bin.json", xsec35_opt)

            # HIGH-4: Invoke s232_make_plots_and_tables.py via subprocess with OMP_NUM_THREADS=1!
            env_sub = dict(os.environ)
            for tk in THREAD_ENV_KEYS_MOD3:
                env_sub[tk] = "1"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_DIR / "s232_make_plots_and_tables.py"),
                    "--align-json", str(a_json),
                    "--bench-dir", str(b_dir),
                    "--xsec-dir", str(x_dir),
                    "--schemes", "R0,S232-Opt",
                    "--flagship", "S232-Opt",
                    "--out-dir", str(o_dir),
                ],
                env=env_sub,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"Plots CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

            man = json.loads((o_dir / "s232_plots_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(man["blinding_leaked_data_2526"], 0)
            self.assertEqual(man["data_2526_sr_rows"], 0)
            self.assertEqual(man["n_figures"], 8)
            self.assertEqual(man["n_tables"], 7)

            for i in range(1, 9):
                p = Path(man["artifacts"][f"fig0{i}"])
                self.assertTrue(p.is_file(), f"Missing fig0{i}: {p}")
                self.assertGreater(p.stat().st_size, 10_000, f"PNG too small: {p}")
                w_px, h_px = _read_png_dimensions(p)
                self.assertGreaterEqual(w_px, 2000)
                self.assertGreaterEqual(h_px, 1000)

            for tk in (
                "table_align_6dof", "table_4way_benchmark", "table_ablation_M0_M7",
                "table_eraA_5rung", "table_s232_bkg_9cat", "table_s232_xsec_compare", "table_s232_syst_budget",
            ):
                p = Path(man["artifacts"][tk])
                self.assertTrue(p.is_file(), f"Missing TSV {tk}: {p}")
                lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertGreaterEqual(len(lines), 2, f"Empty TSV {tk}: {p}")
            # Verify missing systematic group in R0 is recorded as "unmeasured", NOT "0"!
            syst_txt = (o_dir / "table_s232_syst_budget.tsv").read_text(encoding="utf-8")
            self.assertIn("unmeasured", syst_txt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
