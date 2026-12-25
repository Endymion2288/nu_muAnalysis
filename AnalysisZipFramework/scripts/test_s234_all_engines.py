#!/usr/bin/env python3
"""
test_s234_all_engines.py — Comprehensive Stage 234 Strictly 1-Core Env B Master Unit,
Static AST Security, NoRedQBlindingGuard-v3.2, SE(3) Pivot-Arm, FASERNU-04/05 Mode-1
Material Map, 5-Way Pl0..Pl5 Conservation, Tomography, 10-PNG/6-TSV Subprocess CLI,
and Gate F Verification Suite (`arch_plan_stage234.md` §4, Gate Sets A–F):

  1. Gate A1–A4 / Env-B / NEP-50 Static AST & C++/CMake/Shell Scan across ALL 14 Stage 234 files:
     - Verifies all 14 Stage 234 files exist on disk.
     - Zero `reduced_charge`, `VetoNu_width`, `cl_time_bin`, `waveform`, `wfm`, `reint`
       (outside English `reintegrat*`), `--use_fast_math`, `-ffast-math` (allowing `-fno-fast-math`).
     - Zero `lightgbm` or `shap` imports across ALL Stage 234 Python scripts.
     - Zero top-level `ROOT` or `uproot` imports in Env-B scripts (strictly lazy 0-thread
       `uproot` permitted only in `s234_tracking_tomography_analyzer.py`, `submit_s234_condor.py`).
     - ALL 6+1 CPU thread env vars strictly pinned to literal `"1"` (`os.environ[k] = "1"`)
       BEFORE the first numerical import across ALL Stage 234 Python scripts.
     - NumPy 2.2.6 NEP-50 AST scan rejecting bare `~(<int>)` bitwise NOT across ALL Stage 234 scripts.
     - Zero `\\text{` in active Matplotlib strings & `matplotlib.use("Agg")` in `s234_make_plots_and_tables.py`.
     - 2-target CMake hygiene (`TrkAlgorithms` + `S234GeoModelStudy`, ZERO `FaserActsGeometryLib` target)
       and `ISCT_ConditionsSummaryTool` / `FaserSCT_ConditionsToolsLib` / `InDetConditionsSummaryService`.
  2. Fail-Closed `NoRedQBlindingGuard-v3.2` & Schema 23401 Tests:
     - `run <= 17230` vs `run == 17231`, `is_mc == 1` on `run == 200082`, `stream_tag in {2, 3}`
       strictly enforced on `run > 17230` (rejecting `stream_tag == 1` SR and `4` CleanAlignment),
       single-view injection across ALL 7 views, NaN view, 0-track colliding 25–26, dead HV runs
       `{20667, 20668, 20675, 20677}`, `dist_coll in {-3564, -1, +1}`, `run == 0`, bit-28/bit-30 flags,
       all 5 dataset splits (`canary`, `clean3st`, `raw25_cr`, `mc_lowp`, `data2224`), Gate A2/A3
       branch allowlist/blocklist, and pre-`mkdir` plot abort on any blinding leak trigger!
  3. SE(3) Pivot-Arm Re-Conjugation Math Tests (`G_plane' = G_plane @ T(0, 0, -dz_geo)`, `< 1e-12 mm`):
     - Formula A wafer-equivalence (`< 1e-12 mm` across 48 Station-0 wafers & `TrackerAlignDBTool` parity),
     - Formula B pure-`dz` shift (`T(+dz) @ G_plane @ T(-dz)`, `< 1e-12 mm` transverse kick),
     - Naive `C2` `FASER-06` `+74.7 mrad rotY` pivot-arm trap (`|Delta x| ~ 2.0 mm`) & naive left-subtract failure,
     - Unmodified `Oscar` (`rx=ry=tz=0`) zero transverse kick (`< 1e-12 mm`),
     - General `(G_station, G_plane)` exact re-conjugation (`< 1e-12 mm`).
  4. `FASERNU-04` (24-surf) & `FASERNU-05` (25-surf) Mode-1 Material Map Tests across all 7 `dz_geo` points:
     - Verifies exact surface counts, silicon volume IDs (`{2,25,27,29}` vs `{2,26,28,30}`),
       Station-0 `vol=2, lay={2,4,6}, app=1` beam translation (`< 1e-12 mm`), `FASERNU-05`
       `vol=9` `3.0 mm W` (`0.8562 X0`) + `vol=10` `100 mm Graphite` (`0.4216 X0`, total `1.2778 X0`),
       rotated rowmajor matrix, and Mode-1 `|deltaBeam| <= 7.0 <= 15.0 mm`.
  5. Condor Orchestrator & Worker Contract Tests (zero live Condor / zero EOS writes):
     - XRootD `/eos/project-f/` -> `/eos/project/f/` normalization, 17-config matrix invariants,
       COOL catalog PFN rewrite, 192-wafer completeness check, cross-split lock (`SystemExit(2)`).
  6. 5-Way `Pl0..Pl5` Conservation + Synthetic Low-p Tomography + `s234_make_plots_and_tables.py`
     10-PNG / 6-TSV Subprocess CLI Test (`OMP_NUM_THREADS=1`).
  7. Gate F Frozen-File Immutability Test (ZERO edits to frozen S231–S233 / root CMakeLists.txt;
     `.gitignore` allowlisted ONLY when strictly append-only with zero deleted lines).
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
    "ROOT_MAX_THREADS",
):
    os.environ[_env_k] = "1"

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["MPLBACKEND"] = "Agg"

import ast
import json
import math
from pathlib import Path
import re
import sqlite3
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
AZF_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import s234_geomodel_and_align_builder as s234_builder
import s234_survey_vs_align_analyzer as s234_survey
import s234_worker_compact_vault as s234_worker
import submit_s234_condor as s234_condor
import s234_tracking_tomography_analyzer as s234_tomo
import s234_make_plots_and_tables as s234_plots

# ---------------------------------------------------------------------------
# 1. Locked Stage 234 14-File Inventory & Gate A2/A3 Static Scan Constants
# ---------------------------------------------------------------------------

ALL_14_S234_FILES: tuple[Path, ...] = (
    # Track 1 (2)
    SCRIPT_DIR / "s234_geomodel_and_align_builder.py",
    SCRIPT_DIR / "s234_survey_vs_align_analyzer.py",
    # Track 2 (7)
    AZF_DIR / "s234_athena_pkg" / "CMakeLists.txt",
    AZF_DIR / "s234_athena_pkg" / "TrkAlgorithms" / "CMakeLists.txt",
    AZF_DIR / "s234_athena_pkg" / "S234GeoModelStudy" / "CMakeLists.txt",
    AZF_DIR / "s234_athena_pkg" / "S234GeoModelStudy" / "S234GeoModelStudyAlg.h",
    AZF_DIR / "s234_athena_pkg" / "S234GeoModelStudy" / "S234GeoModelStudyAlg.cxx",
    SCRIPT_DIR / "build_s234_athena.sh",
    SCRIPT_DIR / "s234_athena_study_reco.py",
    # Track 3 (3)
    SCRIPT_DIR / "s234_worker_compact_vault.py",
    SCRIPT_DIR / "submit_s234_condor.py",
    SCRIPT_DIR / "test_s234_all_engines.py",
    # Track 4 (2)
    SCRIPT_DIR / "s234_tracking_tomography_analyzer.py",
    SCRIPT_DIR / "s234_make_plots_and_tables.py",
)

ALL_S234_PY_FILES: tuple[Path, ...] = tuple(p for p in ALL_14_S234_FILES if p.suffix == ".py")
ALL_S234_CPP_CMAKE_SH_FILES: tuple[Path, ...] = tuple(p for p in ALL_14_S234_FILES if p.suffix != ".py")

# Env-B scripts MUST have ZERO top-level ROOT/uproot imports (only Athena Env-C driver may import ROOT top-level)
DESIGNATED_ENV_C_TOPLEVEL_PY_NAMES: frozenset[str] = frozenset({
    "s234_athena_study_reco.py",
})
# Pure Env-B scripts MUST have ZERO ROOT/uproot imports anywhere in the file (even lazy!)
PURE_NO_ROOT_UPROOT_PY_NAMES: frozenset[str] = frozenset({
    "s234_make_plots_and_tables.py",
    "test_s234_all_engines.py",
})

THREAD_ENV_KEYS_7: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
    "ROOT_MAX_THREADS",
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
BANNED_TIMEBIN_TOKEN: str = "cl_" + "time_bin"
DISALLOWED_LATEX_TEXT: str = "\\" + "text{"
DISALLOWED_FAST_MATH_FLAG: str = "--use_" + "fast_math"
DISALLOWED_GCC_FAST_MATH_RE = re.compile(r"(?<![A-Za-z0-9_-])-f" + r"fast-math\b")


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
        "_FORBIDDEN_SCHEMA23401_TOKENS",
        "_FORBIDDEN_TOKENS_A2",
        "_TOK_REDQ",
        "_TOK_NOREDQ",
        "_TOK_WIDTH",
        "_ALLOWED_SILICON_WIDTH_BRANCHES",
        "_ALLOWED_SILICON_WIDTH_COLS",
        "FORBIDDEN_CHARGE_TOKENS",
        "FORBIDDEN_WAVEFORM_TOKENS",
        "QUARANTINED_WIDTH_TOKENS",
        "FORBIDDEN_REINT_TOKEN",
        "BANNED_TIMEBIN_TOKEN",
        "DISALLOWED_LATEX_TEXT",
        "DISALLOWED_FAST_MATH_FLAG",
        "DISALLOWED_GCC_FAST_MATH_RE",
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


def _is_const_int_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.LShift, ast.RShift, ast.BitOr, ast.BitAnd, ast.BitXor)):
        return _is_const_int_expr(node.left) and _is_const_int_expr(node.right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_const_int_expr(node.operand)
    return False


def _strip_cpp_comments(src: str) -> str:
    """Remove C/C++ /* ... */ block comments and // line comments for Gate A2 code scanning."""
    no_block = re.sub(r"/\*.*?\*/", " ", src, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", no_block)


def _read_png_dimensions(path: Path) -> tuple[int, int]:
    raw = path.read_bytes()
    if len(raw) < 24 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise AssertionError(f"File {path} is not a valid PNG!")
    w, h = struct.unpack(">II", raw[16:24])
    return int(w), int(h)


def _make_clean_cr_view(pz0: float = 220.0, dt0: float = 0.2, dt1: float = -0.1) -> s234_worker.TrackViewV32:
    return s234_worker.TrackViewV32(
        valid=True,
        long_tracks=1,
        pz0_gev=pz0,
        r_max_s123_mm=55.0,
        r_max_all_mm=55.0,
        r_ift_mm=40.0,
        r_vn_mm=35.0,
        theta_mrad=4.0,
        has_calibrated_time=True,
        valid_down_ref=True,
        valid_vn0_cal=True,
        dt0_ns=dt0,
        valid_vn1_cal=True,
        dt1_ns=dt1,
    )


# ---------------------------------------------------------------------------
# 2. Master Test Suite (Gate Sets A–F)
# ---------------------------------------------------------------------------

class TestStage234AllEngines(unittest.TestCase):
    """Master Gate Sets A–F verification suite for Stage 234."""

    def test_01_static_ast_gate_a2_a3_envb_threads_nep50_and_all14_files(self) -> None:
        # 1. Verify ALL 14 Stage 234 files exist on disk
        self.assertEqual(len(ALL_14_S234_FILES), 14)
        for req_p in ALL_14_S234_FILES:
            self.assertTrue(req_p.is_file(), f"Mandatory Stage 234 file missing: {req_p}")

        # 2. AST & Gate A2/A3/NEP-50/Thread-Pin scan across ALL Stage 234 Python scripts
        all_py = sorted(set(ALL_S234_PY_FILES) | set(SCRIPT_DIR.glob("*s234*.py")))
        self.assertGreaterEqual(len(all_py), 8)

        for path in all_py:
            src = path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(path))
            guard_ids = _collect_guard_node_ids(tree)
            doc_ids = _collect_docstring_node_ids(tree)
            is_env_c_top = path.name in DESIGNATED_ENV_C_TOPLEVEL_PY_NAMES
            is_pure_no_root = path.name in PURE_NO_ROOT_UPROOT_PY_NAMES

            if path.resolve() != Path(__file__).resolve():
                self.assertNotIn(DISALLOWED_FAST_MATH_FLAG, src, f"fast-math flag forbidden in {path.name}")
                self.assertIsNone(DISALLOWED_GCC_FAST_MATH_RE.search(src), f"-ffast-math forbidden in {path.name}")

            # Check top-level imports for ROOT/uproot in non-Env-C scripts
            if not is_env_c_top:
                for stmt in tree.body:
                    if isinstance(stmt, ast.Import):
                        for alias in stmt.names:
                            top = alias.name.split(".")[0]
                            self.assertNotIn(top, ("ROOT", "uproot"), f"Top-level import {top} forbidden in {path.name}")
                    elif isinstance(stmt, ast.ImportFrom):
                        top = (stmt.module or "").split(".")[0]
                        self.assertNotIn(top, ("ROOT", "uproot"), f"Top-level from {top} forbidden in {path.name}")

            # Full-tree AST walk: banned ML libs, pure no-ROOT/uproot, NEP-50, Gate A2/A3 literals
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, BANNED_UNINSTALLED_ML_LIBS, f"import {top} forbidden in {path.name}")
                        if is_pure_no_root:
                            self.assertNotIn(top, ("ROOT", "uproot"), f"import {top} forbidden in pure Env-B {path.name}")
                elif isinstance(node, ast.ImportFrom):
                    top = (node.module or "").split(".")[0]
                    self.assertNotIn(top, BANNED_UNINSTALLED_ML_LIBS, f"from {top} forbidden in {path.name}")
                    if is_pure_no_root:
                        self.assertNotIn(top, ("ROOT", "uproot"), f"from {top} forbidden in pure Env-B {path.name}")
                elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
                    if _is_const_int_expr(node.operand):
                        self.fail(f"NEP-50 hazard in {path.name}:{node.lineno}: bare integer invert `~(<int-expr>)`!")
                elif id(node) not in guard_ids:
                    folded = _fold_ast_str(node)
                    if folded is not None:
                        fl = folded.lower()
                        if path.resolve() != Path(__file__).resolve():
                            self.assertNotIn(DISALLOWED_FAST_MATH_FLAG, fl, f"fast-math flag forbidden in {path.name}")
                        if id(node) not in doc_ids:
                            for tok in FORBIDDEN_CHARGE_TOKENS + QUARANTINED_WIDTH_TOKENS + FORBIDDEN_WAVEFORM_TOKENS + (BANNED_TIMEBIN_TOKEN,):
                                self.assertNotIn(
                                    tok.lower(), fl,
                                    f"Forbidden Gate-A2/A3 string {tok!r} in {path.name}:{getattr(node, 'lineno', '?')}",
                                )
                            self.assertNotIn(
                                FORBIDDEN_REINT_TOKEN,
                                fl.replace("reintegrat", ""),
                                f"Forbidden Gate-A2 token {FORBIDDEN_REINT_TOKEN!r} in {path.name}:{getattr(node, 'lineno', '?')}",
                            )
                            if path.name == "s234_make_plots_and_tables.py":
                                self.assertNotIn(
                                    DISALLOWED_LATEX_TEXT, folded,
                                    f"Disallowed LaTeX text macro in active Matplotlib string in {path.name}!",
                                )

            # Strict 6+1 CPU thread pins ="1" BEFORE first numerical import
            pin_lines, first_num_imp = _ast_thread_env_and_import_lines(tree)
            for tk in THREAD_ENV_KEYS_7:
                self.assertIn(tk, pin_lines, f"{tk} not strictly pinned to '1' via os.environ in {path.name}")
                self.assertLess(
                    pin_lines[tk], first_num_imp,
                    f"{tk} (L{pin_lines[tk]}) must precede numerical import (L{first_num_imp}) in {path.name}",
                )

        # 3. Matplotlib Agg & zero \text{ in s234_make_plots_and_tables.py
        psrc = (SCRIPT_DIR / "s234_make_plots_and_tables.py").read_text(encoding="utf-8")
        self.assertNotIn(DISALLOWED_LATEX_TEXT, psrc)
        self.assertIn('matplotlib.use("Agg")', psrc)

        # 4. Scan all C++ / CMake / Shell Stage 234 files for Gate A2, fast-math, & 2-target hygiene
        cpp_bad_toks = FORBIDDEN_CHARGE_TOKENS + FORBIDDEN_WAVEFORM_TOKENS + QUARANTINED_WIDTH_TOKENS + (BANNED_TIMEBIN_TOKEN,)
        for cf in ALL_S234_CPP_CMAKE_SH_FILES:
            txt = cf.read_text(encoding="utf-8", errors="ignore")
            scan_txt = _strip_cpp_comments(txt) if cf.suffix in (".h", ".hpp", ".cxx", ".cc", ".cpp") else txt
            low = scan_txt.lower()
            self.assertNotIn(DISALLOWED_FAST_MATH_FLAG, low, f"{DISALLOWED_FAST_MATH_FLAG} forbidden in {cf.name}")
            self.assertIsNone(DISALLOWED_GCC_FAST_MATH_RE.search(scan_txt), f"-ffast-math forbidden in {cf.name}")
            for tok in cpp_bad_toks:
                self.assertNotIn(tok.lower(), low, f"Forbidden Gate-A2/A3 token {tok!r} in {cf.name}")

        # Verify Track 2 2-target CMake contract & ISCT_ConditionsSummaryTool API
        top_cmake = (AZF_DIR / "s234_athena_pkg" / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("S234GeoModelStudy;TrkAlgorithms", top_cmake)
        self.assertIn("ATLAS_EXPORTED_TARGETS", top_cmake)
        self.assertIn("ATLAS_EXPORTED_PACKAGES", top_cmake)
        trk_cmake = (AZF_DIR / "s234_athena_pkg" / "TrkAlgorithms" / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("MODULE", trk_cmake)
        self.assertIn("atlas_generate_componentslist(TrkAlgorithms)", trk_cmake)
        pkg_cmake = (AZF_DIR / "s234_athena_pkg" / "S234GeoModelStudy" / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("FaserSCT_ConditionsToolsLib", pkg_cmake)
        self.assertIn("InDetConditionsSummaryService", pkg_cmake)
        alg_h = (AZF_DIR / "s234_athena_pkg" / "S234GeoModelStudy" / "S234GeoModelStudyAlg.h").read_text(encoding="utf-8")
        self.assertIn("ISCT_ConditionsSummaryTool", alg_h)
        self.assertNotIn("IFaserSCT_ConditionsSummaryTool", alg_h)

        # Runtime NumPy 2.2.6 NEP-50 uint32 bitwise NOT sanity check
        hs_test = np.array([0xFFFFFFFF], dtype=np.uint32)
        hs_masked = hs_test & (~np.uint32(0x3F << 18))
        self.assertEqual(hs_masked.dtype, np.uint32)
        self.assertEqual(int((hs_masked[0] >> np.uint32(18)) & np.uint32(0x3F)), 0)

    def test_02_blinding_v32_fail_closed_and_schema_23401_locks(self) -> None:
        # 1. Worker NoRedQBlindingGuard-v3.2 evaluation
        v_cr = _make_clean_cr_view(pz0=220.0, dt0=0.2, dt1=-0.2)
        views_ok = (v_cr, v_cr, v_cr, v_cr, s234_worker.TrackViewV32(), s234_worker.TrackViewV32(), s234_worker.TrackViewV32())

        # Unblinded Era-A boundary: run 17230 ALLOWED even with 0 VetoNu charge
        ev_17230 = s234_worker.EventInput7ViewV32(
            is_mc=False, run=17230, dist_coll=0, vn0_raw_charge=0.0, vn1_raw_charge=0.0,
            vn0_status=0, vn1_status=0, views=views_ok,
        )
        self.assertFalse(s234_worker.evaluate_noredq_blinding_v32(ev_17230).blinded)

        # 2025-2026 boundary: run 17231 with 0 VetoNu charge MUST be BLINDED!
        ev_17231 = s234_worker.EventInput7ViewV32(
            is_mc=False, run=17231, dist_coll=0, vn0_raw_charge=0.0, vn1_raw_charge=0.0,
            vn0_status=0, vn1_status=0, views=views_ok,
        )
        self.assertTrue(s234_worker.evaluate_noredq_blinding_v32(ev_17231).blinded)

        # MC on run 200082 ALLOWED
        ev_mc = s234_worker.EventInput7ViewV32(is_mc=True, run=200082, dist_coll=0, views=views_ok)
        self.assertFalse(s234_worker.evaluate_noredq_blinding_v32(ev_mc).blinded)

        # Verified 2025 CR W1_Prompt2H ALLOWED on run 20010
        ev_w1 = s234_worker.EventInput7ViewV32(
            is_mc=False, run=20010, dist_coll=0, vn0_raw_charge=65.0, vn1_raw_charge=70.0,
            vn0_status=0, vn1_status=0, views=views_ok,
        )
        d_w1 = s234_worker.evaluate_noredq_blinding_v32(ev_w1)
        self.assertFalse(d_w1.blinded)
        self.assertTrue(d_w1.is_w1_prompt2h)

        # Strict stream_tag in {2, 3} enforcement on run > 17230 via verify_stored_row_safe_v32
        fl_w1 = s234_worker.FLAG_IS_COLL | d_w1.cr_flags_mask
        ctr = s234_worker.BlindingAuditCountersV32()
        self.assertTrue(s234_worker.verify_stored_row_safe_v32(False, 20010, 3, fl_w1, d_w1, ctr))
        self.assertTrue(s234_worker.verify_stored_row_safe_v32(False, 20010, 2, fl_w1, d_w1, ctr))
        self.assertEqual(ctr.blinding_leaked_data_2526, 0)
        # stream_tag=1 (SR), stream_tag=4 (CleanAlignment), bit 28 & bit 30 MUST fail closed on run > 17230!
        self.assertFalse(s234_worker.verify_stored_row_safe_v32(False, 20010, 1, fl_w1, d_w1, ctr))
        self.assertFalse(s234_worker.verify_stored_row_safe_v32(False, 20010, 4, fl_w1, d_w1, ctr))
        self.assertFalse(s234_worker.verify_stored_row_safe_v32(False, 20010, 3, fl_w1 | s234_worker.FLAG_IS_CLEAN_ALIGN_RAW, d_w1, ctr))
        self.assertFalse(s234_worker.verify_stored_row_safe_v32(False, 20010, 3, fl_w1 | s234_worker.FLAG_BLINDING_LEAK, d_w1, ctr))
        self.assertEqual(ctr.blinding_leaked_data_2526, 4)

        # Single-view conservative union blinding injection across ALL 7 views
        base_7_lowp = tuple(_make_clean_cr_view(pz0=35.0) for _ in range(s234_worker.NUM_TRACK_VIEWS))
        ev_lowp_ok = s234_worker.EventInput7ViewV32(
            is_mc=False, run=20010, dist_coll=0, vn0_raw_charge=1.0, vn1_raw_charge=1.0,
            vn0_status=0, vn1_status=0, views=base_7_lowp,
        )
        self.assertFalse(s234_worker.evaluate_noredq_blinding_v32(ev_lowp_ok).blinded)
        for v_idx in range(s234_worker.NUM_TRACK_VIEWS):
            with self.subTest(injected_view=v_idx):
                v_list = list(base_7_lowp)
                v_list[v_idx] = _make_clean_cr_view(pz0=250.0)
                ev_bad = s234_worker.EventInput7ViewV32(
                    is_mc=False, run=20010, dist_coll=0, vn0_raw_charge=1.0, vn1_raw_charge=1.0,
                    vn0_status=0, vn1_status=0, views=tuple(v_list),
                )
                self.assertTrue(s234_worker.evaluate_noredq_blinding_v32(ev_bad).blinded)

        # Edge cases: NaN pz0, ALL 4 dead HV runs, run==0, dist_coll in {-3564, -1, +1}, 0-track colliding 25-26
        edge_cases = [
            ("nan_pz0", dict(run=20010, dist_coll=0, vn0_raw_charge=1.0, vn1_raw_charge=1.0,
                             views=(_make_clean_cr_view(pz0=float("nan")),) + base_7_lowp[1:])),
            ("run_zero", dict(run=0, dist_coll=0, vn0_raw_charge=80.0, vn1_raw_charge=80.0, views=views_ok)),
            ("bcid_m3564", dict(run=20010, dist_coll=-3564, vn0_raw_charge=80.0, vn1_raw_charge=80.0, views=views_ok)),
            ("bcid_p1", dict(run=20010, dist_coll=1, vn0_raw_charge=80.0, vn1_raw_charge=80.0, views=views_ok)),
            ("bcid_m1", dict(run=20010, dist_coll=-1, vn0_raw_charge=80.0, vn1_raw_charge=80.0, views=views_ok)),
            ("zero_tracks", dict(run=20010, dist_coll=0, vn0_raw_charge=80.0, vn1_raw_charge=80.0,
                                 views=tuple(s234_worker.TrackViewV32() for _ in range(7)))),
        ]
        for dhv_run in (20667, 20668, 20675, 20677):
            edge_cases.append((f"dead_hv_{dhv_run}", dict(run=dhv_run, dist_coll=0, vn0_raw_charge=80.0, vn1_raw_charge=80.0, views=views_ok)))
        for nm, kw in edge_cases:
            with self.subTest(edge=nm):
                ev_e = s234_worker.EventInput7ViewV32(is_mc=False, vn0_status=0, vn1_status=0, **kw)
                self.assertTrue(s234_worker.evaluate_noredq_blinding_v32(ev_e).blinded)

        # Non-colliding valid |dist_coll| > 1 ALLOWED on run > 17230
        ev_nc = s234_worker.EventInput7ViewV32(
            is_mc=False, run=20010, dist_coll=5, vn0_raw_charge=0.0, vn1_raw_charge=0.0, views=views_ok,
        )
        self.assertFalse(s234_worker.evaluate_noredq_blinding_v32(ev_nc).blinded)

        # Worker assert_event_matches_dataset_split across ALL 5 splits (incl. canary)
        for sp, is_mc_v, r_v in (
            ("canary", False, 15000),
            ("canary", True, 8294),
            ("clean3st", False, 20010),
            ("raw25_cr", False, 17230),
            ("mc_lowp", False, 100010),
            ("data2224", False, 17231),
            ("data2224", False, 8248),
        ):
            with self.assertRaises(SystemExit) as cm:
                s234_worker.assert_event_matches_dataset_split(sp, is_mc_v, r_v)
            self.assertEqual(cm.exception.code, 2)

        # Track-4 verify_events_blinding_v32 & assert_gate_a2_noredq_s234 positive + negative tests
        ok_ev = {
            "run": np.array([16661, 20010], dtype=np.int64),
            "is_mc": np.array([0, 0], dtype=np.int64),
            "stream_tag": np.array([4, 3], dtype=np.int64),
            "flags_s234": np.array([0, s234_worker.FLAG_IS_COLL | s234_worker.FLAG_IS_W1_PROMPT2H], dtype=np.uint64),
        }
        ba = s234_tomo.verify_events_blinding_v32(ok_ev, "unit_ok")
        self.assertEqual(ba["blinding_leaked_data_2526"], 0)
        self.assertEqual(ba["data_2526_sr_rows"], 0)
        bad_sr_ev = dict(ok_ev)
        bad_sr_ev["stream_tag"] = np.array([4, 1], dtype=np.int64)
        with self.assertRaises(RuntimeError):
            s234_tomo.verify_events_blinding_v32(bad_sr_ev, "unit_bad_sr")
        s234_tomo.assert_gate_a2_noredq_s234(["trk_p0", "half_width_u_mm"], label="t4_ok")
        with self.assertRaises(RuntimeError):
            s234_tomo.assert_gate_a2_noredq_s234(["trk_p0", FORBIDDEN_CHARGE_TOKENS[0]], label="t4_bad")

        # Gate A2/A3 Schema 23401 branch lock (exact, enforce_allowlist, missing/extra negative)
        au_b = sorted(s234_worker.SCHEMA_23401_RUN_AUDIT_BRANCHES)
        wf_b = sorted(s234_worker.SCHEMA_23401_WAFER_BRANCHES)
        ev_b = sorted(s234_worker.SCHEMA_23401_EVENTS_BRANCHES)
        s234_worker.assert_schema_23401_trees_exact(au_b, wf_b, ev_b, context="unit_test")
        with self.assertRaises(RuntimeError):
            s234_worker.assert_schema_23401_noredq(["trk_p0", "unexpected_branch_xyz"], enforce_allowlist=True)
        with self.assertRaises(RuntimeError):
            s234_worker.assert_schema_23401_trees_exact(au_b[:-1], wf_b, ev_b, context="missing_branch")
        with self.assertRaises(RuntimeError):
            s234_worker.assert_schema_23401_trees_exact(au_b, wf_b, ev_b + ["extra_col"], context="extra_branch")
        for bad_bn in (
            FORBIDDEN_CHARGE_TOKENS[0],
            FORBIDDEN_CHARGE_TOKENS[3],
            QUARANTINED_WIDTH_TOKENS[0],
            FORBIDDEN_WAVEFORM_TOKENS[0],
            BANNED_TIMEBIN_TOKEN,
        ):
            with self.subTest(bad_branch=bad_bn):
                with self.assertRaises(RuntimeError):
                    s234_worker.assert_schema_23401_noredq(["trk_p0", bad_bn])

        # Track-4 pre-mkdir recursive plot firewall MUST ABORT before creating out_dir!
        ok_p = {"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0}
        with tempfile.TemporaryDirectory() as td:
            for trig, bad_p in (
                ("sr_rows_1", {"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 1}),
                ("leaked_1", {"blinding_leaked_data_2526": 1, "data_2526_sr_rows": 0}),
                ("nested_sr_1", {"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0, "by_config": {"C0": {"data_2526_sr_rows": 1}}}),
                ("gate_a2_key", {"blinding_leaked_data_2526": 0, "data_2526_sr_rows": 0, FORBIDDEN_CHARGE_TOKENS[0]: 0.0}),
                ("missing_keys", {"some_key": 0}),
            ):
                d_no = Path(td) / f"must_not_exist_{trig}"
                with self.assertRaises(RuntimeError):
                    s234_plots.export_all_s234_plots_and_tables(
                        survey_payload=ok_p,
                        clearance_payload=ok_p,
                        config_matrix_payload=bad_p,
                        lowp_tomography_payload=ok_p,
                        radiator_payload=ok_p,
                        scan_7pt_payload=ok_p,
                        mc_eraA_payload=ok_p,
                        out_dir=d_no,
                    )
                self.assertFalse(d_no.exists(), f"Plot exporter created out_dir despite {trig}!")

    def test_03_se3_pivot_arm_reconjugation_math_under_1e12_mm(self) -> None:
        # FASER-06-like tilted Station-0 plane at nominal z_nom = -1860.15 mm
        z_nom = -1860.15
        dz_geo = -27.000
        tx, ty, tz = 0.450, -0.320, -25.220
        rx, ry, rz = -0.0065, +0.0747, +0.0012  # +74.7 mrad rotY weak mode!

        A_loc = s234_builder.se3_from_params(tx, ty, tz, rx, ry, rz)
        G_old = s234_builder.conjugate_z(A_loc, z_nom)
        T_dz = s234_builder.translate_z(dz_geo)
        T_neg_dz = s234_builder.translate_z(-dz_geo)

        # Synthetic 48 Station-0 wafers across 3 layers x 8 modules x 2 sides
        rng = np.random.default_rng(23403)
        pts_nom = np.column_stack([
            rng.uniform(-90.0, 90.0, size=48),
            rng.uniform(-90.0, 90.0, size=48),
            np.repeat(np.array([-1889.22, -1857.72, -1826.22]), 16) + rng.uniform(-1.6, 1.6, size=48),
        ])
        pts_def_shifted = s234_builder.apply_se3_points(T_dz, pts_nom)
        pts_old_aligned = s234_builder.apply_se3_points(G_old, pts_nom)

        # 1. Formula A (Wafer-Equivalence: G_plane' = G_plane @ T(0, 0, -dz_geo))
        G_equiv = s234_builder.reconjugate_plane_wafer_equiv(G_old, dz_geo)
        self.assertLess(float(np.max(np.abs(G_equiv - (G_old @ T_neg_dz)))), 1.0e-12)
        pts_equiv = s234_builder.apply_se3_points(G_equiv, pts_def_shifted)
        self.assertLess(float(np.max(np.abs(pts_equiv - pts_old_aligned))), 1.0e-12)

        # 2. Algebraic identity with TrackerAlignDBTool evaluated at z_nom + dz_geo with tz' = tz - dz_geo
        A_tool = s234_builder.se3_from_params(tx, ty, tz - dz_geo, rx, ry, rz)
        G_tool = s234_builder.conjugate_z(A_tool, z_nom + dz_geo)
        self.assertLess(float(np.max(np.abs(G_equiv - G_tool))), 1.0e-12)

        # 3. Formula B (Pure dz_geo Shift: G_plane' = T(+dz_geo) @ G_plane @ T(-dz_geo)) -> ZERO pivot kick!
        G_pure_dz = s234_builder.reconjugate_plane_pure_dz_shift(G_old, dz_geo)
        pts_pure_dz = s234_builder.apply_se3_points(G_pure_dz, pts_def_shifted)
        pts_expected_pure_dz = pts_old_aligned + np.array([0.0, 0.0, dz_geo])[None, :]
        self.assertLess(float(np.max(np.abs(pts_pure_dz - pts_expected_pure_dz))), 1.0e-12)

        # 4. Naive C2 pivot-arm trap & naive left-subtract failure proof
        leak_vec = s234_builder.compute_pivot_arm_leak(G_old, dz_geo)
        self.assertAlmostEqual(float(leak_vec[0]), math.sin(ry) * dz_geo, delta=0.05)
        self.assertGreater(abs(float(leak_vec[0])), 1.80)  # ~ -2.01 mm spurious x kick!
        pts_naive_c2 = s234_builder.apply_se3_points(G_old, pts_def_shifted)
        self.assertGreater(float(np.mean(np.abs(pts_naive_c2[:, 0] - pts_old_aligned[:, 0]))), 1.80)
        # Naive left-subtract T(-dz) @ G_old ALSO leaves the ~2.01 mm transverse pivot error!
        G_left_bad = T_neg_dz @ G_old
        pts_left_bad = s234_builder.apply_se3_points(G_left_bad, pts_def_shifted)
        self.assertGreater(float(np.mean(np.abs(pts_left_bad[:, 0] - pts_old_aligned[:, 0]))), 1.80)

        # 5. Unmodified Oscar (rx=ry=tz=0, rz != 0) composes cleanly with < 1e-12 mm transverse kick!
        G_oscar = s234_builder.conjugate_z(
            s234_builder.se3_from_params(0.310, 0.164, 0.0, 0.0, 0.0, 0.000575), z_nom
        )
        oscar_leak = s234_builder.compute_pivot_arm_leak(G_oscar, dz_geo)
        self.assertLess(float(np.max(np.abs(oscar_leak))), 1.0e-12)

        # 6. General (G_station, G_plane) exact wafer-equivalence re-conjugation (< 1e-12 mm)
        G_st = s234_builder.conjugate_z(
            s234_builder.se3_from_params(0.15, -0.20, 0.50, 0.004, -0.008, 0.002), z_nom
        )
        G_st_new, G_pl_new = s234_builder.reconjugate_station_and_plane_wafer_equiv(G_st, G_old, dz_geo)
        pts_gen_old = s234_builder.apply_se3_points(G_st @ G_old, pts_nom)
        pts_gen_new = s234_builder.apply_se3_points(G_st_new @ G_pl_new, pts_def_shifted)
        self.assertLess(float(np.max(np.abs(pts_gen_new - pts_gen_old))), 1.0e-12)

    def test_04_fasernu04_and_fasernu05_mode1_material_maps(self) -> None:
        ref_map = s234_builder.DEFAULT_REF_MATMAP_FASERNU04
        self.assertTrue(ref_map.is_file(), f"Missing frozen FASERNU-04 reference map: {ref_map}")
        base_doc = json.loads(ref_map.read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for tag, dz in s234_builder.DZ_GRID:
                with self.subTest(dz_tag=tag, dz_geo_mm=dz):
                    # 1. FASERNU-04 (24 surfaces)
                    doc04 = s234_builder.build_fasernu04_matmap_dict(base_doc, dz)
                    p04 = td_p / f"matmap_fasernu04_dz_{tag}.json"
                    p04.write_text(json.dumps(doc04, separators=(",", ":"), allow_nan=False), encoding="utf-8")
                    v04 = s234_builder.validate_matmap_file(
                        p04, expected_surfaces=24, expected_si_vols=[2, 25, 27, 29], dz_geo_mm=dz,
                    )
                    self.assertEqual(v04["n_surfaces"], 24)
                    self.assertEqual(v04["silicon_volumes"], [2, 25, 27, 29])
                    self.assertTrue(v04["pass_mode1"])
                    self.assertAlmostEqual(v04["radiator_total_x0"], 17.81959, delta=0.02)

                    # 2. FASERNU-05 (25 surfaces: 3.0 mm W vol=9 + 100 mm Graphite vol=10 + vol>=11 shifted +1)
                    doc05 = s234_builder.build_fasernu05_matmap_dict(base_doc, dz)
                    p05 = td_p / f"matmap_fasernu05_dz_{tag}.json"
                    p05.write_text(json.dumps(doc05, separators=(",", ":"), allow_nan=False), encoding="utf-8")
                    v05 = s234_builder.validate_matmap_file(
                        p05, expected_surfaces=25, expected_si_vols=[2, 26, 28, 30], dz_geo_mm=dz,
                    )
                    self.assertEqual(v05["n_surfaces"], 25)
                    self.assertEqual(v05["silicon_volumes"], [2, 26, 28, 30])
                    self.assertTrue(v05["pass_mode1"])
                    self.assertAlmostEqual(v05["radiator_x0_by_vol"][9], 3.0 / 3.504, delta=1.0e-3)
                    self.assertAlmostEqual(v05["radiator_x0_by_vol"][10], 100.0 / 237.22222222222223, delta=1.0e-3)
                    self.assertAlmostEqual(v05["radiator_total_x0"], 1.27771, delta=2.0e-3)

                    # Verify FASERNU-05 vol=9 (3 mm W @ -1744.65), vol=10 (100 mm Graphite @ -1693.15), vol>=11 shifted +1
                    by_vol05 = {}
                    for ent in doc05["Surfaces"]["entries"]:
                        by_vol05.setdefault(int(ent["volume"]), []).append(ent)
                    self.assertIn(9, by_vol05)
                    self.assertIn(10, by_vol05)
                    self.assertAlmostEqual(by_vol05[9][0]["value"]["material"]["binUtility"]["transform"]["translation"][0], -1744.65, places=6)
                    self.assertAlmostEqual(by_vol05[10][0]["value"]["material"]["binUtility"]["transform"]["translation"][0], -1693.15, places=6)
                    self.assertTrue({12, 15, 26, 28, 30}.issubset(set(by_vol05.keys())))

                    # Verify exact Station-0 beam coordinates match nominal + dz_geo to < 1e-12 mm
                    for got_b, nom_b in zip(v05["st0_app1_beam_mm"], s234_builder.NOMINAL_ACTS_ST0_APP1_BEAM_MM):
                        self.assertLess(abs(got_b - (nom_b + dz)), 1.0e-12)

            # Gate B1 pure-sqlite3 unit test for build_patched_geomdb_one (exact SCTTOPLEVEL_DATA column layout!)
            src_db = td_p / "synth_geomDB_ref.sqlite"
            dst_db = td_p / "synth_geomDB_m2700.sqlite"
            conn = sqlite3.connect(str(src_db))
            try:
                conn.execute(
                    "CREATE TABLE SCTTOPLEVEL_DATA ("
                    "SCTTOPLEVEL_DATA_ID INTEGER PRIMARY KEY, "
                    "POSX REAL, POSY REAL, POSZ REAL, "
                    "ROTX REAL, ROTY REAL, ROTZ REAL, ROTORDER TEXT, LABEL TEXT)"
                )
                conn.execute("INSERT INTO SCTTOPLEVEL_DATA VALUES (8, 0.0, 0.0, 1237.40, 0.0, 0.0, 0.0, 'XYZ', 'SCT')")
                conn.execute("INSERT INTO SCTTOPLEVEL_DATA VALUES (9, 0.0, 0.0, -3097.55, 0.0, 0.0, 0.0, 'XYZ', 'Interface')")
                conn.execute("CREATE TABLE DUMMY_REF (ID INTEGER PRIMARY KEY, VAL TEXT)")
                conn.execute("INSERT INTO DUMMY_REF VALUES (1, 'immutable')")
                conn.commit()
            finally:
                conn.close()
            rec_db = s234_builder.build_patched_geomdb_one(src_db, dst_db, dz_geo_mm=-27.000)
            self.assertLess(abs(rec_db["interface_posz_mm"] - (-3097.55 - 27.0)), 1.0e-12)
            self.assertLess(abs(rec_db["z_ift_mm"] - (-1860.15 - 27.0)), 1.0e-12)
            self.assertIs(rec_db["zero_schema_drift"], True)
            self.assertEqual(rec_db["n_tables_verified_identical"], 2)

            # Track-1 survey analyzer unit tests (fit_rigid_se3_kabsch, parse_cad_survey_nov22, analyze_geomodel_clearance)
            rng_k = np.random.default_rng(23404)
            pts_src = rng_k.uniform(-100.0, 100.0, size=(24, 3))
            pts_src[:, 2] += -1860.15
            M_true = s234_builder.conjugate_z(
                s234_builder.se3_from_params(0.42, -0.31, -27.772, 0.0043, -0.0080, 0.0011), -1860.15
            )
            pts_dst = s234_builder.apply_se3_points(M_true, pts_src)
            kfit = s234_survey.fit_rigid_se3_kabsch(pts_src, pts_dst, z_pivot=-1860.15)
            self.assertLess(abs(kfit["tz_mm"] - (-27.772)), 1.0e-10)
            self.assertLess(abs(kfit["rx_mrad"] - 4.3), 1.0e-8)
            self.assertLess(abs(kfit["ry_mrad"] - (-8.0)), 1.0e-8)
            self.assertLess(kfit["res_3d_rms_um"], 1.0e-9)

            surv_txt = REPO_DIR / "docs" / "cad_survey_nov22.txt"
            if surv_txt.is_file():
                sp = s234_survey.parse_cad_survey_nov22(surv_txt)
                self.assertEqual(len(sp["wafers"]), 192)
                self.assertIsNotNone(sp["delta_faser_mm"])
            if s234_builder.DEFAULT_CVMFS_GEOMDB.is_file():
                clr = s234_survey.analyze_geomodel_clearance(s234_builder.DEFAULT_CVMFS_GEOMDB)
                self.assertEqual(clr["blinding_leaked_data_2526"], 0)
                self.assertEqual(clr["data_2526_sr_rows"], 0)
                sc_m27 = clr["dz_scenarios"]["dz_m2700"]
                self.assertLess(float(sc_m27["emulsion_gap_mm"]), 0.0)
                self.assertEqual(float(sc_m27["acts_overlap_mm"]), 0.0)
                z_bnds = s234_plots._extract_clearance_z_bounds(clr)
                for bk in ("emulsion_boxback", "ift_box_nominal", "veto_station_a", "veto_radiator"):
                    self.assertIn(bk, z_bnds)
                    lo, hi = z_bnds[bk]
                    self.assertTrue(math.isfinite(lo) and math.isfinite(hi) and lo < hi)

    def test_05_condor_orchestrator_xrootd_catalog_config_matrix_and_split_locks(self) -> None:
        # 1. XRootD /eos/project-f/ -> /eos/project/f/ normalization
        self.assertEqual(
            s234_condor.to_xrootd_url("/eos/project-f/faser-commissioning/Tracking/CleanAlignment3ST/008294/a.raw"),
            "root://eosproject.cern.ch//eos/project/f/faser-commissioning/Tracking/CleanAlignment3ST/008294/a.raw",
        )
        self.assertEqual(
            s234_condor.to_xrootd_url("/eos/home-x/xcheng/FASER/test.root"),
            "root://eoshome-x.cern.ch//eos/user/x/xcheng/FASER/test.root",
        )
        self.assertEqual(
            s234_condor.to_xrootd_url("/eos/experiment/faser/sim/mc22/a.root"),
            "root://eospublic.cern.ch//eos/experiment/faser/sim/mc22/a.root",
        )

        # 2. 17-config matrix invariants
        self.assertEqual(len(s234_condor.CONFIG_SPECS), 17)
        c8b_ids = [cid for cid, c in s234_condor.CONFIG_SPECS.items() if c["use_c8b_preload"]]
        self.assertEqual(c8b_ids, [9])
        self.assertFalse(s234_condor.CONFIG_SPECS[9]["expect_stock_geom_lib"])
        for cid, c in s234_condor.CONFIG_SPECS.items():
            if cid != 9:
                self.assertTrue(c["expect_stock_geom_lib"])
            if abs(c["dz_geo_mm"]) <= 1e-6:
                self.assertEqual(s234_condor.geomdb_rel_for_cfg(c), "")
            else:
                self.assertEqual(s234_condor.geomdb_rel_for_cfg(c), f"geomdb/geomDB_dz_{c['dz_tag']}.sqlite")
        self.assertEqual(
            s234_condor.matmap_rel_for_geom_and_tag("TI12Data05", "m2700"),
            "matmaps/matmap_fasernu05_dz_m2700.json",
        )
        self.assertEqual(
            s234_condor.matmap_rel_for_geom_and_tag("TI12Data04", "m2700"),
            "matmaps/matmap_fasernu04_dz_m2700.json",
        )

        # 3. COOL catalog PFN rewriter
        sample_xml = (
            '<POOLFILECATALOG><File ID="AAA"><physical>'
            '<pfn filetype="ROOT_All" name="/eos/home-x/xcheng/align/FASER_Align.pool.root"/>'
            '</physical></File></POOLFILECATALOG>'
        )
        rewritten = s234_condor.rewrite_align_catalog_pfns(sample_xml, "/tmp/scratch/cool_dbs/test")
        self.assertIn('name="/tmp/scratch/cool_dbs/test/FASER_Align.pool.root"', rewritten)
        self.assertNotIn("/eos/", rewritten)
        with self.assertRaises(RuntimeError):
            s234_condor.rewrite_align_catalog_pfns("<POOLFILECATALOG/>", "/tmp/x")

        # 4. 192-wafer completeness check
        ok_wf = {(6, 16661): set(range(192))}
        ok_st = {(6, 16661): {0: 48, 1: 48, 2: 48, 3: 48}}
        self.assertEqual(s234_worker.assert_192_wafer_frames_complete(ok_wf, ok_st), 192)
        with self.assertRaises(RuntimeError):
            s234_worker.assert_192_wafer_frames_complete({(6, 16661): set(range(191))}, ok_st)
        with self.assertRaises(RuntimeError):
            s234_worker.assert_192_wafer_frames_complete(ok_wf, {(6, 16661): {0: 47, 1: 49, 2: 48, 3: 48}})

        # 5. Cross-split fail-closed locks (SystemExit(2))
        for bad_job, sp in (
            ({"job_id": "j1", "is_mc": False, "run": 16661, "stream_tag": 4, "sample_kind": 11}, "mc_lowp"),
            ({"job_id": "j2", "is_mc": False, "run": 20010, "stream_tag": 1, "sample_kind": 0}, "raw25_cr"),
            ({"job_id": "j3", "is_mc": False, "run": 17231, "stream_tag": 2, "sample_kind": 0}, "data2224"),
            ({"job_id": "j4", "is_mc": False, "run": 15000, "stream_tag": 4, "sample_kind": 11, "inputs": ["/eos/project/f/faser-commissioning/Tracking/CleanAlignment3ST/016661/filtered-raw/a.raw"]}, "clean3st"),
        ):
            with self.assertRaises(SystemExit) as cm:
                s234_condor.assert_job_matches_split(bad_job, sp)
            self.assertEqual(cm.exception.code, 2)

        with self.assertRaises(SystemExit) as cm:
            s234_condor._validate_wave_split("wave2_raw25_cr", "data2224")
        self.assertEqual(cm.exception.code, 2)

    def test_06_five_way_conservation_synthetic_tomography_and_plots_cli_subprocess(self) -> None:
        # 1. Worker 5-way Pl0..Pl5 conservation positive & negative unit checks
        nt, nl = s234_worker.assert_5way_pl6_conservation(
            trk_coll=[3, 1],
            trk_ift_exp_live_wafers=[5, 6],
            trk_ift_pl6_state=[1, 2, 3, 4, 5, 6, 2, 2, 2, 2, 2, 3],
            trk_ift_pl6_du_mm=[0.0] * 12,
            trk_ift_pl6_pull=[0.0] * 12,
            trk_ift_pl6_chi2_road=[0.0] * 12,
            trk_ift_pl6_meas_chi2=[0.0] * 12,
        )
        self.assertEqual((nt, nl), (2, 11))
        # Violate by 1 plane -> MUST fail closed!
        with self.assertRaises(RuntimeError):
            s234_worker.assert_5way_pl6_conservation(
                trk_coll=[3],
                trk_ift_exp_live_wafers=[6],
                trk_ift_pl6_state=[1, 2, 2, 2, 2, 2],
                trk_ift_pl6_du_mm=[0.0] * 6,
                trk_ift_pl6_pull=[0.0] * 6,
                trk_ift_pl6_chi2_road=[0.0] * 6,
                trk_ift_pl6_meas_chi2=[0.0] * 6,
            )
        # Invalid state code 7 -> MUST fail closed!
        with self.assertRaises(RuntimeError):
            s234_worker.assert_5way_pl6_conservation(
                trk_coll=[3],
                trk_ift_exp_live_wafers=[5],
                trk_ift_pl6_state=[7, 2, 2, 2, 2, 2],
                trk_ift_pl6_du_mm=[0.0] * 6,
                trk_ift_pl6_pull=[0.0] * 6,
                trk_ift_pl6_chi2_road=[0.0] * 6,
                trk_ift_pl6_meas_chi2=[0.0] * 6,
            )

        # 2. Synthetic low-p tomography + 10-PNG / 6-TSV subprocess CLI end-to-end test
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ana_dir = td_p / "analysis"
            ga_dir = td_p / "geom_align"
            plots_dir = td_p / "plots"

            tables = s234_tomo.build_synthetic_s234_fixture(n_events_per_cfg=180, seed=23406)
            ana_paths = s234_tomo.run_full_tomography_analysis(tables, out_dir=ana_dir)
            manifest = json.loads(Path(ana_paths["analysis_manifest"]).read_text(encoding="utf-8"))
            self.assertEqual(manifest["blinding_leaked_data_2526"], 0)
            self.assertEqual(manifest["data_2526_sr_rows"], 0)
            self.assertTrue(manifest["gate_d3_5way_conservation"]["pass"])
            self.assertEqual(manifest["gate_d3_5way_conservation"]["n_violations"], 0)
            self.assertAlmostEqual(manifest["gate_d3_5way_conservation"]["conservation_rate_pct"], 100.0, places=6)

            # Unconditional Gate C3 (<1e-11 mm wafer parity) & Gate D1 (3ST invariance on paired events) assertions
            cfg_mat = json.loads(Path(ana_paths["config_matrix_summary"]).read_text(encoding="utf-8"))
            dc_c2 = cfg_mat["by_config"]["C2_GEO27_OFF_NAIVE"]["ckf_4st_bi_zone1"]["median_delta_chi2_43"]
            dc_c3 = cfg_mat["by_config"]["C3_GEO27_OFF_RECONJ"]["ckf_4st_bi_zone1"]["median_delta_chi2_43"]
            self.assertGreater(dc_c2, dc_c3)

            wf_par = cfg_mat["c8b_vs_c6_era_res_wafer_parity"]
            self.assertIs(wf_par["measured"], True)
            self.assertIs(wf_par["gate_c3_pass"], True)
            self.assertLess(float(wf_par["max_3d_wafer_diff_mm"]), 1.0e-11)

            paired_deltas = cfg_mat["paired_uid64_deltas"]
            for pk in (
                "C0_vs_C3_official_pure_dz",
                "C1_vs_C4_oscar_pure_dz",
                "C0_vs_C6_primary_dz27",
                "C8a_vs_C6_ERA_RES_geomodel_vs_stock_cool",
                "C8b_vs_C6_ERA_RES_geomodel_vs_patched_cool",
            ):
                with self.subTest(paired_key=pk):
                    self.assertIn(pk, paired_deltas)
                    self.assertGreater(int(paired_deltas[pk]["n_paired_uid64"]), 0)
                    self.assertIs(paired_deltas[pk]["gate_d1_3st_invariant"], True)

            # Negative Gate D3 test: genuinely corrupt 1 live pl6_state (>=2) -> 0 and verify fail-closed abort!
            bad_tables = dict(tables)
            bad_c3 = dict(tables["clean3st"])
            bad_trk = dict(tables["clean3st"]["tracks"])
            bad_pl6 = np.array(bad_trk["pl6_state"], copy=True)
            live_pos = np.argwhere(bad_pl6 >= 2)
            self.assertGreater(int(live_pos.shape[0]), 0)
            bad_pl6[int(live_pos[0, 0]), int(live_pos[0, 1])] = 0
            bad_trk["pl6_state"] = bad_pl6
            bad_ca = s234_tomo.audit_5way_conservation(bad_trk, label="neg_d3")
            self.assertEqual(int(bad_ca["n_violations"]), 1)
            self.assertFalse(bool(bad_ca["gate_d3_pass"]))
            bad_c3["tracks"] = bad_trk
            bad_c3["conservation_audit"] = bad_ca
            bad_tables["clean3st"] = bad_c3
            bad_ana_dir = td_p / "bad_ana"
            with self.assertRaises(RuntimeError):
                s234_tomo.run_full_tomography_analysis(bad_tables, out_dir=bad_ana_dir)
            self.assertFalse(bad_ana_dir.exists())

            # Execute s234_make_plots_and_tables.py via strictly 1-core subprocess CLI!
            sub_env = dict(os.environ)
            for tk in THREAD_ENV_KEYS_7:
                sub_env[tk] = "1"
            sub_env["MPLBACKEND"] = "Agg"
            cmd = [
                sys.executable,
                str(SCRIPT_DIR / "s234_make_plots_and_tables.py"),
                "--analysis-dir", str(ana_dir),
                "--geom-align-dir", str(ga_dir),
                "--out-dir", str(plots_dir),
                "--allow-synthetic-track1",
            ]
            res = subprocess.run(cmd, env=sub_env, capture_output=True, text=True, timeout=180)
            self.assertEqual(
                res.returncode, 0,
                f"s234_make_plots_and_tables.py CLI failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
            )

            pm_path = plots_dir / "s234_plots_manifest.json"
            self.assertTrue(pm_path.is_file(), "Missing s234_plots_manifest.json")
            pm = json.loads(pm_path.read_text(encoding="utf-8"))
            self.assertEqual(pm["n_figures"], 10)
            self.assertEqual(pm["n_tables"], 6)
            self.assertEqual(pm["blinding_leaked_data_2526"], 0)
            self.assertEqual(pm["data_2526_sr_rows"], 0)
            self.assertTrue(pm["noredq_schema_verified"])

            # Verify all 10 300-dpi PNGs
            png_keys = [f"fig{i:02d}" for i in range(1, 11)]
            for fk in png_keys:
                fp = Path(pm["artifacts"][fk])
                self.assertTrue(fp.is_file() and fp.stat().st_size > 10_000, f"Missing/tiny PNG {fk}: {fp}")
                w, h = _read_png_dimensions(fp)
                self.assertGreaterEqual(w, 1800, f"PNG {fk} width {w} < 1800 (expected 300 dpi)")
                self.assertGreaterEqual(h, 900, f"PNG {fk} height {h} < 900 (expected 300 dpi)")

            # Verify all 6 TSV tables
            tsv_keys = [k for k in pm["artifacts"] if k.startswith("tab0")]
            self.assertEqual(len(tsv_keys), 6, f"Expected 6 TSV tables, got {tsv_keys}")
            for tk in tsv_keys:
                tp = Path(pm["artifacts"][tk])
                self.assertTrue(tp.is_file() and tp.stat().st_size > 40, f"Missing/empty TSV {tk}: {tp}")
                lines = [ln for ln in tp.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertGreaterEqual(len(lines), 2, f"TSV {tk} has < 2 lines (header + rows)")
                self.assertIn("\t", lines[0], f"TSV {tk} header not tab-delimited")

    def test_07_gate_f_frozen_files_untouched(self) -> None:
        """Fail-closed Gate F: ZERO edits to frozen Stage 231/232/233 files, root CMakeLists.txt, or non-S234 tracked files."""
        res_diff = subprocess.run(
            ["git", "diff", "HEAD", "--name-only"],
            cwd=str(REPO_DIR), capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(res_diff.returncode, 0, f"git diff HEAD failed: {res_diff.stderr}")
        res_st = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(REPO_DIR), capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(res_st.returncode, 0, f"git status failed: {res_st.stderr}")

        touched: set[str] = {ln.strip() for ln in res_diff.stdout.splitlines() if ln.strip()}
        for ln in res_st.stdout.splitlines():
            if len(ln) >= 4 and not ln.startswith("??"):
                raw_p = ln[3:].strip()
                if " -> " in raw_p:
                    old_p, new_p = raw_p.split(" -> ", 1)
                    touched.add(old_p.strip())
                    touched.add(new_p.strip())
                else:
                    touched.add(raw_p)

        frozen_patterns = ("s231_", "s232_", "s233_", "S231", "S232", "S233", "stage231", "stage232", "stage233")
        allowed_s234_rel = {str(p.relative_to(REPO_DIR)) for p in ALL_14_S234_FILES}
        frozen_hits = [
            f for f in sorted(touched)
            if f == "AnalysisZipFramework/CMakeLists.txt" or any(pat in f for pat in frozen_patterns)
        ]
        self.assertEqual(frozen_hits, [], f"GATE F VIOLATION: modified frozen S231/S232/S233/CMakeLists files: {frozen_hits}")
        non_s234_hits = [
            f for f in sorted(touched)
            if (f != ".gitignore") and (f not in allowed_s234_rel) and not (f.startswith("workbook/") and "stage234" in f)
        ]
        self.assertEqual(non_s234_hits, [], f"GATE F VIOLATION: modified non-Stage-234 tracked files: {non_s234_hits}")
        if ".gitignore" in touched:
            res_ig = subprocess.run(
                ["git", "diff", "HEAD", "-U0", "--", ".gitignore"],
                cwd=str(REPO_DIR), capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(res_ig.returncode, 0, f"git diff HEAD -- .gitignore failed: {res_ig.stderr}")
            deleted_ig = [
                ln for ln in res_ig.stdout.splitlines()
                if ln.startswith("-") and not ln.startswith("--- ")
            ]
            self.assertEqual(
                deleted_ig, [],
                f"GATE F VIOLATION: .gitignore must be strictly append-only (found deleted lines): {deleted_ig}",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
