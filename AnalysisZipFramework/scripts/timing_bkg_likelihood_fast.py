#!/usr/bin/env python3
"""
timing_bkg_likelihood_fast.py

High-performance pure-IEEE-754 FP64 dispatcher for the FASER nu_mu Timing
joint 6-component Poisson profile likelihood (`timing_bkg_likelihood.py`).

Backends supported:
  - `cupy`:   Fused 2-kernel CuPy 13.4.1 RawModule (`TimingBkgLikelihoodCore.hpp`,
              `-std=c++17`, pure FP64, ~12 MB VRAM for N=12,000 toys).
  - `native`: Compiled C++17 + OpenMP shared library `libtiming_bkg_likelihood.so`
              via `ctypes` (exact same single-source header; respects `OMP_NUM_THREADS`;
              auto-JIT compiles into scratch dir if missing or ABI differs).
  - `scipy`:  Frozen reference oracle `timing_bkg_likelihood.py` (clean fallback).
  - `auto`:   Uses `cupy` when CUDA + CuPy are available (unless `device="cpu"`),
              otherwise `native`, otherwise `scipy`.

Returns the exact same dictionary schema as
`timing_bkg_likelihood.evaluate_joint_background` (plus `q0_zero_muon` and
`p0_zero_muon` matching `timing_bkg_likelihood_gpu.py`).
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import timing_bkg_likelihood as tbl

# ---------------------------------------------------------------------------
# 1. Exact Byte-Matched NumPy Structured Dtypes (Synced with TimingBkgLikelihoodCore.hpp)
# ---------------------------------------------------------------------------

EXPECTED_API_VERSION = 22201

B1_STRATUM_DTYPE = np.dtype(
    [
        ("n_sr_prompt", np.float64),
        ("n_cr_prompt", np.float64),
        ("n_cr_tail0", np.float64),
        ("n_cr_tail1", np.float64),
        ("genie_cr_tail0", np.float64),
        ("genie_cr_tail0_sumw2", np.float64),
        ("genie_cr_tail1", np.float64),
        ("genie_cr_tail1_sumw2", np.float64),
    ],
    align=True,
)

CASE_DTYPE = np.dtype(
    [
        # B1 scalars (5)
        ("b1_kappa", np.float64),
        ("b1_sigma_ln_kappa", np.float64),
        ("b1_c_t0", np.float64),
        ("b1_sigma_ln_c_t0", np.float64),
        ("b1_genie_rel_syst", np.float64),
        # B2 (9)
        ("b2_n_sr_1hit_prompt_0", np.float64),
        ("b2_n_sr_1hit_prompt_1", np.float64),
        ("b2_n_cr_1hit_prompt_0", np.float64),
        ("b2_n_cr_1hit_prompt_1", np.float64),
        ("b2_n_tail0_single", np.float64),
        ("b2_n_tail1_single", np.float64),
        ("b2_n_tail_denom", np.float64),
        ("b2_kappa_1hit", np.float64),
        ("b2_sigma_ln_kappa_1hit", np.float64),
        # B3_2hit (6)
        ("b3_2h_n_cr_obs", np.float64),
        ("b3_2h_mu_cr_genie", np.float64),
        ("b3_2h_mu_cr_genie_sumw2", np.float64),
        ("b3_2h_genie_rel_syst", np.float64),
        ("b3_2h_transfer", np.float64),
        ("b3_2h_sigma_ln_transfer", np.float64),
        # B3_1hit (6)
        ("b3_1h_n_cr_obs", np.float64),
        ("b3_1h_mu_cr_genie", np.float64),
        ("b3_1h_mu_cr_genie_sumw2", np.float64),
        ("b3_1h_genie_rel_syst", np.float64),
        ("b3_1h_transfer", np.float64),
        ("b3_1h_sigma_ln_transfer", np.float64),
        # B4 (7)
        ("b4_n_edge_obs", np.float64),
        ("b4_mu_edge_genie", np.float64),
        ("b4_mu_edge_genie_sumw2", np.float64),
        ("b4_genie_rel_syst", np.float64),
        ("b4_grazing_sr_za_bound", np.float64),
        ("b4_n_edge_denom", np.float64),
        ("b4_sigma_ln_transfer", np.float64),
        # B5 (12)
        ("b5_n_sr_za_obs", np.float64),
        ("b5_mu_sr_za_genie", np.float64),
        ("b5_mu_sr_za_genie_sumw2", np.float64),
        ("b5_mu_sr_za_genie_rel_syst", np.float64),
        ("b5_n_acc_hits_beam1", np.float64),
        ("b5_n_acc_denom_beam1", np.float64),
        ("b5_n_acc_hits_emp_unp", np.float64),
        ("b5_n_acc_denom_emp_unp", np.float64),
        ("b5_n_nc_direct_sr_zb", np.float64),
        ("b5_nc_direct_transfer", np.float64),
        ("b5_kappa_acc", np.float64),
        ("b5_sigma_ln_kappa_acc", np.float64),
        # Shared correlation fractions (2)
        ("genie_corr_frac", np.float64),
        ("transfer_corr_frac", np.float64),
        # Int32 flags & CSR slice (10)
        ("b1_strata_offset", np.int32),
        ("b1_strata_count", np.int32),
        ("b1_enabled", np.int32),
        ("b2_enabled", np.int32),
        ("b3_2h_enabled", np.int32),
        ("b3_1h_enabled", np.int32),
        ("b4_enabled", np.int32),
        ("b5_enabled", np.int32),
        ("b5_rate_mode", np.int32),
        ("_pad0", np.int32),
    ],
    align=True,
)

COMP_RES_DTYPE = np.dtype(
    [
        ("central_unclipped", np.float64),
        ("central_mle", np.float64),
        ("err", np.float64),
        ("UL90", np.float64),
        ("UL95", np.float64),
        ("garwood_UL90", np.float64),
        ("garwood_UL95", np.float64),
        ("CLs_UL90", np.float64),
        ("CLs_UL95", np.float64),
        ("extra0", np.float64),
        ("extra1", np.float64),
        ("extra2", np.float64),
    ],
    align=True,
)

SINGLE_RESULT_DTYPE = np.dtype(
    [
        ("B_tot_central", np.float64),
        ("B_tot_err_sym", np.float64),
        ("B_tot_UL90", np.float64),
        ("B_tot_UL95", np.float64),
        ("B_tot_garwood_UL90", np.float64),
        ("B_tot_garwood_UL95", np.float64),
        ("B_tot_CLs_UL90", np.float64),
        ("B_tot_CLs_UL95", np.float64),
        ("q0_zero_muon", np.float64),
        ("p0_zero_muon", np.float64),
        ("B_2hit_central", np.float64),
        ("B_2hit_UL90", np.float64),
        ("B_2hit_UL95", np.float64),
        ("B_1hit_central", np.float64),
        ("B_1hit_UL90", np.float64),
        ("B_1hit_UL95", np.float64),
        ("B1_CR", np.float64),
        ("B2_CR", np.float64),
        ("B1_CR_err", np.float64),
        ("B2_CR_err", np.float64),
        ("B1", COMP_RES_DTYPE),
        ("B2", COMP_RES_DTYPE),
        ("B3_1hit", COMP_RES_DTYPE),
        ("B3_2hit", COMP_RES_DTYPE),
        ("B4", COMP_RES_DTYPE),
        ("B5", COMP_RES_DTYPE),
    ],
    align=True,
)

assert B1_STRATUM_DTYPE.itemsize == 64
assert CASE_DTYPE.itemsize == 416
assert COMP_RES_DTYPE.itemsize == 96
assert SINGLE_RESULT_DTYPE.itemsize == 736

_COMP_NAMES = ("B1", "B2", "B3_1hit", "B3_2hit", "B4", "B5")

# ---------------------------------------------------------------------------
# 2. Source Discovery, Native .so Loader (with Scratch JIT), & CuPy RawModule
# ---------------------------------------------------------------------------

_NATIVE_LIB: ctypes.CDLL | None = None
_NATIVE_LIB_PATH: str = ""
_NATIVE_LOAD_TRIED: bool = False
_NATIVE_WARNED: bool = False

_CUPY_MODULE: Any = None
_CUPY_KERNELS: dict[str, Any] = {}
_CUPY_LOAD_TRIED: bool = False
_CUPY_LAST_PEAK_ALLOC_MB: float = 0.0
_CUPY_LAST_PEAK_RESV_MB: float = 0.0


def _locate_core_sources() -> tuple[Path | None, Path | None]:
    """Find TimingBkgLikelihoodCore.hpp and timing_bkg_likelihood_native.cxx."""
    framework_dir = SCRIPT_DIR.parent
    candidates_hdr = [
        framework_dir / "include" / "TimingBkgLikelihoodCore.hpp",
        SCRIPT_DIR / "TimingBkgLikelihoodCore.hpp",
        framework_dir.parent / "AnalysisZipFramework" / "include" / "TimingBkgLikelihoodCore.hpp",
    ]
    candidates_cxx = [
        framework_dir / "source" / "timing_bkg_likelihood_native.cxx",
        SCRIPT_DIR / "timing_bkg_likelihood_native.cxx",
        framework_dir.parent / "AnalysisZipFramework" / "source" / "timing_bkg_likelihood_native.cxx",
    ]
    hdr = next((p for p in candidates_hdr if p.is_file()), None)
    cxx = next((p for p in candidates_cxx if p.is_file()), None)
    return hdr, cxx


def _verify_and_bind_native_lib(lib: ctypes.CDLL) -> bool:
    """Fail-closed ABI & struct-size check before binding ctypes signatures."""
    try:
        lib.tbl_api_version.argtypes = []
        lib.tbl_api_version.restype = ctypes.c_int
        if int(lib.tbl_api_version()) != EXPECTED_API_VERSION:
            return False

        lib.tbl_struct_sizes.argtypes = [
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.tbl_struct_sizes.restype = ctypes.c_int
        c_sz = ctypes.c_size_t(0)
        s_sz = ctypes.c_size_t(0)
        r_sz = ctypes.c_size_t(0)
        if int(lib.tbl_struct_sizes(ctypes.byref(c_sz), ctypes.byref(s_sz), ctypes.byref(r_sz))) != 0:
            return False
        if (
            int(c_sz.value) != CASE_DTYPE.itemsize
            or int(s_sz.value) != B1_STRATUM_DTYPE.itemsize
            or int(r_sz.value) != SINGLE_RESULT_DTYPE.itemsize
        ):
            return False

        lib.tbl_omp_max_threads.argtypes = []
        lib.tbl_omp_max_threads.restype = ctypes.c_int

        lib.tbl_eval_single_cpu.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.tbl_eval_single_cpu.restype = ctypes.c_int

        lib.tbl_eval_batch_cpu.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.tbl_eval_batch_cpu.restype = ctypes.c_int

        lib.tbl_eval_special_arrays_cpu.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.tbl_eval_special_arrays_cpu.restype = ctypes.c_int

        lib.tbl_special_selftest.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.tbl_special_selftest.restype = ctypes.c_int
        return True
    except (AttributeError, OSError):
        return False


def _jit_compile_native_lib(hdr: Path, cxx: Path) -> Path | None:
    """Compile libtiming_bkg_likelihood.so on demand into scratch/tmp dir."""
    gxx = shutil.which(os.environ.get("CXX", "g++")) or shutil.which("g++")
    if not gxx:
        return None

    scratch_base = (
        os.environ.get("_CONDOR_SCRATCH_DIR")
        or os.environ.get("TMPDIR")
        or tempfile.gettempdir()
    )
    cache_dir = Path(scratch_base) / "tbl_native_jit_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Key cache filename on (API version, compiler mtime/size, header & cxx mtime/size) — no hashing
    hdr_st = hdr.stat()
    cxx_st = cxx.stat()
    gxx_st = Path(gxx).resolve().stat()
    tag = (
        f"v{EXPECTED_API_VERSION}"
        f"_h{int(hdr_st.st_mtime)}_{hdr_st.st_size}"
        f"_c{int(cxx_st.st_mtime)}_{cxx_st.st_size}"
        f"_g{gxx_st.st_size}"
    )
    so_path = cache_dir / f"libtiming_bkg_likelihood_{tag}.so"
    if so_path.is_file():
        return so_path

    tmp_so = cache_dir / f".tmp_{os.getpid()}_{tag}.so"
    cmd = [
        gxx,
        "-O3",
        "-DNDEBUG",
        "-std=c++17",
        "-fPIC",
        "-shared",
        "-fopenmp",
        "-march=x86-64-v3",
        "-fno-math-errno",
        "-fno-trapping-math",
        f"-I{hdr.parent}",
        str(cxx),
        "-o",
        str(tmp_so),
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if res.returncode != 0:
            # Fallback without -march=x86-64-v3 in case of exotic CPU/cross-compile
            cmd_portable = [a for a in cmd if a != "-march=x86-64-v3"]
            res = subprocess.run(cmd_portable, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
            if res.returncode != 0:
                tmp_so.unlink(missing_ok=True)
                return None
        os.replace(tmp_so, so_path)
        return so_path
    except OSError:
        tmp_so.unlink(missing_ok=True)
        return None


def load_native_library(*, allow_jit: bool = True) -> ctypes.CDLL | None:
    """Load and verify `libtiming_bkg_likelihood.so`, JIT-compiling into scratch if needed."""
    global _NATIVE_LIB, _NATIVE_LIB_PATH, _NATIVE_LOAD_TRIED
    if _NATIVE_LOAD_TRIED:
        return _NATIVE_LIB
    _NATIVE_LOAD_TRIED = True

    framework_dir = SCRIPT_DIR.parent
    repo_root = framework_dir.parent
    candidates: list[Path] = []
    env_path = os.environ.get("TBL_NATIVE_LIB", "").strip()
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend([
        repo_root / "build" / "libtiming_bkg_likelihood.so",
        repo_root / "build_stage222" / "libtiming_bkg_likelihood.so",
        framework_dir / "libtiming_bkg_likelihood.so",
        SCRIPT_DIR / "libtiming_bkg_likelihood.so",
        Path.cwd() / "libtiming_bkg_likelihood.so",
    ])

    hdr, cxx = _locate_core_sources()
    src_mtime = max(
        hdr.stat().st_mtime if hdr is not None else 0.0,
        cxx.stat().st_mtime if cxx is not None else 0.0,
    )

    for cand in candidates:
        if not cand.is_file():
            continue
        # Skip stale prebuilt .so if sources are newer (unless explicitly pinned via TBL_NATIVE_LIB)
        if (not env_path or cand != Path(env_path)) and src_mtime > 0.0 and cand.stat().st_mtime + 1e-3 < src_mtime:
            continue
        try:
            lib = ctypes.CDLL(str(cand))
        except OSError:
            continue
        if _verify_and_bind_native_lib(lib):
            _NATIVE_LIB = lib
            _NATIVE_LIB_PATH = str(cand)
            return _NATIVE_LIB

    if allow_jit and hdr is not None and cxx is not None:
        jit_so = _jit_compile_native_lib(hdr, cxx)
        if jit_so is not None:
            try:
                lib = ctypes.CDLL(str(jit_so))
                if _verify_and_bind_native_lib(lib):
                    _NATIVE_LIB = lib
                    _NATIVE_LIB_PATH = str(jit_so)
                    return _NATIVE_LIB
            except OSError:
                pass

    return None


def native_available() -> bool:
    return load_native_library() is not None


def _load_cupy_kernels() -> dict[str, Any] | None:
    """Compile and cache CuPy RawModule from TimingBkgLikelihoodCore.hpp (-std=c++17)."""
    global _CUPY_MODULE, _CUPY_KERNELS, _CUPY_LOAD_TRIED
    if _CUPY_LOAD_TRIED:
        return _CUPY_KERNELS if _CUPY_KERNELS else None
    _CUPY_LOAD_TRIED = True

    try:
        import cupy as cp  # type: ignore[import-not-found]
        if int(cp.cuda.runtime.getDeviceCount()) <= 0:
            return None
    except Exception:
        return None

    hdr, _ = _locate_core_sources()
    if hdr is None:
        return None

    try:
        code = hdr.read_text(encoding="utf-8")
        mod = cp.RawModule(
            code=code,
            options=("-std=c++17",),
            name_expressions=(
                "tbl_k_eval_components",
                "tbl_k_eval_topo_and_joint_conv",
                "tbl_k_eval_special",
            ),
        )
        _CUPY_MODULE = mod
        _CUPY_KERNELS = {
            "cp": cp,
            "k_components": mod.get_function("tbl_k_eval_components"),
            "k_joint": mod.get_function("tbl_k_eval_topo_and_joint_conv"),
            "k_special": mod.get_function("tbl_k_eval_special"),
        }
        return _CUPY_KERNELS
    except Exception as exc:
        print(
            f"[timing_bkg_likelihood_fast] WARNING: CuPy RawModule compilation failed ({exc}); "
            "falling back cleanly.",
            file=sys.stderr,
            flush=True,
        )
        return None


def cupy_available() -> bool:
    try:
        import cupy as cp  # type: ignore[import-not-found]
        return int(cp.cuda.runtime.getDeviceCount()) > 0 and (_locate_core_sources()[0] is not None)
    except Exception:
        return False


def reset_cupy_vram_stats() -> None:
    global _CUPY_LAST_PEAK_ALLOC_MB, _CUPY_LAST_PEAK_RESV_MB
    _CUPY_LAST_PEAK_ALLOC_MB = 0.0
    _CUPY_LAST_PEAK_RESV_MB = 0.0


def get_last_cupy_vram_mb() -> tuple[float, float]:
    """Return (peak_allocated_mb, peak_reserved_mb) observed across CuPy RawKernel calls."""
    return _CUPY_LAST_PEAK_ALLOC_MB, _CUPY_LAST_PEAK_RESV_MB


def resolve_fast_backend(backend: str = "auto", device: str = "auto") -> str:
    """Resolve effective backend in {'cupy', 'native', 'scipy'}."""
    b_req = str(backend).strip().lower()
    d_req = str(device).strip().lower()
    if b_req == "scipy":
        return "scipy"
    if b_req == "native":
        return "native" if native_available() else "scipy"
    if b_req == "cupy":
        if d_req != "cpu" and cupy_available() and _load_cupy_kernels() is not None:
            return "cupy"
        return "native" if native_available() else "scipy"
    if b_req == "auto":
        if d_req != "cpu" and cupy_available() and _load_cupy_kernels() is not None:
            return "cupy"
        if native_available():
            return "native"
        return "scipy"
    raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'cupy', 'native', or 'scipy'.")


def get_backend_info(backend: str = "auto", device: str = "auto") -> dict[str, Any]:
    resolved = resolve_fast_backend(backend, device)
    info: dict[str, Any] = {
        "requested_backend": str(backend),
        "requested_device": str(device),
        "resolved_backend": resolved,
        "native_lib_path": _NATIVE_LIB_PATH,
        "cupy_available": cupy_available(),
    }
    if resolved == "native" and _NATIVE_LIB is not None:
        info["omp_max_threads"] = int(_NATIVE_LIB.tbl_omp_max_threads())
    if resolved == "cupy":
        try:
            import cupy as cp  # type: ignore[import-not-found]
            props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
            name = props.get("name", b"CUDA GPU")
            info["gpu_name"] = name.decode("utf-8", errors="replace") if isinstance(name, bytes) else str(name)
            info["cupy_version"] = str(cp.__version__)
        except Exception:
            info["gpu_name"] = "CUDA GPU"
    return info


# ---------------------------------------------------------------------------
# 3. Packing & Unpacking Between JointBkgInput <-> POD Structured Arrays
# ---------------------------------------------------------------------------

def _normalize_inputs(
    inputs: Sequence[tbl.JointBkgInput | Mapping[str, Any]],
) -> list[tbl.JointBkgInput]:
    return [
        x if isinstance(x, tbl.JointBkgInput) else tbl.JointBkgInput.from_dict(x)
        for x in inputs
    ]


def _pack_cases_and_strata(
    j_inputs: Sequence[tbl.JointBkgInput],
) -> tuple[np.ndarray, np.ndarray]:
    """Pack a sequence of JointBkgInput into contiguous CASE_DTYPE + CSR B1_STRATUM_DTYPE arrays."""
    n = len(j_inputs)
    cases = np.zeros(n, dtype=CASE_DTYPE)
    total_strata = sum(len(x.b1.strata) if x.b1.enabled else 0 for x in j_inputs)
    # Allocate at least 1 dummy element so data pointer is always non-null
    strata = np.zeros(max(1, total_strata), dtype=B1_STRATUM_DTYPE)

    s_off = 0
    for i, inp in enumerate(j_inputs):
        b1 = inp.b1
        b2 = inp.b2
        b32 = inp.b3_2hit
        b31 = inp.b3_1hit
        b4 = inp.b4
        b5 = inp.b5

        row = cases[i]
        row["b1_kappa"] = float(b1.kappa)
        row["b1_sigma_ln_kappa"] = float(b1.sigma_ln_kappa)
        row["b1_c_t0"] = float(b1.c_t0)
        row["b1_sigma_ln_c_t0"] = float(b1.sigma_ln_c_t0)
        row["b1_genie_rel_syst"] = float(b1.genie_rel_syst)

        row["b2_n_sr_1hit_prompt_0"] = float(b2.n_sr_1hit_prompt_0)
        row["b2_n_sr_1hit_prompt_1"] = float(b2.n_sr_1hit_prompt_1)
        row["b2_n_cr_1hit_prompt_0"] = float(b2.n_cr_1hit_prompt_0)
        row["b2_n_cr_1hit_prompt_1"] = float(b2.n_cr_1hit_prompt_1)
        row["b2_n_tail0_single"] = float(b2.n_tail0_single)
        row["b2_n_tail1_single"] = float(b2.n_tail1_single)
        row["b2_n_tail_denom"] = float(b2.n_tail_denom)
        row["b2_kappa_1hit"] = float(b2.kappa_1hit)
        row["b2_sigma_ln_kappa_1hit"] = float(b2.sigma_ln_kappa_1hit)

        row["b3_2h_n_cr_obs"] = float(b32.n_cr_obs)
        row["b3_2h_mu_cr_genie"] = float(b32.mu_cr_genie)
        row["b3_2h_mu_cr_genie_sumw2"] = float(b32.mu_cr_genie_sumw2)
        row["b3_2h_genie_rel_syst"] = float(b32.genie_rel_syst)
        row["b3_2h_transfer"] = float(b32.transfer)
        row["b3_2h_sigma_ln_transfer"] = float(b32.sigma_ln_transfer)

        row["b3_1h_n_cr_obs"] = float(b31.n_cr_obs)
        row["b3_1h_mu_cr_genie"] = float(b31.mu_cr_genie)
        row["b3_1h_mu_cr_genie_sumw2"] = float(b31.mu_cr_genie_sumw2)
        row["b3_1h_genie_rel_syst"] = float(b31.genie_rel_syst)
        row["b3_1h_transfer"] = float(b31.transfer)
        row["b3_1h_sigma_ln_transfer"] = float(b31.sigma_ln_transfer)

        row["b4_n_edge_obs"] = float(b4.n_edge_obs)
        row["b4_mu_edge_genie"] = float(b4.mu_edge_genie)
        row["b4_mu_edge_genie_sumw2"] = float(b4.mu_edge_genie_sumw2)
        row["b4_genie_rel_syst"] = float(b4.genie_rel_syst)
        row["b4_grazing_sr_za_bound"] = float(b4.grazing_sr_za_bound)
        row["b4_n_edge_denom"] = float(b4.n_edge_denom)
        row["b4_sigma_ln_transfer"] = float(b4.sigma_ln_transfer)

        row["b5_n_sr_za_obs"] = float(b5.n_sr_za_obs)
        row["b5_mu_sr_za_genie"] = float(b5.mu_sr_za_genie)
        row["b5_mu_sr_za_genie_sumw2"] = float(b5.mu_sr_za_genie_sumw2)
        row["b5_mu_sr_za_genie_rel_syst"] = float(b5.mu_sr_za_genie_rel_syst)
        row["b5_n_acc_hits_beam1"] = float(b5.n_acc_hits_beam1)
        row["b5_n_acc_denom_beam1"] = float(b5.n_acc_denom_beam1)
        row["b5_n_acc_hits_emp_unp"] = float(b5.n_acc_hits_emp_unp)
        row["b5_n_acc_denom_emp_unp"] = float(b5.n_acc_denom_emp_unp)
        row["b5_n_nc_direct_sr_zb"] = float(b5.n_nc_direct_sr_zb)
        row["b5_nc_direct_transfer"] = float(b5.nc_direct_transfer)
        row["b5_kappa_acc"] = float(b5.kappa_acc)
        row["b5_sigma_ln_kappa_acc"] = float(b5.sigma_ln_kappa_acc)

        row["genie_corr_frac"] = float(inp.genie_corr_frac)
        row["transfer_corr_frac"] = float(inp.transfer_corr_frac)

        row["b1_enabled"] = 1 if b1.enabled else 0
        row["b2_enabled"] = 1 if b2.enabled else 0
        row["b3_2h_enabled"] = 1 if b32.enabled else 0
        row["b3_1h_enabled"] = 1 if b31.enabled else 0
        row["b4_enabled"] = 1 if b4.enabled else 0
        row["b5_enabled"] = 1 if b5.enabled else 0
        row["b5_rate_mode"] = 1 if b5.rate_mode == "emp_unp" else 0
        row["_pad0"] = 0

        if b1.enabled and b1.strata:
            cnt = len(b1.strata)
            row["b1_strata_offset"] = s_off
            row["b1_strata_count"] = cnt
            for st in b1.strata:
                sr = strata[s_off]
                sr["n_sr_prompt"] = float(st.n_sr_prompt)
                sr["n_cr_prompt"] = float(st.n_cr_prompt)
                sr["n_cr_tail0"] = float(st.n_cr_tail0)
                sr["n_cr_tail1"] = float(st.n_cr_tail1)
                sr["genie_cr_tail0"] = float(st.genie_cr_tail0)
                sr["genie_cr_tail0_sumw2"] = float(st.genie_cr_tail0_sumw2)
                sr["genie_cr_tail1"] = float(st.genie_cr_tail1)
                sr["genie_cr_tail1_sumw2"] = float(st.genie_cr_tail1_sumw2)
                s_off += 1
        else:
            row["b1_strata_offset"] = 0
            row["b1_strata_count"] = 0

    return cases, strata


def _unpack_single_mode_results(
    j_inputs: Sequence[tbl.JointBkgInput],
    nom_arr: np.ndarray,
    zg_arr: np.ndarray,
) -> list[dict[str, Any]]:
    """Unpack structured POD arrays into exact `evaluate_joint_background` dicts."""
    n = len(j_inputs)
    results: list[dict[str, Any]] = []

    for i in range(n):
        inp = j_inputs[i]
        nr = nom_arr[i]
        zr = zg_arr[i]

        b_ul90 = float(nr["B_tot_UL90"])
        b1_cr = float(nr["B1_CR"])
        b2_cr = float(nr["B2_CR"])

        out: dict[str, Any] = {
            "B_tot_central": float(nr["B_tot_central"]),
            "B_tot_err_sym": float(nr["B_tot_err_sym"]),
            "B_tot_UL90": b_ul90,
            "B_tot_UL95": float(nr["B_tot_UL95"]),
            "B_tot_garwood_UL90": float(nr["B_tot_garwood_UL90"]),
            "B_tot_garwood_UL95": float(nr["B_tot_garwood_UL95"]),
            "B_tot_CLs_UL90": float(nr["B_tot_CLs_UL90"]),
            "B_tot_CLs_UL95": float(nr["B_tot_CLs_UL95"]),
            "B_tot_zero_genie_UL90": float(zr["B_tot_UL90"]),
            "B_tot_zero_genie_UL95": float(zr["B_tot_UL95"]),
            "q0_zero_muon": float(nr["q0_zero_muon"]),
            "p0_zero_muon": float(nr["p0_zero_muon"]),
            # Legacy-compatible aliases
            "B_tot": float(nr["B_tot_central"]),
            "B_err": float(nr["B_tot_err_sym"]),
            # Mutually exclusive topology subtotals
            "B_2hit_central": float(nr["B_2hit_central"]),
            "B_2hit_UL90": float(nr["B_2hit_UL90"]),
            "B_2hit_UL95": float(nr["B_2hit_UL95"]),
            "B_2hit_zero_genie_UL90": float(zr["B_2hit_UL90"]),
            "B_1hit_central": float(nr["B_1hit_central"]),
            "B_1hit_UL90": float(nr["B_1hit_UL90"]),
            "B_1hit_UL95": float(nr["B_1hit_UL95"]),
            "B_1hit_zero_genie_UL90": float(zr["B_1hit_UL90"]),
            # Diagnostics
            "B1_CR": b1_cr,
            "B2_CR": b2_cr,
            "N_CR_obs_2h": float(inp.b3_2hit.n_cr_obs) if inp.b3_2hit.enabled else 0.0,
            "N_CR_obs_1h": float(inp.b3_1hit.n_cr_obs) if inp.b3_1hit.enabled else 0.0,
            "N_CR_genie_2h": float(inp.b3_2hit.mu_cr_genie) if inp.b3_2hit.enabled else 0.0,
            "N_CR_genie_1h": float(inp.b3_1hit.mu_cr_genie) if inp.b3_1hit.enabled else 0.0,
            "N_CR_excess_2h_raw": (
                float(inp.b3_2hit.n_cr_obs) - float(inp.b3_2hit.mu_cr_genie) - b1_cr
                if inp.b3_2hit.enabled
                else 0.0
            ),
            "N_CR_excess_1h_raw": (
                float(inp.b3_1hit.n_cr_obs) - float(inp.b3_1hit.mu_cr_genie) - b2_cr
                if inp.b3_1hit.enabled
                else 0.0
            ),
            "N_S0_mu_central": float(nr["B5"]["extra0"]),
            "N_S0_mu_UL90": float(nr["B5"]["extra1"]),
            "p_acc_b1": float(nr["B5"]["extra2"]),
            "zero_muon_gate_pass_0p5": bool(b_ul90 < 0.50),
            "zero_muon_gate_pass_1p0": bool(b_ul90 < 1.00),
        }

        dom_name = "none"
        dom_val = -1.0
        nested_components: dict[str, dict[str, float]] = {}

        for cname in _COMP_NAMES:
            cn = nr[cname]
            cz = zr[cname]
            c_ul90 = float(cn["UL90"])
            c_dict: dict[str, float] = {
                "central_unclipped": float(cn["central_unclipped"]),
                "central_mle": float(cn["central_mle"]),
                "err": float(cn["err"]),
                "UL90": c_ul90,
                "UL95": float(cn["UL95"]),
                "garwood_UL90": float(cn["garwood_UL90"]),
                "garwood_UL95": float(cn["garwood_UL95"]),
                "CLs_UL90": float(cn["CLs_UL90"]),
                "CLs_UL95": float(cn["CLs_UL95"]),
                "zero_genie_UL90": float(cz["UL90"]),
                "zero_genie_UL95": float(cz["UL95"]),
            }
            if cname in ("B1", "B2"):
                c_dict["n_eff"] = float(cn["extra0"])
            elif cname in ("B3_1hit", "B3_2hit"):
                c_dict["p_value_bg_only"] = float(cn["extra0"])
            elif cname == "B5":
                c_dict["N_S0_mu_central"] = float(cn["extra0"])
                c_dict["N_S0_mu_UL90"] = float(cn["extra1"])
                c_dict["p_acc"] = float(cn["extra2"])

            out[f"{cname}_central"] = c_dict["central_mle"]
            out[f"{cname}_unclipped_raw"] = c_dict["central_unclipped"]
            out[f"{cname}_err"] = c_dict["err"]
            out[f"{cname}_UL90"] = c_ul90
            out[f"{cname}_UL95"] = c_dict["UL95"]
            out[f"{cname}_garwood_UL90"] = c_dict["garwood_UL90"]
            out[f"{cname}_garwood_UL95"] = c_dict["garwood_UL95"]
            out[f"{cname}_CLs_UL90"] = c_dict["CLs_UL90"]
            out[f"{cname}_CLs_UL95"] = c_dict["CLs_UL95"]
            out[f"{cname}_zero_genie_UL90"] = c_dict["zero_genie_UL90"]
            out[f"{cname}_zero_genie_UL95"] = c_dict["zero_genie_UL95"]

            nested_components[cname] = c_dict
            if c_ul90 > dom_val:
                dom_val = c_ul90
                dom_name = cname

        out["dominant_ul90_component"] = dom_name if dom_val > 0.0 else "none"
        out["components"] = nested_components
        results.append(out)

    return results


# ---------------------------------------------------------------------------
# 4. Native CPU OpenMP & CuPy RawKernel Batch Executors
# ---------------------------------------------------------------------------

def _eval_batch_native(
    cases: np.ndarray,
    strata: np.ndarray,
    *,
    zero_genie: bool,
) -> np.ndarray:
    lib = load_native_library()
    if lib is None:
        raise RuntimeError("Native C++17 library libtiming_bkg_likelihood.so is unavailable.")
    n = int(cases.shape[0])
    out = np.zeros(n, dtype=SINGLE_RESULT_DTYPE)
    rc = int(
        lib.tbl_eval_batch_cpu(
            ctypes.c_void_p(cases.ctypes.data),
            ctypes.c_void_p(strata.ctypes.data),
            ctypes.c_int(n),
            ctypes.c_int(1 if zero_genie else 0),
            ctypes.c_void_p(out.ctypes.data),
        )
    )
    if rc != 0:
        raise RuntimeError(f"tbl_eval_batch_cpu failed with rc={rc}")
    return out


def _eval_batch_cupy(
    cases: np.ndarray,
    strata: np.ndarray,
    *,
    zero_genie: bool,
) -> np.ndarray:
    global _CUPY_LAST_PEAK_ALLOC_MB, _CUPY_LAST_PEAK_RESV_MB
    kern = _load_cupy_kernels()
    if kern is None:
        raise RuntimeError("CuPy RawModule CUDA kernels are unavailable.")
    cp = kern["cp"]
    k_comp = kern["k_components"]
    k_joint = kern["k_joint"]

    n = int(cases.shape[0])
    if n == 0:
        return np.zeros(0, dtype=SINGLE_RESULT_DTYPE)

    # View POD structs as raw uint8 byte buffers for zero-copy ABI-exact GPU transfers
    d_cases = cp.asarray(np.ascontiguousarray(cases).view(np.uint8))
    d_strata = cp.asarray(np.ascontiguousarray(strata).view(np.uint8))
    d_out = cp.empty(n * SINGLE_RESULT_DTYPE.itemsize, dtype=np.uint8)

    zg_i = np.int32(1 if zero_genie else 0)
    n_i = np.int32(n)

    # Launch 1: Component limits + q0/p0 (1 thread = 1 case)
    grid1 = ((n + 63) // 64,)
    block1 = (64,)
    k_comp(grid1, block1, (d_cases, d_strata, n_i, zg_i, d_out))

    # Launch 2: 97-pt topology subtotals + 121-pt (6x7) shared-nuisance convolution (1 block = 1 case)
    grid2 = (n,)
    block2 = (128,)
    k_joint(grid2, block2, (d_cases, d_strata, n_i, zg_i, d_out))

    cp.cuda.Stream.null.synchronize()

    pool = cp.get_default_memory_pool()
    alloc_mb = float(pool.used_bytes()) / (1024.0 * 1024.0)
    resv_mb = float(pool.total_bytes()) / (1024.0 * 1024.0)
    if alloc_mb > _CUPY_LAST_PEAK_ALLOC_MB:
        _CUPY_LAST_PEAK_ALLOC_MB = alloc_mb
    if resv_mb > _CUPY_LAST_PEAK_RESV_MB:
        _CUPY_LAST_PEAK_RESV_MB = resv_mb

    out_np = np.empty(n, dtype=SINGLE_RESULT_DTYPE)
    out_np.view(np.uint8)[:] = cp.asnumpy(d_out)
    del d_cases, d_strata, d_out
    return out_np


# ---------------------------------------------------------------------------
# 5. Public Evaluation API
# ---------------------------------------------------------------------------

def evaluate_joint_background_batch_fast(
    inputs: Sequence[tbl.JointBkgInput | Mapping[str, Any]],
    *,
    run_zero_genie: bool = True,
    backend: str = "auto",
    device: str = "auto",
    batch_size: int | None = None,
) -> list[dict[str, Any]]:
    """Evaluate a batch of JointBkgInput objects using `cupy`, `native`, or `scipy` fallback."""
    global _NATIVE_WARNED
    if not inputs:
        return []

    j_inputs = _normalize_inputs(inputs)
    resolved = resolve_fast_backend(backend, device)

    if resolved == "scipy":
        if str(backend).strip().lower() in ("auto", "native", "cupy") and not _NATIVE_WARNED:
            _NATIVE_WARNED = True
            print(
                "[timing_bkg_likelihood_fast] WARNING: native/CuPy backend unavailable; "
                "falling back to frozen timing_bkg_likelihood.py (SciPy).",
                file=sys.stderr,
                flush=True,
            )
        return [tbl.evaluate_joint_background(inp, run_zero_genie=run_zero_genie) for inp in j_inputs]

    # Single-batch dispatch for arbitrary N (or chunked only if caller explicitly passes small batch_size
    # AND wants chunking; for CuPy default chunk_size=None executes ALL N toys in 2 launches total!)
    if batch_size is not None and int(batch_size) > 0 and int(batch_size) < len(j_inputs):
        chunk_sz = int(batch_size)
        out_all: list[dict[str, Any]] = []
        for start in range(0, len(j_inputs), chunk_sz):
            out_all.extend(
                evaluate_joint_background_batch_fast(
                    j_inputs[start : start + chunk_sz],
                    run_zero_genie=run_zero_genie,
                    backend=resolved,
                    device=device,
                    batch_size=None,
                )
            )
        return out_all

    cases, strata = _pack_cases_and_strata(j_inputs)
    if resolved == "cupy":
        nom_arr = _eval_batch_cupy(cases, strata, zero_genie=False)
        zg_arr = _eval_batch_cupy(cases, strata, zero_genie=True) if run_zero_genie else nom_arr
    else:
        nom_arr = _eval_batch_native(cases, strata, zero_genie=False)
        zg_arr = _eval_batch_native(cases, strata, zero_genie=True) if run_zero_genie else nom_arr

    return _unpack_single_mode_results(j_inputs, nom_arr, zg_arr)


def evaluate_joint_background_fast(
    inp: tbl.JointBkgInput | Mapping[str, Any],
    *,
    run_zero_genie: bool = True,
    backend: str = "auto",
    device: str = "auto",
) -> dict[str, Any]:
    """Evaluate a single JointBkgInput using the fast native/CuPy engine."""
    return evaluate_joint_background_batch_fast(
        [inp],
        run_zero_genie=run_zero_genie,
        backend=backend,
        device=device,
    )[0]


def _wp_counts_kwargs_to_joint_input(kw: Mapping[str, Any]) -> tbl.JointBkgInput:
    """Convert `evaluate_wp_from_counts` keyword arguments to a `JointBkgInput`."""
    allow_2hit = bool(kw.get("allow_2hit", True))
    allow_1hit = bool(kw.get("allow_1hit", True))
    strata_objs = [
        s if isinstance(s, tbl.B1StratumInput) else tbl.B1StratumInput.from_dict(s)
        for s in kw.get("b1_strata", ())
    ]
    genie_rel_syst = float(kw.get("genie_rel_syst", 0.15))
    transfer_sr_cr = float(kw.get("transfer_sr_cr", 1.0))
    sigma_ln_transfer = float(kw.get("sigma_ln_transfer", 0.15))
    return tbl.JointBkgInput(
        b1=tbl.B1Input(
            strata=strata_objs,
            kappa=float(kw.get("b1_kappa", 1.0)),
            sigma_ln_kappa=float(kw.get("b1_sigma_ln_kappa", 0.25)),
            c_t0=float(kw.get("b1_c_t0", 1.0)),
            sigma_ln_c_t0=float(kw.get("b1_sigma_ln_c_t0", 0.15)),
            genie_rel_syst=genie_rel_syst,
            enabled=allow_2hit and (len(strata_objs) > 0),
        ),
        b2=tbl.B2Input(
            n_sr_1hit_prompt_0=float(kw.get("n_sr_1hit_prompt_0", 0.0)),
            n_sr_1hit_prompt_1=float(kw.get("n_sr_1hit_prompt_1", 0.0)),
            n_cr_1hit_prompt_0=float(kw.get("n_cr_1hit_prompt_0", 0.0)),
            n_cr_1hit_prompt_1=float(kw.get("n_cr_1hit_prompt_1", 0.0)),
            n_tail0_single=float(kw.get("n_tail0_single", 0.0)),
            n_tail1_single=float(kw.get("n_tail1_single", 0.0)),
            n_tail_denom=float(kw.get("n_tail_denom", 1.0)),
            enabled=allow_1hit,
        ),
        b3_2hit=tbl.B3ChannelInput(
            n_cr_obs=float(kw.get("n_cr_obs_2h", 0.0)),
            mu_cr_genie=float(kw.get("mu_cr_genie_2h", 0.0)),
            mu_cr_genie_sumw2=float(kw.get("mu_cr_genie_2h_sumw2", 0.0)),
            genie_rel_syst=genie_rel_syst,
            transfer=transfer_sr_cr,
            sigma_ln_transfer=sigma_ln_transfer,
            enabled=allow_2hit,
        ),
        b3_1hit=tbl.B3ChannelInput(
            n_cr_obs=float(kw.get("n_cr_obs_1h", 0.0)),
            mu_cr_genie=float(kw.get("mu_cr_genie_1h", 0.0)),
            mu_cr_genie_sumw2=float(kw.get("mu_cr_genie_1h_sumw2", 0.0)),
            genie_rel_syst=genie_rel_syst,
            transfer=transfer_sr_cr,
            sigma_ln_transfer=sigma_ln_transfer,
            enabled=allow_1hit,
        ),
        b4=tbl.B4Input(
            n_edge_obs=float(kw.get("n_edge_obs", 0.0)),
            mu_edge_genie=float(kw.get("mu_edge_genie", 0.0)),
            mu_edge_genie_sumw2=float(kw.get("mu_edge_genie_sumw2", 0.0)),
            grazing_sr_za_bound=float(kw.get("grazing_sr_za_bound", 25.0)),
            n_edge_denom=float(kw.get("n_edge_denom", 2502.0)),
            sigma_ln_transfer=float(kw.get("sigma_ln_transfer_edge", 0.35)),
            enabled=(allow_1hit or allow_2hit),
        ),
        b5=tbl.B5Input(
            n_sr_za_obs=float(kw.get("n_sr_za_obs", 0.0)),
            mu_sr_za_genie=float(kw.get("mu_sr_za_genie", 0.0)),
            mu_sr_za_genie_sumw2=float(kw.get("mu_sr_za_genie_sumw2", 0.0)),
            mu_sr_za_genie_rel_syst=float(kw.get("mu_sr_za_genie_rel_syst", 0.06)),
            n_acc_hits_beam1=float(kw.get("n_acc_hits_beam1", 0.0)),
            n_acc_denom_beam1=float(kw.get("n_acc_denom_beam1", 1.0)),
            n_acc_hits_emp_unp=float(kw.get("n_acc_hits_emp_unp", 0.0)),
            n_acc_denom_emp_unp=float(kw.get("n_acc_denom_emp_unp", 1.0)),
            n_nc_direct_sr_zb=float(kw.get("n_nc_direct_sr_zb", 0.0)),
            nc_direct_transfer=float(kw.get("nc_direct_transfer", 0.0)),
            rate_mode=str(kw.get("b5_rate_mode", "beam1_conservative")),
            enabled=(allow_1hit or allow_2hit),
        ),
    )


def evaluate_wp_batch_from_counts_fast(
    kwargs_list: Sequence[Mapping[str, Any]],
    *,
    run_zero_genie: bool = True,
    backend: str = "auto",
    device: str = "auto",
) -> list[dict[str, Any]]:
    """Batched fast drop-in replacement for calling `evaluate_wp_from_counts` in a loop."""
    j_inputs = [_wp_counts_kwargs_to_joint_input(kw) for kw in kwargs_list]
    return evaluate_joint_background_batch_fast(
        j_inputs,
        run_zero_genie=run_zero_genie,
        backend=backend,
        device=device,
    )


# ---------------------------------------------------------------------------
# 6. Special-Function Self-Test & Array Evaluation Hooks (for Unit Tests)
# ---------------------------------------------------------------------------

def special_selftest_native() -> tuple[int, float, int]:
    """Run C++ tbl_special_selftest; returns (rc, max_err, n_checks)."""
    lib = load_native_library()
    if lib is None:
        raise RuntimeError("Native C++17 library libtiming_bkg_likelihood.so is unavailable.")
    max_err = ctypes.c_double(0.0)
    n_checks = ctypes.c_int(0)
    rc = int(lib.tbl_special_selftest(ctypes.byref(max_err), ctypes.byref(n_checks)))
    return rc, float(max_err.value), int(n_checks.value)


def eval_special_native(op: int, a_arr: np.ndarray, x_arr: np.ndarray) -> np.ndarray:
    """Evaluate C++ special function op in {0..6} over FP64 arrays."""
    lib = load_native_library()
    if lib is None:
        raise RuntimeError("Native C++17 library libtiming_bkg_likelihood.so is unavailable.")
    a_c = np.ascontiguousarray(a_arr, dtype=np.float64)
    x_c = np.ascontiguousarray(x_arr, dtype=np.float64)
    n = int(x_c.size)
    out = np.empty(n, dtype=np.float64)
    rc = int(
        lib.tbl_eval_special_arrays_cpu(
            ctypes.c_int(int(op)),
            ctypes.c_void_p(a_c.ctypes.data),
            ctypes.c_void_p(x_c.ctypes.data),
            ctypes.c_int(n),
            ctypes.c_void_p(out.ctypes.data),
        )
    )
    if rc != 0:
        raise RuntimeError(f"tbl_eval_special_arrays_cpu failed with rc={rc}")
    return out


def eval_special_cupy(op: int, a_arr: np.ndarray, x_arr: np.ndarray) -> np.ndarray:
    """Evaluate CUDA device special function op in {0..6} over FP64 arrays."""
    kern = _load_cupy_kernels()
    if kern is None:
        raise RuntimeError("CuPy RawModule CUDA kernels are unavailable.")
    cp = kern["cp"]
    k_spec = kern["k_special"]
    a_d = cp.asarray(np.ascontiguousarray(a_arr, dtype=np.float64))
    x_d = cp.asarray(np.ascontiguousarray(x_arr, dtype=np.float64))
    n = int(x_d.size)
    out_d = cp.empty(n, dtype=np.float64)
    k_spec(((n + 63) // 64,), (64,), (np.int32(int(op)), a_d, x_d, np.int32(n), out_d))
    cp.cuda.Stream.null.synchronize()
    return cp.asnumpy(out_d)
