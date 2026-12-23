#!/usr/bin/env bash
# Stage 233 Module 2A — Standalone Single-Core (-j 1) Env A (LCG_109) C++17 Build Script
# Compiles:
#   1. build_s233/test_s233_m8_core          (strict -std=c++17 pure Eigen3 FP64, ZERO ROOT!)
#   2. build_s233/s233_m8_gsf_spa_engine     (Env A LCG_109 + Eigen3 + ROOT ABI-matched std + zlib)
#
# Strict invariants:
#   - Does NOT modify CMakeLists.txt or any frozen Stage 231/232 file or build directory.
#   - Strictly single-core (-j 1, all BLAS/OMP/Numba/ROOT threads pinned to 1).
#   - Strict IEEE-754 FP64 flags (-O3 -fno-fast-math -ffp-contract=off -march=x86-64-v3 -mno-fma)
#     placed AFTER root-config flags (disabling Eigen __FMA__ contraction as well).
#   - Clean Env A isolation: scrubs inherited Env B (LCG_109_cuda) / Env C (Athena/Calypso) vars.
#   - Explicit DT_RPATH (--disable-new-dtags) so binaries run cleanly even when invoked via
#     subprocess from Env B (LCG_109_cuda / GCC 13) without GLIBCXX_3.4.32 mismatch!
#   - Post-build fail-closed readelf -d / env -i ldd checks + atomic *.tmp -> final mv.

set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMBA_NUM_THREADS=1
export ROOT_MAX_THREADS=1
export CCACHE_DISABLE=1

SCRIPT_DIR="$(cd -P "$(dirname "$(realpath "${BASH_SOURCE[0]}")")" && pwd)"
REPO_ROOT="$(cd -P "${SCRIPT_DIR}/../.." && pwd)"
FW_DIR="${REPO_ROOT}/AnalysisZipFramework"
BUILD_DIR="${REPO_ROOT}/build_s233"
LCG_VIEW_DIR="/cvmfs/sft.cern.ch/lcg/views/LCG_109/x86_64-el9-gcc15-opt"

if [[ "${BUILD_DIR}" != "${REPO_ROOT}/build_s233" ]]; then
    echo "[build_s233_cpp][ERROR] Unexpected BUILD_DIR: ${BUILD_DIR}" >&2
    exit 1
fi

echo "[build_s233_cpp] Scrubbing inherited Env B (LCG_109_cuda) / Env C (Athena/Calypso) variables..."
unset COMPILER COMPILER_PATH CC CXX FC LCG_RELEASE_BASE LCG_VERSION \
      AtlasSetup Athena_DIR Athena_SET_UP AthenaExternals_DIR ATLAS_LOCAL_ROOT_BASE \
      AtlasVersion AtlasProject CMTCONFIG Calypso_DIR WorkDir_DIR S232WorkDir_DIR S233WorkDir_DIR \
      JOBOPTSEARCHPATH DATAPATH CALIBPATH XMLPATH OV_T3 OV_S16 S233_ACTS_IFT_ZSHIFT_MM \
      CUDA_HOME CUDA_PATH CUDA_ROOT CUDAHOSTCXX CONDA_PREFIX CONDA_DEFAULT_ENV VIRTUAL_ENV \
      PYTHONHOME CPLUS_INCLUDE_PATH C_INCLUDE_PATH CPATH LIBRARY_PATH ROOT_INCLUDE_PATH \
      PYTHONPATH CMAKE_PREFIX_PATH LD_LIBRARY_PATH LD_PRELOAD LD_RUN_PATH ROOTSYS \
      CFLAGS CXXFLAGS CPPFLAGS LDFLAGS GCC_EXEC_PREFIX PKG_CONFIG_PATH ACLOCAL_PATH MANPATH || true
for _v in $(compgen -v Calypso_ 2>/dev/null || true) $(compgen -v FASER_ACTS_ 2>/dev/null || true); do
    unset "${_v}" || true
done
export PATH="/usr/local/bin:/usr/bin:/bin"

echo "[build_s233_cpp] Setting up clean Env A (LCG_109)..."
if [[ ! -f "${LCG_VIEW_DIR}/setup.sh" ]]; then
    echo "[build_s233_cpp][ERROR] LCG_109 setup script not found: ${LCG_VIEW_DIR}/setup.sh" >&2
    exit 1
fi
set +euo pipefail
# shellcheck disable=SC1091
source "${LCG_VIEW_DIR}/setup.sh"
_setup_rc=$?
set -euo pipefail
if [[ "${_setup_rc}" -ne 0 ]]; then
    echo "[build_s233_cpp][ERROR] Failed to source LCG_109 setup.sh (rc=${_setup_rc})" >&2
    exit 1
fi

# Fail-closed case-insensitive post-source contamination guard across all compiler/linker/loader vars
for _var in PATH LD_LIBRARY_PATH PYTHONPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH CPATH \
            LIBRARY_PATH ROOT_INCLUDE_PATH CMAKE_PREFIX_PATH ROOTSYS CXX LD_PRELOAD LD_RUN_PATH; do
    _val="${!_var:-}"
    _low="${_val,,}"
    if [[ "${_low}" == *"lcg_109_cuda"* || "${_low}" == *"athena"* || "${_low}" == *"calypso"* || \
          "${_low}" == *"ov_t3"* || "${_low}" == *"ov_s16"* || "${_low}" == *"exp_stage16"* || \
          "${_low}" == *"cuda"* || "${_low}" == *"gcc/13"* ]]; then
        echo "[build_s233_cpp][ERROR] Env contamination detected in ${_var}: ${_val}" >&2
        exit 1
    fi
done

CXX_BIN="$(command -v "${CXX:-g++}")"
ROOT_CFG_BIN="$(command -v root-config)"
if [[ "${CXX_BIN}" != /cvmfs/sft.cern.ch/lcg/releases/gcc/15* ]]; then
    echo "[build_s233_cpp][ERROR] Expected LCG_109 GCC 15 compiler, got: ${CXX_BIN}" >&2
    exit 1
fi
if [[ "${ROOT_CFG_BIN}" != "${LCG_VIEW_DIR}/bin/root-config" ]]; then
    echo "[build_s233_cpp][ERROR] Expected LCG_109 root-config, got: ${ROOT_CFG_BIN}" >&2
    exit 1
fi

EIGEN_INC="${LCG_VIEW_DIR}/include/eigen3"
for _req in \
    "${EIGEN_INC}/Eigen/Dense" \
    "/usr/include/zlib.h" \
    "${FW_DIR}/include/S231NoRedQBlindingGuard.h" \
    "${FW_DIR}/include/S232BlindingAndIdGuard.h" \
    "${FW_DIR}/include/S232PbDafCore.h" \
    "${FW_DIR}/include/S233BlindingAndIdGuard.h" \
    "${FW_DIR}/include/S233M8GsfSpaCore.h" \
    "${FW_DIR}/source/test_s233_m8_core.cxx" \
    "${FW_DIR}/source/s233_m8_gsf_spa_engine.cxx"; do
    if [[ ! -f "${_req}" ]]; then
        echo "[build_s233_cpp][ERROR] Required header/source missing: ${_req}" >&2
        exit 1
    fi
done

GCC_LIBSTDCPP="$(realpath "$("${CXX_BIN}" -print-file-name=libstdc++.so.6)")"
GCC_LIBDIR="$(dirname "${GCC_LIBSTDCPP}")"
ROOT_LIBDIR="$("${ROOT_CFG_BIN}" --libdir)"
if [[ ! -f "${GCC_LIBDIR}/libstdc++.so.6" || ! -d "${ROOT_LIBDIR}" ]]; then
    echo "[build_s233_cpp][ERROR] Failed to resolve GCC_LIBDIR=${GCC_LIBDIR} or ROOT_LIBDIR=${ROOT_LIBDIR}" >&2
    exit 1
fi

mkdir -p "${BUILD_DIR}"
# Remove stale targets before rebuild so a partial failure never leaves mixed binaries
rm -f "${BUILD_DIR}/test_s233_m8_core" \
      "${BUILD_DIR}/s233_m8_gsf_spa_engine" \
      "${BUILD_DIR}/test_s233_m8_core.tmp" \
      "${BUILD_DIR}/s233_m8_gsf_spa_engine.tmp"

# Strict IEEE-754 FP64 flags: -mno-fma prevents Eigen __FMA__ intrinsics bypassing -ffp-contract=off!
STRICT_FP_FLAGS=(
    -O3
    -DNDEBUG
    -fno-fast-math
    -ffp-contract=off
    -march=x86-64-v3
    -mno-fma
    -Wall
    -Wextra
    -DS233_BUILD_STANDALONE
    "-I${FW_DIR}/include"
    "-isystem" "${EIGEN_INC}"
)

TEST_TMP="${BUILD_DIR}/test_s233_m8_core.tmp"
ENGINE_TMP="${BUILD_DIR}/s233_m8_gsf_spa_engine.tmp"
cleanup_tmp() {
    rm -f "${TEST_TMP:-}" "${ENGINE_TMP:-}"
}
trap cleanup_tmp EXIT

echo "[build_s233_cpp] Step 1/2: Compiling test_s233_m8_core (strict -std=c++17 pure Eigen3, 0 ROOT headers/libs)"
env -u CPLUS_INCLUDE_PATH -u C_INCLUDE_PATH -u ROOT_INCLUDE_PATH -u ROOTSYS \
    "${CXX_BIN}" -std=c++17 "${STRICT_FP_FLAGS[@]}" \
    "${FW_DIR}/source/test_s233_m8_core.cxx" \
    "-Wl,--disable-new-dtags,-rpath,${GCC_LIBDIR}" \
    -o "${TEST_TMP}"

ROOT_CFLAGS_STR="$("${ROOT_CFG_BIN}" --cflags)"
ROOT_LIBS_STR="$("${ROOT_CFG_BIN}" --libs)"
read -r -a ROOT_CFLAGS_ARR <<< "${ROOT_CFLAGS_STR}"
read -r -a ROOT_LIBS_ARR <<< "${ROOT_LIBS_STR}"

echo "[build_s233_cpp] Step 2/2: Compiling s233_m8_gsf_spa_engine (Env A Eigen3 + ROOT ABI-matched std + zlib)"
# STRICT_FP_FLAGS placed AFTER ROOT_CFLAGS_ARR so strict IEEE-754 FP64 flags cannot be overridden!
# DT_RPATH (--disable-new-dtags) placed BEFORE ROOT_LIBS_ARR, and direct DT_NEEDED added for
# DT_RUNPATH-shielded LCG_109 ROOT deps (libtbb, libvdt, libsqlite3) so glibc 2.34 pre-binds
# them from executable DT_RPATH under both env -i and Env B (LCG_109_cuda / GCC 13)!
"${CXX_BIN}" "${ROOT_CFLAGS_ARR[@]}" "${STRICT_FP_FLAGS[@]}" \
    "${FW_DIR}/source/s233_m8_gsf_spa_engine.cxx" \
    "-Wl,--disable-new-dtags,-rpath,${GCC_LIBDIR}:${ROOT_LIBDIR}:${LCG_VIEW_DIR}/lib64:${LCG_VIEW_DIR}/lib" \
    -Wl,--push-state,--no-as-needed \
    "-L${LCG_VIEW_DIR}/lib64" -ltbb \
    "-L${LCG_VIEW_DIR}/lib" -lvdt -lsqlite3 \
    -Wl,--pop-state \
    "${ROOT_LIBS_ARR[@]}" -lz \
    -o "${ENGINE_TMP}"

# Fail-closed post-build ELF / zero-ROOT / DT_RPATH runtime verification under clean env -i
for _bin in "${TEST_TMP}" "${ENGINE_TMP}"; do
    if [[ ! -x "${_bin}" || ! -s "${_bin}" ]]; then
        echo "[build_s233_cpp][ERROR] Compiled binary missing or empty: ${_bin}" >&2
        exit 1
    fi
done

TEST_READELF="$(readelf -d "${TEST_TMP}")"
TEST_LDD="$(env -i /usr/bin/ldd "${TEST_TMP}" 2>&1)"
if grep -qE "ROOT|libCore|libRIO|libTree|libHist|libMathCore|libImt" <<< "${TEST_READELF}"; then
    echo "[build_s233_cpp][ERROR] test_s233_m8_core unexpectedly links ROOT!" >&2
    echo "${TEST_READELF}" >&2
    exit 1
fi
if ! grep -qF "(RPATH)" <<< "${TEST_READELF}" || grep -qF "(RUNPATH)" <<< "${TEST_READELF}"; then
    echo "[build_s233_cpp][ERROR] test_s233_m8_core must carry DT_RPATH and NO DT_RUNPATH!" >&2
    echo "${TEST_READELF}" >&2
    exit 1
fi
if grep -qF "not found" <<< "${TEST_LDD}"; then
    echo "[build_s233_cpp][ERROR] Unresolved shared library or symbol version in test_s233_m8_core under env -i!" >&2
    echo "${TEST_LDD}" >&2
    exit 1
fi
for _reqlib in \
    "libstdc++.so.6 => ${GCC_LIBDIR}/libstdc++.so.6" \
    "libgcc_s.so.1 => ${GCC_LIBDIR}/libgcc_s.so.1"; do
    if ! grep -qF "${_reqlib}" <<< "${TEST_LDD}"; then
        echo "[build_s233_cpp][ERROR] test_s233_m8_core missing expected runtime binding: ${_reqlib}!" >&2
        echo "${TEST_LDD}" >&2
        exit 1
    fi
done

ENGINE_READELF="$(readelf -d "${ENGINE_TMP}")"
ENGINE_LDD="$(env -i /usr/bin/ldd "${ENGINE_TMP}" 2>&1)"
if ! grep -qF "(RPATH)" <<< "${ENGINE_READELF}" || grep -qF "(RUNPATH)" <<< "${ENGINE_READELF}"; then
    echo "[build_s233_cpp][ERROR] s233_m8_gsf_spa_engine must carry DT_RPATH and NO DT_RUNPATH!" >&2
    echo "${ENGINE_READELF}" >&2
    exit 1
fi
if grep -qF "not found" <<< "${ENGINE_LDD}"; then
    echo "[build_s233_cpp][ERROR] Unresolved shared library or symbol version in s233_m8_gsf_spa_engine under env -i!" >&2
    echo "${ENGINE_LDD}" >&2
    exit 1
fi
for _reqlib in \
    "libCore.so" \
    "libTree.so" \
    "libRIO.so" \
    "libz.so.1" \
    "libstdc++.so.6 => ${GCC_LIBDIR}/libstdc++.so.6" \
    "libgcc_s.so.1 => ${GCC_LIBDIR}/libgcc_s.so.1" \
    "libtbb.so.12 => ${LCG_VIEW_DIR}/lib64/libtbb.so.12" \
    "libvdt.so => ${LCG_VIEW_DIR}/lib/libvdt.so"; do
    if ! grep -qF "${_reqlib}" <<< "${ENGINE_LDD}"; then
        echo "[build_s233_cpp][ERROR] s233_m8_gsf_spa_engine missing expected runtime binding: ${_reqlib}!" >&2
        echo "${ENGINE_LDD}" >&2
        exit 1
    fi
done

mv -f "${TEST_TMP}" "${BUILD_DIR}/test_s233_m8_core"
mv -f "${ENGINE_TMP}" "${BUILD_DIR}/s233_m8_gsf_spa_engine"

echo "[build_s233_cpp] SUCCESS: built & verified Stage 233 Module 2A binaries in ${BUILD_DIR}/"
ls -lh "${BUILD_DIR}/test_s233_m8_core" "${BUILD_DIR}/s233_m8_gsf_spa_engine"
