#!/usr/bin/env bash
# Stage 232 Module 2A — Standalone Single-Core (-j 1) Env A (LCG_109) C++17 Build Script
# Compiles:
#   1. build_s232/test_s232_daf_core        (pure C++17 Eigen3 FP64, ZERO ROOT dependency!)
#   2. build_s232/s232_7d_pb_daf_engine     (Env A LCG_109 + Eigen3 + ROOT + zlib DEFLATE)
#
# Strict invariants:
#   - Does NOT modify CMakeLists.txt or any Stage 231 build directory.
#   - Strictly single-core (-j 1, all BLAS/OMP/Numba/ROOT threads pinned to 1).
#   - Strict IEEE-754 FP64 flags (-O3 -fno-fast-math -ffp-contract=off).
#   - Clean Env A isolation: scrubs inherited LCG_109_cuda / Athena env vars before sourcing.

set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMBA_NUM_THREADS=1
export ROOT_MAX_THREADS=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
FW_DIR="${REPO_ROOT}/AnalysisZipFramework"
BUILD_DIR="${REPO_ROOT}/build_s232"
LCG_VIEW_DIR="/cvmfs/sft.cern.ch/lcg/views/LCG_109/x86_64-el9-gcc15-opt"

echo "[build_s232_cpp] Scrubbing inherited Env B (LCG_109_cuda) / Env C (Athena) variables..."
unset COMPILER COMPILER_PATH CC CXX FC LCG_RELEASE_BASE AtlasSetup Athena_DIR \
      CPLUS_INCLUDE_PATH C_INCLUDE_PATH CPATH LIBRARY_PATH ROOT_INCLUDE_PATH \
      PYTHONPATH CMAKE_PREFIX_PATH LD_LIBRARY_PATH ROOTSYS || true
export PATH="/usr/local/bin:/usr/bin:/bin"

echo "[build_s232_cpp] Setting up clean Env A (LCG_109)..."
if [[ ! -f "${LCG_VIEW_DIR}/setup.sh" ]]; then
    echo "[build_s232_cpp][ERROR] LCG_109 setup script not found: ${LCG_VIEW_DIR}/setup.sh" >&2
    exit 1
fi
set +euo pipefail
# shellcheck disable=SC1091
source "${LCG_VIEW_DIR}/setup.sh"
_setup_rc=$?
set -euo pipefail
if [[ "${_setup_rc}" -ne 0 ]]; then
    echo "[build_s232_cpp][ERROR] Failed to source LCG_109 setup.sh (rc=${_setup_rc})" >&2
    exit 1
fi

# Fail-closed post-source contamination guard (Env A MUST NOT inherit LCG_109_cuda or Athena!)
for _var in PATH LD_LIBRARY_PATH PYTHONPATH CPLUS_INCLUDE_PATH ROOT_INCLUDE_PATH; do
    _val="${!_var:-}"
    if [[ "${_val}" == *"LCG_109_cuda"* || "${_val}" == *"Athena"* || "${_val}" == *"calypso"* ]]; then
        echo "[build_s232_cpp][ERROR] Env contamination detected in ${_var}: ${_val}" >&2
        exit 1
    fi
done

mkdir -p "${BUILD_DIR}"

CXX_BIN="${CXX:-g++}"
EIGEN_INC="${LCG_VIEW_DIR}/include/eigen3"
if [[ ! -f "${EIGEN_INC}/Eigen/Dense" ]]; then
    echo "[build_s232_cpp][ERROR] Eigen3 header not found at ${EIGEN_INC}/Eigen/Dense" >&2
    exit 1
fi

# Strict IEEE-754 FP64 flags (ZERO -ffast-math, FP contraction disabled!)
COMMON_FLAGS=(
    -O3
    -DNDEBUG
    -fno-fast-math
    -ffp-contract=off
    -march=x86-64-v3
    -Wall
    -Wextra
    -DS232_BUILD_STANDALONE
    "-I${FW_DIR}/include"
    "-isystem" "${EIGEN_INC}"
)

echo "[build_s232_cpp] Step 1/2: Compiling test_s232_daf_core (pure C++17 Eigen3, 0 ROOT)"
"${CXX_BIN}" -std=c++17 "${COMMON_FLAGS[@]}" \
    "${FW_DIR}/source/test_s232_daf_core.cxx" \
    -o "${BUILD_DIR}/test_s232_daf_core"

ROOT_CFLAGS="$(root-config --cflags)"
ROOT_LIBS="$(root-config --libs)"

echo "[build_s232_cpp] Step 2/2: Compiling s232_7d_pb_daf_engine (Env A Eigen3 + ROOT + zlib)"
# shellcheck disable=SC2086
"${CXX_BIN}" "${COMMON_FLAGS[@]}" ${ROOT_CFLAGS} \
    "-isystem" "${LCG_VIEW_DIR}/include" \
    "${FW_DIR}/source/s232_7d_pb_daf_engine.cxx" \
    ${ROOT_LIBS} -lz \
    -o "${BUILD_DIR}/s232_7d_pb_daf_engine"

for _bin in "${BUILD_DIR}/test_s232_daf_core" "${BUILD_DIR}/s232_7d_pb_daf_engine"; do
    if [[ ! -x "${_bin}" || ! -s "${_bin}" ]]; then
        echo "[build_s232_cpp][ERROR] Expected compiled binary missing or empty: ${_bin}" >&2
        exit 1
    fi
done

echo "[build_s232_cpp] SUCCESS: built Stage 232 Module 2A binaries in ${BUILD_DIR}/"
ls -lh "${BUILD_DIR}/test_s232_daf_core" "${BUILD_DIR}/s232_7d_pb_daf_engine"
