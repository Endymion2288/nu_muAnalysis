#!/usr/bin/env bash
# Stage 232 — Single-Core (-j 1) Clean Env C Build Script for OV_S232 (`S232RichIftDump`)
#
# Builds ONLY the tiny single-package Athena overlay `AnalysisZipFramework/s232_athena_pkg`
# on top of Athena,24.0.41 + OV_T3 (`feat_georotation_tracking_mr`) + OV_S16 (`exp_stage16_kf_merge_fix`)
# and installs into `build_s232_athena/run` (< 45 s, < 400 KiB .so, ZERO Calypso rebuild!).
#
# Strict invariants:
#   - Strictly single-core (`make -j 1`, all 6 BLAS/OMP/Numba thread env vars pinned to 1).
#   - Clean Env C isolation: scrubs LCG_109/LCG_109_cuda from PATH, compiler/include/lib vars
#     and resets Athena/ROOT/Python env BEFORE sourcing Athena,24.0.41.
#   - Fresh build/install dirs every invocation (prevents stale CMakeCache.txt / .components).
#   - Distinct project name `S232WorkDir` so setup.sh / .components / .confdb2 never collide with OV_S16.

set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export CCACHE_DISABLE=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PKG_SRC_DIR="${REPO_ROOT}/AnalysisZipFramework/s232_athena_pkg"
BUILD_ROOT="${REPO_ROOT}/build_s232_athena"
STAGE_SRC_DIR="${BUILD_ROOT}/stage_src"
BUILD_DIR="${BUILD_ROOT}/build"
INSTALL_DIR="${BUILD_ROOT}/run"

ASETUP_FASER="/eos/home-x/xcheng/FASER/calypso/asetup.faser"
OV_T3="/eos/home-x/xcheng/FASER/geoRotation_test_results/sazhang_combined_mr/builds/feat_georotation_tracking_mr/run"
OV_S16="/eos/home-x/xcheng/FASER/geoRotation_test_results/stage16_matrix/builds/exp_stage16_kf_merge_fix/run"
OV_S16_GEOM_SRC="/eos/home-x/xcheng/FASER/geoRotation_test_results/stage16_matrix/builds/exp_stage16_kf_merge_fix/src/Tracking/Acts/FaserActsGeometry"
OV_S16_KF_SRC="/eos/home-x/xcheng/FASER/geoRotation_test_results/stage16_matrix/builds/exp_stage16_kf_merge_fix/src/Tracking/Acts/FaserActsKalmanFilter"
IFT_ZSHIFT_PATCH="${PKG_SRC_DIR}/s232_acts_ift_zshift.patch"
KF_ZSHIFT_PATCH="${PKG_SRC_DIR}/s232_acts_kf_zshift.patch"

for req in \
    "${PKG_SRC_DIR}/CMakeLists.txt" \
    "${IFT_ZSHIFT_PATCH}" \
    "${KF_ZSHIFT_PATCH}" \
    "${OV_S16_GEOM_SRC}/CMakeLists.txt" \
    "${OV_S16_GEOM_SRC}/src/FaserActsLayerBuilder.cxx" \
    "${OV_S16_GEOM_SRC}/src/CuboidVolumeBuilder.cxx" \
    "${OV_S16_KF_SRC}/CMakeLists.txt" \
    "${OV_S16_KF_SRC}/src/CircleFitTrackSeedHelpers.h" \
    "${OV_S16_KF_SRC}/src/CircleFitTrackSeedTool.cxx" \
    "${OV_S16_KF_SRC}/src/KalmanFitterTool.cxx" \
    "${ASETUP_FASER}" \
    "${OV_T3}/cmake/CalypsoConfig.cmake" \
    "${OV_T3}/setup.sh" \
    "${OV_S16}/setup.sh"; do
    if [[ ! -f "${req}" ]]; then
        echo "[build_s232_athena] ERROR: Missing required file: ${req}" >&2
        exit 1
    fi
done

echo "[build_s232_athena] Scrubbing environment for pristine Env C (Athena,24.0.41 + OV_T3 + OV_S16)..."
# Scrub any LCG_109 / LCG_109_cuda / conda entries from PATH (with noglob!) so LCG GCC-15 cannot shadow Athena
_scrub_path() {
    (
        set -f
        local in_p="$1"
        local out_p=""
        local IFS=':'
        local part
        for part in ${in_p}; do
            [[ -z "${part}" ]] && continue
            case "${part}" in
                *LCG_109*|*lcg/views*|*lcg/releases*|*conda*) continue ;;
            esac
            out_p="${out_p:+${out_p}:}${part}"
        done
        printf '%s' "${out_p}"
    )
}
export PATH="$(_scrub_path "${PATH:-/usr/local/bin:/usr/bin:/bin}")"

unset LD_LIBRARY_PATH PYTHONPATH PYTHONHOME CMAKE_PREFIX_PATH ATLAS_LOCAL_ROOT_BASE AtlasSetup \
      WorkDir_DIR Calypso_DIR Athena_DIR AthenaExternals_DIR S232WorkDir_DIR CALIBPATH DATAPATH \
      Athena_SET_UP Athena_EXTONLY_SET_UP Athena_RELONLY_SET_UP \
      AthenaExternals_SET_UP AthenaExternals_EXTONLY_SET_UP AthenaExternals_RELONLY_SET_UP \
      Calypso_SET_UP Calypso_EXTONLY_SET_UP Calypso_RELONLY_SET_UP \
      WorkDir_SET_UP WorkDir_EXTONLY_SET_UP WorkDir_RELONLY_SET_UP \
      S232WorkDir_SET_UP S232WorkDir_EXTONLY_SET_UP S232WorkDir_RELONLY_SET_UP \
      ASETUP_PPID ASETUP_ENVFILE ASETUP_SYSBIN AtlasVersion AtlasProject CMTCONFIG \
      FASER_ACTS_MATERIAL_MAP FASER_ACTS_UNROTATED_MATERIAL_MAP JOBOPTSEARCHPATH \
      ROOT_INCLUDE_PATH XMLPATH ROOTSYS COMPILER COMPILER_PATH CUDAHOSTCXX \
      CC CXX FC C_INCLUDE_PATH CPLUS_INCLUDE_PATH CPATH LIBRARY_PATH \
      PKG_CONFIG_PATH QT_PLUGIN_PATH LCG_RELEASE_BASE LCG_VERSION LCG_VIEW_DIR \
      G4LEDATA G4LEVELGAMMADATA G4NEUTRONHPDATA G4PIIDATA G4PARTICLEXSDATA \
      G4RADIOACTIVEDATA G4REALSURFACEDATA G4SAIDXSDATA G4ABLADATA \
      G4INCLDATA G4ENSDFSTATEDATA || true
for _tdaq_v in $(compgen -v TDAQ_ || true); do
    unset "${_tdaq_v}" || true
done

# Clean build & install dirs strictly inside ${REPO_ROOT}/build_s232_athena (no stale CMakeCache or .components!)
if [[ "${BUILD_ROOT}" != "${REPO_ROOT}/build_s232_athena" ]]; then
    echo "[build_s232_athena] ERROR: Unsafe BUILD_ROOT=${BUILD_ROOT}" >&2
    exit 2
fi
rm -rf "${STAGE_SRC_DIR}" "${BUILD_DIR}" "${INSTALL_DIR}"
mkdir -p "${STAGE_SRC_DIR}" "${BUILD_DIR}" "${INSTALL_DIR}"

# Stage S232RichIftDump + patched OV_S16 FaserActsGeometryLib & FaserActsKalmanFilter (opt-in S232_ACTS_IFT_ZSHIFT_MM)
cp -p "${PKG_SRC_DIR}/CMakeLists.txt" "${STAGE_SRC_DIR}/CMakeLists.txt"
cp -r "${PKG_SRC_DIR}/S232RichIftDump" "${STAGE_SRC_DIR}/S232RichIftDump"
cp -r "${OV_S16_GEOM_SRC}" "${STAGE_SRC_DIR}/FaserActsGeometry"
cp -r "${OV_S16_KF_SRC}" "${STAGE_SRC_DIR}/FaserActsKalmanFilter"
patch -d "${STAGE_SRC_DIR}/FaserActsGeometry" -p1 --forward --batch < "${IFT_ZSHIFT_PATCH}"
patch -d "${STAGE_SRC_DIR}/FaserActsKalmanFilter" -p1 --forward --batch < "${KF_ZSHIFT_PATCH}"

ENV_STAGE_DIR="$(mktemp -d "/tmp/s232_athena_env_${USER:-$(id -un)}.XXXXXX")"
trap 'rm -rf "${ENV_STAGE_DIR}"' EXIT

ENV_RC=0
set +eu
export ATLAS_LOCAL_ROOT_BASE=/cvmfs/atlas.cern.ch/repo/ATLASLocalRootBase
cd "${ENV_STAGE_DIR}" || ENV_RC=$?
if [[ ${ENV_RC} -eq 0 ]]; then
    # shellcheck disable=SC1091
    source "${ATLAS_LOCAL_ROOT_BASE}/user/atlasLocalSetup.sh" --quiet || ENV_RC=$?
fi
if [[ ${ENV_RC} -eq 0 && -z "${AtlasSetup:-}" ]]; then
    echo "[build_s232_athena] ERROR: AtlasSetup unset after atlasLocalSetup.sh!" >&2
    ENV_RC=11
fi
if [[ ${ENV_RC} -eq 0 ]]; then
    # shellcheck disable=SC1091
    source "${AtlasSetup}/scripts/asetup.sh" --input="${ASETUP_FASER}" Athena,24.0.41 || ENV_RC=$?
fi
if [[ ${ENV_RC} -eq 0 ]]; then
    # shellcheck disable=SC1091
    source "${OV_T3}/setup.sh" || ENV_RC=$?
fi
if [[ ${ENV_RC} -eq 0 ]]; then
    unset WorkDir_SET_UP WorkDir_EXTONLY_SET_UP WorkDir_RELONLY_SET_UP || true
    # shellcheck disable=SC1091
    source "${OV_S16}/setup.sh" || ENV_RC=$?
fi
set -eu
if [[ ${ENV_RC} -ne 0 ]]; then
    echo "[build_s232_athena] ERROR: Env C setup failed with rc=${ENV_RC}" >&2
    exit "${ENV_RC}"
fi

# Re-enforce strict 1-core thread/build pins after asetup/setup.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
export CMAKE_BUILD_PARALLEL_LEVEL=1 ROOT_MAX_THREADS=1
unset MAKEFLAGS || true

# Verify ZERO LCG_109 / lcg/views / gcc/15.* contamination across all build & runtime env vars
for vname in PATH LD_LIBRARY_PATH PYTHONPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH CPATH \
             LIBRARY_PATH CMAKE_PREFIX_PATH ROOT_INCLUDE_PATH CC CXX FC \
             G4PARTICLEXSDATA QT_PLUGIN_PATH PKG_CONFIG_PATH; do
    vval="${!vname:-}"
    case "${vval}" in
        *LCG_109*|*lcg/views*|*gcc/15.*)
            echo "[build_s232_athena] ERROR: Foreign LCG/GCC contamination in ${vname}: ${vval}" >&2
            exit 2
            ;;
    esac
done
CMAKE_BIN="$(command -v cmake || true)"
if [[ -z "${CMAKE_BIN}" || "${CMAKE_BIN}" == *"LCG_109"* || "${CMAKE_BIN}" == *"lcg/views"* ]]; then
    echo "[build_s232_athena] ERROR: Invalid cmake binary in Env C: ${CMAKE_BIN:-<not found>}" >&2
    exit 2
fi
echo "[build_s232_athena] Using Env C cmake: ${CMAKE_BIN}"

echo "[build_s232_athena] Configuring S232WorkDir in ${BUILD_DIR} -> ${INSTALL_DIR}..."
cd "${BUILD_DIR}"
"${CMAKE_BIN}" \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DCalypso_DIR="${OV_T3}/cmake" \
    -DCMAKE_PREFIX_PATH="${OV_S16};${OV_T3}" \
    -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}" \
    "${STAGE_SRC_DIR}"

# Fail-closed check: verify zero unsanitized OV_T3 /eos/ relative AthenaExternals or /tmp/sazhang
# paths leaked into S232RichIftDump or FaserActsGeometry build files (official CVMFS
# Athena/24.0.41/InstallArea/.../../../../../AthenaExternals/ tokens are valid and explicitly allowed).
for req_sub in S232RichIftDump FaserActsGeometry FaserActsKalmanFilter; do
    if [[ ! -d "${BUILD_DIR}/${req_sub}" ]]; then
        echo "[build_s232_athena] ERROR: Expected CMake build dir missing: ${BUILD_DIR}/${req_sub}" >&2
        exit 4
    fi
done
BAD_PATHS="$(
    grep -rn -oE '[^[:space:]";:=<>]*(/\.\./\.\./\.\./\.\./AthenaExternals/[^[:space:]";:=<>]*|/tmp/sazhang_mr_bld_full[^[:space:]";:=<>]*)' \
        "${BUILD_DIR}/S232RichIftDump" "${BUILD_DIR}/FaserActsGeometry" "${BUILD_DIR}/FaserActsKalmanFilter" 2>/dev/null \
    | grep -Ev ':/cvmfs/atlas\.cern\.ch/repo/sw/software/24\.0/Athena/24\.0\.41/InstallArea/x86_64-el9-gcc13-opt/+\.\./\.\./\.\./\.\./AthenaExternals/' \
    || true
)"
if [[ -n "${BAD_PATHS}" ]]; then
    echo "[build_s232_athena] ERROR: Broken OV_T3/tmp path leaked into generated build files:" >&2
    printf '%s\n' "${BAD_PATHS}" >&2
    exit 4
fi

echo "[build_s232_athena] Building and installing strictly single-core (make -j 1)..."
make -j 1
make -j 1 install

# Verify ALL required installed artifacts AND S232RichIftDumpAlg + S232_ACTS_IFT_ZSHIFT_MM registration
for out_f in \
    "${INSTALL_DIR}/setup.sh" \
    "${INSTALL_DIR}/env_setup.sh" \
    "${INSTALL_DIR}/lib/libS232RichIftDump.so" \
    "${INSTALL_DIR}/lib/libFaserActsGeometryLib.so" \
    "${INSTALL_DIR}/lib/libFaserActsKalmanFilter.so" \
    "${INSTALL_DIR}/lib/S232WorkDir.components" \
    "${INSTALL_DIR}/lib/S232WorkDir.confdb2"; do
    if [[ ! -s "${out_f}" ]]; then
        echo "[build_s232_athena] ERROR: Expected installed artifact missing or empty: ${out_f}" >&2
        exit 3
    fi
done
if [[ -e "${INSTALL_DIR}/lib/libFaserActsGeometry.so" ]]; then
    echo "[build_s232_athena] ERROR: Unexpected duplicate libFaserActsGeometry.so installed in OV_S232!" >&2
    exit 3
fi
if [[ -e "${INSTALL_DIR}/python/FaserActsGeometry" ]]; then
    echo "[build_s232_athena] ERROR: Unexpected partial python/FaserActsGeometry dir in OV_S232!" >&2
    exit 3
fi
for py_mod in \
    "${INSTALL_DIR}/python/FaserActsKalmanFilter/CKF2Config.py" \
    "${INSTALL_DIR}/python/FaserActsKalmanFilter/FaserActsConfigFlags.py"; do
    if [[ ! -s "${py_mod}" || -L "${py_mod}" ]]; then
        echo "[build_s232_athena] ERROR: Missing or symlinked FaserActsKalmanFilter python module: ${py_mod}" >&2
        exit 3
    fi
done
if ! grep -Fq "CKF2" "${INSTALL_DIR}/lib/S232WorkDir.components"; then
    echo "[build_s232_athena] ERROR: CKF2 missing from S232WorkDir.components!" >&2
    exit 3
fi
for chk_so in "${INSTALL_DIR}/lib/libFaserActsGeometryLib.so" "${INSTALL_DIR}/lib/libFaserActsKalmanFilter.so"; do
    if ! grep -Fq "S232_ACTS_IFT_ZSHIFT_MM" "${chk_so}"; then
        echo "[build_s232_athena] ERROR: S232_ACTS_IFT_ZSHIFT_MM symbol missing from ${chk_so}!" >&2
        exit 3
    fi
done

if ! grep -Fq "S232RichIftDumpAlg" "${INSTALL_DIR}/lib/S232WorkDir.components"; then
    echo "[build_s232_athena] ERROR: S232RichIftDumpAlg missing from S232WorkDir.components!" >&2
    exit 5
fi
if grep -rn "/dev/shm/\|/tmp/sazhang_mr_bld_full\|LCG_109" "${INSTALL_DIR}/cmake" "${INSTALL_DIR}/setup.sh" "${INSTALL_DIR}/env_setup.sh" 2>/dev/null; then
    echo "[build_s232_athena] ERROR: Stale proxy/tmp/LCG_109 path leaked into installed ${INSTALL_DIR}!" >&2
    exit 6
fi

echo "[build_s232_athena] SUCCESS: OV_S232 installed in ${INSTALL_DIR}"
ls -lh "${INSTALL_DIR}/setup.sh" \
       "${INSTALL_DIR}/env_setup.sh" \
       "${INSTALL_DIR}/lib/libS232RichIftDump.so" \
       "${INSTALL_DIR}/lib/S232WorkDir.components" \
       "${INSTALL_DIR}/lib/S232WorkDir.confdb2"
