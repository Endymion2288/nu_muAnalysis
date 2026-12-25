#!/usr/bin/env bash
# Stage 234 — Single-Core (-j 1) Clean Env C Build Script for S234WorkDir on Stock Calypso 92edaf0d
#
# Builds ONLY 2 lightweight targets on top of Athena,24.0.41 + stock round2_validation_92edaf0d/install:
#   1. TrkAlgorithms C++ MODULE plugin (porting Stage 16b MergeTracksHelpers.h BUG-M2..M5 fixes;
#      uses atlas_add_library(... MODULE) + atlas_generate_componentslist() -> ZERO python/TrkAlgorithms!)
#   2. S234GeoModelStudy (Schema 23401 native C++ extractor against stock 92edaf0d Option A)
#
# ZERO FaserActsGeometryLib patch/rebuild! ZERO FaserActsKalmanFilter patch/rebuild!
# Runs post-install runtime PYTHONPATH shadowing smoke check verifying all Calypso Python modules
# resolve strictly under round2_validation_92edaf0d/install/python/.

set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMBA_NUM_THREADS=1
export ROOT_MAX_THREADS=1
export FLAKE8_ATLAS_JOBS=1
export PYTHONDONTWRITEBYTECODE=1
export CCACHE_DISABLE=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PKG_SRC_DIR="${REPO_ROOT}/AnalysisZipFramework/s234_athena_pkg"
BUILD_ROOT="${REPO_ROOT}/build_s234_athena"
STAGE_SRC_DIR="${BUILD_ROOT}/stage_src"
BUILD_DIR="${BUILD_ROOT}/build"
INSTALL_DIR="${BUILD_ROOT}/run"

ASETUP_FASER="/eos/home-x/xcheng/FASER/calypso/asetup.faser"
CALYPSO_92EDAF0D="/eos/home-x/xcheng/FASER/geoRotation_test_results/sazhang_combined_mr/round2_validation_92edaf0d/install"
TRKALG_SRC_S16B="/eos/home-x/xcheng/FASER/geoRotation_test_results/stage16_matrix/builds/exp_stage16_kf_merge_fix/src/Tracking/TrkAlgorithms/src"

for req in \
    "${PKG_SRC_DIR}/CMakeLists.txt" \
    "${PKG_SRC_DIR}/TrkAlgorithms/CMakeLists.txt" \
    "${PKG_SRC_DIR}/S234GeoModelStudy/CMakeLists.txt" \
    "${PKG_SRC_DIR}/S234GeoModelStudy/S234GeoModelStudyAlg.h" \
    "${PKG_SRC_DIR}/S234GeoModelStudy/S234GeoModelStudyAlg.cxx" \
    "${TRKALG_SRC_S16B}/MergeTracksAlg.h" \
    "${TRKALG_SRC_S16B}/MergeTracksAlg.cxx" \
    "${TRKALG_SRC_S16B}/MergeTracksHelpers.h" \
    "${TRKALG_SRC_S16B}/components/TrkAlgorithms_entries.cxx" \
    "${ASETUP_FASER}" \
    "${CALYPSO_92EDAF0D}/cmake/CalypsoConfig.cmake" \
    "${CALYPSO_92EDAF0D}/setup.sh"; do
    if [[ ! -f "${req}" ]]; then
        echo "[build_s234_athena] ERROR: Missing required file: ${req}" >&2
        exit 1
    fi
done

echo "[build_s234_athena] Scrubbing environment for pristine Env C (Athena,24.0.41 + stock Calypso 92edaf0d)..."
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
                *LCG_109*|*lcg/views*|*lcg/releases*|*lcg/contrib*|*conda*|*gcc/15.*|\
                *feat_georotation_tracking_mr*|*exp_stage16_kf_merge_fix*|*geoRotation_calypso_latest*|\
                *build_s232_athena*|*build_s233_athena*|*build_s234_athena*|*round2_validation_92edaf0d*|*Athena/24.0*)
                    continue
                    ;;
            esac
            out_p="${out_p:+${out_p}:}${part}"
        done
        printf '%s' "${out_p}"
    )
}
CLEAN_PATH="$(_scrub_path "${PATH:-/usr/local/bin:/usr/bin:/bin}")"
export PATH="${CLEAN_PATH}"

unset LD_LIBRARY_PATH LD_PRELOAD DYLD_LIBRARY_PATH PYTHONPATH PYTHONHOME CMAKE_PREFIX_PATH \
      ATLAS_LOCAL_ROOT_BASE AtlasSetup \
      WorkDir_DIR Calypso_DIR Calypso_PLATFORM Calypso_VERSION Athena_DIR AthenaExternals_DIR \
      Gaudi_DIR S232WorkDir_DIR S233WorkDir_DIR S234WorkDir_DIR CALIBPATH DATAPATH \
      Athena_SET_UP Athena_EXTONLY_SET_UP Athena_RELONLY_SET_UP \
      AthenaExternals_SET_UP AthenaExternals_EXTONLY_SET_UP AthenaExternals_RELONLY_SET_UP \
      Calypso_SET_UP Calypso_EXTONLY_SET_UP Calypso_RELONLY_SET_UP \
      WorkDir_SET_UP WorkDir_EXTONLY_SET_UP WorkDir_RELONLY_SET_UP \
      S232WorkDir_SET_UP S232WorkDir_EXTONLY_SET_UP S232WorkDir_RELONLY_SET_UP \
      S233WorkDir_SET_UP S233WorkDir_EXTONLY_SET_UP S233WorkDir_RELONLY_SET_UP \
      S234WorkDir_SET_UP S234WorkDir_EXTONLY_SET_UP S234WorkDir_RELONLY_SET_UP \
      ASETUP_PPID ASETUP_ENVFILE ASETUP_SYSBIN AtlasVersion AtlasProject CMTCONFIG \
      FASER_ACTS_MATERIAL_MAP FASER_ACTS_UNROTATED_MATERIAL_MAP JOBOPTSEARCHPATH \
      S232_ACTS_IFT_ZSHIFT_MM S233_ACTS_IFT_ZSHIFT_MM S233_ALLOW_REMAP_SKIP_PASSIVE \
      ROOT_INCLUDE_PATH XMLPATH ROOTSYS CLING_STANDARD_PCH \
      CORAL_AUTH_PATH CORAL_DBLOOKUP_PATH \
      COMPILER COMPILER_PATH CUDAHOSTCXX CUDA_HOME CUDA_PATH \
      CC CXX FC CFLAGS CXXFLAGS LDFLAGS CPPFLAGS GNUMAKEFLAGS MAKEFLAGS \
      CMAKE_CXX_STANDARD C_INCLUDE_PATH CPLUS_INCLUDE_PATH CPATH LIBRARY_PATH \
      PKG_CONFIG_PATH QT_PLUGIN_PATH \
      LCG_RELEASE_BASE LCG_VERSION LCG_VIEW_DIR LCG_PLATFORM \
      G4PATH G4VERS G4INSTALL G4EXAMPLES \
      G4LEDATA G4LEVELGAMMADATA G4NEUTRONHPDATA G4PIIDATA G4PARTICLEXSDATA \
      G4RADIOACTIVEDATA G4REALSURFACEDATA G4SAIDXSDATA G4ABLADATA \
      G4INCLDATA G4ENSDFSTATEDATA || true
for _tdaq_v in $(compgen -v TDAQ_ || true); do
    unset "${_tdaq_v}" || true
done

if [[ "${BUILD_ROOT}" != "${REPO_ROOT}/build_s234_athena" ]]; then
    echo "[build_s234_athena] ERROR: Unsafe BUILD_ROOT=${BUILD_ROOT}" >&2
    exit 2
fi
rm -rf "${STAGE_SRC_DIR}" "${BUILD_DIR}" "${INSTALL_DIR}"
mkdir -p "${STAGE_SRC_DIR}" "${BUILD_DIR}" "${INSTALL_DIR}"

# Stage ONLY the 2 Stage 234 overlay targets: TrkAlgorithms (C++ MODULE only) & S234GeoModelStudy
cp -p "${PKG_SRC_DIR}/CMakeLists.txt" "${STAGE_SRC_DIR}/CMakeLists.txt"
cp -r "${PKG_SRC_DIR}/S234GeoModelStudy" "${STAGE_SRC_DIR}/S234GeoModelStudy"

mkdir -p "${STAGE_SRC_DIR}/TrkAlgorithms"
cp -p "${PKG_SRC_DIR}/TrkAlgorithms/CMakeLists.txt" "${STAGE_SRC_DIR}/TrkAlgorithms/CMakeLists.txt"
cp -r "${TRKALG_SRC_S16B}" "${STAGE_SRC_DIR}/TrkAlgorithms/src"

ENV_STAGE_DIR="$(mktemp -d "/tmp/s234_athena_env_${USER:-$(id -un)}.XXXXXX")"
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
    echo "[build_s234_athena] ERROR: AtlasSetup unset after atlasLocalSetup.sh!" >&2
    ENV_RC=11
fi
if [[ ${ENV_RC} -eq 0 ]]; then
    # shellcheck disable=SC1091
    source "${AtlasSetup}/scripts/asetup.sh" --input="${ASETUP_FASER}" Athena,24.0.41 || ENV_RC=$?
fi
if [[ ${ENV_RC} -eq 0 ]]; then
    # shellcheck disable=SC1091
    source "${CALYPSO_92EDAF0D}/setup.sh" || ENV_RC=$?
fi
set -eu
if [[ ${ENV_RC} -ne 0 ]]; then
    echo "[build_s234_athena] ERROR: Env C setup failed with rc=${ENV_RC}" >&2
    exit "${ENV_RC}"
fi

# Re-enforce strict 1-core thread/build pins after asetup/setup.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
export CMAKE_BUILD_PARALLEL_LEVEL=1 ROOT_MAX_THREADS=1 FLAKE8_ATLAS_JOBS=1
unset MAKEFLAGS GNUMAKEFLAGS || true

# Verify ZERO LCG_109 / lcg/views / gcc/15.* / legacy / S232 / S233 contamination
for vname in PATH LD_LIBRARY_PATH PYTHONPATH CALIBPATH DATAPATH JOBOPTSEARCHPATH \
             Calypso_DIR LCG_PLATFORM CPLUS_INCLUDE_PATH C_INCLUDE_PATH CPATH \
             LIBRARY_PATH CMAKE_PREFIX_PATH ROOT_INCLUDE_PATH CC CXX FC \
             G4PARTICLEXSDATA QT_PLUGIN_PATH PKG_CONFIG_PATH; do
    vval="${!vname:-}"
    case "${vval}" in
        *LCG_109*|*lcg/views*|*gcc/15.*|*feat_georotation_tracking_mr*|*exp_stage16_kf_merge_fix*|*geoRotation_calypso_latest*|*build_s232_athena*|*build_s233_athena*)
            echo "[build_s234_athena] ERROR: Foreign/obsolete contamination in ${vname}: ${vval}" >&2
            exit 2
            ;;
    esac
done
CMAKE_BIN="$(command -v cmake || true)"
if [[ -z "${CMAKE_BIN}" || "${CMAKE_BIN}" == *"LCG_109"* || "${CMAKE_BIN}" == *"lcg/views"* ]]; then
    echo "[build_s234_athena] ERROR: Invalid cmake binary in Env C: ${CMAKE_BIN:-<not found>}" >&2
    exit 2
fi
echo "[build_s234_athena] Using Env C cmake: ${CMAKE_BIN}"

echo "[build_s234_athena] Configuring S234WorkDir (2 targets) in ${BUILD_DIR} -> ${INSTALL_DIR}..."
cd "${BUILD_DIR}"
"${CMAKE_BIN}" \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DCalypso_DIR="${CALYPSO_92EDAF0D}/cmake" \
    -DCMAKE_PREFIX_PATH="${CALYPSO_92EDAF0D}" \
    -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}" \
    "${STAGE_SRC_DIR}"

for req_sub in S234GeoModelStudy TrkAlgorithms; do
    if [[ ! -d "${BUILD_DIR}/${req_sub}" ]]; then
        echo "[build_s234_athena] ERROR: Expected CMake build dir missing: ${BUILD_DIR}/${req_sub}" >&2
        exit 4
    fi
done
if [[ -e "${BUILD_DIR}/FaserActsGeometry" || -e "${BUILD_DIR}/FaserActsKalmanFilter" ]]; then
    echo "[build_s234_athena] ERROR: Forbidden geometry/kalman subdir configured in ${BUILD_DIR}!" >&2
    exit 4
fi

BAD_PATHS="$(
    grep -rn -oE '[^[:space:]";:=<>]*(/\.\./\.\./\.\./\.\./AthenaExternals/[^[:space:]";:=<>]*|/(tmp|pool/condor|dev/shm)/[^[:space:]";:=<>]*)' \
        "${BUILD_DIR}/S234GeoModelStudy" "${BUILD_DIR}/TrkAlgorithms" 2>/dev/null \
    | grep -Ev ':/cvmfs/atlas\.cern\.ch/repo/sw/software/24\.0/Athena/24\.0\.41/InstallArea/x86_64-el9-gcc13-opt/+\.\./\.\./\.\./\.\./AthenaExternals/' \
    || true
)"
if [[ -n "${BAD_PATHS}" ]]; then
    echo "[build_s234_athena] ERROR: Broken relative/tmp/condor path leaked into generated build files:" >&2
    printf '%s\n' "${BAD_PATHS}" >&2
    exit 4
fi

echo "[build_s234_athena] Building and installing strictly single-core (make -j 1)..."
make -j 1
make -j 1 install

# Fail-closed post-build artifact assertions
for out_f in \
    "${INSTALL_DIR}/setup.sh" \
    "${INSTALL_DIR}/env_setup.sh" \
    "${INSTALL_DIR}/lib/libTrkAlgorithms.so" \
    "${INSTALL_DIR}/lib/libS234GeoModelStudy.so" \
    "${INSTALL_DIR}/lib/S234WorkDir.components" \
    "${INSTALL_DIR}/lib/S234WorkDir.confdb2"; do
    if [[ ! -s "${out_f}" ]]; then
        echo "[build_s234_athena] ERROR: Expected installed artifact missing or empty: ${out_f}" >&2
        exit 3
    fi
done
if [[ ! -d "${INSTALL_DIR}/cmake" ]]; then
    echo "[build_s234_athena] ERROR: Expected installed cmake directory missing: ${INSTALL_DIR}/cmake" >&2
    exit 3
fi

# Fail-closed Gate E1 hygiene: ZERO geometry/kalman libs and ZERO PYTHONPATH shadowing dirs!
for forbidden in \
    "${INSTALL_DIR}/lib/libFaserActsGeometryLib.so" \
    "${INSTALL_DIR}/lib/libFaserActsGeometry.so" \
    "${INSTALL_DIR}/lib/libFaserActsKalmanFilter.so" \
    "${INSTALL_DIR}/python/FaserActsGeometry" \
    "${INSTALL_DIR}/python/TrkAlgorithms" \
    "${INSTALL_DIR}/python/FaserActsKalmanFilter"; do
    if [[ -e "${forbidden}" ]]; then
        echo "[build_s234_athena] ERROR: Forbidden shadowing/duplicate artifact installed in S234WorkDir: ${forbidden}" >&2
        exit 3
    fi
done

for req_comp in "S234GeoModelStudyAlg" "MergeTracksAlg"; do
    if ! grep -Fq "${req_comp}" "${INSTALL_DIR}/lib/S234WorkDir.components"; then
        echo "[build_s234_athena] ERROR: ${req_comp} missing from S234WorkDir.components!" >&2
        exit 5
    fi
done

if grep -rn "/dev/shm/\|/tmp/\|/pool/condor/\|LCG_109\|lcg/views\|gcc/15\.\|feat_georotation_tracking_mr\|exp_stage16_kf_merge_fix\|geoRotation_calypso_latest\|build_s232_athena\|build_s233_athena" \
        "${INSTALL_DIR}/cmake" "${INSTALL_DIR}/setup.sh" "${INSTALL_DIR}/env_setup.sh"; then
    echo "[build_s234_athena] ERROR: Stale/foreign path leaked into installed ${INSTALL_DIR}!" >&2
    exit 6
fi

# Post-install runtime verification subshell: source S234WorkDir/setup.sh and verify ZERO PYTHONPATH shadowing!
(
    set +eu
    unset S234WorkDir_SET_UP S234WorkDir_EXTONLY_SET_UP S234WorkDir_RELONLY_SET_UP || true
    # shellcheck disable=SC1091
    source "${INSTALL_DIR}/setup.sh"
    RC=$?
    set -eu
    [[ ${RC} -eq 0 ]] || exit "${RC}"
    python3 - "${CALYPSO_92EDAF0D}" <<'PY'
import os, sys
from pathlib import Path
import FaserActsGeometry.RotatedMaterialMap as RMM
import TrkAlgorithms.MergeTracksConfig as MTC
import FaserSCT_ConditionsTools.FaserSCT_ConditionsSummaryToolConfig as CSC

c92_py = os.path.realpath(str(Path(sys.argv[1]) / "python")).rstrip("/")
for name, mod in (
    ("RotatedMaterialMap", RMM),
    ("MergeTracksConfig", MTC),
    ("FaserSCT_ConditionsSummaryToolConfig", CSC),
):
    mod_real = os.path.realpath(mod.__file__)
    assert mod_real.startswith(c92_py + "/"), (
        f"PYTHONPATH shadowing detected for {name}: {mod_real!r} not under {c92_py!r}"
    )
print("[build_s234_athena] Runtime PYTHONPATH hygiene verified: zero shadowing of stock 92edaf0d!")
PY
)

echo "[build_s234_athena] SUCCESS: S234WorkDir (2 targets on stock 92edaf0d) installed in ${INSTALL_DIR}"
ls -lh "${INSTALL_DIR}/setup.sh" \
       "${INSTALL_DIR}/env_setup.sh" \
       "${INSTALL_DIR}/lib/libTrkAlgorithms.so" \
       "${INSTALL_DIR}/lib/libS234GeoModelStudy.so" \
       "${INSTALL_DIR}/lib/S234WorkDir.components" \
       "${INSTALL_DIR}/lib/S234WorkDir.confdb2"
