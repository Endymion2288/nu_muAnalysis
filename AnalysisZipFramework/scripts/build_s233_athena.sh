#!/usr/bin/env bash
# Stage 233 — Single-Core (-j 1) Clean Env C Build Script for S233WorkDir on Calypso 92edaf0d
#
# Builds ONLY 3 lightweight targets on top of Athena,24.0.41 + round2_validation_92edaf0d/install:
#   1. FaserActsGeometryLib (staged from immutable round2_validation_92edaf0d/install/src/...,
#      patched with opt-in S233_ACTS_IFT_ZSHIFT_MM + opt-in S233_ALLOW_REMAP_SKIP_PASSIVE;
#      NO libFaserActsGeometry.so, NO python/FaserActsGeometry!)
#   2. TrkAlgorithms C++ MODULE plugin (porting Stage 16b MergeTracksHelpers.h BUG-M2..M5 fixes;
#      uses atlas_add_library(... MODULE) + atlas_generate_componentslist() -> ZERO python/TrkAlgorithms!)
#   3. S233RichIftDump (Schema 23301 native C++ extractor against 92edaf0d Option A)
#
# ZERO FaserActsKalmanFilter rebuild! Decompresses Stage 16's verified complete FASERNU-04 rotated
# material map (17.8196 X0 Pb) into build_s233_athena/run/data/ and validates it with 92edaf0d's
# RotatedMaterialMap.verifyMaterialMapFrame(..., geometry_rotation=True) plus post-install runtime
# PYTHONPATH shadowing smoke check.

set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMBA_NUM_THREADS=1
export FLAKE8_ATLAS_JOBS=1
export PYTHONDONTWRITEBYTECODE=1
export CCACHE_DISABLE=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PKG_SRC_DIR="${REPO_ROOT}/AnalysisZipFramework/s233_athena_pkg"
BUILD_ROOT="${REPO_ROOT}/build_s233_athena"
STAGE_SRC_DIR="${BUILD_ROOT}/stage_src"
BUILD_DIR="${BUILD_ROOT}/build"
INSTALL_DIR="${BUILD_ROOT}/run"

ASETUP_FASER="/eos/home-x/xcheng/FASER/calypso/asetup.faser"
CALYPSO_92EDAF0D="/eos/home-x/xcheng/FASER/geoRotation_test_results/sazhang_combined_mr/round2_validation_92edaf0d/install"
# Stage from immutable 92edaf0d install/src tree (guaranteed exact HEAD=92edaf0d, immune to mutable git worktree!)
GEOM_SRC_92EDAF0D="${CALYPSO_92EDAF0D}/src/Tracking/Acts/FaserActsGeometry"
TRKALG_SRC_S16B="/eos/home-x/xcheng/FASER/geoRotation_test_results/stage16_matrix/builds/exp_stage16_kf_merge_fix/src/Tracking/TrkAlgorithms/src"
MAT_MAP_GZ_S16="/eos/home-x/xcheng/FASER/geoRotation_test_results/stage16_matrix/builds/exp_stage16_kf_merge_fix/run/data/FaserActsGeometry/material-maps-fasernu04-complete-rotated-rowmajor.json.gz"
EXPECTED_MAT_GZ_SHA256="d01261a688e007140b4cb721072c71f3b1e7cde2c02d5c7ac2ea1847dcd5d294"
IFT_ZSHIFT_PATCH="${PKG_SRC_DIR}/s233_acts_ift_zshift_92edaf0d.patch"

for req in \
    "${PKG_SRC_DIR}/CMakeLists.txt" \
    "${IFT_ZSHIFT_PATCH}" \
    "${PKG_SRC_DIR}/TrkAlgorithms/CMakeLists.txt" \
    "${PKG_SRC_DIR}/S233RichIftDump/CMakeLists.txt" \
    "${PKG_SRC_DIR}/S233RichIftDump/S233RichIftDumpAlg.h" \
    "${PKG_SRC_DIR}/S233RichIftDump/S233RichIftDumpAlg.cxx" \
    "${GEOM_SRC_92EDAF0D}/CMakeLists.txt" \
    "${GEOM_SRC_92EDAF0D}/src/FaserActsLayerBuilder.cxx" \
    "${GEOM_SRC_92EDAF0D}/src/FaserJsonMaterialDecorator.cxx" \
    "${GEOM_SRC_92EDAF0D}/FaserActsGeometry/FaserActsTrackTransport.h" \
    "${TRKALG_SRC_S16B}/MergeTracksAlg.h" \
    "${TRKALG_SRC_S16B}/MergeTracksAlg.cxx" \
    "${TRKALG_SRC_S16B}/MergeTracksHelpers.h" \
    "${TRKALG_SRC_S16B}/components/TrkAlgorithms_entries.cxx" \
    "${MAT_MAP_GZ_S16}" \
    "${ASETUP_FASER}" \
    "${CALYPSO_92EDAF0D}/cmake/CalypsoConfig.cmake" \
    "${CALYPSO_92EDAF0D}/setup.sh"; do
    if [[ ! -f "${req}" ]]; then
        echo "[build_s233_athena] ERROR: Missing required file: ${req}" >&2
        exit 1
    fi
done

# Verify Stage 16 complete rotated Pb material map SHA-256 before staging
ACTUAL_MAT_SHA256="$(sha256sum "${MAT_MAP_GZ_S16}" | awk '{print $1}')"
if [[ "${ACTUAL_MAT_SHA256}" != "${EXPECTED_MAT_GZ_SHA256}" ]]; then
    echo "[build_s233_athena] ERROR: Material map SHA-256 mismatch: got ${ACTUAL_MAT_SHA256}, expected ${EXPECTED_MAT_GZ_SHA256}" >&2
    exit 1
fi

echo "[build_s233_athena] Scrubbing environment for pristine Env C (Athena,24.0.41 + Calypso 92edaf0d)..."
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
                *build_s232_athena*|*build_s233_athena*|*round2_validation_92edaf0d*|*Athena/24.0*)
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

unset LD_LIBRARY_PATH DYLD_LIBRARY_PATH PYTHONPATH PYTHONHOME CMAKE_PREFIX_PATH \
      ATLAS_LOCAL_ROOT_BASE AtlasSetup \
      WorkDir_DIR Calypso_DIR Calypso_PLATFORM Calypso_VERSION Athena_DIR AthenaExternals_DIR \
      Gaudi_DIR S232WorkDir_DIR S233WorkDir_DIR CALIBPATH DATAPATH \
      Athena_SET_UP Athena_EXTONLY_SET_UP Athena_RELONLY_SET_UP \
      AthenaExternals_SET_UP AthenaExternals_EXTONLY_SET_UP AthenaExternals_RELONLY_SET_UP \
      Calypso_SET_UP Calypso_EXTONLY_SET_UP Calypso_RELONLY_SET_UP \
      WorkDir_SET_UP WorkDir_EXTONLY_SET_UP WorkDir_RELONLY_SET_UP \
      S232WorkDir_SET_UP S232WorkDir_EXTONLY_SET_UP S232WorkDir_RELONLY_SET_UP \
      S233WorkDir_SET_UP S233WorkDir_EXTONLY_SET_UP S233WorkDir_RELONLY_SET_UP \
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

if [[ "${BUILD_ROOT}" != "${REPO_ROOT}/build_s233_athena" ]]; then
    echo "[build_s233_athena] ERROR: Unsafe BUILD_ROOT=${BUILD_ROOT}" >&2
    exit 2
fi
rm -rf "${STAGE_SRC_DIR}" "${BUILD_DIR}" "${INSTALL_DIR}"
mkdir -p "${STAGE_SRC_DIR}" "${BUILD_DIR}" "${INSTALL_DIR}"

# Stage ONLY the 3 Stage 233 overlay targets: FaserActsGeometry (Lib only), TrkAlgorithms (C++ MODULE only), S233RichIftDump
cp -p "${PKG_SRC_DIR}/CMakeLists.txt" "${STAGE_SRC_DIR}/CMakeLists.txt"
cp -r "${PKG_SRC_DIR}/S233RichIftDump" "${STAGE_SRC_DIR}/S233RichIftDump"

mkdir -p "${STAGE_SRC_DIR}/TrkAlgorithms"
cp -p "${PKG_SRC_DIR}/TrkAlgorithms/CMakeLists.txt" "${STAGE_SRC_DIR}/TrkAlgorithms/CMakeLists.txt"
cp -r "${TRKALG_SRC_S16B}" "${STAGE_SRC_DIR}/TrkAlgorithms/src"

cp -r "${GEOM_SRC_92EDAF0D}" "${STAGE_SRC_DIR}/FaserActsGeometry"
patch -d "${STAGE_SRC_DIR}/FaserActsGeometry" -p1 --fuzz=0 --forward --batch < "${IFT_ZSHIFT_PATCH}"

ENV_STAGE_DIR="$(mktemp -d "/tmp/s233_athena_env_${USER:-$(id -un)}.XXXXXX")"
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
    echo "[build_s233_athena] ERROR: AtlasSetup unset after atlasLocalSetup.sh!" >&2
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
    echo "[build_s233_athena] ERROR: Env C setup failed with rc=${ENV_RC}" >&2
    exit "${ENV_RC}"
fi

# Re-enforce strict 1-core thread/build pins after asetup/setup.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
export CMAKE_BUILD_PARALLEL_LEVEL=1 ROOT_MAX_THREADS=1 FLAKE8_ATLAS_JOBS=1
unset MAKEFLAGS GNUMAKEFLAGS || true

# Verify ZERO LCG_109 / lcg/views / gcc/15.* / legacy OV_T3 / OV_S16 / Nov-14 / S232 contamination
for vname in PATH LD_LIBRARY_PATH PYTHONPATH CALIBPATH DATAPATH JOBOPTSEARCHPATH \
             Calypso_DIR LCG_PLATFORM CPLUS_INCLUDE_PATH C_INCLUDE_PATH CPATH \
             LIBRARY_PATH CMAKE_PREFIX_PATH ROOT_INCLUDE_PATH CC CXX FC \
             G4PARTICLEXSDATA QT_PLUGIN_PATH PKG_CONFIG_PATH; do
    vval="${!vname:-}"
    case "${vval}" in
        *LCG_109*|*lcg/views*|*gcc/15.*|*feat_georotation_tracking_mr*|*exp_stage16_kf_merge_fix*|*geoRotation_calypso_latest*|*build_s232_athena*)
            echo "[build_s233_athena] ERROR: Foreign/obsolete contamination in ${vname}: ${vval}" >&2
            exit 2
            ;;
    esac
done
CMAKE_BIN="$(command -v cmake || true)"
if [[ -z "${CMAKE_BIN}" || "${CMAKE_BIN}" == *"LCG_109"* || "${CMAKE_BIN}" == *"lcg/views"* ]]; then
    echo "[build_s233_athena] ERROR: Invalid cmake binary in Env C: ${CMAKE_BIN:-<not found>}" >&2
    exit 2
fi
echo "[build_s233_athena] Using Env C cmake: ${CMAKE_BIN}"

echo "[build_s233_athena] Configuring S233WorkDir in ${BUILD_DIR} -> ${INSTALL_DIR}..."
cd "${BUILD_DIR}"
"${CMAKE_BIN}" \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DCalypso_DIR="${CALYPSO_92EDAF0D}/cmake" \
    -DCMAKE_PREFIX_PATH="${CALYPSO_92EDAF0D}" \
    -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}" \
    "${STAGE_SRC_DIR}"

for req_sub in S233RichIftDump FaserActsGeometry TrkAlgorithms; do
    if [[ ! -d "${BUILD_DIR}/${req_sub}" ]]; then
        echo "[build_s233_athena] ERROR: Expected CMake build dir missing: ${BUILD_DIR}/${req_sub}" >&2
        exit 4
    fi
done
BAD_PATHS="$(
    grep -rn -oE '[^[:space:]";:=<>]*(/\.\./\.\./\.\./\.\./AthenaExternals/[^[:space:]";:=<>]*|/(tmp|pool/condor|dev/shm)/[^[:space:]";:=<>]*)' \
        "${BUILD_DIR}/S233RichIftDump" "${BUILD_DIR}/FaserActsGeometry" "${BUILD_DIR}/TrkAlgorithms" 2>/dev/null \
    | grep -Ev ':/cvmfs/atlas\.cern\.ch/repo/sw/software/24\.0/Athena/24\.0\.41/InstallArea/x86_64-el9-gcc13-opt/+\.\./\.\./\.\./\.\./AthenaExternals/' \
    || true
)"
if [[ -n "${BAD_PATHS}" ]]; then
    echo "[build_s233_athena] ERROR: Broken relative/tmp/condor path leaked into generated build files:" >&2
    printf '%s\n' "${BAD_PATHS}" >&2
    exit 4
fi

echo "[build_s233_athena] Building and installing strictly single-core (make -j 1)..."
make -j 1
make -j 1 install

# Decompress Stage 16's verified 17.8196 X0 Pb complete rotated material map into uncompressed JSON
# (FaserActsTrackingGeometrySvc.cxx:174 rejects .json.gz with ATH_MSG_FATAL!)
MAT_MAP_OUT="${INSTALL_DIR}/data/material-maps-fasernu04-complete-rotated-rowmajor.json"
mkdir -p "${INSTALL_DIR}/data"
gzip -dc "${MAT_MAP_GZ_S16}" > "${MAT_MAP_OUT}.tmp.$$"
mv -f "${MAT_MAP_OUT}.tmp.$$" "${MAT_MAP_OUT}"

# Fail-closed post-build artifact assertions
for out_f in \
    "${INSTALL_DIR}/setup.sh" \
    "${INSTALL_DIR}/env_setup.sh" \
    "${INSTALL_DIR}/lib/libFaserActsGeometryLib.so" \
    "${INSTALL_DIR}/lib/libTrkAlgorithms.so" \
    "${INSTALL_DIR}/lib/libS233RichIftDump.so" \
    "${INSTALL_DIR}/lib/S233WorkDir.components" \
    "${INSTALL_DIR}/lib/S233WorkDir.confdb2" \
    "${MAT_MAP_OUT}"; do
    if [[ ! -s "${out_f}" ]]; then
        echo "[build_s233_athena] ERROR: Expected installed artifact missing or empty: ${out_f}" >&2
        exit 3
    fi
done
if [[ ! -d "${INSTALL_DIR}/cmake" ]]; then
    echo "[build_s233_athena] ERROR: Expected installed cmake directory missing: ${INSTALL_DIR}/cmake" >&2
    exit 3
fi

# Fail-closed hygiene: ZERO duplicate component libs and ZERO PYTHONPATH shadowing dirs!
for forbidden in \
    "${INSTALL_DIR}/lib/libFaserActsGeometry.so" \
    "${INSTALL_DIR}/lib/libFaserActsKalmanFilter.so" \
    "${INSTALL_DIR}/python/FaserActsGeometry" \
    "${INSTALL_DIR}/python/TrkAlgorithms" \
    "${INSTALL_DIR}/python/FaserActsKalmanFilter"; do
    if [[ -e "${forbidden}" ]]; then
        echo "[build_s233_athena] ERROR: Forbidden shadowing/duplicate artifact installed in S233WorkDir: ${forbidden}" >&2
        exit 3
    fi
done

for req_comp in "S233RichIftDumpAlg" "MergeTracksAlg"; do
    if ! grep -Fq "${req_comp}" "${INSTALL_DIR}/lib/S233WorkDir.components"; then
        echo "[build_s233_athena] ERROR: ${req_comp} missing from S233WorkDir.components!" >&2
        exit 5
    fi
done

if ! grep -aFq "S233_ACTS_IFT_ZSHIFT_MM" "${INSTALL_DIR}/lib/libFaserActsGeometryLib.so"; then
    echo "[build_s233_athena] ERROR: S233_ACTS_IFT_ZSHIFT_MM symbol missing from libFaserActsGeometryLib.so!" >&2
    exit 5
fi

if grep -rn "/dev/shm/\|/tmp/\|/pool/condor/\|LCG_109\|lcg/views\|gcc/15\.\|feat_georotation_tracking_mr\|exp_stage16_kf_merge_fix\|geoRotation_calypso_latest\|build_s232_athena" \
        "${INSTALL_DIR}/cmake" "${INSTALL_DIR}/setup.sh" "${INSTALL_DIR}/env_setup.sh"; then
    echo "[build_s233_athena] ERROR: Stale/foreign path leaked into installed ${INSTALL_DIR}!" >&2
    exit 6
fi

# Post-install runtime verification subshell: source S233WorkDir/setup.sh, verify ZERO PYTHONPATH
# shadowing AND verify uncompressed material map passes 92edaf0d RotatedMaterialMap.verifyMaterialMapFrame!
(
    set +eu
    unset S233WorkDir_SET_UP S233WorkDir_EXTONLY_SET_UP S233WorkDir_RELONLY_SET_UP || true
    # shellcheck disable=SC1091
    source "${INSTALL_DIR}/setup.sh"
    RC=$?
    set -eu
    [[ ${RC} -eq 0 ]] || exit "${RC}"
    python3 - "${MAT_MAP_OUT}" "${CALYPSO_92EDAF0D}" <<'PY'
import os, sys
from pathlib import Path
import FaserActsGeometry.RotatedMaterialMap as RMM
import TrkAlgorithms.MergeTracksConfig as MTC

mat_p = Path(sys.argv[1])
c92_py = os.path.realpath(str(Path(sys.argv[2]) / "python")).rstrip("/")
for name, mod in (("RotatedMaterialMap", RMM), ("MergeTracksConfig", MTC)):
    mod_real = os.path.realpath(mod.__file__)
    assert mod_real.startswith(c92_py + "/"), (
        f"PYTHONPATH shadowing detected for {name}: {mod_real!r} not under {c92_py!r}"
    )

with mat_p.open("rb") as fh:
    head = fh.read(4)
assert head[:2] != b"\x1f\x8b", f"Material map is still gzip-compressed: {mat_p}"
assert head[:1] == b"{", f"Material map does not start with '{{': {head!r}"
RMM.verifyMaterialMapFrame(str(mat_p), geometry_rotation=True)
info = RMM.inspectMaterialMap(str(mat_p))
assert info["frame"] == "rotated_rowmajor", f"Unexpected material map frame: {info}"
assert int(info["num_surfaces"]) == 24, f"Expected 24 surfaces in complete Pb map, got {info['num_surfaces']}"
print(
    f"[build_s233_athena] Runtime PYTHONPATH & Material map verified: "
    f"frame={info['frame']}, num_surfaces={info['num_surfaces']}, sha256={info['sha256']}"
)
PY
)

echo "[build_s233_athena] SUCCESS: S233WorkDir (3 targets on 92edaf0d) installed in ${INSTALL_DIR}"
ls -lh "${INSTALL_DIR}/setup.sh" \
       "${INSTALL_DIR}/env_setup.sh" \
       "${INSTALL_DIR}/lib/libFaserActsGeometryLib.so" \
       "${INSTALL_DIR}/lib/libTrkAlgorithms.so" \
       "${INSTALL_DIR}/lib/libS233RichIftDump.so" \
       "${INSTALL_DIR}/lib/S233WorkDir.components" \
       "${INSTALL_DIR}/lib/S233WorkDir.confdb2" \
       "${MAT_MAP_OUT}"
