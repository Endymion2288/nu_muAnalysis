cmake_minimum_required(VERSION 3.10)
set(CMAKE_POLICY_DEFAULT_CMP0074 NEW)

# Distinct project name (S234WorkDir) targeting stock pre-built Calypso HEAD=92edaf0d
# (round2_validation_92edaf0d/install, Athena 24.0.41, IFaserActsTrackingGeometrySvc v2.0).
# Builds ONLY 2 targets: TrkAlgorithms (C++ MODULE) + S234GeoModelStudy (Schema 23401).
# ZERO FaserActsGeometryLib patch, ZERO FaserActsKalmanFilter patch!
project(S234WorkDir VERSION 1.0.0 LANGUAGES C CXX)

find_package(Calypso REQUIRED)

# Fail-closed 92edaf0d ABI & heritage guard: forbid legacy OV_T3/OV_S16/LCG_109 base installs
# and verify 92edaf0d-specific FaserActsTrackTransport.h header is present.
if(Calypso_INSTALL_DIR MATCHES "(feat_georotation_tracking_mr|exp_stage16_kf_merge_fix|LCG_109|geoRotation_calypso_latest)")
    message(FATAL_ERROR "[S234WorkDir] Forbidden legacy/non-92edaf0d Calypso_INSTALL_DIR='${Calypso_INSTALL_DIR}'")
endif()
if(NOT EXISTS "${Calypso_INSTALL_DIR}/src/Tracking/Acts/FaserActsGeometry/FaserActsGeometry/FaserActsTrackTransport.h")
    message(FATAL_ERROR "[S234WorkDir] Calypso_INSTALL_DIR='${Calypso_INSTALL_DIR}' is missing 92edaf0d FaserActsTrackTransport.h (wrong Calypso base!)")
endif()

# Sanitize round2_validation_92edaf0d CalypsoConfig-targets.cmake BEFORE atlas_project() copies
# imported targets:
#   1. Replace broken relative `${Calypso_INSTALL_DIR}/../../../../AthenaExternals/...` paths
#      with CVMFS `${AthenaExternals_INSTALL_DIR}`.
#   2. Replace stale Condor/tmp/shm build paths (e.g. `/pool/condor/.../lib/libzstd.so`)
#      with Calypso/AthenaExternals/system `zstd`.
find_package(AthenaExternals REQUIRED)
string(REGEX REPLACE "/+$" "" _s234_athena_ext_dir "${AthenaExternals_INSTALL_DIR}")
if(NOT _s234_athena_ext_dir
   OR NOT EXISTS "${_s234_athena_ext_dir}/lib/libCLHEP.so"
   OR NOT EXISTS "${_s234_athena_ext_dir}/lib/libGeoModelKernel.so")
    message(FATAL_ERROR "[S234WorkDir] Invalid AthenaExternals_INSTALL_DIR='${AthenaExternals_INSTALL_DIR}' (missing libCLHEP.so or libGeoModelKernel.so)")
endif()
set(_s234_zstd_repl "zstd")
if(EXISTS "${Calypso_LIBRARY_DIR}/libzstd.so")
    set(_s234_zstd_repl "${Calypso_LIBRARY_DIR}/libzstd.so")
elseif(EXISTS "${_s234_athena_ext_dir}/lib/libzstd.so")
    set(_s234_zstd_repl "${_s234_athena_ext_dir}/lib/libzstd.so")
endif()

set(_s234_sanitized_count 0)
foreach(_tgt_name IN LISTS Calypso_TARGET_NAMES)
    set(_tgt "Calypso::${_tgt_name}")
    if(TARGET "${_tgt}")
        foreach(_prop IN ITEMS
                INTERFACE_INCLUDE_DIRECTORIES
                INTERFACE_SYSTEM_INCLUDE_DIRECTORIES
                INTERFACE_LINK_LIBRARIES)
            get_target_property(_val "${_tgt}" "${_prop}")
            if(_val AND NOT _val STREQUAL "_val-NOTFOUND")
                set(_new_val "${_val}")
                # Exclude ';', ':', '<', '>' so generator expressions like $<LINK_ONLY:...> stay intact.
                string(REGEX REPLACE
                    "[^;:<>]+/\\.\\./\\.\\./\\.\\./\\.\\./AthenaExternals/[^;/]+/InstallArea/[^;/>]+"
                    "${_s234_athena_ext_dir}"
                    _new_val "${_new_val}")
                string(REGEX REPLACE
                    "/(tmp|pool/condor|dev/shm)/[^;:<>]+/lib/libzstd\\.so"
                    "${_s234_zstd_repl}"
                    _new_val "${_new_val}")
                if(NOT _new_val STREQUAL _val)
                    set_target_properties("${_tgt}" PROPERTIES "${_prop}" "${_new_val}")
                    math(EXPR _s234_sanitized_count "${_s234_sanitized_count} + 1")
                endif()
            endif()
        endforeach()
    endif()
endforeach()
message(STATUS "[S234WorkDir] Sanitized ${_s234_sanitized_count} imported Calypso::* target properties -> ${_s234_athena_ext_dir}")

# Fail-closed checks:
#   1. Core Calypso targets MUST exist (including FaserSCT_ConditionsToolsLib).
#   2. Zero broken relative AthenaExternals, /tmp/, /pool/condor/, /dev/shm/, or malformed genex
#      paths may remain across ALL Calypso_TARGET_NAMES.
foreach(_req_tgt IN ITEMS
        Calypso::FaserActsGeometryLib
        Calypso::TrackerReadoutGeometry
        Calypso::GeoModelFaserUtilities
        Calypso::FaserSCT_ConditionsToolsLib)
    if(NOT TARGET "${_req_tgt}")
        message(FATAL_ERROR "[S234WorkDir] Required Calypso target missing: ${_req_tgt}")
    endif()
endforeach()

foreach(_tgt_name IN LISTS Calypso_TARGET_NAMES)
    set(_chk_tgt "Calypso::${_tgt_name}")
    if(TARGET "${_chk_tgt}")
        foreach(_prop IN ITEMS
                INTERFACE_INCLUDE_DIRECTORIES
                INTERFACE_SYSTEM_INCLUDE_DIRECTORIES
                INTERFACE_LINK_LIBRARIES)
            get_target_property(_chk_val "${_chk_tgt}" "${_prop}")
            if(_chk_val AND NOT _chk_val STREQUAL "_chk_val-NOTFOUND")
                if(_chk_val MATCHES "/\\.\\./\\.\\./\\.\\./\\.\\./AthenaExternals/"
                   OR _chk_val MATCHES "/(tmp|pool/condor|dev/shm)/")
                    message(FATAL_ERROR "[S234WorkDir] Unsanitized broken path remained in ${_chk_tgt} ${_prop}: ${_chk_val}")
                endif()
                foreach(_item IN LISTS _chk_val)
                    if((_item MATCHES ">$" AND NOT _item MATCHES "^\\$<")
                       OR (_item MATCHES "^\\$<" AND NOT _item MATCHES ">$"))
                        message(FATAL_ERROR "[S234WorkDir] Corrupted generator expression in ${_chk_tgt} ${_prop}: ${_item}")
                    endif()
                endforeach()
            endif()
        endforeach()
    endif()
endforeach()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(ATLAS_GEANT4_USE_LTO OFF)

atlas_ctest_setup()
atlas_project(USE Calypso ${Calypso_VERSION})

# Fail-closed 2-target overlay guard: ONLY S234GeoModelStudy and TrkAlgorithms may be configured
# (ZERO FaserActsGeometry, ZERO FaserActsGeometryLib, ZERO FaserActsKalmanFilter!).
get_property(_s234_exp_pkgs GLOBAL PROPERTY ATLAS_EXPORTED_PACKAGES)
get_property(_s234_exp_tgts GLOBAL PROPERTY ATLAS_EXPORTED_TARGETS)
list(SORT _s234_exp_pkgs)
list(SORT _s234_exp_tgts)
if(NOT "${_s234_exp_pkgs}" STREQUAL "S234GeoModelStudy;TrkAlgorithms")
    message(FATAL_ERROR "[S234WorkDir] Unexpected ATLAS_EXPORTED_PACKAGES='${_s234_exp_pkgs}' (expected S234GeoModelStudy;TrkAlgorithms)")
endif()
if(NOT "${_s234_exp_tgts}" STREQUAL "S234GeoModelStudy;TrkAlgorithms")
    message(FATAL_ERROR "[S234WorkDir] Unexpected ATLAS_EXPORTED_TARGETS='${_s234_exp_tgts}' (expected S234GeoModelStudy;TrkAlgorithms)")
endif()

lcg_generate_env(SH_FILE ${CMAKE_BINARY_DIR}/${ATLAS_PLATFORM}/env_setup.sh)
install(FILES ${CMAKE_BINARY_DIR}/${ATLAS_PLATFORM}/env_setup.sh DESTINATION .)
