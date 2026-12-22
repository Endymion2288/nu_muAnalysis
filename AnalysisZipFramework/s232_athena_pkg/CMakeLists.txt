cmake_minimum_required(VERSION 3.10)
set(CMAKE_POLICY_DEFAULT_CMP0074 NEW)

# Distinct project name (S232WorkDir) so setup.sh, .components, and .confdb2
# never collide with Stage 16's WorkDir overlay when both are sourced in Env C.
project(S232WorkDir VERSION 1.0.0 LANGUAGES C CXX)

find_package(Calypso REQUIRED)

# Sanitize frozen OV_T3 CalypsoConfig-targets.cmake BEFORE atlas_project() copies imported targets:
#   1. Replace broken relative `${Calypso_INSTALL_DIR}/../../../../AthenaExternals/...` paths
#      (123 occurrences across Calypso::FaserActsGeometryLib, TrackerReadoutGeometry,
#      GeoModelFaserUtilities, etc.) with the real CVMFS `${AthenaExternals_INSTALL_DIR}`.
#   2. Replace stale `/tmp/sazhang_mr_bld_full/.../libzstd.so` with system/CVMFS `zstd`.
find_package(AthenaExternals REQUIRED)
string(REGEX REPLACE "/+$" "" _s232_athena_ext_dir "${AthenaExternals_INSTALL_DIR}")
if(NOT _s232_athena_ext_dir
   OR NOT EXISTS "${_s232_athena_ext_dir}/lib/libCLHEP.so"
   OR NOT EXISTS "${_s232_athena_ext_dir}/lib/libGeoModelKernel.so")
    message(FATAL_ERROR "[S232WorkDir] Invalid AthenaExternals_INSTALL_DIR='${AthenaExternals_INSTALL_DIR}' (missing libCLHEP.so or libGeoModelKernel.so)")
endif()
set(_s232_zstd_repl "zstd")
if(EXISTS "${Calypso_LIBRARY_DIR}/libzstd.so")
    set(_s232_zstd_repl "${Calypso_LIBRARY_DIR}/libzstd.so")
elseif(EXISTS "${_s232_athena_ext_dir}/lib/libzstd.so")
    set(_s232_zstd_repl "${_s232_athena_ext_dir}/lib/libzstd.so")
endif()

set(_s232_sanitized_count 0)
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
                # Exclude ';', ':', '<', '>' so generator expressions like $<LINK_ONLY:...> are preserved intact!
                string(REGEX REPLACE
                    "[^;:<>]+/\\.\\./\\.\\./\\.\\./\\.\\./AthenaExternals/[^;/]+/InstallArea/[^;/]+"
                    "${_s232_athena_ext_dir}"
                    _new_val "${_new_val}")
                string(REGEX REPLACE
                    "/tmp/[^;>]+/lib/libzstd\\.so"
                    "${_s232_zstd_repl}"
                    _new_val "${_new_val}")
                if(NOT _new_val STREQUAL _val)
                    set_target_properties("${_tgt}" PROPERTIES "${_prop}" "${_new_val}")
                    math(EXPR _s232_sanitized_count "${_s232_sanitized_count} + 1")
                endif()
            endif()
        endforeach()
    endif()
endforeach()
message(STATUS "[S232WorkDir] Sanitized ${_s232_sanitized_count} imported Calypso::* target properties -> ${_s232_athena_ext_dir}")

# Fail-closed checks:
#   1. Core Calypso targets MUST exist.
#   2. Zero broken relative AthenaExternals, /tmp/, or malformed genex paths (e.g. ".so>" without "$<")
#      may remain across ALL Calypso_TARGET_NAMES (including EventFormats and all 51 AthenaExternals targets).
foreach(_req_tgt IN ITEMS
        Calypso::FaserActsGeometryLib
        Calypso::TrackerReadoutGeometry
        Calypso::GeoModelFaserUtilities)
    if(NOT TARGET "${_req_tgt}")
        message(FATAL_ERROR "[S232WorkDir] Required Calypso target missing: ${_req_tgt}")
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
                if(_chk_val MATCHES "/\\.\\./\\.\\./\\.\\./\\.\\./AthenaExternals/" OR _chk_val MATCHES "/tmp/")
                    message(FATAL_ERROR "[S232WorkDir] Unsanitized broken path remained in ${_chk_tgt} ${_prop}: ${_chk_val}")
                endif()
                # Verify no unmatched ".so>" fragment caused by a stripped "$<LINK_ONLY:" prefix
                foreach(_item IN LISTS _chk_val)
                    if(_item MATCHES "\\.so>$" AND NOT _item MATCHES "^\\$<")
                        message(FATAL_ERROR "[S232WorkDir] Corrupted generator expression in ${_chk_tgt} ${_prop}: ${_item}")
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

lcg_generate_env(SH_FILE ${CMAKE_BINARY_DIR}/${ATLAS_PLATFORM}/env_setup.sh)
install(FILES ${CMAKE_BINARY_DIR}/${ATLAS_PLATFORM}/env_setup.sh DESTINATION .)
