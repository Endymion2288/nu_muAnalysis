#----------------------------------------------------------------------------
# Setup the project
cmake_minimum_required(VERSION 3.8...3.18)
if(${CMAKE_VERSION} VERSION_LESS 3.12)
  cmake_policy(VERSION ${CMAKE_MAJOR_VERSION}.${CMAKE_MINOR_VERSION})
endif()
project(analysis)

set(CMAKE_BUILD_TYPE Release)

#----------------------------------------------------------------------------
# Find ROOT (required package)
#
find_package(ROOT REQUIRED COMPONENTS Geom EG RIO) 
include(${ROOT_USE_FILE})
message(STATUS "Set ROOT : ${ROOT_USE_FILE}")
message(STATUS "ROOT : ${ROOT_LIBRARIES}")
#----------------------------------------------------------------------------
# Find nlohmann_json (required package): used to read the official FASER GRL .json files
find_package( nlohmann_json REQUIRED )

#----------------------------------------------------------------------------
# Find yaml-cpp (required package): used to read the framework's YAML configs.
# Both are available in the LCG views (LCG_109: yaml-cpp 0.6.3).
# yaml-cpp < 0.8 exports the target 'yaml-cpp', >= 0.8 exports 'yaml-cpp::yaml-cpp'.
find_package( yaml-cpp REQUIRED )
if(TARGET yaml-cpp::yaml-cpp)
  set(YAML_CPP_TARGET yaml-cpp::yaml-cpp)
else()
  set(YAML_CPP_TARGET yaml-cpp)
endif()
message(STATUS "yaml-cpp : ${yaml-cpp_VERSION} (${YAML_CPP_TARGET})")

find_package(OpenMP REQUIRED)
find_package(ZLIB REQUIRED)
find_package(SQLite3 REQUIRED)
find_package(Threads REQUIRED)
find_library(ZSTD_LIBRARY NAMES zstd REQUIRED)
find_library(LZ4_LIBRARY NAMES lz4 REQUIRED)

# Portable strict IEEE-754 FP64 optimization flags (NEVER -ffast-math!)
set(STAGE222_STRICT_IEEE_CXX_FLAGS
    -O3
    -DNDEBUG
    -march=x86-64-v3
    -fno-math-errno
    -fno-trapping-math
)

#----------------------------------------------------------------------------
# Locate sources and headers for this project
#
include_directories(${PROJECT_SOURCE_DIR}/include 
                    ${ROOT_INCLUDE_DIR}
                    ${YAML_CPP_INCLUDE_DIR}
                    )

file(GLOB_RECURSE sources ${PROJECT_SOURCE_DIR}/source/*.cxx)
list(FILTER sources EXCLUDE REGEX ".*/timing_bkg_likelihood_native\\.cxx$")
list(FILTER sources EXCLUDE REGEX ".*/timing_calib_fit_native\\.cxx$")
list(FILTER sources EXCLUDE REGEX ".*/UnifiedEngineCore\\.cxx$")
list(FILTER sources EXCLUDE REGEX ".*/ConsumerT1T2\\.cxx$")
list(FILTER sources EXCLUDE REGEX ".*/ConsumerT4T5T6\\.cxx$")
list(FILTER sources EXCLUDE REGEX ".*/ConsumerVaultAndS0\\.cxx$")
file(GLOB_RECURSE headers ${PROJECT_SOURCE_DIR}/include/*.h)
file(GLOB_RECURSE configs RELATIVE ${PROJECT_SOURCE_DIR} config/*.yaml config/timing_calib/*.json)
file(GLOB_RECURSE definitions ${PROJECT_SOURCE_DIR}/include/RDFDefines.h)

#----------------------------------------------------------------------------
# Copy all configs to the build directory, i.e. the directory in which we
# build the analysis. This is so that we can run the executable directly because it
# relies on these scripts being in the current working directory.
#
# Enable config for out-of-source build
foreach(_file ${configs})
  configure_file(
    ${_file}
    ${PROJECT_BINARY_DIR}/${_file}
    COPYONLY
    )
    #message(STATUS "Copying ${_file} in ${PROJECT_BINARY_DIR}/${_file}")
endforeach()


#----------------------------------------------------------------------------
# Native C++17 / OpenMP shared libraries for WP2 likelihood & WP3 calibration
#
add_library(timing_bkg_likelihood SHARED
    ${PROJECT_SOURCE_DIR}/source/timing_bkg_likelihood_native.cxx
)
target_include_directories(timing_bkg_likelihood PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_compile_features(timing_bkg_likelihood PRIVATE cxx_std_17)
target_compile_options(timing_bkg_likelihood PRIVATE ${STAGE222_STRICT_IEEE_CXX_FLAGS})
target_link_libraries(timing_bkg_likelihood PRIVATE OpenMP::OpenMP_CXX)

add_library(timing_calib_fit SHARED
    ${PROJECT_SOURCE_DIR}/source/timing_calib_fit_native.cxx
)
target_include_directories(timing_calib_fit PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_compile_features(timing_calib_fit PRIVATE cxx_std_17)
target_compile_options(timing_calib_fit PRIVATE ${STAGE222_STRICT_IEEE_CXX_FLAGS})
target_link_libraries(timing_calib_fit PRIVATE OpenMP::OpenMP_CXX)

#----------------------------------------------------------------------------
# Standalone WP1 TimingCalibration unit & Schur-vs-Cholesky parity test binary
#
add_executable(test_timing_calibration_cpp
    ${PROJECT_SOURCE_DIR}/scripts/test_timing_calibration_cpp.cxx
    ${PROJECT_SOURCE_DIR}/source/TimingCalibration.cxx
)
target_include_directories(test_timing_calibration_cpp PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_compile_features(test_timing_calibration_cpp PRIVATE cxx_std_17)
target_compile_options(test_timing_calibration_cpp PRIVATE ${STAGE222_STRICT_IEEE_CXX_FLAGS})
target_link_libraries(test_timing_calibration_cpp PRIVATE nlohmann_json::nlohmann_json)

#----------------------------------------------------------------------------
# Analysis & scanner executables
#
add_executable(analysis analysis.cxx ${sources})

target_compile_definitions(analysis PRIVATE
    PROJECT_INCLUDE_DIR="${CMAKE_SOURCE_DIR}/include"
)

target_link_libraries(analysis
                      nlohmann_json::nlohmann_json
                      ${YAML_CPP_TARGET}
                      ${ROOT_LIBRARIES}
                      Threads::Threads
                      )

target_compile_features(analysis PRIVATE cxx_std_17)
target_compile_options(analysis PRIVATE ${STAGE222_STRICT_IEEE_CXX_FLAGS})

add_executable(timing_calib_scanner timing_calib_scanner.cxx ${sources})

target_compile_definitions(timing_calib_scanner PRIVATE
    PROJECT_INCLUDE_DIR="${CMAKE_SOURCE_DIR}/include"
)

target_link_libraries(timing_calib_scanner
                      nlohmann_json::nlohmann_json
                      ${YAML_CPP_TARGET}
                      ${ROOT_LIBRARIES}
                      Threads::Threads
                      )

target_compile_features(timing_calib_scanner PRIVATE cxx_std_17)
target_compile_options(timing_calib_scanner PRIVATE ${STAGE222_STRICT_IEEE_CXX_FLAGS})

add_executable(mc_timing_scanner mc_timing_scanner.cxx ${sources})

target_compile_definitions(mc_timing_scanner PRIVATE
    PROJECT_INCLUDE_DIR="${CMAKE_SOURCE_DIR}/include"
)

target_link_libraries(mc_timing_scanner
                      nlohmann_json::nlohmann_json
                      ${YAML_CPP_TARGET}
                      ${ROOT_LIBRARIES}
                      Threads::Threads
                      )

target_compile_features(mc_timing_scanner PRIVATE cxx_std_17)
target_compile_options(mc_timing_scanner PRIVATE ${STAGE222_STRICT_IEEE_CXX_FLAGS})

add_executable(t4_bkg_scanner t4_bkg_scanner.cxx ${sources})

target_compile_definitions(t4_bkg_scanner PRIVATE
    PROJECT_INCLUDE_DIR="${CMAKE_SOURCE_DIR}/include"
)

target_link_libraries(t4_bkg_scanner
                      nlohmann_json::nlohmann_json
                      ${YAML_CPP_TARGET}
                      ${ROOT_LIBRARIES}
                      Threads::Threads
                      )

target_compile_features(t4_bkg_scanner PRIVATE cxx_std_17)
target_compile_options(t4_bkg_scanner PRIVATE ${STAGE222_STRICT_IEEE_CXX_FLAGS})

add_executable(t5_scanner t5_scanner.cxx ${sources})

target_compile_definitions(t5_scanner PRIVATE
    PROJECT_INCLUDE_DIR="${CMAKE_SOURCE_DIR}/include"
)

target_link_libraries(t5_scanner
                      nlohmann_json::nlohmann_json
                      ${YAML_CPP_TARGET}
                      ${ROOT_LIBRARIES}
                      Threads::Threads
                      )

target_compile_features(t5_scanner PRIVATE cxx_std_17)
target_compile_options(t5_scanner PRIVATE ${STAGE222_STRICT_IEEE_CXX_FLAGS})

add_executable(t6_scanner t6_scanner.cxx ${sources})

target_compile_definitions(t6_scanner PRIVATE
    PROJECT_INCLUDE_DIR="${CMAKE_SOURCE_DIR}/include"
)

target_link_libraries(t6_scanner
                      nlohmann_json::nlohmann_json
                      ${YAML_CPP_TARGET}
                      ${ROOT_LIBRARIES}
                      Threads::Threads
                      )

target_compile_features(t6_scanner PRIVATE cxx_std_17)
target_compile_options(t6_scanner PRIVATE ${STAGE222_STRICT_IEEE_CXX_FLAGS})

add_executable(raw_reduced_charge_dumper raw_reduced_charge_dumper.cxx)

target_link_libraries(raw_reduced_charge_dumper PRIVATE
                      ${ROOT_LIBRARIES}
                      ${ZSTD_LIBRARY}
                      ${LZ4_LIBRARY}
                      ZLIB::ZLIB
                      SQLite::SQLite3
                      Threads::Threads
                      )

target_compile_features(raw_reduced_charge_dumper PRIVATE cxx_std_17)
target_compile_options(raw_reduced_charge_dumper PRIVATE ${STAGE222_STRICT_IEEE_CXX_FLAGS})

#----------------------------------------------------------------------------
# WP5 Unified Fused Single-Pass Timing Engine & Run3PhysicsVault Builder/Replay
#
add_executable(unified_timing_engine
    unified_timing_engine.cxx
    ${PROJECT_SOURCE_DIR}/source/UnifiedEngineCore.cxx
    ${PROJECT_SOURCE_DIR}/source/ConsumerT1T2.cxx
    ${PROJECT_SOURCE_DIR}/source/ConsumerT4T5T6.cxx
    ${PROJECT_SOURCE_DIR}/source/ConsumerVaultAndS0.cxx
    ${PROJECT_SOURCE_DIR}/source/TimingCalibration.cxx
    ${PROJECT_SOURCE_DIR}/source/GRLUtitls.cxx
    ${PROJECT_SOURCE_DIR}/source/ConfigUtils.cxx
)

target_compile_definitions(unified_timing_engine PRIVATE
    PROJECT_INCLUDE_DIR="${CMAKE_SOURCE_DIR}/include"
)

target_link_libraries(unified_timing_engine PRIVATE
                      nlohmann_json::nlohmann_json
                      ${YAML_CPP_TARGET}
                      ${ROOT_LIBRARIES}
                      Threads::Threads
                      )

target_compile_features(unified_timing_engine PRIVATE cxx_std_17)
target_compile_options(unified_timing_engine PRIVATE ${STAGE222_STRICT_IEEE_CXX_FLAGS})

#----------------------------------------------------------------------------
# Install the executables and shared libraries under CMAKE_INSTALL_PREFIX
#
install(TARGETS analysis timing_calib_scanner mc_timing_scanner t4_bkg_scanner t5_scanner t6_scanner raw_reduced_charge_dumper test_timing_calibration_cpp unified_timing_engine DESTINATION bin)
install(TARGETS timing_bkg_likelihood timing_calib_fit DESTINATION lib)

#----------------------------------------------------------------------------
# Stage 223 WP-BDT Tier-1 Vault No-RedQ Extractor & Tier-2 Full-PHYS Pilot
#
add_executable(s223_vault_noredq_extractor
    s223_vault_noredq_extractor.cxx
    ${PROJECT_SOURCE_DIR}/source/TimingCalibration.cxx
    ${PROJECT_SOURCE_DIR}/source/GRLUtitls.cxx
    ${PROJECT_SOURCE_DIR}/source/ConfigUtils.cxx
)

target_compile_definitions(s223_vault_noredq_extractor PRIVATE
    PROJECT_INCLUDE_DIR="${CMAKE_SOURCE_DIR}/include"
)

target_link_libraries(s223_vault_noredq_extractor PRIVATE
                      nlohmann_json::nlohmann_json
                      ${YAML_CPP_TARGET}
                      ${ROOT_LIBRARIES}
                      Threads::Threads
                      )

target_compile_features(s223_vault_noredq_extractor PRIVATE cxx_std_17)
target_compile_options(s223_vault_noredq_extractor PRIVATE ${STAGE222_STRICT_IEEE_CXX_FLAGS})

add_executable(s223_tier2_phys_pilot
    s223_tier2_phys_pilot.cxx
    ${PROJECT_SOURCE_DIR}/source/TimingCalibration.cxx
    ${PROJECT_SOURCE_DIR}/source/GRLUtitls.cxx
    ${PROJECT_SOURCE_DIR}/source/ConfigUtils.cxx
)

target_compile_definitions(s223_tier2_phys_pilot PRIVATE
    PROJECT_INCLUDE_DIR="${CMAKE_SOURCE_DIR}/include"
)

target_link_libraries(s223_tier2_phys_pilot PRIVATE
                      nlohmann_json::nlohmann_json
                      ${YAML_CPP_TARGET}
                      ${ROOT_LIBRARIES}
                      Threads::Threads
                      )

target_compile_features(s223_tier2_phys_pilot PRIVATE cxx_std_17)
target_compile_options(s223_tier2_phys_pilot PRIVATE ${STAGE222_STRICT_IEEE_CXX_FLAGS})

install(TARGETS s223_vault_noredq_extractor s223_tier2_phys_pilot DESTINATION bin)
