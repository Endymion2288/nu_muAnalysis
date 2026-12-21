#!/usr/bin/env bash
# Stage 231 — Standalone Single-Core (-j 1) Env A (LCG_109) C++17 Build Script
# Compiles:
#   1. build_s231/s231_data_unbiased_locator
#   2. build_s231/s231_fast_soa_builder
#   3. build_s231/s231_xaod_target_indexer
#   4. build_s231/test_s231_cpp_blinding
#
# Strict invariants:
#   - Does NOT modify CMakeLists.txt or any existing build directory.
#   - Strictly single-core (-j 1, all BLAS/OMP/Numba threads pinned to 1).
#   - Strict IEEE-754 FP64/FP32 flags (NEVER -ffast-math).
#   - Uniform ROOT_CFLAGS ABI across TimingCalibration.o and ROOT-linked binaries.

set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMBA_NUM_THREADS=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
FW_DIR="${REPO_ROOT}/AnalysisZipFramework"
BUILD_DIR="${REPO_ROOT}/build_s231"
LCG_VIEW_DIR="/cvmfs/sft.cern.ch/lcg/views/LCG_109/x86_64-el9-gcc15-opt"

echo "[build_s231_cpp] Setting up Env A (LCG_109)..."
unset COMPILER
set +euo pipefail
# shellcheck disable=SC1091
source "${LCG_VIEW_DIR}/setup.sh" || exit 1
set -euo pipefail

mkdir -p "${BUILD_DIR}"

CXX_BIN="${CXX:-g++}"
ROOT_CFLAGS="$(root-config --cflags)"
ROOT_LIBS="$(root-config --libs)"

# Strict IEEE-754 optimization flags matching CMakeLists.txt (ZERO -ffast-math!)
BASE_FLAGS=(
    -O3
    -DNDEBUG
    -march=x86-64-v3
    -fno-math-errno
    -fno-trapping-math
    -Wall
    -Wextra
    "-I${FW_DIR}/include"
    "-isystem" "${LCG_VIEW_DIR}/include"
)

echo "[build_s231_cpp] Step 1/5: Compiling TimingCalibration.cxx -> build_s231/TimingCalibration.o (ROOT ABI)"
# shellcheck disable=SC2086
"${CXX_BIN}" "${BASE_FLAGS[@]}" ${ROOT_CFLAGS} -c "${FW_DIR}/source/TimingCalibration.cxx" \
    -o "${BUILD_DIR}/TimingCalibration.o"

echo "[build_s231_cpp] Step 2/5: Compiling s231_data_unbiased_locator"
# shellcheck disable=SC2086
"${CXX_BIN}" "${BASE_FLAGS[@]}" ${ROOT_CFLAGS} \
    "${FW_DIR}/s231_data_unbiased_locator.cxx" \
    "${BUILD_DIR}/TimingCalibration.o" \
    ${ROOT_LIBS} \
    -o "${BUILD_DIR}/s231_data_unbiased_locator"

echo "[build_s231_cpp] Step 3/5: Compiling s231_fast_soa_builder"
# shellcheck disable=SC2086
"${CXX_BIN}" "${BASE_FLAGS[@]}" ${ROOT_CFLAGS} \
    "${FW_DIR}/s231_fast_soa_builder.cxx" \
    "${BUILD_DIR}/TimingCalibration.o" \
    ${ROOT_LIBS} \
    -o "${BUILD_DIR}/s231_fast_soa_builder"

echo "[build_s231_cpp] Step 4/5: Compiling s231_xaod_target_indexer"
# shellcheck disable=SC2086
"${CXX_BIN}" "${BASE_FLAGS[@]}" ${ROOT_CFLAGS} \
    "${FW_DIR}/s231_xaod_target_indexer.cxx" \
    ${ROOT_LIBS} \
    -o "${BUILD_DIR}/s231_xaod_target_indexer"

echo "[build_s231_cpp] Step 5/5: Generating and compiling test_s231_cpp_blinding (-std=c++17)"
cat > "${BUILD_DIR}/test_s231_cpp_blinding.cxx" << 'EOF'
#include "S231NoRedQBlindingGuard.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr float kNaNF = std::numeric_limits<float>::quiet_NaN();

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        throw std::runtime_error("Blinding test failed: " + msg);
    }
    std::cout << "[PASS] " << msg << "\n";
}

S231Blinding::EventInput makeBase2526(uint32_t run) {
    S231Blinding::EventInput ev{};
    ev.isMC = false;
    ev.isCosmic = false;
    ev.run = run;
    ev.distColl = 0;
    ev.tap = 8u;
    ev.inputBits = 0x8u;
    ev.deadVetoNuHv = false;
    ev.vn0RawCharge = 0.0f;
    ev.vn1RawCharge = 0.0f;
    ev.vn0Status = 0;
    ev.vn1Status = 0;
    ev.views[0].valid = true;
    ev.views[0].longTracks = 1;
    ev.views[0].pz0GeV = 250.0;
    ev.views[0].rMaxS123Mm = 60.0;
    ev.views[0].rMaxAllMm = 62.0;
    ev.views[0].rIftMm = 55.0;
    ev.views[0].rVnMm = 50.0;
    ev.views[0].thetaMrad = 8.0;
    ev.views[0].hasCalibratedTime = true;
    ev.views[0].validDownRef = true;
    ev.views[0].validVn0Cal = true;
    ev.views[0].validVn1Cal = true;
    ev.views[0].dt0Ns = 0.0;
    ev.views[0].dt1Ns = 0.0;
    return ev;
}

} // namespace

int main() {
    using namespace S231Blinding;
    BlindingAuditCounters ctr{};

    // 0. Fail-closed on invalid/unset run == 0 (default EventInput{} MUST be blinded!)
    {
        EventInput defEv{};
        const auto d = evaluateAndAudit(defEv, ctr);
        check(d.blinded && d.reason == BlockReason::InvalidRunZero,
              "Default EventInput{} (run==0) fails CLOSED");
        BlindingAuditCounters zeroCtr{};
        check(!verifyStoredRowSafe(false, 0u, kFlagIsColl | kFlagIsW1Prompt2H, nullptr, zeroCtr) &&
              zeroCtr.blindingLeakedData2526 == 1ULL,
              "verifyStoredRowSafe rejects real Data with run==0");
    }

    // 1. Hard -3564 BCID sentinel guard (including INT32_MIN overflow safety)
    for (int32_t dc : {-3564, 3564, -9999, std::numeric_limits<int32_t>::min()}) {
        auto ev = makeBase2526(19878u);
        ev.distColl = dc;
        ev.vn0RawCharge = 80.0f;
        ev.vn1RawCharge = 80.0f;
        const auto d = evaluateAndAudit(ev, ctr);
        check(d.badBcid3564 && d.blinded && !d.isColl && !d.isNonCollValid,
              "Bad BCID sentinel dc=" + std::to_string(dc) + " hard-rejected");
    }

    // 2. Adjacent BCID (+1 / -1) fail-closed on 2025-2026
    for (int32_t dc : {-1, 1}) {
        auto ev = makeBase2526(22132u);
        ev.distColl = dc;
        const auto d = evaluateAndAudit(ev, ctr);
        check(d.blinded && !d.isColl && !d.isNonCollValid,
              "Adjacent BCID dc=" + std::to_string(dc) + " fail-closed on 2026");
    }

    // 3. Exact 17230 / 17231 boundary & run 8248 check
    {
        auto ev17230 = makeBase2526(17230u);
        const auto d0 = evaluateAndAudit(ev17230, ctr);
        check(!d0.blinded, "Exact boundary run 17230 unblinded");

        auto ev17231 = makeBase2526(17231u);
        const auto d1 = evaluateAndAudit(ev17231, ctr);
        check(d1.blinded && d1.inUnionEmax, "Exact boundary run 17231 strictly blinded");

        check(kRun8248Excluded == 8248u, "Run 8248 constant locked");
        auto ev8248 = makeBase2526(8248u);
        const auto d8 = evaluateAndAudit(ev8248, ctr);
        check(!d8.blinded, "Run 8248 <= 17230 handled without blinding crash (excluded in locator)");
    }

    // 4. Synthetic 2025/2026 SR events: Zone A, [9.6,30) transition, delayed Zone B, 0-track colliding, dead HV 20667
    for (uint32_t run : {19878u, 22132u}) {
        {
            auto ev = makeBase2526(run);
            ev.vn0RawCharge = 3.0f; ev.vn1RawCharge = 2.0f;
            const auto d = evaluateAndAudit(ev, ctr);
            check(d.blinded && d.inUnionEmax, "Zone-A quiet blocked on run " + std::to_string(run));
        }
        {
            auto ev = makeBase2526(run);
            ev.vn0RawCharge = 18.0f; ev.vn1RawCharge = 15.0f;
            const auto d = evaluateAndAudit(ev, ctr);
            check(d.blinded && d.inUnionEmax, "[9.6,30) pC transition blocked on run " + std::to_string(run));
        }
        {
            auto ev = makeBase2526(run);
            ev.vn0RawCharge = 85.0f; ev.vn1RawCharge = 90.0f;
            ev.views[0].dt0Ns = 4.2; ev.views[0].dt1Ns = 4.5;
            const auto d = evaluateAndAudit(ev, ctr);
            check(d.blinded && d.inUnionEmax, "Delayed Zone-B blocked on run " + std::to_string(run));
        }
        {
            auto ev = makeBase2526(run);
            ev.vn0RawCharge = 35.0f; ev.vn1RawCharge = 35.0f;
            ev.views[0].hasCalibratedTime = false;
            ev.views[0].rawDelay0Ns = 0.0; ev.views[0].rawDelay1Ns = 0.0;
            const auto d = evaluateAndAudit(ev, ctr);
            check(d.blinded, "Uncalibrated 35 pC blocked fail-closed on run " + std::to_string(run));
        }
        {
            auto ev = makeBase2526(run);
            ev.views[0] = TrackView{};
            ev.vn0RawCharge = 100.0f; ev.vn1RawCharge = 100.0f;
            const auto d = evaluateAndAudit(ev, ctr);
            check(d.blinded && d.inUnionEmax, "0-track colliding blocked on run " + std::to_string(run));
        }
    }
    // Dead VetoNu HV run 20667 blocks W1/W2 inside E_max
    {
        auto ev = makeBase2526(20667u);
        ev.vn0RawCharge = 80.0f; ev.vn1RawCharge = 80.0f;
        ev.views[0].dt0Ns = 0.0; ev.views[0].dt1Ns = 0.0;
        const auto d = evaluateAndAudit(ev, ctr);
        check(d.blinded && !d.isW1Prompt2H && !d.isW2NegMirror,
              "Dead VetoNu HV run 20667 forces W1/W2 false and blocks inside E_max");
    }

    // 5. Multi-view union across ALL 3 views {4ST=[0], Rot3ST=[1], Orig3ST=[2]}
    {
        auto ev = makeBase2526(22132u);
        ev.views[1] = ev.views[0];
        ev.views[1].pz0GeV = 50.0;  // Rot3ST looks like CR-LowPz
        ev.views[0].pz0GeV = 180.0; // 4ST is inside E_max
        const auto d = evaluateAndAudit(ev, ctr);
        check(d.blinded && d.inUnionEmax && !d.isCrLowPzLt70, "Union E_max blocks 3ST-LowPz / 4ST-SR split");
    }
    {
        auto ev = makeBase2526(22132u);
        ev.views[0].pz0GeV = 50.0;  // 4ST looks like CR-LowPz
        ev.views[1] = ev.views[0];
        ev.views[1].pz0GeV = 55.0;  // Rot3ST looks like CR-LowPz
        ev.views[2] = ev.views[0];
        ev.views[2].pz0GeV = 190.0; // Orig3ST (views[2]) is inside E_max!
        const auto d = evaluateAndAudit(ev, ctr);
        check(d.blinded && d.inUnionEmax && !d.isCrLowPzLt70, "Union E_max blocks 3rd view Orig3ST inside SR");
    }
    {
        auto ev = makeBase2526(22132u);
        ev.views[0].rMaxS123Mm = 112.0;
        ev.views[0].rMaxAllMm = 95.0; // rMaxAllMm inside 105 mm -> NOT VR1/VR2!
        const auto d = evaluateAndAudit(ev, ctr);
        check(d.blinded && d.inUnionEmax && !d.isVr12Outer, "rMaxS123>105 with rMaxAll<=105 stays inside E_max");
    }
    {
        auto ev = makeBase2526(22132u);
        ev.views[0].rIftMm = 120.0; // Inside E_max (<130 mm)
        const auto d = evaluateAndAudit(ev, ctr);
        check(d.blinded && d.inUnionEmax, "r_IFT=120 mm stays inside E_max (<130 mm) and is blocked");
    }

    // 6. Non-vacuous 999999 / NaN sentinel tests across EVERY coordinate & charge
    {
        auto ev = makeBase2526(19878u);
        ev.views[0].rMaxS123Mm = 999999.0;
        ev.views[0].rMaxAllMm = 999999.0;
        const auto d = evaluateAndAudit(ev, ctr);
        check(d.blinded && d.inUnionEmax && !d.isVr12Outer,
              "Non-vacuous 999999 sentinel on BOTH rMaxS123 & rMaxAll fails closed");
    }
    {
        auto ev = makeBase2526(19878u);
        ev.views[0].rIftMm = 999999.0;
        ev.views[0].rVnMm = 999999.0;
        ev.views[0].thetaMrad = 999999.0;
        const auto d = evaluateAndAudit(ev, ctr);
        check(d.blinded && d.inUnionEmax, "999999 sentinel on rIft/rVn/theta fails closed");
    }
    {
        auto ev = makeBase2526(19878u);
        ev.views[0].pz0GeV = kNaN;
        const auto d = evaluateAndAudit(ev, ctr);
        check(d.blinded && d.inUnionEmax, "NaN pz0 fails closed");
    }

    // 7. W2 Neg-Mirror & W3 VetoGm strict fail-closed checks
    {
        // NaN second-layer charge in W2 MUST be blocked!
        auto ev = makeBase2526(19878u);
        ev.vn0RawCharge = 60.0f; ev.vn1RawCharge = kNaNF;
        ev.views[0].dt0Ns = -6.0; ev.views[0].dt1Ns = 0.0;
        const auto d = evaluateAndAudit(ev, ctr);
        check(d.blinded && !d.isW2NegMirror, "W2 with NaN second-layer charge blocked fail-closed");
    }
    {
        // Uncalibrated W2 -> blocked
        auto ev = makeBase2526(19878u);
        ev.vn0RawCharge = 60.0f; ev.vn1RawCharge = 60.0f;
        ev.views[0].hasCalibratedTime = false;
        ev.views[0].rawDelay0Ns = -8.0; ev.views[0].rawDelay1Ns = -8.0;
        const auto d = evaluateAndAudit(ev, ctr);
        check(d.blinded && !d.isW2NegMirror, "Uncalibrated W2 Neg-Mirror fail-closed blocked");
    }
    {
        // Calibrated W2 with delayed second layer (+3.0 ns) -> blocked!
        auto ev = makeBase2526(19878u);
        ev.vn0RawCharge = 60.0f; ev.vn1RawCharge = 60.0f;
        ev.views[0].dt0Ns = -6.0; ev.views[0].dt1Ns = 3.0;
        const auto d = evaluateAndAudit(ev, ctr);
        check(d.blinded && !d.isW2NegMirror, "W2 with delayed second layer blocked");
    }
    {
        // Valid calibrated W2 Neg-Mirror -> allowed!
        auto ev = makeBase2526(19878u);
        ev.vn0RawCharge = 55.0f; ev.vn1RawCharge = 25.0f;
        ev.views[0].dt0Ns = -6.5; ev.views[0].dt1Ns = 0.3;
        const auto d = evaluateAndAudit(ev, ctr);
        check(!d.blinded && d.isW2NegMirror, "Valid calibrated W2 Neg-Mirror allowed");
        check(verifyStoredRowSafe(false, 19878u, kFlagIsColl | d.crFlagsMask, &d, ctr), "W2 stored-row safe");
    }
    {
        // W3 VetoGm uncalibrated -> fails closed (isW3VetoGmPrompt == false)
        auto ev = makeBase2526(19878u);
        ev.views[0].pz0GeV = 50.0;
        ev.hasVetoGm = true; ev.gm0Status = 0; ev.gm1Status = 0;
        ev.gm0RawCharge = 80.0f; ev.gm1RawCharge = 80.0f;
        ev.gmTimingValid = false;
        const auto d = evaluateAndAudit(ev, ctr);
        check(!d.isW3VetoGmPrompt, "Uncalibrated W3 VetoGm fails closed (isW3VetoGmPrompt==false)");

        ev.gmTimingValid = true; ev.gm0DtNs = 0.5; ev.gm1DtNs = -0.4;
        const auto dCal = evaluateAndAudit(ev, ctr);
        check(!dCal.blinded && dCal.isW3VetoGmPrompt, "Calibrated W3 VetoGm prompt outside E_max allowed");
    }

    // 8. Verified Non-Blind CRs allowed on 2025/2026
    {
        auto ev = makeBase2526(22132u);
        ev.vn0RawCharge = 65.0f; ev.vn1RawCharge = 70.0f;
        ev.views[0].dt0Ns = 0.2; ev.views[0].dt1Ns = -0.3;
        const auto d = evaluateAndAudit(ev, ctr);
        check(!d.blinded && d.isW1Prompt2H, "W1 Prompt 2H allowed on 2026");
        check(verifyStoredRowSafe(false, 22132u, kFlagIsColl | d.crFlagsMask, &d, ctr), "W1 stored-row safe");
    }
    {
        auto ev = makeBase2526(19878u);
        ev.views[0].pz0GeV = 55.0;
        const auto d = evaluateAndAudit(ev, ctr);
        check(!d.blinded && d.isCrLowPzLt70 && !d.inUnionEmax, "CR-LowPz (<70 GeV) allowed on 2025");
        check(verifyStoredRowSafe(false, 19878u, kFlagIsColl | d.crFlagsMask, &d, ctr), "CR-LowPz stored-row safe");
    }
    {
        auto ev = makeBase2526(22132u);
        ev.views[0].rMaxS123Mm = 112.0; ev.views[0].rMaxAllMm = 112.0;
        const auto d = evaluateAndAudit(ev, ctr);
        check(!d.blinded && d.isVr12Outer && !d.inUnionEmax, "VR1/VR2 (>105 mm both) allowed on 2026");
        check(verifyStoredRowSafe(false, 22132u, kFlagIsColl | d.crFlagsMask, &d, ctr), "VR1/VR2 stored-row safe");
    }
    {
        auto ev = makeBase2526(22132u);
        ev.distColl = 12;
        const auto d = evaluateAndAudit(ev, ctr);
        check(!d.blinded && d.isNonCollValid && !d.isColl, "NonColl valid (dc=12) allowed on 2026");
        check(verifyStoredRowSafe(false, 22132u, d.crFlagsMask, &d, ctr), "NonColl stored-row safe");
    }

    // 9. TAP == 16 vs inputBits & 16 and p0013 repair (explicitly excluding 2025/p0014 runs 19878 & 20012!)
    check(isPureRandomTrigger(16u) && !isPureRandomTrigger(24u) && hasRandomTriggerBit(24u),
          "TAP == 16 vs TAP & 16 distinction");
    check(isPassPhysTrigger(16u), "inputBits & 16 is a physics trigger bit, NOT random trigger");
    check(isBrokenPsP0013Run(19413u) && isBrokenPsP0013Run(20000u) &&
          !isBrokenPsP0013Run(19878u) && !isBrokenPsP0013Run(20012u) && !isBrokenPsP0013Run(22132u),
          "isBrokenPsP0013Run excludes p0014 runs 19878 and 20012");
    const float psRep = computeEffectivePreshowerCharge(isBrokenPsP0013Run(20000u), -1.0f, 100.0f);
    check(std::abs(psRep - 92.8f) < 1e-4f, "p0013 Preshower 0.928 * raw repair on run 20000");
    const float psP14 = computeEffectivePreshowerCharge(isBrokenPsP0013Run(19878u), 12.5f, 100.0f);
    check(std::abs(psP14 - 12.5f) < 1e-4f, "p0014 run 19878 keeps fitted charge");

    check(ctr.blindingLeakedData2526 == 0ULL, "Zero blinding leaks across all allowed CR cases");

    // 10. Negative tests on verifyStoredRowSafe (synthetic leaks, dead HV + W1/W2, contradictory flags, MC bit on Data)
    {
        BlindingAuditCounters lc{};
        check(!verifyStoredRowSafe(false, 19878u, kFlagIsColl | kFlagInUnionEmax, nullptr, lc) &&
              lc.blindingLeakedData2526 == 1ULL, "verifyStoredRowSafe catches synthetic 2025 SR leak");
        check(!verifyStoredRowSafe(false, 20667u, kFlagIsColl | kFlagIsW1Prompt2H, nullptr, lc) &&
              lc.blindingLeakedData2526 == 2ULL, "verifyStoredRowSafe catches dead HV 20667 + W1");
        check(!verifyStoredRowSafe(false, 22132u, kFlagIsColl | kFlagIsNonCollValid, nullptr, lc) &&
              lc.blindingLeakedData2526 == 3ULL, "verifyStoredRowSafe catches contradictory isColl && isNonColl");
        check(!verifyStoredRowSafe(false, 22132u, kFlagIsMC | kFlagIsColl | kFlagIsW1Prompt2H, nullptr, lc) &&
              lc.blindingLeakedData2526 == 4ULL, "verifyStoredRowSafe catches kFlagIsMC set on real Data");
    }

    std::cout << "[test_s231_cpp_blinding] ALL TESTS PASSED! (checked_2526="
              << ctr.nCheckedData2526 << ", blocked_2526=" << ctr.nBlockedData2526
              << ", allowed_cr_2526=" << ctr.nAllowedCrData2526 << ")\n";
    return 0;
}
EOF

"${CXX_BIN}" -std=c++17 "${BASE_FLAGS[@]}" \
    "${BUILD_DIR}/test_s231_cpp_blinding.cxx" \
    -o "${BUILD_DIR}/test_s231_cpp_blinding"

echo "[build_s231_cpp] SUCCESS: built binaries in ${BUILD_DIR}/"
ls -lh "${BUILD_DIR}/s231_data_unbiased_locator" \
       "${BUILD_DIR}/s231_fast_soa_builder" \
       "${BUILD_DIR}/s231_xaod_target_indexer" \
       "${BUILD_DIR}/test_s231_cpp_blinding"
