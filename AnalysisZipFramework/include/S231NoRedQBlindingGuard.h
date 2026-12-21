#ifndef S231_NO_REDQ_BLINDING_GUARD_H
#define S231_NO_REDQ_BLINDING_GUARD_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>

namespace S231Blinding {

inline constexpr const char* kGuardVersion = "NoRedQBlindingGuard-v3.0";
inline constexpr int kGuardVersionMajor = 3;
inline constexpr int kGuardVersionMinor = 0;

// Canonical Run 3 run-number boundaries (PRD-2 unblinded: 2022-2024 1..17230; 2025-2026 > 17230 strictly blinded)
inline constexpr uint32_t kUnblindedMaxRun = 17230u;
inline constexpr uint32_t kRun8248Excluded = 8248u;
inline constexpr uint32_t kCaloNuRunMin = 15821u;
inline constexpr uint32_t kCaloNuRunMax = 16924u;
inline constexpr uint32_t kP0013RunMin = 19413u;
inline constexpr uint32_t kP0013RunMax = 20142u;
inline constexpr int32_t kBadBcidSentinelAbs = 3564;

// p0013 broken Preshower fitted-charge repair scale (0.928 * raw_charge)
inline constexpr float kPreshowerScaleP0013 = 0.928f;

// Frozen NoRedQBlindingGuard v3.0 thresholds (100% parity between C++ and Python worker guard)
inline constexpr double kSentinelCoordAbsMax = 1.0e5;       // NtupleDumperAlg 999999.0 sentinel
inline constexpr double kCrLowPzMaxGeV = 70.0;              // Verified CR-LowPz strictly < 70 GeV across ALL views
inline constexpr double kVr12OuterMinRMaxMm = 105.0;        // Verified VR1/VR2 strictly r_max > 105 mm across ALL views
inline constexpr double kVr12OuterMaxRMaxMm = 500.0;        // Upper physical sanity bound (rejects sentinels)
inline constexpr double kEmaxRiftMaxMm = 130.0;             // Strictly outside Stage 226 r_IFT < 117 mm & E_max 118 mm
inline constexpr double kEmaxRvnMaxMm = 150.0;              // Strictly outside SR r_vn < 120 mm (30 mm margin)
inline constexpr double kEmaxThetaMaxMrad = 55.0;           // Strictly outside SR theta < 25 mrad (30 mrad margin)

inline constexpr float kVnW1CalMinRawChargePC = 30.0f;      // Calibrated W1 Prompt 2H: BOTH layers >= 30 pC
inline constexpr float kVnW1UncalMinRawChargePC = 40.0f;    // Uncalibrated W1 Prompt 2H: BOTH layers >= 40 pC (s227 parity)
inline constexpr float kVnW2MinRawChargePC = 30.0f;         // Calibrated W2 Neg-Mirror: max(q0,q1) >= 30 pC + both finite & valid timing
inline constexpr float kVetoGmPromptMinRawChargePC = 30.0f; // W3 VetoGm prompt 2-layer threshold

inline constexpr double kPromptDtAbsMaxNs = 1.5;            // W1 calibrated prompt: |dt0| <= 1.5 && |dt1| <= 1.5 ns
inline constexpr double kPreCalRawDelayMinNs = -2.5;        // W1 uncalibrated raw delay lower bound [ns]
inline constexpr double kPreCalRawDelayMaxNs = 0.5;         // W1 uncalibrated raw delay upper bound [ns]
inline constexpr double kNegMirrorDtMinNs = -140.0;         // W2 neg-mirror lower bound [ns]
inline constexpr double kNegMirrorDtTriggerNs = -1.8;       // W2 requires min(dt0, dt1) < -1.8 ns (s227 parity)
inline constexpr double kNegMirrorDtMaxNs = 1.5;            // W2 requires max(dt0, dt1) <= +1.5 ns (zero delayed hits)
inline constexpr double kVetoGmPromptDtAbsMaxNs = 4.5;      // W3 VetoGm calibrated prompt window (s227 parity)

// Exact Calypso xAOD::WaveformStatus bit masks
inline constexpr uint32_t kWaveBitOverflow = 1u << 2;
inline constexpr uint32_t kWaveBitBaselineFailed = 1u << 3;
inline constexpr uint32_t kWaveBitClockInvalid = 1u << 6;
inline constexpr uint32_t kWaveBitMissing = 1u << 7;
inline constexpr uint32_t kWaveBitInvalid = 1u << 8;
inline constexpr uint32_t kWaveBitTimingShifted = 1u << 9;
inline constexpr uint32_t kWaveKnownMask = (1u << 10) - 1u;
inline constexpr uint32_t kWaveChargeFatalMask =
    kWaveBitBaselineFailed | kWaveBitClockInvalid | kWaveBitMissing | kWaveBitInvalid;

// Schema 23101 `flags_s231` bit layout (arch_plan_stage231.md Section 3.2 Block 2)
inline constexpr uint32_t kFlagIsMC             = 1u << 0;
inline constexpr uint32_t kFlagIsColl           = 1u << 1;  // !BAD_BCID_3564 && dist_coll == 0
inline constexpr uint32_t kFlagPassPhysTrig     = 1u << 2;  // (input_bits & 0x78) != 0
inline constexpr uint32_t kFlagIsRandomOnly     = 1u << 3;  // tap == 16 (NEVER input_bits & 16!)
inline constexpr uint32_t kFlagDeadVnHv         = 1u << 4;
inline constexpr uint32_t kFlagIsCaloNu         = 1u << 5;
inline constexpr uint32_t kFlagIsP0013          = 1u << 6;
inline constexpr uint32_t kFlagHasVetoGm        = 1u << 7;
inline constexpr uint32_t kFlagHasOrig3ST       = 1u << 8;
inline constexpr uint32_t kFlagHas4R16          = 1u << 9;
inline constexpr uint32_t kFlagHas3R16          = 1u << 10;
inline constexpr uint32_t kFlagDownValid4ST     = 1u << 11;
inline constexpr uint32_t kFlagDownValid3ST     = 1u << 12;
inline constexpr uint32_t kFlagVn0CalValid4ST   = 1u << 13;
inline constexpr uint32_t kFlagVn1CalValid4ST   = 1u << 14;
inline constexpr uint32_t kFlagIsW1Prompt2H     = 1u << 15;
inline constexpr uint32_t kFlagIsW2NegMirror    = 1u << 16;
inline constexpr uint32_t kFlagIsW3VetoGmPrompt = 1u << 17;
inline constexpr uint32_t kFlagIsCrLowPzLt70    = 1u << 18;
inline constexpr uint32_t kFlagIsVr12Outer      = 1u << 19;
inline constexpr uint32_t kFlagIsNonCollValid   = 1u << 20; // !BAD_BCID_3564 && abs(dist_coll) > 1
inline constexpr uint32_t kFlagInUnionEmax      = 1u << 21;
inline constexpr uint32_t kFlagBadBcid3564      = 1u << 31;

// Trigger bit definitions (official NtupleDumperAlg / cuts.yaml)
inline constexpr uint32_t kPhysInputBitsMask = 0x78u; // 0x8 | 0x10 | 0x20 | 0x40
inline constexpr uint32_t kTapRandomBit      = 16u;   // TAP == 16 pure random trigger

inline bool isDeadVetoNuHvRun(uint32_t run) noexcept {
    return run == 20667u || run == 20668u || run == 20675u || run == 20677u;
}

/**
 * Identifies 2025/p0013 runs with broken fitted Preshower charge.
 * Explicitly excludes 2025/p0014 runs 19878 and 20012 (broken_ps_p0013: false in run3_timing_manifest.json).
 */
inline bool isBrokenPsP0013Run(uint32_t run) noexcept {
    return (run >= kP0013RunMin && run <= kP0013RunMax) &&
           (run != 19878u) && (run != 20012u);
}

inline bool isCaloNuRun(uint32_t run) noexcept {
    return run >= kCaloNuRunMin && run <= kCaloNuRunMax;
}

/**
 * Hard -3564 BCID sentinel guard (Gate A3):
 * MUST be checked BEFORE any colliding, non-colliding, or random-trigger accounting.
 * Uses int64_t before std::abs to avoid INT32_MIN signed overflow UB.
 */
inline bool isBadBcidSentinel(int32_t distColl) noexcept {
    const int64_t ad = std::abs(static_cast<int64_t>(distColl));
    return ad >= static_cast<int64_t>(kBadBcidSentinelAbs);
}

inline bool isValidCollidingBcid(int32_t distColl) noexcept {
    return !isBadBcidSentinel(distColl) && (distColl == 0);
}

inline bool isValidNonCollBcid(int32_t distColl) noexcept {
    if (isBadBcidSentinel(distColl)) return false;
    const int64_t ad = std::abs(static_cast<int64_t>(distColl));
    return ad > 1LL;
}

inline bool isAdjacentBcid(int32_t distColl) noexcept {
    if (isBadBcidSentinel(distColl)) return false;
    const int64_t ad = std::abs(static_cast<int64_t>(distColl));
    return ad == 1LL;
}

inline bool isPassPhysTrigger(uint32_t inputBits) noexcept {
    return (inputBits & kPhysInputBitsMask) != 0u;
}

inline bool isPureRandomTrigger(uint32_t tap) noexcept {
    return tap == kTapRandomBit;
}

inline bool hasRandomTriggerBit(uint32_t tap) noexcept {
    return (tap & kTapRandomBit) != 0u;
}

inline bool isStrictGoodTimingStatus(int32_t status) noexcept {
    if (status < 0) return false;
    const uint32_t u = static_cast<uint32_t>(status);
    return (u & ~kWaveBitTimingShifted) == 0u;
}

inline bool isGoodChargeStatus(int32_t status, bool allowOverflow = true) noexcept {
    if (status < 0) return false;
    const uint32_t u = static_cast<uint32_t>(status);
    if ((u & ~kWaveKnownMask) != 0u) return false;
    if ((u & kWaveChargeFatalMask) != 0u) return false;
    if (!allowOverflow && ((u & kWaveBitOverflow) != 0u)) return false;
    return true;
}

/**
 * Pure NoRedQ Preshower effective charge with p0013 repair (0.928 * raw_charge
 * when fitted charge is non-finite or <= 0 on broken p0013 runs).
 */
inline float computeEffectivePreshowerCharge(bool isBrokenP0013, float qFit, float qRaw) noexcept {
    if (isBrokenP0013 && (!std::isfinite(qFit) || qFit <= 0.0f)) {
        return std::isfinite(qRaw) ? (kPreshowerScaleP0013 * qRaw)
                                   : std::numeric_limits<float>::quiet_NaN();
    }
    return std::isfinite(qFit) ? qFit : std::numeric_limits<float>::quiet_NaN();
}

/**
 * Per-reconstruction track view used in the conservative {4ST, Rot3ST, Orig3ST}
 * union envelope check.
 */
struct TrackView {
    bool valid{false};
    int32_t longTracks{0};
    double pz0GeV{std::numeric_limits<double>::quiet_NaN()};
    double rMaxS123Mm{std::numeric_limits<double>::quiet_NaN()};
    double rMaxAllMm{std::numeric_limits<double>::quiet_NaN()};
    double rIftMm{std::numeric_limits<double>::quiet_NaN()};
    double rVnMm{std::numeric_limits<double>::quiet_NaN()};
    double thetaMrad{std::numeric_limits<double>::quiet_NaN()};
    // Calibrated timing evaluated at this track view's extrapolated (x, y)
    bool hasCalibratedTime{false};
    bool validDownRef{false};
    bool validVn0Cal{false};
    double dt0Ns{std::numeric_limits<double>::quiet_NaN()};
    bool validVn1Cal{false};
    double dt1Ns{std::numeric_limits<double>::quiet_NaN()};
    // Pre-calibration raw delay fallback [ns] (used ONLY when hasCalibratedTime == false)
    double rawDelay0Ns{std::numeric_limits<double>::quiet_NaN()};
    double rawDelay1Ns{std::numeric_limits<double>::quiet_NaN()};
};

/**
 * Complete NoRedQ event payload for NoRedQBlindingGuard v3.0.
 * Strictly ZERO fields for any waveform-reintegrated charge.
 */
struct EventInput {
    bool isMC{false};
    bool isCosmic{false};
    uint32_t run{0u};
    int32_t distColl{0};
    uint32_t tap{0u};
    uint32_t inputBits{0u};
    bool deadVetoNuHv{false};

    // Normal VetoNu raw charges and statuses
    float vn0RawCharge{std::numeric_limits<float>::quiet_NaN()};
    float vn1RawCharge{std::numeric_limits<float>::quiet_NaN()};
    int32_t vn0Status{-1};
    int32_t vn1Status{-1};

    // Upstream VetoGm0/1 (W3)
    bool hasVetoGm{false};
    float gm0RawCharge{std::numeric_limits<float>::quiet_NaN()};
    float gm1RawCharge{std::numeric_limits<float>::quiet_NaN()};
    int32_t gm0Status{-1};
    int32_t gm1Status{-1};
    bool gmTimingValid{false};
    double gm0DtNs{std::numeric_limits<double>::quiet_NaN()};
    double gm1DtNs{std::numeric_limits<double>::quiet_NaN()};

    // Track views: [0]=4ST (4r16), [1]=Rot3ST (3r16), [2]=Orig3ST (or PHYS 3ST)
    std::array<TrackView, 3> views{};
};

enum class BlockReason : uint8_t {
    Allowed = 0,
    BadBcidSentinel = 1,
    AdjacentBcidFailClosed = 2,
    NoValidTrackView2526 = 3,
    InUnionEmaxNotPromptOrNegMirror = 4,
    NotInVerifiedCRWhitelist = 5,
    InvariantViolation = 6,
    InvalidRunZero = 7
};

struct GuardDecision {
    bool blinded{true};             // Fail-closed default!
    bool badBcid3564{false};
    bool isColl{false};
    bool isNonCollValid{false};
    bool inUnionEmax{true};         // Fail-closed default!
    bool isW1Prompt2H{false};
    bool isW2NegMirror{false};
    bool isW3VetoGmPrompt{false};
    bool isCrLowPzLt70{false};
    bool isVr12Outer{false};
    uint32_t crFlagsMask{0u};       // Bits 15..21 and 31 ready to OR into flags_s231
    BlockReason reason{BlockReason::NotInVerifiedCRWhitelist};
};

struct BlindingAuditCounters {
    uint64_t nCheckedTotal{0ULL};
    uint64_t nCheckedData2526{0ULL};
    uint64_t nBadBcid3564{0ULL};
    uint64_t nBlockedData2526{0ULL};
    uint64_t nAllowedCrData2526{0ULL};
    uint64_t blindingLeakedData2526{0ULL};
};

inline bool isFinitePhysicalCoord(double v) noexcept {
    return std::isfinite(v) && (std::abs(v) < kSentinelCoordAbsMax);
}

/**
 * Checks whether a single track view is PROVEN strictly outside the conservative
 * SR union envelope E_max. Fail-closed: non-finite or sentinel kinematics can NEVER
 * prove outside E_max.
 */
inline bool isTrackViewProvenOutsideEmax(const TrackView& v) noexcept {
    const bool provenLowPz =
        std::isfinite(v.pz0GeV) && (v.pz0GeV > 0.0) && (v.pz0GeV < kCrLowPzMaxGeV);
    const bool rMaxAllOk =
        isFinitePhysicalCoord(v.rMaxAllMm) &&
        (v.rMaxAllMm > kVr12OuterMinRMaxMm) && (v.rMaxAllMm < kVr12OuterMaxRMaxMm);
    const bool provenOuterR =
        isFinitePhysicalCoord(v.rMaxS123Mm) &&
        (v.rMaxS123Mm > kVr12OuterMinRMaxMm) && (v.rMaxS123Mm < kVr12OuterMaxRMaxMm) &&
        rMaxAllOk;
    const bool provenOuterIft =
        isFinitePhysicalCoord(v.rIftMm) && (v.rIftMm > kEmaxRiftMaxMm) && (v.rIftMm < kVr12OuterMaxRMaxMm);
    const bool provenOuterVn =
        isFinitePhysicalCoord(v.rVnMm) && (v.rVnMm > kEmaxRvnMaxMm) && (v.rVnMm < 1000.0);
    const bool provenHiTheta =
        std::isfinite(v.thetaMrad) && (v.thetaMrad > kEmaxThetaMaxMrad) && (v.thetaMrad < 1000.0);
    return provenLowPz || provenOuterR || provenOuterIft || provenOuterVn || provenHiTheta;
}

inline bool isTrackViewInConservativeEmax(const TrackView& v) noexcept {
    return !isTrackViewProvenOutsideEmax(v);
}

inline bool isTrackViewPrompt2H(const TrackView& v, float q0Raw, float q1Raw) noexcept {
    if (v.hasCalibratedTime) {
        if (!std::isfinite(q0Raw) || q0Raw < kVnW1CalMinRawChargePC) return false;
        if (!std::isfinite(q1Raw) || q1Raw < kVnW1CalMinRawChargePC) return false;
        if (!v.validDownRef || !v.validVn0Cal || !v.validVn1Cal) return false;
        if (!std::isfinite(v.dt0Ns) || !std::isfinite(v.dt1Ns)) return false;
        return (std::abs(v.dt0Ns) <= kPromptDtAbsMaxNs) &&
               (std::abs(v.dt1Ns) <= kPromptDtAbsMaxNs);
    }
    // Uncalibrated pre-check: conservative >= 40 pC on BOTH layers and raw delay in [-2.5, +0.5] ns
    if (!std::isfinite(q0Raw) || q0Raw < kVnW1UncalMinRawChargePC) return false;
    if (!std::isfinite(q1Raw) || q1Raw < kVnW1UncalMinRawChargePC) return false;
    if (!std::isfinite(v.rawDelay0Ns) || !std::isfinite(v.rawDelay1Ns)) return false;
    return (v.rawDelay0Ns >= kPreCalRawDelayMinNs && v.rawDelay0Ns <= kPreCalRawDelayMaxNs) &&
           (v.rawDelay1Ns >= kPreCalRawDelayMinNs && v.rawDelay1Ns <= kPreCalRawDelayMaxNs);
}

inline bool isTrackViewNegMirror(const TrackView& v, float q0Raw, float q1Raw) noexcept {
    // W2 Neg-Mirror STRICTLY requires calibrated timing AND BOTH raw charges finite!
    if (!v.hasCalibratedTime) return false;
    if (!std::isfinite(q0Raw) || !std::isfinite(q1Raw)) return false;
    const bool anyQ30 = (q0Raw >= kVnW2MinRawChargePC) || (q1Raw >= kVnW2MinRawChargePC);
    if (!anyQ30) return false;
    if (!v.validDownRef || !v.validVn0Cal || !v.validVn1Cal) return false;
    if (!std::isfinite(v.dt0Ns) || !std::isfinite(v.dt1Ns)) return false;
    const double dtMin = std::min(v.dt0Ns, v.dt1Ns);
    const double dtMax = std::max(v.dt0Ns, v.dt1Ns);
    return (dtMin >= kNegMirrorDtMinNs) && (dtMin < kNegMirrorDtTriggerNs) &&
           (dtMax <= kNegMirrorDtMaxNs);
}

/**
 * Evaluate NoRedQBlindingGuard v3.0 (pure function, fail-closed).
 */
inline GuardDecision evaluate(const EventInput& ev) noexcept {
    GuardDecision out{};
    out.blinded = true;
    out.inUnionEmax = true;

    // 0. Fail-closed on invalid/unset run == 0 for real Data (default EventInput{} MUST be blinded!)
    if (!ev.isMC && !ev.isCosmic && ev.run == 0u) {
        out.badBcid3564 = isBadBcidSentinel(ev.distColl);
        out.crFlagsMask = kFlagInUnionEmax | (out.badBcid3564 ? kFlagBadBcid3564 : 0u);
        out.blinded = true;
        out.reason = BlockReason::InvalidRunZero;
        return out;
    }

    // 1. Hard -3564 BCID sentinel guard BEFORE any colliding/non-colliding/random accounting
    if (!ev.isMC && !ev.isCosmic && isBadBcidSentinel(ev.distColl)) {
        out.badBcid3564 = true;
        out.isColl = false;
        out.isNonCollValid = false;
        out.crFlagsMask = kFlagBadBcid3564;
        out.blinded = true;
        out.reason = BlockReason::BadBcidSentinel;
        return out;
    }

    const bool isColl = ev.isMC ? true : (!ev.isCosmic && isValidCollidingBcid(ev.distColl));
    const bool isNonColl = (!ev.isMC && !ev.isCosmic && isValidNonCollBcid(ev.distColl));
    const bool isAdjBcid = (!ev.isMC && !ev.isCosmic && isAdjacentBcid(ev.distColl));
    out.isColl = isColl;
    out.isNonCollValid = isNonColl;

    // 2. Inspect all active track views across {4ST, Rot3ST, Orig3ST}
    int nValidViews = 0;
    bool anyViewInEmax = false;
    bool allViewsLowPz = true;
    bool allViewsVr12Outer = true;
    bool allViewsPrompt2H = true;
    bool allViewsNegMirror = true;

    for (const auto& v : ev.views) {
        const bool active = v.valid || (v.longTracks > 0);
        if (!active) continue;
        ++nValidViews;

        if (isTrackViewInConservativeEmax(v)) {
            anyViewInEmax = true;
        }
        if (!(std::isfinite(v.pz0GeV) && v.pz0GeV > 0.0 && v.pz0GeV < kCrLowPzMaxGeV)) {
            allViewsLowPz = false;
        }
        if (!(isFinitePhysicalCoord(v.rMaxS123Mm) &&
              v.rMaxS123Mm > kVr12OuterMinRMaxMm &&
              v.rMaxS123Mm < kVr12OuterMaxRMaxMm &&
              isFinitePhysicalCoord(v.rMaxAllMm) &&
              v.rMaxAllMm > kVr12OuterMinRMaxMm &&
              v.rMaxAllMm < kVr12OuterMaxRMaxMm)) {
            allViewsVr12Outer = false;
        }
        if (!isTrackViewPrompt2H(v, ev.vn0RawCharge, ev.vn1RawCharge)) {
            allViewsPrompt2H = false;
        }
        if (!isTrackViewNegMirror(v, ev.vn0RawCharge, ev.vn1RawCharge)) {
            allViewsNegMirror = false;
        }
    }

    // Fail-closed: zero valid track views (e.g., lt==0 colliding events that might become 4ST-only SR!)
    // is conservatively inside the union envelope and CANNOT satisfy any track-based CR!
    if (nValidViews == 0) {
        anyViewInEmax = true;
        allViewsLowPz = false;
        allViewsVr12Outer = false;
        allViewsPrompt2H = false;
        allViewsNegMirror = false;
    }
    out.inUnionEmax = anyViewInEmax;

    // 3. Normal VetoNu raw charge & waveform status checks (ZERO waveform-reintegrated charge!)
    const bool deadVn = ev.deadVetoNuHv || (!ev.isMC && !ev.isCosmic && isDeadVetoNuHvRun(ev.run));
    const bool vn0GoodTim = isStrictGoodTimingStatus(ev.vn0Status);
    const bool vn1GoodTim = isStrictGoodTimingStatus(ev.vn1Status);

    // W1: Strict Prompt 2-Hit Muon across ALL valid track views
    out.isW1Prompt2H = isColl && !deadVn && (nValidViews > 0) &&
                       vn0GoodTim && vn1GoodTim && allViewsPrompt2H;

    // W2: Strict Calibrated Negative-Mirror CR across ALL valid track views
    out.isW2NegMirror = isColl && !deadVn && (nValidViews > 0) &&
                        vn0GoodTim && vn1GoodTim && allViewsNegMirror;

    // W3: Upstream VetoGm 2-layer prompt muon (fail-closed: requires valid VetoGm timing!)
    const bool gmChargesOk =
        ev.hasVetoGm && !deadVn &&
        isStrictGoodTimingStatus(ev.gm0Status) && isStrictGoodTimingStatus(ev.gm1Status) &&
        std::isfinite(ev.gm0RawCharge) && (ev.gm0RawCharge >= kVetoGmPromptMinRawChargePC) &&
        std::isfinite(ev.gm1RawCharge) && (ev.gm1RawCharge >= kVetoGmPromptMinRawChargePC);
    const bool gmTimeOk = ev.gmTimingValid &&
        std::isfinite(ev.gm0DtNs) && (std::abs(ev.gm0DtNs) <= kVetoGmPromptDtAbsMaxNs) &&
        std::isfinite(ev.gm1DtNs) && (std::abs(ev.gm1DtNs) <= kVetoGmPromptDtAbsMaxNs);
    out.isW3VetoGmPrompt = isColl && (nValidViews > 0) && gmChargesOk && gmTimeOk &&
                           (!anyViewInEmax || out.isW1Prompt2H || out.isW2NegMirror);

    // CR-LowPz (pz < 70 GeV across ALL valid views) & VR1/VR2 outer (r_max > 105 mm across ALL valid views)
    out.isCrLowPzLt70 = isColl && (nValidViews > 0) && allViewsLowPz;
    out.isVr12Outer = isColl && (nValidViews > 0) && allViewsVr12Outer;

    // Assemble Schema 23101 CR & envelope bitmask
    uint32_t mask = 0u;
    if (out.isW1Prompt2H)     mask |= kFlagIsW1Prompt2H;
    if (out.isW2NegMirror)    mask |= kFlagIsW2NegMirror;
    if (out.isW3VetoGmPrompt) mask |= kFlagIsW3VetoGmPrompt;
    if (out.isCrLowPzLt70)    mask |= kFlagIsCrLowPzLt70;
    if (out.isVr12Outer)      mask |= kFlagIsVr12Outer;
    if (out.isNonCollValid)   mask |= kFlagIsNonCollValid;
    if (out.inUnionEmax)      mask |= kFlagInUnionEmax;
    out.crFlagsMask = mask;

    // 4. MC, Cosmic, and Unblinded 2022-2024 Data (strictly run > 0 && run <= 17230)
    if (ev.isMC || ev.isCosmic || (ev.run > 0u && ev.run <= kUnblindedMaxRun)) {
        out.blinded = false;
        out.reason = BlockReason::Allowed;
        return out;
    }

    // 5. STRICT FAIL-CLOSED FIREWALL FOR 2025-2026 DATA (is_mc == false && run > 17230)
    if (isAdjBcid) {
        out.blinded = true;
        out.reason = BlockReason::AdjacentBcidFailClosed;
        return out;
    }
    if (!isColl) {
        if (isNonColl) {
            out.blinded = false;
            out.reason = BlockReason::Allowed;
        } else {
            out.blinded = true;
            out.reason = BlockReason::AdjacentBcidFailClosed;
        }
        return out;
    }

    // Colliding 2025-2026 Data: MUST have >= 1 valid track view
    if (nValidViews == 0) {
        out.blinded = true;
        out.reason = BlockReason::NoValidTrackView2526;
        return out;
    }

    // Hard union-envelope rule: inside conservative E_max, ONLY W1 Prompt 2H or W2 Neg-Mirror allowed
    if (out.inUnionEmax && !(out.isW1Prompt2H || out.isW2NegMirror)) {
        out.blinded = true;
        out.reason = BlockReason::InUnionEmaxNotPromptOrNegMirror;
        return out;
    }

    // Explicit verified non-blind CR whitelist (outside E_max may also be CR-LowPz, VR1/VR2, W3, or outer CR)
    const bool inVerifiedCr =
        out.isW1Prompt2H || out.isW2NegMirror || out.isW3VetoGmPrompt ||
        out.isCrLowPzLt70 || out.isVr12Outer || !out.inUnionEmax;
    if (!inVerifiedCr) {
        out.blinded = true;
        out.reason = BlockReason::NotInVerifiedCRWhitelist;
        return out;
    }

    out.blinded = false;
    out.reason = BlockReason::Allowed;
    return out;
}

/**
 * Evaluate guard and update audit counters (blocking is expected on raw streams;
 * use verifyStoredRowSafe() on persisted/retained rows to detect any blinding leak).
 */
inline GuardDecision evaluateAndAudit(const EventInput& ev, BlindingAuditCounters& ctr) noexcept {
    ++ctr.nCheckedTotal;
    const bool isData2526OrInvalid = !ev.isMC && !ev.isCosmic && (ev.run == 0u || ev.run > kUnblindedMaxRun);
    if (isData2526OrInvalid) ++ctr.nCheckedData2526;
    const GuardDecision d = evaluate(ev);
    if (d.badBcid3564) ++ctr.nBadBcid3564;
    if (isData2526OrInvalid) {
        if (d.blinded) ++ctr.nBlockedData2526;
        else           ++ctr.nAllowedCrData2526;
    }
    return d;
}

/**
 * Hard Schema 23101 stored-row invariant check (arch_plan_stage231.md Section 3.2 Block 2).
 * Returns true if SAFE; returns false and increments blindingLeakedData2526 on ANY violation!
 */
inline bool verifyStoredRowSafe(bool isMC,
                                uint32_t run,
                                uint32_t flagsS231,
                                const GuardDecision* optionalDecision,
                                BlindingAuditCounters& ctr) noexcept {
    if (isMC) return true;
    // Fail-closed: real Data with invalid run == 0 MUST NEVER be stored!
    if (run == 0u) {
        ++ctr.blindingLeakedData2526;
        return false;
    }
    if (run <= kUnblindedMaxRun) return true;

    const bool badBcid = (flagsS231 & kFlagBadBcid3564) != 0u;
    const bool flagIsMc = (flagsS231 & kFlagIsMC) != 0u;
    const bool isColl = (flagsS231 & kFlagIsColl) != 0u;
    const bool isNonColl = (flagsS231 & kFlagIsNonCollValid) != 0u;
    const bool inEmax = (flagsS231 & kFlagInUnionEmax) != 0u;
    const bool isW12 = (flagsS231 & (kFlagIsW1Prompt2H | kFlagIsW2NegMirror)) != 0u;
    const bool deadVn = ((flagsS231 & kFlagDeadVnHv) != 0u) || isDeadVetoNuHvRun(run);
    const bool decisionBlinded = (optionalDecision != nullptr) && optionalDecision->blinded;
    // Reject bad BCID, MC flag on Data, contradictory/adjacent BCID (isColl == isNonColl),
    // any blinded decision, dead VetoNu HV with W1/W2, or arch_plan Section 3.2 invariant
    if (badBcid || flagIsMc || (isColl == isNonColl) || decisionBlinded ||
        (deadVn && isW12) || (isColl && inEmax && !isW12)) {
        ++ctr.blindingLeakedData2526;
        return false;
    }
    return true;
}

} // namespace S231Blinding

#endif // S231_NO_REDQ_BLINDING_GUARD_H
