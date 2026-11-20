#ifndef TIMING_BLINDING_GUARD_H
#define TIMING_BLINDING_GUARD_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace TimingBlinding {

inline constexpr const char* kGuardVersion = "v2.0-stage219-strict";
inline constexpr int kGuardVersionMajor = 2;
inline constexpr int kGuardVersionMinor = 0;

/**
 * Event-level kinematics and scintillator charges needed to evaluate the
 * orthogonal SR-ZoneB blinding guard (roadmap Section 5.1 & T0, hardened in Stage 219).
 *
 * New optional fields (`preshower0ChargeEff`, `preshower1ChargeEff`) default to -1.0f
 * for backwards compatibility with callers that only populate nominal charges.
 */
struct EventKinematicsAndVeto {
    bool isMC{false};
    int distanceToCollidingBCID{0};
    int longTracks{0};
    float veto20Charge{0.0f};
    float veto21Charge{0.0f};
    float timingChargeTop{0.0f};
    float timingChargeBottom{0.0f};
    float preshower0Charge{0.0f};
    float preshower1Charge{0.0f};
    double leadYatTrig{0.0};
    double leadPz0GeV{0.0};
    uint32_t leadNLayers{0};
    double leadNDoF{0.0};
    double leadChi2NDF{999.0};
    double leadRMax{999.0};
    double leadRIFT{999.0};
    double leadRVetoNu{999.0};
    double leadThetaMrad{999.0};
    float vetoNu0RawCharge{0.0f};
    float vetoNu1RawCharge{0.0f};
    float vetoNu0ReducedCharge{-1.0f};
    float vetoNu1ReducedCharge{-1.0f};
    float preshower0ChargeEff{-1.0f};
    float preshower1ChargeEff{-1.0f};
};

/**
 * Returns true if the event passes all baseline downstream kinematic and
 * downstream scintillator requirements prior to the VetoNu veto.
 * Conservatively covers the superset of nominal Preshower0/1_charge > 2.5 pC
 * and p0013-repaired Preshower0/1_charge_eff > 2.5 pC when populated.
 */
inline bool isKinematicSignalRegion(const EventKinematicsAndVeto& ev) {
    if (ev.longTracks <= 0) return false;
    if (!std::isfinite(ev.veto20Charge) || !std::isfinite(ev.veto21Charge)) return false;
    if (!(ev.veto20Charge > 40.0f && ev.veto21Charge > 40.0f)) return false;

    if (!std::isfinite(ev.leadYatTrig)) {
        return false;
    }
    const bool hitsTiming =
        (ev.leadYatTrig > 20.0 && std::isfinite(ev.timingChargeTop) && ev.timingChargeTop > 20.0f) ||
        (ev.leadYatTrig < -20.0 && std::isfinite(ev.timingChargeBottom) && ev.timingChargeBottom > 20.0f) ||
        (std::abs(ev.leadYatTrig) <= 20.0 &&
         std::isfinite(ev.timingChargeTop) && std::isfinite(ev.timingChargeBottom) &&
         (ev.timingChargeTop + ev.timingChargeBottom) > 20.0f);
    if (!hitsTiming) return false;

    const bool ps0Pass =
        (std::isfinite(ev.preshower0Charge) && ev.preshower0Charge > 2.5f) ||
        (std::isfinite(ev.preshower0ChargeEff) && ev.preshower0ChargeEff > 2.5f);
    const bool ps1Pass =
        (std::isfinite(ev.preshower1Charge) && ev.preshower1Charge > 2.5f) ||
        (std::isfinite(ev.preshower1ChargeEff) && ev.preshower1ChargeEff > 2.5f);
    if (!(ps0Pass && ps1Pass)) return false;

    if (!std::isfinite(ev.leadPz0GeV) || !(ev.leadPz0GeV > 100.0)) return false;
    if (!(ev.leadNLayers >= 7)) return false;
    if (!std::isfinite(ev.leadNDoF) || !(ev.leadNDoF >= 9.0)) return false;
    if (!std::isfinite(ev.leadChi2NDF) || !(ev.leadChi2NDF < 15.0)) return false;
    if (!std::isfinite(ev.leadRMax) || !(ev.leadRMax < 95.0)) return false;
    if (!std::isfinite(ev.leadRIFT) || !(ev.leadRIFT < 95.0)) return false;
    if (!std::isfinite(ev.leadRVetoNu) || !(ev.leadRVetoNu < 120.0)) return false;
    if (!std::isfinite(ev.leadThetaMrad) || !(ev.leadThetaMrad < 25.0)) return false;

    return true;
}

/**
 * Returns true if a VetoNu layer enters Zone B (high charge in either reduced
 * charge or raw charge, or non-finite charge).
 *
 * Fail-closed: any NaN or +/-Inf in rawQ or redQ cannot prove Zone A (<30 pC)
 * and is conservatively treated as Zone-B active. Callers representing
 * legitimately unavailable reduced charge must pass finite sentinel -1.0f.
 */
inline bool isVetoNuZoneBActive(float rawQ, float redQ) {
    if (!std::isfinite(rawQ)) return true;
    if (!std::isfinite(redQ)) return true;
    return (rawQ >= 30.0f) || (redQ >= 30.0f);
}

/**
 * Orthogonal SR-ZoneB blinding guard.
 * Returns true when an event is BLINDED and MUST be excluded from inspection/plotting.
 * - MC events and non-colliding BCIDs are unblinded (returns false).
 * - Outside kinematic SR or in Zone A (both VetoNu layers finite and < 30 pC) is unblinded.
 * - In Zone B of kinematic SR collision data:
 *   - If hasCalibratedTime == true: ONLY unblinds CR-Prompt events with valid
 *     downstream reference and every active VetoNu layer having finite dt <= +1.5 ns.
 *   - If hasCalibratedTime == false (pre-calibration or non-timing runs): blinds unless
 *     rawDelayMax_ns is finite and <= +0.5 ns (1.0 ns conservative safety margin).
 */
inline bool isBlindedSRZoneB(const EventKinematicsAndVeto& ev,
                             bool hasCalibratedTime,
                             bool validDownstreamRef,
                             bool validCal0,
                             double dt0_ns,
                             bool validCal1,
                             double dt1_ns,
                             double rawDelayMax_ns = 999.0) {
    if (ev.isMC) return false;
    if (ev.distanceToCollidingBCID != 0) return false;
    if (!isKinematicSignalRegion(ev)) return false;

    const bool act0 = isVetoNuZoneBActive(ev.vetoNu0RawCharge, ev.vetoNu0ReducedCharge);
    const bool act1 = isVetoNuZoneBActive(ev.vetoNu1RawCharge, ev.vetoNu1ReducedCharge);
    if (!act0 && !act1) return false;

    if (hasCalibratedTime) {
        if (!validDownstreamRef) return true;
        if (act0 && (!validCal0 || !std::isfinite(dt0_ns) || dt0_ns > 1.5)) return true;
        if (act1 && (!validCal1 || !std::isfinite(dt1_ns) || dt1_ns > 1.5)) return true;
        return false;
    }

    if (!std::isfinite(rawDelayMax_ns) || rawDelayMax_ns > 0.5) return true;
    return false;
}

} // namespace TimingBlinding

namespace ReducedChargePolicy {

inline constexpr float kPreshowerScaleP0013 = 0.928f;
inline constexpr float kReducedChargeZoneACutPC = 30.0f;
inline constexpr float kRawChargeFallbackZoneACutPC = 40.0f;
inline constexpr float kZeroBugRawThresholdPC = 30.0f;
inline constexpr float kMinPhysicalNegativeNoisePC = -5.0f;

/**
 * Full 96-bit composite event identity (32-bit run + 64-bit eventID),
 * preventing 32-bit event counter wrap-around collisions (e vs e + 2^32).
 */
struct EventKey {
    uint32_t run{0u};
    uint64_t eventID{0ull};

    bool operator==(const EventKey& other) const noexcept {
        return run == other.run && eventID == other.eventID;
    }
    bool operator!=(const EventKey& other) const noexcept {
        return !(*this == other);
    }
    bool operator<(const EventKey& other) const noexcept {
        return (run != other.run) ? (run < other.run) : (eventID < other.eventID);
    }
};

struct EventKeyHash {
    size_t operator()(const EventKey& k) const noexcept {
        uint64_t x = k.eventID ^ (static_cast<uint64_t>(k.run) * 0x9e3779b97f4a7c15ULL);
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        return static_cast<size_t>(x ^ (x >> 31));
    }
};

/**
 * Calypso xAOD::WaveformStatus bit masks (WaveformDefs.h):
 *   bit 0 (1):   THRESHOLD_FAILED
 *   bit 1 (2):   SECONDARY
 *   bit 2 (4):   WAVE_OVERFLOW (ADC saturation)
 *   bit 3 (8):   BASELINE_FAILED
 *   bit 4 (16):  GFIT_FAILED
 *   bit 5 (32):  CBFIT_FAILED
 *   bit 6 (64):  CLOCK_INVALID
 *   bit 7 (128): WAVEFORM_MISSING
 *   bit 8 (256): WAVEFORM_INVALID
 *   bit 9 (512): TIMING_SHIFTED (digitizer 2)
 */
inline constexpr uint32_t kWaveBitThresholdFailed = 1u << 0;
inline constexpr uint32_t kWaveBitSecondary       = 1u << 1;
inline constexpr uint32_t kWaveBitOverflow        = 1u << 2;
inline constexpr uint32_t kWaveBitBaselineFailed  = 1u << 3;
inline constexpr uint32_t kWaveBitGFitFailed      = 1u << 4;
inline constexpr uint32_t kWaveBitCBFitFailed     = 1u << 5;
inline constexpr uint32_t kWaveBitClockInvalid    = 1u << 6;
inline constexpr uint32_t kWaveBitMissing         = 1u << 7;
inline constexpr uint32_t kWaveBitInvalid         = 1u << 8;
inline constexpr uint32_t kWaveBitTimingShifted   = 1u << 9;
inline constexpr uint32_t kWaveKnownMask          = (1u << 10) - 1u;
inline constexpr uint32_t kWaveChargeFatalMask    =
    kWaveBitBaselineFailed | kWaveBitClockInvalid | kWaveBitMissing | kWaveBitInvalid;
inline constexpr uint32_t kWaveMissingOrInvalidMask =
    kWaveBitMissing | kWaveBitInvalid;

/**
 * Strict timing-valid waveform status matching TimingCalibrator::isGoodTimingWaveformStatus:
 * passes ONLY status 0 and 512 (rejects bit 4 = 16 GFIT_FAILED, bit 1 = 2 SECONDARY,
 * bit 2 = 4 WAVE_OVERFLOW, negative sentinels, and unknown bits).
 */
inline bool isStrictGoodTimingStatus(int status) noexcept {
    if (status < 0) return false;
    const uint32_t u = static_cast<uint32_t>(status);
    return (u & ~kWaveBitTimingShifted) == 0u;
}

/**
 * Charge-valid waveform status matching TimingCalibrator::isGoodChargeWaveformStatus:
 * rejects negative sentinels, unknown bits, baseline/clock/missing/invalid waveform bits,
 * and rejects WAVE_OVERFLOW (4) unless allowOverflow == true.
 */
inline bool isGoodChargeWaveformStatus(int status, bool allowOverflow = false) noexcept {
    if (status < 0) return false;
    const uint32_t u = static_cast<uint32_t>(status);
    if ((u & ~kWaveKnownMask) != 0u) return false;
    if ((u & kWaveChargeFatalMask) != 0u) return false;
    if (!allowOverflow && ((u & kWaveBitOverflow) != 0u)) return false;
    return true;
}

inline bool isWaveOverflowStatus(int status) noexcept {
    return (status >= 0) && ((static_cast<uint32_t>(status) & kWaveBitOverflow) != 0u);
}

inline bool isWaveMissingOrInvalidStatus(int status) noexcept {
    if (status < 0) return true;
    const uint32_t u = static_cast<uint32_t>(status);
    return ((u & ~kWaveKnownMask) != 0u) || ((u & kWaveMissingOrInvalidMask) != 0u);
}

/**
 * Per-layer validity/diagnostic bitmask shared between raw_reduced_charge_dumper,
 * Analyis.cxx, and T4/T5/T6 scanners.
 */
enum LayerFlagBits : uint32_t {
    kHeaderFound       = 1u << 0,
    kPayloadValid      = 1u << 1,
    kExpectedTimeValid = 1u << 2,
    kChannelPresent    = 1u << 3,
    kWaveStatusValid   = 1u << 4,
    kChargeValid       = 1u << 5,
    kSaturated         = 1u << 6,
    kDuplicateKey      = 1u << 7,
    kBcidMismatch      = 1u << 8,
    kRunMismatch       = 1u << 9,
    kExactZeroBug      = 1u << 10,
    kNegativeUnphys    = 1u << 11,
};

inline constexpr uint32_t kRequiredAuxMetaValidMask =
    kHeaderFound | kPayloadValid | kExpectedTimeValid | kChannelPresent | kWaveStatusValid | kChargeValid;
inline constexpr uint32_t kAuxMetaErrorMask =
    kDuplicateKey | kBcidMismatch | kRunMismatch | kExactZeroBug | kNegativeUnphys;

enum class ValidityReason : uint32_t {
    ValidPhysical          = 0,
    DisabledNoRedQ         = 1,
    AuxMissingKey          = 2,
    AuxDuplicateKey        = 3,
    AuxBcidOrRunMismatch   = 4,
    AuxPayloadOrRefInvalid = 5,
    RefTimingNotOK         = 6,
    BadVetoNuWaveStatus    = 7,
    NonFiniteRawCharge     = 8,
    NonFiniteReducedCharge = 9,
    SentinelNegative       = 10,
    ExactZeroHighRawBug    = 11,
    NoLongTrackSkipped     = 12,
};

inline const char* validityReasonName(ValidityReason r) noexcept {
    switch (r) {
        case ValidityReason::ValidPhysical:          return "ValidPhysical";
        case ValidityReason::DisabledNoRedQ:         return "DisabledNoRedQ";
        case ValidityReason::AuxMissingKey:          return "AuxMissingKey";
        case ValidityReason::AuxDuplicateKey:        return "AuxDuplicateKey";
        case ValidityReason::AuxBcidOrRunMismatch:   return "AuxBcidOrRunMismatch";
        case ValidityReason::AuxPayloadOrRefInvalid: return "AuxPayloadOrRefInvalid";
        case ValidityReason::RefTimingNotOK:         return "RefTimingNotOK";
        case ValidityReason::BadVetoNuWaveStatus:    return "BadVetoNuWaveStatus";
        case ValidityReason::NonFiniteRawCharge:     return "NonFiniteRawCharge";
        case ValidityReason::NonFiniteReducedCharge: return "NonFiniteReducedCharge";
        case ValidityReason::SentinelNegative:       return "SentinelNegative";
        case ValidityReason::ExactZeroHighRawBug:    return "ExactZeroHighRawBug";
        case ValidityReason::NoLongTrackSkipped:     return "NoLongTrackSkipped";
    }
    return "Unknown";
}

/**
 * Unified p0013 Preshower effective charge (AUDIT-006):
 * - On broken 2025/p0013 runs (19413..20142 without native reduced charge), if
 *   fitted Preshower charge is non-finite or <= 0, falls back to 0.928 * raw_charge
 *   when raw_charge is finite (else NaN fail-closed).
 * - On all other runs (and all MC), returns finite qFit (else NaN fail-closed).
 */
inline float computeEffectivePreshowerCharge(bool isBrokenPsP0013Run, float qFit, float qRaw) noexcept {
    if (isBrokenPsP0013Run && (!std::isfinite(qFit) || qFit <= 0.0f)) {
        return std::isfinite(qRaw) ? (kPreshowerScaleP0013 * qRaw) : std::numeric_limits<float>::quiet_NaN();
    }
    return std::isfinite(qFit) ? qFit : std::numeric_limits<float>::quiet_NaN();
}

struct LayerInput {
    bool useReducedCharge{true};
    bool isAuxSource{false};
    bool isMC{false};
    bool auxFound{true};
    bool auxDuplicateConflict{false};
    bool auxBcidMismatch{false};
    bool auxRunMismatch{false};
    bool hasAuxMetaFlags{false};
    uint32_t auxMetaFlags{0u};
    bool timingOK{true};
    int longTracks{1};
    int vnStatus{0};
    float qRedIn{-1.0f};
    float qRaw{0.0f};
};

struct LayerEvaluation {
    bool valid{false};
    bool zoneA{false};
    bool saturated{false};
    bool usedFallback{false};
    float effectiveRedQ{-1.0f};
    ValidityReason reason{ValidityReason::DisabledNoRedQ};
    uint32_t flags{0u};
};

/**
 * Unified reduced-charge validity & Zone-A state machine across ALL Run 3 eras
 * (2022–2026) and BOTH Aux and Native reduced-charge sources (AUDIT-003 / AUDIT-004 / P2).
 */
inline LayerEvaluation evaluateLayer(const LayerInput& in) noexcept {
    LayerEvaluation out;
    out.saturated = isWaveOverflowStatus(in.vnStatus);
    if (out.saturated) out.flags |= kSaturated;
    if (in.hasAuxMetaFlags) out.flags |= in.auxMetaFlags;

    const bool rawFinite = std::isfinite(in.qRaw);
    const bool rawZoneA = rawFinite && (in.qRaw < kRawChargeFallbackZoneACutPC);

    // 1) Non-finite raw charge is ALWAYS fail-closed (cannot check zero-bug or fallback)
    if (!rawFinite) {
        out.valid = false;
        out.zoneA = false;
        out.usedFallback = true;
        out.effectiveRedQ = -1.0f;
        out.reason = ValidityReason::NonFiniteRawCharge;
        return out;
    }

    // 2) Reduced charge explicitly disabled (--no-reduced-charge)
    if (!in.useReducedCharge) {
        out.valid = false;
        out.zoneA = rawZoneA;
        out.usedFallback = true;
        out.effectiveRedQ = -1.0f;
        out.reason = ValidityReason::DisabledNoRedQ;
        return out;
    }

    // 3) VetoNu waveform status check (explicitly tracks saturation; rejects fatal waveform errors)
    const bool waveStatusOk = isGoodChargeWaveformStatus(in.vnStatus, /*allowOverflow=*/true);
    if (waveStatusOk) {
        out.flags |= kWaveStatusValid;
    } else {
        out.valid = false;
        out.usedFallback = true;
        out.effectiveRedQ = -1.0f;
        out.reason = ValidityReason::BadVetoNuWaveStatus;
        // Missing/invalid waveform cannot be trusted to claim Zone A via raw_charge=0
        out.zoneA = isWaveMissingOrInvalidStatus(in.vnStatus) ? false : rawZoneA;
        return out;
    }

    // 4) Aux lookup identity & integrity checks (64-bit key, duplicate conflict, BCID/run cross-check)
    if (in.isAuxSource) {
        if (in.auxDuplicateConflict || (in.hasAuxMetaFlags && ((in.auxMetaFlags & kDuplicateKey) != 0u))) {
            out.flags |= kDuplicateKey;
            out.valid = false;
            out.zoneA = false; // Fail-closed on conflicting duplicate key
            out.usedFallback = true;
            out.effectiveRedQ = -1.0f;
            out.reason = ValidityReason::AuxDuplicateKey;
            return out;
        }
        if (in.auxBcidMismatch || in.auxRunMismatch ||
            (in.hasAuxMetaFlags && ((in.auxMetaFlags & (kBcidMismatch | kRunMismatch)) != 0u))) {
            if (in.auxBcidMismatch) out.flags |= kBcidMismatch;
            if (in.auxRunMismatch) out.flags |= kRunMismatch;
            out.valid = false;
            out.zoneA = false; // Fail-closed on RAW/PHYS identity mismatch
            out.usedFallback = true;
            out.effectiveRedQ = -1.0f;
            out.reason = ValidityReason::AuxBcidOrRunMismatch;
            return out;
        }
        if (!in.auxFound) {
            out.valid = false;
            out.usedFallback = true;
            if (in.longTracks <= 0) {
                out.effectiveRedQ = -1.0f;
                out.zoneA = rawZoneA;
                out.reason = ValidityReason::NoLongTrackSkipped;
            } else {
                out.effectiveRedQ = -99999.0f;
                out.zoneA = false; // Fail-closed when aux data is missing for a long-track event
                out.reason = ValidityReason::AuxMissingKey;
            }
            return out;
        }
        if (in.hasAuxMetaFlags) {
            if ((in.auxMetaFlags & kExactZeroBug) != 0u) {
                out.flags |= kExactZeroBug;
                out.valid = false;
                out.usedFallback = true;
                out.effectiveRedQ = -1.0f;
                out.zoneA = rawZoneA;
                out.reason = ValidityReason::ExactZeroHighRawBug;
                return out;
            }
            if (((in.auxMetaFlags & kRequiredAuxMetaValidMask) != kRequiredAuxMetaValidMask) ||
                ((in.auxMetaFlags & kAuxMetaErrorMask) != 0u)) {
                out.valid = false;
                out.usedFallback = true;
                out.effectiveRedQ = -1.0f;
                out.zoneA = rawZoneA;
                out.reason = ValidityReason::AuxPayloadOrRefInvalid;
                return out;
            }
        }
        if (!in.timingOK) {
            out.valid = false;
            out.usedFallback = true;
            out.effectiveRedQ = -1.0f;
            out.zoneA = rawZoneA;
            out.reason = ValidityReason::RefTimingNotOK;
            return out;
        }
    }

    // 5) Non-finite reduced charge (NaN / +/-Inf)
    if (!std::isfinite(in.qRedIn)) {
        out.valid = false;
        out.usedFallback = true;
        out.effectiveRedQ = -1.0f;
        out.zoneA = rawZoneA;
        out.reason = ValidityReason::NonFiniteReducedCharge;
        return out;
    }

    // 6) Exact-zero / raw > 30 pC truncated-window protection across ALL eras (2022-2026, Aux & Native)
    if (in.qRedIn == 0.0f && in.qRaw > kZeroBugRawThresholdPC) {
        out.flags |= kExactZeroBug;
        out.valid = false;
        out.usedFallback = true;
        out.effectiveRedQ = -1.0f;
        out.zoneA = rawZoneA;
        out.reason = ValidityReason::ExactZeroHighRawBug;
        return out;
    }

    // 7) Distinguish explicit invalid sentinels (-1.0f, <= -999.0f, or unphysical < -5.0f)
    //    from genuine quiet baseline noise in [-5.0f, 0.0f)
    const bool isExplicitSentinel =
        (!in.hasAuxMetaFlags && (std::abs(in.qRedIn + 1.0f) < 1e-6f || in.qRedIn <= -999.0f));
    const bool isUnphysicalNegative = (in.qRedIn < kMinPhysicalNegativeNoisePC);
    if (isExplicitSentinel || isUnphysicalNegative) {
        out.flags |= kNegativeUnphys;
        out.valid = false;
        out.usedFallback = true;
        out.effectiveRedQ = -1.0f;
        out.zoneA = rawZoneA;
        out.reason = ValidityReason::SentinelNegative;
        return out;
    }

    // 8) Valid physical reduced charge (small quiet baseline noise in [-5.0f, 0.0f) clamped to 0.0f)
    out.valid = true;
    out.usedFallback = false;
    out.effectiveRedQ = std::max(in.qRedIn, 0.0f);
    out.zoneA = (out.effectiveRedQ < kReducedChargeZoneACutPC);
    out.reason = ValidityReason::ValidPhysical;
    out.flags |= kChargeValid;
    return out;
}

} // namespace ReducedChargePolicy

#endif // TIMING_BLINDING_GUARD_H
