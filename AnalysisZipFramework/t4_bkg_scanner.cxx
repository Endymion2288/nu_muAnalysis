#include "TimingBlindingGuard.h"
#include "TimingCalibration.h"
#include "ScannerIoUtils.h"
#include "GRLUtils.h"
#include "ConfigUtils.h"
#include "MessageService.hpp"

#include <ROOT/RDataFrame.hxx>
#include <ROOT/RVec.hxx>
#include <TChain.h>
#include <TDirectory.h>
#include <TFile.h>
#include <TH1D.h>
#include <TROOT.h>
#include <TTree.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

using json = nlohmann::json;
using TimingCalib::TimingChannel;
using TimingCalib::TimingCalibrator;
using TimingCalib::DownstreamMode;
using TimingCalib::kNumChannels;
using TimingCalib::kNumStations;
using TimingCalib::kLhcClockPeriodNs;
using TimingCalib::kHalfClockPeriodNs;
using TimingCalib::kQuarterClockPeriodNs;
using RawInputArray = std::array<TimingCalib::RawChannelInput, kNumChannels>;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr float kNaNF = std::numeric_limits<float>::quiet_NaN();

inline int waveformStatusBucket(int st) noexcept {
    if (st == 0) return 0;
    if (st == 512) return 1;
    if (st >= 0) {
        const uint32_t u = static_cast<uint32_t>(st);
        if ((u & static_cast<uint32_t>(TimingCalib::WaveformStatusBit::WaveOverflow)) != 0u) return 2;
        if ((u & static_cast<uint32_t>(TimingCalib::WaveformStatusBit::GFitFailed)) != 0u) return 3;
        if ((u & static_cast<uint32_t>(TimingCalib::WaveformStatusBit::Secondary)) != 0u) return 4;
    }
    return 5;
}

// ── C++17 SFINAE hooks for pre-merge main & post-merge #11/#12/#21 headers ──
template <typename T, typename = void>
struct HasGoodTimingStatusFn : std::false_type {};
template <typename T>
struct HasGoodTimingStatusFn<T, std::void_t<decltype(T::isGoodTimingWaveformStatus(0))>> : std::true_type {};

template <typename T, typename = void>
struct HasGoodChargeStatusFn : std::false_type {};
template <typename T>
struct HasGoodChargeStatusFn<T, std::void_t<decltype(T::isGoodChargeWaveformStatus(0, true))>> : std::true_type {};

template <typename T, typename = void>
struct HasRawStatusField : std::false_type {};
template <typename T>
struct HasRawStatusField<T, std::void_t<decltype(std::declval<T&>().rawStatus)>> : std::true_type {};

template <typename T, typename = void>
struct HasDigitizer2Field : std::false_type {};
template <typename T>
struct HasDigitizer2Field<T, std::void_t<decltype(std::declval<T&>().isDigitizer2)>> : std::true_type {};

template <typename T, typename = void>
struct HasNStationsUsedField : std::false_type {};
template <typename T>
struct HasNStationsUsedField<T, std::void_t<decltype(std::declval<const T&>().nStationsUsed)>> : std::true_type {};

template <typename T, typename = void>
struct HasPassesDownstreamGuardFn : std::false_type {};
template <typename T>
struct HasPassesDownstreamGuardFn<T, std::void_t<decltype(T::passesDownstreamRefGuard(
    std::declval<const TimingCalib::DownstreamRefResult&>(),
    std::declval<const TimingCalib::EventTimingOutput*>()))>> : std::true_type {};

template <typename T, typename = void>
struct HasUnwrapAnomalyField : std::false_type {};
template <typename T>
struct HasUnwrapAnomalyField<T, std::void_t<decltype(std::declval<const T&>().unwrapInterStationAnomaly)>> : std::true_type {};

template <typename T, typename = void>
struct HasComputeDeltaTSigmaFn : std::false_type {};
template <typename T>
struct HasComputeDeltaTSigmaFn<T, std::void_t<decltype(T::computeDeltaTSigma(
    std::declval<const TimingCalib::EventTimingOutput&>(),
    std::declval<const TimingCalib::DownstreamRefResult&>(),
    0))>> : std::true_type {};

template <typename T, typename = void>
struct HasPreshowerChargeEffField : std::false_type {};
template <typename T>
struct HasPreshowerChargeEffField<T, std::void_t<decltype(std::declval<T&>().preshower0ChargeEff)>> : std::true_type {};

template <typename Cal = TimingCalibrator>
inline bool isGoodTimingStatusUnified(int st) noexcept {
    if constexpr (HasGoodTimingStatusFn<Cal>::value) {
        return Cal::isGoodTimingWaveformStatus(st);
    } else {
        return st >= 0 && ((static_cast<uint32_t>(st) & ~512u) == 0u);
    }
}

template <typename Cal = TimingCalibrator>
inline bool isGoodChargeStatusUnified(int st, bool allowOverflow = true) noexcept {
    if constexpr (HasGoodChargeStatusFn<Cal>::value) {
        return Cal::isGoodChargeWaveformStatus(st, allowOverflow);
    } else {
        if (st < 0) return false;
        const uint32_t u = static_cast<uint32_t>(st);
        if (u >= 1024u) return false;
        if ((u & (8u | 64u | 128u | 256u)) != 0u) return false;
        if (!allowOverflow && ((u & 4u) != 0u)) return false;
        return true;
    }
}

template <typename Slot>
inline void setOptionalRawStatus(Slot& slot, int st) noexcept {
    if constexpr (HasRawStatusField<Slot>::value) {
        slot.rawStatus = st;
    }
    if constexpr (HasDigitizer2Field<Slot>::value) {
        slot.isDigitizer2 = slot.present && (st >= 0) && ((static_cast<uint32_t>(st) & 512u) != 0u);
    }
}

inline std::string canonicalPeriodForDataRun(int run) {
    if (run >= 10000 && run < 14000) return "2023";
    return TimingCalibrator::periodForDataRun(run);
}

inline float computeEffectivePreshowerChargeUnified(bool isBrokenPsP0013Run, float qFit, float qRaw) noexcept {
    if (isBrokenPsP0013Run && (!std::isfinite(qFit) || qFit <= 0.0f)) {
        return std::isfinite(qRaw) ? (0.928f * qRaw) : kNaNF;
    }
    return std::isfinite(qFit) ? qFit : kNaNF;
}

struct UnifiedRcInput {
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

struct UnifiedRcEval {
    bool valid{false};
    bool zoneA{false};
    bool saturated{false};
    bool usedFallback{false};
    float effectiveRedQ{-1.0f};
};

inline UnifiedRcEval evaluateReducedChargeLayer(const UnifiedRcInput& in) noexcept {
    UnifiedRcEval out;
    out.saturated = (in.vnStatus >= 0) && ((static_cast<uint32_t>(in.vnStatus) & 4u) != 0u);
    const bool rawFinite = std::isfinite(in.qRaw);
    const bool rawZoneA = rawFinite && (in.qRaw < 40.0f);

    if (!rawFinite) {
        out.valid = false;
        out.zoneA = false;
        out.usedFallback = true;
        out.effectiveRedQ = -1.0f;
        return out;
    }
    if (!in.useReducedCharge) {
        out.valid = false;
        out.zoneA = rawZoneA;
        out.usedFallback = true;
        out.effectiveRedQ = -1.0f;
        return out;
    }

    const bool waveStatusOk = isGoodChargeStatusUnified(in.vnStatus, true);
    if (!waveStatusOk) {
        const bool isMissingOrInvalid =
            (in.vnStatus < 0) ||
            (static_cast<uint32_t>(in.vnStatus) >= 1024u) ||
            ((static_cast<uint32_t>(in.vnStatus) & (128u | 256u)) != 0u);
        out.valid = false;
        out.usedFallback = true;
        out.effectiveRedQ = -1.0f;
        out.zoneA = isMissingOrInvalid ? false : rawZoneA;
        return out;
    }

    if (in.isAuxSource) {
        if (in.auxDuplicateConflict || (in.hasAuxMetaFlags && ((in.auxMetaFlags & 128u) != 0u))) {
            out.valid = false;
            out.zoneA = false;
            out.usedFallback = true;
            out.effectiveRedQ = -1.0f;
            return out;
        }
        if (in.auxBcidMismatch || in.auxRunMismatch ||
            (in.hasAuxMetaFlags && ((in.auxMetaFlags & (256u | 512u)) != 0u))) {
            out.valid = false;
            out.zoneA = false;
            out.usedFallback = true;
            out.effectiveRedQ = -1.0f;
            return out;
        }
        if (!in.auxFound) {
            out.valid = false;
            out.usedFallback = true;
            if (in.longTracks <= 0) {
                out.effectiveRedQ = -1.0f;
                out.zoneA = rawZoneA;
            } else {
                out.effectiveRedQ = -99999.0f;
                out.zoneA = false;
            }
            return out;
        }
        if (in.hasAuxMetaFlags) {
            if ((in.auxMetaFlags & 1024u) != 0u) {
                out.valid = false;
                out.usedFallback = true;
                out.effectiveRedQ = -1.0f;
                out.zoneA = rawZoneA;
                return out;
            }
            constexpr uint32_t kReqMeta = 1u | 2u | 4u | 8u | 16u | 32u;
            constexpr uint32_t kErrMeta = 128u | 256u | 512u | 1024u | 2048u;
            if (((in.auxMetaFlags & kReqMeta) != kReqMeta) || ((in.auxMetaFlags & kErrMeta) != 0u)) {
                out.valid = false;
                out.usedFallback = true;
                out.effectiveRedQ = -1.0f;
                out.zoneA = rawZoneA;
                return out;
            }
        }
        if (!in.timingOK) {
            out.valid = false;
            out.usedFallback = true;
            out.effectiveRedQ = -1.0f;
            out.zoneA = rawZoneA;
            return out;
        }
    }

    if (!std::isfinite(in.qRedIn)) {
        out.valid = false;
        out.usedFallback = true;
        out.effectiveRedQ = -1.0f;
        out.zoneA = rawZoneA;
        return out;
    }
    if (in.qRedIn == 0.0f && in.qRaw > 30.0f) {
        out.valid = false;
        out.usedFallback = true;
        out.effectiveRedQ = -1.0f;
        out.zoneA = rawZoneA;
        return out;
    }
    if (in.qRedIn <= -50000.0f) {
        out.valid = false;
        out.usedFallback = true;
        out.effectiveRedQ = -99999.0f;
        out.zoneA = false;
        return out;
    }

    const bool isExplicitSentinel =
        (!in.hasAuxMetaFlags && (std::abs(in.qRedIn + 1.0f) < 1e-6f || in.qRedIn <= -999.0f));
    const bool isUnphysicalNegative = (in.qRedIn < -5.0f);
    if (isExplicitSentinel || isUnphysicalNegative) {
        out.valid = false;
        out.usedFallback = true;
        out.effectiveRedQ = -1.0f;
        out.zoneA = rawZoneA;
        return out;
    }

    out.valid = true;
    out.usedFallback = false;
    out.effectiveRedQ = std::max(in.qRedIn, 0.0f);
    out.zoneA = (out.effectiveRedQ < 30.0f);
    return out;
}

template <typename Ev>
inline void setBlindChargesFailClosed(
    Ev& ev,
    float ps0Nom, float ps1Nom, float ps0Eff, float ps1Eff,
    float vn0Raw, float vn1Raw, float vn0Red, float vn1Red,
    bool vn0ZoneA, bool vn1ZoneA) noexcept {
    auto finiteSupersetMax = [](float a, float b) -> float {
        if (std::isfinite(a) && std::isfinite(b)) return std::max(a, b);
        if (std::isfinite(a)) return a;
        if (std::isfinite(b)) return b;
        return kNaNF;
    };
    if constexpr (HasPreshowerChargeEffField<Ev>::value) {
        ev.preshower0Charge = ps0Nom;
        ev.preshower1Charge = ps1Nom;
        ev.preshower0ChargeEff = ps0Eff;
        ev.preshower1ChargeEff = ps1Eff;
        ev.vetoNu0RawCharge = vn0Raw;
        ev.vetoNu1RawCharge = vn1Raw;
        ev.vetoNu0ReducedCharge = (!vn0ZoneA && std::isfinite(vn0Red) && vn0Red < 30.0f) ? kNaNF : vn0Red;
        ev.vetoNu1ReducedCharge = (!vn1ZoneA && std::isfinite(vn1Red) && vn1Red < 30.0f) ? kNaNF : vn1Red;
    } else {
        ev.preshower0Charge = finiteSupersetMax(ps0Nom, ps0Eff);
        ev.preshower1Charge = finiteSupersetMax(ps1Nom, ps1Eff);
        ev.vetoNu0RawCharge = std::isfinite(vn0Raw) ? vn0Raw : 30.0f;
        ev.vetoNu1RawCharge = std::isfinite(vn1Raw) ? vn1Raw : 30.0f;
        const bool forceAct0 = !std::isfinite(vn0Raw) || !std::isfinite(vn0Red) || !vn0ZoneA;
        const bool forceAct1 = !std::isfinite(vn1Raw) || !std::isfinite(vn1Red) || !vn1ZoneA;
        ev.vetoNu0ReducedCharge = forceAct0
            ? (std::isfinite(vn0Red) ? std::max(vn0Red, 30.0f) : 30.0f) : vn0Red;
        ev.vetoNu1ReducedCharge = forceAct1
            ? (std::isfinite(vn1Red) ? std::max(vn1Red, 30.0f) : 30.0f) : vn1Red;
    }
}

inline int countDistinctDownstreamStationsFromMask(uint32_t mask) noexcept {
    int n = 0;
    if (mask & ((1u << 2) | (1u << 3))) ++n;
    if (mask & ((1u << 4) | (1u << 5))) ++n;
    if (mask & ((1u << 6) | (1u << 7))) ++n;
    if (mask & ((1u << 8) | (1u << 9) | (1u << 10) | (1u << 11))) ++n;
    if (mask & ((1u << 12) | (1u << 13))) ++n;
    return n;
}

struct DownstreamDiagnostics {
    int32_t n_down_used{0};
    int32_t n_down_stations{0};
    float t0_down_untrimmed{kNaNF};
    float chi2_down_untrimmed{kNaNF};
    int32_t n_down_trimmed{0};
    float trim_shift_ns{kNaNF};
    float max_station_spread{kNaNF};
    uint8_t split_valid{0};
    float split_station_dt{kNaNF};
    float split_station_pull{kNaNF};
    uint8_t passes_station_guard{0};
    uint8_t unwrap_anomaly{0};
    uint8_t pretrim_unwrap_anomaly{0};
};

template <typename Cal = TimingCalibrator, typename EvtT = TimingCalib::EventTimingOutput, typename DownT = TimingCalib::DownstreamRefResult>
inline DownstreamDiagnostics computeDownstreamDiagnostics(
    const EvtT& evt,
    const DownT& down,
    double leadYTrig,
    const RawInputArray& raw,
    uint32_t allowedMask,
    const TimingCalib::TimingCovarianceModel& cov = TimingCalib::TimingCovarianceModel::defaultGls()) {
    DownstreamDiagnostics d;
    if constexpr (HasNStationsUsedField<DownT>::value &&
                  HasPassesDownstreamGuardFn<Cal>::value &&
                  HasUnwrapAnomalyField<EvtT>::value) {
        d.n_down_used = down.valid ? down.nUsed : 0;
        d.n_down_stations = down.valid ? down.nStationsUsed : 0;
        d.t0_down_untrimmed = (down.nUsedUntrimmed > 0) ? static_cast<float>(down.t0UntrimmedNs) : kNaNF;
        d.chi2_down_untrimmed = (down.nUsedUntrimmed > 0) ? static_cast<float>(down.chi2Untrimmed) : kNaNF;
        d.n_down_trimmed = down.nTrimmed;
        d.trim_shift_ns = (down.valid && down.nUsedUntrimmed > 0) ? static_cast<float>(down.trimShiftNs) : kNaNF;
        d.max_station_spread = down.valid ? static_cast<float>(down.maxStationSpreadNs) : kNaNF;
        d.split_valid = down.splitValid ? 1 : 0;
        d.split_station_dt = down.splitValid ? static_cast<float>(down.splitDiffNs) : kNaNF;
        d.split_station_pull = down.splitValid ? static_cast<float>(down.splitPull) : kNaNF;
        d.passes_station_guard = Cal::passesDownstreamRefGuard(down, &evt) ? 1 : 0;
        d.unwrap_anomaly = (down.postTrimUnwrapAnomaly || down.postTrimSuspect16Ns) ? 1 : 0;
        d.pretrim_unwrap_anomaly = (evt.unwrapInterStationAnomaly || evt.hasSuspect16NsShift ||
                                    evt.dig2ShiftAnomaly || evt.anchorBcidPhaseAnomaly) ? 1 : 0;
    } else {
        auto solveSimple = [&](uint32_t mask, double& tOut, double& sigOut, int& nOut) -> bool {
            double wsum = 0.0, wt = 0.0;
            nOut = 0;
            for (int c = 2; c < kNumChannels; ++c) {
                if ((mask & (1u << c)) == 0u) continue;
                const auto& cr = evt.channels[c];
                if (!cr.valid || !std::isfinite(cr.tCalNs) || !(cr.sigmaCalNs > 0.0) || !std::isfinite(cr.sigmaCalNs)) continue;
                const double w = 1.0 / (cr.sigmaCalNs * cr.sigmaCalNs);
                wsum += w;
                wt += w * cr.tCalNs;
                ++nOut;
            }
            if (!(wsum > 0.0)) return false;
            tOut = wt / wsum;
            sigOut = 1.0 / std::sqrt(wsum);
            return true;
        };

        d.n_down_used = down.valid ? down.nUsed : 0;
        d.n_down_stations = down.valid ? countDistinctDownstreamStationsFromMask(down.usedMask) : 0;

        if (down.valid) {
            constexpr std::array<uint32_t, 5> kStMasks = {{
                (1u << 2) | (1u << 3),
                (1u << 4) | (1u << 5),
                (1u << 6) | (1u << 7),
                (1u << 8) | (1u << 9) | (1u << 10) | (1u << 11),
                (1u << 12) | (1u << 13)
            }};
            double minSt = std::numeric_limits<double>::infinity();
            double maxSt = -std::numeric_limits<double>::infinity();
            int nSt = 0;
            for (uint32_t sm : kStMasks) {
                double ts = 0.0, ss = 0.0;
                int ns = 0;
                if (solveSimple(down.usedMask & sm, ts, ss, ns)) {
                    minSt = std::min(minSt, ts);
                    maxSt = std::max(maxSt, ts);
                    ++nSt;
                }
            }
            d.max_station_spread = (nSt >= 2) ? static_cast<float>(maxSt - minSt) : 0.0f;
        }

        constexpr uint32_t kFrontMask = (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 7);
        constexpr uint32_t kBackMask = (1u << 8) | (1u << 9) | (1u << 10) | (1u << 11) | (1u << 12) | (1u << 13);
        double tF = 0.0, sF = 0.0, tB = 0.0, sB = 0.0;
        int nF = 0, nB = 0;
        if (down.valid && solveSimple(down.usedMask & kFrontMask, tF, sF, nF) &&
            solveSimple(down.usedMask & kBackMask, tB, sB, nB)) {
            d.split_valid = 1;
            d.split_station_dt = static_cast<float>(tF - tB);
            d.split_station_pull = static_cast<float>(std::abs(tF - tB) / std::hypot(sF, sB));
        }

        const auto untrim = TimingCalibrator::fitDownstreamReferenceMode(
            evt, DownstreamMode::TimingGeom, leadYTrig, &raw, allowedMask, 0u, cov);
        d.t0_down_untrimmed = untrim.valid ? static_cast<float>(untrim.t0Ns) : kNaNF;
        d.chi2_down_untrimmed = untrim.valid ? static_cast<float>(untrim.chi2) : kNaNF;
        d.n_down_trimmed = (down.valid && untrim.valid) ? std::max(0, untrim.nUsed - down.nUsed) : 0;
        d.trim_shift_ns = (down.valid && untrim.valid) ? static_cast<float>(down.t0Ns - untrim.t0Ns) : kNaNF;

        bool splitUntrimValid = false;
        double splitUntrimDiff = 0.0;
        double tFU = 0.0, sFU = 0.0, tBU = 0.0, sBU = 0.0;
        int nFU = 0, nBU = 0;
        if (untrim.valid && solveSimple(untrim.usedMask & kFrontMask, tFU, sFU, nFU) &&
            solveSimple(untrim.usedMask & kBackMask, tBU, sBU, nBU)) {
            splitUntrimValid = true;
            splitUntrimDiff = tFU - tBU;
        }

        bool unwrapAnom = false;
        if (evt.anchorChannel >= 0 && evt.anchorChannel < kNumChannels &&
            std::abs(evt.channels[evt.anchorChannel].t1Ns) > kQuarterClockPeriodNs) {
            unwrapAnom = true;
        }
        for (int c = 2; c < kNumChannels; ++c) {
            if (evt.channels[c].unwrapFailed) unwrapAnom = true;
            if (down.valid && evt.channels[c].valid &&
                std::abs(evt.channels[c].tCalNs - down.t0Ns) > kQuarterClockPeriodNs) {
                unwrapAnom = true;
            }
        }
        d.unwrap_anomaly = unwrapAnom ? 1 : 0;
        d.pretrim_unwrap_anomaly = d.unwrap_anomaly;

        bool guard = down.valid &&
            (down.nUsed >= 2) &&
            (d.n_down_stations >= 2) &&
            std::isfinite(down.t0Ns) && (std::abs(down.t0Ns) < 2.5) &&
            (down.ndof > 0) && std::isfinite(down.chi2) && ((down.chi2 / static_cast<double>(down.ndof)) < 10.0) &&
            std::isfinite(d.max_station_spread) && (d.max_station_spread <= 2.0f) &&
            (d.unwrap_anomaly == 0);
        if (guard) {
            if (d.split_valid) {
                guard = std::isfinite(d.split_station_dt) && (std::abs(d.split_station_dt) <= 1.5f) &&
                        std::isfinite(d.split_station_pull) && (d.split_station_pull <= 3.5f);
            } else {
                guard = (d.n_down_stations >= 3);
            }
        }
        if (guard && d.n_down_trimmed > 0) {
            if (splitUntrimValid && !d.split_valid && std::abs(splitUntrimDiff) > 1.5) {
                guard = false;
            }
            const int nUntrim = untrim.valid ? untrim.nUsed : down.nUsed;
            const bool highMult = (down.nUsed >= 4) && (d.n_down_stations >= 3) && (d.split_valid != 0) &&
                                  (d.n_down_trimmed * 3 <= nUntrim);
            if (!highMult && (!std::isfinite(d.trim_shift_ns) || std::abs(d.trim_shift_ns) > 0.75f)) {
                guard = false;
            }
        }
        d.passes_station_guard = guard ? 1 : 0;
    }
    return d;
}

template <typename Cal = TimingCalibrator>
inline double computeDeltaTSigmaUnified(
    const TimingCalib::EventTimingOutput& evt,
    const TimingCalib::DownstreamRefResult& down,
    int targetCh,
    const TimingCalib::TimingCovarianceModel& cov = TimingCalib::TimingCovarianceModel::defaultGls()) noexcept {
    if (!down.valid || targetCh < 0 || targetCh >= kNumChannels || !evt.channels[targetCh].valid) {
        return kNaN;
    }
    if constexpr (HasComputeDeltaTSigmaFn<Cal>::value) {
        return Cal::computeDeltaTSigma(evt, down, targetCh, cov);
    } else {
        return std::hypot(evt.channels[targetCh].sigmaCalNs, down.sigmaT0Ns);
    }
}

// Disjoint 4-station masks for zero-covariance split ABCD (u0 vs Veto, u1 vs Timing+Preshower)
constexpr uint32_t kMaskDownA =
    (1u << static_cast<int>(TimingChannel::Veto10)) |
    (1u << static_cast<int>(TimingChannel::Veto11)) |
    (1u << static_cast<int>(TimingChannel::Veto20)) |
    (1u << static_cast<int>(TimingChannel::Veto21));

constexpr uint32_t kMaskDownB =
    (1u << static_cast<int>(TimingChannel::Timing01)) |
    (1u << static_cast<int>(TimingChannel::Timing23)) |
    (1u << static_cast<int>(TimingChannel::Preshower0)) |
    (1u << static_cast<int>(TimingChannel::Preshower1));

// Region identifiers stored in t4_tail_events
enum T4Region : uint8_t {
    REG_KIN_SR = 1,
    REG_CR_GEOM_OUTER = 2,
    REG_CR_GEOM_HITHETA = 3,
    REG_CR_EDGE_VN = 4,
    REG_NONCOLL_B1 = 5,
    REG_NONCOLL_UNPAIRED = 6,
    REG_NONCOLL_EMPTY = 7,
    REG_COSMIC = 8,
};

// Flag bitmasks for t4_tail_events.flags
constexpr uint16_t kFlagHasRedQ = 1u << 0;
constexpr uint16_t kFlagPassPhysTrig = 1u << 1;
constexpr uint16_t kFlagDownOk = 1u << 2;
constexpr uint16_t kFlagDownAValid = 1u << 3;
constexpr uint16_t kFlagDownBValid = 1u << 4;
constexpr uint16_t kFlagDownAGE2 = 1u << 5;
constexpr uint16_t kFlagDownBGE2 = 1u << 6;
constexpr uint16_t kFlagVn0Valid = 1u << 7;
constexpr uint16_t kFlagVn1Valid = 1u << 8;
constexpr uint16_t kFlagV20St512 = 1u << 9;
constexpr uint16_t kFlagPromptSub = 1u << 10;
constexpr uint16_t kFlagPassLeadTrk = 1u << 11;

// Exact fiducial / CaloNu geometry boundaries copied from RDFDefines.h
bool inFaserNuBoxExact(double x, double y, double z) {
    return (x > -115.0 && x < 135.0) &&
           (y > -171.0 && y < 129.0) &&
           (z > -3000.0 && z < -1950.0);
}

bool inLeadBlockExact(double x, double y, double z) {
    return (x > -300.0 && x < 300.0) &&
           (y > -300.0 && y < 300.0) &&
           (z > -1769.65 && z < -1619.65);
}

bool inCaloNuPMTExact(double z) {
    return (z >= -2928.0 && z <= -2812.0);
}

bool isGenieCaloNuRun(int run) {
    return (run >= 200137 && run <= 200147) || (run >= 200172 && run <= 200183);
}

uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

double deterministicUniform01(int32_t run, int64_t eventID, uint64_t salt) {
    const uint64_t h = splitmix64(
        static_cast<uint64_t>(run) * 0x9e3779b97f4a7c15ULL ^
        static_cast<uint64_t>(eventID) ^ salt);
    constexpr double kInv2Pow53 = 1.0 / 9007199254740992.0;
    return static_cast<double>(h >> 11) * kInv2Pow53;
}

std::vector<std::string> splitCommaList(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

std::vector<std::string> readListFile(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        throw std::runtime_error("Cannot open input-list file: " + path);
    }
    std::vector<std::string> out;
    std::string line;
    while (std::getline(ifs, line)) {
        const auto pos = line.find_first_not_of(" \t\r\n");
        if (pos == std::string::npos || line[pos] == '#') continue;
        const auto end = line.find_last_not_of(" \t\r\n");
        out.push_back(line.substr(pos, end - pos + 1));
    }
    return out;
}

struct TaskSpec {
    std::string taskId;
    int year{0};
    int run{0};
    std::vector<std::string> files;
};

struct SchemaSignature {
    bool hasVetoSt{false};
    bool hasTimeNotLocaltime{false};
    bool hasNativeVeto11{false};
    bool hasPreshower23{false};
    bool hasMuon{false};
    bool hasBcidTrig{false};
    bool hasReducedCharge{false};
    bool hasVetoGm{false};
    bool hasInboundB1{false};
    bool hasUnpairedB1{false};
    bool hasUnpairedB2{false};
    bool hasTruth{false};
    std::string eventIDType{"Int_t"};
    std::string eventTimeType{"UInt_t"};
    std::string nLayersType{"ROOT::VecOps::RVec<unsigned int>"};

    std::string key() const {
        return std::string(hasVetoSt ? "1" : "0") +
               (hasTimeNotLocaltime ? "1" : "0") +
               (hasNativeVeto11 ? "1" : "0") +
               (hasPreshower23 ? "1" : "0") +
               (hasMuon ? "1" : "0") +
               (hasBcidTrig ? "1" : "0") +
               (hasReducedCharge ? "1" : "0") +
               (hasVetoGm ? "1" : "0") +
               (hasInboundB1 ? "1" : "0") +
               (hasUnpairedB1 ? "1" : "0") +
               (hasUnpairedB2 ? "1" : "0") +
               (hasTruth ? "1" : "0") + "|" +
               eventIDType + "|" + eventTimeType + "|" + nLayersType;
    }
};

bool probeFileSchema(const std::string& fpath, SchemaSignature& sigOut) {
    const std::string openPath = ScannerIo::normalizeEosToXrootd(fpath);
    std::unique_ptr<TFile> tf(TFile::Open(openPath.c_str(), "READ"));
    if (!tf || tf->IsZombie()) {
        throw std::runtime_error("Cannot open ROOT file: " + fpath);
    }
    auto* tree = tf->Get<TTree>("nt");
    if (!tree) {
        throw std::runtime_error("Missing 'nt' tree in file: " + fpath);
    }
    if (tree->GetEntries() <= 0) {
        return false;
    }
    const auto probe = ScannerIo::probeSchemaFast(tree, {"eventID", "eventTime", "Track_nLayers"});
    SchemaSignature sig;
    sig.hasVetoSt = probe.has("VetoSt10_raw_charge");
    sig.hasTimeNotLocaltime = !probe.has("VetoNu0_localtime") && probe.has("VetoNu0_time");
    sig.hasNativeVeto11 = probe.has("Veto11_raw_charge") || probe.has("VetoSt11_raw_charge");
    sig.hasPreshower23 = probe.has("Preshower2_raw_charge") && probe.has("Preshower3_raw_charge");
    sig.hasMuon = probe.has("Muon0_raw_charge") && probe.has("Muon1_raw_charge") &&
                  probe.has("Track_X_atMuon1") && probe.has("Track_X_atMuon2");
    sig.hasBcidTrig = probe.has("VetoNu0_bcidtime") && probe.has("VetoNu0_triggertime");
    sig.hasReducedCharge = probe.has("VetoNu0_reduced_charge") && probe.has("VetoNu1_reduced_charge");
    sig.hasVetoGm = probe.has("VetoGm0_raw_charge") && probe.has("VetoGm1_raw_charge");
    sig.hasInboundB1 = probe.has("distanceToInboundB1");
    sig.hasUnpairedB1 = probe.has("distanceToUnpairedB1");
    sig.hasUnpairedB2 = probe.has("distanceToUnpairedB2");
    sig.hasTruth = probe.has("truth_pdg") && probe.has("truth_dec_z") && probe.has("truth_pz");

    sig.eventIDType = probe.has("eventID") ? probe.typeOf("eventID", "Int_t") : "Int_t";
    sig.eventTimeType = probe.has("eventTime") ? probe.typeOf("eventTime", "UInt_t") : "UInt_t";
    sig.nLayersType = probe.typeOf("Track_nLayers", "ROOT::VecOps::RVec<unsigned int>");
    sigOut = sig;
    return true;
}

std::vector<std::string> collectT4ActiveBranches(const SchemaSignature& sig, bool bypassGrl, bool isGenie) {
    std::vector<std::string> branches = {
        "run", "eventID", "distanceToCollidingBCID", "inputBits", "longTracks",
        "Track_pz0", "Track_px0", "Track_py0", "Track_nLayers", "Track_nDoF", "Track_Chi2", "Track_r_atMaxRadius",
        "Track_X_atVetoNu", "Track_Y_atVetoNu",
        "Track_X_atVetoStation1", "Track_Y_atVetoStation1",
        "Track_X_atVetoStation2", "Track_Y_atVetoStation2",
        "Track_X_atTrig", "Track_Y_atTrig",
        "Track_X_atPreshower1", "Track_Y_atPreshower1",
        "Track_X_atPreshower2", "Track_Y_atPreshower2",
        "Track_X_atMuon1", "Track_Y_atMuon1",
        "Track_X_atMuon2", "Track_Y_atMuon2",
        "Timing0_charge", "Timing1_charge", "Timing2_charge", "Timing3_charge",
        "Preshower0_charge", "Preshower1_charge",
        "VetoNu0_reduced_charge", "VetoNu1_reduced_charge"
    };
    if (!bypassGrl) branches.emplace_back("eventTime");
    if (sig.hasInboundB1) branches.emplace_back("distanceToInboundB1");
    if (sig.hasUnpairedB1) branches.emplace_back("distanceToUnpairedB1");
    if (sig.hasUnpairedB2) branches.emplace_back("distanceToUnpairedB2");
    if (sig.hasVetoGm) {
        branches.emplace_back("VetoGm0_raw_charge");
        branches.emplace_back("VetoGm1_raw_charge");
    }
    if (isGenie && sig.hasTruth) {
        branches.emplace_back("truth_pdg");
        branches.emplace_back("truth_dec_x");
        branches.emplace_back("truth_dec_y");
        branches.emplace_back("truth_dec_z");
        branches.emplace_back("truth_pz");
    }
    const std::string v20 = sig.hasVetoSt ? "VetoSt20" : "Veto20";
    const std::string v21 = sig.hasVetoSt ? "VetoSt21" : "Veto21";
    branches.push_back(v20 + "_charge");
    branches.push_back(v21 + "_charge");
    const std::string timeSuf = sig.hasTimeNotLocaltime ? "_time" : "_localtime";
    const std::array<std::string, 16> pfxs = {{
        "VetoNu0", "VetoNu1",
        sig.hasVetoSt ? "VetoSt10" : "Veto10",
        sig.hasVetoSt ? "VetoSt11" : "Veto11",
        v20, v21,
        "Timing0", "Timing1", "Timing2", "Timing3",
        "Preshower0", "Preshower1", "Preshower2", "Preshower3",
        "Muon0", "Muon1"
    }};
    for (const auto& p : pfxs) {
        branches.push_back(p + "_status");
        branches.push_back(p + "_bcidtime");
        branches.push_back(p + "_triggertime");
        branches.push_back(p + timeSuf);
        branches.push_back(p + "_raw_charge");
        branches.push_back(p + "_width");
    }
    return branches;
}

struct T4PreStats {
    uint64_t nTotal{0};
    uint64_t nGrlFail{0};
    uint64_t nNoRunOffsets{0};
    uint64_t nColliding{0};
    uint64_t nCollidingPhysTrig{0};
    uint64_t nBeam1{0};
    uint64_t nBeam1PhysTrig{0};
    uint64_t nUnpaired{0};
    uint64_t nUnpairedPhysTrig{0};
    uint64_t nEmptyBcid{0};
    uint64_t nEmptyBcidPhysTrig{0};
    uint64_t nAccDenomNonColl{0};
    uint64_t nAccVn0Q30{0};
    uint64_t nAccVn1Q30{0};
    uint64_t nAccVnBothQ30{0};
    uint64_t nAccVn0Q40{0};
    uint64_t nAccVn1Q40{0};
};

struct ScannerTrackData {
    int nTracks{0};
    double leadPz0GeV{kNaN};
    uint32_t leadNLayers{0};
    double leadNDoF{kNaN};
    double leadChi2NDF{kNaN};
    double leadRMax{kNaN};
    double leadThetaMrad{kNaN};
    std::array<double, 8> x{};
    std::array<double, 8> y{};
    std::array<bool, 8> validPos{};
};

struct ScannerEventAux {
    float veto20Charge{0.0f};
    float veto21Charge{0.0f};
    float timingTopCharge{0.0f};
    float timingBottomCharge{0.0f};
    float preshower0Charge{0.0f};
    float preshower1Charge{0.0f};
    float vetoNu0ReducedCharge{-1.0f};
    float vetoNu1ReducedCharge{-1.0f};
    float vetoGmMaxCharge{-1.0f};
    int32_t vn0Status{0};
    int32_t vn1Status{0};
    int32_t v20Status{0};
    int32_t v21Status{0};
    std::array<int32_t, 4> timingStatus{-1, -1, -1, -1};
    uint8_t genieClass{0};     // 0: N/A or non-GENIE, 1: fiducial nu_mu CC, 2: other neutrino interaction
    bool vetoCaloNuPmt{false}; // true if MC in CaloNu run and truth_dec_z inside CaloNu PMT
};

inline void accumulateT4StationStatusCounts(
    uint64_t counts[kNumStations][6],
    const RawInputArray& raw,
    const std::array<int32_t, 4>& timingSt) noexcept {
    const auto& meta = TimingCalibrator::channelMetadata();
    for (int c = 0; c < kNumChannels; ++c) {
        if (c == static_cast<int>(TimingChannel::Timing01) ||
            c == static_cast<int>(TimingChannel::Timing23)) {
            continue;
        }
        if (!raw[c].present) continue;
        const int s = static_cast<int>(meta[c].station);
        ++counts[s][waveformStatusBucket(raw[c].rawStatus)];
    }
    const int sTim = static_cast<int>(TimingCalib::TimingStation::Timing);
    for (int p = 0; p < 4; ++p) {
        ++counts[sTim][waveformStatusBucket(timingSt[p])];
    }
}

constexpr std::array<int, kNumChannels> kChannelPlaneIdx = {{
    0, 0, // VetoNu0, VetoNu1
    1, 1, // Veto10, Veto11
    2, 2, // Veto20, Veto21
    3, 3, // Timing01, Timing23
    4, 5, // Preshower0, Preshower1
    4, 5, // Preshower2, Preshower3
    6, 7  // Muon0, Muon1
}};

struct FastHist1D {
    int nBins{0};
    double xMin{0.0};
    double xMax{1.0};
    double invWidth{1.0};
    std::vector<uint64_t> bins;
    uint64_t underflow{0};
    uint64_t overflow{0};

    void init(int nb, double xmin, double xmax) {
        nBins = nb;
        xMin = xmin;
        xMax = xmax;
        invWidth = static_cast<double>(nb) / (xmax - xmin);
        bins.assign(static_cast<size_t>(nb), 0ULL);
        underflow = 0;
        overflow = 0;
    }

    void fill(double x) {
        if (!std::isfinite(x)) return;
        if (x < xMin) { ++underflow; return; }
        if (x >= xMax) { ++overflow; return; }
        int b = static_cast<int>((x - xMin) * invWidth);
        if (b < 0) b = 0;
        if (b >= nBins) b = nBins - 1;
        ++bins[static_cast<size_t>(b)];
    }

    void addFrom(const FastHist1D& other) {
        if (bins.empty()) { *this = other; return; }
        for (size_t i = 0; i < bins.size(); ++i) bins[i] += other.bins[i];
        underflow += other.underflow;
        overflow += other.overflow;
    }

    TH1D toTH1D(const std::string& name, const std::string& title) const {
        TH1D h(name.c_str(), title.c_str(), nBins, xMin, xMax);
        h.SetBinContent(0, static_cast<double>(underflow));
        for (int b = 0; b < nBins; ++b) {
            h.SetBinContent(b + 1, static_cast<double>(bins[static_cast<size_t>(b)]));
        }
        h.SetBinContent(nBins + 1, static_cast<double>(overflow));
        return h;
    }
};

struct CovAccum {
    uint64_t n{0};
    double sx{0.0};
    double sy{0.0};
    double sxx{0.0};
    double syy{0.0};
    double sxy{0.0};

    void fill(double x, double y) {
        if (!std::isfinite(x) || !std::isfinite(y)) return;
        ++n;
        sx += x;
        sy += y;
        sxx += x * x;
        syy += y * y;
        sxy += x * y;
    }

    void addFrom(const CovAccum& o) {
        n += o.n;
        sx += o.sx;
        sy += o.sy;
        sxx += o.sxx;
        syy += o.syy;
        sxy += o.sxy;
    }
};

struct T4RunStats {
    bool initialized{false};
    int run{0};
    bool isMC{false};
    bool isCosmic{false};
    bool hasReducedCharge{false};
    bool hasVetoGm{false};

    uint64_t nTotal{0};
    uint64_t nGrlFail{0};
    uint64_t nNoRunOffsets{0};
    uint64_t nColliding{0};
    uint64_t nCollidingPhysTrig{0};
    uint64_t nBeam1{0};
    uint64_t nBeam1PhysTrig{0};
    uint64_t nUnpaired{0};
    uint64_t nUnpairedPhysTrig{0};
    uint64_t nEmptyBcid{0};
    uint64_t nEmptyBcidPhysTrig{0};

    // Unbiased accidental VetoNu monitor on non-colliding crossings (without downstream track req)
    uint64_t nAccDenomNonColl{0};
    uint64_t nAccVn0Q30{0};
    uint64_t nAccVn1Q30{0};
    uint64_t nAccVnBothQ30{0};
    uint64_t nAccVn0Q40{0};
    uint64_t nAccVn1Q40{0};
    uint64_t nAccVn0DelayedT1{0};
    uint64_t nAccVn1DelayedT1{0};

    uint64_t nBlinded{0};
    uint64_t nCosmicLongTrk{0};
    uint64_t nCosmicDownScintTrk20{0};
    uint64_t nCosmicDownTrk{0};
    uint64_t nCosmicDownTrkNoOff{0};

    // Region counts (passing CaloNuClean + BaseDownTrk)
    uint64_t nSrZoneARed30{0};
    uint64_t nSrZoneARaw40{0};
    uint64_t nSrPrompt2HitDt1p0{0};
    uint64_t nSrPrompt2HitDt1p5{0};
    uint64_t nSrPrompt2HitU1p0{0};
    uint64_t nSrPrompt2HitU1p5{0};
    uint64_t nSrPrompt1Hit0Red30{0};
    uint64_t nSrPrompt1Hit1Red30{0};
    uint64_t nSrPrompt1Hit0Raw40{0};
    uint64_t nSrPrompt1Hit1Raw40{0};

    uint64_t nGeomAll{0};
    uint64_t nGeomZoneARed30{0};
    uint64_t nGeomZoneARaw40{0};
    uint64_t nGeomPrompt2HitU1p0{0};
    uint64_t nGeomPrompt2HitDt1p0{0};
    uint64_t nGeomPrompt1Hit0Red30{0};
    uint64_t nGeomPrompt1Hit1Red30{0};
    uint64_t nGeomPrompt1Hit0Raw40{0};
    uint64_t nGeomPrompt1Hit1Raw40{0};

    uint64_t nEdgeVnAll{0};
    uint64_t nEdgeVnZoneARed30{0};
    uint64_t nEdgeVnZoneBRed30{0};

    uint64_t nNonCollB1DownTrk{0};
    uint64_t nNonCollUnpDownTrk{0};
    uint64_t nNonCollEmptyDownTrk{0};

    // Stage 220 (BUG-6): Phase-decoupled non-colliding cosmic B5 counters (strictly non-colliding!)
    uint64_t nNonCollB1DownOkNom{0};
    uint64_t nNonCollB1DownOkPhaseFree{0};
    uint64_t nNonCollUnpDownOkNom{0};
    uint64_t nNonCollUnpDownOkPhaseFree{0};
    uint64_t nNonCollEmptyDownOkNom{0};
    uint64_t nNonCollEmptyDownOkPhaseFree{0};
    uint64_t nCosmicDownOkNom{0};
    uint64_t nCosmicDownOkPhaseFree{0};
    uint64_t nNonCollEmptyZoneBDelayedNom{0};
    uint64_t nNonCollEmptyZoneBDelayedPhaseFree{0};
    uint64_t nCosmicZoneBDelayedNom{0};
    uint64_t nCosmicZoneBDelayedPhaseFree{0};

    // Stage 220 (BUG-1): Pre-trim vs post-trim unwrap anomaly counts on colliding SR
    uint64_t nSrPreTrimUnwrapAnom{0};
    uint64_t nSrPostTrimUnwrapAnom{0};

    // Stage 220 (P1-2): Unblinded CR-LowPz ([25,45), [45,68), [68,90) GeV) tail & dt10 cut counters
    uint64_t nLowPzAll[3]{};
    uint64_t nLowPzDownOk[3]{};
    uint64_t nLowPz2HitPrompt[3]{};
    uint64_t nLowPzTailGt1p5[3]{};
    uint64_t nLowPzTailGt3p5[3]{};
    uint64_t nLowPzTailGt3p5Dt10Cut[3]{};

    // Stage 220 (P0-2c): Per-station waveform status breakdown counters
    // Kept separate between strictly unbiased CR-LowPz (< 90 GeV) and unblinded REG_KIN_SR
    // to prevent SR Zone-B blinding censorship from biasing Data-vs-MC status efficiency comparisons.
    uint64_t stationStatusCountsLowPz[kNumStations][6]{};
    uint64_t stationStatusCountsSr[kNumStations][6]{};

    // Covariance accumulators for (u0, u1) vs (dt0, dt1)
    CovAccum covSrU1p0;
    CovAccum covSrDt1p0;
    CovAccum covSrU1p5;
    CovAccum covSrDt1p5;
    CovAccum covGeomU1p0;
    CovAccum covGeomDt1p0;
    CovAccum covGeomU1p5;
    CovAccum covGeomDt1p5;
    CovAccum covSrU1p0St512;
    CovAccum covSrDt1p0St512;

    void init(int r, bool mc, bool cos, bool redQ, bool vgm) {
        if (initialized) return;
        initialized = true;
        run = r;
        isMC = mc;
        isCosmic = cos;
        hasReducedCharge = redQ;
        hasVetoGm = vgm;
    }

    void mergeFrom(const T4RunStats& o) {
        if (!initialized) init(o.run, o.isMC, o.isCosmic, o.hasReducedCharge, o.hasVetoGm);
        hasReducedCharge = hasReducedCharge || o.hasReducedCharge;
        hasVetoGm = hasVetoGm || o.hasVetoGm;
        nTotal += o.nTotal;
        nGrlFail += o.nGrlFail;
        nNoRunOffsets += o.nNoRunOffsets;
        nColliding += o.nColliding;
        nCollidingPhysTrig += o.nCollidingPhysTrig;
        nBeam1 += o.nBeam1;
        nBeam1PhysTrig += o.nBeam1PhysTrig;
        nUnpaired += o.nUnpaired;
        nUnpairedPhysTrig += o.nUnpairedPhysTrig;
        nEmptyBcid += o.nEmptyBcid;
        nEmptyBcidPhysTrig += o.nEmptyBcidPhysTrig;

        nAccDenomNonColl += o.nAccDenomNonColl;
        nAccVn0Q30 += o.nAccVn0Q30;
        nAccVn1Q30 += o.nAccVn1Q30;
        nAccVnBothQ30 += o.nAccVnBothQ30;
        nAccVn0Q40 += o.nAccVn0Q40;
        nAccVn1Q40 += o.nAccVn1Q40;
        nAccVn0DelayedT1 += o.nAccVn0DelayedT1;
        nAccVn1DelayedT1 += o.nAccVn1DelayedT1;

        nBlinded += o.nBlinded;
        nCosmicLongTrk += o.nCosmicLongTrk;
        nCosmicDownScintTrk20 += o.nCosmicDownScintTrk20;
        nCosmicDownTrk += o.nCosmicDownTrk;
        nCosmicDownTrkNoOff += o.nCosmicDownTrkNoOff;

        nSrZoneARed30 += o.nSrZoneARed30;
        nSrZoneARaw40 += o.nSrZoneARaw40;
        nSrPrompt2HitDt1p0 += o.nSrPrompt2HitDt1p0;
        nSrPrompt2HitDt1p5 += o.nSrPrompt2HitDt1p5;
        nSrPrompt2HitU1p0 += o.nSrPrompt2HitU1p0;
        nSrPrompt2HitU1p5 += o.nSrPrompt2HitU1p5;
        nSrPrompt1Hit0Red30 += o.nSrPrompt1Hit0Red30;
        nSrPrompt1Hit1Red30 += o.nSrPrompt1Hit1Red30;
        nSrPrompt1Hit0Raw40 += o.nSrPrompt1Hit0Raw40;
        nSrPrompt1Hit1Raw40 += o.nSrPrompt1Hit1Raw40;

        nGeomAll += o.nGeomAll;
        nGeomZoneARed30 += o.nGeomZoneARed30;
        nGeomZoneARaw40 += o.nGeomZoneARaw40;
        nGeomPrompt2HitU1p0 += o.nGeomPrompt2HitU1p0;
        nGeomPrompt2HitDt1p0 += o.nGeomPrompt2HitDt1p0;
        nGeomPrompt1Hit0Red30 += o.nGeomPrompt1Hit0Red30;
        nGeomPrompt1Hit1Red30 += o.nGeomPrompt1Hit1Red30;
        nGeomPrompt1Hit0Raw40 += o.nGeomPrompt1Hit0Raw40;
        nGeomPrompt1Hit1Raw40 += o.nGeomPrompt1Hit1Raw40;

        nEdgeVnAll += o.nEdgeVnAll;
        nEdgeVnZoneARed30 += o.nEdgeVnZoneARed30;
        nEdgeVnZoneBRed30 += o.nEdgeVnZoneBRed30;

        nNonCollB1DownTrk += o.nNonCollB1DownTrk;
        nNonCollUnpDownTrk += o.nNonCollUnpDownTrk;
        nNonCollEmptyDownTrk += o.nNonCollEmptyDownTrk;

        nNonCollB1DownOkNom += o.nNonCollB1DownOkNom;
        nNonCollB1DownOkPhaseFree += o.nNonCollB1DownOkPhaseFree;
        nNonCollUnpDownOkNom += o.nNonCollUnpDownOkNom;
        nNonCollUnpDownOkPhaseFree += o.nNonCollUnpDownOkPhaseFree;
        nNonCollEmptyDownOkNom += o.nNonCollEmptyDownOkNom;
        nNonCollEmptyDownOkPhaseFree += o.nNonCollEmptyDownOkPhaseFree;
        nCosmicDownOkNom += o.nCosmicDownOkNom;
        nCosmicDownOkPhaseFree += o.nCosmicDownOkPhaseFree;
        nNonCollEmptyZoneBDelayedNom += o.nNonCollEmptyZoneBDelayedNom;
        nNonCollEmptyZoneBDelayedPhaseFree += o.nNonCollEmptyZoneBDelayedPhaseFree;
        nCosmicZoneBDelayedNom += o.nCosmicZoneBDelayedNom;
        nCosmicZoneBDelayedPhaseFree += o.nCosmicZoneBDelayedPhaseFree;

        nSrPreTrimUnwrapAnom += o.nSrPreTrimUnwrapAnom;
        nSrPostTrimUnwrapAnom += o.nSrPostTrimUnwrapAnom;

        for (int b = 0; b < 3; ++b) {
            nLowPzAll[b] += o.nLowPzAll[b];
            nLowPzDownOk[b] += o.nLowPzDownOk[b];
            nLowPz2HitPrompt[b] += o.nLowPz2HitPrompt[b];
            nLowPzTailGt1p5[b] += o.nLowPzTailGt1p5[b];
            nLowPzTailGt3p5[b] += o.nLowPzTailGt3p5[b];
            nLowPzTailGt3p5Dt10Cut[b] += o.nLowPzTailGt3p5Dt10Cut[b];
        }
        for (int s = 0; s < kNumStations; ++s) {
            for (int b = 0; b < 6; ++b) {
                stationStatusCountsLowPz[s][b] += o.stationStatusCountsLowPz[s][b];
                stationStatusCountsSr[s][b] += o.stationStatusCountsSr[s][b];
            }
        }

        covSrU1p0.addFrom(o.covSrU1p0);
        covSrDt1p0.addFrom(o.covSrDt1p0);
        covSrU1p5.addFrom(o.covSrU1p5);
        covSrDt1p5.addFrom(o.covSrDt1p5);
        covGeomU1p0.addFrom(o.covGeomU1p0);
        covGeomDt1p0.addFrom(o.covGeomDt1p0);
        covGeomU1p5.addFrom(o.covGeomU1p5);
        covGeomDt1p5.addFrom(o.covGeomDt1p5);
        covSrU1p0St512.addFrom(o.covSrU1p0St512);
        covSrDt1p0St512.addFrom(o.covSrDt1p0St512);
    }
};

struct T4PeriodHists {
    bool initialized{false};
    std::string period;

    FastHist1D hSrU0Prompt, hSrU1Prompt, hSrDt0Prompt, hSrDt1Prompt;
    FastHist1D hGeomU0, hGeomU1, hGeomDt0, hGeomDt1;
    FastHist1D hSrRvn2Hit, hSrRvn1Hit0, hSrRvn1Hit1;
    FastHist1D hSrRvn1Hit0Raw40, hSrRvn1Hit1Raw40;
    FastHist1D hGeomRvn2Hit, hGeomRvn1Hit0, hGeomRvn1Hit1;
    FastHist1D hSrQ0Prompt, hSrQ1Prompt, hGeomQ0Prompt, hGeomQ1Prompt;
    FastHist1D hGeomDt0HiQ, hGeomDt1HiQ, hGeomDt0W12, hGeomDt1W12;
    FastHist1D hGeomWidthPrompt, hGeomWidthPosTail;
    FastHist1D hDownT1Sat;

    // Stage 220 (BUG-6): Phase-free non-colliding cosmic diagnostics
    FastHist1D hNonCollT0DownPhaseFree;
    FastHist1D hNonCollDt0PhaseFree, hNonCollDt1PhaseFree;

    // Stage 220 (P1-2 & P1-5b): Unblinded CR-LowPz ([25,45), [45,68), [68,90) GeV) & |VetoNu_dt10| < 2.5 ns histograms
    std::array<FastHist1D, 3> hLowPzDt0;
    std::array<FastHist1D, 3> hLowPzDt1;
    std::array<FastHist1D, 3> hLowPzDt10;
    std::array<FastHist1D, 3> hLowPzDt0Dt10Cut;
    std::array<FastHist1D, 3> hLowPzDt1Dt10Cut;
    FastHist1D hGeomDt10, hGeomDt0Dt10Cut, hGeomDt1Dt10Cut;
    FastHist1D hSrDt10Prompt;

    void init(const std::string& p) {
        if (initialized) return;
        initialized = true;
        period = p;
        // 0.1 ns bins over [-25, +35] ns (Data SR strictly zero above +1.5 ns)
        hSrU0Prompt.init(600, -25.0, 35.0);
        hSrU1Prompt.init(600, -25.0, 35.0);
        hSrDt0Prompt.init(600, -25.0, 35.0);
        hSrDt1Prompt.init(600, -25.0, 35.0);
        hGeomU0.init(600, -25.0, 35.0);
        hGeomU1.init(600, -25.0, 35.0);
        hGeomDt0.init(600, -25.0, 35.0);
        hGeomDt1.init(600, -25.0, 35.0);
        hSrRvn2Hit.init(36, 0.0, 180.0);
        hSrRvn1Hit0.init(36, 0.0, 180.0);
        hSrRvn1Hit1.init(36, 0.0, 180.0);
        hSrRvn1Hit0Raw40.init(36, 0.0, 180.0);
        hSrRvn1Hit1Raw40.init(36, 0.0, 180.0);
        hGeomRvn2Hit.init(36, 0.0, 180.0);
        hGeomRvn1Hit0.init(36, 0.0, 180.0);
        hGeomRvn1Hit1.init(36, 0.0, 180.0);
        hSrQ0Prompt.init(100, 0.0, 500.0);
        hSrQ1Prompt.init(100, 0.0, 500.0);
        hGeomQ0Prompt.init(100, 0.0, 500.0);
        hGeomQ1Prompt.init(100, 0.0, 500.0);
        hGeomDt0HiQ.init(600, -25.0, 35.0);
        hGeomDt1HiQ.init(600, -25.0, 35.0);
        hGeomDt0W12.init(600, -25.0, 35.0);
        hGeomDt1W12.init(600, -25.0, 35.0);
        hGeomWidthPrompt.init(100, 0.0, 25.0);
        hGeomWidthPosTail.init(100, 0.0, 25.0);
        hDownT1Sat.init(500, -kHalfClockPeriodNs, kHalfClockPeriodNs);

        hNonCollT0DownPhaseFree.init(500, -kHalfClockPeriodNs, kHalfClockPeriodNs);
        hNonCollDt0PhaseFree.init(600, -25.0, 35.0);
        hNonCollDt1PhaseFree.init(600, -25.0, 35.0);
        for (int b = 0; b < 3; ++b) {
            hLowPzDt0[b].init(600, -25.0, 35.0);
            hLowPzDt1[b].init(600, -25.0, 35.0);
            hLowPzDt10[b].init(400, -10.0, 10.0);
            hLowPzDt0Dt10Cut[b].init(600, -25.0, 35.0);
            hLowPzDt1Dt10Cut[b].init(600, -25.0, 35.0);
        }
        hGeomDt10.init(400, -10.0, 10.0);
        hGeomDt0Dt10Cut.init(600, -25.0, 35.0);
        hGeomDt1Dt10Cut.init(600, -25.0, 35.0);
        hSrDt10Prompt.init(400, -10.0, 10.0);
    }

    void mergeFrom(const T4PeriodHists& o) {
        if (!initialized) init(o.period);
        hSrU0Prompt.addFrom(o.hSrU0Prompt);
        hSrU1Prompt.addFrom(o.hSrU1Prompt);
        hSrDt0Prompt.addFrom(o.hSrDt0Prompt);
        hSrDt1Prompt.addFrom(o.hSrDt1Prompt);
        hGeomU0.addFrom(o.hGeomU0);
        hGeomU1.addFrom(o.hGeomU1);
        hGeomDt0.addFrom(o.hGeomDt0);
        hGeomDt1.addFrom(o.hGeomDt1);
        hSrRvn2Hit.addFrom(o.hSrRvn2Hit);
        hSrRvn1Hit0.addFrom(o.hSrRvn1Hit0);
        hSrRvn1Hit1.addFrom(o.hSrRvn1Hit1);
        hSrRvn1Hit0Raw40.addFrom(o.hSrRvn1Hit0Raw40);
        hSrRvn1Hit1Raw40.addFrom(o.hSrRvn1Hit1Raw40);
        hGeomRvn2Hit.addFrom(o.hGeomRvn2Hit);
        hGeomRvn1Hit0.addFrom(o.hGeomRvn1Hit0);
        hGeomRvn1Hit1.addFrom(o.hGeomRvn1Hit1);
        hSrQ0Prompt.addFrom(o.hSrQ0Prompt);
        hSrQ1Prompt.addFrom(o.hSrQ1Prompt);
        hGeomQ0Prompt.addFrom(o.hGeomQ0Prompt);
        hGeomQ1Prompt.addFrom(o.hGeomQ1Prompt);
        hGeomDt0HiQ.addFrom(o.hGeomDt0HiQ);
        hGeomDt1HiQ.addFrom(o.hGeomDt1HiQ);
        hGeomDt0W12.addFrom(o.hGeomDt0W12);
        hGeomDt1W12.addFrom(o.hGeomDt1W12);
        hGeomWidthPrompt.addFrom(o.hGeomWidthPrompt);
        hGeomWidthPosTail.addFrom(o.hGeomWidthPosTail);
        hDownT1Sat.addFrom(o.hDownT1Sat);
        hNonCollT0DownPhaseFree.addFrom(o.hNonCollT0DownPhaseFree);
        hNonCollDt0PhaseFree.addFrom(o.hNonCollDt0PhaseFree);
        hNonCollDt1PhaseFree.addFrom(o.hNonCollDt1PhaseFree);
        for (int b = 0; b < 3; ++b) {
            hLowPzDt0[b].addFrom(o.hLowPzDt0[b]);
            hLowPzDt1[b].addFrom(o.hLowPzDt1[b]);
            hLowPzDt10[b].addFrom(o.hLowPzDt10[b]);
            hLowPzDt0Dt10Cut[b].addFrom(o.hLowPzDt0Dt10Cut[b]);
            hLowPzDt1Dt10Cut[b].addFrom(o.hLowPzDt1Dt10Cut[b]);
        }
        hGeomDt10.addFrom(o.hGeomDt10);
        hGeomDt0Dt10Cut.addFrom(o.hGeomDt0Dt10Cut);
        hGeomDt1Dt10Cut.addFrom(o.hGeomDt1Dt10Cut);
        hSrDt10Prompt.addFrom(o.hSrDt10Prompt);
    }
};

struct T4TailRecord {
    int32_t run{0};
    int64_t eventID{0};
    uint8_t region{0};
    uint8_t genie_class{0};
    uint16_t flags{0};
    float pz0_gev{0.0f};
    float r_max{0.0f};
    float r_ift{0.0f};
    float r_vn{0.0f};
    float theta_mrad{0.0f};
    float q0_raw{0.0f};
    float q1_raw{0.0f};
    float q0_red{0.0f};
    float q1_red{0.0f};
    float w0{0.0f};
    float w1{0.0f};
    float dt0{0.0f};
    float dt1{0.0f};
    float pull0{0.0f};
    float pull1{0.0f};
    float u0{0.0f};
    float u1{0.0f};
    float zu0{0.0f};
    float zu1{0.0f};
    float t0_down{0.0f};
    float sig_t0_down{0.0f};
    float chi2_ndof_down{0.0f};
    float dchi2_back{0.0f};
    float dchi2_back_cone{kNaNF};
    float z_comb_cone{kNaNF};
    float vgm_max_q{-1.0f};
    int32_t n_down_used{0};
    int32_t n_down_stations{0};
    float t0_down_untrimmed{kNaNF};
    float chi2_down_untrimmed{kNaNF};
    int32_t n_down_trimmed{0};
    float trim_shift_ns{kNaNF};
    float max_station_spread{kNaNF};
    uint8_t split_valid{0};
    float split_station_dt{kNaNF};
    float split_station_pull{kNaNF};
    uint8_t passes_station_guard{0};
    uint8_t passes_phase_free_guard{0};
    int32_t vn0_status{-1};
    int32_t vn1_status{-1};
    uint8_t vn0_sat{0};
    uint8_t vn1_sat{0};
    uint8_t v2_sat_flag{0};
    uint8_t unwrap_anomaly{0};
};

template <typename TEventID>
ROOT::RDF::RNode attachEventIDColumn(ROOT::RDF::RNode node) {
    return node.Define("_eventID_u64",
        [](TEventID id) -> uint64_t {
            if constexpr (std::is_same_v<TEventID, Int_t> || std::is_same_v<TEventID, int>) {
                return static_cast<uint64_t>(static_cast<uint32_t>(id));
            } else {
                return static_cast<uint64_t>(id);
            }
        },
        {"eventID"});
}

template <typename TTime>
ROOT::RDF::RNode attachGrlGoodColumn(ROOT::RDF::RNode node,
                                      std::shared_ptr<const GRLUtils::GRLTimes> grl,
                                      bool bypassGrl) {
    if (bypassGrl || !grl) {
        return node.Define("_grl_good", []() -> bool { return true; }, {});
    }
    return node.Define("_grl_good",
        [grl](Int_t run, TTime eventTime) -> bool {
            const long long t = static_cast<long long>(eventTime);
            return grl->stable.contains(run, t) && !grl->excluded.contains(run, t);
        },
        {"run", "eventTime"});
}

template <typename TLayer>
ROOT::RDF::RNode attachTrackDataColumn(ROOT::RDF::RNode node) {
    return node.Define("_tk",
        [](const ROOT::VecOps::RVec<double>& pz0,
           const ROOT::VecOps::RVec<double>& px0,
           const ROOT::VecOps::RVec<double>& py0,
           const ROOT::VecOps::RVec<TLayer>& nLayers,
           const ROOT::VecOps::RVec<double>& ndof,
           const ROOT::VecOps::RVec<double>& chi2,
           const ROOT::VecOps::RVec<double>& rmax,
           const ROOT::VecOps::RVec<double>& xVn, const ROOT::VecOps::RVec<double>& yVn,
           const ROOT::VecOps::RVec<double>& xV1, const ROOT::VecOps::RVec<double>& yV1,
           const ROOT::VecOps::RVec<double>& xV2, const ROOT::VecOps::RVec<double>& yV2,
           const ROOT::VecOps::RVec<double>& xTr, const ROOT::VecOps::RVec<double>& yTr,
           const ROOT::VecOps::RVec<double>& xP1, const ROOT::VecOps::RVec<double>& yP1,
           const ROOT::VecOps::RVec<double>& xP2, const ROOT::VecOps::RVec<double>& yP2,
           const ROOT::VecOps::RVec<double>& xM1, const ROOT::VecOps::RVec<double>& yM1,
           const ROOT::VecOps::RVec<double>& xM2, const ROOT::VecOps::RVec<double>& yM2) -> ScannerTrackData {
            ScannerTrackData td;
            const int n = static_cast<int>(pz0.size());
            td.nTracks = n;
            td.x.fill(kNaN);
            td.y.fill(kNaN);
            if (n <= 0) return td;
            int i0 = 0;
            for (int i = 1; i < n; ++i) {
                if (pz0[i] > pz0[i0]) i0 = i;
            }
            td.leadPz0GeV = pz0[i0] * 1e-3;
            td.leadThetaMrad = std::atan2(std::hypot(px0[i0], py0[i0]), pz0[i0]) * 1000.0;
            td.leadNLayers = (i0 < static_cast<int>(nLayers.size())) ? static_cast<uint32_t>(nLayers[i0]) : 0u;
            td.leadNDoF = (i0 < static_cast<int>(ndof.size())) ? ndof[i0] : kNaN;
            td.leadChi2NDF = (i0 < static_cast<int>(chi2.size()) && td.leadNDoF > 0.0) ? (chi2[i0] / td.leadNDoF) : kNaN;
            td.leadRMax = (i0 < static_cast<int>(rmax.size())) ? rmax[i0] : kNaN;

            auto setPlane = [&](int p, const ROOT::VecOps::RVec<double>& xv, const ROOT::VecOps::RVec<double>& yv) {
                if (i0 < static_cast<int>(xv.size()) && i0 < static_cast<int>(yv.size())) {
                    const double xx = xv[i0], yy = yv[i0];
                    if (std::isfinite(xx) && std::isfinite(yy) && std::abs(xx) < 1000.0 && std::abs(yy) < 1000.0) {
                        td.x[p] = xx;
                        td.y[p] = yy;
                        td.validPos[p] = true;
                    }
                }
            };
            setPlane(0, xVn, yVn);
            setPlane(1, xV1, yV1);
            setPlane(2, xV2, yV2);
            setPlane(3, xTr, yTr);
            setPlane(4, xP1, yP1);
            setPlane(5, xP2, yP2);
            setPlane(6, xM1, yM1);
            setPlane(7, xM2, yM2);
            return td;
        },
        {"Track_pz0", "Track_px0", "Track_py0", "Track_nLayers", "Track_nDoF", "Track_Chi2", "Track_r_atMaxRadius",
         "Track_X_atVetoNu", "Track_Y_atVetoNu",
         "Track_X_atVetoStation1", "Track_Y_atVetoStation1",
         "Track_X_atVetoStation2", "Track_Y_atVetoStation2",
         "Track_X_atTrig", "Track_Y_atTrig",
         "Track_X_atPreshower1", "Track_Y_atPreshower1",
         "Track_X_atPreshower2", "Track_Y_atPreshower2",
         "Track_X_atMuon1", "Track_Y_atMuon1",
         "Track_X_atMuon2", "Track_Y_atMuon2"});
}

ROOT::RDF::RNode prepareBaseNode(
    TChain& chain,
    const SchemaSignature& sig,
    const std::shared_ptr<const GRLUtils::GRLTimes>& grl,
    bool bypassGrl,
    bool isGenie) {

    ROOT::RDF::RNode df = ROOT::RDataFrame(chain);
    auto hasCol = [&](const std::string& name) {
        const auto cols = df.GetColumnNames();
        return std::find(cols.begin(), cols.end(), name) != cols.end();
    };

    if (sig.hasVetoSt) {
        const auto cols = df.GetColumnNames();
        for (const auto& c : cols) {
            if (c.rfind("VetoSt", 0) != 0) continue;
            const std::string alias = "Veto" + c.substr(6);
            if (!hasCol(alias)) df = df.Alias(alias, c);
        }
    }
    if (sig.hasTimeNotLocaltime) {
        const std::array<const char*, 16> pfxs = {{
            "VetoNu0", "VetoNu1", "Veto10", "Veto11", "Veto20", "Veto21",
            "Timing0", "Timing1", "Timing2", "Timing3",
            "Preshower0", "Preshower1", "Preshower2", "Preshower3",
            "Muon0", "Muon1"
        }};
        for (const char* p : pfxs) {
            const std::string loc = std::string(p) + "_localtime";
            const std::string tm = std::string(p) + "_time";
            if (!hasCol(loc) && hasCol(tm)) df = df.Alias(loc, tm);
        }
    }

    auto ensureInt = [&](const std::string& name, Int_t val) {
        if (!hasCol(name)) df = df.Define(name, [val]() -> Int_t { return val; }, {});
    };
    auto ensureFloat = [&](const std::string& name, Float_t val) {
        if (!hasCol(name)) df = df.Define(name, [val]() -> Float_t { return val; }, {});
    };
    auto ensureRVecD = [&](const std::string& name) {
        if (!hasCol(name)) df = df.Define(name, []() { return ROOT::VecOps::RVec<double>{}; }, {});
    };
    auto ensureRVecI = [&](const std::string& name) {
        if (!hasCol(name)) df = df.Define(name, []() { return ROOT::VecOps::RVec<int>{}; }, {});
    };
    auto ensureChannel = [&](const std::string& pfx) {
        ensureInt(pfx + "_status", -1);
        ensureFloat(pfx + "_bcidtime", 0.0f);
        ensureFloat(pfx + "_triggertime", 0.0f);
        ensureFloat(pfx + "_localtime", 0.0f);
        ensureFloat(pfx + "_raw_charge", 0.0f);
        ensureFloat(pfx + "_width", 0.0f);
    };

    for (const char* p : {"VetoNu0", "VetoNu1", "Veto10", "Veto11", "Veto20", "Veto21",
                          "Timing0", "Timing1", "Timing2", "Timing3",
                          "Preshower0", "Preshower1", "Preshower2", "Preshower3", "Muon0", "Muon1"}) {
        ensureChannel(p);
    }
    ensureInt("distanceToCollidingBCID", 0);
    ensureInt("distanceToInboundB1", -9999);
    ensureInt("distanceToUnpairedB1", -9999);
    ensureInt("distanceToUnpairedB2", -9999);
    ensureFloat("VetoNu0_reduced_charge", -1.0f);
    ensureFloat("VetoNu1_reduced_charge", -1.0f);
    ensureFloat("VetoGm0_raw_charge", -1.0f);
    ensureFloat("VetoGm1_raw_charge", -1.0f);
    ensureRVecD("Track_X_atMuon1");
    ensureRVecD("Track_Y_atMuon1");
    ensureRVecD("Track_X_atMuon2");
    ensureRVecD("Track_Y_atMuon2");
    ensureRVecI("truth_pdg");
    ensureRVecD("truth_dec_x");
    ensureRVecD("truth_dec_y");
    ensureRVecD("truth_dec_z");
    ensureRVecD("truth_pz");

    if (sig.eventTimeType == "Int_t" || sig.eventTimeType == "int") {
        df = attachGrlGoodColumn<Int_t>(df, grl, bypassGrl);
    } else if (sig.eventTimeType == "UInt_t" || sig.eventTimeType == "unsigned int") {
        df = attachGrlGoodColumn<UInt_t>(df, grl, bypassGrl);
    } else if (sig.eventTimeType == "Long64_t" || sig.eventTimeType == "long long") {
        df = attachGrlGoodColumn<Long64_t>(df, grl, bypassGrl);
    } else {
        df = attachGrlGoodColumn<ULong64_t>(df, grl, bypassGrl);
    }

    if (isGenie && sig.hasTruth) {
        df = df.Define("_genie_veto_pmt",
            [](Int_t run,
               const ROOT::VecOps::RVec<int>& tpdg,
               const ROOT::VecOps::RVec<double>& tdx,
               const ROOT::VecOps::RVec<double>& tdy,
               const ROOT::VecOps::RVec<double>& tdz,
               const ROOT::VecOps::RVec<double>& tpz) -> bool {
                if (tpdg.empty() || tdx.empty() || tdy.empty() || tdz.empty() || tpz.empty()) {
                    return false;
                }
                return isGenieCaloNuRun(run) && inCaloNuPMTExact(tdz[0]);
            },
            {"run", "truth_pdg", "truth_dec_x", "truth_dec_y", "truth_dec_z", "truth_pz"});
    } else {
        df = df.Define("_genie_veto_pmt", []() -> bool { return false; }, {});
    }

    return df;
}

ROOT::RDF::RNode attachHeavyColumns(
    ROOT::RDF::RNode df,
    const SchemaSignature& sig,
    const std::shared_ptr<const TimingCalibrator>& calib,
    bool isMC,
    bool isGenie) {

    if (sig.eventIDType == "ULong64_t" || sig.eventIDType == "unsigned long long" || sig.eventIDType == "ULong_t") {
        df = attachEventIDColumn<ULong64_t>(df);
    } else if (sig.eventIDType == "Long64_t" || sig.eventIDType == "long long" || sig.eventIDType == "Long_t") {
        df = attachEventIDColumn<Long64_t>(df);
    } else if (sig.eventIDType == "UInt_t" || sig.eventIDType == "unsigned int") {
        df = attachEventIDColumn<UInt_t>(df);
    } else {
        df = attachEventIDColumn<Int_t>(df);
    }

    if (ScannerIo::isUnsignedTypeName(sig.nLayersType)) {
        df = attachTrackDataColumn<unsigned int>(df);
    } else {
        df = attachTrackDataColumn<int>(df);
    }

    auto fillSlot = [](TimingCalib::RawChannelInput& slot,
                       bool present, int planeIdx, const ScannerTrackData& tk,
                       Int_t st, Float_t bcid, Float_t trig, Float_t loc, Float_t qRaw, Float_t w) {
        slot.present = present;
        slot.goodStatus = present && isGoodTimingStatusUnified(st);
        slot.bcidTime = bcid;
        slot.triggerTime = trig;
        slot.localTime = loc;
        slot.rawCharge = qRaw;
        slot.width = w;
        slot.xMm = tk.x[planeIdx];
        slot.yMm = tk.y[planeIdx];
        slot.validPos = tk.validPos[planeIdx];
        setOptionalRawStatus(slot, st);
    };

    df = df.Define("_raw_a",
        [sig, fillSlot](const ScannerTrackData& tk,
                        Int_t vn0_st, Float_t vn0_b, Float_t vn0_t, Float_t vn0_l, Float_t vn0_q, Float_t vn0_w,
                        Int_t vn1_st, Float_t vn1_b, Float_t vn1_t, Float_t vn1_l, Float_t vn1_q, Float_t vn1_w,
                        Int_t v10_st, Float_t v10_b, Float_t v10_t, Float_t v10_l, Float_t v10_q, Float_t v10_w,
                        Int_t v11_st, Float_t v11_b, Float_t v11_t, Float_t v11_l, Float_t v11_q, Float_t v11_w) -> RawInputArray {
            RawInputArray arr{};
            fillSlot(arr[0], true, 0, tk, vn0_st, vn0_b, vn0_t, vn0_l, vn0_q, vn0_w);
            fillSlot(arr[1], true, 0, tk, vn1_st, vn1_b, vn1_t, vn1_l, vn1_q, vn1_w);
            fillSlot(arr[2], true, 1, tk, v10_st, v10_b, v10_t, v10_l, v10_q, v10_w);
            fillSlot(arr[3], sig.hasNativeVeto11, 1, tk, v11_st, v11_b, v11_t, v11_l, v11_q, v11_w);
            return arr;
        },
        {"_tk",
         "VetoNu0_status", "VetoNu0_bcidtime", "VetoNu0_triggertime", "VetoNu0_localtime", "VetoNu0_raw_charge", "VetoNu0_width",
         "VetoNu1_status", "VetoNu1_bcidtime", "VetoNu1_triggertime", "VetoNu1_localtime", "VetoNu1_raw_charge", "VetoNu1_width",
         "Veto10_status",  "Veto10_bcidtime",  "Veto10_triggertime",  "Veto10_localtime",  "Veto10_raw_charge",  "Veto10_width",
         "Veto11_status",  "Veto11_bcidtime",  "Veto11_triggertime",  "Veto11_localtime",  "Veto11_raw_charge",  "Veto11_width"});

    df = df.Define("_raw_b",
        [fillSlot](const RawInputArray& prev, const ScannerTrackData& tk,
                   Int_t v20_st, Float_t v20_b, Float_t v20_t, Float_t v20_l, Float_t v20_q, Float_t v20_w,
                   Int_t v21_st, Float_t v21_b, Float_t v21_t, Float_t v21_l, Float_t v21_q, Float_t v21_w,
                   Int_t p0_st,  Float_t p0_b,  Float_t p0_t,  Float_t p0_l,  Float_t p0_q,  Float_t p0_w,
                   Int_t p1_st,  Float_t p1_b,  Float_t p1_t,  Float_t p1_l,  Float_t p1_q,  Float_t p1_w) -> RawInputArray {
            RawInputArray arr = prev;
            fillSlot(arr[4], true, 2, tk, v20_st, v20_b, v20_t, v20_l, v20_q, v20_w);
            fillSlot(arr[5], true, 2, tk, v21_st, v21_b, v21_t, v21_l, v21_q, v21_w);
            fillSlot(arr[8], true, 4, tk, p0_st,  p0_b,  p0_t,  p0_l,  p0_q,  p0_w);
            fillSlot(arr[9], true, 5, tk, p1_st,  p1_b,  p1_t,  p1_l,  p1_q,  p1_w);
            return arr;
        },
        {"_raw_a", "_tk",
         "Veto20_status",     "Veto20_bcidtime",     "Veto20_triggertime",     "Veto20_localtime",     "Veto20_raw_charge",     "Veto20_width",
         "Veto21_status",     "Veto21_bcidtime",     "Veto21_triggertime",     "Veto21_localtime",     "Veto21_raw_charge",     "Veto21_width",
         "Preshower0_status", "Preshower0_bcidtime", "Preshower0_triggertime", "Preshower0_localtime", "Preshower0_raw_charge", "Preshower0_width",
         "Preshower1_status", "Preshower1_bcidtime", "Preshower1_triggertime", "Preshower1_localtime", "Preshower1_raw_charge", "Preshower1_width"});

    df = df.Define("_raw_c",
        [sig, fillSlot](const RawInputArray& prev, const ScannerTrackData& tk,
                        Int_t p2_st, Float_t p2_b, Float_t p2_t, Float_t p2_l, Float_t p2_q, Float_t p2_w,
                        Int_t p3_st, Float_t p3_b, Float_t p3_t, Float_t p3_l, Float_t p3_q, Float_t p3_w,
                        Int_t m0_st, Float_t m0_b, Float_t m0_t, Float_t m0_l, Float_t m0_q, Float_t m0_w,
                        Int_t m1_st, Float_t m1_b, Float_t m1_t, Float_t m1_l, Float_t m1_q, Float_t m1_w) -> RawInputArray {
            RawInputArray arr = prev;
            fillSlot(arr[10], sig.hasPreshower23, 4, tk, p2_st, p2_b, p2_t, p2_l, p2_q, p2_w);
            fillSlot(arr[11], sig.hasPreshower23, 5, tk, p3_st, p3_b, p3_t, p3_l, p3_q, p3_w);
            fillSlot(arr[12], sig.hasMuon,        6, tk, m0_st, m0_b, m0_t, m0_l, m0_q, m0_w);
            fillSlot(arr[13], sig.hasMuon,        7, tk, m1_st, m1_b, m1_t, m1_l, m1_q, m1_w);
            return arr;
        },
        {"_raw_b", "_tk",
         "Preshower2_status", "Preshower2_bcidtime", "Preshower2_triggertime", "Preshower2_localtime", "Preshower2_raw_charge", "Preshower2_width",
         "Preshower3_status", "Preshower3_bcidtime", "Preshower3_triggertime", "Preshower3_localtime", "Preshower3_raw_charge", "Preshower3_width",
         "Muon0_status",      "Muon0_bcidtime",      "Muon0_triggertime",      "Muon0_localtime",      "Muon0_raw_charge",      "Muon0_width",
         "Muon1_status",      "Muon1_bcidtime",      "Muon1_triggertime",      "Muon1_localtime",      "Muon1_raw_charge",      "Muon1_width"});

    df = df.Define("_raw",
        [isMC, calib](Int_t run, const RawInputArray& prev, const ScannerTrackData& tk,
                      Int_t t0_st, Float_t t0_b, Float_t t0_t, Float_t t0_l, Float_t t0_q, Float_t t0_w,
                      Int_t t1_st, Float_t t1_b, Float_t t1_t, Float_t t1_l, Float_t t1_q, Float_t t1_w,
                      Int_t t2_st, Float_t t2_b, Float_t t2_t, Float_t t2_l, Float_t t2_q, Float_t t2_w,
                      Int_t t3_st, Float_t t3_b, Float_t t3_t, Float_t t3_l, Float_t t3_q, Float_t t3_w) -> RawInputArray {
            RawInputArray arr = prev;
            if (!isMC) {
                const TimingCalib::TimingPairCalib* pair01 = nullptr;
                const TimingCalib::TimingPairCalib* pair23 = nullptr;
                if (calib) {
                    const std::string per = canonicalPeriodForDataRun(run);
                    pair01 = calib->getDataTimingPairCalib(per, 0);
                    pair23 = calib->getDataTimingPairCalib(per, 1);
                }
                arr[6] = TimingCalibrator::combineTimingPairWithStatus(
                    t0_st, t0_b, t0_t, t0_l, t0_q, t0_w,
                    t1_st, t1_b, t1_t, t1_l, t1_q, t1_w,
                    tk.x[3], tk.y[3], tk.validPos[3], pair01);
                arr[7] = TimingCalibrator::combineTimingPairWithStatus(
                    t2_st, t2_b, t2_t, t2_l, t2_q, t2_w,
                    t3_st, t3_b, t3_t, t3_l, t3_q, t3_w,
                    tk.x[3], tk.y[3], tk.validPos[3], pair23);
            } else {
                const TimingCalib::TimingPairCalib* pair01 = calib ? calib->getMcTimingPairCalib(run, 0) : nullptr;
                const TimingCalib::TimingPairCalib* pair23 = calib ? calib->getMcTimingPairCalib(run, 1) : nullptr;
                arr[6] = TimingCalibrator::combineTimingPairMCWithStatus(
                    t0_st, t0_l, t0_q, t0_w,
                    t1_st, t1_l, t1_q, t1_w,
                    tk.x[3], tk.y[3], tk.validPos[3], pair01);
                arr[7] = TimingCalibrator::combineTimingPairMCWithStatus(
                    t2_st, t2_l, t2_q, t2_w,
                    t3_st, t3_l, t3_q, t3_w,
                    tk.x[3], tk.y[3], tk.validPos[3], pair23);
            }
            return arr;
        },
        {"run", "_raw_c", "_tk",
         "Timing0_status", "Timing0_bcidtime", "Timing0_triggertime", "Timing0_localtime", "Timing0_raw_charge", "Timing0_width",
         "Timing1_status", "Timing1_bcidtime", "Timing1_triggertime", "Timing1_localtime", "Timing1_raw_charge", "Timing1_width",
         "Timing2_status", "Timing2_bcidtime", "Timing2_triggertime", "Timing2_localtime", "Timing2_raw_charge", "Timing2_width",
         "Timing3_status", "Timing3_bcidtime", "Timing3_triggertime", "Timing3_localtime", "Timing3_raw_charge", "Timing3_width"});

    df = df.Define("_aux",
        [sig, isGenie](Int_t run,
                       Float_t v20, Float_t v21,
                       Float_t t0, Float_t t1, Float_t t2, Float_t t3,
                       Float_t p0, Float_t p1,
                       Float_t vn0red, Float_t vn1red,
                       Float_t vgm0, Float_t vgm1,
                       Int_t vn0st, Int_t vn1st, Int_t v20st, Int_t v21st,
                       Int_t t0st, Int_t t1st, Int_t t2st, Int_t t3st,
                       const ROOT::VecOps::RVec<int>& tpdg,
                       const ROOT::VecOps::RVec<double>& tdx,
                       const ROOT::VecOps::RVec<double>& tdy,
                       const ROOT::VecOps::RVec<double>& tdz,
                       const ROOT::VecOps::RVec<double>& tpz) -> ScannerEventAux {
            ScannerEventAux a;
            a.veto20Charge = v20;
            a.veto21Charge = v21;
            a.timingBottomCharge = t0 + t1;
            a.timingTopCharge = t2 + t3;
            a.preshower0Charge = p0;
            a.preshower1Charge = p1;
            a.vetoNu0ReducedCharge = sig.hasReducedCharge ? vn0red : -1.0f;
            a.vetoNu1ReducedCharge = sig.hasReducedCharge ? vn1red : -1.0f;
            a.vetoGmMaxCharge = sig.hasVetoGm
                ? ((std::isfinite(vgm0) && std::isfinite(vgm1)) ? std::max(vgm0, vgm1)
                    : (std::isfinite(vgm0) ? vgm0 : (std::isfinite(vgm1) ? vgm1 : -1.0f)))
                : -1.0f;
            a.vn0Status = vn0st;
            a.vn1Status = vn1st;
            a.v20Status = v20st;
            a.v21Status = v21st;
            a.timingStatus = {{t0st, t1st, t2st, t3st}};
            if (isGenie && sig.hasTruth && !tpdg.empty() && !tdx.empty() && !tdy.empty() && !tdz.empty() && !tpz.empty()) {
                const double x0 = tdx[0], y0 = tdy[0], z0 = tdz[0];
                const double pzGeV = tpz[0] * 1e-3;
                const int pdg0 = tpdg[0];
                bool isCC = false;
                for (int p : tpdg) {
                    const int ap = std::abs(p);
                    if (ap == 11 || ap == 13 || ap == 15) { isCC = true; break; }
                }
                a.vetoCaloNuPmt = isGenieCaloNuRun(run) && inCaloNuPMTExact(z0);
                const bool inVol = inFaserNuBoxExact(x0, y0, z0) || inLeadBlockExact(x0, y0, z0);
                const double rDec = std::hypot(x0, y0);
                if (isCC && std::abs(pdg0) == 14 && inVol && rDec < 100.0 && pzGeV > 100.0) {
                    a.genieClass = 1;
                } else {
                    a.genieClass = 2;
                }
            }
            return a;
        },
        {"run",
         "Veto20_charge", "Veto21_charge",
         "Timing0_charge", "Timing1_charge", "Timing2_charge", "Timing3_charge",
         "Preshower0_charge", "Preshower1_charge",
         "VetoNu0_reduced_charge", "VetoNu1_reduced_charge",
         "VetoGm0_raw_charge", "VetoGm1_raw_charge",
         "VetoNu0_status", "VetoNu1_status", "Veto20_status", "Veto21_status",
         "Timing0_status", "Timing1_status", "Timing2_status", "Timing3_status",
         "truth_pdg", "truth_dec_x", "truth_dec_y", "truth_dec_z", "truth_pz"});

    return df;
}

TimingBlinding::EventKinematicsAndVeto buildBlindStruct(
    bool isMC,
    int distBCID,
    int longTracks,
    const ScannerTrackData& tk,
    const RawInputArray& raw,
    const ScannerEventAux& aux,
    float ps0Eff,
    float ps1Eff,
    float vn0RedEff,
    float vn1RedEff,
    bool vn0ZoneA,
    bool vn1ZoneA) {
    TimingBlinding::EventKinematicsAndVeto ev;
    ev.isMC = isMC;
    ev.distanceToCollidingBCID = distBCID;
    ev.longTracks = longTracks;
    ev.veto20Charge = aux.veto20Charge;
    ev.veto21Charge = aux.veto21Charge;
    ev.timingChargeTop = aux.timingTopCharge;
    ev.timingChargeBottom = aux.timingBottomCharge;
    ev.leadYatTrig = tk.validPos[3] ? tk.y[3] : kNaN;
    ev.leadPz0GeV = tk.leadPz0GeV;
    ev.leadNLayers = tk.leadNLayers;
    ev.leadNDoF = tk.leadNDoF;
    ev.leadChi2NDF = tk.leadChi2NDF;
    ev.leadRMax = tk.leadRMax;
    ev.leadRIFT = tk.validPos[2] ? std::hypot(tk.x[2], tk.y[2]) : kNaN;
    ev.leadRVetoNu = tk.validPos[0] ? std::hypot(tk.x[0], tk.y[0]) : kNaN;
    ev.leadThetaMrad = tk.leadThetaMrad;
    setBlindChargesFailClosed(
        ev,
        aux.preshower0Charge, aux.preshower1Charge, ps0Eff, ps1Eff,
        static_cast<float>(raw[0].rawCharge), static_cast<float>(raw[1].rawCharge),
        vn0RedEff, vn1RedEff, vn0ZoneA, vn1ZoneA);
    return ev;
}

void writeCovBranches(TTree* t, CovAccum& c, const std::string& pfx) {
    t->Branch((pfx + "_n").c_str(), &c.n);
    t->Branch((pfx + "_sx").c_str(), &c.sx);
    t->Branch((pfx + "_sy").c_str(), &c.sy);
    t->Branch((pfx + "_sxx").c_str(), &c.sxx);
    t->Branch((pfx + "_syy").c_str(), &c.syy);
    t->Branch((pfx + "_sxy").c_str(), &c.sxy);
}

void writeOutput(
    const std::string& outputPath,
    const std::map<int, T4RunStats>& runStats,
    const std::map<std::string, T4PeriodHists>& perHists,
    std::vector<T4TailRecord>& records) {

    std::sort(records.begin(), records.end(), [](const T4TailRecord& a, const T4TailRecord& b) {
        if (a.run != b.run) return a.run < b.run;
        if (a.eventID != b.eventID) return a.eventID < b.eventID;
        return a.region < b.region;
    });

    std::unique_ptr<TFile> outFile = ScannerIo::openOutputRootZstd3(outputPath);

    TTree* st = new TTree("t4_run_summary", "Stage T4 per-run exposure and control-region summary");
    T4RunStats row;
    std::string period;
    st->Branch("run", &row.run);
    st->Branch("period", &period);
    st->Branch("is_mc", &row.isMC);
    st->Branch("is_cosmic", &row.isCosmic);
    st->Branch("has_reduced_charge", &row.hasReducedCharge);
    st->Branch("has_vetogm", &row.hasVetoGm);
    st->Branch("n_total", &row.nTotal);
    st->Branch("n_grl_fail", &row.nGrlFail);
    st->Branch("n_no_run_offsets", &row.nNoRunOffsets);
    st->Branch("n_colliding", &row.nColliding);
    st->Branch("n_colliding_phys_trig", &row.nCollidingPhysTrig);
    st->Branch("n_beam1", &row.nBeam1);
    st->Branch("n_beam1_phys_trig", &row.nBeam1PhysTrig);
    st->Branch("n_unpaired", &row.nUnpaired);
    st->Branch("n_unpaired_phys_trig", &row.nUnpairedPhysTrig);
    st->Branch("n_empty_bcid", &row.nEmptyBcid);
    st->Branch("n_empty_bcid_phys_trig", &row.nEmptyBcidPhysTrig);
    st->Branch("n_acc_denom_noncoll", &row.nAccDenomNonColl);
    st->Branch("n_acc_vn0_q30", &row.nAccVn0Q30);
    st->Branch("n_acc_vn1_q30", &row.nAccVn1Q30);
    st->Branch("n_acc_vnboth_q30", &row.nAccVnBothQ30);
    st->Branch("n_acc_vn0_q40", &row.nAccVn0Q40);
    st->Branch("n_acc_vn1_q40", &row.nAccVn1Q40);
    st->Branch("n_acc_vn0_delayed_t1", &row.nAccVn0DelayedT1);
    st->Branch("n_acc_vn1_delayed_t1", &row.nAccVn1DelayedT1);
    st->Branch("n_blinded", &row.nBlinded);
    st->Branch("n_cosmic_long_trk", &row.nCosmicLongTrk);
    st->Branch("n_cosmic_downscint_trk20", &row.nCosmicDownScintTrk20);
    st->Branch("n_cosmic_downtrk", &row.nCosmicDownTrk);
    st->Branch("n_cosmic_downtrk_nooff", &row.nCosmicDownTrkNoOff);
    st->Branch("n_sr_zonea_red30", &row.nSrZoneARed30);
    st->Branch("n_sr_zonea_raw40", &row.nSrZoneARaw40);
    st->Branch("n_sr_prompt_2hit_dt1p0", &row.nSrPrompt2HitDt1p0);
    st->Branch("n_sr_prompt_2hit_dt1p5", &row.nSrPrompt2HitDt1p5);
    st->Branch("n_sr_prompt_2hit_u1p0", &row.nSrPrompt2HitU1p0);
    st->Branch("n_sr_prompt_2hit_u1p5", &row.nSrPrompt2HitU1p5);
    st->Branch("n_sr_prompt_1hit0_red30", &row.nSrPrompt1Hit0Red30);
    st->Branch("n_sr_prompt_1hit1_red30", &row.nSrPrompt1Hit1Red30);
    st->Branch("n_sr_prompt_1hit0_raw40", &row.nSrPrompt1Hit0Raw40);
    st->Branch("n_sr_prompt_1hit1_raw40", &row.nSrPrompt1Hit1Raw40);
    st->Branch("n_geom_all", &row.nGeomAll);
    st->Branch("n_geom_zonea_red30", &row.nGeomZoneARed30);
    st->Branch("n_geom_zonea_raw40", &row.nGeomZoneARaw40);
    st->Branch("n_geom_prompt_2hit_u1p0", &row.nGeomPrompt2HitU1p0);
    st->Branch("n_geom_prompt_2hit_dt1p0", &row.nGeomPrompt2HitDt1p0);
    st->Branch("n_geom_prompt_1hit0_red30", &row.nGeomPrompt1Hit0Red30);
    st->Branch("n_geom_prompt_1hit1_red30", &row.nGeomPrompt1Hit1Red30);
    st->Branch("n_geom_prompt_1hit0_raw40", &row.nGeomPrompt1Hit0Raw40);
    st->Branch("n_geom_prompt_1hit1_raw40", &row.nGeomPrompt1Hit1Raw40);
    st->Branch("n_edge_vn_all", &row.nEdgeVnAll);
    st->Branch("n_edge_vn_zonea_red30", &row.nEdgeVnZoneARed30);
    st->Branch("n_edge_vn_zoneb_red30", &row.nEdgeVnZoneBRed30);
    st->Branch("n_noncoll_b1_downtrk", &row.nNonCollB1DownTrk);
    st->Branch("n_noncoll_unp_downtrk", &row.nNonCollUnpDownTrk);
    st->Branch("n_noncoll_empty_downtrk", &row.nNonCollEmptyDownTrk);
    st->Branch("n_noncoll_b1_downok_nom", &row.nNonCollB1DownOkNom);
    st->Branch("n_noncoll_b1_downok_phasefree", &row.nNonCollB1DownOkPhaseFree);
    st->Branch("n_noncoll_unp_downok_nom", &row.nNonCollUnpDownOkNom);
    st->Branch("n_noncoll_unp_downok_phasefree", &row.nNonCollUnpDownOkPhaseFree);
    st->Branch("n_noncoll_empty_downok_nom", &row.nNonCollEmptyDownOkNom);
    st->Branch("n_noncoll_empty_downok_phasefree", &row.nNonCollEmptyDownOkPhaseFree);
    st->Branch("n_cosmic_downok_nom", &row.nCosmicDownOkNom);
    st->Branch("n_cosmic_downok_phasefree", &row.nCosmicDownOkPhaseFree);
    st->Branch("n_noncoll_empty_zoneb_delayed_nom", &row.nNonCollEmptyZoneBDelayedNom);
    st->Branch("n_noncoll_empty_zoneb_delayed_phasefree", &row.nNonCollEmptyZoneBDelayedPhaseFree);
    st->Branch("n_cosmic_zoneb_delayed_nom", &row.nCosmicZoneBDelayedNom);
    st->Branch("n_cosmic_zoneb_delayed_phasefree", &row.nCosmicZoneBDelayedPhaseFree);
    st->Branch("n_sr_pretrim_unwrap_anom", &row.nSrPreTrimUnwrapAnom);
    st->Branch("n_sr_posttrim_unwrap_anom", &row.nSrPostTrimUnwrapAnom);
    constexpr std::array<const char*, 3> kLowPzBranchLabels = {{"25_45", "45_68", "68_90"}};
    for (int b = 0; b < 3; ++b) {
        const std::string suf = kLowPzBranchLabels[b];
        st->Branch(("n_lowpz_all_" + suf).c_str(), &row.nLowPzAll[b]);
        st->Branch(("n_lowpz_downok_" + suf).c_str(), &row.nLowPzDownOk[b]);
        st->Branch(("n_lowpz_2hit_prompt_" + suf).c_str(), &row.nLowPz2HitPrompt[b]);
        st->Branch(("n_lowpz_tail_gt1p5_" + suf).c_str(), &row.nLowPzTailGt1p5[b]);
        st->Branch(("n_lowpz_tail_gt3p5_" + suf).c_str(), &row.nLowPzTailGt3p5[b]);
        st->Branch(("n_lowpz_tail_gt3p5_dt10cut_" + suf).c_str(), &row.nLowPzTailGt3p5Dt10Cut[b]);
    }
    writeCovBranches(st, row.covSrU1p0, "cov_sr_u_1p0");
    writeCovBranches(st, row.covSrDt1p0, "cov_sr_dt_1p0");
    writeCovBranches(st, row.covSrU1p5, "cov_sr_u_1p5");
    writeCovBranches(st, row.covSrDt1p5, "cov_sr_dt_1p5");
    writeCovBranches(st, row.covGeomU1p0, "cov_geom_u_1p0");
    writeCovBranches(st, row.covGeomDt1p0, "cov_geom_dt_1p0");
    writeCovBranches(st, row.covGeomU1p5, "cov_geom_u_1p5");
    writeCovBranches(st, row.covGeomDt1p5, "cov_geom_dt_1p5");
    writeCovBranches(st, row.covSrU1p0St512, "cov_sr_u_1p0_st512");
    writeCovBranches(st, row.covSrDt1p0St512, "cov_sr_dt_1p0_st512");

    for (const auto& [r, s] : runStats) {
        row = s;
        if (s.isCosmic) period = "2024_cos";
        else if (s.isMC) period = TimingCalibrator::mcFamilyForRun(r);
        else period = canonicalPeriodForDataRun(r);
        st->Fill();
    }
    st->Write();

    // Separate top-level TTree for 2D per-station waveform status matrices (keeps t4_run_summary
    // strictly 0D-scalar for estimate_timing_bkg_abcd.py and keeps period_*/ strictly 1D TH1D).
    TTree* stStatus = new TTree(
        "t4_station_status",
        "Per-run per-station waveform status breakdown (CR-LowPz unbiased vs REG_KIN_SR)");
    stStatus->Branch("run", &row.run);
    stStatus->Branch("period", &period);
    stStatus->Branch("is_mc", &row.isMC);
    stStatus->Branch("is_cosmic", &row.isCosmic);
    stStatus->Branch("counts_lowpz", row.stationStatusCountsLowPz,
                     ("counts_lowpz[" + std::to_string(kNumStations) + "][6]/l").c_str());
    stStatus->Branch("counts_sr", row.stationStatusCountsSr,
                     ("counts_sr[" + std::to_string(kNumStations) + "][6]/l").c_str());
    for (const auto& [r, s] : runStats) {
        row = s;
        if (s.isCosmic) period = "2024_cos";
        else if (s.isMC) period = TimingCalibrator::mcFamilyForRun(r);
        else period = canonicalPeriodForDataRun(r);
        stStatus->Fill();
    }
    stStatus->Write();

    TTree* ev = new TTree("t4_tail_events", "Stage T4 unblinded tails, 1-hit events, sidebands, non-colliding, cosmics & MC");
    T4TailRecord rec;
    ev->Branch("run", &rec.run);
    ev->Branch("eventID", &rec.eventID);
    ev->Branch("region", &rec.region);
    ev->Branch("genie_class", &rec.genie_class);
    ev->Branch("flags", &rec.flags);
    ev->Branch("pz0_gev", &rec.pz0_gev);
    ev->Branch("r_max", &rec.r_max);
    ev->Branch("r_ift", &rec.r_ift);
    ev->Branch("r_vn", &rec.r_vn);
    ev->Branch("theta_mrad", &rec.theta_mrad);
    ev->Branch("q0_raw", &rec.q0_raw);
    ev->Branch("q1_raw", &rec.q1_raw);
    ev->Branch("q0_red", &rec.q0_red);
    ev->Branch("q1_red", &rec.q1_red);
    ev->Branch("w0", &rec.w0);
    ev->Branch("w1", &rec.w1);
    ev->Branch("dt0", &rec.dt0);
    ev->Branch("dt1", &rec.dt1);
    ev->Branch("pull0", &rec.pull0);
    ev->Branch("pull1", &rec.pull1);
    ev->Branch("u0", &rec.u0);
    ev->Branch("u1", &rec.u1);
    ev->Branch("zu0", &rec.zu0);
    ev->Branch("zu1", &rec.zu1);
    ev->Branch("t0_down", &rec.t0_down);
    ev->Branch("sig_t0_down", &rec.sig_t0_down);
    ev->Branch("chi2_ndof_down", &rec.chi2_ndof_down);
    ev->Branch("dchi2_back", &rec.dchi2_back);
    ev->Branch("dchi2_back_cone", &rec.dchi2_back_cone);
    ev->Branch("z_comb_cone", &rec.z_comb_cone);
    ev->Branch("vgm_max_q", &rec.vgm_max_q);
    ev->Branch("n_down_used", &rec.n_down_used);
    ev->Branch("n_down_stations", &rec.n_down_stations);
    ev->Branch("t0_down_untrimmed", &rec.t0_down_untrimmed);
    ev->Branch("chi2_down_untrimmed", &rec.chi2_down_untrimmed);
    ev->Branch("n_down_trimmed", &rec.n_down_trimmed);
    ev->Branch("trim_shift_ns", &rec.trim_shift_ns);
    ev->Branch("max_station_spread", &rec.max_station_spread);
    ev->Branch("split_valid", &rec.split_valid);
    ev->Branch("split_station_dt", &rec.split_station_dt);
    ev->Branch("split_station_pull", &rec.split_station_pull);
    ev->Branch("passes_station_guard", &rec.passes_station_guard);
    ev->Branch("passes_phase_free_guard", &rec.passes_phase_free_guard);
    ev->Branch("vn0_status", &rec.vn0_status);
    ev->Branch("vn1_status", &rec.vn1_status);
    ev->Branch("vn0_sat", &rec.vn0_sat);
    ev->Branch("vn1_sat", &rec.vn1_sat);
    ev->Branch("v2_sat_flag", &rec.v2_sat_flag);
    ev->Branch("unwrap_anomaly", &rec.unwrap_anomaly);
    for (const auto& item : records) {
        rec = item;
        ev->Fill();
    }
    ev->Write();

    for (const auto& [per, h] : perHists) {
        TDirectory* pdir = outFile->mkdir(("period_" + per).c_str());
        pdir->cd();
        h.hSrU0Prompt.toTH1D("h_sr_u0_prompt", "SR unblinded u0;ns;Events").Write();
        h.hSrU1Prompt.toTH1D("h_sr_u1_prompt", "SR unblinded u1;ns;Events").Write();
        h.hSrDt0Prompt.toTH1D("h_sr_dt0_prompt", "SR unblinded dt0;ns;Events").Write();
        h.hSrDt1Prompt.toTH1D("h_sr_dt1_prompt", "SR unblinded dt1;ns;Events").Write();
        h.hGeomU0.toTH1D("h_geom_u0", "CR-Geom u0;ns;Events").Write();
        h.hGeomU1.toTH1D("h_geom_u1", "CR-Geom u1;ns;Events").Write();
        h.hGeomDt0.toTH1D("h_geom_dt0", "CR-Geom dt0;ns;Events").Write();
        h.hGeomDt1.toTH1D("h_geom_dt1", "CR-Geom dt1;ns;Events").Write();
        h.hSrRvn2Hit.toTH1D("h_sr_rvn_2hit", "SR prompt 2-hit rVetoNu;mm;Events").Write();
        h.hSrRvn1Hit0.toTH1D("h_sr_rvn_1hit0", "SR prompt 1-hit (VN0) rVetoNu;mm;Events").Write();
        h.hSrRvn1Hit1.toTH1D("h_sr_rvn_1hit1", "SR prompt 1-hit (VN1) rVetoNu;mm;Events").Write();
        h.hSrRvn1Hit0Raw40.toTH1D("h_sr_rvn_1hit0_raw40", "SR prompt 1-hit (VN0 raw40) rVetoNu;mm;Events").Write();
        h.hSrRvn1Hit1Raw40.toTH1D("h_sr_rvn_1hit1_raw40", "SR prompt 1-hit (VN1 raw40) rVetoNu;mm;Events").Write();
        h.hGeomRvn2Hit.toTH1D("h_geom_rvn_2hit", "CR-Geom prompt 2-hit rVetoNu;mm;Events").Write();
        h.hGeomRvn1Hit0.toTH1D("h_geom_rvn_1hit0", "CR-Geom prompt 1-hit (VN0) rVetoNu;mm;Events").Write();
        h.hGeomRvn1Hit1.toTH1D("h_geom_rvn_1hit1", "CR-Geom prompt 1-hit (VN1) rVetoNu;mm;Events").Write();
        h.hSrQ0Prompt.toTH1D("h_sr_q0_prompt", "SR prompt VetoNu0 raw_charge;pC;Events").Write();
        h.hSrQ1Prompt.toTH1D("h_sr_q1_prompt", "SR prompt VetoNu1 raw_charge;pC;Events").Write();
        h.hGeomQ0Prompt.toTH1D("h_geom_q0_prompt", "CR-Geom prompt VetoNu0 raw_charge;pC;Events").Write();
        h.hGeomQ1Prompt.toTH1D("h_geom_q1_prompt", "CR-Geom prompt VetoNu1 raw_charge;pC;Events").Write();
        h.hGeomDt0HiQ.toTH1D("h_geom_dt0_hiq", "CR-Geom dt0 (Q>200 pC);ns;Events").Write();
        h.hGeomDt1HiQ.toTH1D("h_geom_dt1_hiq", "CR-Geom dt1 (Q>200 pC);ns;Events").Write();
        h.hGeomDt0W12.toTH1D("h_geom_dt0_w12", "CR-Geom dt0 (width<12 ns);ns;Events").Write();
        h.hGeomDt1W12.toTH1D("h_geom_dt1_w12", "CR-Geom dt1 (width<12 ns);ns;Events").Write();
        h.hGeomWidthPrompt.toTH1D("h_geom_width_prompt", "CR-Geom VetoNu width (|dt|<=1.0);ns;Hits").Write();
        h.hGeomWidthPosTail.toTH1D("h_geom_width_postail", "CR-Geom VetoNu width (dt>1.5);ns;Hits").Write();
        h.hDownT1Sat.toTH1D("h_down_t1_sat", "Downstream t1 (satellite-bunch monitor);ns;Events").Write();
        h.hNonCollT0DownPhaseFree.toTH1D("h_noncoll_t0_down_phasefree", "Non-colliding/cosmic t0_down (phase-free guard);ns;Events").Write();
        h.hNonCollDt0PhaseFree.toTH1D("h_noncoll_dt0_phasefree", "Non-colliding/cosmic VetoNu0 dt (phase-free guard);ns;Events").Write();
        h.hNonCollDt1PhaseFree.toTH1D("h_noncoll_dt1_phasefree", "Non-colliding/cosmic VetoNu1 dt (phase-free guard);ns;Events").Write();
        constexpr std::array<const char*, 3> kLowPzLabels = {{"25_45", "45_68", "68_90"}};
        for (int b = 0; b < 3; ++b) {
            const std::string suf = kLowPzLabels[b];
            h.hLowPzDt0[b].toTH1D("h_lowpz_dt0_" + suf, "CR-LowPz (" + suf + ") VetoNu0 dt;ns;Events").Write();
            h.hLowPzDt1[b].toTH1D("h_lowpz_dt1_" + suf, "CR-LowPz (" + suf + ") VetoNu1 dt;ns;Events").Write();
            h.hLowPzDt10[b].toTH1D("h_lowpz_dt10_" + suf, "CR-LowPz (" + suf + ") VetoNu dt1 - dt0;ns;Events").Write();
            h.hLowPzDt0Dt10Cut[b].toTH1D("h_lowpz_dt0_dt10cut_" + suf, "CR-LowPz (" + suf + ") VetoNu0 dt (|dt10|<2.5 ns);ns;Events").Write();
            h.hLowPzDt1Dt10Cut[b].toTH1D("h_lowpz_dt1_dt10cut_" + suf, "CR-LowPz (" + suf + ") VetoNu1 dt (|dt10|<2.5 ns);ns;Events").Write();
        }
        h.hGeomDt10.toTH1D("h_geom_dt10", "CR-Geom VetoNu dt1 - dt0;ns;Events").Write();
        h.hGeomDt0Dt10Cut.toTH1D("h_geom_dt0_dt10cut", "CR-Geom VetoNu0 dt (|dt10|<2.5 ns);ns;Events").Write();
        h.hGeomDt1Dt10Cut.toTH1D("h_geom_dt1_dt10cut", "CR-Geom VetoNu1 dt (|dt10|<2.5 ns);ns;Events").Write();
        h.hSrDt10Prompt.toTH1D("h_sr_dt10_prompt", "SR unblinded VetoNu dt1 - dt0;ns;Events").Write();
        outFile->cd();
    }
    outFile->Close();
}

void printUsage(const char* argv0) {
    std::cerr << "Usage: " << argv0
              << " --output <out.root> --timing-calib <dir>"
              << " [(--task-ids <id1,id2,...> --manifest <json>) | --input-list <list.txt> | --input-files <f1,f2,...>]"
              << " [--grl-config <yaml>] [--threads <n>] [--is-mc] [--is-genie] [--is-cosmic] [--max-events <n>]\n";
}

} // namespace

int main(int argc, char* argv[]) {
    ROOT::EnableThreadSafety();
    ScannerIo::configureOptimalXrootdIo();
    TH1::AddDirectory(false);

    std::string outputPath;
    std::string calibDir;
    std::string manifestPath = "AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json";
    std::string grlConfigPath = "AnalysisZipFramework/config/grl_config_run3_full.yaml";
    std::string taskIdsArg;
    std::string inputFilesArg;
    std::string inputListArg;
    int threads = 1;
    bool isMC = false;
    bool isGenie = false;
    bool isCosmic = false;
    Long64_t maxEvents = -1;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto needVal = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + flag);
            return argv[++i];
        };
        if (arg == "--output" || arg == "-o") outputPath = needVal(arg);
        else if (arg == "--timing-calib") calibDir = needVal(arg);
        else if (arg == "--manifest") manifestPath = needVal(arg);
        else if (arg == "--grl-config") grlConfigPath = needVal(arg);
        else if (arg == "--task-ids") taskIdsArg = needVal(arg);
        else if (arg == "--input-files") inputFilesArg = needVal(arg);
        else if (arg == "--input-list") inputListArg = needVal(arg);
        else if (arg == "--threads" || arg == "-j") threads = std::stoi(needVal(arg));
        else if (arg == "--is-mc") isMC = true;
        else if (arg == "--is-genie") { isMC = true; isGenie = true; }
        else if (arg == "--is-cosmic") isCosmic = true;
        else if (arg == "--max-events") maxEvents = std::stoll(needVal(arg));
        else {
            printUsage(argv[0]);
            return 1;
        }
    }

    if (outputPath.empty() || calibDir.empty() ||
        (taskIdsArg.empty() && inputFilesArg.empty() && inputListArg.empty())) {
        printUsage(argv[0]);
        return 1;
    }

    const auto wallStart = std::chrono::steady_clock::now();
    if (threads > 1 && maxEvents <= 0) {
        ROOT::EnableImplicitMT(static_cast<unsigned int>(threads));
    } else if (threads > 1 && maxEvents > 0) {
        threads = 1;
    }
    const unsigned int nSlots = std::max(1u, ROOT::GetThreadPoolSize());

    auto calib = std::make_shared<TimingCalibrator>();
    calib->loadFromDirectory(calibDir);

    std::unordered_set<int> calibratedDataRuns;
    {
        std::ifstream ifs(std::filesystem::path(calibDir) / "ref_offsets_run3.json");
        if (ifs.is_open()) {
            const json rj = json::parse(ifs);
            for (auto it = rj.at("runs").begin(); it != rj.at("runs").end(); ++it) {
                calibratedDataRuns.insert(std::stoi(it.key()));
            }
        }
    }

    const bool bypassGrl = isMC || isCosmic;
    std::shared_ptr<const GRLUtils::GRLTimes> grlTimes;
    if (!bypassGrl) {
        const auto grlCfg = ConfigUtils::readGRLConfig(grlConfigPath);
        grlTimes = std::make_shared<const GRLUtils::GRLTimes>(
            GRLUtils::readGRLTimes(GRLUtils::toTStringVector(grlCfg.grlJsons)));
    }

    std::vector<std::string> files;
    if (!inputFilesArg.empty()) {
        auto s = splitCommaList(inputFilesArg);
        files.insert(files.end(), s.begin(), s.end());
    }
    if (!inputListArg.empty()) {
        auto s = readListFile(inputListArg);
        files.insert(files.end(), s.begin(), s.end());
    }
    if (!taskIdsArg.empty()) {
        std::ifstream mifs(manifestPath);
        if (!mifs.is_open()) throw std::runtime_error("Cannot open manifest: " + manifestPath);
        const json mJson = json::parse(mifs);
        const std::string dqPath = mJson.at("source_dq_manifest").get<std::string>();
        std::ifstream dqifs(dqPath);
        if (!dqifs.is_open()) throw std::runtime_error("Cannot open source_dq_manifest: " + dqPath);
        const json dqJson = json::parse(dqifs);
        const auto& dqTasks = dqJson.at("tasks");
        std::unordered_set<std::string> unavailSet;
        if (dqJson.contains("config") && dqJson.at("config").contains("unavailable_inputs")) {
            for (auto itU = dqJson.at("config").at("unavailable_inputs").begin();
                 itU != dqJson.at("config").at("unavailable_inputs").end(); ++itU) {
                unavailSet.insert(itU.key());
            }
        }
        for (const auto& tid : splitCommaList(taskIdsArg)) {
            if (!dqTasks.contains(tid)) continue;
            for (const auto& fp : dqTasks.at(tid).at("files").get<std::vector<std::string>>()) {
                if (unavailSet.count(fp) == 0) files.push_back(fp);
            }
        }
    }

    if (files.empty()) {
        ERROR("No input files resolved.");
        return 1;
    }

    struct Group {
        SchemaSignature sig;
        std::vector<std::string> files;
    };
    std::map<std::string, Group> groups;
    size_t nSkippedEmpty = 0;
    for (const auto& f : files) {
        SchemaSignature sig;
        if (!probeFileSchema(f, sig)) {
            ++nSkippedEmpty;
            continue;
        }
        auto& g = groups[sig.key()];
        g.sig = sig;
        g.files.push_back(f);
    }
    if (nSkippedEmpty > 0) {
        INFO("Skipped ", nSkippedEmpty, " zero-entry ROOT files.");
    }

    std::map<int, T4RunStats> mergedRuns;
    std::map<std::string, T4PeriodHists> mergedPers;
    std::vector<T4TailRecord> mergedRecs;
    uint64_t totalLoops = 0;

    const int iVN0 = static_cast<int>(TimingChannel::VetoNu0);
    const int iVN1 = static_cast<int>(TimingChannel::VetoNu1);
    const int iV20 = static_cast<int>(TimingChannel::Veto20);
    const int iT23 = static_cast<int>(TimingChannel::Timing23);
    const int iPS0 = static_cast<int>(TimingChannel::Preshower0);
    const int iPS1 = static_cast<int>(TimingChannel::Preshower1);

    for (const auto& [skey, grp] : groups) {
        TChain chain("nt");
        for (const auto& f : grp.files) chain.Add(ScannerIo::normalizeEosToXrootd(f).c_str());
        ScannerIo::configureTreeCache(&chain, collectT4ActiveBranches(grp.sig, bypassGrl, isGenie));
        INFO("T4 group (", skey, "): ", grp.files.size(), " files, slots=", nSlots);

        ROOT::RDF::RNode df = prepareBaseNode(chain, grp.sig, grlTimes, bypassGrl, isGenie);
        if (maxEvents > 0) df = df.Range(static_cast<ULong64_t>(maxEvents));

        // 3-path Stage-1 scalar pre-filter BEFORE heavy _tk/_raw/_aux branches (Trap C4):
        //   Path 1: !isNonColl && longTracks <= 0 -> fast-reject after updating run counters
        //   Path 2: isNonColl && longTracks <= 0  -> VetoNu raw-charge only for B5 accidental
        //           counters; >99.5% fast-reject, rare <0.5% enters ForeachSlot ONLY for
        //           nAccVn*DelayedT1 and returns BEFORE fitDownstreamReferenceMode!
        //   Path 3: longTracks >= 1               -> full calibration + blinding + downstream
        std::vector<std::unordered_map<int, T4PreStats>> slotPre(nSlots);
        df = df.Filter(
            [&](unsigned int slot,
                Int_t run,
                Int_t distColl,
                Int_t distInB1,
                Int_t distUnpB1,
                Int_t distUnpB2,
                Int_t inputBits,
                Int_t longTracks,
                bool grlGood,
                bool genieVetoPmt,
                Float_t vn0RawQ,
                Float_t vn1RawQ) -> bool {
                auto& ps = slotPre[slot][run];
                ++ps.nTotal;
                if (!bypassGrl && !grlGood) {
                    ++ps.nGrlFail;
                    return false;
                }
                if (isGenie && genieVetoPmt) {
                    return false;
                }

                const bool hasRunOffsets = isMC || (calibratedDataRuns.count(run) > 0);
                if (!hasRunOffsets) ++ps.nNoRunOffsets;

                const bool passPhysTrig = isMC || isCosmic ||
                    ((inputBits & 0x8) != 0) || ((inputBits & 0x10) != 0) ||
                    ((inputBits & 0x20) != 0) || ((inputBits & 0x40) != 0);

                const bool isColl = !isCosmic && (isMC || distColl == 0);
                const bool isNonColl = !isMC && !isCosmic && (std::abs(distColl) > 1);
                const bool isBeam1 = isNonColl && grp.sig.hasInboundB1 && (distInB1 == 0);
                const bool isUnpaired = isNonColl && !isBeam1 &&
                    ((grp.sig.hasUnpairedB1 && distUnpB1 == 0) || (grp.sig.hasUnpairedB2 && distUnpB2 == 0));
                const bool isEmpty = isNonColl && !isBeam1 && !isUnpaired;

                if (isColl) {
                    ++ps.nColliding;
                    if (passPhysTrig) ++ps.nCollidingPhysTrig;
                } else if (isBeam1) {
                    ++ps.nBeam1;
                    if (passPhysTrig) ++ps.nBeam1PhysTrig;
                } else if (isUnpaired) {
                    ++ps.nUnpaired;
                    if (passPhysTrig) ++ps.nUnpairedPhysTrig;
                } else if (isEmpty) {
                    ++ps.nEmptyBcid;
                    if (passPhysTrig) ++ps.nEmptyBcidPhysTrig;
                }

                bool nonCollVnHit = false;
                if (isNonColl) {
                    ++ps.nAccDenomNonColl;
                    const bool q0_30 = std::isfinite(vn0RawQ) && vn0RawQ >= 30.0f;
                    const bool q1_30 = std::isfinite(vn1RawQ) && vn1RawQ >= 30.0f;
                    if (q0_30) ++ps.nAccVn0Q30;
                    if (q1_30) ++ps.nAccVn1Q30;
                    if (q0_30 && q1_30) ++ps.nAccVnBothQ30;
                    if (std::isfinite(vn0RawQ) && vn0RawQ >= 40.0f) ++ps.nAccVn0Q40;
                    if (std::isfinite(vn1RawQ) && vn1RawQ >= 40.0f) ++ps.nAccVn1Q40;
                    nonCollVnHit = hasRunOffsets && (q0_30 || q1_30);
                }

                if (!isColl && !isNonColl && !isCosmic) {
                    return false;
                }
                if (longTracks <= 0) {
                    return isNonColl && nonCollVnHit;
                }
                return true;
            },
            {"rdfslot_", "run", "distanceToCollidingBCID", "distanceToInboundB1",
             "distanceToUnpairedB1", "distanceToUnpairedB2", "inputBits", "longTracks",
             "_grl_good", "_genie_veto_pmt", "VetoNu0_raw_charge", "VetoNu1_raw_charge"},
            "t4_stage1_pre");

        df = attachHeavyColumns(df, grp.sig, calib, isMC, isGenie);

        std::vector<std::unordered_map<int, T4RunStats>> slotRuns(nSlots);
        std::vector<std::unordered_map<std::string, T4PeriodHists>> slotPers(nSlots);
        std::vector<std::vector<T4TailRecord>> slotRecs(nSlots);

        df.ForeachSlot(
            [&](unsigned int slot,
                Int_t run,
                uint64_t eventID_u64,
                Int_t distColl,
                Int_t distInB1,
                Int_t distUnpB1,
                Int_t distUnpB2,
                Int_t inputBits,
                Int_t longTracks,
                const ScannerTrackData& tk,
                const RawInputArray& raw,
                const ScannerEventAux& aux) {

                const int64_t eventID = static_cast<int64_t>(eventID_u64);
                auto& rs = slotRuns[slot][run];
                if (!rs.initialized) {
                    rs.init(run, isMC, isCosmic, grp.sig.hasReducedCharge, grp.sig.hasVetoGm);
                }

                const bool hasRunOffsets = isMC || (calibratedDataRuns.count(run) > 0);
                const bool passPhysTrig = isMC || isCosmic ||
                    ((inputBits & 0x8) != 0) || ((inputBits & 0x10) != 0) ||
                    ((inputBits & 0x20) != 0) || ((inputBits & 0x40) != 0);

                const bool isColl = !isCosmic && (isMC || distColl == 0);
                const bool isNonColl = !isMC && !isCosmic && (std::abs(distColl) > 1);
                const bool isBeam1 = isNonColl && grp.sig.hasInboundB1 && (distInB1 == 0);
                const bool isUnpaired = isNonColl && !isBeam1 &&
                    ((grp.sig.hasUnpairedB1 && distUnpB1 == 0) || (grp.sig.hasUnpairedB2 && distUnpB2 == 0));

                // Calibrate timing once per surviving event
                const auto evt = isMC
                    ? calib->calibrateMCEvent(run, eventID, raw, true, true)
                    : (hasRunOffsets
                        ? calib->calibrateDataEvent(run, raw, calib->hasTofMaps(), true)
                        : TimingCalib::EventTimingOutput{});

                if (isNonColl) {
                    if (evt.channels[iVN0].valid && std::isfinite(raw[iVN0].rawCharge) && raw[iVN0].rawCharge >= 30.0 &&
                        std::isfinite(evt.channels[iVN0].tCalNs) && evt.channels[iVN0].tCalNs > 2.2) ++rs.nAccVn0DelayedT1;
                    if (evt.channels[iVN1].valid && std::isfinite(raw[iVN1].rawCharge) && raw[iVN1].rawCharge >= 30.0 &&
                        std::isfinite(evt.channels[iVN1].tCalNs) && evt.channels[iVN1].tCalNs > 2.2) ++rs.nAccVn1DelayedT1;
                }

                // Path 2 exit: non-colliding lt==0 NEVER runs downstream reference GLS fits
                if (longTracks <= 0) return;

                const std::string covPeriod = !evt.resolvedTargetPeriod.empty()
                    ? evt.resolvedTargetPeriod
                    : (isMC ? TimingCalibrator::targetDataPeriodForMC(run, eventID)
                            : canonicalPeriodForDataRun(run));
                const auto covModel = calib->periodCovarianceModel(covPeriod);
                const auto covCache = TimingCalibrator::buildEventCovarianceCache(evt, covModel);

                const double leadYTrig = tk.validPos[3] ? tk.y[3] : kNaN;
                const auto down = TimingCalibrator::fitDownstreamReferenceModeCached(
                    evt, covCache, DownstreamMode::Trimmed3Sigma, leadYTrig, &raw,
                    TimingCalibrator::defaultDownstreamMask(), 0u);

                const double dt0 = (down.valid && evt.channels[iVN0].valid) ? (evt.channels[iVN0].tCalNs - down.t0Ns) : kNaN;
                const double dt1 = (down.valid && evt.channels[iVN1].valid) ? (evt.channels[iVN1].tCalNs - down.t0Ns) : kNaN;

                // AUDIT-006 p0013 Preshower charge_eff & AUDIT-003/004 unified reduced-charge state machine
                const bool isBrokenPsP0013Run = !isMC && !grp.sig.hasReducedCharge && (run >= 19413 && run <= 20142);
                const float ps0Eff = computeEffectivePreshowerChargeUnified(
                    isBrokenPsP0013Run, aux.preshower0Charge, static_cast<float>(raw[iPS0].rawCharge));
                const float ps1Eff = computeEffectivePreshowerChargeUnified(
                    isBrokenPsP0013Run, aux.preshower1Charge, static_cast<float>(raw[iPS1].rawCharge));

                UnifiedRcInput rcIn0;
                rcIn0.useReducedCharge = grp.sig.hasReducedCharge;
                rcIn0.isAuxSource = false;
                rcIn0.isMC = isMC;
                rcIn0.longTracks = longTracks;
                rcIn0.vnStatus = aux.vn0Status;
                rcIn0.qRedIn = aux.vetoNu0ReducedCharge;
                rcIn0.qRaw = static_cast<float>(raw[iVN0].rawCharge);
                UnifiedRcInput rcIn1 = rcIn0;
                rcIn1.vnStatus = aux.vn1Status;
                rcIn1.qRedIn = aux.vetoNu1ReducedCharge;
                rcIn1.qRaw = static_cast<float>(raw[iVN1].rawCharge);
                const UnifiedRcEval eval0 = evaluateReducedChargeLayer(rcIn0);
                const UnifiedRcEval eval1 = evaluateReducedChargeLayer(rcIn1);

                // MANDATORY ENTRY-GATE BLINDING GUARD BEFORE ANY REGION CLASSIFICATION OR FILL
                const auto blindEv = buildBlindStruct(
                    isMC, isCosmic ? 9999 : distColl, longTracks, tk, raw, aux,
                    ps0Eff, ps1Eff, eval0.effectiveRedQ, eval1.effectiveRedQ, eval0.zoneA, eval1.zoneA);
                if (TimingBlinding::isBlindedSRZoneB(
                        blindEv, true, down.valid,
                        evt.channels[iVN0].valid, dt0,
                        evt.channels[iVN1].valid, dt1)) {
                    ++rs.nBlinded;
                    return;
                }

                // Downstream + track kinematics shared by SR, CR-Geom, CR-EdgeVN, NonColl, Cosmic
                const bool passCaloNuClean = isMC || isCosmic ||
                    !(15821 <= run && run <= 16924) ||
                    (!(aux.v20Status == 528 || aux.v21Status == 528) &&
                     (((aux.vn0Status == 0 || aux.vn0Status == 1) && (aux.vn1Status == 0 || aux.vn1Status == 1)) ||
                      (aux.vn0Status == 0 && aux.vn1Status == 16)));

                const bool hitsTiming = tk.validPos[3] && std::isfinite(tk.y[3]) && (
                    (tk.y[3] > 20.0 && std::isfinite(aux.timingTopCharge) && aux.timingTopCharge > 20.0f) ||
                    (tk.y[3] < -20.0 && std::isfinite(aux.timingBottomCharge) && aux.timingBottomCharge > 20.0f) ||
                    (std::abs(tk.y[3]) <= 20.0 &&
                     std::isfinite(aux.timingTopCharge) && std::isfinite(aux.timingBottomCharge) &&
                     (aux.timingTopCharge + aux.timingBottomCharge) > 20.0f));

                const bool passDownScint =
                    std::isfinite(aux.veto20Charge) && aux.veto20Charge > 40.0f &&
                    std::isfinite(aux.veto21Charge) && aux.veto21Charge > 40.0f &&
                    hitsTiming &&
                    std::isfinite(ps0Eff) && ps0Eff > 2.5f &&
                    std::isfinite(ps1Eff) && ps1Eff > 2.5f;

                if (isCosmic && longTracks > 0) {
                    ++rs.nCosmicLongTrk;
                }

                const bool passLeadTrk =
                    longTracks > 0 &&
                    std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV > 100.0 &&
                    tk.leadNLayers >= 7 &&
                    std::isfinite(tk.leadNDoF) && tk.leadNDoF >= 9.0 &&
                    std::isfinite(tk.leadChi2NDF) && tk.leadChi2NDF < 15.0;

                // Strictly unblinded CR-LowPz ([25,45), [45,68), [68,90) GeV; disjoint from pz > 100 GeV SR!)
                const bool passLowPzTrk =
                    isColl && passPhysTrig && passCaloNuClean && passDownScint &&
                    longTracks > 0 &&
                    std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV >= 25.0 && tk.leadPz0GeV < 90.0 &&
                    tk.leadNLayers >= 7 &&
                    std::isfinite(tk.leadNDoF) && tk.leadNDoF >= 9.0 &&
                    std::isfinite(tk.leadChi2NDF) && tk.leadChi2NDF < 15.0;
                if (passLowPzTrk) {
                    if (!isMC && !(tk.leadPz0GeV < 90.0)) {
                        throw std::logic_error("TimingBlinding violation in T4 CR-LowPz!");
                    }
                    const double rMaxLp = tk.leadRMax;
                    const double rIFTLp = tk.validPos[2] ? std::hypot(tk.x[2], tk.y[2]) : kNaN;
                    const double rVNLp = tk.validPos[0] ? std::hypot(tk.x[0], tk.y[0]) : kNaN;
                    const double thetaLp = tk.leadThetaMrad;
                    if (std::isfinite(rMaxLp) && std::isfinite(rIFTLp) && std::isfinite(rVNLp) && std::isfinite(thetaLp) &&
                        rMaxLp < 95.0 && rIFTLp < 95.0 && rVNLp < 120.0 && thetaLp < 25.0) {
                        const int pBin = (tk.leadPz0GeV < 45.0) ? 0 : ((tk.leadPz0GeV < 68.0) ? 1 : 2);
                        ++rs.nLowPzAll[pBin];
                        accumulateT4StationStatusCounts(rs.stationStatusCountsLowPz, raw, aux.timingStatus);
                        const auto diagLp = computeDownstreamDiagnostics(
                            evt, down, leadYTrig, raw, TimingCalibrator::defaultDownstreamMask(), covModel);
                        const double c2ndLp = down.valid ? (down.chi2 / static_cast<double>(std::max(1, down.ndof))) : kNaN;
                        const bool downOkLp = down.valid && down.nUsed >= 2 &&
                            (diagLp.passes_station_guard != 0) && (diagLp.unwrap_anomaly == 0) &&
                            std::isfinite(down.t0Ns) && (std::abs(down.t0Ns) < 2.5) &&
                            (down.ndof <= 0 || c2ndLp < 5.0);
                        if (downOkLp) {
                            ++rs.nLowPzDownOk[pBin];
                            const std::string perLp = isMC
                                ? TimingCalibrator::targetDataPeriodForMC(run, eventID)
                                : canonicalPeriodForDataRun(run);
                            auto& phLp = slotPers[slot][perLp];
                            if (!phLp.initialized) phLp.init(perLp);
                            const bool q0Lp = raw[iVN0].present && std::isfinite(raw[iVN0].rawCharge) && raw[iVN0].rawCharge >= 30.0;
                            const bool q1Lp = raw[iVN1].present && std::isfinite(raw[iVN1].rawCharge) && raw[iVN1].rawCharge >= 30.0;
                            const bool w0Lp = evt.channels[iVN0].valid && std::isfinite(dt0) &&
                                std::isfinite(raw[iVN0].width) && raw[iVN0].width > 1.5 && raw[iVN0].width < 19.5 && q0Lp;
                            const bool w1Lp = evt.channels[iVN1].valid && std::isfinite(dt1) &&
                                std::isfinite(raw[iVN1].width) && raw[iVN1].width > 1.5 && raw[iVN1].width < 19.5 && q1Lp;
                            if (w0Lp) phLp.hLowPzDt0[pBin].fill(dt0);
                            if (w1Lp) phLp.hLowPzDt1[pBin].fill(dt1);
                            if (w0Lp && w1Lp) {
                                const double dt10Lp = dt1 - dt0;
                                phLp.hLowPzDt10[pBin].fill(dt10Lp);
                                const bool passDt10 = std::abs(dt10Lp) < 2.5;
                                if (passDt10) {
                                    phLp.hLowPzDt0Dt10Cut[pBin].fill(dt0);
                                    phLp.hLowPzDt1Dt10Cut[pBin].fill(dt1);
                                }
                                if (std::abs(dt0) < 1.0 && std::abs(dt1) < 1.0) ++rs.nLowPz2HitPrompt[pBin];
                                if (dt0 > 1.5 && dt1 > 1.5) ++rs.nLowPzTailGt1p5[pBin];
                                if (dt0 > 3.5 && dt1 > 3.5) {
                                    ++rs.nLowPzTailGt3p5[pBin];
                                    if (passDt10) ++rs.nLowPzTailGt3p5Dt10Cut[pBin];
                                }
                            }
                        }
                    }
                    return;
                }

                const bool passRelaxedCosmic =
                    isCosmic && passDownScint && longTracks > 0 &&
                    std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV > 20.0 &&
                    tk.leadNLayers >= 6 &&
                    std::isfinite(tk.leadThetaMrad) && tk.leadThetaMrad < 150.0;
                if (passRelaxedCosmic) {
                    ++rs.nCosmicDownScintTrk20;
                }

                if (!passCaloNuClean || !passDownScint || (!passLeadTrk && !passRelaxedCosmic)) {
                    return;
                }

                const double rMax = tk.leadRMax;
                const double rIFT = tk.validPos[2] ? std::hypot(tk.x[2], tk.y[2]) : kNaN;
                const double rVN = tk.validPos[0] ? std::hypot(tk.x[0], tk.y[0]) : kNaN;
                const double theta = tk.leadThetaMrad;
                if (!std::isfinite(rMax) || !std::isfinite(rIFT) || !std::isfinite(rVN) || !std::isfinite(theta)) {
                    return;
                }

                uint8_t region = 0;
                if (isCosmic) {
                    if (passLeadTrk) {
                        ++rs.nCosmicDownTrk;
                        if (!hasRunOffsets) ++rs.nCosmicDownTrkNoOff;
                    }
                    region = REG_COSMIC;
                } else if (isNonColl) {
                    if (isBeam1) {
                        region = REG_NONCOLL_B1;
                        ++rs.nNonCollB1DownTrk;
                    } else if (isUnpaired) {
                        region = REG_NONCOLL_UNPAIRED;
                        ++rs.nNonCollUnpDownTrk;
                    } else {
                        region = REG_NONCOLL_EMPTY;
                        ++rs.nNonCollEmptyDownTrk;
                    }
                } else if (isColl && passPhysTrig) {
                    const bool isKinSr = (rMax < 95.0 && rIFT < 95.0 && rVN < 120.0 && theta < 25.0);
                    const bool isGeomOuter = !isKinSr && (rVN < 120.0 && theta < 25.0 && rMax < 135.0 && rIFT < 135.0 &&
                                              ((rMax >= 95.0 && rMax < 135.0) || (rIFT >= 95.0 && rIFT < 135.0)));
                    const bool isGeomHiTheta = !isKinSr && (rVN < 120.0 && rMax < 135.0 && rIFT < 135.0 &&
                                                theta >= 25.0 && theta < 55.0);
                    const bool isEdgeVn = (rMax < 95.0 && rIFT < 95.0 && theta < 25.0 && rVN >= 120.0 && rVN < 180.0);

                    if (isKinSr) region = REG_KIN_SR;
                    else if (isGeomOuter) region = REG_CR_GEOM_OUTER;
                    else if (isGeomHiTheta) region = REG_CR_GEOM_HITHETA;
                    else if (isEdgeVn) region = REG_CR_EDGE_VN;
                }

                if (region == 0) return;

                // Gated split-station GLS fits ONLY after passCaloNuClean && passDownScint && (passLeadTrk || passRelaxedCosmic) && region != 0
                const auto downA = TimingCalibrator::fitDownstreamReferenceModeCached(
                    evt, covCache, DownstreamMode::Trimmed3Sigma, leadYTrig, &raw, kMaskDownA, 0u);
                const auto downB = TimingCalibrator::fitDownstreamReferenceModeCached(
                    evt, covCache, DownstreamMode::Trimmed3Sigma, leadYTrig, &raw, kMaskDownB, 0u);
                const double u0 = (downA.valid && evt.channels[iVN0].valid) ? (evt.channels[iVN0].tCalNs - downA.t0Ns) : kNaN;
                const double u1 = (downB.valid && evt.channels[iVN1].valid) ? (evt.channels[iVN1].tCalNs - downB.t0Ns) : kNaN;

                // Unified #12 Zone A definitions across all eras
                const bool za0Red = eval0.zoneA;
                const bool za1Red = eval1.zoneA;
                const bool za0Raw = std::isfinite(raw[iVN0].rawCharge) && (raw[iVN0].rawCharge < 40.0);
                const bool za1Raw = std::isfinite(raw[iVN1].rawCharge) && (raw[iVN1].rawCharge < 40.0);
                const bool zoneARed = za0Red && za1Red;
                const bool zoneARaw = za0Raw && za1Raw;

                const auto diag = computeDownstreamDiagnostics(
                    evt, down, leadYTrig, raw, TimingCalibrator::defaultDownstreamMask(), covModel);
                const bool downGuardOk = (diag.passes_station_guard != 0) && (diag.unwrap_anomaly == 0) &&
                    std::isfinite(down.t0Ns) && (std::abs(down.t0Ns) < 2.5);
                const double c2nd = down.valid ? (down.chi2 / static_cast<double>(std::max(1, down.ndof))) : kNaN;
                const bool downOk = down.valid && down.nUsed >= 2 && downGuardOk && (down.ndof <= 0 || c2nd < 5.0);
                const double c2ndA = downA.valid ? (downA.chi2 / static_cast<double>(std::max(1, downA.ndof))) : kNaN;
                const double c2ndB = downB.valid ? (downB.chi2 / static_cast<double>(std::max(1, downB.ndof))) : kNaN;
                const bool downAOk = downA.valid && downA.nUsed >= 1 && (downA.ndof <= 0 || c2ndA < 5.0);
                const bool downBOk = downB.valid && downB.nUsed >= 1 && (downB.ndof <= 0 || c2ndB < 5.0);

                // Stage 220 (BUG-6): Phase-decoupled non-colliding cosmic guard — STRICTLY non-colliding triggers ONLY!
                bool passPhaseFreeGuard = false;
                bool downOkPhaseFree = false;
                if (!isMC && (isCosmic || isNonColl) && (isCosmic || distColl != 0)) {
                    const auto phaseFreeCfg = TimingCalib::DownstreamRefGuardConfig::nonCollidingPhaseFree();
                    passPhaseFreeGuard = TimingCalibrator::passesDownstreamRefGuard(down, &evt, phaseFreeCfg);
                    downOkPhaseFree = down.valid && down.nUsed >= 2 && passPhaseFreeGuard &&
                        !down.postTrimUnwrapAnomalyPhaseFree && (down.ndof <= 0 || c2nd < 5.0);
                }

                const bool w0Ok = evt.channels[iVN0].valid && std::isfinite(dt0) &&
                    std::isfinite(raw[iVN0].width) && raw[iVN0].width > 1.5 && raw[iVN0].width < 19.5;
                const bool w1Ok = evt.channels[iVN1].valid && std::isfinite(dt1) &&
                    std::isfinite(raw[iVN1].width) && raw[iVN1].width > 1.5 && raw[iVN1].width < 19.5;
                const bool w0uOk = evt.channels[iVN0].valid && std::isfinite(u0) &&
                    std::isfinite(raw[iVN0].width) && raw[iVN0].width > 1.5 && raw[iVN0].width < 19.5;
                const bool w1uOk = evt.channels[iVN1].valid && std::isfinite(u1) &&
                    std::isfinite(raw[iVN1].width) && raw[iVN1].width > 1.5 && raw[iVN1].width < 19.5;

                // Defensive blinding assertion inside REG_KIN_SR for collision Data
                if (region == REG_KIN_SR && !isMC) {
                    const bool bAct0 = !std::isfinite(raw[iVN0].rawCharge) || !std::isfinite(eval0.effectiveRedQ) || !za0Red ||
                        TimingBlinding::isVetoNuZoneBActive(static_cast<float>(raw[iVN0].rawCharge), eval0.effectiveRedQ);
                    const bool bAct1 = !std::isfinite(raw[iVN1].rawCharge) || !std::isfinite(eval1.effectiveRedQ) || !za1Red ||
                        TimingBlinding::isVetoNuZoneBActive(static_cast<float>(raw[iVN1].rawCharge), eval1.effectiveRedQ);
                    if ((bAct0 && (!evt.channels[iVN0].valid || !down.valid || !std::isfinite(dt0) || dt0 > 1.5)) ||
                        (bAct1 && (!evt.channels[iVN1].valid || !down.valid || !std::isfinite(dt1) || dt1 > 1.5))) {
                        throw std::logic_error("TimingBlinding violation in T4 REG_KIN_SR!");
                    }
                }

                const std::string per = isCosmic
                    ? std::string("2024_cos")
                    : (isMC ? TimingCalibrator::targetDataPeriodForMC(run, eventID)
                            : canonicalPeriodForDataRun(run));
                auto& ph = slotPers[slot][per];
                if (!ph.initialized) ph.init(per);

                const bool v20St512 = (aux.v20Status >= 0) && ((aux.v20Status & 512) != 0);

                if (region == REG_KIN_SR) {
                    accumulateT4StationStatusCounts(rs.stationStatusCountsSr, raw, aux.timingStatus);
                    if (diag.pretrim_unwrap_anomaly != 0) ++rs.nSrPreTrimUnwrapAnom;
                    if (diag.unwrap_anomaly != 0) ++rs.nSrPostTrimUnwrapAnom;
                    if (zoneARed) ++rs.nSrZoneARed30;
                    if (zoneARaw) ++rs.nSrZoneARaw40;

                    const bool q0Mip = raw[iVN0].present && std::isfinite(raw[iVN0].rawCharge) && raw[iVN0].rawCharge >= 30.0;
                    const bool q1Mip = raw[iVN1].present && std::isfinite(raw[iVN1].rawCharge) && raw[iVN1].rawCharge >= 30.0;
                    const bool promptDt1p0 = downOk && w0Ok && w1Ok && q0Mip && q1Mip && std::abs(dt0) < 1.0 && std::abs(dt1) < 1.0;
                    const bool promptDt1p5 = downOk && w0Ok && w1Ok && q0Mip && q1Mip && std::abs(dt0) <= 1.5 && std::abs(dt1) <= 1.5;
                    const bool promptU1p0 = downAOk && downBOk && w0uOk && w1uOk && q0Mip && q1Mip && std::abs(u0) < 1.0 && std::abs(u1) < 1.0;
                    const bool promptU1p5 = downAOk && downBOk && w0uOk && w1uOk && q0Mip && q1Mip && std::abs(u0) <= 1.5 && std::abs(u1) <= 1.5;

                    if (promptDt1p0) {
                        ++rs.nSrPrompt2HitDt1p0;
                        rs.covSrDt1p0.fill(dt0, dt1);
                        if (v20St512) rs.covSrDt1p0St512.fill(dt0, dt1);
                        ph.hSrRvn2Hit.fill(rVN);
                        ph.hSrQ0Prompt.fill(raw[iVN0].rawCharge);
                        ph.hSrQ1Prompt.fill(raw[iVN1].rawCharge);
                        if (evt.channels[iT23].valid) ph.hDownT1Sat.fill(evt.channels[iT23].t1Ns);
                        else if (evt.channels[iV20].valid) ph.hDownT1Sat.fill(evt.channels[iV20].t1Ns);
                    }
                    if (promptDt1p5) {
                        ++rs.nSrPrompt2HitDt1p5;
                        rs.covSrDt1p5.fill(dt0, dt1);
                    }
                    if (promptU1p0) {
                        ++rs.nSrPrompt2HitU1p0;
                        rs.covSrU1p0.fill(u0, u1);
                        if (v20St512) rs.covSrU1p0St512.fill(u0, u1);
                    }
                    if (promptU1p5) {
                        ++rs.nSrPrompt2HitU1p5;
                        rs.covSrU1p5.fill(u0, u1);
                    }

                    // 1-hit prompt counts (missed-layer + opposite prompt active layer)
                    if (!za0Red && za1Red && downOk && w0Ok && std::abs(dt0) <= 1.0) {
                        ++rs.nSrPrompt1Hit0Red30;
                        ph.hSrRvn1Hit0.fill(rVN);
                    }
                    if (za0Red && !za1Red && downOk && w1Ok && std::abs(dt1) <= 1.0) {
                        ++rs.nSrPrompt1Hit1Red30;
                        ph.hSrRvn1Hit1.fill(rVN);
                    }
                    if (!za0Raw && za1Raw && downOk && w0Ok && std::abs(dt0) <= 1.0) {
                        ++rs.nSrPrompt1Hit0Raw40;
                        ph.hSrRvn1Hit0Raw40.fill(rVN);
                    }
                    if (za0Raw && !za1Raw && downOk && w1Ok && std::abs(dt1) <= 1.0) {
                        ++rs.nSrPrompt1Hit1Raw40;
                        ph.hSrRvn1Hit1Raw40.fill(rVN);
                    }

                    if (downOk && w0Ok && q0Mip && (isMC || dt0 <= 1.5)) ph.hSrDt0Prompt.fill(dt0);
                    if (downOk && w1Ok && q1Mip && (isMC || dt1 <= 1.5)) ph.hSrDt1Prompt.fill(dt1);
                    if (downOk && w0Ok && w1Ok && q0Mip && q1Mip && (isMC || (dt0 <= 1.5 && dt1 <= 1.5))) {
                        ph.hSrDt10Prompt.fill(dt1 - dt0);
                    }
                    if (downAOk && w0uOk && q0Mip && (isMC || dt0 <= 1.5)) ph.hSrU0Prompt.fill(u0);
                    if (downBOk && w1uOk && q1Mip && (isMC || dt1 <= 1.5)) ph.hSrU1Prompt.fill(u1);
                } else if (region == REG_CR_GEOM_OUTER || region == REG_CR_GEOM_HITHETA) {
                    ++rs.nGeomAll;
                    if (zoneARed) ++rs.nGeomZoneARed30;
                    if (zoneARaw) ++rs.nGeomZoneARaw40;
                    const bool q0Mip = raw[iVN0].present && std::isfinite(raw[iVN0].rawCharge) && raw[iVN0].rawCharge >= 30.0;
                    const bool q1Mip = raw[iVN1].present && std::isfinite(raw[iVN1].rawCharge) && raw[iVN1].rawCharge >= 30.0;
                    if (downOk && w0Ok && q0Mip) ph.hGeomDt0.fill(dt0);
                    if (downOk && w1Ok && q1Mip) ph.hGeomDt1.fill(dt1);
                    if (downOk && w0Ok && w1Ok && q0Mip && q1Mip) {
                        const double dt10G = dt1 - dt0;
                        ph.hGeomDt10.fill(dt10G);
                        if (std::abs(dt10G) < 2.5) {
                            ph.hGeomDt0Dt10Cut.fill(dt0);
                            ph.hGeomDt1Dt10Cut.fill(dt1);
                        }
                    }
                    if (downAOk && w0uOk && q0Mip) ph.hGeomU0.fill(u0);
                    if (downBOk && w1uOk && q1Mip) ph.hGeomU1.fill(u1);
                    if (downOk && w0Ok && std::isfinite(raw[iVN0].rawCharge) && raw[iVN0].rawCharge > 200.0) ph.hGeomDt0HiQ.fill(dt0);
                    if (downOk && w1Ok && std::isfinite(raw[iVN1].rawCharge) && raw[iVN1].rawCharge > 200.0) ph.hGeomDt1HiQ.fill(dt1);
                    if (downOk && w0Ok && q0Mip && std::isfinite(raw[iVN0].width) && raw[iVN0].width < 12.0) ph.hGeomDt0W12.fill(dt0);
                    if (downOk && w1Ok && q1Mip && std::isfinite(raw[iVN1].width) && raw[iVN1].width < 12.0) ph.hGeomDt1W12.fill(dt1);
                    if (downOk && evt.channels[iVN0].valid && std::isfinite(dt0) && q0Mip) {
                        if (std::abs(dt0) <= 1.0) ph.hGeomWidthPrompt.fill(raw[iVN0].width);
                        else if (dt0 > 1.5) ph.hGeomWidthPosTail.fill(raw[iVN0].width);
                    }
                    if (downOk && evt.channels[iVN1].valid && std::isfinite(dt1) && q1Mip) {
                        if (std::abs(dt1) <= 1.0) ph.hGeomWidthPrompt.fill(raw[iVN1].width);
                        else if (dt1 > 1.5) ph.hGeomWidthPosTail.fill(raw[iVN1].width);
                    }

                    if (downOk && w0Ok && w1Ok && q0Mip && q1Mip && std::abs(dt0) < 1.0 && std::abs(dt1) < 1.0) {
                        ++rs.nGeomPrompt2HitDt1p0;
                        rs.covGeomDt1p0.fill(dt0, dt1);
                        ph.hGeomRvn2Hit.fill(rVN);
                        ph.hGeomQ0Prompt.fill(raw[iVN0].rawCharge);
                        ph.hGeomQ1Prompt.fill(raw[iVN1].rawCharge);
                    }
                    if (downOk && w0Ok && w1Ok && q0Mip && q1Mip && std::abs(dt0) <= 1.5 && std::abs(dt1) <= 1.5) {
                        rs.covGeomDt1p5.fill(dt0, dt1);
                    }
                    if (downAOk && downBOk && w0uOk && w1uOk && q0Mip && q1Mip && std::abs(u0) < 1.0 && std::abs(u1) < 1.0) {
                        ++rs.nGeomPrompt2HitU1p0;
                        rs.covGeomU1p0.fill(u0, u1);
                    }
                    if (downAOk && downBOk && w0uOk && w1uOk && q0Mip && q1Mip && std::abs(u0) <= 1.5 && std::abs(u1) <= 1.5) {
                        rs.covGeomU1p5.fill(u0, u1);
                    }

                    if (!za0Red && za1Red && downOk && w0Ok && std::abs(dt0) <= 1.0) {
                        ++rs.nGeomPrompt1Hit0Red30;
                        ph.hGeomRvn1Hit0.fill(rVN);
                    }
                    if (za0Red && !za1Red && downOk && w1Ok && std::abs(dt1) <= 1.0) {
                        ++rs.nGeomPrompt1Hit1Red30;
                        ph.hGeomRvn1Hit1.fill(rVN);
                    }
                    if (!za0Raw && za1Raw && downOk && w0Ok && std::abs(dt0) <= 1.0) ++rs.nGeomPrompt1Hit0Raw40;
                    if (za0Raw && !za1Raw && downOk && w1Ok && std::abs(dt1) <= 1.0) ++rs.nGeomPrompt1Hit1Raw40;
                } else if (region == REG_CR_EDGE_VN) {
                    ++rs.nEdgeVnAll;
                    if (zoneARed) ++rs.nEdgeVnZoneARed30;
                    else ++rs.nEdgeVnZoneBRed30;
                } else if (!isMC && (region == REG_NONCOLL_B1 || region == REG_NONCOLL_UNPAIRED ||
                                     region == REG_NONCOLL_EMPTY || region == REG_COSMIC)) {
                    // BUG-6: Nominal vs phase-decoupled non-colliding cosmic B5 diagnostics
                    if (region == REG_NONCOLL_B1) {
                        if (downOk) ++rs.nNonCollB1DownOkNom;
                        if (downOkPhaseFree) ++rs.nNonCollB1DownOkPhaseFree;
                    } else if (region == REG_NONCOLL_UNPAIRED) {
                        if (downOk) ++rs.nNonCollUnpDownOkNom;
                        if (downOkPhaseFree) ++rs.nNonCollUnpDownOkPhaseFree;
                    } else if (region == REG_NONCOLL_EMPTY) {
                        if (downOk) ++rs.nNonCollEmptyDownOkNom;
                        if (downOkPhaseFree) ++rs.nNonCollEmptyDownOkPhaseFree;
                    } else if (region == REG_COSMIC) {
                        if (downOk) ++rs.nCosmicDownOkNom;
                        if (downOkPhaseFree) ++rs.nCosmicDownOkPhaseFree;
                    }
                    const bool hasDelayedZb = !zoneARed &&
                        ((!za0Red && w0Ok && dt0 > 3.5 && dt0 < 18.0) ||
                         (!za1Red && w1Ok && dt1 > 3.5 && dt1 < 18.0));
                    if (region == REG_NONCOLL_EMPTY && hasDelayedZb) {
                        if (downOk) ++rs.nNonCollEmptyZoneBDelayedNom;
                        if (downOkPhaseFree) ++rs.nNonCollEmptyZoneBDelayedPhaseFree;
                    }
                    if (region == REG_COSMIC && hasDelayedZb) {
                        if (downOk) ++rs.nCosmicZoneBDelayedNom;
                        if (downOkPhaseFree) ++rs.nCosmicZoneBDelayedPhaseFree;
                    }
                    if (downOkPhaseFree) {
                        ph.hNonCollT0DownPhaseFree.fill(down.t0Ns);
                        if (w0Ok) ph.hNonCollDt0PhaseFree.fill(dt0);
                        if (w1Ok) ph.hNonCollDt1PhaseFree.fill(dt1);
                    }
                }

                // Decide whether to persist compact POD record into t4_tail_events (strictly lean: no prompt 2-hit bulk!)
                const double sig0 = TimingCalibrator::computeDeltaTSigmaCached(evt, covCache, down, iVN0);
                const double sig1 = TimingCalibrator::computeDeltaTSigmaCached(evt, covCache, down, iVN1);
                const double sigA0 = TimingCalibrator::computeDeltaTSigmaCached(evt, covCache, downA, iVN0);
                const double sigB1 = TimingCalibrator::computeDeltaTSigmaCached(evt, covCache, downB, iVN1);
                const double pull0Val = (std::isfinite(sig0) && sig0 > 0.0) ? (dt0 / sig0) : kNaN;
                const double pull1Val = (std::isfinite(sig1) && sig1 > 0.0) ? (dt1 / sig1) : kNaN;
                const double zu0Val = (std::isfinite(sigA0) && sigA0 > 0.0) ? (u0 / sigA0) : kNaN;
                const double zu1Val = (std::isfinite(sigB1) && sigB1 > 0.0) ? (u1 / sigB1) : kNaN;

                const bool oneHitAny = (za0Red != za1Red) || (za0Raw != za1Raw);
                const bool hasTail =
                    (evt.channels[iVN0].valid && (std::abs(dt0) > 1.45 || std::abs(u0) > 1.45 || std::abs(pull0Val) > 2.45 || std::abs(zu0Val) > 2.45)) ||
                    (evt.channels[iVN1].valid && (std::abs(dt1) > 1.45 || std::abs(u1) > 1.45 || std::abs(pull1Val) > 2.45 || std::abs(zu1Val) > 2.45));
                const double pSub = (region == REG_KIN_SR) ? 0.002 : 0.01;
                const bool isPromptSub = (!isMC && region <= REG_CR_GEOM_HITHETA)
                    ? (deterministicUniform01(run, eventID, 0x5434cafe1234abcdULL) < pSub)
                    : false;

                bool keepRec = false;
                if (isCosmic || region >= REG_CR_EDGE_VN || isGenie) {
                    keepRec = true;
                } else if (isMC) {
                    // FLUKA MC: keep all REG_KIN_SR, plus all tails / 1-hit / 5% prompt of CR-Geom
                    keepRec = (region == REG_KIN_SR) || oneHitAny || hasTail ||
                              (deterministicUniform01(run, eventID, 0x9988776655443322ULL) < 0.05);
                } else {
                    keepRec = oneHitAny || hasTail || isPromptSub;
                }

                if (!keepRec) return;

                const auto back = TimingCalibrator::evaluateBackwardHypothesisCached(evt, covCache, down, !za0Red, !za1Red);
                const auto backCone = calib->evaluateBackwardHypothesisCone(
                    evt, down, covPeriod,
                    raw[iVN0].rawCharge, raw[iVN0].xMm, raw[iVN0].yMm,
                    raw[iVN1].rawCharge, raw[iVN1].xMm, raw[iVN1].yMm,
                    30.0, !za0Red, !za1Red, covModel);
                const bool v2SatFlag = ((aux.v20Status >= 0) && ((static_cast<uint32_t>(aux.v20Status) & 4u) != 0u)) ||
                                       ((aux.v21Status >= 0) && ((static_cast<uint32_t>(aux.v21Status) & 4u) != 0u));

                uint16_t fl = 0;
                if (grp.sig.hasReducedCharge) fl |= kFlagHasRedQ;
                if (passPhysTrig) fl |= kFlagPassPhysTrig;
                if (downOk) fl |= kFlagDownOk;
                if (downAOk) fl |= kFlagDownAValid;
                if (downBOk) fl |= kFlagDownBValid;
                if (downA.valid && downA.nUsed >= 2) fl |= kFlagDownAGE2;
                if (downB.valid && downB.nUsed >= 2) fl |= kFlagDownBGE2;
                if (evt.channels[iVN0].valid) fl |= kFlagVn0Valid;
                if (evt.channels[iVN1].valid) fl |= kFlagVn1Valid;
                if (v20St512) fl |= kFlagV20St512;
                if (isPromptSub) fl |= kFlagPromptSub;
                if (passLeadTrk) fl |= kFlagPassLeadTrk;

                T4TailRecord rec;
                rec.run = run;
                rec.eventID = eventID;
                rec.region = region;
                rec.genie_class = aux.genieClass;
                rec.flags = fl;
                rec.pz0_gev = static_cast<float>(tk.leadPz0GeV);
                rec.r_max = static_cast<float>(rMax);
                rec.r_ift = static_cast<float>(rIFT);
                rec.r_vn = static_cast<float>(rVN);
                rec.theta_mrad = static_cast<float>(theta);
                rec.q0_raw = static_cast<float>(raw[iVN0].rawCharge);
                rec.q1_raw = static_cast<float>(raw[iVN1].rawCharge);
                rec.q0_red = (eval0.valid && rcIn0.qRedIn < 0.0f)
                    ? ((std::abs(rcIn0.qRedIn + 1.0f) < 1e-6f) ? -1.0001f : rcIn0.qRedIn)
                    : eval0.effectiveRedQ;
                rec.q1_red = (eval1.valid && rcIn1.qRedIn < 0.0f)
                    ? ((std::abs(rcIn1.qRedIn + 1.0f) < 1e-6f) ? -1.0001f : rcIn1.qRedIn)
                    : eval1.effectiveRedQ;
                rec.w0 = static_cast<float>(raw[iVN0].width);
                rec.w1 = static_cast<float>(raw[iVN1].width);
                rec.dt0 = static_cast<float>(dt0);
                rec.dt1 = static_cast<float>(dt1);
                rec.pull0 = static_cast<float>(pull0Val);
                rec.pull1 = static_cast<float>(pull1Val);
                rec.u0 = static_cast<float>(u0);
                rec.u1 = static_cast<float>(u1);
                rec.zu0 = static_cast<float>(zu0Val);
                rec.zu1 = static_cast<float>(zu1Val);
                rec.t0_down = down.valid ? static_cast<float>(down.t0Ns) : kNaNF;
                rec.sig_t0_down = down.valid ? static_cast<float>(down.sigmaT0Ns) : kNaNF;
                rec.chi2_ndof_down = static_cast<float>(c2nd);
                rec.dchi2_back = back.valid ? static_cast<float>(back.deltaChi2Back) : kNaNF;
                rec.dchi2_back_cone = backCone.valid ? static_cast<float>(backCone.deltaChi2Back) : kNaNF;
                rec.z_comb_cone = backCone.valid ? static_cast<float>(backCone.zComb) : kNaNF;
                rec.vgm_max_q = aux.vetoGmMaxCharge;
                rec.n_down_used = diag.n_down_used;
                rec.n_down_stations = diag.n_down_stations;
                rec.t0_down_untrimmed = diag.t0_down_untrimmed;
                rec.chi2_down_untrimmed = diag.chi2_down_untrimmed;
                rec.n_down_trimmed = diag.n_down_trimmed;
                rec.trim_shift_ns = diag.trim_shift_ns;
                rec.max_station_spread = diag.max_station_spread;
                rec.split_valid = diag.split_valid;
                rec.split_station_dt = diag.split_station_dt;
                rec.split_station_pull = diag.split_station_pull;
                rec.passes_station_guard = diag.passes_station_guard;
                rec.passes_phase_free_guard = passPhaseFreeGuard ? 1 : 0;
                rec.vn0_status = aux.vn0Status;
                rec.vn1_status = aux.vn1Status;
                rec.vn0_sat = eval0.saturated ? 1 : 0;
                rec.vn1_sat = eval1.saturated ? 1 : 0;
                rec.v2_sat_flag = v2SatFlag ? 1 : 0;
                rec.unwrap_anomaly = diag.unwrap_anomaly;
                slotRecs[slot].push_back(rec);
            },
            {"run", "_eventID_u64", "distanceToCollidingBCID", "distanceToInboundB1",
             "distanceToUnpairedB1", "distanceToUnpairedB2", "inputBits", "longTracks",
             "_tk", "_raw", "_aux"});

        totalLoops += df.GetNRuns();
        for (unsigned int s = 0; s < nSlots; ++s) {
            for (const auto& [r, ps] : slotPre[s]) {
                auto& dst = mergedRuns[r];
                if (!dst.initialized) {
                    dst.init(r, isMC, isCosmic, grp.sig.hasReducedCharge, grp.sig.hasVetoGm);
                }
                dst.nTotal += ps.nTotal;
                dst.nGrlFail += ps.nGrlFail;
                dst.nNoRunOffsets += ps.nNoRunOffsets;
                dst.nColliding += ps.nColliding;
                dst.nCollidingPhysTrig += ps.nCollidingPhysTrig;
                dst.nBeam1 += ps.nBeam1;
                dst.nBeam1PhysTrig += ps.nBeam1PhysTrig;
                dst.nUnpaired += ps.nUnpaired;
                dst.nUnpairedPhysTrig += ps.nUnpairedPhysTrig;
                dst.nEmptyBcid += ps.nEmptyBcid;
                dst.nEmptyBcidPhysTrig += ps.nEmptyBcidPhysTrig;
                dst.nAccDenomNonColl += ps.nAccDenomNonColl;
                dst.nAccVn0Q30 += ps.nAccVn0Q30;
                dst.nAccVn1Q30 += ps.nAccVn1Q30;
                dst.nAccVnBothQ30 += ps.nAccVnBothQ30;
                dst.nAccVn0Q40 += ps.nAccVn0Q40;
                dst.nAccVn1Q40 += ps.nAccVn1Q40;
            }
            for (const auto& [r, sd] : slotRuns[s]) mergedRuns[r].mergeFrom(sd);
            for (const auto& [p, pd] : slotPers[s]) mergedPers[p].mergeFrom(pd);
            mergedRecs.insert(mergedRecs.end(), slotRecs[s].begin(), slotRecs[s].end());
        }
    }

    const auto parentDir = std::filesystem::path(outputPath).parent_path();
    if (!parentDir.empty()) std::filesystem::create_directories(parentDir);

    writeOutput(outputPath, mergedRuns, mergedPers, mergedRecs);

    const double wallS = std::chrono::duration<double>(std::chrono::steady_clock::now() - wallStart).count();
    uint64_t sumTotal = 0, sumBlinded = 0, sumGeom = 0, sumEdge = 0;
    for (const auto& [r, d] : mergedRuns) {
        sumTotal += d.nTotal;
        sumBlinded += d.nBlinded;
        sumGeom += d.nGeomAll;
        sumEdge += d.nEdgeVnAll;
    }
    INFO("[STAT] threads=", threads, " slots=", nSlots, " event_loops=", totalLoops,
         " wall_s=", wallS, " rate_Mevt_s=", (wallS > 0.0 ? sumTotal * 1e-6 / wallS : 0.0),
         " n_total=", sumTotal, " n_blinded=", sumBlinded,
         " n_geom=", sumGeom, " n_edge_vn=", sumEdge,
         " n_tail_recs=", mergedRecs.size(), " output=", outputPath);
    return 0;
}
